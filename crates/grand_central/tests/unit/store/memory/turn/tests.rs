use std::{fs, path::Path, sync::atomic::Ordering::SeqCst, time::Instant};

use super::{DecisionSlot, Entry, Hand, LeaseId, MemoryStore, Said, Turn};

#[test]
fn a_store_holds_a_file_for_each_name_a_decider_can_take() {
    let store = MemoryStore::new().with_decision_slots(DecisionSlot::COUNT);
    assert_eq!(store.decision_slots(), DecisionSlot::COUNT);
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "a host names 256 deciders at most, not 257")]
fn a_store_asked_for_a_file_past_the_slots_names_stops() {
    let _store = MemoryStore::new().with_decision_slots(DecisionSlot::COUNT + 1);
}

/// The hand-over's proof (`MemoryStore::settle`) reads one version's push and pop.
#[test]
fn the_lock_file_holds_the_crossbeam_queue_the_hand_over_was_proved_on() {
    let lock = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Cargo.lock");
    let lock = fs::read_to_string(lock).expect("the workspace's lock file");
    let versions: Vec<&str> = lock
        .lines()
        .zip(lock.lines().skip(1))
        .filter(|(name, _)| *name == r#"name = "crossbeam-queue""#)
        .filter_map(|(_, version)| version.strip_prefix("version = \"")?.strip_suffix('"'))
        .collect();
    assert_eq!(
        versions,
        ["0.3.14"],
        "the hand-over's proof at `MemoryStore::settle` stands on crossbeam-queue 0.3.14's \
         push and pop, not on its contract: read them again at the new version, then move this pin"
    );
}

impl MemoryStore {
    /// A hand whose read of the watch flag missed the clear of a rest lands its frame after the
    /// rest's last apply and stays in the ring. No test can force that read.
    pub(in crate::store::memory) fn hand_past_a_cleared_watch(
        &self,
        hand: &Hand,
        lease: LeaseId,
        said: Said,
    ) {
        let at = self.file_of(lease);
        let frame = (hand.gateway, lease, Entry::Said(said));
        let written = self.files[at].shown.hands.write(frame);
        assert!(written.is_ok(), "the case's ring has room");
        hand.mark(at);
    }

    pub(in crate::store::memory) fn sweep_in_steps(
        &self,
        at: usize,
        now: Instant,
        between: impl FnOnce() -> bool,
    ) -> (bool, Option<Option<Turn<'_>>>) {
        let Some(asked) = self.sweep_asked(at, now) else {
            return (false, None);
        };
        if !between() {
            return (true, None);
        }
        (true, Some(self.sweep_taken(asked)))
    }

    #[cfg(feature = "controller")]
    pub(in crate::store) fn between_count_and_pop(&self, at: usize, between: bool) {
        let taken = &self.files[at].progress.taken;
        let count = taken.load(SeqCst);
        taken.store(if between { count + 1 } else { count - 1 }, SeqCst);
    }

    pub(crate) fn watches(&self) -> usize {
        let files = self.files.iter();
        files.filter(|file| file.shown.watched.load(SeqCst)).count()
    }

    pub(crate) fn working(&self) -> usize {
        let files = self.files.iter();
        files.filter(|file| file.has_worker()).count()
    }

    #[cfg(feature = "controller")]
    fn clock_now(&self) -> Instant {
        self.created_at
    }
}

#[cfg(feature = "controller")]
mod cross_retry_tests {
    use std::{
        sync::{
            atomic::{AtomicBool, AtomicU64, Ordering},
            mpsc as std_mpsc, Arc, Barrier,
        },
        thread,
        time::{Duration, Instant},
    };

    use parking_lot::Mutex;

    use crate::{
        document::spec::{AppliedSpec, PolicySpec},
        engine::{decision_slot::DecisionSlot, view::WorkerId},
        stages::StageRegistry,
        store::{
            memory::Ask, GatewayId, Hand, LeaseRecord, LeaseState, Listed, MemoryStore, PickRecord,
            Sides,
        },
        tracking::lease::{Dispatch, Lease, LeaseId, ReleaseReason, Said, DISPATCH_TTL},
    };

    const PATIENCE: Duration = Duration::from_secs(5);
    const CLIENT_GONE: Said = Said::Released(None, ReleaseReason::ClientGone);

    type GateTx = std_mpsc::SyncSender<()>;
    type Gate = (GateTx, std_mpsc::Receiver<()>);

    fn channel_gate() -> Gate {
        std_mpsc::sync_channel(1)
    }

    fn wait_at_gate((reached, resume): Gate) {
        reached.send(()).expect("signal reached");
        resume.recv_timeout(PATIENCE).expect("receive resume");
    }

    fn release_handle<T>((resume, handle): (GateTx, thread::JoinHandle<T>)) -> T {
        resume.send(()).expect("release worker thread");
        handle.join().expect("join worker thread")
    }

    fn waiting_record(gateway: GatewayId, request: u64, now: Instant, gen: u64) -> LeaseRecord {
        LeaseRecord {
            lease: Lease {
                generation: gen,
                ..Lease::default()
            },
            gateway,
            request,
            target: WorkerId(1),
            picked: PickRecord::default(),
            decode: None,
            untold: false,
            term: 1,
            issued_at: now,
            dispatch_deadline: now + DISPATCH_TTL,
            state: LeaseState::ISSUED,
        }
    }

    fn preset_spec(name: &str, generation: u64) -> AppliedSpec {
        let mut doc = PolicySpec::preset(name).expect("preset spec");
        doc.generation = generation;
        let digest = doc.digest().expect("spec digest");
        AppliedSpec::validate_digested(&doc, digest, &StageRegistry::builtin(), &[])
            .expect("valid preset spec")
    }

    fn mixed_pinned_spec(generation: u64, pinned_model: &str) -> AppliedSpec {
        let mut doc = PolicySpec::preset("round_robin").expect("round_robin preset");
        let mut manual = PolicySpec::preset("manual").expect("manual preset");
        doc.generation = generation;
        doc.view = manual.view;
        doc.sessions = manual.sessions;
        doc.profiles.insert(
            "manual".into(),
            manual.profiles.remove("manual").expect("manual profile"),
        );
        manual.bindings[0].matcher.model = pinned_model.into();
        doc.bindings.insert(0, manual.bindings.remove(0));
        let digest = doc.digest().expect("mixed spec digest");
        AppliedSpec::validate_digested(&doc, digest, &StageRegistry::builtin(), &[])
            .expect("valid mixed spec")
    }

    fn hold_shard(store: &Arc<MemoryStore>, slot: u8) -> (GateTx, thread::JoinHandle<()>) {
        let (reached_tx, reached_rx) = channel_gate();
        let (resume_tx, resume_rx) = channel_gate();
        let store = Arc::clone(store);
        let handle = thread::spawn(move || {
            let _acting = DecisionSlot::new(slot).enter();
            let _working = store.at_work();
            wait_at_gate((reached_tx, resume_rx));
        });
        reached_rx
            .recv_timeout(PATIENCE)
            .expect("shard entered at_work");
        (resume_tx, handle)
    }

    fn lock_file_during_issue(
        store: &Arc<MemoryStore>,
        slot: u8,
        gateway: GatewayId,
        request: u64,
        now: Instant,
    ) -> (GateTx, thread::JoinHandle<LeaseId>) {
        let (reached_tx, reached_rx) = channel_gate();
        let (resume_tx, resume_rx) = channel_gate();
        let store = Arc::clone(store);
        let handle = thread::spawn(move || {
            let _acting = DecisionSlot::new(slot).enter();
            let record = waiting_record(gateway, request, now, 0);
            let lease = store
                .issue_decided(record, |_| {
                    let _ = reached_tx.send(());
                    let _ = resume_rx.recv();
                })
                .expect("issue lease under term");
            lease.id
        });
        reached_rx
            .recv_timeout(PATIENCE)
            .expect("file turn locked inside issue_decided");
        (resume_tx, handle)
    }

    fn ask_at(gateway: GatewayId, request: u64, max_gen: u64, now: Instant) -> Ask {
        Ask {
            gateway,
            request,
            max_gen,
            now,
        }
    }

    #[test]
    fn handover_ring_capacity_is_4096() {
        assert_eq!(
            MemoryStore::HANDOVER,
            4_096,
            "handover ring capacity matches multi-decider burst budget"
        );
    }

    #[test]
    fn asked_again_skips_busy_files_when_cross_is_inactive_or_expired() {
        let store = Arc::new(MemoryStore::new().with_decision_slots(4));
        MemoryStore::set_term(&store, 1);
        let deferred = Arc::new([AtomicU64::new(0), AtomicU64::new(0)]);
        let deferred_cb = Arc::clone(&deferred);
        store.count_asked_again(move |ended| {
            deferred_cb[usize::from(ended)].fetch_add(1, Ordering::Relaxed);
        });
        let deferred_counts = || [0, 1].map(|idx| deferred[idx].load(Ordering::Relaxed));

        let gateway = GatewayId(7);
        let other_gateway = GatewayId(8);
        let now = store.clock_now();
        let _acting = DecisionSlot::new(0).enter();

        let held = hold_shard(&store, 1);
        assert_eq!(
            store.asked_again(ask_at(gateway, 999, u64::MAX, now)),
            Ok(Some(false)),
            "absent request must not return Busy when no pinning change or restore armed cross scan"
        );

        store
            .apply(preset_spec("round_robin", 1))
            .expect("initial unpinned spec");
        store
            .apply(preset_spec("round_robin", 2))
            .expect("second unpinned spec with same pinning");
        assert_eq!(
            store.asked_again(ask_at(gateway, 999, 2, now)),
            Ok(Some(false)),
            "non-pinning spec apply must not arm cross-file scan"
        );

        store
            .apply(mixed_pinned_spec(3, "pinned-a"))
            .expect("apply pinning pinned-a");
        assert_eq!(
            store.asked_again(ask_at(gateway, 999, 3, now)),
            Err(()),
            "pinning-changing apply arms cross-file scan within DISPATCH_TTL"
        );
        release_handle(held);
        assert_eq!(
            deferred_counts(),
            [1, 0],
            "deferred abandon finishes once busy shard leaves work"
        );

        let after_ttl = now + DISPATCH_TTL + Duration::from_secs(60);
        let held = hold_shard(&store, 1);
        assert_eq!(
            store.asked_again(ask_at(gateway, 999, 3, after_ttl)),
            Ok(Some(false)),
            "absent request must not return Busy once DISPATCH_TTL deadline has expired"
        );

        store
            .apply(mixed_pinned_spec(4, "pinned-a"))
            .expect("apply with unchanged pinning");
        assert_eq!(
            store.asked_again(ask_at(gateway, 999, 4, after_ttl)),
            Ok(Some(false)),
            "apply with unchanged pinning must not re-arm cross-file scan"
        );

        assert_eq!(
            store.restore(other_gateway, &[]),
            0,
            "empty restore files no leases"
        );
        assert_eq!(
            store.asked_again(ask_at(gateway, 999, 4, after_ttl)),
            Ok(Some(false)),
            "empty restore must not arm cross-file scan"
        );

        let mut dispatched_only = waiting_record(other_gateway, 400, after_ttl, 4);
        dispatched_only.lease.id = LeaseId((1_u64 << 32) | 400);
        let listed = store.remember(
            Sides {
                record: dispatched_only,
                decode: None,
            },
            [true, false],
            after_ttl,
        );
        assert_eq!(
            listed,
            Listed::Sent([Some(0), None]),
            "dispatched single lease is remembered for dispatch handover"
        );
        assert_eq!(
            store.asked_again(ask_at(gateway, 999, 4, after_ttl)),
            Ok(Some(false)),
            "dispatched-only remember must not arm cross-file scan"
        );

        let mut restored_waiting = waiting_record(other_gateway, 401, after_ttl, 4);
        let restored_id = {
            let _slot2 = DecisionSlot::new(2).enter();
            let minted = store
                .issue_decided(waiting_record(other_gateway, 402, after_ttl, 4), |_| {})
                .expect("claim block for slot 2")
                .id;
            assert!(
                store.released(other_gateway, minted, None, ReleaseReason::ClientGone),
                "release placeholder lease"
            );
            minted
        };
        restored_waiting.lease.id = restored_id;
        assert_eq!(
            store.restore(other_gateway, &[restored_waiting]),
            1,
            "restore files the waiting lease"
        );
        assert_eq!(
            store.asked_again(ask_at(gateway, 999, 4, after_ttl)),
            Err(()),
            "restore of waiting lease arms cross-file scan up to its dispatch deadline"
        );
        release_handle(held);

        let past_restore = after_ttl + DISPATCH_TTL + Duration::from_secs(1);
        let held = hold_shard(&store, 1);
        assert_eq!(
            store.asked_again(ask_at(gateway, 999, 4, past_restore)),
            Ok(Some(false)),
            "waiting-lease restore deadline expires past DISPATCH_TTL"
        );

        let extend_list = store.remember(
            Sides {
                record: restored_waiting,
                decode: None,
            },
            [true, false],
            past_restore,
        );
        assert_eq!(
            extend_list,
            Listed::Sent([Some(0), None]),
            "remember extends waiting on-file lease deadline"
        );
        assert_eq!(
            store.asked_again(ask_at(gateway, 999, 4, past_restore)),
            Err(()),
            "extending a waiting lease in remember arms cross-file scan"
        );
        release_handle(held);

        let past_remember = past_restore + DISPATCH_TTL + Duration::from_secs(1);
        let held = hold_shard(&store, 1);
        assert_eq!(
            store.asked_again(ask_at(gateway, 999, 4, past_remember)),
            Ok(Some(false)),
            "remember deadline expires past DISPATCH_TTL"
        );
        release_handle(held);
    }

    #[test]
    fn asked_again_cross_file_drain_multishard_tell_race_and_newer_gen_protection() {
        let store = Arc::new(MemoryStore::new().with_decision_slots(4));
        let notified = Arc::new(Mutex::new(Vec::new()));
        let deferred = Arc::new([AtomicU64::new(0), AtomicU64::new(0)]);
        let pause_on: Arc<Mutex<Option<(LeaseId, Gate)>>> = Arc::default();
        let (heard, deferred_cb, pause_cb) = (
            Arc::clone(&notified),
            Arc::clone(&deferred),
            Arc::clone(&pause_on),
        );
        store.tell_through(move |_, _, sides, _, slot| {
            let id = sides.record.lease.id;
            heard.lock().push((id, slot));
            if let Some((_, gate)) = pause_cb.lock().take_if(|entry| entry.0 == id) {
                wait_at_gate(gate);
            }
        });
        store.count_asked_again(move |ended| {
            deferred_cb[usize::from(ended)].fetch_add(1, Ordering::Relaxed);
        });
        let deferred_counts = || [0, 1].map(|idx| deferred[idx].load(Ordering::Relaxed));

        MemoryStore::set_term(&store, 1);
        store
            .apply(preset_spec("round_robin", 1))
            .expect("gen 1 unpinned");
        store
            .apply(mixed_pinned_spec(2, "pinned-a"))
            .expect("gen 2 pinning change arms cross-file scan");

        let now = store.clock_now();
        let gateway = GatewayId(7);
        let other_gateway = GatewayId(8);
        let slot = |num| Some(DecisionSlot::new(num));
        let issue = |shard: u8, request: u64, gen: u64| {
            let _acting = DecisionSlot::new(shard).enter();
            store
                .issue_decided(waiting_record(gateway, request, now, gen), |_| {})
                .expect("issue waiting lease")
                .id
        };

        let _acting = DecisionSlot::new(0).enter();
        let cross_lease = issue(2, 101, 1);
        let own_lease = issue(0, 102, 1);
        let dispatched_lease = issue(3, 103, 1);
        let busy_lease = issue(1, 104, 1);
        let second_busy_lease = issue(1, 202, 1);
        let dummy_lease = issue(1, 106, 1);
        let newer_own_lease = issue(0, 107, 2);

        assert!(
            store.released(gateway, dummy_lease, None, ReleaseReason::ClientGone),
            "release dummy lease for ring fill"
        );
        assert!(
            store.dispatched(gateway, dispatched_lease, Dispatch::default(), now),
            "mark dispatched lease as dispatched"
        );
        assert_eq!(
            store.asked_again(ask_at(gateway, 107, 1, now)),
            Err(()),
            "own-file newer generation lease must stay protected"
        );
        assert!(
            MemoryStore::get(&store, gateway, newer_own_lease).is_some(),
            "newer own-file lease stays live"
        );
        assert_eq!(
            [
                store.asked_again(ask_at(gateway, 101, u64::MAX, now)),
                store.asked_again(ask_at(gateway, 102, u64::MAX, now)),
                store.asked_again(ask_at(gateway, 103, u64::MAX, now)),
                store.asked_again(ask_at(gateway, 999, u64::MAX, now)),
            ],
            [
                Ok(Some(true)),
                Ok(Some(true)),
                Ok(Some(false)),
                Ok(Some(false)),
            ],
            "idle cross-file and own-file waiting leases are abandoned; dispatched and absent are not"
        );
        assert_eq!(
            (
                MemoryStore::get(&store, gateway, cross_lease).is_none(),
                MemoryStore::get(&store, gateway, own_lease).is_none(),
                MemoryStore::get(&store, gateway, dispatched_lease).is_some(),
            ),
            (true, true, true),
            "only waiting leases were removed"
        );
        assert_eq!(
            *notified.lock(),
            [(cross_lease, slot(2)), (own_lease, slot(0))],
            "abandon notifications report the owning decider slot"
        );

        let (in_tell_tx, in_tell_rx) = channel_gate();
        let (leave_tell_tx, leave_tell_rx) = channel_gate();
        *pause_on.lock() = Some((busy_lease, (in_tell_tx, leave_tell_rx)));
        let (release_shard1, shard1_handle) = hold_shard(&store, 1);
        for _ in 0..MemoryStore::HANDOVER {
            store.hand(&Hand::new(other_gateway), dummy_lease, CLIENT_GONE);
        }
        assert_eq!(
            store.asked_again(ask_at(gateway, 104, u64::MAX, now)),
            Err(()),
            "busy shard defers abandon and returns Err"
        );
        assert!(
            store.abandon_pending(gateway, 104),
            "deferred abandon stays pending while shard is busy"
        );
        assert_eq!(
            deferred_counts(),
            [0, 0],
            "deferred callback waits for drain"
        );
        wait_at_gate((release_shard1, in_tell_rx));
        assert_eq!(
            store.asked_again(ask_at(gateway, 202, u64::MAX, now)),
            Err(()),
            "second abandon while first is inside tell also defers"
        );
        assert_eq!(
            (
                store.abandon_pending(gateway, 104),
                store.abandon_pending(gateway, 202),
                store.abandon_pending(gateway, 999),
            ),
            (true, true, false),
            "abandon_pending reports in-flight draining and queued items accurately"
        );
        release_handle((leave_tell_tx, shard1_handle));
        assert_eq!(
            (
                MemoryStore::get(&store, gateway, busy_lease).is_none(),
                MemoryStore::get(&store, gateway, second_busy_lease).is_none(),
                store.abandon_pending(gateway, 104),
                store.abandon_pending(gateway, 202),
            ),
            (true, true, false, false),
            "both deferred abandons completed and cleared pending state"
        );
        assert_eq!(
            store.asked_again(ask_at(gateway, 104, u64::MAX, now)),
            Ok(Some(false)),
            "re-asking after drain finds nothing left"
        );
        assert_eq!(
            deferred_counts(),
            [0, 2],
            "both deferred abandons reported ended=true"
        );
        assert_eq!(
            notified.lock().last().copied(),
            Some((second_busy_lease, slot(1))),
            "second busy lease was notified under slot 1"
        );

        let locked_file = lock_file_during_issue(&store, 2, gateway, 105, now);
        let while_locked = store.asked_again(ask_at(gateway, 105, u64::MAX, now));
        let locked_id = release_handle(locked_file);
        assert_eq!(
            (
                while_locked,
                store.asked_again(ask_at(gateway, 105, u64::MAX, now)),
                deferred_counts(),
            ),
            (Err(()), Ok(Some(false)), [0, 3]),
            "try_take miss during issue_decided defers and drains once unlocked"
        );
        assert!(
            MemoryStore::get(&store, gateway, locked_id).is_none(),
            "lease filed while locked was abandoned on drain"
        );
        assert_eq!(
            notified.lock().last().copied(),
            Some((locked_id, slot(2))),
            "locked-file abandon notified under slot 2"
        );

        let barrier = Arc::new(Barrier::new(2));
        for (idx, generation) in (0_u64..8).map(|offset| (offset, 1)).chain([(8, 2)]) {
            let lease_id = issue(2, 300 + idx, generation);
            let shard1 = hold_shard(&store, 1);
            let shard2 = hold_shard(&store, 2);
            assert_eq!(
                store.asked_again(ask_at(gateway, 300 + idx, 1, now)),
                Err(()),
                "multi-shard busy ask defers across both busy shards"
            );
            if idx % 2 == 0 {
                release_handle(shard2);
                release_handle(shard1);
            } else {
                let peer_barrier = Arc::clone(&barrier);
                let peer = thread::spawn(move || {
                    peer_barrier.wait();
                    release_handle(shard1);
                });
                barrier.wait();
                release_handle(shard2);
                peer.join().expect("join concurrent shard release");
            }
            assert_eq!(
                MemoryStore::get(&store, gateway, lease_id).is_some(),
                generation > 1,
                "gen <= max_gen is abandoned and gen > max_gen stays live"
            );
        }
        assert_eq!(
            deferred_counts(),
            [0, 11],
            "newer-gen lease does not increment deferred_again counter"
        );
    }

    #[test]
    fn asked_again_max_gen_checks_later_and_busy_shards_after_ended() {
        let store = Arc::new(MemoryStore::new().with_decision_slots(4));
        let deferred = Arc::new([AtomicU64::new(0), AtomicU64::new(0)]);
        let deferred_cb = Arc::clone(&deferred);
        store.count_asked_again(move |ended| {
            deferred_cb[usize::from(ended)].fetch_add(1, Ordering::Relaxed);
        });
        let deferred_counts = || [0, 1].map(|idx| deferred[idx].load(Ordering::Relaxed));

        MemoryStore::set_term(&store, 1);
        store
            .apply(preset_spec("round_robin", 1))
            .expect("gen 1 unpinned");
        store
            .apply(mixed_pinned_spec(2, "pinned-a"))
            .expect("gen 2 pinning change arms cross-file scan");

        let now = store.clock_now();
        let gateway = GatewayId(11);
        let issue = |shard: u8, request: u64, gen: u64| {
            let _acting = DecisionSlot::new(shard).enter();
            store
                .issue_decided(waiting_record(gateway, request, now, gen), |_| {})
                .expect("issue waiting lease")
                .id
        };
        let _acting = DecisionSlot::new(0).enter();

        let _old_own = issue(0, 501, 1);
        let newer_idle_from_own = issue(2, 501, 2);
        assert_eq!(
            store.asked_again(ask_at(gateway, 501, 1, now)),
            Err(()),
            "own-shard ended lease must not short-circuit past a newer idle shard lease"
        );
        assert!(
            MemoryStore::get(&store, gateway, newer_idle_from_own).is_some(),
            "newer idle shard lease stays live"
        );

        let _old_cross = issue(1, 502, 1);
        let newer_idle_from_cross = issue(2, 502, 2);
        assert_eq!(
            store.asked_again(ask_at(gateway, 502, 1, now)),
            Err(()),
            "cross-shard ended lease must not short-circuit past a later newer shard lease"
        );
        assert!(
            MemoryStore::get(&store, gateway, newer_idle_from_cross).is_some(),
            "later newer shard lease stays live"
        );

        let _old_own_busy = issue(0, 503, 1);
        let newer_busy = issue(2, 503, 2);
        let shard2 = hold_shard(&store, 2);
        assert_eq!(
            store.asked_again(ask_at(gateway, 503, 1, now)),
            Err(()),
            "bounded max_gen with busy shard defers after own-shard ended lease"
        );
        release_handle(shard2);
        assert!(
            MemoryStore::get(&store, gateway, newer_busy).is_some(),
            "newer lease on busy shard stays live"
        );
        assert_eq!(
            deferred_counts(),
            [0, 0],
            "ABANDON_NEWER on busy shard must override ABANDON_ENDED from earlier shard"
        );

        let old_cross_busy = issue(1, 504, 1);
        let shard2 = hold_shard(&store, 2);
        assert_eq!(
            store.asked_again(ask_at(gateway, 504, 1, now)),
            Err(()),
            "bounded max_gen defers to busy shard even after earlier cross-shard ended lease"
        );
        release_handle(shard2);
        assert!(
            MemoryStore::get(&store, gateway, old_cross_busy).is_none(),
            "earlier cross-shard lease was abandoned"
        );
        assert_eq!(
            deferred_counts(),
            [0, 1],
            "deferred drain preserves ABANDON_ENDED when busy shard holds no newer lease"
        );

        let old_own_only = issue(0, 505, 1);
        assert_eq!(
            store.asked_again(ask_at(gateway, 505, 1, now)),
            Ok(Some(true)),
            "bounded max_gen reports ended=true once all shards are checked with no newer lease"
        );
        assert!(
            MemoryStore::get(&store, gateway, old_own_only).is_none(),
            "own-shard lease was abandoned"
        );

        let _unbounded_own = issue(0, 506, 1);
        let _unbounded_cross = issue(1, 507, 1);
        let shard2 = hold_shard(&store, 2);
        assert_eq!(
            [
                store.asked_again(ask_at(gateway, 506, u64::MAX, now)),
                store.asked_again(ask_at(gateway, 507, u64::MAX, now)),
            ],
            [Ok(Some(true)), Ok(Some(true))],
            "unbounded max_gen short-circuits on first ended lease without deferring to busy shards"
        );
        release_handle(shard2);
        assert_eq!(
            deferred_counts(),
            [0, 1],
            "short-circuited unbounded asks do not enqueue deferred abandons"
        );
    }

    #[test]
    fn asked_again_concurrent_drain_never_underflows_count() {
        const PRODUCERS: usize = 3;
        const ROUNDS: usize = 1_500;
        const PRE_ISSUED: usize = 32;
        let total_asks = PRODUCERS * ROUNDS;

        let store = Arc::new(MemoryStore::new().with_decision_slots(4));
        let deferred = Arc::new([AtomicU64::new(0), AtomicU64::new(0)]);
        let deferred_cb = Arc::clone(&deferred);
        store.count_asked_again(move |ended| {
            deferred_cb[usize::from(ended)].fetch_add(1, Ordering::Relaxed);
        });
        MemoryStore::set_term(&store, 1);
        store
            .apply(preset_spec("round_robin", 1))
            .expect("gen 1 unpinned");
        store
            .apply(mixed_pinned_spec(2, "pinned-a"))
            .expect("gen 2 pinning change arms cross-file scan");

        let now = store.clock_now();
        let gateway = GatewayId(12);
        let pre_issued: Vec<LeaseId> = {
            let _acting = DecisionSlot::new(1).enter();
            (0..PRE_ISSUED)
                .map(|offset| {
                    store
                        .issue_decided(waiting_record(gateway, offset as u64, now, 1), |_| {})
                        .expect("issue pre-existing waiting lease on shard 1")
                        .id
                })
                .collect()
        };

        let done = Arc::new(AtomicBool::new(false));
        let start = Arc::new(Barrier::new(PRODUCERS + 2));

        let drainer = {
            let (store, done, start) = (Arc::clone(&store), Arc::clone(&done), Arc::clone(&start));
            thread::spawn(move || {
                let _acting = DecisionSlot::new(1).enter();
                let working = store.at_work();
                start.wait();
                while !done.load(Ordering::Acquire) {
                    working.apply();
                    let count = store.files[1].abandons.count.load(Ordering::Acquire);
                    assert!(
                        count <= total_asks,
                        "drainer saw underflowed abandons.count={count} > {total_asks}"
                    );
                }
            })
        };

        let observer = {
            let (store, done, start) = (Arc::clone(&store), Arc::clone(&done), Arc::clone(&start));
            thread::spawn(move || {
                start.wait();
                while !done.load(Ordering::Acquire) {
                    let count = store.files[1].abandons.count.load(Ordering::Acquire);
                    assert!(
                        count <= total_asks,
                        "observer saw underflowed abandons.count={count} > {total_asks}"
                    );
                }
            })
        };

        let producers: Vec<_> = [0_u8, 2, 3]
            .into_iter()
            .enumerate()
            .map(|(producer_idx, slot)| {
                let (store, start) = (Arc::clone(&store), Arc::clone(&start));
                thread::spawn(move || {
                    let _acting = DecisionSlot::new(slot).enter();
                    start.wait();
                    for round in 0..ROUNDS {
                        let req = (producer_idx * ROUNDS + round) as u64;
                        let outcome = store.asked_again(ask_at(gateway, req, u64::MAX, now));
                        assert!(
                            matches!(outcome, Ok(None) | Err(())),
                            "busy shard 1 must defer every ask: got {outcome:?}"
                        );
                    }
                })
            })
            .collect();

        for producer in producers {
            producer.join().expect("join producer thread");
        }
        done.store(true, Ordering::Release);
        drainer.join().expect("join drainer thread");
        observer.join().expect("join observer thread");

        for shard in 0_u8..4 {
            let _acting = DecisionSlot::new(shard).enter();
            drop(store.at_work());
        }

        for shard in 0..4 {
            assert_eq!(
                store.files[shard].abandons.count.load(Ordering::Acquire),
                0,
                "shard {shard} abandons.count must settle to 0"
            );
        }
        assert_eq!(
            store.files.cross.pending_abandons.load(Ordering::Acquire),
            0,
            "pending_abandons must settle to 0"
        );
        assert_eq!(
            [0, 1].map(|idx| deferred[idx].load(Ordering::Relaxed)),
            [(total_asks - PRE_ISSUED) as u64, PRE_ISSUED as u64],
            "every deferred abandon must complete exactly once"
        );
        for lease_id in pre_issued {
            assert!(
                MemoryStore::get(&store, gateway, lease_id).is_none(),
                "pre-issued waiting lease {lease_id:?} must be abandoned"
            );
        }
    }
}
