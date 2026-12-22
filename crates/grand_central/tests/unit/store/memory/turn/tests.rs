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
        self.origin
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
        engine::{
            decision_slot::DecisionSlot,
            sticky_sessions::SessionVerdict,
            view::{fingerprint, Session, WorkerId},
        },
        stages::StageRegistry,
        store::{
            DecodeMark, DecodeSide, GatewayId, Hand, LeaseRecord, LeaseState, Listed, MemoryStore,
            PickRecord, Sides,
        },
        tracking::lease::{Dispatch, Lease, LeaseId, ReleaseReason, Said, Side, DISPATCH_TTL},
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

    fn waiting_decode_side() -> DecodeSide {
        DecodeSide {
            target: WorkerId(2),
            picked: PickRecord::default(),
            session: Session::NONE,
            session_verdict: SessionVerdict::None,
            state: LeaseState::ISSUED,
            tokens: 0,
            target_index: 0,
            untold: false,
        }
    }

    fn preset_spec(name: &str, generation: u64) -> AppliedSpec {
        let mut doc = PolicySpec::preset(name).expect("preset spec");
        doc.generation = generation;
        let digest = doc.digest().expect("spec digest");
        AppliedSpec::validate_digested(&doc, digest, &StageRegistry::builtin(), &[])
            .expect("valid preset spec")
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

    fn ask(
        store: &MemoryStore,
        gateway: GatewayId,
        request: u64,
        max_gen: u64,
    ) -> Result<Option<bool>, ()> {
        store.asked_again((gateway, request, max_gen))
    }

    fn id_bytes(n: u64) -> [u8; 8] {
        n.to_le_bytes()
    }

    fn req_fp(n: u64) -> u64 {
        fingerprint(&id_bytes(n))
    }

    #[test]
    fn handover_ring_capacity_stays_1024() {
        assert_eq!(MemoryStore::HANDOVER, 1_024);
    }

    #[test]
    fn exact_file_waiters_skip_unrelated_busy_shards_and_track_restored_waiting_decode() {
        let store = Arc::new(MemoryStore::new().with_decision_slots(4));
        MemoryStore::set_term(&store, 1);
        store.apply(preset_spec("round_robin", 1)).expect("gen 1");

        let gateway = GatewayId(7);
        let other = GatewayId(8);
        let now = store.clock_now();
        let _acting = DecisionSlot::new(0).enter();

        let held = hold_shard(&store, 1);
        assert_eq!(
            ask(&store, gateway, 999, 1),
            Ok(Some(false)),
            "unrelated busy shard is skipped"
        );

        let slot2_id = {
            let _slot2 = DecisionSlot::new(2).enter();
            let id = store
                .issue_decided(waiting_record(other, 402, now, 1), |_| {})
                .expect("claim slot 2 block")
                .id;
            assert!(store.released(other, id, None, ReleaseReason::ClientGone));
            id
        };
        let mut restored = waiting_record(other, 401, now, 1);
        restored.lease.id = slot2_id;
        assert_eq!(store.restore(other, &[restored]), 1);
        assert_eq!(
            ask(&store, gateway, 999, 1),
            Ok(Some(false)),
            "restore of another request does not force unrelated retries into Busy"
        );
        release_handle(held);

        let held2 = hold_shard(&store, 2);
        assert_eq!(
            ask(&store, other, 401, 1),
            Err(()),
            "exact waiter match on busy shard defers cleanup"
        );
        release_handle(held2);
        assert!(MemoryStore::get(&store, other, slot2_id).is_none());

        let pair_id = {
            let _slot2 = DecisionSlot::new(2).enter();
            let id = store
                .issue_decided(waiting_record(other, 403, now, 1), |_| {})
                .expect("claim pair id on slot 2")
                .id;
            assert!(store.released(other, id, None, ReleaseReason::ClientGone));
            id
        };
        let mut pair_rec = waiting_record(other, 555, now, 1);
        pair_rec.lease.id = pair_id;
        pair_rec.decode = Some(DecodeMark);
        let pair_sides = Sides {
            record: pair_rec,
            decode: Some(waiting_decode_side()),
        };
        assert_eq!(
            store.remember(pair_sides, [true, false], now),
            Listed::Sent([Some(0), None])
        );

        let held2 = hold_shard(&store, 2);
        assert_eq!(
            ask(&store, gateway, 999, 1),
            Ok(Some(false)),
            "remembered waiting decode for another request skips busy shard"
        );
        assert_eq!(
            ask(&store, other, 555, 1),
            Err(()),
            "remembered waiting decode is tracked in FileWaiters before Prefill dispatch replay"
        );
        release_handle(held2);

        let prefill_dispatch = Dispatch {
            side: Side::Prefill,
            target_index: 0,
            ..Dispatch::default()
        };
        let hand = Hand::new(other);
        store.hand(&hand, pair_id, Said::Dispatched(prefill_dispatch, now));
        store.hand_back(hand);

        for step in 1..=6 {
            let t = now + DISPATCH_TTL * step;
            let _ = store.expire(t);
        }
        assert!(
            MemoryStore::get(&store, other, pair_id).is_some(),
            "waits_on keeps waiting decode alive past DISPATCH_TTL while prefill is dispatched"
        );
        assert_eq!(
            ask(&store, other, 555, 1),
            Ok(Some(true)),
            "waiting decode stays tracked across waits_on renewals far past DISPATCH_TTL"
        );
        let sides = store
            .sides(other, pair_id)
            .expect("dispatched prefill remains");
        assert!(
            !sides.decode.expect("decode side").state.is_issued(),
            "waiting decode side was abandoned"
        );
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
        store.apply(preset_spec("round_robin", 1)).expect("gen 1");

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
        let cross_lease = issue(2, req_fp(101), 1);
        let own_lease = issue(0, req_fp(102), 1);
        let dispatched_lease = issue(3, req_fp(103), 1);
        let busy_lease = issue(1, req_fp(104), 1);
        let second_busy_lease = issue(1, req_fp(202), 1);
        let dummy_lease = issue(1, req_fp(106), 1);
        let newer_own_lease = issue(0, req_fp(107), 2);

        assert!(store.released(gateway, dummy_lease, None, ReleaseReason::ClientGone));
        assert!(store.dispatched(gateway, dispatched_lease, Dispatch::default(), now));
        assert_eq!(ask(&store, gateway, req_fp(107), 1), Err(()));
        assert!(MemoryStore::get(&store, gateway, newer_own_lease).is_some());
        assert_eq!(
            [
                ask(&store, gateway, req_fp(101), u64::MAX),
                ask(&store, gateway, req_fp(102), u64::MAX),
                ask(&store, gateway, req_fp(103), u64::MAX),
                ask(&store, gateway, req_fp(999), u64::MAX),
            ],
            [
                Ok(Some(true)),
                Ok(Some(true)),
                Ok(Some(false)),
                Ok(Some(false)),
            ]
        );
        assert_eq!(
            (
                MemoryStore::get(&store, gateway, cross_lease).is_none(),
                MemoryStore::get(&store, gateway, own_lease).is_none(),
                MemoryStore::get(&store, gateway, dispatched_lease).is_some(),
            ),
            (true, true, true)
        );
        assert_eq!(
            *notified.lock(),
            [(cross_lease, slot(2)), (own_lease, slot(0))]
        );
        assert!(!store.abandon_pending(gateway, &id_bytes(104)));

        let (in_tell_tx, in_tell_rx) = channel_gate();
        let (leave_tell_tx, leave_tell_rx) = channel_gate();
        *pause_on.lock() = Some((busy_lease, (in_tell_tx, leave_tell_rx)));
        let (release_shard1, shard1_handle) = hold_shard(&store, 1);
        for _ in 0..MemoryStore::HANDOVER {
            store.hand(&Hand::new(other_gateway), dummy_lease, CLIENT_GONE);
        }
        assert_eq!(ask(&store, gateway, req_fp(104), u64::MAX), Err(()));
        assert!(store.abandon_pending(gateway, &id_bytes(104)));
        assert_eq!(deferred_counts(), [0, 0]);
        wait_at_gate((release_shard1, in_tell_rx));
        assert_eq!(
            ask(&store, gateway, req_fp(104), u64::MAX),
            Err(()),
            "re-ask during in-flight tell_abandoned stays deferred"
        );
        assert_eq!(ask(&store, gateway, req_fp(202), u64::MAX), Err(()));
        assert_eq!(
            (
                store.abandon_pending(gateway, &id_bytes(104)),
                store.abandon_pending(gateway, &id_bytes(202)),
                store.abandon_pending(gateway, &id_bytes(999)),
            ),
            (true, true, false)
        );
        release_handle((leave_tell_tx, shard1_handle));
        assert_eq!(
            (
                MemoryStore::get(&store, gateway, busy_lease).is_none(),
                MemoryStore::get(&store, gateway, second_busy_lease).is_none(),
                store.abandon_pending(gateway, &id_bytes(104)),
                store.abandon_pending(gateway, &id_bytes(202)),
            ),
            (true, true, false, false)
        );
        assert_eq!(ask(&store, gateway, req_fp(104), u64::MAX), Ok(Some(false)));
        assert_eq!(deferred_counts(), [0, 2]);
        assert_eq!(
            notified.lock().last().copied(),
            Some((second_busy_lease, slot(1)))
        );

        let locked_file = lock_file_during_issue(&store, 2, gateway, req_fp(105), now);
        let while_locked = ask(&store, gateway, req_fp(105), u64::MAX);
        let locked_id = release_handle(locked_file);
        assert_eq!(
            (
                while_locked,
                ask(&store, gateway, req_fp(105), u64::MAX),
                deferred_counts(),
            ),
            (Err(()), Ok(Some(false)), [0, 3])
        );
        assert!(MemoryStore::get(&store, gateway, locked_id).is_none());
        assert_eq!(notified.lock().last().copied(), Some((locked_id, slot(2))));

        let barrier = Arc::new(Barrier::new(2));
        for (idx, generation) in (0_u64..8).map(|offset| (offset, 1)).chain([(8, 2)]) {
            let req = req_fp(300 + idx);
            let _dup = issue(1, req, 1);
            let lease_id = issue(2, req, generation);
            let shard1 = hold_shard(&store, 1);
            let shard2 = hold_shard(&store, 2);
            assert_eq!(ask(&store, gateway, req, 1), Err(()));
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
                generation > 1
            );
        }
        assert_eq!(deferred_counts(), [0, 11]);
    }

    #[test]
    fn drain_abandons_applies_preceding_ring_dispatch_before_detaching_batch() {
        let store = Arc::new(MemoryStore::new().with_decision_slots(4));
        let pause_on: Arc<Mutex<Option<(LeaseId, Gate)>>> = Arc::default();
        let pause_cb = Arc::clone(&pause_on);
        store.tell_through(move |_, _, sides, _, _| {
            let id = sides.record.lease.id;
            if let Some((_, gate)) = pause_cb.lock().take_if(|entry| entry.0 == id) {
                wait_at_gate(gate);
            }
        });
        MemoryStore::set_term(&store, 1);
        let now = store.clock_now();
        let gateway = GatewayId(9);
        let issue = |request: u64| {
            let _acting = DecisionSlot::new(1).enter();
            store
                .issue_decided(waiting_record(gateway, request, now, 1), |_| {})
                .expect("issue on shard 1")
                .id
        };
        let lease_a = issue(req_fp(10));
        let lease_b = issue(req_fp(20));

        let (in_tell_tx, in_tell_rx) = channel_gate();
        let (leave_tell_tx, leave_tell_rx) = channel_gate();
        *pause_on.lock() = Some((lease_a, (in_tell_tx, leave_tell_rx)));

        let _acting = DecisionSlot::new(0).enter();
        let (reached_tx, reached_rx) = channel_gate();
        let (release_shard1, resume_rx) = channel_gate();
        let store1 = Arc::clone(&store);
        let shard1_handle = thread::spawn(move || {
            let _acting = DecisionSlot::new(1).enter();
            let working = store1.at_work();
            wait_at_gate((reached_tx, resume_rx));
            working.apply();
        });
        reached_rx
            .recv_timeout(PATIENCE)
            .expect("shard 1 entered at_work");
        assert_eq!(ask(&store, gateway, req_fp(10), 1), Err(()));
        wait_at_gate((release_shard1, in_tell_rx));

        let hand = Hand::new(gateway);
        store.hand(&hand, lease_b, Said::Dispatched(Dispatch::default(), now));
        assert_eq!(ask(&store, gateway, req_fp(20), 1), Err(()));

        release_handle((leave_tell_tx, shard1_handle));
        assert!(MemoryStore::get(&store, gateway, lease_a).is_none());
        let survived = MemoryStore::get(&store, gateway, lease_b)
            .expect("preceding Dispatched frame in ring must apply before deferred abandon");
        assert!(matches!(survived.state, LeaseState::Dispatched { .. }));
    }

    #[test]
    fn asked_again_coalesces_and_bounds_pending_with_overflow_watermark() {
        let store = Arc::new(MemoryStore::new().with_decision_slots(4));
        MemoryStore::set_term(&store, 1);
        let now = store.clock_now();
        let gateway = GatewayId(10);
        let issue = |req: u64, gen: u64| {
            let _acting = DecisionSlot::new(1).enter();
            store
                .issue_decided(waiting_record(gateway, req_fp(req), now, gen), |_| {})
                .expect("issue on shard 1")
                .id
        };

        let mut leases = Vec::new();
        for i in 0_u64..258 {
            leases.push((i, issue(i, 1)));
        }
        let newer_gen = issue(258, 2);
        let post_overflow = issue(259, 1);

        let _acting = DecisionSlot::new(0).enter();
        let held = hold_shard(&store, 1);

        assert_eq!(ask(&store, gateway, req_fp(0), 1), Err(()));
        assert_eq!(ask(&store, gateway, req_fp(0), 3), Err(()));
        assert_eq!(
            store.files[1].abandons.0.load(Ordering::Acquire),
            1,
            "duplicate keys coalesce without growing pending count"
        );
        for i in 1_u64..256 {
            assert_eq!(ask(&store, gateway, req_fp(i), 1), Err(()));
        }
        assert_eq!(store.files[1].abandons.0.load(Ordering::Acquire), 256);

        assert_eq!(ask(&store, gateway, req_fp(256), 1), Err(()));
        assert_eq!(ask(&store, gateway, req_fp(257), 1), Err(()));
        assert_eq!(
            store.files[1].abandons.0.load(Ordering::Acquire),
            257,
            "overflow merges into one O(1) watermark"
        );
        assert_eq!(
            (
                store.abandon_pending(gateway, &id_bytes(0)),
                store.abandon_pending(gateway, &id_bytes(256)),
                store.abandon_pending(gateway, &id_bytes(259)),
                store.abandon_pending(gateway, &id_bytes(9999)),
            ),
            (true, true, false, false),
            "overflow blocks pre-overflow waiters without blocking post-overflow or unrelated asks"
        );

        release_handle(held);
        for (i, id) in leases {
            assert!(
                MemoryStore::get(&store, gateway, id).is_none(),
                "pre-overflow gen-1 lease {i} must be abandoned"
            );
        }
        assert!(
            MemoryStore::get(&store, gateway, newer_gen).is_some(),
            "newer-gen lease survives overflow sweep"
        );
        assert!(
            MemoryStore::get(&store, gateway, post_overflow).is_some(),
            "post-overflow seq lease survives overflow sweep"
        );
        assert_eq!(store.files[1].abandons.0.load(Ordering::Acquire), 0);
        assert_eq!(store.files.cross.0.load(Ordering::Acquire), 0);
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
        let newer_idle = issue(2, 501, 2);
        assert_eq!(ask(&store, gateway, 501, 1), Err(()));
        assert!(MemoryStore::get(&store, gateway, newer_idle).is_some());

        let _old_cross = issue(1, 502, 1);
        let newer_idle2 = issue(2, 502, 2);
        assert_eq!(ask(&store, gateway, 502, 1), Err(()));
        assert!(MemoryStore::get(&store, gateway, newer_idle2).is_some());

        let _old_own_busy = issue(0, 503, 1);
        let newer_busy = issue(2, 503, 2);
        let shard2 = hold_shard(&store, 2);
        assert_eq!(ask(&store, gateway, 503, 1), Err(()));
        release_handle(shard2);
        assert!(MemoryStore::get(&store, gateway, newer_busy).is_some());
        assert_eq!(deferred_counts(), [0, 0]);

        let old_cross_busy = issue(1, 504, 1);
        let shard2 = hold_shard(&store, 2);
        assert_eq!(
            ask(&store, gateway, 504, 1),
            Ok(Some(true)),
            "unrelated busy shard 2 without waiter for 504 is skipped"
        );
        release_handle(shard2);
        assert!(MemoryStore::get(&store, gateway, old_cross_busy).is_none());
        assert_eq!(deferred_counts(), [0, 0]);
    }

    #[test]
    fn asked_again_concurrent_drain_never_underflows_count() {
        const PRODUCERS: usize = 3;
        const ROUNDS: usize = 400;
        const PRE_ISSUED: usize = 320;
        let max_count = MemoryStore::MAX_PENDING_ABANDONS + 1;

        let store = Arc::new(MemoryStore::new().with_decision_slots(4));
        MemoryStore::set_term(&store, 1);
        let now = store.clock_now();
        let gateway = GatewayId(12);
        let pre_issued: Vec<LeaseId> = {
            let _acting = DecisionSlot::new(1).enter();
            (0..PRE_ISSUED)
                .map(|offset| {
                    store
                        .issue_decided(waiting_record(gateway, offset as u64, now, 1), |_| {})
                        .expect("issue waiting lease on shard 1")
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
                    let count = store.files[1].abandons.0.load(Ordering::Acquire);
                    assert!(count <= max_count * 2, "underflowed count={count}");
                }
            })
        };

        let observer = {
            let (store, done, start) = (Arc::clone(&store), Arc::clone(&done), Arc::clone(&start));
            thread::spawn(move || {
                start.wait();
                while !done.load(Ordering::Acquire) {
                    let count = store.files[1].abandons.0.load(Ordering::Acquire);
                    assert!(count <= max_count * 2, "underflowed count={count}");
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
                        let req = ((producer_idx * ROUNDS + round) % PRE_ISSUED) as u64;
                        let _ = ask(&store, gateway, req, u64::MAX);
                    }
                })
            })
            .collect();

        for producer in producers {
            producer.join().expect("join producer");
        }
        done.store(true, Ordering::Release);
        drainer.join().expect("join drainer");
        observer.join().expect("join observer");

        for shard in 0_u8..4 {
            let _acting = DecisionSlot::new(shard).enter();
            drop(store.at_work());
        }
        for shard in 0..4 {
            assert_eq!(store.files[shard].abandons.0.load(Ordering::Acquire), 0);
        }
        assert_eq!(store.files.cross.0.load(Ordering::Acquire), 0);
        for lease_id in pre_issued {
            assert!(MemoryStore::get(&store, gateway, lease_id).is_none());
        }
    }

    #[test]
    fn scan_drains_stranded_pending_abandon_on_idle_shard_before_refusing_retry() {
        let store = Arc::new(MemoryStore::new().with_decision_slots(4));
        let deferred = Arc::new([AtomicU64::new(0), AtomicU64::new(0)]);
        let deferred_cb = Arc::clone(&deferred);
        store.count_asked_again(move |ended| {
            deferred_cb[usize::from(ended)].fetch_add(1, Ordering::Relaxed);
        });
        let deferred_counts = || [0, 1].map(|idx| deferred[idx].load(Ordering::Relaxed));

        MemoryStore::set_term(&store, 1);
        let now = store.clock_now();
        let gateway = GatewayId(13);
        let mut watcher = {
            let _slot2 = DecisionSlot::new(2).enter();
            let _anchor = store
                .issue_decided(waiting_record(gateway, req_fp(699), now, 1), |_| {})
                .expect("keep shard 2 watched");
            let mut w = store.at_work();
            assert_eq!(w.look(), crate::store::LookOutcome::Quiet);
            w
        };
        let _acting = DecisionSlot::new(0).enter();

        let locked = lock_file_during_issue(&store, 2, gateway, req_fp(700), now);
        assert_eq!(ask(&store, gateway, req_fp(700), 1), Err(()));
        let lease_id = release_handle(locked);

        let hand = Hand::new(gateway);
        store.hand(&hand, lease_id, CLIENT_GONE);
        let mut marks = Vec::new();
        assert!(store.applied_through(&mut marks));
        assert!(MemoryStore::oldest(&store.files[2], (gateway, req_fp(700))).is_none());
        assert_eq!(store.files[2].abandons.0.load(Ordering::Acquire), 1);

        assert_eq!(
            ask(&store, gateway, req_fp(700), 1),
            Ok(Some(false)),
            "retry drains stranded pending abandon on idle shard instead of livelocking"
        );
        assert_eq!(store.files[2].abandons.0.load(Ordering::Acquire), 0);
        assert_eq!(store.files.cross.0.load(Ordering::Acquire), 0);
        assert_eq!(deferred_counts(), [1, 0]);
        watcher.rest();
    }

    #[test]
    fn overflow_sweep_blocks_concurrent_request_and_retry_during_in_flight_tell_abandoned() {
        let store = Arc::new(MemoryStore::new().with_decision_slots(4));
        let pause_on: Arc<Mutex<Option<(LeaseId, Gate)>>> = Arc::default();
        let pause_cb = Arc::clone(&pause_on);
        store.tell_through(move |_, _, sides, _, _| {
            let id = sides.record.lease.id;
            if let Some((_, gate)) = pause_cb.lock().take_if(|entry| entry.0 == id) {
                wait_at_gate(gate);
            }
        });
        MemoryStore::set_term(&store, 1);
        let now = store.clock_now();
        let gateway = GatewayId(14);
        let issue = |req: u64| {
            let _acting = DecisionSlot::new(1).enter();
            store
                .issue_decided(waiting_record(gateway, req_fp(req), now, 1), |_| {})
                .expect("issue on shard 1")
                .id
        };
        for i in 0_u64..256 {
            let _ = issue(i);
        }
        let overflow_lease = issue(256);

        let (in_tell_tx, in_tell_rx) = channel_gate();
        let (leave_tell_tx, leave_tell_rx) = channel_gate();
        *pause_on.lock() = Some((overflow_lease, (in_tell_tx, leave_tell_rx)));

        let _acting = DecisionSlot::new(0).enter();
        let (release_shard1, shard1_handle) = hold_shard(&store, 1);
        for i in 0_u64..256 {
            assert_eq!(ask(&store, gateway, req_fp(i), 1), Err(()));
        }
        assert_eq!(ask(&store, gateway, req_fp(256), 1), Err(()));
        wait_at_gate((release_shard1, in_tell_rx));

        assert!(MemoryStore::oldest(&store.files[1], (gateway, req_fp(256))).is_none());
        assert!(
            store.abandon_pending(gateway, &id_bytes(256)),
            "concurrent request must see in-flight overflow tell_abandoned"
        );
        assert_eq!(
            ask(&store, gateway, req_fp(256), 1),
            Err(()),
            "concurrent retry must see in-flight overflow tell_abandoned"
        );
        assert!(!store.abandon_pending(gateway, &id_bytes(9999)));

        release_handle((leave_tell_tx, shard1_handle));
        assert!(MemoryStore::get(&store, gateway, overflow_lease).is_none());
        assert!(!store.abandon_pending(gateway, &id_bytes(256)));
        assert_eq!(ask(&store, gateway, req_fp(256), 1), Ok(Some(false)));
        assert_eq!(store.files[1].abandons.0.load(Ordering::Acquire), 0);
        assert_eq!(store.files.cross.0.load(Ordering::Acquire), 0);
    }

    #[test]
    fn overflow_epoch_preserves_re_overflow_with_same_watermark_during_sweep() {
        let store = Arc::new(MemoryStore::new().with_decision_slots(4));
        let pause_on: Arc<Mutex<Option<(LeaseId, Gate)>>> = Arc::default();
        let pause_cb = Arc::clone(&pause_on);
        store.tell_through(move |_, _, sides, _, _| {
            let id = sides.record.lease.id;
            if let Some((_, gate)) = pause_cb.lock().take_if(|entry| entry.0 == id) {
                wait_at_gate(gate);
            }
        });
        MemoryStore::set_term(&store, 1);
        let now = store.clock_now();
        let gateway = GatewayId(15);

        let r_id = {
            let _slot1 = DecisionSlot::new(1).enter();
            let id = store
                .issue_decided(waiting_record(gateway, req_fp(4999), now, 1), |_| {})
                .expect("claim slot 1 id")
                .id;
            assert!(store.released(gateway, id, None, ReleaseReason::ClientGone));
            id
        };
        let mut r_rec = waiting_record(gateway, req_fp(5000), now, 1);
        r_rec.lease.id = r_id;
        r_rec.decode = Some(DecodeMark);
        let r_sides = Sides {
            record: r_rec,
            decode: Some(waiting_decode_side()),
        };
        assert_eq!(
            store.remember(r_sides, [true, false], now),
            Listed::Sent([Some(0), None])
        );

        let issue = |req: u64| {
            let _acting = DecisionSlot::new(1).enter();
            store
                .issue_decided(waiting_record(gateway, req_fp(req), now, 1), |_| {})
                .expect("issue on shard 1")
                .id
        };
        for i in 0_u64..256 {
            let _ = issue(i);
        }
        let overflow_lease = issue(256);
        for i in 1000_u64..1256 {
            let _ = issue(i);
        }

        let (in_tell_tx, in_tell_rx) = channel_gate();
        let (leave_tell_tx, leave_tell_rx) = channel_gate();
        *pause_on.lock() = Some((overflow_lease, (in_tell_tx, leave_tell_rx)));

        let _acting = DecisionSlot::new(0).enter();
        let (reached_tx, reached_rx) = channel_gate();
        let (release_shard1, resume_rx) = channel_gate();
        let store1 = Arc::clone(&store);
        let shard1_handle = thread::spawn(move || {
            let _acting = DecisionSlot::new(1).enter();
            let working = store1.at_work();
            wait_at_gate((reached_tx, resume_rx));
            working.apply();
        });
        reached_rx
            .recv_timeout(PATIENCE)
            .expect("shard 1 entered at_work");
        for i in 0_u64..256 {
            assert_eq!(ask(&store, gateway, req_fp(i), 2), Err(()));
        }
        assert_eq!(ask(&store, gateway, req_fp(256), 2), Err(()));
        wait_at_gate((release_shard1, in_tell_rx));

        let prefill_dispatch = Dispatch {
            side: Side::Prefill,
            target_index: 0,
            ..Dispatch::default()
        };
        let hand = Hand::new(gateway);
        store.hand(&hand, r_id, Said::Dispatched(prefill_dispatch, now));
        for i in 1000_u64..1256 {
            assert_eq!(ask(&store, gateway, req_fp(i), 1), Err(()));
        }
        assert_eq!(ask(&store, gateway, req_fp(5000), 1), Err(()));

        release_handle((leave_tell_tx, shard1_handle));
        let sides = store
            .sides(gateway, r_id)
            .expect("dispatched prefill remains");
        assert!(
            !sides.decode.expect("decode side").state.is_issued(),
            "re-overflow with unchanged watermark must trigger another sweep after ring apply"
        );
        assert_eq!(store.files[1].abandons.0.load(Ordering::Acquire), 0);
        assert_eq!(store.files.cross.0.load(Ordering::Acquire), 0);
    }
}
