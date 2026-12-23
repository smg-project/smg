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
            memory::UNSAID, DecodeMark, DecodeSide, GatewayId, Hand, LeaseRecord, LeaseState,
            Listed, LookOutcome, MemoryStore, PickRecord, Sides,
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

    fn ask(store: &MemoryStore, gateway: GatewayId, request: u64, max_gen: u64) -> bool {
        ask_at(store, gateway, request, max_gen, u64::MAX)
    }

    fn ask_at(
        store: &MemoryStore,
        gateway: GatewayId,
        request: u64,
        max_gen: u64,
        max_seq: u64,
    ) -> bool {
        let prev = MemoryStore::set_submit_stamp((max_gen, max_seq));
        let ok = store.asked_again(gateway, request);
        MemoryStore::set_submit_stamp(prev);
        ok
    }

    fn file_pending(store: &MemoryStore, at: usize) -> usize {
        store.files[at]
            .waiters
            .as_deref()
            .map_or(0, |w| w.pending.load(Ordering::Acquire))
    }

    fn file_has_waiter(store: &MemoryStore, at: usize, key: (GatewayId, u64)) -> bool {
        store.files[at].waiters.as_deref().is_some_and(|w| {
            let i = w.inner.lock();
            let hit = |&id| i.prefills.contains(&(key.0, id));
            i.map
                .get(&key)
                .is_some_and(|e| e.live != 0 || e.expired.iter().any(hit))
        })
    }

    fn file_prefills_len(store: &MemoryStore, at: usize) -> usize {
        store.files[at]
            .waiters
            .as_deref()
            .map_or(0, |w| w.inner.lock().prefills.len())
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
        assert!(
            ask(&store, gateway, 999, 1),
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
        assert!(
            ask(&store, gateway, 999, 1),
            "restore of another request does not force unrelated retries into Busy"
        );
        release_handle(held);

        let held2 = hold_shard(&store, 2);
        assert!(
            !ask(&store, other, 401, 1),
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
        assert!(
            ask(&store, gateway, 999, 1),
            "remembered waiting decode for another request skips busy shard"
        );
        assert!(
            !ask(&store, other, 555, 1),
            "remembered waiting decode is tracked in FileWaiters before Prefill dispatch replay"
        );
        release_handle(held2);
        assert!(
            !file_has_waiter(&store, 2, (other, 555)),
            "deferred drain settles held waiting decode before Prefill dispatch replay"
        );

        let prefill_dispatch = Dispatch {
            side: Side::Prefill,
            target_index: 0,
            ..Dispatch::default()
        };
        let hand = Hand::new(other);
        store.hand(&hand, pair_id, Said::Dispatched(prefill_dispatch, now));
        store.hand_back(hand);
        let settled = store
            .sides(other, pair_id)
            .expect("dispatched prefill remains after replay");
        assert_eq!(
            settled.decode.expect("decode side").state,
            LeaseState::Released(ReleaseReason::Expired),
            "replayed prefill keeps held decode released without needing a second ask"
        );

        let pair2_id = {
            let _slot2 = DecisionSlot::new(2).enter();
            let id = store
                .issue_decided(waiting_record(other, 404, now, 1), |_| {})
                .expect("claim second pair id on slot 2")
                .id;
            assert!(store.released(other, id, None, ReleaseReason::ClientGone));
            id
        };
        let mut pair2_rec = waiting_record(other, 556, now, 1);
        pair2_rec.lease.id = pair2_id;
        pair2_rec.decode = Some(DecodeMark);
        let pair2_sides = Sides {
            record: pair2_rec,
            decode: Some(waiting_decode_side()),
        };
        assert_eq!(
            store.remember(pair2_sides, [true, false], now),
            Listed::Sent([Some(0), None])
        );
        let hand2 = Hand::new(other);
        store.hand(&hand2, pair2_id, Said::Dispatched(prefill_dispatch, now));
        store.hand_back(hand2);

        for step in 1..=6 {
            let t = now + DISPATCH_TTL * step;
            let _ = store.expire(t);
        }
        assert!(
            MemoryStore::get(&store, other, pair2_id).is_some(),
            "waits_on keeps waiting decode alive past DISPATCH_TTL while prefill is dispatched"
        );
        assert!(
            ask(&store, other, 556, 1),
            "waiting decode stays tracked across waits_on renewals far past DISPATCH_TTL"
        );
        let sides = store
            .sides(other, pair2_id)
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
        assert!(!ask(&store, gateway, req_fp(107), 1));
        assert!(MemoryStore::get(&store, gateway, newer_own_lease).is_some());
        assert_eq!(
            [
                ask(&store, gateway, req_fp(101), u64::MAX),
                ask(&store, gateway, req_fp(102), u64::MAX),
                ask(&store, gateway, req_fp(103), u64::MAX),
                ask(&store, gateway, req_fp(999), u64::MAX),
            ],
            [true, true, true, true]
        );
        assert_eq!(deferred_counts(), [3, 2]);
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
        assert!(!ask(&store, gateway, req_fp(104), u64::MAX));
        assert!(store.abandon_pending(gateway, &id_bytes(104)));
        assert_eq!(deferred_counts(), [3, 2]);
        wait_at_gate((release_shard1, in_tell_rx));
        assert!(
            !ask(&store, gateway, req_fp(104), u64::MAX),
            "re-ask during in-flight tell_abandoned stays deferred"
        );
        assert!(!ask(&store, gateway, req_fp(202), u64::MAX));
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
        assert!(ask(&store, gateway, req_fp(104), u64::MAX));
        assert_eq!(deferred_counts(), [5, 4]);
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
            (false, true, [6, 5])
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
            assert!(!ask(&store, gateway, req, 1));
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
        assert_eq!(deferred_counts(), [6, 14]);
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
        assert!(!ask(&store, gateway, req_fp(10), 1));
        wait_at_gate((release_shard1, in_tell_rx));

        let hand = Hand::new(gateway);
        store.hand(&hand, lease_b, Said::Dispatched(Dispatch::default(), now));
        assert!(!ask(&store, gateway, req_fp(20), 1));

        release_handle((leave_tell_tx, shard1_handle));
        assert!(MemoryStore::get(&store, gateway, lease_a).is_none());
        let survived = MemoryStore::get(&store, gateway, lease_b)
            .expect("preceding Dispatched frame in ring must apply before deferred abandon");
        assert!(matches!(survived.state, LeaseState::Dispatched { .. }));
    }

    #[test]
    fn asked_again_coalesces_and_drains_large_batch_without_abandoning_unrelated_waiters() {
        let store = Arc::new(MemoryStore::new().with_decision_slots(4));
        MemoryStore::set_term(&store, 1);
        let now = store.clock_now();
        let gateway = GatewayId(10);
        let other_gateway = GatewayId(11);
        let issue_for = |gw: GatewayId, req: u64, gen: u64| {
            let _acting = DecisionSlot::new(1).enter();
            store
                .issue_decided(waiting_record(gw, req_fp(req), now, gen), |_| {})
                .expect("issue on shard 1")
                .id
        };

        let unrelated_other_gw = issue_for(other_gateway, 9001, 1);
        let unrelated_same_gw = issue_for(gateway, 9002, 1);
        let mut queued_leases = Vec::new();
        for i in 0_u64..256 {
            queued_leases.push((i, issue_for(gateway, i, 1)));
        }
        let overflow_a = issue_for(gateway, 256, 1);
        let overflow_b = issue_for(gateway, 257, 1);
        let newer_gen = issue_for(gateway, 258, 2);

        let _acting = DecisionSlot::new(0).enter();
        let held = hold_shard(&store, 1);

        assert!(!ask(&store, gateway, req_fp(0), 1));
        assert!(!ask(&store, gateway, req_fp(0), 3));
        assert_eq!(
            file_pending(&store, 1),
            1,
            "duplicate keys coalesce without growing pending count"
        );
        for i in 1_u64..256 {
            assert!(!ask(&store, gateway, req_fp(i), 1));
        }
        assert_eq!(file_pending(&store, 1), 256);

        assert!(!ask(&store, gateway, req_fp(256), 1));
        assert!(!ask(&store, gateway, req_fp(256), 3));
        assert!(!ask(&store, gateway, req_fp(257), 1));
        assert_eq!(file_pending(&store, 1), 258);
        assert_eq!(
            (
                store.abandon_pending(gateway, &id_bytes(0)),
                store.abandon_pending(gateway, &id_bytes(256)),
                store.abandon_pending(gateway, &id_bytes(257)),
                store.abandon_pending(other_gateway, &id_bytes(9001)),
                store.abandon_pending(gateway, &id_bytes(9002)),
            ),
            (true, true, true, false, false),
            "queued and overflowed waiter obligations both report pending"
        );

        let hand = Hand::new(gateway);
        store.hand(
            &hand,
            overflow_b,
            Said::Dispatched(Dispatch::default(), now),
        );
        release_handle(held);
        for (i, id) in queued_leases {
            assert!(
                MemoryStore::get(&store, gateway, id).is_none(),
                "queued gen-1 lease {i} must be abandoned"
            );
        }
        assert!(
            MemoryStore::get(&store, other_gateway, unrelated_other_gw).is_some(),
            "unrelated waiting lease from another gateway must survive overflow"
        );
        assert!(
            MemoryStore::get(&store, gateway, unrelated_same_gw).is_some(),
            "unrelated waiting lease from the same gateway must survive overflow"
        );
        assert!(
            MemoryStore::get(&store, gateway, overflow_a).is_none(),
            "overflowed waiting lease is abandoned on drain without needing again re-sent"
        );
        let survived_b = MemoryStore::get(&store, gateway, overflow_b)
            .expect("ring Dispatched applies before overflowed abandon");
        assert!(matches!(survived_b.state, LeaseState::Dispatched { .. }));
        assert!(MemoryStore::get(&store, gateway, newer_gen).is_some());
        assert_eq!(file_pending(&store, 1), 0);
        assert_eq!(store.files.cross.pending.load(Ordering::Acquire), 0);
        assert!(!store.abandon_pending(gateway, &id_bytes(256)));
        assert!(!store.abandon_pending(gateway, &id_bytes(257)));
        assert!(MemoryStore::get(&store, other_gateway, unrelated_other_gw).is_some());
        assert!(MemoryStore::get(&store, gateway, unrelated_same_gw).is_some());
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
        assert!(!ask(&store, gateway, 501, 1));
        assert!(MemoryStore::get(&store, gateway, newer_idle).is_some());

        let _old_cross = issue(1, 502, 1);
        let newer_idle2 = issue(2, 502, 2);
        assert!(!ask(&store, gateway, 502, 1));
        assert!(MemoryStore::get(&store, gateway, newer_idle2).is_some());

        let _old_own_busy = issue(0, 503, 1);
        let newer_busy = issue(2, 503, 2);
        let shard2 = hold_shard(&store, 2);
        assert!(!ask(&store, gateway, 503, 1));
        release_handle(shard2);
        assert!(MemoryStore::get(&store, gateway, newer_busy).is_some());
        assert_eq!(deferred_counts(), [0, 3]);

        let newer_only_busy = issue(2, 505, 2);
        let shard2 = hold_shard(&store, 2);
        assert!(!ask(&store, gateway, 505, 1));
        release_handle(shard2);
        assert!(MemoryStore::get(&store, gateway, newer_only_busy).is_some());
        assert_eq!(deferred_counts(), [1, 3]);

        let old_cross_busy = issue(1, 504, 1);
        let shard2 = hold_shard(&store, 2);
        assert!(
            ask(&store, gateway, 504, 1),
            "unrelated busy shard 2 without waiter for 504 is skipped"
        );
        release_handle(shard2);
        assert!(MemoryStore::get(&store, gateway, old_cross_busy).is_none());
        assert_eq!(deferred_counts(), [1, 4]);
    }

    #[test]
    fn asked_again_concurrent_drain_never_underflows_count() {
        const PRODUCERS: usize = 3;
        const ROUNDS: usize = 400;
        const PRE_ISSUED: usize = 320;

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
                    let count = file_pending(&store, 1);
                    assert!(count <= PRE_ISSUED + 1, "underflowed count={count}");
                }
            })
        };

        let observer = {
            let (store, done, start) = (Arc::clone(&store), Arc::clone(&done), Arc::clone(&start));
            thread::spawn(move || {
                start.wait();
                while !done.load(Ordering::Acquire) {
                    let count = file_pending(&store, 1);
                    assert!(count <= PRE_ISSUED + 1, "underflowed count={count}");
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
            assert_eq!(file_pending(&store, shard), 0);
        }
        assert_eq!(store.files.cross.pending.load(Ordering::Acquire), 0);
        let _acting = DecisionSlot::new(0).enter();
        for offset in 0..PRE_ISSUED {
            assert!(ask(&store, gateway, offset as u64, u64::MAX));
        }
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
            assert_eq!(w.look(), LookOutcome::Quiet);
            w
        };
        let _acting = DecisionSlot::new(0).enter();

        let locked = lock_file_during_issue(&store, 2, gateway, req_fp(700), now);
        assert!(!ask(&store, gateway, req_fp(700), 1));
        let lease_id = release_handle(locked);

        let hand = Hand::new(gateway);
        store.hand(&hand, lease_id, CLIENT_GONE);
        let mut marks = Vec::new();
        assert!(store.applied_through(&mut marks));
        assert!(!file_has_waiter(&store, 2, (gateway, req_fp(700))));
        assert_eq!(file_pending(&store, 2), 1);

        assert!(
            ask(&store, gateway, req_fp(700), 1),
            "retry drains stranded pending abandon on idle shard instead of livelocking"
        );
        assert_eq!(file_pending(&store, 2), 0);
        assert_eq!(store.files.cross.pending.load(Ordering::Acquire), 0);
        assert_eq!(deferred_counts(), [2, 0]);
        watcher.rest();
    }

    #[test]
    fn drain_abandons_is_unwind_safe_and_drains_remaining_items_without_looping() {
        let store = Arc::new(MemoryStore::new().with_decision_slots(4));
        let panic_next = Arc::new(AtomicBool::new(true));
        let panicked_id: Arc<Mutex<Option<LeaseId>>> = Arc::default();
        let (panic_cb, panicked_cb) = (Arc::clone(&panic_next), Arc::clone(&panicked_id));
        store.tell_through(move |_, _, sides, _, _| {
            if panic_cb.swap(false, Ordering::AcqRel) {
                *panicked_cb.lock() = Some(sides.record.lease.id);
                panic!("simulated notifier unwind during drain_abandons");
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
        let lease_a = issue(800);
        let lease_b = issue(801);

        let _acting = DecisionSlot::new(0).enter();
        let (reached_tx, reached_rx) = channel_gate();
        let (resume_tx, resume_rx) = channel_gate();
        let store1 = Arc::clone(&store);
        let panicked_check = Arc::clone(&panicked_id);
        let shard1_handle = thread::spawn(move || {
            let _acting = DecisionSlot::new(1).enter();
            let working = store1.at_work();
            wait_at_gate((reached_tx, resume_rx));
            let first = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                working.apply();
            }));
            assert!(first.is_err(), "notifier panic unwinds out of first apply");
            assert_eq!(file_pending(&store1, 1), 1);
            assert_eq!(store1.files.cross.pending.load(Ordering::Acquire), 1);
            let panicked_req = if *panicked_check.lock() == Some(lease_a) {
                800
            } else {
                801
            };
            assert!(!store1.abandon_pending(gateway, &id_bytes(panicked_req)));
            working.apply();
        });
        reached_rx
            .recv_timeout(PATIENCE)
            .expect("shard 1 entered at_work");

        assert!(!ask(&store, gateway, req_fp(800), 1));
        assert!(!ask(&store, gateway, req_fp(801), 1));
        assert_eq!(file_pending(&store, 1), 2);
        assert_eq!(store.files.cross.pending.load(Ordering::Acquire), 2);

        release_handle((resume_tx, shard1_handle));
        assert_eq!(file_pending(&store, 1), 0);
        assert_eq!(store.files.cross.pending.load(Ordering::Acquire), 0);
        assert!(!store.abandon_pending(gateway, &id_bytes(800)));
        assert!(!store.abandon_pending(gateway, &id_bytes(801)));
        assert!(MemoryStore::get(&store, gateway, lease_a).is_none());
        assert!(MemoryStore::get(&store, gateway, lease_b).is_none());

        let solo = issue(802);
        panic_next.store(true, Ordering::Release);
        let (reached_tx, reached_rx) = channel_gate();
        let (resume_tx, resume_rx) = channel_gate();
        let store1 = Arc::clone(&store);
        let shard1_handle = thread::spawn(move || {
            let _acting = DecisionSlot::new(1).enter();
            let working = store1.at_work();
            wait_at_gate((reached_tx, resume_rx));
            let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                working.apply();
            }));
            assert!(unwound.is_err());
            assert_eq!(file_pending(&store1, 1), 0);
            assert_eq!(store1.files.cross.pending.load(Ordering::Acquire), 0);
            working.apply();
        });
        reached_rx
            .recv_timeout(PATIENCE)
            .expect("shard 1 entered at_work");
        assert!(!ask(&store, gateway, req_fp(802), 1));
        release_handle((resume_tx, shard1_handle));
        assert_eq!(file_pending(&store, 1), 0);
        assert_eq!(store.files.cross.pending.load(Ordering::Acquire), 0);
        assert!(MemoryStore::get(&store, gateway, solo).is_none());
    }

    #[test]
    fn asked_again_fences_same_gen_by_submit_seq_and_schedules_busy_cleanup_despite_newer_lease() {
        let store = Arc::new(MemoryStore::new().with_decision_slots(4));
        let deferred = Arc::new([AtomicU64::new(0), AtomicU64::new(0)]);
        let deferred_cb = Arc::clone(&deferred);
        store.count_asked_again(move |ended| {
            deferred_cb[usize::from(ended)].fetch_add(1, Ordering::Relaxed);
        });
        let deferred_counts = || [0, 1].map(|idx| deferred[idx].load(Ordering::Relaxed));

        MemoryStore::set_term(&store, 1);
        let now = store.clock_now();
        let gateway = GatewayId(15);
        let issue_seq = |shard: u8, req: u64, gen: u64, seq: u64| {
            let _acting = DecisionSlot::new(shard).enter();
            let prev = MemoryStore::set_submit_stamp((gen, seq));
            let id = store
                .issue_decided(waiting_record(gateway, req_fp(req), now, gen), |_| {})
                .expect("issue waiting lease")
                .id;
            MemoryStore::set_submit_stamp(prev);
            id
        };
        let _acting = DecisionSlot::new(0).enter();

        let older_seq = issue_seq(1, 901, 1, 10);
        let newer_same_gen = issue_seq(2, 901, 1, 30);
        assert!(!ask_at(&store, gateway, req_fp(901), 1, 20));
        assert!(MemoryStore::get(&store, gateway, older_seq).is_none());
        assert!(MemoryStore::get(&store, gateway, newer_same_gen).is_some());
        assert_eq!(deferred_counts(), [0, 1]);

        let shard2 = hold_shard(&store, 2);
        assert!(!ask_at(&store, gateway, req_fp(901), 1, 20));
        release_handle(shard2);
        assert!(MemoryStore::get(&store, gateway, newer_same_gen).is_some());
        assert_eq!(deferred_counts(), [1, 1]);
        assert!(ask_at(&store, gateway, req_fp(901), 1, 31));
        assert!(MemoryStore::get(&store, gateway, newer_same_gen).is_none());
        assert_eq!(deferred_counts(), [1, 2]);

        let busy_older = issue_seq(1, 902, 1, 10);
        let idle_newer = issue_seq(2, 902, 2, 10);
        let shard1 = hold_shard(&store, 1);
        assert!(!ask_at(&store, gateway, req_fp(902), 1, 20));
        assert!(store.abandon_pending(gateway, &id_bytes(902)));
        assert!(MemoryStore::get(&store, gateway, idle_newer).is_some());
        release_handle(shard1);
        assert!(MemoryStore::get(&store, gateway, busy_older).is_none());
        assert!(MemoryStore::get(&store, gateway, idle_newer).is_some());
        assert_eq!(deferred_counts(), [1, 3]);

        let own_newer = issue_seq(0, 903, 2, 10);
        let busy_foreign_older = issue_seq(1, 903, 1, 10);
        let shard1 = hold_shard(&store, 1);
        assert!(!ask_at(&store, gateway, req_fp(903), 1, 20));
        assert!(store.abandon_pending(gateway, &id_bytes(903)));
        release_handle(shard1);
        assert!(MemoryStore::get(&store, gateway, own_newer).is_some());
        assert!(MemoryStore::get(&store, gateway, busy_foreign_older).is_none());
        assert_eq!(deferred_counts(), [1, 4]);
    }

    #[test]
    fn asked_again_catches_late_prefill_dispatch_in_foreign_ring_for_expired_pair() {
        let store = Arc::new(MemoryStore::new().with_decision_slots(4));
        MemoryStore::set_term(&store, 1);
        let now = store.clock_now();
        let gateway = GatewayId(16);
        let issue_pair = |shard: u8, req: u64, seq: u64| {
            let _acting = DecisionSlot::new(shard).enter();
            let prev = MemoryStore::set_submit_stamp((1, seq));
            let mut rec = waiting_record(gateway, req_fp(req), now, 1);
            rec.decode = Some(DecodeMark);
            let id = store
                .issue_decided_pair(rec, waiting_decode_side(), UNSAID, |_| {})
                .expect("issue waiting pair")
                .id;
            MemoryStore::set_submit_stamp(prev);
            id
        };
        let prefill_dispatch = Dispatch {
            side: Side::Prefill,
            target_index: 0,
            ..Dispatch::default()
        };
        let _acting = DecisionSlot::new(0).enter();

        let busy_pair = issue_pair(1, 910, 10);
        let idle_pair = issue_pair(2, 911, 10);
        let protected_pair = issue_pair(1, 912, 20);
        assert_eq!(store.expire(now + DISPATCH_TTL).len(), 3);

        let shard1 = hold_shard(&store, 1);
        assert!(
            ask_at(&store, gateway, req_fp(910), 1, 11),
            "expired pair with empty foreign ring does not cause spurious Busy"
        );
        let hand = Hand::new(gateway);
        store.hand(&hand, protected_pair, CLIENT_GONE);
        assert!(
            ask_at(&store, gateway, req_fp(910), 1, 11),
            "unrelated Released frame in foreign ring does not cause spurious Busy"
        );
        store.hand(
            &hand,
            protected_pair,
            Said::Dispatched(prefill_dispatch, now + DISPATCH_TTL),
        );
        assert!(
            ask_at(&store, gateway, req_fp(910), 1, 11),
            "unrelated Prefill dispatch for another pair does not cause spurious Busy"
        );
        store.hand(
            &hand,
            busy_pair,
            Said::Dispatched(prefill_dispatch, now + DISPATCH_TTL),
        );
        assert!(
            !ask_at(&store, gateway, req_fp(910), 1, 11),
            "late prefill dispatch in busy foreign ring defers cleanup instead of missing"
        );
        release_handle(shard1);
        assert_eq!(file_prefills_len(&store, 1), 0);
        let sides = store
            .sides(gateway, busy_pair)
            .expect("dispatched prefill survives while waiting decode is abandoned");
        assert!(matches!(sides.record.state, LeaseState::Dispatched { .. }));
        assert!(!sides.decode.expect("decode side").state.is_issued());

        let mut watcher = {
            let _slot2 = DecisionSlot::new(2).enter();
            let _anchor = store
                .issue_decided(waiting_record(gateway, req_fp(999), now, 1), |_| {})
                .expect("anchor shard 2 watch");
            let mut w = store.at_work();
            assert_eq!(w.look(), LookOutcome::Quiet);
            w
        };
        store.hand(
            &hand,
            idle_pair,
            Said::Dispatched(prefill_dispatch, now + DISPATCH_TTL),
        );
        assert!(
            ask_at(&store, gateway, req_fp(911), 1, 11),
            "late prefill dispatch in watched idle foreign ring is applied and abandoned at once"
        );
        let idle_sides = store
            .sides(gateway, idle_pair)
            .expect("dispatched prefill remains on idle shard");
        assert!(!idle_sides.decode.expect("decode side").state.is_issued());
        watcher.rest();

        let kept_pair = issue_pair(1, 913, 20);
        let _ = store.expire(now + DISPATCH_TTL * 2);
        assert!(MemoryStore::get(&store, gateway, kept_pair).is_none());
        let mut held_rec = waiting_record(gateway, req_fp(913), now, 1);
        held_rec.lease.id = kept_pair;
        held_rec.decode = Some(DecodeMark);
        let held_sides = Sides {
            record: held_rec,
            decode: Some(waiting_decode_side()),
        };
        assert_eq!(
            store.remember(held_sides, [true, false], now + DISPATCH_TTL * 2),
            Listed::Sent([Some(0), None])
        );
        assert!(
            !ask_at(&store, gateway, req_fp(913), 1, 5),
            "older-seq retry protects held waiting decode after remember refresh"
        );
        let shard1 = hold_shard(&store, 1);
        store.hand(
            &hand,
            kept_pair,
            Said::Dispatched(prefill_dispatch, now + DISPATCH_TTL * 2),
        );
        assert!(!ask_at(&store, gateway, req_fp(913), 1, 5));
        release_handle(shard1);
        let kept_sides = store
            .sides(gateway, kept_pair)
            .expect("reactivated pair survives older-seq retry after hold refresh");
        assert!(kept_sides.decode.expect("decode side").state.is_issued());
        assert!(ask_at(&store, gateway, req_fp(913), 1, 25));
        assert!(!store
            .sides(gateway, kept_pair)
            .expect("dispatched prefill remains")
            .decode
            .expect("decode side")
            .state
            .is_issued());
    }

    #[test]
    fn submit_stamp_is_strictly_monotonic_across_concurrent_policy_updates() {
        let store = Arc::new(MemoryStore::new().with_decision_slots(4));
        MemoryStore::set_term(&store, 1);
        store.apply(preset_spec("round_robin", 1)).expect("gen 1");

        let start = Arc::new(Barrier::new(5));
        let done = Arc::new(AtomicBool::new(false));
        let readers: Vec<_> = (0..4)
            .map(|_| {
                let (store, start, done) =
                    (Arc::clone(&store), Arc::clone(&start), Arc::clone(&done));
                thread::spawn(move || {
                    let mut out = Vec::with_capacity(4_000);
                    start.wait();
                    while !done.load(Ordering::Acquire) || out.len() < 1_000 {
                        out.push(store.submit_stamp());
                    }
                    out
                })
            })
            .collect();

        let writer = {
            let (store, start, done) = (Arc::clone(&store), Arc::clone(&start), Arc::clone(&done));
            thread::spawn(move || {
                start.wait();
                for gen in 2_u64..=48 {
                    store
                        .apply(preset_spec("round_robin", gen))
                        .expect("apply gen");
                }
                done.store(true, Ordering::Release);
            })
        };

        writer.join().expect("join writer");
        let mut all = Vec::new();
        for reader in readers {
            all.extend(reader.join().expect("join reader"));
        }
        all.sort_by_key(|&(_, seq)| seq);
        for pair in all.windows(2) {
            let ((g1, s1), (g2, s2)) = (pair[0], pair[1]);
            assert!(s1 < s2, "duplicate seq {s1}");
            assert!(
                g1 <= g2,
                "non-monotonic stamp pair ({g1}, {s1}) before ({g2}, {s2})"
            );
        }
    }

    #[test]
    fn abandon_due_transfers_waiter_without_gap_and_prefill_guard_cleans_on_unwind() {
        let store = Arc::new(MemoryStore::new().with_decision_slots(4));
        let panic_next = Arc::new(AtomicBool::new(false));
        let panic_cb = Arc::clone(&panic_next);
        store.tell_through(move |_, _, _, _, _| {
            assert!(
                !panic_cb.swap(false, Ordering::AcqRel),
                "simulated unwind during prefill replay"
            );
        });
        MemoryStore::set_term(&store, 1);
        let now = store.clock_now();
        let gateway = GatewayId(17);
        let prefill_dispatch = Dispatch {
            side: Side::Prefill,
            target_index: 0,
            ..Dispatch::default()
        };

        let pair_id = {
            let _slot1 = DecisionSlot::new(1).enter();
            let mut rec = waiting_record(gateway, req_fp(920), now, 1);
            rec.decode = Some(DecodeMark);
            store
                .issue_decided_pair(rec, waiting_decode_side(), UNSAID, |_| {})
                .expect("issue pair")
                .id
        };
        assert_eq!(store.expire(now + DISPATCH_TTL).len(), 1);

        let hand = Hand::new(gateway);
        let (reached_tx, reached_rx) = channel_gate();
        let (resume_tx, resume_rx) = channel_gate();
        let store1 = Arc::clone(&store);
        let shard1 = thread::spawn(move || {
            let _slot1 = DecisionSlot::new(1).enter();
            let working = store1.at_work();
            wait_at_gate((reached_tx, resume_rx));
            let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                working.apply();
            }));
            assert!(unwound.is_err());
        });
        reached_rx
            .recv_timeout(PATIENCE)
            .expect("shard 1 entered at_work");
        panic_next.store(true, Ordering::Release);
        store.hand(
            &hand,
            pair_id,
            Said::Dispatched(prefill_dispatch, now + DISPATCH_TTL),
        );
        assert_eq!(file_prefills_len(&store, 1), 1);
        release_handle((resume_tx, shard1));
        assert_eq!(
            file_prefills_len(&store, 1),
            0,
            "PrefillGuard must remove key even if notifier panics"
        );

        for offset in 0_u64..32 {
            let req = req_fp(921 + offset);
            let pair2 = {
                let _slot1 = DecisionSlot::new(1).enter();
                let mut rec = waiting_record(gateway, req, now, 1);
                rec.decode = Some(DecodeMark);
                store
                    .issue_decided_pair(rec, waiting_decode_side(), UNSAID, |_| {})
                    .expect("issue pair2")
                    .id
            };
            let mut turn = store.files[1].take();
            let written = store.files[1].shown.hands.write((
                gateway,
                pair2,
                super::Entry::Said(Said::Dispatched(prefill_dispatch, now + DISPATCH_TTL)),
            ));
            assert!(written.is_ok());
            store.files[1]
                .waiters
                .as_deref()
                .expect("waiters")
                .inner
                .lock()
                .prefills
                .push((gateway, pair2));
            let done = Arc::new(AtomicBool::new(false));
            let d2 = Arc::clone(&done);
            let s2 = Arc::clone(&store);
            let h = thread::spawn(move || {
                while !d2.load(Ordering::Acquire) {
                    assert!(
                        file_has_waiter(&s2, 1, (gateway, req)),
                        "abandon_due must never expose an empty waiter gap before keep"
                    );
                }
            });
            let mut steps = 1;
            assert!(turn.end_due(now + DISPATCH_TTL, &mut steps).is_some());
            assert!(file_has_waiter(&store, 1, (gateway, req)));
            done.store(true, Ordering::Release);
            h.join().expect("join observer");
            assert!(store.applied(1, &mut turn));
            drop(turn);
            assert_eq!(file_prefills_len(&store, 1), 0);
        }
    }
}
