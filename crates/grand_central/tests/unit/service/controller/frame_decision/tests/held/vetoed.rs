use std::time::{Duration, Instant};

use smg_worker::worker::WorkerStatus as ObjectStatus;

use super::*;
use crate::{
    service::{
        controller::{
            gateways::{tests::PATIENT, Gateways, SessionPlace, Vetoed},
            session::GRACE_PERIOD,
        },
        elector::{Elector, TickOutcome},
        proto::{completed::Class, gateway_veto::Kind},
    },
    store::MembershipChange,
};

const BREAKER: i32 = Kind::Breaker as i32;
const LIVENESS: i32 = Kind::Liveness as i32;
const THIRD: GatewayId = GatewayId(13);
const MINUTE: Duration = Duration::from_secs(60);
const FIVE_S: Duration = Duration::from_secs(5);
const FIFTEEN_S: Duration = Duration::from_secs(15);
const MS: Duration = Duration::from_millis(1);

struct VetoBed {
    store: Arc<MemoryStore>,
    objects: Arc<Objects<Members>>,
    gateways: Arc<Gateways>,
    _elector: Elector,
    workers: Vec<WorkerId>,
    t0: Instant,
}

fn long_spec(generation: u64, load_limits: serde_json::Value) -> AppliedSpec {
    let mut document = PolicySpec::preset("round_robin").expect("round_robin preset");
    document.generation = generation;
    let written = serde_json::json!({
        "share": 1.0,
        "load_limits": load_limits,
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 60_000 }],
        },
    });
    let admission = serde_json::from_value(written).expect("admission spec");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin().holding_requests();
    let digest = document.digest().expect("spec digests");
    AppliedSpec::validate_digested(&document, digest, &catalog, &[]).expect("spec validates")
}

fn single_limit(generation: u64, limit: u32) -> AppliedSpec {
    let limits = serde_json::json!({
        "single": [{ "limit": limit, "metrics": [{ "name": "sent.requests" }] }],
    });
    long_spec(generation, limits)
}

fn pair_limit(generation: u64, limit: u32) -> AppliedSpec {
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("pair preset");
    document.generation = generation;
    let limits = serde_json::json!({
        "prefill": [{ "limit": limit, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": limit, "metrics": [{ "name": "sent.requests" }] }],
    });
    let written = serde_json::json!({
        "share": 1.0,
        "load_limits": limits,
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 60_000 }],
        },
    });
    let admission = serde_json::from_value(written).expect("pair admission spec");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin().holding_requests();
    let digest = document.digest().expect("pair spec digests");
    AppliedSpec::validate_digested(&document, digest, &catalog, &[]).expect("pair spec validates")
}

impl VetoBed {
    fn single(count: usize, limit: u32) -> Self {
        Self::with_spec(single_limit(1, limit), |store, objects| {
            (0..count).map(|i| member(store, objects, i)).collect()
        })
    }

    fn with_spec(
        spec: AppliedSpec,
        build_workers: impl FnOnce(&MemoryStore, &Objects<Members>) -> Vec<WorkerId>,
    ) -> Self {
        Self::with_spec_at(spec, None, build_workers)
    }

    fn with_spec_at(
        spec: AppliedSpec,
        t0: Option<Instant>,
        build_workers: impl FnOnce(&MemoryStore, &Objects<Members>) -> Vec<WorkerId>,
    ) -> Self {
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        store.apply(spec).expect("spec applies");
        let workers = build_workers(&store, &objects);
        let t0 = t0.unwrap_or_else(Instant::now);
        let mut elector = Elector::alone("controller-0@10.0.0.7:30100", PATIENT).expect("elector");
        assert_eq!(
            elector.tick(t0).expect("take"),
            TickOutcome::Acquired { term: 1 }
        );
        MemoryStore::set_term(&store, 1);
        let gateways = Arc::new(Gateways::new(
            GRACE_PERIOD,
            64,
            elector.fence(),
            Arc::clone(&store),
        ));
        Self {
            store,
            objects,
            gateways,
            _elector: elector,
            workers,
            t0,
        }
    }

    fn welcome(&self, gateway: GatewayId, name: &str, now: Instant) -> SessionPlace {
        self.gateways
            .welcome(gateway, name, 1, now)
            .expect("welcome succeeds")
    }

    fn counted_workers(&self) -> u32 {
        let mut total = 0;
        self.store.with_snapshot(|world| {
            world
                .front()
                .admission_load_limits(|limit| total += limit.workers);
        });
        total
    }

    fn decide_single(
        &self,
        id: u8,
        gateway: GatewayId,
        ticket: Option<u64>,
        now: Instant,
    ) -> Decision {
        let request = Checked::new(frame_of(id, ticket)).expect("checked frame");
        let mut taken = taken_at(&request, gateway, (now, now), None);
        taken.term = TERM;
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let loads = Arc::new(LoadSnapshot::default());
        let decided = self.store.deciding(|world| {
            decide(
                &self.store,
                world,
                &self.objects,
                &taken,
                &mut frames,
                &loads,
                &own,
            )
        });
        decided.expect("decision").0
    }

    fn dispatch_single(
        &self,
        hand: &Hand,
        id: u8,
        gateway: GatewayId,
        ticket: Option<u64>,
        now: Instant,
    ) -> Lease {
        let request = Checked::new(frame_of(id, ticket)).expect("checked frame");
        let taken = taken_at(&request, gateway, (now, now), None);
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let loads = Arc::new(LoadSnapshot::default());
        let lease = self
            .store
            .deciding(|world| {
                let (decision, booked) = decide(
                    &self.store,
                    world,
                    &self.objects,
                    &taken,
                    &mut frames,
                    &loads,
                    &own,
                )
                .expect("decision");
                issue(
                    &self.store,
                    world,
                    &self.objects,
                    &taken,
                    1,
                    &decision,
                    booked,
                )
            })
            .expect("lease files")
            .expect("pick placed");
        lifecycle::dispatched(&self.store, hand, &a_dispatched(lease.id.0), now)
            .expect("dispatched");
        lease
    }

    fn finish(&self, hand: &Hand, lease: &Lease, class: Class) {
        let frame = proto::Completed {
            status: if class == Class::Ok { 200 } else { 502 },
            class: class.into(),
            ..a_completed(lease.id.0, lease.booked)
        };
        completed(&self.store, hand, &frame).expect("completed");
    }

    fn decide_pair_at(
        &self,
        id: u8,
        gateway: GatewayId,
        ticket: Option<u64>,
        now: Instant,
    ) -> Decision {
        let mut frame = at_prefill(id, WireModes::NONE, None);
        frame.facts.as_mut().expect("facts").priority = -100;
        frame.ticket = ticket;
        frame.holds_requests = true;
        let request = Checked::new(frame).expect("pair frame");
        let mut taken = taken_at(&request, gateway, (now, now), None);
        taken.term = TERM;
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let loads = Arc::new(LoadSnapshot::default());
        let decided = self.store.deciding(|world| {
            decide_pair(
                &self.store,
                world,
                &self.objects,
                &taken,
                &mut frames,
                &loads,
                &own,
            )
        });
        decided.expect("pair decision").0
    }

    fn dispatch_pair(
        &self,
        hand: &Hand,
        id: u8,
        gateway: GatewayId,
        now: Instant,
    ) -> (Lease, WorkerId) {
        let mut frame = at_prefill(id, WireModes::NONE, None);
        frame.facts.as_mut().expect("facts").priority = -100;
        frame.holds_requests = true;
        let request = Checked::new(frame).expect("pair frame");
        let taken = taken_at(&request, gateway, (now, now), None);
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let loads = Arc::new(LoadSnapshot::default());
        let (lease, decode_id) = self.store.deciding(|world| {
            let (decision, booked) = decide_pair(
                &self.store,
                world,
                &self.objects,
                &taken,
                &mut frames,
                &loads,
                &own,
            )
            .expect("pair decision");
            let decode_id = decision
                .pick()
                .expect("pair pick")
                .targets
                .first()
                .expect("target")
                .pair
                .expect("pair target")
                .decode_id;
            let (lease, _) = issue_pair(
                &self.store,
                world,
                &self.objects,
                &taken,
                1,
                &decision,
                booked,
            )
            .expect("pair lease files")
            .expect("pair pick placed");
            (lease, decode_id)
        });
        for side in [proto::Side::Prefill, proto::Side::Decode] {
            let mut sent = a_dispatched(lease.id.0);
            sent.side = side.into();
            lifecycle::dispatched(&self.store, hand, &sent, now).expect("pair dispatched");
        }
        (lease, decode_id)
    }
}

#[test]
fn gateway_veto_of_dead_worker_closes_controller_room_and_holds_survivor_to_limit() {
    for kind in [BREAKER, LIVENESS] {
        let bed = VetoBed::single(2, 1);
        let hand = open(&bed.store, GATEWAY);
        let seat = bed.welcome(GATEWAY, "gw-a", bed.t0);
        let first = bed.dispatch_single(&hand, 1, GATEWAY, None, bed.t0);
        let second = bed.dispatch_single(&hand, 2, GATEWAY, None, bed.t0);
        assert_ne!(first.booked, second.booked);
        assert_eq!(bed.counted_workers(), 2);

        let ticket = ticket_of(&bed.decide_single(3, GATEWAY, None, bed.t0));
        let dead = first.booked;
        let survivor = second.booked;
        assert_eq!(
            seat.veto(dead, kind, Some(bed.t0 + MINUTE), bed.t0),
            Vetoed::Shown
        );
        assert_eq!(
            bed.counted_workers(),
            1,
            "kind {kind}: dead worker excluded"
        );

        // Dead worker's in-flight request fails: its places must not wake the held ticket onto survivor.
        bed.finish(&hand, &first, Class::ConnectFailed);
        let held = bed.decide_single(3, GATEWAY, Some(ticket), bed.t0);
        assert_eq!(
            ticket_of(&held),
            ticket,
            "kind {kind}: held ticket must stay queued when dead worker's lease ends"
        );
        let arrival = bed.decide_single(4, GATEWAY, None, bed.t0);
        assert!(
            matches!(arrival, Decision::Queue(_)),
            "kind {kind}: new arrival must queue instead of oversubscribing survivor: {arrival:?}"
        );

        bed.finish(&hand, &second, Class::Ok);
        let placed = bed.decide_single(3, GATEWAY, Some(ticket), bed.t0);
        assert_eq!(
            first_picked(&placed),
            Some(survivor),
            "kind {kind}: ticket wakes once survivor frees room"
        );
    }

    // Idle worker vetoed while survivor is full immediately closes the room for the next arrival.
    let bed = VetoBed::single(2, 1);
    let hand = open(&bed.store, GATEWAY);
    let seat = bed.welcome(GATEWAY, "gw-a", bed.t0);
    let busy = bed.dispatch_single(&hand, 1, GATEWAY, None, bed.t0);
    let idle = bed
        .workers
        .iter()
        .copied()
        .find(|&w| w != busy.booked)
        .expect("second worker");
    assert_eq!(bed.counted_workers(), 2);
    assert_eq!(
        seat.veto(idle, BREAKER, Some(bed.t0 + MINUTE), bed.t0),
        Vetoed::Shown
    );
    assert_eq!(bed.counted_workers(), 1);
    let held = bed.decide_single(2, GATEWAY, None, bed.t0);
    assert!(
        matches!(held, Decision::Queue(_)),
        "idle vetoed worker leaves no phantom room for arrival: {held:?}"
    );
}

fn first_picked(decision: &Decision) -> Option<WorkerId> {
    decision.pick()?.targets.first().map(|t| t.id)
}

#[test]
fn multi_gateway_single_veto_keeps_room_open_while_all_veto_closes_and_recovery_reopens() {
    let bed = VetoBed::single(2, 1);
    let hand_a = open(&bed.store, GATEWAY);
    let hand_b = Hand::new(OTHER);
    let seat_a = bed.welcome(GATEWAY, "gw-a", bed.t0);
    let seat_b = bed.welcome(OTHER, "gw-b", bed.t0);

    let on_a = bed.dispatch_single(&hand_a, 1, GATEWAY, None, bed.t0);
    let on_b = bed.dispatch_single(&hand_b, 2, OTHER, None, bed.t0);
    let w0 = on_a.booked;
    let w1 = on_b.booked;
    assert_ne!(w0, w1);

    // Only gw-a vetoes w0 (1 of 2 present gateways): room stays open for gw-b.
    assert_eq!(
        seat_a.veto(w0, BREAKER, Some(bed.t0 + MINUTE), bed.t0),
        Vetoed::Shown
    );
    assert_eq!(bed.counted_workers(), 2);
    let ticket_b = ticket_of(&bed.decide_single(3, OTHER, None, bed.t0));
    bed.finish(&hand_a, &on_a, Class::ConnectFailed);
    let placed_b = bed.dispatch_single(&hand_b, 3, OTHER, Some(ticket_b), bed.t0);
    assert_eq!(placed_b.booked, w0, "non-vetoing gateway still uses w0");

    // Both gw-a (5s) and gw-b (15s) veto w0: room closes immediately.
    assert_eq!(
        seat_a.veto(w0, BREAKER, Some(bed.t0 + FIVE_S), bed.t0),
        Vetoed::Shown
    );
    assert_eq!(
        seat_b.veto(w0, LIVENESS, Some(bed.t0 + FIFTEEN_S), bed.t0),
        Vetoed::Shown
    );
    assert_eq!(bed.counted_workers(), 1);
    let ticket_a = ticket_of(&bed.decide_single(4, GATEWAY, None, bed.t0));
    bed.finish(&hand_b, &placed_b, Class::ConnectFailed);
    assert_eq!(
        ticket_of(&bed.decide_single(4, GATEWAY, Some(ticket_a), bed.t0)),
        ticket_a,
        "all-vetoed w0 opens no room when its lease ends"
    );

    // Clearing one gateway's veto reopens w0 immediately and wakes the waiting ticket.
    assert_eq!(seat_a.veto(w0, BREAKER, None, bed.t0 + MS), Vetoed::Shown);
    assert_eq!(bed.counted_workers(), 2);
    let placed_a = bed.dispatch_single(&hand_a, 4, GATEWAY, Some(ticket_a), bed.t0 + MS);
    assert_eq!(placed_a.booked, w0);
    bed.finish(&hand_a, &placed_a, Class::Ok);

    // Re-veto by both with 5s vs 15s: earliest expiry stays out of valid_through and reopens on sync.
    assert_eq!(
        seat_a.veto(w0, BREAKER, Some(bed.t0 + FIVE_S), bed.t0 + MS),
        Vetoed::Shown
    );
    assert_eq!(bed.counted_workers(), 1);
    bed.store.with_snapshot(|world| {
        let admitted = world.spec().engine().admitted().expect("admitted");
        assert_eq!(admitted.valid_through_for_test(), u64::MAX);
    });
    let ticket_wait = ticket_of(&bed.decide_single(5, GATEWAY, None, bed.t0 + MS));
    let at_expiry = bed.t0 + FIVE_S + MS;
    assert_eq!(bed.gateways.sweep(at_expiry), 0);
    assert_eq!(bed.counted_workers(), 2);
    let reopened = bed.decide_single(5, GATEWAY, Some(ticket_wait), at_expiry);
    assert_eq!(
        first_picked(&reopened),
        Some(w0),
        "earliest gateway veto expiry reopens w0 on sync"
    );

    // Sweep expiry also clears all-vetoed state cleanly.
    assert_eq!(
        seat_a.veto(w0, BREAKER, Some(at_expiry + FIVE_S), at_expiry),
        Vetoed::Shown
    );
    assert_eq!(bed.counted_workers(), 1);
    assert_eq!(bed.gateways.sweep(at_expiry + FIVE_S), 0);
    assert_eq!(bed.counted_workers(), 2);

    // A third gateway joining without vetoing w0 immediately reopens w0.
    assert_eq!(
        seat_a.veto(w0, BREAKER, Some(at_expiry + MINUTE), at_expiry + FIVE_S),
        Vetoed::Shown
    );
    assert_eq!(
        seat_b.veto(w0, LIVENESS, Some(at_expiry + MINUTE), at_expiry + FIVE_S),
        Vetoed::Shown
    );
    assert_eq!(bed.counted_workers(), 1);
    let seat_c = bed.welcome(THIRD, "gw-c", at_expiry + FIVE_S);
    assert_eq!(
        bed.counted_workers(),
        2,
        "new gateway without veto reopens w0"
    );

    // When the non-vetoing gateway expires past grace, remaining gateways all veto -> closes again.
    let drop_at = at_expiry + FIVE_S;
    seat_c.end(drop_at);
    assert_eq!(bed.gateways.sweep(drop_at + GRACE_PERIOD), 1);
    assert_eq!(
        bed.counted_workers(),
        1,
        "after non-vetoing gateway leaves, remaining present gateways all veto w0"
    );

    // When every gateway expires (0 present), w0 reopens cleanly.
    let leave_all = drop_at + GRACE_PERIOD;
    seat_a.end(leave_all);
    seat_b.end(leave_all);
    assert_eq!(bed.gateways.sweep(leave_all + GRACE_PERIOD), 2);
    assert_eq!(
        bed.counted_workers(),
        2,
        "zero present gateways leaves w0 open"
    );
}

#[test]
fn worker_rejoin_with_same_id_and_controller_unready_and_hello_restore_hold_invariants() {
    let bed = VetoBed::single(2, 1);
    let hand = open(&bed.store, GATEWAY);
    let seat_a = bed.welcome(GATEWAY, "gw-a", bed.t0);
    let busy = bed.dispatch_single(&hand, 1, GATEWAY, None, bed.t0);
    let w0 = bed
        .workers
        .iter()
        .copied()
        .find(|&w| w != busy.booked)
        .expect("second worker");
    let w0_idx = bed.workers.iter().position(|&w| w == w0).expect("index");

    // Veto w0, then remove and re-register the same URL/incarnation (identical WorkerId).
    assert_eq!(
        seat_a.veto(w0, BREAKER, Some(bed.t0 + MINUTE), bed.t0),
        Vetoed::Shown
    );
    assert_eq!(bed.counted_workers(), 1);
    let row = bed.objects.read_row(w0).expect("row stands");
    assert_eq!(
        bed.objects.remove(&bed.store, w0, row.revision),
        Some(MembershipChange::Removed { id: w0 })
    );
    let rejoined = member(&bed.store, &bed.objects, w0_idx);
    assert_eq!(
        rejoined, w0,
        "same URL and incarnation yields identical WorkerId"
    );
    let placed = bed.decide_single(2, GATEWAY, None, bed.t0);
    assert_eq!(
        first_picked(&placed),
        Some(w0),
        "re-joined worker must not stay excluded by pre-removal veto"
    );
    assert_eq!(bed.counted_workers(), 2);

    // Clearing a gateway veto must not reopen a worker the controller itself marked NotReady.
    assert_eq!(
        seat_a.veto(w0, BREAKER, Some(bed.t0 + MINUTE), bed.t0),
        Vetoed::Shown
    );
    assert_eq!(bed.counted_workers(), 1);
    let w0_obj = bed.objects.object_of(w0).expect("w0 object");
    w0_obj.set_status(ObjectStatus::NotReady);
    assert_eq!(seat_a.veto(w0, BREAKER, None, bed.t0), Vetoed::Shown);
    assert_eq!(
        bed.counted_workers(),
        1,
        "controller-unready worker stays excluded after gateway clears veto"
    );
    w0_obj.set_status(ObjectStatus::Ready);
    bed.store
        .with_snapshot(|world| world.applied().sweep(bed.t0));
    assert_eq!(bed.counted_workers(), 2);

    // Reconnect restore omitting w0 reopens immediately.
    assert_eq!(
        seat_a.veto(w0, BREAKER, Some(bed.t0 + MINUTE), bed.t0),
        Vetoed::Shown
    );
    assert_eq!(bed.counted_workers(), 1);
    assert_eq!(seat_a.restore(&[], bed.t0 + MS), 0);
    assert_eq!(bed.counted_workers(), 2);
}

#[test]
fn all_vetoed_survives_spec_reload_and_covers_pd_pairs_and_dp_ranks() {
    // Spec reload preserves all-vetoed exclusion into the new Admitted generation.
    let bed = VetoBed::single(2, 1);
    let hand = open(&bed.store, GATEWAY);
    let seat = bed.welcome(GATEWAY, "gw-a", bed.t0);
    let busy = bed.dispatch_single(&hand, 1, GATEWAY, None, bed.t0);
    let w0 = bed
        .workers
        .iter()
        .copied()
        .find(|&w| w != busy.booked)
        .expect("second worker");
    assert_eq!(
        seat.veto(w0, BREAKER, Some(bed.t0 + MINUTE), bed.t0),
        Vetoed::Shown
    );
    assert_eq!(bed.counted_workers(), 1);
    bed.finish(&hand, &busy, Class::Ok);

    bed.store
        .apply(single_limit(2, 1))
        .expect("generation 2 applies");
    let busy2 = bed.dispatch_single(&hand, 2, GATEWAY, None, bed.t0);
    assert_ne!(busy2.booked, w0);
    assert_eq!(bed.counted_workers(), 1, "gen 2 joins w0 already NOT_READY");
    let held = bed.decide_single(3, GATEWAY, None, bed.t0);
    assert!(
        matches!(held, Decision::Queue(_)),
        "gen 2 holds while w0 is all-vetoed: {held:?}"
    );
    assert_eq!(seat.veto(w0, BREAKER, None, bed.t0), Vetoed::Shown);
    assert_eq!(bed.counted_workers(), 2);

    // PD pair: vetoing the idle decode worker holds pair requests instead of oversubscribing survivor.
    let pair = VetoBed::with_spec(pair_limit(1, 1), |store, objects| {
        let p0 = side_member(store, objects, "p0", Role::Prefill, None);
        let p1 = side_member(store, objects, "p1", Role::Prefill, None);
        let d0 = side_member(store, objects, "d0", Role::Decode, None);
        let d1 = side_member(store, objects, "d1", Role::Decode, None);
        vec![p0, p1, d0, d1]
    });
    let pair_hand = open(&pair.store, GATEWAY);
    let pair_seat = pair.welcome(GATEWAY, "gw-a", pair.t0);
    let (_first_pair, busy_decode) = pair.dispatch_pair(&pair_hand, 1, GATEWAY, pair.t0);
    let idle_decode = if busy_decode == pair.workers[2] {
        pair.workers[3]
    } else {
        pair.workers[2]
    };
    assert_eq!(pair.counted_workers(), 4);
    assert_eq!(
        pair_seat.veto(idle_decode, BREAKER, Some(pair.t0 + MINUTE), pair.t0),
        Vetoed::Shown
    );
    assert_eq!(pair.counted_workers(), 3);
    let pair_ticket = ticket_of(&pair.decide_pair_at(2, GATEWAY, None, pair.t0));
    assert_eq!(
        pair_seat.veto(idle_decode, BREAKER, None, pair.t0),
        Vetoed::Shown
    );
    assert_eq!(pair.counted_workers(), 4);
    let placed_pair = pair.decide_pair_at(2, GATEWAY, Some(pair_ticket), pair.t0);
    assert!(
        placed_pair.pick().is_some(),
        "cleared decode veto reopens pair room: {placed_pair:?}"
    );

    // Non-zero DP rank worker: vetoing the WorkerId excludes its keyed rank and reopens on clear.
    let dp = VetoBed::with_spec(single_limit(1, 1), |store, objects| {
        let mut facts = WorkerFacts {
            key: "http://dp0:8000".to_owned(),
            engine: "http://dp0:8000".to_owned(),
            incarnation: 1,
            role: Role::Single,
            wire_modes: WireModes::HTTP,
            models: vec![BOOKED.to_owned()],
            dp_size: 2,
            dp_rank: 1,
            ..WorkerFacts::default()
        };
        let w_dp = written_ready(store, objects, facts.clone());
        facts.key = "http://dp1:8000".to_owned();
        facts.engine = facts.key.clone();
        facts.dp_size = 1;
        facts.dp_rank = 0;
        let w_plain = written_ready(store, objects, facts);
        vec![w_dp, w_plain]
    });
    let dp_hand = open(&dp.store, GATEWAY);
    let dp_seat = dp.welcome(GATEWAY, "gw-a", dp.t0);
    let _ = dp.dispatch_single(&dp_hand, 1, GATEWAY, None, dp.t0);
    assert_eq!(dp.counted_workers(), 2);
    assert_eq!(
        dp_seat.veto(dp.workers[0], BREAKER, Some(dp.t0 + MINUTE), dp.t0),
        Vetoed::Shown
    );
    assert_eq!(dp.counted_workers(), 1, "non-zero DP rank worker excluded");
    assert_eq!(
        dp_seat.veto(dp.workers[0], BREAKER, None, dp.t0),
        Vetoed::Shown
    );
    assert_eq!(dp.counted_workers(), 2, "non-zero DP rank worker reopens");
}

#[test]
fn snapshot_restore_clears_all_vetoed_and_reopens_controller_room_immediately() {
    let bed = VetoBed::single(2, 1);
    let hand = open(&bed.store, GATEWAY);
    let seat = bed.welcome(GATEWAY, "gw-a", bed.t0);
    let busy = bed.dispatch_single(&hand, 1, GATEWAY, None, bed.t0);
    let w0 = bed
        .workers
        .iter()
        .copied()
        .find(|&w| w != busy.booked)
        .expect("second worker");
    assert_eq!(
        seat.veto(w0, BREAKER, Some(bed.t0 + MINUTE), bed.t0),
        Vetoed::Shown
    );
    assert_eq!(bed.counted_workers(), 1);
    let ticket = ticket_of(&bed.decide_single(2, GATEWAY, None, bed.t0));

    // Restoring a checkpoint with keep_local=false clears all gateway vetoes while keeping the
    // existing Admitted generation: w0 must reopen immediately without waiting for the 60 s expiry.
    let mut cut = bed.objects.checkpoint(&bed.store);
    cut.at.seq += 1;
    cut.at.term = 2;
    cut.epoch += 1;
    assert!(bed.store.restore_from(cut));
    assert!(!bed.store.vetoed(GATEWAY, w0, bed.t0));
    assert_eq!(
        bed.counted_workers(),
        2,
        "snapshot restore must restate cleared all-vetoed workers immediately"
    );
    let reopened = bed.decide_single(2, GATEWAY, Some(ticket), bed.t0);
    assert_eq!(
        first_picked(&reopened),
        Some(w0),
        "held ticket wakes onto restored worker immediately: {reopened:?}"
    );
}

#[test]
fn restate_vetoed_during_spec_reload_behind_document_store_marks_new_generation() {
    use rustc_hash::FxHashSet;

    use crate::engine::InProcess;

    let bed = VetoBed::single(2, 1);
    let hand = open(&bed.store, GATEWAY);
    let _seat = bed.welcome(GATEWAY, "gw-a", bed.t0);
    let warm = bed.dispatch_single(&hand, 1, GATEWAY, None, bed.t0);
    bed.finish(&hand, &warm, Class::Ok);
    // Cache generation 1 in thread-local KEPT via in_force().
    assert_eq!(bed.counted_workers(), 2);

    let w0 = bed.workers[0];
    let store = Arc::clone(&bed.store);
    let objects = Arc::clone(&bed.objects);
    let t0 = bed.t0;
    InProcess::behind_the_store_for_test(move || {
        // Right between `self.document.store(gen2)` and `self.applied.store(2, Release)`:
        // `self.in_force()` still sees gen 1, while `self.document.load_full()` already sees gen 2.
        let generation = generation_of(&objects, BOOKED).expect("booked generation");
        let lent = objects.lent(&generation, Role::Single);
        let checked = Checked::new(frame_of(2, None)).expect("checked frame");
        let mut buffers = FrameBuffers::default();
        let (read, _) = buffers.read(&checked);
        let maker = FrameRequest::new(&checked, &read, MINUTE, WorkerLists::Single(lent));
        store.with_snapshot(|world| {
            let front = world.front();
            let loaded = front.loaded();
            // Staff w0 and w1 into gen 2's Admitted before the veto lands.
            let _ = loaded
                .decide_without_lease(&maker, t0)
                .expect("gen 2 decides");
            let mut gen2_workers = 0;
            loaded
                .deciding_spec()
                .engine()
                .admitted()
                .expect("gen2 admitted")
                .uses(|u| gen2_workers += u.workers);
            assert_eq!(gen2_workers, 2, "both workers staffed open in gen 2");

            // Publish all_vetoed and restate while self.applied is still gen 1.
            let mut set = FxHashSet::default();
            set.insert(w0);
            world.front().apply_vetoed(Arc::new(set), &[w0], t0, || {});
        });
    });

    bed.store.apply(single_limit(3, 1)).expect("gen 3 applies");
    assert_eq!(
        bed.counted_workers(),
        1,
        "restate_vetoed must mark gen 3 (document.load_full) rather than stale in_force gen 1"
    );
}

#[test]
fn sweep_drop_and_sub_microsecond_veto_respect_caller_clock_and_valid_through_sentinel() {
    // Dropping a non-vetoing gateway at synthetic `now` after remaining gateway's veto
    // already expired must not transiently close the worker using wall-clock `Instant::now()`.
    let bed = VetoBed::single(2, 1);
    let hand_a = open(&bed.store, GATEWAY);
    let seat_a = bed.welcome(GATEWAY, "gw-a", bed.t0);
    let seat_b = bed.welcome(OTHER, "gw-b", bed.t0);
    let busy = bed.dispatch_single(&hand_a, 1, GATEWAY, None, bed.t0);
    let w0 = bed
        .workers
        .iter()
        .copied()
        .find(|&w| w != busy.booked)
        .expect("second worker");
    assert_eq!(
        seat_a.veto(w0, BREAKER, Some(bed.t0 + FIVE_S), bed.t0),
        Vetoed::Shown
    );
    seat_b.end(bed.t0);
    assert_eq!(bed.gateways.sweep(bed.t0 + GRACE_PERIOD), 1);
    assert_eq!(
        bed.counted_workers(),
        2,
        "expired veto at synthetic sweep time must stay open"
    );

    // A sub-microsecond veto at `now_micros == 0` must never store `valid_through == 0`.
    let bed2 = VetoBed::single(2, 1);
    let hand2 = open(&bed2.store, GATEWAY);
    let seat2 = bed2.welcome(GATEWAY, "gw-a", bed2.t0);
    let _busy2 = bed2.dispatch_single(&hand2, 1, GATEWAY, None, bed2.t0);
    let idle2 = bed2.workers[0];
    let at_origin = bed2
        .t0
        .checked_sub(Duration::from_secs(7_200))
        .unwrap_or(bed2.t0);
    assert_eq!(bed2.store.with_snapshot(|w| w.micros(at_origin)), 0);
    let sub_us = at_origin + Duration::from_nanos(500);
    assert_eq!(
        seat2.veto(idle2, BREAKER, Some(sub_us), at_origin),
        Vetoed::Shown
    );
    assert_eq!(bed2.counted_workers(), 1);
    bed2.store.with_snapshot(|world| {
        let admitted = world.spec().engine().admitted().expect("admitted");
        assert_eq!(
            admitted.valid_through_for_test(),
            u64::MAX,
            "sub-microsecond veto must leave valid_through at u64::MAX"
        );
    });
}

#[test]
fn veto_waits_for_concurrent_sync_restate_before_returning_shown() {
    use std::{sync::mpsc, thread};

    use crate::store::memory::seam;

    let bed = VetoBed::single(2, 1);
    let hand = open(&bed.store, GATEWAY);
    let seat_a = bed.welcome(GATEWAY, "gw-a", bed.t0);
    let busy = bed.dispatch_single(&hand, 1, GATEWAY, None, bed.t0);
    let w0 = bed
        .workers
        .iter()
        .copied()
        .find(|&w| w != busy.booked)
        .expect("second worker");
    assert_eq!(bed.counted_workers(), 2);

    let until = bed.t0 + MINUTE;
    bed.store.gateway_veto(GATEWAY, w0, Some(until));

    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let gateways_bg = Arc::clone(&bed.gateways);
    let t0 = bed.t0;
    let sweeper = thread::spawn(move || {
        seam::on_vetoes_published(move || {
            let _ = entered_tx.send(());
            let _ = release_rx.recv();
        });
        assert_eq!(gateways_bg.sweep(t0), 0);
    });
    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("sweep paused after publishing all_vetoed");

    let (done_tx, done_rx) = mpsc::channel();
    let store_veto = Arc::clone(&bed.store);
    let vetoer = thread::spawn(move || {
        let res = seat_a.veto(w0, BREAKER, Some(until), t0);
        let mut workers = 0;
        store_veto.with_snapshot(|w| w.front().admission_load_limits(|l| workers += l.workers));
        let _ = done_tx.send((res, workers));
    });

    let early = done_rx.recv_timeout(Duration::from_millis(50)).ok();
    let _ = release_tx.send(());
    sweeper.join().expect("sweeper finished");
    vetoer.join().expect("vetoer finished");

    let (res, counted_after) =
        early.unwrap_or_else(|| done_rx.recv().expect("veto result arrived"));
    assert!(
        early.is_none(),
        "veto() must wait for concurrent sync restate before returning Shown; got {early:?}"
    );
    assert_eq!(
        (res, counted_after),
        (Vetoed::Shown, 1),
        "veto() returned Shown before admission invalidated cached capacity"
    );
}

#[test]
fn expiring_last_non_vetoing_gateway_closes_all_vetoed_worker_before_releasing_leases() {
    let bed = VetoBed::single(2, 1);
    let hand_a = open(&bed.store, GATEWAY);
    let hand_b = open(&bed.store, OTHER);
    let seat_a = bed.welcome(GATEWAY, "gw-a", bed.t0);
    let seat_b = bed.welcome(OTHER, "gw-b", bed.t0);

    let first = bed.dispatch_single(&hand_a, 1, GATEWAY, None, bed.t0);
    let second = bed.dispatch_single(&hand_b, 2, OTHER, None, bed.t0);
    assert_ne!(first.booked, second.booked);
    let dead = second.booked;

    let _ticket = ticket_of(&bed.decide_single(3, GATEWAY, None, bed.t0));
    assert_eq!(
        seat_a.veto(dead, BREAKER, Some(bed.t0 + MINUTE), bed.t0),
        Vetoed::Shown
    );
    assert_eq!(
        bed.counted_workers(),
        2,
        "gw-b still present keeps dead worker open"
    );

    seat_b.end(bed.t0);
    assert_eq!(bed.gateways.sweep(bed.t0 + GRACE_PERIOD), 1);
    assert_eq!(bed.counted_workers(), 1);
    assert!(
        bed.store
            .with_snapshot(|w| w.front().turned_of(GATEWAY).take().is_empty()),
        "expiring last non-vetoing gateway must close dead worker before releasing its lease"
    );
}

#[tokio::test(start_paused = true)]
async fn veto_expiry_stays_out_of_valid_through_and_wakes_gateways_run_at_earliest_deadline() {
    use tokio::{sync::watch, task::JoinSet};

    tokio::time::advance(Duration::from_millis(50)).await;
    let t0 = tokio::time::Instant::now().into_std();
    let bed = VetoBed::with_spec_at(single_limit(1, 1), Some(t0), |store, objects| {
        (0..2).map(|i| member(store, objects, i)).collect()
    });
    let hand = open(&bed.store, GATEWAY);
    let seat_a = bed.welcome(GATEWAY, "gw-a", t0);
    let seat_b = bed.welcome(OTHER, "gw-b", t0);

    let busy = bed.dispatch_single(&hand, 1, GATEWAY, None, t0);
    let w0 = bed
        .workers
        .iter()
        .copied()
        .find(|&w| w != busy.booked)
        .expect("second worker");

    assert_eq!(
        seat_a.veto(w0, BREAKER, Some(t0 + Duration::from_millis(200)), t0),
        Vetoed::Shown
    );
    assert_eq!(
        seat_b.veto(w0, LIVENESS, Some(t0 + FIVE_S), t0),
        Vetoed::Shown
    );
    assert_eq!(bed.counted_workers(), 1);
    let _ticket = ticket_of(&bed.decide_single(2, GATEWAY, None, t0));

    bed.store.with_snapshot(|world| {
        let admitted = world.spec().engine().admitted().expect("admitted");
        assert_eq!(
            admitted.valid_through_for_test(),
            u64::MAX,
            "veto deadlines must stay out of Admitted::valid_through"
        );
    });

    let (stop_tx, stop_rx) = watch::channel(false);
    let gateways = Arc::clone(&bed.gateways);
    let mut runner = JoinSet::new();
    runner.spawn(async move { gateways.run(stop_rx).await });

    tokio::time::advance(Duration::from_millis(199)).await;
    tokio::task::yield_now().await;
    assert_eq!(
        bed.counted_workers(),
        1,
        "w0 stays closed before earliest veto expiry"
    );

    tokio::time::advance(Duration::from_millis(2)).await;
    for _ in 0..8 {
        if bed.counted_workers() == 2 {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert_eq!(
        bed.counted_workers(),
        2,
        "Gateways::run must wake at earliest veto expiry well before sweep tick"
    );
    assert!(
        !bed.store
            .with_snapshot(|w| w.front().turned_of(GATEWAY).take().is_empty()),
        "Gateways::run wake at veto expiry must wake waiting ticket"
    );

    let _ = stop_tx.send(true);
    runner
        .join_next()
        .await
        .expect("one task")
        .expect("runner stops cleanly");
}

#[test]
fn reconnecting_veto_swap_publishes_no_partial_list_to_concurrent_sync() {
    use std::sync::atomic::{AtomicBool, Ordering};

    use crate::store::memory::seam;

    let bed = VetoBed::with_spec(pair_limit(1, 1), |store, objects| {
        let p0 = side_member(store, objects, "p0", Role::Prefill, None);
        let p1 = side_member(store, objects, "p1", Role::Prefill, None);
        let d0 = side_member(store, objects, "d0", Role::Decode, None);
        let d1 = side_member(store, objects, "d1", Role::Decode, None);
        vec![p0, p1, d0, d1]
    });
    let hand = open(&bed.store, GATEWAY);
    let seat_a = bed.welcome(GATEWAY, "gw-a", bed.t0);
    let seat_b = bed.welcome(OTHER, "gw-b", bed.t0);
    let (busy_pair, busy_decode) = bed.dispatch_pair(&hand, 1, GATEWAY, bed.t0);
    let idle_prefill = if busy_pair.booked == bed.workers[0] {
        bed.workers[1]
    } else {
        bed.workers[0]
    };
    let idle_decode = if busy_decode == bed.workers[2] {
        bed.workers[3]
    } else {
        bed.workers[2]
    };

    assert_eq!(
        seat_a.veto(idle_prefill, BREAKER, Some(bed.t0 + MINUTE), bed.t0),
        Vetoed::Shown
    );
    assert_eq!(
        seat_a.veto(idle_decode, BREAKER, Some(bed.t0 + MINUTE), bed.t0),
        Vetoed::Shown
    );
    assert_eq!(
        seat_b.veto(idle_prefill, BREAKER, Some(bed.t0 + MINUTE), bed.t0),
        Vetoed::Shown
    );
    assert_eq!(bed.counted_workers(), 3);
    let _ticket = ticket_of(&bed.decide_pair_at(2, GATEWAY, None, bed.t0));

    let fired = Arc::new(AtomicBool::new(false));
    let seen = Arc::clone(&fired);
    let store = Arc::clone(&bed.store);
    let now = bed.t0;
    seam::on_veto_write(move || {
        seen.store(true, Ordering::SeqCst);
        store.sync_vetoes(None, &[], now);
    });

    assert_eq!(
        seat_b.restore(&[(idle_decode, BREAKER, bed.t0 + MINUTE)], bed.t0),
        1
    );
    assert!(fired.load(Ordering::SeqCst));
    assert_eq!(bed.counted_workers(), 3);
    assert!(
        bed.store
            .with_snapshot(|w| w.front().turned_of(GATEWAY).take().is_empty()),
        "swapping prefill veto for decode veto on reconnect must not briefly open pair room"
    );
}

#[tokio::test(start_paused = true)]
async fn veto_expiry_timer_reconciles_overdue_gateway_before_reopening_worker() {
    use tokio::{sync::watch, task::JoinSet};

    let t0 = tokio::time::Instant::now().into_std();
    let bed = VetoBed::with_spec_at(single_limit(1, 1), Some(t0), |store, objects| {
        (0..2).map(|i| member(store, objects, i)).collect()
    });
    let hand = open(&bed.store, GATEWAY);
    let seat_a = bed.welcome(GATEWAY, "gw-a", t0);
    let seat_b = bed.welcome(OTHER, "gw-b", t0);
    let busy = bed.dispatch_single(&hand, 1, GATEWAY, None, t0);
    let w0 = bed
        .workers
        .iter()
        .copied()
        .find(|&w| w != busy.booked)
        .expect("second worker");

    assert_eq!(
        seat_a.veto(w0, BREAKER, Some(t0 + MINUTE), t0),
        Vetoed::Shown
    );
    assert_eq!(
        seat_b.veto(
            w0,
            LIVENESS,
            Some(t0 + GRACE_PERIOD + Duration::from_millis(500)),
            t0,
        ),
        Vetoed::Shown
    );
    assert_eq!(bed.counted_workers(), 1);
    let _ticket = ticket_of(&bed.decide_single(2, GATEWAY, None, t0));
    drop(seat_b);

    let (stop_tx, stop_rx) = watch::channel(false);
    let gateways = Arc::clone(&bed.gateways);
    let mut runner = JoinSet::new();
    runner.spawn(async move { gateways.run(stop_rx).await });

    tokio::time::advance(GRACE_PERIOD + Duration::from_millis(550)).await;
    for _ in 0..16 {
        tokio::task::yield_now().await;
    }

    assert!(
        bed.gateways.subject(OTHER).is_none(),
        "overdue OTHER must have departed on veto-expiry sweep"
    );
    assert_eq!(
        bed.counted_workers(),
        1,
        "overdue gateway must depart before its expiring veto reopens a worker still vetoed by survivor"
    );
    assert!(
        bed.store
            .with_snapshot(|w| w.front().turned_of(GATEWAY).take().is_empty()),
        "expiring veto of an overdue gateway must not wake a held ticket"
    );

    let _ = stop_tx.send(true);
    runner
        .join_next()
        .await
        .expect("one task")
        .expect("runner stops cleanly");
}

fn signal_loads(key: String, sampled_at: Instant) -> Arc<LoadSnapshot> {
    use smg_worker::{
        load::state::one_rank_load_reqs_only,
        worker::{NamedValue, WorkerLoadResponse},
    };

    let mut report = WorkerLoadResponse {
        sampled_at: Some(sampled_at),
        ..one_rank_load_reqs_only(0, 0.0, 0.0)
    };
    report.loads[0].values = vec![NamedValue {
        name: "held".into(),
        unit: "tokens".into(),
        value: 0.0,
        age_ms: None,
    }];
    LoadSnapshot::from_loads_for_test(vec![(key, report)])
}

fn with_aged_signal(mut document: PolicySpec, max_age_ms: u32) -> PolicySpec {
    let signal = serde_json::json!({ "unit": "tokens", "max_age_ms": max_age_ms });
    let signal = serde_json::from_value(signal).expect("signal spec");
    document.signals.insert("held".to_owned(), signal);
    document
}

#[test]
fn delayed_veto_clear_rebuilds_signal_expiry_so_subsequent_request_refreshes() {
    let mut document = with_aged_signal(
        PolicySpec::preset("round_robin").expect("round_robin preset"),
        1_000,
    );
    document.generation = 1;
    let admission = serde_json::from_value(serde_json::json!({
        "share": 1.0,
        "load_limits": {
            "single": [{
                "limit": 10,
                "metrics": [{ "name": "sent.requests" }, { "name": "signal.held" }],
            }],
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 60_000 }],
        },
    }))
    .expect("admission spec");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin().holding_requests();
    let digest = document.digest().expect("spec digests");
    let spec = AppliedSpec::validate_digested(&document, digest, &catalog, &[])
        .expect("signal spec validates");

    let bed = VetoBed::with_spec(spec, |store, objects| vec![member(store, objects, 0)]);
    let seat = bed.welcome(GATEWAY, "gw-a", bed.t0);
    let w0 = bed.workers[0];
    let key = bed.objects.read_row(w0).expect("row").facts.key;
    let loads = signal_loads(key, bed.t0);

    let request = Checked::new(frame_of(1, None)).expect("checked frame");
    let mut taken = taken_at(&request, GATEWAY, (bed.t0, bed.t0), None);
    taken.term = TERM;
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let first = bed
        .store
        .deciding(|world| {
            decide(
                &bed.store,
                world,
                &bed.objects,
                &taken,
                &mut frames,
                &loads,
                &own,
            )
        })
        .expect("first decision")
        .0;
    assert_eq!(first_picked(&first), Some(w0));
    assert_eq!(bed.counted_workers(), 1);

    assert_eq!(
        seat.veto(
            w0,
            BREAKER,
            Some(bed.t0 + MINUTE),
            bed.t0 + Duration::from_millis(100),
        ),
        Vetoed::Shown
    );
    assert_eq!(bed.counted_workers(), 0);

    let _ticket = ticket_of(&bed.decide_single(2, GATEWAY, None, bed.t0 + Duration::from_secs(2)));
    bed.store.with_snapshot(|world| {
        let admitted = world.spec().engine().admitted().expect("admitted");
        assert_eq!(admitted.valid_through_for_test(), u64::MAX);
    });

    assert_eq!(
        seat.veto(w0, BREAKER, None, bed.t0 + Duration::from_millis(500)),
        Vetoed::Shown
    );
    assert!(
        bed.store
            .with_snapshot(|w| w.front().turned_of(GATEWAY).take().is_empty()),
        "delayed veto clear must not grant queued ticket a turn against expired signal"
    );
    assert_eq!(
        bed.counted_workers(),
        0,
        "delayed veto clear must not restore capacity against already expired signal"
    );

    let later = bed.decide_single(3, GATEWAY, None, bed.t0 + Duration::from_millis(2_500));
    assert!(
        matches!(later, Decision::Queue(_)),
        "subsequent request past signal expiry must refresh and hold: {later:?}"
    );
    assert_eq!(bed.counted_workers(), 0);
}

#[test]
fn veto_clear_before_signal_expiry_rebuilds_valid_through_so_later_request_refreshes() {
    let mut document = with_aged_signal(
        PolicySpec::preset("round_robin").expect("round_robin preset"),
        1_000,
    );
    document.generation = 1;
    let admission = serde_json::from_value(serde_json::json!({
        "share": 1.0,
        "load_limits": {
            "single": [{
                "limit": 10,
                "metrics": [{ "name": "sent.requests" }, { "name": "signal.held" }],
            }],
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 60_000 }],
        },
    }))
    .expect("admission spec");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin().holding_requests();
    let digest = document.digest().expect("spec digests");
    let spec = AppliedSpec::validate_digested(&document, digest, &catalog, &[])
        .expect("signal spec validates");

    let bed = VetoBed::with_spec(spec, |store, objects| vec![member(store, objects, 0)]);
    let seat = bed.welcome(GATEWAY, "gw-a", bed.t0);
    let w0 = bed.workers[0];
    let key = bed.objects.read_row(w0).expect("row").facts.key;
    let loads = signal_loads(key, bed.t0);

    let request = Checked::new(frame_of(1, None)).expect("checked frame");
    let mut taken = taken_at(&request, GATEWAY, (bed.t0, bed.t0), None);
    taken.term = TERM;
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let first = bed
        .store
        .deciding(|world| {
            decide(
                &bed.store,
                world,
                &bed.objects,
                &taken,
                &mut frames,
                &loads,
                &own,
            )
        })
        .expect("first decision")
        .0;
    assert_eq!(first_picked(&first), Some(w0));
    assert_eq!(bed.counted_workers(), 1);

    assert_eq!(
        seat.veto(
            w0,
            BREAKER,
            Some(bed.t0 + MINUTE),
            bed.t0 + Duration::from_millis(100),
        ),
        Vetoed::Shown
    );
    assert_eq!(bed.counted_workers(), 0);

    assert_eq!(
        seat.veto(w0, BREAKER, None, bed.t0 + Duration::from_millis(500)),
        Vetoed::Shown
    );
    assert_eq!(bed.counted_workers(), 1);
    bed.store.with_snapshot(|world| {
        let admitted = world.spec().engine().admitted().expect("admitted");
        assert_ne!(admitted.valid_through_for_test(), u64::MAX);
    });

    let later = bed.decide_single(2, GATEWAY, None, bed.t0 + Duration::from_secs(2));
    assert!(
        matches!(later, Decision::Queue(_)),
        "later request past signal expiry must refresh and hold: {later:?}"
    );
    assert_eq!(bed.counted_workers(), 0);
}

#[test]
fn lifting_prefill_veto_expires_due_decode_signal_before_waking_pair_ticket() {
    let mut document = with_aged_signal(
        PolicySpec::pair_presets("round_robin", "round_robin").expect("pair preset"),
        1_000,
    );
    document.generation = 1;
    let admission = serde_json::from_value(serde_json::json!({
        "share": 1.0,
        "load_limits": {
            "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
            "decode": [{
                "limit": 10,
                "metrics": [{ "name": "sent.requests" }, { "name": "signal.held" }],
            }],
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 60_000 }],
        },
    }))
    .expect("admission spec");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin().holding_requests();
    let digest = document.digest().expect("spec digests");
    let spec = AppliedSpec::validate_digested(&document, digest, &catalog, &[])
        .expect("pair signal spec validates");

    let bed = VetoBed::with_spec(spec, |store, objects| {
        let p0 = side_member(store, objects, "p0", Role::Prefill, None);
        let p1 = side_member(store, objects, "p1", Role::Prefill, None);
        let d0 = side_member(store, objects, "d0", Role::Decode, None);
        vec![p0, p1, d0]
    });
    let hand = open(&bed.store, GATEWAY);
    let seat = bed.welcome(GATEWAY, "gw-a", bed.t0);
    let d0 = bed.workers[2];
    let key = bed.objects.read_row(d0).expect("row").facts.key;
    let loads = signal_loads(key, bed.t0);

    let mut frame = at_prefill(1, WireModes::NONE, None);
    frame.facts.as_mut().expect("facts").priority = -100;
    frame.holds_requests = true;
    let request = Checked::new(frame).expect("pair frame");
    let taken = taken_at(&request, GATEWAY, (bed.t0, bed.t0), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let lease = bed.store.deciding(|world| {
        let (decision, booked) = decide_pair(
            &bed.store,
            world,
            &bed.objects,
            &taken,
            &mut frames,
            &loads,
            &own,
        )
        .expect("pair decision");
        issue_pair(
            &bed.store,
            world,
            &bed.objects,
            &taken,
            1,
            &decision,
            booked,
        )
        .expect("pair lease files")
        .expect("pair pick placed")
        .0
    });
    for side in [proto::Side::Prefill, proto::Side::Decode] {
        let mut sent = a_dispatched(lease.id.0);
        sent.side = side.into();
        lifecycle::dispatched(&bed.store, &hand, &sent, bed.t0).expect("pair dispatched");
    }
    let idle_prefill = if lease.booked == bed.workers[0] {
        bed.workers[1]
    } else {
        bed.workers[0]
    };

    assert_eq!(
        seat.veto(
            idle_prefill,
            BREAKER,
            Some(bed.t0 + MINUTE),
            bed.t0 + Duration::from_millis(100),
        ),
        Vetoed::Shown
    );
    let _ticket =
        ticket_of(&bed.decide_pair_at(2, GATEWAY, None, bed.t0 + Duration::from_millis(200)));

    assert_eq!(
        seat.veto(idle_prefill, BREAKER, None, bed.t0 + Duration::from_secs(2)),
        Vetoed::Shown
    );
    assert!(
        bed.store
            .with_snapshot(|w| w.front().turned_of(GATEWAY).take().is_empty()),
        "lifting prefill veto must expire due decode signal before waking pair ticket"
    );
}

#[tokio::test]
async fn concurrent_load_report_during_reconnect_veto_swap_does_not_open_pair_room() {
    use std::sync::atomic::{AtomicBool, Ordering};

    use smg_worker::{
        identity::basic::Worker,
        load::{
            monitor::WorkerMonitor,
            port::{LoadSink, PollMode, PolledMember, PolledRanks},
        },
        worker::{LoadRecord, LoadTelemetry, SchedulerLoadSnapshot, WorkerLoadResponse},
    };

    use crate::store::memory::seam;

    struct SilentSink;
    impl LoadSink for SilentSink {
        fn record(
            &self,
            _: &Arc<dyn Worker>,
            _: i32,
            _: &WorkerLoadResponse,
            _: Instant,
            _: Instant,
        ) {
        }
        fn poll_mode(&self, _: &Arc<dyn Worker>, _: Instant, _: Duration) -> PollMode {
            PollMode::Suppressed
        }
        fn report(&self, _: &[PolledMember<'_>], _: Instant) -> PolledRanks {
            PolledRanks::default()
        }
        fn report_empty(&self, _: &[PolledMember<'_>], _: Instant) -> Vec<i32> {
            Vec::new()
        }
        fn fetch_failed(&self, _: &[Arc<dyn Worker>], _: Instant) {}
        fn forget(&self, _: &Arc<dyn Worker>) {}
        fn reset(&self) {}
    }

    struct RunningSample(i32);
    impl LoadRecord for RunningSample {
        fn age(&self) -> Duration {
            Duration::ZERO
        }
        fn telemetry(&self) -> LoadTelemetry {
            LoadTelemetry::all()
        }
        fn fields(&self) -> SchedulerLoadSnapshot {
            SchedulerLoadSnapshot {
                dp_rank: 0,
                num_running_reqs: self.0,
                ..Default::default()
            }
        }
        fn values_sent(&self) -> usize {
            0
        }
        fn engine_silence(&self) -> Option<Duration> {
            None
        }
        fn reports_every_step(&self) -> bool {
            false
        }
        fn prefill_pending(&self) -> Option<u64> {
            None
        }
    }

    let bed = VetoBed::with_spec(pair_limit(1, 1), |store, objects| {
        let p0 = side_member(store, objects, "p0", Role::Prefill, None);
        let p1 = side_member(store, objects, "p1", Role::Prefill, None);
        let d0 = side_member(store, objects, "d0", Role::Decode, None);
        let d1 = side_member(store, objects, "d1", Role::Decode, None);
        vec![p0, p1, d0, d1]
    });
    let hand = open(&bed.store, GATEWAY);
    let seat_a = bed.welcome(GATEWAY, "gw-a", bed.t0);
    let seat_b = bed.welcome(OTHER, "gw-b", bed.t0);
    let (busy_pair, busy_decode) = bed.dispatch_pair(&hand, 1, GATEWAY, bed.t0);
    let idle_prefill = if busy_pair.booked == bed.workers[0] {
        bed.workers[1]
    } else {
        bed.workers[0]
    };
    let idle_decode = if busy_decode == bed.workers[2] {
        bed.workers[3]
    } else {
        bed.workers[2]
    };

    assert_eq!(
        seat_a.veto(idle_prefill, BREAKER, Some(bed.t0 + MINUTE), bed.t0),
        Vetoed::Shown
    );
    assert_eq!(
        seat_a.veto(idle_decode, BREAKER, Some(bed.t0 + MINUTE), bed.t0),
        Vetoed::Shown
    );
    assert_eq!(
        seat_b.veto(idle_prefill, BREAKER, Some(bed.t0 + MINUTE), bed.t0),
        Vetoed::Shown
    );
    assert_eq!(bed.counted_workers(), 3);
    let _ticket = ticket_of(&bed.decide_pair_at(2, GATEWAY, None, bed.t0));

    let monitor = Arc::new(WorkerMonitor::with_sink(
        Arc::clone(bed.objects.registry()),
        Arc::new(SilentSink),
        60,
        false,
        false,
    ));
    for &id in &bed.workers {
        let obj = bed.objects.object_of(id).expect("worker");
        monitor.apply_pushed_load(&obj, 0, &RunningSample(0), bed.t0);
    }
    monitor.flush_pushed_for_test();
    let baseline = monitor.load_snapshot();
    bed.store
        .with_snapshot(|w| w.front().admitted_loads(&baseline, bed.t0));

    let prefill_obj = bed.objects.object_of(idle_prefill).expect("idle prefill");
    monitor.apply_pushed_load(&prefill_obj, 0, &RunningSample(0), bed.t0 + MS);
    monitor.flush_pushed_for_test();
    let prefill_only = monitor.load_snapshot();

    let fired = Arc::new(AtomicBool::new(false));
    let seen = Arc::clone(&fired);
    let store = Arc::clone(&bed.store);
    let at = bed.t0 + MS;
    seam::on_vetoes_published(move || {
        seen.store(true, Ordering::SeqCst);
        store.with_snapshot(|w| w.front().admitted_loads(&prefill_only, at));
    });

    assert_eq!(
        seat_b.restore(&[(idle_decode, BREAKER, bed.t0 + MINUTE)], bed.t0 + MS),
        1
    );
    assert!(fired.load(Ordering::SeqCst));
    assert_eq!(bed.counted_workers(), 3);
    assert!(
        bed.store
            .with_snapshot(|w| w.front().turned_of(GATEWAY).take().is_empty()),
        "prefill-only load report during reconnect veto swap must not wake pair ticket"
    );
}

#[test]
fn overdue_sibling_gateway_departs_together_when_another_overdue_gateway_reconnects() {
    let bed = VetoBed::single(2, 1);
    let hand_a = open(&bed.store, GATEWAY);
    let hand_c = open(&bed.store, THIRD);
    let seat_a = bed.welcome(GATEWAY, "gw-a", bed.t0);
    let seat_b = bed.welcome(OTHER, "gw-b", bed.t0);
    let seat_c = bed.welcome(THIRD, "gw-c", bed.t0);

    let first = bed.dispatch_single(&hand_a, 1, GATEWAY, None, bed.t0);
    let second = bed.dispatch_single(&hand_c, 2, THIRD, None, bed.t0);
    assert_ne!(first.booked, second.booked);
    let dead = second.booked;

    assert_eq!(
        seat_a.veto(dead, BREAKER, Some(bed.t0 + MINUTE), bed.t0),
        Vetoed::Shown
    );
    assert_eq!(bed.counted_workers(), 2);
    let _ticket = ticket_of(&bed.decide_single(3, GATEWAY, None, bed.t0));

    seat_b.end(bed.t0);
    seat_c.end(bed.t0);

    let after_grace = bed.t0 + GRACE_PERIOD;
    let _rejoined = bed
        .gateways
        .welcome_staged(THIRD, "gw-c", 1, after_grace)
        .expect("overdue THIRD stages fresh Hello");

    assert!(
        bed.store
            .with_snapshot(|w| w.front().turned_of(GATEWAY).take().is_empty()),
        "releasing overdue C's lease must not wake A's ticket while overdue B is also past grace"
    );
    assert!(bed.gateways.subject(OTHER).is_none());
    assert_eq!(
        bed.counted_workers(),
        1,
        "overdue B must depart with overdue C so A's veto closes dead before C's lease releases"
    );
}

#[test]
fn live_veto_drains_overdue_gateway_before_syncing_unanimity() {
    let bed = VetoBed::single(2, 1);
    let hand_a = open(&bed.store, GATEWAY);
    let hand_b = open(&bed.store, OTHER);
    let seat_a = bed.welcome(GATEWAY, "gw-a", bed.t0);
    let seat_b = bed.welcome(OTHER, "gw-b", bed.t0);

    let first = bed.dispatch_single(&hand_a, 1, GATEWAY, None, bed.t0);
    let second = bed.dispatch_single(&hand_b, 2, OTHER, None, bed.t0);
    assert_ne!(first.booked, second.booked);
    let dead = second.booked;
    let _ticket = ticket_of(&bed.decide_single(3, GATEWAY, None, bed.t0));

    seat_b.end(bed.t0);

    let after_grace = bed.t0 + GRACE_PERIOD;
    assert_eq!(
        seat_a.veto(dead, BREAKER, Some(after_grace + MINUTE), after_grace),
        Vetoed::Shown
    );
    assert_eq!(
        bed.counted_workers(),
        1,
        "live veto must drain overdue gateway before evaluating unanimity"
    );
    assert!(bed.gateways.subject(OTHER).is_none());
    assert!(
        bed.store
            .with_snapshot(|w| w.front().turned_of(GATEWAY).take().is_empty()),
        "draining overdue B during A's live veto must close dead before releasing B's lease"
    );
}

#[test]
fn uncached_request_reuses_held_veto_marks_without_probing_health_set_for_enrolled_workers() {
    use crate::engine::framework::admission::Admitted;

    let bed = VetoBed::single(8, 2);
    let seat = bed.welcome(GATEWAY, "gw-a", bed.t0);
    let _ = bed.decide_single(1, GATEWAY, None, bed.t0);
    assert_eq!(bed.counted_workers(), 8);

    let dead = bed.workers[0];
    assert_eq!(
        seat.veto(dead, BREAKER, Some(bed.t0 + MINUTE), bed.t0),
        Vetoed::Shown
    );
    assert_eq!(bed.counted_workers(), 7);

    let extra = ready(
        &bed.store,
        &bed.objects,
        "h-model-b",
        "model-b",
        Role::Single,
        WireModes::HTTP,
    );
    let mut req = frame_for("model-b", 2, 2);
    req.facts.as_mut().expect("facts").priority = -100;
    req.holds_requests = true;
    let checked = Checked::new(req).expect("model-b frame");
    let mut taken = taken_at(&checked, GATEWAY, (bed.t0, bed.t0), None);
    taken.term = TERM;
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());

    let (decision, probes) = Admitted::veto_probes_for_test(|| {
        bed.store
            .deciding(|world| {
                decide(
                    &bed.store,
                    world,
                    &bed.objects,
                    &taken,
                    &mut frames,
                    &loads,
                    &own,
                )
            })
            .expect("model-b decides")
            .0
    });
    assert_eq!(first_picked(&decision), Some(extra));
    assert!(
        probes <= 1,
        "uncached request must probe veto set only for newly enrolled workers, not all 8 enrolled (got {probes})"
    );
    assert_eq!(bed.counted_workers(), 8);

    let pre_vetoed = ready(
        &bed.store,
        &bed.objects,
        "h-model-c",
        "model-c",
        Role::Single,
        WireModes::HTTP,
    );
    assert_eq!(
        seat.veto(pre_vetoed, BREAKER, Some(bed.t0 + MINUTE), bed.t0),
        Vetoed::Shown
    );
    let mut req_c = frame_for("model-c", 3, 3);
    req_c.facts.as_mut().expect("facts").priority = -100;
    req_c.holds_requests = true;
    let checked_c = Checked::new(req_c).expect("model-c frame");
    let mut taken_c = taken_at(&checked_c, GATEWAY, (bed.t0, bed.t0), None);
    taken_c.term = TERM;
    let (decision_c, probes_c) = Admitted::veto_probes_for_test(|| {
        bed.store
            .deciding(|world| {
                decide(
                    &bed.store,
                    world,
                    &bed.objects,
                    &taken_c,
                    &mut frames,
                    &loads,
                    &own,
                )
            })
            .expect("model-c decides")
            .0
    });
    assert!(
        matches!(decision_c, Decision::Queue(_)),
        "pre-vetoed worker enrolled on first request must initialize vetoed: {decision_c:?}"
    );
    assert!(
        probes_c <= 1,
        "pre-vetoed single-worker join must probe veto set at most once (got {probes_c})"
    );
}
