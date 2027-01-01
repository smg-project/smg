use std::{
    sync::{mpsc, Arc},
    thread,
    time::{Duration, Instant},
};

use rustc_hash::{FxHashMap, FxHashSet};

use super::{Kept, SideOnFile, GATEWAYS_A_TURN, SIDES_A_TURN};
use crate::{
    engine::{
        decision::{Target, Targets},
        decision_slot::DecisionSlot,
        sticky_sessions::SessionVerdict,
        view::{Session, WorkerId},
    },
    store::{DecodeSide, GatewayId, LeaseRecord, LeaseState, MemoryStore, PickRecord},
    tracking::lease::{Dispatch, Lease, LeaseId, Outcome, ReleaseReason, Side, TransportClass},
};

const SECOND: Duration = Duration::from_secs(1);

const PATIENCE: Duration = Duration::from_secs(10);

impl MemoryStore {
    /// Hold all turns outside the store module to check operations that must take none.
    /// With debug assertions, `turn::File::take` panics on reentry.
    pub(crate) fn every_turn_held(&self) -> impl Sized + '_ {
        self.every_turn()
    }
}

fn store(files: usize) -> MemoryStore {
    let store = MemoryStore::new().with_decision_slots(files);
    store.set_term(1);
    store
}

/// The hour-long deadline keeps later issues in the test from expiring this lease.
fn single(gateway: u64, worker: u64, at: Instant) -> LeaseRecord {
    LeaseRecord {
        lease: Lease::default(),
        gateway: GatewayId(gateway),
        request: 0,
        target: WorkerId(worker),
        picked: PickRecord::default(),
        decode: None,
        untold: false,
        term: 1,
        issued_at: at,
        dispatch_deadline: at + 3_600 * SECOND,
        state: LeaseState::ISSUED,
    }
}

fn prefill(gateway: u64, worker: u64, at: Instant) -> LeaseRecord {
    let mut record = single(gateway, worker, at);
    record.lease.side = Side::Prefill;
    record
}

fn decode(worker: u64, state: LeaseState) -> DecodeSide {
    DecodeSide {
        target: WorkerId(worker),
        picked: PickRecord::default(),
        session: Session::NONE,
        session_verdict: SessionVerdict::None,
        state,
        tokens: 0,
        target_index: 0,
        untold: false,
    }
}

fn issued(store: &MemoryStore, file: u8, record: LeaseRecord) -> LeaseId {
    let _acting = DecisionSlot::new(file).enter();
    let lease = store.issue_decided(record, |_| ());
    lease.expect("minted under the store's term").id
}

fn issued_pair(store: &MemoryStore, record: LeaseRecord, side: DecodeSide) -> LeaseId {
    let _acting = DecisionSlot::new(0).enter();
    let lease = store.issue_decided_pair(record, side, (false, 0, 0, false), |_| ());
    lease.expect("minted under the store's term").id
}

fn on(side: Side) -> Dispatch {
    Dispatch {
        side,
        ..Dispatch::default()
    }
}

fn done(side: Side) -> Outcome {
    Outcome {
        side,
        served: WorkerId(0),
        status: 200,
        class: TransportClass::Ok,
        ttft_micros: 0,
        tokens_in: 0,
        tokens_out: 0,
        duration_micros: 0,
        tokens_cached: 0,
    }
}

/// The final flag says whether dispatch is pending.
fn told(store: &MemoryStore) -> Vec<(LeaseId, Side, u64, bool)> {
    let (sides, left_out) = store.longest_on_file(64, None);
    assert!(!left_out, "every side has room");
    let told = |side: &SideOnFile| {
        let waits = side.waits_until.is_some();
        (side.lease.id, side.lease.side, side.worker.0, waits)
    };
    sides.iter().map(told).collect()
}

#[test]
fn a_single_is_one_side_and_a_pair_is_two_of_one_id() {
    let now = Instant::now();
    let store = store(1);
    let mut targets = Targets::new();
    targets.push(Target {
        id: WorkerId(7),
        dp_rank: 3,
        ..Target::default()
    });
    let record = LeaseRecord {
        request: 9,
        picked: PickRecord::of(&targets),
        ..single(4, 7, now)
    };
    let alone = issued(&store, 0, record);
    let pair = issued_pair(
        &store,
        prefill(5, 8, now + SECOND),
        decode(9, LeaseState::ISSUED),
    );
    assert_eq!(
        told(&store),
        [
            (alone, Side::Single, 7, true),
            (pair, Side::Prefill, 8, true),
            (pair, Side::Decode, 9, true),
        ],
        "a side a row, the longest on file first, a pair's prefill side first"
    );
    let (sides, _) = store.longest_on_file(64, None);
    let first = &sides[0];
    assert_eq!(
        (first.gateway, first.request, first.dp_rank, first.issued_at),
        (GatewayId(4), 9, 3, now),
        "the record's gateway, request, rank and instant"
    );
    assert_eq!(
        first.waits_until,
        Some(now + 3_600 * SECOND),
        "its dispatch deadline"
    );
    assert_eq!(
        sides[2].issued_at,
        now + SECOND,
        "a decode side counts from its lease's issue"
    );
    assert!(store.dispatched(GatewayId(5), pair, on(Side::Decode), now + 2 * SECOND));
    assert_eq!(told(&store)[2], (pair, Side::Decode, 9, false));
}

#[test]
fn a_decode_issued_later_is_one_side_and_then_two() {
    let now = Instant::now();
    let store = store(1);
    let pair = issued_pair(&store, prefill(1, 8, now), decode(9, LeaseState::Chosen));
    assert_eq!(
        told(&store),
        [(pair, Side::Prefill, 8, true)],
        "a chosen decode side books nothing and is not told"
    );
    assert!(store.dispatched(GatewayId(1), pair, on(Side::Prefill), now));
    assert_eq!(told(&store), [(pair, Side::Prefill, 8, false)]);
    let later = decode(10, LeaseState::ISSUED);
    store
        .issue_decode(GatewayId(1), pair, later, now + SECOND)
        .expect("the prefill is held");
    assert_eq!(
        told(&store),
        [
            (pair, Side::Prefill, 8, false),
            (pair, Side::Decode, 10, true)
        ],
        "the side a decode call issued is told beside its prefill"
    );
}

#[test]
fn a_side_that_ended_is_not_told() {
    let now = Instant::now();
    let store = store(1);
    let gateway = GatewayId(1);
    let ended = issued(&store, 0, single(1, 7, now));
    assert!(store.completed(gateway, ended, &done(Side::Single)));
    let gone = issued(&store, 0, single(1, 7, now));
    assert!(store.released(gateway, gone, None, ReleaseReason::ClientGone));
    assert_eq!(told(&store), [], "an ended lease is on no file");
    let first = issued_pair(&store, prefill(1, 8, now), decode(9, LeaseState::ISSUED));
    assert!(store.dispatched(gateway, first, on(Side::Prefill), now));
    assert!(store.completed(gateway, first, &done(Side::Prefill)));
    let at = now + SECOND;
    let second = issued_pair(&store, prefill(1, 8, at), decode(9, LeaseState::ISSUED));
    let reason = ReleaseReason::ClientGone;
    assert!(store.released(gateway, second, Some(Side::Decode), reason));
    assert_eq!(
        told(&store),
        [
            (first, Side::Decode, 9, true),
            (second, Side::Prefill, 8, true)
        ],
        "a completed and a released side are not told, and the side that stands is"
    );
}

#[test]
fn a_cut_keeps_the_longest_on_file_across_two_files() {
    let now = Instant::now();
    let store = store(2);
    let at = |seconds: u32| now + seconds * SECOND;
    let third = issued(&store, 0, single(1, 7, at(2)));
    let second_b = issued(&store, 0, single(2, 7, at(1)));
    let first = issued(&store, 1, single(1, 7, at(0)));
    let second_a = issued(&store, 1, single(1, 7, at(1)));
    let youngest = issued(&store, 1, single(1, 7, at(3)));
    let ids = |most: usize| {
        let (sides, left_out) = store.longest_on_file(most, None);
        let ids: Vec<LeaseId> = sides.iter().map(|side| side.lease.id).collect();
        (ids, left_out)
    };
    assert_eq!(
        ids(3),
        (vec![first, second_a, second_b], true),
        "the three longest on file, of both files; one instant by gateway"
    );
    assert_eq!(
        ids(5),
        (vec![first, second_a, second_b, third, youngest], false),
        "every side where the cut has room, and nothing left out"
    );
    assert_eq!(ids(1), (vec![first], true));
}

#[test]
fn the_sides_on_the_workers_named_are_told_alone() {
    let now = Instant::now();
    let store = store(1);
    let other = issued(&store, 0, single(1, 7, now));
    let pair = issued_pair(
        &store,
        prefill(1, 8, now + SECOND),
        decode(9, LeaseState::ISSUED),
    );
    let last = issued(&store, 0, single(1, 9, now + 2 * SECOND));
    let on_nine: FxHashSet<WorkerId> = [WorkerId(9)].into_iter().collect();
    let read = |most: usize| {
        let (sides, left_out) = store.longest_on_file(most, Some(&on_nine));
        let sides: Vec<_> = sides
            .iter()
            .map(|side| (side.lease.id, side.lease.side))
            .collect();
        (sides, left_out)
    };
    assert_eq!(
        read(8),
        (vec![(pair, Side::Decode), (last, Side::Single)], false),
        "a pair's side on a named worker, without its other side"
    );
    assert_eq!(
        read(1),
        (vec![(pair, Side::Decode)], true),
        "a side on a named worker was left out"
    );
    let on_seven: FxHashSet<WorkerId> = [WorkerId(7)].into_iter().collect();
    let (sides, left_out) = store.longest_on_file(1, Some(&on_seven));
    assert_eq!((sides[0].lease.id, sides.len()), (other, 1));
    assert!(!left_out, "a side on no named worker is no side left out");
}

#[test]
fn a_file_past_the_bound_of_a_turn_is_read_that_far_and_said() {
    assert_eq!(SIDES_A_TURN, 4_096);
    let now = Instant::now();
    let most = SIDES_A_TURN + 2;
    let singles = store(1);
    for _ in 0..SIDES_A_TURN {
        issued(&singles, 0, single(1, 7, now));
    }
    let (sides, left_out) = singles.longest_on_file(most, None);
    assert_eq!((sides.len(), left_out), (4_096, false), "at the bound");
    issued(&singles, 0, single(1, 7, now));
    let (sides, left_out) = singles.longest_on_file(most, None);
    assert_eq!((sides.len(), left_out), (4_096, true), "one single past it");

    let pairs = store(1);
    for _ in 0..=SIDES_A_TURN / 2 {
        issued_pair(&pairs, prefill(1, 7, now), decode(8, LeaseState::ISSUED));
    }
    let (sides, left_out) = pairs.longest_on_file(most, None);
    assert_eq!((sides.len(), left_out), (4_096, true), "one pair past it");
}

#[test]
fn a_decision_of_another_file_is_issued_while_the_read_waits_at_one_files_turn() {
    const ROUNDS: u32 = 50;
    let now = Instant::now();
    let store = Arc::new(store(2));
    issued(&store, 0, single(1, 7, now));
    issued(&store, 1, single(1, 7, now));
    for round in 1..=ROUNDS {
        let held = store.files[1].take();
        let (reader, (read, reads)) = (Arc::clone(&store), mpsc::channel());
        let reading = thread::spawn(move || read.send(reader.longest_on_file(64, None)));
        thread::sleep(Duration::from_millis(20));
        let (decider, (decided, decides)) = (Arc::clone(&store), mpsc::channel());
        let record = single(2, 7, now + round * SECOND);
        let deciding = thread::spawn(move || decided.send(issued(&decider, 0, record)));
        let lease = decides
            .recv_timeout(PATIENCE)
            .expect("the first file's turn is free while the read waits at the second's");
        assert!(reads.try_recv().is_err(), "the read waits for the turn");
        drop(held);
        let (sides, _) = reads.recv_timeout(PATIENCE).expect("the read ends");
        reading.join().expect("the reading thread").expect("sent");
        deciding.join().expect("the deciding thread").expect("sent");
        if sides.iter().all(|side| side.lease.id != lease) {
            return;
        }
    }
    panic!("no read of {ROUNDS} passed the first file ahead of the decision");
}

#[test]
#[ignore = "a measurement for the Numbers table, run by name"]
fn the_hold_of_one_files_turn_measured() {
    use std::io::Write as _;

    const PASSES: usize = 25;
    let mut out = std::io::stdout();
    let now = Instant::now();
    let named: FxHashSet<WorkerId> = (0..64).map(WorkerId).collect();
    let ballast = vec![1_u8; 256 << 20];
    let mut measure = |label: &str, store: &MemoryStore| {
        let shapes = [
            ("whole", usize::MAX, None),
            ("as far as the bound", SIDES_A_TURN, None),
            (
                "as far as the bound, workers named",
                SIDES_A_TURN,
                Some(&named),
            ),
            ("as far as twice the bound", 2 * SIDES_A_TURN, None),
        ];
        for (shape, sides, workers) in shapes {
            for walked in [false, true] {
                let mut holds: Vec<Duration> = (0..PASSES)
                    .map(|_| {
                        if walked {
                            let lines = ballast.iter().step_by(64);
                            let sum: u64 = lines.map(|byte| u64::from(*byte)).sum();
                            std::hint::black_box(sum);
                        }
                        let mut kept = Kept::new(3_000, workers);
                        let turn = store.files[0].take();
                        let since = Instant::now();
                        kept.pass(&turn, sides);
                        since.elapsed()
                    })
                    .collect();
                holds.sort_unstable();
                let (median, longest) = (holds[PASSES / 2], holds[PASSES - 1]);
                let caches = if walked { "out of" } else { "in" };
                writeln!(
                    out,
                    "{label}, read {shape}, {caches} the caches: median {} us, longest {} us",
                    median.as_micros(),
                    longest.as_micros()
                )
                .expect("stdout");
            }
        }
    };
    let filled = |leases: u64, pairs: bool| {
        let store = store(1);
        let ids: Vec<LeaseId> = (0..leases)
            .map(|n| {
                let at = now + Duration::from_micros(n);
                if pairs {
                    let side = decode(n % 64, LeaseState::ISSUED);
                    issued_pair(&store, prefill(1 + n % 16, n % 64, at), side)
                } else {
                    issued(&store, 0, single(1 + n % 16, n % 64, at))
                }
            })
            .collect();
        (store, ids)
    };
    for leases in [1_000_u64, 10_000, 100_000, 1_000_000] {
        for pairs in [false, true] {
            let (store, _) = filled(leases, pairs);
            let kind = if pairs { "pairs" } else { "singles" };
            measure(&format!("{leases} {kind} on file"), &store);
        }
    }
    let (store, ids) = filled(100_000, false);
    for (n, id) in (0_u64..).zip(&ids).skip(1_000) {
        let gateway = GatewayId(1 + n % 16);
        assert!(store.released(gateway, *id, None, ReleaseReason::ClientGone));
    }
    measure("1000 singles on a file that held 100000", &store);
}

fn kept(store: &MemoryStore, gateway: u64) -> usize {
    let gateway = GatewayId(gateway);
    let mut counts: FxHashMap<GatewayId, u32> = [(gateway, 0)].into_iter().collect();
    store.in_flight_by_gateway(&mut counts);
    assert_eq!(counts.len(), 1, "the read lays no entry");
    let kept = usize::try_from(counts[&gateway]).expect("a count");
    assert_eq!(kept, store.live(gateway), "kept equals walked");
    kept
}

fn counted(store: &MemoryStore) -> Vec<Vec<u64>> {
    let files = store.files.iter();
    let counted = files.map(|file| {
        let leases = file.take();
        let mut gateways: Vec<u64> = leases.in_flight.keys().map(|gateway| gateway.0).collect();
        gateways.sort_unstable();
        gateways
    });
    counted.collect()
}

#[test]
fn a_single_is_counted_from_its_issue_to_its_end_by_any_door() {
    let now = Instant::now();
    let store = store(2);
    let gateway = GatewayId(1);
    assert_eq!(
        (kept(&store, 1), counted(&store)),
        (0, vec![vec![], vec![]])
    );

    let served = issued(&store, 0, single(1, 7, now));
    assert_eq!(
        (kept(&store, 1), counted(&store)),
        (1, vec![vec![1], vec![]])
    );
    assert!(store.dispatched(gateway, served, on(Side::Single), now));
    assert_eq!(kept(&store, 1), 1, "a dispatch moves nothing");
    assert!(store.completed(gateway, served, &done(Side::Single)));
    assert_eq!(kept(&store, 1), 0);

    let given_up = issued(&store, 1, single(1, 7, now));
    assert_eq!(
        (kept(&store, 1), counted(&store)),
        (1, vec![vec![], vec![1]])
    );
    assert!(store.released(gateway, given_up, None, ReleaseReason::ClientGone));
    assert_eq!(kept(&store, 1), 0);

    let mut due = single(1, 7, now);
    due.dispatch_deadline = now + SECOND;
    issued(&store, 0, due);
    issued(&store, 0, single(1, 7, now));
    assert_eq!(kept(&store, 1), 2);
    assert_eq!(
        store.expire(now + 2 * SECOND).len(),
        1,
        "one past its deadline"
    );
    assert_eq!(
        (kept(&store, 1), counted(&store)),
        (1, vec![vec![1], vec![]])
    );
}

#[test]
fn a_pair_is_counted_once_while_either_side_is_in_flight() {
    let now = Instant::now();
    let store = store(1);
    let gateway = GatewayId(1);
    let pair = || issued_pair(&store, prefill(1, 7, now), decode(8, LeaseState::ISSUED));

    let lease = pair();
    assert_eq!(kept(&store, 1), 1);
    assert!(store.dispatched(gateway, lease, on(Side::Prefill), now));
    assert!(store.completed(gateway, lease, &done(Side::Prefill)));
    assert_eq!(kept(&store, 1), 1, "the decode side is in flight");
    assert!(store.completed(gateway, lease, &done(Side::Decode)));
    assert_eq!(kept(&store, 1), 0);

    let lease = pair();
    let gone = ReleaseReason::ClientGone;
    assert!(store.released(gateway, lease, Some(Side::Decode), gone));
    assert_eq!(kept(&store, 1), 1, "the prefill is in flight");
    assert!(store.released(gateway, lease, Some(Side::Prefill), gone));
    assert_eq!(kept(&store, 1), 0);

    let lease = pair();
    assert_eq!(kept(&store, 1), 1);
    assert!(store.released(gateway, lease, None, gone));
    assert_eq!((kept(&store, 1), counted(&store)), (0, vec![vec![]]));
}

/// Undo restores a chosen decode, so only a still-active prefill can keep the lease in flight.
#[test]
fn a_decode_issued_by_a_call_and_taken_back_lands_the_lease_where_no_side_flies() {
    let now = Instant::now();
    let store = store(1);
    let gateway = GatewayId(1);
    let lease = issued_pair(&store, prefill(1, 7, now), decode(8, LeaseState::Chosen));
    assert_eq!(kept(&store, 1), 1, "the prefill is in flight");
    assert!(store.dispatched(gateway, lease, on(Side::Prefill), now));
    let call =
        |worker: u64| store.issue_decode(gateway, lease, decode(worker, LeaseState::Chosen), now);
    let undo = || store.take_back_decode(gateway, lease, ReleaseReason::ClientGone);

    call(9).expect("the prefill is held");
    assert_eq!(kept(&store, 1), 1);
    assert!(undo(), "an issue stands");
    assert_eq!(kept(&store, 1), 1, "the prefill is held still");

    call(9).expect("the side is chosen again");
    assert!(store.completed(gateway, lease, &done(Side::Prefill)));
    assert_eq!(kept(&store, 1), 1, "the issued decode side is in flight");
    assert!(undo(), "an issue stands");
    assert_eq!((kept(&store, 1), counted(&store)), (0, vec![vec![]]));
    assert_eq!(store.get(gateway, lease), None, "the lease left its file");
}

/// Dispatch to a chosen decode target does not require an active prefill.
#[test]
fn a_pair_filed_with_its_prefill_ended_takes_flight_at_its_decodes_dispatch() {
    let now = Instant::now();
    let store = store(1);
    let (gateway, lease) = (GatewayId(1), LeaseId(5));
    let mut record = prefill(1, 7, now);
    record.lease.id = lease;
    record.state = LeaseState::Completed;
    let filed = store.issue_pair(record, decode(8, LeaseState::Chosen));
    filed.expect("filed in the states it is handed");
    assert_eq!((kept(&store, 1), counted(&store)), (0, vec![vec![]]));
    assert!(store.dispatched(gateway, lease, on(Side::Decode), now));
    assert_eq!(kept(&store, 1), 1, "the decode side is dispatched");
    assert!(store.completed(gateway, lease, &done(Side::Decode)));
    assert_eq!((kept(&store, 1), counted(&store)), (0, vec![vec![]]));
}

#[test]
fn a_restore_counts_what_it_files_in_flight_and_lands_what_it_ends() {
    let now = Instant::now();
    let store = store(1);
    let gateway = GatewayId(1);
    let leases = [0, 1, 2].map(|_| issued(&store, 0, single(1, 7, now)));
    assert_eq!(kept(&store, 1), 3);
    let listed = |lease: LeaseId| store.get(gateway, lease).expect("on file");
    let ended = LeaseRecord {
        state: LeaseState::Completed,
        ..listed(leases[2])
    };
    assert_eq!(store.restore(gateway, &[listed(leases[0]), ended]), 2);
    assert_eq!(kept(&store, 1), 1, "two on file, one of them in flight");
    assert!(store.released(gateway, leases[2], None, ReleaseReason::ClientGone));
    assert_eq!(
        kept(&store, 1),
        1,
        "a record in no flight leaves and lands nothing"
    );
    assert!(store.released(gateway, leases[0], None, ReleaseReason::ClientGone));
    assert_eq!((kept(&store, 1), counted(&store)), (0, vec![vec![]]));
}

#[test]
fn a_gateway_that_goes_is_counted_until_its_handed_ends_are_applied() {
    let now = Instant::now();
    let store = Arc::new(store(1));
    for _ in 0..2 {
        issued(&store, 0, single(1, 7, now));
    }
    let (began, working) = mpsc::sync_channel(1);
    let (apply, asked) = mpsc::sync_channel::<()>(1);
    let (applied, seen) = mpsc::sync_channel(1);
    thread::scope(|scope| {
        let (working, apply, seen) = (working, apply, seen);
        let store = &store;
        scope.spawn(move || {
            let at_work = store.at_work();
            began.send(()).expect("the case waits for the seat");
            asked.recv_timeout(PATIENCE).expect("the case asks");
            at_work.apply();
            applied.send(()).expect("the case waits for the apply");
        });
        working.recv_timeout(PATIENCE).expect("a thread at work");
        assert_eq!(store.drop_gateways(&[GatewayId(1)]), [2]);
        assert_eq!(kept(store, 1), 2, "ahead of the handed ends");
        issued(store, 0, single(1, 7, now));
        assert_eq!(kept(store, 1), 3);
        apply.send(()).expect("the thread at work waits");
        seen.recv_timeout(PATIENCE).expect("the ends applied");
        assert_eq!((kept(store, 1), counted(store)), (1, vec![vec![1]]));
    });
}

#[test]
fn a_rise_of_the_term_keeps_the_counts() {
    let now = Instant::now();
    let store = store(2);
    let gateway = GatewayId(1);
    let leases = [0, 1].map(|file| issued(&store, file, single(1, 7, now)));
    assert_eq!(kept(&store, 1), 2);
    store.set_term(2);
    assert_eq!(
        (kept(&store, 1), counted(&store)),
        (2, vec![vec![1], vec![1]])
    );
    assert!(store.released(gateway, leases[0], None, ReleaseReason::ClientGone));
    assert_eq!(
        (kept(&store, 1), counted(&store)),
        (1, vec![vec![], vec![1]])
    );
}

#[test]
fn the_count_is_read_for_the_gateways_named_over_every_file() {
    let now = Instant::now();
    let store = store(2);
    for file in 0..2 {
        issued(&store, file, single(1, 7, now));
    }
    issued(&store, 1, single(2, 7, now));
    issued_pair(&store, prefill(2, 7, now), decode(8, LeaseState::ISSUED));
    let read = |named: &[u64]| {
        let named = named.iter().map(|gateway| (GatewayId(*gateway), 0));
        let mut counts: FxHashMap<GatewayId, u32> = named.collect();
        store.in_flight_by_gateway(&mut counts);
        let mut counts: Vec<(u64, u32)> =
            counts.iter().map(|(gateway, n)| (gateway.0, *n)).collect();
        counts.sort_unstable();
        counts
    };
    assert_eq!(read(&[1, 2, 3]), [(1, 2), (2, 2), (3, 0)]);
    assert_eq!(read(&[2]), [(2, 2)], "the first gateway is not named");
    assert_eq!(read(&[]), []);
}

/// `in_flight_by_gateway` must release the turn after at most `GATEWAYS_A_TURN` names.
/// The test cannot count releases. Without debug assertions, reentry would deadlock.
#[test]
fn the_count_answers_every_gateway_named_past_a_run_and_takes_no_turn_for_none() {
    let now = Instant::now();
    let store = store(3);
    let named = GATEWAYS_A_TURN as u64 + 1;
    for gateway in 1..=named {
        issued(&store, 0, single(gateway, 7, now));
    }
    let mut counts: FxHashMap<GatewayId, u32> =
        (1..=named).map(|gateway| (GatewayId(gateway), 0)).collect();
    store.in_flight_by_gateway(&mut counts);
    assert_eq!(counts.len(), GATEWAYS_A_TURN + 1);
    let read = counts.values().filter(|leases| **leases == 1).count();
    assert_eq!(read, GATEWAYS_A_TURN + 1, "one gateway past a run");
    if cfg!(debug_assertions) {
        let held = store.every_turn();
        store.in_flight_by_gateway(&mut FxHashMap::default());
        drop(held);
    }
}

#[test]
fn a_decision_of_another_file_is_issued_while_the_count_waits_at_one_files_turn() {
    const ROUNDS: u32 = 50;
    let now = Instant::now();
    let store = Arc::new(store(2));
    issued(&store, 0, single(1, 7, now));
    issued(&store, 1, single(1, 7, now));
    let read = |store: &MemoryStore| {
        let mut counts: FxHashMap<GatewayId, u32> = [(GatewayId(1), 0)].into_iter().collect();
        store.in_flight_by_gateway(&mut counts);
        counts[&GatewayId(1)]
    };
    for round in 1..=ROUNDS {
        let held = store.files[1].take();
        let (reader, (told, reads)) = (Arc::clone(&store), mpsc::channel());
        let reading = thread::spawn(move || told.send(read(&reader)));
        thread::sleep(Duration::from_millis(20));
        let (decider, (decided, decides)) = (Arc::clone(&store), mpsc::channel());
        let record = single(1, 7, now + round * SECOND);
        let deciding = thread::spawn(move || decided.send(issued(&decider, 0, record)));
        decides
            .recv_timeout(PATIENCE)
            .expect("the first file's turn is free while the count waits at the second's");
        assert!(reads.try_recv().is_err(), "the count waits for the turn");
        drop(held);
        let count = reads.recv_timeout(PATIENCE).expect("the count ends");
        reading.join().expect("the reading thread").expect("sent");
        deciding.join().expect("the deciding thread").expect("sent");
        // Two initial leases plus one per previous round exclude this round's decision.
        if count == round + 1 {
            return;
        }
    }
    panic!("no count of {ROUNDS} passed the first file ahead of the decision");
}

#[test]
#[ignore = "a measurement for the Numbers table, run by name"]
fn the_hold_of_one_files_turn_by_the_count_measured() {
    use std::io::Write as _;

    const PASSES: usize = 25;
    let mut out = std::io::stdout();
    let now = Instant::now();
    let ballast = vec![1_u8; 256 << 20];
    for (counted, named) in [(16_u64, 16_usize), (64, 64), (64, 4_096), (4_096, 4_096)] {
        let store = store(1);
        for gateway in 1..=counted {
            issued(&store, 0, single(gateway, 7, now));
        }
        for walked in [false, true] {
            let mut holds: Vec<Duration> = (0..PASSES)
                .map(|_| {
                    if walked {
                        let lines = ballast.iter().step_by(64);
                        let sum: u64 = lines.map(|byte| u64::from(*byte)).sum();
                        std::hint::black_box(sum);
                    }
                    let named = (1_u64..).take(named);
                    let mut counts: FxHashMap<GatewayId, u32> =
                        named.map(|gateway| (GatewayId(gateway), 0)).collect();
                    let since = Instant::now();
                    store.in_flight_by_gateway(&mut counts);
                    let hold = since.elapsed();
                    std::hint::black_box(counts);
                    hold
                })
                .collect();
            holds.sort_unstable();
            let (median, longest) = (holds[PASSES / 2], holds[PASSES - 1]);
            let caches = if walked { "out of" } else { "in" };
            writeln!(
                out,
                "{counted} gateways counted on file, {named} named, {caches} the caches: \
                 median {} ns, longest {} ns",
                median.as_nanos(),
                longest.as_nanos()
            )
            .expect("stdout");
        }
    }
}

fn longest_zero_with_held_turns(
    store: &MemoryStore,
    hold_from: usize,
    workers: Option<&FxHashSet<WorkerId>>,
) -> (Vec<SideOnFile>, bool) {
    let result = thread::scope(|scope| {
        let held: Vec<_> = store.files[hold_from..]
            .iter()
            .map(|file| file.take())
            .collect();
        let (tx, rx) = mpsc::channel();
        scope.spawn(move || {
            let _ = tx.send(store.longest_on_file(0, workers));
        });
        let got = rx.recv_timeout(Duration::from_secs(2));
        // Drop held turns before returning so a blocked reader unblocks and joins cleanly.
        drop(held);
        got
    });
    result.expect("longest_on_file(0, ..) must exit without locking held later shards")
}

fn reference_longest_on_file(
    store: &MemoryStore,
    most: usize,
    workers: Option<&FxHashSet<WorkerId>>,
) -> (Vec<SideOnFile>, bool) {
    let mut all = Vec::new();
    let mut incomplete = false;
    for file in store.files.iter() {
        let leases = file.take();
        let mut left = SIDES_A_TURN;
        for (key, held) in &leases.records {
            let record = &held.record;
            let worth = if record.decode.is_some() { 2 } else { 1 };
            let Some(rest) = left.checked_sub(worth) else {
                incomplete = true;
                break;
            };
            left = rest;
            let decode = record
                .decode
                .and_then(|_| leases.decodes.get(held.decode, key));
            let parts = crate::store::Sides {
                record: *record,
                decode: decode.map(|d| d.side),
            };
            let own = record
                .state
                .is_live()
                .then_some((Side::Prefill, record.target));
            let other = decode
                .filter(|d| d.side.state.is_live())
                .map(|d| (Side::Decode, d.side.target));
            for (side, worker) in own.into_iter().chain(other) {
                if workers.is_some_and(|told| !told.contains(&worker)) {
                    continue;
                }
                if let Some(entry) = SideOnFile::of(&parts, side) {
                    all.push(entry);
                }
            }
        }
    }
    all.sort();
    let left_out = incomplete || all.len() > most;
    all.truncate(most);
    (all, left_out)
}

#[test]
fn longest_on_file_zero_early_exits_without_locking_later_shards() {
    let live = store(4);
    let now = live.origin;
    for file in 0..4u8 {
        issued(&live, file, single(1, 7, now + u32::from(file) * SECOND));
    }
    let (sides, left_out) = longest_zero_with_held_turns(&live, 1, None);
    assert!(sides.is_empty());
    assert!(left_out);

    let after_dead = store(4);
    let now = after_dead.origin;
    let mut due = single(1, 7, now);
    due.dispatch_deadline = now + SECOND;
    issued(&after_dead, 0, due);
    assert_eq!(after_dead.expire(now + 2 * SECOND).len(), 1);
    let done_id = issued(&after_dead, 0, single(2, 7, now));
    let mut completed_rec = after_dead.get(GatewayId(2), done_id).expect("on file");
    completed_rec.state = LeaseState::Completed;
    assert_eq!(after_dead.restore(GatewayId(2), &[completed_rec]), 1);
    assert_eq!(after_dead.files[0].take().records.len(), 1);

    assert_eq!(after_dead.longest_on_file(0, None), (Vec::new(), false));

    issued(&after_dead, 1, single(4, 7, now + 3 * SECOND));
    issued(&after_dead, 2, single(4, 7, now + 4 * SECOND));
    issued(&after_dead, 3, single(4, 7, now + 5 * SECOND));
    let (sides, left_out) = longest_zero_with_held_turns(&after_dead, 2, None);
    assert!(sides.is_empty());
    assert!(left_out);

    let on_seven: FxHashSet<WorkerId> = [WorkerId(7)].into_iter().collect();
    let bounded = store(4);
    let now = bounded.origin;
    for _ in 0..SIDES_A_TURN {
        issued(&bounded, 0, single(1, 99, now));
    }
    assert_eq!(
        bounded.longest_on_file(0, Some(&on_seven)),
        (Vec::new(), false)
    );
    issued(&bounded, 0, single(1, 99, now));
    let (sides, left_out) = longest_zero_with_held_turns(&bounded, 1, Some(&on_seven));
    assert!(sides.is_empty());
    assert!(left_out);
}

#[test]
fn longest_on_file_zero_respects_worker_filter_and_pair_decode_sides() {
    let on_nine: FxHashSet<WorkerId> = [WorkerId(9)].into_iter().collect();
    let on_missing: FxHashSet<WorkerId> = [WorkerId(42)].into_iter().collect();
    let empty_set: FxHashSet<WorkerId> = FxHashSet::default();

    let empty = store(4);
    assert_eq!(empty.longest_on_file(0, None), (Vec::new(), false));
    assert_eq!(
        empty.longest_on_file(0, Some(&on_nine)),
        (Vec::new(), false)
    );

    let one = store(1);
    let now = one.origin;
    for i in 0..4u64 {
        issued(&one, 0, single(1 + i, 7, now + i as u32 * SECOND));
    }
    issued_pair(
        &one,
        prefill(10, 8, now + 5 * SECOND),
        decode(9, LeaseState::ISSUED),
    );
    assert_eq!(one.longest_on_file(0, Some(&on_nine)), (Vec::new(), true));
    assert_eq!(
        one.longest_on_file(0, Some(&on_missing)),
        (Vec::new(), false)
    );
    assert_eq!(
        one.longest_on_file(0, Some(&empty_set)),
        (Vec::new(), false)
    );

    let multi = store(3);
    let now = multi.origin;
    issued(&multi, 0, single(1, 7, now));
    issued(&multi, 1, single(2, 9, now + SECOND));
    issued(&multi, 2, single(3, 9, now + 2 * SECOND));
    assert_eq!(
        longest_zero_with_held_turns(&multi, 2, Some(&on_nine)),
        (Vec::new(), true)
    );
}

#[test]
fn longest_on_file_matches_full_scan_reference_across_limits_and_filters() {
    let store = store(4);
    let now = store.origin;
    let at = |s: u32| now + s * SECOND;

    let mut expiring = single(1, 7, at(0));
    expiring.dispatch_deadline = at(1);
    issued(&store, 0, expiring);
    assert_eq!(store.expire(at(2)).len(), 1);

    let released = issued(&store, 1, single(1, 8, at(3)));
    assert!(store.released(GatewayId(1), released, None, ReleaseReason::ClientGone));

    let s0 = issued(&store, 0, single(2, 7, at(10)));
    assert!(store.dispatched(GatewayId(2), s0, on(Side::Single), at(11)));
    issued(&store, 0, single(3, 9, at(5)));
    issued_pair(&store, prefill(4, 8, at(6)), decode(9, LeaseState::ISSUED));
    let half = issued_pair(&store, prefill(5, 7, at(4)), decode(10, LeaseState::ISSUED));
    assert!(store.dispatched(GatewayId(5), half, on(Side::Prefill), at(5)));
    assert!(store.completed(GatewayId(5), half, &done(Side::Prefill)));
    issued_pair(&store, prefill(6, 9, at(7)), decode(7, LeaseState::Chosen));
    issued(&store, 1, single(7, 7, at(3)));
    issued(&store, 2, single(8, 9, at(8)));
    issued(&store, 3, single(9, 7, at(2)));
    issued(&store, 3, single(10, 10, at(9)));

    let on_seven: FxHashSet<WorkerId> = [WorkerId(7)].into_iter().collect();
    let on_nine: FxHashSet<WorkerId> = [WorkerId(9)].into_iter().collect();
    let empty_set: FxHashSet<WorkerId> = FxHashSet::default();

    for workers in [None, Some(&on_seven), Some(&on_nine), Some(&empty_set)] {
        for most in [0, 1, 2, 4, 8, 64] {
            assert_eq!(
                store.longest_on_file(most, workers),
                reference_longest_on_file(&store, most, workers),
                "most={most} workers={workers:?}"
            );
        }
    }
}
