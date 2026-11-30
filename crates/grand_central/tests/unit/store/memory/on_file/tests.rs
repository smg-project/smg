//! The read of the sides in flight: what it tells, what it keeps at a cut,
//! whose turn it takes, and its hold of a turn measured.

use std::{
    sync::{mpsc, Arc},
    thread,
    time::{Duration, Instant},
};

use rustc_hash::FxHashSet;

use super::{Kept, SideOnFile, SIDES_A_TURN};
use crate::{
    engine::{
        decision::{Target, Targets},
        decision_slot::DecisionSlot,
        sticky_sessions::SessionVerdict,
        view::{Session, WorkerId},
    },
    store::{
        memory::turn::File, DecodeSide, GatewayId, LeaseRecord, LeaseState, MemoryStore, PickRecord,
    },
    tracking::lease::{Dispatch, Lease, LeaseId, Outcome, ReleaseReason, Side, TransportClass},
};

const SECOND: Duration = Duration::from_secs(1);

/// How long a threaded case waits for its other thread: far over any run.
const PATIENCE: Duration = Duration::from_secs(10);

impl MemoryStore {
    /// The takes of the files' turns since the store was made, over every
    /// file: a case asks it to show which read took a turn.
    pub(crate) fn turn_takes(&self) -> usize {
        self.files.iter().map(File::takes).sum()
    }
}

/// A store under term 1 with `files` files of leases.
fn store(files: usize) -> MemoryStore {
    let store = MemoryStore::new().with_decision_slots(files);
    store.set_term(1);
    store
}

/// A single's record of `gateway` on `worker`, issued at `at` with an hour
/// to its dispatch: no issue of a case ends it.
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

/// A pair's prefill part of `gateway` on `worker`, issued at `at`.
fn prefill(gateway: u64, worker: u64, at: Instant) -> LeaseRecord {
    let mut record = single(gateway, worker, at);
    record.lease.side = Side::Prefill;
    record
}

/// A pair's decode side on `worker`, as `state` says.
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

/// Issues `record` at the file of the decider `file`: the lease's id.
fn issued(store: &MemoryStore, file: u8, record: LeaseRecord) -> LeaseId {
    let _acting = DecisionSlot::new(file).enter();
    let lease = store.issue_decided(record, |_| ());
    lease.expect("minted under the store's term").id
}

/// Issues the pair of `record` and `side` at the first file: its id.
fn issued_pair(store: &MemoryStore, record: LeaseRecord, side: DecodeSide) -> LeaseId {
    let _acting = DecisionSlot::new(0).enter();
    let lease = store.issue_decided_pair(record, side, |_| ());
    lease.expect("minted under the store's term").id
}

/// A dispatch of `side` on the pick's first target.
fn on(side: Side) -> Dispatch {
    Dispatch {
        side,
        ..Dispatch::default()
    }
}

/// A completion of `side`.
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
    }
}

/// What the read tells of every side on file: each side's lease id, its
/// side, its worker, and whether it waits for its dispatch.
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
    // A dispatched side waits no more, and stays told.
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
    // A pair whose prefill side completed: its decode side alone.
    let first = issued_pair(&store, prefill(1, 8, now), decode(9, LeaseState::ISSUED));
    assert!(store.dispatched(gateway, first, on(Side::Prefill), now));
    assert!(store.completed(gateway, first, &done(Side::Prefill)));
    // A pair whose decode side was released: its prefill side alone.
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
    // The first file holds the third and a second of the longest on file,
    // the other file the first, the other second and the youngest.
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

/// A file is read as far as the bound of a turn: 4,096 sides. At the bound
/// every side is told and none is left out. One record past it, the
/// bound's count of sides is told and the read says a side was left out.
/// That record is one single more, and one pair more on a file of pairs.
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
fn the_read_takes_each_files_turn_once() {
    let now = Instant::now();
    let store = store(3);
    for file in 0..3 {
        issued(&store, file, single(1, 7, now));
    }
    for file in store.files.iter() {
        file.clear_takes();
    }
    let (sides, _) = store.longest_on_file(8, None);
    assert_eq!(sides.len(), 3);
    let takes: Vec<usize> = store.files.iter().map(File::takes).collect();
    assert_eq!(takes, [1, 1, 1], "one take a file");
}

/// The read holds one file's turn at a time: while it waits at the second
/// file's turn, a decision of the first file is issued. A round shows it
/// where its read passed the first file ahead of that decision: the read
/// then does not tell the decision's lease.
#[test]
fn a_decision_of_another_file_is_issued_while_the_read_waits_at_one_files_turn() {
    const ROUNDS: u32 = 50;
    let now = Instant::now();
    let store = Arc::new(store(2));
    issued(&store, 0, single(1, 7, now));
    issued(&store, 1, single(1, 7, now));
    for round in 1..=ROUNDS {
        // The second file's turn, held as its deciding thread holds it.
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

/// The hold of one file's turn by one pass, measured: the median and the
/// longest of 25 passes that keep 3,000 sides, as a snapshot's does. The
/// files hold singles, or pairs with both sides issued. The last file held
/// 100,000 leases and holds 1,000. Run with optimizations.
///
/// Each file is read whole, as far as the bound of a turn, that far with a
/// set of workers named, and as far as twice the bound. Each shape runs
/// back to back, and then with a walk over 256 MiB ahead of each pass. The
/// walk puts the file out of the caches, as a decision's last touch a
/// while ago leaves it.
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
