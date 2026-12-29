//! Lanes that begin after their stream has brought blocks of the rank, and what the gauge says.

use smg_worker::common_proto::KvSnapshotChunk;

use super::{
    ranks::{rank_facts, Ranked, OTHER, UPPER},
    *,
};

const AGAIN: &str = "http://a:8000#1-again";
const THIRD: &str = "http://a:8000#2";

/// `Some` stores that block, `None` clears the rank.
type Sent = Option<i64>;

fn sent(events: &[Sent]) -> KvEventBatch {
    batch(events.iter().map(|event| match event {
        Some(hash) => Data::Stored(wide_store(*hash, 16)),
        None => Data::Cleared(KvCacheCleared::default()),
    }))
}

impl Ranked {
    fn brings(
        &self,
        publisher: u64,
        (rank, sequence): (u16, u64),
        chunk: Option<bool>,
        events: &[Sent],
    ) -> BatchOutcome {
        let sent = KvEventBatch {
            snapshot: chunk.map(|_| KvSnapshotChunk::default()),
            ..sent(events)
        };
        let facts = BatchFacts {
            snapshot: chunk.map(|unknown_before| SnapshotChunk { unknown_before }),
            publisher_incarnation: publisher,
            ..facts_of(sequence, &sent)
        };
        self.sink.admit(self.lower, rank, facts, &sent)
    }

    fn live(&self, rank: u16, sequence: u64, events: &[Sent]) -> BatchOutcome {
        self.brings(0, (rank, sequence), None, events)
    }

    fn chunk(&self, rank: u16, sequence: u64, partial: bool, events: &[Sent]) -> BatchOutcome {
        self.brings(0, (rank, sequence), Some(partial), events)
    }

    fn reset(&self, reason: ResyncReason) {
        self.sink.resync(self.lower, None, reason);
        self.sink.reconnected(self.lower);
    }

    fn lays_anew(&self, row: WorkerId) {
        let stated = self.host.objects.read_row(row).expect("the row");
        self.tables.free_lane(row);
        self.tables.member(&stated);
    }

    fn leaves(&self, row: WorkerId) {
        let objects = &self.host.objects;
        let revision = objects.read_row(row).expect("the row").revision;
        assert!(objects.remove(&self.store, row, revision).is_some());
    }

    /// The blocks a row holds, and whether the gauge reads 1.
    fn gauge(&self, row: WorkerId) -> (usize, bool) {
        self.tables.lane_metrics()[&row]
    }

    /// The rows of the public summary that read live, and those that read resyncing.
    fn public(&self) -> (u32, u32) {
        let summary = self.tables.summary(&[]);
        (summary.live, summary.resyncing)
    }
}

/// An engine whose rank 1 registers after the stream has stored a block of it.
fn late() -> (Ranked, WorkerId) {
    let f = Ranked::new();
    assert_eq!(f.live(1, 4, &[Some(1)]), BatchOutcome::Skipped);
    let upper = f.upper();
    assert_eq!(f.live(1, 5, &[Some(2)]), BatchOutcome::Applied);
    assert_eq!(f.gauge(upper), (1, true));
    (f, upper)
}

#[test]
fn a_lane_that_begins_behind_its_stream_reads_degraded_and_counts_as_live() {
    let (f, _) = late();
    assert_eq!(f.public(), (1, 0), "the public counts take no notice");

    // The first batches are the engine's own replay, from the head of its buffer.
    for first in [1, 5_000] {
        let f = Ranked::new();
        for n in 0..3 {
            assert_eq!(f.live(0, first + n, &[Some(1)]), BatchOutcome::Applied);
        }
        assert_eq!(f.gauge(f.lower), (1, false), "from {first}");
        f.lays_anew(f.lower);
        assert_eq!(f.live(0, first + 3, &[Some(2)]), BatchOutcome::Applied);
        assert_eq!(f.gauge(f.lower), (1, true), "from {first}");
    }

    let f = Ranked::new();
    f.sink.resync(f.lower, None, ResyncReason::Snapshot);
    assert_eq!(f.chunk(1, 8, false, &[Some(1)]), BatchOutcome::Skipped);
    let upper = f.upper();
    assert_eq!(f.chunk(1, 9, false, &[Some(2)]), BatchOutcome::Applied);
    assert_eq!(f.gauge(upper), (1, true), "inside its snapshot");
    assert_eq!(f.live(1, 10, &[Some(3)]), BatchOutcome::Applied);
    assert_eq!(f.gauge(upper), (2, true), "behind its snapshot");

    let f = Ranked::new();
    let (upper, again) = (f.upper(), f.write(rank_facts(AGAIN, URL, 1)));
    assert_eq!(f.live(1, 0, &[Some(1)]), BatchOutcome::Applied);
    assert_eq!(f.gauge(upper), (1, false));
    f.leaves(upper);
    assert_eq!(f.live(1, 1, &[Some(2)]), BatchOutcome::Applied);
    assert_eq!(f.gauge(again), (1, true), "a duplicate took the rank over");

    let f = Ranked::new();
    let other = f.other(OTHER);
    let upper = f.write(rank_facts(UPPER, OTHER, 1));
    let taken = f.sink.admit(other, 1, facts(7), &sent(&[Some(9)]));
    assert_eq!(taken, BatchOutcome::Applied);
    assert_eq!(f.live(1, 4, &[Some(1)]), BatchOutcome::Skipped);
    assert_eq!(f.write(rank_facts(UPPER, URL, 1)), upper);
    assert_eq!(f.live(1, 5, &[Some(2)]), BatchOutcome::Applied);
    assert_eq!(f.gauge(upper), (1, true), "it came from another engine");
}

#[test]
fn a_reset_that_brings_nothing_back_leaves_the_rank_degraded() {
    for reason in [ResyncReason::OutOfRange, ResyncReason::DataLoss] {
        let f = Ranked::new();
        let upper = f.upper();
        assert_eq!(f.live(1, 0, &[Some(1)]), BatchOutcome::Applied);
        assert_eq!(f.gauge(upper), (1, false));
        f.reset(reason);
        assert_eq!(f.live(1, 1, &[Some(2)]), BatchOutcome::Applied);
        assert_eq!(f.gauge(upper), (1, true), "{reason:?}");
    }
}

#[test]
fn a_rank_whose_snapshot_is_partial_reads_degraded_whenever_its_lane_begins() {
    for stands in [true, false] {
        let f = Ranked::new();
        if stands {
            f.upper();
        }
        f.sink.resync(f.lower, None, ResyncReason::Snapshot);
        // The relay lost a long gap: it holds no block of the rank and says so.
        f.chunk(1, 1_036, true, &[]);
        let upper = f.upper();
        assert_eq!(f.live(1, 1_037, &[Some(1)]), BatchOutcome::Applied);
        assert_eq!(f.gauge(upper), (1, true), "the lane stood: {stands}");
    }
}

#[test]
fn a_clear_a_snapshot_and_a_new_publisher_end_the_mark() {
    let (f, upper) = late();
    assert_eq!(f.live(1, 6, &[None, Some(3)]), BatchOutcome::Applied);
    assert_eq!(f.gauge(upper), (1, false), "a clear");
    f.lays_anew(upper);
    assert_eq!(f.live(1, 7, &[Some(4)]), BatchOutcome::Applied);
    assert_eq!(f.gauge(upper), (1, true), "one block since the clear");

    let (f, upper) = late();
    f.sink.resync(f.lower, None, ResyncReason::Snapshot);
    for (sequence, hash) in [(5, 1), (6, 2)] {
        let chunk = f.chunk(1, sequence, false, &[Some(hash)]);
        assert_eq!(chunk, BatchOutcome::Applied);
    }
    assert_eq!(f.live(1, 7, &[Some(3)]), BatchOutcome::Applied);
    assert_eq!(f.gauge(upper), (3, false), "a snapshot");

    for first in [0, 1] {
        for reset in [true, false] {
            let (f, upper) = late();
            if reset {
                f.reset(ResyncReason::OutOfRange);
            }
            assert_eq!(f.live(1, first, &[Some(3)]), BatchOutcome::Applied);
            assert_eq!(f.live(1, first + 1, &[Some(4)]), BatchOutcome::Applied);
            assert_eq!(f.gauge(upper), (2, false), "from {first}, reset: {reset}");
        }
    }
}

#[test]
fn an_engine_that_restarts_unheard_degrades_a_healthy_rank_by_what_was_missed() {
    // Where the old publisher began, the first batch heard of the new one, and the gauge.
    for (old, first, degraded) in [
        (0, 0, false),
        (0, 1, true),
        (0, 2, true),
        (1, 1, false),
        (1, 2, true),
    ] {
        let f = Ranked::new();
        let upper = f.upper();
        let says = |publisher, sequence, event| {
            let outcome = f.brings(publisher, (1, sequence), None, &[event]);
            assert_eq!(outcome, BatchOutcome::Applied);
            f.gauge(upper)
        };
        assert_eq!(says(7, old, Some(1)), (1, false));
        f.reset(ResyncReason::OutOfRange);
        let case = format!("from {old}, then {first}");
        assert_eq!(says(8, first, Some(2)), (1, degraded), "{case}");
        assert_eq!(says(8, first + 1, Some(3)), (2, degraded), "{case}");
        assert_eq!(says(8, first + 2, None), (0, false), "{case}: a clear");
    }

    let f = Ranked::new();
    let upper = f.upper();
    f.brings(7, (1, 0), None, &[Some(1)]);
    f.sink.reconnected(f.lower);
    f.brings(8, (1, 2), None, &[Some(2)]);
    assert_eq!(
        f.gauge(upper),
        (1, false),
        "no place was refused, so the lane was not emptied"
    );
}

#[test]
fn batch_1_begins_no_rank_whose_batch_0_brought_blocks() {
    let f = Ranked::new();
    let upper = f.upper();
    assert_eq!(f.live(1, 0, &[Some(1)]), BatchOutcome::Applied);
    let gap = f.live(1, 5, &[Some(6)]);
    assert!(matches!(gap, BatchOutcome::Gap { expected: 1, .. }));
    f.lays_anew(upper);
    assert_eq!(f.live(1, 1, &[Some(2)]), BatchOutcome::Applied);
    assert_eq!(
        f.gauge(upper),
        (1, true),
        "the replay does not bring batch 0"
    );
}

#[test]
fn a_lane_that_lacks_nothing_reads_healthy() {
    let f = Ranked::new();
    let upper = f.upper();
    for _ in 0..2 {
        f.sink.resync(f.lower, None, ResyncReason::Snapshot);
        for (sequence, hash) in [(9, 1), (10, 2)] {
            f.chunk(1, sequence, false, &[Some(hash)]);
        }
        assert_eq!(f.live(1, 11, &[Some(3)]), BatchOutcome::Applied);
        assert_eq!(f.gauge(upper), (3, false), "it stood in time");
    }

    let before: [(&str, &[Sent]); 4] = [
        ("nothing", &[]),
        ("a clear", &[None]),
        ("a block and its clear", &[Some(1), None]),
        ("a clear alone behind a block", &[None]),
    ];
    for (n, (name, events)) in before.into_iter().enumerate() {
        let f = Ranked::new();
        if n == 3 {
            f.live(1, 3, &[Some(1)]);
        }
        f.live(1, 4, events);
        let upper = f.upper();
        assert_eq!(f.live(1, 5, &[Some(2)]), BatchOutcome::Applied);
        assert_eq!(f.gauge(upper), (1, false), "{name}");
    }

    let f = Ranked::new();
    f.live(1, 0, &[Some(1)]);
    f.live(1, 1, &[Some(2)]);
    let upper = f.upper();
    f.sink.reconnected(f.lower);
    f.live(1, 0, &[Some(1)]);
    f.live(1, 1, &[Some(2)]);
    assert_eq!(f.gauge(upper), (2, false), "the history came again");
}

#[test]
fn a_mark_outlasts_a_resumed_stream_and_the_eviction_of_what_was_missed() {
    let (f, upper) = late();
    f.sink.reconnected(f.lower);
    assert_eq!(f.live(1, 6, &[Some(3)]), BatchOutcome::Applied);
    assert_eq!(f.gauge(upper), (2, true));
    // Block 1 was all it missed. A removal names a block, not how many are left.
    let gone = batch([Data::Removed(removed(&[1]))]);
    let outcome = f.sink.admit(f.lower, 1, facts(7), &gone);
    assert_eq!(outcome, BatchOutcome::Applied);
    assert_eq!(f.gauge(upper), (2, true));
}

#[test]
fn a_gap_counts_as_resyncing_beside_a_late_lane_that_does_not() {
    let (f, upper) = late();
    assert_eq!(f.live(0, 0, &[Some(1)]), BatchOutcome::Applied);
    assert_eq!(f.public(), (2, 0));
    assert!(matches!(
        f.live(1, 9, &[Some(3)]),
        BatchOutcome::Gap { expected: 6, .. }
    ));
    assert_eq!(f.live(1, 9, &[Some(3)]), BatchOutcome::Applied);
    assert_eq!((f.gauge(upper), f.public()), ((2, true), (1, 1)));
}

#[test]
fn each_late_start_is_said_once_with_the_address_masked() {
    use std::io;

    use crate::tests::logs::subscribe;

    #[derive(Clone, Default)]
    struct Log(Arc<Mutex<Vec<u8>>>);

    impl io::Write for Log {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0.lock().extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    let log = Log::default();
    let writer = log.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    let _kept = subscribe(subscriber);

    let f = Fixture::at(0, 1, Some(BLOCK_SIZE));
    let feed = feed_of(&f.sink, f.row, "grpc://user:secret@a:9000");
    let live = |sequence| feed.admit(f.row, 0, facts(sequence), &sent(&[Some(1)]));
    assert_eq!(live(4), BatchOutcome::Applied);
    feed.resync(f.row, None, ResyncReason::OutOfRange);
    for sequence in 5..8 {
        assert_eq!(live(sequence), BatchOutcome::Applied);
    }
    let log = String::from_utf8(log.0.lock().clone()).expect("utf8 log");
    let said: Vec<_> = log
        .lines()
        .filter(|line| line.contains("begins behind"))
        .collect();
    let [said] = said[..] else {
        panic!("one line, not {said:?}");
    };
    for part in [
        "INFO",
        "worker_url=grpc://***@a:9000",
        "rank=0",
        "sequence=5",
    ] {
        assert!(said.contains(part), "{part} in {said}");
    }
}

/// What a relay sends to a subscriber that starts at zero.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Keeps {
    History,
    Snapshot,
    /// Live batches alone.
    Nothing,
}

/// A relay of three ranks and the collector that reads it, as far as the sink sees them.
struct Relay {
    f: Ranked,
    rows: [Option<WorkerId>; 3],
    sent: [Vec<Sent>; 3],
    keeps: Keeps,
    publisher: u64,
    /// The first rank that has events. Where rank 0 has none, its place is never named.
    first: usize,
    /// The ranks that stored a block while no stream was open, since their last clear.
    unheard: [bool; 3],
    /// The ranks whose last clear reached no lane: no stream was open, or a gap refused it.
    lost_clear: [bool; 3],
    /// No row moves any more, so that each lane gets a batch behind its last start.
    settled: bool,
    hash: i64,
    random: u64,
}

impl Relay {
    fn new(seed: u64) -> Self {
        let f = Ranked::new();
        let rows = [Some(f.lower), None, None];
        let keeps = match seed % 3 {
            0 => Keeps::History,
            1 => Keeps::Snapshot,
            _ => Keeps::Nothing,
        };
        Self {
            f,
            rows,
            sent: Default::default(),
            keeps,
            publisher: 1,
            first: usize::from((seed / 3).is_multiple_of(3)),
            unheard: [false; 3],
            lost_clear: [false; 3],
            settled: false,
            hash: 0,
            random: seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1,
        }
    }

    fn below(&mut self, bound: usize) -> usize {
        self.random ^= self.random << 13;
        self.random ^= self.random >> 7;
        self.random ^= self.random << 17;
        usize::try_from(self.random >> 33).expect("31 bits") % bound
    }

    fn held(&self, rank: usize) -> Vec<Sent> {
        let sent = &self.sent[rank];
        let clear = sent.iter().rposition(Option::is_none);
        sent[clear.map_or(0, |clear| clear + 1)..].to_vec()
    }

    /// `false` where the collector starts over: this relay has nothing to close a gap with.
    fn hand(&self, rank: usize, sequence: usize, events: &[Sent], chunk: bool) -> bool {
        let number = u16::try_from(rank).expect("a rank");
        let sequence = u64::try_from(sequence).expect("a small number");
        let chunk = chunk.then_some(false);
        let place = (number, sequence);
        let outcome = self.f.brings(self.publisher, place, chunk, events);
        let gap = matches!(outcome, BatchOutcome::Gap { .. });
        assert!(!gap || self.keeps == Keeps::Nothing, "{:?}", self.keeps);
        !gap
    }

    fn reconnects(&mut self) {
        let place = self.f.sink.cursor(self.f.lower, 0);
        // A relay of several ranks refuses every place but zero, and another run's publisher.
        let refused = |place: KvCursor| {
            let known = [0, self.publisher].contains(&place.publisher_incarnation);
            place.applied > 0 || !known
        };
        if place.is_some_and(refused) {
            self.f.reset(ResyncReason::OutOfRange);
        }
        self.f.sink.reconnected(self.f.lower);
        if self.keeps == Keeps::Snapshot && self.sent.iter().any(|sent| !sent.is_empty()) {
            let lower = self.f.lower;
            self.f.sink.resync(lower, None, ResyncReason::Snapshot);
        }
        for rank in 0..3 {
            let count = self.sent[rank].len();
            match self.keeps {
                Keeps::History => {
                    for n in 0..count {
                        self.sometimes_moves_a_row();
                        self.hand(rank, n, &[self.sent[rank][n]], false);
                    }
                }
                Keeps::Snapshot if count > 0 => {
                    // Two chunks where the numbers allow it: the last bears the rank's sequence.
                    let held = self.held(rank);
                    let (first, rest) = held.split_at(if count > 1 { held.len() / 2 } else { 0 });
                    if !first.is_empty() {
                        self.sometimes_moves_a_row();
                        self.hand(rank, count - 2, first, true);
                    }
                    self.sometimes_moves_a_row();
                    self.hand(rank, count - 1, rest, true);
                }
                Keeps::Snapshot | Keeps::Nothing => {}
            }
        }
    }

    fn sometimes_moves_a_row(&mut self) {
        if !self.settled && self.below(12) == 0 {
            self.moves_a_row();
        }
    }

    fn moves_a_row(&mut self) {
        let rank = self.below(3);
        let stays = rank == 0 || self.below(2) == 0;
        match self.rows[rank] {
            Some(row) if stays => self.f.lays_anew(row),
            Some(row) => {
                self.f.leaves(row);
                self.rows[rank] = None;
            }
            None => {
                let (key, number) = if rank == 1 { (UPPER, 1) } else { (THIRD, 2) };
                self.rows[rank] = Some(self.f.write(rank_facts(key, URL, number)));
            }
        }
    }

    /// The engine stores a block of `rank`, or clears it. `false` where the stream had a gap.
    fn says(&mut self, rank: usize, stores: bool, connected: bool) -> bool {
        self.hash += 1;
        let event = stores.then_some(self.hash);
        self.sent[rank].push(event);
        self.unheard[rank] = stores && (self.unheard[rank] || !connected);
        let whole = !connected || self.hand(rank, self.sent[rank].len() - 1, &[event], false);
        if !stores {
            self.lost_clear[rank] = !connected || !whole;
        }
        if !whole {
            self.reconnects();
        }
        whole
    }

    /// The stream is lost, the engine restarts where `anew`, and sends some events meanwhile.
    fn loses_its_stream(&mut self, anew: bool) {
        if anew {
            self.publisher += 1;
            self.sent = Default::default();
            self.unheard = [false; 3];
            self.lost_clear = [false; 3];
        }
        for _ in 0..self.below(4) {
            let rank = self.first + self.below(3 - self.first);
            let stores = self.below(4) > 0;
            self.says(rank, stores, false);
        }
        self.reconnects();
    }
}

#[test]
fn in_any_order_a_lane_holds_its_engines_blocks_or_reads_degraded() {
    const ORDERS: u64 = 60;

    let (mut wrong, mut marks) = (Vec::new(), 0);
    for seed in 0..ORDERS {
        let mut relay = Relay::new(seed);
        let first = relay.first;
        for _ in 0..24 {
            let rank = first + relay.below(3 - first);
            match relay.below(12) {
                kind @ 0..=5 => {
                    relay.says(rank, kind < 5, true);
                }
                kind @ 6..=7 => relay.loses_its_stream(kind == 7),
                _ => relay.moves_a_row(),
            }
        }
        relay.settled = true;
        // A stream that starts over empties the lanes: each gets a batch behind the last one.
        let mut whole = false;
        while !whole {
            whole = true;
            for rank in first..3 {
                whole &= relay.says(rank, true, true);
            }
        }
        for rank in first..3 {
            let Some(row) = relay.rows[rank] else {
                continue;
            };
            let (blocks, marked) = relay.f.gauge(row);
            let lacks = blocks != relay.held(rank).len();
            marks += usize::from(marked);
            // A relay that keeps nothing sends nothing again. A block from while no stream was open
            // is a lack without a mark; a clear that is lost so, or in a gap, a mark without a lack.
            let untold = relay.keeps == Keeps::Nothing
                && match (lacks, marked) {
                    (true, false) => relay.unheard[rank],
                    (false, true) => relay.lost_clear[rank],
                    _ => false,
                };
            if marked != lacks && !untold {
                wrong.push((seed, rank, blocks, relay.held(rank).len(), marked));
            }
        }
    }
    assert_eq!(
        wrong,
        [],
        "(seed, rank, blocks, the engine's blocks, marked)"
    );
    assert!(marks > 0, "some lane begins late");
}
