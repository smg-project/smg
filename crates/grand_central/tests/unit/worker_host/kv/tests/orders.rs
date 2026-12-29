//! A relay of three ranks and the collector that reads it, as far as the sink sees them, under
//! random orders of stores, clears, registrations, new lanes and lost connections.

use super::{
    ranks::{rank_facts, Ranked, UPPER},
    *,
};

const THIRD: &str = "http://a:8000#2";
const RUNS: u64 = 40;

/// `Some` stores that block, `None` clears the rank.
type Sent = Option<i64>;

struct Relay {
    f: Ranked,
    rows: [Option<WorkerId>; 3],
    sent: [Vec<Sent>; 3],
    /// Serves its history from zero, or a snapshot where it is `false`.
    history: bool,
    asks: usize,
    starts: usize,
    /// No row moves any more: a lane laid behind its rank's last batch has nothing to ask with.
    settles: bool,
    random: u64,
}

impl Relay {
    fn new(seed: u64) -> Self {
        let f = Ranked::new();
        let rows = [Some(f.lower), None, None];
        Self {
            f,
            rows,
            sent: Default::default(),
            history: seed.is_multiple_of(2),
            asks: 0,
            starts: 1,
            settles: false,
            random: seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1,
        }
    }

    fn below(&mut self, bound: usize) -> usize {
        self.random ^= self.random << 13;
        self.random ^= self.random >> 7;
        self.random ^= self.random << 17;
        let drawn = usize::try_from(self.random >> 33).expect("31 bits");
        drawn % bound
    }

    fn held(&self, rank: usize) -> Vec<i64> {
        let sent = &self.sent[rank];
        let from = sent.iter().rposition(Option::is_none);
        let since = &sent[from.map_or(0, |clear| clear + 1)..];
        since.iter().flatten().copied().collect()
    }

    /// Hands one batch to the sink. `false` where the collector reconnects.
    fn hand(&mut self, rank: usize, sequence: usize, blocks: &[Sent], kind: (bool, bool)) -> bool {
        let (chunk, replayed) = kind;
        let events = blocks.iter().map(|sent| match sent {
            Some(hash) => Data::Stored(wide_store(*hash, 16)),
            None => Data::Cleared(KvCacheCleared::default()),
        });
        let sent = KvEventBatch {
            snapshot: chunk.then(KvSnapshotChunk::default),
            replayed,
            ..batch(events)
        };
        let sequence = u64::try_from(sequence).expect("a small number");
        let facts = BatchFacts {
            snapshot: chunk.then(SnapshotChunk::default),
            ..facts_of(sequence, &sent)
        };
        let number = u16::try_from(rank).expect("a rank");
        let outcome = self.f.sink.admit(self.f.lower, number, facts, &sent);
        if let BatchOutcome::Gap { expected, .. } = outcome {
            assert_eq!(expected, 0, "the relay loses no batch");
            self.asks += 1;
            assert!(self.asks <= self.starts, "one ask for each start of a lane");
            return false;
        }
        true
    }

    /// What the collector does from a lost connection or a gap until the relay's state is in.
    fn reconnects(&mut self) {
        let (sink, lower) = (Arc::clone(&self.f.sink), self.f.lower);
        loop {
            // A relay of several ranks refuses every place but zero.
            if sink.cursor(lower, 0).is_some_and(|place| place.applied > 0) {
                sink.resync(lower, None, ResyncReason::OutOfRange);
            }
            sink.reconnected(lower);
            if self.sent.iter().all(Vec::is_empty) {
                return;
            }
            let whole = if self.history {
                self.serves_history()
            } else {
                self.serves_snapshot()
            };
            if whole {
                return;
            }
        }
    }

    fn serves_history(&mut self) -> bool {
        (0..3).all(|rank| {
            (0..self.sent[rank].len()).all(|n| {
                self.sometimes_moves_a_row();
                let sent = self.sent[rank][n];
                self.hand(rank, n, &[sent], (false, true))
            })
        })
    }

    fn serves_snapshot(&mut self) -> bool {
        let (sink, lower) = (Arc::clone(&self.f.sink), self.f.lower);
        sink.resync(lower, None, ResyncReason::Snapshot);
        for rank in 0..3 {
            let Some(through) = self.sent[rank].len().checked_sub(1) else {
                continue;
            };
            let held: Vec<Sent> = self.held(rank).into_iter().map(Some).collect();
            let (first, rest) = held.split_at(if through == 0 { 0 } else { held.len() / 2 });
            let chunks = [first, rest];
            let skipped = usize::from(through == 0 || first.is_empty());
            for (n, blocks) in chunks.iter().enumerate().skip(skipped) {
                self.sometimes_moves_a_row();
                if !self.hand(rank, through + n - 1, blocks, (true, false)) {
                    sink.resync(lower, None, ResyncReason::SnapshotAbandoned);
                    return false;
                }
            }
        }
        true
    }

    fn sometimes_moves_a_row(&mut self) {
        if !self.settles && self.below(12) == 0 {
            self.moves_a_row();
        }
    }

    fn moves_a_row(&mut self) {
        let rank = self.below(3);
        let stays = rank == 0 || self.below(2) == 0;
        match self.rows[rank] {
            Some(row) if stays => {
                self.f.lays_anew(row);
                self.starts += 1;
            }
            Some(row) => {
                self.f.leaves(row);
                self.rows[rank] = None;
            }
            None => {
                let (key, number) = if rank == 1 { (UPPER, 1) } else { (THIRD, 2) };
                self.rows[rank] = Some(self.f.write(rank_facts(key, URL, number)));
                self.starts += 1;
            }
        }
    }

    fn says(&mut self, rank: usize, sent: Sent, connected: bool) {
        self.sent[rank].push(sent);
        let last = self.sent[rank].len() - 1;
        if connected && !self.hand(rank, last, &[sent], (false, false)) {
            self.reconnects();
        }
    }
}

#[test]
fn no_random_order_leaves_a_hole_in_a_lane_or_asks_without_end() {
    let (mut holes, mut asked) = (Vec::new(), 0);
    for seed in 0..RUNS {
        let mut relay = Relay::new(seed);
        let quiet = usize::from(seed.is_multiple_of(3));
        // The relay shows first that it can send every block again: before that no lane asks.
        let mut hash = 1;
        relay.says(quiet, Some(hash), false);
        relay.reconnects();
        for _ in 0..24 {
            let rank = quiet + relay.below(3 - quiet);
            hash += 1;
            match relay.below(10) {
                0..=4 => relay.says(rank, Some(hash), true),
                5 => relay.says(rank, None, true),
                6 => {
                    relay.says(rank, Some(hash), false);
                    relay.reconnects();
                }
                _ => relay.moves_a_row(),
            }
        }
        relay.settles = true;
        // Each lane gets a batch, so one that starts late has its turn to ask.
        for rank in quiet..3 {
            hash += 1;
            relay.says(rank, Some(hash), true);
        }
        for (rank, row) in relay.rows.iter().enumerate().skip(quiet) {
            let Some(row) = *row else { continue };
            let number = u16::try_from(rank).expect("a rank");
            let held = relay.f.tables.indexed_blocks(row, number);
            if held != relay.held(rank).len() || relay.f.reads_degraded(row, number) {
                holes.push((seed, rank, held, relay.held(rank).len()));
            }
        }
        asked += relay.asks;
    }
    assert!(asked > 0, "the orders reach the ask");
    assert_eq!(holes, [], "(seed, rank, blocks held, blocks of the engine)");
}
