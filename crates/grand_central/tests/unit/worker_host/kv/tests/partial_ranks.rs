//! Ranks that a relay's snapshot knows only in part, and rows that begin behind its chunk.

use smg_worker::common_proto::KvSnapshotChunk;

use super::{
    ranks::{rank_facts, Ranked, AGAIN, UPPER},
    *,
};

/// What an operator sees of rank 1's row: its gauge, and the rows that read live and resyncing.
type Seen = (bool, (u32, u32));
type Happens<'a> = &'a dyn Fn(&Ranked);
/// Lays a lane for rank 1, whose row stands, and names the row that has it.
type Lays<'a> = &'a dyn Fn(&Ranked, WorkerId) -> WorkerId;
const PARTIAL: Seen = (true, (1, 1));
const WHOLE: Seen = (false, (2, 0));

fn store(hash: i64) -> Data {
    Data::Stored(wide_store(hash, 16))
}

fn clear(owner: Option<&str>) -> Data {
    Data::Cleared(KvCacheCleared {
        ownership: owner.map(str::to_owned),
    })
}

impl Ranked {
    fn brings(&self, publisher: u64, (rank, sequence): (u16, u64), data: Data) -> BatchOutcome {
        let sent = batch([data]);
        let facts = BatchFacts {
            publisher_incarnation: publisher,
            ..facts_of(sequence, &sent)
        };
        self.sink.admit(self.lower, rank, facts, &sent)
    }

    /// The relay puts a clear ahead of its first chunk, whatever that chunk says of its rank.
    fn chunk(&self, publisher: u64, (rank, sequence): (u16, u64), first: bool, partial: bool) {
        let events = first.then(|| clear(None));
        let sent = KvEventBatch {
            snapshot: Some(KvSnapshotChunk::default()),
            ..batch(events)
        };
        let facts = BatchFacts {
            publisher_incarnation: publisher,
            snapshot: Some(SnapshotChunk {
                unknown_before: partial,
            }),
            ..facts_of(sequence, &sent)
        };
        self.sink.admit(self.lower, rank, facts, &sent);
    }

    fn resets(&self, reason: ResyncReason) {
        self.sink.resync(self.lower, None, reason);
    }

    /// A snapshot of both ranks through `through`, rank 1 first.
    fn snapshot(&self, publisher: u64, through: u64, partial: bool) {
        self.resets(ResyncReason::Snapshot);
        self.chunk(publisher, (1, through), true, partial);
        self.chunk(publisher, (0, through), false, false);
    }

    fn seen(&self, row: WorkerId) -> Seen {
        let summary = self.tables.summary(&[]);
        let degraded = self.tables.lane_metrics()[&row].1;
        (degraded, (summary.live, summary.resyncing))
    }

    /// A duplicate worker takes rank 1 over from `upper`, which leaves; names the duplicate's row.
    fn takes_over(&self, upper: WorkerId) -> WorkerId {
        let again = self.write(rank_facts(AGAIN, URL, 1));
        let objects = &self.host.objects;
        let revision = objects.read_row(upper).expect("the row").revision;
        assert!(objects.remove(&self.store, upper, revision).is_some());
        again
    }
}

#[test]
fn a_row_that_begins_behind_a_partial_chunk_reads_as_one_that_stood_for_it() {
    let begins = |at| {
        let f = Ranked::new();
        f.resets(ResyncReason::Snapshot);
        for step in 0..3 {
            if step == at {
                f.upper();
            }
            match step {
                0 => f.chunk(7, (1, 10), true, true),
                1 => f.chunk(7, (0, 10), false, false),
                _ => {}
            }
        }
        assert_eq!(f.brings(7, (1, 11), store(1)), BatchOutcome::Applied);
        f.seen(f.upper())
    };
    let seen = [
        ("ahead of the snapshot", begins(0)),
        ("between its chunks", begins(1)),
        ("behind the last", begins(2)),
    ];
    assert_eq!(seen.map(|(_, seen)| seen), [PARTIAL; 3], "{seen:?}");
}

#[test]
fn a_lane_that_begins_behind_a_partial_chunk_starts_partial_whatever_laid_it() {
    let silent = WorkerFacts {
        signals: Signals::default(),
        ..rank_facts(UPPER, URL, 1)
    };
    let renamed = WorkerFacts {
        models: vec!["renamed".into()],
        ..rank_facts(UPPER, URL, 1)
    };
    let laid: [(&str, Lays); 3] = [
        ("its events were off and are on again", &|f, upper| {
            assert_eq!(f.write(silent.clone()), upper);
            f.upper()
        }),
        ("its model changed", &|f, _| f.write(renamed.clone())),
        ("a duplicate took the rank over", &|f, upper| {
            f.takes_over(upper)
        }),
    ];
    for (name, lays) in laid {
        let f = Ranked::new();
        let upper = f.upper();
        f.snapshot(7, 10, true);
        let row = lays(&f, upper);
        assert_eq!(f.brings(7, (1, 11), store(1)), BatchOutcome::Applied);
        assert_eq!(f.seen(row), PARTIAL, "{name}");
    }
}

#[test]
fn what_ends_a_standing_rows_mark_ends_it_for_one_that_begins_later() {
    // The batch that ends it: its publisher, its number and its event.
    let ends = [
        ("a clear", (7, 11, clear(None))),
        ("a clear behind a gap", (7, 14, clear(None))),
        ("another publisher", (8, 5, store(1))),
        ("batch 0", (7, 0, store(1))),
        ("batch 1", (7, 1, store(1))),
    ];
    for (name, (publisher, sequence, data)) in ends {
        for stands in [true, false] {
            let f = Ranked::new();
            if stands {
                f.upper();
            }
            f.snapshot(7, 10, true);
            // Twice in both cases, as the replay that a gap asks for brings the batch again.
            for _ in 0..2 {
                f.brings(publisher, (1, sequence), data.clone());
            }
            let upper = f.upper();
            f.brings(publisher, (1, sequence + 1), store(2));
            assert_eq!(f.seen(upper), WHOLE, "{name}, stood: {stands}");
        }
    }

    let f = Ranked::new();
    f.snapshot(7, 10, true);
    f.snapshot(7, 20, false);
    let upper = f.upper();
    f.brings(7, (1, 21), store(1));
    assert_eq!(f.seen(upper), WHOLE, "the next snapshot");

    let f = Ranked::new();
    f.snapshot(7, 10, true);
    let newer = f.feed_at(URL);
    let upper = f.upper();
    let same = BatchFacts {
        publisher_incarnation: 7,
        ..facts(11)
    };
    for rank in [0, 1] {
        let sent = newer.admit(f.lower, rank, same, &wide(1, 16));
        assert_eq!(sent, BatchOutcome::Applied);
    }
    assert_eq!(f.seen(upper), WHOLE, "a newer feed");
}

#[test]
fn a_standing_rows_mark_that_ended_stays_ended() {
    let f = Ranked::new();
    let upper = f.upper();
    f.snapshot(0, 10, true);
    // A publisher without a name that begins again below its place, seen by the new connection.
    f.sink.reconnected(f.lower);
    for sequence in [5, 6] {
        assert_eq!(f.brings(0, (1, sequence), store(1)), BatchOutcome::Applied);
        assert_eq!(f.seen(upper), WHOLE);
    }
    let again = f.takes_over(upper);
    assert_eq!(f.brings(0, (1, 7), store(1)), BatchOutcome::Applied);
    assert_eq!(f.seen(again), WHOLE, "a row that took the rank over");
}

#[test]
fn a_partial_chunk_stands_until_the_relay_or_the_engine_says_more_of_its_rank() {
    let between: [(&str, Happens); 7] = [
        ("a stream that resumes", &|f| f.sink.reconnected(f.lower)),
        ("batches with a gap", &|f| {
            for sequence in [11, 14, 15] {
                f.brings(7, (1, sequence), store(1));
            }
        }),
        ("a clear behind a gap", &|f| {
            f.brings(7, (1, 14), clear(None));
        }),
        ("an old batch with a clear that the index applies", &|f| {
            f.brings(7, (1, 9), clear(Some("engine")));
        }),
        ("a clear of rank 0", &|f| {
            f.brings(7, (0, 11), clear(None));
        }),
        ("a clear the index does not apply", &|f| {
            f.brings(7, (1, 11), clear(Some("kvcr")));
        }),
        ("a snapshot left unfinished ahead of its chunk", &|f| {
            f.resets(ResyncReason::Snapshot);
            f.chunk(7, (0, 15), true, false);
            f.resets(ResyncReason::SnapshotAbandoned);
            f.sink.reconnected(f.lower);
        }),
    ];
    for (name, happens) in between {
        let f = Ranked::new();
        f.snapshot(7, 10, true);
        happens(&f);
        let upper = f.upper();
        assert_eq!(f.brings(7, (1, 16), store(2)), BatchOutcome::Applied);
        assert_eq!(f.seen(upper), PARTIAL, "{name}");
    }
}

/// One stream, told to an engine whose rank 1 stands from the start and to one whose rank 1
/// registers at some point.
struct Twins {
    stood: Ranked,
    late: Ranked,
    random: u64,
}

impl Twins {
    fn below(&mut self, bound: u64) -> u64 {
        self.random ^= self.random << 13;
        self.random ^= self.random >> 7;
        self.random ^= self.random << 17;
        (self.random >> 33) % bound
    }

    fn both(&self, tell: impl Fn(&Ranked)) {
        tell(&self.stood);
        tell(&self.late);
    }
}

#[test]
fn in_any_order_a_late_row_reads_as_one_that_stood() {
    let (mut marks, mut ends) = (0, 0);
    for seed in 0..80_u64 {
        let mut twins = Twins {
            stood: Ranked::new(),
            late: Ranked::new(),
            random: (seed + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1,
        };
        let stood = twins.stood.upper();
        let mut late = None;
        // Half of the relays name no publisher.
        let named = u64::from(seed.is_multiple_of(2));
        let (mut publisher, mut sequence) = (named, 0);
        let begins = twins.below(30);
        let mut marked = false;
        for step in 0..40 {
            if step == begins {
                late = Some(twins.late.upper());
            }
            // A publisher counts from 0 or 1, so nothing can be missing before that.
            let partial = twins.below(2) == 0 && sequence > 1;
            match twins.below(10) {
                0..=5 => {
                    sequence += 1;
                    let clears = twins.below(8) == 0;
                    let data = if clears { clear(None) } else { store(1) };
                    twins.both(|f| {
                        f.brings(publisher, (1, sequence), data.clone());
                    });
                }
                6 => twins.both(|f| f.snapshot(publisher, sequence, partial)),
                7 => twins.both(|f| {
                    f.resets(ResyncReason::Snapshot);
                    f.chunk(publisher, (1, sequence), true, partial);
                    f.resets(ResyncReason::SnapshotAbandoned);
                    f.sink.reconnected(f.lower);
                }),
                8 => twins.both(|f| f.sink.reconnected(f.lower)),
                _ => {
                    publisher += named;
                    sequence = twins.below(2 + 3 * named);
                    twins.both(|f| {
                        f.sink.reconnected(f.lower);
                        f.brings(publisher, (1, sequence), store(1));
                    });
                }
            }
            let read = |f: &Ranked, row| f.tables.cursor(row, 1).filter(|read| read.applied > 0);
            let Some(late) = late.and_then(|row| read(&twins.late, row)) else {
                continue;
            };
            let Some(stood) = read(&twins.stood, stood) else {
                continue;
            };
            assert_eq!(late, stood, "seed {seed}, step {step}");
            marks += usize::from(late.degraded);
            ends += usize::from(marked && !late.degraded);
            marked = late.degraded;
        }
    }
    assert!(marks > 0 && ends > 0, "{marks} marks, {ends} ends");
}
