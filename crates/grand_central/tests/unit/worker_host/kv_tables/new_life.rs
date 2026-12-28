//! A non-zero publisher incarnation clears old-life blocks across a reconnect at any sequence
//! (below, at, or past the old cursor), while matching incarnations resume incrementally and
//! legacy `incarnation == 0` preserves sequence-only rules. An abandoned snapshot empties the rank
//! and degrades it until it is whole again.

use std::collections::{BTreeMap, BTreeSet};

#[cfg(feature = "controller")]
use rustc_hash::FxHashMap;
use smg_worker::kv_events::port::{BatchFacts, BatchOutcome, ResyncReason, SnapshotChunk};

#[cfg(feature = "controller")]
use super::INDEX_WORKERS;
use super::{
    admitted, batch, chain, held, publishing, stored, Drive, Event, Kept, SequenceHash, WorkerId,
    ABANDONED_CURSOR, MODEL,
};

fn batch_with_incarnation(sequence: u64, publisher_incarnation: u64) -> BatchFacts {
    BatchFacts {
        publisher_incarnation,
        ..batch(sequence)
    }
}

fn after_a_reconnect_with_incarnations(
    old_incarnation: u64,
    new_incarnation: u64,
    seq: u64,
    outcome: BatchOutcome,
    keeps_old_blocks: bool,
) {
    let store = Kept::new();
    let id = publishing(&store, "w", 0);
    for old in 1..=3 {
        assert_eq!(
            store.drive(
                id,
                0,
                batch_with_incarnation(old, old_incarnation),
                &stored(None, &chain(&[old])),
            ),
            BatchOutcome::Applied
        );
    }
    store.reconnected(id);
    let own = 10 * seq;
    assert_eq!(
        store.drive(
            id,
            0,
            batch_with_incarnation(seq, new_incarnation),
            &stored(None, &chain(&[own])),
        ),
        outcome,
        "batch {seq} ({old_incarnation} -> {new_incarnation})"
    );
    let on_the_rank = |kept: bool| {
        if kept {
            BTreeMap::from([(id, 1)])
        } else {
            BTreeMap::new()
        }
    };
    for old in 1..=3 {
        assert_eq!(
            held(&store, MODEL, &[old]),
            on_the_rank(keeps_old_blocks),
            "batch {seq}, old block {old}"
        );
    }
    assert_eq!(
        held(&store, MODEL, &[own]),
        on_the_rank(outcome == BatchOutcome::Applied),
        "batch {seq}, its own block"
    );
}

#[test]
fn a_first_batch_after_a_reconnect_empties_the_rank_only_below_the_cursor() {
    let gap = BatchOutcome::Gap {
        expected: 4,
        received: 5,
    };
    for (seq, outcome, keeps_old_blocks) in [
        (2, BatchOutcome::Applied, false),
        (3, BatchOutcome::Skipped, true),
        (4, BatchOutcome::Applied, true),
        (5, gap, true),
    ] {
        after_a_reconnect_with_incarnations(0, 0, seq, outcome, keeps_old_blocks);
    }
}

#[test]
fn a_matching_nonzero_incarnation_resumes_incrementally_without_clearing() {
    let gap = BatchOutcome::Gap {
        expected: 4,
        received: 5,
    };
    for (seq, outcome, keeps_old_blocks) in [
        (2, BatchOutcome::Applied, false),
        (3, BatchOutcome::Skipped, true),
        (4, BatchOutcome::Applied, true),
        (5, gap, true),
    ] {
        after_a_reconnect_with_incarnations(101, 101, seq, outcome, keeps_old_blocks);
    }
}

#[test]
fn a_new_life_past_the_old_cursor_holds_no_block_of_the_old_life() {
    for seq in [2, 3, 4, 5] {
        after_a_reconnect_with_incarnations(101, 202, seq, BatchOutcome::Applied, false);
    }

    let store = Kept::new();
    let id = publishing(&store, "w", 0);
    for old in 1..=3 {
        assert_eq!(
            store.drive(
                id,
                0,
                batch_with_incarnation(old, 101),
                &stored(None, &chain(&[old])),
            ),
            BatchOutcome::Applied
        );
    }
    store.reconnected(id);
    assert_eq!(
        store.drive(
            id,
            0,
            batch_with_incarnation(4, 202),
            &stored(None, &chain(&[40])),
        ),
        BatchOutcome::Applied
    );
    assert_eq!(
        store.indexed_blocks(id, 0),
        1,
        "the new life holds one block; the old life's three are gone"
    );
    assert_eq!(store.resyncs(ResyncReason::PublisherRestart), 1);
    assert_eq!(
        store
            .cursor(id, 0)
            .map(|c| (c.applied, c.publisher_incarnation)),
        Some((4, 202))
    );
}

#[test]
fn an_abandoned_snapshot_preserves_incarnation_so_a_new_life_clears_the_old_ones_blocks() {
    let store = Kept::new();
    let id = publishing(&store, "w", 0);
    let partial = BatchFacts {
        sequence: 9,
        clears: false,
        snapshot: Some(SnapshotChunk {
            unknown_before: false,
        }),
        publisher_incarnation: 77,
    };
    store.resync(id, None, ResyncReason::Snapshot);
    assert_eq!(
        store.drive(id, 0, partial, &stored(None, &chain(&[1, 2, 3]))),
        BatchOutcome::Applied
    );

    store.resync(id, Some(0), ResyncReason::SnapshotAbandoned);
    assert_eq!(
        store
            .cursor(id, 0)
            .map(|c| (c.applied, c.publisher_incarnation, c.degraded)),
        Some((0, 77, true)),
        "abandoned snapshot resets sequence while retaining publisher_incarnation"
    );
    assert_eq!(held(&store, MODEL, &[1, 2, 3]), BTreeMap::new());

    assert_eq!(
        store.drive(
            id,
            0,
            batch_with_incarnation(12, 77),
            &stored(None, &chain(&[1, 2, 3])),
        ),
        BatchOutcome::Applied
    );
    assert_eq!(held(&store, MODEL, &[1, 2, 3]), BTreeMap::from([(id, 3)]));
    assert_eq!(store.resyncs(ResyncReason::PublisherRestart), 0);
    assert_eq!(
        store.drive(
            id,
            0,
            batch_with_incarnation(1, 99),
            &stored(None, &chain(&[7, 8])),
        ),
        BatchOutcome::Applied
    );
    assert_eq!(
        held(&store, MODEL, &[1, 2, 3]),
        BTreeMap::new(),
        "a new-life batch clears the old life's blocks"
    );
    assert_eq!(held(&store, MODEL, &[7, 8]), BTreeMap::from([(id, 2)]));
    assert_eq!(store.resyncs(ResyncReason::PublisherRestart), 1);
    assert_eq!(
        store
            .cursor(id, 0)
            .map(|c| (c.applied, c.publisher_incarnation, c.degraded)),
        Some((1, 99, false))
    );
}

fn snapshot_of(sequence: u64, unknown_before: bool) -> BatchFacts {
    BatchFacts {
        snapshot: Some(SnapshotChunk { unknown_before }),
        ..batch(sequence)
    }
}

/// The lane as the rows export it: `None` where it was not heard from.
fn assert_lane(store: &Kept, id: WorkerId, blocks: usize, degraded: Option<bool>) {
    let cursor = store.cursor(id, 0);
    assert_eq!(cursor.map(|cursor| cursor.degraded), degraded);
    assert_eq!(store.indexed_blocks(id, 0), blocks);
    #[cfg(feature = "controller")]
    {
        let marked = degraded == Some(true);
        assert_eq!(store.kv().lane_metrics().get(&id), Some(&(blocks, marked)));
        let summary = store.kv().summary(&[]);
        assert_eq!(
            (summary.live, summary.resyncing),
            (u32::from(degraded == Some(false)), u32::from(marked))
        );
    }
}

#[test]
fn a_new_life_in_the_first_batch_after_an_abandoned_snapshot_restarts_and_lifts_the_mark() {
    for (incarnation, restarts, degraded) in [(77, 0, true), (99, 1, false)] {
        let store = Kept::new();
        let id = publishing(&store, "w", 0);
        let partial = BatchFacts {
            publisher_incarnation: 77,
            ..snapshot_of(9, false)
        };
        store.resync(id, None, ResyncReason::Snapshot);
        assert_eq!(
            store.drive(id, 0, partial, &stored(None, &chain(&[1, 2, 3]))),
            BatchOutcome::Applied
        );
        store.resync(id, Some(0), ResyncReason::SnapshotAbandoned);
        assert_lane(&store, id, 0, Some(true));

        // Sequence 12 restarts nothing by itself: only the incarnation tells the lives apart.
        let first = batch_with_incarnation(12, incarnation);
        assert_eq!(
            store.drive(id, 0, first, &stored(None, &chain(&[7, 8]))),
            BatchOutcome::Applied
        );
        assert_eq!(store.resyncs(ResyncReason::PublisherRestart), restarts);
        assert_eq!(
            store
                .cursor(id, 0)
                .map(|c| (c.applied, c.publisher_incarnation)),
            Some((12, incarnation))
        );
        assert_lane(&store, id, 2, Some(degraded));
    }
}

#[test]
fn an_abandoned_snapshot_empties_the_rank_and_degrades_it_until_it_is_whole_again() {
    let clear = BatchFacts {
        clears: true,
        ..batch(10)
    };
    let recoveries = [
        ("a whole snapshot", snapshot_of(4, false), false),
        ("a snapshot joined late", snapshot_of(4, true), true),
        ("history from sequence 0", batch(0), false),
        ("a stream from sequence 1", batch(1), true),
        ("a stream from sequence 2", batch(2), true),
        ("a clear", clear, false),
    ];
    let (first, second) = (chain(&[1, 2, 3]), chain(&[7, 8]));
    for heard in [true, false] {
        for (recovery, facts, degraded) in recoveries {
            let store = Kept::new();
            let a = admitted(&store, "a");
            if heard {
                store.resync(a, None, ResyncReason::Snapshot);
                let chunk = snapshot_of(9, false);
                assert_eq!(
                    store.drive(a, 0, chunk, &stored(None, &first)),
                    BatchOutcome::Applied
                );
                store.resync(a, Some(1), ResyncReason::SnapshotAbandoned);
                assert_lane(&store, a, 3, Some(false));
            } else {
                assert_lane(&store, a, 0, None);
            }

            store.resync(a, Some(0), ResyncReason::SnapshotAbandoned);
            assert_eq!(store.cursor(a, 0), Some(ABANDONED_CURSOR));
            assert_lane(&store, a, 0, Some(true));
            assert_eq!(held(&store, MODEL, &[1, 2, 3]), BTreeMap::new());

            if facts.snapshot.is_some() {
                store.resync(a, None, ResyncReason::Snapshot);
            }
            assert_eq!(
                store.drive(a, 0, facts, &stored(None, &second)),
                BatchOutcome::Applied,
                "{recovery}"
            );
            assert_eq!(
                store.cursor(a, 0).map(|cursor| cursor.degraded),
                Some(degraded),
                "{recovery}, heard before: {heard}"
            );
            assert_lane(&store, a, 2, Some(degraded));

            store.resync(a, None, ResyncReason::SnapshotAbandoned);
            store.removed(a);
            assert_lane(&store, a, 0, None);

            store.resync(a, None, ResyncReason::SnapshotAbandoned);
            store.kv().forget(a);
            assert_eq!((store.cursor(a, 0), store.kv().lanes()), (None, 0));
            let row = store.row(a).expect("the row");
            assert!(store.kv().member(&row).is_none());
            assert_lane(&store, a, 0, None);
        }
    }
}

#[cfg(feature = "controller")]
#[test]
fn an_abandoned_snapshot_of_a_refused_row_leaves_its_refusal_and_the_full_index_alone() {
    let store = Kept::new();
    let rows: Vec<_> = (0..INDEX_WORKERS)
        .map(|n| admitted(&store, &format!("w{n}")))
        .collect();
    let over = admitted(&store, "over");
    store.drive(rows[0], 0, batch(1), &stored(None, &chain(&[1])));
    let reads = || {
        let tables = store.kv();
        (tables.lane_metrics(), tables.summary(&[]))
    };
    let before = reads();
    let refused = FxHashMap::from_iter([(over, (true, 1))]);
    assert_eq!(store.kv().refused_rows(), refused);

    store.resync(over, None, ResyncReason::SnapshotAbandoned);
    store.resync(over, Some(0), ResyncReason::SnapshotAbandoned);
    assert_eq!(store.kv().refused_rows(), refused);
    assert_eq!(reads(), before);
    assert_eq!(store.cursor(over, 0), None);

    let revision = store.row(rows[0]).expect("the row").revision;
    store.remove(rows[0], revision).expect("removed");
    let row = store.row(over).expect("the row");
    assert!(store.kv().member(&row).is_none());
    store.resync(over, None, ResyncReason::SnapshotAbandoned);
    assert_eq!(store.kv().lane_metrics().get(&over), Some(&(0, true)));
    assert_eq!(store.kv().refused_rows()[&over], (false, 1));
}

/// An engine by what it published: its batches from sequence 0, and the blocks it holds after them.
#[derive(Default)]
struct Publisher {
    batches: Vec<Vec<Event>>,
    holds: BTreeSet<u64>,
}

impl Publisher {
    const CONTENTS: u64 = 12;

    fn started(draw: &mut impl FnMut(u64) -> u64) -> Self {
        let mut engine = Self::default();
        for _ in 0..4 + draw(4) {
            engine.publish(draw);
        }
        engine
    }

    fn publish(&mut self, draw: &mut impl FnMut(u64) -> u64) {
        let content = 1 + draw(Self::CONTENTS);
        let events = match draw(12) {
            0 => {
                self.holds.clear();
                vec![Event::Cleared]
            }
            1..=4 if self.holds.remove(&content) => {
                vec![Event::Removed(vec![SequenceHash(content)])]
            }
            _ => {
                self.holds.insert(content);
                stored(None, &chain(&[content]))
            }
        };
        self.batches.push(events);
    }

    fn sequence(&self) -> u64 {
        self.batches.len() as u64 - 1
    }
}

/// What the lane was sent since it was last emptied, and whether that is all its engine holds.
#[derive(Default)]
struct Ledger {
    sent: BTreeSet<u64>,
    whole: bool,
    applied: u64,
}

impl Ledger {
    fn deliver(&mut self, store: &Kept, id: WorkerId, sequence: u64, events: &[Event]) {
        assert_eq!(
            store.drive(id, 0, batch(sequence), events),
            BatchOutcome::Applied
        );
        self.applied = sequence;
        for event in events {
            match event {
                Event::Stored { blocks, .. } => {
                    self.sent.extend(blocks.iter().map(|b| b.content_hash.0));
                }
                Event::Removed(hashes) => self.sent.retain(|c| !hashes.contains(&SequenceHash(*c))),
                Event::Cleared => {
                    self.sent.clear();
                    self.whole = true;
                }
            }
        }
    }

    /// Sends `shown` in chunks up to `through`, or gives up before one of them. Answers whether
    /// the snapshot was finished.
    fn snapshot(
        &mut self,
        (store, id): (&Kept, WorkerId),
        shown: &BTreeSet<u64>,
        (through, late): (u64, bool),
        draw: &mut impl FnMut(u64) -> u64,
    ) -> bool {
        let shown: Vec<u64> = shown.iter().copied().collect();
        let chunks = 1 + draw(4);
        let given_up = (draw(2) == 0).then(|| draw(chunks));
        for chunk in 0..chunks {
            if given_up == Some(chunk) {
                store.resync(id, None, ResyncReason::SnapshotAbandoned);
                *self = Self::default();
                return false;
            }
            if chunk == 0 {
                store.resync(id, None, ResyncReason::Snapshot);
                self.sent.clear();
            }
            let mine = shown.iter().skip(chunk as usize).step_by(chunks as usize);
            let events: Vec<Event> = mine
                .clone()
                .flat_map(|&content| stored(None, &chain(&[content])))
                .collect();
            let stamp = through + 1 + chunk - chunks;
            assert_eq!(
                store.drive(id, 0, snapshot_of(stamp, late), &events),
                BatchOutcome::Applied
            );
            self.sent.extend(mine);
        }
        (self.whole, self.applied) = (!late, through);
        true
    }
}

/// The lane is compared with the engine itself: where it does not read degraded, it holds exactly
/// what the engine holds, whatever was abandoned, joined late, cleared or replayed before, also where
/// the replay lost batch 0.
#[test]
fn a_lane_not_degraded_holds_what_its_engine_holds_across_random_snapshots() {
    let mut seen = [0_u32; 8];
    for seed in 1..=64_u64 {
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut draw = move |below: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % below
        };
        let store = Kept::new();
        let a = admitted(&store, "a");
        let mut engine = Publisher::started(&mut draw);
        let mut lane = Ledger::default();
        let (mut open, mut heard) = (false, false);
        for step in 0..80 {
            match (open, draw(10)) {
                (_, 0..=2) => {
                    let late = draw(3) == 0;
                    let mut shown = engine.holds.clone();
                    if late {
                        shown.retain(|_| draw(2) == 0);
                    }
                    let cut = (engine.sequence(), late);
                    open = lane.snapshot((&store, a), &shown, cut, &mut draw);
                    heard = true;
                    seen[usize::from(open) + usize::from(open && late)] += 1;
                }
                (false, 3) => {
                    if draw(2) == 0 {
                        engine = Publisher::started(&mut draw);
                    }
                    let lost = usize::from(heard && draw(2) == 0);
                    lane.whole = lost == 0;
                    for (sequence, events) in (0..).zip(&engine.batches).skip(lost) {
                        lane.deliver(&store, a, sequence, events);
                        let degraded = store.cursor(a, 0).expect("heard").degraded;
                        assert_eq!(degraded, !lane.whole, "seed {seed} batch {sequence}");
                    }
                    (open, heard) = (true, true);
                    seen[3 + lost] += 1;
                }
                (false, 4) if heard => {
                    engine.publish(&mut draw);
                    let events = engine.batches.last().expect("published");
                    lane.deliver(&store, a, engine.sequence(), events);
                    open = true;
                    seen[5] += 1;
                }
                (false, _) => engine.publish(&mut draw),
                (true, _) => {
                    engine.publish(&mut draw);
                    let events = engine.batches.last().expect("published");
                    let was_whole = lane.whole;
                    lane.deliver(&store, a, engine.sequence(), events);
                    seen[6] += 1;
                    seen[7] += u32::from(lane.whole && !was_whole);
                }
            }
            let at = format!("seed {seed} step {step}");
            let of_lane: BTreeSet<u64> = (1..=Publisher::CONTENTS)
                .filter(|content| held(&store, MODEL, &[*content]).contains_key(&a))
                .collect();
            assert_eq!(of_lane, lane.sent, "{at}");
            assert_lane(&store, a, lane.sent.len(), heard.then_some(!lane.whole));
            let cursor = store.cursor(a, 0).unwrap_or_default();
            assert_eq!(cursor.applied, lane.applied, "{at}");
            if open && !cursor.degraded {
                assert_eq!(of_lane, engine.holds, "{at}");
            }
        }
    }
    assert!(seen.iter().all(|&times| times > 20), "{seen:?}");
}
