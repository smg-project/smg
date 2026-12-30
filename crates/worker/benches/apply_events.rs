//! Whole KV event batches through `apply_events`, over a real `ChainIndex`, with 32 workers in turn.
//!
//! To count a row's instructions, build with `cargo bench -p smg-worker --features runtime --bench
//! apply_events --no-run` and run the program it names:
//! `valgrind --tool=callgrind --dump-after='*criterion::bencher::*Bencher*::iter*' <program> --bench
//! --profile-time 1 '^<row>$'`. Each profile holds a batch of 1, 2, 4, ... iterations; the figure is what
//! the last one has over the one before it, divided by the iterations of the one before.
#![expect(
    clippy::expect_used,
    reason = "a bench: a set-up step that fails ends the run"
)]

use std::{hint::black_box, sync::Arc};

use criterion::{criterion_group, criterion_main, Criterion};
use kv_index::{
    ApplyError, ChainBlockMap, ChainIndex, GroupViews, SequenceHash, StoredBlock, WorkerGroups,
};
use smg_worker::{
    common_proto::{
        kv_cache_event, KvBlock, KvBlocksRemoved, KvBlocksStored, KvCacheCleared, KvCacheEvent,
        KvCacheTier,
    },
    kv_events::apply::{apply_events, BlockIndex, HeldBlocks, WorkerIndexState},
};

const WORKERS: usize = 32;
const WIDTH: i64 = 16;
const FULL: (Option<&str>, Option<u32>) = (Some("full_attention"), Some(0));
const WINDOW: (Option<&str>, Option<u32>) = (Some("sliding_window"), Some(1));

#[derive(Default)]
struct Held(ChainBlockMap);

impl HeldBlocks for Held {
    fn contains_key(&self, hash: SequenceHash) -> bool {
        self.0.contains_key(hash)
    }
    fn len(&self) -> usize {
        self.0.len()
    }
    fn hashes(&self) -> Vec<SequenceHash> {
        self.0.iter().map(|(hash, _)| hash).collect()
    }
}

struct Index {
    chain: ChainIndex,
    views: GroupViews,
}

impl BlockIndex for Index {
    type Held = Held;
    fn apply_stored(
        &self,
        worker: u32,
        blocks: &[StoredBlock],
        parent: Option<SequenceHash>,
        held: &mut Held,
    ) -> Result<(), ApplyError> {
        self.chain.apply_stored(worker, blocks, parent, &mut held.0)
    }
    fn apply_removed(&self, worker: u32, hashes: &[SequenceHash], held: &mut Held) {
        self.chain.apply_removed(worker, hashes, &mut held.0);
    }
    fn apply_cleared(&self, worker: u32, held: &mut Held) {
        self.chain.apply_cleared(worker, &mut held.0);
    }
    fn groups(&self, worker: u32) -> Arc<WorkerGroups> {
        self.views.get_or_create(worker)
    }
}

fn event(data: kv_cache_event::Data) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 1,
        data: Some(data),
    }
}

/// One store of `hashes` in order, with or without their tokens.
fn store((kind, group): (Option<&str>, Option<u32>), hashes: &[i64], tokens: bool) -> KvCacheEvent {
    let blocks = hashes
        .iter()
        .map(|&hash| KvBlock {
            block_hash: hash,
            token_ids: if tokens {
                (0..WIDTH).map(|i| (hash * WIDTH + i) as u32).collect()
            } else {
                Vec::new()
            },
            block_size: WIDTH as i32,
            ..Default::default()
        })
        .collect();
    event(kv_cache_event::Data::Stored(KvBlocksStored {
        blocks,
        group_idx: group,
        kv_cache_spec_kind: kind.map(str::to_string),
        kv_cache_spec_sliding_window: (group == Some(1)).then_some(1024),
        ..Default::default()
    }))
}

fn remove((_, group): (Option<&str>, Option<u32>), hashes: &[i64]) -> KvCacheEvent {
    event(kv_cache_event::Data::Removed(KvBlocksRemoved {
        block_hashes: hashes.to_vec(),
        group_idx: group,
        ..Default::default()
    }))
}

fn on_host(events: &[KvCacheEvent]) -> Vec<KvCacheEvent> {
    let mut events = events.to_vec();
    for event in &mut events {
        let tier = match &mut event.data {
            Some(kv_cache_event::Data::Stored(stored)) => &mut stored.tier,
            Some(kv_cache_event::Data::Removed(removed)) => &mut removed.tier,
            _ => continue,
        };
        *tier = Some(KvCacheTier::Host as i32);
    }
    events
}

struct Fleet {
    index: Index,
    workers: Vec<(u32, WorkerIndexState<Held>)>,
    turn: usize,
}

impl Fleet {
    /// `kept` is held by one more worker throughout, so the tree keeps its shape.
    fn new(kept: &[KvCacheEvent]) -> Self {
        let index = Index {
            chain: ChainIndex::with_max_workers(64),
            views: GroupViews::new(),
        };
        let resident = index.chain.intern_worker("resident").expect("worker id");
        apply_events(kept, resident, &index, &mut WorkerIndexState::default());
        let workers = (0..WORKERS)
            .map(|w| {
                (
                    index
                        .chain
                        .intern_worker(&format!("worker-{w}"))
                        .expect("worker id"),
                    WorkerIndexState::default(),
                )
            })
            .collect();
        Self {
            index,
            workers,
            turn: 0,
        }
    }

    fn apply(&mut self, batches: &[Vec<KvCacheEvent>]) {
        let (worker, state) = &mut self.workers[self.turn % WORKERS];
        for batch in batches {
            apply_events(black_box(batch), *worker, &self.index, state);
        }
        self.turn += 1;
    }

    /// The first life of a worker: no state and no view are left from the turn before.
    fn live(&mut self, batches: &[Vec<KvCacheEvent>]) {
        let (worker, state) = &mut self.workers[self.turn % WORKERS];
        *state = WorkerIndexState::default();
        self.index.views.remove(*worker);
        for batch in batches {
            apply_events(black_box(batch), *worker, &self.index, state);
        }
        self.turn += 1;
    }

    fn holds(&self) -> Vec<(usize, usize)> {
        self.workers
            .iter()
            .map(|(worker, state)| {
                let view = self.index.views.get(*worker);
                (
                    state.blocks.len(),
                    view.map_or(0, |view| view.retained_blocks() + view.pending_blocks()),
                )
            })
            .collect()
    }
}

fn row(
    c: &mut Criterion,
    name: &str,
    kept: &[KvCacheEvent],
    batches: &[Vec<KvCacheEvent>],
    left: (usize, Option<usize>),
) {
    let mut fleet = Fleet::new(kept);
    for _ in 0..16 * WORKERS {
        fleet.apply(batches);
    }
    let as_left =
        |held: &(usize, usize)| held.0 == left.0 && left.1.is_none_or(|blocks| blocks == held.1);
    assert!(
        fleet.holds().iter().all(as_left),
        "{name}: {:?}",
        fleet.holds()[0]
    );
    c.bench_function(&format!("apply_events/{name}"), |b| {
        b.iter(|| fleet.apply(batches));
    });
}

fn event_rows(c: &mut Criterion) {
    let singles = |to: i64| 1..=to;
    let mains =
        |to: i64| -> Vec<KvCacheEvent> { singles(to).map(|h| store(FULL, &[h], true)).collect() };

    let alone = (None, None);
    let batch: Vec<_> = singles(32)
        .map(|h| store(alone, &[h], true))
        .chain(singles(32).map(|h| remove(alone, &[h])))
        .collect();
    row(
        c,
        "main_group_alone/64_events",
        &mains(32),
        &[batch],
        (0, Some(0)),
    );

    let batch: Vec<_> = singles(32)
        .map(|h| store(WINDOW, &[h], true))
        .chain(singles(32).map(|h| remove(WINDOW, &[h])))
        .collect();
    row(
        c,
        "window_group_alone/64_events",
        &mains(32),
        &[batch],
        (0, Some(0)),
    );

    let pairs = |to: i64| -> Vec<KvCacheEvent> {
        singles(to)
            .flat_map(|h| [store(WINDOW, &[h], false), store(FULL, &[h], true)])
            .collect()
    };
    let gone = |to: i64| -> Vec<KvCacheEvent> {
        singles(to)
            .flat_map(|h| [remove(WINDOW, &[h]), remove(FULL, &[h])])
            .collect()
    };
    row(
        c,
        "blocks_held_already/64_events",
        &mains(32),
        &[pairs(32)],
        (32, Some(32)),
    );
    row(
        c,
        "new_blocks_removed_in_the_next_batch/64_blocks",
        &mains(64),
        &[pairs(64), gone(64)],
        (0, Some(0)),
    );
    let life: Vec<_> = singles(64)
        .flat_map(|h| {
            [
                store(FULL, &[h], true),
                store(WINDOW, &[h], false),
                remove(WINDOW, &[h]),
                remove(FULL, &[h]),
            ]
        })
        .collect();
    // Here and on the host the view's blocks are left unchecked: a worker that applies group stores last,
    // or does not tell the tiers apart, keeps some.
    row(
        c,
        "new_blocks_removed_in_their_batch/64_blocks",
        &mains(64),
        &[life],
        (0, None),
    );

    // A prompt of 88 blocks in one event a group, as the chain rows of `match_insert` have it.
    let prompt: Vec<i64> = (1..=88).collect();
    let tail: Vec<i64> = prompt.iter().rev().copied().collect();
    let kept = [store(FULL, &prompt, true)];
    row(
        c,
        "whole_prompt/main_group_alone/88_blocks",
        &kept,
        &[
            vec![store(alone, &prompt, true)],
            vec![remove(alone, &tail)],
        ],
        (0, Some(0)),
    );
    let both = vec![store(WINDOW, &prompt, false), store(FULL, &prompt, true)];
    row(
        c,
        "whole_prompt/held_already/88_blocks",
        &kept,
        std::slice::from_ref(&both),
        (88, Some(88)),
    );
    let gone = vec![remove(WINDOW, &tail), remove(FULL, &tail)];
    row(
        c,
        "whole_prompt/new/88_blocks",
        &kept,
        &[both.clone(), gone.clone()],
        (0, Some(0)),
    );
    let (both_on_host, gone_on_host) = (on_host(&both), on_host(&gone));
    row(
        c,
        "whole_prompt/new_on_the_host/88_blocks",
        &kept,
        &[both_on_host.clone(), gone_on_host.clone()],
        (0, None),
    );
    // Each block gets a copy on the host and then loses the one on the device.
    row(
        c,
        "whole_prompt/offloaded/88_blocks",
        &kept,
        &[both, both_on_host, gone, gone_on_host],
        (0, None),
    );
    row(
        c,
        "whole_prompt/window_gone_before_main_names_it/88_blocks",
        &kept,
        &[vec![
            store(WINDOW, &prompt, false),
            remove(WINDOW, &tail),
            store(FULL, &prompt, true),
            remove(FULL, &tail),
        ]],
        (0, None),
    );

    // A window-only worker's blocks move to the view at its first main store.
    let signal: Vec<_> = singles(256).map(|h| store(WINDOW, &[h], true)).collect();
    let clear = event(kv_cache_event::Data::Cleared(KvCacheCleared::default()));
    let lives = [signal, vec![store(FULL, &[999], true)], vec![clear]];
    let mut fleet = Fleet::new(&mains(256));
    for _ in 0..2 * WORKERS {
        fleet.live(&lives);
    }
    fleet.live(&lives[..2]);
    assert_eq!(
        fleet.holds()[0],
        (1, 256),
        "the signal's blocks wait in the view"
    );
    let (worker, state) = &mut fleet.workers[0];
    apply_events(&lives[2], *worker, &fleet.index, state);
    c.bench_function("apply_events/first_life_with_a_restart/256_blocks", |b| {
        b.iter(|| fleet.live(&lives));
    });
}

criterion_group!(benches, event_rows);
criterion_main!(benches);
