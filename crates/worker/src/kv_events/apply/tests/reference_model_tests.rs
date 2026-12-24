//! Randomized reference-model suites for `apply_events` and `WorkerGroups`.
//! Default counts finish in a few seconds; raise via `KV_EVENTS_MODEL_*` env vars.

use std::{
    cell::RefCell,
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

use kv_index::{
    chain_prefix_hash, compute_request_content_hashes, request_prefix_hashes, ApplyError, Cap,
    ContentHash, GroupKind, GroupViews, SequenceHash, StoredBlock, WorkerGroups,
};

use super::{plain_model::*, *};
use crate::common_proto::{
    kv_cache_event, KvBlock, KvBlocksRemoved, KvBlocksStored, KvCacheCleared, KvCacheEvent,
    KvCacheLocality, KvCacheTier, KvEventBatch,
};

#[derive(Default)]
struct ModelHeld {
    prefixes: HashMap<SequenceHash, SequenceHash>,
}

impl HeldBlocks for ModelHeld {
    fn contains_key(&self, hash: SequenceHash) -> bool {
        self.prefixes.contains_key(&hash)
    }

    fn len(&self) -> usize {
        self.prefixes.len()
    }

    fn hashes(&self) -> Vec<SequenceHash> {
        let mut out: Vec<_> = self.prefixes.keys().copied().collect();
        out.sort_unstable();
        out
    }
}

struct ModelIndex {
    groups: GroupViews,
    prefix_counts: RefCell<HashMap<SequenceHash, usize>>,
    allow_special_hashes: bool,
}

impl ModelIndex {
    fn new(allow_special_hashes: bool) -> Self {
        Self {
            groups: GroupViews::new(),
            prefix_counts: RefCell::new(HashMap::new()),
            allow_special_hashes,
        }
    }

    fn score(&self, prefixes: &[SequenceHash]) -> u32 {
        let counts = self.prefix_counts.borrow();
        let mut depth = 0u32;
        for prefix in prefixes {
            if counts.get(prefix).copied().unwrap_or(0) > 0 {
                depth += 1;
            } else {
                break;
            }
        }
        depth
    }
}

impl BlockIndex for ModelIndex {
    type Held = ModelHeld;

    fn apply_stored(
        &self,
        worker: u32,
        blocks: &[StoredBlock],
        parent: Option<SequenceHash>,
        held: &mut ModelHeld,
    ) -> Result<(), ApplyError> {
        if self.allow_special_hashes
            && blocks
                .first()
                .is_some_and(|block| block.seq_hash == SequenceHash::from(EMPTY_CAP_HASH))
        {
            self.apply_cleared(worker, held);
            return Err(ApplyError::ArenaCapReached { placed: 0 });
        }
        let mut prev = match parent {
            Some(parent_hash) => match held.prefixes.get(&parent_hash) {
                Some(&prefix) => Some(prefix),
                None => return Err(ApplyError::ParentBlockNotFound),
            },
            None => None,
        };
        let take = if self.allow_special_hashes
            && blocks.len() >= 2
            && blocks
                .first()
                .is_some_and(|block| block.seq_hash == SequenceHash::from(PARTIAL_CAP_HASH))
        {
            1
        } else {
            blocks.len()
        };
        let mut counts = self.prefix_counts.borrow_mut();
        for block in &blocks[..take] {
            let prefix = match prev {
                Some(parent_prefix) => chain_prefix_hash(parent_prefix, block.content_hash),
                None => SequenceHash(block.content_hash.0),
            };
            if let Some(old) = held.prefixes.insert(block.seq_hash, prefix) {
                if let Some(count) = counts.get_mut(&old) {
                    *count -= 1;
                }
            }
            *counts.entry(prefix).or_insert(0) += 1;
            prev = Some(prefix);
        }
        if take < blocks.len() {
            Err(ApplyError::ArenaCapReached { placed: take })
        } else {
            Ok(())
        }
    }

    fn apply_removed(&self, worker: u32, hashes: &[SequenceHash], held: &mut ModelHeld) {
        let mut counts = self.prefix_counts.borrow_mut();
        let mut wipe = false;
        for &hash in hashes {
            if self.allow_special_hashes && hash == SequenceHash::from(WIPE_ON_REM_HASH) {
                wipe = true;
            }
            if let Some(old) = held.prefixes.remove(&hash) {
                if let Some(count) = counts.get_mut(&old) {
                    *count -= 1;
                }
            }
        }
        drop(counts);
        if wipe {
            self.apply_cleared(worker, held);
        }
    }

    fn apply_cleared(&self, _worker: u32, held: &mut ModelHeld) {
        let mut counts = self.prefix_counts.borrow_mut();
        for (_, old) in held.prefixes.drain() {
            if let Some(count) = counts.get_mut(&old) {
                *count -= 1;
            }
        }
    }

    fn groups(&self, worker: u32) -> Arc<WorkerGroups> {
        self.groups.get_or_create(worker)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ModelViewSnap {
    is_complete: bool,
    retained: usize,
    named: usize,
    pending: usize,
    dropped: u64,
    unnamed: u64,
    groups_sorted: Vec<(u32, GroupKind, u32, bool)>,
    groups_order: Vec<u32>,
    cap_depths: Vec<u32>,
    caps_full: Vec<Cap>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ModelSnap {
    held: Vec<SequenceHash>,
    copies: Vec<(SequenceHash, (u8, u8))>,
    block_of_record: Option<u32>,
    shown_main: bool,
    shown_non_main: Vec<u32>,
    shown_signal: Vec<u32>,
    view: Option<ModelViewSnap>,
    scores: Vec<u32>,
    core_counters: [u64; 22],
    group_blocks: u64,
    group_unplaced: u64,
}

fn core_from_code(counters: &WorkerIndexCounters) -> [u64; 22] {
    [
        counters.untracked_tier,
        counters.group_stores,
        counters.group_removals,
        counters.group_nameless,
        counters.group_dropped,
        counters.group_unnamed,
        counters.group_view_late,
        counters.tokenless_stores,
        counters.window_only_stores,
        counters.window_only_removals,
        counters.main_signal_dropped,
        counters.remote,
        counters.foreign_owner,
        counters.unknown_copy,
        counters.duplicate_copies,
        counters.capped_copies,
        counters.parentless_stores,
        counters.parentless_blocks,
        counters.cap_refused_stores,
        counters.cap_refused_blocks,
        counters.sub_block_stores,
        counters.sub_block_blocks,
    ]
}

fn core_from_model(counters: &ModelCounters) -> [u64; 22] {
    [
        counters.untracked_tier,
        counters.group_stores,
        counters.group_removals,
        counters.group_nameless,
        counters.group_dropped,
        counters.group_unnamed,
        counters.group_view_late,
        counters.tokenless_stores,
        counters.window_only_stores,
        counters.window_only_removals,
        counters.main_signal_dropped,
        counters.remote,
        counters.foreign_owner,
        counters.unknown_copy,
        counters.duplicate_copies,
        counters.capped_copies,
        counters.parentless_stores,
        counters.parentless_blocks,
        counters.cap_refused_stores,
        counters.cap_refused_blocks,
        counters.sub_block_stores,
        counters.sub_block_blocks,
    ]
}

fn model_tokens(id: u32, width: i32) -> Vec<u32> {
    let len = match width {
        4 => 4,
        8 => 8,
        16 => 16,
        32 => 32,
        _ => 4,
    };
    (0..len).map(|idx| 700 + id * 64 + idx as u32).collect()
}

fn model_probe_paths() -> Vec<(Vec<ContentHash>, Vec<SequenceHash>, usize)> {
    let mut paths = Vec::new();
    for width in [4usize, 8, 16, 32] {
        for id in 1u32..=6 {
            let tokens = model_tokens(id, width as i32);
            let contents = compute_request_content_hashes(&tokens, width);
            let prefixes = request_prefix_hashes(&contents);
            paths.push((contents, prefixes, width));
        }
        let mut chain = model_tokens(1, width as i32);
        chain.extend(model_tokens(2, width as i32));
        chain.extend(model_tokens(3, width as i32));
        let contents = compute_request_content_hashes(&chain, width);
        let prefixes = request_prefix_hashes(&contents);
        paths.push((contents, prefixes, width));
    }
    paths
}

fn snap_code<H: HeldBlocks>(
    wb: &WorkerIndexState<H>,
    paths: &[(Vec<ContentHash>, Vec<SequenceHash>, usize)],
    score_fn: impl Fn(&[ContentHash], &[SequenceHash]) -> u32,
) -> ModelSnap {
    let mut held = wb.blocks.hashes();
    held.sort_unstable();
    let mut copies: Vec<_> = wb
        .copies
        .iter()
        .map(|(&hash, entry)| (hash, (entry.device, entry.host)))
        .collect();
    copies.sort_unstable_by_key(|(hash, _)| *hash);
    let shown_non_main: Vec<u32> = ALL_PROBED_GROUPS
        .iter()
        .copied()
        .filter(|&group| wb.shown.knows_group(group))
        .collect();
    let shown_signal: Vec<u32> = ALL_PROBED_GROUPS
        .iter()
        .copied()
        .filter(|&group| wb.shown.is_main_signal(group))
        .collect();
    let scores = paths
        .iter()
        .map(|(contents, prefixes, _)| score_fn(contents, prefixes))
        .collect();
    let view = wb.groups.as_ref().map(|view| {
        let raw_groups = view.groups();
        let groups_order: Vec<u32> = raw_groups.iter().map(|group| group.index).collect();
        let mut groups_sorted: Vec<_> = raw_groups
            .iter()
            .map(|group| (group.index, group.kind, group.width, group.placed > 0))
            .collect();
        groups_sorted.sort_unstable_by_key(|(index, _, _, _)| *index);
        let caps_full: Vec<Cap> = paths
            .iter()
            .map(|(_, prefixes, width)| view.cap(prefixes, prefixes.len() as u32, *width))
            .collect();
        let cap_depths = caps_full.iter().map(|cap| cap.depth).collect();
        ModelViewSnap {
            is_complete: view.is_complete(),
            retained: view.retained_blocks(),
            named: view.named_blocks(),
            pending: view.pending_blocks(),
            dropped: view.dropped_blocks(),
            unnamed: view.unnamed_blocks(),
            groups_sorted,
            groups_order,
            cap_depths,
            caps_full,
        }
    });
    ModelSnap {
        held,
        copies,
        block_of_record: wb.block_of_record(),
        shown_main: wb.shown.main_shown,
        shown_non_main,
        shown_signal,
        view,
        scores,
        core_counters: core_from_code(&wb.counters),
        group_blocks: wb.counters.group_blocks,
        group_unplaced: wb.counters.group_unplaced,
    }
}

fn snap_model(
    worker: &ModelWorker,
    paths: &[(Vec<ContentHash>, Vec<SequenceHash>, usize)],
) -> ModelSnap {
    let mut held: Vec<_> = worker.held.keys().copied().collect();
    held.sort_unstable();
    let mut copies: Vec<_> = worker
        .copies
        .iter()
        .map(|(&hash, &entry)| (hash, entry))
        .collect();
    copies.sort_unstable_by_key(|(hash, _)| *hash);
    let shown_non_main: Vec<u32> = ALL_PROBED_GROUPS
        .iter()
        .copied()
        .filter(|&group| worker.shown.non_main.contains(&group))
        .collect();
    let shown_signal: Vec<u32> = ALL_PROBED_GROUPS
        .iter()
        .copied()
        .filter(|&group| worker.shown.main_signal.contains(&group))
        .collect();
    let scores = paths
        .iter()
        .map(|(_, prefixes, _)| worker.score(prefixes))
        .collect();
    let view = worker.groups.as_ref().map(|view| {
        let groups_order: Vec<u32> = view.groups.iter().map(|group| group.index).collect();
        let mut groups_sorted: Vec<_> = view
            .groups
            .iter()
            .map(|group| (group.index, group.kind, group.width, group.placed > 0))
            .collect();
        groups_sorted.sort_unstable_by_key(|(index, _, _, _)| *index);
        let caps_full: Vec<Cap> = paths
            .iter()
            .map(|(_, prefixes, width)| view.cap(prefixes, prefixes.len() as u32, *width))
            .collect();
        let cap_depths = caps_full.iter().map(|cap| cap.depth).collect();
        ModelViewSnap {
            is_complete: !view.incomplete,
            retained: view.retained_blocks(),
            named: view.named.len(),
            pending: view.pending.len(),
            dropped: view.dropped,
            unnamed: view.unnamed,
            groups_sorted,
            groups_order,
            cap_depths,
            caps_full,
        }
    });
    ModelSnap {
        held,
        copies,
        block_of_record: u32::try_from(worker.block_of_record)
            .ok()
            .filter(|&width| width > 0),
        shown_main: worker.shown.main_shown,
        shown_non_main,
        shown_signal,
        view,
        scores,
        core_counters: core_from_model(&worker.counters),
        group_blocks: worker.counters.group_blocks,
        group_unplaced: worker.counters.group_unplaced,
    }
}

fn drain_code_copies(view: Option<&Arc<WorkerGroups>>) -> Vec<(usize, usize, usize)> {
    let mut trace = Vec::new();
    if let Some(view) = view {
        for &group in TRACKED_PROBED_GROUPS {
            for &hash in PROBED_HASHES {
                for _ in 0..MODEL_COPIES_CAP {
                    view.group_removed(group, &[SequenceHash::from(hash)]);
                    trace.push((
                        view.retained_blocks(),
                        view.named_blocks(),
                        view.pending_blocks(),
                    ));
                }
            }
        }
    }
    trace
}

fn drain_model_copies(view: Option<&mut ModelGroups>) -> Vec<(usize, usize, usize)> {
    let mut trace = Vec::new();
    if let Some(view) = view {
        for &group in TRACKED_PROBED_GROUPS {
            for &hash in PROBED_HASHES {
                for _ in 0..MODEL_COPIES_CAP {
                    view.removed(&[group], &[SequenceHash::from(hash)]);
                    trace.push((view.retained_blocks(), view.named.len(), view.pending.len()));
                }
            }
        }
    }
    trace
}

fn assert_strict_compat(code: &ModelSnap, strict: &ModelSnap, label: &str) {
    assert_eq!(code.held, strict.held, "{label}: held");
    assert_eq!(code.copies, strict.copies, "{label}: copies");
    assert_eq!(code.block_of_record, strict.block_of_record, "{label}: bor");
    assert_eq!(
        (code.shown_main, &code.shown_non_main, &code.shown_signal),
        (
            strict.shown_main,
            &strict.shown_non_main,
            &strict.shown_signal
        ),
        "{label}: shown"
    );
    assert_eq!(code.scores, strict.scores, "{label}: scores");
    assert_eq!(
        code.core_counters, strict.core_counters,
        "{label}: counters"
    );
    assert!(
        code.group_unplaced <= strict.group_unplaced,
        "{label}: unplaced {} > {}",
        code.group_unplaced,
        strict.group_unplaced
    );
    assert!(
        code.group_blocks >= strict.group_blocks,
        "{label}: group_blocks {} < {}",
        code.group_blocks,
        strict.group_blocks
    );
    match (&code.view, &strict.view) {
        (None, None) => {}
        (Some(cv), Some(sv)) => {
            assert_eq!(
                (
                    cv.is_complete,
                    cv.retained,
                    cv.named,
                    cv.pending,
                    cv.dropped,
                    cv.unnamed,
                    &cv.groups_sorted,
                    &cv.cap_depths,
                ),
                (
                    sv.is_complete,
                    sv.retained,
                    sv.named,
                    sv.pending,
                    sv.dropped,
                    sv.unnamed,
                    &sv.groups_sorted,
                    &sv.cap_depths,
                ),
                "{label}: view state"
            );
        }
        _ => panic!("{label}: view presence mismatch"),
    }
}

fn gen_tier_and_level(rng: &mut Xoshiro) -> (Option<i32>, Option<i32>) {
    match rng.range(10) {
        0 => (None, None),
        1 => (None, Some(0)),
        2 => (None, Some(1)),
        3 => (None, Some(2)),
        4 => (None, Some(3)),
        5 => (
            Some(KvCacheTier::Unspecified as i32),
            Some(rng.pick(&[0, 1, 2, 3])),
        ),
        6 => (Some(KvCacheTier::Device as i32), None),
        7 => (Some(KvCacheTier::Host as i32), Some(2)),
        8 => (Some(KvCacheTier::Disk as i32), Some(0)),
        _ => (Some(KvCacheTier::External as i32), None),
    }
}

fn gen_model_event(rng: &mut Xoshiro, allow_special: bool) -> KvCacheEvent {
    let hashes: &[i64] = if allow_special {
        &[
            1,
            2,
            3,
            4,
            5,
            6,
            EMPTY_CAP_HASH,
            PARTIAL_CAP_HASH,
            WIPE_ON_REM_HASH,
        ]
    } else {
        PROBED_HASHES
    };
    let widths: &[i32] = &[-1, 0, 4, 8, 16, 32];
    let non_main_kinds: &[&str] = &[
        "mamba",
        "sliding_window",
        "sliding_window_mla",
        "custom_unk",
    ];

    let roll = rng.range(100);
    if roll < 3 {
        return KvCacheEvent {
            event_id: 1,
            data: None,
        };
    }
    if roll < 10 {
        let ownership = match rng.range(5) {
            0 => Some("kvcr".to_string()),
            1 => Some("KVCR".to_string()),
            2 => Some("engine".to_string()),
            _ => None,
        };
        return KvCacheEvent {
            event_id: 1,
            data: Some(kv_cache_event::Data::Cleared(KvCacheCleared { ownership })),
        };
    }
    if roll < 45 {
        let count = match rng.range(10) {
            0 => 0,
            1..=4 => 1,
            5..=7 => 2 + rng.range(3),
            _ => 5 + rng.range(4),
        };
        let block_hashes: Vec<i64> = (0..count).map(|_| rng.pick(hashes)).collect();
        let (tier, cache_level) = gen_tier_and_level(rng);
        let group_idx = rng.chance(5, 6).then(|| rng.pick(ALL_PROBED_GROUPS));
        let ownership = rng
            .chance(1, 14)
            .then(|| rng.pick(&["kvcr", "KVCR"]).to_string());
        let locality = match rng.range(14) {
            0 => Some(KvCacheLocality::Remote as i32),
            1 => Some(KvCacheLocality::Local as i32),
            _ => None,
        };
        return remove_event(KvBlocksRemoved {
            block_hashes,
            cache_level,
            tier,
            group_idx,
            locality,
            ownership,
            ..Default::default()
        });
    }

    let width = rng.pick(widths);
    let count = match rng.range(12) {
        0 => 0,
        1..=6 => 1,
        7..=10 => 2,
        _ => 3 + rng.range(2),
    };
    let (kind, window, group_idx, token_mode) = match rng.range(12) {
        0..=3 => (
            Some(rng.pick(&MODEL_MAIN_KINDS).to_string()),
            None,
            rng.chance(4, 5).then(|| rng.pick(&[0, 1, 2, 15, 20, 64])),
            if rng.chance(5, 6) { 2 } else { rng.range(2) },
        ),
        4..=8 => {
            let selected = rng.pick(non_main_kinds);
            let window = MODEL_WINDOW_KINDS
                .contains(&selected)
                .then(|| rng.pick(&[0, 5, 16, 64]));
            let group = rng.chance(5, 6).then(|| rng.pick(ALL_PROBED_GROUPS));
            let mode = if rng.chance(1, 5) { 2 } else { 0 };
            (Some(selected.to_string()), window, group, mode)
        }
        _ => (
            None,
            None,
            rng.chance(4, 5).then(|| rng.pick(ALL_PROBED_GROUPS)),
            rng.range(3),
        ),
    };
    let (tier, cache_level) = gen_tier_and_level(rng);
    let blocks: Vec<KvBlock> = (0..count)
        .map(|block_idx| {
            let hash = rng.pick(hashes);
            let has_tokens = match token_mode {
                2 => true,
                1 => block_idx == 0,
                _ => false,
            };
            let token_ids = if has_tokens {
                model_tokens(((hash.unsigned_abs() % 6) as u32) + 1, width)
            } else {
                Vec::new()
            };
            KvBlock {
                block_hash: hash,
                token_ids,
                block_size: width,
                cache_level: (block_idx == 0).then_some(cache_level).flatten(),
                ..Default::default()
            }
        })
        .collect();
    let parent_block_hash = match rng.range(6) {
        0 => Some(rng.pick(PROBED_HASHES)),
        1 => Some(999),
        _ => None,
    };
    let ownership = rng
        .chance(1, 14)
        .then(|| rng.pick(&["kvcr", "KVCR"]).to_string());
    let locality = rng.chance(1, 14).then_some(KvCacheLocality::Remote as i32);
    store_event(KvBlocksStored {
        blocks,
        parent_block_hash,
        tier,
        group_idx,
        kv_cache_spec_kind: kind,
        kv_cache_spec_sliding_window: window,
        ownership,
        locality,
        ..Default::default()
    })
}

fn gen_model_batch(
    rng: &mut Xoshiro,
    seq: u64,
    incarnation: u64,
    allow_special: bool,
) -> KvEventBatch {
    let len = 1 + rng.range(9);
    let events: Vec<_> = (0..len)
        .map(|_| gen_model_event(rng, allow_special))
        .collect();
    let replayed = rng.chance(1, 3);
    let timestamp = if rng.chance(3, 4) {
        1_700_000_000.0
    } else {
        0.0
    };
    KvEventBatch {
        events,
        sequence_number: seq,
        timestamp,
        publisher_incarnation: incarnation,
        replayed,
        ..Default::default()
    }
}

fn apply_code_stream<I: BlockIndex>(
    batches: &[KvEventBatch],
    worker: u32,
    indexer: &I,
    wb: &mut WorkerIndexState<I::Held>,
) -> Vec<bool> {
    let mut cur_incarnation = 0u64;
    let mut lag_present = Vec::with_capacity(batches.len());
    for batch in batches {
        if batch.publisher_incarnation != 0 {
            if cur_incarnation != 0 && batch.publisher_incarnation != cur_incarnation {
                apply_cleared(worker, indexer, wb);
            }
            cur_incarnation = batch.publisher_incarnation;
        }
        let stats = apply_batch_measured(batch, "http://w-model:8000", worker, indexer, wb);
        lag_present.push(stats.lag.is_some());
    }
    lag_present
}

fn model_env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

#[test]
fn plain_model_multi_batch_rank_restart_and_replayed() {
    let cases = model_env_usize("KV_EVENTS_MODEL_CASES", 1_500);
    let paths = model_probe_paths();
    let mut rng = Xoshiro::new(SEED_MULTI);

    for case_idx in 0..cases {
        let num_batches = 2 + rng.range(5);
        let mut incarnation = 1u64;
        let mut seq = 0u64;
        let mut batches = Vec::with_capacity(num_batches);
        for batch_idx in 0..num_batches {
            if batch_idx > 0 && rng.chance(1, 5) {
                incarnation += 1;
                seq = 0;
            }
            seq += 1;
            batches.push(gen_model_batch(&mut rng, seq, incarnation, true));
        }

        let indexer = ModelIndex::new(true);
        let mut wb = WorkerIndexState::default();
        let code_lags = apply_code_stream(&batches, 0, &indexer, &mut wb);
        let code_snap = snap_code(&wb, &paths, |_, prefixes| indexer.score(prefixes));
        let code_drain = drain_code_copies(wb.groups.as_ref());

        let mut rule_model = ModelWorker::new(ModelMode::BarrierRuns, true);
        let rule_lags: Vec<bool> = batches
            .iter()
            .map(|batch| rule_model.apply_batch(batch))
            .collect();
        let rule_snap = snap_model(&rule_model, &paths);
        let rule_drain = drain_model_copies(rule_model.groups.as_mut());

        let mut strict_model = ModelWorker::new(ModelMode::StrictNoDefer, true);
        for batch in &batches {
            strict_model.apply_batch(batch);
        }
        let strict_snap = snap_model(&strict_model, &paths);
        let strict_drain = drain_model_copies(strict_model.groups.as_mut());

        assert_eq!(code_lags, rule_lags, "case {case_idx}: replayed lag diff");
        assert_eq!(code_snap, rule_snap, "case {case_idx}: rule model diff");
        assert_eq!(code_drain, rule_drain, "case {case_idx}: rule copies diff");
        assert_strict_compat(&code_snap, &strict_snap, &format!("case {case_idx}"));
        assert_eq!(
            code_drain, strict_drain,
            "case {case_idx}: strict copies diff"
        );
    }
}

#[test]
fn plain_model_pending_cap_zero_one_and_many_free_slots() {
    let cases = model_env_usize("KV_EVENTS_MODEL_CAP_CASES", 120);
    let paths = model_probe_paths();
    let mut rng = Xoshiro::new(SEED_CAP);
    let base_target = MODEL_PENDING_CAP - 4;

    let make_seed = || {
        let mut init_main = stored_width(500, 16, &model_tokens(1, 16), None);
        init_main.group_idx = Some(0);
        init_main.kv_cache_spec_kind = Some("full_attention".to_string());
        let mut events = [
            store_event(init_main),
            group_store(1, Some("mamba"), None, &[10_000_000]),
            group_store(2, Some("mamba"), None, &[10_000_000]),
            group_store(3, Some("mamba"), None, &[10_000_000]),
            group_store(15, Some("mamba"), None, &[10_000_000]),
            group_store(16, Some("mamba"), None, &[9_999_991]),
            group_store(64, Some("mamba"), None, &[9_999_992]),
        ];
        for event in &mut events[1..] {
            if let Some(kv_cache_event::Data::Stored(stored)) = &mut event.data {
                stored.blocks[0].block_size = 16;
            }
        }
        events
    };
    let seed_events = make_seed();
    let drop_extra = [
        removal_in(2, 10_000_000),
        removal_in(3, 10_000_000),
        removal_in(15, 10_000_000),
    ];

    let ix = ModelIndex::new(true);
    let mut wb = WorkerIndexState::default();
    apply_events(&seed_events, 0, &ix, &mut wb);
    apply_events(&drop_extra, 0, &ix, &mut wb);
    let view = wb.groups.clone().expect("group view");
    const CHUNK: i64 = 1 << 16;
    let mut next_hash = 10_000_001i64;
    for _ in 0..64 {
        let before = view.pending_blocks();
        if before >= base_target {
            break;
        }
        let need = (base_target - before).min(CHUNK as usize) as i64;
        let hashes: Vec<i64> = (next_hash..next_hash + need).collect();
        let mut fill = group_store(1, Some("mamba"), None, &hashes);
        if let Some(kv_cache_event::Data::Stored(stored)) = &mut fill.data {
            for block in &mut stored.blocks {
                block.block_size = 16;
            }
        }
        apply_events(&[fill], 0, &ix, &mut wb);
        next_hash += need;
        if view.pending_blocks() == before {
            break;
        }
    }
    assert_eq!(view.pending_blocks(), base_target);

    let mut rule_model = ModelWorker::new(ModelMode::BarrierRuns, true);
    rule_model.apply_events(&seed_events);
    rule_model.apply_events(&drop_extra);
    let model_view = rule_model.groups.as_mut().expect("model view");
    let mut fill_hash = 10_000_001i64;
    while model_view.pending.len() < base_target {
        model_view
            .pending
            .insert(SequenceHash::from(fill_hash), BTreeMap::from([(1u32, 1u8)]));
        fill_hash += 1;
    }

    let cleanup_hashes = vec![
        1, 2, 3, 4, 5, 6, 20_000_000, 20_000_001, 20_000_002, 20_000_003,
    ];
    let mut cleanup = vec![
        remove_event(KvBlocksRemoved {
            block_hashes: cleanup_hashes.clone(),
            group_idx: Some(0),
            tier: Some(KvCacheTier::Device as i32),
            ..Default::default()
        }),
        remove_event(KvBlocksRemoved {
            block_hashes: cleanup_hashes.clone(),
            group_idx: Some(0),
            tier: Some(KvCacheTier::Host as i32),
            ..Default::default()
        }),
    ];
    for &group in TRACKED_PROBED_GROUPS {
        cleanup.push(remove_event(KvBlocksRemoved {
            block_hashes: cleanup_hashes.clone(),
            group_idx: Some(group),
            ..Default::default()
        }));
    }

    for case_idx in 0..cases {
        for _ in 0..MODEL_COPIES_CAP {
            apply_events(&cleanup, 0, &ix, &mut wb);
            rule_model.apply_events(&cleanup);
        }
        wb.block_of_record = 16;
        wb.record_before_clear = 0;
        rule_model.block_of_record = 16;
        rule_model.record_before_clear = 0;

        let free_slots = match case_idx % 4 {
            0 => 0usize,
            1 => 1,
            2 => 2,
            _ => 4,
        };
        let mut seeded = Vec::new();
        for slot_idx in 0..(4 - free_slots) {
            let hash = if slot_idx == 0 && rng.chance(2, 3) {
                1i64
            } else if slot_idx == 1 && rng.chance(1, 2) {
                2i64
            } else {
                20_000_000 + slot_idx as i64
            };
            seeded.push(hash);
        }
        if !seeded.is_empty() {
            let mut seed_store = group_store(1, Some("mamba"), None, &seeded);
            if let Some(kv_cache_event::Data::Stored(stored)) = &mut seed_store.data {
                for block in &mut stored.blocks {
                    block.block_size = 16;
                }
            }
            apply_events(std::slice::from_ref(&seed_store), 0, &ix, &mut wb);
            rule_model.apply_events(std::slice::from_ref(&seed_store));
        }
        assert_eq!(view.pending_blocks(), MODEL_PENDING_CAP - free_slots);
        assert_eq!(
            rule_model
                .groups
                .as_ref()
                .expect("model view")
                .pending
                .len(),
            MODEL_PENDING_CAP - free_slots
        );

        let batch_len = 3 + rng.range(8);
        let mut batch = Vec::with_capacity(batch_len);
        for _ in 0..batch_len {
            let mut event = gen_model_event(&mut rng, false);
            if model_owned_clear(&event) {
                event = KvCacheEvent {
                    event_id: 1,
                    data: Some(kv_cache_event::Data::Cleared(KvCacheCleared {
                        ownership: Some("kvcr".to_string()),
                    })),
                };
            }
            if let Some(kv_cache_event::Data::Stored(stored)) = &mut event.data {
                if stored
                    .kv_cache_spec_kind
                    .as_deref()
                    .is_some_and(|kind| MODEL_MAIN_KINDS.contains(&kind))
                {
                    stored.group_idx = Some(0);
                } else if stored.kv_cache_spec_kind.is_some() && stored.group_idx == Some(0) {
                    stored.group_idx = Some(1);
                }
                stored.blocks.truncate(2);
                for block in &mut stored.blocks {
                    if block.block_hash > 4 {
                        block.block_hash = 1 + (block.block_hash % 4);
                    }
                    if !block.token_ids.is_empty() {
                        block.token_ids = model_tokens(block.block_hash as u32, block.block_size);
                    }
                }
            }
            if let Some(kv_cache_event::Data::Removed(removed)) = &mut event.data {
                for hash in &mut removed.block_hashes {
                    if *hash > 4 {
                        *hash = 1 + (*hash % 4);
                    }
                }
            }
            batch.push(event);
        }

        let dropped_code0 = view.dropped_blocks();
        let dropped_model0 = rule_model.groups.as_ref().expect("model view").dropped;
        apply_events(&batch, 0, &ix, &mut wb);
        rule_model.apply_events(&batch);

        let model_view = rule_model.groups.as_ref().expect("model view");
        let code_caps: Vec<Cap> = paths
            .iter()
            .map(|(_, prefixes, width)| view.cap(prefixes, prefixes.len() as u32, *width))
            .collect();
        let model_caps: Vec<Cap> = paths
            .iter()
            .map(|(_, prefixes, width)| model_view.cap(prefixes, prefixes.len() as u32, *width))
            .collect();
        assert_eq!(
            (
                view.dropped_blocks() - dropped_code0,
                view.pending_blocks(),
                view.retained_blocks(),
                view.named_blocks(),
                &code_caps,
            ),
            (
                model_view.dropped - dropped_model0,
                model_view.pending.len(),
                model_view.retained_blocks(),
                model_view.named.len(),
                &model_caps,
            ),
            "cap case {case_idx} (free={free_slots})"
        );
    }
}

#[test]
fn plain_model_real_chain_index_multi_batch() {
    let cases = model_env_usize("KV_EVENTS_MODEL_CHAIN_CASES", 80);
    let paths = model_probe_paths();
    let mut rng = Xoshiro::new(SEED_CHAIN);

    for case_idx in 0..cases {
        let num_batches = 2 + rng.range(4);
        let mut incarnation = 1u64;
        let mut seq = 0u64;
        let mut batches = Vec::with_capacity(num_batches);
        for batch_idx in 0..num_batches {
            if batch_idx > 0 && rng.chance(1, 5) {
                incarnation += 1;
                seq = 0;
            }
            seq += 1;
            batches.push(gen_model_batch(&mut rng, seq, incarnation, false));
        }

        let indexer = KvIndex::chain();
        let worker = indexer.intern_worker("http://w-chain:8000").unwrap();
        let mut wb = WorkerIndexState::default();
        let code_lags = apply_code_stream(&batches, worker, &indexer, &mut wb);
        let code_snap = snap_code(&wb, &paths, |contents, _| {
            overlap(&indexer, worker, contents)
        });
        let code_drain = drain_code_copies(wb.groups.as_ref());

        let mut rule_model = ModelWorker::new(ModelMode::BarrierRuns, false);
        let rule_lags: Vec<bool> = batches
            .iter()
            .map(|batch| rule_model.apply_batch(batch))
            .collect();
        let rule_snap = snap_model(&rule_model, &paths);
        let rule_drain = drain_model_copies(rule_model.groups.as_mut());

        assert_eq!(code_lags, rule_lags, "chain case {case_idx}: lag diff");
        assert_eq!(code_snap, rule_snap, "chain case {case_idx}: rule diff");
        assert_eq!(code_drain, rule_drain, "chain case {case_idx}: copies diff");
    }
}

#[test]
fn plain_model_worker_groups_direct_and_restart_cap() {
    let cases = model_env_usize("KV_EVENTS_MODEL_GROUPS_CASES", 1_000);
    let cap_cases = model_env_usize("KV_EVENTS_MODEL_GROUPS_CAP_CASES", 60);
    let mut rng = Xoshiro::new(SEED_GROUPS);

    let contents: Vec<ContentHash> = (0..6u64).map(|idx| ContentHash(500 + idx)).collect();
    let prefixes = request_prefix_hashes(&contents);
    let group_pool: &[u32] = &[0, 1, 2, 15];
    let hash_pool: &[SequenceHash] = &[
        SequenceHash(1),
        SequenceHash(2),
        SequenceHash(3),
        SequenceHash(4),
        SequenceHash(5),
        SequenceHash(6),
    ];

    for case_idx in 0..cases {
        let code = WorkerGroups::new();
        let mut model = ModelGroups::default();
        let ops = 5 + rng.range(20);
        for _ in 0..ops {
            match rng.range(10) {
                0 => {
                    let group = rng.pick(group_pool);
                    let kind = match rng.range(5) {
                        0 => Some(GroupKind::State),
                        1 => Some(GroupKind::SlidingWindow {
                            window: rng.pick(&[0, 16, 64]),
                        }),
                        2 => Some(GroupKind::Main),
                        3 => Some(GroupKind::Unknown),
                        _ => None,
                    };
                    let width = rng.pick(&[0, 16, 32]);
                    code.learn(group, kind, width);
                    model.learn(group, kind, width);
                }
                1..=2 => {
                    let parent = rng.chance(1, 3).then(|| rng.pick(hash_pool));
                    let len = 1 + rng.range(3);
                    let blocks: Vec<(SequenceHash, ContentHash)> = (0..len)
                        .map(|_| (rng.pick(hash_pool), rng.pick(&contents)))
                        .collect();
                    assert_eq!(
                        code.main_stored(parent, &blocks),
                        model.main_stored(parent, &blocks),
                        "groups case {case_idx}: main_stored"
                    );
                }
                3 => {
                    let len = rng.range(4);
                    let hashes: Vec<_> = (0..len).map(|_| rng.pick(hash_pool)).collect();
                    code.main_removed(&hashes);
                    model.main_removed(&hashes);
                }
                4..=5 => {
                    let mut mask = 0u16;
                    let mut groups_list = Vec::new();
                    for &group in group_pool {
                        if rng.chance(1, 2) {
                            mask |= 1u16 << group;
                            groups_list.push(group);
                        }
                    }
                    let len = rng.range(4);
                    let hashes: Vec<_> = (0..len).map(|_| rng.pick(hash_pool)).collect();
                    assert_eq!(
                        code.stored(mask, &hashes),
                        model.stored(&groups_list, &hashes),
                        "groups case {case_idx}: stored"
                    );
                }
                6..=7 => {
                    let mut mask = 0u16;
                    let mut groups_list = Vec::new();
                    for &group in group_pool {
                        if rng.chance(1, 2) {
                            mask |= 1u16 << group;
                            groups_list.push(group);
                        }
                    }
                    let len = rng.range(4);
                    let hashes: Vec<_> = (0..len).map(|_| rng.pick(hash_pool)).collect();
                    code.removed(mask, &hashes);
                    model.removed(&groups_list, &hashes);
                }
                8 => {
                    code.restarted();
                    model.restarted();
                }
                _ => {
                    code.clear();
                    model.clear();
                }
            }
        }
        assert_eq!(
            (
                code.is_complete(),
                code.retained_blocks(),
                code.named_blocks(),
                code.pending_blocks(),
                code.dropped_blocks(),
                code.unnamed_blocks(),
                code.cap(&prefixes, prefixes.len() as u32, 16),
            ),
            (
                !model.incomplete,
                model.retained_blocks(),
                model.named.len(),
                model.pending.len(),
                model.dropped,
                model.unnamed,
                model.cap(&prefixes, prefixes.len() as u32, 16),
            ),
            "groups case {case_idx}: summary"
        );
        for &group in group_pool {
            for &hash in hash_pool {
                for _ in 0..MODEL_COPIES_CAP {
                    code.group_removed(group, &[hash]);
                    model.removed(&[group], &[hash]);
                    assert_eq!(
                        (
                            code.retained_blocks(),
                            code.named_blocks(),
                            code.pending_blocks()
                        ),
                        (
                            model.retained_blocks(),
                            model.named.len(),
                            model.pending.len()
                        ),
                        "groups case {case_idx}: copy drain"
                    );
                }
            }
        }
    }

    let code = WorkerGroups::new();
    let mut model = ModelGroups::default();
    for &group in group_pool {
        code.learn(group, Some(GroupKind::State), 16);
        model.learn(group, Some(GroupKind::State), 16);
    }
    let filler_target = MODEL_PENDING_CAP - 3;
    let filler: Vec<SequenceHash> = (100_000..100_000 + filler_target as u64)
        .map(SequenceHash)
        .collect();
    assert_eq!(code.waiting(1u16 << 1, &filler), filler_target);
    for &hash in &filler {
        model.pending.insert(hash, BTreeMap::from([(1u32, 1u8)]));
    }

    let test_hashes: Vec<SequenceHash> = (1..=10u64).map(SequenceHash).collect();
    for case_idx in 0..cap_cases {
        for _ in 0..MODEL_COPIES_CAP {
            code.main_removed(&test_hashes);
            model.main_removed(&test_hashes);
            code.removed(0xFFFF, &test_hashes);
            model.removed(group_pool, &test_hashes);
        }
        let free = match case_idx % 3 {
            0 => 0usize,
            1 => 1,
            _ => 3,
        };
        let extra_fill = 3 - free;
        for idx in 0..extra_fill {
            let hash = SequenceHash(50_000 + idx as u64);
            code.group_stored(1, &[hash]);
            model.stored(&[1], &[hash]);
        }
        for _ in 0..12 {
            let hash = rng.pick(&test_hashes);
            let content = rng.pick(&contents);
            match rng.range(5) {
                0..=1 => {
                    code.main_stored(None, &[(hash, content)]);
                    model.main_stored(None, &[(hash, content)]);
                }
                2 => {
                    let group = rng.pick(group_pool);
                    code.group_stored(group, &[hash]);
                    model.stored(&[group], &[hash]);
                }
                3 => {
                    code.main_removed(&[hash]);
                    model.main_removed(&[hash]);
                }
                _ => {
                    let group = rng.pick(group_pool);
                    code.group_removed(group, &[hash]);
                    model.removed(&[group], &[hash]);
                }
            }
        }
        code.restarted();
        model.restarted();
        assert_eq!(
            (
                code.pending_blocks(),
                code.dropped_blocks(),
                code.retained_blocks()
            ),
            (model.pending.len(), model.dropped, model.retained_blocks()),
            "groups cap case {case_idx}: after restart"
        );
        for &hash in &test_hashes {
            assert_eq!(
                code.main_stored(None, &[(hash, contents[0])]),
                model.main_stored(None, &[(hash, contents[0])]),
                "groups cap case {case_idx}: promote {hash:?}"
            );
        }
        for &group in group_pool {
            for &hash in &test_hashes {
                for _ in 0..MODEL_COPIES_CAP {
                    code.group_removed(group, &[hash]);
                    model.removed(&[group], &[hash]);
                    assert_eq!(
                        (code.retained_blocks(), code.pending_blocks()),
                        (model.retained_blocks(), model.pending.len()),
                        "groups cap case {case_idx}: post-promote drain"
                    );
                }
            }
        }
        for idx in 0..extra_fill {
            let hash = SequenceHash(50_000 + idx as u64);
            code.group_removed(1, &[hash]);
            model.removed(&[1], &[hash]);
        }
    }
}
