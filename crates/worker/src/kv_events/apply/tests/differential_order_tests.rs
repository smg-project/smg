use std::{cell::RefCell, collections::HashMap};

use kv_index::{chain_prefix_hash, request_prefix_hashes, Cap, GroupViews};

use super::*;

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut word = self.0;
        word = (word ^ (word >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        word = (word ^ (word >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        word ^ (word >> 31)
    }

    fn range(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }

    fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.range(items.len())]
    }
}

/// Triggers an emptying `ArenaCapReached` when a store's first block hash equals `EMPTY_HASH`.
const EMPTY_HASH: i64 = 99;
/// Wipes `held` during removal when a removed hash equals `CLEAR_ON_REM_HASH`.
const CLEAR_ON_REM_HASH: i64 = 98;

#[derive(Default)]
struct FakeHeld {
    prefixes: HashMap<SequenceHash, SequenceHash>,
}

impl HeldBlocks for FakeHeld {
    fn contains_key(&self, hash: SequenceHash) -> bool {
        self.prefixes.contains_key(&hash)
    }

    fn len(&self) -> usize {
        self.prefixes.len()
    }

    fn hashes(&self) -> Vec<SequenceHash> {
        self.prefixes.keys().copied().collect()
    }
}

struct FakeIndex {
    groups: GroupViews,
    prefix_counts: RefCell<HashMap<SequenceHash, usize>>,
}

impl FakeIndex {
    fn new() -> Self {
        Self {
            groups: GroupViews::new(),
            prefix_counts: RefCell::new(HashMap::new()),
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

impl BlockIndex for FakeIndex {
    type Held = FakeHeld;

    fn apply_stored(
        &self,
        worker: u32,
        blocks: &[StoredBlock],
        parent: Option<SequenceHash>,
        held: &mut FakeHeld,
    ) -> Result<(), ApplyError> {
        if blocks
            .first()
            .is_some_and(|block| block.seq_hash == SequenceHash::from(EMPTY_HASH))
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
        let mut counts = self.prefix_counts.borrow_mut();
        for block in blocks {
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
        Ok(())
    }

    fn apply_removed(&self, worker: u32, hashes: &[SequenceHash], held: &mut FakeHeld) {
        let mut counts = self.prefix_counts.borrow_mut();
        let mut wipe = false;
        for &hash in hashes {
            if hash == SequenceHash::from(CLEAR_ON_REM_HASH) {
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

    fn apply_cleared(&self, _worker: u32, held: &mut FakeHeld) {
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
struct CoreCounters {
    untracked_tier: u64,
    group_stores: u64,
    group_removals: u64,
    group_nameless: u64,
    group_dropped: u64,
    group_unnamed: u64,
    group_view_late: u64,
    tokenless_stores: u64,
    window_only_stores: u64,
    window_only_removals: u64,
    main_signal_dropped: u64,
    remote: u64,
    foreign_owner: u64,
    unknown_copy: u64,
    duplicate_copies: u64,
    capped_copies: u64,
    parentless_stores: u64,
    parentless_blocks: u64,
    cap_refused_stores: u64,
    cap_refused_blocks: u64,
    sub_block_stores: u64,
    sub_block_blocks: u64,
}

impl From<WorkerIndexCounters> for CoreCounters {
    fn from(counters: WorkerIndexCounters) -> Self {
        Self {
            untracked_tier: counters.untracked_tier,
            group_stores: counters.group_stores,
            group_removals: counters.group_removals,
            group_nameless: counters.group_nameless,
            group_dropped: counters.group_dropped,
            group_unnamed: counters.group_unnamed,
            group_view_late: counters.group_view_late,
            tokenless_stores: counters.tokenless_stores,
            window_only_stores: counters.window_only_stores,
            window_only_removals: counters.window_only_removals,
            main_signal_dropped: counters.main_signal_dropped,
            remote: counters.remote,
            foreign_owner: counters.foreign_owner,
            unknown_copy: counters.unknown_copy,
            duplicate_copies: counters.duplicate_copies,
            capped_copies: counters.capped_copies,
            parentless_stores: counters.parentless_stores,
            parentless_blocks: counters.parentless_blocks,
            cap_refused_stores: counters.cap_refused_stores,
            cap_refused_blocks: counters.cap_refused_blocks,
            sub_block_stores: counters.sub_block_stores,
            sub_block_blocks: counters.sub_block_blocks,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ViewSnapshot {
    is_complete: bool,
    retained: usize,
    named: usize,
    pending: usize,
    dropped: u64,
    unnamed: u64,
    groups: Vec<(u32, GroupKind, u32, bool)>,
    caps: Vec<Cap>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct StateSnapshot {
    held: Vec<SequenceHash>,
    copies: Vec<(SequenceHash, (u8, u8))>,
    block_of_record: Option<u32>,
    shown: GroupsShown,
    view: Option<ViewSnapshot>,
    counters: CoreCounters,
    scores: Vec<u32>,
}

impl StateSnapshot {
    fn without_cap_by(&self) -> Self {
        let mut copy = self.clone();
        if let Some(view) = &mut copy.view {
            for cap in &mut view.caps {
                cap.by = None;
            }
        }
        copy
    }
}

fn tokens_for(id: u32, width: i32) -> Vec<u32> {
    let len = match width {
        0 | 4 => 4,
        16 => 16,
        32 => 32,
        other => other.max(4) as usize,
    };
    (0..len)
        .map(|offset| id * 100 + offset as u32 + 1)
        .collect()
}

fn probe_paths() -> Vec<(Vec<ContentHash>, Vec<SequenceHash>, usize)> {
    let mut paths = Vec::new();
    for width in [4usize, 16, 32] {
        for id in 1u32..=4 {
            let tokens = tokens_for(id, width as i32);
            let contents = compute_request_content_hashes(&tokens, width);
            let prefixes = request_prefix_hashes(&contents);
            paths.push((contents, prefixes, width));
        }
        let mut chain = tokens_for(1, width as i32);
        chain.extend(tokens_for(2, width as i32));
        let contents = compute_request_content_hashes(&chain, width);
        let prefixes = request_prefix_hashes(&contents);
        paths.push((contents, prefixes, width));
    }
    paths
}

fn snapshot_state<H: HeldBlocks>(
    worker_blocks: &WorkerIndexState<H>,
    paths: &[(Vec<ContentHash>, Vec<SequenceHash>, usize)],
    score_fn: impl Fn(&[ContentHash], &[SequenceHash]) -> u32,
) -> StateSnapshot {
    let mut held = worker_blocks.blocks.hashes();
    held.sort_unstable();
    let mut copies: Vec<_> = worker_blocks
        .copies
        .iter()
        .map(|(&hash, copies)| (hash, (copies.device, copies.host)))
        .collect();
    copies.sort_unstable_by_key(|(hash, _)| *hash);
    let scores = paths
        .iter()
        .map(|(contents, prefixes, _)| score_fn(contents, prefixes))
        .collect();
    let view = worker_blocks.groups.as_ref().map(|view| {
        let mut groups: Vec<_> = view
            .groups()
            .into_iter()
            .map(|group| (group.index, group.kind, group.width, group.placed > 0))
            .collect();
        groups.sort_unstable_by_key(|(index, _, _, _)| *index);
        let caps = paths
            .iter()
            .map(|(_, prefixes, block_size)| view.cap(prefixes, prefixes.len() as u32, *block_size))
            .collect();
        ViewSnapshot {
            is_complete: view.is_complete(),
            retained: view.retained_blocks(),
            named: view.named_blocks(),
            pending: view.pending_blocks(),
            dropped: view.dropped_blocks(),
            unnamed: view.unnamed_blocks(),
            groups,
            caps,
        }
    });
    StateSnapshot {
        held,
        copies,
        block_of_record: worker_blocks.block_of_record(),
        shown: worker_blocks.shown.clone(),
        view,
        counters: CoreCounters::from(worker_blocks.counters),
        scores,
    }
}

fn drain_copy_counts(view: Option<&Arc<WorkerGroups>>) -> Vec<(usize, usize, usize)> {
    let mut trace = Vec::new();
    if let Some(view) = view {
        for group in [0u32, 1, 2] {
            for hash in [1i64, 2, 3, 4] {
                for _ in 0..COPIES_CAP {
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

/// Reference one-event-at-a-time execution after per-clear `show_batch` discovery.
fn apply_one_by_one_ref<I: BlockIndex>(
    events: &[KvCacheEvent],
    worker_id: u32,
    indexer: &I,
    worker_blocks: &mut WorkerIndexState<I::Held>,
) {
    for segment in events.split_inclusive(is_owned_clear) {
        let (head, clear) = match segment
            .split_last()
            .filter(|(event, _)| is_owned_clear(event))
        {
            Some((clear, head)) => (head, Some(clear)),
            None => (segment, None),
        };
        let (restarted, hybrid) = worker_blocks.shown.show_batch(head);
        if let Some((group, group_count)) = restarted {
            main_group_shown(worker_id, indexer, worker_blocks, group, group_count);
        }
        if hybrid && worker_blocks.groups.is_none() {
            let indexed = worker_blocks.blocks.len();
            if indexed > 0 {
                worker_blocks.counters.group_view_late += 1;
            }
            worker_blocks.view(indexer, worker_id).created_over(indexed);
        }
        for event in head {
            apply_event(event, worker_id, indexer, worker_blocks);
        }
        if let Some(clear) = clear {
            apply_event(clear, worker_id, indexer, worker_blocks);
        }
    }
}

/// Plain barrier-run reference oracle: holds tracked, indexed-tier, non-sub-block group stores
/// in a list and flushes before each causal barrier without a `narrowest` cache.
fn apply_barrier_run_ref<I: BlockIndex>(
    events: &[KvCacheEvent],
    worker_id: u32,
    indexer: &I,
    worker_blocks: &mut WorkerIndexState<I::Held>,
) {
    for segment in events.split_inclusive(is_owned_clear) {
        let (head, clear) = match segment
            .split_last()
            .filter(|(event, _)| is_owned_clear(event))
        {
            Some((clear, head)) => (head, Some(clear)),
            None => (segment, None),
        };
        let (restarted, hybrid) = worker_blocks.shown.show_batch(head);
        if let Some((group, group_count)) = restarted {
            main_group_shown(worker_id, indexer, worker_blocks, group, group_count);
        }
        if hybrid && worker_blocks.groups.is_none() {
            let indexed = worker_blocks.blocks.len();
            if indexed > 0 {
                worker_blocks.counters.group_view_late += 1;
            }
            worker_blocks.view(indexer, worker_id).created_over(indexed);
        }
        let mut waiting: Vec<&KvCacheEvent> = Vec::new();
        for event in head {
            if let Some(kv_cache_event::Data::Stored(stored)) = &event.data {
                let deferrable = !foreign(stored)
                    && stored_tier(stored).is_some()
                    && worker_blocks.shown.is_group_store(stored)
                    && stored.group_idx.is_some_and(|group| group_mask(group) != 0)
                    && !store_width(stored)
                        .is_some_and(|width| (width as i32) < worker_blocks.block_of_record);
                if deferrable {
                    if let (Some(_), Some(group)) =
                        (stored.kv_cache_spec_kind.as_deref(), stored.group_idx)
                    {
                        worker_blocks.shown.show_group(group);
                    }
                    waiting.push(event);
                    continue;
                }
            }
            if !waiting.is_empty() && ref_event_is_barrier(event, &worker_blocks.shown, &waiting) {
                for held in waiting.drain(..) {
                    apply_event(held, worker_id, indexer, worker_blocks);
                }
            }
            if !waiting.is_empty() && ref_empties_on_cap_refusal(event, worker_blocks) {
                for held in waiting.drain(..) {
                    apply_event(held, worker_id, indexer, worker_blocks);
                }
            }
            apply_event(event, worker_id, indexer, worker_blocks);
        }
        for held in waiting.drain(..) {
            apply_event(held, worker_id, indexer, worker_blocks);
        }
        if let Some(clear) = clear {
            apply_event(clear, worker_id, indexer, worker_blocks);
        }
    }
}

fn ref_event_is_barrier(
    event: &KvCacheEvent,
    shown: &GroupsShown,
    waiting: &[&KvCacheEvent],
) -> bool {
    match &event.data {
        Some(kv_cache_event::Data::Removed(removed)) => {
            if removed.block_hashes.is_empty()
                || foreign_owner(removed.ownership.as_deref())
                || remote(removed.locality)
                || indexed_tier(removed.tier, removed.cache_level).is_none()
            {
                return false;
            }
            !removed.group_idx.is_some_and(|group| {
                shown.knows_group(group) && !shown.is_main_signal(group) && group_mask(group) == 0
            })
        }
        Some(kv_cache_event::Data::Stored(stored)) => {
            if foreign(stored) {
                return false;
            }
            let is_main = stored
                .kv_cache_spec_kind
                .as_deref()
                .is_some_and(|kind| MAIN_ATTENTION_KINDS.contains(&kind));
            if is_main
                && stored
                    .group_idx
                    .is_some_and(|group| shown.knows_group(group))
            {
                return true;
            }
            if shown.is_group_store(stored)
                || (stored.kv_cache_spec_kind.is_some() && !is_main && stored.group_idx.is_none())
            {
                return false;
            }
            if stored_tier(stored).is_none() {
                return false;
            }
            let Some(width) = store_width(stored) else {
                return false;
            };
            waiting.iter().any(|queued| {
                matches!(
                    &queued.data,
                    Some(kv_cache_event::Data::Stored(prev))
                        if store_width(prev).is_some_and(|pw| pw < width)
                )
            })
        }
        _ => false,
    }
}

fn ref_empties_on_cap_refusal<H: HeldBlocks>(
    event: &KvCacheEvent,
    worker_blocks: &WorkerIndexState<H>,
) -> bool {
    let Some(kv_cache_event::Data::Stored(stored)) = &event.data else {
        return false;
    };
    if worker_blocks.blocks.len() == 0
        || foreign(stored)
        || worker_blocks.shown.is_group_store(stored)
        || stored_tier(stored).is_none()
        || stored.blocks.is_empty()
        || stored.blocks.iter().any(|block| block.token_ids.is_empty())
    {
        return false;
    }
    let is_main = stored
        .kv_cache_spec_kind
        .as_deref()
        .is_some_and(|kind| MAIN_ATTENTION_KINDS.contains(&kind));
    if stored.kv_cache_spec_kind.is_some() && !is_main && stored.group_idx.is_none() {
        return false;
    }
    if store_width(stored).is_some_and(|width| (width as i32) < worker_blocks.block_of_record) {
        return false;
    }
    if stored.parent_block_hash.is_some_and(|parent| {
        !worker_blocks
            .blocks
            .contains_key(SequenceHash::from(parent))
    }) {
        return false;
    }
    stored
        .blocks
        .first()
        .is_some_and(|block| block.block_hash == EMPTY_HASH)
}

fn gen_event(rng: &mut Rng, allow_special_hashes: bool) -> KvCacheEvent {
    let hash_pool: &[i64] = if allow_special_hashes {
        &[1, 2, 3, 4, EMPTY_HASH, CLEAR_ON_REM_HASH]
    } else {
        &[1, 2, 3, 4]
    };
    let width_pool: &[i32] = &[0, 4, 16, 32];
    let group_pool: &[u32] = &[0, 1, 2, 16, 20, 64];
    let tier_pool: &[Option<i32>] = &[
        None,
        Some(KvCacheTier::Device as i32),
        Some(KvCacheTier::Host as i32),
        Some(KvCacheTier::Disk as i32),
        Some(KvCacheTier::External as i32),
    ];

    let roll = rng.range(100);
    if roll < 5 {
        let ownership = (rng.range(3) == 0).then(|| "kvcr".to_string());
        return KvCacheEvent {
            event_id: 1,
            data: Some(kv_cache_event::Data::Cleared(KvCacheCleared { ownership })),
        };
    }
    if roll < 42 {
        let count = if rng.range(8) == 0 {
            0
        } else {
            1 + rng.range(3)
        };
        let hashes: Vec<i64> = (0..count).map(|_| rng.pick(hash_pool)).collect();
        let group_idx = (rng.range(6) != 0).then(|| rng.pick(group_pool));
        let tier = rng.pick(tier_pool);
        let ownership = (rng.range(15) == 0).then(|| "kvcr".to_string());
        let locality = (rng.range(15) == 0).then_some(KvCacheLocality::Remote as i32);
        return remove_event(KvBlocksRemoved {
            block_hashes: hashes,
            tier,
            group_idx,
            ownership,
            locality,
            ..Default::default()
        });
    }
    let width = rng.pick(width_pool);
    let count = 1 + rng.range(2);
    let (kind, window, has_tokens, group_idx) = match rng.range(10) {
        0..=2 => (
            Some("full_attention".to_string()),
            None,
            rng.range(6) != 0,
            (rng.range(5) != 0).then(|| rng.pick(&[0, 1, 2])),
        ),
        3..=5 => (
            Some("mamba".to_string()),
            None,
            rng.range(8) == 0,
            (rng.range(6) != 0).then(|| rng.pick(&[1, 2, 16, 20, 64])),
        ),
        6..=7 => (
            Some("sliding_window".to_string()),
            Some(rng.pick(&[5, 16, 64])),
            rng.range(5) == 0,
            (rng.range(6) != 0).then(|| rng.pick(&[0, 1, 2, 16, 64])),
        ),
        _ => (
            None,
            None,
            rng.range(2) == 0,
            (rng.range(5) != 0).then(|| rng.pick(group_pool)),
        ),
    };
    let blocks: Vec<KvBlock> = (0..count)
        .map(|_| {
            let hash = rng.pick(hash_pool);
            let token_ids = if has_tokens {
                tokens_for(((hash.unsigned_abs() % 4) as u32) + 1, width)
            } else {
                Vec::new()
            };
            KvBlock {
                block_hash: hash,
                token_ids,
                block_size: width,
                ..Default::default()
            }
        })
        .collect();
    let parent_block_hash = match rng.range(5) {
        0 => Some(rng.pick(&[1, 2, 3, 4])),
        1 => Some(999),
        _ => None,
    };
    let tier = rng.pick(tier_pool);
    let ownership = (rng.range(15) == 0).then(|| "kvcr".to_string());
    let locality = (rng.range(15) == 0).then_some(KvCacheLocality::Remote as i32);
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

fn is_counter_only_noop(
    event: &KvCacheEvent,
    shown_before: &GroupsShown,
    shown_in_batch: &GroupsShown,
) -> bool {
    match &event.data {
        None => true,
        Some(kv_cache_event::Data::Cleared(cleared)) => foreign_owner(cleared.ownership.as_deref()),
        Some(kv_cache_event::Data::Stored(stored)) => {
            if foreign(stored) {
                return true;
            }
            if stored.group_idx.is_none()
                && stored
                    .kv_cache_spec_kind
                    .as_deref()
                    .is_some_and(|kind| !MAIN_ATTENTION_KINDS.contains(&kind))
            {
                return true;
            }
            if stored_tier(stored).is_some() {
                return false;
            }
            match (stored.kv_cache_spec_kind.as_deref(), stored.group_idx) {
                (Some(kind), Some(group)) if MAIN_ATTENTION_KINDS.contains(&kind) => {
                    shown_before.main_shown
                        && !shown_before.knows_group(group)
                        && !shown_in_batch.knows_group(group)
                }
                (Some(kind), None) if MAIN_ATTENTION_KINDS.contains(&kind) => {
                    shown_before.main_shown
                }
                (None, None) => shown_before.main_shown,
                (None, Some(group)) => {
                    shown_before.main_shown
                        && !shown_before.knows_group(group)
                        && !shown_in_batch.knows_group(group)
                }
                _ => false,
            }
        }
        Some(kv_cache_event::Data::Removed(removed)) => {
            removed.block_hashes.is_empty()
                || foreign_owner(removed.ownership.as_deref())
                || remote(removed.locality)
                || indexed_tier(removed.tier, removed.cache_level).is_none()
                || removed.group_idx.is_some_and(|group| {
                    shown_before.knows_group(group)
                        && !shown_before.is_main_signal(group)
                        && !shown_in_batch.is_main_signal(group)
                        && group_mask(group) == 0
                })
        }
    }
}

fn is_cap_view_noop(
    event: &KvCacheEvent,
    shown_before: &GroupsShown,
    shown_in_batch: &GroupsShown,
    bor_before: i32,
) -> bool {
    if is_counter_only_noop(event, shown_before, shown_in_batch) {
        return true;
    }
    let Some(kv_cache_event::Data::Stored(stored)) = &event.data else {
        return false;
    };
    if !shown_before.is_group_store(stored) {
        return false;
    }
    let known_non_main = stored.group_idx.is_some_and(|group| {
        shown_before.knows_group(group) && !shown_before.is_main_signal(group)
    });
    if !known_non_main {
        return false;
    }
    let overflow_group = stored.group_idx.is_some_and(|group| group_mask(group) == 0);
    let already_sub_block = store_width(stored).is_some_and(|width| (width as i32) < bor_before);
    overflow_group || already_sub_block
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

fn hybrid_seed() -> Vec<KvCacheEvent> {
    let mut main_one = stored_width(1, 4, &tokens_for(1, 4), None);
    main_one.group_idx = Some(0);
    main_one.kv_cache_spec_kind = Some("full_attention".to_string());
    let mut main_four = stored_width(4, 4, &tokens_for(4, 4), None);
    main_four.group_idx = Some(0);
    main_four.kv_cache_spec_kind = Some("full_attention".to_string());
    vec![
        store_event(main_one),
        store_event(main_four),
        group_store(1, Some("mamba"), None, &[3]),
        group_store(2, Some("mamba"), None, &[2]),
        group_store(20, Some("mamba"), None, &[90]),
    ]
}

#[test]
fn random_batches_match_one_by_one_reference_and_noop_invariance() {
    let cases = env_usize("KV_EVENTS_DIFF_CASES", 4_000);
    let seed = env_u64("KV_EVENTS_DIFF_SEED", 0x14239);
    let paths = probe_paths();
    let mut rng = Rng(seed);

    for case_idx in 0..cases {
        let setup: Vec<_> = if case_idx < cases / 2 {
            let setup_len = rng.range(5);
            (0..setup_len).map(|_| gen_event(&mut rng, false)).collect()
        } else {
            let mut events = hybrid_seed();
            let extra = rng.range(3);
            for _ in 0..extra {
                events.push(gen_event(&mut rng, false));
            }
            events
        };
        let batch_len = 2 + rng.range(8);
        let batch: Vec<_> = (0..batch_len).map(|_| gen_event(&mut rng, true)).collect();

        let run_fake = |mode: u8| {
            let indexer = FakeIndex::new();
            let mut wb = WorkerIndexState::default();
            if !setup.is_empty() {
                apply_events(&setup, 0, &indexer, &mut wb);
            }
            match mode {
                0 => apply_events(&batch, 0, &indexer, &mut wb),
                1 => apply_barrier_run_ref(&batch, 0, &indexer, &mut wb),
                _ => apply_one_by_one_ref(&batch, 0, &indexer, &mut wb),
            }
            let snap = snapshot_state(&wb, &paths, |_, prefixes| indexer.score(prefixes));
            let drain = drain_copy_counts(wb.groups.as_ref());
            (
                snap,
                wb.counters.group_unplaced,
                wb.counters.group_blocks,
                drain,
            )
        };

        let (combined, combined_unplaced, combined_blocks, combined_drain) = run_fake(0);
        let (rule, rule_unplaced, rule_blocks, rule_drain) = run_fake(1);
        let (split, split_unplaced, split_blocks, split_drain) = run_fake(2);
        assert_eq!(
            combined, rule,
            "case {case_idx} (seed={seed}): barrier-run state diff"
        );
        assert_eq!(
            combined_drain, rule_drain,
            "case {case_idx} (seed={seed}): barrier-run copy count diff"
        );
        assert_eq!(
            (combined_unplaced, combined_blocks),
            (rule_unplaced, rule_blocks),
            "case {case_idx} (seed={seed}): barrier-run placement counters diff"
        );
        assert_eq!(
            combined.without_cap_by(),
            split.without_cap_by(),
            "case {case_idx} (seed={seed}): one-by-one state diff"
        );
        assert_eq!(
            combined_drain, split_drain,
            "case {case_idx} (seed={seed}): one-by-one copy count diff"
        );
        assert!(
            combined_unplaced <= split_unplaced,
            "case {case_idx} (seed={seed}): unplaced {combined_unplaced} > {split_unplaced}"
        );
        assert!(
            combined_blocks >= split_blocks,
            "case {case_idx} (seed={seed}): group_blocks {combined_blocks} < {split_blocks}"
        );

        let probe_ix = FakeIndex::new();
        let mut probe_wb = WorkerIndexState::default();
        if !setup.is_empty() {
            apply_events(&setup, 0, &probe_ix, &mut probe_wb);
        }
        let shown_before = probe_wb.shown.clone();
        let mut shown_in_batch = shown_before.clone();
        let _ = shown_in_batch.show_batch(&batch);
        let stripped: Vec<_> = batch
            .iter()
            .filter(|event| !is_counter_only_noop(event, &shown_before, &shown_in_batch))
            .cloned()
            .collect();
        if stripped.len() < batch.len() {
            let noop_ix = FakeIndex::new();
            let mut noop_wb = WorkerIndexState::default();
            if !setup.is_empty() {
                apply_events(&setup, 0, &noop_ix, &mut noop_wb);
            }
            apply_events(&stripped, 0, &noop_ix, &mut noop_wb);
            let noop_snap = snapshot_state(&noop_wb, &paths, |_, prefixes| noop_ix.score(prefixes));
            assert_eq!(
                (
                    &combined.held,
                    &combined.copies,
                    combined.block_of_record,
                    &combined.shown,
                    &combined.view,
                    combined_unplaced,
                    combined_blocks,
                ),
                (
                    &noop_snap.held,
                    &noop_snap.copies,
                    noop_snap.block_of_record,
                    &noop_snap.shown,
                    &noop_snap.view,
                    noop_wb.counters.group_unplaced,
                    noop_wb.counters.group_blocks,
                ),
                "case {case_idx} (seed={seed}): no-op invariance failed"
            );
        }
    }

    // Also cross-check 100 random cases against the real ChainIndex.
    let mut chain_rng = Rng(seed ^ 0x55AA_4239);
    for case_idx in 0..100 {
        let setup_len = chain_rng.range(4);
        let batch_len = 2 + chain_rng.range(6);
        let setup: Vec<_> = (0..setup_len)
            .map(|_| gen_event(&mut chain_rng, false))
            .collect();
        let batch: Vec<_> = (0..batch_len)
            .map(|_| gen_event(&mut chain_rng, false))
            .collect();
        let run_chain = |mode: u8| {
            let indexer = KvIndex::chain();
            let worker = indexer.intern_worker("http://w:8000").unwrap();
            let mut wb = WorkerIndexState::default();
            if !setup.is_empty() {
                apply_events(&setup, worker, &indexer, &mut wb);
            }
            match mode {
                0 => apply_events(&batch, worker, &indexer, &mut wb),
                1 => apply_barrier_run_ref(&batch, worker, &indexer, &mut wb),
                _ => apply_one_by_one_ref(&batch, worker, &indexer, &mut wb),
            }
            snapshot_state(&wb, &paths, |contents, _| {
                overlap(&indexer, worker, contents)
            })
        };
        let combined_chain = run_chain(0);
        assert_eq!(
            combined_chain,
            run_chain(1),
            "chain case {case_idx} (seed={seed}): barrier-run diff"
        );
        assert_eq!(
            combined_chain.without_cap_by(),
            run_chain(2).without_cap_by(),
            "chain case {case_idx} (seed={seed}): one-by-one diff"
        );
    }
}

#[derive(Clone, Copy)]
enum CapRegime {
    ZeroFreeHandoff,
    OneFreeContention,
    StoreRunWithMain,
}

fn gen_cap_event(rng: &mut Rng, regime: CapRegime) -> KvCacheEvent {
    let hashes: &[i64] = &[1, 2, 3];
    let non_main_groups: &[u32] = &[1, 2, 16, 20, 64];
    let tracked_groups: &[u32] = &[1, 2];
    let overflow_groups: &[u32] = &[16, 20, 64];
    let untracked_tiers: &[i32] = &[KvCacheTier::Disk as i32, KvCacheTier::External as i32];

    if matches!(regime, CapRegime::StoreRunWithMain) {
        return match rng.range(16) {
            0..=3 => {
                let width = rng.pick(&[16, 32]);
                let mut store = group_store(
                    rng.pick(tracked_groups),
                    Some("mamba"),
                    None,
                    &[rng.pick(hashes)],
                );
                if let Some(kv_cache_event::Data::Stored(stored)) = &mut store.data {
                    stored.blocks[0].block_size = width;
                }
                store
            }
            4..=6 => {
                let width = rng.pick(&[16, 32]);
                let hash = rng.pick(hashes);
                let mut main = stored_width(hash, width, &tokens_for(hash as u32, width), None);
                main.group_idx = Some(0);
                main.kv_cache_spec_kind = Some("full_attention".to_string());
                main.tier = (rng.range(3) == 0).then_some(KvCacheTier::Host as i32);
                store_event(main)
            }
            7..=8 => {
                // Overflow non-main store (explicit or kindless, width 16 or 32).
                let width = rng.pick(&[16, 32]);
                let kind = (rng.range(2) == 0).then_some("mamba");
                let mut store =
                    group_store(rng.pick(overflow_groups), kind, None, &[rng.pick(hashes)]);
                if let Some(kv_cache_event::Data::Stored(stored)) = &mut store.data {
                    stored.blocks[0].block_size = width;
                }
                store
            }
            9 => {
                // Already-sub-block tracked group store (w=4 < bor=16).
                group_store(
                    rng.pick(tracked_groups),
                    Some("mamba"),
                    None,
                    &[rng.pick(hashes)],
                )
            }
            10 => {
                // Disk or External wide main store.
                let hash = rng.pick(hashes);
                let mut untracked = stored_width(hash, 32, &tokens_for(hash as u32, 32), None);
                untracked.group_idx = Some(0);
                untracked.kv_cache_spec_kind = Some("full_attention".to_string());
                untracked.tier = Some(rng.pick(untracked_tiers));
                store_event(untracked)
            }
            11 => {
                // Nameless wide non-main store.
                let hash = rng.pick(hashes);
                let mut nameless = stored_width(hash, 32, &tokens_for(hash as u32, 32), None);
                nameless.kv_cache_spec_kind =
                    Some(rng.pick(&["mamba", "sliding_window"]).to_string());
                store_event(nameless)
            }
            12 => {
                // Overflow non-main removal.
                remove_event(KvBlocksRemoved {
                    block_hashes: vec![rng.pick(hashes)],
                    group_idx: Some(rng.pick(overflow_groups)),
                    ..Default::default()
                })
            }
            13 => {
                // Empty, Disk, External, foreign, or remote removal.
                let mut rem = KvBlocksRemoved {
                    block_hashes: vec![rng.pick(hashes)],
                    group_idx: Some(rng.pick(tracked_groups)),
                    ..Default::default()
                };
                match rng.range(4) {
                    0 => rem.block_hashes.clear(),
                    1 => rem.tier = Some(rng.pick(untracked_tiers)),
                    2 => rem.ownership = Some("kvcr".to_string()),
                    _ => rem.locality = Some(KvCacheLocality::Remote as i32),
                }
                remove_event(rem)
            }
            14 => KvCacheEvent {
                event_id: 1,
                data: Some(kv_cache_event::Data::Cleared(KvCacheCleared {
                    ownership: Some("kvcr".to_string()),
                })),
            },
            _ => removal_in(rng.pick(tracked_groups), rng.pick(hashes)),
        };
    }

    match rng.range(12) {
        0..=4 => {
            let width = if rng.range(5) == 0 {
                4
            } else {
                rng.pick(&[16, 32])
            };
            let group = if rng.range(4) == 0 {
                rng.pick(overflow_groups)
            } else {
                rng.pick(tracked_groups)
            };
            let kind = if group >= 16 && rng.range(2) == 0 {
                None
            } else {
                Some("mamba")
            };
            let mut store = group_store(group, kind, None, &[rng.pick(hashes)]);
            if let Some(kv_cache_event::Data::Stored(stored)) = &mut store.data {
                stored.blocks[0].block_size = width;
            }
            store
        }
        5..=8 => {
            let count = if rng.range(6) == 0 {
                0
            } else {
                1 + rng.range(3)
            };
            let block_hashes: Vec<i64> = (0..count).map(|_| rng.pick(hashes)).collect();
            let group_idx = Some(rng.pick(non_main_groups));
            let tier = if rng.range(5) == 0 {
                Some(rng.pick(untracked_tiers))
            } else {
                None
            };
            let ownership = (rng.range(8) == 0).then(|| "kvcr".to_string());
            let locality = (rng.range(8) == 0).then_some(KvCacheLocality::Remote as i32);
            remove_event(KvBlocksRemoved {
                block_hashes,
                tier,
                group_idx,
                locality,
                ownership,
                ..Default::default()
            })
        }
        9 => {
            let mut sub = stored_width(rng.pick(hashes), 4, &TOKENS, None);
            sub.group_idx = Some(0);
            sub.kv_cache_spec_kind = Some("full_attention".to_string());
            store_event(sub)
        }
        10 => {
            let hash = rng.pick(hashes);
            let mut untracked = stored_width(hash, 32, &tokens_for(hash as u32, 32), None);
            untracked.group_idx = Some(0);
            untracked.kv_cache_spec_kind = Some("full_attention".to_string());
            untracked.tier = Some(rng.pick(untracked_tiers));
            store_event(untracked)
        }
        _ => {
            let width = rng.pick(&[16, 32]);
            let hash = rng.pick(hashes);
            let mut parentless =
                stored_width(hash, width, &tokens_for(hash as u32, width), Some(999));
            parentless.group_idx = Some(0);
            parentless.kv_cache_spec_kind = Some("full_attention".to_string());
            store_event(parentless)
        }
    }
}

#[test]
fn random_batches_at_pending_cap_match_one_by_one_reference() {
    let cases = env_usize("KV_EVENTS_DIFF_CAP_CASES", 600);
    let seed = env_u64("KV_EVENTS_DIFF_SEED", 0x0C0F_FEE1_4239);
    let paths = probe_paths();
    let mut rng = Rng(seed);

    let make_worker = || {
        let indexer = FakeIndex::new();
        let mut wb = WorkerIndexState::default();
        let mut init_main = stored_width(100, 16, &tokens_for(1, 16), None);
        init_main.group_idx = Some(0);
        init_main.kv_cache_spec_kind = Some("full_attention".to_string());
        let mut seed_events = vec![
            store_event(init_main),
            group_store(1, Some("mamba"), None, &[1_000_000]),
            group_store(2, Some("mamba"), None, &[1_000_000]),
            group_store(16, Some("mamba"), None, &[999_991]),
            group_store(20, Some("mamba"), None, &[999_992]),
            group_store(64, Some("mamba"), None, &[999_993]),
        ];
        for event in &mut seed_events[1..] {
            if let Some(kv_cache_event::Data::Stored(stored)) = &mut event.data {
                stored.blocks[0].block_size = 16;
            }
        }
        apply_events(&seed_events, 0, &indexer, &mut wb);
        apply_events(&[removal_in(2, 1_000_000)], 0, &indexer, &mut wb);
        let view = wb.groups.clone().expect("group view");
        const CHUNK: i64 = 1 << 16;
        let mut from = 1_000_001i64;
        for _ in 0..64 {
            let before = view.pending_blocks();
            let hashes: Vec<i64> = (from..from + CHUNK).collect();
            let mut fill = group_store(1, Some("mamba"), None, &hashes);
            if let Some(kv_cache_event::Data::Stored(stored)) = &mut fill.data {
                for block in &mut stored.blocks {
                    block.block_size = 16;
                }
            }
            apply_events(&[fill], 0, &indexer, &mut wb);
            from += CHUNK;
            if view.pending_blocks() == before {
                break;
            }
        }
        (indexer, wb, view)
    };

    let (ix_combined, mut wb_combined, view_combined) = make_worker();
    let (ix_rule, mut wb_rule, view_rule) = make_worker();
    let (ix_split, mut wb_split, view_split) = make_worker();
    let (ix_stripped, mut wb_stripped, view_stripped) = make_worker();

    let mut host_rem = KvBlocksRemoved {
        block_hashes: vec![1, 2, 3],
        group_idx: Some(0),
        tier: Some(KvCacheTier::Host as i32),
        ..Default::default()
    };
    host_rem.cache_level = Some(1);
    let dev_rem = KvBlocksRemoved {
        block_hashes: vec![1, 2, 3],
        group_idx: Some(0),
        tier: Some(KvCacheTier::Device as i32),
        ..Default::default()
    };
    let cleanup = [
        remove_event(dev_rem),
        remove_event(host_rem),
        removal_in(1, 1),
        removal_in(1, 2),
        removal_in(1, 3),
        removal_in(2, 1),
        removal_in(2, 2),
        removal_in(2, 3),
        removal_in(1, 1_000_000),
    ];

    let reset_worker = |ix: &FakeIndex, wb: &mut WorkerIndexState<FakeHeld>| {
        for _ in 0..COPIES_CAP {
            apply_events(&cleanup, 0, ix, wb);
        }
        wb.block_of_record = 16;
        wb.record_before_clear = 0;
    };

    let cap_summary = |wb: &WorkerIndexState<FakeHeld>, view: &Arc<WorkerGroups>, dropped0: u64| {
        let mut held = wb.blocks.hashes();
        held.sort_unstable();
        let caps: Vec<Cap> = paths
            .iter()
            .map(|(_, prefixes, block_size)| view.cap(prefixes, prefixes.len() as u32, *block_size))
            .collect();
        (
            view.dropped_blocks() - dropped0,
            view.pending_blocks(),
            view.retained_blocks(),
            held,
            wb.block_of_record(),
            caps,
        )
    };

    for case_idx in 0..cases {
        reset_worker(&ix_combined, &mut wb_combined);
        reset_worker(&ix_rule, &mut wb_rule);
        reset_worker(&ix_split, &mut wb_split);
        reset_worker(&ix_stripped, &mut wb_stripped);

        let regime = match case_idx % 3 {
            0 => CapRegime::ZeroFreeHandoff,
            1 => CapRegime::OneFreeContention,
            _ => CapRegime::StoreRunWithMain,
        };
        let allow_valid_main = matches!(regime, CapRegime::StoreRunWithMain);

        // Zero-free no-main cases seed hash 1 for handoffs; store-run cases alternate between
        // hash 1 (so mid-run M0(1) frees a pending slot) and 1_000_000 (premature flush drops).
        let fill_hash = match regime {
            CapRegime::ZeroFreeHandoff => Some(1),
            CapRegime::OneFreeContention => None,
            CapRegime::StoreRunWithMain => {
                if (case_idx / 3) % 2 == 0 {
                    Some(1)
                } else {
                    Some(1_000_000)
                }
            }
        };
        if let Some(hash) = fill_hash {
            let mut seed_pending = group_store(1, Some("mamba"), None, &[hash]);
            if let Some(kv_cache_event::Data::Stored(stored)) = &mut seed_pending.data {
                stored.blocks[0].block_size = 16;
            }
            apply_events(&[seed_pending.clone()], 0, &ix_combined, &mut wb_combined);
            apply_events(&[seed_pending.clone()], 0, &ix_rule, &mut wb_rule);
            apply_events(&[seed_pending.clone()], 0, &ix_split, &mut wb_split);
            apply_events(&[seed_pending], 0, &ix_stripped, &mut wb_stripped);
        }
        assert_eq!(view_combined.pending_blocks(), view_rule.pending_blocks());
        assert_eq!(view_combined.pending_blocks(), view_split.pending_blocks());
        assert_eq!(
            view_combined.pending_blocks(),
            view_stripped.pending_blocks()
        );

        let batch_len = 5 + rng.range(6);
        let batch: Vec<_> = (0..batch_len)
            .map(|_| gen_cap_event(&mut rng, regime))
            .collect();

        let shown_before = wb_combined.shown.clone();
        let mut shown_in_batch = shown_before.clone();
        let _ = shown_in_batch.show_batch(&batch);
        let stripped: Vec<_> = batch
            .iter()
            .filter(|event| !is_cap_view_noop(event, &shown_before, &shown_in_batch, 16))
            .cloned()
            .collect();

        let dropped_combined_before = view_combined.dropped_blocks();
        let dropped_rule_before = view_rule.dropped_blocks();
        let dropped_split_before = view_split.dropped_blocks();
        let dropped_stripped_before = view_stripped.dropped_blocks();
        let unplaced_combined_before = wb_combined.counters.group_unplaced;
        let unplaced_rule_before = wb_rule.counters.group_unplaced;
        let unplaced_split_before = wb_split.counters.group_unplaced;

        apply_events(&batch, 0, &ix_combined, &mut wb_combined);
        apply_barrier_run_ref(&batch, 0, &ix_rule, &mut wb_rule);
        apply_one_by_one_ref(&batch, 0, &ix_split, &mut wb_split);
        apply_events(&stripped, 0, &ix_stripped, &mut wb_stripped);

        let combined_dropped = view_combined.dropped_blocks() - dropped_combined_before;
        let split_dropped = view_split.dropped_blocks() - dropped_split_before;
        let combined_unplaced = wb_combined.counters.group_unplaced - unplaced_combined_before;
        let rule_unplaced = wb_rule.counters.group_unplaced - unplaced_rule_before;
        let split_unplaced = wb_split.counters.group_unplaced - unplaced_split_before;

        assert_eq!(
            (
                cap_summary(&wb_combined, &view_combined, dropped_combined_before),
                combined_unplaced,
            ),
            (
                cap_summary(&wb_rule, &view_rule, dropped_rule_before),
                rule_unplaced,
            ),
            "cap case {case_idx} (seed={seed}): combined != barrier-run oracle"
        );
        if !allow_valid_main {
            assert_eq!(
                (
                    combined_dropped,
                    view_combined.pending_blocks(),
                    view_combined.retained_blocks(),
                    combined_unplaced,
                ),
                (
                    split_dropped,
                    view_split.pending_blocks(),
                    view_split.retained_blocks(),
                    split_unplaced,
                ),
                "cap case {case_idx} (seed={seed}): combined != one-by-one"
            );
        }
        assert_eq!(
            cap_summary(&wb_combined, &view_combined, dropped_combined_before),
            cap_summary(&wb_stripped, &view_stripped, dropped_stripped_before),
            "cap case {case_idx} (seed={seed}): no-op invariance failed at PENDING_CAP"
        );
    }
}
