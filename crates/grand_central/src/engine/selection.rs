//! Cache-aware branch and outcome classification for selection metrics.

/// Execution branch of a cache-aware decision (`smg_cache_aware_policy_branch_total`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
#[non_exhaustive]
pub enum CacheAwareBranch {
    TreeMatch = 0,
    Spill = 1,
    ExpectedWaitFallback = 2,
    EventHit = 3,
    EventMiss = 4,
    EventSpill = 5,
    /// Warm-up slice placement (classified once warm-up stage tracking is wired).
    WarmupSlice = 6,
    /// Warm-up diversion placement (classified once warm-up stage tracking is wired).
    WarmupDivert = 7,
}

impl CacheAwareBranch {
    pub const ALL: [Self; 8] = [
        Self::TreeMatch,
        Self::Spill,
        Self::ExpectedWaitFallback,
        Self::EventHit,
        Self::EventMiss,
        Self::EventSpill,
        Self::WarmupSlice,
        Self::WarmupDivert,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        const NAMES: [&str; 8] = [
            "tree_match",
            "spill",
            "expected_wait_fallback",
            "event_hit",
            "event_miss",
            "event_spill",
            "warmup_slice",
            "warmup_divert",
        ];
        NAMES[self as usize]
    }
}

/// Prefix outcome of a cache-aware single or prefill pick (`smg_selection_decisions_total`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
#[non_exhaustive]
pub enum SelectionOutcome {
    Miss = 0,
    DeepestHolder = 1,
    ShallowerHolder = 2,
    NonHolder = 3,
    NotDeepest = 4,
}

impl SelectionOutcome {
    pub const ALL: [Self; 5] = [
        Self::Miss,
        Self::DeepestHolder,
        Self::ShallowerHolder,
        Self::NonHolder,
        Self::NotDeepest,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        const NAMES: [&str; 5] = [
            "miss",
            "deepest_holder",
            "shallower_holder",
            "non_holder",
            "not_deepest",
        ];
        NAMES[self as usize]
    }
}

/// Branch and outcome of a cache-aware single or prefill pick.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct SelectionClass {
    pub branch: CacheAwareBranch,
    pub outcome: SelectionOutcome,
}

impl SelectionClass {
    #[must_use]
    pub const fn new(branch: CacheAwareBranch, outcome: SelectionOutcome) -> Self {
        Self { branch, outcome }
    }
}

#[cfg(feature = "in-process")]
mod rt {
    use std::cell::Cell;

    use super::{CacheAwareBranch as B, SelectionClass, SelectionOutcome as O};
    use crate::{
        engine::{
            affinity_feed::Feed,
            decision::{Decision, Overlap, Pick, PlacedBy},
            lease_events,
            view::{units_within, AffinityFacts, AffinityRows, HashKind, RequestFacts},
        },
        tracking::lease::Side,
    };

    const PRESENT: u16 = 0x8000;
    const MISS_TREE: u16 = pack(B::ExpectedWaitFallback, O::Miss);
    const MISS_EVENT: u16 = pack(B::EventMiss, O::Miss);
    const FLAG_EVERY_HOLDER: u8 = 1 << 0;
    const FLAG_INDEX_ONLY: u8 = 1 << 1;
    const FLAG_PREDICTOR_ONLY: u8 = 1 << 2;

    const fn pack(branch: B, outcome: O) -> u16 {
        PRESENT | (branch as u16) | ((outcome as u16) << 8)
    }

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct TableMeta {
        pub(crate) affinity_mask: u64,
        pub(crate) miss: [u16; 2],
        pub(crate) all_affinity: bool,
    }

    impl TableMeta {
        pub(crate) const EMPTY: Self = Self {
            affinity_mask: 0,
            miss: [MISS_TREE; 2],
            all_affinity: false,
        };

        pub(crate) const fn new(
            (affinity_mask, all_affinity): (u64, bool),
            no_record: bool,
            index_active: bool,
        ) -> Self {
            let e = [MISS_TREE, MISS_EVENT];
            let miss = [
                e[(no_record || index_active) as usize],
                e[no_record as usize],
            ];
            Self {
                affinity_mask,
                miss,
                all_affinity,
            }
        }

        #[inline(always)]
        pub(crate) const fn miss_for(self, kind: HashKind) -> u16 {
            self.miss[matches!(kind, HashKind::Text) as usize]
        }
    }

    thread_local! {
        static LAST_SELECTION: Cell<u16> = const { Cell::new(0) };
    }

    /// Clears the thread-local selection slot at a decision boundary.
    #[inline(always)]
    pub(crate) fn clear_selection() {
        LAST_SELECTION.set(0);
    }

    /// [`clear_selection`] where it is dropped: behind an answer that is handed on first.
    pub(crate) struct ClearSelection;

    impl Drop for ClearSelection {
        // Out of line: an answer that places its request runs none of it.
        #[cold]
        #[inline(never)]
        fn drop(&mut self) {
            clear_selection();
        }
    }

    /// Replaces the thread-local selection slot and returns its previous raw value.
    #[inline(always)]
    pub(crate) fn swap_selection(code: u16) -> u16 {
        LAST_SELECTION.replace(code)
    }

    /// Takes the cache-aware branch and outcome left by the last single named-holder decision on
    /// this thread (warm-up, column, host-fed, and pair/encode paths are wired in later parts).
    #[inline]
    #[must_use]
    pub fn take_selection() -> Option<SelectionClass> {
        let code = LAST_SELECTION.replace(0);
        if code & PRESENT == 0 {
            return None;
        }
        Some(SelectionClass::new(
            *B::ALL.get((code & 0x7f) as usize)?,
            *O::ALL.get(((code >> 8) & 0x7f) as usize)?,
        ))
    }

    #[inline(always)]
    fn pick_row(decision: &mut Decision) -> Option<(&mut Pick, u32)> {
        if !lease_events::stages_hear(decision, Side::Single) {
            return None;
        }
        let Decision::Pick(pick) = decision else {
            return None;
        };
        let row = pick.targets.first()?.position;
        Some((pick, row))
    }

    #[inline(always)]
    fn deciding_profile(pick: &Pick) -> Option<u16> {
        (pick.placed_by() != PlacedBy::Rule)
            .then(|| pick.trace.made_under())
            .flatten()
    }

    fn profile_threshold(pick: &Pick, thresholds: &[f32]) -> Option<f32> {
        let p = deciding_profile(pick)?;
        thresholds
            .get(usize::from(p))
            .copied()
            .filter(|&th| th >= 0.0)
    }

    fn whole_clears(blocks: u32, facts: &RequestFacts<'_>, default_block: u32, th: f32) -> bool {
        let block = facts.block_size_or(default_block).max(1);
        let hashed = u32::try_from(facts.block_hashes.len()).unwrap_or(u32::MAX);
        let size = units_within(facts.prompt_size(), facts.hash_kind)
            .max(block)
            .max(hashed.saturating_mul(block));
        blocks.saturating_mul(block) as f32 / size as f32 > th
    }

    /// Handles a miss inline without touching `thresholds`; returns `false` only for a mixed spec
    /// whose deciding profile index is 64 or above so the caller can tail-call the cold path.
    #[inline(always)]
    pub(crate) fn state_miss_inline(
        decision: &mut Decision,
        facts: &RequestFacts<'_>,
        block: u32,
        table: TableMeta,
    ) -> bool {
        let Some((pick, _)) = pick_row(decision) else {
            LAST_SELECTION.set(0);
            return true;
        };
        let code = match deciding_profile(pick) {
            Some(_) if table.all_affinity => table.miss_for(facts.hash_kind),
            Some(p) if p < 64 => {
                if (table.affinity_mask >> p) & 1 != 0 {
                    table.miss_for(facts.hash_kind)
                } else {
                    0
                }
            }
            Some(_) => return false,
            None => 0,
        };
        pick.targets
            .state(Overlap::held(AffinityFacts::default(), facts.blocks(block)));
        LAST_SELECTION.set(code);
        true
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn state_named_slow(
        decision: &mut Decision,
        named: AffinityRows<'_>,
        facts: &RequestFacts<'_>,
        block: u32,
        table: TableMeta,
        thresholds: &[f32],
        (deepest_blocks, flags): ((u32, u32), u8),
    ) {
        let Some((pick, row)) = pick_row(decision) else {
            LAST_SELECTION.set(0);
            return;
        };
        let entry = Feed::Named(named).entry_or_default(row);
        pick.targets.state(match named.tree {
            Some(t) if named.names(row) => Overlap::in_tree(t.matched, t.of, false),
            _ => Overlap::held(entry, facts.blocks(block)),
        });
        let Some(threshold) = profile_threshold(pick, thresholds) else {
            LAST_SELECTION.set(0);
            return;
        };
        let tree = named.tree.is_some();
        let pred_only = !tree && flags & FLAG_PREDICTOR_ONLY != 0;
        let event = !tree && !pred_only && table.miss_for(facts.hash_kind) == MISS_EVENT;
        let idx = !tree
            && !pred_only
            && flags & FLAG_INDEX_ONLY != 0
            && facts.hash_kind == HashKind::Token;
        let depth = |o: u32, p: u32| {
            if pred_only {
                p
            } else if idx {
                o
            } else {
                o.max(p)
            }
        };
        let (held, deepest, clears) = if let Some(t) = named.tree {
            let d = if named.holders.is_empty() {
                0
            } else {
                t.matched
            };
            (
                if named.names(row) { d } else { 0 },
                d,
                d > 0 && t.clears(threshold),
            )
        } else {
            let h = depth(entry.overlap_blocks, entry.predicted_blocks);
            let d = depth(deepest_blocks.0, deepest_blocks.1);
            (
                h,
                d,
                !event && d > 0 && whole_clears(d, facts, block, threshold),
            )
        };
        let every = !tree && flags & FLAG_EVERY_HOLDER != 0;
        let outcome = match (deepest == 0, held >= deepest, held > 0, every) {
            (true, ..) => O::Miss,
            (_, true, ..) => O::DeepestHolder,
            (_, _, true, _) => O::ShallowerHolder,
            (.., true) => O::NonHolder,
            _ => O::NotDeepest,
        };
        let branch = match (event, held > 0, deepest == 0, clears) {
            (true, true, ..) => B::EventHit,
            (true, false, true, _) => B::EventMiss,
            (true, false, false, _) => B::EventSpill,
            (false, .., false) => B::ExpectedWaitFallback,
            (false, true, _, true) => B::TreeMatch,
            (false, false, _, true) => B::Spill,
        };
        LAST_SELECTION.set(pack(branch, outcome));
    }
}

#[cfg(feature = "in-process")]
pub use rt::take_selection;
#[cfg(feature = "in-process")]
pub(crate) use rt::{
    clear_selection, state_miss_inline, state_named_slow, swap_selection, ClearSelection, TableMeta,
};
