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
    use std::sync::Arc;

    use super::{CacheAwareBranch as B, SelectionClass, SelectionOutcome as O};
    use crate::{
        engine::{
            decision::{Decision, Overlap, Pick, PlacedBy, Placing},
            lease_events,
            view::{
                units_within, AffinityFacts, AffinityHolder, HashKind, RequestFacts, TreeMatch,
            },
        },
        tracking::lease::Side,
    };

    const MISS_TREE: u8 = code(0, O::Miss);
    const MISS_EVENT: u8 = code(2, O::Miss);
    const FLAG_INDEX_ONLY: u8 = 1 << 0;
    const FLAG_PREDICTOR_ONLY: u8 = 1 << 1;

    /// A class as its pick holds it, above the placing: one more than its outcome, plus the count
    /// of outcomes for each road past the expected wait: a tree or predictor match, cache events.
    const fn code(road: u8, outcome: O) -> u8 {
        (1 + outcome as u8 + O::ALL.len() as u8 * road) << Placing::BITS
    }

    /// The class of a pick's `code` ([`code`], shifted down); `None` for no code.
    pub(crate) fn coded(code: u8) -> Option<SelectionClass> {
        let at = usize::from(code.checked_sub(1)?);
        let outcome = O::ALL[at % O::ALL.len()];
        let branch = match (at / O::ALL.len(), outcome) {
            (0, _) => B::ExpectedWaitFallback,
            (1, O::DeepestHolder | O::ShallowerHolder) => B::TreeMatch,
            (1, _) => B::Spill,
            (2, O::DeepestHolder | O::ShallowerHolder) => B::EventHit,
            (2, O::Miss) => B::EventMiss,
            (2, _) => B::EventSpill,
            _ => return None,
        };
        Some(SelectionClass { branch, outcome })
    }

    #[derive(Clone, Copy, Debug, Default)]
    pub(crate) struct NamedDepth {
        pub(crate) overlap: u32,
        pub(crate) predicted: u32,
        pub(crate) cut: bool,
        pub(crate) complete: bool,
    }

    #[derive(Clone, Debug, Default)]
    pub(crate) struct TableMeta {
        pub(crate) affinity_mask: u64,
        pub(crate) thresholds: Arc<[f32]>,
        pub(crate) block: u32,
        pub(crate) miss: [u8; 2],
        pub(crate) all_affinity: bool,
        pub(crate) flags: u8,
    }

    impl TableMeta {
        pub(crate) fn new(
            (affinity_mask, all_affinity): (u64, bool),
            thresholds: Arc<[f32]>,
            block: u32,
            (no_record, index_active, index_only, pred_only): (bool, bool, bool, bool),
        ) -> Self {
            let e = [MISS_TREE, MISS_EVENT];
            let miss = [
                e[(no_record || index_active) as usize],
                e[no_record as usize],
            ];
            let flags = u8::from(index_only) | (u8::from(pred_only) << 1);
            Self {
                affinity_mask,
                thresholds,
                block,
                miss,
                all_affinity,
                flags,
            }
        }

        #[inline(always)]
        pub(crate) const fn miss_for(&self, kind: HashKind) -> u8 {
            self.miss[matches!(kind, HashKind::Text) as usize]
        }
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

    #[inline(always)]
    fn find_holder(holders: &[AffinityHolder], row: u32) -> Option<AffinityHolder> {
        let at = holders.partition_point(|h| h.row < row);
        holders.get(at).copied().filter(|h| h.row == row)
    }

    /// `None` only for a mixed spec whose deciding profile index is 64 or above.
    #[inline(always)]
    fn affinity_of(pick: &Pick, table: &TableMeta) -> Option<bool> {
        match deciding_profile(pick) {
            Some(_) if table.all_affinity => Some(true),
            Some(p) if p < 64 => Some((table.affinity_mask >> p) & 1 != 0),
            Some(_) => None,
            None => Some(false),
        }
    }

    fn profile_threshold(pick: &Pick, thresholds: &[f32]) -> Option<f32> {
        thresholds
            .get(usize::from(deciding_profile(pick)?))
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

    /// Handles a miss without touching `thresholds` when the affinity bitmask settles it;
    /// falls back to the slow path only for a mixed spec whose deciding profile index is >= 64.
    #[inline(never)]
    pub(crate) fn state_miss_or_slow(
        decision: &mut Decision,
        facts: &RequestFacts<'_>,
        table: &TableMeta,
    ) {
        let Some((pick, _)) = pick_row(decision) else {
            return;
        };
        let Some(reads) = affinity_of(pick, table) else {
            const EMPTY: NamedDepth = NamedDepth {
                overlap: 0,
                predicted: 0,
                cut: false,
                complete: false,
            };
            state_holders_slow(decision, &[], facts, table, &EMPTY);
            return;
        };
        pick.targets.state(Overlap::held(
            AffinityFacts::default(),
            facts.blocks(table.block),
        ));
        if reads {
            pick.targets.classed(table.miss_for(facts.hash_kind));
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn state_tree_slow(
        decision: &mut Decision,
        holders: &[AffinityHolder],
        tree: &TreeMatch,
        facts: &RequestFacts<'_>,
        table: &TableMeta,
    ) {
        let Some((pick, row)) = pick_row(decision) else {
            return;
        };
        let named = find_holder(holders, row).is_some();
        pick.targets.state(if named {
            Overlap::in_tree(tree.matched, tree.of, false)
        } else {
            Overlap::held(AffinityFacts::default(), facts.blocks(table.block))
        });
        let Some(threshold) = profile_threshold(pick, &table.thresholds) else {
            return;
        };
        let d = if holders.is_empty() { 0 } else { tree.matched };
        let outcome = match (d == 0, named) {
            (true, _) => O::Miss,
            (false, true) => O::DeepestHolder,
            (false, false) => O::NotDeepest,
        };
        pick.targets
            .classed(code(u8::from(d > 0 && tree.clears(threshold)), outcome));
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn state_holders_slow(
        decision: &mut Decision,
        holders: &[AffinityHolder],
        facts: &RequestFacts<'_>,
        table: &TableMeta,
        depth: &NamedDepth,
    ) {
        let Some((pick, row)) = pick_row(decision) else {
            return;
        };
        let entry =
            find_holder(holders, row).map_or_else(AffinityFacts::default, AffinityHolder::facts);
        let kind = facts.hash_kind;
        pick.targets
            .state(Overlap::held(entry, facts.blocks(table.block)));
        let pred_only = table.flags & FLAG_PREDICTOR_ONLY != 0;
        let index_only = table.flags & FLAG_INDEX_ONLY != 0;
        let event = !pred_only && table.miss_for(kind) == MISS_EVENT;
        let (h, d) = if pred_only {
            (entry.predicted_blocks, depth.predicted)
        } else if index_only && kind == HashKind::Token {
            (entry.overlap_blocks, depth.overlap)
        } else {
            (
                entry.overlap_blocks.max(entry.predicted_blocks),
                depth.overlap.max(depth.predicted),
            )
        };
        let outcome = match (d == 0, h >= d, h > 0, depth.complete && index_only) {
            (true, ..) => O::Miss,
            (_, true, ..) => O::DeepestHolder,
            (_, _, true, _) => O::ShallowerHolder,
            (.., true) => O::NonHolder,
            _ => O::NotDeepest,
        };
        debug_assert!(h <= d, "the pick is no deeper than the deepest");
        if event {
            if affinity_of(pick, table)
                .unwrap_or_else(|| profile_threshold(pick, &table.thresholds).is_some())
            {
                pick.targets.classed(code(2, outcome));
            }
            return;
        }
        if let Some(th) = profile_threshold(pick, &table.thresholds) {
            let clears = depth.cut && th < 1.0 || whole_clears(d, facts, table.block, th);
            let road = u8::from(d > 0 && clears);
            pick.targets.classed(code(road, outcome));
        }
    }
}

#[cfg(feature = "in-process")]
pub(crate) use rt::{
    coded, state_holders_slow, state_miss_or_slow, state_tree_slow, NamedDepth, TableMeta,
};
