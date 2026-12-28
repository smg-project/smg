//! Plugins see the fields of each row without the mask, so the engine declines profiles that show
//! plugins masked rows under `written-rows`.

use std::hash::Hasher;

use rustc_hash::FxHasher;

use crate::engine::{
    framework::Engine,
    view::{Candidate, Constraints, MaskDigest, Phase, PoolFacts},
};

/// Call only for standing vetoes, with all rows written for this decision in its thread's buffer. A
/// held veto cannot be lifted, so it sets both stalled and breaker bits.
#[cold]
#[inline(never)]
pub(crate) fn written<'a>(
    engine: &Engine,
    model: &str,
    phase: Phase,
    rows: &mut [Candidate],
    cx: &Constraints<'a>,
) -> Constraints<'a> {
    let (_, shown, _) = engine.reads_for(model, phase);
    if !shown {
        return *cx;
    }
    for &place in cx.stalled {
        if let Some(row) = rows.get_mut(place as usize) {
            row.health.stalled = true;
        }
    }
    for &place in cx.held {
        if let Some(row) = rows.get_mut(place as usize) {
            row.health.stalled = true;
            row.health.breaker_open = true;
        }
    }
    Constraints {
        stalled: &[],
        held: &[],
        ..*cx
    }
}

/// Folds the effective `stalled` mask into `PoolFacts::reach` when [`written`] moves it onto rows.
pub(super) fn with_written<'f>(
    fixed: &[Candidate],
    pool_facts: &PoolFacts<'f>,
    cx: &Constraints<'_>,
) -> PoolFacts<'f> {
    let Some(hard) = cx.hard_excluded else {
        return *pool_facts;
    };
    let stalled = hard
        .stalled_digest
        .unwrap_or_else(|| MaskDigest::from_admitted(fixed, cx.stalled, *hard));
    if stalled.is_empty() {
        return *pool_facts;
    }
    let mut key = FxHasher::default();
    key.write_u64(pool_facts.reach);
    key.write_u32(stalled.count);
    key.write_u64(stalled.xor);
    key.write_u64(stalled.sum);
    PoolFacts {
        reach: key.finish(),
        ..*pool_facts
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/records/vetoes/tests.rs"]
mod tests;
