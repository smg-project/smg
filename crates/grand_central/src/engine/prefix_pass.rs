use std::sync::atomic::{AtomicU32, Ordering};

use crate::engine::view::DrawnSpill;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PrefixStageId(u32);

/// The counter behind [`PrefixStageId::next`]: it starts at 1 because `0` is no stage.
static NEXT_STAGE: AtomicU32 = AtomicU32::new(1);

impl PrefixStageId {
    pub(crate) fn next() -> Self {
        Self(NEXT_STAGE.fetch_add(1, Ordering::Relaxed))
    }
}

/// A scorer's call gets no scratch of its decision, so the numbers wait in a thread-local slot;
/// this rests on a decision running on one thread and never waiting.
#[derive(Clone, Copy)]
struct PrefixPass {
    stage: u32,
    deepest: u32,
    mean_in_flight: f32,
    spill: Option<DrawnSpill>,
}

impl PrefixPass {
    const NONE: Self = Self {
        stage: 0,
        deepest: 0,
        mean_in_flight: 0.0,
        spill: None,
    };
}

thread_local! {
    static LAST_PASS: std::cell::Cell<PrefixPass> = const { std::cell::Cell::new(PrefixPass::NONE) };
    static DRAWN_SPILL: std::cell::Cell<Option<DrawnSpill>> = const { std::cell::Cell::new(None) };
}

pub(crate) struct DrawnSpillGuard(Option<Option<DrawnSpill>>);

impl Drop for DrawnSpillGuard {
    fn drop(&mut self) {
        if let Some(prev) = self.0 {
            DRAWN_SPILL.set(prev);
        }
    }
}

pub(crate) fn guard_drawn_spill(spill: DrawnSpill) -> DrawnSpillGuard {
    DrawnSpillGuard((spill.reported_count > 0).then(|| DRAWN_SPILL.replace(Some(spill))))
}

pub(crate) fn current_drawn_spill() -> DrawnSpill {
    DRAWN_SPILL.get().unwrap_or_default()
}

#[inline]
pub(crate) fn keep_prefix_pass(stage: PrefixStageId, deepest: u32, mean: f32, spill: DrawnSpill) {
    let stands = LAST_PASS.get().stage;
    if stands == 0 || stands == stage.0 {
        LAST_PASS.set(PrefixPass {
            stage: stage.0,
            deepest,
            mean_in_flight: mean,
            spill: (spill.reported_count > 0).then_some(spill),
        });
    }
}

#[inline]
pub(crate) fn withdraw_prefix_pass(stage: PrefixStageId) {
    if LAST_PASS.get().stage == stage.0 {
        LAST_PASS.set(PrefixPass::NONE);
    }
}

/// Empties the slot, whichever stage wrote it, and returns the deepest match and the mean in
/// flight where a pass of `stage` left them.
#[inline]
pub(crate) fn take_prefix_pass(stage: PrefixStageId) -> Option<(u32, f32, Option<DrawnSpill>)> {
    let pass = LAST_PASS.replace(PrefixPass::NONE);
    (pass.stage == stage.0).then_some((pass.deepest, pass.mean_in_flight, pass.spill))
}

#[cfg(test)]
#[path = "../../tests/unit/engine/prefix_pass/tests.rs"]
pub(crate) mod tests;
