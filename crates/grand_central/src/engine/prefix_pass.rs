use std::sync::atomic::{AtomicU32, Ordering};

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
}

impl PrefixPass {
    const NONE: Self = Self {
        stage: 0,
        deepest: 0,
        mean_in_flight: 0.0,
    };
}

thread_local! {
    static LAST_PASS: std::cell::Cell<PrefixPass> = const { std::cell::Cell::new(PrefixPass::NONE) };
    static LAST_MARGIN: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[inline]
pub(crate) fn keep_prefix_pass(stage: PrefixStageId, deepest: u32, mean_in_flight: f32) {
    let stands = LAST_PASS.get().stage;
    if stands == 0 || stands == stage.0 {
        LAST_PASS.set(PrefixPass {
            stage: stage.0,
            deepest,
            mean_in_flight,
        });
        if mean_in_flight.is_nan() {
            LAST_MARGIN.with_borrow_mut(Vec::clear);
        }
    }
}

pub(crate) fn note_margin(stage: PrefixStageId, row: u32) {
    if LAST_PASS.get().stage == stage.0 {
        LAST_MARGIN.with_borrow_mut(|v| v.push(row));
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
pub(crate) fn take_prefix_pass(stage: PrefixStageId, row: u32) -> Option<(u32, f32, Option<bool>)> {
    let p = LAST_PASS.replace(PrefixPass::NONE);
    let held = (p.mean_in_flight.is_nan() || p.mean_in_flight < 0.0)
        .then(|| LAST_MARGIN.with_borrow(|r| r.contains(&row)));
    (p.stage == stage.0).then_some((p.deepest, p.mean_in_flight, held))
}

#[cfg(test)]
#[path = "../../tests/unit/engine/prefix_pass/tests.rs"]
pub(crate) mod tests;
