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
    margins: bool,
}

impl PrefixPass {
    const NONE: Self = Self {
        stage: 0,
        deepest: 0,
        mean_in_flight: 0.0,
        margins: false,
    };
}

thread_local! {
    static LAST_PASS: std::cell::Cell<PrefixPass> = const { std::cell::Cell::new(PrefixPass::NONE) };
    static LAST_MARGIN: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) };
}

pub(crate) fn reserve_prefix_margins(rows: usize) {
    LAST_MARGIN.with_borrow_mut(|v| v.reserve(rows.saturating_sub(v.len())));
}

#[inline]
pub(crate) fn keep_prefix_pass(stage: PrefixStageId, deepest: u32, mean_in_flight: f32) {
    let stands = LAST_PASS.get().stage;
    if stands == 0 || stands == stage.0 {
        LAST_PASS.set(PrefixPass {
            stage: stage.0,
            deepest,
            mean_in_flight,
            margins: false,
        });
    }
}

pub(crate) fn keep_prefix_margins(stage: PrefixStageId, deepest: u32, clear: bool) {
    let mut p = LAST_PASS.get();
    if p.stage == 0 || p.stage == stage.0 {
        (p.stage, p.deepest, p.margins) = (stage.0, deepest, true);
        LAST_PASS.set(p);
        if clear {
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

/// Empties the slot, whichever stage wrote it, and returns the deepest match, the mean in flight
/// where a pass of `stage` left them, and `Some(held)` when that pass recorded margin-held rows.
#[inline]
pub(crate) fn take_prefix_pass(stage: PrefixStageId, row: u32) -> Option<(u32, f32, Option<bool>)> {
    let p = LAST_PASS.replace(PrefixPass::NONE);
    let m = p.margins;
    let held = m.then(|| LAST_MARGIN.with_borrow(|r| r.contains(&row)));
    (p.stage == stage.0).then_some((p.deepest, p.mean_in_flight, held))
}

#[cfg(test)]
#[path = "../../tests/unit/engine/prefix_pass/tests.rs"]
pub(crate) mod tests;
