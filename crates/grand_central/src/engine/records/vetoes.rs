//! Hosts can share a list across gateways by passing each gateway's standing vetoes as masks.
//! Built-in stages read row bits and masks. Plugins see the fields of each row without the
//! mask, so the engine declines profiles that show plugins masked rows under `written-rows`.

use crate::engine::{
    framework::Engine,
    view::{Candidate, Constraints, Phase},
};

/// Call only for standing vetoes, with all rows written for this decision in its thread's
/// buffer. No other decision may read them. The plugin visibility flag from [`Engine::reads_for`]
/// includes the pair side for decode or encode decisions on models that also pair.
///
/// If the flag is false, leave rows and constraints unchanged. Otherwise fold the masks
/// into the rows and clear both masks from the returned constraints. A held veto cannot
/// be lifted, so it sets both stalled and breaker bits. Ignore out-of-range places.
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

#[cfg(test)]
#[path = "../../../tests/unit/engine/records/vetoes/tests.rs"]
mod tests;
