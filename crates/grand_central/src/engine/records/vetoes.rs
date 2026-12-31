//! Plugins see the fields of each row without the mask, so the engine declines profiles that show
//! plugins masked rows under `written-rows`.

use crate::engine::{
    framework::Engine,
    view::{Candidate, Constraints, HardExclusions, KeyedDigest, MaskDigest, Phase, RequestFacts},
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

/// Preserves the `stalled` digest on `HardExclusions` after [`written`] clears `cx.stalled` onto
/// rows, so `hard_retry_turn_key` hashes it only when the selected profile checks `Healthy`.
#[cold]
#[inline(never)]
pub(super) fn preserve_hard<'b, 'a: 'b>(
    engine: &Engine,
    facts: &RequestFacts<'_>,
    fixed: &[Candidate],
    cx: &Constraints<'a>,
    slot: &'b mut HardExclusions<'a>,
) -> Option<&'b HardExclusions<'a>> {
    let hard = cx.hard_excluded?;
    if !engine.needs_hard_retry_digest_for(
        facts.model,
        facts.phase,
        || *facts,
        |req| req.held_tokens,
    ) {
        return cx.hard_excluded;
    }
    let projected = cx
        .places
        .map(|p| &p[..p.partition_point(|&q| (q as usize) < fixed.len())]);
    let digest = hard
        .stalled_digest
        .and_then(|kd| kd.for_projection(projected))
        .unwrap_or_else(|| match projected {
            Some(places) => MaskDigest::from_admitted_places(fixed, places, cx.stalled, *hard),
            None => MaskDigest::from_admitted(fixed, cx.stalled, *hard),
        });
    *slot = HardExclusions {
        stalled_digest: Some(KeyedDigest::of(projected, digest)),
        written_stalled: true,
        ..*hard
    };
    Some(slot)
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/records/vetoes/tests.rs"]
mod tests;
