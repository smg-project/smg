//! [`run_engines`] and [`run_owned`] defer requests held to places to the staged pass, since a
//! draw or a scorer's walk could reach outside those places.

use super::{
    places, run_single, score_survivors, trace_ordered, Buffers, Engine, Planned, Set, SetFence,
    DRAW_BOUND,
};
use crate::{
    engine::{
        decision::{Decision, Pick, Targets, MAX_TARGETS},
        sticky_sessions::SessionVerdict,
        view::{Candidate, Constraints, Engines, PoolFacts, RequestFacts},
    },
    stages::pickers::{draw_best, target_of},
    Draw,
};

const ENGINE_TARGETS: usize = 2;

/// Across several engines the alternate is the other engine's representative, as an engine's
/// ranks can fail together. On falling back to the full pass, keep the original seed for replay.
#[inline(never)]
pub(super) fn run_engines(
    engine: &Engine,
    index: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    set: Set<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
) -> Decision {
    let at = usize::from(index);
    let (profile, rows) = (engine.planned_at(index), engine.row_tests[at]);
    let candidates = set.candidates;
    buf.reserve(candidates.len());
    buf.reserve_exclusions(rows, facts.tried, cx.excluded);
    let mut draw = Draw::new(facts.seed);
    let rows = rows.map(|tests| tests.asked(facts, cx));
    let decided = match rows {
        _ if places::stated(cx) => Err(false),
        Some(tests) if tests.masked(cx) => {
            let keep = |c: &Candidate| tests.keeps(facts, c, cx) && !cx.masks(c.position);
            by_engines(
                profile, index, facts, pool, candidates, buf, &mut draw, keep,
            )
        }
        Some(tests) => {
            let keep = |c: &Candidate| tests.keeps(facts, c, cx);
            by_engines(
                profile, index, facts, pool, candidates, buf, &mut draw, keep,
            )
        }
        None => {
            let keep = |c: &Candidate| profile.filters.iter().all(|f| f.keep(facts, c, cx));
            by_engines(
                profile, index, facts, pool, candidates, buf, &mut draw, keep,
            )
        }
    };
    let stood = match decided {
        Ok(decision) => return decision,
        Err(stood) => stood,
    };
    let resumed = RequestFacts {
        seed: draw.state(),
        ..*facts
    };
    let mut decision = match rows {
        Some(tests)
            if stood
                && set.plain()
                && !tests.masked(cx)
                && buf.keep_folded(tests, &resumed, candidates, cx) =>
        {
            score_survivors(profile, index, &resumed, pool, candidates, buf, None)
        }
        _ => run_single(profile, index, &resumed, pool, set, cx, buf),
    };
    match &mut decision {
        Decision::Pick(pick) => pick.trace.seed = facts.seed,
        Decision::Shed(shed) => shed.trace.seed = facts.seed,
        Decision::Queue(queue) => queue.trace.seed = facts.seed,
    }
    decision
}

/// On `None` the profile runs with the original seed because the scorer consumes no draws.
#[inline(never)]
pub(super) fn run_owned(
    engine: &Engine,
    index: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    candidates: &[Candidate],
    cx: &Constraints<'_>,
    buf: &mut Buffers,
) -> Option<Decision> {
    if places::stated(cx) {
        return None;
    }
    let at = usize::from(index);
    let (profile, rows) = (&engine.profiles[at], engine.row_tests[at]);
    let weighted = profile.scorers.first()?;
    let stage = &weighted.scorer;
    let mut slot = None;
    let retired = engine.plans[at].resolve_fence(
        SetFence::Unloaded(pool.places),
        candidates,
        None,
        &mut slot,
    );
    let live = |c: &Candidate| !retired.contains_row(c);
    buf.reserve_empty(candidates.len());
    buf.reserve_exclusions(rows, facts.tried, cx.excluded);
    let owned = match rows {
        Some(tests) if tests.masked(cx) => {
            let mut keep =
                |c: &Candidate| live(c) && tests.keeps(facts, c, cx) && !cx.masks(c.position);
            buf.own_by(&**stage, facts, pool, candidates, &mut keep)
        }
        Some(tests) => {
            let mut keep = |c: &Candidate| live(c) && tests.keeps(facts, c, cx);
            buf.own_by(&**stage, facts, pool, candidates, &mut keep)
        }
        None => {
            let mut keep =
                |c: &Candidate| live(c) && profile.filters.iter().all(|f| f.keep(facts, c, cx));
            buf.own_by(&**stage, facts, pool, candidates, &mut keep)
        }
    };
    if !owned || buf.is_empty() {
        return None;
    }
    // Match the full pass's ring scores. Even a sole weight's share can differ from one.
    let mut targets = Targets::new();
    buf.keep_front(MAX_TARGETS);
    let kept = &buf.kept;
    for &row in kept {
        targets.push(target_of(&candidates[row as usize]));
    }
    let share = weighted.sole_share();
    let steps = kept.iter().enumerate().map(|(place, &row)| {
        let step = 1.0 - place as f32 / MAX_TARGETS as f32;
        (candidates[row as usize].id, share * step)
    });
    let trace = trace_ordered(index, facts, pool, steps);
    Some(Decision::Pick(Pick {
        targets,
        trace,
        session_verdict: SessionVerdict::None,
    }))
}

/// `Err` defers to the full pass. Its flag says whether a drawn row survived.
#[expect(
    clippy::too_many_arguments,
    reason = "the profile run's inputs, with the stream and the filters' test"
)]
#[inline(always)]
fn by_engines(
    profile: Planned<'_>,
    index: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    candidates: &[Candidate],
    buf: &mut Buffers,
    draw: &mut Draw,
    mut keep: impl FnMut(&Candidate) -> bool,
) -> Result<Decision, bool> {
    let engines = &pool.engines;
    debug_assert!(candidates
        .iter()
        .enumerate()
        .all(|(place, row)| row.position as usize == place));
    let mut refused = 0;
    let first = if engines.len() > 1 {
        let first = stand_in(draw, engines, candidates, None, &mut keep, &mut refused);
        Some(first.ok_or(false)?)
    } else {
        None
    };
    let drawn = match first {
        Some(a) => {
            let but = Some(a.0);
            let second = stand_in(draw, engines, candidates, but, &mut keep, &mut refused);
            Some((a, second.ok_or(true)?))
        }
        None => None,
    };
    let ties = Draw::new(draw.next_u64());
    let after = RequestFacts {
        seed: draw.state(),
        ..*facts
    };
    let (taken, held, other) = match drawn {
        None => (0, None, None),
        Some(((a_engine, a), (b_engine, b))) => {
            buf.keep_none();
            buf.keep_rows([a, b]);
            let band = buf.combine(profile, &after, candidates);
            let mut two = Targets::new();
            let picker = &profile.picker;
            picker.order_drawn(&after, candidates, &buf.kept, buf.scores(), band, &mut two);
            match two.first() {
                Some(better) if better.position == b => (b_engine, Some(b), Some(a)),
                Some(_) => (a_engine, Some(a), Some(b)),
                None => return Err(true),
            }
        }
    };
    buf.keep_none();
    buf.keep_among(engines.rows(taken as usize), |row| {
        held == Some(row) || candidates.get(row as usize).is_some_and(&mut keep)
    });
    if buf.is_empty() {
        return Err(false);
    }
    let band = buf.combine(profile, &after, candidates);
    let kept = &buf.kept;
    // Only trace ranks scored together on the winning engine. The other engine's
    // representative was scored against a different set.
    let other = other.and_then(|row| candidates.get(row as usize));
    let mut best = [0; ENGINE_TARGETS];
    let slots = ENGINE_TARGETS - usize::from(other.is_some());
    let filled = draw_best(ties, buf.scores(), band, &mut best[..slots]);
    let best = &best[..filled];
    let mut targets = Targets::new();
    for &at in best {
        targets.push(target_of(&candidates[kept[at] as usize]));
    }
    if let Some(other) = other {
        targets.push(target_of(other));
    }
    let handed = best
        .iter()
        .map(|&at| (candidates[kept[at] as usize].id, buf.scores()[at]));
    let trace = trace_ordered(index, facts, pool, handed);
    Ok(Decision::Pick(Pick {
        targets,
        trace,
        session_verdict: SessionVerdict::None,
    }))
}

fn stand_in(
    draw: &mut Draw,
    engines: &Engines<'_>,
    candidates: &[Candidate],
    but: Option<u32>,
    keep: &mut impl FnMut(&Candidate) -> bool,
    refused: &mut u32,
) -> Option<(u32, u32)> {
    let left = engines.len() - usize::from(but.is_some());
    if left == 0 {
        return None;
    }
    while *refused < DRAW_BOUND {
        let mut engine = draw.below(left) as u32;
        if but.is_some_and(|taken| engine >= taken) {
            engine += 1;
        }
        let row = match engines.rows(engine as usize) {
            [] => None,
            [row] => Some(*row),
            rows => rows.get(draw.below(rows.len())).copied(),
        };
        if let Some(row) = row {
            if candidates.get(row as usize).is_some_and(&mut *keep) {
                return Some((engine, row));
            }
        }
        *refused += 1;
    }
    None
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/framework/engines/tests.rs"]
mod tests;
