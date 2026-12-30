use std::{
    panic::{catch_unwind, AssertUnwindSafe},
    sync::Arc,
    time::Instant,
};

use smg_worker::identity::basic::Worker;

use super::{with_buffers, Buffers, DecisionClock, Live, PoolRecords, Singly};
use crate::{
    engine::{
        decision::{Decision, ShadowKind},
        explain::shadow::{budget_left, Shadow, Shadowed, SHADOW_FLOOR},
        framework::{release, Engine, ShadowDrawn, ShadowRows, DRAW_FROM},
        view::{Candidate, Constraints, HardExclusions, KeyedDigest, PoolFacts, RequestFacts},
    },
    policies::consistent_hashing::LentRing,
};

pub(crate) type Lends<'a> = &'a dyn Fn(u16) -> Option<(&'a dyn LentRing, &'a [u64])>;

/// A panic in the shadow's run, a lender's included, is caught and the live decision stands. The
/// buffers are kept: each entry writes the scratch it reads, and the keeping entry first forgets
/// the kept session reading.
pub(crate) fn decide(
    engine: &Engine,
    pool: &PoolRecords,
    workers: &[Arc<dyn Worker>],
    live: &Live<'_>,
    facts: &mut RequestFacts<'_>,
    cx: &Constraints<'_>,
    shadow: (u32, ShadowRows, Lends<'_>),
) -> (Decision, Shadow) {
    live.date(facts);
    if cx.stalled.is_empty() && !shadow.1.shown() {
        decide_as::<false, false>(engine, pool, workers, live, facts, cx, shadow)
    } else {
        decide_apart(engine, pool, workers, live, facts, cx, shadow)
    }
}

pub(crate) fn decide_by_request(
    engine: &Engine,
    pool: &PoolRecords,
    workers: &[Arc<dyn Worker>],
    live: &Live<'_>,
    facts: &mut RequestFacts<'_>,
    cx: &Constraints<'_>,
    lends: Lends<'_>,
) -> (Decision, Shadow) {
    live.date(facts);
    let unfound = (u32::MAX, ShadowRows::Apart, lends);
    decide_as::<true, true>(engine, pool, workers, live, facts, cx, unfound)
}

#[cold]
#[inline(never)]
fn decide_apart(
    engine: &Engine,
    pool: &PoolRecords,
    workers: &[Arc<dyn Worker>],
    live: &Live<'_>,
    facts: &RequestFacts<'_>,
    cx: &Constraints<'_>,
    shadow: (u32, ShadowRows, Lends<'_>),
) -> (Decision, Shadow) {
    decide_as::<true, false>(engine, pool, workers, live, facts, cx, shadow)
}

#[inline(always)]
fn decide_as<const APART: bool, const FOUND: bool>(
    engine: &Engine,
    pool: &PoolRecords,
    workers: &[Arc<dyn Worker>],
    live: &Live<'_>,
    facts: &RequestFacts<'_>,
    cx: &Constraints<'_>,
    shadow: (u32, ShadowRows, Lends<'_>),
) -> (Decision, Shadow) {
    let (binding, reads, lends) = shadow;
    // The closure takes its captures by value, as [`super::decide`]'s does:
    // a borrow of one would be the address of this body's own copy of it.
    with_buffers(move |buffers: &mut Buffers| {
        buffers.ready::<false>(live);
        if !APART
            && !FOUND
            && pool.len() >= DRAW_FROM
            && !cx.is_restricted()
            && matches!(reads, ShadowRows::Same | ShadowRows::Unnamed)
            && budget_left(facts) >= SHADOW_FLOOR
        {
            let unsaid = pool.facts(live, false);
            let unnamed = reads == ShadowRows::Unnamed;
            if let Some(drawn) =
                engine.drawn_for_shadow(binding, unnamed, facts, &unsaid, pool.len())
            {
                return draw_shadow(
                    engine,
                    pool,
                    drawn,
                    workers,
                    live,
                    facts,
                    &unsaid,
                    cx,
                    (binding, unnamed, lends),
                    buffers,
                );
            }
        }
        let (rows, pool_facts, scratch) = buffers.write_whole(pool, workers, live);
        let refreshed_hard;
        let refreshed_cx;
        let cx = if let Some(hard) = cx.hard_excluded.filter(|h| {
            h.list_digest
                .and_then(|kd| kd.for_projection(cx.places))
                .is_none()
        }) {
            let digest = match cx.places {
                Some(p) => pool.hard_places_digest(p),
                None => Some(pool.whole_digest()),
            };
            if let Some(d) = digest {
                refreshed_hard = HardExclusions {
                    list_digest: Some(KeyedDigest::of(cx.places, d)),
                    ..*hard
                };
                refreshed_cx = Constraints {
                    hard_excluded: Some(&refreshed_hard),
                    ..*cx
                };
                &refreshed_cx
            } else {
                cx
            }
        } else {
            cx
        };
        if engine.turns_a_set() {
            pool.say_whole(rows, scratch);
        }
        let mut written_hard;
        let written;
        let cx = if !APART || cx.stalled.is_empty() {
            cx
        } else {
            let mut next = super::vetoes::written(engine, facts.model, facts.phase, rows, cx);
            if next.stalled.is_empty() && cx.has_hard_exclusions() {
                written_hard = HardExclusions::default();
                next.hard_excluded = super::vetoes::preserve_hard(
                    engine,
                    facts,
                    pool.fixed(),
                    cx,
                    &mut written_hard,
                );
            }
            written = next;
            &written
        };
        let decided = if FOUND {
            engine.decide_keeping_by_request(facts, &pool_facts, rows, cx, scratch)
        } else {
            engine.decide_keeping(facts, &pool_facts, rows, cx, scratch)
        };
        let (binding, reads) = if FOUND {
            match engine.shadow_found(scratch) {
                Some(found) => found,
                None => return (decided, Shadow::NotDue),
            }
        } else {
            (binding, reads)
        };
        let counted = move |kind, first| {
            Shadow::Said(Shadowed {
                binding,
                kind,
                first,
            })
        };
        let left = budget_left(facts);
        let behind;
        let (reads, facts) = if APART && reads.shown() {
            behind = left_behind(live.clock, live.now_micros, facts);
            (reads.plain(), &behind)
        } else {
            (reads, facts)
        };
        let reads = match reads {
            ShadowRows::Same | ShadowRows::Unnamed if left >= SHADOW_FLOOR => reads,
            ShadowRows::Same
            | ShadowRows::Unnamed
            | ShadowRows::Own
            | ShadowRows::Apart
            | ShadowRows::SameShown
            | ShadowRows::UnnamedShown => {
                return (decided, counted(ShadowKind::Skipped, None));
            }
            ShadowRows::Sides => return (decided, Shadow::NotDue),
        };
        let ran = catch_unwind(AssertUnwindSafe(|| {
            let lent = if engine.names_a_shadow_on_a_ring() {
                engine.shadow_ring_profile(binding, facts, rows)
            } else {
                None
            };
            let stated;
            let facts = match lent.and_then(lends) {
                Some((ring, places)) => {
                    stated = RequestFacts {
                        ring: Some(ring),
                        ring_positions: places,
                        ..*facts
                    };
                    &stated
                }
                None => facts,
            };
            if reads == ShadowRows::Unnamed {
                // A profile that reads no affinity column is named no row, live or as a shadow: the
                // names would turn its pick to a draw.
                let unnamed = RequestFacts {
                    named: None,
                    ..*facts
                };
                if FOUND {
                    engine.shadow_kept(&unnamed, &pool_facts, rows, cx, scratch)
                } else {
                    engine.shadow(&unnamed, &pool_facts, rows, cx, scratch)
                }
            } else if FOUND {
                engine.shadow_kept(facts, &pool_facts, rows, cx, scratch)
            } else {
                engine.shadow(facts, &pool_facts, rows, cx, scratch)
            }
        }));
        let outcome = match ran {
            Ok(Some(decision)) => {
                let first = decision.pick().and_then(|pick| pick.targets.first());
                counted(
                    ShadowKind::of(&decided, &decision),
                    first.map(|target| target.id),
                )
            }
            Ok(None) => Shadow::NotDue,
            Err(payload) => {
                // A payload's own drop can panic: the engine's helper
                // frees it under a catch of its own.
                release(payload);
                Shadow::Faulted
            }
        };
        (decided, outcome)
    })
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "one shadowed draw's inputs and the calling thread's buffers"
)]
fn draw_shadow(
    engine: &Engine,
    pool: &PoolRecords,
    drawn: ShadowDrawn,
    workers: &[Arc<dyn Worker>],
    live: &Live<'_>,
    facts: &RequestFacts<'_>,
    unsaid: &PoolFacts<'_>,
    cx: &Constraints<'_>,
    (binding, unnamed, lends): (u32, bool, Lends<'_>),
    buffers: &mut Buffers,
) -> (Decision, Shadow) {
    let (rows, written, mark, scratch) = buffers.stamped(pool.len());
    let singly = Singly::new(pool, workers, live);
    let fast = singly
        .fast_regular_parts()
        .filter(|_| !live.stamps() && singly.simple);
    let singly_ref = &singly;
    let mut write_fast;
    let mut write_slow;
    let write: &mut dyn FnMut(&Candidate, &mut Candidate) = match fast {
        Some((table, origin)) => {
            write_fast = move |fixed: &Candidate, row: &mut Candidate| {
                singly_ref
                    .write_fast_regular_once::<false>(table, origin, fixed, row, written, mark);
            };
            &mut write_fast
        }
        None => {
            write_slow = move |fixed: &Candidate, row: &mut Candidate| {
                singly_ref.write_once(fixed, row, written, mark);
            };
            &mut write_slow
        }
    };
    let mut widen = || {
        if !singly.has_reported.get() {
            singly.convert_whole();
        }
    };
    let decided = engine.decide_drawn_with::<false>(
        drawn.live(),
        facts,
        unsaid,
        &pool.fixed,
        rows,
        write,
        &mut widen,
        cx,
        scratch,
    );
    let all_written = !decided.trace().drew_first();
    let ran = catch_unwind(AssertUnwindSafe(|| {
        let lent = engine
            .names_a_shadow_on_a_ring()
            .then(|| engine.shadow_ring_profile(binding, facts, &pool.fixed))
            .flatten()
            .and_then(lends);
        let restated;
        let facts = if lent.is_some() || unnamed {
            restated = RequestFacts {
                ring: lent.map_or(facts.ring, |(ring, _)| Some(ring)),
                ring_positions: lent.map_or(facts.ring_positions, |(_, places)| places),
                named: if unnamed { None } else { facts.named },
                ..*facts
            };
            &restated
        } else {
            facts
        };
        engine.shadow_drawn(
            drawn,
            all_written,
            facts,
            unsaid,
            &pool.fixed,
            rows,
            write,
            &mut widen,
            cx,
            scratch,
        )
    }));
    let outcome = match ran {
        Ok(decision) => Shadow::Said(Shadowed {
            binding,
            kind: ShadowKind::of(&decided, &decision),
            first: decision
                .pick()
                .and_then(|p| p.targets.first())
                .map(|t| t.id),
        }),
        Err(payload) => {
            release(payload);
            Shadow::Faulted
        }
    };
    (decided, outcome)
}

/// The stated budget is the time at the host's receipt; the time since the live decision's instant
/// on its own clock is taken off, and none left reads as none.
#[cold]
#[inline(never)]
pub(crate) fn left_behind<'a>(
    clock: &DecisionClock,
    decided_micros: u64,
    facts: &RequestFacts<'a>,
) -> RequestFacts<'a> {
    let spent = clock.micros(Instant::now()).saturating_sub(decided_micros);
    let left = u64::from(facts.budget_micros).saturating_sub(spent);
    RequestFacts {
        budget_micros: u32::try_from(left).unwrap_or(u32::MAX),
        ..*facts
    }
}
