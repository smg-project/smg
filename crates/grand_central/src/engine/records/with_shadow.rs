//! One single decision over a gateway's own data, followed by the decision
//! of its binding's shadow profile.
//!
//! The live decision is the one [`super::decide`] makes, at the engine's
//! entry that keeps its working state ([`Engine::decide_keeping`]). The
//! binding's shadow profile then decides over the same records and the same
//! scratch ([`Engine::shadow`]), before the live decision is returned: the
//! rows, the counts and the session reading are those the live decision
//! read, and no stage has heard of the request. From [`DRAW_FROM`] rows up,
//! when no standing veto or place constraint applies, `reads` is
//! [`ShadowRows::Same`] or [`ShadowRows::Unnamed`], remaining budget is at
//! least [`SHADOW_FLOOR`], and both profiles draw first
//! ([`Engine::drawn_for_shadow`]), only the rows either draw touches are
//! written, each at most once, and the shadow runs through
//! [`Engine::shadow_drawn`]. The shadow writes its own stages and the
//! scratch, and nothing else: it issues no lease, sends no event to a stage,
//! moves no session pin and reads no worker a second time. What is returned
//! is the live decision's value.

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
        view::{Candidate, Constraints, PoolFacts, RequestFacts},
    },
    policies::consistent_hashing::LentRing,
};

/// What a request lends its binding's shadow profile alone, asked with
/// that profile's index: the ring and the request's places on it
/// ([`RequestMaker::shadow_ring`](crate::engine::decision_engine::RequestMaker::shadow_ring)).
pub(crate) type Lends<'a> = &'a dyn Fn(u16) -> Option<(&'a dyn LentRing, &'a [u64])>;

/// [`super::decide`] for a request whose binding names a shadow profile:
/// the live decision, then the shadow's outcome. `shadow` is the binding's
/// position and rows word ([`Engine::shadow_for`]) and its [`Lends`].
/// From [`DRAW_FROM`] rows up without standing vetoes or place constraints,
/// when `reads` is [`ShadowRows::Same`] or [`ShadowRows::Unnamed`], budget is
/// at least [`SHADOW_FLOOR`], and [`Engine::drawn_for_shadow`] finds both
/// draws, `draw_shadow` writes only the rows either draw asks about (each at
/// most once) and runs the shadow via [`Engine::shadow_drawn`]. Otherwise
/// every worker's record is written once for both decisions; a live draw
/// over it gives the pick a short write gives. A standing veto is written in
/// where a profile shows its rows to a plugin ([`super::vetoes::written`]).
/// The shadow is [`ShadowKind::Skipped`] under [`SHADOW_FLOOR`] of budget
/// left, under [`ShadowRows::Own`] or [`ShadowRows::Apart`], or declined for
/// its frames ([`ShadowKind::of`]). A panic in its run, a lender's included,
/// is caught: the live decision stands; the buffers are kept, as each entry
/// writes the scratch it reads and the keeping entry first forgets the kept
/// session reading. The shadow reads the live decision's best-rows word.
pub(crate) fn decide(
    engine: &Engine,
    pool: &PoolRecords,
    workers: &[Arc<dyn Worker>],
    live: &Live<'_>,
    facts: &mut RequestFacts<'_>,
    cx: &Constraints<'_>,
    shadow: (u32, ShadowRows, Lends<'_>),
) -> (Decision, Shadow) {
    facts.now_micros = live.now_micros;
    // A veto to write into the records, or a shadow profile that shows its
    // rows to a plugin: out of line, so the road of every other request
    // holds neither.
    if cx.stalled.is_empty() && !shadow.1.shown() {
        decide_as::<false, false>(engine, pool, workers, live, facts, cx, shadow)
    } else {
        decide_apart(engine, pool, workers, live, facts, cx, shadow)
    }
}

/// [`decide`] where only the live decision finds the binding: under a
/// document that matches by a fact of the request, a binding its model's
/// requests can take names a shadow ([`Engine::SHADOW_BY_REQUEST`]). The
/// live decision keeps the place of a binding whose own profile decided
/// ([`Engine::decide_keeping_by_request`]); that binding's shadow word is
/// read there ([`Engine::shadow_found`]) and its shadow decides as under
/// [`decide`] ([`Engine::shadow_kept`]), so the binding is found once.
///
/// No shadow is due where the binding names none, its canary took the
/// request, or no binding took it; every record is written regardless. The
/// document's check refuses a shadow that reads who holds a prompt beside
/// such a match, so none is named rows of its own. `lends` is as for [`decide`].
pub(crate) fn decide_by_request(
    engine: &Engine,
    pool: &PoolRecords,
    workers: &[Arc<dyn Worker>],
    live: &Live<'_>,
    facts: &mut RequestFacts<'_>,
    cx: &Constraints<'_>,
    lends: Lends<'_>,
) -> (Decision, Shadow) {
    facts.now_micros = live.now_micros;
    // The binding and its word are the live decision's to find.
    let unfound = (u32::MAX, ShadowRows::Apart, lends);
    decide_as::<true, true>(engine, pool, workers, live, facts, cx, unfound)
}

/// [`decide`] under a standing veto stated beside the records, or for a
/// shadow profile that shows its rows to a plugin: the same decision, out
/// of line.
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

/// The body of [`decide`]. `APART` holds the veto write and the clock read
/// of a shadow that shows its rows ([`decide_apart`]); the decision of every
/// other request holds neither. `FOUND` reads the binding's place and its
/// shadow's word behind the live decision ([`decide_by_request`]), in place
/// of the first two fields of `shadow`.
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
        if live.unread {
            buffers.scratch.unread(true);
        }
        if !APART
            && !FOUND
            && pool.len() >= DRAW_FROM
            && cx.places.is_none()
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
        let Buffers {
            whole,
            stands,
            scratch,
            ..
        } = buffers;
        let (rows, pool_facts) = pool.write_over::<true, false>(workers, live, whole, stands);
        if engine.turns_a_set() {
            pool.say_whole(rows, scratch);
        }
        let written;
        let cx = if !APART || cx.stalled.is_empty() {
            cx
        } else {
            written = super::vetoes::written(engine, facts.model, facts.phase, rows, cx);
            &written
        };
        let decided = if FOUND {
            engine.decide_keeping_by_request(facts, &pool_facts, rows, cx, scratch)
        } else {
            engine.decide_keeping(facts, &pool_facts, rows, cx, scratch)
        };
        // Behind a decision that found its binding, the shadow is the one
        // of the binding at the place it kept.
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
        // A shadow profile that shows its rows to a plugin waits for an
        // answer. It is stated what the request has left behind the live
        // decision, and asked under the word of the rows it reads.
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
            // A pair's sides are no single's shadow.
            ShadowRows::Sides => return (decided, Shadow::NotDue),
        };
        let ran = catch_unwind(AssertUnwindSafe(|| {
            // The engine's word first: under a document none of whose
            // single bindings names a shadow on a ring, the shadow looks
            // up no binding to learn that it is stated no place.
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
            // Behind a decision that kept its binding's place the shadow
            // reads its binding there, and looks none up.
            if reads == ShadowRows::Unnamed {
                // A profile that reads no affinity column is named no row,
                // live or as a shadow: the names would turn its pick to a
                // draw.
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

/// Runs live and shadow draws over `rows`, writing each touched worker's record at most once.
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
    let Buffers {
        rows,
        written,
        stamp,
        scratch,
        ..
    } = buffers;
    if rows.len() < pool.len() {
        rows.resize(pool.len(), Candidate::default());
    }
    if written.len() < pool.len() {
        written.resize(pool.len(), 0);
    }
    *stamp = stamp.wrapping_add(1);
    if *stamp == 0 {
        written.fill(0);
        *stamp = 1;
    }
    let mark = *stamp;
    let (rows, written) = (&mut rows[..pool.len()], &mut written[..pool.len()]);
    let singly = Singly::new(pool, workers, live);
    let mut write = |fixed: &Candidate, row: &mut Candidate| {
        if let Some(slot) = written.get_mut(fixed.position as usize) {
            if *slot == mark {
                return;
            }
            *slot = mark;
        }
        singly.write(fixed, row);
    };
    let decided = engine.decide_drawn::<false>(
        drawn.live(),
        facts,
        unsaid,
        &pool.fixed,
        rows,
        &mut write,
        cx,
        scratch,
    );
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
            facts,
            unsaid,
            &pool.fixed,
            rows,
            &mut write,
            cx,
            scratch,
        )
    }));
    pool.paid(&singly);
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

/// `facts` for a shadow profile that shows its rows to a plugin
/// ([`ShadowRows::SameShown`], [`ShadowRows::UnnamedShown`], and a pair's
/// side of that kind), with the budget the request has left behind its live
/// decision, whose instant on `clock` is `decided_micros`.
///
/// The engine asks such a shadow only of a request that has its plugins'
/// frames left by this budget ([`Engine::shadow`]). The stated budget is the
/// time at the host's receipt, and a live decision that waited on a plugin
/// spent part of it, so the time since the decision's instant is read on its
/// own clock and taken off: none left reads as none.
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
