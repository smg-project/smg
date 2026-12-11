//! One single decision over a gateway's own data, followed by the decision
//! of its binding's shadow profile.
//!
//! The live decision is the one [`super::decide`] makes, at the engine's
//! entry that keeps its working state ([`Engine::decide_keeping`]). The
//! binding's shadow profile then decides over the same records and the same
//! scratch ([`Engine::shadow`]), before the live decision is returned: the
//! rows, the counts and the session reading are those the live decision
//! read, and no stage has heard of the request. The shadow writes its own
//! stages and the scratch, and nothing else: it issues no lease, sends no
//! event to a stage, moves no session pin and reads no worker a second
//! time. What is returned is the live decision's value.

use std::{
    panic::{catch_unwind, AssertUnwindSafe},
    sync::Arc,
    time::Instant,
};

use smg_worker::identity::basic::Worker;

use super::{with_buffers, Buffers, DecisionClock, Live, PoolRecords};
use crate::{
    engine::{
        decision::{Decision, ShadowKind},
        explain::shadow::{budget_left, Shadow, Shadowed, SHADOW_FLOOR},
        framework::{release, Engine, ShadowRows},
        view::{with_multi_rank_spill, Constraints, RequestFacts},
    },
    policies::consistent_hashing::LentRing,
};

/// What a request lends its binding's shadow profile alone, asked with
/// that profile's index: the ring and the request's places on it
/// ([`RequestMaker::shadow_ring`](crate::engine::decision_engine::RequestMaker::shadow_ring)).
pub(crate) type Lends<'a> = &'a dyn Fn(u16) -> Option<(&'a dyn LentRing, &'a [u64])>;

/// [`super::decide`] for a request whose binding names a shadow profile:
/// the live decision, and the shadow's outcome. `shadow` is what the engine
/// says of the binding ([`Engine::shadow_for`]): its position, and how its
/// shadow profile reads the affinity rows the live decision is handed; and
/// what the request lends that profile alone ([`Lends`]).
///
/// Every worker's record is written, once ([`PoolRecords::write`]), for the
/// two decisions: the shadow profile reads the pool, so a live profile that
/// draws is not handed the drawn workers' records alone. Its draw is made
/// over the whole write, which gives the pick the short write gives.
///
/// A standing veto stated beside the records is written into them where
/// the live profile or the shadow profile shows its rows to a plugin, as
/// [`super::decide`] writes it ([`super::vetoes::written`]). Both
/// decisions then read the same records under the same constraints.
///
/// A shadow profile is not run in three cases, and its decision is counted
/// as skipped ([`ShadowKind::Skipped`]). A request with less than
/// [`SHADOW_FLOOR`] of its stated budget left keeps that for its answer.
/// A shadow profile that shows its rows to a plugin waits for the plugin's
/// answer: the engine asks it only of a request that has the plugins'
/// frames left beside that floor ([`Engine::shadow`]), and it is stated
/// here what the request has left behind its live decision
/// ([`left_behind`]). A shadow the engine declines for its frames is
/// counted as skipped too ([`ShadowKind::of`]).
/// And the affinity rows the live decision was handed are not the shadow
/// profile's where that profile would be handed others: rows of another
/// warm-up ruling or another record ([`ShadowRows::Apart`]), or rows of
/// its own ([`ShadowRows::Own`]), which no caller builds for a shadow
/// here. A caller states the last for one request too: a head of a lent
/// placement map stands by the live profile's test, and a shadow profile
/// not known to be held to that test would be named rows of its own
/// (`in_process::with_shadow`). A shadow profile that reads no affinity
/// column runs without the rows named for the live one
/// ([`ShadowRows::Unnamed`]).
///
/// A shadow profile that reads a ring beside a live profile that reads
/// none is stated its own place on the ring the request is lent
/// ([`Engine::shadow_ring_profile`]). It is stated here, inside the
/// shadow's run: behind the live decision, behind the floor, and under the
/// catch, so a lender that panics is the shadow's fault.
///
/// A shadow profile that panics is caught here: the live decision stands
/// as decided. The thread's buffers are kept, as behind a live decision
/// that panics: each entry writes the scratch it reads, and the keeping
/// entry forgets the kept session reading first. The word on a trace's
/// best rows alone is shared: the live decision's stands for its shadow.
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

/// [`decide`] for a request whose model's requests ask their binding's
/// shadow by the request: under a document that matches by a fact of the
/// request, a binding the model's requests can take names a shadow
/// ([`Engine::SHADOW_BY_REQUEST`]), and no caller knows the request's
/// binding ahead. The live decision finds the binding, asks its canary
/// there and keeps the place of a binding whose own profile decided
/// ([`Engine::decide_keeping_by_request`]). That binding's shadow word is
/// read at the place ([`Engine::shadow_found`]), and its shadow profile
/// decides behind the live one as [`decide`] says, over the same records
/// ([`Engine::shadow_kept`]): the binding is found once.
///
/// No shadow is due where the binding names none, where its canary took
/// the request, and where no binding took it. A document's check refuses
/// a shadow profile that reads who holds a prompt beside such a match, so
/// a shadow there is named no rows of its own. `lends` is what the request
/// lends a shadow profile alone ([`Lends`]): the document's one profile
/// that reads a ring may be a binding's shadow, and is stated its own
/// place inside its run as under one binding.
///
/// Every worker's record is written, as [`decide`] writes it, for a
/// request whose binding names no shadow too: the word is its model's.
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

/// The body of [`decide`]. `APART` is the decision under a veto to write
/// or beside a shadow profile that shows its rows ([`decide_apart`]): it
/// holds the write and the clock read of that shadow, and the decision of
/// every other request holds neither. `FOUND` is the decision of a request
/// whose binding the live decision finds ([`decide_by_request`]): the
/// binding's place and its shadow's word are read behind that decision,
/// in the place of the two `shadow` states. In line in each caller.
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
    let multi_ranks = pool.multi_rank_spill(workers, live);
    with_multi_rank_spill(multi_ranks, || {
        // The closure takes its captures by value, as [`super::decide`]'s does:
        // a borrow of one would be the address of this body's own copy of it.
        with_buffers(move |buffers: &mut Buffers| {
            if live.unread {
                buffers.scratch.unread(true);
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
    })
}

/// `facts` as a shadow profile that shows its rows to a plugin is stated
/// them ([`ShadowRows::SameShown`], [`ShadowRows::UnnamedShown`], and a
/// pair's side of that kind): with what the request has left behind its
/// live decision, whose instant on `clock` is `decided_micros`.
///
/// The engine asks such a shadow only of a request that has its plugins'
/// frames left, by the budget it is handed ([`Engine::shadow`]). The budget
/// a request came with is the time it had at its host's receipt, and a live
/// decision that waited on a plugin of its own spent a part of it. So the
/// time since the decision's instant is read here, on the decision's own
/// clock, and the shadow is handed the rest: none left reads as none.
///
/// One clock read, for a shadow of this kind alone. Cold and out of line: a
/// shadow profile that shows its rows to no plugin never comes here.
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
