use std::{ops::ControlFlow, sync::Arc};

use smg_worker::identity::basic::Worker;

use super::{keep_left, vetoes, with_buffers, Buffers, Live, PoolRecords, Singly};
use crate::engine::{
    decision::{Decision, Target},
    framework::{AloneProfile, Drawn, Engine, HardClaimOutcome, RetryDraw, Scratch, DRAW_FROM},
    view::{Candidate, Constraints, HardExclusions, PoolFacts, RequestFacts},
};

/// Ask it only of a list of two rows or more with no engine's ranks, every worker of which
/// stands: there no row is refused, so the draw's pick is [`decide`]'s.
pub(crate) fn pick_drawn(
    engine: &Engine,
    pool: &PoolRecords,
    profile: AloneProfile,
    workers: &[Arc<dyn Worker>],
    live: &Live<'_>,
    facts: &mut RequestFacts<'_>,
) -> Option<Target> {
    with_buffers(move |buffers: &mut Buffers| {
        let Buffers { rows, scratch, .. } = buffers;
        if rows.len() < pool.len() {
            rows.resize(pool.len(), Candidate::default());
        }
        let rows = &mut rows[..pool.len()];
        let singly = Singly::standing(pool, workers, live);
        if let Some((table, origin)) = singly
            .fast_regular_parts()
            .filter(|_| !live.stamps() && singly.simple)
        {
            let singly = &singly;
            engine.pick_drawn(
                profile,
                facts,
                &pool.fixed,
                rows,
                move |fixed, row| {
                    singly.write_fast_regular::<false, false, false>(table, origin, fixed, row);
                },
                scratch,
            )
        } else {
            engine.pick_drawn(
                profile,
                facts,
                &pool.fixed,
                rows,
                |fixed, row| singly.write(fixed, row),
                scratch,
            )
        }
    })
}

pub(crate) fn pick_drawn_ruled(
    engine: &Engine,
    pool: &PoolRecords,
    profile: AloneProfile,
    workers: &[Arc<dyn Worker>],
    live: &Live<'_>,
    facts: &mut RequestFacts<'_>,
    takes: &impl Fn(&dyn Worker) -> bool,
) -> Option<Target> {
    with_buffers(move |buffers: &mut Buffers| {
        let Buffers { rows, scratch, .. } = buffers;
        let unsaid = pool.facts(live, false);
        if rows.len() < pool.len() {
            rows.resize(pool.len(), Candidate::default());
        }
        let rows = &mut rows[..pool.len()];
        let singly = Singly::new(pool, workers, live);
        let singly_ref = &singly;
        let mut write_fast;
        let mut write_slow;
        let write: &mut dyn FnMut(&Candidate, &mut Candidate) -> bool =
            match singly.fast_regular_parts().filter(|_| !live.stamps()) {
                Some((table, origin)) => {
                    write_fast = move |fixed: &Candidate, row: &mut Candidate| {
                        let worker = workers.get(fixed.position as usize);
                        let taken = worker.is_some_and(|worker| takes(worker.as_ref()));
                        if taken {
                            singly_ref.write_fast_regular::<false, false, true>(
                                table, origin, fixed, row,
                            );
                        }
                        taken
                    };
                    &mut write_fast
                }
                None => {
                    write_slow = move |fixed: &Candidate, row: &mut Candidate| {
                        let worker = workers.get(fixed.position as usize);
                        let taken = worker.is_some_and(|worker| takes(worker.as_ref()));
                        if taken {
                            singly_ref.write(fixed, row);
                        }
                        taken
                    };
                    &mut write_slow
                }
            };
        engine.pick_drawn_admitted(profile, facts, &unsaid, &pool.fixed, rows, write, scratch)
    })
}

impl PoolRecords {
    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "one decision's inputs and the calling thread's two buffers"
    )]
    fn draw<const AGAIN: bool>(
        &self,
        engine: &Engine,
        drawn: Drawn,
        workers: &[Arc<dyn Worker>],
        live: &Live<'_>,
        facts: &RequestFacts<'_>,
        unsaid: &PoolFacts<'_>,
        cx: &Constraints<'_>,
        rows: &mut Vec<Candidate>,
        scratch: &mut Scratch,
    ) -> Decision {
        if rows.len() < self.len() {
            rows.resize(self.len(), Candidate::default());
        }
        let rows = &mut rows[..self.len()];
        let singly = Singly::new(self, workers, live);
        let singly_ref = &singly;
        let mut widen = move || {
            if !singly_ref.has_reported.get() {
                singly_ref.convert_whole();
            }
        };
        let mut write_fast_simple;
        let mut write_fast_stamped_simple;
        let mut write_fast_full;
        let mut write_fast_stamped_full;
        let mut write_held_simple;
        let mut write_held_object_simple;
        let mut write_slow;
        let write: &mut dyn FnMut(&Candidate, &mut Candidate) = if let Some((table, origin)) =
            singly.fast_regular_parts()
        {
            match (live.stamps(), singly.simple) {
                (false, true) => {
                    write_fast_simple = move |fixed: &Candidate, row: &mut Candidate| {
                        singly_ref
                            .write_fast_regular::<true, false, false>(table, origin, fixed, row);
                    };
                    &mut write_fast_simple
                }
                (true, true) => {
                    write_fast_stamped_simple = move |fixed: &Candidate, row: &mut Candidate| {
                        singly_ref
                            .write_fast_regular::<true, true, false>(table, origin, fixed, row);
                    };
                    &mut write_fast_stamped_simple
                }
                (false, false) => {
                    write_fast_full = move |fixed: &Candidate, row: &mut Candidate| {
                        singly_ref
                            .write_fast_regular::<true, false, true>(table, origin, fixed, row);
                    };
                    &mut write_fast_full
                }
                (true, false) => {
                    write_fast_stamped_full = move |fixed: &Candidate, row: &mut Candidate| {
                        singly_ref
                            .write_fast_regular::<true, true, true>(table, origin, fixed, row);
                    };
                    &mut write_fast_stamped_full
                }
            }
        } else if let Some(reported) = singly.held_simple_rows() {
            if singly.use_runtime {
                write_held_simple = move |fixed: &Candidate, row: &mut Candidate| {
                    singly_ref.write_held_simple(reported, fixed, row);
                };
                &mut write_held_simple
            } else {
                write_held_object_simple = move |fixed: &Candidate, row: &mut Candidate| {
                    singly_ref.write_held_object_simple(reported, fixed, row);
                };
                &mut write_held_object_simple
            }
        } else {
            write_slow = move |fixed: &Candidate, row: &mut Candidate| singly_ref.write(fixed, row);
            &mut write_slow
        };
        engine.decide_drawn_with::<AGAIN>(
            drawn,
            facts,
            unsaid,
            &self.fixed,
            rows,
            write,
            &mut widen,
            cx,
            scratch,
        )
    }

    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "one decision's inputs and the calling thread's two buffers"
    )]
    fn claim(
        &self,
        engine: &Engine,
        drawn: Drawn,
        workers: &[Arc<dyn Worker>],
        live: &Live<'_>,
        facts: &RequestFacts<'_>,
        unsaid: &PoolFacts<'_>,
        cx: &Constraints<'_>,
        rows: &mut Vec<Candidate>,
        scratch: &mut Scratch,
    ) -> Option<Decision> {
        if self.places.is_empty()
            || cx.is_restricted()
            || facts.attempt != 0
            || !facts.tried.is_empty()
        {
            return None;
        }
        if rows.len() < self.len() {
            rows.resize(self.len(), Candidate::default());
        }
        let rows = &mut rows[..self.len()];
        let singly = Singly::new(self, workers, live);
        let singly_ref = &singly;
        let mut widen = move || {
            if !singly_ref.has_reported.get() {
                singly_ref.convert_whole();
            }
        };
        let mut write_fast;
        let mut write_slow;
        let write: &mut dyn FnMut(&Candidate, &mut Candidate) = match singly
            .fast_regular_parts()
            .filter(|_| !live.stamps() && singly.simple)
        {
            Some((table, origin)) => {
                write_fast = move |fixed: &Candidate, row: &mut Candidate| {
                    singly_ref.write_fast_regular::<true, false, false>(table, origin, fixed, row);
                };
                &mut write_fast
            }
            None => {
                write_slow =
                    move |fixed: &Candidate, row: &mut Candidate| singly_ref.write(fixed, row);
                &mut write_slow
            }
        };
        engine.decide_claimed_with(
            drawn,
            facts,
            unsaid,
            &self.fixed,
            rows,
            write,
            &mut widen,
            cx,
            scratch,
        )
    }

    #[cold]
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "one decision's inputs and the calling thread's two buffers"
    )]
    fn claim_hard<const AGAIN: bool>(
        &self,
        engine: &Engine,
        drawn: Drawn,
        workers: &[Arc<dyn Worker>],
        live: &Live<'_>,
        facts: &RequestFacts<'_>,
        unsaid: &PoolFacts<'_>,
        cx: &Constraints<'_>,
        rows: &mut Vec<Candidate>,
        scratch: &mut Scratch,
    ) -> HardClaimOutcome {
        let Some(places) = self.places.by_id() else {
            return HardClaimOutcome::ScanPool;
        };
        if rows.len() < self.len() {
            rows.resize(self.len(), Candidate::default());
        }
        let rows = &mut rows[..self.len()];
        let singly = Singly::new(self, workers, live);
        let singly_ref = &singly;
        let mut widen = move || {
            if !singly_ref.has_reported.get() {
                singly_ref.convert_whole();
            }
        };
        let mut write_fast;
        let mut write_slow;
        let write: &mut dyn FnMut(&Candidate, &mut Candidate) = match singly
            .fast_regular_parts()
            .filter(|_| !live.stamps() && singly.simple)
        {
            Some((table, origin)) => {
                write_fast = move |fixed: &Candidate, row: &mut Candidate| {
                    singly_ref.write_fast_regular::<true, false, false>(table, origin, fixed, row);
                };
                &mut write_fast
            }
            None => {
                write_slow =
                    move |fixed: &Candidate, row: &mut Candidate| singly_ref.write(fixed, row);
                &mut write_slow
            }
        };
        engine.decide_claimed_hard_with::<AGAIN>(
            drawn,
            facts,
            unsaid,
            &self.fixed,
            places,
            rows,
            write,
            &mut widen,
            cx,
            scratch,
        )
    }

    #[inline(never)]
    fn held<const ASKED: bool>(
        &self,
        engine: &Engine,
        workers: &[Arc<dyn Worker>],
        live: &Live<'_>,
        facts: &RequestFacts<'_>,
        cx: &Constraints<'_>,
        buffers: &mut Buffers,
    ) -> Decision {
        if cx.has_hard_exclusions() {
            return self.pass_hard::<ASKED>(engine, workers, live, facts, cx, buffers);
        }
        let (rows, pool_facts, scratch) = match cx.places {
            Some(places) => buffers.write_held(self, workers, live, places),
            None => buffers.write_whole(self, workers, live),
        };
        self.pass::<ASKED, false>(engine, facts, &pool_facts, rows, cx, scratch)
    }

    #[cold]
    #[inline(never)]
    fn pass_hard<const ASKED: bool>(
        &self,
        engine: &Engine,
        workers: &[Arc<dyn Worker>],
        live: &Live<'_>,
        facts: &RequestFacts<'_>,
        cx: &Constraints<'_>,
        buffers: &mut Buffers,
    ) -> Decision {
        let (rows, pool_facts, scratch) = match cx.places {
            Some(places) if !engine.reads_for(facts.model, facts.phase).1 => {
                buffers.write_held(self, workers, live, places)
            }
            _ => buffers.write_whole(self, workers, live),
        };
        let mut refreshed_hard = HardExclusions::default();
        let refreshed_cx;
        let cx = if cx.has_hard_exclusions() {
            let need_turn_key = engine
                .hard_retry_needs_for(facts.model, facts.phase, || *facts, |req| req.held_tokens)
                .turn_key;
            match self.enrich_hard(cx, need_turn_key, &mut refreshed_hard) {
                Some(next) => {
                    refreshed_cx = next;
                    &refreshed_cx
                }
                None => cx,
            }
        } else {
            cx
        };
        self.pass::<ASKED, true>(engine, facts, &pool_facts, rows, cx, scratch)
    }

    #[inline(always)]
    fn pass<const ASKED: bool, const HARD: bool>(
        &self,
        engine: &Engine,
        facts: &RequestFacts<'_>,
        pool_facts: &PoolFacts<'_>,
        rows: &mut [Candidate],
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        // The word is read only where the pass kept every row; held to places, it keeps them all
        // only where the places are the whole list, every row written then.
        if engine.turns_a_set() {
            self.say_whole(rows, scratch);
        }
        if !cx.stalled.is_empty() {
            return self.pass_vetoed::<ASKED, HARD>(engine, facts, pool_facts, rows, cx, scratch);
        }
        if ASKED {
            engine.decide_by_request(facts, pool_facts, rows, cx, scratch)
        } else if HARD {
            engine.decide_hard(facts, pool_facts, rows, cx, scratch)
        } else {
            engine.decide(facts, pool_facts, rows, cx, scratch)
        }
    }

    #[cold]
    #[inline(never)]
    fn pass_vetoed<const ASKED: bool, const HARD: bool>(
        &self,
        engine: &Engine,
        facts: &RequestFacts<'_>,
        pool_facts: &PoolFacts<'_>,
        rows: &mut [Candidate],
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        let mut written_hard;
        let mut next = vetoes::written(engine, facts.model, facts.phase, rows, cx);
        if next.stalled.is_empty() && cx.has_hard_exclusions() {
            written_hard = HardExclusions::default();
            next.hard_excluded =
                vetoes::preserve_hard(engine, facts, self.fixed(), cx, &mut written_hard);
        }
        if ASKED {
            engine.decide_by_request(facts, pool_facts, rows, &next, scratch)
        } else if HARD || next.has_hard_exclusions() {
            engine.decide_hard(facts, pool_facts, rows, &next, scratch)
        } else {
            engine.decide(facts, pool_facts, rows, &next, scratch)
        }
    }

    fn rests(&self, cx: &Constraints<'_>) -> bool {
        !cx.is_restricted()
            && cx.excluded.is_empty()
            && cx.stalled.is_empty()
            && !self.has_ranks()
            && self.stands()
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn turns_a_retry(&self, engine: &Engine, cx: &Constraints<'_>) -> bool {
        engine.every_retry_turns() && (engine.asks_a_retry(self.len()) || self.rests(cx))
    }

    #[cold]
    #[inline(never)]
    fn retried(
        &self,
        engine: &Engine,
        live: &Live<'_>,
        facts: &RequestFacts<'_>,
        unsaid: &PoolFacts<'_>,
        cx: &Constraints<'_>,
    ) -> ControlFlow<Decision, Option<Drawn>> {
        let asked = engine.asks_a_retry(self.len());
        let fixed = || live.can_rest(|| self.rests(cx));
        let rested = !asked && engine.every_retry_turns() && fixed();
        if !asked && !rested {
            return ControlFlow::Continue(None);
        }
        match engine.drawn_retried(facts, unsaid, self.len()) {
            RetryDraw::Turns(drawn) => {
                if rested || fixed() {
                    let turned =
                        engine.decide_turned(drawn, facts, unsaid, &self.fixed, live.unread);
                    if let Some(decision) = turned {
                        return ControlFlow::Break(decision);
                    }
                }
                ControlFlow::Continue(
                    (cx.has_hard_exclusions() && asked && engine.draws_size(drawn, self.len()))
                        .then_some(drawn),
                )
            }
            RetryDraw::Draws(drawn) => ControlFlow::Continue(drawn.filter(|_| asked)),
        }
    }
}

/// Sets `facts.now_micros`; a target names its worker by its place in `workers` and by id
/// ([`PoolRecords::ids`]). Records and scratch are thread-local.
pub fn decide(
    engine: &Engine,
    pool: &PoolRecords,
    workers: &[Arc<dyn Worker>],
    live: &Live<'_>,
    facts: &mut RequestFacts<'_>,
    cx: &Constraints<'_>,
) -> Decision {
    decide_as::<false, false, false>(engine, pool, workers, live, facts, cx)
}

pub(crate) fn decide_or_again(
    engine: &Engine,
    pool: &PoolRecords,
    workers: &[Arc<dyn Worker>],
    live: &Live<'_>,
    facts: &mut RequestFacts<'_>,
    cx: &Constraints<'_>,
) -> Decision {
    debug_assert!(
        facts.named.is_some_and(|named| named.says_cap()),
        "a naming that says nothing of its cap is asked the plain decision"
    );
    // The ask behind an answer takes the draw up only where the thread's buffers were lent to
    // nobody since: a decision made on them between the two asks wrote the rows.
    if facts.named.is_some_and(|named| named.asked_again()) {
        keep_left();
    }
    decide_as::<false, false, true>(engine, pool, workers, live, facts, cx)
}

pub(crate) fn decide_retried(
    engine: &Engine,
    pool: &PoolRecords,
    workers: &[Arc<dyn Worker>],
    live: &Live<'_>,
    facts: &mut RequestFacts<'_>,
    cx: &Constraints<'_>,
) -> Decision {
    debug_assert!(
        !facts.tried.is_empty(),
        "a retry that comes here names a worker it tried"
    );
    decide_as::<false, true, false>(engine, pool, workers, live, facts, cx)
}

/// A canary's decision is answered up to four targets, so [`Live::first_alone`] is taken back where
/// the canary takes the request.
pub(crate) fn decide_by_request(
    engine: &Engine,
    pool: &PoolRecords,
    workers: &[Arc<dyn Worker>],
    live: &Live<'_>,
    facts: &mut RequestFacts<'_>,
    cx: &Constraints<'_>,
) -> Decision {
    decide_as::<true, false, false>(engine, pool, workers, live, facts, cx)
}

#[inline(always)]
fn decide_as<const ASKED: bool, const RETRY: bool, const AGAIN: bool>(
    engine: &Engine,
    pool: &PoolRecords,
    workers: &[Arc<dyn Worker>],
    live: &Live<'_>,
    facts: &mut RequestFacts<'_>,
    cx: &Constraints<'_>,
) -> Decision {
    live.date(facts);
    let facts = &*facts;
    // The closure takes its captures by value; a borrow of `cx` would be the address of this body's
    // own copy of it, one more write a decision.
    let decide = move |buffers: &mut Buffers| {
        let (rows, scratch) = buffers.ready::<true>(live);
        let mut enriched_hard = HardExclusions::default();
        let enriched_cx;
        let cx = if cx.has_hard_exclusions() {
            let need_turn_key = engine
                .hard_retry_needs_for(facts.model, facts.phase, || *facts, |req| req.held_tokens)
                .turn_key;
            match pool.enrich_hard(cx, need_turn_key, &mut enriched_hard) {
                Some(next) => {
                    enriched_cx = next;
                    &enriched_cx
                }
                None => cx,
            }
        } else {
            cx
        };
        let unsaid = pool.facts(live, false);
        // Under the draw floor, a draw is asked only where no filter refuses a row (else its pick
        // may differ from the pass's), of no session key and no list with ranks.
        let drawn = if RETRY {
            match pool.retried(engine, live, facts, &unsaid, cx) {
                ControlFlow::Break(decision) => return decision,
                ControlFlow::Continue(drawn) => drawn,
            }
        } else if engine.asks_standing(pool.len())
            && !(facts.tried.is_empty()
                && facts.session_key.is_none()
                && live.can_rest(|| pool.rests(cx)))
        {
            None
        } else if ASKED {
            engine.drawn_by_request(facts, &unsaid, pool.len())
        } else if AGAIN {
            engine.drawn_or_again(facts, &unsaid, pool.len())
        } else {
            engine.drawn_for(facts, &unsaid, pool.len())
        };
        if AGAIN
            && !(cx.places.is_none() && drawn.is_some_and(|drawn| !drawn.claims()))
            && facts.named.is_some_and(|named| named.asks_again())
        {
            scratch.forget_draw();
            return Decision::again();
        }
        if let Some(drawn) = drawn {
            if !drawn.claims() {
                // Hard exclusions draw in O(1) over both whole pools and `cx.places` subsets.
                if cx.places.is_none()
                    || (cx.has_hard_exclusions()
                        && engine.can_draw_hard_places(drawn, pool.len(), cx))
                {
                    return pool.draw::<AGAIN>(
                        engine, drawn, workers, live, facts, &unsaid, cx, rows, scratch,
                    );
                }
                if engine.folds(drawn) {
                    return pool.held::<ASKED>(engine, workers, live, facts, cx, buffers);
                }
            } else if cx.has_hard_exclusions() {
                if cx.places.is_none() || engine.can_draw_hard_places(drawn, pool.len(), cx) {
                    match pool.claim_hard::<AGAIN>(
                        engine, drawn, workers, live, facts, &unsaid, cx, rows, scratch,
                    ) {
                        HardClaimOutcome::Decided(decision) => return decision,
                        HardClaimOutcome::ReuseRows { reported } => {
                            let pool_facts = PoolFacts { reported, ..unsaid };
                            return pool.pass::<ASKED, true>(
                                engine,
                                facts,
                                &pool_facts,
                                &mut rows[..pool.len()],
                                cx,
                                scratch,
                            );
                        }
                        HardClaimOutcome::ScanPool => {}
                    }
                }
            } else if !cx.is_restricted() {
                if let Some(decision) = pool.claim(
                    engine, drawn, workers, live, facts, &unsaid, cx, rows, scratch,
                ) {
                    return decision;
                }
            }
        }
        if cx.has_hard_exclusions() {
            return pool.pass_hard::<ASKED>(engine, workers, live, facts, cx, buffers);
        }
        let (rows, pool_facts, scratch) = buffers.write_whole(pool, workers, live);
        pool.pass::<ASKED, false>(engine, facts, &pool_facts, rows, cx, scratch)
    };
    with_buffers(decide)
}

pub(crate) fn decide_by_canary(
    engine: &Engine,
    pool: &PoolRecords,
    workers: &[Arc<dyn Worker>],
    live: &Live<'_>,
    facts: &mut RequestFacts<'_>,
    cx: &Constraints<'_>,
) -> Decision {
    live.date(facts);
    if cx.stalled.is_empty() {
        by_canary_as::<false>(engine, pool, workers, live, facts, cx)
    } else {
        by_canary_under_a_veto(engine, pool, workers, live, facts, cx)
    }
}

#[cold]
#[inline(never)]
fn by_canary_under_a_veto(
    engine: &Engine,
    pool: &PoolRecords,
    workers: &[Arc<dyn Worker>],
    live: &Live<'_>,
    facts: &RequestFacts<'_>,
    cx: &Constraints<'_>,
) -> Decision {
    by_canary_as::<true>(engine, pool, workers, live, facts, cx)
}

#[inline(always)]
fn by_canary_as<const VETOED: bool>(
    engine: &Engine,
    pool: &PoolRecords,
    workers: &[Arc<dyn Worker>],
    live: &Live<'_>,
    facts: &RequestFacts<'_>,
    cx: &Constraints<'_>,
) -> Decision {
    with_buffers(move |buffers: &mut Buffers| {
        let (rows, scratch) = buffers.ready::<false>(live);
        if (!VETOED || cx.has_hard_exclusions()) && pool.len() >= DRAW_FROM {
            let mut enriched_hard = HardExclusions::default();
            let enriched_cx;
            let cx = if cx.has_hard_exclusions() {
                let need_turn_key = engine
                    .hard_retry_needs_for(
                        facts.model,
                        facts.phase,
                        || *facts,
                        |req| req.held_tokens,
                    )
                    .turn_key;
                match pool.enrich_hard(cx, need_turn_key, &mut enriched_hard) {
                    Some(next) => {
                        enriched_cx = next;
                        &enriched_cx
                    }
                    None => cx,
                }
            } else {
                cx
            };
            let unsaid = pool.facts(live, false);
            if let Some((drawn, unnamed)) =
                engine.drawn_for_canary_with(facts, &unsaid, pool.len(), cx.has_hard_exclusions())
            {
                let stripped;
                let facts = if unnamed {
                    stripped = RequestFacts {
                        named: None,
                        ..*facts
                    };
                    &stripped
                } else {
                    facts
                };
                if !drawn.claims() {
                    if cx.places.is_none()
                        || (cx.has_hard_exclusions()
                            && engine.can_draw_hard_places(drawn, pool.len(), cx))
                    {
                        let (rows, written, mark, scratch) = buffers.stamped(pool.len());
                        let singly = Singly::new(pool, workers, live);
                        let singly_ref = &singly;
                        let mut widen = move || {
                            if !singly_ref.has_reported.get() {
                                singly_ref.convert_whole();
                            }
                        };
                        let mut write_fast;
                        let mut write_slow;
                        let write: &mut dyn FnMut(&Candidate, &mut Candidate) = match singly
                            .fast_regular_parts()
                            .filter(|_| !live.stamps() && singly.simple)
                        {
                            Some((table, origin)) => {
                                write_fast = move |fixed: &Candidate, row: &mut Candidate| {
                                    singly_ref.write_fast_regular_once::<false>(
                                        table, origin, fixed, row, written, mark,
                                    );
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
                        return engine.decide_drawn_with::<false>(
                            drawn,
                            facts,
                            &unsaid,
                            &pool.fixed,
                            rows,
                            write,
                            &mut widen,
                            cx,
                            scratch,
                        );
                    }
                } else if cx.has_hard_exclusions() {
                    if cx.places.is_none() || engine.can_draw_hard_places(drawn, pool.len(), cx) {
                        match pool.claim_hard::<false>(
                            engine, drawn, workers, live, facts, &unsaid, cx, rows, scratch,
                        ) {
                            HardClaimOutcome::Decided(decision) => return decision,
                            HardClaimOutcome::ReuseRows { reported } => {
                                let pool_facts = PoolFacts { reported, ..unsaid };
                                return by_canary_hard_rows::<VETOED>(
                                    engine,
                                    pool,
                                    facts,
                                    &pool_facts,
                                    &mut rows[..pool.len()],
                                    cx,
                                    scratch,
                                );
                            }
                            HardClaimOutcome::ScanPool => {}
                        }
                    }
                } else if !cx.is_restricted() {
                    if let Some(decision) = pool.claim(
                        engine, drawn, workers, live, facts, &unsaid, cx, rows, scratch,
                    ) {
                        return decision;
                    }
                }
            }
        }
        if cx.has_hard_exclusions() {
            return by_canary_hard::<VETOED>(engine, pool, workers, live, facts, cx, buffers);
        }
        let (rows, pool_facts, scratch) = buffers.write_whole(pool, workers, live);
        if engine.turns_a_set() {
            pool.say_whole(rows, scratch);
        }
        let written;
        let cx = if VETOED {
            written = vetoes::written(engine, facts.model, facts.phase, rows, cx);
            &written
        } else {
            cx
        };
        engine.decide_by_canary(facts, &pool_facts, rows, cx, scratch)
    })
}

#[cold]
#[inline(never)]
fn by_canary_hard<const VETOED: bool>(
    engine: &Engine,
    pool: &PoolRecords,
    workers: &[Arc<dyn Worker>],
    live: &Live<'_>,
    facts: &RequestFacts<'_>,
    cx: &Constraints<'_>,
    buffers: &mut Buffers,
) -> Decision {
    let (rows, pool_facts, scratch) = match cx.places {
        Some(places) if !engine.reads_for(facts.model, facts.phase).1 => {
            buffers.write_held(pool, workers, live, places)
        }
        _ => buffers.write_whole(pool, workers, live),
    };
    by_canary_hard_rows::<VETOED>(engine, pool, facts, &pool_facts, rows, cx, scratch)
}

#[cold]
#[inline(never)]
fn by_canary_hard_rows<const VETOED: bool>(
    engine: &Engine,
    pool: &PoolRecords,
    facts: &RequestFacts<'_>,
    pool_facts: &PoolFacts<'_>,
    rows: &mut [Candidate],
    cx: &Constraints<'_>,
    scratch: &mut Scratch,
) -> Decision {
    let mut refreshed_hard = HardExclusions::default();
    let refreshed_cx;
    let cx = if cx.has_hard_exclusions() {
        let need_turn_key = engine
            .hard_retry_needs_for(facts.model, facts.phase, || *facts, |req| req.held_tokens)
            .turn_key;
        match pool.enrich_hard(cx, need_turn_key, &mut refreshed_hard) {
            Some(next) => {
                refreshed_cx = next;
                &refreshed_cx
            }
            None => cx,
        }
    } else {
        cx
    };
    if engine.turns_a_set() {
        pool.say_whole(rows, scratch);
    }
    let mut written_hard;
    let written;
    let cx = if VETOED {
        let mut next = vetoes::written(engine, facts.model, facts.phase, rows, cx);
        if next.stalled.is_empty() && cx.has_hard_exclusions() {
            written_hard = HardExclusions::default();
            next.hard_excluded =
                vetoes::preserve_hard(engine, facts, pool.fixed(), cx, &mut written_hard);
        }
        written = next;
        &written
    } else {
        cx
    };
    engine.decide_by_canary(facts, pool_facts, rows, cx, scratch)
}
