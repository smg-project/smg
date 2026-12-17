//! One decision of a single request over a list's records ([`decide`]), and
//! its two draws, methods of the records ([`PoolRecords::draw`],
//! [`PoolRecords::claim`]). A retry's decision stands beside it
//! ([`decide_retried`]), with the one question that finds its draw or
//! answers it by its set's turn over a list at rest
//! ([`PoolRecords::retried`]).
//!
//! The decision takes its buffers by the parent's borrow ([`with_buffers`])
//! and each draw writes its rows as a read of one worker does ([`Singly`]),
//! over the list's fixed rows: private items of the parent module, which
//! this child reads as they are. Nothing of the parent is widened for it.

use std::{ops::ControlFlow, sync::Arc};

use smg_worker::{identity::basic::Worker, runtime::published_word};

use super::{keep_left, vetoes, with_buffers, Buffers, Live, PoolRecords, SessionHitGuard, Singly};
use crate::engine::{
    decision::{Decision, Target},
    framework::{AloneProfile, Drawn, Engine, RetryDraw, Scratch, SessionHitCanary},
    view::{Candidate, Constraints, PoolFacts, RequestFacts},
};

/// The first target of [`decide`]'s plain draw under `profile`, for a plain
/// request that states no constraint ([`Engine::pick_drawn`]): the rows the
/// draw asks about are written as [`PoolRecords::draw`] writes them, and no
/// decision is made. `None` where the draw names no pick: [`decide`]
/// answers then, by the same facts. Its caller asks it of a list of two
/// rows or more, every worker of which stands, that holds no engine's
/// ranks: there no row is refused, and the draw's pick is [`decide`]'s.
pub(crate) fn pick_drawn(
    engine: &Engine,
    pool: &PoolRecords,
    profile: AloneProfile,
    workers: &[Arc<dyn Worker>],
    live: &Live<'_>,
    facts: &RequestFacts<'_>,
) -> Option<Target> {
    with_buffers(move |buffers: &mut Buffers| {
        let Buffers { rows, scratch, .. } = buffers;
        let unsaid = pool.facts(live, false);
        if rows.len() < pool.len() {
            rows.resize(pool.len(), Candidate::default());
        }
        let rows = &mut rows[..pool.len()];
        let singly = Singly::new(pool, workers, live);
        let mut write = |fixed: &Candidate, row: &mut Candidate| singly.write(fixed, row);
        let target = engine.pick_drawn(
            profile,
            facts,
            &unsaid,
            &pool.fixed,
            rows,
            &mut write,
            scratch,
        );
        pool.paid(&singly);
        target
    })
}

/// [`pick_drawn`] for a plain request that states a rule of its route
/// (`takes`): the first target of the profile's draw of two, made among
/// the workers the rule takes ([`Engine::pick_drawn_admitted`]). The rule
/// is asked of a worker where a draw lands on its row, ahead of the
/// record's write: of the rows drawn and of no other, and a worker it
/// refuses is written no record. `None` where the draws hold no two rows
/// before their bound of refused rows: the caller asks the rule of the
/// list, and decides among the workers it takes. Its caller asks it of a
/// list of sixteen rows or more that holds no engine's ranks, under a
/// picker that draws two rows: there a draw is made again behind a
/// refused row, by a test as by the rule, so no worker of the list need
/// stand.
pub(crate) fn pick_drawn_ruled(
    engine: &Engine,
    pool: &PoolRecords,
    profile: AloneProfile,
    workers: &[Arc<dyn Worker>],
    live: &Live<'_>,
    facts: &RequestFacts<'_>,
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
        let mut write = |fixed: &Candidate, row: &mut Candidate| {
            let worker = workers.get(fixed.position as usize);
            let taken = worker.is_some_and(|worker| takes(worker.as_ref()));
            if taken {
                singly.write(fixed, row);
            }
            taken
        };
        let target = engine.pick_drawn_admitted(
            profile,
            facts,
            &unsaid,
            &pool.fixed,
            rows,
            &mut write,
            scratch,
        );
        pool.paid(&singly);
        target
    })
}

impl PoolRecords {
    /// [`decide`]'s plain draw over the list's fixed rows ([`Engine::decide_drawn`]): a worker's
    /// record is written when the draw asks about the worker, and the draw's look-ups are paid
    /// toward converting the list's reports ([`super::LookUps`]). [`decide`] asks it of no request
    /// held to places. `rows` grows to the list's length where it is shorter. `AGAIN` is
    /// [`decide_or_again`]'s flag, handed on to the engine.
    // In line at its one caller: a plain draw's decision pays no call for
    // it.
    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "one decision's inputs and the calling thread's two buffers"
    )]
    fn draw<const AGAIN: bool, const HIT: bool>(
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
        let decision = if HIT {
            self.draw_with_session_hit::<AGAIN>(
                engine, drawn, facts, unsaid, rows, &singly, cx, scratch,
            )
        } else {
            let mut write = |fixed: &Candidate, row: &mut Candidate| singly.write(fixed, row);
            engine.decide_drawn::<AGAIN>(
                drawn,
                facts,
                unsaid,
                &self.fixed,
                rows,
                &mut write,
                cx,
                scratch,
            )
        };
        self.paid(&singly);
        decision
    }

    #[cold]
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "one drawn decision's inputs with session hit stamping"
    )]
    fn draw_with_session_hit<const AGAIN: bool>(
        &self,
        engine: &Engine,
        drawn: Drawn,
        facts: &RequestFacts<'_>,
        unsaid: &PoolFacts<'_>,
        rows: &mut [Candidate],
        singly: &Singly<'_>,
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        let hit = self.drawn_session_hit(engine, drawn, facts, singly, cx);
        let mut write = |fixed: &Candidate, row: &mut Candidate| {
            if let Some(cached) = hit.find(fixed.position) {
                *row = *cached;
            } else {
                singly.write(fixed, row);
            }
        };
        engine.decide_drawn::<AGAIN>(
            drawn,
            facts,
            unsaid,
            &self.fixed,
            rows,
            &mut write,
            cx,
            scratch,
        )
    }

    /// [`decide`]'s draw for a key with no pin under a sessions rule ([`Engine::decide_claimed`]),
    /// writing records and paying look-ups as [`Self::draw`] does. `None` where the whole
    /// decision answers, as it does over a list where two rows carry one id ([`Self::place_of`]):
    /// the rule's cap is asked of every row of an id, and a draw keeps a few rows.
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
        if self.places.is_empty() {
            return None;
        }
        if rows.len() < self.len() {
            rows.resize(self.len(), Candidate::default());
        }
        let rows = &mut rows[..self.len()];
        let singly = Singly::new(self, workers, live);
        let mut write = |fixed: &Candidate, row: &mut Candidate| singly.write(fixed, row);
        let claimed = engine.decide_claimed(
            drawn,
            facts,
            unsaid,
            &self.fixed,
            rows,
            &mut write,
            cx,
            scratch,
        );
        self.paid(&singly);
        claimed
    }

    /// [`decide`]'s whole pass for a request held to places, under a profile that draws and whose
    /// filters the engine folds into one test of a row ([`Engine::folds`]): the records at the
    /// places alone are written ([`Self::write_held`]), as under such a profile the pass reads no
    /// row at no place, and [`Self::pass`] decides. It reads the places itself: held to none, the
    /// request is written whole.
    #[inline(never)]
    fn held<const ASKED: bool, const HIT: bool>(
        &self,
        engine: &Engine,
        workers: &[Arc<dyn Worker>],
        live: &Live<'_>,
        facts: &RequestFacts<'_>,
        cx: &Constraints<'_>,
        buffers: &mut Buffers,
    ) -> Decision {
        let Buffers {
            whole,
            stands,
            scratch,
            ..
        } = buffers;
        let (rows, pool_facts) = match cx.places {
            Some(places) => self.write_held(workers, live, whole, stands, places),
            None => self.write_over::<true, false>(workers, live, whole, stands),
        };
        if HIT {
            let canary = if ASKED {
                SessionHitCanary::Asked
            } else {
                SessionHitCanary::Own
            };
            let mut stamped =
                SessionHitGuard::stamp(self, engine, facts, facts.phase, canary, cx, rows);
            return self.pass::<ASKED>(engine, facts, &pool_facts, stamped.rows_mut(), cx, scratch);
        }
        self.pass::<ASKED>(engine, facts, &pool_facts, rows, cx, scratch)
    }

    /// The engine's whole decision over `rows`: [`Engine::decide`], or under `ASKED`
    /// [`Engine::decide_by_request`]. The word of the rows written whole ([`Self::say_whole`]) is
    /// read where a pass kept every row; a request held to places keeps them all only where its
    /// places are the whole list, and every row was written then. A standing veto stated beside
    /// the records is written into them first ([`vetoes::written`]).
    // In line at both callers: a decision written whole pays no call for
    // it.
    #[inline(always)]
    fn pass<const ASKED: bool>(
        &self,
        engine: &Engine,
        facts: &RequestFacts<'_>,
        pool_facts: &PoolFacts<'_>,
        rows: &mut [Candidate],
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        if engine.turns_a_set() {
            self.say_whole(rows, scratch);
        }
        let written;
        let cx = if cx.stalled.is_empty() {
            cx
        } else {
            written = vetoes::written(engine, facts.model, facts.phase, rows, cx);
            &written
        };
        if ASKED {
            engine.decide_by_request(facts, pool_facts, rows, cx, scratch)
        } else {
            engine.decide(facts, pool_facts, rows, cx, scratch)
        }
    }

    /// Whether the list rests for a request under `cx`: every worker of it publishes its routing
    /// state available ([`Self::stands`]), the request is held to no places and its host states
    /// no exclusion and no veto beside the records, so every filter of a row's health keeps every
    /// row. A list that holds an engine's ranks does not rest: the whole pass reads them.
    fn rests(&self, workers: &[Arc<dyn Worker>], cx: &Constraints<'_>) -> bool {
        // The word is read ahead of the question the list asks its workers
        // under it ([`Self::stands`]).
        cx.places.is_none()
            && cx.excluded.is_empty()
            && cx.stalled.is_empty()
            && !self.has_ranks()
            && self.stands(workers, published_word())
    }

    /// Whether a retry over this list under `cx` is decided by the form
    /// for one ([`decide_retried`]), for the engine's decision of a single
    /// request in its host's process: under a document whose every profile
    /// answers a retry at rest by its set's turn
    /// ([`Engine::every_retry_turns`]), from the size a retry is asked a
    /// draw ([`Engine::asks_a_retry`]) and under it over a list that rests.
    /// Every other retry is [`decide`]'s, and runs the code it ran. Asked
    /// of a retry alone, and by a call under such a document alone: its
    /// caller reads the document's word in line first, so a retry under
    /// any other document reaches a first attempt's code behind no call.
    /// Cold and out of line: where a retry this says no to goes on into a
    /// first attempt's code, that code keeps its registers.
    #[cold]
    #[inline(never)]
    pub(crate) fn turns_a_retry(
        &self,
        engine: &Engine,
        workers: &[Arc<dyn Worker>],
        cx: &Constraints<'_>,
    ) -> bool {
        engine.every_retry_turns() && (engine.asks_a_retry(self.len()) || self.rests(workers, cx))
    }

    /// What [`decide_retried`] asks of a retry ahead of its records ([`Engine::drawn_retried`]).
    /// A [`RetryDraw::Turns`] retry is asked no draw: over a list that rests ([`Self::rests`])
    /// its set takes its turn with no record written where [`Engine::decide_turned`] answers;
    /// under the floor of [`Engine::asks_a_retry`] only if [`Engine::every_retry_turns`]. Any
    /// other retry continues with the draw [`decide`] would ask of it, none under that floor.
    #[cold]
    #[inline(never)]
    fn retried(
        &self,
        engine: &Engine,
        workers: &[Arc<dyn Worker>],
        live: &Live<'_>,
        facts: &RequestFacts<'_>,
        unsaid: &PoolFacts<'_>,
        cx: &Constraints<'_>,
    ) -> ControlFlow<Decision, Option<Drawn>> {
        let asked = engine.asks_a_retry(self.len());
        let fixed = || live.can_rest(|| self.rests(workers, cx));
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
                ControlFlow::Continue(None)
            }
            RetryDraw::Draws(drawn) => ControlFlow::Continue(drawn.filter(|_| asked)),
        }
    }
}

/// One decision of a single request: the records of `workers` (the list `pool` was made from), read
/// as `live` says, put to the engine's whole decision ([`Engine::decide`]). The records written are
/// the ones the decision reads. Where the profile draws first with one of the crate's own pickers,
/// a worker's record is written when the draw asks about it, and the rows the request names join
/// them. Every other decision, and a draw that kept no worker, is handed every record
/// ([`PoolRecords::write`]); both give the whole write's pick. No draw answers a request held to
/// places ([`Constraints::places`]): where its profile's draw would answer it but for the places,
/// the engine folds the profile's filters into one test of a row and the places are a third of the
/// list or fewer, only their records are written (other rows keep the thread's last whole write). A
/// standing veto ([`Constraints::stalled`]) is written into the records where the profile shows its
/// rows to a plugin. Sets `facts.now_micros`. A target names its worker by its place in `workers`
/// and by id ([`PoolRecords::ids`]). Records and scratch are thread-local.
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

/// [`decide`] for a host that may ask to be asked again ([`AffinityRows::asks_again`]), asked
/// only of a naming that says its cap. The decision is [`decide`]'s, target for target and in
/// its trace, but for a naming that fills its cap. The draw holds the holders named to its
/// filters where they join it, and makes no decision where it keeps none
/// ([`Engine::decide_drawn`]). Every other road would decide by that naming as it stands, so a
/// full naming is answered ahead of each, before a record is written ([`Decision::again`]).
/// The host's next ask ([`AffinityRows::asked_again`]) takes up the draw the answer left, so no
/// seed value is drawn twice; where a decision was made on the thread's buffers between the
/// two asks, the draw is dropped ([`keep_left`]) and that ask draws anew by the same seed.
///
/// [`AffinityRows::asks_again`]: crate::engine::AffinityRows::asks_again
/// [`AffinityRows::asked_again`]: crate::engine::AffinityRows::asked_again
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
    // The ask behind an answer takes the draw up only where the thread's
    // buffers were lent to nobody since: a decision made on them between
    // the two asks wrote the rows and the records the draw left.
    if facts.named.is_some_and(|named| named.asked_again()) {
        keep_left();
    }
    decide_as::<false, false, true>(engine, pool, workers, live, facts, cx)
}

/// [`decide`] for a retry that names a worker it tried. The decision is [`decide`]'s, target for
/// target and in its trace. What differs is a retry the crate's own rotation's draw leaves
/// ([`RetryDraw::Turns`]): that draw keeps nobody for a retry, and [`decide`] writes every
/// record one by one on its way to the whole pass. Here no draw is asked of it. Over a list at
/// rest the set of the workers it is left takes its turn with no record written
/// ([`PoolRecords::retried`]); over any other list every record is written at once and the
/// whole pass decides. Every other retry is handed the draw [`decide`] asks of it.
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

/// [`decide`] for a request whose binding's canary is asked where the
/// decision finds the binding: under a document that matches by a fact of
/// the request, several bindings take a model's requests, and one of them
/// names a canary. The records are written as [`decide`] writes them. A
/// draw is asked of a request the canary of its binding leaves
/// ([`Engine::drawn_by_request`]): that draw is the binding's own
/// profile's. Every other request is written whole and put to the engine's
/// whole decision, which asks the canary of the binding it finds
/// ([`Engine::decide_by_request`]). The word of a caller that reads the
/// decision's first target alone ([`Live::first_alone`]) is stated for the
/// binding's own profile, and that decision takes it back where the canary
/// takes the request: a canary's decision is answered up to four targets.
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

/// The body of [`decide`], of [`decide_by_request`] under `ASKED`, of
/// [`decide_retried`] under `RETRY` and of [`decide_or_again`] under
/// `AGAIN`. Each form is a parameter of the type, so [`decide`] holds no
/// test of any.
#[inline(always)]
fn decide_as<const ASKED: bool, const RETRY: bool, const AGAIN: bool>(
    engine: &Engine,
    pool: &PoolRecords,
    workers: &[Arc<dyn Worker>],
    live: &Live<'_>,
    facts: &mut RequestFacts<'_>,
    cx: &Constraints<'_>,
) -> Decision {
    facts.now_micros = live.now_micros;
    let facts = &*facts;
    if engine.reads_session_hit() && !facts.session_key.is_none() {
        return decide_hit::<ASKED, RETRY, AGAIN>(engine, pool, workers, live, facts, cx);
    }
    decide_body::<ASKED, RETRY, AGAIN, false>(engine, pool, workers, live, facts, cx)
}

#[cold]
#[inline(never)]
fn decide_hit<const ASKED: bool, const RETRY: bool, const AGAIN: bool>(
    engine: &Engine,
    pool: &PoolRecords,
    workers: &[Arc<dyn Worker>],
    live: &Live<'_>,
    facts: &RequestFacts<'_>,
    cx: &Constraints<'_>,
) -> Decision {
    decide_body::<ASKED, RETRY, AGAIN, true>(engine, pool, workers, live, facts, cx)
}

#[inline(always)]
fn decide_body<const ASKED: bool, const RETRY: bool, const AGAIN: bool, const HIT: bool>(
    engine: &Engine,
    pool: &PoolRecords,
    workers: &[Arc<dyn Worker>],
    live: &Live<'_>,
    facts: &RequestFacts<'_>,
    cx: &Constraints<'_>,
) -> Decision {
    // The closure takes its captures by value, and each is a reference. A
    // borrow of `cx` would be the address of this body's own copy of it:
    // one more write a decision in each entry.
    let decide = move |buffers: &mut Buffers| {
        if live.unread {
            buffers.scratch.unread(true);
            // A caller that reads the first target alone reads no best row
            // of the trace either: the word is asked under that one.
            if live.first_alone {
                buffers.scratch.first_alone(true);
            }
        }
        let Buffers {
            rows,
            whole,
            stands,
            scratch,
        } = buffers;
        // No record says yet whether it carries a report: a draw reads that
        // fact of no pool.
        let unsaid = pool.facts(live, false);
        // A retry's draw is `PoolRecords::retried`'s. Under every profile's draw floor a draw is
        // asked only where no filter refuses a row (else its pick may differ from the pass's), of
        // no session key and no list with ranks; tested first, the binding is resolved once.
        let drawn = if RETRY {
            match pool.retried(engine, workers, live, facts, &unsaid, cx) {
                ControlFlow::Break(decision) => return decision,
                ControlFlow::Continue(drawn) => drawn,
            }
        } else if engine.asks_standing(pool.len())
            && !(facts.tried.is_empty()
                && facts.session_key.is_none()
                && live.can_rest(|| pool.rests(workers, cx)))
        {
            None
        } else if ASKED {
            engine.drawn_by_request(facts, &unsaid, pool.len())
        } else if AGAIN || HIT {
            // Keep `drawn_for` at its single caller so it stays inlined on the plain road.
            engine.drawn_or_again(facts, &unsaid, pool.len())
        } else {
            engine.drawn_for(facts, &unsaid, pool.len())
        };
        // A host that asks to be asked again is answered here on every road but a draw that claims
        // nothing over a request held to no places, which answers for itself. No draw stands
        // behind this answer, and the scratch is told so: the ask that follows takes up none.
        if AGAIN
            && !(cx.places.is_none() && drawn.is_some_and(|drawn| !drawn.claims()))
            && facts.named.is_some_and(|named| named.asks_again())
        {
            scratch.forget_draw();
            return Decision::again();
        }
        if let Some(drawn) = drawn.filter(|drawn| !drawn.claims()) {
            // A request held to places is asked no draw: the whole pass opens its set with the
            // places, so no draw answers it, and the draw would write every record one by one on
            // its way there. `Engine::decide_drawn` asks no such test of its own.
            if cx.places.is_none() {
                return pool.draw::<AGAIN, HIT>(
                    engine, drawn, workers, live, facts, &unsaid, cx, rows, scratch,
                );
            }
            // Every stage of a profile that draws reads a row alone, and the pass reads only the
            // rows at the places, so where the engine folds the profile's filters their records
            // alone are written (`PoolRecords::held`). Else the request is written whole below.
            if engine.folds(drawn) {
                return pool.held::<ASKED, HIT>(engine, workers, live, facts, cx, buffers);
            }
        } else if let Some(decision) = drawn.and_then(|drawn| {
            // A key with no pin takes the list's turn, and the turn's
            // worker is claimed for it. Where the whole decision answers
            // by another way it is asked below, over every record.
            pool.claim(
                engine, drawn, workers, live, facts, &unsaid, cx, rows, scratch,
            )
        }) {
            return decision;
        }
        let (rows, pool_facts) = pool.write_over::<true, false>(workers, live, whole, stands);
        if HIT {
            let canary = if ASKED {
                SessionHitCanary::Asked
            } else {
                SessionHitCanary::Own
            };
            let mut stamped =
                SessionHitGuard::stamp(pool, engine, facts, facts.phase, canary, cx, rows);
            return pool.pass::<ASKED>(engine, facts, &pool_facts, stamped.rows_mut(), cx, scratch);
        }
        pool.pass::<ASKED>(engine, facts, &pool_facts, rows, cx, scratch)
    };
    with_buffers(decide)
}

/// [`decide`] for a request its binding's canary decides
/// ([`Canary::takes`](crate::engine::framework::Canary::takes)): every worker's record is
/// written as [`decide`] writes it for its whole pass, over the rows of the thread that stand,
/// and put to the engine's whole decision under the canary's profile
/// ([`Engine::decide_by_canary`]). No draw is asked: the draws [`decide`] asks are the binding's
/// own profile's. The decision's instant is written into `facts`, as [`decide`] writes it. The
/// word of a caller that reads the first target alone ([`Live::first_alone`]) is not carried to
/// the scratch: a canary's decision is answered up to four targets. A standing veto beside the
/// records is written into them where a profile of the binding, the canary's or the binding's
/// own, shows its rows to a plugin ([`vetoes::written`]).
pub(crate) fn decide_by_canary(
    engine: &Engine,
    pool: &PoolRecords,
    workers: &[Arc<dyn Worker>],
    live: &Live<'_>,
    facts: &mut RequestFacts<'_>,
    cx: &Constraints<'_>,
) -> Decision {
    facts.now_micros = live.now_micros;
    if cx.stalled.is_empty() {
        by_canary_as::<false>(engine, pool, workers, live, facts, cx)
    } else {
        by_canary_under_a_veto(engine, pool, workers, live, facts, cx)
    }
}

/// [`decide_by_canary`] under a standing veto stated beside the records.
/// Cold and out of line: a canary's decision under no veto never comes
/// here.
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

/// The body of [`decide_by_canary`]. `VETOED` says the request stands
/// under a veto, which is then written into the records
/// ([`vetoes::written`]). The word is a parameter of the type: the
/// decision under no veto holds no test of it, and no place for the
/// constraints a written veto leaves.
#[inline(always)]
fn by_canary_as<const VETOED: bool>(
    engine: &Engine,
    pool: &PoolRecords,
    workers: &[Arc<dyn Worker>],
    live: &Live<'_>,
    facts: &RequestFacts<'_>,
    cx: &Constraints<'_>,
) -> Decision {
    if engine.reads_session_hit() && !facts.session_key.is_none() {
        return by_canary_hit::<VETOED>(engine, pool, workers, live, facts, cx);
    }
    by_canary_body::<VETOED, false>(engine, pool, workers, live, facts, cx)
}

#[cold]
#[inline(never)]
fn by_canary_hit<const VETOED: bool>(
    engine: &Engine,
    pool: &PoolRecords,
    workers: &[Arc<dyn Worker>],
    live: &Live<'_>,
    facts: &RequestFacts<'_>,
    cx: &Constraints<'_>,
) -> Decision {
    by_canary_body::<VETOED, true>(engine, pool, workers, live, facts, cx)
}

#[inline(always)]
fn by_canary_body<const VETOED: bool, const HIT: bool>(
    engine: &Engine,
    pool: &PoolRecords,
    workers: &[Arc<dyn Worker>],
    live: &Live<'_>,
    facts: &RequestFacts<'_>,
    cx: &Constraints<'_>,
) -> Decision {
    // The closure takes its captures by value, as [`decide`]'s does: a
    // borrow of `cx` would be the address of this body's own copy of it.
    with_buffers(move |buffers: &mut Buffers| {
        if live.unread {
            buffers.scratch.unread(true);
        }
        let (whole, stands) = (&mut buffers.whole, &mut buffers.stands);
        let (rows, pool_facts) = pool.write_over::<true, false>(workers, live, whole, stands);
        let mut hit_guard = None;
        let rows = if HIT {
            hit_guard
                .insert(SessionHitGuard::stamp(
                    pool,
                    engine,
                    facts,
                    facts.phase,
                    SessionHitCanary::Taken,
                    cx,
                    rows,
                ))
                .rows_mut()
        } else {
            rows
        };
        if engine.turns_a_set() {
            pool.say_whole(rows, &mut buffers.scratch);
        }
        let written;
        let cx = if VETOED {
            written = vetoes::written(engine, facts.model, facts.phase, rows, cx);
            &written
        } else {
            cx
        };
        engine.decide_by_canary(facts, &pool_facts, rows, cx, &mut buffers.scratch)
    })
}
