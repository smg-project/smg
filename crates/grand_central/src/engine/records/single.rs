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

use super::{keep_left, vetoes, with_buffers, Buffers, Live, PoolRecords, Singly};
use crate::engine::{
    decision::{Decision, Target},
    framework::{AloneProfile, Drawn, Engine, RetryDraw, Scratch},
    view::{with_multi_rank_spill, Candidate, Constraints, PoolFacts, RequestFacts},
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
    /// [`decide`]'s plain draw over the list ([`Engine::decide_drawn`]):
    /// the engine draws over the list's fixed rows, and a worker's record
    /// is written when the draw asks about the worker, as [`Self::read`]
    /// writes it. The look-ups the draw made are paid toward the
    /// conversion of the list's reports at its end ([`super::LookUps`]).
    /// [`decide`] asks it of no request held to places: no draw answers
    /// one, and the whole pass decides it over the records at its places
    /// ([`Self::write_held`]).
    ///
    /// `rows` is the buffer the decision lends: it grows to the list's
    /// length here where it is shorter.
    ///
    /// `AGAIN` is the word of [`decide_or_again`]'s draw, handed on to the
    /// engine's: a parameter of the type, so [`decide`]'s draw is the code
    /// it was.
    // In line at its one caller: a plain draw's decision pays no call for
    // it.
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
        let mut write = |fixed: &Candidate, row: &mut Candidate| singly.write(fixed, row);
        let decision = engine.decide_drawn::<AGAIN>(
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
        decision
    }

    /// [`decide`]'s draw for a key with no pin under a sessions rule
    /// ([`Engine::decide_claimed`]), as the plain draw runs
    /// ([`Self::draw`]): a worker's record is written when the draw asks
    /// about the worker, and the look-ups are paid at its end. `None`
    /// where the whole decision answers, as it does over a list where two
    /// rows carry one id ([`Self::place_of`]): the rule's cap is asked of
    /// every row of an id, and a draw keeps a few rows.
    ///
    /// Out of line: a draw that claims nothing holds none of this.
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

    /// [`decide`]'s whole pass for a request held to places under a
    /// profile that draws and whose filters the engine folds into its one
    /// test of a row, as its caller has asked ([`Engine::folds`]). The
    /// records at the places alone are written ([`Self::write_held`]). The
    /// pass asks its one test of the rows at the places, or opens its
    /// stages' set with them, and its looks at the list read the rows at
    /// the places alone: under such a profile none of them reads a row at
    /// no place. The engine's whole decision then runs over the rows as it
    /// does behind the whole write ([`Self::pass`]).
    ///
    /// Out of line, and handed the thread's buffers whole as [`decide`]
    /// was: a decision held to no places holds none of this, computes
    /// nothing for it and keeps its registers. A request held to places
    /// pays one call. Its places are read here and not by the caller,
    /// which asks this of a held request alone: held to none, a request
    /// is written whole.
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
        self.pass::<ASKED>(engine, facts, &pool_facts, rows, cx, scratch)
    }

    /// The engine's whole decision over `rows`, the records written for
    /// it: [`Engine::decide`], or under `ASKED` the decision that asks the
    /// canary of the binding it finds ([`Engine::decide_by_request`]).
    ///
    /// The word of the rows written whole is read where a pass kept every
    /// row ([`Self::say_whole`]). A request held to places keeps them all
    /// only where its places are the whole list, and every row was written
    /// then. A standing veto stated beside the records is written into
    /// them first ([`vetoes::written`]).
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

    /// Whether the list rests for a request under `cx`: every worker of it
    /// publishes its routing state available ([`Self::stands`]), which is
    /// one load where no published state moved. The request is held to no
    /// places and its host states no exclusion and no veto beside the
    /// records, so every filter of a row's health keeps every row. A list
    /// that holds an engine's ranks does not rest: the whole pass reads
    /// them.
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

    /// What [`decide_retried`] asks of a retry ahead of its records: the
    /// draw [`decide`] would ask of it, found once
    /// ([`Engine::drawn_retried`]), or the decision itself where the
    /// retry's set takes its turn over a list at rest.
    ///
    /// Under the floor of every profile's draw [`decide`] asks a retry no
    /// draw and resolves no binding for one ([`Engine::asks_a_retry`]).
    /// So does this, with one exception: under a document whose every
    /// profile answers a retry at rest by its set's turn
    /// ([`Engine::every_retry_turns`]), over a list that rests.
    ///
    /// A retry the crate's own rotation's draw leaves
    /// ([`RetryDraw::Turns`]) is asked no draw at any size. Where the list
    /// rests, the set of the workers it is left takes its turn
    /// ([`Engine::decide_turned`]), read off the list's fixed rows: no
    /// record is written and no worker object is read. Else it continues
    /// with no draw: every record is written at once and the whole pass
    /// decides.
    ///
    /// The list rests where every worker of it publishes its routing
    /// state available ([`Self::stands`]): one load where no published
    /// state moved. The request is held to no places and its host states
    /// no exclusion and no veto beside the records, so every filter of a
    /// row's health keeps every row. A list that holds an engine's ranks
    /// is left to the whole pass. The list is asked only where its answer
    /// is read: a retry under another picker never asks it.
    ///
    /// Cold and out of line: the code of a first attempt holds none of
    /// this.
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
        let rested = !asked && engine.every_retry_turns() && self.rests(workers, cx);
        if !asked && !rested {
            return ControlFlow::Continue(None);
        }
        match engine.drawn_retried(facts, unsaid, self.len()) {
            RetryDraw::Turns(drawn) => {
                if rested || self.rests(workers, cx) {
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

/// One decision of a single request over a gateway's own data: the records
/// of `workers`, the list `pool` was made from, read as `live` says and put
/// to the engine's whole decision ([`Engine::decide`]), which runs the
/// binding's rules and its profile's stages as it does over any records.
///
/// The records written are the ones the decision reads. Where the
/// request's profile draws first and its picker is one of the crate's own,
/// the picker draws over the list and a worker's record is written when
/// the draw asks about the worker: two workers for a pick of two, whatever
/// the pool's size. The rows the request names join them. The draws over a
/// list convert its reports once they looked up as many as the list holds,
/// and copy the rows from there. Every other
/// decision is handed every worker's record ([`PoolRecords::write`]), and
/// so is a draw that kept no worker. Both give the pick the whole write
/// gives: a stage that answers row by row reads no other row. A request
/// held to places ([`Constraints::places`]) is the whole pass's at every
/// size of its list: the pass opens its set with the places, and no draw
/// answers it. Where its profile's draw would answer the request but for
/// the places, every stage of the profile reads a row alone. So, where
/// the engine folds the profile's filters into one test of a row and the
/// places are a third of the list or fewer, the records at the places
/// alone are written, over the rows the thread's last whole write of the
/// list left: a row at no place keeps what a worker object said then.
/// The decision's two looks at the list read no such row. Its rule for a
/// list a hard filter leaves nobody of asks whether a row at a place is
/// over its thresholds or doubted, and the decision is taken by rank
/// where every report at a place is current. Every other request held
/// to places is handed every record at once.
///
/// `facts` are the request's, as its host made them. The decision's instant
/// is written into them here ([`RequestFacts::now_micros`]): the one `live`
/// was made at ([`Live::now_micros`]).
///
/// A target of the decision names its worker by position, the worker's
/// place in `workers`, and by id ([`PoolRecords::ids`]).
///
/// Where `live` carries the list's own word, as the engine's decision of a
/// single request over one list hands it, the pool's facts lend it to the
/// decision ([`PoolFacts::word`]): a picker that takes turns counts a
/// draw's turn in it.
///
/// A standing veto `cx` states beside the records
/// ([`Constraints::stalled`]) is written into them where the request's
/// profile shows its rows to a plugin: the stalled bit, and the breaker
/// bit where the veto holds. The engine declines such a profile over a
/// mask beside its rows.
///
/// The records and the engine's scratch are the calling thread's own.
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

/// [`decide`] for a host that may ask to be asked again
/// ([`AffinityRows::asks_again`]): the engine's decision of a single
/// request in a host's own process, where it names the request's holders.
/// The decision is [`decide`]'s, target for target and in its trace.
///
/// What differs is the answer to a naming that fills its cap. The draw
/// holds the holders named to its filters where they join it, and where it
/// keeps none it makes no decision ([`Engine::decide_drawn`]). Every other
/// road of [`decide`] would decide by that naming as it stands, so here a
/// full naming is answered ahead of each of them, before a record is
/// written ([`Decision::again`]). The host then asks the pass's test of
/// its holders itself, as it does ahead of a decision that it asks by
/// [`decide`], and asks here once more
/// ([`AffinityRows::asked_again`]). That ask's draw is the one the answer
/// left: no value of the seed is drawn twice. Where a decision was made
/// on the thread's buffers between the two asks, as by a filter that the
/// host's test asks, the draw is dropped ([`keep_left`]) and that ask
/// draws for itself by the same seed.
///
/// A request that names no row, or a naming that says nothing of its cap,
/// is [`decide`]'s own and never comes here: the host's lookup knows which
/// naming it hands, and asks [`decide`] itself. So [`decide`] holds none of
/// this and no test for it, and neither decision pays a test of the word.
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

/// [`decide`] for a retry that names a worker it tried, as the engine's
/// decision of a single request in a host's own process asks it, out of
/// line. The decision is [`decide`]'s, target for target and in its
/// trace.
///
/// What differs is the road of a retry the crate's own rotation's draw
/// leaves ([`RetryDraw::Turns`]). That draw keeps nobody for a retry,
/// and [`decide`] writes every record one by one on its way to the whole
/// pass. Here no draw is asked of such a retry. Over a list at rest the
/// set of the workers it is left takes its turn with no record written
/// ([`PoolRecords::retried`]). Over any other list every record is
/// written at once, as under the draw's floor, and the whole pass decides.
/// Every other retry is handed the draw [`decide`] asks of it, found by
/// the same one question.
///
/// A first attempt never comes here, so [`decide`] holds no test of a
/// retry and shares no question of a draw with one.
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
    let multi_ranks = pool.multi_rank_spill(workers, live);
    with_multi_rank_spill(multi_ranks, || {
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
            // A retry's draw is found by one question of its own, out of line
            // ([`PoolRecords::retried`]). It answers at once where the retry's
            // set takes its turn over a list at rest. A retry the crate's own
            // rotation's draw leaves is else handed no draw, and its records
            // are written whole below at every size of its list. Every other
            // retry is handed the draw the tests below would find it. The form
            // is [`decide_retried`]'s: no other form holds any of it, and a
            // retry's form holds none of the tests below.
            //
            // Under the draw's floor of every profile ([`DRAW_FROM`]) a draw is
            // asked only where no filter refuses it a row: of a request that
            // names no worker tried or excluded, is held to no places and
            // stands under no veto of its host, over a list whose every worker
            // publishes its routing state available ([`PoolRecords::stands`]):
            // one load where no published state moved. The whole pass draws
            // among the rows it keeps and a draw among all of them, so the two
            // hand out one pick of a seed only where every row is kept. Every
            // other decision under that floor is written whole and read by the
            // pass: no refused row costs it a draw, and its pick is the pass's
            // own. The request and the list are asked before the draw is: a
            // decision the pass makes resolves its request's binding once.
            // A request with a session key is written whole under that floor:
            // under a sessions rule a profile that draws two is asked no draw
            // of a key ([`Engine::drawn_for`]'s last test), and the question
            // would resolve the request's binding a second time. So is a list
            // that holds an engine's ranks ([`PoolRecords::has_ranks`]): a
            // profile that decides over the engines is asked no draw of it.
            let drawn = if RETRY {
                match pool.retried(engine, workers, live, facts, &unsaid, cx) {
                    ControlFlow::Break(decision) => return decision,
                    ControlFlow::Continue(drawn) => drawn,
                }
            } else if engine.asks_standing(pool.len())
                && !(facts.tried.is_empty()
                    && cx.excluded.is_empty()
                    && cx.places.is_none()
                    && cx.stalled.is_empty()
                    && facts.session_key.is_none()
                    && !pool.has_ranks()
                    && pool.stands(workers, published_word()))
            {
                None
            } else if ASKED {
                engine.drawn_by_request(facts, &unsaid, pool.len())
            } else if AGAIN {
                // The same question by an entry of this form's own: the plain
                // form's stays the one caller of its entry.
                engine.drawn_or_again(facts, &unsaid, pool.len())
            } else {
                engine.drawn_for(facts, &unsaid, pool.len())
            };
            // A host that asks to be asked again is answered here on every
            // road but the draw that claims nothing, over a request held to no
            // places: that draw holds the holders named to its filters where
            // they join it, and answers for itself. No draw stands behind the
            // answer made here, and the scratch is told so: the ask that
            // follows takes up none. The form is [`decide_or_again`]'s: no
            // other form holds this test.
            if AGAIN
                && !(cx.places.is_none() && drawn.is_some_and(|drawn| !drawn.claims()))
                && facts.named.is_some_and(|named| named.asks_again())
            {
                scratch.forget_draw();
                return Decision::again();
            }
            if let Some(drawn) = drawn.filter(|drawn| !drawn.claims()) {
                // A request held to places is asked no draw at any size of its
                // list: the whole pass opens its set with the places, so no
                // draw answers it, and the draw would write every record one
                // by one on its way there. The test stands here for the draw's
                // own, which asks none ([`Engine::decide_drawn`]).
                if cx.places.is_none() {
                    return pool.draw::<AGAIN>(
                        engine, drawn, workers, live, facts, &unsaid, cx, rows, scratch,
                    );
                }
                // Its profile is one that draws. Every stage of such a profile
                // reads a row alone, by its own word, and is handed rows
                // written when they are asked about. The pass opens its set
                // with the places, so their records alone are written where
                // the engine folds the profile's filters, out of line
                // ([`PoolRecords::held`]): the pass's looks at the list read
                // the rows at the places alone. The call takes the buffers
                // whole and reads the places itself: the draw above computes
                // nothing for it. Under any other profile the request is
                // written whole below, as one held to no places is.
                if engine.folds(drawn) {
                    return pool.held::<ASKED>(engine, workers, live, facts, cx, buffers);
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
            pool.pass::<ASKED>(engine, facts, &pool_facts, rows, cx, scratch)
        };
        with_buffers(decide)
    })
}

/// [`decide`] for a request its binding's canary decides
/// ([`Canary::takes`](crate::engine::framework::Canary::takes)): every
/// worker's record is written as [`decide`] writes it for its whole pass,
/// over the rows of the thread that stand, and put to the engine's whole
/// decision under the canary's profile ([`Engine::decide_by_canary`]). No
/// draw is asked ahead of the records: the draws [`decide`] asks are the
/// binding's own profile's. The decision's instant is written into
/// `facts`, as [`decide`] writes it. The word of a caller that reads the
/// decision's first target alone ([`Live::first_alone`]) is not carried
/// to the scratch here: a canary's decision is answered up to four
/// targets.
///
/// A standing veto stated beside the records is written into them where
/// a profile of the binding shows its rows to a plugin, the canary's or
/// the binding's own, as [`decide`] writes it ([`vetoes::written`]). A
/// canary's decision under no veto asks one test of its constraints for
/// it, and holds nothing else of the writer.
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
    // The closure takes its captures by value, as [`decide`]'s does: a
    // borrow of `cx` would be the address of this body's own copy of it.
    let multi_ranks = pool.multi_rank_spill(workers, live);
    with_multi_rank_spill(multi_ranks, || {
        with_buffers(move |buffers: &mut Buffers| {
            if live.unread {
                buffers.scratch.unread(true);
            }
            let (whole, stands) = (&mut buffers.whole, &mut buffers.stands);
            let (rows, pool_facts) = pool.write_over::<true, false>(workers, live, whole, stands);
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
    })
}
