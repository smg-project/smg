//! One decision of a single request over a list's records ([`decide`]), and
//! its two draws, methods of the records ([`PoolRecords::draw`],
//! [`PoolRecords::claim`]).
//!
//! The decision takes its buffers by the parent's borrow ([`with_buffers`])
//! and each draw writes its rows as a read of one worker does ([`Singly`]),
//! over the list's fixed rows: private items of the parent module, which
//! this child reads as they are. Nothing of the parent is widened for it.

use std::sync::Arc;

use smg_worker::{identity::basic::Worker, runtime::published_word};

use super::{vetoes, with_buffers, Buffers, Live, PoolRecords, Singly};
use crate::engine::{
    decision::{Decision, Target},
    framework::{AloneProfile, Drawn, Engine, Scratch},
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

impl PoolRecords {
    /// [`decide`]'s plain draw over the list ([`Engine::decide_drawn`]):
    /// the engine draws over the list's fixed rows, and a worker's record
    /// is written when the draw asks about the worker, as [`Self::read`]
    /// writes it. The look-ups the draw made are paid toward the
    /// conversion of the list's reports at its end ([`super::LookUps`]).
    /// [`decide`] asks it of no request held to places: no draw answers
    /// one, and its list is written whole.
    ///
    /// `rows` is the buffer the decision lends: it grows to the list's
    /// length here where it is shorter.
    // In line at its one caller: a plain draw's decision pays no call for
    // it.
    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "one decision's inputs and the calling thread's two buffers"
    )]
    fn draw(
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
        let decision = engine.decide_drawn(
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
/// held to places ([`Constraints::places`]) is handed every record at
/// once, at every size of its list: the whole pass opens its set with the
/// places, and no draw answers it.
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
    decide_as::<false>(engine, pool, workers, live, facts, cx)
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
    decide_as::<true>(engine, pool, workers, live, facts, cx)
}

/// The body of [`decide`], and of [`decide_by_request`] under `ASKED`. The
/// form is a parameter of the type, so [`decide`] holds no test of it.
#[inline(always)]
fn decide_as<const ASKED: bool>(
    engine: &Engine,
    pool: &PoolRecords,
    workers: &[Arc<dyn Worker>],
    live: &Live<'_>,
    facts: &mut RequestFacts<'_>,
    cx: &Constraints<'_>,
) -> Decision {
    facts.now_micros = live.now_micros;
    let facts = &*facts;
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
        let drawn = if engine.asks_standing(pool.len())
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
        } else {
            engine.drawn_for(facts, &unsaid, pool.len())
        };
        if let Some(drawn) = drawn.filter(|drawn| !drawn.claims()) {
            // A request held to places is asked no draw at any size of its
            // list: the whole pass opens its set with the places, so no
            // draw answers it, and the draw would write every record one
            // by one on its way there. It is written whole below, as it is
            // under the draw's floor. The test stands here for the draw's
            // own, which asks none ([`Engine::decide_drawn`]).
            if cx.places.is_none() {
                return pool.draw(
                    engine, drawn, workers, live, facts, &unsaid, cx, rows, scratch,
                );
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
        if engine.turns_a_set() {
            scratch.whole(pool.whole_rows(rows));
        }
        let written;
        let cx = if cx.stalled.is_empty() {
            cx
        } else {
            written = vetoes::written(engine, facts.model, facts.phase, rows, cx);
            &written
        };
        if ASKED {
            engine.decide_by_request(facts, &pool_facts, rows, cx, scratch)
        } else {
            engine.decide(facts, &pool_facts, rows, cx, scratch)
        }
    };
    with_buffers(decide)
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
    with_buffers(move |buffers: &mut Buffers| {
        if live.unread {
            buffers.scratch.unread(true);
        }
        let (whole, stands) = (&mut buffers.whole, &mut buffers.stands);
        let (rows, pool_facts) = pool.write_over::<true, false>(workers, live, whole, stands);
        if engine.turns_a_set() {
            buffers.scratch.whole(pool.whole_rows(rows));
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
