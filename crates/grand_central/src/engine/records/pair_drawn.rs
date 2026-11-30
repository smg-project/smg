//! A pair's decision by each side's draw, as the records' own
//! ([`PoolRecords::decide_pair_drawn`]), with the inputs of one side
//! beside its records ([`DrawnWorkers`]).
//!
//! The decision reads both lists' fixed rows and writes a row as a
//! single's draw does ([`Singly`]): private items of the parent module,
//! which this child reads as they are. Nothing of the parent is widened
//! for it.

use std::sync::Arc;

use smg_worker::{identity::basic::Worker, runtime::published_word};

use super::{Live, PoolRecords, Singly};
use crate::engine::{
    decision::Decision,
    framework::{Engine, Scratch},
    view::{Candidate, Constraints, RequestFacts},
};

/// The workers of one side of a pair whose records are written as its
/// draw asks about them: the workers its list was made from, how they
/// are read, and the stamp a pair writes on a record beside a single's.
/// The side's records stand beside them.
type DrawnWorkers<'a> = (
    &'a [Arc<dyn Worker>],
    &'a Live<'a>,
    &'a dyn Fn(&mut Candidate),
);

impl PoolRecords {
    /// A pair's decision where each side's
    /// records are written as its draw asks about them ([`Singly`], the
    /// writer of a single's draw), whatever the lists hold: two a side for
    /// a pick of two and, for a picker whose draw is its pass's, the one
    /// prefill and the decodes the pair names. Asked where both lists
    /// stand and neither holds an engine's ranks, under the engine's own
    /// question ([`Engine::pair_drawn_for`]); the caller says that the
    /// request states nothing beside its lists. A pair whose draws are
    /// their passes' is asked where the decision's records rest, by the
    /// engine's question: such a draw's rows are written at rest, with no
    /// veto a test could refuse one by. They are written behind the
    /// host's two answers, which take their own time, so both lists are
    /// asked again behind them ([`Self::stands`]): where a worker of
    /// either published a veto meanwhile, the answer is `None`. The
    /// caller answers two questions of the two lists:
    /// whether its host's admission refuses no row (`admits`, asked once at
    /// most: it may read its host) and whether every row of a side pairs with
    /// every row of the other (`pairs`). A side's stamp is called behind the
    /// yes of `admits` alone. `None` leaves the decision to the whole pass,
    /// which writes every record itself.
    ///
    /// One copy a kind of decision ([`Self::pair_drawn_in`]), both in this
    /// function's own frame and chosen here by the one flag: the flag
    /// that sent a decision whose records rest to the whole pass before.
    #[cfg(feature = "in-process")]
    pub(crate) fn decide_pair_drawn(
        engine: &Engine,
        facts: &RequestFacts<'_>,
        cx: &Constraints<'_>,
        lists: [(&Self, DrawnWorkers<'_>); 2],
        questions: (&mut dyn FnMut() -> bool, &dyn Fn() -> bool),
        rows: [&mut Vec<Candidate>; 2],
        scratch: &mut Scratch,
    ) -> Option<Decision> {
        let [(_, (_, prefill_live, _)), _] = &lists;
        if prefill_live.rest {
            Self::pair_drawn_in::<true>(engine, facts, cx, lists, questions, rows, scratch)
        } else {
            Self::pair_drawn_in::<false>(engine, facts, cx, lists, questions, rows, scratch)
        }
    }

    /// [`Self::decide_pair_drawn`] in one kind of decision. `RESTS` is one
    /// whose records rest: the engine's question is asked for the pair
    /// whose draws are their passes' ([`Engine::pair_drawn_for`]), and the
    /// lists are asked behind the host's answers. The other kind reads
    /// its records whole, and asks its lists ahead of the host.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn pair_drawn_in<const RESTS: bool>(
        engine: &Engine,
        facts: &RequestFacts<'_>,
        cx: &Constraints<'_>,
        [prefills, decodes]: [(&Self, DrawnWorkers<'_>); 2],
        (admits, pairs): (&mut dyn FnMut() -> bool, &dyn Fn() -> bool),
        rows: [&mut Vec<Candidate>; 2],
        scratch: &mut Scratch,
    ) -> Option<Decision> {
        let (prefills, (prefill_workers, prefill_live, prefill_stamp)) = prefills;
        let (decodes, (decode_workers, decode_live, decode_stamp)) = decodes;
        if prefills.has_ranks() || decodes.has_ranks() {
            return None;
        }
        let unsaid = prefills.facts(prefill_live, false);
        // The engine's question takes the kind of decision: a pair whose
        // draws are their passes' is asked where these records rest.
        let sizes = [prefills.len(), decodes.len()];
        let drawn = engine.pair_drawn_for::<RESTS>(facts, &unsaid, sizes, cx)?;
        // Whether both lists stand under the process's word as it reads
        // now: one load each where no published state moved since a list
        // was last asked.
        let stand = || {
            let word = published_word();
            prefills.stands(prefill_workers, word) && decodes.stands(decode_workers, word)
        };
        // A pair read whole asks its lists first: a list with a worker that
        // is not available leaves here before the host is asked, and its
        // whole pass asks the host itself. A pair at rest was asked them by
        // its rest test.
        if !RESTS && !stand() {
            return None;
        }
        // The host's admission is asked behind the engine's own question and
        // the lists', so that a pair no draw is asked of pays none of it, and
        // ahead of the classes: a pair with a refused row leaves here.
        if !admits() {
            return None;
        }
        // The classes are asked last: a yes reads every row's class.
        if !pairs() {
            return None;
        }
        // A pair at rest writes the rows its draws name ready, behind its
        // host's answers, and those take their own time. Its lists are
        // asked again behind them: where a worker of either published a
        // veto meanwhile the draw gives up, and the whole pass behind it
        // reads its workers. A pair read whole reads each row it writes
        // from its worker object.
        if RESTS && !stand() {
            return None;
        }
        let [prefill_rows, decode_rows] = rows;
        if prefill_rows.len() < prefills.len() {
            prefill_rows.resize(prefills.len(), Candidate::default());
        }
        if decode_rows.len() < decodes.len() {
            decode_rows.resize(decodes.len(), Candidate::default());
        }
        let prefill_singly = Singly::new(&prefills.reported, prefill_workers, prefill_live);
        let decode_singly = Singly::new(&decodes.reported, decode_workers, decode_live);
        let mut write_prefill = |fixed: &Candidate, row: &mut Candidate| {
            prefill_singly.write(fixed, row);
            prefill_stamp(row);
        };
        let mut write_decode = |fixed: &Candidate, row: &mut Candidate| {
            decode_singly.write(fixed, row);
            decode_stamp(row);
        };
        let decision = engine.decide_pair_drawn(
            drawn,
            facts,
            &unsaid,
            (
                &prefills.fixed,
                &mut prefill_rows[..prefills.len()],
                &mut write_prefill,
            ),
            (
                &decodes.fixed,
                &mut decode_rows[..decodes.len()],
                &mut write_decode,
            ),
            cx,
            scratch,
        );
        prefills.paid(&prefill_singly);
        decodes.paid(&decode_singly);
        decision
    }
}
