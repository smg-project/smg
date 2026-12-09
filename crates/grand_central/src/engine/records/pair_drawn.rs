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
/// are read, and the stamp that writes each record's pair class.
type DrawnWorkers<'a> = (
    &'a [Arc<dyn Worker>],
    &'a Live<'a>,
    &'a mut dyn FnMut(&mut Candidate),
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
    /// veto a test could refuse one by. Each drawn record takes its pair
    /// class. The caller checked that every prefill pairs with every decode
    /// ([`Engine::pairs_drawn_over`]). Both lists must still stand after
    /// the draws. A draw that fails leaves the decision to the whole pass.
    ///
    /// The decision is written into `room`, which the caller lends, and is
    /// read there behind a `true` alone ([`Engine::decide_pair_drawn`]).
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
        rows: [&mut Vec<Candidate>; 2],
        scratch: &mut Scratch,
        room: &mut Decision,
    ) -> bool {
        let [(_, (_, prefill_live, _)), _] = &lists;
        if prefill_live.rest {
            Self::pair_drawn_in::<true>(engine, facts, cx, lists, rows, scratch, room)
        } else {
            Self::pair_drawn_in::<false>(engine, facts, cx, lists, rows, scratch, room)
        }
    }

    /// [`Self::decide_pair_drawn`] in one kind of decision. `RESTS` is one
    /// whose records rest: the engine's question is asked for the pair
    /// whose draws are their passes' ([`Engine::pair_drawn_for`]). The
    /// other kind reads its records whole and asks its lists before the
    /// draws. Both kinds check the lists again before returning a pick.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn pair_drawn_in<const RESTS: bool>(
        engine: &Engine,
        facts: &RequestFacts<'_>,
        cx: &Constraints<'_>,
        [prefills, decodes]: [(&Self, DrawnWorkers<'_>); 2],
        rows: [&mut Vec<Candidate>; 2],
        scratch: &mut Scratch,
        room: &mut Decision,
    ) -> bool {
        let (prefills, (prefill_workers, prefill_live, prefill_stamp)) = prefills;
        let (decodes, (decode_workers, decode_live, decode_stamp)) = decodes;
        if prefills.has_ranks() || decodes.has_ranks() {
            return false;
        }
        let unsaid = prefills.facts(prefill_live, false);
        // The engine's question takes the kind of decision: a pair whose
        // draws are their passes' is asked where these records rest.
        let sizes = [prefills.len(), decodes.len()];
        let Some(drawn) = engine.pair_drawn_for::<RESTS>(facts, &unsaid, sizes, cx) else {
            return false;
        };
        // Whether both lists stand under the process's word as it reads
        // now: one load each where no published state moved since a list
        // was last asked.
        let stand = || {
            let word = published_word();
            prefills.stands(prefill_workers, word) && decodes.stands(decode_workers, word)
        };
        // A pair read whole asks its lists first. A pair at rest checked
        // them in its rest test.
        if !RESTS && !stand() {
            return false;
        }
        let [prefill_rows, decode_rows] = rows;
        if prefill_rows.len() < prefills.len() {
            prefill_rows.resize(prefills.len(), Candidate::default());
        }
        if decode_rows.len() < decodes.len() {
            decode_rows.resize(decodes.len(), Candidate::default());
        }
        // The kind of decision is this copy's own, so neither writer asks
        // it again: a pair at rest takes no states of its lists, and each
        // record of either kind is written without the question.
        let (prefill_singly, decode_singly) = if RESTS {
            (
                Singly::rested(prefills, prefill_workers, prefill_live),
                Singly::rested(decodes, decode_workers, decode_live),
            )
        } else {
            (
                Singly::new(prefills, prefill_workers, prefill_live),
                Singly::new(decodes, decode_workers, decode_live),
            )
        };
        let mut write_prefill = |fixed: &Candidate, row: &mut Candidate| {
            prefill_singly.write_as::<RESTS>(fixed, row);
            prefill_stamp(row);
        };
        let mut write_decode = |fixed: &Candidate, row: &mut Candidate| {
            decode_singly.write_as::<RESTS>(fixed, row);
            decode_stamp(row);
        };
        let decided = engine.decide_pair_drawn(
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
            room,
        );
        prefills.paid(&prefill_singly);
        decodes.paid(&decode_singly);
        // A worker may have published a veto since the lists were read.
        decided && stand()
    }
}
