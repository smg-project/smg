//! A pair's decision by each side's draw, as the records' own
//! ([`PoolRecords::decide_pair_drawn`]), with the inputs of one side
//! beside its records ([`DrawnWorkers`]).
//!
//! The decision reads both lists' fixed rows and writes a row as a
//! single's draw does ([`Singly`]): private items of the parent module,
//! which this child reads as they are. Nothing of the parent is widened
//! for it.

use std::{
    cell::Cell,
    sync::{atomic::Ordering, Arc},
};

use smg_worker::{identity::basic::Worker, runtime::published_word};

use super::{Live, PoolRecords, Singly};
use crate::engine::{
    decision::Decision,
    framework::{pair_classes::PartnerClasses, Engine, Scratch},
    view::{with_multi_rank_spill, Candidate, Constraints, RequestFacts},
};

/// How long a prefill list's pairs are decided whole behind a draw its
/// host's admission refused ([`PoolRecords::pair_drawn_now`]): a tenth of
/// a second of the decision clock, in microseconds. Two reasons set it.
/// It is long enough that a host which refuses every draw pays the
/// draw's wasted road ten times a second a list at most. It is short
/// enough that a host which stops refusing has its pairs asked by their
/// draws again within a tenth of a second.
///
/// It bounds the roads a second, and not one decision's cost: a list
/// decided under ten times a second pays the road at each decision its
/// host refuses.
const NO_DRAW_BEHIND_A_REFUSAL_MICROS: u64 = 100_000;

/// The workers of one side of a pair whose records are written as its
/// draw asks about them: the workers its list was made from, how they
/// are read, and the stamp a pair writes on a record beside a single's.
/// The stamp asks the pair's host of the record's place and answers
/// whether the host admits it. The side's records stand beside them.
type DrawnWorkers<'a> = (
    &'a [Arc<dyn Worker>],
    &'a Live<'a>,
    &'a mut dyn FnMut(&mut Candidate) -> bool,
);

impl PoolRecords {
    /// Whether a pair over these two lists is asked by its draws now:
    /// the word a pair's decision asks second, behind the engine's one
    /// byte ([`Engine::pairs_drawn`]) and ahead of the road to its draws
    /// ([`Self::decide_pair_drawn`]). The engine's own word comes first,
    /// of the kind of decision, the lists' sizes, the request and the
    /// lists' classes ([`Engine::pairs_drawn_over`]). The prefill list's
    /// stands behind it: no draw over the list was refused by its host's
    /// admission within the last window
    /// ([`NO_DRAW_BEHIND_A_REFUSAL_MICROS`]). It is one load and one
    /// compare with the request's own instant, which its decision
    /// stamped already: no clock is read. A decision told no is the whole
    /// pass's, pick for pick, and writes nothing shared.
    ///
    /// Out of line: no value of it lives in the pair's own function,
    /// which keeps a list's stamp loop in registers.
    #[cfg(feature = "in-process")]
    #[inline(never)]
    pub(crate) fn pair_drawn_now(
        engine: &Engine,
        rests: bool,
        [prefills, decodes]: [&Self; 2],
        facts: &RequestFacts<'_>,
        cx: &Constraints<'_>,
        classes: &PartnerClasses,
    ) -> bool {
        engine.pairs_drawn_over(rests, [prefills.len(), decodes.len()], facts, cx, classes)
            && facts.now_micros >= prefills.no_draw_before.load(Ordering::Relaxed)
    }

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
    /// veto a test could refuse one by. A row of either kind is written
    /// with its host's answer of its place, which takes its own time, so
    /// both lists are asked again behind the draws ([`Self::stands`]):
    /// where a worker of either published a veto meanwhile, the answer is
    /// `false`. A side's
    /// stamp asks the pair's host of the one record's place and says
    /// whether the host admits it. The host is asked of the places the
    /// draws name and of no other: a place it would refuse elsewhere in a
    /// list moves nothing here. That every row of a side pairs with every
    /// row of the other is the word's, asked ahead of this road
    /// ([`Self::pair_drawn_now`]): the classes are not asked here again.
    /// `false` leaves the decision to the whole pass, which writes every
    /// record itself. A drawn place its host refuses ends the draws and
    /// is written on the prefill list's records: the list's pairs are
    /// told no ahead of this road for one window
    /// ([`Self::pair_drawn_now`]).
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
    /// other kind reads its records whole, and asks its lists ahead of the
    /// host. Both kinds ask their lists behind the host's answers.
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
        // A pair read whole asks its lists first: a list with a worker that
        // is not available leaves here before the host is asked, and its
        // whole pass asks the host itself. A pair at rest was asked them by
        // its rest test.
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
        // The host's admission is asked behind the engine's own question and
        // the lists', so that a pair no draw is asked of pays none of it,
        // and of a place only where a draw writes that place's record: a
        // record's stamp asks, once a place. A place the host refuses leaves
        // its side's draw no pick. The classes were asked ahead of this
        // road, by the word, and are not asked again.
        let refused = Cell::new(false);
        let mut write_prefill = |fixed: &Candidate, row: &mut Candidate| {
            prefill_singly.write_as::<RESTS>(fixed, row);
            let admitted = prefill_stamp(row);
            refused.set(refused.get() | !admitted);
            admitted
        };
        let mut write_decode = |fixed: &Candidate, row: &mut Candidate| {
            decode_singly.write_as::<RESTS>(fixed, row);
            let admitted = decode_stamp(row);
            refused.set(refused.get() | !admitted);
            admitted
        };
        let multi_ranks = super::merge_multi_rank_spill(
            prefills.multi_rank_spill(prefill_workers, prefill_live),
            decodes.multi_rank_spill(decode_workers, decode_live),
        );
        let decided = with_multi_rank_spill(multi_ranks, || {
            engine.decide_pair_drawn(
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
            )
        });
        prefills.paid(&prefill_singly);
        decodes.paid(&decode_singly);
        // The refusal is written on the prefill list, the one write of that
        // word: for one window behind this request's instant the list's
        // pairs are told no ahead of this road, and are the whole pass's.
        if refused.get() {
            let until = facts
                .now_micros
                .saturating_add(NO_DRAW_BEHIND_A_REFUSAL_MICROS);
            prefills.no_draw_before.store(until, Ordering::Relaxed);
            return false;
        }
        // Each row the draws wrote stands on what its list said ahead of
        // the host's answers: a pair at rest wrote its rows ready, and a
        // pair read whole wrote each from the state its list keeps of the
        // worker, where the list stood then. The host's answers of the
        // rows took their own time. So both lists are asked again behind
        // them, in either kind: where a worker of either published a veto
        // meanwhile the draws' answer is dropped, and the whole pass
        // behind it reads its workers.
        decided && stand()
    }
}
