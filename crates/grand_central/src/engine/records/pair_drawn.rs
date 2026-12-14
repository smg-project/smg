//! A pair's decision by each side's draw, as the records' own
//! ([`PoolRecords::decide_pair_drawn`]), with the inputs of one side
//! beside its records ([`DrawnWorkers`]).
//!
//! The decision reads both lists' fixed rows and writes a row as a
//! single's draw does ([`Singly`]): private items of the parent module,
//! which this child reads as they are. Nothing of the parent is widened
//! for it.

use std::sync::{atomic::Ordering, Arc};

use smg_worker::{identity::basic::Worker, runtime::published_word};

use super::{Live, PoolRecords, Singly};
use crate::engine::{
    decision::{Decision, PairFallback},
    framework::{pair_classes::PartnerClasses, Engine, Scratch},
    view::{Candidate, Constraints, RequestFacts},
    RefusedPlaces,
};

/// When a pair gives up after a gate refusal, its prefill list uses the whole pass
/// for a tenth of a second on the decision clock. This limits repeated attempts
/// to ten per second apart from draws already in flight. A quieter list may
/// still pay for a failed draw on every request.
const NO_DRAW_BEHIND_A_REFUSAL_MICROS: u64 = 100_000;

/// One list's workers, how to read them and the stamp that asks the host
/// whether it admits a drawn place.
type DrawnWorkers<'a> = (
    &'a [Arc<dyn Worker>],
    &'a Live<'a>,
    &'a mut dyn FnMut(&mut Candidate),
);

impl PoolRecords {
    pub(crate) fn refused_draw(&self, fallback: &PairFallback, now_micros: u64) {
        if matches!(fallback, PairFallback::GateRefused) {
            let until = now_micros.saturating_add(NO_DRAW_BEHIND_A_REFUSAL_MICROS);
            // A later request may have finished its draw first.
            self.no_draw_before.fetch_max(until, Ordering::Relaxed);
        }
    }

    /// Whether a pair over these two lists is asked by its draws now:
    /// the word a pair's decision asks second, behind the engine's one
    /// byte ([`Engine::pairs_drawn`]) and ahead of the road to its draws
    /// ([`Self::decide_pair_drawn`]). The engine's own word comes first,
    /// of the kind of decision, the lists' sizes, the request and the
    /// lists' classes ([`Engine::pairs_drawn_over`]). The prefill list's
    /// stands behind it: no draws over the list gave up behind its host's
    /// refusal within the last window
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

    /// [`Self::pair_drawn_now`] checked the classes. The caller ruled out
    /// constraints beyond the two lists. Check ranks, binding and availability
    /// before asking the host. Each draw writes only the rows it names.
    /// At rest those rows carry no worker veto. A host call can change that,
    /// so recheck both lists before accepting the pick.
    ///
    /// Read the decision only on success. The whole pass needs to know if
    /// either side retried a rank, even when no gate was asked.
    ///
    /// One copy a kind of decision ([`Self::pair_drawn_in`]), both in this
    /// function's own frame and chosen here by the one flag: the flag
    /// that sent a decision whose records rest to the whole pass before.
    #[cfg(feature = "in-process")]
    pub(crate) fn decide_pair_drawn<'a>(
        engine: &Engine,
        facts: &RequestFacts<'_>,
        cx: &Constraints<'_>,
        lists: [(&Self, DrawnWorkers<'_>); 2],
        refused_places: impl FnOnce() -> (Option<&'a RefusedPlaces>, Option<&'a RefusedPlaces>),
        rows: [&mut Vec<Candidate>; 2],
        output: (&mut Scratch, &mut Decision),
    ) -> Result<(), PairFallback> {
        let [(_, (_, prefill_live, ..)), _] = &lists;
        if prefill_live.rest {
            Self::pair_drawn_in::<true>(engine, facts, cx, lists, refused_places, rows, output)
        } else {
            Self::pair_drawn_in::<false>(engine, facts, cx, lists, refused_places, rows, output)
        }
    }

    /// [`Self::decide_pair_drawn`] in one kind of decision. `RESTS` is one
    /// whose records rest: the engine's question is asked for the pair
    /// whose draws are their passes' ([`Engine::pair_drawn_for`]). The
    /// other kind reads its records whole, and asks its lists ahead of the
    /// host. Both kinds ask their lists behind the host's answers.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn pair_drawn_in<'a, const RESTS: bool>(
        engine: &Engine,
        facts: &RequestFacts<'_>,
        cx: &Constraints<'_>,
        [prefills, decodes]: [(&Self, DrawnWorkers<'_>); 2],
        refused_places: impl FnOnce() -> (Option<&'a RefusedPlaces>, Option<&'a RefusedPlaces>),
        rows: [&mut Vec<Candidate>; 2],
        (scratch, room): (&mut Scratch, &mut Decision),
    ) -> Result<(), PairFallback> {
        let (prefills, (prefill_workers, prefill_live, prefill_stamp)) = prefills;
        let (decodes, (decode_workers, decode_live, decode_stamp)) = decodes;
        if prefills.has_ranks() || decodes.has_ranks() {
            return Err(PairFallback::NoRetry);
        }
        let unsaid = prefills.facts(prefill_live, false);
        // The engine's question takes the kind of decision: a pair whose
        // draws are their passes' is asked where these records rest.
        let sizes = [prefills.len(), decodes.len()];
        let Some(drawn) = engine.pair_drawn_for::<RESTS>(facts, &unsaid, sizes, cx) else {
            return Err(PairFallback::NoRetry);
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
            return Err(PairFallback::NoRetry);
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
        // Only an eligible draw may ask the host. A rejected draw might
        // otherwise leave the pass relying on availability read before the call.
        // The stamp asks once per drawn place. Only its side's filters can veto it.
        let mut write_prefill = |fixed: &Candidate, row: &mut Candidate| {
            prefill_singly.write_as::<RESTS>(fixed, row);
            prefill_stamp(row);
        };
        let mut write_decode = |fixed: &Candidate, row: &mut Candidate| {
            decode_singly.write_as::<RESTS>(fixed, row);
            decode_stamp(row);
        };
        let mut fallback = PairFallback::NoRetry;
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
            refused_places,
            cx,
            scratch,
            room,
            &mut fallback,
        );
        prefills.paid(&prefill_singly);
        decodes.paid(&decode_singly);
        if !decided {
            return Err(fallback);
        }
        // A later availability change invalidates the pick, without suspending future draws.
        if stand() {
            Ok(())
        } else if fallback.retried() {
            Err(PairFallback::Retried)
        } else {
            Err(PairFallback::NoRetry)
        }
    }
}
