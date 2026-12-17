//! Pair decisions by draw use both lists' fixed rows and the same row writer as single draws.

use std::sync::{atomic::Ordering, Arc};

use smg_worker::{identity::basic::Worker, runtime::published_word};

use super::{Live, PoolRecords, Singly};
use crate::engine::{
    decision::{Decision, PairFallback},
    framework::{pair_classes::PartnerClasses, Engine, Scratch},
    view::{Candidate, Constraints, RequestFacts},
    RefusedPlaces,
};

/// After a draw fails with a gate refusal, a 100 ms pause on the decision clock limits
/// repeat attempts on that prefill list to ten per second, except for draws in flight.
const NO_DRAW_BEHIND_A_REFUSAL_MICROS: u64 = 100_000;

/// One side's records, worker handles, and live reads for an O(1) overload shed check.
#[cfg(feature = "in-process")]
type SideState<'a> = (&'a PoolRecords, &'a [Arc<dyn Worker>], &'a Live<'a>);

/// The stamp asks the host whether it admits a drawn place.
type DrawnWorkers<'a> = (
    &'a [Arc<dyn Worker>],
    &'a Live<'a>,
    &'a mut dyn FnMut(&mut Candidate),
);

impl PoolRecords {
    /// Keeps the later deadline if a failed draw met a refusal at a gate its side tests.
    pub(crate) fn refused_draw(&self, fallback: &PairFallback, now_micros: u64) {
        if matches!(fallback, PairFallback::GateRefused) {
            let until = now_micros.saturating_add(NO_DRAW_BEHIND_A_REFUSAL_MICROS);
            // A later request may have finished its draw first.
            self.no_draw_before.fetch_max(until, Ordering::Relaxed);
        }
    }

    /// After [`Engine::pairs_drawn`], check eligibility with [`Engine::pairs_drawn_over`]
    /// before checking the prefill pause against the request's timestamp. A quiet list may
    /// still pay for a failed draw on every request. A false result leaves the whole pass
    /// unchanged and writes no shared state.
    ///
    /// Keep this out of line so the caller's stamp loop can stay in registers.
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

    /// The caller must check classes via [`Self::pair_drawn_now`] and rule out constraints
    /// beyond the two lists. Each draw writes only the rows it names. Read the decision only
    /// on success. On failure the whole pass needs to know whether either side retried a rank,
    /// even if no gate was asked.
    #[cfg(feature = "in-process")]
    pub(crate) fn decide_pair_drawn<'a>(
        engine: &Engine,
        facts: &RequestFacts<'_>,
        cx: &Constraints<'_>,
        lists: [(&Self, DrawnWorkers<'_>); 2],
        refused_places: impl FnOnce() -> (Option<&'a dyn RefusedPlaces>, Option<&'a dyn RefusedPlaces>),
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

    /// At rest, the draw must match the whole pass. The rest test checked both lists, so
    /// writers need no list states and drawn rows carry no worker veto. When reading records
    /// in full, check both lists before calling the host. In either case the call may change
    /// availability, so recheck both lists before accepting the pick.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn pair_drawn_in<'a, const RESTS: bool>(
        engine: &Engine,
        facts: &RequestFacts<'_>,
        cx: &Constraints<'_>,
        [prefills, decodes]: [(&Self, DrawnWorkers<'_>); 2],
        refused_places: impl FnOnce() -> (Option<&'a dyn RefusedPlaces>, Option<&'a dyn RefusedPlaces>),
        rows: [&mut Vec<Candidate>; 2],
        (scratch, room): (&mut Scratch, &mut Decision),
    ) -> Result<(), PairFallback> {
        let (prefills, (prefill_workers, prefill_live, prefill_stamp)) = prefills;
        let (decodes, (decode_workers, decode_live, decode_stamp)) = decodes;
        if prefills.has_ranks() || decodes.has_ranks() {
            return Err(PairFallback::NoRetry);
        }
        let unsaid = prefills.facts(prefill_live, false);
        let sizes = [prefills.len(), decodes.len()];
        let Some(drawn) = engine.pair_drawn_for::<RESTS>(facts, &unsaid, sizes, cx) else {
            return Err(PairFallback::NoRetry);
        };
        let stand = || {
            let word = published_word();
            prefills.stands(prefill_workers, word) && decodes.stands(decode_workers, word)
        };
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
        // Check eligibility (ranks, binding, availability) first to avoid stale reads on fallback.
        // Ask the host once per drawn place. Only that side's filters can veto it.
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

    /// Answer an all-overloaded pair refusal in O(1) from both lists' cached
    /// published routing summaries, without writing any records or calling gates.
    #[cfg(feature = "in-process")]
    #[cold]
    #[inline(never)]
    pub(crate) fn decide_pair_overloaded_shed(
        engine: &Engine,
        facts: &RequestFacts<'_>,
        cx: &Constraints<'_>,
        classes: &PartnerClasses,
        [prefills, decodes]: [SideState<'_>; 2],
        (scratch, room): (&mut Scratch, &mut Decision),
    ) -> bool {
        let (prefills, prefill_workers, prefill_live) = prefills;
        let (decodes, decode_workers, decode_live) = decodes;
        if prefill_live.verdicts.is_some()
            || decode_live.verdicts.is_some()
            || prefills.is_empty()
            || decodes.is_empty()
            || !classes.one_pair_over(prefills.len(), decodes.len())
        {
            return false;
        }
        let word = published_word();
        let prefill_state = prefills.standing_state(prefill_workers, word);
        let decode_state = decodes.standing_state(decode_workers, word);
        let prefills_overloaded = prefill_state == Self::STAND_ALL_OVERLOADED;
        let prefills_have_available =
            prefill_state & (Self::STAND_ALL_AVAILABLE | Self::STAND_ANY_AVAILABLE) != 0;
        let decodes_overloaded = decode_state == Self::STAND_ALL_OVERLOADED;
        if !prefills_overloaded && !(prefills_have_available && decodes_overloaded) {
            return false;
        }
        engine.decide_pair_overloaded_shed(
            facts,
            cx,
            prefills.generation,
            prefills_overloaded,
            prefills_have_available,
            decodes_overloaded,
            scratch,
            room,
        )
    }
}
