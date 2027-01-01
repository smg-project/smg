use std::sync::{atomic::Ordering, Arc};

use smg_worker::identity::basic::Worker;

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

    /// A false result leaves the whole pass unchanged and writes no shared state.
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

    /// The caller must check classes via [`Self::pair_drawn_now`] and rule out constraints beyond
    /// the two lists; read the decision only on success.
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
        let [(p, (w, prefill_live, ..)), _] = &lists;
        let ul = prefill_live.unread_loads(p);
        let uh = ul.and_then(|l| Live::unread_hold::<true>((engine, p, w), l, facts));
        let pv = ul.zip(uh.as_ref()).map(|(l, h)| h.kv(p, w, l, facts));
        let pf = pv.as_ref().map(|kv| kv.on(facts));
        let facts = pf.as_ref().unwrap_or(facts);
        if prefill_live.rest {
            Self::pair_drawn_in::<true>(engine, facts, cx, lists, refused_places, rows, output)
        } else {
            Self::pair_drawn_in::<false>(engine, facts, cx, lists, refused_places, rows, output)
        }
    }

    /// The host call may change availability, so recheck both lists before accepting the pick.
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
        let stand = || prefills.both_stand(decodes);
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
                Singly::standing(prefills, prefill_workers, prefill_live),
                Singly::standing(decodes, decode_workers, decode_live),
            )
        };
        let mut fallback = PairFallback::NoRetry;
        let prefill_fast = prefill_singly.fast_pair_parts::<RESTS>();
        let decode_fast = decode_singly.fast_pair_parts::<RESTS>();
        let decided = if let (Some((pt, po)), Some((dt, do_))) = (prefill_fast, decode_fast) {
            let (prefill_singly, decode_singly) = (&prefill_singly, &decode_singly);
            let mut write_prefill = move |fixed: &Candidate, row: &mut Candidate| {
                prefill_singly.write_fast_pair::<RESTS>(pt, po, fixed, row);
                prefill_stamp(row);
            };
            let mut write_decode = move |fixed: &Candidate, row: &mut Candidate| {
                decode_singly.write_fast_pair::<RESTS>(dt, do_, fixed, row);
                decode_stamp(row);
            };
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
                refused_places,
                cx,
                scratch,
                room,
                &mut fallback,
            )
        } else {
            let mut write_prefill = |fixed: &Candidate, row: &mut Candidate| {
                prefill_singly.write_as::<RESTS>(fixed, row);
                prefill_stamp(row);
            };
            let mut write_decode = |fixed: &Candidate, row: &mut Candidate| {
                decode_singly.write_as::<RESTS>(fixed, row);
                decode_stamp(row);
            };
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
                refused_places,
                cx,
                scratch,
                room,
                &mut fallback,
            )
        };
        if !decided {
            return Err(fallback);
        }
        if stand() {
            Ok(())
        } else if fallback.retried() {
            Err(PairFallback::Retried)
        } else {
            Err(PairFallback::NoRetry)
        }
    }
}
