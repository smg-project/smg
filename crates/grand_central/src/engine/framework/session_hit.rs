//! Session-hit resolution inside the engine's decision path.
//!
//! Built-in `session-affinity` resolves its winning pin directly over surviving `kept`
//! indices with no candidate copy. Non-stock stage tables and scoped plugins stamp a
//! reused scratch copy of `candidates` so any host or plugin stage reads `Candidate::session_hit`.

use std::{mem, slice};

use super::{
    classed, places, reports_stand, run_ranked, run_whole_for_caller, vision_fits, AllVetoed,
    Buffers, Engine, Filter, Opened, Plan, Profile, Scorer as _, Scratch, SessionsFound, Set,
    TieBand, DRAW_FROM,
};
use crate::{
    engine::{
        decision::Decision,
        sticky_sessions::SessionPins,
        view::{Candidate, Constraints, Phase, PoolFacts, RequestFacts, WorkerId},
    },
    stages::{filters::RowTests, scorers::SessionAffinity},
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum SessionHitMode {
    #[default]
    None,
    StockAffinity,
    Rows,
}

#[derive(Debug, Default)]
pub(super) struct SessionHitBuf {
    pins: SessionPins,
    stamped: Vec<Candidate>,
}

/// First surviving index in `kept` matching `pins[0]`, or `pins[1]` if none.
pub(super) fn first_surviving_pin(
    pins: SessionPins,
    candidates: &[Candidate],
    kept: &[u32],
) -> Option<u32> {
    let [first, second] = pins;
    let mut failover = None;
    for &i in kept {
        let id = candidates[i as usize].id;
        if first != WorkerId(0) && id == first {
            return Some(i);
        }
        if failover.is_none() && second != WorkerId(0) && id == second {
            failover = Some(i);
        }
    }
    failover
}

#[inline(always)]
pub(super) fn score_session_affinity(
    winner: Option<u32>,
    asked: &[u32],
    out: &mut [f32],
) -> TieBand {
    for (slot, &i) in out.iter_mut().zip(asked) {
        *slot = if Some(i) == winner { 1.0 } else { 0.0 };
    }
    TieBand::NORMALIZED
}

impl Buffers {
    #[inline(always)]
    pub(super) const fn has_session_hit(&self) -> bool {
        !matches!(self.session_hit_mode, SessionHitMode::None)
    }

    #[inline(always)]
    pub(super) const fn stamps_session_hit_rows(&self) -> bool {
        matches!(self.session_hit_mode, SessionHitMode::Rows)
    }

    #[inline(always)]
    pub(super) fn stamped_rows(&self) -> &[Candidate] {
        self.session_hit_buf
            .as_deref()
            .map_or(&[], |buf| buf.stamped.as_slice())
    }

    pub(super) fn session_hit_pins(&self) -> SessionPins {
        if !self.has_session_hit() {
            return [WorkerId(0); 2];
        }
        self.session_hit_buf
            .as_deref()
            .map_or([WorkerId(0); 2], |buf| buf.pins)
    }

    fn arm_session_hit(&mut self, mode: SessionHitMode, pins: SessionPins) {
        self.session_hit_mode = mode;
        if mode != SessionHitMode::None {
            self.session_hit_buf
                .get_or_insert_with(|| Box::new(SessionHitBuf::default()))
                .pins = pins;
        }
    }

    /// Runs `pass` over a reused copy of `candidates` with `winner`'s `session_hit` set,
    /// clearing it on return and dropping the copy on unwind.
    #[cold]
    #[inline(never)]
    pub(super) fn with_stamped<R>(
        &mut self,
        winner: Option<u32>,
        candidates: &[Candidate],
        pass: impl FnOnce(&mut Self, &[Candidate]) -> R,
    ) -> R {
        let Some(place) = winner else {
            return pass(self, candidates);
        };
        if candidates
            .get(place as usize)
            .is_none_or(|row| row.session_hit)
        {
            return pass(self, candidates);
        }
        let mut rows = self
            .session_hit_buf
            .as_deref_mut()
            .map_or_else(Vec::new, |buf| mem::take(&mut buf.stamped));
        rows.clear();
        rows.extend_from_slice(candidates);
        rows[place as usize].session_hit = true;
        let answer = pass(self, &rows);
        rows[place as usize].session_hit = false;
        if let Some(buf) = self.session_hit_buf.as_deref_mut() {
            buf.stamped = rows;
        }
        answer
    }

    #[cold]
    #[inline(never)]
    pub(super) fn narrow_and_combine_with_hit(
        &mut self,
        profile: &Profile,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
    ) -> (usize, usize, TieBand, bool) {
        let winner = first_surviving_pin(self.session_hit_pins(), candidates, &self.kept);
        let stamp = (self.session_hit_mode == SessionHitMode::Rows)
            .then_some(winner)
            .flatten()
            .filter(|&place| {
                candidates
                    .get(place as usize)
                    .is_some_and(|row| !row.session_hit)
            });
        if let Some(place) = stamp {
            let mut rows = self
                .session_hit_buf
                .as_deref_mut()
                .map_or_else(Vec::new, |buf| mem::take(&mut buf.stamped));
            rows.clear();
            rows.extend_from_slice(candidates);
            rows[place as usize].session_hit = true;
            let (compared, alternates) = self.narrow(&*profile.picker, facts, &rows);
            let band = self.combine_compared::<false>(profile, facts, &rows, compared, None);
            self.session_hit_buf
                .get_or_insert_with(|| Box::new(SessionHitBuf::default()))
                .stamped = rows;
            return (compared, alternates, band, true);
        }
        let (compared, alternates) = self.narrow(&*profile.picker, facts, candidates);
        let band = match self.session_hit_mode {
            SessionHitMode::StockAffinity => {
                self.combine_compared::<true>(profile, facts, candidates, compared, winner)
            }
            SessionHitMode::None | SessionHitMode::Rows => {
                self.combine_compared::<false>(profile, facts, candidates, compared, None)
            }
        };
        (compared, alternates, band, false)
    }

    #[cold]
    #[inline(never)]
    pub(super) fn combine_with_session_hit(
        &mut self,
        profile: &Profile,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
    ) {
        let winner = first_surviving_pin(self.session_hit_pins(), candidates, &self.kept);
        match self.session_hit_mode {
            SessionHitMode::None => {
                self.combine(profile, facts, candidates);
            }
            SessionHitMode::StockAffinity => {
                let len = self.kept.len();
                self.combine_compared::<true>(profile, facts, candidates, len, winner);
            }
            SessionHitMode::Rows => {
                self.with_stamped(winner, candidates, |buf, rows| {
                    buf.combine(profile, facts, rows);
                });
            }
        }
    }

    #[inline(always)]
    #[expect(
        clippy::borrowed_box,
        reason = "RowTests::of expects &[Box<dyn Filter>]"
    )]
    pub(super) fn retain_filter<const SOFT: bool>(
        &mut self,
        filter: &Box<dyn Filter>,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        cx: &Constraints<'_>,
        folded: bool,
    ) {
        if self.stamps_session_hit_rows()
            && !folded
            && filter.scope().is_none()
            && RowTests::of(slice::from_ref(filter)).is_none()
        {
            let winner = first_surviving_pin(self.session_hit_pins(), candidates, &self.kept);
            self.with_stamped(winner, candidates, |buf, rows| {
                if SOFT {
                    buf.retain_soft(filter, facts, rows, cx);
                } else {
                    buf.retain_by(&**filter, facts, rows, cx);
                }
            });
            return;
        }
        if SOFT {
            self.retain_soft(filter, facts, candidates, cx);
        } else {
            self.retain_by(&**filter, facts, candidates, cx);
        }
    }
}

/// Opens a scoped profile's plugin views, stamping `Candidate::session_hit` on the first pin
/// surviving native filters when `buf` carries active pins.
#[cold]
#[inline(never)]
pub(super) fn open_with_session_hit<'a>(
    profile: &'a Profile,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    set: Set<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
) -> Opened<'a> {
    let pins = buf.session_hit_pins();
    if pins == [WorkerId(0); 2] {
        return profile.open(facts, set.candidates, pool);
    }
    let winner = native_surviving_pin(profile, facts, cx, set, pins, buf);
    buf.with_stamped(winner, set.candidates, |_, rows| {
        profile.open(facts, rows, pool)
    })
}

fn native_surviving_pin(
    profile: &Profile,
    facts: &RequestFacts<'_>,
    cx: &Constraints<'_>,
    set: Set<'_>,
    pins: SessionPins,
    buf: &mut Buffers,
) -> Option<u32> {
    let candidates = set.candidates;
    let mut active_facts = *facts;
    let mut active_cx = *cx;
    loop {
        buf.keep_none();
        if places::stated(&active_cx) {
            buf.open(candidates.len(), &active_cx);
        } else {
            buf.keep_rows(0..candidates.len() as u32);
        }
        if let Some(classes) = set.class {
            buf.retain(|i| classed(classes, candidates[i as usize].pair_class));
            if places::stated(&active_cx) {
                if let Some(number) = active_cx.target_worker {
                    let counted = active_cx.counted.then_some((candidates, classes));
                    if !buf.name_row(number, counted) {
                        return None;
                    }
                }
            }
        }
        if let Some(partnered) = set.partnered {
            buf.retain(|i| classed(partnered, candidates[i as usize].pair_class));
        }
        if set.encode {
            buf.retain(|i| candidates[i as usize].ec_compatible);
            buf.retain(|i| vision_fits(&active_facts, &candidates[i as usize]));
        }
        if buf.is_empty() {
            return None;
        }
        for hard in profile
            .filters
            .iter()
            .filter(|f| !f.soft() && f.scope().is_none())
        {
            buf.retain_by(&**hard, &active_facts, candidates, &active_cx);
            if buf.is_empty() {
                break;
            }
        }
        if !buf.is_empty() {
            break;
        }
        if set.vetoed == AllVetoed::Steer && !active_cx.overload_lifted {
            active_cx.overload_lifted = true;
            active_facts.tried = &[];
            continue;
        }
        return None;
    }
    for soft in profile
        .filters
        .iter()
        .filter(|f| f.soft() && f.scope().is_none())
    {
        buf.retain_soft(soft, &active_facts, candidates, &active_cx);
    }
    first_surviving_pin(pins, candidates, &buf.kept)
}

#[cold]
#[inline(never)]
pub(super) fn run_stamped_rows(
    engine: &Engine,
    index: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    set: Set<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
) -> Decision {
    if engine.marks[usize::from(index)].ranked()
        && set.candidates.len() >= DRAW_FROM
        && reports_stand(engine, facts, pool, set.candidates, cx)
    {
        return run_ranked(engine, index, facts, pool, set, cx, buf);
    }
    run_whole_for_caller(engine, index, facts, pool, set, cx, buf)
}

impl Engine {
    #[cfg(all(test, feature = "in-process"))]
    #[inline(always)]
    pub(crate) const fn reads_session_hit(&self) -> bool {
        self.any_session_hit
    }

    pub(super) fn set_session_hit_modes(&mut self, stock_table: bool) {
        let modes: Box<[SessionHitMode]> = self
            .profiles
            .iter()
            .map(|profile| {
                if !stock_table || profile.scoped() {
                    SessionHitMode::Rows
                } else if profile
                    .scorers
                    .iter()
                    .any(|w| w.scorer.name() == SessionAffinity.name())
                {
                    SessionHitMode::StockAffinity
                } else {
                    SessionHitMode::None
                }
            })
            .collect();
        self.any_session_hit = modes.iter().any(|&mode| mode != SessionHitMode::None);
        self.session_hit_modes = modes;
    }

    #[inline(always)]
    pub(super) fn arm_session_hit(
        &self,
        index: u16,
        facts: &RequestFacts<'_>,
        found: Option<SessionsFound>,
        buf: &mut Buffers,
    ) {
        if (!facts.session_key.is_none() && self.any_session_hit) || buf.has_session_hit() {
            self.set_session_hit(index, facts, found, buf);
        }
    }

    #[cold]
    #[inline(never)]
    pub(super) fn set_session_hit(
        &self,
        index: u16,
        facts: &RequestFacts<'_>,
        found: Option<SessionsFound>,
        buf: &mut Buffers,
    ) {
        if !self.any_session_hit || facts.session_key.is_none() {
            buf.session_hit_mode = SessionHitMode::None;
            return;
        }
        let mode = self
            .session_hit_modes
            .get(usize::from(index))
            .copied()
            .unwrap_or(SessionHitMode::None);
        if mode == SessionHitMode::None {
            buf.session_hit_mode = SessionHitMode::None;
            return;
        }
        let key = facts.session();
        let pins = match found {
            Some(found) if found.is_of(key.get(), facts) => found.pins,
            _ if self.sessions.is_empty() => [WorkerId(0); 2],
            _ => self.sessions.pins_at(key, facts.now_micros),
        };
        if pins == [WorkerId(0); 2] {
            buf.session_hit_mode = SessionHitMode::None;
            return;
        }
        buf.arm_session_hit(mode, pins);
    }

    #[cold]
    #[inline(never)]
    pub(super) fn open_pair_scopes<'e>(
        &'e self,
        prefill: (u16, &'e Profile, bool, &RequestFacts<'_>, &[Candidate]),
        decode: (&'e Profile, bool, &RequestFacts<'_>, &[Candidate]),
        vetoed: AllVetoed,
        pool: &PoolFacts<'_>,
        (cx, decode_cx): (&Constraints<'_>, &Constraints<'_>),
        scratch: &mut Scratch,
    ) -> (Option<Opened<'e>>, Option<Opened<'e>>) {
        let (prefill_index, prefill_profile, prefill_shown, prefill_facts, prefills) = prefill;
        let (decode_profile, decode_shown, decode_facts, decodes) = decode;
        let prefill_opened = prefill_shown.then(|| {
            let lifted = self.weighing_lift(prefill_index, vetoed, cx);
            open_with_session_hit(
                prefill_profile,
                prefill_facts,
                pool,
                Set::side(prefills, None, None).ruled(vetoed),
                lifted.as_ref().unwrap_or(cx),
                &mut scratch.single,
            )
        });
        let decode_opened = decode_shown.then(|| {
            open_with_session_hit(
                decode_profile,
                decode_facts,
                pool,
                Set::side(decodes, None, None).ruled(vetoed),
                decode_cx,
                &mut scratch.decode,
            )
        });
        (prefill_opened, decode_opened)
    }

    #[cold]
    #[inline(never)]
    pub(super) fn set_single_session_hit(
        &self,
        plan: Plan,
        index: u16,
        facts: &RequestFacts<'_>,
        buf: &mut Buffers,
    ) {
        if matches!((plan, facts.phase), (Plan::Epd { .. }, Phase::Encode)) {
            buf.session_hit_mode = SessionHitMode::None;
        } else {
            self.set_session_hit(index, facts, None, buf);
        }
    }

    #[cold]
    #[inline(never)]
    pub(super) fn set_pair_session_hits(
        &self,
        (prefill_index, prefill_facts): (u16, &RequestFacts<'_>),
        (decode_index, decode_facts): (u16, &RequestFacts<'_>),
        scratch: &mut Scratch,
    ) {
        self.set_session_hit(prefill_index, prefill_facts, None, &mut scratch.single);
        self.set_session_hit(decode_index, decode_facts, None, &mut scratch.decode);
    }

    #[cfg(feature = "in-process")]
    #[cold]
    #[inline(never)]
    pub(super) fn defers_draw_for_session_hit(&self, index: u16, facts: &RequestFacts<'_>) -> bool {
        self.session_hit_modes.get(usize::from(index)) == Some(&SessionHitMode::Rows)
            && !self.sessions.is_empty()
            && self.sessions.pins_at(facts.session(), facts.now_micros) != [WorkerId(0); 2]
    }
}
