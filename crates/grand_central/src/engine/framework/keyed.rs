//! Keyed decisions read only rows named by the key, except a lone-first walk may probe up to
//! [`BESIDE`] neighbours for the veto; a partial view never refuses or sheds.

use std::cell::Cell;

use super::{
    places, shadow_index, slot, trace_ordered, vetoed, Engine, Entry, Filter, Marks, Plan, Profile,
    Scorer,
};
#[cfg(feature = "in-process")]
use super::{profile_index, PHASES};
#[cfg(feature = "in-process")]
use crate::engine::view::Phase;
use crate::{
    engine::{
        decision::{Decision, Pick, Targets, Trace, MAX_TARGETS},
        sticky_sessions::{SessionRule, SessionVerdict},
        view::{Candidate, Constraints, PoolFacts, RequestFacts, WorkerId},
    },
    policies::consistent_hashing::Ring,
    stages::{filters::NotOverloaded, pickers::target_of},
};

const BESIDE: u32 = MAX_TARGETS as u32 - 1;

/// Each row must match what a full decision would see at that place at the same
/// instant, including fixed fields, health and counts. Set `position` to the place.
pub trait PoolRows {
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The row at `place`; `None` past the pool's end.
    fn read(&self, place: u32) -> Option<Candidate>;

    /// Pins identify workers by id. Return `None` for a missing id. If any id is
    /// duplicated, return `None` for every id so the full decision handles pins.
    fn place_of(&self, id: WorkerId) -> Option<u32>;

    /// Spec generation for `Trace::generation`.
    fn generation(&self) -> u64;
}

impl Engine {
    #[inline]
    pub(crate) fn may_key(&self, facts: &RequestFacts<'_>) -> bool {
        self.keyed[slot(facts.phase)]
            && (!facts.session_key.is_none()
                || !facts.ring_positions.is_empty()
                || facts.client_key != 0)
    }

    /// Call the full decision on `None`, or directly if any worker is non-regular: a partial read
    /// cannot verify roles.
    pub fn decide_keyed<R: PoolRows>(
        &self,
        facts: &RequestFacts<'_>,
        rows: &R,
        cx: &Constraints<'_>,
    ) -> Option<Decision> {
        self.decide_keyed_among(facts, rows, cx, |_, _| None, true, || false)
    }

    pub(crate) fn decide_keyed_among<'a, R: PoolRows>(
        &self,
        facts: &RequestFacts<'_>,
        rows: &R,
        cx: &Constraints<'_>,
        own_ring: impl FnOnce((u16, usize), &dyn Scorer) -> Option<&'a Ring>,
        regular: bool,
        first_alone: impl FnOnce() -> bool,
    ) -> Option<Decision> {
        if !self.keyed[slot(facts.phase)] {
            return None;
        }
        let (entry, index, profile) = self.resolve_of(facts, facts.phase)?;
        let Entry {
            binding,
            holders_by: _,
            sides: _,
            glob: _,
            covered: _,
            placing,
            vetoed,
            sides_placed: _,
            #[cfg(feature = "in-process")]
                pair_drawn: _,
            override_allowed: _,
            labels: _,
            #[cfg(feature = "in-process")]
                stands: _,
            canary: _,
        } = entry;
        // Keep these eligibility gates in step with `decide_pin_among`.
        if binding.plan != Plan::Single {
            return None;
        }
        if !facts.affinity.is_empty() {
            return None;
        }
        let shadow = shadow_index(binding, facts.phase);
        let at = usize::from(index);
        let marks = self.marks[at];
        if shadow.is_some() || marks.scoped() {
            return None;
        }
        // The full pass starts with these places. A lookup by id could bypass them.
        if places::stated(cx) {
            return None;
        }
        if let Some(rule) = &binding.sessions {
            if !facts.session_key.is_none() {
                return self.follow_pin(index, rule, facts, rows, cx);
            }
        }
        let drawn = Marks::DRAWS_FIRST | Marks::JOINED | Marks::EVERY_HOLDER | Marks::ENGINES;
        let draws = marks.first() & drawn != 0;
        let unplaced = facts.ring.is_none() || facts.ring_positions.is_empty();
        if marks.by_assignment() || !marks.owns() || draws {
            return None;
        }
        let ring = if unplaced {
            let stage = (facts.ring_key() != 0)
                .then(|| profile.scorers.first())
                .flatten()
                .filter(|w| w.scorer.places_by_key_text())?;
            Some(own_ring((index, self.profiles.len()), &*stage.scorer)?)
        } else {
            None
        };
        let kept =
            marks.keyed() && regular && vetoed::keeps_its_key(binding, *placing, *vetoed, facts);
        let p = (index, profile);
        match (ring, first_alone()) {
            (None, true) => self.walk_ring::<R, true, false>(p, facts, rows, cx, None, kept),
            (None, false) => self.walk_ring::<R, false, false>(p, facts, rows, cx, None, kept),
            (Some(r), true) => self.walk_ring::<R, true, true>(p, facts, rows, cx, Some(r), kept),
            (Some(r), false) => self.walk_ring::<R, false, true>(p, facts, rows, cx, Some(r), kept),
        }
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn pins_at(&self, phase: Phase) -> bool {
        self.keyed[slot(phase)] && !self.sessions.is_empty()
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn for_each_key_ring_profile(
        &self,
        model: &str,
        mut visit: impl FnMut((u16, usize), &dyn Scorer),
    ) {
        let drawn = Marks::DRAWS_FIRST | Marks::JOINED | Marks::EVERY_HOLDER | Marks::ENGINES;
        let profiles = self.profiles.len();
        let mut offer = |entry: &Entry, phase: Phase| {
            if entry.binding.plan != Plan::Single || shadow_index(&entry.binding, phase).is_some() {
                return;
            }
            let canary = entry.canary.as_ref().and_then(|c| match phase {
                Phase::Single | Phase::Prefill => Some(c.profile),
                Phase::Decode => Some(c.sides()[1]),
                Phase::Encode => c.encode,
            });
            for i in [profile_index(&entry.binding, phase), canary]
                .into_iter()
                .flatten()
            {
                let ok = self.marks.get(usize::from(i)).is_some_and(|m| {
                    !m.scoped() && m.owns() && m.key_place() && m.first() & drawn == 0
                });
                if ok {
                    if let Some(w) = self.profiles[usize::from(i)].scorers.first() {
                        visit((i, profiles), &*w.scorer);
                    }
                }
            }
        };
        for phase in PHASES.into_iter().filter(|&p| self.keyed[slot(p)]) {
            if self.matches_requests() {
                self.takers(model, phase).for_each(|(e, _)| offer(e, phase));
            } else if let Some(e) = self.first_taker(model, phase) {
                offer(e, phase);
            }
        }
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn decide_pin_among<R: PoolRows>(
        &self,
        facts: &RequestFacts<'_>,
        rows: &R,
        cx: &Constraints<'_>,
    ) -> Option<Decision> {
        // Keep eligibility gates in step with `decide_keyed_among`.
        if !self.keyed[slot(facts.phase)] || facts.session_key.is_none() {
            return None;
        }
        let (entry, index, _) = self.resolve_of(facts, facts.phase)?;
        let binding = &entry.binding;
        if binding.plan != Plan::Single || !facts.affinity.is_empty() {
            return None;
        }
        let shadow = shadow_index(binding, facts.phase);
        if shadow.is_some() || self.marks[usize::from(index)].scoped() || places::stated(cx) {
            return None;
        }
        let rule = binding.sessions.as_ref()?;
        self.follow_pin(index, rule, facts, rows, cx)
    }

    /// Pins are read under one lock, released before filtering; this can renew an unexpired key
    /// although no row survives, while the full pass renews only after one does.
    fn follow_pin<R: PoolRows>(
        &self,
        index: u16,
        rule: &SessionRule,
        facts: &RequestFacts<'_>,
        rows: &R,
        cx: &Constraints<'_>,
    ) -> Option<Decision> {
        debug_assert!(self.may_key(facts), "a pin is followed for a session key");
        let key = facts.session();
        let test = self.row_test_at(index, facts, cx)?;
        let pins = self.sessions.pins_renewed(key, facts.now_micros, rule);
        let pinned = pins
            .iter()
            .filter(|pin| **pin != WorkerId(0))
            .filter_map(|pin| rows.read(rows.place_of(*pin)?))
            .find(|row| test.keeps_pin(row))?;
        if Self::at_cap(rule, &pinned) {
            return None;
        }
        // A followed pin owes the same sweep as a full lookup after filtering.
        self.sessions.sweep_owed(facts.now_micros);
        let mut targets = Targets::new();
        targets.push(target_of(&pinned));
        targets.by_rule(rule.rule_placed);
        Some(Decision::Pick(Pick {
            targets,
            trace: trace(index, facts, rows.generation(), [(pinned.id, 1.0)]),
            session_verdict: SessionVerdict::Pinned,
        }))
    }

    fn walk_ring<R: PoolRows, const FIRST: bool, const OWN: bool>(
        &self,
        (index, profile): (u16, &Profile),
        facts: &RequestFacts<'_>,
        rows: &R,
        cx: &Constraints<'_>,
        ring: Option<&Ring>,
        kept: bool,
    ) -> Option<Decision> {
        debug_assert!(self.may_key(facts), "a ring is walked from a stated place");
        let weighted = profile.scorers.first()?;
        let stage = &weighted.scorer;
        // Use `sole_share` for bitwise agreement with the full pass's stock ring scores.
        let share = weighted.sole_share();
        let lifted = Constraints {
            overload_lifted: true,
            ..*cx
        };
        let test = self.row_test_at(index, facts, if kept { &lifted } else { cx })?;
        let mut targets = Targets::new();
        let mut steps = [(WorkerId(0), 0.0); MAX_TARGETS];
        let stands = Cell::new(false);
        let first_place = Cell::new(0);
        let mut keep = |place: u32| {
            let behind = FIRST && !targets.is_empty();
            if behind && (!kept || stands.get()) {
                return true;
            }
            let Some(row) = rows.read(place) else {
                return false;
            };
            if !test.keeps(&row) {
                return false;
            }
            let ok = NotOverloaded.keep(facts, &row, cx)
                && (!OWN || !behind || !stage.fences_worker(row.id));
            stands.set(stands.get() | ok);
            if behind {
                return true;
            }
            if let Some(step) = steps.get_mut(targets.len()) {
                let rank = targets.len() as f32 / MAX_TARGETS as f32;
                *step = (row.id, share * (1.0 - rank));
            }
            targets.push(target_of(&row));
            if FIRST {
                first_place.set(place);
            }
            true
        };
        let place_of = |id| rows.place_of(id);
        let most = if FIRST { 1 } else { MAX_TARGETS };
        let handed = if OWN {
            stage.own_by_place_in(facts, ring, rows.len(), most, &place_of, &mut keep)
        } else {
            stage.own_by_place_most(facts, rows.len(), most, &place_of, &mut keep)
        };
        if FIRST && kept && handed == 1 && !stands.get() {
            let (len, first) = (rows.len() as u32, first_place.get());
            for step in 1..len.min(BESIDE + 1) {
                keep((first + step) % len);
                if stands.get() {
                    break;
                }
            }
        }
        // A keyed pick carries no lifted-veto mark: with the veto lifted, a row the veto keeps
        // must stand, else the full pass decides the mark.
        let named = targets.len();
        let stands = stands.get();
        if handed == 0 || named == 0 || (handed != named && !FIRST) || (kept && !stands) {
            return None;
        }
        Some(Decision::Pick(Pick {
            targets,
            trace: trace(
                index,
                facts,
                rows.generation(),
                steps.into_iter().take(named),
            ),
            session_verdict: SessionVerdict::None,
        }))
    }
}

fn trace(
    profile: u16,
    facts: &RequestFacts<'_>,
    generation: u64,
    best: impl IntoIterator<Item = (WorkerId, f32)>,
) -> Trace {
    let pool = PoolFacts {
        generation,
        ..PoolFacts::default()
    };
    trace_ordered(profile, facts, &pool, best)
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/framework/keyed/tests.rs"]
mod tests;
