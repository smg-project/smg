//! Keyed decisions read rows on demand through [`PoolRows`]. Only rows named by the
//! key are read, with one exception. When a walk for the first target alone keeps
//! an overloaded owner, it may probe up to [`BESIDE`] neighbours for the veto verdict.
//! A partial view can yield a pick or defer to the whole decision, never refuse or shed.

use std::cell::Cell;

use super::{
    places, shadow_index, slot, trace_ordered, vetoed, Engine, Entry, Filter, Marks, Plan, Profile,
};
#[cfg(feature = "in-process")]
use crate::engine::view::Phase;
use crate::{
    engine::{
        decision::{Decision, Pick, Targets, Trace, MAX_TARGETS},
        sticky_sessions::{SessionRule, SessionVerdict},
        view::{Candidate, Constraints, PoolFacts, RequestFacts, WorkerId},
    },
    stages::{filters::NotOverloaded, pickers::target_of},
};

/// Bound extra overload checks by the maximum number of alternates in a full walk.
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

    /// Spec generation for [`Trace::generation`].
    fn generation(&self) -> u64;
}

impl Engine {
    /// Check before costly setup for [`Self::decide_keyed_among`]. The phase needs
    /// a binding under the `single` plan that can pin or walk. A pin needs a session
    /// key and a walk needs a ring position.
    #[inline]
    pub(crate) fn may_key(&self, facts: &RequestFacts<'_>) -> bool {
        self.keyed[slot(facts.phase)]
            && (!facts.session_key.is_none() || !facts.ring_positions.is_empty())
    }

    /// Try a single-plan pick with the same targets, order, session verdict and lifted
    /// veto mark as [`Self::decide`]. The trace omits survivor counts. Call the full decision
    /// on `None` or directly if any worker is non-regular. A partial read cannot verify roles.
    ///
    /// A session key under a sessions rule never takes the ring here. Follow the first
    /// pin that passes all filters (one row per resolved pin). If none passes or that
    /// pin is at its cap, defer so the full decision can claim the key or try another worker.
    /// For other keys, a sole scorer that places requests itself needs the caller's ring
    /// and a starting position to walk it, owner first. A steering binding lifts the overload
    /// veto for a session key on a plain ring set to keep its owner. Defer if no row read
    /// passes all filters with the veto in force.
    ///
    /// # Invariants
    /// - Shadows, scopes, affinity columns, restrictions to places and filters that need
    ///   the pool require the full decision. Assignment pickers and draws preclude a walk.
    /// - A scorer that runs out returns no pick. With rows untested, the stock walk defers
    ///   at eight refusals or if the ring ends short of four targets.
    /// - Picks state no holding. Hosts that supply holders to scorers and record prompt
    ///   destinations do both around the full decision.
    /// - Pins bypass scoring. Apply `rule_placed` to stage notification and prompt recording
    ///   as for a full pick. An untold pin bypasses both, like the gateway's sticky map.
    /// - A pin lookup renews an unexpired pinned key's idle time even on fallback. The
    ///   lookup leaves other keys untouched.
    pub fn decide_keyed<R: PoolRows>(
        &self,
        facts: &RequestFacts<'_>,
        rows: &R,
        cx: &Constraints<'_>,
    ) -> Option<Decision> {
        self.decide_keyed_among(facts, rows, cx, true, || false)
    }

    /// [`Self::decide_keyed`] with explicit pool roles. Set `regular` only if all workers
    /// are regular. Otherwise ring walks retain the overload veto.
    ///
    /// Only a ring walk asks `first_alone`. Return true only for a caller that reads
    /// the first target alone. The walk then returns at most that target. A followed
    /// pin gives one target either way.
    pub(crate) fn decide_keyed_among<R: PoolRows>(
        &self,
        facts: &RequestFacts<'_>,
        rows: &R,
        cx: &Constraints<'_>,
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
        // The full decision rejects a wrong-length column. Keep this test after
        // binding resolution to avoid folding it into the phase check on every request.
        if !facts.affinity.is_empty() {
            return None;
        }
        let shadow = shadow_index(binding, facts.phase);
        let at = usize::from(index);
        let marks = self.marks[at];
        // A shadow needs the live decision's rows and a scope opens over them.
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
        if marks.by_assignment() || !marks.owns() || draws || unplaced {
            return None;
        }
        let kept =
            marks.keyed() && regular && vetoed::keeps_its_key(binding, *placing, *vetoed, facts);
        if first_alone() {
            self.walk_ring::<R, true>((index, profile), facts, rows, cx, kept)
        } else {
            self.walk_ring::<R, false>((index, profile), facts, rows, cx, kept)
        }
    }

    /// Fast pre-check before trying the sticky-pin path: true when `phase` has a keyed
    /// single-plan binding (including ring walkers) and the engine holds live session pins.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn pins_at(&self, phase: Phase) -> bool {
        self.keyed[slot(phase)] && !self.sessions.is_empty()
    }

    /// Try only the indexed sticky-pin path ([`Self::follow_pin`]), never a ring walk.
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

    /// While any row passes all filters, no soft filter steps aside, so pin order
    /// gives the same first surviving pin as the full pass. Read pins once under one
    /// lock and release it before filtering. This can renew an unexpired pinned key
    /// even if filters leave no survivors. The full pass renews only after a row survives.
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
            .find(|row| test.keeps(row))?;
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

    /// The scorer bounds the walk (at most 11 rows for the stock ring). With `kept`,
    /// filter with the overload veto lifted. Any surviving row that passes the original
    /// veto proves the pool had a candidate without the lift, so the pick needs no mark.
    /// Without that evidence, defer to the full pass to decide whether to mark the pick.
    fn walk_ring<R: PoolRows, const FIRST: bool>(
        &self,
        (index, profile): (u16, &Profile),
        facts: &RequestFacts<'_>,
        rows: &R,
        cx: &Constraints<'_>,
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
            // Under `FIRST` a scorer may walk past the first target. Count later places
            // as kept unread unless we still need evidence that the veto left a row.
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
            stands.set(stands.get() | NotOverloaded.keep(facts, &row, cx));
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
        let handed = stage.own_by_place_most(facts, rows.len(), most, &place_of, &mut keep);
        // For `FIRST` the plain ring that keeps a key stops at one target. Probe the
        // pool in wrapping order for the veto alone, without a second walk. Count each
        // neighbour once here, including refusals and places the walk already rejected.
        if FIRST && kept && handed == 1 && !stands.get() {
            let (len, first) = (rows.len() as u32, first_place.get());
            for step in 1..len.min(BESIDE + 1) {
                keep((first + step) % len);
                if stands.get() {
                    break;
                }
            }
        }
        // Only `FIRST` permits a count mismatch. Neither mode accepts an empty pick.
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

/// Pass scores best first to [`trace_ordered`]. Generation is the only pool fact used.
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
