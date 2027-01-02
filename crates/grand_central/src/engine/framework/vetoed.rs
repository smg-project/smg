//! The all-vetoed rule: what a decision does when every usable worker of a
//! pool is over its thresholds, so the overload veto leaves it nobody. The
//! binding says ([`AllVetoed`]): the profile places the request among those
//! workers, or it is shed. [`emptied`] holds the rule; the filter half asks it where a
//! hard filter leaves a pass nobody, so a pass that keeps a worker runs none of it.
//!
//! The liveness veto is the second soft veto, lifted last: a pool whose every
//! usable worker is doubted, or over its thresholds too, also goes to the fewest
//! requests in flight; a doubt is not an outage. The trace says which veto was lifted.
//!
//! - A pair's decode side is put to the rule over its own rows ([`Set::ruled`]),
//!   its prefill side to none; a pair's first decision asks the rule for the overload
//!   veto alone. If the prefill filters leave nobody, [`paired`] tries both sides together.
//! - Where the binding steers, a keyed request under a profile that places by session key is
//!   decided with the veto lifted ([`Engine::keep`]; when: [`keeps_its_key`]), so the key keeps
//!   its worker over its thresholds; under a sessions rule its pin is asked first, unlifted.
//! - Where the binding steers, a pair's prefill profile one of whose scorers
//!   weighs load against affinity ([`Scorer::balances_load_against_affinity`])
//!   runs with the veto lifted ([`Engine::weighing_lift`]).
//!
//! Such a lifted pick carries [`LiftedVeto::Overload`], as the rule's own pick
//! does, only where the veto as it stands leaves the pool nobody
//! ([`all_vetoed`]); a host counts them all from that one mark.
//!
//! [`Scorer::balances_load_against_affinity`]: super::Scorer::balances_load_against_affinity

use std::{any::Any, cell::Cell};

#[cfg(feature = "in-process")]
use super::pair;
use super::{
    classed, engines::run_owned, filter, fold_survivors, leads, places, reason_of, run_single,
    score_and_pick, score_survivors, shed, single_emptied, trace_of, Assignment, Binding, Buffers,
    ClassBits, Engine, Filter, PairSide, PairTable, Picker, Plan, Planned, Profile, Scratch,
    SessionRule, Set, PARTNERED,
};
use crate::{
    engine::{
        decision::{Decision, LiftedVeto, Pick, Survivors, Targets, Trace, PARTNERS},
        masks::AscendingMask,
        sticky_sessions::SessionVerdict,
        view::{Candidate, Constraints, Health, PoolFacts, RequestFacts, Role, WorkerId},
    },
    stages::{
        filters::{HasCapacity, HasCapacityLimits, Healthy, NotOverloaded, NotTried},
        pickers::Best,
        scorers::LeastRequests,
    },
};

/// What a binding does when the overload veto refuses every usable worker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum AllVetoed {
    /// The default: refusing a fleet over on every worker would turn a load signal into an outage.
    #[default]
    Steer,
    /// The request is shed as saturated. It covers the overload veto alone: a doubted
    /// worker under its thresholds still takes a request no other worker can.
    Shed,
    /// Unasked is a set's word, never a binding's.
    Unasked,
}

impl Engine {
    #[cfg(feature = "in-process")]
    pub(crate) fn inherit_overload_rules(&mut self, source: &Self) {
        for (variant, live) in self.bindings.iter_mut().zip(&source.bindings) {
            variant.vetoed = live.vetoed;
        }
        for (variant, live) in self.shadow_rules.iter_mut().zip(&source.shadow_rules) {
            variant.1 = live.1;
        }
    }

    pub(crate) fn set_overload_refusal(&mut self, at: usize, live: bool, shadow: bool) {
        let rule = |shed| {
            if shed {
                AllVetoed::Shed
            } else {
                AllVetoed::Steer
            }
        };
        let entry = self.bindings.get_mut(at);
        debug_assert!(entry.is_some(), "binding {at} is not built");
        if let Some(entry) = entry {
            entry.vetoed = rule(live);
        }
        if let Some((_, vetoed)) = self.shadow_rules.get_mut(at) {
            *vetoed = rule(shadow);
        }
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn overload_refusals(&self, at: usize) -> [bool; 2] {
        let live = self.bindings.get(at).map(|binding| binding.vetoed);
        let shadow = self.shadow_rules.get(at).map(|(_, rule)| *rule);
        [live, shadow].map(|rule| rule == Some(AllVetoed::Shed))
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn overload_pools(&self, facts: &RequestFacts<'_>, canary: Option<bool>) -> u8 {
        let entry = self
            .resolve_placed_of(facts, facts.phase)
            .map(|(_, e, ..)| e)
            .or_else(|| canary.and_then(|_| self.pair_first_taker(facts.model)));
        let Some(e) = entry.filter(|e| e.vetoed == AllVetoed::Steer) else {
            return 0;
        };
        let taken = e
            .canary
            .as_ref()
            .filter(|c| canary.unwrap_or_else(|| c.takes(facts)));
        let ok = |f: &dyn Filter| !is_limits(f) && tests_veto(f.name(), NotOverloaded.name());
        let has = |i| self.planned_at(i).hard_filters().any(ok);
        let b = &e.binding;
        match b.plan {
            Plan::Single => u8::from(has(taken.map_or(b.profile, |c| c.profile))),
            Plan::PdPair => {
                let [p, d] = taken.map_or_else(|| super::live_sides(b), super::Canary::sides);
                u8::from(has(p)) | (u8::from(has(d)) << 1)
            }
            Plan::Epd { encode } => {
                let [p, d] = taken.map_or_else(|| super::live_sides(b), super::Canary::sides);
                let enc = taken.and_then(|c| c.encode).unwrap_or(encode);
                u8::from(has(p)) | (u8::from(has(d)) << 1) | (u8::from(has(enc)) << 2)
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn shed_when_all_vetoed(&mut self, at: usize) {
        self.set_overload_refusal(at, true, true);
    }

    /// Only a lone ring without `prefix_tokens` or `bounded_load` under bare `best` allows it; a
    /// missing index is a validator bug.
    pub(crate) fn places_by_key(&mut self, at: usize) {
        let marks = self.marks.get_mut(at);
        debug_assert!(marks.is_some(), "profile {at} is not built");
        if let Some(marks) = marks {
            *marks = marks.with_key();
        }
    }

    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "the profile run's inputs, as run_profile takes them"
    )]
    pub(super) fn keep<const KEEPS: bool>(
        &self,
        profile: &Profile,
        index: u16,
        rule: Option<&SessionRule>,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        set: Set<'_>,
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        if let Some(rule) = rule {
            return self.decide_session::<true, KEEPS>(
                profile,
                index,
                rule,
                Assignment::Delegate,
                facts,
                pool,
                set,
                cx,
                scratch,
            );
        }
        let lifted = Constraints {
            overload_lifted: true,
            ..*cx
        };
        let buf = &mut scratch.single;
        buf.no_lift();
        let walked = if self.marks[usize::from(index)].owns() {
            run_owned(self, index, facts, pool, set.candidates, &lifted, buf)
        } else {
            None
        };
        let profile = self.planned_at(index);
        let mut decision = match walked {
            Some(decision) => decision,
            None => run_single(profile, index, facts, pool, set, &lifted, buf),
        };
        if let Decision::Pick(pick) = &mut decision {
            // A pick of the rule's own carries its mark already, read from
            // `buf`: read through the pick, it would have the decision built aside and copied.
            if buf.lifted == LiftedVeto::None && all_vetoed(profile, facts, set, cx, buf) {
                pick.trace.lifted = LiftedVeto::Overload;
            }
        }
        decision
    }
}

pub(super) fn keeps_its_key(
    binding: &Binding,
    placing: Assignment,
    rule: AllVetoed,
    facts: &RequestFacts<'_>,
) -> bool {
    rule == AllVetoed::Steer
        && binding.plan == Plan::Single
        && !facts.session_key.is_none()
        && match &binding.sessions {
            None => true,
            Some(sessions) => {
                placing == Assignment::Delegate
                    && (sessions.inflight_cap == 0 || facts.session_counted)
            }
        }
}

/// A key keeps its worker over the overload veto among regular workers alone, as the gateway's own
/// placement lifts the veto for a key.
pub(super) fn regular(candidates: &[Candidate], cx: &Constraints<'_>) -> bool {
    places::rows(candidates, cx).all(|row| row.role == Role::Single)
}

pub(super) fn lifted(
    profile: Planned<'_>,
    index: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    set: Set<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
) -> Option<Decision> {
    let lifted = Constraints {
        overload_lifted: true,
        ..*cx
    };
    if fold_survivors(facts, set, &lifted, buf) {
        return None;
    }
    let emptied_by = filter(profile, facts, &lifted, buf, set)?;
    if !buf.is_empty() {
        return Some(steered(None, index, facts, pool, set.candidates, buf, None));
    }
    Some(single_emptied(
        profile,
        index,
        facts,
        pool,
        set.candidates,
        emptied_by,
        buf,
        None,
    ))
}

/// With every survivor over, this reruns the filters with the veto standing and overwrites `buf`;
/// the caller reads nothing of it afterwards.
pub(super) fn all_vetoed(
    profile: Planned<'_>,
    facts: &RequestFacts<'_>,
    set: Set<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
) -> bool {
    let candidates = set.candidates;
    let stands = |row: u32| overload_keeps_row(profile, facts, &candidates[row as usize], cx);
    !buf.any_kept(stands) && filter(profile, facts, cx, buf, set.shedding()).is_some()
}

fn tests_veto(stage: &str, veto: &str) -> bool {
    stage == veto || (veto == NotOverloaded.name() && stage == HasCapacity.name())
}

pub(super) fn is_limits(h: &dyn Filter) -> bool {
    (h as &dyn Any).is::<HasCapacityLimits>()
}

#[inline(always)]
pub(super) fn overload_keeps_row(
    p: Planned<'_>,
    f: &RequestFacts<'_>,
    r: &Candidate,
    cx: &Constraints<'_>,
) -> bool {
    if !p.has_capacity_limits() {
        return NotOverloaded.keep(f, r, cx);
    }
    p.hard_filters().all(|h| {
        if is_limits(h) {
            h.keep(f, r, cx)
        } else {
            !tests_veto(h.name(), NotOverloaded.name()) || NotOverloaded.keep(f, r, cx)
        }
    })
}

/// [`overload_keeps_row`] for a ring walk under a profile with limits. It is out of line and writes
/// `stands` itself, so the walk holds no value across this call: every row would pay for one.
#[inline(never)]
pub(super) fn stands_under_limits(
    p: Planned<'_>,
    f: &RequestFacts<'_>,
    r: &Candidate,
    cx: &Constraints<'_>,
    stands: &Cell<bool>,
) {
    stands.set(overload_keeps_row(p, f, r, cx));
}

#[inline(always)]
fn veto_ran(profile: Planned<'_>, veto: &str, emptied_by: &str) -> bool {
    let mut seen = false;
    for hard in profile.hard_filters() {
        seen |= tests_veto(hard.name(), veto);
        if hard.name() == emptied_by {
            return seen;
        }
    }
    false
}

#[inline(never)]
fn earlier_hard_keep(
    profile: Planned<'_>,
    until: &'static str,
    facts: &RequestFacts<'_>,
    row: &Candidate,
    cx: &Constraints<'_>,
) -> bool {
    profile
        .hard_filters()
        .take_while(|f| f.name() != until)
        .all(|f| f.keep(facts, row, cx))
}

/// The lifting passes set the retry's tried list aside, as the gateway's fallback does; not ready,
/// open breaker, draining or a host hold stay refused in every pass.
#[cold]
#[inline(never)]
pub(super) fn emptied(
    emptied_by: &'static str,
    profile: Planned<'_>,
    facts: &RequestFacts<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
    set: Set<'_>,
) -> &'static str {
    if let Some(classes) = set.partnered {
        if emptied_by == HasCapacity.name() && !cx.overload_lifted {
            // Limits answer only when asked, lifted and standing; the plain filter's answer is two
            // row bits.
            if profile.has_capacity_limits() {
                let lifted = lifted_cx(cx, true, false);
                for row in places::rows(set.candidates, cx) {
                    if classed(classes, row.pair_class)
                        && earlier_hard_keep(profile, emptied_by, facts, row, cx)
                        && profile.hard_filters().any(|h| {
                            h.name() == HasCapacity.name()
                                && h.keep(facts, row, &lifted)
                                && !h.keep(facts, row, cx)
                        })
                    {
                        return NotOverloaded.name();
                    }
                }
                return emptied_by;
            }
            for row in places::rows(set.candidates, cx) {
                if row.has_capacity
                    && row.health.overloaded
                    && classed(classes, row.pair_class)
                    && earlier_hard_keep(profile, emptied_by, facts, row, cx)
                {
                    return NotOverloaded.name();
                }
            }
        }
        return emptied_by;
    }
    let candidates = set.candidates;
    let steers = set.vetoed == AllVetoed::Steer;
    let lists = |name: &str| profile.filters.iter().any(|f| f.name() == name);
    let mut ended = emptied_by;
    if steers
        && veto_ran(profile, NotOverloaded.name(), emptied_by)
        && places::rows(candidates, cx).any(|row| !overload_keeps_row(profile, facts, row, cx))
    {
        let pass = lifted_cx(cx, true, false);
        // Under a profile that lists the tried filter its kept partners pass it all or none, so
        // `all` is `any`.
        let untried = |at: u32| NotTried.keep(facts, &candidates[at as usize], &pass);
        if set.class.is_some()
            && !facts.tried.is_empty()
            && filter(profile, facts, &pass, buf, set.shedding()).is_none()
            && (!lists(NotTried.name()) || buf.all_kept(untried))
        {
            buf.lift_overload();
            return emptied_by;
        }
        let whole = RequestFacts {
            tried: &[],
            ..*facts
        };
        match overload_pass(profile, &whole, &pass, buf, set.shedding()) {
            None => {
                buf.lift_overload();
                return emptied_by;
            }
            Some(stage) => ended = stage,
        }
    }
    let own = || {
        let mut held = AscendingMask::new(cx.held);
        places::rows(candidates, cx)
            .any(|row| doubted_alone(row.health) && !held.contains(row.position))
    };
    if set.vetoed != AllVetoed::Unasked && (veto_ran(profile, Healthy.name(), ended) || set.healthy)
    {
        let own = own();
        // Every held row must be a row of the mask; a host that fills the constraints owes it.
        debug_assert!(
            cx.held.iter().all(|held| cx.stalled.contains(held)),
            "a held row is no row of the mask"
        );
        if own || (cx.stalled.len() > cx.held.len() && mask_doubts(candidates, cx)) {
            let stage = doubted(emptied_by, own, profile, facts, cx, buf, set);
            if steers || !buf.is_empty() {
                return stage;
            }
            ended = stage;
        }
    }
    let judged = match set.vetoed {
        AllVetoed::Shed => {
            let mut hard = profile.hard_filters().map(|f| f.name());
            let refused_last = ended == NotOverloaded.name()
                && hard.position(|name| name == ended).is_some()
                && hard.all(|name| name == ended);
            !refused_last && (lists(NotOverloaded.name()) || lists(HasCapacity.name()))
        }
        AllVetoed::Unasked => {
            ended == HasCapacity.name()
                || (ended == NotOverloaded.name() && lists(HasCapacity.name()))
        }
        AllVetoed::Steer => false,
    };
    if !judged || cx.overload_lifted {
        return ended;
    }
    let doubts = set.vetoed == AllVetoed::Shed;
    let pass = lifted_cx(cx, true, doubts);
    let stage = buf.with_undoubted(doubts && own(), candidates, |buf, rows| {
        let lifted = Set {
            candidates: rows,
            ..set.shedding()
        };
        filter(profile, facts, &pass, buf, lifted)
    });
    match stage {
        Some(stage) => stage,
        None => {
            buf.keep_none();
            NotOverloaded.name()
        }
    }
}

#[inline(always)]
fn overload_pass(
    profile: Planned<'_>,
    whole: &RequestFacts<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
    set: Set<'_>,
) -> Option<&'static str> {
    if set.plain() {
        let led = set
            .fold
            .and_then(|tests| leads(tests, whole, set.candidates, cx, buf));
        if let Some(tests) = led {
            buf.reserve(set.candidates.len());
            if buf.keep_folded(tests, whole, set.candidates, cx) {
                return None;
            }
        }
    }
    filter(profile, whole, cx, buf, set)
}

#[cold]
#[inline(never)]
fn doubted(
    emptied_by: &'static str,
    own: bool,
    profile: Planned<'_>,
    facts: &RequestFacts<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
    set: Set<'_>,
) -> &'static str {
    let whole = RequestFacts {
        tried: &[],
        ..*facts
    };
    let pass = lifted_cx(cx, set.vetoed == AllVetoed::Steer, true);
    let stage = buf.with_undoubted(own, set.candidates, |buf, rows| {
        let lifted = Set {
            candidates: rows,
            ..set.shedding()
        };
        filter(profile, &whole, &pass, buf, lifted)
    });
    match stage {
        None => {
            buf.lift_liveness();
            emptied_by
        }
        Some(stage) => stage,
    }
}

fn lifted_cx<'a>(cx: &Constraints<'a>, steers: bool, doubt: bool) -> Constraints<'a> {
    Constraints {
        overload_lifted: cx.overload_lifted || steers,
        stalled: if doubt { cx.held } else { cx.stalled },
        ..*cx
    }
}

fn undoubted(candidates: &[Candidate], rows: &mut Vec<Candidate>) {
    rows.clear();
    rows.extend(candidates.iter().map(with_no_doubt));
}

impl Buffers {
    fn with_undoubted<R>(
        &mut self,
        own: bool,
        candidates: &[Candidate],
        pass: impl FnOnce(&mut Self, &[Candidate]) -> R,
    ) -> R {
        if !own {
            return pass(self, candidates);
        }
        let mut rows = std::mem::take(&mut self.undoubted);
        undoubted(candidates, &mut rows);
        let answer = pass(self, &rows);
        self.undoubted = rows;
        answer
    }
}

/// A row that carries both bits is one a hold of the host stands on; it keeps both, as a held row
/// stays in the mask.
fn with_no_doubt(row: &Candidate) -> Candidate {
    Candidate {
        health: Health {
            stalled: row.health.stalled && row.health.breaker_open,
            ..row.health
        },
        ..*row
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Count<'a> {
    WhollyOver(&'a Candidate),
    Room(&'a Candidate),
    NobodyReady(Option<&'a Candidate>),
}

const fn doubted_alone(health: Health) -> bool {
    health.stalled
        && Health {
            stalled: false,
            ..health
        }
        .routable_ignoring_overload()
}

/// The lists are sorted.
fn mask_doubts(candidates: &[Candidate], cx: &Constraints<'_>) -> bool {
    let mut held = AscendingMask::new(cx.held);
    let mut places = cx.places.map(AscendingMask::new);
    cx.stalled.iter().any(|&at| {
        !held.contains(at)
            && places.as_mut().is_none_or(|cursor| cursor.contains(at))
            && candidates
                .get(at as usize)
                .is_some_and(|row| row.health.routable_ignoring_overload())
    })
}

pub(super) fn steered(
    profile: Option<Planned<'_>>,
    index: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    candidates: &[Candidate],
    buf: &mut Buffers,
    first: Option<(WorkerId, u16)>,
) -> Decision {
    let mut targets = Targets::new();
    let scored = |p: &Planned<'_>| buf.lifted == LiftedVeto::Overload && !p.picker.by_assignment();
    if let Some(profile) = profile.filter(scored) {
        if !buf.turnless || first.is_some() {
            let mut decision = score_survivors(profile, index, facts, pool, candidates, buf, first);
            if let Decision::Pick(pick) = &mut decision {
                pick.trace.lifted = LiftedVeto::Overload;
            }
            return decision;
        }
        score_and_pick::<true>(profile, facts, candidates, buf, &mut targets);
    } else {
        // Sized and not cleared: the scorer writes every score it is handed.
        buf.size_scores();
        let band = buf.score_by(&LeastRequests, facts, candidates);
        Best.pick(
            facts,
            candidates,
            &buf.kept,
            buf.scores(),
            band,
            &mut targets,
        );
    }
    let trace = Trace {
        lifted: buf.lifted,
        ..trace_of(index, facts, pool, candidates, &buf.kept, buf.traced())
    };
    Decision::Pick(Pick {
        targets,
        trace,
        session_verdict: SessionVerdict::None,
    })
}

#[derive(Clone, Copy)]
pub(super) struct Half<'a> {
    profile: Planned<'a>,
    index: u16,
    facts: &'a RequestFacts<'a>,
    rows: &'a [Candidate],
    cx: &'a Constraints<'a>,
    placed: bool,
    healthy: bool,
    limit_aside: bool,
}

impl<'a> Half<'a> {
    pub(super) const fn new(
        profile: Planned<'a>,
        index: u16,
        facts: &'a RequestFacts<'a>,
        rows: &'a [Candidate],
        cx: &'a Constraints<'a>,
    ) -> Self {
        Self {
            profile,
            index,
            facts,
            rows,
            cx,
            placed: false,
            healthy: false,
            limit_aside: false,
        }
    }

    pub(super) const fn placed_by_rule(self, placed: bool) -> Self {
        Self { placed, ..self }
    }

    pub(super) const fn with_healthy(self, healthy: bool) -> Self {
        Self { healthy, ..self }
    }

    #[cold]
    #[inline(never)]
    fn keeps_healthy(&self, row: &Candidate, cx: &Constraints<'_>) -> bool {
        Healthy.keep(self.facts, row, cx)
    }

    fn stands(&self, row: &Candidate, cx: &Constraints<'_>) -> bool {
        (!self.healthy || self.keeps_healthy(row, cx))
            && self.hard().all(|f| f.keep(self.facts, row, cx))
    }

    fn hard(&self) -> impl Iterator<Item = &'a dyn Filter> + '_ {
        let aside = self.limit_aside;
        let filters = &self.profile.filters;
        self.profile.hard_filters().filter_map(move |f| {
            if aside && f.name() == HasCapacity.name() && !is_limits(f) {
                let listed = filters
                    .iter()
                    .any(|other| other.name() == NotOverloaded.name());
                (!listed).then_some(&NotOverloaded as &dyn Filter)
            } else {
                Some(f)
            }
        })
    }

    /// Sheds judged so never name `has-capacity`, which a host reads as a wait (`prefills_full`).
    const fn limit_aside(self) -> Self {
        Self {
            limit_aside: true,
            ..self
        }
    }

    pub(super) fn places(&self) -> impl Iterator<Item = &'a Candidate> {
        places::rows(self.rows, self.cx)
    }

    pub(super) fn reads_rows_alone(&self) -> bool {
        let mut hard = self.profile.hard_filters();
        hard.all(|f| f.row_wise() && f.scope().is_none())
    }

    pub(super) fn but_for_the_limit(&self, row: &Candidate) -> bool {
        self.limit_aside().stands(row, self.cx)
    }

    /// Mirrors the gateway's `all_overloaded` (`model_gateway/src/routers/common/overload.rs`).
    /// The gateway's pair selection counts a doubted worker as ready, so ready is the health test
    /// of the row with no doubt, a hold of the host staying.
    #[cold]
    #[inline(never)]
    pub(super) fn count(&self, rows: impl Iterator<Item = &'a Candidate>) -> Count<'a> {
        let lifted = lifted_cx(self.cx, false, true);
        let veto = self.tests_overload();
        let (mut first, mut over) = (None, None);
        for row in rows {
            first = first.or(Some(row));
            if !Healthy.keep(self.facts, &with_no_doubt(row), &lifted) {
                continue;
            }
            if !veto || overload_keeps_row(self.profile, self.facts, row, self.cx) {
                return Count::Room(row);
            }
            over = over.or(Some(row));
        }
        over.map_or(Count::NobodyReady(first), Count::WhollyOver)
    }

    #[cold]
    #[inline(never)]
    pub(super) fn refused_room(&self, read: Count<'_>) -> &'static str {
        let row = match read {
            Count::WhollyOver(row) | Count::Room(row) => Some(row),
            Count::NobodyReady(first) => first,
        };
        let pass = lifted_cx(self.cx, true, false);
        let judged = self.limit_aside();
        let refused = |row| {
            (self.healthy && !Healthy.keep(self.facts, row, &pass))
                .then_some(&Healthy as &dyn Filter)
                .or_else(|| judged.hard().find(|f| !f.keep(self.facts, row, &pass)))
        };
        row.and_then(refused)
            .map_or(PARTNERED, |stage| stage.name())
    }

    #[cold]
    #[inline(never)]
    pub(super) fn emptied_limit_aside(&self, buf: &mut Buffers) -> Option<&'static str> {
        buf.keep_none();
        buf.open(self.rows.len(), self.cx);
        if buf.is_empty() {
            return None;
        }
        if self.healthy {
            buf.retain_by(&Healthy, self.facts, self.rows, self.cx);
            if buf.is_empty() {
                return Some(Healthy.name());
            }
        }
        let aside = self.limit_aside();
        for hard in aside.hard() {
            buf.retain_by(hard, self.facts, self.rows, self.cx);
            if buf.is_empty() {
                return Some(if hard.name() == HasCapacity.name() {
                    NotOverloaded.name()
                } else {
                    hard.name()
                });
            }
        }
        None
    }

    #[inline(always)]
    pub(super) fn waits_among(&self, classes: &[u32]) -> bool {
        let listed = |row: &&Candidate| classed(classes, row.pair_class);
        let mut among = self.places().filter(listed);
        among.any(|row| self.but_for_the_limit(row))
    }

    pub(super) fn usable(&self, lifted: LiftedVeto, steers: bool, buf: &mut Buffers) {
        let doubt = lifted == LiftedVeto::Liveness;
        let pass = lifted_cx(self.cx, steers, doubt);
        let own = doubt && self.rows.iter().any(|row| row.health.stalled);
        buf.with_undoubted(own, self.rows, |buf, read| {
            buf.keep_lifted(lifted, read, self.cx, |row| self.stands(row, &pass));
        });
    }

    #[inline(always)]
    fn at(&self, at: u32) -> &'a Candidate {
        #[cfg(test)]
        tests::PAIR_ROW_READS.set(tests::PAIR_ROW_READS.get() + 1);
        &self.rows[at as usize]
    }

    #[inline(always)]
    fn row(&self, position: u32) -> Option<&'a Candidate> {
        self.rows.get(position as usize)
    }

    /// The gateway's prefill pool excludes classes with no decode anywhere,
    /// before a request's places or filters apply (`pair_index.rs:158-161`).
    fn partner_classes(&self) -> impl Iterator<Item = u32> + '_ {
        self.rows.iter().map(|row| {
            #[cfg(test)]
            tests::PARTNER_ROWS.set(tests::PARTNER_ROWS.get() + 1);
            row.pair_class
        })
    }

    #[inline(always)]
    fn stands_unlifted(&self, row: &Candidate) -> bool {
        self.stands(row, self.cx)
    }

    #[inline(always)]
    fn lifted(&self, steers: bool, doubt: bool) -> Constraints<'a> {
        lifted_cx(self.cx, steers, doubt)
    }

    #[inline(always)]
    fn steered(&self, pool: &PoolFacts<'_>, buf: &mut Buffers) -> Decision {
        steered(
            (!self.placed).then_some(self.profile),
            self.index,
            self.facts,
            pool,
            self.rows,
            buf,
            None,
        )
    }

    #[cfg(feature = "in-process")]
    fn steered_prefill(
        &self,
        pool: &PoolFacts<'_>,
        scratch: &mut Scratch,
        keep: bool,
    ) -> (Decision, u32) {
        let key = if keep
            && !self.placed
            && !scratch.single.turnless
            && self.profile.picker.takes_turns()
            && !self.profile.picker.by_assignment()
        {
            pair::prefill_set_key(&scratch.decode.before_soft, self.cx.places, self.rows.len())
        } else {
            0
        };
        let (p, f, r) = (self.profile, self.facts, self.rows);
        let kept = (key != 0 && !self.cx.excluded.is_empty())
            .then(|| pair::kept_turn(true, self.index, p, self.cx, key))
            .flatten();
        let step = kept
            .and_then(|at| {
                scratch.single.keep_place::<true>(
                    p,
                    self.index,
                    f,
                    pool,
                    r,
                    at,
                    LiftedVeto::Overload,
                )
            })
            .unwrap_or_else(|| self.steered(pool, &mut scratch.single));
        (step, key)
    }

    fn checks_capacity(&self) -> bool {
        self.profile
            .hard_filters()
            .any(|f| f.name() == HasCapacity.name() && !is_limits(f))
    }

    fn tests_overload(&self) -> bool {
        self.hard()
            .any(|filter| tests_veto(filter.name(), NotOverloaded.name()))
    }

    fn keep_partners(&self, classes: &[u32], buf: &mut Buffers, retry: bool) -> bool {
        let overload = buf.lifted == LiftedVeto::Overload;
        let capacity = overload && self.checks_capacity();
        let veto = overload && self.tests_overload();
        buf.keep_best_partners(retry, |at| {
            let row = self.at(at);
            if !classed(classes, row.pair_class) {
                return None;
            }
            let slot = !capacity || row.has_capacity;
            let under = !veto || overload_keeps_row(self.profile, self.facts, row, self.cx);
            Some((slot, under))
        })
    }
}

impl Buffers {
    /// A picker may reorder or decline its rows, so retry from the original positions.
    fn keep_best_partners(
        &mut self,
        retry: bool,
        rank: impl Fn(u32) -> Option<(bool, bool)>,
    ) -> bool {
        if !retry {
            std::mem::swap(&mut self.before_soft, &mut self.kept);
        }
        self.kept.clear();
        let mut best = (false, false);
        for &at in &self.before_soft {
            let Some(tier) = rank(at) else { continue };
            if tier > best {
                best = tier;
                self.kept.clear();
            }
            if tier == best {
                self.kept.push(at);
            }
        }
        best.0
    }

    /// No soft filter runs in the default. Its space holds the classes
    /// until the picker starts, leaving the live pair's lists intact for shadows.
    fn prefill_classes<'r, I: Iterator<Item = u32>>(
        &'r mut self,
        table: &PairTable<'_>,
        marks: &mut ClassBits,
        partners: impl FnOnce(&'r [u32]) -> I,
    ) -> &'r [u32] {
        table.partnered(partners(&self.kept), &mut self.before_soft, marks);
        &self.before_soft
    }

    fn decode_classes(
        &mut self,
        table: &PairTable<'_>,
        marks: &mut ClassBits,
        class: impl Fn(u32) -> u32,
    ) -> &[u32] {
        let classes = &mut self.before_soft;
        classes.clear();
        classes.extend(self.kept.iter().copied().map(class));
        classes.sort_unstable();
        classes.dedup();
        table.listed(classes, marks);
        classes
    }
}

pub(super) fn paired<const SHADOW: bool>(
    [prefill, decode]: [Half<'_>; 2],
    table: &PairTable<'_>,
    steers: bool,
    pool: &PoolFacts<'_>,
    scratch: &mut Scratch,
) -> Option<Decision> {
    let prefill = prefill.limit_aside();
    let mut standing = prefill
        .places()
        .filter(|row| row.pair_class != 0 && prefill.stands_unlifted(row))
        .peekable();
    let both_open =
        standing.peek().is_some() && decode.places().any(|row| decode.stands_unlifted(row));
    if both_open {
        let classes = scratch.pool_partners::<SHADOW>(table, &decode);
        if standing.any(|row| classed(classes, row.pair_class)) {
            return None;
        }
    }
    let tiers = [LiftedVeto::Overload, LiftedVeto::Liveness];
    for lifted in tiers.into_iter().skip(usize::from(!steers)) {
        prefill.usable(lifted, steers, &mut scratch.single);
        decode.usable(lifted, steers, &mut scratch.decode);
        let Some((usable, full)) = scratch.keep_paired_prefills(table, &prefill, &decode) else {
            continue;
        };
        let mut trace = if full {
            trace_of(prefill.index, prefill.facts, pool, prefill.rows, &[], &[])
        } else {
            #[cfg(feature = "in-process")]
            let (step, prefill_key) =
                prefill.steered_prefill(pool, scratch, !SHADOW && lifted == LiftedVeto::Overload);
            #[cfg(not(feature = "in-process"))]
            let step = prefill.steered(pool, &mut scratch.single);
            let Decision::Pick(mut taken) = step else {
                return Some(step.of_side(PairSide::Prefill));
            };
            taken.trace.survivors = usable;
            if lifted == LiftedVeto::Overload
                || !prefill.checks_capacity()
                || prefill.row(taken.targets.first()?.position)?.has_capacity
            {
                #[cfg(feature = "in-process")]
                if prefill_key != 0 {
                    scratch.single.turned = Some(prefill.index);
                    scratch.prefill_key = prefill_key;
                }
                return Some(Decision::Pick(taken));
            }
            taken.trace
        };
        trace.lifted = LiftedVeto::None;
        trace.survivors = usable;
        let limit = HasCapacity.name();
        return Some(shed(reason_of(limit), limit, trace).of_side(PairSide::Prefill));
    }
    if !SHADOW && !both_open {
        scratch.pool_partners::<false>(table, &decode);
    }
    None
}

impl Scratch {
    /// A shadow must preserve both lists.
    fn pool_partners<const SHADOW: bool>(
        &mut self,
        table: &PairTable<'_>,
        decode: &Half<'_>,
    ) -> &[u32] {
        let classes = decode.partner_classes();
        if SHADOW {
            self.decode
                .prefill_classes(table, &mut self.marks, |_| classes)
        } else {
            table.partnered(classes, &mut self.firsts, &mut self.marks);
            &self.firsts
        }
    }

    fn keep_paired_prefills(
        &mut self,
        table: &PairTable<'_>,
        prefill: &Half<'_>,
        decode: &Half<'_>,
    ) -> Option<(Survivors, bool)> {
        let prefills = &mut self.single;
        let usable = prefills.survivors();
        let classes = self.decode.prefill_classes(table, &mut self.marks, |rows| {
            rows.iter().map(move |&at| decode.at(at).pair_class)
        });
        if prefills.lifted == LiftedVeto::Overload {
            let slot = prefill.keep_partners(classes, prefills, false);
            (!prefills.is_empty()).then_some((usable, !slot))
        } else {
            let load = |at| {
                let row = prefill.at(at);
                classed(classes, row.pair_class).then_some(row.in_flight)
            };
            let least = prefills.least_kept(load)?;
            prefills.retain(|at| load(at) == Some(least));
            let classes =
                prefills.decode_classes(table, &mut self.marks, |at| prefill.at(at).pair_class);
            let lowest = self.decode.least_kept(|at| {
                let row = decode.at(at);
                classed(classes, row.pair_class).then_some(row.in_flight)
            })?;
            let classes = self.decode.prefill_classes(table, &mut self.marks, |rows| {
                rows.iter().filter_map(move |&at| {
                    let row = decode.at(at);
                    (row.in_flight == lowest).then_some(row.pair_class)
                })
            });
            prefills.retain(|at| classed(classes, prefill.at(at).pair_class));
            Some((usable, false))
        }
    }
}

struct PutBack<'a> {
    scratch: &'a mut Scratch,
    mark: LiftedVeto,
}

impl Drop for PutBack<'_> {
    fn drop(&mut self) {
        let scratch = &mut *self.scratch;
        if scratch.among_first {
            std::mem::swap(&mut scratch.classes, &mut scratch.firsts);
        }
        scratch.single.lifted = self.mark;
    }
}

/// A host catches each side's shadow by itself, so [`PutBack`] restores the lists and the mark on a
/// panic too: the decode's shadow may run on this scratch afterwards.
pub(super) fn shadow_prefill(
    sides: [Half<'_>; 2],
    table: &PairTable<'_>,
    words: (bool, bool),
    pool: &PoolFacts<'_>,
    scratch: &mut Scratch,
    mark: LiftedVeto,
) -> Option<Decision> {
    if scratch.among_first {
        std::mem::swap(&mut scratch.classes, &mut scratch.firsts);
    }
    let back = PutBack { scratch, mark };
    let prefill = sides[0].limit_aside();
    let lift = prefill.lifted(words.0 && words.1, false);
    let mut open = prefill
        .places()
        .filter(|row| classed(&back.scratch.classes, row.pair_class));
    if open.any(|row| prefill.stands(row, &lift)) {
        return None;
    }
    paired::<true>(sides, table, words.0, pool, &mut *back.scratch)
}

#[cfg(test)]
pub(super) fn paired_decode(
    decode: &Half<'_>,
    classes: &[u32],
    pool: &PoolFacts<'_>,
    buf: &mut Buffers,
    retry: bool,
) -> Decision {
    paired_decode_with::<false>(decode, classes, pool, buf, retry, None)
}

pub(super) fn paired_decode_with<const TRACED: bool>(
    decode: &Half<'_>,
    classes: &[u32],
    pool: &PoolFacts<'_>,
    buf: &mut Buffers,
    retry: bool,
    kept: Option<u32>,
) -> Decision {
    decode.keep_partners(classes, buf, retry);
    #[cfg(feature = "in-process")]
    if let Some(pick) = kept
        .filter(|_| buf.lifted == LiftedVeto::Overload && !decode.placed)
        .and_then(|at| {
            buf.keep_place::<TRACED>(
                decode.profile,
                decode.index,
                decode.facts,
                pool,
                decode.rows,
                at,
                buf.lifted,
            )
        })
    {
        return pick;
    }
    #[cfg(not(feature = "in-process"))]
    let _ = (kept, TRACED);
    if buf.is_empty() {
        let trace = trace_of(decode.index, decode.facts, pool, decode.rows, &[], &[]);
        return shed(reason_of(PARTNERS), PARTNERS, trace).of_side(PairSide::Decode);
    }
    decode.steered(pool, buf).of_side(PairSide::Decode)
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/framework/vetoed/tests.rs"]
mod tests;
