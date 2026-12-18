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

use std::cell::Cell;

use super::{
    classed, engines::run_owned, filter, fold_survivors, leads, places, reason_of, run_single,
    score_and_pick, score_survivors, shed, single_emptied, trace_of, Assignment, Binding, Buffers,
    ClassBits, Engine, Filter, PairSide, PairTable, Picker, Plan, Profile, Scratch, SessionRule,
    Set, PARTNERED,
};
use crate::{
    engine::{
        decision::{Decision, LiftedVeto, Pick, ShedReason, Survivors, Targets, Trace, PARTNERS},
        masks::AscendingMask,
        sticky_sessions::SessionVerdict,
        view::{Candidate, Constraints, Health, PoolFacts, RequestFacts, Role, WorkerId},
    },
    stages::{
        filters::{HasCapacity, Healthy, NotOverloaded, NotTried},
        pickers::Best,
        scorers::LeastRequests,
    },
};

thread_local! {
    static HOLD_OVERLOAD: Cell<bool> = const { Cell::new(false) };
}

#[cfg(feature = "in-process")]
pub(crate) struct HoldOverloadGuard(bool);

#[cfg(feature = "in-process")]
impl Drop for HoldOverloadGuard {
    #[inline(always)]
    fn drop(&mut self) {
        HOLD_OVERLOAD.set(self.0);
    }
}

#[cfg(feature = "in-process")]
#[inline(always)]
pub(crate) fn hold_overload(on: bool) -> HoldOverloadGuard {
    HoldOverloadGuard(HOLD_OVERLOAD.replace(on))
}

#[inline(always)]
pub(super) fn holding_overload() -> bool {
    HOLD_OVERLOAD.get()
}

/// What a binding does when the overload veto refuses every usable worker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum AllVetoed {
    /// The profile places the request among those workers. The default: refusing a
    /// fleet over on every worker would turn a load signal into an outage.
    #[default]
    Steer,
    /// The request is shed as saturated. It covers the overload veto alone: a doubted
    /// worker under its thresholds still takes a request no other worker can.
    Shed,
    /// No rule is asked: a pool a veto empties is shed at that stage. A set's
    /// word, never a binding's ([`Set::shedding`], [`Set::side`] say which).
    Unasked,
}

impl Engine {
    /// Naming a profile changes the stages, but all names share the binding's rules.
    #[cfg(feature = "in-process")]
    pub(crate) fn inherit_overload_rules(&mut self, source: &Self) {
        for (variant, live) in self.bindings.iter_mut().zip(&source.bindings) {
            variant.vetoed = live.vetoed;
        }
        for (variant, live) in self.shadow_rules.iter_mut().zip(&source.shadow_rules) {
            variant.1 = live.1;
        }
    }

    /// The validator supplies both rules in binding order. Hand-built engines steer.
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

    /// Whether binding `at` and its shadow refuse where every worker is vetoed.
    #[cfg(feature = "in-process")]
    pub(crate) fn overload_refusals(&self, at: usize) -> [bool; 2] {
        let live = self.bindings.get(at).map(|binding| binding.vetoed);
        let shadow = self.shadow_rules.get(at).map(|(_, rule)| *rule);
        [live, shadow].map(|rule| rule == Some(AllVetoed::Shed))
    }

    #[cfg(test)]
    pub(crate) fn shed_when_all_vetoed(&mut self, at: usize) {
        self.set_overload_refusal(at, true, true);
    }

    /// The validator marks the profile at `at` in spec order when
    /// `session_key_keeps_overloaded_owner` is true. Only a lone ring without
    /// `prefix_tokens` or `bounded_load` under bare `best` allows it and
    /// defaults to it in v1. An explicit `false` keeps the veto.
    /// A picker that delegates to its rule takes no mark because no stage
    /// places the key. In a hand-built engine the host chooses when to
    /// lift the veto ([`Constraints::overload_lifted`]). A missing index
    /// is a validator bug that debug builds reject.
    pub(crate) fn places_by_key(&mut self, at: usize) {
        let marks = self.marks.get_mut(at);
        debug_assert!(marks.is_some(), "profile {at} is not built");
        if let Some(marks) = marks {
            *marks = marks.with_key();
        }
    }

    /// Decides a keyed request that keeps its key's worker ([`keeps_its_key`]).
    /// Under a sessions rule the key's pin is asked first with the veto as it
    /// stands; a pin over its thresholds yields, and the profile places the key
    /// with the overload veto lifted. Under none, with the veto lifted, the
    /// ring's walk places it over a pool whose host lists its engines
    /// ([`run_owned`]), and the profile's pass over any other or where the walk
    /// gives no answer. The lifted run stands in for the rule's overload tier:
    /// a pool it leaves nobody is put to the liveness tier alone. Where the veto
    /// as it stands leaves the pool nobody ([`all_vetoed`]), under a rule or
    /// none, the pick carries [`LiftedVeto::Overload`].
    ///
    /// `KEEPS` ([`Engine::decide_keeping`]): under a rule, also keep what was read of the key.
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
        // The rule's own mark of this decision, read back below: none until
        // one of its tiers picks.
        buf.no_lift();
        // Over a pool whose host lists its engines the ring places the key
        // by its walk, the veto lifted in it as in the pass: the rows it
        // hands are the whole pass's, and `buf` holds the rows it kept.
        let walked = if self.marks[usize::from(index)].owns() {
            run_owned(self, index, facts, pool, set.candidates, &lifted, buf)
        } else {
            None
        };
        let mut decision = match walked {
            Some(decision) => decision,
            None => run_single(profile, index, facts, pool, set, &lifted, buf),
        };
        if let Decision::Pick(pick) = &mut decision {
            let hold = holding_overload();
            // A pick of the rule's own carries its mark already, read from
            // `buf`: read through the pick, it would have the decision built aside and copied.
            if (hold || buf.lifted == LiftedVeto::None) && all_vetoed(profile, facts, set, cx, buf)
            {
                if hold {
                    return shed(ShedReason::Saturated, NotOverloaded.name(), pick.trace);
                }
                pick.trace.lifted = LiftedVeto::Overload;
            }
        }
        decision
    }
}

/// Whether a keyed request keeps its key's worker over the overload veto,
/// even beside free workers: a single-plan request with a session key under
/// a binding that steers ([`AllVetoed::Steer`]). A decision checks this for
/// a ring marked by `session_key_keeps_overloaded_owner` ([`Engine::places_by_key`])
/// over regular workers ([`regular`]), then decides with the veto lifted
/// ([`Engine::keep`]). A binding that sheds keeps the veto: an owner over
/// its thresholds passes the key on. So does a sessions rule whose own
/// assignment places a key no pin takes (no stage is asked), and a rule with
/// an in-flight cap under a host that holds no count of the key's requests
/// ([`RequestFacts::session_counted`]): a kept key leaves its worker at the
/// cap alone, and a cap that reads no count hands no key on.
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

/// Whether every candidate the request may take is a regular worker. A key
/// keeps its worker over the overload veto among regular workers alone, as
/// the gateway's own placement lifts the veto for a key: a worker of
/// another role over its thresholds passes the key on.
pub(super) fn regular(candidates: &[Candidate], cx: &Constraints<'_>) -> bool {
    places::rows(candidates, cx).all(|row| row.role == Role::Single)
}

/// The profile's filters again with the overload veto lifted, for a keyed
/// request no pin of its sessions rule took under the veto as it stands.
/// Answers for a pool the lifted pass leaves nobody, with the liveness
/// tier's pick or the shed; `buf` holds the lifted pass's survivors
/// otherwise, and the placement runs over them.
pub(super) fn lifted(
    profile: &Profile,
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

/// Whether the overload veto as it stands leaves nobody in a pool a lifted
/// run just placed a request in: a kept key's pool ([`Engine::keep`]), or
/// a pair's prefills under a profile that weighs load against affinity
/// ([`Engine::decide_pair`]). The lifted pass just placed the request, or
/// the ring's walk did: `buf` holds that pass's survivors, or the rows the
/// walk kept, each one of them, and `cx` is the decision's own, the veto
/// standing in it. A survivor under its thresholds stands without the
/// lift, so the pool was not emptied. The filters run again with the veto
/// standing only over a pool whose survivors are all over: a soft filter of
/// the lifted pass may have passed over a worker under its thresholds. That
/// pass overwrites `buf`, and the caller reads nothing of it afterwards.
pub(super) fn all_vetoed(
    profile: &Profile,
    facts: &RequestFacts<'_>,
    set: Set<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
) -> bool {
    let candidates = set.candidates;
    let stands = |row: u32| NotOverloaded.keep(facts, &candidates[row as usize], cx);
    !buf.any_kept(stands) && filter(profile, facts, cx, buf, set.shedding()).is_some()
}

fn tests_veto(stage: &str, veto: &str) -> bool {
    stage == veto || (veto == NotOverloaded.name() && stage == HasCapacity.name())
}

/// Whether the veto of the stage `veto` stood in the pass the stage
/// `emptied_by` ended: that filter is one of the profile's hard filters, at
/// or before that stage. A pool emptied before a veto ran is no nearer a
/// worker with the veto lifted.
fn veto_ran(profile: &Profile, veto: &str, emptied_by: &str) -> bool {
    let mut seen = false;
    for hard in profile.filters.iter().filter(|f| !f.soft()) {
        seen |= tests_veto(hard.name(), veto);
        if hard.name() == emptied_by {
            return seen;
        }
    }
    false
}

/// The rule, asked where a hard filter left a pass nobody: `emptied_by` with
/// the rows the rule kept in `buf.kept` for the plan's pick ([`steered`]) and the
/// lifted veto in `buf.lifted`, or the stage whose shed stands, `buf.kept` empty.
///
/// Two soft vetoes are lifted in order, each by one more pass of the profile's
/// filters, each tier's test reading the rows the request may take ([`places::rows`]): the
/// overload veto under [`AllVetoed::Steer`] where it stood in the emptied pass and
/// a row reads over its thresholds (none does under a veto its host lifted); then
/// the liveness veto under either word where the doubt alone refuses a row
/// ([`doubted_alone`], [`mask_doubts`]) and the health stage stood in the ended pass.
///
/// # Invariants
/// - Those passes set the retry's tried list aside, as the gateway's fallback
///   does, so a tried worker is taken again; the host's failed-to-reach list stays.
/// - On a retry over a chosen prefill's partners the overload pass reads the tried
///   list first, and stands where it keeps partners the tried filter, if listed, passes.
/// - The liveness pass reads the rows with no doubt ([`undoubted`]); it lifts the
///   overload veto too under a steering binding; one that sheds keeps it as it stands.
/// - Nothing harder is lifted: a worker not ready, behind an open breaker, draining,
///   or under a hold of the host ([`Constraints::held`]) stays refused in every pass.
/// - A pool the last pass leaves nobody is shed at the stage that ended it, as saturated
///   where that is the overload veto. Under [`AllVetoed::Shed`] it is saturated where a pass
///   with the overload and liveness vetoes lifted keeps a row, else shed at that pass's stage.
#[cold]
#[inline(never)]
pub(super) fn emptied(
    emptied_by: &'static str,
    profile: &Profile,
    facts: &RequestFacts<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
    set: Set<'_>,
) -> &'static str {
    if let Some(classes) = set.partnered {
        // A slot counts only if its worker reached the capacity check.
        if emptied_by == HasCapacity.name() && !cx.overload_lifted {
            let earlier = profile
                .filters
                .iter()
                .take_while(|f| f.name() != emptied_by);
            let refused_by_load = |row: &Candidate| {
                row.has_capacity
                    && row.health.overloaded
                    && classed(classes, row.pair_class)
                    && earlier.clone().all(|f| f.soft() || f.keep(facts, row, cx))
            };
            if places::rows(set.candidates, cx).any(refused_by_load) {
                return NotOverloaded.name();
            }
        }
        return emptied_by;
    }
    let candidates = set.candidates;
    let steers = set.vetoed == AllVetoed::Steer;
    let lists = |name: &str| profile.filters.iter().any(|f| f.name() == name);
    // The stage that ended the last pass. Each pass is put to no rule:
    // where it leaves nobody, its own stage stands.
    let mut ended = emptied_by;
    // The overload tier opens only where a row the request may take reads
    // over its thresholds: lifting the veto gains a pool with none nobody.
    if steers
        && veto_ran(profile, NotOverloaded.name(), emptied_by)
        && places::rows(candidates, cx).any(|row| !NotOverloaded.keep(facts, row, cx))
    {
        let pass = lifted_cx(cx, true, false);
        // A retry's pass over a chosen prefill's partners with the tried list.
        // The tried filter (soft) stood aside where its kept partners fail its test;
        // under a profile that lists it they pass it all or none, so `all` is `any`.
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
    // A doubt is a row's own bit or the host's mask. The liveness tier opens
    // only for a row the request may take that the doubt alone refuses and
    // no hold of the host stands on: lifting the doubt gains no other row.
    let own = || {
        let mut held = AscendingMask::new(cx.held);
        places::rows(candidates, cx)
            .any(|row| doubted_alone(row.health) && !held.contains(row.position))
    };
    if set.vetoed != AllVetoed::Unasked && veto_ran(profile, Healthy.name(), ended) {
        let own = own();
        // The two lengths answer for the rows only where every held row is a
        // row of the mask, named once: a host that fills the constraints
        // owes it.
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
    // Under the binding's word the shed names overload in any order of the filters, and only
    // where the overload veto alone refuses every row the liveness tier could not take. A pass
    // put to no rule names it only where lifting the veto would leave a usable slot.
    let judged = match set.vetoed {
        AllVetoed::Shed => {
            // Rows the veto refused pass every hard filter if only the veto follows its first one.
            let mut hard = profile
                .filters
                .iter()
                .filter(|f| !f.soft())
                .map(|f| f.name());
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

/// The pass that lifts the overload veto, over `set` under `cx`: `None` where
/// a row stands, the rows in `buf.kept`, or the stage that left nobody. Over the
/// plan's whole pool with a fold handed ([`Set::fold`]), it is first one pass of
/// the fold's test ([`Buffers::keep_folded`]) where the fold's lead asks it
/// ([`leads`]); the stages run otherwise and where that pass keeps no row.
#[inline(always)]
fn overload_pass(
    profile: &Profile,
    whole: &RequestFacts<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
    set: Set<'_>,
) -> Option<&'static str> {
    if set.plain() {
        let led = set
            .fold
            .and_then(|tests| leads(tests, whole, set.candidates, cx));
        if let Some(tests) = led {
            // The fold's pass asks for every buffer's room, as the whole
            // pass does: no pass of another kind behind it grows a list.
            buf.reserve(set.candidates.len());
            if buf.keep_folded(tests, whole, set.candidates, cx) {
                return None;
            }
        }
    }
    filter(profile, whole, cx, buf, set)
}

/// The pass of [`emptied`] that lifts the liveness veto, and the overload veto
/// under a steering binding whether its tier ran or not: the profile's filters
/// over the rows with no doubt ([`undoubted`]) where a row's own bit is set
/// (`own`), the host's mask cut to the rows a hold stands on. `emptied_by` with
/// the rows in `buf.kept` and the lift in `buf.lifted`, or the stage that left nobody.
#[cold]
#[inline(never)]
fn doubted(
    emptied_by: &'static str,
    own: bool,
    profile: &Profile,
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

/// The constraints of a pass that lifts a veto: the overload veto where the
/// binding steers (`steers`) or the host lifted it, and with `doubt` the
/// liveness veto, the host's mask cut to the rows a hold stands on.
fn lifted_cx<'a>(cx: &Constraints<'a>, steers: bool, doubt: bool) -> Constraints<'a> {
    Constraints {
        overload_lifted: cx.overload_lifted || steers,
        stalled: if doubt { cx.held } else { cx.stalled },
        ..*cx
    }
}

/// Writes into `rows` each row of `candidates` with no doubt on it
/// ([`with_no_doubt`]), in the same order, so a stage handed a row reads the
/// lift whatever it reads of the row. Rows the host's mask alone doubts are
/// left as they are. A stage that answers from its own scope answers as it
/// did: the scope was opened over the decision's rows.
fn undoubted(candidates: &[Candidate], rows: &mut Vec<Candidate>) {
    rows.clear();
    rows.extend(candidates.iter().map(with_no_doubt));
}

impl Buffers {
    /// Runs `pass` on these buffers and the rows of `candidates`, read with no
    /// doubt ([`undoubted`]) where a row carries its own (`own`), and returns its
    /// answer. The rows' buffer is taken out for the pass and put back behind
    /// it, so the pass writes every other buffer freely and the next such pass
    /// finds the room this one sized.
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

/// A row as it reads with no doubt: its stalled bit cleared where its
/// breaker bit is clear. A row that carries both bits is one a hold of the
/// host stands on, where the host wrote its rows. It keeps both, as a held
/// row stays in the mask beside lent rows.
fn with_no_doubt(row: &Candidate) -> Candidate {
    Candidate {
        health: Health {
            stalled: row.health.stalled && row.health.breaker_open,
            ..row.health
        },
        ..*row
    }
}

/// What the gateway's own pair selection would read of a list it judges
/// for its overload shed ([`Half::count`]), with the row the count names.
#[derive(Clone, Copy, Debug)]
pub(super) enum Count<'a> {
    /// A ready row is over its thresholds and no ready row is under them: the
    /// list is wholly over. The row is the first that is ready and over them.
    WhollyOver(&'a Candidate),
    /// A row is ready and under its thresholds: it has room. The row is the
    /// first such row in the list's order, where the count ends.
    Room(&'a Candidate),
    /// No row is ready. The row is the list's first, where it holds one.
    NobodyReady(Option<&'a Candidate>),
}

/// Whether the liveness veto alone refuses a row of these bits: the row
/// carries the doubt and stands once it is lifted. The health stage's own
/// test of the row with no doubt on it
/// ([`Health::routable_ignoring_overload`]), so the two cannot part.
const fn doubted_alone(health: Health) -> bool {
    health.stalled
        && Health {
            stalled: false,
            ..health
        }
        .routable_ignoring_overload()
}

/// Whether the host's mask alone refuses a row the request may take: a row of
/// the mask no hold stands on whose own bits refuse nothing, at one of the
/// places where the request is held to any. The lists are sorted. Asked only of
/// a pool the rule was put to, and only where the mask is longer than the held list.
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

/// The rule's pick among the rows its lifted pass kept (`buf.kept`). Past the
/// overload veto the profile handed chooses, as over any survivors
/// ([`score_survivors`]), keeping `first` (a pair's decode decided again)
/// where it stands. Past the liveness veto, for a request a sessions rule
/// pins or places (no profile handed), and under a picker that places by
/// assignment, the pick is the engine's: those pickers may place nobody.
/// It is the fewest requests in flight, ties drawn by the decision's
/// seed, the next fewest as alternates. Neither pins a session key. The trace says
/// the veto the rule lifted for those rows ([`LiftedVeto`], as [`emptied`] left
/// it in `buf.lifted`): the mark a host counts its steered picks from, each
/// tier apart.
pub(super) fn steered(
    profile: Option<&Profile>,
    index: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    candidates: &[Candidate],
    buf: &mut Buffers,
    first: Option<(WorkerId, u16)>,
) -> Decision {
    let mut targets = Targets::new();
    let scored = |p: &&Profile| buf.lifted == LiftedVeto::Overload && !p.picker.by_assignment();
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

/// One side of a pair as the pair's default reads it ([`paired`]): the
/// side's profile and its index, the request as the side's stages read it,
/// the side's rows and the constraints over them.
#[derive(Clone, Copy)]
pub(super) struct Half<'a> {
    profile: &'a Profile,
    index: u16,
    facts: &'a RequestFacts<'a>,
    rows: &'a [Candidate],
    cx: &'a Constraints<'a>,
    placed: bool,
    /// Defer the slot check until partners are known, or to name a shed ([`Half::refused_room`]).
    limit_aside: bool,
}

impl<'a> Half<'a> {
    pub(super) const fn new(
        profile: &'a Profile,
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
            limit_aside: false,
        }
    }

    pub(super) const fn placed_by_rule(self, placed: bool) -> Self {
        Self { placed, ..self }
    }

    /// A row outside any pairing still stands in its pool. The default
    /// ignores soft filters and checks prefill slots after pairing.
    fn stands(&self, row: &Candidate, cx: &Constraints<'_>) -> bool {
        self.hard().all(|f| f.keep(self.facts, row, cx))
    }

    /// The side's hard filters, in the profile's order: the filters a row
    /// of the side is judged by wherever the pair's default or a pair's
    /// shed reads one. No soft filter. On a side whose limit is set aside,
    /// the host's slot check is left out and the overload test stays.
    fn hard(&self) -> impl Iterator<Item = &'a dyn Filter> {
        let aside = self.limit_aside;
        let filters = &self.profile.filters;
        let hard = filters.iter().filter(|f| !f.soft());
        hard.filter_map(move |f| {
            if aside && f.name() == HasCapacity.name() {
                let listed = filters
                    .iter()
                    .any(|other| other.name() == NotOverloaded.name());
                (!listed).then_some(&NotOverloaded as &dyn Filter)
            } else {
                Some(&**f)
            }
        })
    }

    /// This side with its admission limit set aside: a pair's prefill
    /// side wherever a row of it is judged, and either side for the name
    /// of a shed ([`Self::refused_room`]).
    const fn limit_aside(self) -> Self {
        Self {
            limit_aside: true,
            ..self
        }
    }

    /// The side's rows the request may take ([`places::rows`]).
    pub(super) fn places(&self) -> impl Iterator<Item = &'a Candidate> {
        places::rows(self.rows, self.cx)
    }

    /// Whether each hard filter of the side reads a row alone
    /// ([`Filter::row_wise`]) and holds no decision scope. Such a filter
    /// answers alike behind the decision it stood in. Any other may answer
    /// by a scope that is closed by then, or by what it kept of being
    /// asked. A prefill side's shadow asks this of the live decode profile
    /// before its default asks that profile's filters
    /// ([`Engine::shadow_side`]).
    pub(super) fn reads_rows_alone(&self) -> bool {
        let mut hard = self.profile.filters.iter().filter(|f| !f.soft());
        hard.all(|f| f.row_wise() && f.scope().is_none())
    }

    /// Whether `row` stands but for the side's admission limit: the side's
    /// hard filters keep it with the limit set aside, under the side's own
    /// constraints. A pair's decision judges the limit over the prefills
    /// that stand so and have an open partner, and names a refusal by the
    /// partners of every prefill that stands so ([`Engine::decide_pair`]).
    pub(super) fn but_for_the_limit(&self, row: &Candidate) -> bool {
        self.limit_aside().stands(row, self.cx)
    }

    /// How the gateway's own pair selection would read `rows`, this side's, for
    /// its overload shed (`all_overloaded` in `model_gateway/src/routers/common/overload.rs`):
    /// wholly over where a ready row is over its thresholds and no ready row is
    /// under them. A pair's decision sheds as saturated by this count, and says
    /// the list it shed over by it ([`Engine::decide_pair`]).
    ///
    /// That selection counts a doubted worker as ready, so ready is the health
    /// stage's test of the row with no doubt ([`with_no_doubt`]) under the liveness
    /// pass's constraints ([`lifted_cx`]), a hold of the host staying; over is the
    /// overload veto's test under the side's. The count ends at the first row with
    /// room, a doubted one too, though the decision's passes kept no such row.
    /// A side with no overload filter or a host lift counts every ready row as under.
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
            if !veto || NotOverloaded.keep(self.facts, row, self.cx) {
                return Count::Room(row);
            }
            over = over.or(Some(row));
        }
        over.map_or(Count::NobodyReady(first), Count::WhollyOver)
    }

    /// The stage that names a pair's shed with no endpoint where the pass left
    /// nobody at the overload veto but the request is not shed over `read`, this
    /// side's count ([`Self::count`]): the veto's name says saturation ([`reason_of`]).
    /// The one rule for that name: no site of the decision spells one.
    ///
    /// It is the first of the side's hard filters ([`Self::hard`]) that refuses the
    /// row the count names ([`Count`]), the overload veto and the admission limit
    /// set aside: the limit's name says a host waits for room (`prefills_full`),
    /// which no shed of this rule says, on either side. A row no such filter refuses
    /// names `partnered`: it pairs with nobody that stands, or its own limit alone
    /// refuses it beside a partner over its thresholds. So does a list with no row:
    /// no prefill at the request's places pairs with a decode, or no decode is at them.
    #[cold]
    #[inline(never)]
    pub(super) fn refused_room(&self, read: Count<'_>) -> &'static str {
        let row = match read {
            Count::WhollyOver(row) | Count::Room(row) => Some(row),
            Count::NobodyReady(first) => first,
        };
        let pass = lifted_cx(self.cx, true, false);
        let judged = self.limit_aside();
        let refused = |row| judged.hard().find(|f| !f.keep(self.facts, row, &pass));
        row.and_then(refused)
            .map_or(PARTNERED, |stage| stage.name())
    }

    /// The stage that leaves the side's rows at the request's places nobody, the
    /// admission limit set aside: the side's hard filters in order ([`Self::hard`]),
    /// each over the rows the ones before it kept, from the rows at those places
    /// ([`places::open`]). `None` where no row is at them or a row passes every such
    /// filter. `buf.kept` is left as the last filter asked left it.
    ///
    /// Asked where no prefill at the request's places stands but for its limit
    /// ([`Engine::decide_pair`]), so the limit's name (`prefills_full`: a host waits
    /// for room) would be wrong. Under a profile that lists the limit behind its
    /// other hard filters, or not at all, a pass of all of them ends at the same
    /// stage, for filters whose word on a row does not turn on how often they are asked.
    #[cold]
    #[inline(never)]
    pub(super) fn emptied_limit_aside(&self, buf: &mut Buffers) -> Option<&'static str> {
        buf.keep_none();
        buf.open(self.rows.len(), self.cx);
        if buf.is_empty() {
            return None;
        }
        for hard in self.limit_aside().hard() {
            buf.retain_by(hard, self.facts, self.rows, self.cx);
            if buf.is_empty() {
                return Some(hard.name());
            }
        }
        None
    }

    /// Whether one of the side's rows of `classes` stands but for the
    /// side's admission limit ([`Self::but_for_the_limit`]): the limit
    /// alone left the side's run nobody among them. A pair's decision sheds
    /// such a request under the limit's stage, on which its host waits for
    /// room ([`Engine::decide_pair`]). A prefill side's shadow asks the
    /// same test ([`Engine::shadow_side`]).
    ///
    /// In line at each caller: as a call, it cost a pair's decision that
    /// never asks it 3 instructions.
    #[inline(always)]
    pub(super) fn waits_among(&self, classes: &[u32]) -> bool {
        let listed = |row: &&Candidate| classed(classes, row.pair_class);
        let mut among = self.places().filter(listed);
        among.any(|row| self.but_for_the_limit(row))
    }

    /// The side's rows that stand in the pass that lifts `lifted`
    /// ([`lifted_cx`]), into `buf.kept`, the mark left in `buf.lifted`. The
    /// set opens with the places the side's host states, as every pass of
    /// the rule does ([`places::open`]). With the liveness veto lifted, rows
    /// that carry a doubt are read with none ([`undoubted`]).
    pub(super) fn usable(&self, lifted: LiftedVeto, steers: bool, buf: &mut Buffers) {
        let doubt = lifted == LiftedVeto::Liveness;
        let pass = lifted_cx(self.cx, steers, doubt);
        // The rows are written again only where one carries a doubt.
        let own = doubt && self.rows.iter().any(|row| row.health.stalled);
        // The mark is left with the rows the pass keeps.
        buf.with_undoubted(own, self.rows, |buf, read| {
            buf.keep_lifted(lifted, read, self.cx, |row| self.stands(row, &pass));
        });
    }

    /// The side's row that `at` names: an index of the side's rows, as a
    /// pass leaves them in a buffer ([`Self::usable`]).
    ///
    /// In line, as every operation below it: the steps of the pair's
    /// default call them ([`paired`]), and hold the lines they held.
    #[inline(always)]
    fn at(&self, at: u32) -> &'a Candidate {
        #[cfg(test)]
        tests::PAIR_ROW_READS.set(tests::PAIR_ROW_READS.get() + 1);
        &self.rows[at as usize]
    }

    /// The side's row at `position`, as a target counts it: none past the
    /// side's rows.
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

    /// Whether the side's hard filters keep `row` as the side's own
    /// constraints read it, with no veto lifted ([`Self::stands`]).
    #[inline(always)]
    fn stands_unlifted(&self, row: &Candidate) -> bool {
        self.stands(row, self.cx)
    }

    /// The constraints of the side's pass that lifts a veto
    /// ([`lifted_cx`]).
    #[inline(always)]
    fn lifted(&self, steers: bool, doubt: bool) -> Constraints<'a> {
        lifted_cx(self.cx, steers, doubt)
    }

    /// The rule's pick among the side's rows that `buf.kept` holds
    /// ([`steered`]).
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

    fn checks_capacity(&self) -> bool {
        self.profile
            .filters
            .iter()
            .any(|f| !f.soft() && f.name() == HasCapacity.name())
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
            let under = !veto || NotOverloaded.keep(self.facts, row, self.cx);
            Some((slot, under))
        })
    }
}

impl Buffers {
    /// A picker may reorder or decline its rows. Retry from the original
    /// positions and report whether the best compatible tier has a slot.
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

/// The pair's default keeps each side's places, holds and hard filters.
/// It tries overload before liveness. Only a steering binding lifts overload.
/// The profile only sees prefills with a slot. Liveness compares prefill
/// then decode load, breaking ties by seed before checking the chosen
/// prefill's slot. Neither pass pins a key.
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
        // Two open sides that cannot pair have no veto to lift.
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
            let step = prefill.steered(pool, &mut scratch.single);
            let Decision::Pick(mut taken) = step else {
                return Some(step.of_side(PairSide::Prefill));
            };
            taken.trace.survivors = usable;
            if lifted == LiftedVeto::Overload
                || !prefill.checks_capacity()
                || prefill.row(taken.targets.first()?.position)?.has_capacity
            {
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
    /// A live fallback has exhausted first partners. Leave all partnered
    /// classes in their place for a shed. A shadow must preserve both lists.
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

    /// Count prefills before pairing. Only the overload tier can tell
    /// that every compatible prefill is full before picking one.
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

/// The scratch of a pair's decision while the default's first step reads
/// it for a prefill side's shadow ([`shadow_prefill`]). Its end puts back
/// what that step changed and the decode's shadow reads: the classes, and
/// the mark on the prefill's buffer. It runs on a return and on a panic.
struct PutBack<'a> {
    scratch: &'a mut Scratch,
    /// The mark the pair's decision left on the prefill's buffer.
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

/// The default's first step ([`paired`]) for a prefill side's shadow
/// whose own run shed ([`Engine::shadow_side`]), its profile in the prefill's
/// place. The step reads every open class; among first partners the pair's
/// decision left those in `scratch.firsts`, so the two lists are swapped for the
/// call. [`PutBack`] restores them and the prefill buffer's mark (`mark`) on a
/// return and on a panic: a host catches each side's shadow by itself, so the
/// decode's shadow may run on this scratch behind a prefill's that panicked.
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

/// A decode shadow uses the live prefill. Each live alternate tries
/// its own partners among the same usable rows ([`Half::keep_partners`]).
pub(super) fn paired_decode(
    decode: &Half<'_>,
    classes: &[u32],
    pool: &PoolFacts<'_>,
    buf: &mut Buffers,
    retry: bool,
) -> Decision {
    decode.keep_partners(classes, buf, retry);
    if buf.is_empty() {
        let trace = trace_of(decode.index, decode.facts, pool, decode.rows, &[], &[]);
        return shed(reason_of(PARTNERS), PARTNERS, trace).of_side(PairSide::Decode);
    }
    decode.steered(pool, buf).of_side(PairSide::Decode)
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/framework/vetoed/tests.rs"]
mod tests;
