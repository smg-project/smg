//! A pair's decision: how the engine places a request on a prefill and a decode.

#[cfg(feature = "in-process")]
use smg_worker::overflow::PressureStatus;

use super::{
    binding_labels::{debug_assert_held, debug_assert_sides_held},
    carries_a_column, classed, counts_no_place, filter, keeps_its_first, live_sides,
    number_not_counted, places, reason_of, rows_not_written, run_pair_side, run_profile_joined,
    run_side, shed, target_missed, undecided, vetoed, written, AllVetoed, AscendingMask, Count,
    Engine, Entry, Filter, Half, PairPools, PairTable, Planned, Scratch, Set, ShedOver,
    UNWRITTEN_ROOM,
};
#[cfg(feature = "in-process")]
use super::{
    fold_survivors,
    pair_classes::PartnerClasses,
    pair_pools::{LocalAdmits, OverflowLookup},
    run_side_drawn_written, score_survivors, single_emptied, Buffers, DrawnPair, DrawnSide, Marks,
    PairDrawn, PairFallback, RefusedPlaces, RowTests, WRITTEN_PAIR_FROM,
};
use crate::{
    document::spec::PdOverflowSpec,
    engine::{
        decision::{
            Decision, LiftedVeto, PairSide, Pick, Placing, Shed, ShedReason, Survivors, Target,
            Targets, Trace, AFFINITY_COLUMN, BINDING, MAX_TARGETS, NO_STAGE, PARTNERED, PARTNERS,
            PREFILL_GONE,
        },
        demands::{DemandFacts, Demands},
        sticky_sessions::SessionVerdict,
        view::{Candidate, Constraints, PoolFacts, RequestFacts, WorkerId},
    },
    stages::{
        filters::{HasCapacity, NotOverloaded},
        pickers::target_of,
    },
};
#[cfg(feature = "in-process")]
use crate::{engine::view::Phase, Draw};

mod shadow;

#[cfg(feature = "in-process")]
#[inline]
fn states_more_than_its_lists(facts: &RequestFacts<'_>, cx: &Constraints<'_>) -> bool {
    !facts.session_key.is_none() || carries_a_column(facts) || counts_no_place(cx)
}

#[inline]
pub(crate) fn prefill_row(
    prefills: &[Candidate],
    (id, position): (WorkerId, u32),
) -> Option<&Candidate> {
    if let [only] = prefills {
        return (only.id == id).then_some(only);
    }
    if let Some(row) = prefills.get(position as usize).filter(|row| row.id == id) {
        return Some(row);
    }
    prefills.iter().find(|row| row.id == id)
}

#[cfg(feature = "in-process")]
mod kept {
    use std::cell::Cell;

    use super::*;

    #[inline]
    pub(in crate::engine::framework) fn prefill_classes_key(classes: &[u32]) -> u32 {
        if classes.is_empty() {
            return 0;
        }
        classes
            .iter()
            .fold(0x811c_9dc5_u32, |h, &v| (h ^ v).wrapping_mul(0x0100_0193))
            .max(1)
    }

    #[cold]
    #[inline(never)]
    pub(in crate::engine::framework) fn prefill_set_key(
        classes: &[u32],
        places: Option<&[u32]>,
        rows: usize,
    ) -> u32 {
        let key = prefill_classes_key(classes);
        let Some(places) = places
            .filter(|p| key != 0 && !(p.len() == rows && p.iter().copied().eq(0..rows as u32)))
        else {
            return key;
        };
        (key ^ prefill_classes_key(places).rotate_left(13))
            .wrapping_mul(0x0100_0193)
            .max(1)
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct PrefillOrigin {
        pub(crate) profile: u16,
        pub(crate) set_key: u32,
    }

    /// Decode profile and partner-list selection of a pick that consumed a normal decode turn.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct DecodeOrigin {
        pub(crate) profile: u16,
        pub(crate) among_first: bool,
    }

    /// Normal decode turn lent across one retry ask of the same placing call.
    #[cfg(test)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct DecodeTurn {
        pub(crate) place: u32,
        pub(crate) profile: u16,
        pub(crate) partners_id: u32,
    }

    pub(crate) type PairTurns = (Option<PrefillOrigin>, Option<DecodeOrigin>);

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct KeptTurn {
        pub(crate) prefill: bool,
        pub(crate) place: u32,
        pub(crate) profile: u16,
        pub(crate) key: u32,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum LeftTurn {
        Prefill(u32, PrefillOrigin),
        Decode((u32, u32), DecodeOrigin),
    }

    thread_local! {
        static LEFT: Cell<Option<LeftTurn>> = const { Cell::new(None) };
        static LOST: Cell<Option<(KeptTurn, *const [WorkerId])>> = const { Cell::new(None) };
    }

    /// Restores the outer call's lent turn when dropped.
    pub(crate) struct Lent(Option<(KeptTurn, *const [WorkerId])>);

    impl Lent {
        pub(crate) fn leave(lost: Option<LeftTurn>) {
            LEFT.set(lost);
        }

        pub(crate) fn left() -> Option<LeftTurn> {
            LEFT.take()
        }

        #[cfg(test)]
        pub(crate) fn of(turn: Option<DecodeTurn>, missed: &[WorkerId]) -> Self {
            let kept = turn.map(|t| KeptTurn {
                prefill: false,
                place: t.place,
                profile: t.profile,
                key: t.partners_id,
            });
            Self::turn(kept, missed)
        }

        pub(crate) fn turn(turn: Option<KeptTurn>, missed: &[WorkerId]) -> Self {
            Self(LOST.replace(turn.map(|t| (t, std::ptr::from_ref(missed)))))
        }
    }

    impl Drop for Lent {
        fn drop(&mut self) {
            LOST.set(self.0);
        }
    }

    #[cold]
    #[inline(never)]
    pub(in crate::engine::framework) fn kept_turn(
        prefill: bool,
        index: u16,
        profile: Planned<'_>,
        cx: &Constraints<'_>,
        key: u32,
    ) -> Option<u32> {
        let (turn, missed) = LOST.get()?;
        let ok = turn.prefill == prefill
            && std::ptr::eq(missed, cx.excluded)
            && turn.profile == index
            && turn.key != 0
            && turn.key == key
            && keeps_its_first(profile);
        ok.then_some(turn.place)
    }

    #[cold]
    #[inline(never)]
    pub(in crate::engine::framework) fn kept_decode(
        index: u16,
        profile: Planned<'_>,
        cx: &Constraints<'_>,
        partners_id: u32,
    ) -> Option<u32> {
        kept_turn(false, index, profile, cx, partners_id)
    }

    #[cold]
    #[inline(never)]
    pub(in crate::engine::framework) fn side_asked_again<const TOP: bool>(
        (profile, index): (Planned<'_>, u16),
        (facts, pool, cx): (&RequestFacts<'_>, &PoolFacts<'_>, &Constraints<'_>),
        set: Set<'_>,
        buf: &mut Buffers,
        turns: bool,
        partners: Option<(&PairPools<'_>, u32, bool)>,
        room: &mut Decision,
    ) {
        let key = match partners {
            Some((pools, class, firsts)) => pools.partner_id(class, firsts),
            None => set
                .partnered
                .map_or(0, |c| prefill_set_key(c, cx.places, set.candidates.len())),
        };
        let Some(kept) = (!buf.turnless)
            .then(|| kept_turn(TOP, index, profile, cx, key))
            .flatten()
        else {
            return run_side::<true, TOP>(
                profile, index, facts, pool, set, cx, buf, None, turns, room,
            );
        };
        let rows = set.candidates;
        let emptied = (!fold_survivors(facts, set, cx, buf))
            .then(|| filter(profile, facts, cx, buf, set))
            .flatten();
        let lifted = emptied.map_or(LiftedVeto::None, |_| buf.lifted);
        let pick = (lifted != LiftedVeto::Liveness)
            .then(|| buf.keep_place::<TOP>(profile, index, facts, pool, rows, kept, lifted))
            .flatten();
        *room = match (pick, emptied) {
            (Some(pick), _) => pick,
            (None, Some(by)) => single_emptied(profile, index, facts, pool, rows, by, buf, None),
            (None, None) => score_survivors(profile, index, facts, pool, rows, buf, None),
        };
    }
}

#[cfg(all(test, feature = "in-process"))]
pub(crate) use kept::DecodeTurn;
#[cfg(feature = "in-process")]
pub(super) use kept::{
    kept_decode, kept_turn, prefill_classes_key, prefill_set_key, side_asked_again,
};
#[cfg(feature = "in-process")]
pub(crate) use kept::{DecodeOrigin, KeptTurn, LeftTurn, Lent, PairTurns, PrefillOrigin};
#[derive(Clone, Copy, Debug)]
pub(crate) enum FollowsBy {
    #[cfg(feature = "in-process")]
    Pair(bool),
    Seed(u64),
    Request,
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "decode side inputs and health predicate shared by hot and cold paths"
)]
fn open_decodes(
    decode_profile: Planned<'_>,
    decode_facts: &RequestFacts<'_>,
    decodes: &[Candidate],
    decode_cx: &Constraints<'_>,
    table: &PairTable<'_>,
    asked_whole: bool,
    scratch: &mut Scratch,
    mut healthy: impl FnMut(&Candidate) -> bool,
) -> u32 {
    let mut open = places::rows(decodes, decode_cx)
        .filter(move |d| {
            d.pair_class != 0
                && healthy(d)
                && decode_profile
                    .hard_filters()
                    .all(|f| f.keep(decode_facts, d, decode_cx))
        })
        .map(|d| d.pair_class);
    let key = table.partnered(open.by_ref(), &mut scratch.classes, &mut scratch.marks);
    // A filter the engine does not hold itself is asked about every decode all the same, in the
    // pass's order: what it keeps of its asks stands.
    if asked_whole {
        open.for_each(drop);
    }
    key
}

#[cold]
#[inline(never)]
fn open_healthy_decodes(
    decode_profile: Planned<'_>,
    decode_facts: &RequestFacts<'_>,
    decodes: &[Candidate],
    decode_cx: &Constraints<'_>,
    table: &PairTable<'_>,
    asked_whole: bool,
    scratch: &mut Scratch,
) -> u32 {
    open_decodes(
        decode_profile,
        decode_facts,
        decodes,
        decode_cx,
        table,
        asked_whole,
        scratch,
        healthy_cursor(decode_cx),
    )
}

fn healthy_cursor<'a>(cx: &Constraints<'a>) -> impl FnMut(&Candidate) -> bool + 'a {
    let mut mask = AscendingMask::new(cx.stalled);
    let stalled = !cx.stalled.is_empty();
    move |row| row.health.routable_ignoring_overload() && !(stalled && mask.contains(row.position))
}

#[inline]
fn load_stats(candidate: &Candidate) -> (u16, u32) {
    candidate.load.map_or((0, 0), |l| {
        (l.kv_usage_permille, l.running.saturating_add(l.queued))
    })
}

#[inline]
fn overflow_worker_load(
    facts: &RequestFacts<'_>,
    candidate: &Candidate,
    #[cfg(feature = "in-process")] lookup: Option<OverflowLookup<'_>>,
) -> u32 {
    let in_flight = {
        #[cfg(feature = "in-process")]
        {
            lookup.map_or_else(
                || facts.in_flight(candidate),
                |ov| ov.live_in_flight(candidate.position, facts.in_flight(candidate)),
            )
        }
        #[cfg(not(feature = "in-process"))]
        {
            facts.in_flight(candidate)
        }
    };
    let active = in_flight.max(candidate.load.map_or(0, |l| l.running));
    active.saturating_add(candidate.load.map_or(0, |l| l.queued))
}

/// Cap per-request in-order overflow probes and fallback pressure checks.
const MAX_OVERFLOW_PROBES: usize = 32;

/// Extra rotating probes in the unprobed tail after all [`MAX_OVERFLOW_PROBES`] ranked probes fail.
#[cfg(feature = "in-process")]
const MAX_TAIL_PROBES: usize = 8;

/// Cap ranked entries read per request, counting out-of-scope and unroutable ones.
#[cfg(feature = "in-process")]
const MAX_RANKED_SCANS: usize = 4 * MAX_OVERFLOW_PROBES;

#[cfg(all(test, feature = "in-process"))]
pub(crate) const MAX_RANKED_SCANS_FOR_TEST: usize = MAX_RANKED_SCANS;

#[cfg(all(test, feature = "in-process"))]
std::thread_local! {
    static RANKED_OVERFLOW_SCANS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static BEFORE_PD_OVERFLOW_HOOK: std::cell::Cell<Option<fn()>> = const { std::cell::Cell::new(None) };
}

#[cfg(all(test, feature = "in-process"))]
pub(crate) fn reset_ranked_overflow_scans_for_test() {
    RANKED_OVERFLOW_SCANS.set(0);
}

#[cfg(all(test, feature = "in-process"))]
pub(crate) fn ranked_overflow_scans_for_test() -> usize {
    RANKED_OVERFLOW_SCANS.get()
}

#[cfg(all(test, feature = "in-process"))]
pub(crate) fn set_before_pd_overflow_hook_for_test(hook: Option<fn()>) {
    BEFORE_PD_OVERFLOW_HOOK.set(hook);
}

enum PressureCheck {
    Pressured,
    NotPressured,
    #[cfg(feature = "in-process")]
    Retired,
}

fn decode_pool_surging(
    decodes: &[Candidate],
    decode_cx: &Constraints<'_>,
    #[cfg(feature = "in-process")] lookup: Option<OverflowLookup<'_>>,
    #[cfg(feature = "in-process")] retry_on_retired: bool,
    surge_permille: u16,
) -> PressureCheck {
    #[cfg(feature = "in-process")]
    if let Some(ov) = lookup {
        match ov.pressure_status(decode_cx) {
            PressureStatus::Pressured(true) => return PressureCheck::Pressured,
            PressureStatus::Pressured(false) => return PressureCheck::NotPressured,
            PressureStatus::Retired if retry_on_retired => return PressureCheck::Retired,
            PressureStatus::Retired | PressureStatus::Fallback => {}
        }
    }
    let mut alive = false;
    for (probed, row) in places::rows(decodes, decode_cx).enumerate() {
        if probed == MAX_OVERFLOW_PROBES {
            return PressureCheck::NotPressured;
        }
        if !row.health.routable_ignoring_overload() || decode_cx.masks(row.position) {
            continue;
        }
        alive = true;
        if load_stats(row).0 < surge_permille {
            return PressureCheck::NotPressured;
        }
    }
    if alive {
        PressureCheck::Pressured
    } else {
        PressureCheck::NotPressured
    }
}

fn prefill_pool_saturated(
    facts: &RequestFacts<'_>,
    prefills: &[Candidate],
    cx: &Constraints<'_>,
    #[cfg(feature = "in-process")] lookup: Option<OverflowLookup<'_>>,
    #[cfg(feature = "in-process")] retry_on_retired: bool,
    threshold: u32,
) -> PressureCheck {
    #[cfg(feature = "in-process")]
    if let Some(ov) = lookup {
        match ov.pressure_status(cx) {
            PressureStatus::Pressured(true) => return PressureCheck::Pressured,
            PressureStatus::Pressured(false) => return PressureCheck::NotPressured,
            PressureStatus::Retired if retry_on_retired => return PressureCheck::Retired,
            PressureStatus::Retired | PressureStatus::Fallback => {}
        }
    }
    let mut alive = false;
    for (probed, row) in places::rows(prefills, cx).enumerate() {
        if probed == MAX_OVERFLOW_PROBES {
            return PressureCheck::NotPressured;
        }
        if !row.health.routable_ignoring_overload() || cx.masks(row.position) {
            continue;
        }
        alive = true;
        if !row.health.overloaded
            && overflow_worker_load(
                facts,
                row,
                #[cfg(feature = "in-process")]
                lookup,
            ) < threshold
        {
            return PressureCheck::NotPressured;
        }
    }
    if alive {
        PressureCheck::Pressured
    } else {
        PressureCheck::NotPressured
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "bounded stack selection applying hard filters, combined-phase demands, and capability checks"
)]
fn select_overflow_targets(
    side: PairSide,
    profile: Planned<'_>,
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    cx: &Constraints<'_>,
    #[cfg(feature = "in-process")] lookup: Option<OverflowLookup<'_>>,
    demand_facts: Option<&[DemandFacts]>,
    local_demands: Demands,
    #[cfg(feature = "in-process")] local_admits: Option<LocalAdmits<'_>>,
    ceiling_permille: u16,
    check_capacity: impl Fn(&Candidate) -> bool,
) -> Option<(Targets, Survivors)> {
    struct TargetPick {
        best: [Option<(u16, u32, u32, Target)>; MAX_TARGETS],
        len: usize,
        eligible: u32,
        stopped_early: bool,
    }
    let mut pick = TargetPick {
        best: [None; MAX_TARGETS],
        len: 0,
        eligible: 0,
        stopped_early: false,
    };
    #[cfg(feature = "in-process")]
    let indexed_targets = lookup.and_then(|ov| ov.targets_for(cx));
    let consider = |pick: &mut TargetPick, row: &Candidate, sorted: bool| -> bool {
        let (kv, reported_load) = load_stats(row);
        if kv > ceiling_permille {
            return sorted;
        }
        if sorted
            && pick.len == MAX_TARGETS
            && pick.best[MAX_TARGETS - 1]
                .is_some_and(|last| (kv, reported_load, row.position) >= (last.0, last.1, last.2))
        {
            pick.stopped_early = true;
            return true;
        }
        if !row.local_overflow
            || !row.health.routable()
            || cx.masks(row.position)
            || !check_capacity(row)
            || cx.excluded.contains(&row.id)
            || facts.tried.contains(&row.id)
        {
            return false;
        }
        if !local_demands.is_none() {
            let worker_facts = demand_facts
                .and_then(|slice| slice.get(row.position as usize))
                .copied()
                .unwrap_or_default();
            if local_demands.unmet_by(row.vision, worker_facts).is_some() {
                return false;
            }
        }
        #[cfg(feature = "in-process")]
        if let Some(admits) = local_admits {
            if !admits.keep(side, row.position) {
                return false;
            }
        }
        if !profile
            .hard_filters()
            .all(|filter| filter.keep(facts, row, cx))
        {
            return false;
        }
        pick.eligible = pick.eligible.saturating_add(1);
        let key = (
            kv,
            overflow_worker_load(
                facts,
                row,
                #[cfg(feature = "in-process")]
                lookup,
            ),
            row.position,
        );
        let entry = (key.0, key.1, key.2, target_of(row));
        let mut pos = pick.len;
        while pos > 0 {
            if let Some(prev) = pick.best[pos - 1] {
                if (prev.0, prev.1, prev.2) <= key {
                    break;
                }
                if pos < MAX_TARGETS {
                    pick.best[pos] = Some(prev);
                }
                pos -= 1;
            } else {
                break;
            }
        }
        if pos < MAX_TARGETS {
            pick.best[pos] = Some(entry);
            if pick.len < MAX_TARGETS {
                pick.len += 1;
            }
        }
        false
    };
    #[cfg(feature = "in-process")]
    let fallback_scope_budget = match (indexed_targets, cx.places) {
        (None, _) | (Some((_, false)), None) => Some(MAX_OVERFLOW_PROBES),
        (Some((all_targets, false)), Some(allowed))
            if allowed.len() <= MAX_OVERFLOW_PROBES && all_targets.len() > allowed.len() =>
        {
            Some(MAX_OVERFLOW_PROBES)
        }
        (Some((targets, exact)), places) => {
            let scope_filter = places.filter(|_| !exact);
            let mut scanned = 0usize;
            let mut probed = 0usize;
            let mut probed_pos = [0u32; MAX_OVERFLOW_PROBES];
            for &(_kv, _load, pos) in targets {
                if scanned == MAX_RANKED_SCANS || probed == MAX_OVERFLOW_PROBES {
                    pick.stopped_early = true;
                    break;
                }
                scanned += 1;
                #[cfg(test)]
                RANKED_OVERFLOW_SCANS.set(RANKED_OVERFLOW_SCANS.get() + 1);
                if scope_filter.is_some_and(|allowed| allowed.binary_search(&pos).is_err()) {
                    continue;
                }
                let Some(row) = candidates.get(pos as usize) else {
                    continue;
                };
                // A stalled or masked row costs a scan, not a probe, so it cannot hide a healthy one.
                if !row.health.routable() || cx.masks(row.position) {
                    continue;
                }
                if !exact {
                    probed_pos[probed] = pos;
                }
                probed += 1;
                if consider(&mut pick, row, true) {
                    break;
                }
            }
            if pick.len == 0 && pick.stopped_early {
                let tail_budget = MAX_OVERFLOW_PROBES.saturating_sub(probed) + MAX_TAIL_PROBES;
                if exact {
                    let tail = &targets[scanned..];
                    if tail.len() > tail_budget {
                        let start = (facts.seed as usize) % tail.len();
                        for offset in 0..tail_budget {
                            let pos = tail[(start + offset) % tail.len()].2;
                            if let Some(row) = candidates.get(pos as usize) {
                                let _ = consider(&mut pick, row, false);
                            }
                        }
                    } else {
                        for &(_kv, _load, pos) in tail {
                            if let Some(row) = candidates.get(pos as usize) {
                                let _ = consider(&mut pick, row, false);
                            }
                        }
                    }
                    None
                } else if let Some(allowed) = places {
                    if !allowed.is_empty() {
                        let seen = &probed_pos[..probed];
                        let start = (facts.seed as usize) % allowed.len();
                        let max_steps = allowed.len().min(tail_budget + probed);
                        let mut used = 0usize;
                        for offset in 0..max_steps {
                            if used == tail_budget {
                                break;
                            }
                            let pos = allowed[(start + offset) % allowed.len()];
                            if seen.contains(&pos) {
                                continue;
                            }
                            used += 1;
                            if let Some(row) = candidates.get(pos as usize) {
                                let _ = consider(&mut pick, row, false);
                            }
                        }
                    }
                    None
                } else {
                    Some(tail_budget)
                }
            } else {
                None
            }
        }
    };
    #[cfg(not(feature = "in-process"))]
    let fallback_scope_budget = Some(MAX_OVERFLOW_PROBES);
    if let Some(budget) = fallback_scope_budget {
        match cx.places {
            Some(allowed) if allowed.len() > budget => {
                pick.stopped_early = true;
                let start = (facts.seed as usize) % allowed.len();
                for offset in 0..budget {
                    let pos = allowed[(start + offset) % allowed.len()];
                    if let Some(row) = candidates.get(pos as usize) {
                        let _ = consider(&mut pick, row, false);
                    }
                }
            }
            None if candidates.len() > budget => {
                pick.stopped_early = true;
                let start = (facts.seed as usize) % candidates.len();
                for offset in 0..budget {
                    let row = &candidates[(start + offset) % candidates.len()];
                    let _ = consider(&mut pick, row, false);
                }
            }
            _ => {
                for row in places::rows(candidates, cx) {
                    let _ = consider(&mut pick, row, false);
                }
            }
        }
    }
    if pick.len == 0 {
        return None;
    }
    let mut targets = Targets::new();
    targets.set_local_side(side);
    for item in pick.best.into_iter().take(pick.len).flatten() {
        targets.push(item.3);
    }
    let survivors = if pick.stopped_early {
        Survivors::NOT_COUNTED
    } else {
        Survivors::counted(pick.eligible)
    };
    Some((targets, survivors))
}

#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "evaluates both opened side profiles, pools, and constraints for local overflow"
)]
fn try_pd_overflow(
    overflow: &PdOverflowSpec,
    plan: super::Plan,
    facts: &RequestFacts<'_>,
    prefill_facts: &RequestFacts<'_>,
    decode_facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    pools: &PairPools<'_>,
    prefills: &[Candidate],
    decodes: &[Candidate],
    cx: &Constraints<'_>,
    decode_cx: &Constraints<'_>,
    [prefill_profile, decode_profile]: [Planned<'_>; 2],
    [prefill_index, decode_index]: [u16; 2],
    #[cfg(feature = "in-process")] scratch: &mut Scratch,
    room: &mut Decision,
) -> bool {
    if !cx.allow_local_overflow
        || plan != super::Plan::PdPair
        || pools.part
        || cx.target_worker.is_some()
        || decode_cx.target_worker.is_some()
    {
        return false;
    }
    #[cfg(all(test, feature = "in-process"))]
    if let Some(hook) = BEFORE_PD_OVERFLOW_HOOK.get() {
        hook();
    }
    let ov = pools.overflow.copied().unwrap_or_default();
    match decode_pool_surging(
        decodes,
        decode_cx,
        #[cfg(feature = "in-process")]
        ov.decode_overflow,
        #[cfg(feature = "in-process")]
        ov.retry_on_retired,
        overflow.decode_surge_kv_threshold_permille,
    ) {
        #[cfg(feature = "in-process")]
        PressureCheck::Retired => {
            scratch.set_overflow_retired(true);
            return true;
        }
        PressureCheck::Pressured => {
            #[cfg(feature = "in-process")]
            if ov.retry_on_retired && ov.prefill_overflow.is_some_and(|side| side.retired) {
                scratch.set_overflow_retired(true);
                return true;
            }
            if let Some((targets, survivors)) = select_overflow_targets(
                PairSide::Prefill,
                prefill_profile,
                prefill_facts,
                prefills,
                cx,
                #[cfg(feature = "in-process")]
                ov.prefill_overflow,
                ov.prefill_demands,
                ov.local_demands,
                #[cfg(feature = "in-process")]
                ov.local_admits,
                overflow.prefill_kv_ceiling_permille,
                |row| row.has_capacity,
            ) {
                *room = Decision::Pick(Pick {
                    targets,
                    trace: Trace {
                        profile: prefill_index,
                        survivors,
                        seed: facts.seed,
                        generation: pool.generation,
                        ..Trace::default()
                    },
                    session_verdict: SessionVerdict::None,
                });
                return true;
            }
        }
        PressureCheck::NotPressured => {}
    }

    let prompt_tokens = ov
        .overflow_prompt_tokens
        .unwrap_or_else(|| facts.prompt_size());
    if prompt_tokens > 0 && prompt_tokens <= overflow.max_overflow_prompt_tokens {
        match prefill_pool_saturated(
            prefill_facts,
            prefills,
            cx,
            #[cfg(feature = "in-process")]
            ov.prefill_overflow,
            #[cfg(feature = "in-process")]
            ov.retry_on_retired,
            overflow.prefill_load_threshold,
        ) {
            #[cfg(feature = "in-process")]
            PressureCheck::Retired => {
                scratch.set_overflow_retired(true);
                return true;
            }
            PressureCheck::Pressured => {
                #[cfg(feature = "in-process")]
                if ov.retry_on_retired && ov.decode_overflow.is_some_and(|side| side.retired) {
                    scratch.set_overflow_retired(true);
                    return true;
                }
                if let Some((targets, survivors)) = select_overflow_targets(
                    PairSide::Decode,
                    decode_profile,
                    decode_facts,
                    decodes,
                    decode_cx,
                    #[cfg(feature = "in-process")]
                    ov.decode_overflow,
                    ov.decode_demands,
                    ov.local_demands,
                    #[cfg(feature = "in-process")]
                    ov.local_admits,
                    overflow.decode_kv_ceiling_permille,
                    |row| row.has_room,
                ) {
                    *room = Decision::Pick(Pick {
                        targets,
                        trace: Trace {
                            profile: decode_index,
                            survivors,
                            seed: facts.seed,
                            generation: pool.generation,
                            ..Trace::default()
                        },
                        session_verdict: SessionVerdict::None,
                    });
                    return true;
                }
            }
            PressureCheck::NotPressured => {}
        }
    }

    false
}

impl Engine {
    /// Pair class `0` is outside any pairing on either side, so a host that leaves the classes
    /// unset sheds instead of pairing all with all.
    #[inline]
    pub fn decide_pair(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        pools: PairPools<'_>,
        cx: &Constraints<'_>,
        decode_cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        let mut decision = undecided();
        self.decide_pair_into(facts, pool, pools, cx, decode_cx, scratch, &mut decision);
        debug_assert!(written(&decision), "{UNWRITTEN_ROOM}");
        decision
    }

    /// The call writes `room` on every road, whatever it held, and the caller reads the decision
    /// where it was written.
    #[expect(
        clippy::too_many_arguments,
        reason = "a pair's decision and the room its caller lends"
    )]
    pub(crate) fn decide_pair_into(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        pools: PairPools<'_>,
        cx: &Constraints<'_>,
        decode_cx: &Constraints<'_>,
        scratch: &mut Scratch,
        room: &mut Decision,
    ) {
        // A shed-over word an earlier decision left is cleared here ([`Scratch::shed_over`]).
        scratch.shed_over = None;
        #[cfg(feature = "in-process")]
        scratch.set_decode_turn(None);
        scratch.single.reset_exclusions();
        scratch.decode.reset_exclusions();
        let bare = Trace {
            seed: facts.seed,
            generation: pool.generation,
            ..Trace::default()
        };
        if carries_a_column(facts) {
            *room = shed(ShedReason::PolicyDeclined, AFFINITY_COLUMN, bare);
            return;
        }
        if counts_no_place(decode_cx) {
            *room = number_not_counted(bare, bare.profile);
            return;
        }
        let (Some((prefills, prefill_facts)), Some((decodes, decode_facts))) = (
            pools.side(PairSide::Prefill, facts),
            pools.side(PairSide::Decode, facts),
        ) else {
            *room = shed(ShedReason::PolicyDeclined, AFFINITY_COLUMN, bare);
            return;
        };
        let entry = self.pair_entry_of(facts);
        // A binding that names no side keeps none, and neither does a request no binding takes: the
        // place an earlier decision left is forgotten here.
        scratch.found = entry.and_then(|entry| entry.sides);
        let Some(entry) = entry else {
            *room = shed(ShedReason::PolicyDeclined, BINDING, bare);
            return;
        };
        debug_assert_sides_held(entry.labels, [(prefills, cx), (decodes, decode_cx)]);
        let (binding, vetoed) = (&entry.binding, entry.vetoed);
        let canary = entry.canary.as_ref().filter(|canary| canary.takes(facts));
        let sides = canary.map_or_else(|| live_sides(binding), |canary| canary.sides());
        let ([prefill_index, decode_index], canary) = (sides, canary.is_some());
        let (Some(prefill_profile), Some(decode_profile)) =
            (self.planned(prefill_index), self.planned(decode_index))
        else {
            *room = shed(ShedReason::PolicyDeclined, BINDING, bare);
            return;
        };
        let prefill_shown = self.marks[usize::from(prefill_index)].scoped();
        let decode_shown = self.marks[usize::from(decode_index)].scoped();
        if (prefill_shown && !cx.stalled.is_empty())
            || (decode_shown && !decode_cx.stalled.is_empty())
        {
            let prefill = prefill_shown && !cx.stalled.is_empty();
            let declining = if prefill { prefill_index } else { decode_index };
            *room = rows_not_written(bare, declining);
            return;
        }
        let _prefill_opened =
            prefill_shown.then(|| prefill_profile.open(&prefill_facts, prefills, pool));
        let _decode_opened =
            decode_shown.then(|| decode_profile.open(&decode_facts, decodes, pool));
        if let Some(overflow) = self.pd_overflow.as_deref() {
            if try_pd_overflow(
                overflow,
                binding.plan,
                facts,
                &prefill_facts,
                &decode_facts,
                pool,
                &pools,
                prefills,
                decodes,
                cx,
                decode_cx,
                [prefill_profile, decode_profile],
                [prefill_index, decode_index],
                #[cfg(feature = "in-process")]
                scratch,
                room,
            ) {
                return;
            }
        }
        debug_assert!(
            pools.table.validate().is_ok(),
            "the pair table is not valid: {}",
            pools
                .table
                .validate()
                .map_or_else(|clause| clause.to_string(), |()| String::new())
        );
        // The prefill pool narrows to prefills with a partner the decode hard filters keep, before
        // the prefill picker truncates to its targets, so a pair that exists is found.
        let decode_healthy = self.session_needs_healthy(binding, decode_index, true, &decode_facts);
        let table = pools.table;
        let asked_whole = self.row_tests[usize::from(decode_index)].is_none();
        let mut key = if decode_healthy {
            open_healthy_decodes(
                decode_profile,
                &decode_facts,
                decodes,
                decode_cx,
                &table,
                asked_whole,
                scratch,
            )
        } else {
            open_decodes(
                decode_profile,
                &decode_facts,
                decodes,
                decode_cx,
                &table,
                asked_whole,
                scratch,
                |_| true,
            )
        };
        if scratch.classes.is_empty() {
            let whole = Set::side(decodes, None, None)
                .ruled(vetoed)
                .with_healthy(decode_healthy);
            let buf = &mut scratch.decode;
            let emptied = filter(decode_profile, &decode_facts, decode_cx, buf, whole);
            let lifted = !buf.is_empty() && buf.lifted == LiftedVeto::Overload;
            if emptied.is_some() && lifted {
                let all = RequestFacts {
                    tried: &[],
                    ..decode_facts
                };
                let pass = Constraints {
                    overload_lifted: true,
                    ..*decode_cx
                };
                let hard = || decode_profile.hard_filters();
                let mut healthy = healthy_cursor(&pass);
                let mut kept = places::rows(decodes, decode_cx)
                    .filter(|d| {
                        d.pair_class != 0
                            && (!decode_healthy || healthy(d))
                            && hard().all(|f| f.keep(&all, d, &pass))
                    })
                    .map(|d| d.pair_class);
                key = table.partnered(kept.by_ref(), &mut scratch.classes, &mut scratch.marks);
                if asked_whole {
                    kept.for_each(drop);
                }
            }
        }
        scratch.single.no_lift();
        // The lifted constraints are a second value beside the stated ones, which the pair's
        // default still reads: it judges the pool with no lift.
        let lifted_run = self.weighing_lift(prefill_index, vetoed, cx);
        let run_cx = lifted_run.as_ref().unwrap_or(cx);
        debug_assert!(
            pools.first.within(&pools.table).is_ok(),
            "the first partners do not stand within the pair table: {:?}",
            pools.first.within(&pools.table)
        );
        let firsts_key = pools
            .first
            .open(&pools.table, &scratch.marks, &mut scratch.firsts);
        let mut firsts = firsts_key != 0;
        let prefill_fold = || self.row_tests[usize::from(prefill_index)];
        let placed = self.places_side(entry, prefill_index, PairSide::Prefill, &prefill_facts);
        let mut prefill_full = false;
        let mut prefill = if placed {
            self.placed_prefill::<false>(
                (firsts, binding.shadow.is_some()),
                binding,
                (prefill_index, &prefill_profile),
                &prefill_facts,
                pool,
                (prefills, pools.prefill_places),
                run_cx,
                Some(&mut prefill_full),
                scratch,
            )
        } else {
            undecided()
        };
        if !placed {
            let shown: &[u32] = if firsts {
                &scratch.firsts
            } else {
                &scratch.classes
            };
            run_pair_side(
                prefill_profile,
                prefill_index,
                &prefill_facts,
                pool,
                Set::side(prefills, None, Some(shown)).folded(prefill_fold()),
                run_cx,
                &mut scratch.single,
                self.set_turns[usize::from(prefill_index)],
                &mut prefill,
            );
        }
        if firsts {
            let stands = match &prefill {
                Decision::Pick(_) => true,
                Decision::Shed(refused) if refused.reason != ShedReason::PolicyDeclined => {
                    let takes = Half::new(
                        prefill_profile,
                        prefill_index,
                        &prefill_facts,
                        prefills,
                        run_cx,
                    )
                    .with_healthy(self.session_needs_healthy(
                        binding,
                        prefill_index,
                        false,
                        &prefill_facts,
                    ));
                    if takes.waits_among(&scratch.firsts) {
                        let limit = HasCapacity.name();
                        *room =
                            shed(reason_of(limit), limit, refused.trace).of_side(PairSide::Prefill);
                        return;
                    }
                    false
                }
                _ => {
                    *room = prefill.of_side(PairSide::Prefill);
                    return;
                }
            };
            if stands {
                // The classes the prefill profile was shown stand in
                // `classes`, as a side's shadow reads them.
                std::mem::swap(&mut scratch.classes, &mut scratch.firsts);
                key = firsts_key;
            } else {
                firsts = false;
                let places =
                    self.places_side(entry, prefill_index, PairSide::Prefill, &prefill_facts);
                if places {
                    prefill = self.placed_prefill::<false>(
                        (false, binding.shadow.is_some()),
                        binding,
                        (prefill_index, &prefill_profile),
                        &prefill_facts,
                        pool,
                        (prefills, pools.prefill_places),
                        run_cx,
                        Some(&mut prefill_full),
                        scratch,
                    );
                } else {
                    run_pair_side(
                        prefill_profile,
                        prefill_index,
                        &prefill_facts,
                        pool,
                        Set::side(prefills, None, Some(&scratch.classes)).folded(prefill_fold()),
                        run_cx,
                        &mut scratch.single,
                        self.set_turns[usize::from(prefill_index)],
                        &mut prefill,
                    );
                }
            }
        }
        scratch.among_first = firsts;
        let decode_placed = self.places_side(entry, decode_index, PairSide::Decode, &decode_facts);
        let decode_half = || {
            Half::new(
                decode_profile,
                decode_index,
                &decode_facts,
                decodes,
                decode_cx,
            )
            .placed_by_rule(decode_placed)
            .with_healthy(decode_healthy)
        };
        if let Decision::Shed(prefill_shed) = &prefill {
            if prefill_shed.reason != ShedReason::PolicyDeclined {
                let first = prefill_index;
                let prefill_h =
                    self.session_needs_healthy(binding, prefill_index, false, &prefill_facts);
                let takes = Half::new(prefill_profile, first, &prefill_facts, prefills, run_cx)
                    .with_healthy(prefill_h);
                if takes.waits_among(&scratch.classes) {
                    let limit = HasCapacity.name();
                    *room = shed(reason_of(limit), limit, prefill_shed.trace)
                        .of_side(PairSide::Prefill);
                    return;
                }
                let sides = [
                    Half::new(prefill_profile, first, &prefill_facts, prefills, cx)
                        .placed_by_rule(placed)
                        .with_healthy(prefill_h),
                    decode_half(),
                ];
                let steers = vetoed == AllVetoed::Steer;
                if let Some(step) =
                    vetoed::paired::<false>(sides, &pools.table, steers, pool, scratch)
                {
                    prefill = step;
                } else {
                    let says = vetoed == AllVetoed::Shed;
                    let all = &scratch.firsts;
                    let pairs = |c: &Candidate| classed(all, c.pair_class);
                    let any_pairs = prefills.iter().any(pairs);
                    let unlifted =
                        |c: &Candidate| lifted_run.is_none() || sides[0].but_for_the_limit(c);
                    let (mut routable, mut pair_stands) = (0usize, false);
                    // Routable prefills' classes overwrite the classes with an open partner, which
                    // nothing below reads.
                    scratch.classes.clear();
                    for c in takes.places().filter(|c| takes.but_for_the_limit(c)) {
                        routable += 1;
                        if c.pair_class != 0 {
                            scratch.classes.push(c.pair_class);
                        }
                        pair_stands = pair_stands || (pairs(c) && unlifted(c));
                    }
                    scratch.classes.sort_unstable();
                    scratch.classes.dedup();
                    let judged = || {
                        if pair_stands {
                            (sides[1].count(sides[1].places()), ShedOver::Decodes)
                        } else {
                            let paired = sides[0].places().filter(|&c| pairs(c));
                            (sides[0].count(paired), ShedOver::Prefills)
                        }
                    };
                    let side = if pair_stands {
                        PairSide::Decode
                    } else if prefills.is_empty() || any_pairs {
                        PairSide::Prefill
                    } else {
                        PairSide::Decode
                    };
                    // Behind a part ([`PairPools::part`]) the gateway judges a wider list than this
                    // decision is handed, so no shed behind a part is made saturated by the count.
                    let part = pools.part;
                    let asked = (says && !part).then(&judged);
                    if let Some((Count::WhollyOver(_), over)) = asked {
                        let veto = NotOverloaded.name();
                        scratch.shed_over = Some(over);
                        let mut trace = prefill_shed.trace;
                        if over == ShedOver::Decodes {
                            trace.profile = decode_index;
                        }
                        *room = shed(reason_of(veto), veto, trace).of_side(side);
                        return;
                    }
                    let named = if routable == 0 {
                        let buf = &mut scratch.single;
                        Some(takes.emptied_limit_aside(buf).unwrap_or(NO_STAGE))
                    } else if scratch.classes.is_empty() {
                        Some(PARTNERED)
                    } else {
                        pools.table.listed(&mut scratch.classes, &mut scratch.marks);
                        let partners = Set::side(decodes, None, Some(&scratch.classes))
                            .with_healthy(decode_healthy);
                        let buf = &mut scratch.decode;
                        filter(decode_profile, &decode_facts, decode_cx, buf, partners)
                            .filter(|&stage| stage != NO_STAGE)
                    };
                    let reason = named.map_or(prefill_shed.reason, reason_of);
                    let keep_veto = part && says;
                    if reason == ShedReason::Saturated && keep_veto && named.is_some() {
                        let (read, over) = if routable == 0 {
                            let paired = takes.places().filter(|&c| pairs(c));
                            (takes.count(paired), ShedOver::Prefills)
                        } else {
                            (sides[1].count(sides[1].places()), ShedOver::Decodes)
                        };
                        if let Count::WhollyOver(_) = read {
                            scratch.shed_over = Some(over);
                        }
                    }
                    if reason == ShedReason::Saturated && !keep_veto {
                        let stage = if part {
                            PARTNERED
                        } else {
                            let (read, over) = asked.unwrap_or_else(&judged);
                            sides[usize::from(over == ShedOver::Decodes)].refused_room(read)
                        };
                        *room =
                            shed(ShedReason::NoEndpoints, stage, prefill_shed.trace).of_side(side);
                        return;
                    }
                    if let Some(stage) = named {
                        let mut trace = prefill_shed.trace;
                        if reason == ShedReason::Saturated && routable > 0 {
                            trace.profile = decode_index;
                        }
                        *room = shed(reason, stage, trace).of_side(side);
                        return;
                    }
                    *room = prefill.of_side(side);
                    return;
                }
            }
        }
        let Decision::Pick(prefill_pick) = &prefill else {
            *room = prefill.of_side(PairSide::Prefill);
            return;
        };
        let defaulted = scratch.single.lifted != LiftedVeto::None;
        #[cfg(feature = "in-process")]
        if !defaulted && self.takes_turns[usize::from(prefill_index)] {
            if !placed && !scratch.single.turnless {
                scratch.single.turned = Some(prefill_index);
            }
            if cx.places.is_some() && scratch.single.turned.is_some() {
                scratch.prefill_key = prefill_set_key(&scratch.classes, cx.places, prefills.len());
            }
        }
        #[cfg(feature = "in-process")]
        if scratch.single.turned.is_some() && scratch.prefill_key == 0 {
            scratch.prefill_key = key;
        }
        #[cfg(not(feature = "in-process"))]
        let _ = key;
        let lift_placed = !defaulted && lifted_run.is_some() && {
            let shown = Set::side(prefills, None, Some(&scratch.classes)).with_healthy(
                self.session_needs_healthy(binding, prefill_index, false, &prefill_facts),
            );
            let buf = &mut scratch.single;
            vetoed::all_vetoed(prefill_profile, &prefill_facts, shown, cx, buf)
        };
        let named_decode = !defaulted && decode_cx.target_worker.is_some();
        let mut last_shed: Option<Shed> = None;
        let mut decode_full = false;
        for prefill_target in prefill_pick.targets.iter() {
            // A target's position is the host's; a row outside the slice
            // costs that target its turn, never the process.
            let Some(class) = prefills
                .get(prefill_target.position as usize)
                .map(|c| c.pair_class)
            else {
                continue;
            };
            let classes = pools.partners(&class, firsts);
            let partners = Set::side(decodes, Some(classes), None).ruled(vetoed);
            if defaulted {
                #[cfg(feature = "in-process")]
                let kept = (!decode_cx.excluded.is_empty())
                    .then(|| {
                        kept_turn(
                            false,
                            decode_index,
                            decode_profile,
                            decode_cx,
                            pools.partner_id(class, firsts),
                        )
                    })
                    .flatten();
                #[cfg(not(feature = "in-process"))]
                let kept = None;
                *room = vetoed::paired_decode_with::<false>(
                    &decode_half(),
                    classes,
                    pool,
                    &mut scratch.decode,
                    last_shed.is_some(),
                    kept,
                );
                #[cfg(feature = "in-process")]
                if scratch.decode.lifted == LiftedVeto::Overload
                    && !decode_placed
                    && !scratch.decode.turnless
                    && matches!(room, Decision::Pick(_))
                {
                    scratch.decode.turned = Some(decode_index);
                }
            } else if decode_placed {
                #[cfg(feature = "in-process")]
                if self.takes_turns[usize::from(decode_index)] {
                    scratch.decode.partners = pools.partner_id(class, firsts);
                }
                *room = self.placed_side::<true, false>(
                    binding,
                    decode_index,
                    &decode_profile,
                    &decode_facts,
                    pool,
                    partners,
                    pools.decode_places,
                    decode_cx,
                    binding.decode_shadow.is_some(),
                    Some(&mut decode_full),
                    scratch,
                );
            } else {
                // The partners carry the decode profile's fold, as
                // the prefill side carries its own. The side's pick
                // stands under the prefill's trace below, so it names
                // no best row of its own.
                let fold = self.row_tests[usize::from(decode_index)];
                run_profile_joined(
                    decode_profile,
                    decode_index,
                    &decode_facts,
                    pool,
                    partners.folded(fold),
                    decode_cx,
                    &mut scratch.decode,
                    self.set_turns[usize::from(decode_index)],
                    #[cfg(feature = "in-process")]
                    (&pools, class, firsts),
                    room,
                );
            }
            match &mut *room {
                Decision::Pick(paired) => {
                    // Every field of a pick is named here, with no rest: a field added later fails
                    // this build until the pair says whose value it keeps.
                    let Pick {
                        targets,
                        trace,
                        session_verdict,
                    } = paired;
                    let placed = prefill_pick.targets.placing();
                    targets.pair_under(prefill_target, *session_verdict, placed, canary);
                    let lifted = trace.lifted;
                    *trace = prefill_pick.trace;
                    trace.lifted = match lifted {
                        LiftedVeto::None if lift_placed => LiftedVeto::Overload,
                        lifted => lifted,
                    };
                    *session_verdict = prefill_pick.session_verdict;
                    // Where the pair formed on another prefill than the one claimed, the claim
                    // moves to it here, ahead of any dispatch.
                    if let SessionVerdict::Claimed(claimed) = prefill_pick.session_verdict {
                        if claimed != prefill_target.id {
                            let (key, paired) = (prefill_facts.session(), prefill_target.id);
                            let at = prefill_facts.now_micros;
                            *session_verdict = self.sessions.move_claim(key, claimed, paired, at);
                        }
                    }
                    if prefill_pick.session_verdict == SessionVerdict::Respill {
                        let (key, at) = (prefill_facts.session(), prefill_facts.now_micros);
                        self.sessions.respilled(key, prefill_target.id, at);
                    }
                    return;
                }
                Decision::Shed(shed) => {
                    last_shed = Some(*shed);
                    if named_decode {
                        break;
                    }
                }
                // A queue returns with the prefill side's claim standing.
                // No stage issues one today.
                Decision::Queue(_) => return,
            }
        }
        // No prefill paired: the claim the prefill side's run made is
        // withdrawn, and the key's next request is placed again.
        if let SessionVerdict::Claimed(claimed) = prefill_pick.session_verdict {
            let (key, at) = (prefill_facts.session(), prefill_facts.now_micros);
            self.sessions.move_claim(key, claimed, WorkerId(0), at);
        }
        #[cfg(feature = "in-process")]
        scratch.set_decode_turn(None);
        *room = match last_shed {
            Some(last) if named_decode => target_missed(Decision::Shed(last)),
            Some(last) => Decision::Shed(last),
            None => shed(ShedReason::NoEndpoints, PARTNERS, prefill_pick.trace),
        }
        .of_side(PairSide::Decode);
    }

    /// Whether some binding's pair may be asked by its draw: what a pair's
    /// decision asks first, at one load ([`Self::pair_drawn_for`] asks the
    /// rest of the request's own binding).
    #[cfg(feature = "in-process")]
    pub(crate) const fn pairs_drawn(&self) -> bool {
        self.pairs_drawn
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn pairs_drawn_over(
        &self,
        rests: bool,
        rows: [usize; 2],
        facts: &RequestFacts<'_>,
        cx: &Constraints<'_>,
        classes: &PartnerClasses,
    ) -> bool {
        self.pairs_drawn_in[usize::from(rests)]
            && rows[0] >= WRITTEN_PAIR_FROM
            && rows[1] >= WRITTEN_PAIR_FROM
            && !states_more_than_its_lists(facts, cx)
            && classes.one_pair_over(rows[0], rows[1])
    }

    /// Asked before a record is written; answers the two profiles for the `PASS` kind alone.
    #[cfg(feature = "in-process")]
    pub(crate) fn pair_drawn_for<const PASS: bool>(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        rows: [usize; 2],
        cx: &Constraints<'_>,
    ) -> Option<PairDrawn<PASS>> {
        if states_more_than_its_lists(facts, cx) {
            return None;
        }
        let entry = self.pair_entry_of(facts)?;
        let kind = if PASS {
            DrawnPair::ItsPass
        } else {
            DrawnPair::Two
        };
        if entry.pair_drawn != kind {
            return None;
        }
        let binding = &entry.binding;
        let decode_index = binding.decode_profile.unwrap_or(binding.profile);
        for (index, rows) in [(binding.profile, rows[0]), (decode_index, rows[1])] {
            let at = usize::from(index);
            if rows < WRITTEN_PAIR_FROM
                || (self.marks[at].first() & (Marks::ENGINES | Marks::OWNS) != 0
                    && !pool.engines.is_empty())
            {
                return None;
            }
        }
        if self
            .weighing_lift(binding.profile, entry.vetoed, cx)
            .is_some()
        {
            return None;
        }
        Some(PairDrawn {
            profiles: [binding.profile, decode_index],
        })
    }

    /// Read `room` only on success; otherwise the whole pass rewrites it.
    #[cfg(feature = "in-process")]
    #[expect(
        clippy::too_many_arguments,
        reason = "the pair's inputs, both sides, the host's sets, scratch and both outputs"
    )]
    #[inline(never)]
    pub(crate) fn decide_pair_drawn<'a, const PASS: bool>(
        &self,
        drawn: PairDrawn<PASS>,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        prefills: DrawnSide<'_>,
        decodes: DrawnSide<'_>,
        refused_places: impl FnOnce() -> (Option<&'a dyn RefusedPlaces>, Option<&'a dyn RefusedPlaces>),
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
        room: &mut Decision,
        fallback: &mut PairFallback,
    ) -> bool {
        let PairDrawn {
            profiles: [prefill_index, decode_index],
        } = drawn;
        let tests_gate = |index: u16, phase| {
            self.row_tests[usize::from(index)].is_some_and(|tests| {
                tests.with(RowTests::held_by_a_pass(Phase::Single))
                    == tests.with(RowTests::held_by_a_pass(phase))
            })
        };
        let tests_capacity = tests_gate(prefill_index, Phase::Prefill);
        let tests_room = tests_gate(decode_index, Phase::Decode);
        let (prefill_set, decode_set) = if !PASS && (tests_capacity || tests_room) {
            refused_places()
        } else {
            (None, None)
        };
        let prefill_set = prefill_set
            .filter(|_| tests_capacity)
            .and_then(|set| set.with_open_count(prefills.0.len()));
        let decode_set = decode_set
            .filter(|_| tests_room)
            .and_then(|set| set.with_open_count(decodes.0.len()));
        scratch.shed_over = None;
        scratch.set_decode_turn(None);
        scratch.single.no_lift();
        let mut side_facts = *facts;
        side_facts.phase = Phase::Prefill;
        side_facts.named = None;
        side_facts.signal_cells = None;
        side_facts.decode_ring_positions = None;
        let mut prefill_room = undecided();
        let Some(prefill_pick) = run_side_drawn_written::<PASS, PASS>(
            self,
            (prefill_index, tests_capacity),
            &side_facts,
            pool,
            (prefills.0, &mut *prefills.1, &mut *prefills.2),
            prefill_set,
            cx,
            &mut scratch.single,
            &mut prefill_room,
            fallback,
        ) else {
            return false;
        };
        let Some(prefill_target) = prefill_pick.targets.first() else {
            return false;
        };
        side_facts.phase = Phase::Decode;
        side_facts.seed = Draw::new(facts.seed).next_u64();
        side_facts.ring_positions = facts.decode_ring_positions.unwrap_or(facts.ring_positions);
        let Some(paired) = run_side_drawn_written::<PASS, false>(
            self,
            (decode_index, tests_room),
            &side_facts,
            pool,
            decodes,
            decode_set,
            cx,
            &mut scratch.decode,
            room,
            fallback,
        ) else {
            return false;
        };
        let Pick {
            targets,
            trace,
            session_verdict,
        } = paired;
        let placed = prefill_pick.targets.placing();
        // No binding that names a canary is asked by its draw.
        targets.pair_under(prefill_target, *session_verdict, placed, false);
        let lifted = trace.lifted;
        *trace = prefill_pick.trace;
        trace.lifted = lifted;
        *session_verdict = prefill_pick.session_verdict;
        if self.takes_turns[usize::from(prefill_index)] && !scratch.single.turnless {
            let class = prefills.1[prefill_target.position as usize].pair_class;
            scratch.single.turned = (class != 0).then_some(prefill_index);
            scratch.prefill_key = prefill_classes_key(&[class]);
        }
        if self.takes_turns[usize::from(decode_index)] && !scratch.decode.turnless {
            scratch.set_decode_turn(Some(DecodeOrigin {
                profile: decode_index,
                among_first: false,
            }));
        }
        true
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn decide_over_an_empty_list(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        prefills: bool,
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        let none = PoolFacts {
            generation: pool.generation,
            ..PoolFacts::default()
        };
        let mut decision = self.decide_pair(facts, &none, PairPools::default(), cx, cx, scratch);
        if let Decision::Shed(shed) = &mut decision {
            if shed.side.is_some() && prefills {
                shed.side = Some(PairSide::Decode);
            }
        }
        decision
    }

    pub(crate) fn weighs(&self, index: u16) -> bool {
        let marks = self.marks.get(usize::from(index));
        marks.is_some_and(|marks| marks.weighs())
    }

    /// The veto would move a session off the prefill holding its prefix each time it crosses a
    /// threshold, so a weighing profile places among prefills over their thresholds too.
    fn weighing_lift<'a>(
        &self,
        index: u16,
        rule: AllVetoed,
        cx: &Constraints<'a>,
    ) -> Option<Constraints<'a>> {
        let weighs = rule == AllVetoed::Steer && self.weighs(index);
        if !weighs {
            return None;
        }
        Some(Constraints {
            overload_lifted: true,
            ..*cx
        })
    }

    /// `prefill`'s position is a hint: the prefill is found by id, and where two rows carry the id,
    /// a matching position selects that row over the first.
    #[expect(
        clippy::too_many_arguments,
        reason = "the request and the pair's pools, beside the pair the call is held by"
    )]
    pub fn decide_decode(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        pools: PairPools<'_>,
        prefill: (WorkerId, u32),
        first_decode: Option<(WorkerId, u16)>,
        decode_cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        let held = (prefill, first_decode, FollowsBy::Request);
        self.decode_again(facts, pool, pools, held, decode_cx, scratch)
    }

    /// [`Self::decide_decode`] for a caller that holds the seed of its pair's first decision
    /// ([`Trace::seed`]): `first_seed`.
    #[expect(
        clippy::too_many_arguments,
        reason = "the decode entry's inputs, beside the first decision's seed"
    )]
    pub fn decide_decode_held(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        pools: PairPools<'_>,
        prefill: (WorkerId, u32),
        first_decode: Option<(WorkerId, u16)>,
        first_seed: u64,
        decode_cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        let held = (prefill, first_decode, FollowsBy::Seed(first_seed));
        self.decode_again(facts, pool, pools, held, decode_cx, scratch)
    }

    #[inline]
    pub(crate) fn decode_again(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        pools: PairPools<'_>,
        (prefill, first_decode, follows): ((WorkerId, u32), Option<(WorkerId, u16)>, FollowsBy),
        decode_cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        scratch.decode.reset_exclusions();
        let bare = Trace {
            seed: facts.seed,
            generation: pool.generation,
            ..Trace::default()
        };
        if carries_a_column(facts) {
            return shed(ShedReason::PolicyDeclined, AFFINITY_COLUMN, bare);
        }
        let Some((decodes, mut decode_facts)) = pools.side(PairSide::Decode, facts) else {
            return shed(ShedReason::PolicyDeclined, AFFINITY_COLUMN, bare);
        };
        let entry = self.pair_entry_of(facts);
        let entry = entry.or_else(|| self.pair_first_taker(facts.model));
        scratch.found = entry.and_then(|entry| entry.sides);
        let Some(entry) = entry else {
            return shed(ShedReason::PolicyDeclined, BINDING, bare);
        };
        let binding = &entry.binding;
        let canary = entry.canary.as_ref();
        let canary = match follows {
            #[cfg(feature = "in-process")]
            FollowsBy::Pair(under) => canary.filter(|_| under),
            FollowsBy::Seed(seed) => canary.filter(|canary| canary.takes_again(facts, Some(seed))),
            FollowsBy::Request => canary.filter(|canary| canary.takes_again(facts, None)),
        };
        let index = canary.map_or_else(|| live_sides(binding), |canary| canary.sides())[1];
        let Some(profile) = self.planned(index) else {
            return shed(ShedReason::PolicyDeclined, BINDING, bare);
        };
        // The held prefill is looked for before any constraint is read: a
        // call whose prefill left the lists says so, whatever it states.
        let Some(prefill) = prefill_row(pools.prefills, prefill) else {
            let under = Trace {
                profile: index,
                ..bare
            };
            return shed(ShedReason::NoEndpoints, PREFILL_GONE, under).of_side(PairSide::Prefill);
        };
        let shown = self.marks[usize::from(index)].scoped();
        if shown && !decode_cx.stalled.is_empty() {
            return rows_not_written(bare, index);
        }
        if counts_no_place(decode_cx) {
            return number_not_counted(bare, index);
        }
        debug_assert_held(entry.labels, decodes, decode_cx);
        decode_facts.seed = facts.seed;
        let _opened = shown.then(|| profile.open(&decode_facts, decodes, pool));
        debug_assert!(
            pools.first.within(&pools.table).is_ok(),
            "the first partners do not stand within the pair table: {:?}",
            pools.first.within(&pools.table)
        );
        let class = prefill.pair_class;
        let first = pools.first.of(class);
        let firsts = !first.is_empty()
            && self.open_first_partner(
                entry,
                index,
                profile,
                &pools,
                class,
                first,
                &decode_facts,
                decode_cx,
            );
        scratch.among_first = firsts;
        let partners = pools.partners(&class, firsts);
        let placed = self.places_side(entry, index, PairSide::Decode, &decode_facts);
        let mut decision = if placed {
            let partners = Set::side(decodes, Some(partners), None).ruled(entry.vetoed);
            // The rule's run reads no `first_decode`: a session's first decision claimed its decode
            // in the session table, and the key's pin answers this call.
            self.placed_side::<true, false>(
                binding,
                index,
                &profile,
                &decode_facts,
                pool,
                partners,
                pools.decode_places,
                decode_cx,
                binding.decode_shadow.is_some(),
                None,
                scratch,
            )
        } else {
            undecided()
        };
        if !placed {
            let fold = self.row_tests[usize::from(index)];
            let partners = Set::side(decodes, Some(partners), None)
                .ruled(entry.vetoed)
                .folded(fold);
            run_side::<false, true>(
                profile,
                index,
                &decode_facts,
                pool,
                partners,
                decode_cx,
                &mut scratch.decode,
                first_decode.filter(|_| keeps_its_first(profile)),
                false,
                &mut decision,
            );
        }
        if let Decision::Pick(pick) = &mut decision {
            let decode = std::mem::take(&mut pick.session_verdict);
            pick.targets.pair_under(
                &target_of(prefill),
                decode,
                Placing::Stages as u8,
                canary.is_some(),
            );
            return decision;
        }
        if decode_cx.target_worker.is_some() {
            decision = target_missed(decision);
        }
        decision.of_side(PairSide::Decode)
    }

    #[cold]
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "the decode side's first-partner check split off decode_again's hot path"
    )]
    fn open_first_partner(
        &self,
        entry: &Entry,
        index: u16,
        profile: Planned<'_>,
        pools: &PairPools<'_>,
        class: u32,
        first: &[u32],
        decode_facts: &RequestFacts<'_>,
        decode_cx: &Constraints<'_>,
    ) -> bool {
        let decode_healthy = self.session_needs_healthy(&entry.binding, index, true, decode_facts);
        let decodes = pools.decodes;
        let hard = || profile.hard_filters();
        let open = |among: &[u32], facts: &RequestFacts<'_>, cx: &Constraints<'_>| {
            let mut healthy = healthy_cursor(cx);
            let mut kept = |d: &Candidate| {
                (!decode_healthy || healthy(d)) && hard().all(|f| f.keep(facts, d, cx))
            };
            places::rows(decodes, decode_cx).any(|d| classed(among, d.pair_class) && kept(d))
        };
        if open(first, decode_facts, decode_cx) {
            return true;
        }
        if entry.vetoed != AllVetoed::Steer || open(pools.table.of(&class), decode_facts, decode_cx)
        {
            return false;
        }
        let all = RequestFacts {
            tried: &[],
            ..*decode_facts
        };
        let pass = Constraints {
            overload_lifted: true,
            ..*decode_cx
        };
        open(first, &all, &pass)
    }
}
