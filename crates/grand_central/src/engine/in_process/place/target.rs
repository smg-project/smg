//! A request that names its worker by a number under the spec's target header; the number counts
//! from 0, in the lent list's order, the workers that meet its hard demands, are available, and the
//! route's rule takes.

use std::{cell::Cell, convert::Infallible, iter, slice, sync::Arc, thread::LocalKey};

use smg_worker::identity::basic::Worker;

use super::{super::request::shown, admitted, hold_to_rule, Call, Made, PlaceRequest, Unplaced};
use crate::{
    document::spec::AppliedSpec,
    engine::{
        decision::{PairSide, ShedReason, ADMITS, PLACES, TARGET_WORKER},
        decision_engine::DecisionRefused,
        framework::{Canary, EncodeItems, NumberHolds, ShedOver},
        in_process::{call::ASKS, lists::LentList, request::WorkerRule, Loaded},
        records::PoolRecords,
        view::{EngineIndex, HardExclusions, Phase},
        Demands, EncodeLists, PairLists, WorkerLists,
    },
    tracking::Placement,
};
#[cfg(feature = "controller")]
use crate::{
    engine::{
        decision::{Decision, Shed},
        in_process::pair::shed_over,
    },
    service::controller::gateway_places::StalledEngineLookup,
};

const fn missed(side: Option<PairSide>) -> Unplaced {
    Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: TARGET_WORKER,
        retry_after_secs: 1,
        side,
    }
}

const MISSED: Unplaced = missed(None);

fn held<'a>(
    placed: Result<Placement<'a>, Unplaced>,
    unsent: Option<PairSide>,
) -> Result<Placement<'a>, Unplaced> {
    placed.map_err(|unplaced| held_miss(unplaced, unsent))
}

fn held_miss(unplaced: Unplaced, unsent: Option<PairSide>) -> Unplaced {
    match unplaced {
        Unplaced::NoWorkers => missed(unsent),
        Unplaced::Shed {
            reason: reason @ (ShedReason::NoEndpoints | ShedReason::Saturated),
            side,
            ..
        } => {
            if reason == ShedReason::Saturated {
                let _ = super::super::refusal::take_overload_block();
            }
            missed(side)
        }
        other => other,
    }
}

fn for_encoders(unplaced: &Unplaced, call: &Call) -> bool {
    match *unplaced {
        Unplaced::NoWorkers => call.past_encoder,
        Unplaced::Shed {
            reason,
            emptied_by,
            side,
            ..
        } => encoders_shed(reason, emptied_by, side, call.shed_over.get()),
        _ => false,
    }
}

fn encoders_shed(
    reason: ShedReason,
    emptied_by: &str,
    side: Option<PairSide>,
    over: Option<ShedOver>,
) -> bool {
    let over_encoders = || over == Some(ShedOver::Encoders);
    match (reason, side) {
        (ShedReason::Saturated, _) => over_encoders(),
        (ShedReason::NoEndpoints, None) => match emptied_by {
            PLACES => over_encoders(),
            ADMITS => false,
            _ => true,
        },
        _ => false,
    }
}

fn decodes_refused(
    reason: ShedReason,
    emptied_by: &str,
    side: Option<PairSide>,
    over: Option<ShedOver>,
) -> bool {
    reason == ShedReason::NoEndpoints
        && side.is_none()
        && emptied_by == PLACES
        && over == Some(ShedOver::Decodes)
}

#[cfg(feature = "controller")]
pub(crate) fn held_encode_answer(decision: Decision) -> Decision {
    let stands = matches!(
        &decision,
        Decision::Shed(shed) if encoders_shed(shed.reason, shed.emptied_by, shed.side, shed_over())
    );
    if stands {
        decision
    } else {
        held_answer(decision)
    }
}

#[cfg(feature = "controller")]
pub(crate) fn held_answer(decision: Decision) -> Decision {
    match decision {
        Decision::Shed(
            shed @ Shed {
                reason: ShedReason::NoEndpoints | ShedReason::Saturated,
                ..
            },
        ) => {
            let side = shed.side;
            missed_behind(shed, side)
        }
        other => other,
    }
}

#[cfg(feature = "controller")]
pub(crate) fn decode_alone_answer(decision: Decision) -> Decision {
    match decision {
        Decision::Shed(shed)
            if decodes_refused(shed.reason, shed.emptied_by, shed.side, shed_over()) =>
        {
            missed_behind(shed, Some(PairSide::Decode))
        }
        other => other,
    }
}

#[cfg(feature = "controller")]
fn missed_behind(shed: Shed, side: Option<PairSide>) -> Decision {
    Decision::Shed(Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: TARGET_WORKER,
        retry_after_secs: 1,
        wait_allowed: false,
        amount: None,
        side,
        ..shed
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reached {
    NoneToCount,
    NoWorker,
    Place(u32),
}

/// `None` is a text that is no number. `takes` is asked of each worker in turn as far as the worker
/// the number reaches, and of none behind it.
pub(crate) fn reached(
    workers: &[Arc<dyn Worker>],
    number: Option<u32>,
    mut takes: impl FnMut(u32, &dyn Worker) -> bool,
) -> Reached {
    let mut taking = (0..)
        .zip(workers)
        .filter_map(|(place, worker)| takes(place, worker.as_ref()).then_some(place));
    let Some(first) = taking.next() else {
        return Reached::NoneToCount;
    };
    let mut taking = iter::once(first).chain(taking);
    let reached = number.and_then(|number| taking.nth(number as usize));
    reached.map_or(Reached::NoWorker, Reached::Place)
}

thread_local! {
    static STANDING_SCRATCH_A: Cell<Vec<u32>> = const { Cell::new(Vec::new()) };
    static STANDING_SCRATCH_B: Cell<Vec<u32>> = const { Cell::new(Vec::new()) };
}

struct ScratchBuf(&'static LocalKey<Cell<Vec<u32>>>, Vec<u32>);

impl ScratchBuf {
    fn take(slot: &'static LocalKey<Cell<Vec<u32>>>) -> Self {
        let mut buf = slot.take();
        buf.clear();
        Self(slot, buf)
    }
}

impl Drop for ScratchBuf {
    fn drop(&mut self) {
        self.1.clear();
        self.0.set(std::mem::take(&mut self.1));
    }
}

#[cfg(test)]
thread_local! {
    pub(crate) static STANDING_ENGINE_READS: Cell<u32> = const { Cell::new(0) };
    pub(crate) static STANDING_RANK_READS: Cell<u32> = const { Cell::new(0) };
}

/// Resolves a named ordinal without reading per-worker metadata when every worker in `records` is
/// available (`PoolRecords::stands()`), using published per-engine rank indexes instead of
/// expanding DP groups or linearly scanning the pool on the request path.
#[cfg(all(test, feature = "controller"))]
pub(crate) fn reached_standing(
    records: &PoolRecords,
    counted: Option<&[u32]>,
    number: Option<u32>,
    stalled: &[u32],
    hard: Option<&HardExclusions<'_>>,
) -> Reached {
    reached_standing_with_hint(records, counted, None, number, stalled, None, hard, false)
}

#[cfg(feature = "controller")]
#[expect(
    clippy::too_many_arguments,
    reason = "resolves named ordinal over optional projection, composable engine index, and cached stalled-by-engine lookup"
)]
pub(crate) fn reached_standing_with_hint(
    records: &PoolRecords,
    counted: Option<&[u32]>,
    proj_engines: Option<EngineIndex<'_>>,
    number: Option<u32>,
    stalled: &[u32],
    stalled_engines: Option<StalledEngineLookup<'_>>,
    hard: Option<&HardExclusions<'_>>,
    stalled_in_counted: bool,
) -> Reached {
    let count_stalled = |engine: u32, max_place: u32| {
        stalled_engines.map_or(0, |by_eng| by_eng.count_le(engine, max_place))
    };
    reached_standing_core(
        records,
        counted,
        proj_engines,
        number,
        stalled,
        stalled_engines.is_some().then_some(&count_stalled),
        hard,
        stalled_in_counted,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "resolves named ordinal over optional projection, composable engine index, and optional stalled-by-engine counter"
)]
fn reached_standing_core(
    records: &PoolRecords,
    counted: Option<&[u32]>,
    proj_engines: Option<EngineIndex<'_>>,
    number: Option<u32>,
    stalled: &[u32],
    stalled_engines: Option<&dyn Fn(u32, u32) -> usize>,
    hard: Option<&HardExclusions<'_>>,
    stalled_in_counted: bool,
) -> Reached {
    use crate::engine::view::contains_sorted_u32;

    let len = records.len();
    let valid = counted.map(|places| {
        let end = places.partition_point(|&p| (p as usize) < len);
        &places[..end]
    });
    let total = valid.map_or(len, <[u32]>::len);
    if total == 0 {
        return Reached::NoneToCount;
    }
    let hard = hard.copied().unwrap_or_default();

    // Fast merge when no engine exclusions are present: O(1) when both slices are empty.
    if hard.engines.is_empty() {
        let (mut si, mut ei) = (0usize, 0usize);
        let mut last: Option<u32> = None;
        let mut skipped = 0usize;
        let mut target = number.map(u64::from);
        while let Some(pos) = match (stalled.get(si).copied(), hard.places.get(ei).copied()) {
            (Some(s), Some(e)) if s < e => {
                si += 1;
                Some(s)
            }
            (Some(s), Some(e)) if e < s => {
                ei += 1;
                Some(e)
            }
            (Some(s), Some(_)) => {
                si += 1;
                ei += 1;
                Some(s)
            }
            (Some(s), None) => {
                si += 1;
                Some(s)
            }
            (None, Some(e)) => {
                ei += 1;
                Some(e)
            }
            (None, None) => None,
        } {
            if (pos as usize) >= len {
                break;
            }
            if last == Some(pos) {
                continue;
            }
            last = Some(pos);
            let slot = match valid {
                Some(places) => match places.binary_search(&pos) {
                    Ok(slot) => slot as u64,
                    Err(_) => continue,
                },
                None => u64::from(pos),
            };
            skipped += 1;
            if let Some(t) = &mut target {
                if slot <= *t {
                    *t += 1;
                }
            }
        }
        if skipped >= total {
            return Reached::NoneToCount;
        }
        return match target {
            Some(t) if t < total as u64 => {
                let place = match valid {
                    Some(places) => places[t as usize],
                    None => t as u32,
                };
                Reached::Place(place)
            }
            _ => Reached::NoWorker,
        };
    }

    let place_engines = records.place_engines();
    let engine_of = |place: u32| {
        #[cfg(test)]
        STANDING_ENGINE_READS.with(|reads| reads.set(reads.get().saturating_add(1)));
        place_engines.get(place as usize).copied().unwrap_or(place)
    };
    let stalled_valid = &stalled[..stalled.partition_point(|&s| (s as usize) < len)];
    debug_assert!(
        stalled_valid.windows(2).all(|w| w[0] < w[1]),
        "stalled slice must be sorted ascending without duplicates"
    );

    // Whole-pool indexed resolution for any stalled-mask length without scanning the pool.
    let Some(places) = valid else {
        let mut stalled_in_engines_buf = ScratchBuf::take(&STANDING_SCRATCH_A);
        let stalled_in_engines = &mut stalled_in_engines_buf.1;
        let use_cached_stalled = stalled_valid.is_empty() || stalled_engines.is_some();
        if !use_cached_stalled {
            let mut prev_e = None;
            for &engine in hard.engines {
                if prev_e == Some(engine) {
                    continue;
                }
                prev_e = Some(engine);
                if records.has_ranks() {
                    for &p in records.engine_places_of(engine) {
                        #[cfg(test)]
                        STANDING_RANK_READS.with(|r| r.set(r.get().saturating_add(1)));
                        if stalled_valid.binary_search(&p).is_ok() {
                            stalled_in_engines.push(p);
                        }
                    }
                } else if stalled_valid.binary_search(&engine).is_ok() {
                    stalled_in_engines.push(engine);
                }
            }
            stalled_in_engines.sort_unstable();
        }
        let mut extra_places_buf = ScratchBuf::take(&STANDING_SCRATCH_B);
        let extra_places = &mut extra_places_buf.1;
        let mut prev_p = None;
        for &place in hard.places {
            if (place as usize) >= len {
                break;
            }
            if prev_p == Some(place) {
                continue;
            }
            prev_p = Some(place);
            if !contains_sorted_u32(hard.engines, engine_of(place))
                && stalled_valid.binary_search(&place).is_err()
            {
                extra_places.push(place);
            }
        }
        let excluded_le = |mid: u32| -> usize {
            let mut count = stalled_valid.partition_point(|&s| s <= mid);
            let mut prev_e = None;
            for &engine in hard.engines {
                if prev_e == Some(engine) {
                    continue;
                }
                prev_e = Some(engine);
                count += records.count_engine_places_le(engine, mid);
                if let Some(by_eng) = stalled_engines {
                    count -= by_eng(engine, mid);
                }
            }
            if !use_cached_stalled {
                count -= stalled_in_engines.partition_point(|&p| p <= mid);
            }
            count += extra_places.partition_point(|&p| p <= mid);
            count
        };
        let eligible_total = len - excluded_le((len - 1) as u32);
        if eligible_total == 0 {
            return Reached::NoneToCount;
        }
        let Some(target) = number
            .and_then(|n| (n as usize).checked_add(1))
            .filter(|&t| t <= eligible_total)
        else {
            return Reached::NoWorker;
        };
        let (mut lo, mut hi) = (0usize, len - 1);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if (mid + 1) - excluded_le(mid as u32) >= target {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        return Reached::Place(lo as u32);
    };

    // Projected indexed resolution: use composable `EngineIndex` + `stalled_engines` (or
    // single-rank binary search) to resolve in O((|engines| k log D + |places| + log |stalled|) log P)
    // with zero rank walks and zero candidate/place_engines scans.
    let indexed = if records.has_ranks() {
        proj_engines.or_else(|| records.hard_places_engines(places))
    } else {
        None
    };
    let can_index_projected = (!records.has_ranks() || indexed.is_some())
        && (stalled_valid.is_empty()
            || (stalled_in_counted && (!records.has_ranks() || stalled_engines.is_some())));
    if can_index_projected {
        let mut single_engine_slots_buf = ScratchBuf::take(&STANDING_SCRATCH_A);
        let single_engine_slots = &mut single_engine_slots_buf.1;
        if !records.has_ranks() {
            let mut prev_e = None;
            for &engine in hard.engines {
                if prev_e == Some(engine) {
                    continue;
                }
                prev_e = Some(engine);
                if (stalled_valid.is_empty() || stalled_valid.binary_search(&engine).is_err())
                    && (engine as usize) < len
                {
                    if let Ok(slot) = places.binary_search(&engine) {
                        single_engine_slots.push(slot as u32);
                    }
                }
            }
        }
        let mut extra_slots_buf = ScratchBuf::take(&STANDING_SCRATCH_B);
        let extra_slots = &mut extra_slots_buf.1;
        let mut prev_p = None;
        for &place in hard.places {
            if (place as usize) >= len {
                break;
            }
            if prev_p == Some(place) {
                continue;
            }
            prev_p = Some(place);
            if let Ok(slot) = places.binary_search(&place) {
                if !contains_sorted_u32(hard.engines, engine_of(place))
                    && (stalled_valid.is_empty() || stalled_valid.binary_search(&place).is_err())
                {
                    extra_slots.push(slot as u32);
                }
            }
        }
        let excluded_le_slot = |mid_slot: usize| -> usize {
            let max_place = places[mid_slot];
            let mut count = if stalled_valid.is_empty() {
                0
            } else {
                stalled_valid.partition_point(|&s| s <= max_place)
            };
            if let Some(proj) = indexed {
                let mut prev_e = None;
                for &engine in hard.engines {
                    if prev_e == Some(engine) {
                        continue;
                    }
                    prev_e = Some(engine);
                    count += proj.count_places_le(engine, max_place);
                    if !stalled_valid.is_empty() {
                        if let Some(by_eng) = stalled_engines {
                            count -= by_eng(engine, max_place);
                        }
                    }
                }
            } else {
                count += single_engine_slots.partition_point(|&s| (s as usize) <= mid_slot);
            }
            count += extra_slots.partition_point(|&s| (s as usize) <= mid_slot);
            count
        };
        let eligible_total = total - excluded_le_slot(total - 1);
        if eligible_total == 0 {
            return Reached::NoneToCount;
        }
        let Some(target) = number
            .and_then(|n| (n as usize).checked_add(1))
            .filter(|&t| t <= eligible_total)
        else {
            return Reached::NoWorker;
        };
        let (mut lo, mut hi) = (0usize, total - 1);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if (mid + 1) - excluded_le_slot(mid) >= target {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        return Reached::Place(places[lo]);
    }

    // Fallback projected resolution when no precomputed `ProjectedEngines` or per-engine stalled
    // map is available for a multi-rank slice.
    let mut excluded_slots_buf = ScratchBuf::take(&STANDING_SCRATCH_A);
    let excluded_slots = &mut excluded_slots_buf.1;
    let mut prev_e = None;
    for &engine in hard.engines {
        if prev_e == Some(engine) {
            continue;
        }
        prev_e = Some(engine);
        if records.has_ranks() {
            for &p in records.engine_places_of(engine) {
                #[cfg(test)]
                STANDING_RANK_READS.with(|r| r.set(r.get().saturating_add(1)));
                if let Ok(slot) = places.binary_search(&p) {
                    excluded_slots.push(slot as u32);
                }
            }
        } else if let Ok(slot) = places.binary_search(&engine) {
            excluded_slots.push(slot as u32);
        }
    }
    let mut prev_p = None;
    for &place in hard.places {
        if (place as usize) >= len {
            break;
        }
        if prev_p == Some(place) {
            continue;
        }
        prev_p = Some(place);
        if let Ok(slot) = places.binary_search(&place) {
            excluded_slots.push(slot as u32);
        }
    }
    excluded_slots.sort_unstable();
    excluded_slots.dedup();

    if stalled_valid.is_empty() {
        let eligible_total = total - excluded_slots.len();
        if eligible_total == 0 {
            return Reached::NoneToCount;
        }
        let Some(mut target) = number.map(|n| n as usize).filter(|&n| n < eligible_total) else {
            return Reached::NoWorker;
        };
        for &slot in excluded_slots.iter() {
            if (slot as usize) <= target {
                target += 1;
            } else {
                break;
            }
        }
        return Reached::Place(places[target]);
    }

    if stalled_in_counted {
        let mut overlap_slots_buf = ScratchBuf::take(&STANDING_SCRATCH_B);
        let overlap_slots = &mut overlap_slots_buf.1;
        for &slot in excluded_slots.iter() {
            if stalled_valid.binary_search(&places[slot as usize]).is_ok() {
                overlap_slots.push(slot);
            }
        }
        let excluded_le_slot = |mid_slot: usize| -> usize {
            let max_place = places[mid_slot];
            stalled_valid.partition_point(|&s| s <= max_place)
                + excluded_slots.partition_point(|&s| (s as usize) <= mid_slot)
                - overlap_slots.partition_point(|&s| (s as usize) <= mid_slot)
        };
        let eligible_total = total - excluded_le_slot(total - 1);
        if eligible_total == 0 {
            return Reached::NoneToCount;
        }
        let Some(target) = number
            .and_then(|n| (n as usize).checked_add(1))
            .filter(|&t| t <= eligible_total)
        else {
            return Reached::NoWorker;
        };
        let (mut lo, mut hi) = (0usize, total - 1);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if (mid + 1) - excluded_le_slot(mid) >= target {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        return Reached::Place(places[lo]);
    }

    // Fallback when `stalled` may contain entries outside `places`: merge sorted slots without
    // scanning `places` or reading `place_engines`.
    let (mut si, mut ei) = (0usize, 0usize);
    let mut skipped = 0usize;
    let mut target = number.map(u64::from);
    while si < stalled_valid.len() || ei < excluded_slots.len() {
        let next_stalled_slot = loop {
            let Some(&s) = stalled_valid.get(si) else {
                break None;
            };
            if let Ok(slot) = places.binary_search(&s) {
                break Some(slot as u32);
            }
            si += 1;
        };
        let slot = match (next_stalled_slot, excluded_slots.get(ei).copied()) {
            (Some(s), Some(e)) if s < e => {
                si += 1;
                s
            }
            (Some(s), Some(e)) if e < s => {
                ei += 1;
                e
            }
            (Some(s), Some(_)) => {
                si += 1;
                ei += 1;
                s
            }
            (Some(s), None) => {
                si += 1;
                s
            }
            (None, Some(e)) => {
                ei += 1;
                e
            }
            (None, None) => break,
        };
        skipped += 1;
        if let Some(t) = &mut target {
            if u64::from(slot) <= *t {
                *t += 1;
            }
        }
    }
    if skipped >= total {
        return Reached::NoneToCount;
    }
    match target {
        Some(t) if t < total as u64 => Reached::Place(places[t as usize]),
        _ => Reached::NoWorker,
    }
}

#[inline(never)]
pub(super) fn single<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: LentList<'_>,
) -> Result<Placement<'a>, Unplaced> {
    let mut call = Call::default();
    let spec = &engine.document.spec;
    let named = if let Some(at) = engine.document.first_ask.every_single_target {
        carried(spec, at, request)
    } else {
        number_on(engine, request, list).map_err(Unplaced::Refused)?
    };
    let Some(named) = named else {
        return super::single(engine, request, Some(list), &mut call);
    };
    // The read may fill the list's cell, so it runs under the engine's catch.
    let has_native_hard = request.demands.native_realtime
        && (!request.tried.is_empty() || !request.tried_engines.is_empty());
    let mut excluded_places = Vec::new();
    let mut excluded_engines = Vec::new();
    // Set only while the host admission callback runs so its panics propagate to the caller.
    let asking = Cell::new(false);
    let place = engine
        .caught_asking(&asking, || {
            let records = engine.members_of(list).records(spec, &engine.clock);
            if has_native_hard {
                records.resolve_hard_exclusions(
                    request.tried.iter().copied(),
                    request.tried_engines.iter().copied(),
                    &mut excluded_places,
                    &mut excluded_engines,
                );
            }
            let has_hard = !excluded_places.is_empty() || !excluded_engines.is_empty();
            let hard = HardExclusions {
                places: &excluded_places,
                engines: &excluded_engines,
                ..HardExclusions::default()
            };
            let mut cut_engines = None;
            let cached_meeting = if !request.demands.is_none() && !records.all_meet(request.demands)
            {
                let (unmet, cut) = records.held_to_cached(request.demands);
                unmet.map(|_| {
                    cut.map(|(places, _, engines)| {
                        cut_engines = engines;
                        places
                    })
                })
            } else {
                None
            };
            let counted = cached_meeting
                .as_ref()
                .map(|cut| cut.as_deref().unwrap_or(&[]));
            let outcome = if records.stands() && request.admits.is_none() {
                let proj_engines =
                    cut_engines.or_else(|| counted.and_then(|c| records.hard_places_engines(c)));
                reached_standing_core(
                    records,
                    counted,
                    proj_engines,
                    named,
                    &[],
                    None,
                    has_hard.then_some(&hard),
                    true,
                )
            } else {
                let place_engines = records.place_engines();
                let mut meets = counted.map(|places| places.iter().copied().peekable());
                reached(&list.workers[..], named, |place, worker| {
                    let met = meets
                        .as_mut()
                        .is_none_or(|meets| meets.next_if_eq(&place).is_some());
                    met && worker.is_available()
                        && (!has_hard || {
                            let eng = place_engines.get(place as usize).copied().unwrap_or(place);
                            hard.admits(place, eng)
                        })
                        && {
                            asking.set(true);
                            let ok = admitted(request, worker);
                            asking.set(false);
                            ok
                        }
                })
            };
            Ok(outcome)
        })
        .map_err(Unplaced::Refused)?;
    let place = match place {
        Reached::NoneToCount => {
            call.unkeyed = true;
            return super::single(engine, request, Some(list), &mut call);
        }
        Reached::NoWorker => return Err(MISSED),
        Reached::Place(place) => place,
    };
    call.admitted = Some(vec![place].into());
    // One decision only: behind a worker it cannot send to, no second is made.
    call.spent.set(ASKS - 1);
    held(super::single(engine, request, Some(list), &mut call), None)
}

pub(super) type Named = (Option<u32>, Option<u32>);

pub(super) fn number(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'_>,
) -> Result<Option<Named>, DecisionRefused> {
    let spec = &engine.document.spec;
    let Some((at, taken)) = bound(engine, request)? else {
        return Ok(None);
    };
    let named = named_under(spec, at, request, |canary| {
        taken_ahead(engine, request, canary)
    })?;
    Ok(named.map(|number| (number, taken)))
}

fn number_on(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'_>,
    list: LentList<'_>,
) -> Result<Option<Option<u32>>, DecisionRefused> {
    let spec = &engine.document.spec;
    let matched = engine.caught(|| {
        let takers = engine.members_of(list).single_takers(spec, request.model);
        Ok(takers.map(|takers| {
            let headers = takers
                .reads_headers()
                .then(|| shown(spec, request.headers, None));
            let slice = headers.as_ref().map_or(&[][..], |h| h.as_slice());
            request.match_single(spec, takers, slice).0
        }))
    })?;
    match matched {
        Some(Some((at, ..))) => named_under(spec, at, request, |c| taken_ahead(engine, request, c)),
        Some(None) => Ok(None),
        None => Ok(number(engine, request)?.map(|(named, _)| named)),
    }
}

#[cold]
#[inline(never)]
fn taken_ahead(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'_>,
    canary: &Canary,
) -> Result<bool, DecisionRefused> {
    let maker = Made::new(engine.object, request, &[]);
    engine.caught(|| Ok(maker.taken_by(&engine.document.spec, canary)))
}

#[cfg(feature = "follower")]
pub(super) fn stated(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'_>,
) -> Result<Option<Named>, DecisionRefused> {
    let spec = &engine.document.spec;
    let Some((at, taken)) = bound(engine, request)? else {
        return Ok(None);
    };
    Ok(carried(spec, at, request).map(|number| (number, taken)))
}

fn bound(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'_>,
) -> Result<Option<(u32, Option<u32>)>, DecisionRefused> {
    let bindings = engine.document.spec.engine();
    let found = match bindings.binding_position(request.model, request.phase()) {
        Some(at) => Some((at, None)),
        None if bindings.matches_requests() => taken(engine, request)?.map(|at| (at, Some(at))),
        None => None,
    };
    Ok(found)
}

fn carried(spec: &AppliedSpec, at: u32, request: &PlaceRequest<'_>) -> Option<Option<u32>> {
    let sources = spec.key_sources_at(at)?;
    sources.target_by(&super::ByKeptName::of(request))
}

fn holds_under<'s>(spec: &'s AppliedSpec, at: u32, request: &PlaceRequest<'_>) -> NumberHolds<'s> {
    let bindings = spec.engine();
    if request.phase() == Phase::Single {
        return bindings.names_worker_alone_at(at, Phase::Single);
    }
    if bindings.names_worker_at(at) == [false; 2] {
        NumberHolds::No
    } else {
        NumberHolds::Every
    }
}

pub(in crate::engine::in_process) fn named_under<E>(
    spec: &AppliedSpec,
    at: u32,
    request: &PlaceRequest<'_>,
    taken: impl FnOnce(&Canary) -> Result<bool, E>,
) -> Result<Option<Option<u32>>, E> {
    match holds_under(spec, at, request) {
        NumberHolds::No => Ok(None),
        NumberHolds::Every => Ok(carried(spec, at, request)),
        NumberHolds::Taken(canary) => {
            let Some(number) = carried(spec, at, request) else {
                return Ok(None);
            };
            Ok(taken(canary)?.then_some(number))
        }
    }
}

pub(in crate::engine::in_process) fn numbered_under(
    spec: &AppliedSpec,
    at: u32,
    request: &PlaceRequest<'_>,
    taken: impl FnOnce(&Canary) -> bool,
) -> bool {
    let named = named_under(spec, at, request, |canary| {
        Ok::<_, Infallible>(taken(canary))
    });
    matches!(named, Ok(Some(_)))
}

#[cold]
#[inline(never)]
fn taken(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'_>,
) -> Result<Option<u32>, DecisionRefused> {
    let maker = Made::new(engine.object, request, &[]);
    engine.caught(|| Ok(maker.taker_whole(&engine.document.spec)))
}

type Held = (Option<u32>, [bool; 2], Option<u32>);

#[inline]
fn held_sides(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'_>,
) -> Result<Option<Held>, DecisionRefused> {
    let Some((at, taken)) = bound(engine, request)? else {
        return Ok(None);
    };
    let sides = sides_reading(engine, request, taken);
    if sides == [false; 2] {
        return Ok(None);
    }
    let named = carried(&engine.document.spec, at, request);
    Ok(named.map(|named| (named, sides, taken)))
}

fn sides_reading(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'_>,
    taken: Option<u32>,
) -> [bool; 2] {
    let bindings = engine.document.spec.engine();
    match taken {
        None => bindings.names_worker_on(request.model),
        Some(at) => bindings.names_worker_at(at),
    }
}

pub(crate) type SidePlaces<'a> = (Option<&'a [u32]>, &'a [u32]);

/// Visits `among` (all places for `None`) in ascending order; `masked` must also be sorted.
fn any_taking(
    admits: Option<WorkerRule<'_>>,
    workers: &[Arc<dyn Worker>],
    (among, masked): SidePlaces<'_>,
    state: impl Fn(&dyn Worker) -> bool,
    mut found: impl FnMut(u32) -> bool,
) -> bool {
    let mut ends = |place: u32, worker: &Arc<dyn Worker>| {
        let worker = worker.as_ref();
        masked.binary_search(&place).is_err()
            && state(worker)
            && admits.is_none_or(|rule| rule(worker))
            && found(place)
    };
    match among {
        None => (0..)
            .zip(workers)
            .any(|(place, worker)| ends(place, worker)),
        Some(among) => among.iter().any(|&place| {
            let worker = workers.get(place as usize);
            worker.is_some_and(|worker| ends(place, worker))
        }),
    }
}

fn taking(
    admits: Option<WorkerRule<'_>>,
    workers: &[Arc<dyn Worker>],
    counted: SidePlaces<'_>,
    state: impl Fn(&dyn Worker) -> bool,
) -> Vec<u32> {
    let mut places = Vec::with_capacity(counted.0.map_or(workers.len(), <[u32]>::len));
    any_taking(admits, workers, counted, state, |place| {
        places.push(place);
        false
    });
    places
}

/// Reads availability before asking the rule once per place, even at masked places.
fn taking_and_available(
    admits: Option<WorkerRule<'_>>,
    workers: &[Arc<dyn Worker>],
    (among, masked): SidePlaces<'_>,
) -> (Vec<u32>, Vec<u32>) {
    let mut taken = Vec::with_capacity(among.map_or(workers.len(), <[u32]>::len));
    let mut available = Vec::new();
    let read = Cell::new(false);
    let state = |worker: &dyn Worker| {
        read.set(worker.is_available());
        true
    };
    any_taking(admits, workers, (among, &[]), state, |place| {
        let open = read.get() && masked.binary_search(&place).is_err();
        taken.push(place);
        if open {
            available.push(place);
        }
        false
    });
    (taken, available)
}

#[inline(never)]
pub(super) fn pair<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &PairLists<'_>,
    read: Option<Held>,
) -> Result<Placement<'a>, Unplaced> {
    let held = match read {
        Some(held) => Some(held),
        None => held_sides(engine, request).map_err(Unplaced::Refused)?,
    };
    let Some(held) = held else {
        return super::pair::place(engine, request, lists, &mut Call::default());
    };
    named(engine, request, lists, held, Alone)
}

#[inline(never)]
pub(super) fn encode<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &EncodeLists<'_>,
) -> Result<Placement<'a>, Unplaced> {
    let read = || held_sides(engine, request);
    let Some(held) = engine.caught(read).map_err(Unplaced::Refused)? else {
        return super::encode::three(engine, request, lists);
    };
    let pixels = request.media.holds_pixels();
    match request.encode.filter(|items| items.lays_a_pass(pixels)) {
        Some(items) => {
            let items = super::encode::ringed(request, items);
            named(engine, request, &lists.pair, held, (lists, items))
        }
        None => pair(engine, request, &lists.pair, Some(held)),
    }
}

trait Beside<'a>: Copy {
    fn demands(self, request: &PlaceRequest<'a>) -> Demands;

    fn unnamed(
        self,
        engine: Loaded<'static, '_>,
        request: &PlaceRequest<'a>,
        lists: &PairLists<'_>,
        ruled_out: &dyn Fn() -> bool,
        call: &mut Call,
    ) -> Result<Placement<'a>, Unplaced>;

    fn decode_alone(
        self,
        engine: Loaded<'static, '_>,
        request: &PlaceRequest<'a>,
        lists: &PairLists<'_>,
        counted: [SidePlaces<'_>; 2],
        named: Named,
        call: Call,
    ) -> Result<Placement<'a>, Unplaced>;

    fn asks(
        self,
        engine: Loaded<'static, '_>,
        request: &PlaceRequest<'a>,
        held_to: PairLists<'_>,
        call: &mut Call,
    ) -> Result<Placement<'a>, Unplaced>;

    fn held(self, unplaced: Unplaced, call: &Call) -> Unplaced;
}

#[derive(Clone, Copy)]
struct Alone;

impl<'a> Beside<'a> for Alone {
    fn demands(self, request: &PlaceRequest<'a>) -> Demands {
        request.demands
    }

    fn unnamed(
        self,
        engine: Loaded<'static, '_>,
        request: &PlaceRequest<'a>,
        lists: &PairLists<'_>,
        ruled_out: &dyn Fn() -> bool,
        call: &mut Call,
    ) -> Result<Placement<'a>, Unplaced> {
        super::pair::unnamed(engine, request, lists, ruled_out, call)
    }

    fn decode_alone(
        self,
        engine: Loaded<'static, '_>,
        request: &PlaceRequest<'a>,
        lists: &PairLists<'_>,
        counted: [SidePlaces<'_>; 2],
        named: Named,
        call: Call,
    ) -> Result<Placement<'a>, Unplaced> {
        decode_alone(engine, request, lists, counted, named, call)
    }

    fn asks(
        self,
        engine: Loaded<'static, '_>,
        request: &PlaceRequest<'a>,
        held_to: PairLists<'_>,
        call: &mut Call,
    ) -> Result<Placement<'a>, Unplaced> {
        let lent = WorkerLists::Pair(held_to);
        super::pair::asks::<true, false>(engine, request, &held_to, &lent, call)
    }

    fn held(self, unplaced: Unplaced, call: &Call) -> Unplaced {
        held_miss(unplaced, call.unsent)
    }
}

type Three<'l, 'i> = (&'l EncodeLists<'l>, EncodeItems<'i>);

impl<'a> Beside<'a> for Three<'_, '_> {
    fn demands(self, request: &PlaceRequest<'a>) -> Demands {
        let (_, items) = self;
        if items.keys.is_empty() {
            request.demands
        } else {
            request.demands.beside_encoders()
        }
    }

    fn unnamed(
        self,
        engine: Loaded<'static, '_>,
        request: &PlaceRequest<'a>,
        _: &PairLists<'_>,
        ruled_out: &dyn Fn() -> bool,
        call: &mut Call,
    ) -> Result<Placement<'a>, Unplaced> {
        let (lists, items) = self;
        super::encode::unnamed(engine, request, lists, items, ruled_out, call)
    }

    fn decode_alone(
        self,
        engine: Loaded<'static, '_>,
        request: &PlaceRequest<'a>,
        pair: &PairLists<'_>,
        counted: [SidePlaces<'_>; 2],
        (named, taken): Named,
        mut call: Call,
    ) -> Result<Placement<'a>, Unplaced> {
        let (lists, items) = self;
        let lifts = || lifts_under(engine, request, taken);
        let Some(decodes) = opened(pair, counted, request.admits, lifts) else {
            let ruled_out = || opened(pair, counted, None, lifts).is_some();
            return super::encode::unnamed(engine, request, lists, items, &ruled_out, &mut call);
        };
        let mut prefills: Option<Vec<u32>> = None;
        let stated = pair.prefill_places;
        hold_to_rule(request, Some(pair.prefill), stated, &mut prefills)?;
        if prefills.is_some() {
            call.spent.set(1);
        }
        // A text that is no number reaches no decode, where a decision counts.
        call.named_decode.set(named.unwrap_or(u32::MAX));
        let held_to = EncodeLists {
            pair: PairLists {
                prefill_places: prefills.as_deref().or(stated),
                decode_places: Some(&decodes),
                ..*pair
            },
            ..*lists
        };
        let lent = WorkerLists::Encode(held_to);
        let placed =
            super::encode::asks::<true, false>(engine, request, &held_to, items, &lent, &mut call);
        let over = call.shed_over.get();
        placed.map_err(|unplaced| match unplaced {
            Unplaced::NoWorkers if !call.past_encoder => missed(call.unsent),
            Unplaced::Shed {
                reason,
                emptied_by,
                side,
                ..
            } if decodes_refused(reason, emptied_by, side, over) => missed(Some(PairSide::Decode)),
            other => other,
        })
    }

    fn asks(
        self,
        engine: Loaded<'static, '_>,
        request: &PlaceRequest<'a>,
        held_to: PairLists<'_>,
        call: &mut Call,
    ) -> Result<Placement<'a>, Unplaced> {
        let (lists, items) = self;
        let held_to = EncodeLists {
            pair: held_to,
            ..*lists
        };
        let lent = WorkerLists::Encode(held_to);
        super::encode::asks::<true, false>(engine, request, &held_to, items, &lent, call)
    }

    fn held(self, unplaced: Unplaced, call: &Call) -> Unplaced {
        if for_encoders(&unplaced, call) {
            unplaced
        } else {
            held_miss(unplaced, call.unsent)
        }
    }
}

fn named<'a, B: Beside<'a>>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &PairLists<'_>,
    (named, [prefill_named, decode_named], taken): Held,
    beside: B,
) -> Result<Placement<'a>, Unplaced> {
    let call = Call::default();
    let spec = &engine.document.spec;
    let demands = beside.demands(request);
    let mut meeting = [Vec::new(), Vec::new()];
    let stated = super::pair::meeting(engine, demands, lists, &mut meeting)?;
    let prefill_places = (stated[0], lists.prefill_stalled);
    let decode_places = (stated[1], lists.decode_stalled);
    let counted = [prefill_places, decode_places];
    if !prefill_named {
        return beside.decode_alone(engine, request, lists, counted, (named, taken), call);
    }
    let steers = || match taken {
        None => spec.engine().steers_all_vetoed(request.model),
        Some(at) => spec.engine().steers_all_vetoed_at(at),
    };
    let named = (named, decode_named);
    let reached = reached_pair(lists, counted, named, request.admits, steers);
    let unruled = || reached_pair(lists, counted, named, None, steers);
    let ruled_out = || !matches!(unruled(), ReachedPair::NoneToCount);
    held_pair(engine, request, lists, beside, (reached, &ruled_out), call)
}

#[derive(Debug)]
pub(crate) enum ReachedPair {
    NoneToCount,
    NoWorker(PairSide),
    Places(PairPlaces),
}

#[derive(Debug)]
pub(crate) enum PairPlaces {
    Both(u32, u32),
    Prefill(u32, Vec<u32>),
}

impl<'a> PairLists<'a> {
    /// Keep the decodes the route takes even when only the prefill was named: a scorer may use
    /// every decode's load to estimate a missing report.
    pub(crate) fn held_to(&self, places: &'a PairPlaces) -> Self {
        let (prefill, decodes) = match places {
            PairPlaces::Both(prefill, decode) => (prefill, slice::from_ref(decode)),
            PairPlaces::Prefill(prefill, decodes) => (prefill, decodes.as_slice()),
        };
        Self {
            prefill_places: Some(slice::from_ref(prefill)),
            decode_places: Some(decodes),
            ..*self
        }
    }
}

pub(crate) fn reached_pair(
    lists: &PairLists<'_>,
    [prefill_places, decode_places]: [SidePlaces<'_>; 2],
    (named, decode_named): (Option<u32>, bool),
    admits: Option<WorkerRule<'_>>,
    steers: impl FnOnce() -> bool,
) -> ReachedPair {
    let available = |worker: &dyn Worker| worker.is_available();
    let decode_workers = lists.decode.workers;
    let (mut decodes, routed) = if decode_named {
        let decodes = taking(admits, decode_workers, decode_places, available);
        (decodes, None)
    } else {
        let (taken, available) = taking_and_available(admits, decode_workers, decode_places);
        (available, Some(taken))
    };
    let lifted = decodes.is_empty() && steers();
    if lifted {
        let but_overloaded =
            |worker: &dyn Worker| worker.routing_state().eligible_ignoring_overload();
        decodes = match &routed {
            Some(taken) => {
                let unmasked = |place: &u32| decode_places.1.binary_search(place).is_err();
                let eligible = |place: &u32| {
                    let worker = decode_workers.get(*place as usize);
                    worker.is_some_and(|worker| but_overloaded(worker.as_ref()))
                };
                let kept = taken.iter().copied().filter(unmasked);
                kept.filter(eligible).collect()
            }
            None => taking(admits, decode_workers, decode_places, but_overloaded),
        };
    }
    let classes = lists.classes;
    let partner = |prefill: u32, decode: u32, first: bool| {
        let (prefill, decode) = (prefill as usize, decode as usize);
        if first {
            classes.pairs_first(prefill, decode)
        } else {
            classes.pairs(prefill, decode)
        }
    };
    let partnered = |prefill: u32, first: bool| {
        decodes
            .iter()
            .any(|&decode| partner(prefill, decode, first))
    };
    let prefills = taking(admits, lists.prefill.workers, prefill_places, available);
    let firsts = classes.first();
    let states_first = |prefill: u32| {
        let class = classes.prefills().get(prefill as usize);
        class.is_some_and(|&class| !firsts.of(class).is_empty())
    };
    let first = prefills
        .iter()
        .any(|&prefill| states_first(prefill) && partnered(prefill, true));
    let mut counted = prefills
        .iter()
        .copied()
        .filter(|&prefill| partnered(prefill, first));
    let Some(lead) = counted.next() else {
        return ReachedPair::NoneToCount;
    };
    let mut counted = iter::once(lead).chain(counted);
    let Some(prefill) = named.and_then(|number| counted.nth(number as usize)) else {
        return ReachedPair::NoWorker(PairSide::Prefill);
    };
    let places = match routed {
        Some(routed) => PairPlaces::Prefill(prefill, routed),
        None if lifted => PairPlaces::Prefill(prefill, decodes),
        None => {
            let mut partners = decodes
                .iter()
                .filter(|&&decode| partner(prefill, decode, first));
            let reached = named.and_then(|number| partners.nth(number as usize));
            let Some(&decode) = reached else {
                return ReachedPair::NoWorker(PairSide::Decode);
            };
            PairPlaces::Both(prefill, decode)
        }
    };
    ReachedPair::Places(places)
}

fn held_pair<'a, B: Beside<'a>>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &PairLists<'_>,
    beside: B,
    (reached, ruled_out): (ReachedPair, &dyn Fn() -> bool),
    mut call: Call,
) -> Result<Placement<'a>, Unplaced> {
    let places = match reached {
        ReachedPair::NoneToCount => {
            return beside.unnamed(engine, request, lists, ruled_out, &mut call);
        }
        ReachedPair::NoWorker(side) => return Err(missed(Some(side))),
        ReachedPair::Places(places) => places,
    };
    call.named = match places {
        PairPlaces::Both(..) => super::Named::Both,
        PairPlaces::Prefill(..) => super::Named::Prefill,
    };
    let placed = beside.asks(engine, request, lists.held_to(&places), &mut call);
    placed.map_err(|unplaced| beside.held(unplaced, &call))
}

#[inline(never)]
fn decode_alone<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &PairLists<'_>,
    counted: [SidePlaces<'_>; 2],
    (named, taken): Named,
    mut call: Call,
) -> Result<Placement<'a>, Unplaced> {
    let lifts = || lifts_under(engine, request, taken);
    let Some(decodes) = opened(lists, counted, request.admits, lifts) else {
        let ruled_out = || opened(lists, counted, None, lifts).is_some();
        return super::pair::unnamed(engine, request, lists, &ruled_out, &mut call);
    };
    // The rule's prefills, found ahead of the first ask: the asks behind it find no places again,
    // and two asks are the call's.
    let mut prefills: Option<Vec<u32>> = None;
    let stated = lists.prefill_places;
    hold_to_rule(request, Some(lists.prefill), stated, &mut prefills)?;
    if prefills.is_some() {
        call.spent.set(1);
    }
    // A text that is no number reaches no decode, where a decision counts.
    call.named_decode.set(named.unwrap_or(u32::MAX));
    let held_to = PairLists {
        prefill_places: prefills.as_deref().or(stated),
        decode_places: Some(&decodes),
        ..*lists
    };
    let lent = WorkerLists::Pair(held_to);
    let placed = super::pair::asks::<true, false>(engine, request, &held_to, &lent, &mut call);
    placed.map_err(|unplaced| match unplaced {
        Unplaced::NoWorkers => missed(call.unsent),
        other => other,
    })
}

fn lifts_under(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'_>,
    taken: Option<u32>,
) -> bool {
    let bindings = engine.document.spec.engine();
    match taken {
        None => bindings.lifts_prefills(request.model),
        Some(at) => bindings.lifts_prefills_at(at),
    }
}

pub(crate) fn opened(
    lists: &PairLists<'_>,
    [prefill_counted, decode_counted]: [SidePlaces<'_>; 2],
    admits: Option<WorkerRule<'_>>,
    lifts: impl FnOnce() -> bool,
) -> Option<Vec<u32>> {
    let available = |worker: &dyn Worker| worker.is_available();
    let decodes = taking(admits, lists.decode.workers, decode_counted, available);
    let prefills = lists.prefill.workers;
    let classes = lists.classes;
    let opens = |state: &dyn Fn(&dyn Worker) -> bool| {
        let pairs = |prefill: u32, &decode: &u32| classes.pairs(prefill as usize, decode as usize);
        let partnered = |prefill| decodes.iter().any(|decode| pairs(prefill, decode));
        any_taking(admits, prefills, prefill_counted, state, partnered)
    };
    let lifted = |worker: &dyn Worker| worker.routing_state().eligible_ignoring_overload();
    let opened = opens(&available) || (lifts() && opens(&lifted));
    opened.then_some(decodes)
}
