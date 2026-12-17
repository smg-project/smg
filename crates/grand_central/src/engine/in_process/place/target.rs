//! A request that names its worker by a number its client states under the
//! spec's target header ([`KeySourceSpec::target`]).
//!
//! The number counts from 0, in the lent list's order, the workers that meet
//! the request's hard demands ([`PlaceRequest::demands`]), are available, and
//! that the route's rule takes ([`PlaceRequest::admits`]). The header is read
//! once, ahead of the call's first decision. Its decisions are held to the places
//! reached ([`Constraints::places`]; a pair's asks: [`held_pair`], [`decode_alone`])
//! and answer as for any request held to places.
//!
//! - Only a request a binding takes reads the header ([`number`]), and the
//!   binding's profiles say whether the number holds it ([`holds_under`]).
//! - Where no worker of the list can be sent to there is none to count: the
//!   request is placed as one that names no worker, by the binding's rule for
//!   workers that are all vetoed (a single request with no routing value).
//! - Otherwise a request that names a worker goes to no other: where the number
//!   reaches none, or that worker cannot take the request, it is shed under
//!   [`TARGET_WORKER`].
//!
//! Entry points: [`single`], [`pair`] and [`encode`], whose number names the pair and
//! no encoder. A controller's served decision counts by the same functions over its
//! own lists and tests ([`reached`], [`reached_pair`], [`opened`]), asking no route rule.
//!
//! [`Constraints::places`]: crate::engine::view::Constraints::places
//! [`KeySourceSpec::target`]: crate::document::spec::KeySourceSpec::target

use std::{cell::Cell, convert::Infallible, iter, slice, sync::Arc};

use smg_worker::identity::basic::Worker;

use super::{admitted, hold_to_rule, Call, Made, PlaceRequest, Unplaced};
#[cfg(feature = "controller")]
use crate::engine::decision::{Decision, Shed};
use crate::{
    document::spec::AppliedSpec,
    engine::{
        decision::{PairSide, ShedReason, ADMITS, PLACES, TARGET_WORKER},
        decision_engine::DecisionRefused,
        framework::{Canary, EncodeItems, NumberHolds, ShedOver},
        in_process::{call::ASKS, lists::LentList, pair::shed_over, request::WorkerRule, Loaded},
        view::Phase,
        Demands, EncodeLists, PairLists, WorkerLists,
    },
    tracking::Placement,
};

/// The shed of a request whose named worker cannot take it: it moves to no
/// other worker. `side` is the pair's side the worker was missed on: where the
/// count reached nobody ([`ReachedPair::NoWorker`]), where the held decision found
/// nobody or the call's last ask could not send ([`held`]), or the list the
/// route's rule then took no worker of ([`again`](super::pair::again)).
const fn missed(side: Option<PairSide>) -> Unplaced {
    Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: TARGET_WORKER,
        retry_after_secs: 1,
        side,
    }
}

/// [`missed`] on no side: a single request's.
const MISSED: Unplaced = missed(None);

/// What a decision held to a named worker answers, as the request's
/// answer ([`held_miss`]), behind a call whose last ask could not send to
/// `unsent`.
fn held<'a>(
    placed: Result<Placement<'a>, Unplaced>,
    unsent: Option<PairSide>,
) -> Result<Placement<'a>, Unplaced> {
    placed.map_err(|unplaced| held_miss(unplaced, unsent))
}

/// What a decision held to a named worker answered (`unplaced`), as the
/// request's answer. No worker for the call's asks is the request's shed under
/// [`TARGET_WORKER`] on `unsent` ([`Call::unsent`]); a shed with no endpoint or
/// for workers over their thresholds becomes that shed, on the side the
/// decision's shed names. Any other answer stands as it is.
fn held_miss(unplaced: Unplaced, unsent: Option<PairSide>) -> Unplaced {
    match unplaced {
        Unplaced::NoWorkers => missed(unsent),
        Unplaced::Shed {
            reason: ShedReason::NoEndpoints | ShedReason::Saturated,
            side,
            ..
        } => missed(side),
        other => other,
    }
}

/// Whether an encode request's call, held to its pair, answered `unplaced` for
/// its encoders or over its lists whole, not for that pair: the number names no
/// encoder, so that is no miss. Either no worker for the asks where the last ask
/// was given up for an encoder alone ([`Call::past_encoder`]), or a shed its
/// decision made for its encoders ([`encoders_shed`]).
fn for_encoders(unplaced: &Unplaced, call: &Call) -> bool {
    match *unplaced {
        Unplaced::NoWorkers => call.past_encoder,
        Unplaced::Shed {
            reason,
            emptied_by,
            side,
            ..
        } => encoders_shed(reason, emptied_by, side),
        _ => false,
    }
}

/// Whether the shed of an encode decision held to its pair's places was made for its encoders or
/// over its lists whole, not for that pair; read behind that shed, ahead of anything else its
/// thread asks ([`shed_over`]). A saturated shed is theirs by the decision's word; a side-less shed
/// with no endpoint is the encode pass's (a pair's names its side): theirs, except the pair's own
/// refusals, under [`PLACES`] without that word and under [`ADMITS`].
fn encoders_shed(reason: ShedReason, emptied_by: &str, side: Option<PairSide>) -> bool {
    // The decision's own word of a shed it made over the encoders.
    let over_encoders = || shed_over() == Some(ShedOver::Encoders);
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

/// Whether the shed of an encode decision lent the decodes its number counts is
/// its encode pass's refusal of those places, so the request misses its named
/// decode: no endpoint, under [`PLACES`], on no side, and the decision's own word
/// [`ShedOver::Decodes`] (the pass's refusal of the prefills' places says none).
/// Read behind that shed, as [`encoders_shed`] is.
fn decodes_refused(reason: ShedReason, emptied_by: &str, side: Option<PairSide>) -> bool {
    reason == ShedReason::NoEndpoints
        && side.is_none()
        && emptied_by == PLACES
        && shed_over() == Some(ShedOver::Decodes)
}

/// [`held_answer`] for an encode request's frame: what its one decision
/// answered for its encoders, or over its lists whole, stands as it is
/// ([`encoders_shed`]), as in a host's own process. Any other shed with no
/// endpoint, or for workers over their thresholds, is the pair's, and
/// takes the target's name.
#[cfg(feature = "controller")]
pub(crate) fn held_encode_answer(decision: Decision) -> Decision {
    let stands = matches!(
        &decision,
        Decision::Shed(shed) if encoders_shed(shed.reason, shed.emptied_by, shed.side)
    );
    if stands {
        decision
    } else {
        held_answer(decision)
    }
}

/// [`held`] for a controller's served decision, the one decision it held
/// to a named worker's place: the decision's own, but that a shed with no
/// endpoint, or for workers over their thresholds, is the request's shed
/// under [`TARGET_WORKER`]. The decision named no worker because of that
/// worker, and the request moves to no other. The shed keeps the side and
/// the trace of the decision that ran: the trace names the profile that
/// decision was made under, as any shed made once a profile is resolved
/// does.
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

/// What a controller's served decision answers for an encode request's
/// frame whose decode's side alone reads the number, behind the one
/// decision that was lent the decodes the number counts: the decision's
/// own, but that its pass's refusal of those decodes ([`decodes_refused`])
/// is the request's shed under [`TARGET_WORKER`], for the decode's side,
/// as in a host's own process. Any other answer stands as it is, as a
/// pair's frame's does there: a shed of the prefill side is the
/// decision's own.
#[cfg(feature = "controller")]
pub(crate) fn decode_alone_answer(decision: Decision) -> Decision {
    match decision {
        Decision::Shed(shed) if decodes_refused(shed.reason, shed.emptied_by, shed.side) => {
            missed_behind(shed, Some(PairSide::Decode))
        }
        other => other,
    }
}

/// The shed of a request whose named worker cannot take it, on `side`, as
/// a controller's served decision answers it behind the decision's own
/// `shed`: it keeps the trace of the decision that ran.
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

/// Where the number a single request names its worker by reaches
/// ([`reached`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reached {
    /// No worker of the list can be sent to: there is none to count, and
    /// the request leaves its worker's hold.
    NoneToCount,
    /// A worker of the list can be sent to and the number reaches none:
    /// its text is no number, or fewer workers can be sent to.
    NoWorker,
    /// The place of the worker the number reaches.
    Place(u32),
}

/// The count of a single request that names its worker, the one count of
/// both doors: the one call in a host's own process ([`single`]) and a
/// controller's served decision hand it their own tests.
///
/// `number` counts, from 0 and in the list's order, the workers of
/// `workers` the request can be sent to: those `takes` answers for, asked
/// with each worker's place. `None` is a text that is no number, which
/// reaches no worker of any list. `takes` is asked of each worker in turn
/// as far as the worker the number reaches, and of none behind it: with no
/// number, as far as the first worker it answers for.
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

/// One call for a single request over `list`, under a spec that names a target
/// source ([`AppliedSpec::names_target`](crate::document::spec::AppliedSpec::names_target)).
/// A request that names no worker ([`number`]) is placed as under any other spec
/// ([`super::single`]).
///
/// The list is walked once, as far as the worker the number reaches. A worker
/// that fails a hard demand is passed over first
/// ([`PoolRecords::meeting`](crate::engine::records::PoolRecords::meeting)); each
/// other is read by its own availability test and, if available, the route's
/// rule. The one decision is held to the reached worker's place, so the request
/// takes that worker or none.
///
/// # Errors
///
/// - A fault ([`DecisionRefused::Faulted`]), counted as a decision's, where the
///   read of the list's records panicked.
/// - The request's shed with no endpoint under [`TARGET_WORKER`] where a worker of
///   the list can be sent to but the number reaches none ([`Reached::NoWorker`]).
/// - The same shed where the held decision names no worker because of that worker
///   ([`held_miss`]), or finds it no longer ready or refused by the rule as a pick.
/// - Any other answer of [`super::single`], as it is.
///
/// [`super::single`]: fn@super::single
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
    // The ascending places of the workers that meet the request's hard
    // demands, where a demand leaves one out. The read may be the list's
    // first, filling its cell, so it runs under the engine's catch.
    let mut meeting = Vec::new();
    let narrowed = !request.demands.is_none()
        && engine
            .caught(|| {
                let records = engine.members_of(list).records(spec, &engine.clock);
                let unmet = records.meeting(request.demands, None, &mut meeting);
                Ok(unmet.is_some())
            })
            .map_err(Unplaced::Refused)?;
    let mut meets = meeting.iter().copied().peekable();
    let place = match reached(&list.workers[..], named, |place, worker| {
        let met = !narrowed || meets.next_if_eq(&place).is_some();
        met && worker.is_available() && admitted(request, worker)
    }) {
        Reached::NoneToCount => {
            call.unkeyed = true;
            return super::single(engine, request, Some(list), &mut call);
        }
        Reached::NoWorker => return Err(MISSED),
        Reached::Place(place) => place,
    };
    call.admitted = Some(vec![place].into());
    // The call's one decision: behind a worker it cannot send to, no
    // second one is made.
    call.spent.set(ASKS - 1);
    held(super::single(engine, request, Some(list), &mut call), None)
}

/// What a request names its worker by ([`number`]): the number, `None`
/// where the header's text is no number, and the place of the request's
/// binding where the request found it ([`taken`]), `None` where the
/// model's own lookup answered.
pub(super) type Named = (Option<u32>, Option<u32>);

/// The number `request` names its worker by, read once from the spec's
/// target header when a binding takes it. `None` where it names none:
/// the number would not hold it under its binding's profiles
/// ([`holds_under`]), or it carries no number ([`carried`]).
///
/// # Errors
///
/// A fault of the lookup by the request ([`taken`]), counted as a
/// decision's is.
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
    let bindings = spec.engine();
    if let Some(at) = bindings.binding_position(request.model, Phase::Single) {
        return named_under(spec, at, request, |c| taken_ahead(engine, request, c));
    }
    if !bindings.matches_requests() {
        return Ok(None);
    }
    if let Some(takers) = engine.members_of(list).single_takers(spec, request.model) {
        let mut absent = 0_u64;
        let Some((at, ..)) =
            engine.caught(|| Ok(request.match_single(spec, takers, &mut absent)))?
        else {
            return Ok(None);
        };
        return named_under(spec, at, request, |c| taken_ahead(engine, request, c));
    }
    Ok(number(engine, request)?.map(|(named, _)| named))
}

/// Whether `canary`, the canary of the binding that takes `request`, takes it
/// ([`NumberHolds::Taken`]), asked ahead of the request's making. The canary reads
/// the tenant or a view header as the facts stated with no request made hold them
/// (`Made::taken_by`), so the request's decision is answered the same.
///
/// # Errors
///
/// A fault of the header's read, counted as a decision's is.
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

/// [`number`] as the frame of a request that asks a controller states it
/// (`InProcess::place_asked`): the number the request carries
/// ([`carried`]), whatever profile decides it. The controller that
/// decides the frame says whether the number holds the request, by the
/// profile of the document it decides under, as it says which sides of
/// a pair read it. So a request that names its profile is judged by
/// the document held for that name, on this road as in the host's own
/// call.
///
/// # Errors
///
/// Those of [`number`].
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

/// The place of the binding that takes `request` and, where the request's own
/// facts found it ([`taken`]) rather than the model's lookup, that place again
/// ([`Named`]). `None` where no binding takes it: it reads no source.
///
/// # Errors
///
/// A fault of the lookup by the request ([`taken`]), counted as a
/// decision's is.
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

/// What `request` carries under the spec's target header
/// ([`KeySources::target`](crate::document::KeySources::target)), read
/// once under the binding at `at`: the number, `None` where the header's
/// text is no number. `None` where the binding reads no target source,
/// and where the request carries no text under the header.
fn carried(spec: &AppliedSpec, at: u32, request: &PlaceRequest<'_>) -> Option<Option<u32>> {
    let sources = spec.key_sources_at(at)?;
    sources.target_by(&super::ByKeptName::of(request))
}

/// Which requests of the binding at `at` a carried number holds, as `request` is
/// asked: a single request where its reading profile is the hash ring keyed by no prefix
/// ([`Engine::names_worker_alone_at`](crate::engine::framework::Engine::names_worker_alone_at)),
/// and a pair, or an encode request's pair, where a side is that ring's
/// ([`Engine::names_worker_at`](crate::engine::framework::Engine::names_worker_at)).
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

/// The number `request` names its worker by under the binding at `at`:
/// what it carries under the spec's target source ([`carried`]), where a
/// number holds it ([`holds_under`]). The estimate's test asks by the
/// place it found (`Made::carries_number`).
///
/// `taken` says whether the binding's canary takes the request. It is
/// asked only where the canary's profile alone reads the number and each
/// request tells whether the canary takes it ([`NumberHolds::Taken`]),
/// and behind the header's read: a request that carries no number asks
/// the canary nothing.
///
/// # Errors
///
/// What `taken` answers in the canary's stead.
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

/// Whether `request` names its worker by a number under the binding at
/// `at` ([`named_under`]), for a caller that stands under the engine's
/// catch already: `taken` answers with no fault of its own.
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

/// The place of the binding whose match takes `request` (`Made::taker_whole`), with no estimate: a
/// match on estimated uncached tokens reads the whole prompt. A request that names its worker takes
/// none later either (`Made::held_blocks`), so its decision finds this binding; one that names none
/// takes its estimate, which may find one that reads the number only where this one does
/// (`check_estimated_targets`). Cold: only a request whose model no binding takes whole comes here.
#[cold]
#[inline(never)]
fn taken(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'_>,
) -> Result<Option<u32>, DecisionRefused> {
    let maker = Made::new(engine.object, request, &[]);
    engine.caught(|| Ok(maker.taker_whole(&engine.document.spec)))
}

/// What holds a pair to the workers its request names: the number ([`carried`]),
/// whether the prefill's and the decode's side read it
/// ([`Engine::names_worker_on`](crate::engine::framework::Engine::names_worker_on)),
/// and the place of the binding where the request found it ([`Named`]).
/// [`held_sides`] answers none where no binding takes the request, neither side
/// uses the plain hash ring, the spec names no target source, or the request
/// brings no text under it. The header is read only where a side reads it.
type Held = (Option<u32>, [bool; 2], Option<u32>);

/// What holds the pair of `request` to the workers it names ([`Held`]):
/// one lookup of the sides that read the number, off the request's
/// binding, and one read of the header where a side reads it.
///
/// # Errors
///
/// A fault of the lookup by the request ([`taken`]), counted as a
/// decision's is.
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

/// Which sides of the pair of `request` read a number it carries, the
/// prefill's and then the decode's: off the request's binding, the
/// model's own where `taken` is `None`
/// ([`Engine::names_worker_on`](crate::engine::framework::Engine::names_worker_on)).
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

/// Whether a side of the pair of `request` reads the number the request
/// carries ([`sides_reading`]): the host's own engine holds such a pair
/// to the workers it names ([`held_sides`]). `taken` is the place
/// [`stated`] answered beside the number. The call that asks a
/// controller asks it of an encode request with items: one that a side
/// reads the number of stays with its host.
#[cfg(feature = "follower")]
pub(super) fn a_side_reads(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'_>,
    taken: Option<u32>,
) -> bool {
    sides_reading(engine, request, taken) != [false; 2]
}

/// What a pair's count reads of one side beside its list: the places it
/// counts among, every place for `None`, and the places a standing veto of
/// the lists' host masks. Both ascending.
pub(crate) type SidePlaces<'a> = (Option<&'a [u32]>, &'a [u32]);

/// Visit `among` (all places for `None`) in ascending order. `masked` must also be sorted.
/// Test only unmasked workers, first against `state` and then the route rule, if any.
/// Stop reading workers as soon as `found` accepts a qualifying place.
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
        // A place past the list's end names no worker.
        Some(among) => among.iter().any(|&place| {
            let worker = workers.get(place as usize);
            worker.is_some_and(|worker| ends(place, worker))
        }),
    }
}

/// Collect every qualifying place in ascending order ([`any_taking`]).
/// Reserve space for the whole search so the list never needs to grow.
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

/// Read availability before asking the rule once per place, even at masked places.
/// Keep both the places it accepts and the unmasked, available subset.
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

/// One call for a pair over `lists`, under a spec that names a target source. One
/// that names no worker ([`held_sides`]) is placed as any pair ([`super::pair::place`]);
/// one whose decode side alone reads the number is counted inside each decision
/// ([`decode_alone`]). `read` is what [`encode`] read of the header; `None` reads it here.
///
/// Otherwise both lists are read once and counted by [`reached_pair`], each side
/// among the workers that meet its role's part of the hard demands
/// ([`Demands::held_by`](crate::engine::Demands::held_by)), at places no standing
/// veto of the lists' host masks ([`PairLists::prefill_stalled`],
/// [`PairLists::decode_stalled`]): the host states vetoes its worker objects do
/// not carry. The asks behind the count are [`held_pair`]'s.
///
/// # Errors
///
/// - A fault ([`DecisionRefused::Faulted`]), counted as a decision's, where the
///   read of a list's records panicked.
/// - The pair's shed with no endpoint under [`TARGET_WORKER`], on the side missed
///   ([`missed`]), where a prefill is counted and the number reaches none on a side.
/// - The same shed where the decision held to the places names no pair that can be
///   sent to ([`held`]).
/// - [`Unplaced::PrefillsFull`] where that decision says its prefills are full: the
///   named prefill is waited for.
/// - Any other answer of [`super::pair::place`], as it is.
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

/// One call for an encode request over its three `lists`, under a spec that names
/// a target source. The number names the pair's sides, never an encoder: each
/// item's key picks its encoder among those that serve the held prefill. The
/// header is read under the engine's catch: a reader that panics faults its request alone.
///
/// A request that names no worker ([`held_sides`]) is placed as any other
/// ([`super::encode::three`]). One the encode pass is not laid for
/// (`EncodeItems::lays_a_pass`) is its pair's alone: [`pair`] answers it, and it is
/// observed as a pair's request. Any other has its pair counted as a pair's
/// ([`named`], with [`Three`]), then asks as an encode request does
/// ([`super::encode::asks`]), lent the three lists with the pair held.
///
/// # Errors
///
/// - Those of [`pair`], with [`super::encode::place`]'s answers for
///   [`super::pair::place`]'s, and a miss said ahead of what the decision would answer.
/// - Under no route rule, a number that reaches a prefill no encoder serves, or a
///   decode that takes no images for a request held to them: shed under [`TARGET_WORKER`].
/// - What the call answers for its encoders, as it is ([`for_encoders`]); the rule's
///   refusal of the named worker is the pair's, whatever the ask before it was given up for.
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
        // No item stated, or none the pass is laid for: the request is
        // answered as a pair that names its worker is, by the pair's own
        // arm, which is told what was read here.
        None => pair(engine, request, &lists.pair, Some(held)),
    }
}

/// What stands beside the pair's two lists in the call of a request that
/// names its worker, and with it what that call does at the five places
/// where a pair's own call and an encode request's differ. The lines the
/// two calls share are one function over it ([`named`]).
trait Beside<'a>: Copy {
    /// What each side of the pair is held to of the request's hard
    /// demands, as the request's decision holds that side.
    fn demands(self, request: &PlaceRequest<'a>) -> Demands;

    /// The call of a request whose pair has no prefill to count, over the
    /// pair's `lists` as they were handed. `ruled_out` says whether the
    /// request's rule alone left the count nobody
    /// ([`super::pair::nobody_named`]).
    fn unnamed(
        self,
        engine: Loaded<'static, '_>,
        request: &PlaceRequest<'a>,
        lists: &PairLists<'_>,
        ruled_out: &dyn Fn() -> bool,
        call: &mut Call,
    ) -> Result<Placement<'a>, Unplaced>;

    /// The call where the decode's side alone reads the number, behind
    /// what the count reads of each side (`counted`). `named` is the
    /// number, with the binding it was read under ([`Named`]).
    fn decode_alone(
        self,
        engine: Loaded<'static, '_>,
        request: &PlaceRequest<'a>,
        lists: &PairLists<'_>,
        counted: [SidePlaces<'_>; 2],
        named: Named,
        call: Call,
    ) -> Result<Placement<'a>, Unplaced>;

    /// The call's asks with its pair held to the places the count reached
    /// (`held_to`).
    fn asks(
        self,
        engine: Loaded<'static, '_>,
        request: &PlaceRequest<'a>,
        held_to: PairLists<'_>,
        call: &mut Call,
    ) -> Result<Placement<'a>, Unplaced>;

    /// What those asks answered in a placement's stead (`unplaced`), as
    /// the request's answer ([`held_miss`]), behind the asks of `call`.
    /// It is handed no placement: every hand of a placement is a copy.
    fn held(self, unplaced: Unplaced, call: &Call) -> Unplaced;
}

/// A pair's own call: nothing stands beside its two lists. The call of a
/// request with three lists that the encode pass is not laid for is a
/// pair's own too ([`encode`]).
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
        // A request that names its worker is not held ahead of its first
        // ask (`pair::Ahead`): its count asked the rule.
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

/// What stands beside the pair's two lists in an encode request's call:
/// its three lists, and the items as its call lends them
/// ([`super::encode::ringed`]).
type Three<'l, 'i> = (&'l EncodeLists<'l>, EncodeItems<'i>);

impl<'a> Beside<'a> for Three<'_, '_> {
    /// The hard demands less the media's parts where the request carries
    /// an item: its encoders meet those
    /// ([`Demands::beside_encoders`]). A request that carries no item
    /// takes no encoder, and holds its pair to the whole.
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
        // A request that names its worker is not held ahead of its first
        // ask (`pair::Ahead`): its count asked the rule.
        super::encode::unnamed(engine, request, lists, items, ruled_out, call)
    }

    /// [`decode_alone`] for an encode request: each decision counts the number among the lent
    /// decodes its encode pass admits, over its prefill pick's partners; under a binding that lists
    /// labels it counts them whatever their labels, taking the one reached only where it carries
    /// them. A miss: no pair the asks named can be sent to, unless an ask was given up for an
    /// encoder alone ([`Call::past_encoder`]); or [`decodes_refused`].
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
            // As the pair's call: whether the rule alone left it nobody.
            let ruled_out = || opened(pair, counted, None, lifts).is_some();
            return super::encode::unnamed(engine, request, lists, items, &ruled_out, &mut call);
        };
        // The rule's prefills, found ahead of the first ask, as the pair's
        // call finds them.
        let mut prefills: Option<Vec<u32>> = None;
        let stated = pair.prefill_places;
        hold_to_rule(request, Some(pair.prefill), stated, &mut prefills)?;
        if prefills.is_some() {
            call.spent.set(1);
        }
        // A text that is no number reaches no decode, where a decision counts.
        call.named_decode = Some(named.unwrap_or(u32::MAX));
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
        placed.map_err(|unplaced| match unplaced {
            Unplaced::NoWorkers if !call.past_encoder => missed(call.unsent),
            Unplaced::Shed {
                reason,
                emptied_by,
                side,
                ..
            } if decodes_refused(reason, emptied_by, side) => missed(Some(PairSide::Decode)),
            other => other,
        })
    }

    /// An encode request's own asks ([`super::encode::asks`]), lent its
    /// three lists with the pair held: the decision places each item's
    /// encoder beside the pair it is held to.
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

    /// The pair's mapping, less what the call answered for its encoders
    /// ([`for_encoders`]): the number names none of them, so that answer
    /// stands as it is. An encode request's walk writes no side
    /// ([`Call::unsent`]), so its miss behind asks that sent to nobody
    /// names none.
    fn held(self, unplaced: Unplaced, call: &Call) -> Unplaced {
        if for_encoders(&unplaced, call) {
            unplaced
        } else {
            held_miss(unplaced, call.unsent)
        }
    }
}

/// The lines [`pair`] and [`encode`] share for a request that names its worker
/// (`held`: its number, the sides that read it, and its binding), over the pair's
/// two `lists`: the demands, the masks and one count. `beside` says whose call it
/// is: a pair's own ([`Alone`]) or an encode request's ([`Three`]).
fn named<'a, B: Beside<'a>>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &PairLists<'_>,
    (named, [prefill_named, decode_named], taken): Held,
    beside: B,
) -> Result<Placement<'a>, Unplaced> {
    let call = Call::default();
    let spec = &engine.document.spec;
    // What each side is held to of the request's hard demands, as the
    // request's decision holds it.
    let demands = beside.demands(request);
    // The places of each side whose worker meets its role's part of the hard
    // demands, among those its host states, where a demand leaves one out: the
    // one test of them, which a call's rule reads too ([`super::pair::meeting`]).
    let mut meeting = [Vec::new(), Vec::new()];
    let stated = super::pair::meeting(engine, demands, lists, &mut meeting)?;
    // A place the host's standing veto masks takes no number, among available
    // workers and among decodes over their thresholds alone: the mask says what
    // a worker's own test would. A place a host's hold stands on is masked.
    let prefill_places = (stated[0], lists.prefill_stalled);
    let decode_places = (stated[1], lists.decode_stalled);
    let counted = [prefill_places, decode_places];
    if !prefill_named {
        return beside.decode_alone(engine, request, lists, counted, (named, taken), call);
    }
    // Asked of the binding the number was read under: the model's one,
    // or the one the request found.
    let steers = || match taken {
        None => spec.engine().steers_all_vetoed(request.model),
        Some(at) => spec.engine().steers_all_vetoed_at(at),
    };
    let named = (named, decode_named);
    let reached = reached_pair(lists, counted, named, request.admits, steers);
    // Whether the rule alone left that count nobody: a count that asks no
    // rule counts a prefill. Asked where the request's own counted none.
    let unruled = || reached_pair(lists, counted, named, None, steers);
    let ruled_out = || !matches!(unruled(), ReachedPair::NoneToCount);
    held_pair(engine, request, lists, beside, (reached, &ruled_out), call)
}

/// Where the number a pair names its workers by reaches
/// ([`reached_pair`]).
#[derive(Debug)]
pub(crate) enum ReachedPair {
    /// No prefill is counted: there is nobody to name, and the pair leaves
    /// its hold.
    NoneToCount,
    /// A prefill is counted and the number reaches no worker on the side named (no
    /// number, or too few counted there); prefills are counted first.
    NoWorker(PairSide),
    /// The named prefill and the decodes its decision can use.
    Places(PairPlaces),
}

#[derive(Debug)]
pub(crate) enum PairPlaces {
    Both(u32, u32),
    Prefill(u32, Vec<u32>),
}

impl<'a> PairLists<'a> {
    /// A scorer may use every decode's load to estimate a missing report.
    /// Keep the decodes the route takes even when only the prefill was named.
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

/// The count of a pair that names its worker on its prefill's side, shared by
/// [`pair`] and a controller's served decision, each over its own lists. `counted`
/// is what it reads of each side, prefill then decode; `named` is the number
/// (`None` for a text that is no number) and whether the decode's side reads it.
/// `admits` is the route's rule, asked as [`taking`] asks it (`None` for a caller
/// with none, as a controller). `steers` says whether the binding steers a decode
/// pool all over its thresholds, asked only where no decode can be sent to.
///
/// The prefill's number counts the sendable prefills that pair with a sendable
/// decode, only those that pair with one first where any does; the decode's counts
/// the reached prefill's partners so counted. With no sendable decode and `steers`,
/// a decode over its thresholds alone is a partner, and the decode's number is unread.
pub(crate) fn reached_pair(
    lists: &PairLists<'_>,
    [prefill_places, decode_places]: [SidePlaces<'_>; 2],
    (named, decode_named): (Option<u32>, bool),
    admits: Option<WorkerRule<'_>>,
    steers: impl FnOnce() -> bool,
) -> ReachedPair {
    let available = |worker: &dyn Worker| worker.is_available();
    let decode_workers = lists.decode.workers;
    // A pair held to its prefill alone hands placement every decode the
    // rule takes: placement reads their states and the binding's labels.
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
            // The walk above asked the rule of every place it holds.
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
    // A first partner is looked for where a prefill's class states one:
    // under classes that state none, no decode is read for it.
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

/// The asks behind a pair's count, held to the places it reached.
/// With no prefill to count, the pair is placed as one
/// naming no worker, keeping its routing value, with no rule asked ahead of its first
/// ask ([`super::pair::unnamed`]); `ruled_out`: did the rule alone leave it nobody.
///
/// # Errors
///
/// - The pair's shed with no endpoint under [`TARGET_WORKER`] where the number
///   reached no worker on a side, or the held decision named no pair that can be sent to.
/// - Any other answer of [`super::pair::place`] (of [`super::encode::place`] for an
///   encode request), as it is; an encode request's answers for its encoders stand.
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
    // How the asks are held (`super::Named`): held on both sides, no ask follows
    // one that could not send to the pair, but behind an encoder alone for an
    // encode request; held on its prefill alone, the call asks as any pair's does.
    call.named = match places {
        PairPlaces::Both(..) => super::Named::Both,
        PairPlaces::Prefill(..) => super::Named::Prefill,
    };
    let placed = beside.asks(engine, request, lists.held_to(&places), &mut call);
    placed.map_err(|unplaced| beside.held(unplaced, &call))
}

/// The call of a pair whose decode's side alone reads the number: its prefill is each
/// decision's pick, so the sendable decodes ([`opened`]) are lent and each decision
/// counts the number ([`Call::named_decode`]) among its pick's partners, booking that
/// decode with it under every spec. No prefill opens the pair: placed as naming none.
///
/// # Errors
///
/// - The pair's shed with no endpoint under [`TARGET_WORKER`]: the decision's, where
///   the number reaches no partner of its pick or the decode reached is shed.
/// - The same shed, on [`Call::unsent`], where no pair the asks named can be sent to.
/// - Where the rule takes no prefill: the shed with no endpoint under `admits`, or
///   the first decision's shed as saturated where it stands ([`super::pair::again`]).
/// - Any other answer of [`super::pair::place`], as it is.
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
        // Not held ahead of its first ask (`pair::Ahead`): its count asked the
        // rule. The rule alone left it nobody where a read that asks no rule
        // finds a prefill that opens the pair.
        let ruled_out = || opened(lists, counted, None, lifts).is_some();
        return super::pair::unnamed(engine, request, lists, &ruled_out, &mut call);
    };
    // The rule's prefills, found ahead of the first ask: the asks behind
    // it find no places again, and two asks are the call's.
    let mut prefills: Option<Vec<u32>> = None;
    let stated = lists.prefill_places;
    hold_to_rule(request, Some(lists.prefill), stated, &mut prefills)?;
    if prefills.is_some() {
        call.spent.set(1);
    }
    // A text that is no number reaches no decode, where a decision counts.
    call.named_decode = Some(named.unwrap_or(u32::MAX));
    let held_to = PairLists {
        prefill_places: prefills.as_deref().or(stated),
        decode_places: Some(&decodes),
        ..*lists
    };
    let lent = WorkerLists::Pair(held_to);
    let placed = super::pair::asks::<true, false>(engine, request, &held_to, &lent, &mut call);
    // Each pair the asks named held the one decode: the shed is on the
    // side the call's last ask could not send to.
    placed.map_err(|unplaced| match unplaced {
        Unplaced::NoWorkers => missed(call.unsent),
        other => other,
    })
}

/// Whether the binding a decode's number was read under lifts its prefills
/// ([`Engine::lifts_prefills`]): the model's one, or the one the request found
/// (`taken`, the second of [`Named`]).
///
/// [`Engine::lifts_prefills`]: crate::engine::framework::Engine::lifts_prefills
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

/// The decodes a pair's decision counts its decode's number among, where the
/// decode's side alone reads it; shared by [`decode_alone`] and a controller's
/// served decision. They are the sendable decodes at the decode side's places of
/// `counted`; `admits` is the route's rule, as [`reached_pair`] takes it.
///
/// `None` where no prefill opens the pair, so the number is not read: none read as [`reached_pair`]
/// reads prefills partners one of these decodes, nor, where `lifts` (asked only then), does one
/// over its thresholds alone. Then a pair with no sendable decode goes to the binding's rule for
/// decodes all over their thresholds, and one whose prefills its vetoes refuse to a decision's
/// default, pairing by load over the decodes at its places, which lent places would hide; a
/// decision under a number still reaches that default where the fleet changed after this read, and
/// then pairs among the lent decodes.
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
