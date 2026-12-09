//! A request that names its worker: the one worker it goes to, by a number
//! its caller's client states. A single request names its one worker, a
//! pair one worker a side, and an encode request the workers of its pair
//! as a pair does: its number names no encoder.
//!
//! The spec's target source names the header a bound request reads
//! ([`KeySourceSpec::target`]). The number counts from 0 in the order of
//! the list the caller lends. Each worker counted meets the request's
//! hard demands ([`PlaceRequest::demands`]), is available by its own
//! test and is taken by the route's rule
//! ([`PlaceRequest::admits`]). The call reads the header once, ahead of
//! its one decision, counts, and holds that decision to the place of the
//! worker the number reaches ([`Constraints::places`]). The decision then
//! answers as it answers any request held to places: the document's
//! filters read the worker, and a worker an earlier attempt tried is
//! handed again. A request that names a worker is never plain, and goes to
//! no other worker: where the number reaches none, or the worker it
//! reaches cannot take the request after all, the request is shed under a
//! name of its own ([`TARGET_WORKER`]).
//!
//! The request's binding is the one that takes the request ([`number`]):
//! the one binding that answers for its model, or, under a document one of
//! whose bindings matches by a fact of the request, the binding the
//! request's own facts find. A request that finds no binding reads no
//! source and names no worker. The binding's profiles say whether the
//! number holds the request ([`holds_under`]): a single request names
//! its worker where its binding's own profile uses the plain hash ring,
//! and for a pair the binding's two profiles say which sides read the
//! number. Where a binding's canary alone uses that ring, the requests
//! the canary takes name their workers: by tenants or by a header those
//! are told ahead of the request's decision ([`taken_ahead`]), and by a
//! share they are drawn inside it, so there every request of the binding
//! names its worker. A request of any other profile carries the header
//! for nothing, and a pair neither of whose sides reads it does too. The
//! binding's rule for workers that are all vetoed counts the number.
//!
//! Where no worker of the list can be sent to, there is no worker to
//! count. The request then leaves its worker's hold and is placed by the
//! document as a request that names none, by the binding's rule for
//! workers that are all vetoed. It carries no routing value there: the
//! worker a request names outranks its routing value, so that value keeps
//! no worker over a veto.
//!
//! **A pair** ([`pair`]). Both sides share the spec's target header.
//! A side reads its number where its profile uses the plain hash ring
//! ([`Engine::names_worker_on`](crate::engine::framework::Engine::names_worker_on)).
//! That is the policy that reads the header in a gateway. The
//! prefill's number counts the prefills that can be sent to and have a
//! partner that can, at the places their host states for the side. A
//! worker at a place a standing veto of that host masks
//! ([`PairLists::prefill_stalled`], [`PairLists::decode_stalled`]) cannot
//! be sent to. Where
//! one of them has such a partner among its first partners, it counts
//! those prefills alone, as a pair's decision shows them alone. Where the
//! decode's side is the ring's too, its number counts those partners of
//! the prefill the number reached, and the pair's one decision is held to
//! the two places, a side each ([`PairLists::prefill_places`],
//! [`PairLists::decode_places`]). That decision books the decode with its
//! prefill under every document: a decode asked again behind the prefill
//! would be picked by the pair's routing value, so none is. Where the
//! decode's side is not the ring's, the decision is held to
//! the prefill's place and the decode is its own profile's pick. A pair
//! with no prefill to count leaves its hold with its routing value, which
//! keeps no prefill of a pair over a veto.
//!
//! Where the decode's side alone is the ring's ([`decode_alone`]), the
//! prefill is its profile's pick, known inside a decision alone. The call
//! then lends the places of the decodes that can be sent to, and each of
//! its decisions counts the decode's number among the partners there of
//! the prefill it picks ([`Constraints::target_worker`]), and books that
//! decode with its prefill.
//!
//! **An encode request** ([`encode`]). Its pair is counted as a pair's
//! is, by the same lines, and its call then asks as an encode request's
//! call does, lent the three lists with the pair held to the places the
//! number reached: three decisions at most, each held so. The count asks
//! no encoder: which workers an encoder serves is the route's rule to
//! say, and under no rule the number can reach a prefill no encoder
//! serves beside one that an encoder does, whose request is then shed
//! under [`TARGET_WORKER`]. The number names no encoder either: where the
//! count reaches a pair, what the call answers for its encoders stands as
//! it is. A request that names a worker and that the encode pass is not
//! laid for is its pair's alone, and answered as a pair is, by the pair's
//! own entry. One that names no worker is placed as under any other
//! document. A bound request reads the spec's target header once where
//! the view names one. Where the decode's side alone is the ring's, the
//! call lends the places of the decodes that can be sent to, as a pair's
//! does, and each of its decisions counts the decode's number among
//! those its encode pass admits, over the partners of the prefill it
//! picks: a decode that takes no images takes no number of a request
//! held to them.
//!
//! **A controller's served decision** counts by the same functions, over
//! the lists its worker objects lend: a single request's number by
//! [`reached`], a pair's by [`reached_pair`], and the decodes a pair's
//! decision counts its decode's number among by [`opened`]. An encode
//! request's frame is counted as its pair's, by [`reached_pair`], and by
//! [`opened`] where its decode's side alone reads the number. Its
//! tests are its own: a place the asking gateway may take, that none of
//! its standing vetoes holds back, whose worker is available by its own
//! test. Its frame states the number, which the asking host read by the
//! same source. The route's rule is that gateway's own code, and is not
//! asked there.
//!
//! [`Constraints::places`]: crate::engine::view::Constraints::places
//! [`Constraints::target_worker`]: crate::engine::view::Constraints::target_worker
//! [`KeySourceSpec::target`]: crate::document::spec::KeySourceSpec::target

use std::{convert::Infallible, iter, sync::Arc};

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

/// The shed of a request whose named worker cannot take it: the request
/// has no worker, and moves to no other. `side` is the side of a pair the
/// worker was missed on: the side whose count the number reached nobody of
/// ([`ReachedPair::NoWorker`]), the side the decision held to the worker's
/// place was left with nobody on, the side the call's last ask could not
/// send to ([`held`]), or the side of the list the route's rule then took
/// no worker of ([`again`](super::pair::again)).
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

/// What a decision held to a named worker answered in a placement's stead
/// (`unplaced`), as the request's answer, by the one mapping of every
/// call: where it named no worker because of the worker (no worker for
/// the call's asks, its own shed with no endpoint, or for workers over
/// their thresholds), the request is shed under [`TARGET_WORKER`]. The
/// shed is on the side that decision's shed names. Where the route's rule
/// took no worker of a list behind the call's first ask, that is the
/// list's side for a pair held to its named prefill alone, the named
/// prefill's first ([`again`](super::pair::again)), with an encode pass
/// laid for the request and with none. Where the call had no worker for its
/// asks it is on `unsent`, the side its last ask could not send to
/// ([`Call::unsent`]): none for a single request, and none for an encode
/// request the pass is laid for, whose walk writes none. Any other answer
/// stands as it is.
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

/// Whether the call of an encode request held to its pair was answered
/// `unplaced` for its encoders or over its lists whole, and not for that
/// pair: the number names no encoder, so such an answer is no miss of the
/// worker it names.
///
/// - No worker for the call's asks, where its last ask was given up for
///   an encoder alone ([`Call::past_encoder`]): that ask's pair could be
///   sent to.
/// - A shed its decision made for its encoders ([`encoders_shed`]).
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

/// Whether the shed of an encode decision held to its pair's places was
/// made for its encoders or over its lists whole, and not for that pair.
/// It is read behind that shed, ahead of anything else its thread asks.
/// The one test of both doors: the one call's ([`for_encoders`]) and a
/// controller's served decision's (`held_encode_answer`).
///
/// - A shed as saturated that the decision made over the encoders, by
///   that decision's own word ([`shed_over`]).
/// - A shed with no endpoint that names no side of the pair, under any
///   name but the places' ([`PLACES`]) and the rule's ([`ADMITS`]). A
///   pair's decision names the side it found nobody on. The encode pass
///   names none: it says its gaps of the encoders and of the pairs'
///   membership over the lists whole, whatever places the pair is held
///   to, and an item's own answer is its encoders'.
/// - A shed under the places' name that the decision made for the
///   encoders, by the same word: places its host states for them hold
///   the request off them.
///
/// The pass's refusal of a place the pair is held to bears the places'
/// name too, with no word of the encoders: it is the pair's. So is the
/// rule's refusal of the worker the request names. Both names are the
/// engine's own, and no document's stage runs under one
/// ([`KEPT`](crate::engine::decision::KEPT)): a stage that bears one all
/// the same is read as the engine's.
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

/// Whether the shed of an encode decision that was lent the decodes its
/// request's number counts is its encode pass's refusal of those places:
/// the number reached none of the decodes the pass admits, so the request
/// misses the worker it names, on the decode's side. Four things together
/// say it: a shed with no endpoint, under the places' name ([`PLACES`]),
/// that names no side, behind the decision's own word of its decodes
/// ([`ShedOver::Decodes`]). The pass's refusal of the prefills' places
/// bears that name on no side too and says no word, and a shed it makes
/// for the encoders says theirs ([`encoders_shed`]): each stands as it is.
///
/// The one test of both doors where the decode's side alone reads the
/// number: the one call's and a controller's served decision's
/// (`decode_alone_answer`). It is read behind that shed, ahead of
/// anything else its thread asks, as [`encoders_shed`] is.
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

/// One call for a single request over `list`, under a document that
/// names a target source
/// ([`AppliedSpec::names_target`](crate::document::spec::AppliedSpec::names_target)).
/// A request that names no worker is placed as under any other document
/// ([`super::single`]). It reads no source if no binding takes it.
/// A bound request names no worker where its target header holds no
/// text, and where its profile is not the plain hash ring
/// ([`holds_under`]).
///
/// One that names a worker has the list walked once, as far as the worker
/// its number reaches: each worker on the way is read by its own test of
/// being available, and the route's rule is asked of each that is. A
/// worker that fails a hard demand of the request is passed over ahead of
/// both, by the judgement the decision holds the request to
/// ([`PoolRecords::meeting`](crate::engine::records::PoolRecords::meeting)):
/// the request cannot be sent to it, so it takes no number. The
/// call's one decision is held to that worker's place, and the request
/// takes that worker or none. Where the walk finds no worker at all, the
/// request is placed as one that names no worker and carries no routing
/// value ([`super::single`]).
///
/// # Errors
///
/// A fault ([`DecisionRefused::Faulted`]),
/// counted as a decision's is, where the count's read of the list's
/// records panicked: a list lent with facts of another count than its
/// workers is refused where its value is made.
///
/// The request's shed with no endpoint, under [`TARGET_WORKER`], where a
/// worker of the list can be sent to: its header's text is no number,
/// fewer workers than the number asks can be sent to, the decision held to
/// the place named no worker because of the worker (its own shed with no
/// endpoint, or for workers over their thresholds), or the worker cannot
/// be sent to when the call comes to it: no longer ready, or refused by
/// the route's rule as a pick. Any other answer of [`super::single`]
/// stands as it is.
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
    let Some((named, _)) = number(engine, request).map_err(Unplaced::Refused)? else {
        return super::single(engine, request, Some(list), &mut call);
    };
    // The places of the workers that meet the request's hard demands,
    // ascending, where the demands leave a worker out. A request that
    // states none reads no record. The read may be the list's first, and
    // so the fill of its cell: it stands under the engine's catch, as a
    // decision's does.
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

/// Whether `canary`, the canary of the binding that takes `request`, takes
/// the request, asked ahead of the request's making: what [`number`]
/// answers the binding's word by for a request that carries a number,
/// where the canary's profile alone reads it ([`NumberHolds::Taken`]).
/// The canary reads the request's tenant or a header of the view, as the
/// facts stated with no request made hold them (`Made::taken_by`), so the
/// request's decision asks it the same and is answered the same.
///
/// # Errors
///
/// A fault of the header's read, counted as a decision's is.
///
/// Cold and out of line: a request of any other binding runs none of it.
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

/// The place of the binding that takes `request`, and that place again
/// where the request's own facts found it ([`Named`]). `None` where no
/// binding takes the request: it reads no source.
///
/// The model's own lookup answers for the binding first, and a lookup that
/// finds one runs nothing else. Where it finds none, under a document a
/// binding of which matches by a fact of the request, no one binding
/// answers for the model. The request's facts find its binding
/// ([`taken`]).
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

/// Which requests of the binding at `at` a number they carry holds, as
/// `request` is asked. The spec states its target source once, for every
/// binding. The number holds a single request where the profile that
/// reads it for the request is the hash ring keyed by no prefix
/// ([`Engine::names_worker_alone_at`](crate::engine::framework::Engine::names_worker_alone_at)).
/// It holds a pair, and an encode request's pair, where a side of the
/// binding is that ring's
/// ([`Engine::names_worker_at`](crate::engine::framework::Engine::names_worker_at)):
/// a pair's word follows its sides as a single request's follows its
/// profile. Under any other profile the header is carried for nothing:
/// the request names no worker, takes its estimate and is placed by its
/// profile's pick. The engine's own call asks this ahead of the header's
/// read, so such a request reads no header.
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

/// The place of the binding that takes `request` under the engine's
/// document, by what a binding's match reads of the request
/// (`Made::taker_whole`): the lookup of a request whose model's first
/// binding asks a fact of it. The facts are stated as the request's making
/// states them, under the engine's catch, and no request is made: the
/// binding found is the one the request's decision finds behind this
/// lookup, and the one its key is read off.
///
/// No estimate is taken here. Under a document a binding of which matches
/// by a request's estimated uncached tokens the number is read ahead of
/// the call's one estimate, off the key of the binding that the request's
/// whole prompt finds. A request that names its worker takes no estimate
/// behind this lookup either (`Made::held_blocks`): each statement of its
/// call states its whole prompt, so that binding decides it. Where
/// [`number`] answers none, the request takes its one estimate, which
/// may give it to another binding. The validator refuses the spec's
/// target source where that binding would read the number and the one
/// found here reads none.
///
/// Cold and out of line: a request whose model one binding takes whole
/// never comes here.
#[cold]
#[inline(never)]
fn taken(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'_>,
) -> Result<Option<u32>, DecisionRefused> {
    let maker = Made::new(engine.object, request, &[]);
    engine.caught(|| Ok(maker.taker_whole(&engine.document.spec)))
}

/// What holds a pair to the workers its request names: the number
/// ([`carried`]), which sides of the pair read it, the prefill's and then
/// the decode's
/// ([`Engine::names_worker_on`](crate::engine::framework::Engine::names_worker_on)),
/// and the place of the request's binding where the request found it
/// ([`Named`]). A request that finds no binding reads no source.
/// It also names no worker if the spec names no target source, it brings
/// no text under the header, or neither side uses the plain hash ring
/// ([`held_sides`]). The header is read only where a side reads the
/// number.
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

/// Whether `found` takes one of the places of `list` whose worker a
/// request can be sent to at this read: the one walk of a pair's count.
/// The places are handed to `found` ascending, as far as the first it
/// takes. No worker behind that place is read, and the route's rule is
/// asked of none there.
///
/// The places are looked for among those the count reads on the side
/// (`among`, and every place for `None`): those the list's host states, or
/// those of them whose worker meets the request's hard demands. A place a
/// standing veto of that host masks (`masked`, ascending) is none of them.
/// The workers of the rest that pass `state` and that the route's rule
/// takes are (`admits`, and every worker for `None`). The rule is asked of
/// a worker that passes at a place no veto masks, and of no other.
fn any_taking(
    admits: Option<WorkerRule<'_>>,
    list: LentList<'_>,
    (among, masked): SidePlaces<'_>,
    state: impl Fn(&dyn Worker) -> bool,
    mut found: impl FnMut(u32) -> bool,
) -> bool {
    let mut ends = |place: u32, worker: &Arc<dyn Worker>| {
        let worker = worker.as_ref();
        let admitted = || admits.is_none_or(|admits| admits(worker));
        let takes = masked.binary_search(&place).is_err() && state(worker) && admitted();
        takes && found(place)
    };
    match among {
        None => (0..)
            .zip(&list.workers[..])
            .any(|(place, worker)| ends(place, worker)),
        // A place past the list's end names no worker.
        Some(among) => among.iter().any(|&place| {
            let worker = list.workers.get(place as usize);
            worker.is_some_and(|worker| ends(place, worker))
        }),
    }
}

/// The places of `list` whose worker a request can be sent to at this
/// read, ascending: every place of the count's walk ([`any_taking`]),
/// which ends at none of them. They are kept in a list made once for the
/// places the count reads on the side, so that no place grows it.
fn taking(
    admits: Option<WorkerRule<'_>>,
    list: LentList<'_>,
    counted: SidePlaces<'_>,
    state: impl Fn(&dyn Worker) -> bool,
) -> Vec<u32> {
    let mut places = Vec::with_capacity(counted.0.map_or(list.workers.len(), <[u32]>::len));
    any_taking(admits, list, counted, state, |place| {
        places.push(place);
        false
    });
    places
}

/// One call for a pair over `lists`, under a document that names a
/// target source. A pair that names no worker is placed as under any
/// other document ([`super::pair::place`]). No binding takes it, it
/// carries no text under the header, or neither side uses the plain
/// hash ring
/// ([`Engine::names_worker_on`](crate::engine::framework::Engine::names_worker_on)).
/// One whose decode side alone is such a ring's has its decode counted
/// inside each decision ([`decode_alone`]).
///
/// One that names a worker has its two lists read once: each worker by its
/// own test of being available, and the route's rule asked of each that
/// is, at the places the lists' host states. A worker that fails what its
/// side's role is held to of the request's hard demands
/// ([`Demands::held_by`](crate::engine::Demands::held_by)) is passed over
/// ahead of both, by the judgement the decision holds each side to: it
/// takes no number, as none takes a single request's ([`single`]). Nor
/// does a worker at a place a standing veto of the lists' host masks
/// ([`PairLists::prefill_stalled`], [`PairLists::decode_stalled`]): a host
/// states there a veto its worker objects do not carry, and the count
/// reads the mask wherever it reads a worker's own test. The
/// prefill's number counts
/// the prefills among them that pair with a decode among them
/// ([`PartnerClasses::pairs`](crate::engine::PartnerClasses::pairs)), and
/// those that pair with one first, alone, where there is one
/// ([`PartnerClasses::pairs_first`](crate::engine::PartnerClasses::pairs_first)).
/// Where the decode side is the ring's too, the decode's number counts the
/// partners so counted of the prefill reached, and the call's one decision
/// is held to the two places. It books the decode with its prefill under
/// every document ([`PlaceRequest::decode_again`]), and no ask follows it.
/// Where it is not, the decision is held to the
/// prefill's place, and the call asks again as any pair's does
/// ([`super::pair::asks`]): a rule the request states is then asked of
/// that one place, and of the decodes.
///
/// The count is one function ([`reached_pair`]), which a controller's
/// served decision asks too, over its own two lists.
///
/// Where no decode can be sent to, a decode over its overload thresholds
/// alone counts as a prefill's partner, and the decode's number is not
/// read: the binding's rule for decodes that are all over them takes the
/// decode by load. That count reads the decodes' whole mask too
/// ([`PairLists::decode_stalled`], the places of
/// [`PairLists::decode_held`] among them): the lift of the overload veto
/// lifts no standing veto of the host. Under a binding that sheds such a
/// pool no decode counts
/// so, and then no prefill is counted. Where no prefill is counted at all,
/// the pair is placed as one that names no worker
/// ([`super::pair::asks`]), and a pool its binding sheds is shed there as
/// it is for any pair. A side masked whole is placed so too: that decision
/// lifts a mask no hold stands on as its last resort. One thing differs
/// from a pair that names no worker: under a picker that takes turns its
/// rule is asked of no list ahead of its first ask
/// ([`super::pair::Ahead`]). The count asked it.
/// Unlike a single request it keeps its routing value
/// there: under the plain ring that value keeps no prefill of a pair over a
/// veto.
///
/// `read` is what the request's call read of its header ahead of this
/// function ([`held_sides`]): an encode request's that the encode pass is
/// not laid for, read under the engine's catch ([`encode`]). A pair's own
/// arm states none, and the header is read here.
///
/// The gateway's own pair selection counts so: the candidates its
/// prefill's policy is handed
/// (`model_gateway/src/routers/common/placement.rs:2723-2728`,
/// `:2754-2771`, `:2818`), the open partners of its pick (`:2884-2887`),
/// and a decode pool all over its thresholds, where its shedding is off
/// (`:2648`, `:2653-2655`, `:2909-2912`), on main `4b41f39a7`. It
/// narrows both pools of a pinned request to its wire ahead of that count
/// (`:2635-2640`).
///
/// # Errors
///
/// A fault ([`DecisionRefused::Faulted`]),
/// counted as a decision's is, where the count's read of a list's records
/// panicked: a list lent with facts of another count than its workers is
/// refused where its value is made.
///
/// The pair's shed with no endpoint, under [`TARGET_WORKER`], where a
/// prefill was counted: the header's text is no number, fewer workers than
/// the number asks were counted on a side, or the decision held to the
/// places named no pair that can be sent to ([`held`]). The shed names the
/// side the worker was missed on ([`missed`]): the gateway's own pair
/// selection names the role of the policy that found its target nowhere,
/// the prefill's and then the decode's
/// (`model_gateway/src/routers/common/placement.rs:3044`, `:3090`, with
/// the policy's miss at
/// `model_gateway/src/policies/consistent_hashing.rs:187-193`, on main
/// `d43c7b2a9`). Where the decision held to the places says that its
/// prefills are full, the answer is [`Unplaced::PrefillsFull`] as for any
/// pair's decision: the named prefill is waited for. Any other answer of
/// [`super::pair::place`] stands as it is.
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

/// One call for an encode request over its three `lists`, under a document
/// that names a target source. The number names the pair's sides. An
/// item's key picks its encoder among those that serve the held prefill.
///
/// A request that names no worker ([`held_sides`]) is placed as under any
/// other document ([`super::encode::three`]), whatever it states of its
/// items. Only a request that finds a binding reads the target header.
///
/// One that names a worker and that the encode pass is not laid for
/// (`EncodeItems::lays_a_pass`, the pass's own test) is its pair's alone:
/// it states no items
/// ([`PlaceRequest::encode`]), or none by an empty list, and holds its
/// decode to no images. It is answered as a pair that names that worker
/// is, by the pair's own arm over the pair's two lists ([`pair`]), which
/// is told what was read here. Its entry is the pair's: what the entry
/// for three lists alone declines does not apply to it, and it is
/// observed as a pair's request is.
///
/// For any other the pair is counted as a pair's is, by the same lines
/// ([`named`]): the sides that read the number are the pair's, and the
/// number counts the prefills the request can be sent to that pair with a
/// decode it can ([`reached_pair`]). What an encode request's call does
/// otherwise stands in one place ([`Beside`]). It then asks as an encode
/// request's does ([`super::encode::asks`]), lent the three lists with
/// the pair held to the places the number reached, and a miss is the
/// pair's shed under [`TARGET_WORKER`] ([`held_miss`]). Where no prefill
/// is counted, it is placed as any encode request
/// ([`super::encode::asks`]), with no rule asked ahead of its first ask.
///
/// What the call answers for its encoders, or over its lists whole,
/// stands as it is ([`for_encoders`]): a shed its decision made so, and
/// its answer of no worker where its last ask was given up for an encoder
/// alone. Where the rule is asked of the lists and refuses the worker the
/// request names, that refusal is the pair's, whatever the ask before it
/// was given up for.
/// A pair held on both sides is asked again behind an ask given up for an
/// encoder alone, held as it was, and its next decision is told the
/// encoder that could not be sent to: behind a side that cannot be sent
/// to it has no worker, as in a pair's own call. A pair held on its
/// prefill alone asks again as any pair's does, and its decode is each
/// decision's own pick.
///
/// The count asks no encoder. Which prefills an encoder serves is the
/// route's rule to say ([`PlaceRequest::admits`]), as the gateway's own
/// selection is told it by its stage's filter: the count asks that rule of
/// each worker it counts. Under a request that states no rule the number
/// counts as a pair's does. It can reach a prefill no encoder serves
/// beside one that an encoder does, or a decode that takes no images
/// beside one that does, for a request that holds its decode to them: the
/// decision held to that place then places nobody, and the request is
/// shed under [`TARGET_WORKER`]. It takes the worker it names or none.
///
/// Each side of the pair is counted among the workers that meet its part
/// of the request's hard demands, as the request's decision holds that
/// side. Where the request carries an item that is the demands less the
/// media's parts, which the encoders meet
/// ([`Demands::beside_encoders`]), and the whole of them where it
/// carries none.
///
/// A binding whose decode side alone is a plain hash ring's has its number
/// counted inside a pair's decision ([`decode_alone`]). An encode
/// request's decision counts it too, among the decodes its encode pass
/// admits. Under a binding that lists labels it goes on counting those
/// decodes, whatever their labels, and takes the one it reaches only
/// where that decode carries them.
///
/// The header's read stands under the engine's catch here, for every
/// request with three lists, as the read of such a request's headers did
/// while its decision alone made it: a reader that panics costs its
/// request alone, and is counted as a decision's fault is. The count's
/// own reads of a worker are a pair's ([`reached_pair`]).
///
/// # Errors
///
/// Those of [`pair`], with the answers of [`super::encode::place`] where
/// it names those of [`super::pair::place`]. The count runs ahead of the
/// request's decision, as a pair's does. So a miss is said ahead of
/// whatever that decision would answer: what it would decline, and what
/// it would say of the request's encoders.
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

    /// As the pair's own call does ([`decode_alone`]): the places of the
    /// decodes that can be sent to are lent beside the lists, and each
    /// decision of the call is stated the number. It counts the number
    /// among those decodes that its encode pass admits, over the partners
    /// of the prefill it picks: a decode that takes no images takes no
    /// number of a request held to them. The call asks as an encode
    /// request's does ([`super::encode::asks`]), and a request with no
    /// prefill that opens its pair is placed as one that names no worker
    /// ([`super::encode::unnamed`]).
    ///
    /// The call's answer is mapped as the pair's own call maps it
    /// ([`decode_alone`]): where no pair its asks named could be sent to,
    /// the request misses its worker, but behind an ask given up for an
    /// encoder alone ([`Call::past_encoder`]), which is no miss of the
    /// decode it names. One answer more is the target's miss, on the
    /// decode's side: the pass's refusal of the lent decodes
    /// ([`decodes_refused`]), where the number reached none of the decodes
    /// the pass admits. Any other answer stands as it is: a shed of the
    /// prefill side is the decision's own, and so is what the call
    /// answers for its encoders.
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

/// The lines of [`pair`] and of [`encode`] for a request that names its
/// worker (`held`: its number, the sides that read it, and the binding it
/// was read under), over the pair's two `lists`: the demands, the masks
/// and one count. `beside` says whose call it is ([`Beside`]): a pair's
/// own ([`Alone`]), or an encode request's with its three lists and its
/// items ([`Three`]).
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
    // The places of each side whose worker meets what its role is held to
    // of the request's hard demands, among the places its host states,
    // where a demand leaves a worker out: the one test of them, which a
    // call's rule reads too ([`super::pair::meeting`]).
    let mut meeting = [Vec::new(), Vec::new()];
    let stated = super::pair::meeting(engine, demands, lists, &mut meeting)?;
    // A place a standing veto of the lists' host masks takes no number
    // either, among the available workers and among the decodes over
    // their thresholds alone: the mask says of a place what a worker
    // object's own test says where the host's objects carry its vetoes.
    // A place a hold of the host stands on is a place of the mask.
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
    let ruled_out = || unruled() != ReachedPair::NoneToCount;
    held_pair(engine, request, lists, beside, (reached, &ruled_out), call)
}

/// Where the number a pair names its workers by reaches
/// ([`reached_pair`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReachedPair {
    /// No prefill is counted: there is nobody to name, and the pair leaves
    /// its hold.
    NoneToCount,
    /// A prefill is counted and the number reaches no worker on the side
    /// named: its text is no number, or fewer workers are counted there.
    /// The prefills are counted first.
    NoWorker(PairSide),
    /// The place of the prefill the number reaches, and of the decode it
    /// reaches among that prefill's partners. No decode where the
    /// decode's number is not read: its side is no plain ring's, or a
    /// decode over its thresholds alone counted as a partner.
    Places(u32, Option<u32>),
}

/// The count of a pair that names its worker on its prefill's side, the
/// one count of both doors: the one call in a host's own process
/// ([`pair`]) and a controller's served decision hand it their own two
/// lists, and what each states beside them.
///
/// `counted` is what the count reads of each side, the prefill's and then
/// the decode's. `named` is the number, `None` for a text that is no
/// number, and whether the decode's side reads it too. `admits` is the
/// route's rule, asked as [`taking`] asks it: `None` for a caller that
/// has none, as a controller is. `steers` is whether the binding steers a
/// decode pool that is all over its thresholds, asked where no decode can
/// be sent to and of no other pair.
///
/// The prefill's number counts the prefills that can be sent to and pair
/// with a decode that can, and those that pair with one first, alone,
/// where there is one. The decode's number counts the partners so counted
/// of the prefill reached. Where no decode can be sent to and the binding
/// steers, a decode over its thresholds alone counts as a partner, and
/// the decode's number is not read.
pub(crate) fn reached_pair(
    lists: &PairLists<'_>,
    [prefill_places, decode_places]: [SidePlaces<'_>; 2],
    (named, decode_named): (Option<u32>, bool),
    admits: Option<WorkerRule<'_>>,
    steers: impl FnOnce() -> bool,
) -> ReachedPair {
    let available = |worker: &dyn Worker| worker.is_available();
    let mut decodes = taking(admits, lists.decode, decode_places, available);
    let lifted = decodes.is_empty() && steers();
    if lifted {
        let but_overloaded =
            |worker: &dyn Worker| worker.routing_state().eligible_ignoring_overload();
        decodes = taking(admits, lists.decode, decode_places, but_overloaded);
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
    let prefills = taking(admits, lists.prefill, prefill_places, available);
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
    let decode = if decode_named && !lifted {
        let mut partners = decodes
            .iter()
            .filter(|&&decode| partner(prefill, decode, first));
        let reached = named.and_then(|number| partners.nth(number as usize));
        let Some(&decode) = reached else {
            return ReachedPair::NoWorker(PairSide::Decode);
        };
        Some(decode)
    } else {
        None
    };
    ReachedPair::Places(prefill, decode)
}

/// The asks of a pair's call behind its count ([`reached_pair`]), held to
/// the places the count reached: the prefill's, and the decode's where
/// the count read the decode's number. Where there was no prefill to
/// count, the pair is placed as one that names no worker, with no rule
/// asked ahead of its first ask ([`super::pair::unnamed`]). `ruled_out`
/// says whether the request's rule alone left the count nobody: a count
/// that asks no rule counts a prefill
/// ([`super::pair::nobody_named`]).
///
/// An encode request's call asks as an encode request's does
/// ([`Beside::asks`]), lent its three lists with the pair held to the same
/// places, and each answer of [`super::pair::place`] named here is then
/// the one of [`super::encode::place`]. What it answers for its encoders
/// is no miss of the pair, and stands ([`Beside::held`]).
///
/// # Errors
///
/// The pair's shed with no endpoint, under [`TARGET_WORKER`], where the
/// number reached no worker on a side, and where the decision held to the
/// places named no pair that can be sent to ([`held_miss`]). Any other
/// answer of [`super::pair::place`] stands as it is.
fn held_pair<'a, B: Beside<'a>>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    lists: &PairLists<'_>,
    beside: B,
    (reached, ruled_out): (ReachedPair, &dyn Fn() -> bool),
    mut call: Call,
) -> Result<Placement<'a>, Unplaced> {
    let (prefill, decode) = match reached {
        ReachedPair::NoneToCount => {
            return beside.unnamed(engine, request, lists, ruled_out, &mut call);
        }
        ReachedPair::NoWorker(side) => return Err(missed(Some(side))),
        ReachedPair::Places(prefill, decode) => ([prefill], decode.map(|decode| [decode])),
    };
    // The pair's lists as the call's asks read them: the prefill's place,
    // and the decode's where the request names one.
    let held_to = PairLists {
        prefill_places: Some(&prefill),
        decode_places: decode
            .as_ref()
            .map_or(lists.decode_places, |decode| Some(decode)),
        ..*lists
    };
    // The pair held on both sides stands on one pair of places: its
    // decision books the decode with its prefill, and behind a worker of
    // the pair it cannot send to no second one is made. An encode
    // request's call decides again behind an encoder alone, held as it
    // was. Held to its prefill alone, the call asks again as any pair's
    // does, and its rule is asked of that one place: a rule that then
    // takes no worker of a list sheds the request on that list's side,
    // the named prefill's first.
    call.named = if decode.is_some() {
        super::Named::Both
    } else {
        super::Named::Prefill
    };
    let placed = beside.asks(engine, request, held_to, &mut call);
    placed.map_err(|unplaced| beside.held(unplaced, &call))
}

/// The call of a pair that names its worker where the decode's side alone
/// reads the header: the prefill is the pick of its own profile, known
/// inside a decision alone, so no place stated ahead says the decode. The
/// decodes are read once here, as [`pair`] reads them, among the places it
/// counts on the decode's side (`counted`, the prefill's side and then the
/// decode's: the places whose worker meets what its role is held to of the
/// request's hard demands, and the mask of its host), and their places are
/// lent beside the lists. Each decision of the call is stated the number
/// ([`Call::named_decode`]) and counts it among those places, over the
/// partners of the prefill it picks: its first partners where the pair is
/// made among those. The call asks again as any pair's does
/// ([`super::pair::asks`]), and each of its asks is lent the same places.
/// Each decision books the decode with its prefill under every document:
/// a decode asked again behind the prefill would count no number.
/// So a rule the request states is asked of both lists here, and of no
/// list behind that: of each decode as it is counted, of the prefills as
/// far as the first that opens the pair, and then of every prefill at the
/// places the caller states, ready or not ([`hold_to_rule`]). A decode the
/// rule refuses as a pick is counted by the call's next ask as it was by
/// its first.
///
/// Where no prefill opens the pair, the header is not read, and the pair
/// is placed as one that names no worker, with no rule asked ahead of its
/// first ask ([`super::pair::Ahead`]). Where the rule alone left none
/// that opens it, the call's first decision takes no turn of a list
/// ([`super::pair::unnamed`]). A prefill opens it where it is
/// read as [`pair`] reads its prefills (the same places, mask, test and
/// rule) and a decode counted here partners it. So no decode that can be
/// sent to opens none: the binding's rule for decodes that are all over
/// their thresholds then takes the decode by load. And a decision's
/// default for a prefill pool its vetoes refuse pairs by load over the
/// decodes at its places: the lent places would hide the others from it.
/// A prefill over its thresholds alone opens the pair too where its
/// profile places among such prefills ([`Engine::lifts_prefills`]). A
/// decision still reaches that default under a number where the fleet
/// changes between this read and its own: it then pairs among the lent
/// decodes.
///
/// The decodes, and whether a prefill opens the pair, are one function's
/// read ([`opened`]), which a controller's served decision asks too.
///
/// The gateway's own pair selection counts the open partners of its
/// prefill policy's pick so
/// (`model_gateway/src/routers/common/placement.rs:2884-2887`,
/// `:2914-2920`), reads no header for a decode pool all over its
/// thresholds (`:2909-2912`), and none where no prefill is open: it
/// answers there as for a pair that names no worker, and pairs by load a
/// pool whose every worker is vetoed (`:2729-2747`, `:2772-2798`). It
/// counts a prefill over its thresholds as open under a policy that
/// weighs load itself, its shedding off (`:2672-2680`). The lines are
/// main `4b41f39a7`'s.
///
/// # Errors
///
/// The pair's shed with no endpoint, under [`TARGET_WORKER`]: the
/// decision's own, where the number reaches no partner of its pick or the
/// decode it reaches is shed, and the call's, where no pair its asks named
/// could be sent to. The shed of a request whose rule takes no prefill:
/// with no endpoint under `admits`, or its first decision's shed as
/// saturated where that stands ([`super::pair::again`]). Any other answer
/// of [`super::pair::place`] stands as it is.
///
/// [`Engine::lifts_prefills`]: crate::engine::framework::Engine::lifts_prefills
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
        // A request that names its worker is not held ahead of its first
        // ask (`pair::Ahead`): its count asked the rule. Whether the rule
        // alone left it nobody: a read that asks no rule finds a prefill
        // that opens the pair.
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
/// ([`Engine::lifts_prefills`]): the model's one, or the one the request
/// found (`taken`, the second of [`Named`]). A pair's call and an encode
/// request's ask it of the same binding.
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

/// The decodes a pair's decision counts its decode's number among, where
/// the decode's side alone reads the name: the one read of both doors, the
/// one call in a host's own process ([`decode_alone`]) and a controller's
/// served decision. They are the places of the decodes that can be sent
/// to, among those `counted` states for the decode's side, the second of
/// its two. `admits` is the route's rule, as [`reached_pair`] takes it.
///
/// `None` where no prefill opens the pair, so the number is not read. A
/// prefill opens it where it is read as [`reached_pair`] reads its
/// prefills and one of those decodes partners it. A prefill over its
/// thresholds alone opens it too where its profile places among such
/// prefills: `lifts` says so, and is asked where no available prefill
/// opens the pair and of no other pair.
///
/// The prefills are read in their list's order as far as the first that
/// opens the pair ([`any_taking`]): no prefill behind it is read, and the
/// route's rule is asked of none there. Where none opens the pair, the
/// walk goes on to the last of the prefills' places.
pub(crate) fn opened(
    lists: &PairLists<'_>,
    [prefill_counted, decode_counted]: [SidePlaces<'_>; 2],
    admits: Option<WorkerRule<'_>>,
    lifts: impl FnOnce() -> bool,
) -> Option<Vec<u32>> {
    let available = |worker: &dyn Worker| worker.is_available();
    let decodes = taking(admits, lists.decode, decode_counted, available);
    let classes = lists.classes;
    let opens = |state: &dyn Fn(&dyn Worker) -> bool| {
        let pairs = |prefill: u32, &decode: &u32| classes.pairs(prefill as usize, decode as usize);
        let partnered = |prefill| decodes.iter().any(|decode| pairs(prefill, decode));
        any_taking(admits, lists.prefill, prefill_counted, state, partnered)
    };
    let lifted = |worker: &dyn Worker| worker.routing_state().eligible_ignoring_overload();
    let opened = opens(&available) || (lifts() && opens(&lifted));
    opened.then_some(decodes)
}
