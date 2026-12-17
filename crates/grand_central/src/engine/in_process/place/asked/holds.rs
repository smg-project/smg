//! Check controller targets best first against the host's current lists. The route must
//! admit a ready single worker or both ready sides of a pair. See [`encoders_hold`] for
//! encoders. Runtime checks apply to each side.
//!
//! A breaker veto excludes the worker for this host until the window or session ends or
//! the host's follower lifts it. If only that worker could serve a request, either engine
//! sheds it while the breaker refuses it. The controller can keep shedding it until the
//! veto ends even if the breaker allows an earlier trial.

use std::{iter, ptr, sync::Arc, time::Duration};

use smg_worker::{
    health::circuit_breaker::CircuitState,
    identity::basic::{BasicWorker, Worker},
    registry::Generation,
};

use super::opens;
use crate::{
    engine::{
        decision::{Decision, Pick},
        framework::{EncodeItems, EncodePlaced},
        in_process::{
            encode::EncodeLists, lists::LentList, made::ready_by, pair::PairLists, place::admitted,
            request::PlaceRequest, WorkerLists,
        },
        view::WorkerId,
        Role,
    },
    service::{
        client::{wire, Link},
        proto,
    },
    store::{EncodeHandoff, GatewayId},
    tracking::Encoders,
    worker_host::Objects,
};

/// Index in the pick, host worker and optional decode.
type Taken = (usize, Arc<dyn Worker>, Option<Arc<dyn Worker>>);

/// Match `sendable` on one routing-state read. Ask the route only about ready workers.
pub(super) fn sends<G: Generation>(
    found: Found<'_, G>,
    request: &PlaceRequest<'_>,
    row: WorkerId,
    worker: &dyn Worker,
) -> bool {
    stands_ready(found, row, worker) && admitted(request, worker)
}

/// The list containing the target and the link that returned it, for [`says_refused`].
pub(super) struct Found<'a, G> {
    pub(super) objects: &'a Objects<G>,
    pub(super) link: &'a Link,
    pub(super) list: &'a Arc<[Arc<dyn Worker>]>,
}

impl<G> Clone for Found<'_, G> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<G> Copy for Found<'_, G> {}

/// Only the host sees its breaker's refusal at send time. With vetoes enabled, report
/// only a worker ready by status that the breaker refused, subject to [`says_refused`].
fn stands_ready<G: Generation>(found: Found<'_, G>, row: WorkerId, worker: &dyn Worker) -> bool {
    let state = worker.routing_state();
    let ready = ready_by(state);
    if !ready && state.healthy && found.link.says_breaker_vetoes() {
        says_refused(found, row, worker);
    }
    ready
}

/// Try to report the remaining open window, at most one frame per window per session.
/// Without a window or standing session, skip the veto. Count alternatives for the gateway
/// in that session's welcome. Under the write lock, `Link::veto_window` rechecks the session
/// and vetoes on substitutes in `beside` so two vetoes cannot rely on each other's worker.
/// Vetoing the last worker would force a shed and preclude another target or local fallback.
#[cold]
#[inline(never)]
fn says_refused<G: Generation>(found: Found<'_, G>, row: WorkerId, worker: &dyn Worker) {
    let Some(left) = open_window_left(worker) else {
        return;
    };
    let Some((session, gateway)) = found.link.standing_session() else {
        return;
    };
    if let Some(beside) = stands_beside(found, row, worker, gateway) {
        found.link.veto_window(row, left, &beside, session);
    }
}

/// Require a substitute in the request list and, for multiple models, in each same-role
/// registry list containing this object. Include both served and registered models.
/// The host must know both rows. Use the controller's `Reach::stands_in_for` rule for
/// gateway access and coverage of all the refused worker's wires. The substitute must
/// be healthy and free of link vetoes of any kind. Leave breakers unchanged.
fn stands_beside<G: Generation>(
    found: Found<'_, G>,
    row: WorkerId,
    worker: &dyn Worker,
    gateway: Option<GatewayId>,
) -> Option<Vec<WorkerId>> {
    let Found {
        objects,
        link,
        list,
    } = found;
    let refused = objects.reach_of(row)?;
    // Without a welcome subject, gateway zero admits only workers reachable by all gateways.
    let gateway = gateway.unwrap_or(GatewayId::LOCAL);
    let this = |held: &Arc<dyn Worker>| ptr::addr_eq(Arc::as_ptr(held), ptr::from_ref(worker));
    // Subset hints, binding labels and demands apply to individual requests. Both engines
    // check those separately against the remaining list.
    let stands = |other: &Arc<dyn Worker>| {
        let ready = !this(other) && other.is_healthy();
        let (record, reach) = ready.then(|| objects.reach_standing(other)).flatten()?;
        let stands = reach.stands_in_for(refused, gateway) && !link.vetoed(record);
        stands.then_some(record)
    };
    let mut beside = vec![list.iter().find_map(stands)?];
    let primary = worker.model_id();
    let mut others: Vec<String> = Vec::new();
    let mut named = |id: &str| {
        if id != primary && !others.iter().any(|known| known == id) {
            others.push(id.to_owned());
        }
    };
    worker.any_model(&mut |card| {
        named(&card.id);
        false
    });
    for card in worker.metadata().spec.models.all() {
        named(&card.id);
    }
    if others.is_empty() {
        return Some(beside);
    }
    let (registry, role) = (objects.registry(), worker.worker_type());
    for model in iter::once(primary).chain(others.iter().map(String::as_str)) {
        let listed = registry.get_by_model(model);
        if listed.iter().any(this) {
            let of_role = |other: &&Arc<dyn Worker>| other.worker_type() == role;
            beside.push(listed.iter().filter(of_role).find_map(stands)?);
        }
    }
    Some(beside)
}

/// Only `BasicWorker` supplies a window here. Peek without advancing the breaker.
/// An expired window can still read open until the next routing read, but has no time left.
fn open_window_left(worker: &dyn Worker) -> Option<Duration> {
    let object = worker.as_any().downcast_ref::<BasicWorker>()?;
    let breaker = object.circuit_breaker.load();
    if !matches!(breaker.peek_state(), CircuitState::Open) {
        return None;
    }
    let window = breaker.config().timeout_duration;
    let left = window.checked_sub(breaker.time_since_last_state_change())?;
    (!left.is_zero()).then_some(left)
}

/// The holder writes the registry, so its record normally gives the listed object.
/// If a borrowed list still contains the previous object, the registry may still name it
/// by the id in the holder's entry. Skip this fallback while a row is leaving, including
/// when a key's row is replaced. The holder writes the new entry first, so the registry
/// can still list the old row's object under that id. Skip unknown rows and unlisted objects.
pub(super) fn object_in<G: Generation>(
    objects: &Objects<G>,
    list: LentList<'_>,
    row: WorkerId,
) -> Option<(Arc<dyn Worker>, usize)> {
    let place = |object: &Arc<dyn Worker>| list.cell.place_of(list.workers, object);
    let own = objects.object_of(row)?;
    if let Some(at) = place(&own) {
        return Some((own, at));
    }
    if objects.leaving() {
        return None;
    }
    let listed = objects.registry().get(&objects.object(row)?)?;
    let at = place(&listed)?;
    Some((listed, at))
}

pub(super) fn holds<G: Generation>(
    objects: &Objects<G>,
    link: &Link,
    request: &PlaceRequest<'_>,
    list: LentList<'_>,
    pick: &Pick,
) -> Option<Taken> {
    let found = Found {
        objects,
        link,
        list: list.workers,
    };
    pick.targets.iter().enumerate().find_map(|(index, target)| {
        if target.pair.is_some() {
            return None;
        }
        let (object, place) = object_in(objects, list, target.id)?;
        let sent = sends(found, request, target.id, object.as_ref())
            && on_held_runtime(request, Role::Single, place);
        sent.then_some((index, object, None))
    })
}

/// Runtime zero imposes no runtime constraint on any side.
pub(super) fn on_held_runtime(request: &PlaceRequest<'_>, role: Role, place: usize) -> bool {
    request.demands.runtime == 0 || states_runtime(request, role, place)
}

/// For a held runtime, a missing role list fails this check. A list without facts passes
/// every worker here. Otherwise require a matching fact in the placement list, even if
/// the ask used another list. A list with facts but no match passes nobody.
/// Read the list here so unrestricted requests need no list fields for this check.
#[cold]
#[inline(never)]
fn states_runtime(request: &PlaceRequest<'_>, role: Role, place: usize) -> bool {
    let list = match (role, &request.lists) {
        (Role::Single, WorkerLists::Single(list)) => list,
        (
            Role::Prefill,
            WorkerLists::Pair(pair) | WorkerLists::Encode(EncodeLists { pair, .. }),
        ) => &pair.prefill,
        (Role::Decode, WorkerLists::Pair(pair) | WorkerLists::Encode(EncodeLists { pair, .. })) => {
            &pair.decode
        }
        (Role::Encode, WorkerLists::Encode(three)) => &three.encoders,
        _ => return false,
    };
    let Some(facts) = list.facts else {
        return true;
    };
    let held = request.demands.runtime;
    facts
        .get(place)
        .is_some_and(|facts| facts.demands.runtime == held)
}

/// Apply [`opens`] before asking the route about either side. Return the prefill's
/// list position alongside the target so encoders can check handoff.
pub(super) fn pair_holds<G: Generation>(
    objects: &Objects<G>,
    link: &Link,
    request: &PlaceRequest<'_>,
    lists: &PairLists<'_>,
    pick: &Pick,
) -> Option<(Taken, usize)> {
    let found = |list| Found {
        objects,
        link,
        list,
    };
    let (prefills, decodes) = (found(lists.prefill.workers), found(lists.decode.workers));
    pick.targets.iter().enumerate().find_map(|(index, target)| {
        let (prefill, at) = object_in(objects, lists.prefill, target.id)?;
        let decode_row = target.pair?.decode_id;
        let (decode, decode_at) = object_in(objects, lists.decode, decode_row)?;
        let both = opens(lists, at, decode_at, false)
            && sends(prefills, request, target.id, prefill.as_ref())
            && sends(decodes, request, decode_row, decode.as_ref())
            && on_held_runtime(request, Role::Prefill, at)
            && on_held_runtime(request, Role::Decode, decode_at);
        both.then_some(((index, prefill, Some(decode)), at))
    })
}

/// Check encoders against the first pair that holds. With no items, use the pair alone.
pub(super) fn encode_holds<G: Generation>(
    objects: &Objects<G>,
    link: &Link,
    request: &PlaceRequest<'_>,
    lists: &EncodeLists<'_>,
    told: (&Decision, Option<&proto::EncodePlaced>),
    pick: &Pick,
) -> Option<(Taken, Encoders)> {
    let (taken, prefill) = pair_holds(objects, link, request, &lists.pair, pick)?;
    let encoders = match request.encode {
        Some(items) => encoders_hold(objects, link, request, lists, told, &items, prefill)?,
        None => Encoders::default(),
    };
    Some((taken, encoders))
}

/// `stated` must list positions in ascending order.
pub(super) fn among(stated: &[u32], place: usize) -> bool {
    u32::try_from(place).is_ok_and(|place| stated.binary_search(&place).is_ok())
}

/// `None` allows any position in this list for this check.
pub(super) fn taken(places: Option<&[u32]>, place: usize) -> bool {
    places.is_none_or(|places| among(places, place))
}

/// Only keyed items need one fact per encoder and one class per prefill. These are the
/// host's two columns. A mismatch makes the local engine decline by column name before
/// any profile runs. Skip the ask on mismatch. If placement finds a mismatch after the
/// wait, discard the answer even for a shed or queue.
pub(super) fn columns_fit(lists: &EncodeLists<'_>, items: Option<&EncodeItems<'_>>) -> bool {
    items.is_none_or(|items| items.keys.is_empty())
        || (lists.facts.len() == lists.encoders.workers.len()
            && lists.prefill_classes.len() == lists.pair.prefill.workers.len())
}

/// Check the answer against the restated items in key order. [`wire::placed`] requires
/// one encoder when the answer says `one`, otherwise one per key or chunk. A single failure
/// rules out the whole answer, as in local placement.
///
/// For keyed items [`columns_fit`] must hold.
/// Encoders bypass the route rule but use the same breaker veto policy as pair workers.
/// They must hand off to this prefill, handle references themselves when present, push
/// items sent as one and pass prepared input for chunks.
pub(super) fn encoders_hold<G: Generation>(
    objects: &Objects<G>,
    link: &Link,
    request: &PlaceRequest<'_>,
    lists: &EncodeLists<'_>,
    (decision, told): (&Decision, Option<&proto::EncodePlaced>),
    items: &EncodeItems<'_>,
    prefill: usize,
) -> Option<Encoders> {
    let mut placed = EncodePlaced::new();
    wire::placed(told, decision, items, &mut placed).ok()?;
    // The class the prefill names: no encoder hands to one of class 0.
    let class = lists.prefill_classes.get(prefill).copied();
    let class = class.filter(|&class| class != 0);
    let one = placed.one();
    let chunked = !one && placed.encoders().len() < items.keys.len();
    let takes = |place: usize| {
        lists.facts.get(place).is_some_and(|of| {
            let pushes = of.handoff == EncodeHandoff::Push;
            let prepared = of.handoff == EncodeHandoff::PreparedInput;
            let form = (!one || pushes) && (!chunked || prepared);
            class == Some(of.class) && (!items.references || of.references) && form
        })
    };
    let mut workers = Vec::with_capacity(placed.encoders().len());
    for encoder in placed.encoders() {
        let list = lists.encoders;
        let (object, place) = object_in(objects, list, encoder.id)?;
        let found = Found {
            objects,
            link,
            list: list.workers,
        };
        let open = taken(lists.encoders_places, place)
            && !among(lists.encoders_stalled, place)
            && takes(place)
            && stands_ready(found, encoder.id, object.as_ref())
            && on_held_runtime(request, Role::Encode, place);
        if !open {
            return None;
        }
        workers.push(object);
    }
    if workers.is_empty() {
        return Some(Encoders::default());
    }
    Some(Encoders::named(workers, one))
}
