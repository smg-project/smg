//! A breaker veto excludes the worker for this host until the window or session ends or the
//! follower lifts it, so the controller can keep shedding a request only that worker could serve
//! even if the breaker allows an earlier trial.

use std::{iter, ptr, sync::Arc, time::Duration};

use smg_worker::{
    identity::basic::{BasicWorker, Worker},
    registry::Generation,
    UNKNOWN_MODEL_ID,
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

type Taken = (usize, Arc<dyn Worker>, Option<Arc<dyn Worker>>);

pub(super) fn sends<G: Generation>(
    found: Found<'_, G>,
    request: &PlaceRequest<'_>,
    row: WorkerId,
    worker: &dyn Worker,
) -> bool {
    stands_ready(found, row, worker) && admitted(request, worker)
}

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

fn stands_ready<G: Generation>(found: Found<'_, G>, row: WorkerId, worker: &dyn Worker) -> bool {
    let state = worker.routing_state();
    let ready = ready_by(state);
    if !ready && state.healthy && found.link.says_breaker_vetoes() {
        says_refused(found, row, worker);
    }
    ready
}

/// Under the write lock, `Link::veto_window` rechecks the session; vetoing the last worker would
/// force a shed and preclude another target or local fallback.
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
    object.circuit_breaker.load().open_window_left()
}

/// The holder writes the new entry first, so the registry can still list the old row's object under
/// that id; skip this fallback while a row is leaving.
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

#[cold]
#[inline(never)]
fn half_snapshot<G: Generation>(
    objects: &Objects<G>,
    request: &PlaceRequest<'_>,
    list: LentList<'_>,
    missing: WorkerId,
) -> bool {
    let Some(entry) = objects.reconcile_entry(missing) else {
        return false;
    };
    let (own, replaced, in_flight) = (entry.worker, entry.replaced, entry.in_flight);
    if request.demands.realtime && !own.is_realtime_capable() {
        return false;
    }
    let same_pool = |other: &dyn Worker| {
        own.worker_type() == other.worker_type() && own.connection_mode() == other.connection_mode()
    };
    if in_flight {
        let pool_fits = list.workers.first().is_none_or(|w| same_pool(w.as_ref()));
        let model_fits = request.model == UNKNOWN_MODEL_ID || own.supports_model(request.model);
        return pool_fits && model_fits;
    }
    let old_in_list = replaced
        .and_then(|old| old.upgrade())
        .filter(|old| list.cell.place_of(list.workers, old).is_some());
    let stale_list = match old_in_list {
        Some(old) => same_pool(old.as_ref()),
        None => {
            objects.is_partial_list(list.workers)
                && list.workers.first().is_none_or(|w| same_pool(w.as_ref()))
        }
    };
    stale_list && objects.in_generation(request.model, &own)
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
    let mut first = true;
    for (index, target) in pick.targets.iter().enumerate() {
        if target.pair.is_some() {
            continue;
        }
        let is_first = std::mem::replace(&mut first, false);
        let Some((object, place)) = object_in(objects, list, target.id) else {
            if is_first && half_snapshot(objects, request, list, target.id) {
                return None;
            }
            continue;
        };
        let sent = sends(found, request, target.id, object.as_ref())
            && on_held_runtime(request, Role::Single, place);
        if sent {
            return Some((index, object, None));
        }
    }
    None
}

pub(super) fn on_held_runtime(request: &PlaceRequest<'_>, role: Role, place: usize) -> bool {
    request.demands.runtime == 0 || states_runtime(request, role, place)
}

/// A list without facts passes every worker; a list with facts but no match passes nobody, and a
/// missing role list fails.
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
    let mut first = true;
    for (index, target) in pick.targets.iter().enumerate() {
        let Some(pair) = target.pair else {
            continue;
        };
        let is_first = std::mem::replace(&mut first, false);
        let decode_row = pair.decode_id;
        let prefill = object_in(objects, lists.prefill, target.id);
        let decode = object_in(objects, lists.decode, decode_row);
        let (prefill, at, decode, decode_at) = match (prefill, decode) {
            (Some((p, a)), Some((d, da))) => (p, a, d, da),
            (p, d) => {
                if is_first
                    && ((p.is_none() && half_snapshot(objects, request, lists.prefill, target.id))
                        || (d.is_none()
                            && half_snapshot(objects, request, lists.decode, decode_row)))
                {
                    return None;
                }
                continue;
            }
        };
        let both = opens(lists, at, decode_at, false)
            && sends(prefills, request, target.id, prefill.as_ref())
            && sends(decodes, request, decode_row, decode.as_ref())
            && on_held_runtime(request, Role::Prefill, at)
            && on_held_runtime(request, Role::Decode, decode_at);
        if both {
            return Some(((index, prefill, Some(decode)), at));
        }
    }
    None
}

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

/// On a column mismatch the local engine declines by column name before any profile runs, so
/// discard the answer even for a shed or queue.
pub(super) fn columns_fit(lists: &EncodeLists<'_>, items: Option<&EncodeItems<'_>>) -> bool {
    items.is_none_or(|items| items.keys.is_empty())
        || (lists.facts.len() == lists.encoders.workers.len()
            && lists.prefill_classes.len() == lists.pair.prefill.workers.len())
}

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
