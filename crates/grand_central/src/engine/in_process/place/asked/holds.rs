//! Which target of a controller's answer holds for the host: one whose
//! worker the host has an object of that is ready, is admitted by the
//! route's own rule and is on the runtime the request is held to. A
//! pair's target holds with both its workers, and an encode request's
//! with each encoder the answer names.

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

/// A target taken: its place in the pick, the host's own object of its
/// worker, and of a pair's decode.
type Taken = (usize, Arc<dyn Worker>, Option<Arc<dyn Worker>>);

/// Whether `request` can be sent to `worker`, the host's own object of the
/// record `row` that an answer names: the worker is ready and the route's
/// own rule admits it, as [`sendable`] reads it, on one read of its state.
/// The rule is asked of a worker that is ready, and of no other. A worker
/// its own circuit breaker refuses can have the host's veto said of it
/// ([`stands_ready`]): `found` is where the answer's target was found.
///
/// [`sendable`]: crate::engine::in_process::place::sendable
pub(super) fn sends<G: Generation>(
    found: Found<'_, G>,
    request: &PlaceRequest<'_>,
    row: WorkerId,
    worker: &dyn Worker,
) -> bool {
    stands_ready(found, row, worker) && admitted(request, worker)
}

/// Where an answer's target was found: the holder of the host's worker
/// objects, the link the answer came over, and the list of the request
/// that the target's worker stands in. What the saying of the host's veto
/// reads ([`says_refused`]): three words that its caller holds already,
/// so a target that holds reads nothing for it.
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

/// Whether `worker` is ready, on one read of its state: the host's own
/// object of the record `row` that an answer names. A worker that is
/// ready by its status and refused by its own circuit breaker is what a
/// host alone knows of it at the instant of a send. Where the host turned
/// the saying on ([`Link::say_breaker_vetoes`]), its veto of that worker
/// is said over the link where another worker stands ([`says_refused`]).
/// The test stands in the arm that passes the target over: a target that
/// holds pays nothing for it. A worker refused for its status says
/// nothing.
fn stands_ready<G: Generation>(found: Found<'_, G>, row: WorkerId, worker: &dyn Worker) -> bool {
    let state = worker.routing_state();
    let ready = ready_by(state);
    if !ready && state.healthy && found.link.says_breaker_vetoes() {
        says_refused(found, row, worker);
    }
    ready
}

/// Says the host's veto of the breaker's kind on the record `row` over the
/// link, for what is left of the open window of `worker`'s breaker
/// ([`open_window_left`]). The controller then answers the host that
/// worker no more until the veto ends: by its length, with its session,
/// or sooner by the lift of the host's follower
/// ([`Link::say_breaker_vetoes`]). One frame says it a window in one
/// session ([`Link::veto_window`]). A worker that states no window says
/// nothing.
///
/// The veto is said only where another worker stands ([`stands_beside`]).
/// A controller sheds a request all of whose workers its host vetoed, and
/// the shed is the request's answer. So a worker the veto would leave
/// alone says nothing: the controller answers it on, each such target is
/// passed over, and the answer's next target or the host's engine takes
/// the request, as with no veto. The link is handed the workers found,
/// and tests them again under the lock that writes the veto
/// ([`Link::veto_window`]): two sayings at one instant cannot each lean
/// on the other's worker.
///
/// One session is read once ([`Link::standing_session`]). Its welcome
/// names the gateway the other workers are counted for, and the link says
/// the veto only while that session stands. So an answer placed while the
/// link is dialed again says nothing: not under the welcome of a session
/// that was let go, and not into the queue of one whose welcome has not
/// come. With no session standing nothing is counted.
///
/// Cold and out of line: only a target passed over comes here.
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

/// The workers the host's veto of `worker` would leave it, by their
/// records: one of every list the worker stands in. `None` where one of
/// those lists holds no other worker that stands. One list is the one
/// its target was found in: the request's own, for the worker's place. A
/// worker that names more than one model stands in more: each such
/// model's workers of its role, as the holder's registry lists them, are
/// read too. The models are the ones its object serves now and the ones
/// its registration listed.
///
/// Another worker stands where the controller can still answer it to this
/// host. That is the family of what makes a gateway's view of a list its
/// own: the worker's status is ready, the holder knows its row, this host
/// dials it, it states every wire `worker` states, and the link holds no
/// veto of any kind on its record ([`Link::vetoed`]). Who dials a worker
/// and the wires it states are read by the controller's own rule of a
/// gateway's view of a worker, asked of what the two rows state
/// ([`Reach::stands_in_for`](crate::worker_host::reach::Reach::stands_in_for)).
/// This host is `gateway`: the gateway that the welcome of the link's
/// standing session names, as the caller read it beside that session
/// ([`Link::standing_session`]). Where that welcome echoes no subject the
/// host is no gateway the rule can name: no row that names a gateway
/// stands, and a worker every gateway reaches still does.
/// Every list is read by this one test. Where the holder no longer knows
/// `row`, no worker stands. The lists are read as they stand at this
/// call, and no worker's breaker is moved by the read.
///
/// A request's own words are none of that family: a subset hint, the
/// labels of its binding, a demand. Each holds one request, and this
/// engine and the controller's read it of the request itself, over the
/// list left to it. So a request that no worker beside `worker` can take
/// is shed by either while the breaker refuses `worker`, veto or none.
/// The veto ends by its length, with its session, or by the lift of the
/// host's follower: where the breaker lets a trial through sooner, such
/// a request is shed until that end.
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
    // A link whose welcome echoes no subject names no gateway: `0` is no
    // gateway of a controller's, so no row that names one stands beside.
    let gateway = gateway.unwrap_or(GatewayId::LOCAL);
    let this = |held: &Arc<dyn Worker>| ptr::addr_eq(Arc::as_ptr(held), ptr::from_ref(worker));
    // The record of a worker that stands.
    let stands = |other: &Arc<dyn Worker>| {
        let ready = !this(other) && other.is_healthy();
        let (record, reach) = ready.then(|| objects.reach_standing(other)).flatten()?;
        let stands = reach.stands_in_for(refused, gateway) && !link.vetoed(record);
        stands.then_some(record)
    };
    let mut beside = vec![list.iter().find_map(stands)?];
    // A worker of one model stands in its request's list alone.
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

/// What is left of the open window of `worker`'s circuit breaker: the time
/// until that breaker lets a request through again. `None` for a breaker
/// that is not open, for one whose window has passed, and for a worker
/// whose object is not the worker crate's own ([`BasicWorker`]): another
/// kind of object states no window. The read moves nothing: a breaker past
/// its window reads open here with nothing left, and the next routing read
/// moves it.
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

/// The host's own object of the record `row` that an answer names, and
/// its place in `list`. `None` for a record the holder was not told, and
/// for one whose object `list` does not hold.
///
/// The object is read off the holder's own entry, by one lookup of the
/// record's id ([`Objects::object_of`]): the holder writes its registry,
/// so the object its entry holds is the one the registry lists. The
/// registry is asked only where `list` does not hold that object, by the
/// id the entry names: a list lent in the instant of a lay still holds the
/// object the lay replaces, and the registry names that one until the
/// lay's write of it.
///
/// The registry is asked nothing while a write of the holder takes a row
/// out ([`Objects::leaving`]). A key's next life is such a write: its lay
/// writes the next life's entry ahead of the registry's write, and between
/// the two the registry lists the old life's object under that entry's
/// id. That object is another record's, so a target of the next life is
/// passed over there.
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

/// The first target of `pick` that `request` can be sent to, best first,
/// with the host's own object of its worker: the object `objects` holds
/// for the target's record ([`object_in`]), where it stands in `list`, is
/// ready, is admitted by the route's own rule ([`sends`]), and is on the
/// runtime the request is held to ([`on_held_runtime`]). The rule is asked
/// of a worker of the list that is ready, and of no other. A target whose
/// record the holder was not told, or whose object the list does not hold,
/// is passed over, and so is one that names a pair: the request is single.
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

/// Whether the worker at `place` of the list `request` states for `role`
/// is one the request is held to: every worker, for a request held to no
/// runtime. A request held to one is held by what its host states of its
/// workers ([`states_runtime`]). A request held to no runtime pays this
/// one test for the hold, on every side.
pub(super) fn on_held_runtime(request: &PlaceRequest<'_>, role: Role, place: usize) -> bool {
    request.demands.runtime == 0 || states_runtime(request, role, place)
}

/// Whether the host states the runtime `request` is held to of the worker
/// at `place` of the list the request states for `role`
/// ([`LentList::facts`]): the worker states the request's own number.
/// Where the list carries no facts the host states nothing of its
/// workers: its ask went out as stated ([`Objects::read_by`]), and every
/// worker passes. A list whose facts name nobody the request is held to
/// passes no worker: a request over one is asked of nobody, and an answer
/// placed over another list than it was asked over is held to that list's
/// facts. A request that states no list for the role holds nobody.
///
/// The function stands out of line and reads the list off the request: a
/// call that handed it a list's fields would read them for every request,
/// held or not.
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

/// [`holds`] for a pair over `lists`: the first target of `pick` both of
/// whose workers `request` can be sent to, best first. The host's own
/// object of the target's prefill stands in the prefill list and that of
/// its decode in the decode list, the host's own word lets the pair
/// through at those two places ([`opens`]), and each worker is ready and
/// admitted by the route's own rule, which is asked of both workers of
/// such a target and of no other. A target that names no decode is passed
/// over: the request is a pair's. The target is answered with its
/// prefill's place in the prefill list. Each side is read as a single
/// request's worker is ([`sends`]), and is on the runtime the request is
/// held to, each in its own list ([`on_held_runtime`]).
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

/// [`pair_holds`] for an encode request over its three `lists`: the first
/// target of its pair that holds, and each item's encoder beside it
/// ([`encoders_hold`]), which hands to that target's prefill. Three lists
/// with no item stated are their pair, and name no encoder. `told` is the
/// answer's decision and where it puts the items.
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

/// Whether `place` of a host's list is among `stated`, places of that
/// list in ascending order.
pub(super) fn among(stated: &[u32], place: usize) -> bool {
    u32::try_from(place).is_ok_and(|place| stated.binary_search(&place).is_ok())
}

/// Whether a side may take `place` of its list: one of `places`, or any
/// place where the host holds the side to no part of its list.
pub(super) fn taken(places: Option<&[u32]>, place: usize) -> bool {
    places.is_none_or(|places| among(places, place))
}

/// Whether the two tables a host states beside an encode request's lists
/// are one entry a row ([`EncodeLists::of`]): its facts one an encoder,
/// its classes one a prefill. They are read for `items` that state a key:
/// a request with none fits, whatever its host hands in them. The host's
/// own engine declines a request with items beside a table of another
/// length, under the column's name and ahead of every profile. So no
/// controller is asked of such a request, and the answer to one whose
/// tables turned so across the wait is given up, whatever it says: the
/// engine's decline is the request's answer, as with no controller. No
/// other column of the engine's test is a host's.
pub(super) fn columns_fit(lists: &EncodeLists<'_>, items: Option<&EncodeItems<'_>>) -> bool {
    items.is_none_or(|items| items.keys.is_empty())
        || (lists.facts.len() == lists.encoders.workers.len()
            && lists.prefill_classes.len() == lists.pair.prefill.workers.len())
}

/// The encoders the answer names beside its pick, in the keys' order,
/// where every one of them can be sent to: `None` otherwise,
/// and no target of such an answer is taken, as none is behind an encoder
/// the host's own engine cannot send to. `told` is read against `items`,
/// the items of the request stated again ([`wire::placed`]): an answer
/// whose encoders are not one where it says so, else one a key or one a
/// chunk of keys, places nothing.
/// Nor does one by chunks whose encoder hands no prepared input on.
///
/// An encoder holds where the host's own object of its record stands in
/// the encoder list of `lists` and is ready, at a place the request may
/// take and no standing veto of the host masks, and where the host's own
/// word of it takes the items ([`EncodeLists::facts`]): it hands to the
/// prefill at place `prefill`, processes the items' references itself
/// where they are references, pushes where the answer puts the items as
/// one, and hands a prepared input on where the answer names fewer
/// encoders than keys. What the host states beside its encoders crosses
/// in no frame.
/// The route's own rule is asked of no encoder. The host's tables are one
/// entry a row here, for items that state a key ([`columns_fit`]). An
/// encoder its own circuit breaker refuses has the host's veto said of it,
/// as a target's worker has ([`stands_ready`]). Each encoder is on the
/// runtime `request` is held to, as the encoder list states it
/// ([`on_held_runtime`]).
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
    // An answer by chunks names fewer encoders than keys.
    let chunked = !one && placed.encoders().len() < items.keys.len();
    // What the host's encode side reads of the encoder at a place: it hands
    // to the prefill's class, processes the items' references itself where
    // they are references, pushes where the items go as one, and hands a
    // prepared input on where it takes a chunk of them.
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
    // An answer that placed no item names no encoder.
    if workers.is_empty() {
        return Some(Encoders::default());
    }
    Some(Encoders::named(workers, one))
}
