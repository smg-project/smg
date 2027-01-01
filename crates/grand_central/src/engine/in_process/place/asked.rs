//! Controller placement splits at the wait because `PlaceRequest` is not `Send`;
//! [`InProcess::place_asked`] prepares any frame before returning a `Send` future.

use std::{
    cell::Cell,
    fmt,
    future::Future,
    num::NonZeroU16,
    pin::Pin,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use rustc_hash::FxHashSet;
use smg_worker::{identity::basic::Worker, registry::Generation};

use self::{
    holds::{
        among, columns_fit, current_object_in, encode_holds, holds, on_held_runtime, pair_holds,
        sends, taken, Found,
    },
    round_trip::{answer, remember, Frame, Wait},
};
use super::{picked, sendable, target, GivenUp, Made, PlaceRequest, Ticket, Unplaced};
use crate::{
    engine::{
        decision::{Decision, ShedReason, Target, ADMISSION, ADMISSION_LIMIT},
        decision_engine::{DecisionRefused, DecodeRefused, RequestMaker},
        in_process::{
            document::InForce,
            encode::EncodeLists,
            lists::LentList,
            pair::PairLists,
            series::ByHost,
            tickets::{self, Again},
            InProcess, WorkerLists,
        },
        view::{fingerprint, RequestFacts, WireModes, WorkerId},
        Role,
    },
    service::{
        client::{self, reads_demands, reads_mirror, reads_names, wire, DecisionUnavailable, Link},
        protocol::{
            frame_ranges::{MAX_NAMED_PROFILE, MAX_REQUEST_ID, MAX_RING_POSITIONS},
            TAKES_TICKETS,
        },
    },
    tracking::{
        decision_guard::{DecodeAnswer, KeptAsk},
        lease::{LeaseId, ReleaseReason, Said, Side},
        DecisionGuard, Encoders, Placement,
    },
    worker_host::{HeldRows, Objects},
};

mod holds;
mod round_trip;

static MINTED: AtomicU64 = AtomicU64::new(0);

fn next_mirror_id() -> [u8; 17] {
    static THREAD: AtomicU64 = AtomicU64::new(1);
    thread_local! {
        static SEQ: Cell<(u64, u64)> = Cell::new((THREAD.fetch_add(1, Ordering::Relaxed), 0));
    }
    let (t, s) = SEQ.with(|c| {
        let (t, s) = c.get();
        c.set((t, s.wrapping_add(1)));
        (t, s.wrapping_add(1))
    });
    let mut id = [0u8; 17];
    id[1..9].copy_from_slice(&t.to_be_bytes());
    id[9..17].copy_from_slice(&s.to_be_bytes());
    id
}

/// Consume it once with [`Self::place`]; dropping it unplaced releases a pick's lease and lets go
/// of a pending first ask.
#[must_use = "an answer is placed by `Asked::place`: one dropped gives its lease up"]
pub struct Asked<'k, G> {
    engine: &'static InProcess,
    objects: &'k Objects<G>,
    link: &'k Link,
    answer: Answered,
    named: Box<[u8]>,
    asks: bool,
    heard: Option<bool>,
    unfiled: Option<Unfiled>,
    mirror: bool,
}

#[expect(
    clippy::large_enum_variant,
    reason = "held by its call's future alone; a boxed frame would allocate at each ask"
)]
enum Ask<'k> {
    Frame(Frame),
    Apart(Apart<'k>),
}

type Apart<'k> = Pin<Box<dyn Future<Output = (Answered, Option<bool>)> + Send + 'k>>;

struct Unfiled {
    link: Link,
    ticket: u64,
}

impl Unfiled {
    /// Controller tickets exclude zero and the host's `LeaseId::OWN` range.
    fn of(link: &Link, decision: &Decision) -> Option<Self> {
        match decision {
            Decision::Queue(queue) if queue.ticket != 0 && queue.ticket & LeaseId::OWN == 0 => {
                Some(Self {
                    link: link.clone(),
                    ticket: queue.ticket,
                })
            }
            _ => None,
        }
    }

    fn taken(&mut self) {
        self.ticket = 0;
    }
}

impl Drop for Unfiled {
    fn drop(&mut self) {
        if self.ticket != 0 && !self.link.waited_on(self.ticket) {
            self.link.lets_go(self.ticket);
            let gone = wire::ticket_released(self.ticket, ReleaseReason::Abandoned);
            self.link.queue_frame(gone);
        }
    }
}

type Held = DecisionGuard<&'static InProcess>;
type Answered = round_trip::Answer<Held>;

impl<G> fmt::Debug for Asked<'_, G> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Asked")
            .field("answer", &self.answer)
            .finish_non_exhaustive()
    }
}

impl InProcess {
    /// `wait` sets the timeout and the controller budget in microseconds (capped at `u32::MAX` on
    /// the wire), which a filed ticket's remaining time can extend; zero `wait` disables asking.
    pub fn place_asked<'k, G: Generation>(
        &'static self,
        link: &'k Link,
        objects: &'k Objects<G>,
        request: &PlaceRequest<'_>,
        wait: Duration,
    ) -> impl Future<Output = Asked<'k, G>> + Send + use<'k, G> {
        self.place_asked_overriding(link, objects, request, &[], wait)
    }

    /// Empty means no name; names over 256 bytes skip the ask. Protocol 3 or later can carry the
    /// name.
    pub fn place_asked_overriding<'k, G: Generation>(
        &'static self,
        link: &'k Link,
        objects: &'k Objects<G>,
        request: &PlaceRequest<'_>,
        profile: &[u8],
        wait: Duration,
    ) -> impl Future<Output = Asked<'k, G>> + Send + use<'k, G> {
        self.place_asked_with_cancel(link, objects, request, profile, wait, None)
    }

    /// If this wait is dropped after queuing a new frame, the callback receives the supplied start
    /// time.
    pub fn place_asked_with_cancel<'k, G: Generation>(
        &'static self,
        link: &'k Link,
        objects: &'k Objects<G>,
        request: &PlaceRequest<'_>,
        profile: &[u8],
        wait: Duration,
        cancelled: Option<(Instant, fn(Instant))>,
    ) -> impl Future<Output = Asked<'k, G>> + Send + use<'k, G> {
        let names = Names::Stated(profile);
        self.ask_controller(link, objects, request, names, wait, cancelled)
    }

    /// Asks the controller for a worker of the request's `shadow` (`DecideRequest.mirror`), with no
    /// ticket or local fallback; `wire_modes` constrains the candidate transport (use
    /// [`WireModes::NONE`] to leave unrestricted), and controllers below protocol 4 are refused
    /// unsent.
    pub fn place_mirror_asked<'k, G: Generation>(
        &'static self,
        link: &'k Link,
        objects: &'k Objects<G>,
        request: &PlaceRequest<'_>,
        wire_modes: WireModes,
        wait: Duration,
    ) -> impl Future<Output = Asked<'k, G>> + Send + use<'k, G> {
        self.ask_controller(
            link,
            objects,
            request,
            Names::Mirror(wire_modes),
            wait,
            None,
        )
    }

    fn ask_controller<'k, G: Generation>(
        &'static self,
        link: &'k Link,
        objects: &'k Objects<G>,
        request: &PlaceRequest<'_>,
        names: Names<'_>,
        wait: Duration,
        cancelled: Option<(Instant, fn(Instant))>,
    ) -> impl Future<Output = Asked<'k, G>> + Send + use<'k, G> {
        let mirror = matches!(names, Names::Mirror(_));
        let mut apart = None;
        let waits = match request.ticket {
            Some(ticket) if !mirror && !wait.is_zero() => {
                let left = self.asked_left(ticket.id);
                let kept = self.asked_first(ticket.id);
                apart = kept.map(|kept| Ok(waiting(link, kept)));
                left.map_or(wait, |left| left.max(wait))
            }
            None if !mirror && !wait.is_zero() && self.holds_own() => {
                apart = keeping(self, link, objects, request, wait, names, cancelled);
                wait
            }
            _ => wait,
        };
        let ask = match apart {
            Some(apart) => apart.map(Ask::Apart),
            None => frame(self, link, objects, request, waits, None, names).map(Ask::Frame),
        };
        let named = Box::<[u8]>::from(if let Names::Stated(p) = names { p } else { &[] });
        let asks = !wait.is_zero();
        async move {
            let (answer, heard) = match ask {
                Ok(Ask::Frame(frame)) => Wait::new(cancelled).answered(link, frame, waits).await,
                Ok(Ask::Apart(apart)) => apart.await,
                Err(unasked) => (Err((unasked, None)), None),
            };
            let unfiled = match &answer {
                Ok((held, _)) => Unfiled::of(link, held.decision()),
                Err(_) => None,
            };
            Asked {
                engine: self,
                objects,
                link,
                answer,
                named,
                asks,
                heard,
                unfiled,
                mirror,
            }
        }
    }

    /// The host's sequence sets `LeaseId::OWN`, excludes zero and cannot name a controller lease.
    pub(crate) fn own_id(&self) -> LeaseId {
        LeaseId(self.leases.0.fetch_add(1, Ordering::Relaxed) + 1)
    }
}

/// Only a band that holds longer than `wait` needs a separate future.
/// The frame states the band's longest wait so its ticket can take a later answer.
#[cold]
#[inline(never)]
fn keeping<'k, G: Generation>(
    engine: &'static InProcess,
    link: &'k Link,
    objects: &Objects<G>,
    request: &PlaceRequest<'_>,
    wait: Duration,
    names: Names<'_>,
    cancelled: Option<(Instant, fn(Instant))>,
) -> Option<Result<Apart<'k>, Option<DecisionUnavailable>>> {
    let keep = engine.asked_first_wait(request);
    let keep = keep.filter(|keep| *keep > wait)?;
    let asked = frame(engine, link, objects, request, keep, None, names);
    Some(asked.map(|frame| -> Apart<'k> {
        Box::pin(Wait::new(cancelled).keeping(link, frame, (wait, keep)))
    }))
}

#[cold]
#[inline(never)]
fn waiting(link: &Link, kept: Box<KeptAsk>) -> Apart<'_> {
    Box::pin(async move {
        let mut beside = None;
        let held = Held::answered_kept(link, *kept, remember(&mut beside)).await;
        (answer(held, beside, None), None)
    })
}

#[inline(always)]
fn own<'a>(
    engine: &'static InProcess,
    request: &PlaceRequest<'a>,
    named: &[u8],
) -> Result<Placement<'a>, Unplaced> {
    if named.is_empty() {
        engine.place(request)
    } else {
        engine.place_overriding(request, named)
    }
}

const ASK_PAUSE: Duration = Duration::from_secs(1);

/// Use a positive `Busy` delay in microseconds in preference to the default; the ticket's deadline
/// still wins.
fn asks_again(cause: Option<&DecisionUnavailable>, asks: bool) -> Option<Again> {
    match cause? {
        // The session check precedes the budget check. Zero wait cannot retry on reconnect.
        DecisionUnavailable::Ended => asks.then_some(Again::Session),
        DecisionUnavailable::Busy(busy) if busy.retry_after_micros > 0 => {
            let named = Duration::from_micros(busy.retry_after_micros.into());
            Some(Again::Pause(named))
        }
        DecisionUnavailable::NoCredit => asks.then_some(Again::Room(ASK_PAUSE)),
        DecisionUnavailable::Busy(_)
        | DecisionUnavailable::Late
        | DecisionUnavailable::InFlight => asks.then_some(Again::Pause(ASK_PAUSE)),
        DecisionUnavailable::Unsent(_) => None,
    }
}

#[derive(Clone, Copy)]
enum Names<'n> {
    Stated(&'n [u8]),
    Kept(Option<NonZeroU16>),
    Mirror(WireModes),
}

#[inline(never)]
fn decided_itself<'a, G: Generation>(
    engine: &'static InProcess,
    link: &Link,
    objects: &Objects<G>,
    request: &PlaceRequest<'a>,
    named: &[u8],
) -> Result<Placement<'a>, Unplaced> {
    let mut answer = own(engine, request, named);
    let Ok(placement) = &mut answer else {
        return answer;
    };
    if link.stands() {
        // Use the object that served. A list may still hold a previous registration at
        // the same address. Missing or replaced objects have no row to report.
        let row = |worker: &Arc<dyn Worker>| objects.row_standing(worker);
        let rows = [
            row(&placement.worker),
            placement.decode.as_ref().and_then(row),
        ];
        if rows != [None, None] {
            placement.tells(link, engine, rows);
        }
    }
    answer
}

#[cold]
#[inline(never)]
fn decided_counted<'a, G: Generation>(
    engine: &'static InProcess,
    link: &Link,
    objects: &Objects<G>,
    request: &PlaceRequest<'a>,
    named: &[u8],
    minted: Ticket,
    tells: bool,
) -> Result<Placement<'a>, Unplaced> {
    let request = PlaceRequest {
        ticket: Some(minted),
        made: request.made.clone(),
        ..*request
    };
    if tells {
        decided_itself(engine, link, objects, &request, named)
    } else {
        own(engine, &request, named)
    }
}

#[cold]
const fn unplaced_given_up() -> Unplaced {
    Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "",
        retry_after_secs: 0,
        side: None,
    }
}

#[inline(always)]
fn decided_behind<'a, G: Generation>(
    engine: &'static InProcess,
    link: &Link,
    objects: &Objects<G>,
    request: &PlaceRequest<'a>,
    named: &[u8],
    counted: Option<Ticket>,
    (picks, why): (bool, ByHost),
) -> Result<Placement<'a>, Unplaced> {
    let engines = |stated: Ticket| tickets::engines(stated.id);
    let answer = if picks && !request.ticket.is_some_and(engines) {
        let judged = PlaceRequest {
            ticket: None,
            asked_again: true,
            passed: true,
            made: request.made.clone(),
            ..*request
        };
        decided_itself(engine, link, objects, &judged, named)
    } else if let Some(minted) = counted {
        decided_counted(engine, link, objects, request, named, minted, true)
    } else {
        decided_itself(engine, link, objects, request, named)
    };
    engine.marked(Some(why), answer)
}

/// `Err(None)` means the host skipped the ask by rule, even if the link was unavailable.
#[inline(always)]
fn frame<G: Generation>(
    engine: &'static InProcess,
    link: &Link,
    objects: &Objects<G>,
    request: &PlaceRequest<'_>,
    wait: Duration,
    decode_of: Option<LeaseId>,
    profile: Names<'_>,
) -> Result<Frame, Option<DecisionUnavailable>> {
    let mirror_wires = match profile {
        Names::Mirror(wires) => Some(wires),
        _ => None,
    };
    let mirror = mirror_wires.is_some();
    let lists = match &request.lists {
        WorkerLists::Single(list) => [Some(*list), None, None],
        WorkerLists::Pair(pair) if !mirror => [Some(pair.prefill), Some(pair.decode), None],
        WorkerLists::Encode(three) if !mirror => {
            let pair = three.pair;
            [Some(pair.prefill), Some(pair.decode), Some(three.encoders)]
        }
        WorkerLists::Pair(_) | WorkerLists::Encode(_) | WorkerLists::None => return Err(None),
    };
    // A decode call needs a pair and protocol 2 or later; the link rechecks under the send lock.
    let declined = match (decode_of, &request.lists) {
        (Some(_), _) => lists[1].is_none() || !reads_demands(link.welcome().protocol),
        (None, WorkerLists::Encode(three)) => !columns_fit(three, request.encode.as_ref()),
        (None, _) => request.encode.is_some(),
    };
    let long = matches!(profile, Names::Stated(name) if name.len() > MAX_NAMED_PROFILE);
    if declined || long {
        return Err(None);
    }
    let budget_micros = u32::try_from(wait.as_micros()).unwrap_or(u32::MAX);
    if mirror && link.stands() && budget_micros != 0 && !reads_mirror(link.welcome().protocol) {
        let err = client::Error::OutOfRange("mirror");
        return Err(Some(DecisionUnavailable::Unsent(err)));
    }
    let refused = if link.stands() {
        let demands = request.demands;
        Held::sendable_stating(link, budget_micros, demands).err()
    } else {
        Some(DecisionUnavailable::Ended)
    };
    if let Some(cause) = refused {
        return Err(Some(cause));
    }
    let items = request.encode.filter(|_| decode_of.is_none());
    let read_by = match request.demands.runtime {
        0 => HeldRows::AsStated,
        held => {
            let keyed = items.is_some_and(|items| !items.keys.is_empty());
            let read = match (decode_of, keyed) {
                (Some(_), _) => [None, lists[1], None],
                (None, true) => lists,
                (None, false) => [lists[0], lists[1], None],
            };
            read_by_all(objects, read.into_iter().flatten(), held)
        }
    };
    if read_by == HeldRows::NoNumber {
        return Err(None);
    }
    let digest: [u8; 8];
    let mirror_id: [u8; 17];
    let document = engine.in_force();
    let own = engine.under(&document);
    let spec = &own.document.spec;
    let name = match profile {
        Names::Stated(name) => name,
        Names::Kept(number) => {
            let kept = number.and_then(|number| document.name_of(number));
            kept.map_or(&[][..], str::as_bytes)
        }
        Names::Mirror(_) => &[],
    };
    // The link rechecks the name under its send lock; a downgrade below protocol 3 strips the name
    // but leaves the computed positions.
    let names_profile = crosses(link, name);
    let named = if spec.names_target() {
        target::stated(own, request).map_err(|_| None::<DecisionUnavailable>)?
    } else {
        None
    };
    let rows = tried_rows(objects, lists.into_iter().flatten(), request.tried);
    let made = Made {
        budget_micros,
        asking: Some(link),
        ..Made::new(engine, request, &[])
    };
    let again;
    let mut stated = made.make(spec);
    stated.facts.tried = &rows;
    let places = &mut stated.facts.ring_positions;
    if names_profile {
        again = Made {
            asking: Some(link),
            ..Made::new(engine, request, &[])
        };
        *places = named_places(engine, &document, request, name, &again, places);
    } else if !places.is_empty() {
        let engine = spec.engine();
        let (model, phase) = (request.model, request.phase());
        let profiles = engine.ring_profiles_of(model, phase, || made.matched(spec));
        if !engine.key_place_of(profiles) && engine.head_rule_of(profiles).is_none() {
            *places = &[];
        }
    }
    let id = if mirror {
        mirror_id = next_mirror_id();
        &mirror_id[..]
    } else if stated.id.is_empty() {
        made.explain_id()
    } else {
        stated.id
    };
    stated.id = match id.len() {
        0 => {
            digest = MINTED.fetch_add(1, Ordering::Relaxed).to_be_bytes();
            &digest
        }
        1..=MAX_REQUEST_ID => id,
        _ => {
            digest = fingerprint(id).to_be_bytes();
            &digest
        }
    };
    if let Some(wires) = mirror_wires {
        stated.constraints.wire_modes = wires;
    }
    let number = named.map(|(number, _)| number);
    let (mut asked, left_out) = match items {
        Some(items) => wire::encode_request(&stated, items, number),
        None => wire::request(&stated, number),
    };
    if !mirror
        && decode_of.is_none()
        && items.is_none()
        && request.ring.is_some()
        && spec.engine().canary_places_apart()
    {
        let named = names_profile.then_some(name);
        asked.canary_ring_positions =
            canary_places(engine, &document, request, &made, &stated.facts, named);
    }
    if let (HeldRows::Number(number), Some(demands)) = (read_by, asked.demands.as_mut()) {
        demands.runtime = number;
    }
    if mirror {
        asked.mirror = true;
        asked.body_tokens = request.body_tokens;
        return Ok(((asked, left_out), Instant::now()));
    }
    match decode_of {
        Some(lease) => asked.decode_of = Some(lease.0),
        None => {
            let found = named.and_then(|(_, found)| found);
            let crossing = names_profile.then_some(name);
            let whole = found.is_some_and(|at| decode_named(&document, at, crossing));
            let later = !whole && stated.constraints.decode_later;
            asked.decode_later = link.states_later(later);
            asked.ticket = request
                .ticket
                .and_then(|ticket| stated_ticket(link, ticket));
            // The controller issues tickets only to asks that advertise support.
            asked.holds_requests = spec.engine().host_holds();
        }
    }
    if names_profile {
        asked.named_profile = name.to_vec();
    }
    // Zero omits the field. Token limits can charge the stated size on any protocol.
    asked.body_tokens = request.body_tokens;
    // The host measures the lease's dispatch deadline from frame creation.
    Ok(((asked, left_out), Instant::now()))
}

fn crosses(link: &Link, name: &[u8]) -> bool {
    !name.is_empty() && reads_names(link.welcome().protocol)
}

#[cold]
#[inline(never)]
fn decode_named(document: &InForce, at: u32, name: Option<&[u8]>) -> bool {
    let deciding = match name.map(|name| document.named(at, name)) {
        None | Some(Ok(None | Some((None, _)))) => document,
        Some(Ok(Some((Some(held), _)))) => held,
        Some(Err(_)) => return false,
    };
    deciding.spec.engine().names_worker_at(at)[1]
}

#[cold]
#[inline(never)]
fn named_places<'m>(
    engine: &'static InProcess,
    document: &'m InForce,
    request: &PlaceRequest<'_>,
    name: &[u8],
    again: &'m Made<'_, '_>,
    made: &'m [u64],
) -> &'m [u64] {
    let Some(ring) = again.request.ring else {
        return &[];
    };
    let base = document.spec.engine();
    let (model, phase) = (request.model, request.phase());
    let profiles = base.ring_profiles_of(model, phase, || again.matched(&document.spec));
    if base.key_place_of(profiles) {
        return made;
    }
    if base.matches_by_estimate()
        && base.estimates_binding(&again.matched_whole(&document.spec), phase)
        && base.head_rule_of(profiles).is_some()
    {
        return made;
    }
    match engine
        .named_under(document, request, name)
        .map(|(named, _)| named)
    {
        Ok(None | Some((None, _))) if base.head_rule_of(profiles).is_some() => made,
        Ok(Some((Some(deciding), _))) => {
            let (_, _, places, apart) = again.stated(&deciding.spec, ring);
            if apart.is_some() {
                &[]
            } else {
                places
            }
        }
        _ => &[],
    }
}

#[cold]
#[inline(never)]
fn canary_places(
    engine: &'static InProcess,
    document: &InForce,
    request: &PlaceRequest<'_>,
    made: &Made<'_, '_>,
    facts: &RequestFacts<'_>,
    named: Option<&[u8]>,
) -> Vec<u64> {
    let spec = &document.spec;
    let bindings = spec.engine();
    let phase = facts.phase;
    let estimates = bindings.matches_by_estimate() && bindings.estimates_binding(facts, phase);
    if !estimates
        && named.is_some_and(|name| {
            !matches!(
                engine.named_under(document, request, name),
                Ok((None | Some((None, _)), _))
            )
        })
    {
        return Vec::new();
    }
    let taken = |at: u32| -> Option<u16> {
        let canary = bindings.canary_at(at)?;
        let profile = canary.ring_of_its_own()?;
        canary.takes(facts).then_some(profile)
    };
    let profile = if let Some(at) = bindings.binding_position(facts.model, phase) {
        taken(at)
    } else if estimates {
        bindings
            .estimate_takers(facts, phase)
            .find_map(|at| u32::try_from(at).ok().and_then(taken))
    } else {
        bindings.binding_position_of(facts, phase).and_then(taken)
    };
    let Some((_, places)) = profile.and_then(|profile| made.canary_ring(spec, profile)) else {
        return Vec::new();
    };
    places[..places.len().min(MAX_RING_POSITIONS)].to_vec()
}

/// Every list must lack facts (the stated demand is used) or every list supply the same usable
/// runtime number, else the ask could constrain the wrong set of workers.
fn read_by_all<'l, G: Generation>(
    objects: &Objects<G>,
    lists: impl Iterator<Item = LentList<'l>>,
    held: u32,
) -> HeldRows {
    let mut all = None;
    for list in lists {
        let read = objects.read_by(list, held);
        if read == HeldRows::NoNumber || all.is_some_and(|all| all != read) {
            return HeldRows::NoNumber;
        }
        all = Some(read);
    }
    all.unwrap_or(HeldRows::AsStated)
}

/// Host tickets never cross the wire. Older protocols neither issue nor read tickets.
fn stated_ticket(link: &Link, ticket: Ticket) -> Option<u64> {
    let asked = ticket.id != 0 && ticket.id & LeaseId::OWN == 0;
    (asked && link.welcome().protocol >= TAKES_TICKETS).then_some(ticket.id)
}

#[inline(always)]
fn tried_rows<'l, G: Generation>(
    objects: &Objects<G>,
    lists: impl Iterator<Item = LentList<'l>>,
    tried: &[WorkerId],
) -> Vec<WorkerId> {
    let mut rows = Vec::new();
    if tried.is_empty() {
        return rows;
    }
    let registry = objects.registry();
    let row_of = |worker: &Arc<dyn Worker>| {
        objects.row_standing(worker).or_else(|| {
            let object = registry.get_id_by_url(worker.url())?;
            Some(objects.standing(&object)?.row)
        })
    };
    let mut seen: Option<FxHashSet<WorkerId>> = (tried.len() > 8)
        .then(|| FxHashSet::with_capacity_and_hasher(tried.len(), Default::default()));
    for list in lists {
        for &id in tried {
            let Some(worker) = list.cell.worker_by_id(list.workers, id) else {
                continue;
            };
            if let Some(row) = row_of(worker) {
                let fresh = match seen.as_mut() {
                    Some(seen) => seen.insert(row),
                    None => !rows.contains(&row),
                };
                if fresh {
                    rows.push(row);
                }
            }
        }
    }
    rows
}

fn opens_without_room(lists: &PairLists<'_>, prefill: usize, decode: usize, behind: bool) -> bool {
    let prefill_open =
        || taken(lists.prefill_places, prefill) && !among(lists.prefill_stalled, prefill);
    (behind || prefill_open())
        && taken(lists.decode_places, decode)
        && !among(lists.decode_stalled, decode)
        && lists.classes.pairs(prefill, decode)
        && (behind || lists.admission.has_capacity(prefill))
}

fn opens(lists: &PairLists<'_>, prefill: usize, decode: usize, behind: bool) -> bool {
    opens_without_room(lists, prefill, decode, behind) && lists.admission.has_room(decode)
}

impl<G: Generation> Asked<'_, G> {
    /// `None` covers asks skipped by placement rules and all decisions, including picks later given
    /// up.
    #[must_use]
    pub fn unavailable(&self) -> Option<&DecisionUnavailable> {
        let (cause, _) = self.answer.as_ref().err()?;
        cause.as_ref()
    }

    /// Whether a new frame received a readable decision or [`DecisionUnavailable::Busy`] within the
    /// wait; `None` for an unsent frame or a resumed wait.
    #[must_use]
    pub fn heard(&self) -> Option<bool> {
        self.heard
    }

    /// Why the host may place the request, including a skipped ask; `None` when the controller
    /// answered.
    #[must_use]
    pub fn by_host(&self) -> Option<ByHost> {
        let (cause, _) = self.answer.as_ref().err()?;
        Some(ByHost::of(cause.as_ref()))
    }

    /// Only a controller shed or queue is a refusal; check before waiting locally and place
    /// refusals immediately.
    #[must_use]
    pub fn refused(&self) -> bool {
        matches!(&self.answer, Ok((held, _)) if picked(held.decision()).is_err())
    }

    /// The non-zero controller session that answered this ask, or `None` when no controller answered.
    #[must_use]
    pub fn session(&self) -> Option<u64> {
        self.answer
            .as_ref()
            .ok()
            .and_then(|(held, _)| held.session())
    }

    /// Whether the controller shed the request for having no endpoints.
    #[must_use]
    pub fn shed_no_endpoints(&self) -> bool {
        matches!(
            &self.answer,
            Ok((held, _))
                if matches!(held.decision(), Decision::Shed(s) if s.reason == ShedReason::NoEndpoints)
        )
    }

    /// Whether this unanswered ask holds a retained in-flight controller request.
    #[must_use]
    pub fn has_kept(&self) -> bool {
        matches!(&self.answer, Err((_, Some(_))))
    }

    /// File an unanswered ask into a hold ticket without executing any local fallback decision.
    /// When the ask cannot be held, any stated ticket is released before returning `None`.
    pub fn hold_without_fallback(self, request: &PlaceRequest<'_>) -> Option<Unplaced> {
        if self.mirror {
            return None;
        }
        let Self {
            engine,
            link,
            answer,
            asks,
            ..
        } = self;
        let Err((cause, first)) = answer else {
            return None;
        };
        let held = asks_again(cause.as_ref(), asks).and_then(|again| {
            if let Some(stated) = request.ticket {
                engine.asked_kept(stated.id, again).map(Unplaced::Held)
            } else if engine.holds_own() {
                engine.asked_own(link, request, again, first)
            } else {
                None
            }
        });
        if held.is_none() {
            if let Some(stated) = request.ticket {
                engine.given_up(stated.id);
            }
        }
        held
    }

    /// Places `request` by the controller's answer, restated against the current lists.
    pub fn place<'a>(self, request: &PlaceRequest<'a>) -> Result<Placement<'a>, Unplaced> {
        self.place_saying(request).0
    }

    /// [`Self::place`], also saying why the controller's pick was given up when it was.
    pub fn place_saying<'a>(
        self,
        request: &PlaceRequest<'a>,
    ) -> (Result<Placement<'a>, Unplaced>, Option<GivenUp>) {
        let mut gave_up = None;
        let placed = if self.mirror {
            self.placed::<false>(request, &mut gave_up)
        } else {
            self.placed::<true>(request, &mut gave_up)
        };
        (placed, gave_up)
    }

    /// Like [`Self::place_saying`], without local fallback when given up or unanswered.
    /// Check [`Self::by_host`] first: an unanswered or skipped ask ends any stated ticket,
    /// leaves `GivenUp` as `None`, and returns a placeholder `Unplaced::Shed`.
    pub fn place_saying_without_fallback<'a>(
        self,
        request: &PlaceRequest<'a>,
    ) -> (Result<Placement<'a>, Unplaced>, Option<GivenUp>) {
        let mut gave_up = None;
        let placed = self.placed::<false>(request, &mut gave_up);
        (placed, gave_up)
    }

    fn placed<'a, const FALLBACK: bool>(
        self,
        request: &PlaceRequest<'a>,
        gave_up: &mut Option<GivenUp>,
    ) -> Result<Placement<'a>, Unplaced> {
        let Self {
            engine,
            objects,
            link,
            answer,
            named,
            asks,
            mut unfiled,
            mirror,
            ..
        } = self;
        let (mut held, beside) = match answer {
            Ok(answered) => answered,
            Err((cause, first)) => {
                if !FALLBACK {
                    if let Some(stated) = request.ticket.filter(|_| !mirror) {
                        engine.given_up(stated.id);
                    }
                    return Err(unplaced_given_up());
                }
                let engines = |stated: Ticket| tickets::engines(stated.id);
                // The host may ask a controller without ever reading its specs.
                engine.asks_a_controller();
                let request = &PlaceRequest {
                    unjudged: !request.ticket.is_some_and(engines),
                    made: request.made.clone(),
                    ..*request
                };
                let again = asks_again(cause.as_ref(), asks);
                if let Some(stated) = request.ticket {
                    let kept = again.and_then(|again| engine.asked_kept(stated.id, again));
                    if let Some(kept) = kept {
                        return Err(Unplaced::Held(kept));
                    }
                    if let Some(minted) = engine.asked_decided(stated) {
                        let tells = !matches!(cause, Some(DecisionUnavailable::Ended));
                        let answer =
                            decided_counted(engine, link, objects, request, &named, minted, tells);
                        return engine.marked(Some(ByHost::of(cause.as_ref())), answer);
                    }
                } else if let Some(again) = again.filter(|_| engine.holds_own()) {
                    // `asked_own` excludes retries after failed sends. All model bindings must
                    // name the enforcing admission holding this band, regardless of load limits.
                    // Use its retry hint. A band entry can override its longest wait.
                    if let Some(held) = engine.asked_own(link, request, again, first) {
                        return Err(held);
                    }
                }
                let answer = match cause {
                    Some(DecisionUnavailable::Ended) => own(engine, request, &named),
                    _ => decided_itself(engine, link, objects, request, &named),
                };
                return engine.marked(Some(ByHost::of(cause.as_ref())), answer);
            }
        };
        if let Some(amount) = held.would_refuse().filter(|_| !mirror) {
            request.would_refuse(amount);
        }
        // A non-queue answer can bypass the controller's ticket check, so release a filed
        // controller ticket by name even then.
        let mut counted = None;
        if let Some(stated) = request.ticket.filter(|_| !mirror) {
            if !matches!(held.decision(), Decision::Queue(_)) {
                if FALLBACK {
                    counted = engine.asked_decided(stated);
                } else {
                    engine.end_no_fallback_ticket(stated);
                }
            } else if !FALLBACK && tickets::engines(stated.id) {
                engine.given_up(stated.id);
            }
        }
        // Use one clock read for both the deadline check and any release it dates.
        let read = held.lease().map(|leased| (leased.due, Instant::now()));
        if let Some((_, now)) = read.filter(|(due, now)| due <= now) {
            held.released(ReleaseReason::Abandoned, now);
            let why = *gave_up.insert(GivenUp::PastDeadline);
            if !FALLBACK {
                return Err(unplaced_given_up());
            }
            let late = (true, ByHost::from(why));
            return decided_behind(engine, link, objects, request, &named, counted, late);
        }
        let no_item = |taken| (taken, Encoders::default());
        let pick = picked(held.decision());
        let picks = pick.is_ok();
        let taken = match (pick, &request.lists) {
            (_, WorkerLists::Encode(lists)) if !columns_fit(lists, request.encode.as_ref()) => None,
            (Err(unplaced), _) => {
                if mirror {
                    return Err(unplaced);
                }
                return Err(match held.decision() {
                    Decision::Queue(queue) => {
                        if let Some(guard) = &mut unfiled {
                            guard.taken();
                        }
                        let answered = engine.asked_held(link, request, queue);
                        if matches!(answered, Unplaced::Held(_)) {
                            request.keep_refusal_block(held.refusal_block());
                        }
                        answered
                    }
                    // Controllers predating the amount or refusal fields leave the cells unset.
                    refused @ Decision::Shed(shed) if shed.emptied_by == ADMISSION_LIMIT => {
                        super::single::names_amount(request, refused);
                        request.keep_refusal_block(held.refusal_block());
                        unplaced
                    }
                    Decision::Shed(shed)
                        if shed.emptied_by == ADMISSION
                            || (shed.reason == ShedReason::Saturated
                                && unplaced.refusal().is_none()) =>
                    {
                        request.keep_refusal_block(held.refusal_block());
                        unplaced
                    }
                    _ => unplaced,
                });
            }
            (Ok(pick), WorkerLists::Single(list)) => {
                let doc = mirror.then(|| engine.in_force());
                let spec = doc.as_deref().map(|d| &d.spec);
                holds(objects, link, request, *list, pick, spec).map(no_item)
            }
            (Ok(pick), WorkerLists::Pair(lists)) => {
                let pair = pair_holds(objects, link, request, lists, pick);
                pair.map(|(taken, _)| no_item(taken))
            }
            (Ok(pick), WorkerLists::Encode(lists)) => {
                let told = (held.decision(), beside.as_ref());
                encode_holds(objects, link, request, lists, told, pick)
            }
            (Ok(_), WorkerLists::None) => None,
        };
        let Some(((index, worker, decode), encoders)) = taken else {
            if held.owes() {
                let now = read.map_or_else(Instant::now, |(_, now)| now);
                held.released(ReleaseReason::CommitFailed, now);
            }
            // Let the file end both tickets without a second release from `Unfiled`.
            if let Decision::Queue(queue) = held.decision() {
                if let Some(guard) = &mut unfiled {
                    guard.taken();
                }
                engine.asked_declined(link, request.ticket.filter(|_| !mirror), queue);
            }
            *gave_up = picks.then_some(GivenUp::NoTargetHeld);
            if !FALLBACK {
                return Err(unplaced_given_up());
            }
            let unheld = (picks, ByHost::NoTargetHeld);
            return decided_behind(engine, link, objects, request, &named, counted, unheld);
        };
        held.hosted_by(engine);
        let lifted = held.decision().trace().lifted;
        let Some(mut placement) = Placement::linked(held, index, worker, decode) else {
            let why = *gave_up.insert(GivenUp::NoTargetHeld);
            if !FALLBACK {
                return Err(unplaced_given_up());
            }
            let unheld = (true, ByHost::from(why));
            return decided_behind(engine, link, objects, request, &named, counted, unheld);
        };
        if !mirror {
            request.note_lifted(lifted);
        }
        placement.encoders = encoders;
        let sends_items = !placement.encoders.workers().is_empty();
        if let Some((_, now)) = read.filter(|_| sends_items) {
            placement.encode_out(now);
        }
        let document = engine.in_force();
        let spec = &engine.under(&document).document.spec;
        let made = Made::new(engine, request, &[]);
        let keys = made.keys(spec, |_, _| None);
        placement.routing_key = keys.session.and_then(|derived| derived.key.plain);
        if !named.is_empty() && placement.decode.is_some() {
            // Keep even the binding's own profile number. The controller's binding may
            // name a different default at decode time.
            let phase = request.phase();
            let engine_ref = spec.engine();
            placement.named = match engine_ref.binding_position(request.model, phase) {
                Some(binding) => document
                    .named(binding, &named)
                    .ok()
                    .flatten()
                    .and_then(|(_, number)| number),
                None if engine_ref.matches_by_estimate() => {
                    let whole = made.matched_whole(spec);
                    document.number_for(engine_ref.estimate_takers(&whole, phase), &named)
                }
                None => {
                    let binding = engine.naming_binding(&document, request).ok();
                    let binding = binding.and_then(|(binding, _)| binding);
                    let numbered = |binding| document.named(binding, &named).ok().flatten()?.1;
                    binding.and_then(numbered)
                }
            };
        }
        Ok(placement)
    }
}

/// Consume a decode answer once with `decode_placed` on the placement or side that called
/// `decode_asked`.
#[must_use = "a decode call's answer is placed by `decode_placed`: one dropped gives the side up"]
pub struct DecodeAsked<'k, G> {
    objects: &'k Objects<G>,
    over: Option<(Link, LeaseId)>,
    ask: Option<Frame>,
    heard: Option<bool>,
    wait: Duration,
    answer: Option<DecodeAnswer>,
    refused: Option<DecodeRefused>,
}

impl<G> fmt::Debug for DecodeAsked<'_, G> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DecodeAsked")
            .field("refused", &self.refused)
            .finish_non_exhaustive()
    }
}

impl<G> Drop for DecodeAsked<'_, G> {
    fn drop(&mut self) {
        if let (Some(DecodeAnswer::Picked(..)), Some((link, lease))) = (&self.answer, &self.over) {
            let released = Said::Released(Some(Side::Decode), ReleaseReason::Abandoned);
            link.queue_frame(wire::frame(*lease, Side::Decode, released));
        }
    }
}

impl<'k, G: Generation> DecodeAsked<'k, G> {
    pub(crate) fn refused(objects: &'k Objects<G>, refused: Option<DecodeRefused>) -> Self {
        Self {
            objects,
            over: None,
            ask: None,
            heard: None,
            wait: Duration::ZERO,
            answer: None,
            refused,
        }
    }

    /// Under the placement lock, check the turn and prepare any controller frame using the pair's
    /// lease and any saved profile number.
    pub(crate) fn of(
        held: Option<&mut Held>,
        objects: &'k Objects<G>,
        request: &PlaceRequest<'_>,
        wait: Duration,
        named: Option<NonZeroU16>,
    ) -> Self {
        let Some(held) = held.filter(|held| held.door().is_none()) else {
            return Self::refused(objects, None);
        };
        let (engine, link, lease) = match held.decode_call() {
            Ok(call) => call,
            Err(refused) => return Self::refused(objects, Some(refused)),
        };
        let names = Names::Kept(named);
        let ask = frame(engine, &link, objects, request, wait, Some(lease), names).ok();
        let answer = ask.is_none().then_some(DecodeAnswer::NotSent);
        Self {
            objects,
            over: Some((link, lease)),
            ask,
            heard: None,
            wait,
            answer,
            refused: None,
        }
    }

    /// Whether the controller answered this call, as for [`Asked::heard`].
    #[must_use]
    pub fn heard(&self) -> Option<bool> {
        self.heard
    }

    /// Hold no pair lock across the wait.
    pub(crate) async fn answered(self) -> Self {
        self.answered_with_cancel(None).await
    }

    pub(crate) async fn answered_with_cancel(
        mut self,
        cancelled: Option<(Instant, fn(Instant))>,
    ) -> Self {
        if let (Some((link, lease)), Some(frame)) = (&self.over, self.ask.take()) {
            let pending = Wait::new(cancelled);
            let (answer, heard) = pending.decode(link, frame, *lease, self.wait).await;
            self.answer = Some(answer);
            self.heard = heard;
        }
        self
    }
}

fn decode_holds<G: Generation>(
    objects: &Objects<G>,
    link: Option<&Link>,
    request: &PlaceRequest<'_>,
    lists: &PairLists<'_>,
    prefill: &Arc<dyn Worker>,
    target: &Target,
) -> Option<Arc<dyn Worker>> {
    let row = target.pair?.decode_id;
    let (decode, at) = current_object_in(objects, lists.decode, row, None)?;
    let list = lists.prefill;
    let prefill = list.cell.place_of(list.workers, prefill)?;
    let found = |link| Found {
        objects,
        link,
        list: lists.decode.workers,
    };
    let sent = || match link {
        Some(link) => sends(found(link), request, row, decode.as_ref()),
        None => sendable(request, decode.as_ref()),
    };
    let held = || on_held_runtime(request, Role::Decode, at);
    (opens(lists, prefill, at, true) && sent() && held()).then_some(decode)
}

impl<G: Generation> DecodeAsked<'_, G> {
    pub(crate) fn placed<'k>(
        mut self,
        placement: &mut Placement<'_>,
        request: &PlaceRequest<'k>,
        gave_up: &mut Option<GivenUp>,
        counted: Option<u64>,
    ) -> Result<(Arc<dyn Worker>, Option<&'k str>), Unplaced> {
        let refused = |refused| Unplaced::Refused(DecisionRefused::Decode(refused));
        let Some(answer) = self.answer.take() else {
            return match self.refused {
                Some(out_of_turn) => Err(refused(out_of_turn)),
                None => {
                    let (decode, key) = placement.decode_taken(request, counted)?;
                    let decode = Arc::clone(decode);
                    placement.tells_decode(|| self.objects.row_standing(&decode));
                    Ok((decode, key))
                }
            };
        };
        let objects = self.objects;
        let encode_overload = placement.encoders.overload_lifted();
        let (worker, decode, held) = placement.decode_parts();
        // Dropping an answer without a matching lease releases its pick.
        let named = self.over.as_ref().map(|(_, lease)| *lease);
        let Some(held) = held.filter(|held| held.lease().map(|own| own.lease.id) == named) else {
            self.answer = Some(answer);
            return Err(refused(DecodeRefused::NoLease));
        };
        let lists = match &request.lists {
            WorkerLists::Pair(lists) | WorkerLists::Encode(EncodeLists { pair: lists, .. }) => {
                Some(lists)
            }
            WorkerLists::None | WorkerLists::Single(_) => None,
        };
        let (unpicked, unpicked_block) = match &answer {
            DecodeAnswer::Kept(Some((decision, refusal))) => {
                (picked(decision).err(), refusal.clone())
            }
            _ => (None, None),
        };
        let link = self.over.as_ref().map(|(link, _)| link);
        let mut taken = None;
        let first = held.decision().trace().lifted;
        let placed = held.decode_answered(answer, Instant::now(), gave_up, |target| {
            let holds = |lists| decode_holds(objects, link, request, lists, worker, target);
            taken = lists.and_then(holds);
            taken.is_some()
        });
        match (placed.map_err(refused)?, taken) {
            (true, Some(taken)) => {
                request.note_decode(first, encode_overload, held.decision().trace().lifted);
                Ok((Arc::clone(decode.insert(taken)), None))
            }
            _ => {
                let miss = unpicked.unwrap_or(Unplaced::NoWorkers);
                let sat = matches!(
                    miss,
                    Unplaced::Shed {
                        reason: ShedReason::Saturated,
                        ..
                    }
                );
                if sat && miss.refusal().is_none() {
                    request.keep_refusal_block(unpicked_block);
                }
                Err(miss)
            }
        }
    }
}
