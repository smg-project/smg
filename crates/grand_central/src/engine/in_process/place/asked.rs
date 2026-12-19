//! Controller placement splits at the wait because `PlaceRequest` is not `Send`.
//! [`InProcess::place_asked`] prepares any frame before returning a `Send` future.
//! Restate the request with current lists for [`Asked::place`]. [`InProcess::place_by`]
//! uses local placement when there is no `Asked` value.
//!
//! One call makes at most one ask. The route rule stays on the host, so an unusable
//! pick falls back locally without a second wait. See the `holds` module for target checks and
//! [`Asked::place_saying`] for the reason a pick was given up.
//!
//! Frames carry neither the ring nor a lent tree's prompt entry. Pair and encoder
//! restrictions on positions, vetoes, pair classes, admission and encoder facts also
//! stay local. A frame can carry one list of ring positions. The controller walks its
//! own ring from the routing value's position or the head positions, deepest first.
//! If the sides need different lists, neither crosses and the controller uses its own ring.
//!
//! A pair is asked at prefill. When the request and spec defer decode and the session
//! supports it (protocol 2 or later), the controller can issue just prefill. See
//! [`decode_named`] for a target that requires both sides together. With decode still
//! chosen, the host can ask again after prefill or book decode by sending it.
//! Other initial pair asks cover both sides. Encode asks include items when present.
//!
//! The host counts tickets it issues for unanswered first asks and their requests in the
//! admission's series. The controller counts each new frame. Resuming a pending ask avoids
//! charging its limits twice.

use std::{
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

use smg_worker::{identity::basic::Worker, registry::Generation};

use self::{
    holds::{
        among, columns_fit, encode_holds, holds, object_in, on_held_runtime, pair_holds, sends,
        taken, Found,
    },
    round_trip::{answer, remember, Frame, Wait},
};
use super::{picked, sendable, target, GivenUp, Made, PlaceRequest, Ticket, Unplaced};
use crate::{
    engine::{
        decision::{Decision, Target, ADMISSION_LIMIT},
        decision_engine::{DecisionRefused, DecodeRefused, RequestMaker},
        in_process::{
            document::InForce,
            encode::EncodeLists,
            lists::LentList,
            pair::PairLists,
            series::ByHost,
            tickets::{self, Again},
            InProcess, Loaded, WorkerLists,
        },
        records::worker_id,
        view::{fingerprint, WorkerId},
        Role,
    },
    service::{
        client::{reads_demands, reads_names, wire, DecisionUnavailable, Link},
        protocol::{
            frame_ranges::{MAX_NAMED_PROFILE, MAX_REQUEST_ID},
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

/// Use a sequence number if the request id and `explain_id` (or its configured header)
/// yield no id. Fingerprint an oversized id instead of truncating it.
static MINTED: AtomicU64 = AtomicU64::new(0);

/// The result of [`InProcess::place_asked`], including a skipped or unanswered ask.
/// Consume it once with [`Self::place`]. Before any local wait check [`Self::refused`].
/// Read [`Self::unavailable`] before placement if the cause matters.
///
/// Dropping it unplaced releases a pick's lease and lets go of a pending first ask.
/// For a queue, drop abandons a controller ticket only if no request on this host
/// already waits on it.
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
    hashed: u32,
}

#[expect(
    clippy::large_enum_variant,
    reason = "held by its call's future alone; a boxed frame would allocate at each ask"
)]
enum Ask<'k> {
    Frame(Frame),
    /// Only a held band boxes a future to keep or resume an ask.
    Apart(Apart<'k>),
}

type Apart<'k> = Pin<Box<dyn Future<Output = (Answered, Option<bool>)> + Send + 'k>>;

/// A queue has no lease. Guard its ticket until the ticket file takes responsibility.
/// On abandonment, forget it on the link so a concurrent turn cannot be saved for it.
/// Otherwise an empty place could remain in the controller's queue.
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
    /// Restate the request with current lists for [`Asked::place`]. The future retains no
    /// request. Frame preparation derives keys and hashes blocks under the current spec
    /// before this call returns. `wait` sets the timeout and the controller budget in
    /// microseconds (capped at `u32::MAX` on the wire). [`PlaceRequest::budget_micros`] is
    /// local only. Zero `wait` disables asking. For a new frame a filed ticket extends a shorter
    /// nonzero wait to its remaining time. A late answer could otherwise cost it a turn.
    ///
    /// For a first ask in a band the host holds under `enforce`, a longer band timeout
    /// extends the frame budget alone. A host ticket may keep the pending ask beyond `wait`.
    /// Resume it without another frame, up to both the ticket and frame deadlines. These can
    /// differ after a spec change. Leaving releases the ask and the link returns a late answer.
    /// See [`Asked::unavailable`] for skipped and unanswered asks.
    pub fn place_asked<'k, G: Generation>(
        &'static self,
        link: &'k Link,
        objects: &'k Objects<G>,
        request: &PlaceRequest<'_>,
        wait: Duration,
    ) -> impl Future<Output = Asked<'k, G>> + Send + use<'k, G> {
        self.place_asked_overriding(link, objects, request, &[], wait)
    }

    /// [`Self::place_asked`] with a client-supplied profile name. Enable
    /// [`StageRegistry::naming_profiles`](crate::stages::StageRegistry::naming_profiles)
    /// for validation. Empty means no name and allocates nothing for it. Names over 256 bytes
    /// skip the ask. Local fallback uses [`Self::place_overriding`] for nonempty names.
    ///
    /// Protocol 3 or later can carry the name. An `override: allowed` binding uses the named
    /// profile or declines under `PROFILE_OVERRIDE` if it cannot take the name. Other bindings
    /// ignore it. Older protocols omit the name and use the binding's own profile.
    ///
    /// A controller-placed pair keeps the number if the host binding permits the name at
    /// placement. A decode frame on a supporting session uses the current name for that
    /// number, omitting it if the number or its name is absent.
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

    /// Like [`Self::place_asked_overriding`]. If this wait is dropped after
    /// queuing a new frame, the callback receives the supplied start time.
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
        let mut apart = None;
        let mut hashed = 0;
        let waits = match request.ticket {
            Some(ticket) if !wait.is_zero() => {
                let left = self.asked_left(ticket.id);
                let kept = self.asked_first(ticket.id);
                apart = kept.map(|kept| Ok(waiting(link, kept)));
                left.map_or(wait, |left| left.max(wait))
            }
            None if !wait.is_zero() && self.holds_own() => {
                let kept = keeping(self, link, objects, request, wait, names, cancelled);
                (apart, hashed) = kept.map_or((None, 0), |(apart, size)| (Some(apart), size));
                wait
            }
            _ => wait,
        };
        let ask = match apart {
            Some(apart) => apart.map(Ask::Apart),
            None => frame(self, link, objects, request, waits, None, names).map(Ask::Frame),
        };
        if let Ok(Ask::Frame(frame)) = &ask {
            hashed = hashed_by(frame);
        }
        let named = Box::<[u8]>::from(profile);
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
                hashed,
            }
        }
    }

    /// For reports without an issued lease. The host's sequence sets `LeaseId::OWN`,
    /// excludes zero and cannot name a controller lease.
    pub(crate) fn own_id(&self) -> LeaseId {
        LeaseId(self.leases.0.fetch_add(1, Ordering::Relaxed) + 1)
    }
}

/// The block size `frame` states: of a block of token ids, or of a window of text in bytes.
fn hashed_by(((asked, _), _): &Frame) -> u32 {
    asked.facts.as_ref().map_or(0, |facts| facts.block_size)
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
) -> Option<(Result<Apart<'k>, Option<DecisionUnavailable>>, u32)> {
    let keep = engine.asked_first_wait(request);
    let keep = keep.filter(|keep| *keep > wait)?;
    let asked = frame(engine, link, objects, request, keep, None, names);
    let hashed = asked.as_ref().map_or(0, hashed_by);
    let apart = asked.map(|frame| -> Apart<'k> {
        Box::pin(Wait::new(cancelled).keeping(link, frame, (wait, keep)))
    });
    Some((apart, hashed))
}

/// Resuming a kept ask sends no frame and starts no new round trip.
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

/// Pace retries without a named delay independently of the ask budget. Leave room for four
/// more attempts before a turn expires. This also bounds the wait for link credit.
const ASK_PAUSE: Duration = Duration::from_secs(1);

/// A retained ticket may retry on a new session, on link credit or after a pause.
/// Use a positive `Busy` delay in microseconds in preference to the default. The ticket's
/// deadline still wins, including after a late answer that exhausted its wait.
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
    /// Empty means no profile.
    Stated(&'n [u8]),
    /// Resolve a pair's saved number at decode time. The lease carries no name.
    Kept(Option<NonZeroU16>),
}

/// Local placement sends no controller dispatch. Report each non-encode side's outcome
/// for its worker's breaker under a host-issued id, best effort. No outcome means no
/// report. A session must stand at placement and have room at reporting or the report
/// is dropped uncounted. Skipped asks check here. An `Ended` ask bypasses this function
/// even after reconnect. See `Placement::tells`.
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

/// For a controller ticket following a host ticket, use a number from the host's mint
/// for local judgment and booking. Under `enforce` the mint already counted `held`, so
/// count no second answer.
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

/// A discarded pick already passed admission. Unless this is an engine ticket, clear the
/// ended ticket and skip local admission, holds and repeat charges, including token settlement.
/// An engine ticket survives even a pick and keeps its original booking for its turn.
/// A discarded shed or queue gives no such pass. Judge the request locally, using
/// [`decided_counted`] when supplied a number for a successor ticket.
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
/// No list, items without the three encode lists, invalid keyed columns ([`columns_fit`])
/// or an oversized stated name skip a first ask. See also [`side_named`] and [`read_by_all`].
/// Hash the spec's blocks locally because the controller cannot read a borrowed tree.
/// The frame carries the hashes that fit. `left_out` counts the rest.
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
    let lists = match &request.lists {
        WorkerLists::Single(list) => [Some(*list), None, None],
        WorkerLists::Pair(pair) => [Some(pair.prefill), Some(pair.decode), None],
        WorkerLists::Encode(three) => {
            let pair = three.pair;
            [Some(pair.prefill), Some(pair.decode), Some(three.encoders)]
        }
        WorkerLists::None => return Err(None),
    };
    // A decode call ignores items and needs a pair and protocol 2 or later. Older
    // controllers may predate the call. The link rechecks under the send lock.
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
    // No open session, zero budget or an unsupported hard demand prevents sending.
    // Check before making the request. A session opening just after the check misses
    // this ask. One closing then may force local placement to remake the request.
    let refused = if link.stands() {
        let demands = request.demands;
        Held::sendable_stating(link, budget_micros, demands).err()
    } else {
        Some(DecisionUnavailable::Ended)
    };
    // Use the local target source. Without a source or matching binding, read no target
    // header. A lookup fault skips the ask. Send the number as supplied even when neither
    // side reads it locally. The controller's spec may differ.
    let names = |own: Loaded<'static, '_>| {
        if !own.document.spec.names_target() {
            return Ok(None);
        }
        target::stated(own, request).map_err(|_| None::<DecisionUnavailable>)
    };
    let items = request.encode.filter(|_| decode_of.is_none());
    if let Some(cause) = refused {
        // Even a blocked encode ask with items must check for a worker named by a side.
        // That local rule takes precedence over the link failure.
        let by_rule = items.is_some() && {
            let document = engine.in_force();
            let crossing = match profile {
                Names::Stated(name) if crosses(link, name) => Some(name),
                _ => None,
            };
            let taken = names(engine.under(&document))?;
            taken.is_some_and(|(_, taken)| side_named(engine, &document, request, taken, crossing))
        };
        return Err((!by_rule).then_some(cause));
    }
    // For runtime translation, include encoders only for keyed items. A later decode
    // needs only its decode list for this check.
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
    let document = engine.in_force();
    let own = engine.under(&document);
    let spec = &own.document.spec;
    let name = match profile {
        Names::Stated(name) => name,
        Names::Kept(number) => {
            let kept = number.and_then(|number| document.name_of(number));
            kept.map_or(&[][..], str::as_bytes)
        }
    };
    // The link rechecks the name under its send lock. A downgrade below protocol 3
    // before send strips the name but leaves the computed positions. The controller
    // interprets that list under its own rule.
    let names_profile = crosses(link, name);
    let named = names(own)?;
    if let (Some((_, taken)), Some(_)) = (named, items) {
        let crossing = names_profile.then_some(name);
        if side_named(engine, &document, request, taken, crossing) {
            return Err(None);
        }
    }
    let rows = tried_rows(objects, lists.into_iter().flatten(), request.tried);
    let ticket = request.ticket.filter(|_| decode_of.is_none());
    let ticket = ticket.and_then(|ticket| stated_ticket(link, ticket));
    // A controller counts by a ticket's held blocks for a single request of token ids alone.
    let counted = ticket.filter(|_| lists[1].is_none() && request.prompt.tokens.is_some());
    let kept = counted.and_then(|id| engine.asked_hashed(id));
    let made = Made {
        budget_micros,
        asking: Some((link, kept)),
        ..Made::new(engine, request, &[])
    };
    let again;
    let mut stated = made.make(spec);
    stated.facts.tried = &rows;
    // Use the request's binding for both sides when several rules share a model.
    // If the name cannot cross at this check, compute positions as for an unnamed request.
    let places = &mut stated.facts.ring_positions;
    if names_profile {
        again = Made::new(engine, request, &[]);
        *places = named_places(engine, &document, request, name, &again, places);
    } else if !places.is_empty() {
        let engine = spec.engine();
        let (model, phase) = (request.model, request.phase());
        let profiles = engine.ring_profiles_of(model, phase, || made.matched(spec));
        if !engine.key_place_of(profiles) && engine.head_rule_of(profiles).is_none() {
            *places = &[];
        }
    }
    let id = if stated.id.is_empty() {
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
    let number = named.map(|(number, _)| number);
    let (mut asked, left_out) = match items {
        Some(items) => wire::encode_request(&stated, items, number),
        None => wire::request(&stated, number),
    };
    if let (HeldRows::Number(number), Some(demands)) = (read_by, asked.demands.as_mut()) {
        demands.runtime = number;
    }
    match decode_of {
        Some(lease) => asked.decode_of = Some(lease.0),
        // If the binding found by request facts reads the target number for decode under
        // the deciding profile, ask for both sides together as in local placement. A later
        // request could select a different binding and lose the named worker.
        None => {
            let found = named.and_then(|(_, found)| found);
            let crossing = names_profile.then_some(name);
            let whole = found.is_some_and(|at| decode_named(&document, at, crossing));
            let later = !whole && stated.constraints.decode_later;
            asked.decode_later = link.states_later(later);
            asked.ticket = ticket;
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

/// When either side reads the target number, keep an encode request with items local
/// so the host can hold the pair to that worker. Use `taken` from `target::stated` and
/// the profile the frame would carry. An override may add or remove a ring's target rule.
/// Use the current spec for no name, a locked binding or its own profile. A name the
/// binding cannot accept reads no number here because the controller declines it.
#[cold]
#[inline(never)]
fn side_named(
    engine: &'static InProcess,
    document: &InForce,
    request: &PlaceRequest<'_>,
    taken: Option<u32>,
    name: Option<&[u8]>,
) -> bool {
    let deciding = match name.map(|name| engine.named_under(document, request, name)) {
        None | Some(Ok((None | Some((None, _)), _))) => document,
        Some(Ok((Some((Some(held), _)), _))) => held,
        Some(Err(_)) => return false,
    };
    target::a_side_reads(engine.under(deciding), request, taken)
}

/// For a binding found by request facts, test decode under the same profile rules as
/// [`side_named`]. A name the binding cannot take does not suppress a later decode here.
/// The controller declines such a frame.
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

/// If the current binding uses the routing value's own position, keep `made` even
/// for a named request. Controllers across builds read that position by the same rule.
/// Otherwise keep the current head positions for an ignored or redundant name, or
/// use `again` for the overriding document's positions. In this path a rejected name
/// supplies no positions because the controller declines the frame.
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
    // No frame carries an estimate: the count beside the name is none here.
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

/// One runtime field covers all lists the controller reads. If all lack facts, use the
/// stated demand. Otherwise every list must supply the same usable number or the ask
/// could constrain the wrong set of workers.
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

/// Translate tried workers from host address fingerprints to controller record ids.
/// Include each such row once across the supplied lists. Omit workers that left the lists
/// or lack a known record.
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
        let object = registry.get_id_by_url(worker.url())?;
        Some(objects.standing(&object)?.row)
    };
    let was_tried = |worker: &&Arc<dyn Worker>| tried.contains(&worker_id(worker.as_ref()));
    for list in lists {
        for row in list.workers.iter().filter(was_tried).filter_map(row_of) {
            if !rows.contains(&row) {
                rows.push(row);
            }
        }
    }
    rows
}

/// Enforce even a veto the local engine could lift. It can decide an initial request
/// locally if no target holds. Check capacity and room at most once each per test.
/// With `behind`, prefill was sent. Only class compatibility still concerns that side.
fn opens(lists: &PairLists<'_>, prefill: usize, decode: usize, behind: bool) -> bool {
    let prefill_open =
        || taken(lists.prefill_places, prefill) && !among(lists.prefill_stalled, prefill);
    (behind || prefill_open())
        && taken(lists.decode_places, decode)
        && !among(lists.decode_stalled, decode)
        && lists.classes.pairs(prefill, decode)
        && (behind || lists.admission.has_capacity(prefill))
        && lists.admission.has_room(decode)
}

impl<G: Generation> Asked<'_, G> {
    /// Read the cause before [`Self::place`] consumes the answer. `None` covers asks skipped
    /// by placement rules and all decisions, including picks later given up. See
    /// [`Self::place_saying`] for discarded picks and [`DecisionUnavailable`] for link causes.
    /// A frame budget below one microsecond sends nothing. The session check can report
    /// `Ended` before the budget check reports `Late`. A placement rule can still take
    /// precedence over either cause.
    #[must_use]
    pub fn unavailable(&self) -> Option<&DecisionUnavailable> {
        let (cause, _) = self.answer.as_ref().err()?;
        cause.as_ref()
    }

    /// Whether a new frame received a readable decision or [`DecisionUnavailable::Busy`]
    /// within the wait. An unsent frame or a resumed wait gives `None`.
    #[must_use]
    pub fn heard(&self) -> Option<bool> {
        self.heard
    }

    /// Why the host may place the request, including a skipped ask. An answer gives `None`.
    #[must_use]
    pub fn by_host(&self) -> Option<ByHost> {
        let (cause, _) = self.answer.as_ref().err()?;
        Some(ByHost::of(cause.as_ref()))
    }

    /// Only a controller shed or queue is a refusal. Check before waiting locally and place
    /// refusals immediately. They have no dispatch deadline. Except for the keyed encode
    /// mismatch in [`Self::place`], placement reads no list workers for them and returns
    /// [`Unplaced::Shed`], [`Unplaced::Queued`] or [`Unplaced::Held`].
    #[must_use]
    pub fn refused(&self) -> bool {
        matches!(&self.answer, Ok((held, _)) if picked(held.decision()).is_err())
    }

    /// Restate the request with current lists. Take the first usable target, best first.
    /// Check the host's objects for readiness, runtime, route admission and pair constraints.
    /// All named encoders must qualify for that prefill but bypass the route rule. A route
    /// panic propagates and abandons the lease. See [`Link::say_breaker_vetoes`] for vetoes.
    ///
    /// With a controller lease, report the chosen target at dispatch and each side's end.
    /// For that lease, placement reports encode dispatch if it names encoders. Keep
    /// [`Placement::sides`] while [`Placement::owes_events`] holds, even for local completions.
    /// Use the host's [`Placement::id`] for retries. Controller picks label each profile
    /// `controller` and state no overlap. The host derives the key under its spec at placement.
    /// See [`Self::place_saying`] for local fallback after a discarded pick.
    ///
    /// # Errors
    /// [`Unplaced`] includes the following outcomes.
    /// - The controller can shed or queue the request. If keyed encode facts or classes
    ///   differ in length from their lists, the host declines regardless of the answer.
    /// - For a retryable missing answer, the host can keep a controller ticket. Wait with
    ///   [`InProcess::turn`] and ask again at its turn.
    /// - A host that holds requests may issue its own ticket for a retryable unanswered
    ///   first ask in a held band. A ticket that keeps the pending ask has no retry delay.
    /// - Admission or band-entry caps and closure can cause a shed instead of a host ticket.
    /// - Local decisions can return the errors of [`InProcess::place`], including when
    ///   the ask was skipped or a later ask cannot help.
    pub fn place<'a>(self, request: &PlaceRequest<'a>) -> Result<Placement<'a>, Unplaced> {
        self.placed(request, &mut None)
    }

    /// [`Self::place`] with a reason only for a discarded pick. The host decides locally
    /// after giving up the pick, without repeating the controller's admission charges.
    /// The client measures the lease span from frame creation, ahead of the controller.
    /// At or past that deadline, abandon the lease (`PastDeadline`) before testing targets.
    /// Otherwise failure to hold a target, including a keyed encode column mismatch, gives
    /// `NoTargetHeld` and releases any owed lease as a failed commit. A local placement
    /// carries the corresponding counter until sent or dropped.
    pub fn place_saying<'a>(
        self,
        request: &PlaceRequest<'a>,
    ) -> (Result<Placement<'a>, Unplaced>, Option<GivenUp>) {
        let mut gave_up = None;
        let placed = self.placed(request, &mut gave_up);
        (placed, gave_up)
    }

    fn placed<'a>(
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
            hashed,
            ..
        } = self;
        let (mut held, beside) = match answer {
            Ok(answered) => answered,
            Err((cause, first)) => {
                // On local fallback judge and charge an unanswered request unless an engine
                // ticket already booked its turn. An unjudged request bypasses holds requiring
                // reports or signals. Independent send limits still use this host's counts.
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
                    // The controller may still hold its ticket. On local fallback, release a filed
                    // controller ticket by name unless close did. Count a host ticket ending here
                    // as a turn. See `decided_counted` for a successor.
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
                    if let Some(held) = engine.asked_own(link, request, again, first, hashed) {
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
        // Preserve the controller's `count-only` amount in the supplied cell even for a
        // discarded decision. A ticket retry incurs no new charge and states no amount.
        if let Some(amount) = held.would_refuse() {
            request.would_refuse(amount);
        }
        // A non-queue answer can bypass the controller's ticket check, so release a
        // filed controller ticket by name even then. A ticket already removed is harmless.
        // Engine tickets belong to a separate file and survive this step.
        let mut counted = None;
        if let Some(stated) = request.ticket {
            if !matches!(held.decision(), Decision::Queue(_)) {
                counted = engine.asked_decided(stated);
            }
        }
        // Use one clock read for both the deadline check and any release it dates.
        let read = held.lease().map(|leased| (leased.due, Instant::now()));
        if let Some((_, now)) = read.filter(|(due, now)| due <= now) {
            held.released(ReleaseReason::Abandoned, now);
            let late = (true, ByHost::from(*gave_up.insert(GivenUp::PastDeadline)));
            return decided_behind(engine, link, objects, request, &named, counted, late);
        }
        let no_item = |taken| (taken, Encoders::default());
        let pick = picked(held.decision());
        let picks = pick.is_ok();
        let taken = match (pick, &request.lists) {
            (_, WorkerLists::Encode(lists)) if !columns_fit(lists, request.encode.as_ref()) => None,
            (Err(unplaced), _) => {
                return Err(match held.decision() {
                    Decision::Queue(queue) => {
                        if let Some(guard) = &mut unfiled {
                            guard.taken();
                        }
                        engine.asked_held(link, request, queue, hashed)
                    }
                    // Controllers predating the amount field leave the supplied cell with `None`.
                    refused @ Decision::Shed(shed) if shed.emptied_by == ADMISSION_LIMIT => {
                        super::single::names_amount(request, refused);
                        unplaced
                    }
                    _ => unplaced,
                });
            }
            (Ok(pick), WorkerLists::Single(list)) => {
                holds(objects, link, request, *list, pick).map(no_item)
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
            // Nobody waits on either ticket. Let the file end both without a second
            // release from `Unfiled`.
            if let Decision::Queue(queue) = held.decision() {
                if let Some(guard) = &mut unfiled {
                    guard.taken();
                }
                engine.asked_declined(link, request.ticket, queue);
            }
            *gave_up = picks.then_some(GivenUp::NoTargetHeld);
            let unheld = (picks, ByHost::NoTargetHeld);
            return decided_behind(engine, link, objects, request, &named, counted, unheld);
        };
        held.hosted_by(engine);
        let lifted = held.decision().trace().lifted;
        let Some(mut placement) = Placement::linked(held, index, worker, decode) else {
            let unheld = (true, ByHost::from(*gave_up.insert(GivenUp::NoTargetHeld)));
            return decided_behind(engine, link, objects, request, &named, counted, unheld);
        };
        request.note_lifted(lifted);
        placement.encoders = encoders;
        // Items leave before the pair. Only an encode dispatch received in time keeps
        // the pair's lease alive during encoding. A late encode frame leaves the pair
        // subject to late dispatch accounting. Drop still releases an unsent lease.
        let sends_items = !placement.encoders.workers().is_empty();
        if let Some((_, now)) = read.filter(|_| sends_items) {
            placement.encode_out(now);
        }
        let document = engine.in_force();
        let spec = &engine.under(&document).document.spec;
        let keys = Made::new(engine, request, &[]).keys(spec, |_, _| None);
        placement.routing_key = keys.session.and_then(|derived| derived.key.plain);
        if !named.is_empty() && placement.decode.is_some() {
            // Keep even the binding's own profile number. The controller's binding may
            // name a different default at decode time.
            let binding = engine.naming_binding(&document, request).ok();
            let binding = binding.and_then(|(binding, _)| binding);
            let numbered = |binding| document.named(binding, &named).ok().flatten()?.1;
            placement.named = binding.and_then(numbered);
        }
        Ok(placement)
    }
}

/// Consume a decode answer once with `decode_placed` on the placement or side that
/// called `decode_asked`. A lease mismatch refuses the call and drops the answer.
/// Dropping an unplaced pick releases the issued decode side by name. The original
/// decode can then be sent without reporting it.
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
        if let (Some(DecodeAnswer::Picked(_)), Some((link, lease))) = (&self.answer, &self.over) {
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

    /// Under the placement lock, check the turn and prepare any controller frame using
    /// the pair's lease and any saved profile number. The frame omits encode items.
    /// Local placements defer to their engine in the second half. An out-of-turn controller
    /// call sends nothing and keeps the refusal.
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
        // If no frame can be made, the first decision's decode stands.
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

/// Pair the decode with the actual prefill object sent. With a link, [`sends`] can
/// report a breaker veto just as on the first ask.
fn decode_holds<G: Generation>(
    objects: &Objects<G>,
    link: Option<&Link>,
    request: &PlaceRequest<'_>,
    lists: &PairLists<'_>,
    prefill: &Arc<dyn Worker>,
    target: &Target,
) -> Option<Arc<dyn Worker>> {
    let row = target.pair?.decode_id;
    let (decode, at) = object_in(objects, lists.decode, row)?;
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
    /// Only the guard writes `gave_up`, for a pick returned in turn. Controller leases
    /// count the request, so a controller decode returns no routing key. Local placement
    /// passes `counted` to `Placement::decode_taken` and returns a cleartext key only
    /// when the decode's session differs from the pair's first one.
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
                    // Refresh the row for local reports. `Placement::decode_again` skips this.
                    let (decode, key) = placement.decode_taken(request, counted)?;
                    let decode = Arc::clone(decode);
                    placement.tells_decode(|| self.objects.row_standing(&decode));
                    Ok((decode, key))
                }
            };
        };
        let objects = self.objects;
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
        let unpicked = match &answer {
            DecodeAnswer::Kept(Some(decision)) => picked(decision).err(),
            _ => None,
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
                request.note_decode(first, held.decision().trace().lifted);
                Ok((Arc::clone(decode.insert(taken)), None))
            }
            _ => Err(unpicked.unwrap_or(Unplaced::NoWorkers)),
        }
    }
}
