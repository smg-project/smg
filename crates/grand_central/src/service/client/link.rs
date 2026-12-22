use std::{
    any::Any,
    collections::{hash_map::Entry, BTreeSet, VecDeque},
    future::{poll_fn, Future},
    iter::once,
    mem,
    panic::{catch_unwind, resume_unwind, AssertUnwindSafe},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    task::Poll,
    thread::panicking,
    time::Duration,
};

use rustc_hash::FxHashMap;
use smg_worker::health::circuit_breaker::CircuitBreakerConfig;
use tokio::{
    sync::{mpsc, oneshot, watch},
    time::Instant,
};
use tonic::{transport::Endpoint, Code, Streaming};
use tracing::warn;

use self::{
    records::{ended, Decode, Held, Id, Pins, Unanswered},
    session::{Pending, Shared},
};
use super::{
    answered, ask_leader, dial_leader, fit, kept_alive, Answer, Decide, Error, GrandCentralClient,
    Principal, Session, Stub, VetoRefused, Watch, ANSWER_WAIT,
};
use crate::{
    engine::{
        framework::{admission::put_out::Mark, contained},
        in_process::{overlap::ToldBlockSizes, DigestInForce, Waiter},
        view::{Phase, WorkerId},
    },
    service::{
        proto::{
            gateway_frame, gateway_veto, Busy, DecideAnswer, DecideRequest, Decision, Demands,
            EncodePlaced, Pin, Side, SpecPush, WatchWorkersRequest, Welcome,
        },
        protocol::{
            frame_ranges::{self, Refusal, HELLO_LEASES, MAX_FRAME, MAX_REQUEST_ID},
            gateway_id, PAGED_FROM, PAGE_NAMED,
        },
    },
    store::GatewayId,
    tracking::lease::DISPATCH_TTL,
};

mod records;
mod session;

const FRAME_QUEUE: usize = 65_536;

/// Most reports kept with no session open: half a queue, so the next takes all and has room left.
const LINE: usize = FRAME_QUEUE / 2;

type Queued = (gateway_frame::Frame, Option<Instant>);

const UNANSWERED: usize = 16_384;

const ID_KEPT: usize = 48;

const PAGE_LEASES: usize = 512;

const ENTRY_MAX: usize = MAX_REQUEST_ID + 170;

/// Most two readings of one breaker window's end differ (the worker crate's breaker counts
/// whole milliseconds on its own clock): a window veto within this sends no second frame.
const WINDOW_GRAIN: Duration = Duration::from_millis(2);

const VETO_KINDS: [gateway_veto::Kind; 2] =
    [gateway_veto::Kind::Breaker, gateway_veto::Kind::Liveness];

const PAGE_PINS: usize = 1_024;

const PIN_MAX: usize = 41;

const _: () = assert!(PAGE_PINS * PIN_MAX + ENTRY_MAX <= MAX_FRAME);

const PIN_GENERATION: usize = HELLO_LEASES as usize / 2;

const TURNS: usize = 1_024;

/// How long after a ticket's longest wait the link counts a ticket with no waiter filed: as
/// long as its controller can hold it, two dispatch deadlines and the passes that end them.
const TICKET_KEPT: Duration = Duration::from_secs(3 * DISPATCH_TTL.as_secs());

const KEYS_LEFT: usize = 4_096;

const DECIDE_STREAMS: u32 = 4;

const SESSION_ENDED: &str = "the session ended";
const DECIDE_ENDED: &str = "the decide stream ended";

fn decide_streams(welcome: &Welcome) -> usize {
    usize::try_from(welcome.max_decide_streams.clamp(1, DECIDE_STREAMS)).unwrap_or(1)
}

fn lane_of(print: u64, count: usize) -> usize {
    u64::try_from(count)
        .ok()
        .and_then(|lanes| print.checked_rem(lanes))
        .and_then(|idx| usize::try_from(idx).ok())
        .unwrap_or(0)
}

async fn open_decides<T, Fut>(
    count: usize,
    wait: Duration,
    mut open: impl FnMut() -> Fut,
) -> Result<Vec<T>, Error>
where
    Fut: Future<Output = Result<T, Error>>,
{
    let mut pending: Vec<_> = (0..count).map(|_| Some(Box::pin(open()))).collect();
    let mut opened: Vec<Option<T>> = (0..count).map(|_| None).collect();
    let mut remaining = count;
    answered(
        "the decide stream's open",
        wait,
        poll_fn(|cx| {
            for (slot, out) in pending.iter_mut().zip(&mut opened) {
                let Some(fut) = slot.as_mut() else {
                    continue;
                };
                if let Poll::Ready(result) = fut.as_mut().poll(cx) {
                    *slot = None;
                    match result {
                        Ok(stream) => {
                            *out = Some(stream);
                            remaining -= 1;
                        }
                        Err(err) => return Poll::Ready(Err(err)),
                    }
                }
            }
            if remaining == 0 {
                Poll::Ready(Ok(opened.iter_mut().filter_map(Option::take).collect()))
            } else {
                Poll::Pending
            }
        }),
    )
    .await?
}

type OpenedDecide = (
    mpsc::UnboundedSender<DecideRequest>,
    Streaming<DecideAnswer>,
);

async fn open_extra_decides(
    endpoint: &Endpoint,
    gateway_id: Option<&str>,
    welcome: &Welcome,
    term: u64,
    shared: &Arc<Shared>,
    session: u64,
) -> Result<Option<(Stub, Vec<OpenedDecide>)>, Error> {
    let count = decide_streams(welcome) - 1;
    if count == 0 {
        return Ok(None);
    }
    let opened = answered("the decide stream's open", ANSWER_WAIT, async {
        let principal = gateway_id.map(Principal::of).transpose()?;
        let channel = endpoint.connect().await.map_err(Error::Connect)?;
        let mut stub =
            GrandCentralClient::with_interceptor(channel, principal.unwrap_or(Principal(None)));
        let leader = ask_leader(&mut stub, ANSWER_WAIT).await?;
        if leader.term > term {
            shared.raise_floor(leader.term);
            return Ok(Err(Error::NotLeader(leader.address)));
        }
        if leader.term != term {
            let floor = term;
            return Err(Error::BelowFloor {
                term: leader.term,
                floor,
            });
        }
        if !welcome.controller_id.is_empty()
            && (!leader.is_leader || leader.controller_id != welcome.controller_id)
        {
            return Err(Error::NotLeader(leader.address));
        }
        let decides = open_decides(count, ANSWER_WAIT, || {
            let mut stub = stub.clone();
            let (request, queued) = mpsc::unbounded_channel();
            let requests = shared.decide_requests(session, queued);
            async move {
                let stream = stub.decide(requests).await?.into_inner();
                Ok((request, stream))
            }
        })
        .await?;
        Ok::<_, Error>(Ok((stub, decides)))
    })
    .await;
    match opened.and_then(|res| res) {
        Ok(Ok(extra)) => Ok(Some(extra)),
        Ok(Err(stale)) => Err(stale),
        Err(why) => {
            warn!(%why, "keeping one decide stream; extra decide connection failed");
            Ok(None)
        }
    }
}

/// A host's session and decide streams, shared by its requests through clones.
#[derive(Clone, Debug)]
pub struct Link {
    shared: Arc<Shared>,
}

/// Why an ask has no usable decision; the host can decide the request itself.
#[derive(Debug)]
#[non_exhaustive]
pub enum DecisionUnavailable {
    NoCredit,
    Busy(Busy),
    /// No answer within the budget; a later decision is released, the id taken until then.
    Late,
    InFlight,
    Ended,
    Unsent(Error),
}

/// The specs a controller pushes over a link, for its holder ([`Link::spec_pushes`]).
#[derive(Debug)]
pub struct SpecPushes {
    last: watch::Receiver<Option<(u64, Arc<SpecPush>)>>,
}

impl SpecPushes {
    /// Waits for an unread push and returns the latest; `None` once no push can come.
    pub async fn next(&mut self) -> Option<Arc<SpecPush>> {
        self.next_in_session().await.map(|(_, push)| push)
    }

    pub(super) async fn next_in_session(&mut self) -> Option<(u64, Arc<SpecPush>)> {
        loop {
            self.last.changed().await.ok()?;
            if let Some(push) = self.last.borrow_and_update().clone() {
                return Some(push);
            }
        }
    }
}

impl Link {
    /// Readers wait without a bound, so the link's own keepalive ends a session gone silent.
    pub async fn connect(endpoint: Endpoint, gateway_id: &str) -> Result<Self, Error> {
        let link = Self::idle();
        link.redial(endpoint, gateway_id).await?;
        Ok(link)
    }

    pub(crate) fn idle() -> Self {
        Self {
            shared: Shared::new(),
        }
    }

    /// Names the circuit-breaker settings this host's workers run under, for the settings digest
    /// each later hello states.
    pub fn state_breaker_settings(&self, settings: CircuitBreakerConfig) {
        self.shared.state_breaker_settings(settings);
    }

    pub(crate) fn read_spec_from(&self, running: Arc<DigestInForce>) {
        self.shared.read_spec_from(running);
    }

    /// Opens the next session at `endpoint`, sending first the reports that waited, in order; an
    /// open one is let go ([`Error::Redialed`]) once the dial and `Leader` ask have answered.
    pub async fn redial(&self, endpoint: Endpoint, gateway_id: &str) -> Result<(), Error> {
        self.dial(endpoint, gateway_id, false).await
    }

    pub(crate) async fn dial(&self, ep: Endpoint, id: &str, mtls: bool) -> Result<(), Error> {
        let (endpoint, gateway_id) = (ep, id);
        let shared = &self.shared;
        // One open at a time: a later dial's hello leaves after an earlier one's welcome, so
        // the controller and the link keep the same session.
        let _dialing = shared.dialing().await;
        let endpoint = kept_alive(endpoint);
        let told = (!mtls).then_some(gateway_id);
        let (mut stub, floor, offered) = dial_leader(endpoint.connect(), told, ANSWER_WAIT).await?;
        let (report, reports) = mpsc::channel(FRAME_QUEUE);
        let (seat, floor) = shared.seat(stub.clone(), floor, report);
        let session = seat.session();
        let first = shared.hello(gateway_id, floor, offered);
        let frames = shared.session_frames(session, first, reports);
        let (controller, welcome, term, gateways) =
            Session::welcomed(&mut stub, frames, floor, ANSWER_WAIT)
                .await
                .inspect_err(|why| shared.refused(why))?;
        if mtls {
            super::require_mtls(&welcome, gateway_id)?;
        }
        // Kept now: a decide stream that fails to open starts no session.
        shared.welcomed(session, term, gateways, &welcome.hashing);
        let (request, queued) = mpsc::unbounded_channel();
        let requests = shared.decide_requests(session, queued);
        let (first, more) = tokio::try_join!(
            Decide::opened(&mut stub, requests, ANSWER_WAIT),
            open_extra_decides(&endpoint, told, &welcome, term, shared, session),
        )?;
        let mut decides = vec![(request, first)];
        let extra = more.map(|(extra, lanes)| {
            decides.extend(lanes);
            extra
        });
        match shared.start(session, welcome, term, controller, decides, extra) {
            Some(_) => Ok(()),
            None => Err(shared.unstarted(session)),
        }
    }

    /// The welcome of the open or last session; every field zero on a link never welcomed.
    pub fn welcome(&self) -> Arc<Welcome> {
        self.shared.welcome()
    }

    /// Read outside the lock the frame is queued under: a controller that predates the word issues
    /// both sides, and the answer is read for either shape.
    pub(crate) fn states_later(&self, later: bool) -> bool {
        later && self.shared.reads_demands()
    }

    /// Whether a session and its decide streams are open.
    pub fn stands(&self) -> bool {
        self.shared.stands()
    }

    /// The open session's non-zero sequence number, incremented on each dial; `None` while no
    /// session stands.
    pub fn session(&self) -> Option<u64> {
        self.shared.standing_session().map(|(session, _)| session)
    }

    /// Why the last session ended: the first cause, with its whole status (a clean end is an `OK`
    /// status naming the stream).
    pub fn ended(&self) -> Option<Arc<Error>> {
        self.shared.ended()
    }

    /// Waits for the end of the open session, or of one not yet welcomed; returns at once where
    /// there is neither.
    pub async fn closed(&self) {
        self.shared.closed().await;
    }

    pub(crate) fn session_end(&self) -> watch::Receiver<()> {
        self.shared.stopped()
    }

    /// The number of reports the link dropped at its queue's bound ([`Self::queue_frame`]).
    pub fn frames_dropped(&self) -> usize {
        self.shared.frames_dropped()
    }

    /// A reader of the specs the controller pushes, starting from the last push already read.
    pub fn spec_pushes(&self) -> SpecPushes {
        let mut last = self.shared.spec_pushes();
        if last.borrow().is_some() {
            last.mark_changed();
        }
        SpecPushes { last }
    }

    pub(crate) fn gateways(&self) -> watch::Receiver<u32> {
        self.shared.gateways()
    }

    #[inline]
    pub(crate) fn hashing_block_size(&self, model: &str) -> Option<u32> {
        self.shared.hashing_block_size(model)
    }

    pub(crate) fn hashing(&self) -> Arc<ToldBlockSizes> {
        self.shared.hashing()
    }

    /// Answers the push of `generation`: accepted (every later hello states it) or refused. Sent
    /// on the open session only (the next hello states what the holder runs); a full queue ends it.
    /// After a redial, an earlier push's answer goes to the new session; `apply_pushes` drops it.
    pub fn spec_ack(&self, generation: u64, taken: Result<(), String>) {
        self.shared.spec_ack(None, generation, taken);
    }

    pub(super) fn spec_ack_in_session(
        &self,
        session: u64,
        generation: u64,
        taken: Result<(), String>,
    ) {
        self.shared.spec_ack(Some(session), generation, taken);
    }

    /// Opens a watch of the controller's workers in a stream of its own on the link's channel,
    /// within [`ANSWER_WAIT`].
    pub async fn watch_workers(&self, request: WatchWorkersRequest) -> Result<Watch, Error> {
        let mut stub = self.shared.watch_stub()?;
        Watch::open(&mut stub, request, ANSWER_WAIT).await
    }

    /// The highest term an answer carried.
    pub fn term_floor(&self) -> u64 {
        self.shared.term_floor()
    }

    /// The number of block hashes cut from the tails of queued asks to fit each in a frame.
    pub fn hashes_cut(&self) -> usize {
        self.shared.hashes_cut()
    }

    /// A taken answer's lease stands until its end is reported: a host that does not dispatch
    /// reports a release.
    pub async fn ask(
        &self,
        request: DecideRequest,
        budget: Duration,
    ) -> Result<(Decision, Option<EncodePlaced>), DecisionUnavailable> {
        self.ask_cut(request, 0, budget, &mut false)
            .await
            .map(|(decision, encode, _)| (decision, encode))
    }

    pub(crate) async fn ask_cut(
        &self,
        mut request: DecideRequest,
        left_out: usize,
        budget: Duration,
        queued: &mut bool,
    ) -> Result<(Decision, Option<EncodePlaced>, u64), DecisionUnavailable> {
        let cut = match fit(&mut request).and_then(|cut| in_range(&request).map(|()| cut)) {
            Ok(cut) => cut,
            Err(_) if !self.stands() => return Err(DecisionUnavailable::Ended),
            Err(error) => return Err(DecisionUnavailable::Unsent(error)),
        };
        let deadline = Instant::now().checked_add(budget);
        let pending = self.shared.begin(request, deadline, cut + left_out)?;
        let session = pending.session;
        *queued = true;
        if budget.is_zero() {
            return Err(DecisionUnavailable::Late);
        }
        match pending.wait().await? {
            Answer::Decision(decision, encode) => Ok((decision, encode, session)),
            Answer::Busy(busy) => Err(DecisionUnavailable::Busy(busy)),
        }
    }

    pub(crate) async fn ask_keeping(
        &self,
        mut request: DecideRequest,
        left_out: usize,
        (budget, keep): (Duration, Duration),
        kept: &mut Option<Kept>,
        queued: &mut bool,
    ) -> Result<(Decision, Option<EncodePlaced>, u64), DecisionUnavailable> {
        let cut = match fit(&mut request).and_then(|cut| in_range(&request).map(|()| cut)) {
            Ok(cut) => cut,
            Err(_) if !self.stands() => return Err(DecisionUnavailable::Ended),
            Err(error) => return Err(DecisionUnavailable::Unsent(error)),
        };
        let now = Instant::now();
        let (registered, cut) = (now.checked_add(keep), cut + left_out);
        let mut pending = self.shared.begin_kept(request, registered, cut)?;
        let session = pending.session;
        *queued = true;
        let answer = pending.answered_by(now.checked_add(budget)).await;
        match answer {
            Ok(Ok(Answer::Decision(decision, encode))) => Ok((decision, encode, session)),
            Ok(Ok(Answer::Busy(busy))) => Err(DecisionUnavailable::Busy(busy)),
            Ok(Err(_)) => Err(DecisionUnavailable::Ended),
            Err(_) => {
                *kept = Some(Kept(pending));
                Err(DecisionUnavailable::Late)
            }
        }
    }

    /// A full queue ends the session, losing its queue but not this report. A veto frame queued
    /// here is lifted by the next hello: use [`Self::veto`].
    pub fn queue_frame(&self, frame: gateway_frame::Frame) {
        self.shared.report(frame, false);
    }

    pub(crate) fn tell(&self, frame: gateway_frame::Frame) {
        self.shared.tell(frame);
    }

    pub(crate) fn waits_put_out(&self, lease: u64) -> Option<Arc<Mark>> {
        self.shared.waits_put_out(lease)
    }

    /// The controller counts a veto from its frame's arrival and keeps none on a worker it has no
    /// row for: re-send the veto when the watch shows that worker.
    pub fn veto(
        &self,
        worker: WorkerId,
        kind: gateway_veto::Kind,
        duration: Duration,
    ) -> Result<(), VetoRefused> {
        self.shared.veto(worker, kind, duration, None)
    }

    /// Turns breaker vetoes on, for every clone and for good.
    pub fn say_breaker_vetoes(&self) {
        self.shared.say_breaker();
    }

    pub(crate) fn says_breaker_vetoes(&self) -> bool {
        self.shared.says_breaker()
    }

    pub(crate) fn veto_window(
        &self,
        worker: WorkerId,
        left: Duration,
        beside: &[WorkerId],
        session: u64,
    ) {
        let breaker = gateway_veto::Kind::Breaker;
        // A full table refuses it; the window's next passed-over target sends it again.
        let _ = self
            .shared
            .veto(worker, breaker, left, Some((beside, session)));
    }

    pub(crate) fn vetoed(&self, worker: WorkerId) -> bool {
        self.shared.vetoed(worker)
    }

    pub(crate) fn gateway(&self) -> Option<GatewayId> {
        self.shared.gateway()
    }

    pub(crate) fn standing_session(&self) -> Option<(u64, Option<GatewayId>)> {
        self.shared.standing_session()
    }

    pub(crate) fn breaker_vetoes(&self) -> Vec<WorkerId> {
        self.shared.breaker_vetoes()
    }

    pub(crate) fn file_waiter(&self, id: u64, waiter: &Arc<Waiter>) {
        self.shared.file_waiter(id, waiter);
    }

    pub(crate) fn file_waiter_for_credit(&self, id: u64, waiter: &Arc<Waiter>) {
        self.shared.file_waiter_for_credit(id, waiter);
    }

    pub(crate) fn lets_go(&self, id: u64) {
        self.shared.lets_go(id);
    }

    /// [`Self::lets_go`] and queues `frame` under one lock, ahead of any late answer for `id`.
    pub(crate) fn lets_go_with(&self, id: u64, frame: gateway_frame::Frame) {
        self.shared.lets_go_with(id, Some(frame));
    }

    #[cfg(test)]
    pub(crate) fn on_after_lets_go(hook: impl FnOnce(u64) + 'static) -> session::test_hook::Clear {
        session::test_hook::on_after_lets_go(hook)
    }

    pub(crate) fn forgets(&self, id: u64) {
        self.shared.forgets(id);
    }

    pub(crate) fn key_row(&self, left: Option<WorkerId>, laid: Option<(WorkerId, u64)>) {
        let left = left.map(|left| left.0);
        let laid = laid.map(|(laid, key)| (laid.0, key));
        self.shared.key_row(left, laid);
    }

    pub(crate) fn key_rows(&self, rows: Vec<(WorkerId, u64)>) {
        let listed = rows.into_iter().map(|(row, key)| (row.0, key)).collect();
        self.shared.key_rows(listed);
    }

    pub(crate) fn waited_on(&self, id: u64) -> bool {
        self.shared.waited_on(id)
    }

    pub(crate) fn release_late(&self, decision: Decision) {
        self.shared.release(decision);
    }
}

fn in_range(request: &DecideRequest) -> Result<(), Error> {
    let checked = frame_ranges::asked_decode(request.decode_of).and_then(|decode_of| {
        let phase = match &request.facts {
            Some(facts) => frame_ranges::ranges(facts)?.0,
            None => Phase::Single,
        };
        frame_ranges::asked_ticket(request.ticket, decode_of)?;
        frame_ranges::stated_items(request.encode.as_ref(), phase, decode_of)?;
        if let Some(stated) = &request.demands {
            frame_ranges::stated_demands(stated)?;
        }
        frame_ranges::named_profile(&request.named_profile)
    });
    match checked {
        Ok(()) => Ok(()),
        Err(Refusal::OutOfRange(field)) => Err(Error::OutOfRange(field)),
    }
}

fn states_demand(request: &DecideRequest) -> bool {
    request
        .demands
        .is_some_and(|demands| demands != Demands::default())
}

#[derive(Debug)]
struct State {
    floor: u64,
    open: Option<Open>,
    seated: Option<Open>,
    ended: Option<Arc<Error>>,
    cut: usize,
    session: u64,
    welcome: Arc<Welcome>,
    stopped: watch::Receiver<()>,
    line: VecDeque<(Instant, gateway_frame::Frame, bool)>,
    dropped: usize,
    generation: u64,
    refused: bool,
    running: Option<Arc<DigestInForce>>,
    breaker: Option<CircuitBreakerConfig>,
    vetoes: FxHashMap<(WorkerId, gateway_veto::Kind), Instant>,
    unanswered: Unanswered,
    leases: FxHashMap<u64, Held>,
    decodes: FxHashMap<u64, Decode>,
    pins: Pins,
    paged: bool,
    unpaged: bool,
    tickets: FxHashMap<u64, Filed>,
    unfiled: VecDeque<(u64, Instant)>,
    unfiled_until: Option<Instant>,
    turned: Vec<(u64, Instant)>,
    gone: VecDeque<u64>,
    roomless: BTreeSet<u64>,
}

/// Waiters marked under `Shared::state`, notified on drop or [`Self::flush`]: made before the
/// guard, so the lock is released first.
#[derive(Debug, Default)]
pub(super) struct Wakes {
    one: Option<Arc<Waiter>>,
    many: Vec<Arc<Waiter>>,
}

impl Wakes {
    fn mark(&mut self, waiter: &Arc<Waiter>) -> bool {
        if !waiter.mark_turned() {
            return false;
        }
        let waiter = Arc::clone(waiter);
        if self.one.is_none() {
            self.one = Some(waiter);
        } else {
            self.many.push(waiter);
        }
        true
    }

    pub(super) fn notify_if(turned: bool, waiter: &Waiter) {
        if turned {
            if panicking() {
                contained(|| waiter.notify());
            } else {
                waiter.notify();
            }
        }
    }

    #[inline(always)]
    pub(super) fn flush(&mut self) -> Option<Box<dyn Any + Send>> {
        if self.one.is_some() {
            self.flush_cold()
        } else {
            None
        }
    }

    #[cold]
    fn flush_cold(&mut self) -> Option<Box<dyn Any + Send>> {
        let one = self.one.take()?;
        let many = mem::take(&mut self.many);
        let mut first = None;
        for waiter in once(one).chain(many) {
            catching(&mut first, || waiter.notify());
        }
        first
    }

    #[cold]
    fn notify_cold(&mut self) {
        if let Some(panic) = self.flush_cold() {
            resume_unwind(panic);
        }
    }
}

impl Drop for Wakes {
    #[inline(always)]
    fn drop(&mut self) {
        if self.one.is_some() {
            self.notify_cold();
        }
    }
}

#[derive(Debug)]
struct Filed {
    waiter: Arc<Waiter>,
    turned: bool,
}

impl State {
    fn gateway(&self) -> Option<GatewayId> {
        let by = self.welcome.principal.as_ref();
        let subject = by.map(|by| by.subject.as_str());
        subject
            .filter(|subject| !subject.is_empty())
            .map(gateway_id)
    }

    fn vetoed(&self, worker: WorkerId, now: Instant) -> bool {
        let in_force = |kind: &gateway_veto::Kind| {
            let end = self.vetoes.get(&(worker, *kind));
            end.is_some_and(|end| *end > now)
        };
        VETO_KINDS.iter().any(in_force)
    }

    fn observe(&mut self, term: u64) -> Option<&mut Open> {
        let open = self.open.as_mut()?;
        if term < self.floor {
            return None;
        }
        self.floor = term;
        Some(open)
    }

    /// Returns `false` where [`TURNS`] are kept already: the reader then ends the session.
    fn turn(&mut self, id: u64, now: Instant, wakes: &mut Wakes) -> bool {
        if let Some(filed) = self.tickets.get_mut(&id) {
            filed.turned |= !wakes.mark(&filed.waiter);
            return true;
        }
        if self.gone.contains(&id) {
            return true;
        }
        let fresh =
            |(_, came): &(u64, Instant)| now.saturating_duration_since(*came) < DISPATCH_TTL;
        self.turned.retain(fresh);
        let room = self.turned.len() < TURNS;
        if room {
            self.turned.push((id, now));
        }
        room
    }

    /// Lowest ticket first, as a new leader holds no ticket until asked.
    fn asks_again(&mut self, wakes: &mut Wakes) {
        let mut tickets: Vec<_> = self.tickets.iter_mut().collect();
        tickets.sort_unstable_by_key(|(id, _)| **id);
        for (_, filed) in tickets {
            filed.turned |= !wakes.mark(&filed.waiter);
        }
        self.roomless.clear();
    }

    fn files(&mut self, id: u64, waiter: &Arc<Waiter>) -> bool {
        let early = self.turned.iter().position(|(turn, _)| *turn == id);
        if let Some(early) = early {
            self.turned.swap_remove(early);
        }
        let filed = Filed {
            waiter: Arc::clone(waiter),
            turned: false,
        };
        let before = self.tickets.insert(id, filed);
        (early.is_some() || before.is_some_and(|before| before.turned)) && waiter.mark_turned()
    }

    fn has_room(&mut self, wakes: &mut Wakes) {
        let mut room = self.open.as_ref().map_or(0, Open::total_credit);
        while room > 0 {
            let Some(id) = self.roomless.pop_first() else {
                return;
            };
            let mark = |filed: &Filed| wakes.mark(&filed.waiter);
            room -= u32::from(self.tickets.get(&id).is_some_and(mark));
        }
    }

    /// An asker was handed a queue under the ticket `id`: until `until`, a filed waiter or its
    /// letting go, no hello says it states all, which would have the controller drop the ticket.
    fn answered(&mut self, id: u64, until: Instant, now: Instant) {
        while self.unfiled.front().is_some_and(|(_, end)| *end <= now) {
            self.unfiled.pop_front();
        }
        if self.tickets.contains_key(&id) {
            return;
        }
        if self.unfiled.len() == TURNS {
            let oldest = self.unfiled.pop_front().map(|(_, end)| end);
            self.unfiled_until = self.unfiled_until.max(oldest);
        }
        self.unfiled.push_back((id, until));
    }

    /// Takes the open session's queues and waiters for the caller to drop outside the lock.
    fn close(&mut self, current: &AtomicU64, why: Error) -> Option<Open> {
        self.open.as_ref()?;
        current.store(0, Ordering::Release);
        let mut open = self.open.take()?;
        #[cfg(test)]
        tests::run_at_the_close();
        self.hand_back(open.unread.as_mut());
        self.refused(&why);
        self.ended = Some(Arc::new(why));
        for (id, waiting) in &open.pending {
            if !waiting.answered {
                self.unanswered.keep(id);
            }
        }
        Some(open)
    }

    fn wait(&mut self, frame: gateway_frame::Frame, single: bool) {
        self.make_room();
        if let Some(wait) = ended(&frame).and_then(|(lease, _)| self.wait_of(lease)) {
            wait.ended();
        }
        self.line.push_back((Instant::now(), frame, single));
    }

    fn make_room(&mut self) {
        if self.line.len() == LINE {
            let dropped = self.line.pop_front();
            self.left(dropped.as_ref().and_then(|(_, frame, _)| ended(frame)));
            self.dropped += 1;
        }
        debug_assert!(
            self.line.len() < LINE,
            "the report line holds at most LINE reports"
        );
    }

    /// Every send to a queue holds the lock, so none is half made here.
    fn hand_back(&mut self, unread: Option<&mut mpsc::Receiver<Queued>>) {
        let Some(unread) = unread else {
            return;
        };
        while let Ok((frame, made)) = unread.try_recv() {
            if let Some(made) = made {
                self.make_room();
                self.line.push_back((made, frame, true));
            }
        }
    }

    fn current(&mut self, session: u64) -> Option<&mut Open> {
        if self.session != session {
            return None;
        }
        self.open.as_mut().or(self.seated.as_mut())
    }

    fn enter(&mut self, lease: u64, own: Option<Held>, decode: Option<Held>) {
        let Some(own) = own else {
            if let (Some(called), Some(pair_decode)) = (decode, self.decodes.get_mut(&lease)) {
                pair_decode.called(called);
            }
            return;
        };
        self.leases.insert(lease, own);
        if let Some(side) = decode {
            self.decodes.insert(lease, Decode::of(side));
        }
    }

    fn waits(&mut self, lease: u64) -> Option<Arc<Mark>> {
        let own = self.leases.get_mut(&lease).map(Held::waits);
        if self.decodes.is_empty() {
            return own;
        }
        match self.decodes.get_mut(&lease) {
            Some(decode) => Some(decode.waits_as(own)),
            None => own,
        }
    }

    fn wait_of(&self, lease: u64) -> Option<Arc<Mark>> {
        let own = self.leases.get(&lease).and_then(Held::wait);
        own.or_else(|| {
            let decode = self.decodes.get(&lease)?;
            decode.wait()
        })
    }

    fn left(&mut self, ended: Option<(u64, Side)>) {
        let Some((lease, side)) = ended else {
            return;
        };
        let mut wait = None;
        match side {
            Side::Single | Side::Prefill | Side::Unspecified => {
                wait = self.leases.remove(&lease).as_ref().and_then(Held::wait);
            }
            Side::Decode | Side::Encode => {
                if let Entry::Occupied(own) = self.leases.entry(lease) {
                    if own.get().single() {
                        wait = own.remove().wait();
                    }
                }
            }
        }
        if !self.decodes.is_empty() {
            wait = self.decode_left(lease, side).or(wait);
        }
        if let Some(wait) = wait.filter(|_| self.wait_of(lease).is_none()) {
            wait.ended();
        }
    }

    fn decode_left(&mut self, lease: u64, side: Side) -> Option<Arc<Mark>> {
        match side {
            Side::Decode | Side::Unspecified => {
                let decode = self.decodes.remove(&lease)?;
                decode.wait()
            }
            Side::Prefill => {
                if let Entry::Occupied(mut decode) = self.decodes.entry(lease) {
                    if !decode.get_mut().stays_behind_its_prefill() {
                        decode.remove();
                    }
                }
                None
            }
            Side::Single | Side::Encode => None,
        }
    }

    fn refused(&mut self, why: &Error) {
        let Error::Status(status) = why else {
            return;
        };
        let named = matches!(status.code(), Code::Unimplemented | Code::InvalidArgument)
            && status.message().starts_with(PAGE_NAMED);
        self.unpaged |= self.paged && named;
    }

    /// It lists nothing rather than a list cut short, which would have the controller free the
    /// sides left out; it states all only with no ticket filed or handed out.
    fn listed(&mut self, offered: u32, now: Instant) -> (Vec<Held>, Vec<Pin>, bool) {
        self.leases.retain(|_, held| !held.lapsed(now));
        let own = &self.leases;
        self.decodes
            .retain(|lease, decode| own.contains_key(lease) || !decode.lapsed(now));
        let sides = u32::try_from(self.leases.len() + self.decodes.len()).unwrap_or(u32::MAX);
        let read = offered >= PAGED_FROM && !self.unpaged;
        if read && sides > HELLO_LEASES {
            warn!(sides, "a hello lists no lease: the link holds too many");
        }
        let whole = read && sides <= HELLO_LEASES;
        let (mut leases, mut pins) = (Vec::new(), Vec::new());
        if whole {
            let decodes = self.decodes.values().map(Decode::listed);
            leases = self.leases.values().cloned().chain(decodes).collect();
            pins = self.pins.listed(now);
        }
        self.paged = !(leases.is_empty() && pins.is_empty());
        self.unfiled.retain(|(_, end)| *end > now);
        self.unfiled_until = self.unfiled_until.filter(|end| *end > now);
        let none_unfiled = self.unfiled.is_empty() && self.unfiled_until.is_none();
        let no_ticket = self.tickets.is_empty() && none_unfiled;
        (leases, pins, whole && no_ticket)
    }
}

#[derive(Debug)]
struct DecideLane {
    // Every queued request has spent credit, so the queue needs no bound of its own.
    requests: mpsc::UnboundedSender<DecideRequest>,
    credit: u32,
}

#[derive(Debug)]
struct Open {
    stub: Stub,
    extra_stub: Option<Stub>,
    reports: mpsc::Sender<Queued>,
    // `None` until the stream is made and after it is dropped; declared after `reports` so dropping
    // an `Open` closes the queue first, waking the stream to end.
    unread: Option<mpsc::Receiver<Queued>>,
    lanes: Vec<DecideLane>,
    pending: FxHashMap<Id, Waiting>,
    // Dropped with the queues to wake all stream readers.
    _stop: watch::Sender<()>,
}

impl Open {
    fn total_credit(&self) -> u32 {
        self.lanes
            .iter()
            .fold(0u32, |sum, lane| sum.saturating_add(lane.credit))
    }

    fn pick_lane(&self, print: u64) -> Option<usize> {
        let count = self.lanes.len();
        let home = lane_of(print, count);
        (0..count)
            .map(|offset| (home + offset) % count)
            .find(|&idx| self.lanes[idx].credit > 0)
    }

    /// Drops each waking handle under its own catch, containing secondary or unwinding panics and
    /// resuming the first. A waker panic still stops Tokio from waking later slots on the same
    /// `watch`, so containment prevents an abort rather than waking every waiter.
    pub(super) fn drop_contained(self) {
        let Self {
            stub,
            extra_stub,
            reports,
            unread,
            lanes,
            pending,
            _stop: stop,
        } = self;
        let mut first = None;
        catching(&mut first, move || drop(stub));
        catching(&mut first, move || drop(extra_stub));
        catching(&mut first, move || drop(reports));
        catching(&mut first, move || drop(unread));
        for lane in lanes {
            catching(&mut first, move || drop(lane));
        }
        for (_, waiting) in pending {
            catching(&mut first, move || drop(waiting));
        }
        catching(&mut first, move || drop(stop));
        if let Some(panic) = first {
            resume_unwind(panic);
        }
    }
}

/// Keeps the first panic of `f` in `first`; contains the rest, and every panic while unwinding.
fn catching(first: &mut Option<Box<dyn Any + Send>>, f: impl FnOnce()) {
    if panicking() || first.is_some() {
        contained(f);
    } else {
        *first = catch_unwind(AssertUnwindSafe(f)).err();
    }
}

#[derive(Debug)]
struct Waiting {
    deadline: Option<Instant>,
    answer: Option<oneshot::Sender<Answer>>,
    answered: bool,
}

impl Waiting {
    fn take(&mut self) -> Option<oneshot::Sender<Answer>> {
        self.answered = true;
        if self.deadline.is_some_and(|at| Instant::now() >= at) {
            return None;
        }
        self.answer.take()
    }

    fn left(&self) -> bool {
        !self.answered && self.answer.is_none()
    }
}

/// Dropped before its answer, it keeps the id taken until the answer comes, whose leases are
/// then released as late.
#[derive(Debug)]
pub(crate) struct Kept(Pending<Arc<Shared>>);

impl Kept {
    pub(crate) fn wait_at_most(&mut self, left: Duration) {
        self.0.wait_at_most(left);
    }

    pub(crate) async fn wait(
        self,
    ) -> Result<(Decision, Option<EncodePlaced>, u64), DecisionUnavailable> {
        let session = self.0.session;
        match self.0.wait().await? {
            Answer::Decision(decision, encode) => Ok((decision, encode, session)),
            Answer::Busy(busy) => Err(DecisionUnavailable::Busy(busy)),
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/service/client/link/tests.rs"]
pub(super) mod tests;
