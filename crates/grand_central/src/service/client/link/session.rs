//! What the handles of one link share, and the session the link runs on it.

use std::{
    any::Any,
    collections::{BTreeSet, VecDeque},
    mem,
    ops::Deref,
    panic::{catch_unwind, resume_unwind, AssertUnwindSafe},
    pin::{pin, Pin},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Weak,
    },
    task::{ready, Context, Poll},
    time::Duration,
};

use parking_lot::{Mutex, MutexGuard};
use prost::{length_delimiter_len, Message as _};
use rustc_hash::FxHashMap;
use smg_worker::health::circuit_breaker::CircuitBreakerConfig;
use tokio::{
    sync::{mpsc, oneshot, watch, Mutex as AsyncMutex, MutexGuard as AsyncMutexGuard},
    task::JoinHandle,
    time::{error::Elapsed, sleep, timeout_at, Instant},
};
use tokio_stream::{iter, wrappers::UnboundedReceiverStream, Stream, StreamExt};
use tonic::Status;
use tracing::warn;

use super::{
    catching,
    records::{ended, Held, Id, Keys, Pins, Unanswered},
    states_demand, DecisionUnavailable, Delivered, Marks, Open, Provisional, Queued, State,
    Waiting, Wakes, DECIDE_ENDED, ENTRY_MAX, LINE, PAGE_LEASES, PAGE_PINS, SESSION_ENDED,
    TICKET_KEPT, WINDOW_GRAIN,
};
use crate::{
    engine::{
        framework::{admission::put_out::Mark, contained, release},
        in_process::{
            overlap::{ModelBlockSizes, ToldBlockSizes},
            DigestInForce, Waiter,
        },
        view::{fingerprint, WorkerId},
    },
    service::{
        client::{
            fit, hello, numbered, reads_demands, reads_names, Answer, Error, Stub, VetoRefused,
        },
        proto::{
            busy, completed, controller_frame, decide_answer, decision, gateway_frame,
            gateway_veto, released, ControllerFrame, DecideAnswer, DecideRequest, Decision,
            GatewayFrame, GatewayVeto, HashKind, HelloPage, ModelHashing, Released, Side, SpecAck,
            SpecPush, VetoAssertion, Welcome,
        },
        protocol::{
            frame_ranges::{MAX_FRAME, VETOES_MAX},
            settings_digest, SpecState,
        },
    },
    store::GatewayId,
    tracking::lease::LeaseId,
};

#[derive(Debug)]
pub(super) struct Shared {
    state: Mutex<State>,
    // Active session id (`open` or `seated`), else 0; shared with `State::current_session` and read unlocked.
    current_session: Arc<AtomicU64>,
    dialing: AsyncMutex<()>,
    spec: watch::Sender<Option<(u64, Arc<SpecPush>)>>,
    // Mirrors `State::gateways` outside the state lock (`Self::publish_gateways`).
    gateways: watch::Sender<u32>,
    hashing: Arc<ToldBlockSizes>,
    // Whether the host turned the saying of its breaker vetoes on
    // (`Link::say_breaker_vetoes`). It is never turned off.
    says_breaker: AtomicBool,
    pub(super) keys: Mutex<Keys>,
}

#[derive(Debug)]
pub(super) struct SessionPlace<'a> {
    shared: &'a Shared,
    session: u64,
}

impl SessionPlace<'_> {
    pub(super) fn session(&self) -> u64 {
        self.session
    }
}

impl Drop for SessionPlace<'_> {
    fn drop(&mut self) {
        self.shared.unseat(self.session);
    }
}

struct Unread {
    shared: Weak<Shared>,
    session: u64,
    seq: u64,
}

impl Stream for Unread {
    type Item = GatewayFrame;

    fn poll_next(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Option<GatewayFrame>> {
        let this = self.get_mut();
        let Some(shared) = this.shared.upgrade() else {
            return Poll::Ready(None);
        };
        let mut state = shared.state.lock();
        let floor = state.floor;
        let Some(queue) = state
            .current(this.session)
            .and_then(|open| open.unread.as_mut())
        else {
            return Poll::Ready(None);
        };
        let Some((frame, _)) = ready!(queue.poll_recv(context)) else {
            return Poll::Ready(None);
        };
        this.seq += 1;
        Poll::Ready(Some(numbered(this.seq, floor, frame)))
    }
}

impl Drop for Unread {
    fn drop(&mut self) {
        let Some(shared) = self.shared.upgrade() else {
            return;
        };
        let mut retired = Marks::default();
        let mut state = shared.state.lock();
        let mut unread = state
            .current(self.session)
            .and_then(|open| open.unread.take());
        state.hand_back(unread.as_mut(), &mut retired);
        drop(state);
        let mut first = None;
        retired.drop_into(&mut first);
        catching(&mut first, move || drop(unread));
        if let Some(panic) = first {
            resume_unwind(panic);
        }
    }
}

fn micros(length: Duration) -> u32 {
    u32::try_from(length.as_micros()).unwrap_or(u32::MAX)
}

fn queued_under(decision: &Decision) -> Option<(u64, Duration)> {
    match &decision.outcome {
        Some(decision::Outcome::Queue(queue))
            if queue.ticket != 0 && queue.ticket & LeaseId::OWN == 0 =>
        {
            let wait = Duration::from_micros(queue.max_wait_micros.into());
            Some((queue.ticket, wait))
        }
        _ => None,
    }
}

/// A completion that waited past the grace period goes as an expired release: the controller reads
/// no outcome as one of the instant it arrives.
fn waited(frame: gateway_frame::Frame, late: bool) -> gateway_frame::Frame {
    match frame {
        gateway_frame::Frame::Completed(completed) if late => {
            gateway_frame::Frame::Released(Released {
                what: Some(released::What::LeaseId(completed.lease_id)),
                reason: released::Reason::Expired.into(),
                side: completed.side,
            })
        }
        frame => frame,
    }
}

fn hashing_of(hashing: &[ModelHashing]) -> Option<Arc<ModelBlockSizes>> {
    #[cfg(test)]
    super::tests::run_at_the_making();
    let mut map = FxHashMap::default();
    for entry in hashing {
        if entry.model.is_empty() || entry.block_size == 0 {
            continue;
        }
        if !matches!(
            HashKind::try_from(entry.kind),
            Ok(HashKind::Unspecified | HashKind::Token)
        ) {
            continue;
        }
        map.insert(Box::<str>::from(entry.model.as_str()), entry.block_size);
    }
    (!map.is_empty()).then(|| Arc::new(map))
}

impl Shared {
    /// A link's state ahead of its first session.
    pub(super) fn new() -> Arc<Self> {
        // No session is seated: who waits for one's end returns at once.
        let (_, stopped) = watch::channel(());
        let current_session = Arc::new(AtomicU64::new(0));
        Arc::new(Self {
            state: Mutex::new(State {
                floor: 0,
                open: None,
                seated: None,
                ended: None,
                cut: 0,
                session: 0,
                current_session: Arc::clone(&current_session),
                welcome: Arc::default(),
                gateways: 0,
                spec: None,
                stopped,
                line: VecDeque::new(),
                dropped: 0,
                generation: 0,
                refused: false,
                running: None,
                breaker: None,
                vetoes: FxHashMap::default(),
                unanswered: Unanswered::default(),
                leases: FxHashMap::default(),
                decodes: FxHashMap::default(),
                decode_calls: 0,
                pins: Pins::default(),
                paged: false,
                unpaged: false,
                tickets: FxHashMap::default(),
                unfiled: VecDeque::new(),
                unfiled_ids: FxHashMap::default(),
                unfiled_seq: 0,
                unfiled_until: None,
                turned: FxHashMap::default(),
                gone: VecDeque::new(),
                gone_ids: FxHashMap::default(),
                gone_seq: 0,
                roomless: BTreeSet::new(),
                prev_windows: VecDeque::new(),
                lost_tickets: VecDeque::new(),
                hello_clears_tickets: false,
            }),
            current_session,
            dialing: AsyncMutex::new(()),
            spec: watch::Sender::new(None),
            gateways: watch::Sender::new(0),
            hashing: Arc::default(),
            says_breaker: AtomicBool::new(false),
            keys: Mutex::default(),
        })
    }

    #[cfg(test)]
    pub(super) fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock()
    }

    pub(super) fn state_breaker_settings(&self, settings: CircuitBreakerConfig) {
        self.state.lock().breaker = Some(settings);
    }

    pub(super) fn read_spec_from(&self, running: Arc<DigestInForce>) {
        self.state.lock().running = Some(running);
    }

    pub(super) fn refused(&self, why: &Error) {
        self.state.lock().refused(why);
    }

    pub(super) async fn dialing(&self) -> AsyncMutexGuard<'_, ()> {
        self.dialing.lock().await
    }

    pub(super) fn spec_pushes(&self) -> watch::Receiver<Option<(u64, Arc<SpecPush>)>> {
        self.spec.subscribe()
    }

    pub(super) fn gateways(&self) -> watch::Receiver<u32> {
        self.gateways.subscribe()
    }

    #[inline]
    pub(super) fn hashing_block_size(&self, model: &str) -> Option<u32> {
        self.hashing.get(model)
    }

    pub(super) fn hashing(&self) -> Arc<ToldBlockSizes> {
        Arc::clone(&self.hashing)
    }

    /// Mirrors `State::gateways` to watchers once `Shared::state` is released. `State` is read
    /// under the watch's write lock, so the last publisher stores the latest count. Lock order:
    /// watch, then `Shared::state`; never borrow `gateways` or `spec` while holding
    /// `Shared::state`.
    fn publish_gateways(&self) {
        self.gateways.send_if_modified(|last| {
            let current = self.state.lock().gateways;
            mem::replace(last, current) != current
        });
    }

    /// Mirrors `origin` to `self.spec` watchers once `Shared::state` is released, skipping if a
    /// newer push has already superseded `origin` in `State::spec`. Callers publish `gateways`
    /// first so readers never observe `origin` with a stale count. Lock order: watch, then
    /// `Shared::state`; never borrow `gateways` or `spec` while holding `Shared::state`.
    fn publish_spec(&self, origin: &Arc<SpecPush>) {
        let mut before = None;
        self.spec.send_if_modified(|last| {
            if last.as_ref().is_some_and(|(_, p)| Arc::ptr_eq(p, origin)) {
                return false;
            }
            let state = self.state.lock();
            let Some((session, current)) = state
                .spec
                .as_ref()
                .filter(|(_, current)| Arc::ptr_eq(current, origin))
            else {
                return false;
            };
            let current = (*session, Arc::clone(current));
            drop(state);
            before = last.replace(current);
            true
        });
        drop(before);
    }

    fn alone(&self, welcome: &Arc<Welcome>) {
        let mut state = self.state.lock();
        let alone = state.gateways == 0 && Arc::ptr_eq(&state.welcome, welcome);
        if alone {
            state.gateways = 1;
        }
        drop(state);
        if alone {
            self.publish_gateways();
            warn!(
                "no controller stated a count of gateways, and none has held a session with \
                 this gateway for a grace period: it takes the whole of each limit, as one \
                 host alone"
            );
        }
    }

    fn awaits_alone(&self, welcome: &Arc<Welcome>) -> bool {
        let state = self.state.lock();
        Arc::ptr_eq(&state.welcome, welcome) && state.gateways == 0
    }

    async fn sleep_alone(shared: Weak<Self>, welcome: Arc<Welcome>) {
        sleep(Duration::from_millis(u64::from(welcome.grace_period_ms))).await;
        if let Some(shared) = shared.upgrade() {
            shared.alone(&welcome);
        }
    }

    #[expect(
        clippy::disallowed_methods,
        reason = "the grace timer holds only a weak link and exits after grace_period_ms"
    )]
    fn schedule_alone(self: &Arc<Self>, welcome: Arc<Welcome>) {
        if self.awaits_alone(&welcome) {
            let shared = Arc::downgrade(self);
            drop(tokio::spawn(Self::sleep_alone(shared, welcome)));
        }
    }

    fn fail_on_panic(
        self: Arc<Self>,
        session: u64,
        welcome: Option<Arc<Welcome>>,
        panic: Box<dyn Any + Send>,
    ) -> ! {
        contained(|| Self::end(self.state.lock(), session, Error::LinkEnded));
        if let Some(welcome) = welcome {
            contained(|| self.schedule_alone(welcome));
        }
        contained(move || drop(self));
        resume_unwind(panic);
    }

    pub(super) fn say_breaker(&self) {
        self.says_breaker.store(true, Ordering::Relaxed);
    }

    #[inline]
    #[must_use]
    pub(super) fn says_breaker(&self) -> bool {
        self.says_breaker.load(Ordering::Relaxed)
    }

    pub(super) fn key_row(&self, left: Option<u64>, laid: Option<(u64, u64)>) {
        self.keys.lock().row(left, laid);
    }

    pub(super) fn key_rows(&self, listed: FxHashMap<u64, u64>) {
        self.keys.lock().rows(listed);
    }

    fn session_is_current(current: &AtomicU64, session: u64) -> bool {
        session != 0 && current.load(Ordering::Acquire) == session
    }

    #[cfg(test)]
    pub(super) fn is_current_session(&self, session: u64) -> bool {
        Self::session_is_current(&self.current_session, session)
    }

    pub(super) fn seat(
        &self,
        stub: Stub,
        floor: u64,
        reports: mpsc::Sender<Queued>,
        requests: mpsc::UnboundedSender<DecideRequest>,
    ) -> (SessionPlace<'_>, u64) {
        let (stop, stopped) = watch::channel(());
        let mut state = self.state.lock();
        let before = (state.close(Error::Redialed), state.seated.take());
        if self.says_breaker.load(Ordering::Relaxed) {
            let breaker = gateway_veto::Kind::Breaker;
            state.vetoes.retain(|(_, kind), _| *kind != breaker);
        }
        state.floor = state.floor.max(floor);
        state.session += 1;
        state.stopped = stopped;
        state.hello_clears_tickets = false;
        let lane = super::DecideLane {
            requests,
            credit: 0,
        };
        state.seated = Some(Open {
            stub,
            extra_stub: None,
            reports,
            unread: None,
            lanes: vec![lane],
            pending: FxHashMap::default(),
            _stop: stop,
            retired: Marks::default(),
        });
        state.sync_current();
        let (session, floor) = (state.session, state.floor);
        drop(state);
        let seat = SessionPlace {
            shared: self,
            session,
        };
        Open::drop_pair(before);
        (seat, floor)
    }

    fn unseat(&self, session: u64) {
        let mut state = self.state.lock();
        let seated = if state.session == session {
            state.seated.take()
        } else {
            None
        };
        state.sync_current();
        drop(state);
        if let Some(seated) = seated {
            seated.drop_contained();
        }
    }

    pub(super) fn session_frames(
        self: &Arc<Self>,
        session: u64,
        first: Vec<GatewayFrame>,
        queued: mpsc::Receiver<Queued>,
    ) -> impl Stream<Item = GatewayFrame> + use<> {
        if let Some(seated) = self.state.lock().current(session) {
            seated.unread = Some(queued);
        }
        let queued = Unread {
            shared: Arc::downgrade(self),
            session,
            seq: first.last().map_or(0, |last| last.seq),
        };
        iter(first).chain(queued)
    }

    pub(super) fn decide_requests(
        &self,
        session: u64,
        queued: mpsc::UnboundedReceiver<DecideRequest>,
    ) -> impl Stream<Item = DecideRequest> + use<> {
        let current = Arc::clone(&self.current_session);
        UnboundedReceiverStream::new(queued).map_while(move |request| {
            Self::session_is_current(&current, session).then_some(request)
        })
    }

    /// The count and told block sizes are kept ahead of the decide stream's open: a controller
    /// that welcomes and then refuses that stream stated both all the same.
    pub(super) fn welcomed(
        &self,
        session: u64,
        term: u64,
        gateways: Option<u32>,
        hashing: &[ModelHashing],
    ) {
        let told = hashing_of(hashing);
        let mut state = self.state.lock();
        if state.session != session || term < state.floor {
            drop(state);
            drop(told);
            return;
        }
        state.floor = term;
        let moved = state.count(gateways.or(Some(1)));
        let alone = moved && gateways.is_none();
        let old_hashing = self.hashing.set(told);
        drop(state);
        // The replaced block sizes are freed outside the lock.
        drop(old_hashing);
        if moved {
            self.publish_gateways();
        }
        if alone {
            warn!(
                "the controller states no count of gateways: this gateway takes the whole of \
                 each limit, as one host alone"
            );
        }
    }

    pub(super) fn start(
        self: &Arc<Self>,
        session: u64,
        welcome: Welcome,
        term: u64,
        controller: impl Stream<Item = Result<ControllerFrame, Status>> + Send + 'static,
        decisions: impl Stream<Item = Result<DecideAnswer, Status>> + Send + 'static,
    ) -> Option<[JoinHandle<()>; 2]> {
        let mut wakes = Wakes::default();
        let mut retired = Marks::default();
        let (stopped, line, welcome) = {
            let mut state = self.state.lock();
            if state.session != session {
                return None;
            }
            let mut open = state.seated.take()?;
            let grace = Duration::from_millis(u64::from(state.welcome.grace_period_ms));
            let mut line = mem::take(&mut state.line);
            while let Some((made, frame, single)) = line.pop_front() {
                let late = made.elapsed() >= grace;
                let lease = ended(&frame);
                // The line is no longer than half the session's queue, so only a queue whose
                // stream is gone refuses. What it refuses waits for the next session with the rest.
                let queued = (waited(frame, late), single.then_some(made));
                if let Err(refused) = open.reports.try_send(queued) {
                    line.push_front((made, refused.into_inner().0, single));
                    state.line = mem::take(&mut line);
                    break;
                }
                state.left(lease, &mut retired);
            }
            if term >= state.floor {
                state.floor = term;
                open.lanes[0].credit = welcome.decide_window;
            }
            let welcome = Arc::new(welcome);
            state.unpaged = false;
            state.welcome = Arc::clone(&welcome);
            state.open = Some(open);
            state.sync_current();
            state.ended = None;
            state.retire_obsolete_turns(Instant::now());
            state.asks_again(&mut wakes);
            (state.stopped.clone(), line, welcome)
        };
        // The line's buffer is freed outside the lock.
        drop(line);
        let mut first = None;
        retired.drop_into(&mut first);
        // Notify before spawning readers; close and arm grace fallback if a waker panics.
        if let Some(panic) = wakes.flush() {
            if first.is_some() {
                release(panic);
            } else {
                first = Some(panic);
            }
        }
        if let Some(panic) = first {
            Arc::clone(self).fail_on_panic(session, Some(welcome), panic);
        }
        Some([
            self.reader(
                session,
                stopped.clone(),
                controller,
                Self::read_session,
                SESSION_ENDED,
                Some(welcome),
            ),
            self.reader(
                session,
                stopped,
                decisions,
                Self::read_decide,
                DECIDE_ENDED,
                None,
            ),
        ])
    }

    pub(super) fn attach_lanes<S: Stream<Item = Result<DecideAnswer, Status>> + Send + 'static>(
        self: &Arc<Self>,
        session: u64,
        extra_stub: Option<Stub>,
        decides: Vec<(mpsc::UnboundedSender<DecideRequest>, S)>,
    ) -> Vec<JoinHandle<()>> {
        let (senders, decisions): (Vec<_>, Vec<_>) = decides.into_iter().unzip();
        let mut wakes = Wakes::default();
        let attached = {
            let mut s = self.state.lock();
            let (ok, credit) = (s.session == session, s.welcome.decide_window);
            match s.open.as_mut().filter(|_| ok) {
                Some(open) => {
                    let base = open.lanes.len();
                    open.extra_stub = extra_stub;
                    let lane = |requests| super::DecideLane { requests, credit };
                    open.lanes.extend(senders.into_iter().map(lane));
                    s.has_room(&mut wakes);
                    Ok((base, s.stopped.clone()))
                }
                None => Err((extra_stub, senders)),
            }
        };
        let Ok((base, stopped)) = attached else {
            return Vec::new();
        };
        if let Some(panic) = wakes.flush() {
            Arc::clone(self).fail_on_panic(session, None, panic);
        }
        let spawn = |(i, st)| {
            let read = move |sh: &Self, ses, f| sh.read_decide_lane(ses, base + i, f);
            self.reader(session, stopped.clone(), st, read, DECIDE_ENDED, None)
        };
        decisions.into_iter().enumerate().map(spawn).collect()
    }

    #[expect(
        clippy::disallowed_methods,
        reason = "a dropped link or closed session wakes stopped, and the task holds only a weak link"
    )]
    pub(super) fn expand_decides(
        self: &Arc<Self>,
        session: u64,
        extra: usize,
        (ep, gw, cid, term): (tonic::transport::Endpoint, Option<String>, String, u64),
    ) {
        use crate::service::client;
        let (weak, mut stopped) = (Arc::downgrade(self), self.stopped());
        let current = Arc::clone(&self.current_session);
        let work = async move {
            let deadline = Instant::now() + client::ANSWER_WAIT;
            let left = || deadline.saturating_duration_since(Instant::now());
            let dial = async {
                let p = gw.as_deref().map(client::Principal::of).transpose()?;
                let p = p.unwrap_or(client::Principal(None));
                let ch = ep.connect().await.map_err(Error::Connect)?;
                let mut stub = client::GrandCentralClient::with_interceptor(ch, p);
                let l = client::ask_leader(&mut stub, left()).await?;
                if l.term > term {
                    if let Some(sh) = weak.upgrade() {
                        let mut s = sh.state.lock();
                        s.floor = s.floor.max(l.term);
                        Self::end(s, session, Error::NotLeader(l.address));
                    }
                    return Ok(None);
                }
                let same = cid.is_empty() || (l.is_leader && l.controller_id == cid);
                if l.term != term || !same {
                    return Err(Error::NotLeader(l.address));
                }
                Ok::<_, Error>(Some(stub))
            };
            let res = client::answered("the decide stream's open", left(), dial).await;
            let stub = match res.and_then(|r| r) {
                Ok(Some(stub)) => stub,
                Ok(None) => return,
                Err(why) => {
                    warn!(%why, "keeping one decide stream; extra decide connection failed");
                    return;
                }
            };
            let open = || {
                let (mut s, (req, q)) = (stub.clone(), mpsc::unbounded_channel());
                let cur = Arc::clone(&current);
                let ok = move |r| Self::session_is_current(&cur, session).then_some(r);
                let reqs = UnboundedReceiverStream::new(q).map_while(ok);
                async move { Ok((req, s.decide(reqs).await?.into_inner())) }
            };
            match super::open_decides(extra, left(), open).await {
                Ok(lanes) if !lanes.is_empty() => {
                    if let Some(sh) = weak.upgrade() {
                        drop(sh.attach_lanes(session, Some(stub), lanes));
                    }
                }
                Ok(_) => warn!("keeping one decide stream; controller capped extra decide streams"),
                Err(why) => warn!(%why, "keeping one decide stream; extra decide streams failed"),
            }
        };
        drop(tokio::spawn(async move {
            tokio::select! {
                biased;
                _ = stopped.changed() => {}
                () = work => {}
            }
        }));
    }

    pub(super) fn welcome(&self) -> Arc<Welcome> {
        Arc::clone(&self.state.lock().welcome)
    }

    pub(super) fn reads_demands(&self) -> bool {
        reads_demands(self.state.lock().welcome.protocol)
    }

    pub(super) fn ended(&self) -> Option<Arc<Error>> {
        self.state.lock().ended.clone()
    }

    pub(super) fn stopped(&self) -> watch::Receiver<()> {
        self.state.lock().stopped.clone()
    }

    pub(super) async fn closed(&self) {
        let _ = self.stopped().changed().await;
    }

    pub(super) fn frames_dropped(&self) -> usize {
        self.state.lock().dropped
    }

    pub(super) fn term_floor(&self) -> u64 {
        self.state.lock().floor
    }

    pub(super) fn hashes_cut(&self) -> usize {
        self.state.lock().cut
    }

    pub(super) fn watch_stub(&self) -> Result<Stub, Error> {
        let state = self.state.lock();
        let open = state.open.as_ref().ok_or(Error::LinkEnded)?;
        Ok(open.stub.clone())
    }

    pub(super) fn gateway(&self) -> Option<GatewayId> {
        self.state.lock().gateway()
    }

    pub(super) fn standing_session(&self) -> Option<(u64, Option<GatewayId>)> {
        let state = self.state.lock();
        let stands = state.open.is_some();
        stands.then(|| (state.session, state.gateway()))
    }

    pub(super) fn stands(&self) -> bool {
        self.state.lock().open.is_some()
    }

    /// The end that takes the queues writes why: a later end finds none, and its cause is dropped.
    pub(super) fn end(mut state: MutexGuard<'_, State>, session: u64, why: Error) {
        let open = if state.session == session {
            state.close(why)
        } else {
            None
        };
        drop(state);
        if let Some(open) = open {
            open.drop_contained();
        }
    }

    pub(super) fn hello(&self, gateway_id: &str, floor: u64, offered: u32) -> Vec<GatewayFrame> {
        let now = Instant::now();
        let mut retired = Marks::default();
        let (generation, settings, vetoes, (held, mut pins, states_all)) = {
            let mut state = self.state.lock();
            state.vetoes.retain(|_, end| *end > now);
            let vetoes = state
                .vetoes
                .iter()
                .map(|(&(worker, kind), end)| VetoAssertion {
                    worker_id: worker.0,
                    kind: kind.into(),
                    remaining_micros: micros(end.duration_since(now)),
                })
                .collect();
            let settings =
                state
                    .running
                    .as_ref()
                    .zip(state.breaker.as_ref())
                    .map(|(running, breaker)| {
                        // A host that refused a push runs its own spec, at generation 0 too.
                        let spec = if state.generation == 0 && !state.refused {
                            SpecState::Unapplied
                        } else {
                            SpecState::Running(running.get())
                        };
                        settings_digest(spec, breaker, &[])
                    });
            (
                state.generation,
                settings,
                vetoes,
                state.listed(offered, now, &mut retired),
            )
        };
        drop(retired);
        let mut first = hello(gateway_id, floor, generation, vetoes);
        if let Some(gateway_frame::Frame::Hello(hello_body)) = &mut first.frame {
            if let Some(settings) = settings {
                hello_body.settings_digest = settings;
            }
            hello_body.lease_count = u32::try_from(held.len()).unwrap_or(u32::MAX);
            hello_body.pin_count = u32::try_from(pins.len()).unwrap_or(u32::MAX);
            hello_body.resume = states_all;
            hello_body.reads_counts = true;
        }
        let mut pages = Vec::new();
        let (mut page, mut size) = (HelloPage::default(), 0);
        let keys = self.keys.lock();
        for (at, lease) in held.iter().enumerate() {
            let mut assertion = lease.asserted(now);
            assertion.worker_key = keys.of(assertion.worker_id);
            let body = assertion.encoded_len();
            size += 1 + length_delimiter_len(body) + body;
            page.leases.push(assertion);
            let whole = page.leases.len() == PAGE_LEASES || size + ENTRY_MAX > MAX_FRAME;
            if whole || at + 1 == held.len() {
                pages.push(mem::take(&mut page));
                size = 0;
            }
        }
        for pin in &mut pins {
            pin.worker_key = keys.of(pin.worker_id);
        }
        drop(keys);
        for listed in pins.chunks(PAGE_PINS) {
            pages.push(HelloPage {
                pins: listed.to_vec(),
                ..HelloPage::default()
            });
        }
        if let Some(last) = pages.last_mut() {
            last.last = true;
        }
        let mut seq = first.seq;
        let mut frames = vec![first];
        for page in pages {
            seq += 1;
            frames.push(numbered(seq, floor, gateway_frame::Frame::HelloPage(page)));
        }
        frames
    }

    pub(super) fn vetoed(&self, worker: WorkerId) -> bool {
        self.state.lock().vetoed(worker, Instant::now())
    }

    pub(super) fn breaker_vetoes(&self) -> Vec<WorkerId> {
        let now = Instant::now();
        let state = self.state.lock();
        let in_force = |(&(worker, kind), end): (&(WorkerId, gateway_veto::Kind), &Instant)| {
            (kind == gateway_veto::Kind::Breaker && *end > now).then_some(worker)
        };
        state.vetoes.iter().filter_map(in_force).collect()
    }

    pub(super) fn veto(
        &self,
        worker: WorkerId,
        kind: gateway_veto::Kind,
        duration: Duration,
        window: Option<(&[WorkerId], u64)>,
    ) -> Result<(), VetoRefused> {
        if kind == gateway_veto::Kind::Unspecified {
            return Err(VetoRefused::NoKind);
        }
        // Zero alone lifts: a shorter length than the field counts is said as the least it counts.
        let for_micros = if duration.is_zero() {
            0
        } else {
            micros(duration).max(1)
        };
        let key = (worker, kind);
        let now = Instant::now();
        let mut state = self.state.lock();
        if window.is_some_and(|(_, session)| state.open.is_none() || state.session != session) {
            return Ok(());
        }
        // The table first, a queue second: a hello built behind this lists the veto, and a session
        // seated ahead of it takes the frame.
        if for_micros == 0 {
            state.vetoes.remove(&key);
        } else {
            let end = now + Duration::from_micros(for_micros.into());
            let covers = |table_end: &Instant| *table_end + WINDOW_GRAIN >= end;
            if window.is_some() && state.vetoes.get(&key).is_some_and(covers) {
                return Ok(());
            }
            let vetoed = |row: &WorkerId| state.vetoed(*row, now);
            if window.is_some_and(|(beside, _)| beside.iter().any(vetoed)) {
                return Ok(());
            }
            if state.vetoes.len() >= VETOES_MAX && !state.vetoes.contains_key(&key) {
                state.vetoes.retain(|_, end| *end > now);
                if state.vetoes.len() >= VETOES_MAX {
                    return Err(VetoRefused::Full);
                }
            }
            state.vetoes.insert(key, end);
        }
        let frame = gateway_frame::Frame::Veto(GatewayVeto {
            worker_id: worker.0,
            kind: kind.into(),
            for_micros,
            clear: for_micros == 0,
        });
        // The seated session's queue leaves behind its hello, and keeps the line's room free for
        // the reports its start sends first.
        let (queue, spare) = match (state.open.as_ref(), state.seated.as_ref()) {
            (Some(open), _) => (&open.reports, 0),
            (None, Some(seated)) => (&seated.reports, LINE),
            (None, None) => return Ok(()),
        };
        let sent = if queue.capacity() > spare {
            queue.try_send((frame, None))
        } else {
            Err(mpsc::error::TrySendError::Full((frame, None)))
        };
        if !matches!(sent, Err(mpsc::error::TrySendError::Full(_))) {
            return Ok(());
        }
        let gone = (state.close(Error::FrameQueueFull), state.seated.take());
        state.sync_current();
        drop(state);
        Open::drop_pair(gone);
        Ok(())
    }

    pub(super) fn unstarted(&self, session: u64) -> Error {
        if self.state.lock().session == session {
            Error::FrameQueueFull
        } else {
            Error::Redialed
        }
    }

    pub(super) fn spec_ack(
        &self,
        session: Option<u64>,
        generation: u64,
        taken: Result<(), String>,
    ) {
        let mut state = self.state.lock();
        if taken.is_ok() {
            state.generation = generation;
        }
        state.refused = taken.is_err();
        if session.is_some_and(|origin| state.session != origin) {
            return;
        }
        let frame = gateway_frame::Frame::SpecAck(SpecAck {
            generation,
            accepted: taken.is_ok(),
            error: taken.err().unwrap_or_default(),
        });
        // An answer waits for no session: the next hello states what the holder runs.
        let Some(open) = state.open.as_ref() else {
            return;
        };
        if let Err(mpsc::error::TrySendError::Full(_)) = open.reports.try_send((frame, None)) {
            let full = state.close(Error::FrameQueueFull);
            drop(state);
            if let Some(open) = full {
                open.drop_contained();
            }
        }
    }

    pub(super) fn report(&self, frame: gateway_frame::Frame, single: bool) {
        let mut retired = Marks::default();
        Self::report_locked(self.state.lock(), frame, single, &mut retired);
    }

    fn report_locked(
        mut state: MutexGuard<'_, State>,
        mut frame: gateway_frame::Frame,
        single: bool,
        retired: &mut Marks,
    ) {
        if let gateway_frame::Frame::Completed(ended) = &mut frame {
            let cancelled = ended.class() == completed::Class::Cancelled;
            let wait = state.wait_of(ended.lease_id);
            if cancelled && wait.is_some_and(|wait| !wait.first_byte_went()) {
                ended.ttft_micros = 0;
            }
        }
        if let gateway_frame::Frame::Dispatched(sent) = &frame {
            let named = match sent.side() {
                Side::Decode => {
                    let decode = state.decodes.get_mut(&sent.lease_id);
                    decode.and_then(|decode| decode.dispatched(sent.target_index))
                }
                Side::Encode => None,
                _ => {
                    let held = state.leases.get_mut(&sent.lease_id);
                    held.and_then(|held| held.dispatched(sent.target_index))
                }
            };
            if let Some((key, target)) = named.filter(|(key, _)| *key != 0) {
                state.pins.sent(key, target, Instant::now());
            }
        }
        let lease = ended(&frame);
        let single = single
            || lease
                .and_then(|(lease, _)| state.leases.get(&lease))
                .is_some_and(Held::single);
        let Some(open) = state.open.as_ref() else {
            state.wait(frame, single, retired);
            return;
        };
        match open.reports.try_send((frame, single.then(Instant::now))) {
            Ok(()) => state.left(lease, retired),
            Err(mpsc::error::TrySendError::Full((frame, _))) => {
                let full = state.close(Error::FrameQueueFull);
                state.wait(frame, single, retired);
                drop(state);
                if let Some(open) = full {
                    open.drop_contained();
                }
            }
            Err(mpsc::error::TrySendError::Closed((frame, _))) => {
                state.wait(frame, single, retired);
            }
        }
    }

    pub(super) fn tell(&self, frame: gateway_frame::Frame) {
        let state = self.state.lock();
        let Some(open) = state.open.as_ref() else {
            return;
        };
        // The reports keep half of the queue: a tell takes none of it.
        let queue = &open.reports;
        if queue.capacity() > queue.max_capacity() / 2 {
            let _ = queue.try_send((frame, None));
        }
    }

    #[inline(always)]
    pub(super) fn begin(
        &self,
        request: DecideRequest,
        deadline: Option<Instant>,
        cut: usize,
    ) -> Result<Pending<&Self>, DecisionUnavailable> {
        let decode_of = request.decode_of;
        let (session, id, answer) = self.queued(request, deadline, cut)?;
        Ok(Pending {
            shared: self,
            session,
            id,
            decode_of,
            deadline,
            answer,
        })
    }

    #[inline(always)]
    pub(super) fn begin_kept(
        self: &Arc<Self>,
        request: DecideRequest,
        deadline: Option<Instant>,
        cut: usize,
    ) -> Result<Pending<Arc<Self>>, DecisionUnavailable> {
        let decode_of = request.decode_of;
        let (session, id, answer) = self.queued(request, deadline, cut)?;
        Ok(Pending {
            shared: Arc::clone(self),
            session,
            id,
            decode_of,
            deadline,
            answer,
        })
    }

    fn queued(
        &self,
        mut request: DecideRequest,
        deadline: Option<Instant>,
        mut cut: usize,
    ) -> Result<(u64, Id, oneshot::Receiver<Delivered>), DecisionUnavailable> {
        let print = fingerprint(&request.request_id);
        let mut state = self.state.lock();
        let state = &mut *state;
        let protocol = state.welcome.protocol;
        let open = state.open.as_mut().ok_or(DecisionUnavailable::Ended)?;
        // A controller whose protocol reads no demand would decide among the workers the demand
        // rules out, so it is sent none. Read under the lock the ask is queued under, unlike
        // `Link::states_later`: the welcome is the frame's session's.
        if !reads_demands(protocol) && states_demand(&request) {
            return Err(DecisionUnavailable::Unsent(Error::OutOfRange("demands")));
        }
        // Such a controller may predate a decode call's word, and would
        // decide the frame that names a lease as a new pair's.
        if !reads_demands(protocol) && request.decode_of.is_some() {
            return Err(DecisionUnavailable::Unsent(Error::OutOfRange("decode_of")));
        }
        if !reads_names(protocol) {
            request.named_profile.clear();
        }
        if open.pending.contains_key(request.request_id.as_slice()) {
            return Err(DecisionUnavailable::InFlight);
        }
        let Some(lane) = open.pick_lane(print) else {
            return Err(DecisionUnavailable::NoCredit);
        };
        let id = Id::of(request.request_id.as_slice());
        let again = state.unanswered.contains(&id);
        if again && !request.again {
            request.again = true;
            // The frame was fitted without the word; its two bytes can push it over the size, which
            // ends the stream, so it is fitted again.
            cut += fit(&mut request).map_err(DecisionUnavailable::Unsent)?;
        }
        let back = request.decode_of.filter(|_| request.again);
        if open.lanes[lane].requests.send(request).is_err() {
            return Err(DecisionUnavailable::Ended);
        }
        if again {
            state.unanswered.forget(id.as_slice());
        }
        if let Some(decode) = back.and_then(|lease| state.decodes.get_mut(&lease)) {
            decode.taken_back();
        }
        open.lanes[lane].credit -= 1;
        // A reader takes this same lock before it can deliver an answer.
        let (sender, answer) = oneshot::channel();
        open.pending.insert(
            id.clone(),
            Waiting {
                deadline,
                answer: Some(sender),
                answered: false,
            },
        );
        state.cut += cut;
        Ok((state.session, id, answer))
    }

    #[expect(
        clippy::disallowed_methods,
        reason = "a dropped link wakes all readers, and the one that waits on holds no link"
    )]
    fn reader<T, F>(
        self: &Arc<Self>,
        session: u64,
        mut stopped: watch::Receiver<()>,
        frames: impl Stream<Item = Result<T, Status>> + Send + 'static,
        read: F,
        clean_end: &'static str,
        welcome: Option<Arc<Welcome>>,
    ) -> JoinHandle<()>
    where
        T: Send + 'static,
        F: Fn(&Self, u64, T) + Send + 'static,
    {
        let shared = Arc::downgrade(self);
        tokio::spawn(async move {
            // The stream lives as long as its reading: the wait behind it
            // holds no call of a session that is over.
            {
                let mut frames = pin!(frames);
                loop {
                    let next = tokio::select! {
                        biased;
                        _ = stopped.changed() => break,
                        next = frames.next() => next,
                    };
                    let Some(shared) = shared.upgrade() else {
                        break;
                    };
                    let status = match next {
                        Some(Ok(frame)) => {
                            if let Err(panic) =
                                catch_unwind(AssertUnwindSafe(|| read(&shared, session, frame)))
                            {
                                shared.fail_on_panic(session, welcome, panic);
                            }
                            continue;
                        }
                        Some(Err(status)) => status,
                        None => Status::ok(clean_end),
                    };
                    if let Err(panic) = catch_unwind(AssertUnwindSafe(|| {
                        Self::end(shared.state.lock(), session, status.into());
                    })) {
                        shared.fail_on_panic(session, welcome, panic);
                    }
                    break;
                }
            }
            let Some(welcome) = welcome else {
                return;
            };
            if !shared
                .upgrade()
                .is_some_and(|shared| shared.awaits_alone(&welcome))
            {
                return;
            }
            Self::sleep_alone(shared, welcome).await;
        })
    }

    pub(super) fn read_session(&self, session: u64, frame: ControllerFrame) {
        enum Effect {
            None,
            Spec {
                push: Arc<SpecPush>,
                before: Option<(u64, Arc<SpecPush>)>,
            },
            Hashing(Option<Arc<ModelBlockSizes>>),
            Preempt(Arc<Mark>),
        }

        let told = match &frame.frame {
            Some(controller_frame::Frame::Hashing(push)) => hashing_of(&push.models),
            _ => None,
        };
        let mut wakes = Wakes::default();
        let mut state = self.state.lock();
        // A frame its reader held across its session's end.
        if state.session != session {
            return;
        }
        let (term, floor) = (frame.term, state.floor);
        if state.observe(term).is_none() {
            Self::end(state, session, Error::BelowFloor { term, floor });
            return;
        }
        // A controller tells a moved count in any frame; a build that knows no count states none,
        // and a replica that does not lead states 0.
        let moved = state.count(frame.gateways);
        let mut closed = None;
        let effect = match frame.frame {
            Some(controller_frame::Frame::NotLeader(not_leader)) => {
                closed = state.close(Error::NotLeader(not_leader.leader_address));
                Effect::None
            }
            Some(controller_frame::Frame::Spec(push)) => {
                let push = Arc::new(push);
                let before = state.spec.replace((session, Arc::clone(&push)));
                Effect::Spec { push, before }
            }
            Some(controller_frame::Frame::Hashing(_)) => Effect::Hashing(self.hashing.set(told)),
            // A turn of a ticket the link has no room to keep ends the session, as a full report
            // queue does. The next session is told every turn that stands again, so the turns
            // kept here go with this one.
            Some(controller_frame::Frame::Turns(turns)) => {
                let now = Instant::now();
                let mut pruned = false;
                let mut turn = |id| state.turn(id, now, &mut pruned, &mut wakes);
                if !turns.tickets.into_iter().all(&mut turn) {
                    state.turned.clear();
                    closed = state.close(Error::FrameQueueFull);
                }
                Effect::None
            }
            Some(controller_frame::Frame::Preempt(named)) => state
                .wait_of(named.lease_id)
                .map_or(Effect::None, Effect::Preempt),
            _ => Effect::None,
        };
        drop(state);
        let mut first = None;
        if moved || matches!(effect, Effect::Spec { .. }) {
            catching(&mut first, || self.publish_gateways());
        }
        match effect {
            Effect::None => {}
            Effect::Spec { push, before } => {
                drop(before);
                catching(&mut first, || self.publish_spec(&push));
            }
            Effect::Hashing(before) => drop(before),
            Effect::Preempt(wait) => catching(&mut first, || {
                wait.put_out();
            }),
        }
        if let Some(open) = closed {
            open.drop_into(&mut first);
        }
        if let Some(panic) = wakes.flush() {
            if first.is_some() {
                release(panic);
            } else {
                first = Some(panic);
            }
        }
        if let Some(panic) = first {
            resume_unwind(panic);
        }
    }

    pub(super) fn waits_put_out(&self, lease: u64) -> Option<Arc<Mark>> {
        self.state.lock().waits(lease)
    }

    pub(super) fn read_decide(&self, session: u64, frame: DecideAnswer) {
        self.read_decide_lane(session, 0, frame);
    }

    fn read_decide_lane(&self, session: u64, lane: usize, frame: DecideAnswer) {
        let mut wakes = Wakes::default();
        let mut retired = Marks::default();
        let mut state = self.state.lock();
        if state.session != session {
            return;
        }
        let (term, floor) = (frame.term, state.floor);
        let Some(open) = state.observe(term) else {
            Self::end(state, session, Error::BelowFloor { term, floor });
            return;
        };
        let answer = match frame.answer {
            Some(decide_answer::Answer::Credit(credit)) => {
                if let Some(stream) = open.lanes.get_mut(lane) {
                    stream.credit = stream.credit.saturating_add(credit.window);
                }
                state.has_room(&mut wakes);
                return;
            }
            Some(decide_answer::Answer::Decision(decision)) => {
                Answer::Decision(decision, frame.encode)
            }
            Some(decide_answer::Answer::Busy(busy)) if busy.reason() != busy::Reason::NotLeader => {
                Answer::Busy(busy)
            }
            Some(decide_answer::Answer::Busy(_)) => {
                Self::end(state, session, Error::NotLeader(String::new()));
                return;
            }
            None => {
                let nothing = "an answer of the decide stream carries nothing";
                Self::end(state, session, Error::NoDecision(nothing.to_owned()));
                return;
            }
        };
        let id = frame.request_id.as_slice();
        let held = match &answer {
            Answer::Decision(decision, _) => {
                let asked = open.pending.get_key_value(id);
                asked.and_then(|(request, _)| Held::of(decision, request))
            }
            Answer::Busy(_) => None,
        };
        let queued = match &answer {
            Answer::Decision(decision, _) => queued_under(decision),
            Answer::Busy(_) => None,
        };
        let waiting = open.pending.get_mut(id);
        let left = waiting.as_ref().is_some_and(|waiting| waiting.left());
        let sender = waiting.and_then(Waiting::take);
        let deliver = sender.as_ref().is_some_and(|sender| !sender.is_closed());
        if left {
            open.pending.remove(id);
        }
        let mut provisional = Provisional::default();
        if deliver {
            if let Some((lease, own, decode)) = held {
                provisional = state.enter(lease, own, decode, &mut retired);
            }
            if let Some((ticket, wait)) = queued {
                let now = Instant::now();
                state.answered(ticket, now + wait + TICKET_KEPT, now);
            }
        }
        drop(state);
        drop(retired);
        #[cfg(test)]
        test_hook::before_decide_send();
        let delivered = match (sender, provisional.decode_gate()) {
            (Some(sender), Some(gate)) if !gate.is_open() => Err((Some(sender), answer)),
            (Some(sender), gate) if deliver => match sender.send((answer, gate)) {
                Ok(()) => Ok(()),
                Err((answer, _)) => Err((None, answer)),
            },
            (sender, _) => Err((sender, answer)),
        };
        if let Err((unsent, answer)) = delivered {
            if let Answer::Decision(decision, _) = answer {
                self.release_decision(decision, provisional);
            }
            drop(unsent);
        }
    }

    pub(super) fn release(&self, decision: Decision) {
        self.release_decision(decision, Provisional::default());
    }

    fn release_decision(&self, decision: Decision, mut provisional: Provisional) {
        let mut leases = decision.leases.iter().peekable();
        while let Some(lease) = leases.next() {
            // A pair's two sides come under one id; one frame that names no side gives back both
            // bookings.
            let pair = leases.next_if(|next| next.id == lease.id).is_some();
            let side = if pair {
                Side::Unspecified
            } else {
                lease.side()
            };
            let frame = gateway_frame::Frame::Released(Released {
                what: Some(released::What::LeaseId(lease.id)),
                reason: released::Reason::LateDecision.into(),
                // An unknown side gives back the whole lease.
                side: side.into(),
            });
            if provisional.is_for(lease.id) {
                let mut retired = Marks::default();
                let mut state = self.state.lock();
                // Undo `read_decide`'s provisional entry; a new lease leaves the Hello even while
                // its release waits in `line`, as it was never dispatched. A decode call's release
                // is skipped once session close, `again`, a dispatch, or decode end retired it.
                if state.rollback(mem::take(&mut provisional), ended(&frame), &mut retired) {
                    Self::report_locked(state, frame, side == Side::Single, &mut retired);
                }
            } else {
                self.report(frame, side == Side::Single);
            }
        }
        // Letting the ticket go first keeps a turn that crosses the release out of the turns kept.
        if let Some(decision::Outcome::Queue(queue)) = &decision.outcome {
            let ticket = queue.ticket;
            if ticket != 0 && !self.waited_on(ticket) {
                self.lets_go(ticket);
                self.report(
                    gateway_frame::Frame::Released(Released {
                        what: Some(released::What::Ticket(ticket)),
                        reason: released::Reason::LateDecision.into(),
                        side: Side::Unspecified.into(),
                    }),
                    false,
                );
            }
        }
    }

    pub(super) fn file_waiter(&self, id: u64, waiter: &Arc<Waiter>) {
        let mut state = self.state.lock();
        state.drop_unfiled(id);
        let turned = state.files(id, waiter);
        state.roomless.remove(&id);
        drop(state);
        Wakes::notify_if(turned, waiter);
    }

    pub(super) fn file_waiter_for_credit(&self, id: u64, waiter: &Arc<Waiter>) {
        let mut state = self.state.lock();
        let mut turned = state.files(id, waiter);
        if state.open.as_ref().is_some_and(|o| o.total_credit() > 0) {
            state.roomless.remove(&id);
            turned = turned || waiter.mark_turned();
        } else {
            state.roomless.insert(id);
        }
        drop(state);
        Wakes::notify_if(turned, waiter);
    }

    pub(super) fn forgets(&self, id: u64) {
        let mut state = self.state.lock();
        state.tickets.remove(&id);
        state.roomless.remove(&id);
    }

    pub(super) fn waited_on(&self, id: u64) -> bool {
        self.state.lock().tickets.contains_key(&id)
    }

    pub(super) fn lets_go(&self, id: u64) {
        self.lets_go_with(id, None);
    }

    /// [`Self::lets_go`] and queues `frame` under one lock, ahead of any late answer for `id`.
    pub(super) fn lets_go_with(&self, id: u64, frame: Option<gateway_frame::Frame>) {
        let mut retired = Marks::default();
        let mut state = self.state.lock();
        state.tickets.remove(&id);
        state.drop_unfiled(id);
        state.turned.remove(&id);
        state.remember_gone(id);
        if let Some(frame) = frame {
            Self::report_locked(state, frame, false, &mut retired);
        } else {
            drop(state);
        }
        drop(retired);
        #[cfg(test)]
        test_hook::after_lets_go(id);
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        let state = self.state.get_mut();
        let open = state.open.take();
        let seated = state.seated.take();
        state.sync_current();
        let spec = mem::replace(&mut self.spec, watch::Sender::new(None));
        let gateways = mem::replace(&mut self.gateways, watch::Sender::new(0));
        let mut first = None;
        if let Some(open) = open {
            catching(&mut first, move || open.drop_contained());
        }
        if let Some(seated) = seated {
            catching(&mut first, move || seated.drop_contained());
        }
        catching(&mut first, move || drop(spec));
        catching(&mut first, move || drop(gateways));
        if let Some(panic) = first {
            resume_unwind(panic);
        }
    }
}

#[derive(Debug)]
pub(super) struct Pending<S: Deref<Target = Shared>> {
    shared: S,
    pub(super) session: u64,
    id: Id,
    decode_of: Option<u64>,
    deadline: Option<Instant>,
    pub(super) answer: oneshot::Receiver<Delivered>,
}

impl<S: Deref<Target = Shared>> Pending<S> {
    fn accept(
        delivered: Result<Delivered, oneshot::error::RecvError>,
    ) -> Result<Answer, DecisionUnavailable> {
        match delivered {
            // Only a session close fails the gate: it already restored the chosen decode (or queued
            // a whole-pair release if prefill left) and kept the id, so this answer drops unreleased.
            Ok((_, Some(gate))) if !gate.accept() => Err(DecisionUnavailable::Ended),
            Ok((answer, _)) => Ok(answer),
            Err(_) => Err(DecisionUnavailable::Ended),
        }
    }

    pub(super) async fn wait(mut self) -> Result<Answer, DecisionUnavailable> {
        let answer = match self.deadline {
            Some(at) => timeout_at(at, &mut self.answer)
                .await
                .map_err(|_| DecisionUnavailable::Late)?,
            None => (&mut self.answer).await,
        };
        Self::accept(answer)
    }

    #[inline]
    pub(super) async fn answered_by(
        &mut self,
        at: Option<Instant>,
    ) -> Result<Result<Answer, DecisionUnavailable>, Elapsed> {
        let end = &mut self.answer;
        let received = match at {
            Some(at) => timeout_at(at, end).await?,
            None => end.await,
        };
        Ok(Self::accept(received))
    }

    #[inline]
    pub(super) fn wait_at_most(&mut self, left: Duration) {
        let Some(by) = Instant::now().checked_add(left) else {
            return;
        };
        let deadline = self.deadline.map_or(by, |at| at.min(by));
        self.deadline = Some(deadline);
        let mut state = self.shared.state.lock();
        let own = state.session == self.session;
        let open = state.open.as_mut().filter(|_| own);
        let waiting = open.and_then(|open| open.pending.get_mut(self.id.as_slice()));
        if let Some(waiting) = waiting {
            waiting.deadline = Some(deadline);
        }
    }
}

impl<S: Deref<Target = Shared>> Drop for Pending<S> {
    fn drop(&mut self) {
        let cancelled = !self.answer.is_terminated();
        self.answer.close();
        let delivered = self.answer.try_recv().ok();
        let mut state = self.shared.state.lock();
        let own = state.session == self.session;
        if let Some(open) = state.open.as_mut().filter(|_| own) {
            match open.pending.get_mut(self.id.as_slice()) {
                // The id stays taken until the answer arrives: an ask under it in between would
                // take an answer made for this one.
                Some(waiting) if !waiting.answered => waiting.answer = None,
                _ => {
                    open.pending.remove(self.id.as_slice());
                }
            }
        }
        let release = match delivered {
            Some((Answer::Decision(decision, _), Some(gate))) if gate.cancel_by_caller() => {
                self.decode_of.and_then(|lease| {
                    let prefill = state.leases.contains_key(&lease);
                    let (call, gate) = state.decodes.get_mut(&lease)?.cancel_provisional(
                        self.session,
                        self.id.as_slice(),
                        prefill,
                    )?;
                    Some((decision, Provisional::decode(lease, call, gate)))
                })
            }
            Some((Answer::Decision(decision, _), None)) => Some((decision, Provisional::default())),
            None => {
                if let Some(lease) = self.decode_of.filter(|_| cancelled) {
                    let prefill = state.leases.contains_key(&lease);
                    if let Some(decode) = state.decodes.get_mut(&lease) {
                        let _ =
                            decode.cancel_provisional(self.session, self.id.as_slice(), prefill);
                    }
                }
                None
            }
            _ => None,
        };
        drop(state);
        // A send that won the race with close may still be in the channel.
        if let Some((decision, provisional)) = release {
            self.shared.release_decision(decision, provisional);
        }
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/service/client/link/session/test_hook.rs"]
pub(super) mod test_hook;
