//! What the handles of one link share, and the session the link runs on it.
//!
//! [`Shared`] stands behind a [`Link`] and its clones: the lock of the
//! link's state, the lock of a dial, the document its controller pushed
//! last, whether its host says its breaker's vetoes, and the keys of the
//! workers a page can name. Its calls seat a session, start it and end
//! it, make its hello, send the host's reports and vetoes, queue its
//! asks, and read the session's two streams. An asker holds a record of
//! its ask that is out on a session ([`Pending`]).
//!
//! The state behind the lock and its records stay beside the handle, and
//! these calls read them there. The handle reads each of the five through
//! a call.
//!
//! [`Link`]: super::Link

use std::{
    collections::{BTreeSet, VecDeque},
    mem,
    ops::Deref,
    pin::{pin, Pin},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Weak,
    },
    task::{ready, Context, Poll},
    time::Duration,
};

use arc_swap::ArcSwapOption;
use parking_lot::{Mutex, MutexGuard};
use prost::{length_delimiter_len, Message as _};
use rustc_hash::FxHashMap;
use smg_worker::{health::circuit_breaker::CircuitBreakerConfig, UNKNOWN_MODEL_ID};
use tokio::{
    sync::{mpsc, oneshot, watch, Mutex as AsyncMutex, MutexGuard as AsyncMutexGuard},
    task::JoinHandle,
    time::{error::Elapsed, sleep, timeout_at, Instant},
};
use tokio_stream::{iter, wrappers::UnboundedReceiverStream, Stream, StreamExt};
use tonic::Status;
use tracing::warn;

use super::{
    records::{ended, Held, Id, Keys, Pins, Unanswered},
    states_demand, DecisionUnavailable, Open, Queued, State, Waiting, DECIDE_ENDED, ENTRY_MAX,
    LINE, PAGE_LEASES, PAGE_PINS, SESSION_ENDED, TICKET_KEPT, TURNS, WINDOW_GRAIN,
};
use crate::{
    engine::{
        framework::admission::put_out::Mark,
        in_process::{overlap::ModelBlockSizes, DigestInForce, Waiter},
        view::WorkerId,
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
    // Held over a session's open: one dial at a time.
    dialing: AsyncMutex<()>,
    // The document the controller pushed last, for the link's holder.
    spec: watch::Sender<Option<Arc<SpecPush>>>,
    // The count of gateways a frame of the controller stated last (`ControllerFrame.gateways`):
    // 0 until one states a count, and 1 where no controller is to state one. Written under
    // the state's lock (`Self::count`).
    gateways: watch::Sender<u32>,
    // Per-model token block sizes told by the latest `Welcome.hashing`.
    hashing: ArcSwapOption<ModelBlockSizes>,
    has_hashing: AtomicBool,
    hashing_updates: watch::Sender<Option<Arc<ModelBlockSizes>>>,
    // Whether the host turned the saying of its breaker vetoes on
    // (`Link::say_breaker_vetoes`). It is never turned off.
    says_breaker: AtomicBool,
    // The key of each worker a page can name, as the link's keeper told it
    // (`Link::key_row`). A lock of its own: a hello reads it and the
    // keeper writes it, and no request's road takes it.
    pub(super) keys: Mutex<Keys>,
}

/// A session's place until its start. Dropped ahead of that, by an open
/// that failed or by a caller that left, it lets the session go.
#[derive(Debug)]
pub(super) struct SessionPlace<'a> {
    shared: &'a Shared,
    session: u64,
}

impl SessionPlace<'_> {
    /// The session the place is of.
    pub(super) fn session(&self) -> u64 {
        self.session
    }
}

impl Drop for SessionPlace<'_> {
    fn drop(&mut self) {
        self.shared.unseat(self.session);
    }
}

/// The reports of a session's queue, numbered on from its first frames while it stands. The
/// queue's reading end stays in the session, so its end hands back what is unread at once.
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
        // Pending wakes again where the queue takes a report or the session's end drops it.
        let Some((frame, _)) = ready!(queue.poll_recv(context)) else {
            return Poll::Ready(None);
        };
        this.seq += 1;
        Poll::Ready(Some(numbered(this.seq, floor, frame)))
    }
}

impl Drop for Unread {
    /// A stream dropped while its session stands hands back what its queue holds unread.
    fn drop(&mut self) {
        let Some(shared) = self.shared.upgrade() else {
            return;
        };
        let mut state = shared.state.lock();
        let mut unread = state
            .current(self.session)
            .and_then(|open| open.unread.take());
        state.hand_back(unread.as_mut());
    }
}

/// A length in the microseconds a veto's field holds, and the field's most
/// where it is longer.
fn micros(length: Duration) -> u32 {
    u32::try_from(length.as_micros()).unwrap_or(u32::MAX)
}

/// The ticket of `decision` and the longest wait it states, where the
/// decision is a queue under a number a controller mints: never 0, and
/// never under the bit of a host's own ids.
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

/// A report as its session says it after a wait in the line. A completion
/// that waited past the grace period goes as an expired release: its lease
/// ends, and the controller reads no outcome as one of the instant it
/// arrives. Every other report goes as it was made.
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
        Arc::new(Self {
            state: Mutex::new(State {
                floor: 0,
                open: None,
                seated: None,
                ended: None,
                cut: 0,
                session: 0,
                welcome: Arc::default(),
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
                pins: Pins::default(),
                paged: false,
                unpaged: false,
                tickets: FxHashMap::default(),
                unfiled: VecDeque::new(),
                unfiled_until: None,
                turned: Vec::new(),
                gone: VecDeque::new(),
                roomless: BTreeSet::new(),
            }),
            dialing: AsyncMutex::new(()),
            spec: watch::Sender::new(None),
            gateways: watch::Sender::new(0),
            hashing: ArcSwapOption::empty(),
            has_hashing: AtomicBool::new(false),
            hashing_updates: watch::Sender::new(None),
            says_breaker: AtomicBool::new(false),
            keys: Mutex::default(),
        })
    }

    /// The link's state, under its lock. The lock is this value's. The
    /// state and its operations stand beside the handle.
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

    /// The lock of a dial: a session's open holds it, so a second dial
    /// opens its session behind the first.
    pub(super) async fn dialing(&self) -> AsyncMutexGuard<'_, ()> {
        self.dialing.lock().await
    }

    /// A reader of the documents the controller pushes. It holds the last
    /// one pushed.
    pub(super) fn spec_pushes(&self) -> watch::Receiver<Option<Arc<SpecPush>>> {
        self.spec.subscribe()
    }

    /// A reader of the count of gateways that the controller stated last
    /// ([`Link::gateways`]).
    ///
    /// [`Link::gateways`]: super::Link::gateways
    pub(super) fn gateways(&self) -> watch::Receiver<u32> {
        self.gateways.subscribe()
    }

    #[inline]
    pub(super) fn hashing_block_size(&self, model: &str) -> Option<u32> {
        if !self.has_hashing.load(Ordering::Acquire) {
            return None;
        }
        let key = if model.is_empty() {
            UNKNOWN_MODEL_ID
        } else {
            model
        };
        self.hashing.load().as_deref()?.get(key).copied()
    }

    pub(super) fn hashing_snapshot(&self) -> Option<Arc<ModelBlockSizes>> {
        self.hashing.load_full()
    }

    pub(super) fn hashing_updates(&self) -> watch::Receiver<Option<Arc<ModelBlockSizes>>> {
        self.hashing_updates.subscribe()
    }

    /// Keeps the count of gateways a frame states (`ControllerFrame.gateways`), and says whether
    /// that moved the count the link holds. A 0, or no count at all, leaves the count before
    /// standing, and the same count wakes no reader. The caller holds the state's lock and read
    /// the frame's term at or above the floor: counts are kept in frame order, none of a session
    /// let go. [`Self::welcomed`] and [`Self::alone`] keep 1 where no controller is to state one.
    fn count(&self, gateways: Option<u32>) -> bool {
        gateways
            .filter(|&gateways| gateways != 0)
            .is_some_and(|gateways| {
                self.gateways
                    .send_if_modified(|last| mem::replace(last, gateways) != gateways)
            })
    }

    /// One grace period passed behind the end of the session that `welcome` opened, which left
    /// the link with no count. Where no session started since and the link holds none still, no
    /// controller in reach stated one: the link keeps a count of 1 and says so in one line.
    /// Nothing where a later session started (its count is awaited, or 1 already), or where a
    /// welcome stated a count since though its session never started ([`Self::welcomed`]).
    fn alone(&self, welcome: &Arc<Welcome>) {
        let state = self.state.lock();
        // Read in a statement of its own: the count's writer takes the
        // lock that this read holds.
        let none = *self.gateways.borrow() == 0;
        let alone = none && Arc::ptr_eq(&state.welcome, welcome) && self.count(Some(1));
        drop(state);
        if alone {
            warn!(
                "no controller stated a count of gateways, and none has held a session with \
                 this gateway for a grace period: it takes the whole of each limit, as one \
                 host alone"
            );
        }
    }

    /// Turns the saying of the host's breaker vetoes on
    /// ([`Link::say_breaker_vetoes`]). It is never turned off.
    ///
    /// [`Link::say_breaker_vetoes`]: super::Link::say_breaker_vetoes
    pub(super) fn say_breaker(&self) {
        self.says_breaker.store(true, Ordering::Relaxed);
    }

    /// Whether the host turned the saying of its breaker vetoes on.
    #[inline]
    #[must_use]
    pub(super) fn says_breaker(&self) -> bool {
        self.says_breaker.load(Ordering::Relaxed)
    }

    /// One event of the keeper's watch, written to the keys of the workers
    /// a page can name ([`Keys::row`]). One lock of the keys.
    pub(super) fn key_row(&self, left: Option<u64>, laid: Option<(u64, u64)>) {
        self.keys.lock().row(left, laid);
    }

    /// A snapshot of the keeper's watch, written to the keys of the
    /// workers a page can name ([`Keys::rows`]). One lock of the keys.
    pub(super) fn key_rows(&self, listed: FxHashMap<u64, u64>) {
        self.keys.lock().rows(listed);
    }

    /// Seats the link's next session and lets go the one before it. Answers
    /// the session's seat, and the floor its hello states: the link's
    /// floor never falls. The session stands once its welcome comes
    /// ([`Self::start`]).
    ///
    /// On a link that says its breaker's vetoes itself ([`Link::say_breaker_vetoes`]), the
    /// vetoes of the breaker's kind leave the table here: each was counted by the welcome of a
    /// session that is let go, and the next welcome can name another gateway. So the next hello
    /// lists none of them.
    ///
    /// [`Link::say_breaker_vetoes`]: super::Link::say_breaker_vetoes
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
        state.seated = Some(Open {
            stub,
            reports,
            unread: None,
            requests,
            credit: 0,
            pending: FxHashMap::default(),
            _stop: stop,
        });
        let (session, floor) = (state.session, state.floor);
        drop(state);
        drop(before);
        let seat = SessionPlace {
            shared: self,
            session,
        };
        (seat, floor)
    }

    /// Lets go the session `session` where it has not started. The line
    /// stands as it was.
    fn unseat(&self, session: u64) {
        let mut state = self.state.lock();
        let seated = if state.session == session {
            state.seated.take()
        } else {
            None
        };
        drop(state);
        drop(seated);
    }

    /// The frames of the session `session`: `first`, its hello with the
    /// pages behind it, then what its queue takes, numbered on from them.
    /// So no frame of the queue stands between two pages.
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
        self: &Arc<Self>,
        session: u64,
        queued: mpsc::UnboundedReceiver<DecideRequest>,
    ) -> impl Stream<Item = DecideRequest> + use<> {
        let shared = Arc::downgrade(self);
        UnboundedReceiverStream::new(queued).map_while(move |request| {
            let current = shared.upgrade()?.state.lock().is_current(session);
            current.then_some(request)
        })
    }

    /// The welcome of the session `session` came under `term`, and its envelope states
    /// `gateways` (`ControllerFrame.gateways`). The count is kept here, ahead of the decide
    /// stream's open: a controller that welcomes a gateway and then refuses that stream stated
    /// its count all the same, and the session never starts ([`Self::start`]). Nothing is kept
    /// of a session that a later one took the seat of, nor of a welcome under a term below the
    /// floor. The welcome's term raises the floor, so counts are kept in their terms' order.
    ///
    /// A controller that states its count writes the field on every frame, 0 where it holds
    /// none yet: the link awaits its count while the session stands. A welcome with no count at
    /// all is of a build before the field, which never states one: the link keeps a count of 1
    /// from there, whatever count it held, and says so in one line where that moved its count.
    /// Else a count the controller before it stated would stand for good.
    pub(super) fn welcomed(&self, session: u64, term: u64, gateways: Option<u32>) {
        let mut state = self.state.lock();
        if state.session != session || term < state.floor {
            return;
        }
        state.floor = term;
        let alone = self.count(gateways.or(Some(1))) && gateways.is_none();
        drop(state);
        if alone {
            warn!(
                "the controller states no count of gateways: this gateway takes the whole of \
                 each limit, as one host alone"
            );
        }
    }

    /// The welcome of the session `session` came: the session stands from
    /// here with its credit, and its two readers start. The reports that
    /// waited are queued first, in their order. A queue whose stream is
    /// gone takes none of them: they keep their place for the session
    /// after. Each ticket the link holds a waiter for is asked again
    /// ([`State::asks_again`]). None where the session was let go
    /// meanwhile.
    ///
    /// The count that the welcome stated was kept ahead of this
    /// ([`Self::welcomed`]). The welcome goes to the session's reader: a
    /// session that ends while the link holds no count leaves it one
    /// grace period, the welcome's own, for the next ([`Self::alone`]).
    pub(super) fn start(
        self: &Arc<Self>,
        session: u64,
        welcome: Welcome,
        term: u64,
        controller: impl Stream<Item = Result<ControllerFrame, Status>> + Send + 'static,
        decisions: impl Stream<Item = Result<DecideAnswer, Status>> + Send + 'static,
    ) -> Option<[JoinHandle<()>; 2]> {
        let (stopped, line, welcome, old_hashing) = {
            let mut state = self.state.lock();
            if state.session != session {
                return None;
            }
            let mut open = state.seated.take()?;
            // The grace period the waiting reports' leases lived under.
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
                state.left(lease);
            }
            if term >= state.floor {
                state.floor = term;
                open.credit = welcome.decide_window;
            }
            let hashing = hashing_of(&welcome.hashing);
            let has = hashing.is_some();
            self.hashing.store(hashing.clone());
            self.has_hashing.store(has, Ordering::Release);
            let old_hashing = self.hashing_updates.send_replace(hashing);
            let welcome = Arc::new(welcome);
            state.unpaged = false;
            state.welcome = Arc::clone(&welcome);
            state.open = Some(open);
            state.ended = None;
            state.asks_again();
            (state.stopped.clone(), line, welcome, old_hashing)
        };
        // Buffers are freed outside the lock.
        drop(old_hashing);
        drop(line);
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

    pub(super) fn welcome(&self) -> Arc<Welcome> {
        Arc::clone(&self.state.lock().welcome)
    }

    pub(super) fn reads_demands(&self) -> bool {
        reads_demands(self.state.lock().welcome.protocol)
    }

    pub(super) fn ended(&self) -> Option<Arc<Error>> {
        self.state.lock().ended.clone()
    }

    pub(super) async fn closed(&self) {
        let mut stopped = self.state.lock().stopped.clone();
        let _ = stopped.changed().await;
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

    /// Takes the queues and waiters of the session `session` together,
    /// then drops them outside the lock. Neither stream can send new
    /// frames past this point. The end that takes them writes why: a later
    /// end finds none, and its cause is dropped. So is the end of a
    /// session that is not the one seated last.
    pub(super) fn end(mut state: MutexGuard<'_, State>, session: u64, why: Error) {
        let open = if state.session == session {
            state.close(why)
        } else {
            None
        };
        drop(state);
        drop(open);
    }

    /// The hello of the link's next session, and the pages behind it. The hello states the
    /// generation the holder took last and the vetoes that stand, each with its time left; a
    /// veto whose end passed leaves the table here. Where the controller reads pages
    /// ([`State::listed`]), the hello counts the sides (a pair's lease as two) and the pins
    /// ([`Pins`]), and pages list them: sides first, [`PAGE_LEASES`] a page at most and within a
    /// frame's bound as encoded, then pins, [`PAGE_PINS`] a page at most; the last says so. A side
    /// states what [`Held::asserted`] says; a side or pin states its worker's key where [`Keys`]
    /// holds it. `Hello.resume` is the last value of [`State::listed`]: behind one that sets it
    /// and counts nothing, the controller releases each dispatched side it holds of the gateway
    /// and drops the gateway's tickets. `Hello.reads_counts` is always set: the reader reads
    /// every frame. The table is copied under the state's lock; the frames are made, and the
    /// keys read under their own lock, after it is released.
    pub(super) fn hello(&self, gateway_id: &str, floor: u64, offered: u32) -> Vec<GatewayFrame> {
        let now = Instant::now();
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
                state.listed(offered, now),
            )
        };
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
            // An entry of the page's list, with its tag and its length.
            size += 1 + length_delimiter_len(body) + body;
            page.leases.push(assertion);
            // The page leaves where one entry more could pass a bound.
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

    /// A veto's write: the table first, then a frame ([`Link::veto`]).
    /// `window` is the crate's own saying of a breaker's open window, said
    /// once a window ([`Link::veto_window`]), with the workers it is said
    /// beside and the session they were found under. Nothing is written
    /// where that session no longer stands, or where the table holds that
    /// veto to the same end or a later one, or a veto of any kind on one
    /// of those workers.
    ///
    /// [`Link::veto`]: super::Link::veto
    /// [`Link::veto_window`]: super::Link::veto_window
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
        // Zero alone lifts: a shorter length than the field counts is said
        // as the least it counts.
        let for_micros = if duration.is_zero() {
            0
        } else {
            micros(duration).max(1)
        };
        let key = (worker, kind);
        let now = Instant::now();
        let mut state = self.state.lock();
        // A window's veto was counted by one session's welcome, and that
        // session takes it or none does. A session stands under the number
        // seated last, and this lock seats and starts each.
        if window.is_some_and(|(_, session)| state.open.is_none() || state.session != session) {
            return Ok(());
        }
        // The table first, a queue second. A hello built behind this lists
        // the veto, and a session seated ahead of it takes the frame: the
        // controller is told by one of them, or by both.
        if for_micros == 0 {
            state.vetoes.remove(&key);
        } else {
            let end = now + Duration::from_micros(for_micros.into());
            // One frame a window: the table holds this window's veto, to
            // an end inside the grain of this one, or a later veto.
            let covers = |table_end: &Instant| *table_end + WINDOW_GRAIN >= end;
            if window.is_some() && state.vetoes.get(&key).is_some_and(covers) {
                return Ok(());
            }
            // A window's veto is said beside workers that bear no veto of
            // any kind: read here, under the lock of the write.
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
        // The seated session's queue leaves behind its hello, so a veto said ahead of the welcome
        // is lost by neither. That queue keeps the line's room free for the reports its start
        // sends first. A veto waits for no session: the next hello lists what stands.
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
        // A queue with no room to spare ends the session, as a full one
        // does under a report. One whose welcome has not come is let go.
        let gone = (state.close(Error::FrameQueueFull), state.seated.take());
        drop(state);
        drop(gone);
        Ok(())
    }

    /// Why the session `session` did not start: the link's next dial took
    /// its place, or a veto said ahead of its welcome met a queue with no
    /// room to spare and let it go.
    pub(super) fn unstarted(&self, session: u64) -> Error {
        if self.state.lock().session == session {
            Error::FrameQueueFull
        } else {
            Error::Redialed
        }
    }

    pub(super) fn spec_ack(&self, generation: u64, taken: Result<(), String>) {
        let mut state = self.state.lock();
        if taken.is_ok() {
            state.generation = generation;
        }
        state.refused = taken.is_err();
        let frame = gateway_frame::Frame::SpecAck(SpecAck {
            generation,
            accepted: taken.is_ok(),
            error: taken.err().unwrap_or_default(),
        });
        // An answer waits for no session: the next hello states what the
        // holder runs.
        let Some(open) = state.open.as_ref() else {
            return;
        };
        // A full queue ends the session, as it does under a report.
        if let Err(mpsc::error::TrySendError::Full(_)) = open.reports.try_send((frame, None)) {
            let full = state.close(Error::FrameQueueFull);
            drop(state);
            drop(full);
        }
    }

    /// Queues `frame`, and keeps the table of the sides a hello lists by
    /// it. A dispatch marks its side with the target it names, in a queue
    /// or in the line: the request was sent, whenever the controller hears
    /// of it. Where the side's lease states a session key, that target is
    /// the key's pin from here on ([`Pins::sent`]). An end takes its side
    /// out of the table where a session's queue takes the report: one that
    /// waits in the line stays listed, so the next session's controller
    /// holds the side when its end comes. A cancelled end whose wait sent
    /// no byte states no time to a first token: its client heard none,
    /// whatever token its host read, and no byte goes behind that end.
    /// `single` says the caller knows `frame` ends a single's lease, which
    /// the table may not hold (a late answer's).
    pub(super) fn report(&self, mut frame: gateway_frame::Frame, single: bool) {
        let mut state = self.state.lock();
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
                // An encode's dispatch is of no side the table holds.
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
            state.wait(frame, single);
            return;
        };
        match open.reports.try_send((frame, single.then(Instant::now))) {
            Ok(()) => state.left(lease),
            // The session took no report for as long as its queue covers:
            // it ends, and this report waits for the next one.
            Err(mpsc::error::TrySendError::Full((frame, _))) => {
                let full = state.close(Error::FrameQueueFull);
                state.wait(frame, single);
                drop(state);
                drop(full);
            }
            // The session's stream is gone, and its reader has yet to say
            // so.
            Err(mpsc::error::TrySendError::Closed((frame, _))) => {
                state.wait(frame, single);
            }
        }
    }

    /// [`Link::tell`], under the one lock every report is queued under.
    ///
    /// [`Link::tell`]: super::Link::tell
    pub(super) fn tell(&self, frame: gateway_frame::Frame) {
        let state = self.state.lock();
        let Some(open) = state.open.as_ref() else {
            return;
        };
        // The reports keep half of the queue: a tell takes none of it.
        let queue = &open.reports;
        if queue.capacity() > queue.max_capacity() / 2 {
            // A queue whose stream is gone takes nothing.
            let _ = queue.try_send((frame, None));
        }
    }

    /// [`Self::queued`] for an ask that waits inside its call: its record
    /// borrows this state. In line: the call is the registration's alone.
    #[inline(always)]
    pub(super) fn begin(
        &self,
        request: DecideRequest,
        deadline: Option<Instant>,
        cut: usize,
    ) -> Result<Pending<&Self>, DecisionUnavailable> {
        let (session, id, answer) = self.queued(request, deadline, cut)?;
        Ok(Pending {
            shared: self,
            session,
            id,
            deadline,
            answer,
        })
    }

    /// [`Self::queued`] for an ask that outlives its call: its record
    /// holds this state by count, so its asker keeps it between two calls
    /// ([`Kept`]). That hold alone tells it from [`Self::begin`]. In line,
    /// as that one is.
    ///
    /// [`Kept`]: super::Kept
    #[inline(always)]
    pub(super) fn begin_kept(
        self: &Arc<Self>,
        request: DecideRequest,
        deadline: Option<Instant>,
        cut: usize,
    ) -> Result<Pending<Arc<Self>>, DecisionUnavailable> {
        let (session, id, answer) = self.queued(request, deadline, cut)?;
        Ok(Pending {
            shared: Arc::clone(self),
            session,
            id,
            deadline,
            answer,
        })
    }

    /// Registers the ask of `request` under `deadline` and queues its frame. It answers the
    /// session the ask went out on, its id and the end its answer comes to, which
    /// [`Self::begin`] and [`Self::begin_kept`] keep in a [`Pending`] under either hold of this
    /// state.
    fn queued(
        &self,
        mut request: DecideRequest,
        deadline: Option<Instant>,
        mut cut: usize,
    ) -> Result<(u64, Id, oneshot::Receiver<Answer>), DecisionUnavailable> {
        let mut state = self.state.lock();
        let state = &mut *state;
        let protocol = state.welcome.protocol;
        let open = state.open.as_mut().ok_or(DecisionUnavailable::Ended)?;
        // A controller whose protocol reads no demand would decide among the workers the demand
        // rules out: it is sent none, nor is one whose welcome chose a version the hello did not
        // offer. Read under the lock the ask is queued under: the welcome is the frame's session's.
        if !reads_demands(protocol) && states_demand(&request) {
            return Err(DecisionUnavailable::Unsent(Error::OutOfRange("demands")));
        }
        // Such a controller may predate a decode call's word, and would
        // decide the frame that names a lease as a new pair's.
        if !reads_demands(protocol) && request.decode_of.is_some() {
            return Err(DecisionUnavailable::Unsent(Error::OutOfRange("decode_of")));
        }
        // A controller on a protocol that reads no named profile holds no spec that lets a
        // request name one: it decides by the binding's profile, as it would with the field
        // unread. The name leaves the frame, which only shrinks under its fitted size.
        if !reads_names(protocol) {
            request.named_profile.clear();
        }
        if open.pending.contains_key(request.request_id.as_slice()) {
            return Err(DecisionUnavailable::InFlight);
        }
        if open.credit == 0 {
            return Err(DecisionUnavailable::NoCredit);
        }
        let id = Id::of(request.request_id.as_slice());
        // The word of an ask sent again leaves with the frame queued under
        // its id, once. An ask refused above, or by a queue that is gone,
        // keeps the id for the next one.
        let again = state.unanswered.contains(&id);
        if again && !request.again {
            request.again = true;
            // The frame was fitted without the word. Its two bytes can take
            // a frame at the call's size over it, and a frame over the size
            // ends the stream: the frame is fitted again with them.
            cut += fit(&mut request).map_err(DecisionUnavailable::Unsent)?;
        }
        let back = request.decode_of.filter(|_| request.again);
        if open.requests.send(request).is_err() {
            return Err(DecisionUnavailable::Ended);
        }
        if again {
            state.unanswered.forget(id.as_slice());
        }
        // The word beside a decode call takes that side's last issue back.
        if let Some(decode) = back.and_then(|lease| state.decodes.get_mut(&lease)) {
            decode.taken_back();
        }
        open.credit -= 1;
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
        // The cut of an ask is counted once the ask is queued.
        state.cut += cut;
        Ok((state.session, id, answer))
    }

    #[expect(
        clippy::disallowed_methods,
        reason = "a dropped link wakes both readers, and the one that waits on holds no link"
    )]
    fn reader<T>(
        self: &Arc<Self>,
        session: u64,
        mut stopped: watch::Receiver<()>,
        frames: impl Stream<Item = Result<T, Status>> + Send + 'static,
        read: fn(&Self, u64, T),
        clean_end: &'static str,
        welcome: Option<Arc<Welcome>>,
    ) -> JoinHandle<()>
    where
        T: Send + 'static,
    {
        // The readers hold the link only while handling a frame. Dropping
        // the last handle drops the queues and wakes both readers.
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
                            read(&shared, session, frame);
                            continue;
                        }
                        Some(Err(status)) => status,
                        None => Status::ok(clean_end),
                    };
                    Self::end(shared.state.lock(), session, status.into());
                    break;
                }
            }
            // The session is over. The reader handed its welcome stays one grace period more
            // where that end left the link with no count and no later session: a controller in
            // reach welcomes the link by then ([`Self::alone`]). It holds no link meanwhile.
            let Some(welcome) = welcome else {
                return;
            };
            let left = |shared: Arc<Self>| {
                let state = shared.state.lock();
                Arc::ptr_eq(&state.welcome, &welcome) && *shared.gateways.borrow() == 0
            };
            if !shared.upgrade().is_some_and(left) {
                return;
            }
            sleep(Duration::from_millis(u64::from(welcome.grace_period_ms))).await;
            if let Some(shared) = shared.upgrade() {
                shared.alone(&welcome);
            }
        })
    }

    pub(super) fn read_session(&self, session: u64, frame: ControllerFrame) {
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
        // The count the envelope states, whatever member the frame states, and where it states
        // none: a controller tells a count that moved in such a frame. A build that knows no
        // count states none at all, and a replica that does not lead states 0.
        self.count(frame.gateways);
        match frame.frame {
            Some(controller_frame::Frame::NotLeader(not_leader)) => {
                Self::end(state, session, Error::NotLeader(not_leader.leader_address));
            }
            // The holder reads the last push: a later one replaces it. The
            // one it replaced is freed outside the lock.
            Some(controller_frame::Frame::Spec(push)) => {
                let before = self.spec.send_replace(Some(Arc::new(push)));
                drop(state);
                drop(before);
            }
            // A turn of a ticket the link has no room to keep ends the session, as a full report
            // queue does. The next session is told every turn that stands again, so the turns
            // kept here go with this one.
            Some(controller_frame::Frame::Turns(turns)) => {
                let now = Instant::now();
                if !turns.tickets.into_iter().all(|id| state.turn(id, now)) {
                    state.turned.clear();
                    Self::end(state, session, Error::FrameQueueFull);
                }
            }
            // The put-out lease's wait is woken outside the lock. A lease not held, or with no
            // wait taken, is named in vain: no frame answers. A pair's lease is found by either
            // side that stands. An end racing the wake ended the mark, and the wake takes nothing.
            Some(controller_frame::Frame::Preempt(named)) => {
                let wait = state.wait_of(named.lease_id);
                drop(state);
                if let Some(wait) = wait {
                    wait.put_out();
                }
            }
            // A frame that states no member told its envelope alone, which
            // is read above: its term, and the count of gateways. So did a
            // member that this build does not know.
            _ => {}
        }
    }

    /// [`Link::waits_put_out`], under the link's lock.
    ///
    /// [`Link::waits_put_out`]: super::Link::waits_put_out
    pub(super) fn waits_put_out(&self, lease: u64) -> Option<Arc<Mark>> {
        self.state.lock().waits(lease)
    }

    pub(super) fn read_decide(&self, session: u64, frame: DecideAnswer) {
        let mut state = self.state.lock();
        // A frame its reader held across its session's end. The next
        // session's credit and asks are none of its.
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
                open.credit = open.credit.saturating_add(credit.window);
                // The link has room: a request that waits for it asks
                // again.
                state.has_room();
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
        // A lease its asker takes is held from here, for the next hello's pages: read ahead of
        // the hand-over, entered behind it. An asker that leaves with no handle gives the lease
        // back by a report, which takes the entry out.
        let held = match &answer {
            Answer::Decision(decision, _) => {
                let asked = open.pending.get_key_value(id);
                asked.and_then(|(request, _)| Held::of(decision, request))
            }
            Answer::Busy(_) => None,
        };
        // A queue's ticket is its asker's from here all the same: read ahead of the hand-over,
        // entered behind it. A hello made ahead of the asker's own word of the ticket does not
        // say that the link holds nothing.
        let queued = match &answer {
            Answer::Decision(decision, _) => queued_under(decision),
            Answer::Busy(_) => None,
        };
        let waiting = open.pending.get_mut(id);
        // An asker that left ahead of this answer kept its id for it.
        let left = waiting.as_ref().is_some_and(|waiting| waiting.left());
        let undelivered = match waiting.and_then(Waiting::take) {
            Some(sender) => sender.send(answer).err(),
            None => Some(answer),
        };
        if left {
            open.pending.remove(id);
        }
        if let (Some((lease, own, decode)), None) = (held, &undelivered) {
            state.enter(lease, own, decode);
        }
        if let (Some((ticket, wait)), None) = (queued, &undelivered) {
            let now = Instant::now();
            state.answered(ticket, now + wait + TICKET_KEPT, now);
        }
        drop(state);
        if let Some(Answer::Decision(decision, _)) = undelivered {
            self.release(decision);
        }
    }

    pub(super) fn release(&self, decision: Decision) {
        let mut leases = decision.leases.iter().peekable();
        while let Some(lease) = leases.next() {
            // A pair's two sides come under one id. One frame that names no
            // side gives back both bookings, whatever label each came
            // under.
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
            self.report(frame, side == Side::Single);
        }
        // A queue's ticket is given up by name where no request of this host waits on it; a
        // ticket on file here is still its request's, which asks again with it. Letting it go
        // first keeps a turn that crosses the release out of the turns kept.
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
        state.unfiled.retain(|(read, _)| *read != id);
        state.files(id, waiter);
        state.roomless.remove(&id);
    }

    pub(super) fn file_waiter_for_credit(&self, id: u64, waiter: &Arc<Waiter>) {
        let mut state = self.state.lock();
        state.files(id, waiter);
        if state.open.as_ref().is_some_and(|open| open.credit > 0) {
            state.roomless.remove(&id);
            waiter.turned();
        } else {
            state.roomless.insert(id);
        }
    }

    pub(super) fn forgets(&self, id: u64) {
        let mut state = self.state.lock();
        state.tickets.remove(&id);
        state.roomless.remove(&id);
    }

    pub(super) fn waited_on(&self, id: u64) -> bool {
        self.state.lock().tickets.contains_key(&id)
    }

    /// [`Link::lets_go`], for the link's own reader too: it gives up the
    /// ticket of a late queue ([`Self::release`]).
    ///
    /// [`Link::lets_go`]: super::Link::lets_go
    pub(super) fn lets_go(&self, id: u64) {
        let mut state = self.state.lock();
        state.tickets.remove(&id);
        state.unfiled.retain(|(read, _)| *read != id);
        state.turned.retain(|(turn, _)| *turn != id);
        state.gone.push_front(id);
        state.gone.truncate(TURNS);
    }
}

/// An asker's record of one ask that is out. `S` is its hold of the
/// link's state: a borrow for an ask that waits inside its call, and a
/// count of the state for one that outlives the call ([`Kept`]).
///
/// [`Kept`]: super::Kept
#[derive(Debug)]
pub(super) struct Pending<S: Deref<Target = Shared>> {
    shared: S,
    // The session the ask went out on.
    session: u64,
    id: Id,
    // The deadline the ask was registered under, or the earlier one the
    // asker of a kept ask held its wait to.
    deadline: Option<Instant>,
    pub(super) answer: oneshot::Receiver<Answer>,
}

impl<S: Deref<Target = Shared>> Pending<S> {
    /// Waits for the ask's answer, to the deadline it was registered
    /// under. No answer by then is [`DecisionUnavailable::Late`]. A
    /// session's end that the wait sees first is
    /// [`DecisionUnavailable::Ended`].
    ///
    /// The wait takes the record by value. So the asker leaves at every
    /// end of the wait: with its answer, at its deadline, at its session's
    /// end, or where its caller drops the wait. An id it leaves ahead of
    /// its answer stays taken until that answer arrives.
    pub(super) async fn wait(mut self) -> Result<Answer, DecisionUnavailable> {
        let answer = match self.deadline {
            Some(at) => timeout_at(at, &mut self.answer)
                .await
                .map_err(|_| DecisionUnavailable::Late)?,
            None => (&mut self.answer).await,
        };
        answer.map_err(|_| DecisionUnavailable::Ended)
    }

    /// Waits for the ask's answer to `at`, by reference: the record stands
    /// behind the wait, for an asker that keeps it where `at` comes first
    /// ([`Kept`]). That end is the `Err`. With no `at` the wait has no
    /// bound.
    ///
    /// [`Kept`]: super::Kept
    #[inline]
    pub(super) async fn answered_by(
        &mut self,
        at: Option<Instant>,
    ) -> Result<Result<Answer, oneshot::error::RecvError>, Elapsed> {
        let end = &mut self.answer;
        match at {
            Some(at) => timeout_at(at, end).await,
            None => Ok(end.await),
        }
    }

    /// Ends the ask's wait `left` from this call, where the deadline it was
    /// registered under comes later ([`Kept::wait_at_most`]): the record takes
    /// the earlier deadline, and so does its entry in the table of the
    /// session it went out on.
    ///
    /// [`Kept::wait_at_most`]: super::Kept::wait_at_most
    #[inline]
    pub(super) fn wait_at_most(&mut self, left: Duration) {
        let Some(by) = Instant::now().checked_add(left) else {
            return;
        };
        let deadline = self.deadline.map_or(by, |at| at.min(by));
        self.deadline = Some(deadline);
        let mut state = self.shared.state.lock();
        // A later session's table holds nothing of this ask.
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
        self.answer.close();
        let mut state = self.shared.state.lock();
        // A later session's table holds nothing of this ask.
        let own = state.session == self.session;
        if let Some(open) = state.open.as_mut().filter(|_| own) {
            match open.pending.get_mut(self.id.as_slice()) {
                // The asker leaves ahead of its answer. The id stays taken
                // until that answer arrives: an ask under it in between
                // would take an answer made for this one.
                Some(waiting) if !waiting.answered => waiting.answer = None,
                _ => {
                    open.pending.remove(self.id.as_slice());
                }
            }
        }
        drop(state);
        // A send that won the race with close may still be in the channel.
        if let Ok(Answer::Decision(decision, _)) = self.answer.try_recv() {
            self.shared.release(decision);
        }
    }
}
