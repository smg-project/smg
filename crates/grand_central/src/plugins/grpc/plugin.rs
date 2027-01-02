//! A connected plugin and how the host runs it: one stream per deciding thread, one frame per
//! decision per side.

use std::{
    cell::{RefCell, RefMut},
    fmt,
    sync::{
        atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
        Arc, Weak,
    },
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use thread_local::ThreadLocal;
use tokio::sync::mpsc;

use super::{
    config::{GrpcPluginSpec, Transport},
    runtime::{
        answer_bytes, Command, Fault, Lane, LaneEvents, ObserveLane, Peer, Readiness, Runtime,
        SendError, Spoken, Wait, Witness,
    },
    unit::Unit,
    view::{self, Answer, FILTER, PICK, SCORE},
    PROTOCOL, PROTOCOL_MIN,
};
use crate::{
    document::spec::Needs,
    engine::{
        decision::{Decision, Target},
        framework::{DecisionScope, TieBand},
        view::{Candidate, Phase, PoolFacts, RequestFacts},
    },
    plugins::shared::{
        check_plugin_name,
        config::{EventSet, Exposure, Failure, FrameBudget, HeaderSet},
        intern_plugin, BoundPlugin, Budget, Counters, Fallback, HalfOpen, Loaded, Shown, Stage,
    },
    service::proto,
    stages::registry::StageKind,
    tracking::lease::{EventKind, Lease, Membership, Outcome, ReleaseReason, Side, Signal},
};

/// Past this an event is dropped and counted, never a wait on the thread that raised it.
const OBSERVE_QUEUE: usize = 1_024;

/// Why a plugin did not load.
#[derive(Debug)]
#[non_exhaustive]
pub enum LoadError {
    Spec(String),
    Connect(String),
    Init(String),
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Spec(why) => write!(f, "the plugin row is invalid: {why}"),
            Self::Connect(why) => write!(f, "the plugin did not connect: {why}"),
            Self::Init(why) => write!(f, "the plugin's init failed: {why}"),
        }
    }
}

impl std::error::Error for LoadError {}

/// The counters of one plugin, read through [`Plugin::stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Stats {
    pub answered: u64,
    pub declined: u64,
    pub busy: u64,
    pub invalid: u64,
    pub budget_gone: u64,
    pub budget_spent: u64,
    pub missed: u64,
    pub own_misses: u64,
    pub unread: u64,
    pub stalls: u64,
    pub bypassed: u64,
    pub too_many: u64,
    pub cold: u64,
    pub refused: u64,
    pub connects: u64,
    pub failed_streams: u64,
    pub late_answers: u64,
    pub observed: u64,
    /// Each refused event leaves a gap of one in the events' numbers.
    pub observe_dropped: u64,
    pub breaker_opens: u64,
}

#[derive(Default)]
struct Tally {
    answered: AtomicU64,
    declined: AtomicU64,
    busy: AtomicU64,
    invalid: AtomicU64,
    budget_gone: AtomicU64,
    budget_spent: AtomicU64,
    missed: AtomicU64,
    own_misses: AtomicU64,
    unread: AtomicU64,
    stalls: AtomicU64,
    bypassed: AtomicU64,
    too_many: AtomicU64,
    cold: AtomicU64,
    refused: AtomicU64,
    connects: AtomicU64,
    failed_streams: AtomicU64,
    late_answers: AtomicU64,
    observed: AtomicU64,
    observe_dropped: AtomicU64,
}

fn bump(counter: &AtomicU64) {
    counter.fetch_add(1, Ordering::Relaxed);
}

fn micros(duration: Duration) -> u64 {
    u64::try_from(duration.as_micros()).unwrap_or(u64::MAX)
}

struct Inner {
    me: Weak<Inner>,
    runtime: Arc<Runtime>,
    frame: FrameBudget,
    exposure: Exposure,
    needs: Needs,
    observes: EventSet,
    failure: Failure,
    max_candidates: u32,
    counters: Counters,
    unit: Unit,
    tally: Tally,
    peer: Arc<Peer>,
    observe_tx: mpsc::Sender<proto::ObserveRequest>,
    /// None from the load where the row lists no kind of event: no stream is opened.
    observe_rx: Mutex<Option<mpsc::Receiver<proto::ObserveRequest>>>,
    declared: usize,
}

impl Inner {
    /// Held weakly by its streams, so a dropped plugin's streams end.
    fn events(&self) -> Weak<dyn LaneEvents> {
        let me: Weak<Self> = self.me.clone();
        me
    }

    fn now(&self) -> u64 {
        self.runtime.now_micros()
    }

    fn invalid(&self, why: view::Invalid) {
        bump(&self.tally.invalid);
        tracing::warn!(plugin = self.peer.name, %why, "a plugin's answer broke the contract");
        self.unit.fail(self.now());
    }

    /// The queue's room comes first: an event the full queue refuses is counted and not built.
    fn observe(&self, event: impl FnOnce() -> proto::lifecycle_event::Event) {
        let Ok(room) = self.observe_tx.try_reserve() else {
            bump(&self.tally.observe_dropped);
            return;
        };
        let event = event();
        // Numbered where it enters the stream so racing threads cannot send a later number first;
        // `seq` carries refusals so far, leaving a gap after every event queued before a loss.
        room.send(proto::ObserveRequest {
            request: Some(proto::observe_request::Request::Event(
                proto::LifecycleEvent {
                    seq: self.tally.observe_dropped.load(Ordering::Relaxed),
                    event: Some(event),
                },
            )),
        });
        bump(&self.tally.observed);
    }
}

impl LaneEvents for Inner {
    fn connected(&self) {
        bump(&self.tally.connects);
        if let Some(queue) = self.observe_rx.lock().take() {
            let lane = ObserveLane::new(Arc::clone(&self.peer), self.events(), queue);
            self.runtime.send(Command::Observe(Arc::new(lane)));
        }
    }

    fn stream_failed(&self, why: &str, at: Instant) {
        bump(&self.tally.failed_streams);
        tracing::warn!(plugin = self.peer.name, why, "a plugin stream failed");
        self.unit.stream_failed(at, || self.now());
    }

    fn late_answer(&self) {
        bump(&self.tally.late_answers);
    }

    fn observe_failed(&self, why: &str) {
        let plugin = &self.peer.name;
        tracing::warn!(plugin, why, "a plugin's observe stream failed");
    }
}

/// A connected plugin, shared by every profile that binds it and every thread that decides.
pub struct Plugin {
    inner: Arc<Inner>,
    name: &'static str,
    /// A thread that exited leaves its lane to the next thread with its id.
    lanes: ThreadLocal<Arc<Lane>>,
    served: u32,
}

impl fmt::Debug for Plugin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Plugin")
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}

fn check(spec: &GrpcPluginSpec) -> Result<(), LoadError> {
    let refuse = |why: &str| Err(LoadError::Spec(why.to_owned()));
    if spec.name.is_empty() {
        return refuse("the name is empty");
    }
    check_plugin_name(&spec.name).map_err(LoadError::Spec)?;
    if spec.max_candidates == 0 {
        return refuse("max_candidates is zero");
    }
    if spec.connect_micros == 0 {
        return refuse("the connect frame is zero");
    }
    match &spec.transport {
        Transport::Unix { path, .. } => {
            if path.as_os_str().is_empty() {
                return refuse("the socket path is empty");
            }
        }
        Transport::Tls { address, tls } => {
            if address.is_empty() || tls.server_name.is_empty() {
                return refuse("the address or the server name is empty");
            }
            if tls.ca_pem.is_empty() || tls.cert_pem.is_empty() || tls.key_pem.is_empty() {
                return refuse("a TLS PEM is empty");
            }
        }
    }
    Ok(())
}

impl Plugin {
    /// The loading thread's stream lives as long as the plugin, whether or not that thread decides.
    pub fn load(runtime: &Arc<Runtime>, spec: GrpcPluginSpec) -> Result<Arc<Self>, LoadError> {
        check(&spec)?;
        let frame = spec.frame();
        let peer = Arc::new(Peer {
            name: spec.name,
            transport: spec.transport,
            config: spec.config,
            exposure: view::exposure(&spec.view),
            counters: spec.metrics.clone(),
            connect: Duration::from_micros(u64::from(spec.connect_micros)),
            answer_bytes: answer_bytes(spec.max_candidates, spec.metrics.len()),
            versions: PROTOCOL_MIN..=PROTOCOL,
            spoken: Spoken::default(),
        });
        let (observe_tx, observe_rx) = mpsc::channel(OBSERVE_QUEUE);
        let inner = Arc::new_cyclic(|me| Inner {
            me: me.clone(),
            runtime: Arc::clone(runtime),
            frame,
            exposure: spec.view,
            needs: spec.needs,
            observes: spec.observes,
            failure: spec.failure,
            max_candidates: spec.max_candidates,
            declared: spec.metrics.len(),
            counters: Counters::new(spec.metrics),
            unit: Unit::new(peer.name.as_str(), spec.breaker),
            tally: Tally::default(),
            peer,
            observe_tx,
            observe_rx: Mutex::new((!spec.observes.is_empty()).then_some(observe_rx)),
        });
        let mut plugin = Self {
            inner,
            name: "",
            lanes: ThreadLocal::new(),
            served: 0,
        };
        plugin.served = plugin.open()?;
        plugin.name = intern_plugin(&plugin.inner.peer.name).map_err(LoadError::Spec)?;
        Ok(Arc::new(plugin))
    }

    fn lane(&self) -> &Arc<Lane> {
        self.lanes.get_or(|| {
            Arc::new(
                self.inner
                    .runtime
                    .lane(Arc::clone(&self.inner.peer), self.inner.events()),
            )
        })
    }

    /// The apply calls it on every deciding thread, so no decision meets a stream that was never
    /// opened.
    pub fn warm(&self) -> Result<(), LoadError> {
        self.open().map(|_stages| ())
    }

    fn open(&self) -> Result<u32, LoadError> {
        let lane = self.lane();
        lane.connect(&self.inner.runtime);
        match lane.wait_ready(Instant::now() + self.inner.peer.connect) {
            Readiness::Ready(stages) => Ok(stages),
            Readiness::NotYet => Err(LoadError::Connect(
                "the hello was not acked within the connect frame".to_owned(),
            )),
            Readiness::Failed => Err(match lane.failure() {
                Some(Fault::Init(why)) => LoadError::Init(why),
                Some(Fault::Stream(why)) => LoadError::Connect(why),
                None => LoadError::Connect("the stream is not open".to_owned()),
            }),
        }
    }

    /// Whether this thread's stream is open.
    pub fn is_warm(&self) -> bool {
        self.lanes.get().is_some_and(|lane| lane.stages().is_some())
    }

    pub fn name(&self) -> &'static str {
        self.name
    }

    pub fn failure(&self) -> Failure {
        self.inner.failure
    }

    pub fn needs(&self) -> Needs {
        self.inner.needs
    }

    /// The kinds of lifecycle event the plugin hears, as its row lists them.
    pub fn observes(&self) -> EventSet {
        self.inner.observes
    }

    /// The counters the plugin adds to.
    pub fn counters(&self) -> &Counters {
        &self.inner.counters
    }

    pub fn stats(&self) -> Stats {
        let t = &self.inner.tally;
        let read = |c: &AtomicU64| c.load(Ordering::Relaxed);
        Stats {
            answered: read(&t.answered),
            declined: read(&t.declined),
            busy: read(&t.busy),
            invalid: read(&t.invalid),
            budget_gone: read(&t.budget_gone),
            budget_spent: read(&t.budget_spent),
            missed: read(&t.missed),
            own_misses: read(&t.own_misses),
            unread: read(&t.unread),
            stalls: read(&t.stalls),
            bypassed: read(&t.bypassed),
            too_many: read(&t.too_many),
            cold: read(&t.cold),
            refused: read(&t.refused),
            connects: read(&t.connects),
            failed_streams: read(&t.failed_streams),
            late_answers: read(&t.late_answers),
            observed: read(&t.observed),
            observe_dropped: read(&t.observe_dropped),
            breaker_opens: self.inner.unit.opens(),
        }
    }

    /// A new hold on the plugin for one engine build: every profile of the build that binds the
    /// plugin takes its bound set from this one binder.
    pub fn binder(self: &Arc<Self>) -> Binder {
        Binder {
            plugin: Arc::clone(self),
            observer_taken: Arc::new(AtomicBool::new(false)),
        }
    }

    /// A build that binds the plugin to several profiles takes each set from one
    /// [`Plugin::binder`]; taken here, each set would forward the lifecycle.
    pub fn bind(self: &Arc<Self>) -> Arc<PluginBinding> {
        self.binder().bind()
    }

    pub(crate) fn shown(&self) -> Shown {
        let stats = self.stats();
        Shown {
            digest: None,
            instances: u32::try_from(self.lanes.iter().count()).unwrap_or(u32::MAX),
            traps: 0,
            budget_hits: stats.budget_gone.saturating_add(stats.own_misses),
            declines: stats.declined,
            breaker_open: self.inner.unit.is_open(self.inner.now()),
        }
    }
}

impl Loaded for Plugin {
    type Bound = PluginBinding;

    fn name(&self) -> &'static str {
        Plugin::name(self)
    }

    fn observes(&self) -> EventSet {
        Plugin::observes(self)
    }

    fn hold(self: &Arc<Self>) -> Box<dyn Fn() -> Arc<PluginBinding>> {
        let binder = self.binder();
        Box::new(move || binder.bind())
    }

    fn serves(&self, kind: StageKind) -> bool {
        let bit = match kind {
            StageKind::Filter => FILTER,
            StageKind::Scorer => SCORE,
            StageKind::Picker => PICK,
        };
        self.served & bit != 0
    }

    fn exposed_headers(&self) -> HeaderSet {
        self.inner.exposure.headers
    }
}

impl Drop for Plugin {
    fn drop(&mut self) {
        for lane in &self.lanes {
            lane.close();
        }
    }
}

#[derive(Clone, Copy)]
struct Ticket {
    decision_id: u64,
    at: Instant,
    deadline: Instant,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Miss {
    Held,
    Own,
    Unread,
    Clamped,
}

impl Miss {
    fn of(stalled: bool, own_bound: bool, given_micros: u64) -> Self {
        if stalled {
            Self::Held
        } else if !own_bound {
            Self::Clamped
        } else if Witness::vouches_for(given_micros) {
            Self::Own
        } else {
            Self::Unread
        }
    }
}

#[derive(Default)]
struct Open {
    is_open: bool,
    bypass: bool,
    count: u32,
    decision_id: u64,
    stamp: u64,
    frame_micros: u32,
    asked: u32,
    named_survivors: bool,
    ticket: Option<Ticket>,
    read: bool,
    answer: Option<Answer>,
    pending: Option<proto::PluginDecide>,
}

impl Open {
    fn reset(&mut self) {
        *self = Self::default();
    }
}

#[derive(Default)]
struct Opens([Open; 4]);

/// One engine build's hold on a plugin.
#[derive(Debug)]
pub struct Binder {
    plugin: Arc<Plugin>,
    observer_taken: Arc<AtomicBool>,
}

impl Binder {
    /// The bound set of one profile of this build: the three adapters of the profile share it, and
    /// the engine opens it once per decision.
    pub fn bind(&self) -> Arc<PluginBinding> {
        Arc::new(PluginBinding {
            plugin: Arc::clone(&self.plugin),
            opens: ThreadLocal::new(),
            stages: AtomicU32::new(0),
            observer_taken: Arc::clone(&self.observer_taken),
            unimplemented_said: AtomicBool::new(false),
        })
    }
}

/// A plugin bound to one profile: its open decisions per thread and the stages the profile asks of
/// it.
pub struct PluginBinding {
    plugin: Arc<Plugin>,
    opens: ThreadLocal<RefCell<Opens>>,
    stages: AtomicU32,
    observer_taken: Arc<AtomicBool>,
    unimplemented_said: AtomicBool,
}

impl fmt::Debug for PluginBinding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PluginBinding")
            .field("plugin", &self.plugin.name)
            .finish_non_exhaustive()
    }
}

fn phase_slot(phase: Phase) -> usize {
    match phase {
        Phase::Single => 0,
        Phase::Prefill => 1,
        Phase::Decode => 2,
        Phase::Encode => 3,
    }
}

impl PluginBinding {
    pub fn plugin(&self) -> &Arc<Plugin> {
        &self.plugin
    }

    fn state(&self, phase: Phase) -> RefMut<'_, Open> {
        RefMut::map(self.opens.get_or_default().borrow_mut(), |opens| {
            &mut opens.0[phase_slot(phase)]
        })
    }

    /// True for the first scorer or picker adapter made from any bound set of the binder: it
    /// alone forwards the lifecycle, so an event reaches the plugin once at most ([`Binder`]).
    pub(crate) fn take_observer(&self) -> bool {
        !self.observer_taken.swap(true, Ordering::Relaxed)
    }

    #[cold]
    fn say_unimplemented(&self, bound_stages: u32, implemented_stages: u32) {
        if !self.unimplemented_said.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                plugin = self.plugin.name,
                bound_stages,
                implemented_stages,
                "a plugin does not implement a stage its profile binds: the stage takes its fallback"
            );
        }
    }

    fn send(&self, open: &mut Open, budget: &Budget, mut frame: proto::PluginDecide, asked: u32) {
        let inner = &self.plugin.inner;
        let (frame_micros, remaining) = budget.grant_frame(inner.frame);
        if remaining == 0 {
            bump(&inner.tally.budget_spent);
            open.bypass = true;
            return;
        }
        view::stamp(&mut frame, asked, frame_micros, remaining);
        let lane = self.plugin.lane();
        match lane.send(open.decision_id, frame) {
            Ok(at) => {
                open.asked = asked;
                open.frame_micros = frame_micros;
                open.ticket = Some(Ticket {
                    decision_id: open.decision_id,
                    at,
                    deadline: at + Duration::from_micros(u64::from(frame_micros)),
                });
            }
            Err(SendError::NotReady) => {
                lane.ensure_connecting(&inner.runtime);
                bump(&inner.tally.cold);
                open.bypass = true;
            }
            Err(SendError::Full) => {
                bump(&inner.tally.refused);
                open.bypass = true;
            }
        }
    }

    fn ensure_answer(&self, open: &mut Open, shown: Option<&[u32]>) {
        if open.read || open.bypass {
            return;
        }
        if self.plugin.inner.unit.failed_in(open.stamp) {
            // The plugin failed this decision after this frame was sent (the other side of a pair):
            // its answer is not read, so nothing counts twice.
            open.bypass = true;
            return;
        }
        open.read = true;
        let Some(ticket) = open.ticket else {
            open.bypass = true;
            return;
        };
        let mut on_thread = self.plugin.inner.runtime.decision_budget();
        let (lane, waited) = self.wait(ticket, &on_thread);
        self.take(lane, open, ticket, waited, &mut on_thread, shown);
    }

    fn wait(&self, ticket: Ticket, budget: &Budget) -> (&Lane, (Instant, Wait)) {
        let started = Instant::now();
        let until = budget.grant_wait(started, ticket.deadline);
        let lane: &Lane = self.plugin.lane();
        let wait = lane.wait_answer(ticket.decision_id, until);
        (lane, (started, wait))
    }

    fn take(
        &self,
        lane: &Lane,
        open: &mut Open,
        ticket: Ticket,
        (started, wait): (Instant, Wait),
        budget: &mut Budget,
        shown: Option<&[u32]>,
    ) {
        let inner = &self.plugin.inner;
        // The round trip's frame in the sample is the plugin's own, not what the decision had left
        // at the send, which others' draws may have starved.
        let frame = u64::from(inner.frame.frame_micros(u32::MAX));
        match wait {
            Wait::Answered(arrived, decision) => {
                budget.draw(micros(arrived.saturating_duration_since(started)));
                if lane.stalled_between(ticket.at, arrived) {
                    // The I/O thread stalled while this answer was owed: the round trip holds the
                    // host's time and is no sample.
                    bump(&inner.tally.stalls);
                } else {
                    inner.unit.charge(
                        open.stamp,
                        micros(arrived.saturating_duration_since(ticket.at)).max(1),
                        frame,
                    );
                }
                let read = view::read(decision, open.asked, open.count, inner.declared).and_then(
                    |answer| match (shown, answer.pick) {
                        (Some(shown), Some(pick)) if !shown.contains(&pick) => {
                            Err(view::Invalid::Pick)
                        }
                        _ => Ok(answer),
                    },
                );
                match read {
                    Ok(answer) => {
                        for delta in &answer.counters {
                            inner.counters.add(delta.id, delta.by);
                        }
                        if answer.busy {
                            bump(&inner.tally.busy);
                        }
                        inner
                            .tally
                            .declined
                            .fetch_add(u64::from(answer.declined.count_ones()), Ordering::Relaxed);
                        if answer.declined != open.asked {
                            bump(&inner.tally.answered);
                        }
                        open.answer = Some(answer);
                    }
                    Err(why) => {
                        inner.invalid(why);
                        open.bypass = true;
                    }
                }
            }
            Wait::Missed => {
                let before_the_wait = micros(started.saturating_duration_since(ticket.at));
                let given = budget.grant_missed(open.frame_micros, before_the_wait);
                budget.draw(u64::from(open.frame_micros));
                bump(&inner.tally.missed);
                open.bypass = true;
                let stalled = lane.stalled_between(ticket.at, Instant::now());
                let whole = given == frame;
                let spent = inner.unit.charged(open.stamp);
                let own = budget.own_bound(whole, spent, given);
                let miss = Miss::of(stalled, own, given);
                if miss != Miss::Held {
                    // The missed frame's part of the sample is what it was given and used up, never
                    // the wait this thread measured: past the deadline is the thread's lateness.
                    inner.unit.charge(open.stamp, given.max(1), frame);
                }
                match miss {
                    Miss::Own => {
                        bump(&inner.tally.own_misses);
                        inner.unit.fail(inner.now());
                    }
                    Miss::Held => {
                        bump(&inner.tally.stalls);
                        bump(&inner.tally.budget_spent);
                    }
                    Miss::Unread => {
                        bump(&inner.tally.unread);
                        bump(&inner.tally.budget_spent);
                    }
                    Miss::Clamped => bump(&inner.tally.budget_spent),
                }
            }
            Wait::Broken => {
                budget.draw(micros(started.elapsed()));
                open.bypass = true;
            }
        }
    }

    pub(crate) fn open(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        pool: &PoolFacts<'_>,
    ) {
        let mut open = self.state(facts.phase);
        if open.is_open {
            return;
        }
        open.reset();
        open.is_open = true;
        open.count = u32::try_from(candidates.len()).unwrap_or(u32::MAX);
        let inner = &self.plugin.inner;
        // The decision's budget is one per thread: its first open seeds it, and every open of the
        // decision (each side, each plugin) draws on it.
        let mut on_thread = inner.runtime.decision_budget();
        open.stamp = on_thread.open(facts.budget_micros);
        let budget = &*on_thread;
        if inner.unit.enter(open.stamp) {
            open.bypass = true;
            return;
        }
        let now = inner.now();
        if inner.unit.is_open(now) {
            bump(&inner.tally.bypassed);
            open.bypass = true;
            return;
        }
        if facts.budget_micros == 0 {
            bump(&inner.tally.budget_gone);
            inner.unit.fail(now);
            open.bypass = true;
            return;
        }
        if budget.is_spent() {
            bump(&inner.tally.budget_spent);
            open.bypass = true;
            return;
        }
        if open.count > inner.max_candidates {
            bump(&inner.tally.too_many);
            open.bypass = true;
            return;
        }
        let lane = self.plugin.lane();
        let Some(implemented) = lane.stages() else {
            // No decision waits for a connect: the stream opens on the I/O thread behind this one.
            lane.ensure_connecting(&inner.runtime);
            bump(&inner.tally.cold);
            open.bypass = true;
            return;
        };
        let asked = self.stages.load(Ordering::Relaxed);
        let bound = asked & implemented;
        if bound != asked && !self.unimplemented_said.load(Ordering::Relaxed) {
            self.say_unimplemented(asked, implemented);
        }
        if bound == 0 {
            open.bypass = true;
            return;
        }
        open.decision_id = lane.next_id();
        let frame = view::decide(
            open.decision_id,
            facts,
            candidates,
            pool,
            &inner.exposure,
            inner.needs,
        );
        if bound & (FILTER | SCORE) == 0 {
            open.pending = Some(frame);
        } else {
            self.send(&mut open, budget, frame, bound);
        }
    }

    pub(crate) fn close(&self) {
        let inner = &self.plugin.inner;
        let mut opens = self.opens.get_or_default().borrow_mut();
        let mut on_thread = inner.runtime.decision_budget();
        // Every open phase is forgotten and its place in the thread's decision given back before a
        // call into the host, so the thread's next decision finds no phase open.
        let closed = opens.0.each_mut().map(|open| {
            open.is_open.then(|| {
                let unread = open.ticket.filter(|_| !open.read);
                let stamp = open.stamp;
                open.reset();
                on_thread.close();
                (unread, stamp)
            })
        });
        for (unread, stamp) in closed.into_iter().flatten() {
            if let Some(ticket) = unread {
                self.plugin.lane().forget(ticket.decision_id);
            }
            inner.unit.leave(stamp, &on_thread, || inner.now());
        }
    }

    fn answer<'a>(&self, open: &'a mut Open, shown: Option<&[u32]>) -> Option<&'a Answer> {
        self.ensure_answer(open, shown);
        if open.bypass {
            return None;
        }
        open.answer.as_ref()
    }

    pub(crate) fn keep(&self, facts: &RequestFacts<'_>, position: u32) -> Result<bool, Fallback> {
        let mut open = self.state(facts.phase);
        if open.asked & FILTER == 0 {
            return Err(Fallback);
        }
        let answer = self.answer(&mut open, None).ok_or(Fallback)?;
        if !answer.mask_set {
            return Err(Fallback);
        }
        Ok(view::bit(&answer.mask, position))
    }

    pub(crate) fn retain(
        &self,
        facts: &RequestFacts<'_>,
        kept: &mut Vec<u32>,
    ) -> Result<(), Fallback> {
        let mut open = self.state(facts.phase);
        if open.asked & FILTER == 0 {
            return Err(Fallback);
        }
        let answer = self.answer(&mut open, None).ok_or(Fallback)?;
        if !answer.mask_set {
            return Err(Fallback);
        }
        kept.retain(|&i| view::bit(&answer.mask, i));
        Ok(())
    }

    pub(crate) fn score(
        &self,
        facts: &RequestFacts<'_>,
        kept: &[u32],
        out: &mut [f32],
    ) -> Result<TieBand, Fallback> {
        let mut open = self.state(facts.phase);
        if open.asked & SCORE == 0 {
            return Err(Fallback);
        }
        let answer = self.answer(&mut open, None).ok_or(Fallback)?;
        if answer.scores.is_empty() {
            return Err(Fallback);
        }
        for (o, &i) in out.iter_mut().zip(kept) {
            *o = answer.scores.get(i as usize).copied().unwrap_or(0.0);
        }
        Ok(answer.band.map_or(TieBand::NORMALIZED, TieBand))
    }

    /// A pick-only frame carries `-1.0` on a row the filters dropped; a pick outside the rows it
    /// was shown is the plugin's fault.
    pub(crate) fn pick(
        &self,
        facts: &RequestFacts<'_>,
        kept: &[u32],
        scores: &[f32],
    ) -> Result<u32, Fallback> {
        let mut open = self.state(facts.phase);
        if let Some(mut frame) = open.pending.take() {
            if self.plugin.inner.unit.failed_in(open.stamp) {
                open.bypass = true;
            } else {
                frame.scores_in.resize(open.count as usize, -1.0);
                for (&i, &s) in kept.iter().zip(scores) {
                    if let Some(slot) = frame.scores_in.get_mut(i as usize) {
                        // A surviving row never reads below zero.
                        *slot = s.max(0.0);
                    }
                }
                open.named_survivors = true;
                let on_thread = self.plugin.inner.runtime.decision_budget();
                self.send(&mut open, &on_thread, frame, PICK);
            }
        }
        if open.asked & PICK == 0 {
            return Err(Fallback);
        }
        let shown = open.named_survivors.then_some(kept);
        let position = self
            .answer(&mut open, shown)
            .ok_or(Fallback)?
            .pick
            .ok_or(Fallback)?;
        if kept.contains(&position) {
            Ok(position)
        } else {
            Err(Fallback)
        }
    }
}

/// This open marks its phase open and counts the decision before it reads the clock and builds its
/// frame, so it runs under the guard that undoes a half-way open.
impl DecisionScope for PluginBinding {
    fn open(&self, facts: &RequestFacts<'_>, candidates: &[Candidate], pool: &PoolFacts<'_>) {
        let mut half_open = HalfOpen::new(self);
        PluginBinding::open(self, facts, candidates, pool);
        half_open.returned();
    }

    fn close(&self) {
        PluginBinding::close(self);
    }

    fn frame_micros(&self) -> u32 {
        self.plugin.inner.frame.frame_micros(u32::MAX)
    }
}

impl BoundPlugin for PluginBinding {
    fn name(&self) -> &'static str {
        self.plugin.name()
    }

    fn failure(&self) -> Failure {
        self.plugin.failure()
    }

    fn needs(&self) -> Needs {
        self.plugin.needs()
    }

    fn observes(&self) -> EventSet {
        self.plugin.observes()
    }

    fn sized_lease_events(&self) -> EventSet {
        EventSet::NONE.with(EventKind::Issued)
    }

    fn plugin_id(&self) -> usize {
        Arc::as_ptr(&self.plugin) as usize
    }

    fn take_observer(&self) -> bool {
        PluginBinding::take_observer(self)
    }

    fn bound_to(&self, stage: Stage) {
        let bit = match stage {
            Stage::Filter => FILTER,
            Stage::Score => SCORE,
            Stage::Pick => PICK,
        };
        self.stages.fetch_or(bit, Ordering::Relaxed);
    }

    fn keep(&self, facts: &RequestFacts<'_>, position: u32) -> Result<bool, Fallback> {
        PluginBinding::keep(self, facts, position)
    }

    fn retain(&self, facts: &RequestFacts<'_>, kept: &mut Vec<u32>) -> Result<(), Fallback> {
        PluginBinding::retain(self, facts, kept)
    }

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        kept: &[u32],
        out: &mut [f32],
    ) -> Result<TieBand, Fallback> {
        PluginBinding::score(self, facts, kept, out)
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        kept: &[u32],
        scores: &[f32],
    ) -> Result<u32, Fallback> {
        PluginBinding::pick(self, facts, kept, scores)
    }

    fn observe_issued(&self, lease: &Lease, decision: &Decision) {
        let inner = &self.plugin.inner;
        inner.observe(|| view::issued(lease, decision, &inner.exposure));
    }

    fn observe_dispatched(
        &self,
        lease: &Lease,
        _target: &Target,
        side: Side,
        since_decision_micros: u32,
    ) {
        self.plugin
            .inner
            .observe(|| view::dispatched(lease, side, since_decision_micros));
    }

    fn observe_completed(&self, lease: &Lease, outcome: &Outcome) {
        self.plugin
            .inner
            .observe(|| view::completed(lease, outcome));
    }

    fn observe_released(&self, lease: &Lease, reason: ReleaseReason) {
        self.plugin.inner.observe(|| view::released(lease, reason));
    }

    fn observe_membership(&self, change: &Membership<'_>) {
        let inner = &self.plugin.inner;
        let since = view::since_of(change);
        if since > PROTOCOL_MIN && inner.peer.spoken.stands_under(since) {
            return;
        }
        inner.observe(|| view::membership(change));
    }

    fn observe_signal(&self, signal: &Signal<'_>) {
        let inner = &self.plugin.inner;
        inner.observe(|| view::signal(signal, inner.now()));
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/plugins/grpc/plugin/tests.rs"]
mod tests;
