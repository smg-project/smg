//! The controller's gRPC service (`docs/design-controller.md`, "On main,
//! call by call"): the one implementation of
//! `smg.policy.v1.GrandCentral`, mounted on every listener beside the
//! health service, one instance a listener, holding that listener's scopes.
//!
//! `Leader` is served, on every listener and by every replica, to a caller
//! with a principal or with none. `Session` and `Decide` are served to a
//! gateway ([`session`], [`decide`]); the leader serves the control scope's
//! three registration calls, the watch of the worker rows
//! ([`watch_workers`]) and the operators' snapshot of those rows and of
//! the spec's status ([`snapshot`]), and Explain reads its deciders' recent
//! samples. A standby serves that watch too, while it is synced with its
//! leader's log. The leader serves `StepDown` too (the planned hand-over
//! of its lease), and a standby's `Replicate` on the replication scope
//! ([`Replication`]). A controller given a spec source serves
//! `GetPolicySpec` on the control scope, and `ApplyPolicySpec` and
//! `RollbackPolicySpec` beside it where it leads. Every other call is
//! refused:
//! `PERMISSION_DENIED` where the listener mounts none of the call's scopes
//! (the contract: the scope does not cover the RPC), `UNAUTHENTICATED`
//! where it does and the listener's layer placed no principal on the call
//! ([`principal`]), and `UNIMPLEMENTED` where one stands, the call is a
//! spec call and the controller was started with no spec source. A served
//! call runs behind [`Service::admit`], acts for the principal it hands
//! back and for no other peer, and adds what it reads to [`Shared`], which
//! [`Shared::new`] alone builds.
//!
//! The leader serves `WatchRegime` on the control scope too
//! ([`watch_regime`]): the overload word of each model and zone, for an
//! autoscaler.
//!
//! A spec source that is a file takes no write, since no call writes a
//! file: `ApplyPolicySpec` answers a dry run's verdict with nothing applied
//! and an enforce `read_only`, and `RollbackPolicySpec` answers
//! `read_only`. An audit writes no file and is served there: its composed
//! document enters beside the file, which from then on states the audit's
//! base and not what runs. A spec store takes an enforce: the document is
//! persisted, then applied as the next generation. It takes a rollback to a
//! generation on file, whose document runs again as the next generation,
//! and `GetPolicySpec` answers a generation on file by its number. One dry
//! run runs at a time and one write, and a call past the ones that wait
//! their turn is told to ask again.

use std::{
    future::Future,
    io, mem,
    sync::{Arc, OnceLock},
    task::{Context, Poll},
    time::{Duration, Instant, SystemTime},
};

use prost::Message as _;
use smg_worker::load::state::LoadReceiver;
use tokio::{sync::watch, time::timeout};
use tonic::{
    codegen::http,
    server::NamedService,
    service::{interceptor::InterceptedService, Routes},
    Code, Request, Response, Status, Streaming,
};
use tracing::info;

#[cfg(feature = "discovery")]
use super::workers::membership::ReplicaMembershipWriter;
use super::{
    config::{self, Scope},
    decide::{self, Streams},
    decision_slots::{self, DecisionSlots, Reads},
    floor::{Floors, Told},
    gateways::{Gateways, Presence, Refused, SessionPlace},
    hello_pages::{self, Asserted, KeysRead, Pages, Pinned},
    lifecycle::{self, OwnFailed},
    policy::generations::{
        Format, Generations, SpecRejected, Unanswered, DRY_RUNS_WAITING, WRITES_WAITING,
    },
    principal::{self, Layer, Principal},
    replication::{
        election::{
            self, ElectionNotifier, ElectionObservation, Leader, Leadership, LeasePlace, NotLed,
            Running,
        },
        standby::{Follower, Lag, Lapse},
        Batches, Replication, Wakes,
    },
    session,
    snapshot::{self, SnapshotQuery},
    wire,
    workers::{
        membership::MembershipCalls,
        watch_regime::{self, Regimes, Seats},
        watch_workers::{self, Feed, Readers, Source, Start, Watching},
    },
    PROTOCOL_FLOOR, PROTOCOL_VERSION,
};
use crate::{
    document::{
        operator::{DryRun, EnforceOutcome, EnforceRefused, NeedsRow},
        spec::Digest,
    },
    engine::{explain::DecisionRecord, framework::Engine, in_process::Turned, view::WorkerId},
    service::{
        elector::{Elector, Take},
        proto::{
            self,
            grand_central_server::{GrandCentral, GrandCentralServer},
        },
        replication::{Log, NotLeading},
    },
    stages::registry::StageRegistry,
    store::{GatewayId, Hand, MemoryStore},
    tracking::lease::ReleaseReason,
    worker_host::{Members, Objects},
};

/// A leader's refusal in the instant between its take of the lease and its
/// store's entry into the term.
const NOT_IN_TERM: &str = "this replica leads a term its store has not entered yet";

/// A leader's refusal where its take started no term in its store's log:
/// the log followed a term at or above the one taken. The election leaves
/// that lease in the take's step, or keeps it where no term is left to take.
const NO_TERM_LED: &str =
    "this replica holds the lease and its store leads no term: this call is not served until a later take";

/// A leader's refusal of a call admitted under a take its store has since
/// passed: the fence was read before the later take, the log after it. A
/// moment: the next call reads the later term.
const TAKE_OVER: &str =
    "this replica's store leads a later term than this call was admitted under: retry";

/// A leader's refusal of an audit under a file whose replica stopped
/// leading under the call's turn, or leads under another term by then:
/// nothing was entered. A moment: the next call is refused by the leader's
/// name, or served under the later term.
const LEAD_ENDED: &str = "this replica's lead ended under this call and nothing was entered: retry";

/// The refusal of a watch and of the operators' snapshot by a replica that
/// does not lead and is not synced with a leader's log: a standby behind
/// its leader, and a replica that follows none.
const NOT_SYNCED: &str = "this replica does not lead and is not synced with a leader's log";

/// The refusal of a call that writes by a replica that does not lead
/// ([`Shared::writes_under`]).
const DOES_NOT_LEAD: &str = "this replica does not lead";

/// A standby's refusal of an operators' snapshot whose take a term's start
/// landed under: its header would name a term the rows were not all read
/// under. A moment: the next call reads the later term.
const TERM_STARTED: &str =
    "this replica's store follows a later term than this call was admitted under: retry";

/// A regime stream's refusal by a replica that does not lead.
const STANDBY_REGIME: &str =
    "this replica does not lead: a standby's regime stream is not served by this build";

/// The longest a `StepDown` waits for a standby to hold the log's head: a
/// `wait_ms` above it is refused by the field's name.
const STEP_DOWN_WAIT: Duration = Duration::from_secs(30);

/// The refusal of a `StepDown` whose successor's name no standby can
/// state ([`names_a_standby`]). It does not say the name back.
const SUCCESSOR_FORM: &str = "successor: a standby's controller id holds letters, digits, '.', '_' and '-' alone, in 253 bytes at most";

/// Whether `name` can be a standing standby's. A standby's stream stands
/// under its principal, which its hello states again as its controller
/// id. So the name has a controller id's form ([`config::id_formed`])
/// and a principal's length at the most ([`principal::NAME_MAX`]).
fn names_a_standby(name: &str) -> bool {
    name.len() <= principal::NAME_MAX && config::id_formed(name)
}

/// The path the transport routes the `Decide` call by.
const DECIDE_PATH: &str = "/smg.policy.v1.GrandCentral/Decide";

/// The contract's service behind two bounds on a message as received: a
/// `Decide` frame's own on that call ([`wire::MAX_FRAME`]), the
/// transport's on every other.
#[derive(Clone)]
struct ByCall<S> {
    decide: S,
    rest: S,
}

impl<S, B> tonic::codegen::Service<http::Request<B>> for ByCall<S>
where
    S: tonic::codegen::Service<http::Request<B>>,
{
    type Response = S::Response;
    type Error = S::Error;
    type Future = S::Future;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        // Either side may take the next request: both are asked.
        match self.decide.poll_ready(cx) {
            Poll::Ready(Ok(())) => self.rest.poll_ready(cx),
            other => other,
        }
    }

    fn call(&mut self, request: http::Request<B>) -> Self::Future {
        if request.uri().path() == DECIDE_PATH {
            self.decide.call(request)
        } else {
            self.rest.call(request)
        }
    }
}

impl<S: NamedService> NamedService for ByCall<S> {
    const NAME: &'static str = S::NAME;
}

/// What every listener's instance of the service reads. A step that serves
/// a call adds its state here.
pub(crate) struct Shared {
    /// This controller's id.
    pub(crate) controller_id: String,
    /// Who leads: the controller's one fence, the identity it elects under,
    /// the election's last sight of the lease and the store's log, behind
    /// one reader. A call asks it through the methods of this state that
    /// pass on, each at its own instant.
    lead: Leadership,
    /// The controller's store: what the calls feed and read, and the run
    /// loop's tasks with them. No method of this state returns it, owned or
    /// lent.
    store: Arc<MemoryStore>,
    /// Who is present: the gateways a `Session` welcomed, over this fence
    /// and this store.
    pub(crate) gateways: Arc<Gateways>,
    /// The spec's generations over that store: the door a spec source
    /// applies through, and the document the spec calls read.
    pub(crate) generations: Arc<Generations>,
    /// How long a `Session` stream may stand with no `Hello`.
    pub(crate) hello_deadline: Duration,
    /// The membership door over that store: the control scope's
    /// registration calls, and the writes of the replica's own discovery.
    pub(crate) door: Arc<MembershipCalls>,
    /// The replica's worker objects: what a standby's applier lays its
    /// leader's rows as, and what the door decides a row's write over.
    pub(crate) objects: Arc<Objects<Members>>,
    /// The replication scope's calls over that store and its log.
    pub(crate) replication: Replication,
    /// The threads the decisions run on, a model's on one.
    pub(crate) deciders: DecisionSlots,
    /// The decide streams each gateway holds open.
    pub(crate) streams: Arc<Streams>,
    /// The run loop's word that the listeners close: `true` from the end
    /// of the drain's settle window on. An open decide stream ends at it.
    /// The drain alone says it: a listener holds this receiver.
    pub(crate) stop: watch::Receiver<bool>,
    /// The log that store journals to: what a standby's applier is built
    /// over ([`Self::follower`]). No method of this state returns it, owned
    /// or lent.
    log: Arc<Log>,
    /// The feed of that log, with the wake of its watched writes: what a
    /// watch of the rows reads. No method of this state returns it, owned
    /// or lent.
    feed: Feed,
    /// The term this replica leads, if it leads one, told at a change alone
    /// by the run loop's one task: how an idle watch learns its replica
    /// stopped leading, and a task of the lead that another term began.
    /// That task alone tells it: a listener holds this receiver, whose
    /// clone has seen no word, and marks its own seen where it hears from
    /// its start on.
    pub(crate) role: watch::Receiver<Option<u64>>,
    /// Who reads the rows of that feed and can share its kept cut: the
    /// watches, within the bounds of a watch's open, and the operators'
    /// snapshots in their turn, one taken at a time off the runtime's
    /// workers.
    pub(crate) readers: Arc<Readers>,
    /// A gateway's term floor above this replica's term, on its way to the
    /// election.
    pub(crate) floors: Floors,
    /// The load monitor's channel, as a deciding thread holds it: a tick
    /// of a regime stream reads the snapshot that stands on it.
    pub(crate) loads: LoadReceiver,
    /// Who holds a `WatchRegime` stream open, and the shortest interval a
    /// stream is given.
    pub(crate) regimes: Seats,
    /// Whether this replica follows its leader in sync: who leads, and how
    /// far behind its leader this replica is while it follows one. The
    /// standby writes that lag, through the one writer the bind made with
    /// it, and this state reads it. The lag holds the bound a standby reads
    /// synced under ([`synced_within`](super::replication::standby::synced_within)): the
    /// bind makes it once, where the configuration is known. A watch of the
    /// rows holds this reader too ([`Self::watch`]).
    follows: Arc<Follows>,
    /// The election's door, from the election's start on
    /// ([`Self::elect`]): where a `StepDown` says the planned hand-over.
    election: OnceLock<ElectionNotifier>,
}

impl Shared {
    /// The one place a `Shared` is built: a step that serves a call adds
    /// its state as a field and fills it here, from these arguments where
    /// it can, so the other builders do not change. The identity and the
    /// fence are `elector`'s, so no instance answers under an identity
    /// another fence guards. A spec document names the stages `catalog`
    /// holds, and its door is built under that fence where `place`, the
    /// lease's, is one another replica can take
    /// ([`Generations::stating`]): no later step puts it there.
    /// `deciders` is how many threads decide. The store comes with the
    /// log it journals to and that log's feed, the three one place builds
    /// ([`journaled`](super::replication::journaled)), and with the holder
    /// of the replica's worker objects, whose rows stand in that store: the
    /// deciders decide over their lists. The run loop's side comes as a
    /// listener holds it: the receivers of the election's sight of the
    /// lease, of the listeners' close and of the role's word, each word's
    /// sender with its one writer, and the standby's lag, made once from
    /// the configured interval.
    ///
    /// # Errors
    ///
    /// A deciding thread could not be started.
    pub(crate) fn new(
        controller_id: String,
        address: String,
        elector: &Elector,
        (standing, stop, role, lag): (
            watch::Receiver<ElectionObservation>,
            watch::Receiver<bool>,
            watch::Receiver<Option<u64>>,
            Arc<Lag>,
        ),
        (store, log, feed, objects, loads): (
            Arc<MemoryStore>,
            Arc<Log>,
            Feed,
            Arc<Objects<Members>>,
            LoadReceiver,
        ),
        (catalog, place): (Arc<StageRegistry>, &LeasePlace),
        deciders: usize,
    ) -> io::Result<Self> {
        // The sweep's clock carries the pass of the trees the worker objects
        // were handed, and its read of the block sizes in their KV tables.
        let gateways = Gateways::new(
            session::GRACE_PERIOD,
            session::PRESENT_MAX,
            elector.fence(),
            Arc::clone(&store),
        );
        let gateways = gateways.keeping(objects.sent_trees());
        let gateways = Arc::new(gateways.reading(objects.kv_tables()));
        // The store's word to the engine asks this replica's worker objects.
        // It is given here, ahead of the deciders' start and of any hand: a
        // word the store was given before fails a debug build.
        let kept = lifecycle::tells(&store, &objects);
        debug_assert!(
            kept,
            "the store held a word to the engine before its replica's"
        );
        // The reader of who leads is built ahead of the deciders: what each
        // of them reads holds a copy of it.
        let lead = Leadership::new(
            controller_id.clone(),
            address,
            elector,
            standing,
            Arc::clone(&log),
        );
        let deciders = DecisionSlots::start(
            deciders,
            decision_slots::QUEUE_DEPTH,
            &Reads {
                store: Arc::clone(&store),
                objects: Arc::clone(&objects),
                loads: loads.clone(),
                lead: lead.clone(),
                clock: Arc::new(Instant::now),
                counts: Arc::default(),
            },
        )?;
        // The door states each generation's overload switch on the worker
        // objects the deciding threads read. Under a lease another replica
        // can take it stands under this replica's fence from its first
        // instant.
        let generations = Arc::new(Generations::stating(
            Arc::clone(&store),
            catalog,
            Arc::clone(&objects),
            place.is_shared().then(|| elector.fence()),
            Arc::clone(&lag),
        ));
        // The open of a watch and each step of a standby's open watch ask
        // one reader whether this replica follows its leader in sync.
        let follows = Arc::new(Follows {
            lead: lead.clone(),
            lag,
        });
        Ok(Self {
            lead,
            controller_id,
            generations: Arc::clone(&generations),
            objects: Arc::clone(&objects),
            // The door decides a row's write over the worker objects its
            // deciding threads read.
            door: Arc::new(MembershipCalls::new(
                Arc::clone(&store),
                Arc::clone(&log),
                Arc::clone(&objects),
            )),
            // A standby's first copy is cut from the same objects.
            replication: Replication::new(
                Arc::clone(&store),
                Arc::clone(&log),
                elector.fence(),
                objects,
                Wakes::new(feed.moved(), role.clone()),
            )
            .telling(Arc::clone(&generations)),
            follows,
            store,
            gateways,
            hello_deadline: session::HELLO_DEADLINE,
            deciders,
            streams: Arc::new(Streams::new(decide::MAX_STREAMS)),
            stop,
            // The feed's readers are built over it: as many principals
            // watch as may be present, and the snapshots wait their turn.
            readers: Arc::new(Readers::of(
                feed.clone(),
                session::PRESENT_MAX,
                snapshot::SNAPSHOTS_WAITING,
            )),
            log,
            feed,
            role,
            floors: Floors::default(),
            loads,
            regimes: Seats::new(session::PRESENT_MAX),
            election: OnceLock::new(),
        })
    }

    /// This state where the load monitor polls every `every`: a regime
    /// stream's frames leave no faster ([`Seats::polled_every`]). The bind
    /// says it once, ahead of the first listener.
    #[must_use]
    pub(crate) fn polling(mut self, every: Duration) -> Self {
        self.regimes.polled_every(every);
        self
    }

    /// Starts the election thread over `elector` for this state: the term
    /// goes to its store at every take, each step's sight of the lease to
    /// `standing`, and the election's door to the three that say a word
    /// through it: the floors, a term a gateway saw, the deciders, the
    /// planned hand-over at a term's mark, and a `StepDown`, the planned
    /// hand-over an operator asks for ([`Self::hand_over`]).
    ///
    /// The feed's task is started here too, ahead of that thread
    /// ([`Feed::start`]), on the runtime of this call: the serve's. So it
    /// lives at the replica's first take, and looks at an unproven list
    /// from there whether a gateway watches or none does.
    ///
    /// # Errors
    ///
    /// The election's thread could not be started.
    pub(crate) fn elect(
        &self,
        mut elector: Elector,
        standing: watch::Sender<ElectionObservation>,
    ) -> io::Result<Running> {
        // No watch is waited for: the list a first take leaves unproven
        // settles by this task's looks, and a gateway that comes back
        // behind them is held by none.
        self.feed.start(self.role.clone(), Arc::clone(&self.store));
        // At a take the door is its source's again, and a replica that
        // deferred its start's document applies it at its first one, behind
        // the stamp and under the fence: a take that never leads publishes
        // nothing.
        let documents = Arc::clone(&self.generations);
        elector.at_take(move || documents.at_take());
        let election = election::start(elector, Arc::clone(&self.store), standing)?;
        let door = election.door();
        self.floors.open(door.clone());
        // Set once, when the election runs: a second start changes nothing.
        let _ = self.election.set(door.clone());
        self.deciders
            .leave_through(move |term| door.hand_over(term));
        Ok(election)
    }

    /// Says the planned hand-over of the lease held under `term` to the
    /// election ([`ElectionNotifier::hand_over`]): its holder closes the
    /// fence, releases the lease and takes none for one lease duration. A
    /// replica that no longer holds the lease under that term keeps on as
    /// it is. Before the election runs nobody leads, and the word is said
    /// to no one.
    pub(crate) fn hand_over(&self, term: u64) {
        if let Some(door) = self.election.get() {
            door.hand_over(term);
        }
    }

    /// The same hand-over for the successor a `StepDown` named. The name
    /// is kept for the ends of the standbys' streams, and the word is said
    /// in that one step ([`Replication::names`]). The election answers the
    /// word behind its leave ([`ElectionNotifier::hand_over_told`]). So a
    /// stream ends with the name once the release is written, or its write
    /// failed. A second name under the term says no word: the first stands.
    pub(crate) fn hand_over_to(&self, term: u64, successor: String) {
        if let Some(door) = self.election.get() {
            let say = |left| door.hand_over_told(term, left);
            self.replication.names(term, successor, say);
        }
    }

    /// A stream this standby stood on ended under `ended`. Where the leader
    /// that left names a successor there ([`nomination`]), the election is
    /// told whether the name is this replica's own, with the take and term
    /// the leader states it left. A leader of an older build states none:
    /// the name goes with `dialed`, what this replica dialed
    /// ([`Take::counts_for`]). An end that names nobody says
    /// nothing, and so does every end at a replica of an earlier build.
    pub(crate) fn stream_ended(&self, ended: &Status, dialed: (Take, u64)) {
        if let (Some((named, left)), Some(door)) = (nomination(ended), self.election.get()) {
            let (take, under) = left.unwrap_or(dialed);
            door.named(named == self.controller_id, under, take);
        }
    }

    /// The term this replica leads under at `now`, or `None`: one read of
    /// its fence ([`Leadership::leading`]). It asks no log: a call that
    /// needs a led store asks [`Self::led`].
    pub(crate) fn leading(&self, now: Instant) -> Option<u64> {
        self.lead.leading(now)
    }

    /// Who leads, by the fence's verdict at `now`
    /// ([`Leadership::leader`]).
    pub(crate) fn leader(&self, now: Instant) -> Leader {
        self.lead.leader(now)
    }

    /// Who leads, for a replica whose fence read closed
    /// ([`Leadership::leader_elsewhere`]).
    pub(crate) fn leader_elsewhere(&self) -> Leader {
        self.lead.leader_elsewhere()
    }

    /// What the standby's lag reads at `now`, by one read of it
    /// ([`Lag::read`]): the age of the last frame at the head, and when the
    /// sync lapses with no further such frame. `None` where the lag holds
    /// no frame. The `Leader` call says a follower's `synced` and its lag
    /// by this read, and leaves it out of its answer for a replica that
    /// leads.
    pub(crate) fn sync(&self, now: Instant) -> Option<(Duration, Lapse)> {
        self.follows.lag.read(now)
    }

    /// The term this replica leads under at `now`, once its store leads it
    /// ([`Leadership::led`]).
    ///
    /// # Errors
    ///
    /// The fence is closed at `now`, or the store's log does not lead the
    /// term the fence shows.
    pub(crate) fn led(&self, now: Instant) -> Result<u64, NotLed> {
        self.lead.led(now)
    }

    /// The term a call that writes is admitted under at `now`: the one
    /// this replica leads, once its store leads it ([`Self::led`]). A
    /// replica that does not lead refuses `FAILED_PRECONDITION`
    /// ([`not_led`]). [`Service::leading`] is this read, and says which
    /// calls it guards.
    fn writes_under(&self, now: Instant) -> Result<u64, Status> {
        self.led(now)
            .map_err(|refused| not_led(refused, Code::FailedPrecondition, DOES_NOT_LEAD))
    }

    /// `RegisterWorker` by `by`, through the membership door. The door
    /// reads the term it writes under here, at its own instant
    /// ([`Self::writes_under`]): no caller pairs the two.
    pub(crate) fn register_worker(
        &self,
        by: &Principal,
        request: &proto::RegisterWorkerRequest,
    ) -> Result<proto::WorkerEvent, Status> {
        let leading = || self.writes_under(Instant::now());
        self.door.register(by, leading, request)
    }

    /// `PatchWorker` by `by`, through the membership door, under the term
    /// of [`Self::register_worker`].
    pub(crate) fn patch_worker(
        &self,
        by: &Principal,
        request: &proto::PatchWorkerRequest,
    ) -> Result<proto::WorkerEvent, Status> {
        let leading = || self.writes_under(Instant::now());
        self.door.patch(by, leading, request)
    }

    /// `DeregisterWorker` by `by`, through the membership door, under the
    /// term of [`Self::register_worker`].
    pub(crate) fn deregister_worker(
        &self,
        by: &Principal,
        request: &proto::DeregisterWorkerRequest,
    ) -> Result<proto::WorkerEvent, Status> {
        let leading = || self.writes_under(Instant::now());
        self.door.deregister(by, leading, request)
    }

    /// The writer of the replica's own discovery: the membership door
    /// under the replica's own principal. Each of its writes is admitted
    /// as a control call's is, under the term this replica's store leads,
    /// read at that write ([`Self::writes_under`]).
    #[cfg(feature = "discovery")]
    pub(crate) fn replica_writer(self: &Arc<Self>) -> ReplicaMembershipWriter {
        let own = Arc::clone(self);
        ReplicaMembershipWriter::new(
            Arc::clone(&self.door),
            Principal::replica(&self.controller_id),
            move || own.writes_under(Instant::now()),
        )
    }

    /// The gateways that answered a pushed document, as `GetPolicySpec`
    /// lists them ([`Gateways::answers`]): each row in the wire's form.
    /// The rows are copied under the presence table's lock, which no
    /// session holds across a wait.
    pub(crate) fn spec_acks(&self) -> Vec<proto::GatewayAckRow> {
        let answers = self.gateways.answers();
        answers.into_iter().map(wire::ack_row).collect()
    }

    /// The regime frames of `models` at `now`: one pass over the replica's
    /// worker objects ([`watch_regime::read`]), under the spec's
    /// `generation`. The load monitor's snapshot is taken off its channel
    /// as a deciding thread takes it, and held for the one pass.
    pub(crate) fn regimes(
        &self,
        models: &[String],
        generation: u64,
        now: Instant,
    ) -> Vec<proto::Regime> {
        let loads = Arc::clone(&self.loads.borrow());
        watch_regime::read(&self.objects, &loads, models, generation, now)
    }

    /// A receiver of the election's sights of the lease
    /// ([`Leadership::steps`]).
    pub(crate) fn steps(&self) -> watch::Receiver<ElectionObservation> {
        self.lead.steps()
    }

    /// The holder identity this replica elects under.
    pub(crate) fn identity(&self) -> &str {
        self.lead.identity()
    }

    /// The list of the turns of the tickets `gateway` holds in the engine
    /// of this state's store: what the gateway's session tells
    /// ([`Turned`]).
    pub(crate) fn turned_of(&self, gateway: GatewayId) -> Arc<Turned> {
        self.store
            .with_snapshot(|world| world.front().turned_of(gateway))
    }

    /// Counts `frames` frames that a session wrote, each naming one lease
    /// to be put out, in the engine of this state's store: a count of its
    /// log alone.
    pub(crate) fn named_sent(&self, frames: usize) {
        self.store
            .with_snapshot(|world| world.front().named_sent(frames));
    }

    /// A stream's hand at the leases' files of this state's store, opened
    /// for `gateway`'s frames: the one place a [`LeaseHand`] is made.
    pub(crate) fn hand(&self, gateway: GatewayId) -> LeaseHand {
        LeaseHand {
            store: Arc::clone(&self.store),
            hand: Hand::new(gateway),
            objects: Arc::clone(&self.objects),
            own_failed: OwnFailed::default(),
        }
    }

    /// A standby's applier over this state's store, the log that store
    /// journals to and the replica's worker objects ([`Follower::new`]).
    pub(crate) fn follower(&self) -> Follower {
        Follower::new(
            Arc::clone(&self.store),
            Arc::clone(&self.log),
            Arc::clone(&self.objects),
        )
    }

    /// The term of this state's store ([`MemoryStore::term`]).
    pub(crate) fn store_term(&self) -> u64 {
        self.store.term()
    }

    /// The sampled decision `record` as the `Explain` call carries it
    /// ([`explained`]), over the engine of the store's world at this read
    /// ([`MemoryStore::deciding`]).
    pub(crate) fn explained(
        &self,
        record: DecisionRecord,
        request_id: Vec<u8>,
        gateway_id: String,
    ) -> proto::DecisionRecord {
        self.store
            .deciding(|world| explained(record, world.spec().engine(), request_id, gateway_id))
    }

    /// Opens a watch of the worker rows for `by`, admitted under `term`,
    /// from `start` and for `models`: the term this replica leads, or none
    /// on a standby that is synced with its leader's log. The stream reads
    /// this state's store, worker objects, feed and fence, and takes its
    /// place among the feed's readers ([`watch_workers::open`]). A watch
    /// under no term asks at each step what its open asked: whether this
    /// replica still follows its leader in sync ([`Follows::at`]).
    ///
    /// # Errors
    ///
    /// The readers' refusal of a watch past one of their ceilings.
    pub(crate) fn watch(
        &self,
        term: Option<u64>,
        by: &Principal,
        start: Start,
        models: &[String],
    ) -> Result<Watching, Status> {
        // The role's word as it stands at the open is seen: the watch
        // ends at a word told from here on, whatever the word before it.
        let mut role = self.role.clone();
        role.mark_unchanged();
        let source = Source {
            store: Arc::clone(&self.store),
            objects: Arc::clone(&self.objects),
            feed: self.feed.clone(),
            fence: self.lead.fence(),
            role,
            term,
            follows: Arc::clone(&self.follows),
        };
        watch_workers::open(source, &self.readers, by, start, models.to_vec())
    }

    /// Takes the snapshot `asked` for, as this replica holds it under
    /// `term` ([`snapshot::taken`]): the term it leads, or the one its
    /// store follows on a standby. The term is the one its caller read:
    /// the act reads no lead, before the take or behind it. One snapshot is
    /// taken at a time, off the runtime's workers, in the turn of the feed's
    /// readers ([`snapshot::in_turn`]), and its rows come by one of the
    /// roads of [`snapshot::read`]. The readers let the feed's kept cut go
    /// at the last call out, where no watch is open to share it.
    ///
    /// # Errors
    ///
    /// As many calls wait their turn as may, the take did not end, or the
    /// take's own refusal.
    pub(crate) async fn snapshot(
        self: &Arc<Self>,
        asked: SnapshotQuery,
        term: u64,
    ) -> Result<proto::Snapshot, Status> {
        let shared = Arc::clone(self);
        let take = move || {
            let loads = Arc::clone(&shared.loads.borrow());
            let held = snapshot::Held {
                objects: &shared.objects,
                store: &shared.store,
                loads: &loads,
                gateways: &shared.gateways,
                streams: &shared.streams,
            };
            snapshot::taken(
                &asked,
                term,
                &shared.controller_id,
                || snapshot::read(&asked, &shared.readers, (&shared.objects, &shared.store)),
                &held,
                &shared.generations,
                Instant::now(),
            )
        };
        snapshot::in_turn(&self.readers, take).await?
    }

    /// `gateway`'s presence at `now`, as a decide stream holds it
    /// ([`Gateways::presence`]). A stream asks at its open where this
    /// replica leads, and at the first request that spends a credit under a
    /// term the stream is not placed under, each time behind its own read
    /// of the fence. The table reads the fence again under its lock, at the
    /// same `now`, and then the row: the term a stream is placed under is
    /// its own read's, and a write of the elector can fall between the two
    /// reads.
    ///
    /// # Errors
    ///
    /// `FAILED_PRECONDITION` with [`decide::NO_SESSION`]: the gateway is not
    /// present.
    pub(crate) fn present(&self, gateway: GatewayId, now: Instant) -> Result<Presence, Status> {
        self.gateways
            .presence(gateway, now)
            .ok_or_else(|| Status::failed_precondition(decide::NO_SESSION))
    }

    /// The seat of `gateway`'s session at `now` under `term`, the session's
    /// own read of the fence, with `subject` the name its key stands for
    /// ([`Gateways::welcome`]).
    ///
    /// # Errors
    ///
    /// The presence table's refusal of the seat.
    pub(crate) fn welcome(
        &self,
        gateway: GatewayId,
        subject: &str,
        term: u64,
        now: Instant,
    ) -> Result<SessionPlace, Refused> {
        self.gateways.welcome(gateway, subject, term, now)
    }

    /// Wait for a higher term if this gateway may hold leases from a previous run of this term.
    pub(crate) async fn welcome_term(
        &self,
        gateway: GatewayId,
        term: u64,
        now: Instant,
        may_hold_leases: bool,
    ) -> Result<(u64, Instant), Status> {
        if !may_hold_leases || !self.log.alone() || self.gateways.presence(gateway, now).is_some() {
            return Ok((term, now));
        }
        let refused = || {
            Status::failed_precondition(format!(
                "the gateway may hold leases from term {term}. Say Hello again under a later term"
            ))
        };
        match self.floors.say(term, term) {
            Told::Said | Told::Kept => {}
            Told::Spent { .. } | Told::Past { .. } => return Err(refused()),
        }
        let later = async {
            let mut steps = self.steps();
            loop {
                let now = Instant::now();
                if let Some(next) = self.leading(now).filter(|&next| next > term) {
                    break Ok((next, now));
                }
                steps.changed().await.map_err(|_| refused())?;
            }
        };
        timeout(self.hello_deadline, later)
            .await
            .map_err(|_| refused())?
    }

    /// The seat of the session of a `Hello` that speaks `protocol` and
    /// states `locality` ([`Self::welcome`]), with both kept in the
    /// gateway's row for the operators' snapshot ([`SessionPlace::said`]).
    /// The zone is the locality's, and none where the `Hello` states no
    /// locality.
    ///
    /// # Errors
    ///
    /// The presence table's refusal of the seat.
    pub(crate) fn welcome_hello(
        &self,
        gateway: GatewayId,
        subject: &str,
        (protocol, locality): (u32, Option<&proto::Locality>),
        term: u64,
        now: Instant,
    ) -> Result<SessionPlace, Refused> {
        let seat = self.welcome(gateway, subject, term, now)?;
        seat.said(protocol, locality.map_or("", |said| said.zone.as_str()));
        Ok(seat)
    }

    /// The presence table's task until `stop`: the sweep, and what rides
    /// its clock ([`Gateways::run`]). Of the shared state, the task holds
    /// the table alone.
    pub(crate) fn presence_task(
        &self,
        stop: watch::Receiver<bool>,
    ) -> impl Future<Output = ()> + Send + use<> {
        let gateways = Arc::clone(&self.gateways);
        async move { gateways.run(stop).await }
    }
}

/// A stream's hand at the leases' files of its replica's store: the store's
/// own hand ([`Hand`]) with the store whose files take its frames. The
/// store's hand names no store, and a frame goes to the files of the store
/// the hand is handed through. This type keeps the two together, and
/// [`Shared::hand`] alone makes one. It holds the replica's worker objects
/// too: a completion under a gateway's own id goes to no file, and is
/// recorded on its worker's object where the frame is read. A session's
/// hand lives as long as its session, so it keeps the session's count of
/// such ends.
pub(crate) struct LeaseHand {
    /// The store whose files take the hand's frames.
    store: Arc<MemoryStore>,
    /// The store's own hand, opened for one gateway's frames.
    hand: Hand,
    /// The replica's worker objects, the ones the store's word to the
    /// engine asks ([`lifecycle::tells`]).
    objects: Arc<Objects<Members>>,
    /// The failed ends this hand's session recorded under its gateway's
    /// own ids, a worker ([`OwnFailed`]). A hand that reads no completion
    /// keeps it empty.
    own_failed: OwnFailed,
}

impl LeaseHand {
    /// A `Dispatched` frame of the hand's gateway, handed on with `now`
    /// ([`lifecycle::dispatched`]): a lease the frame moves to dispatched
    /// is dated at `now`.
    ///
    /// # Errors
    ///
    /// The frame reads wrong: it is refused by its field's name.
    pub(crate) fn dispatched(&self, frame: &proto::Dispatched, now: Instant) -> Result<(), Status> {
        lifecycle::dispatched(&self.store, &self.hand, frame, now)
    }

    /// A `Completed` frame of the hand's gateway
    /// ([`lifecycle::completed`]). The answer names a worker once a
    /// session: the one whose failed end under an own id is the first the
    /// session's bound keeps from a breaker.
    ///
    /// # Errors
    ///
    /// The frame reads wrong: it is refused by its field's name.
    pub(crate) fn completed(
        &mut self,
        frame: &proto::Completed,
    ) -> Result<Option<WorkerId>, Status> {
        let said = &mut self.own_failed;
        lifecycle::completed(&self.store, &self.hand, &self.objects, said, frame)
    }

    /// A `Released` frame of the hand's gateway ([`lifecycle::released`]).
    ///
    /// # Errors
    ///
    /// The frame reads wrong: it is refused by its field's name.
    pub(crate) fn released(&self, frame: &proto::Released) -> Result<(), Status> {
        lifecycle::released(&self.store, &self.hand, frame)
    }

    /// Gives up `ticket`, which an answer to the hand's gateway minted
    /// and which did not leave ([`lifecycle::ticket_given_up`]).
    pub(crate) fn unheard(&self, ticket: u64) {
        lifecycle::ticket_given_up(&self.store, self.hand.gateway(), ticket);
    }

    /// Reads a step of the workers those pages name by their keys, where
    /// the hand's store lists none under a page's id
    /// ([`Pages::follow_keys`]): asked ahead of the restore's first step,
    /// until it answers a step that was not whole.
    pub(crate) fn follow_keys(&self, pages: &mut Pages, read: &mut KeysRead) -> bool {
        pages.follow_keys(&self.store, read)
    }

    /// The inverse rule of the pages the hand's gateway said behind its
    /// `Hello` ([`hello_pages::release_unlisted`]). `states_all` is that
    /// `Hello`'s word that it and its pages state all the gateway holds.
    /// `replaced` says whether a newer session took the place of the one
    /// that said them.
    pub(crate) fn release_unlisted(
        &self,
        pages: &Pages,
        states_all: bool,
        replaced: impl Fn() -> bool,
    ) {
        hello_pages::release_unlisted(&self.store, &self.hand, pages, states_all, replaced);
    }

    /// The word of a `Hello` that states all the hand's gateway holds and
    /// counts nothing ([`hello_pages::release_held`]). `replaced` says
    /// whether a newer session took the place of the one that said it.
    pub(crate) fn release_held(&self, replaced: impl Fn() -> bool) {
        hello_pages::release_held(&self.store, &self.hand, replaced);
    }

    /// One step of the restore of those pages' leases at `now`
    /// ([`hello_pages::restore`]): how many of the step's sides stand.
    pub(crate) fn restored(&self, step: &[Asserted], now: Instant) -> u32 {
        let listed = |id, rank| self.objects.lists_rank(id, rank);
        hello_pages::restore(&self.store, &self.hand, listed, step, now)
    }

    /// One step of the restore of those pages' pins at `now`
    /// ([`hello_pages::restore_pins`]): how many of the step's pins stand.
    pub(crate) fn pinned(&self, step: &[Pinned], now: Instant) -> u32 {
        let listed = |id, rank| self.objects.lists_rank(id, rank);
        hello_pages::restore_pins(&self.store, listed, step, now)
    }

    /// Gives `leased` up under `reason`, for an answer that does not leave
    /// ([`wire::Leased::given_up`]).
    pub(crate) fn given_up(&self, leased: &wire::Leased, reason: ReleaseReason) {
        leased.given_up(&self.store, &self.hand, reason);
    }

    /// The stream's end ([`MemoryStore::hand_back`]): the store looks once
    /// more at each file the hand handed to. A new hand of the same gateway
    /// is left in its place, which handed to no file.
    pub(crate) fn back(&mut self) {
        let empty = Hand::new(self.hand.gateway());
        let hand = mem::replace(&mut self.hand, empty);
        self.store.hand_back(hand);
    }
}

/// A call of the service a scope owns. `Leader` is not one: every scope
/// makes it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Call {
    Session,
    Decide,
    WatchWorkers,
    RegisterWorker,
    PatchWorker,
    DeregisterWorker,
    GetSnapshot,
    Explain,
    ApplyPolicySpec,
    GetPolicySpec,
    RollbackPolicySpec,
    StepDown,
    WatchRegime,
    Replicate,
}

impl Call {
    /// The call's name in the contract.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Call::Session => "Session",
            Call::Decide => "Decide",
            Call::WatchWorkers => "WatchWorkers",
            Call::RegisterWorker => "RegisterWorker",
            Call::PatchWorker => "PatchWorker",
            Call::DeregisterWorker => "DeregisterWorker",
            Call::GetSnapshot => "GetSnapshot",
            Call::Explain => "Explain",
            Call::ApplyPolicySpec => "ApplyPolicySpec",
            Call::GetPolicySpec => "GetPolicySpec",
            Call::RollbackPolicySpec => "RollbackPolicySpec",
            Call::StepDown => "StepDown",
            Call::WatchRegime => "WatchRegime",
            Call::Replicate => "Replicate",
        }
    }

    /// The scopes that make the call, by the contract's header.
    pub(crate) const fn scopes(self) -> &'static [Scope] {
        match self {
            Call::Session | Call::Decide | Call::WatchWorkers => &[Scope::Gateway],
            Call::GetSnapshot
            | Call::RegisterWorker
            | Call::PatchWorker
            | Call::DeregisterWorker
            | Call::Explain
            | Call::ApplyPolicySpec
            | Call::GetPolicySpec
            | Call::RollbackPolicySpec
            | Call::StepDown
            | Call::WatchRegime => &[Scope::Control],
            Call::Replicate => &[Scope::Replication],
        }
    }
}

/// `google.rpc.Status`: what every gRPC client decodes a status's details
/// as. It says the code and the message again and holds each detail as an
/// [`Any`].
#[derive(Clone, PartialEq, prost::Message)]
struct RpcStatus {
    #[prost(int32, tag = "1")]
    code: i32,
    #[prost(string, tag = "2")]
    message: String,
    #[prost(message, repeated, tag = "3")]
    details: Vec<Any>,
}

/// `google.protobuf.Any`: a message under its type's URL.
#[derive(Clone, PartialEq, prost::Message)]
struct Any {
    #[prost(string, tag = "1")]
    type_url: String,
    #[prost(bytes = "vec", tag = "2")]
    value: Vec<u8>,
}

/// The type a `NotLeader` stands under in a status's details.
const NOT_LEADER: &str = "type.googleapis.com/smg.policy.v1.NotLeader";

/// The type a `TakeLeft` stands under in a status's details.
const TAKE_LEFT: &str = "type.googleapis.com/smg.policy.v1.TakeLeft";

/// The refusal of a replica that does not lead, under `code` and `message`.
/// Its details are a `google.rpc.Status`, the form every gRPC client decodes
/// them as: it says both again and holds a `NotLeader` that names the
/// holder's address; an empty one says no leader is known.
pub(crate) fn not_leader(code: Code, message: impl Into<String>, leader_address: String) -> Status {
    let named = proto::NotLeader {
        leader_address,
        successor_id: String::new(),
    };
    detailed(code, message.into(), &named, None)
}

/// `ended`, the end of a standby's stream at its leader's leave, with the
/// successor that leave was asked for and `left`, the take it left and its
/// term. It keeps the code and the message, and holds a `NotLeader` whose
/// `successor_id` is the name, and a `TakeLeft` where `left` is given: a
/// leader of an older build gives none. It names no leader: until a
/// replica takes the lease, none leads. No other status names a successor.
pub(crate) fn names_successor(
    ended: &Status,
    successor_id: String,
    left: Option<(&Take, u64)>,
) -> Status {
    let named = proto::NotLeader {
        leader_address: String::new(),
        successor_id,
    };
    let left = left.map(|(take, term)| proto::TakeLeft {
        holder: take.holder.clone(),
        acquired_at_micros: take.stamp,
        term,
    });
    detailed(
        ended.code(),
        ended.message().to_owned(),
        &named,
        left.as_ref(),
    )
}

/// The status under `code` and `message` whose details hold `named`, and
/// `left` where there is one.
fn detailed(
    code: Code,
    message: String,
    named: &proto::NotLeader,
    left: Option<&proto::TakeLeft>,
) -> Status {
    let mut details = vec![Any {
        type_url: NOT_LEADER.to_owned(),
        value: named.encode_to_vec(),
    }];
    details.extend(left.map(|left| Any {
        type_url: TAKE_LEFT.to_owned(),
        value: left.encode_to_vec(),
    }));
    let details = RpcStatus {
        code: code as i32,
        message: message.clone(),
        details,
    };
    Status::with_details(code, message, details.encode_to_vec().into())
}

/// The successor the `NotLeader` in `ended`'s details names
/// ([`names_successor`]): `None` where the details hold no `NotLeader`, or
/// it names nobody.
pub(crate) fn successor(ended: &Status) -> Option<String> {
    let named = detail(ended, NOT_LEADER)?;
    let named = proto::NotLeader::decode(named.as_slice()).ok()?;
    Some(named.successor_id).filter(|id| !id.is_empty())
}

/// The named successor and the take the leader left. Older leaders omit
/// `TakeLeft`. An undecodable detail or a missing holder, stamp or term
/// invalidates the nomination.
pub(crate) fn nomination(ended: &Status) -> Option<(String, Option<(Take, u64)>)> {
    let successor = successor(ended)?;
    let Some(left) = detail(ended, TAKE_LEFT) else {
        return Some((successor, None));
    };
    let left = proto::TakeLeft::decode(left.as_slice()).ok()?;
    let left = Take::stated(left.holder, left.acquired_at_micros, left.term)?;
    Some((successor, Some(left)))
}

/// The bytes of the detail of type `url` in `ended`'s details.
fn detail(ended: &Status, url: &str) -> Option<Vec<u8>> {
    let details = RpcStatus::decode(ended.details()).ok()?;
    let found = details
        .details
        .into_iter()
        .find(|any| any.type_url == url)?;
    Some(found.value)
}

/// The status of a call that needs a led store and found none
/// ([`Shared::led`]). A replica that does not lead refuses under `code`
/// with `message`: the details are the `google.rpc.Status` that says both
/// again and holds the `NotLeader` ([`not_leader`]). A replica whose store
/// does not lead the term its fence shows answers `UNAVAILABLE`, by which
/// of the three it is.
fn not_led(refused: NotLed, code: Code, message: &'static str) -> Status {
    match refused {
        NotLed::Store(NotLeading::NotYet) => Status::unavailable(NOT_IN_TERM),
        NotLed::Store(NotLeading::Follows(_)) => Status::unavailable(NO_TERM_LED),
        NotLed::Store(NotLeading::Past(_)) => Status::unavailable(TAKE_OVER),
        NotLed::Elsewhere { holder } => not_leader(code, message, holder),
    }
}

/// What a watch of the rows and the operators' snapshot ask of a replica
/// that does not lead: whether it follows its leader in sync. The open of
/// a watch and each read of a snapshot's standing ask it
/// ([`Service::followed`]), and each step of a standby's open watch asks
/// it again ([`watch_workers::Source`]): one test and one refusal.
#[derive(Debug)]
pub(crate) struct Follows {
    /// Who leads: the refusal names the leader this replica knows.
    lead: Leadership,
    /// How far behind its leader this replica is while it follows one.
    lag: Arc<Lag>,
}

impl Follows {
    /// `Ok` where this replica is synced with the leader it follows at
    /// `now`: its lag holds a frame, and its sync has not lapsed
    /// ([`Lag::read`]). Else it is the refusal of a watch by a replica that
    /// does not lead and is not synced. That is `UNAVAILABLE`, the words of
    /// [`NOT_SYNCED`], and the leader this replica knows at `now`, or none.
    /// Its caller read the fence closed first.
    pub(crate) fn at(&self, now: Instant) -> Result<(), Status> {
        if self.lag.read(now).is_some_and(|(_, lapse)| lapse.synced()) {
            return Ok(());
        }
        let holder = self.lead.leader(now).address;
        Err(not_leader(Code::Unavailable, NOT_SYNCED, holder))
    }
}

/// One listener's instance of the service.
pub(crate) struct Service {
    /// The scopes this listener mounts.
    scopes: Vec<Scope>,
    shared: Arc<Shared>,
}

impl Service {
    pub(crate) fn new(scopes: Vec<Scope>, shared: Arc<Shared>) -> Self {
        Self { scopes, shared }
    }

    /// This instance as its listener mounts it: behind the listener's one
    /// layer, or behind none.
    pub(crate) fn routes(self, layer: Layer) -> Routes {
        let service = Arc::new(self);
        // A `Decide` frame is held to its bound as received: the transport
        // refuses a longer one at its length. Every other message is under
        // the transport's own limit.
        let decide = GrandCentralServer::from_arc(Arc::clone(&service))
            .max_decoding_message_size(wire::MAX_FRAME);
        let rest = GrandCentralServer::from_arc(service);
        match layer {
            Layer::Off => Routes::new(ByCall { decide, rest }),
            Layer::AsTold => {
                let told = |request: Request<()>| -> Result<Request<()>, Status> {
                    Ok(principal::as_told(request))
                };
                Routes::new(ByCall {
                    decide: InterceptedService::new(decide, told),
                    rest: InterceptedService::new(rest, told),
                })
            }
        }
    }

    /// Admits `call` on this listener and hands back the peer it is from,
    /// or refuses it. A listener answers the calls of the scopes it mounts
    /// (`PERMISSION_DENIED` off them, whoever asks), to a caller its layer
    /// placed a principal on (`UNAUTHENTICATED` with none). The first line
    /// of every served call's body and the one place a body learns its
    /// peer: a body holds no check of its own.
    pub(crate) fn admit<'a, T>(
        &self,
        call: Call,
        request: &'a Request<T>,
    ) -> Result<&'a Principal, Status> {
        if !call
            .scopes()
            .iter()
            .any(|scope| self.scopes.contains(scope))
        {
            return Err(Status::permission_denied(format!(
                "{} is not a call of this listener's scopes",
                call.name()
            )));
        }
        principal::principal(request)
    }

    /// The answer to a spec call on a controller that was given no spec
    /// source, behind the listener's admission: this build serves the call,
    /// and this controller's start named no source for it.
    fn sourceless<T, R>(&self, call: Call, request: &Request<T>) -> Result<R, Status> {
        self.admit(call, request)?;
        Err(Status::unimplemented(format!(
            "{} is not served by a controller started with no spec source",
            call.name()
        )))
    }

    /// The term this replica leads under at `now`, once its store stands in
    /// it: what a write is admitted under. A replica that does not lead
    /// refuses the write: its status details are a `google.rpc.Status`, the
    /// form every gRPC client decodes them as, holding a `NotLeader` that
    /// names the holder as `Leader` does (no address: no leader known). That
    /// address is the holder's gateway listener; a control client finds the
    /// leader's control listener by the health service's word. The lease is
    /// taken before the store is told its term: in between the answer is
    /// `UNAVAILABLE`. A take at or below a term the log followed starts no
    /// term. The answer is `UNAVAILABLE` while that lead lasts: the election
    /// leaves it in the take's own step, or keeps it where no term is left
    /// to take. A call admitted under a take the store has since passed is
    /// told to retry.
    /// So a call that reads this guard is not served under a term the store
    /// does not lead: a membership write, a spec write, its dry run and a
    /// rollback, a standby's stream and its snapshot here, a regime
    /// stream's open, and a watch's open and the operators' snapshot on a
    /// replica that leads through [`Service::followed`].
    /// A session and a `Decide` read the fence alone.
    pub(crate) fn leading(&self, now: Instant) -> Result<u64, Status> {
        self.shared.writes_under(now)
    }

    /// What a watch of the rows opens under at `now`, and what the
    /// operators' snapshot is asked under: the term this replica leads,
    /// once its store leads it. On a standby that is synced with its
    /// leader's log it is none ([`Follows::at`]). A standby that is not
    /// synced refuses both, `UNAVAILABLE`, and names the leader it knows:
    /// the `NotLeader` a write's refusal carries, in the same form. An
    /// open watch under no term ends by the same refusal.
    fn followed(&self, now: Instant) -> Result<Option<u64>, Status> {
        match self.shared.led(now) {
            Ok(term) => Ok(Some(term)),
            Err(NotLed::Elsewhere { .. }) => self.shared.follows.at(now).map(|()| None),
            Err(refused) => Err(not_led(refused, Code::Unavailable, NOT_SYNCED)),
        }
    }

    /// What the operators' snapshot is told under at `now`: whether this
    /// replica leads ([`Service::followed`]), and the term of its store.
    /// That term is one definition for both: a take sets it on a replica
    /// that leads, and a term's start or a restore raises it on a standby
    /// ([`MemoryStore::follow_term`]). A header so names the term its rows
    /// were read under, never one the election saw ahead of the log.
    fn told_under(&self, now: Instant) -> Result<(bool, u64), Status> {
        Ok(match self.followed(now)? {
            Some(term) => (true, term),
            None => (false, self.shared.store_term()),
        })
    }

    /// The term this replica leads under at `now`, once its store leads it
    /// ([`Shared::led`]): one read of the log
    /// ([`Log::leads`](crate::service::replication::Log::leads)), whose
    /// refusal says whether it is a moment or the whole lead. A replica
    /// that does not lead refuses under `code` with `message`
    /// ([`not_led`]).
    fn led(&self, now: Instant, code: Code, message: &'static str) -> Result<u64, Status> {
        self.shared
            .led(now)
            .map_err(|refused| not_led(refused, code, message))
    }

    /// The `Leader` call's answer at `now`: [`Shared::leader`] under the
    /// fence's verdict at that instant.
    fn leader_info(&self, now: Instant) -> proto::LeaderInfo {
        let shared = &self.shared;
        let Leader {
            controller_id,
            address,
            term,
            is_leader,
        } = shared.leader(now);
        // A replica that follows says how far behind it is, by the age of
        // the last frame that left it at its leader's head; a leader follows
        // nobody.
        // `synced` is the same read of that lag, and reads it alone: the
        // live ranks and the generation narrow the same bit with their
        // steps.
        let read = shared.sync(now).filter(|_| !is_leader);
        proto::LeaderInfo {
            controller_id,
            address,
            term,
            is_leader,
            synced: read.is_some_and(|(_, lapse)| lapse.synced()),
            sync: read.map(|(lag, _)| proto::SyncState {
                replication_lag_ms: u32::try_from(lag.as_millis()).unwrap_or(u32::MAX),
                ..proto::SyncState::default()
            }),
            // One lease covers every model until a lease per model group
            // exists.
            groups: Vec::new(),
            protocol_min: PROTOCOL_FLOOR,
            protocol_max: PROTOCOL_VERSION,
        }
    }
}

/// The sampled decision as the control call carries it. Positions are of
/// the decision's generation. Only that generation can supply names.
fn explained(
    record: DecisionRecord,
    engine: &Engine,
    request_id: Vec<u8>,
    gateway_id: String,
) -> proto::DecisionRecord {
    let trace = record.decision.trace();
    let age = Instant::now().saturating_duration_since(record.at);
    let at_unix_micros = SystemTime::now()
        .checked_sub(age)
        .map_or(0, wire::unix_micros);
    let mut answer = proto::DecisionRecord {
        request_id,
        gateway_id,
        generation: trace.generation,
        binding: record.binding.unwrap_or_default(),
        decision: Some(wire::decision(&record.decision)),
        at_unix_micros,
        ..Default::default()
    };
    if let Some(names) = record.names(engine) {
        names.plan.clone_into(&mut answer.plan_name);
        answer.profile_name = names.profile;
        answer.picker_name = names.picker;
        answer.filter_names = names.filters;
        answer.scorer_names = names.scorers;
    }
    answer
}

/// The answer of a write call its source cannot take: the spec's source is
/// a file, which no call writes, and the call is an enforce or a rollback.
/// Nothing was validated; the number and the digest are the standing
/// generation's. An audit writes no file and is not answered here, but
/// for the audit of a replica built with no source, which takes none
/// ([`Generations::takes_audits`]).
fn read_only(generations: &Generations) -> proto::ApplyResult {
    let (generation, digest) = generations.standing();
    proto::ApplyResult {
        accepted: false,
        generation,
        digest: digest.map(|digest| digest.to_string()).unwrap_or_default(),
        read_only: true,
        ..proto::ApplyResult::default()
    }
}

/// A document's verdict as a write call answers it, a dry run's, an
/// enforce's or an audit's: accepted, with the number the document runs
/// under (a dry run's: would run under now; an audit's: the composed
/// document's) and its digest, or refused, with the standing number and
/// digest and one issue by its field. `read_only` is whether the source
/// takes no write: a file takes none, and an audit accepted under one is
/// on no file.
fn verdict(
    (standing, standing_digest): (u64, Option<Digest>),
    outcome: Result<(u64, Digest), SpecRejected>,
    needs: Option<(Vec<NeedsRow>, Vec<NeedsRow>)>,
    read_only: bool,
) -> proto::ApplyResult {
    match outcome {
        Ok((generation, digest)) => proto::ApplyResult {
            accepted: true,
            generation,
            digest: digest.to_string(),
            needs: needs.map(wire::needs_diff),
            read_only,
            ..proto::ApplyResult::default()
        },
        Err(rejected) => proto::ApplyResult {
            accepted: false,
            generation: standing,
            digest: standing_digest
                .map(|digest| digest.to_string())
                .unwrap_or_default(),
            issues: vec![proto::SpecIssue {
                field_path: rejected.field_path(),
                message: rejected.to_string(),
                plugin: rejected.plugin().to_owned(),
            }],
            read_only,
            ..proto::ApplyResult::default()
        },
    }
}

/// The status of a spec call that gave no answer of its own: a guard's by
/// the standing generation, a full wait's as one to ask again, a generation
/// no document is held for as not found, a call's thread that did not end
/// or a file that was not read as internal, and an audit whose replica's
/// lead ended under it as one to try again.
fn unanswered(unanswered: Unanswered) -> Status {
    match unanswered {
        Unanswered::Manager(door @ EnforceRefused::Guarded(..)) => {
            Status::failed_precondition(door.to_string())
        }
        Unanswered::Full => Status::resource_exhausted(format!(
            "{DRY_RUNS_WAITING} dry runs wait their turn: ask again later"
        )),
        Unanswered::Unended(join) => Status::internal(format!("the dry run did not end: {join}")),
        Unanswered::Waiting => Status::resource_exhausted(format!(
            "{WRITES_WAITING} applies wait their turn: ask again later"
        )),
        Unanswered::Unwritten(join) => Status::internal(format!("the apply did not end: {join}")),
        Unanswered::Unled => Status::unavailable(LEAD_ENDED),
        Unanswered::Manager(EnforceRefused::NotHeld(not_held)) => {
            Status::not_found(not_held.to_string())
        }
        Unanswered::Unread { generation, why } => Status::internal(format!(
            "generation {generation} was not read from its file: {why}"
        )),
    }
}

#[tonic::async_trait]
impl GrandCentral for Service {
    type SessionStream = session::Frames;
    type DecideStream = decide::Answers;
    type WatchWorkersStream = Watching;
    type WatchRegimeStream = Regimes;
    type ReplicateStream = Batches;

    async fn session(
        &self,
        request: Request<Streaming<proto::GatewayFrame>>,
    ) -> Result<Response<Self::SessionStream>, Status> {
        let principal = self.admit(Call::Session, &request)?.clone();
        let frames = session::serve(Arc::clone(&self.shared), principal, request.into_inner());
        Ok(Response::new(frames))
    }

    async fn decide(
        &self,
        request: Request<Streaming<proto::DecideRequest>>,
    ) -> Result<Response<Self::DecideStream>, Status> {
        let principal = self.admit(Call::Decide, &request)?.clone();
        let answers = decide::serve(Arc::clone(&self.shared), &principal, request.into_inner())?;
        Ok(Response::new(answers))
    }

    async fn watch_workers(
        &self,
        request: Request<proto::WatchWorkersRequest>,
    ) -> Result<Response<Self::WatchWorkersStream>, Status> {
        let by = self.admit(Call::WatchWorkers, &request)?;
        let term = self.followed(Instant::now())?;
        let asked = request.get_ref();
        let start = watch_workers::start(asked)?;
        let watching = self.shared.watch(term, by, start, &asked.models)?;
        Ok(Response::new(watching))
    }

    async fn register_worker(
        &self,
        request: Request<proto::RegisterWorkerRequest>,
    ) -> Result<Response<proto::WorkerEvent>, Status> {
        let by = self.admit(Call::RegisterWorker, &request)?;
        let registered = self.shared.register_worker(by, request.get_ref());
        registered.map(Response::new)
    }

    async fn patch_worker(
        &self,
        request: Request<proto::PatchWorkerRequest>,
    ) -> Result<Response<proto::WorkerEvent>, Status> {
        let by = self.admit(Call::PatchWorker, &request)?;
        let patched = self.shared.patch_worker(by, request.get_ref());
        patched.map(Response::new)
    }

    async fn deregister_worker(
        &self,
        request: Request<proto::DeregisterWorkerRequest>,
    ) -> Result<Response<proto::WorkerEvent>, Status> {
        let by = self.admit(Call::DeregisterWorker, &request)?;
        let removed = self.shared.deregister_worker(by, request.get_ref());
        removed.map(Response::new)
    }

    /// The operators' read of what this replica holds ([`snapshot`]): the
    /// contract's slices, redacted, under the term of this replica's
    /// store ([`Service::told_under`]). The leader serves each of them. A
    /// standby that is synced with its leader's log serves four: the
    /// worker rows and the spec's status as the log told them, and its own
    /// plugins and cache index's summary. One that is not synced refuses
    /// the call as it refuses a watch's open ([`Service::followed`]).
    ///
    /// The request's own rules come behind that, each field refused by its
    /// name, the spec slice of a controller with no spec source among
    /// them. Behind them a standby refuses a request that asks a slice of
    /// its leader's own state, whole and by the slices' names
    /// ([`SnapshotQuery::refused_by_a_standby`]): `UNAVAILABLE`, with the
    /// leader it knows. A request that names no slice asks every one, so
    /// both refusals meet it too. A refused request takes no turn.
    ///
    /// One snapshot is taken at a time, off the runtime's workers
    /// ([`snapshot::in_turn`]), and its rows come by one of the roads of
    /// [`snapshot::read`]. The standing is read again behind that wait:
    /// the answer is told while this replica stands as the call was
    /// admitted, leading the same term or following it. A take of the
    /// lead or a term's start under the wait answers retry. A standby is
    /// restored on its `Replicate` stream, never from this call.
    async fn get_snapshot(
        &self,
        request: Request<proto::SnapshotRequest>,
    ) -> Result<Response<proto::Snapshot>, Status> {
        self.admit(Call::GetSnapshot, &request)?;
        let under = self.told_under(Instant::now())?;
        let asked = snapshot::asked(request.into_inner())?;
        asked.sourced(self.shared.generations.bound())?;
        let (leads, term) = under;
        if !leads {
            if let Some(why) = asked.refused_by_a_standby() {
                let holder = self.shared.leader(Instant::now()).address;
                return Err(not_leader(Code::Unavailable, why, holder));
            }
        }
        let taken = self.shared.snapshot(asked, term).await?;
        let stood @ (leads_now, _) = self.told_under(Instant::now())?;
        if stood != under {
            let why = if leads_now { TAKE_OVER } else { TERM_STARTED };
            return Err(Status::unavailable(why));
        }
        Ok(Response::new(taken))
    }

    /// Reads a redacted decision from this replica's current lead.
    async fn explain(
        &self,
        request: Request<proto::ExplainRequest>,
    ) -> Result<Response<proto::DecisionRecord>, Status> {
        use proto::explain_request::Key;

        self.admit(Call::Explain, &request)?;
        let term = self.leading(Instant::now())?;
        let proto::ExplainRequest { key, gateway_id } = request.into_inner();
        let request_id = match key {
            Some(Key::DecisionId(_)) => {
                return Err(Status::invalid_argument(
                    "decision_id: use request_id and gateway_id",
                ));
            }
            Some(Key::RequestId(id)) if (1..=wire::MAX_REQUEST_ID).contains(&id.len()) => id,
            Some(Key::RequestId(_)) | None => {
                return Err(Status::invalid_argument(
                    "request_id: expected 1 to 256 bytes",
                ));
            }
        };
        if gateway_id.is_empty() {
            return Err(Status::invalid_argument(
                "gateway_id: required with request_id",
            ));
        }
        let record =
            self.shared
                .deciders
                .explain(term, principal::gateway_id(&gateway_id), &request_id);
        let answer = record.map(|record| self.shared.explained(record, request_id, gateway_id));
        if self.leading(Instant::now())? != term {
            return Err(Status::unavailable(TAKE_OVER));
        }
        answer
            .map(Response::new)
            .ok_or_else(|| Status::not_found("no sampled decision for gateway_id and request_id"))
    }

    /// `ApplyPolicySpec` by a controller with a spec source, its checks in
    /// one order: the scope, the lead, the mode, the source, the guard, the
    /// document. A replica that does not lead refuses by the leader's name.
    /// A write states its mode: none is refused by its field. Under a file,
    /// which no call writes, an enforce answers `read_only` with the
    /// standing number and digest, whatever the guard and the document.
    /// Under a spec store an enforce whose `expected_digest` is not the
    /// standing one is refused: another apply landed first. Any other is
    /// persisted, then applied as the next generation, one apply at a time
    /// ([`Generations::enforce_in_turn`]), and answers the number it runs
    /// under, or the one issue it was refused by. An audit is guarded
    /// alike and takes the same turn ([`Generations::audit_in_turn`]),
    /// under either source: its document serves no request, and what is
    /// applied is the standing document with the audited profiles beside
    /// its bindings as shadows. A spec store persists that document first.
    /// Under a file it is entered and written nowhere, the answer reads
    /// `read_only` beside its verdict, and the file from then on states
    /// the audit's base and not what runs. An audit answers the composed
    /// document's number and digest. A replica built with no source, which
    /// holds a spec it followed, takes none: its audit answers `read_only`
    /// as its enforce does ([`Generations::takes_audits`]). A dry run is
    /// guarded alike and answers its document's verdict with nothing
    /// applied, one dry run at a time ([`Generations::dry_run_in_turn`]).
    /// It checks a document as an enforce's: no dry run of an audit is
    /// served.
    async fn apply_policy_spec(
        &self,
        request: Request<proto::ApplyRequest>,
    ) -> Result<Response<proto::ApplyResult>, Status> {
        let generations = &self.shared.generations;
        if !generations.bound() {
            return self.sourceless(Call::ApplyPolicySpec, &request);
        }
        self.admit(Call::ApplyPolicySpec, &request)?;
        self.leading(Instant::now())?;
        let apply = request.into_inner();
        let mode = match proto::ApplyMode::try_from(apply.mode) {
            // A dry run writes no source: it is served under any.
            Ok(proto::ApplyMode::DryRun) => proto::ApplyMode::DryRun,
            // An audit is written by a spec store or entered beside a file.
            Ok(proto::ApplyMode::Audit) if generations.takes_audits() => proto::ApplyMode::Audit,
            Ok(proto::ApplyMode::Enforce) if generations.writable() => proto::ApplyMode::Enforce,
            Ok(proto::ApplyMode::Enforce | proto::ApplyMode::Audit) => {
                return Ok(Response::new(read_only(generations)));
            }
            Ok(proto::ApplyMode::Unspecified) | Err(_) => {
                return Err(Status::invalid_argument(
                    "mode: a write states its mode, enforce, audit or dry-run",
                ));
            }
        };
        let Some(format) = Format::named(&apply.format) else {
            // A form no one names takes no pass and no turn: the guard,
            // then the form.
            generations
                .guarded(&apply.expected_digest)
                .map_err(|refused| unanswered(refused.into()))?;
            return Err(Status::invalid_argument("format: name yaml or json"));
        };
        // The guard is the door's to read, behind the turn its pass waits.
        let (expected, document) = (apply.expected_digest, apply.document);
        let answer = if mode == proto::ApplyMode::DryRun {
            let DryRun {
                standing,
                would_run,
                needs,
            } = generations
                .dry_run_in_turn(expected, document, format)
                .await
                .map_err(unanswered)?;
            verdict(standing, would_run, needs, !generations.writable())
        } else {
            let written = if mode == proto::ApplyMode::Audit {
                generations.audit_in_turn(expected, document, format).await
            } else {
                generations
                    .enforce_in_turn(expected, document, format)
                    .await
            };
            let EnforceOutcome {
                standing,
                ran,
                needs,
            } = written.map_err(unanswered)?;
            verdict(standing, ran, needs, !generations.writable())
        };
        Ok(Response::new(answer))
    }

    /// The standing generation's document as its source wrote it, with the
    /// number and the digest beside it: every replica answers from its own
    /// holder. Under a spec store a generation on file is answered by its
    /// number, from its file ([`Generations::read`]). A controller that was
    /// given no spec source serves no spec call.
    ///
    /// The answer lists the gateways that answered a pushed document: one
    /// row for each present gateway whose standing session said a
    /// `SpecAck`, with the generation that answer names, which need not be
    /// the generation answered ([`Gateways::answers`]). A gateway that
    /// answered nothing has no row. A standby holds no session, so its
    /// answer lists none.
    async fn get_policy_spec(
        &self,
        request: Request<proto::GetPolicySpecRequest>,
    ) -> Result<Response<proto::PolicySpecDocument>, Status> {
        let generations = &self.shared.generations;
        if !generations.bound() {
            return self.sourceless(Call::GetPolicySpec, &request);
        }
        self.admit(Call::GetPolicySpec, &request)?;
        let wanted = request.get_ref().generation;
        let mut document = generations.read(wanted).await.map_err(unanswered)?;
        document.acks = self.shared.spec_acks();
        Ok(Response::new(document))
    }

    /// `RollbackPolicySpec` by a controller with a spec source: the scope,
    /// the lead, then the source. Under a file, which no call writes, the
    /// answer is `read_only`, with the standing number and digest: a
    /// rollback there ends no audit, and the file's next document does.
    /// Under a spec store the document of the generation the call names,
    /// one on file, is persisted and applied again as the next generation,
    /// one write at a time ([`Generations::roll_back_in_turn`]), and the
    /// call answers as an enforce does. A call that names no generation is
    /// refused by the field, and one that names a generation not on file is
    /// answered `NOT_FOUND`.
    async fn rollback_policy_spec(
        &self,
        request: Request<proto::RollbackRequest>,
    ) -> Result<Response<proto::ApplyResult>, Status> {
        let generations = &self.shared.generations;
        if !generations.bound() {
            return self.sourceless(Call::RollbackPolicySpec, &request);
        }
        self.admit(Call::RollbackPolicySpec, &request)?;
        self.leading(Instant::now())?;
        if !generations.writable() {
            return Ok(Response::new(read_only(generations)));
        }
        let wanted = request.get_ref().generation;
        if wanted == 0 {
            return Err(Status::invalid_argument(
                "generation: a rollback names a generation on file",
            ));
        }
        let EnforceOutcome {
            standing,
            ran,
            needs,
        } = generations
            .roll_back_in_turn(wanted)
            .await
            .map_err(unanswered)?;
        Ok(Response::new(verdict(standing, ran, needs, false)))
    }

    /// Every scope, every replica, any caller: no principal is read, since
    /// the answer tells a caller where to go before it holds a session. One
    /// lease covers every model today, so a named model reads the
    /// controller's own lease.
    async fn leader(
        &self,
        _request: Request<proto::LeaderRequest>,
    ) -> Result<Response<proto::LeaderInfo>, Status> {
        Ok(Response::new(self.leader_info(Instant::now())))
    }

    /// `StepDown`: the planned hand-over of the lease this replica holds,
    /// its checks in one order: the scope, the lead, the fields. A replica
    /// that does not lead refuses by the leader's name. A `successor` that
    /// is this replica's own name, one that no standby can state
    /// ([`names_a_standby`]), and a `wait_ms` above [`STEP_DOWN_WAIT`], are
    /// refused by their fields.
    ///
    /// The call waits `wait_ms` at the longest for one standby to hold the
    /// log's head as the wait's start read it
    /// ([`Replication::synced_standby`]). The wait ends with the lead: a
    /// replica that stops inside it holds no listener's close to the
    /// bound. Then the call says the hand-over to the election, whatever
    /// the wait found ([`Shared::hand_over`]). A caller that leaves inside
    /// the wait has said nothing.
    ///
    /// A call that names a successor waits for that standby alone, and
    /// refuses where the wait ends unmet: `FAILED_PRECONDITION`, by the
    /// name and by what the wait found. This replica then leads on, and
    /// nothing of it has changed. A wait that is met names the successor
    /// to the standbys at the leave ([`Shared::hand_over_to`]).
    ///
    /// The election hands the lease to nobody. The leave's release states
    /// a wait of half a renew period, which a candidate that reads no name
    /// waits out. A standby that reads the name waits none of it: the
    /// named one steps at once, and every other one a renew period later.
    /// A named standby that does not step leaves the lease to the others.
    ///
    /// It answers once this replica leads that term no more, by the fence,
    /// read at each telling of the role's word. The caller's deadline
    /// bounds that: a call that runs out leaves the word said, and its
    /// caller reads `Leader`. A replica whose serve ends first answers
    /// `ABORTED`: it cannot say that the lease was let go. A second call
    /// under the same term says the word again, which changes nothing, and
    /// is answered as the first. One that names a successor says no word
    /// where a name stands for the term: the first name stands.
    async fn step_down(
        &self,
        request: Request<proto::StepDownRequest>,
    ) -> Result<Response<proto::Ack>, Status> {
        let by = self.admit(Call::StepDown, &request)?.subject.clone();
        let term = self.leading(Instant::now())?;
        let asked = request.into_inner();
        let successor = asked.successor;
        if successor == self.shared.controller_id {
            return Err(Status::invalid_argument(
                "successor: this replica leads; a StepDown names a standby or nobody",
            ));
        }
        // A name that no standby can state waits for nobody, and is not
        // said back.
        if !(successor.is_empty() || names_a_standby(&successor)) {
            return Err(Status::invalid_argument(SUCCESSOR_FORM));
        }
        let wait = Duration::from_millis(u64::from(asked.wait_ms));
        if wait > STEP_DOWN_WAIT {
            return Err(Status::invalid_argument(format!(
                "wait_ms: a StepDown waits {} ms at most for a synced standby",
                STEP_DOWN_WAIT.as_millis()
            )));
        }
        let mut role = self.shared.role.clone();
        let replication = &self.shared.replication;
        let synced = replication.synced_standby(term, &successor, wait).await;
        if let (Err(found), false) = (synced, successor.is_empty()) {
            // A lead that ended inside the wait refuses as a replica that
            // does not lead.
            self.leading(Instant::now())?;
            info!(
                call = Call::StepDown.name(),
                %by,
                term,
                %successor,
                wait_ms = asked.wait_ms,
                %found,
                "a planned hand-over to a named successor is refused; this replica leads on"
            );
            return Err(Status::failed_precondition(format!(
                "successor: the standby {successor} {found} inside the wait; this replica leads on"
            )));
        }
        info!(
            call = Call::StepDown.name(),
            %by,
            term,
            %successor,
            wait_ms = asked.wait_ms,
            synced = synced.is_ok(),
            "a planned hand-over is said to the election"
        );
        if successor.is_empty() {
            self.shared.hand_over(term);
        } else {
            self.shared.hand_over_to(term, successor);
        }
        loop {
            if self.shared.leading(Instant::now()) != Some(term) {
                return Ok(Response::new(proto::Ack::default()));
            }
            if role.changed().await.is_err() {
                return Err(Status::aborted("this replica is stopping"));
            }
        }
    }

    async fn watch_regime(
        &self,
        request: Request<proto::RegimeRequest>,
    ) -> Result<Response<Self::WatchRegimeStream>, Status> {
        let by = self.admit(Call::WatchRegime, &request)?;
        let term = self.led(Instant::now(), Code::Unavailable, STANDBY_REGIME)?;
        watch_regime::open(&self.shared, term, by, request.get_ref()).map(Response::new)
    }

    async fn replicate(
        &self,
        request: Request<Streaming<proto::ReplicaFrame>>,
    ) -> Result<Response<Self::ReplicateStream>, Status> {
        let standby = self.admit(Call::Replicate, &request)?.subject.clone();
        let term = self.leading(Instant::now())?;
        self.shared
            .replication
            .replicate(&self.shared.floors, term, &standby, request.into_inner())
            .await
            .map(Response::new)
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/service/tests/mod.rs"]
mod tests;
