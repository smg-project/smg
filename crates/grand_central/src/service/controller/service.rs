//! The controller's gRPC service: the one implementation of `smg.policy.v1.GrandCentral`, one
//! instance per listener, holding that listener's scopes.

use std::{
    future::Future,
    io, mem,
    sync::{Arc, OnceLock},
    task::{Context, Poll},
    time::{Duration, Instant, SystemTime},
};

use prost::Message as _;
use smg_worker::load::state::LoadReceiver;
use tokio::sync::{watch, Semaphore};
use tonic::{
    codegen::http,
    metadata::AsciiMetadataValue,
    server::NamedService,
    service::{interceptor::InterceptedService, Routes},
    Code, Request, Response, Status, Streaming,
};
use tracing::info;

#[cfg(feature = "discovery")]
use super::workers::membership::ReplicaMembershipWriter;
use super::{
    config::Scope,
    decide::{self, Streams},
    decision_slots::{self, DecisionSlots, Reads},
    floor::Floors,
    gateways::{Gateways, Presence, Refused, SessionPlace},
    hello_pages::{self, Asserted, KeysRead, Pages, Pinned, RestoreCounts},
    lifecycle::{self, OwnFailed},
    metrics::Metrics,
    policy::generations::{
        Format, Generations, SpecRejected, Unanswered, DRY_RUNS_WAITING, WRITES_WAITING,
    },
    principal::{self, names_a_standby, Layer, Principal, ReplicaIdentity},
    replication::{
        election::{
            self, ElectionNotifier, ElectionObservation, Leader, Leadership, LeasePlace, NotLed,
            Running,
        },
        standby::{Follower, Lag, Lapse},
        Batches, Replication, Wakes,
    },
    session,
    settings::{Mismatch, Mismatches},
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
        protocol::{
            settings_digest, spec_once_applied, SpecState, MAX_FLUSH_WORKERS, WATCH_CAUGHT_UP,
        },
        replication::{Log, NotLeading},
    },
    stages::registry::StageRegistry,
    store::{membership::blank, GatewayId, Hand, MemoryStore, WorkerFacts},
    tracking::lease::ReleaseReason,
    worker_host::{Members, Objects},
};

const NOT_IN_TERM: &str = "this replica leads a term its store has not entered yet";

const NO_TERM_LED: &str =
    "this replica holds the lease and its store leads no term: this call is not served until a later take";

const TAKE_OVER: &str =
    "this replica's store leads a later term than this call was admitted under: retry";

const LEAD_ENDED: &str = "this replica's lead ended under this call and nothing was entered: retry";

const NOT_SYNCED: &str = "this replica does not lead and is not synced with a leader's log";

const DOES_NOT_LEAD: &str = "this replica does not lead";

const TERM_STARTED: &str =
    "this replica's store follows a later term than this call was admitted under: retry";

const STANDBY_REGIME: &str =
    "this replica does not lead: a standby's regime stream is not served by this build";

pub(super) const STEP_DOWN_WAIT: Duration = Duration::from_secs(30);

const SUCCESSOR_FORM: &str = "successor: a standby's controller id holds letters, digits, '.', '_' and '-' alone, in 253 bytes at most";

const DECIDE_PATH: &str = "/smg.policy.v1.GrandCentral/Decide";

const FLUSHES_WAITING: usize = 32;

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

pub(crate) struct Shared {
    mismatches: Mismatches,
    pub(crate) restores: RestoreCounts,
    replica_flags: Vec<u8>,
    pub(crate) controller_id: String,
    lead: Leadership,
    store: Arc<MemoryStore>,
    pub(crate) gateways: Arc<Gateways>,
    pub(crate) generations: Arc<Generations>,
    pub(crate) hello_deadline: Duration,
    pub(crate) door: Arc<MembershipCalls>,
    pub(crate) objects: Arc<Objects<Members>>,
    pub(crate) replication: Replication,
    pub(crate) deciders: DecisionSlots,
    pub(crate) streams: Arc<Streams>,
    /// `true` from the end of the drain's settle window on; an open decide stream ends at it.
    pub(crate) stop: watch::Receiver<bool>,
    log: Arc<Log>,
    feed: Feed,
    pub(crate) role: watch::Receiver<Option<u64>>,
    pub(crate) readers: Arc<Readers>,
    pub(crate) floors: Floors,
    pub(crate) loads: LoadReceiver,
    pub(crate) regimes: Seats,
    follows: Arc<Follows>,
    election: OnceLock<ElectionNotifier>,
    flushes: Arc<Semaphore>,
}

impl Shared {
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
        let gateways = Gateways::new(
            session::GRACE_PERIOD,
            session::PRESENT_MAX,
            elector.fence(),
            Arc::clone(&store),
        );
        let gateways = gateways.keeping(objects.sent_trees());
        let gateways = Arc::new(gateways.reading(objects.kv_tables()));
        // Given ahead of the deciders' start and of any hand: a word the store was given before
        // fails a debug build.
        let kept = lifecycle::tells(&store, &objects, loads.clone());
        debug_assert!(
            kept,
            "the store held a word to the engine before its replica's"
        );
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
        let generations = Arc::new(Generations::stating(
            Arc::clone(&store),
            catalog,
            Arc::clone(&objects),
            place.is_shared().then(|| elector.fence()),
            Arc::clone(&lag),
        ));
        let follows = Arc::new(Follows {
            lead: lead.clone(),
            lag,
        });
        Ok(Self {
            mismatches: Mismatches::default(),
            restores: RestoreCounts::default(),
            replica_flags: Vec::new(),
            lead,
            controller_id,
            generations: Arc::clone(&generations),
            objects: Arc::clone(&objects),
            door: Arc::new(MembershipCalls::new(
                Arc::clone(&store),
                Arc::clone(&log),
                Arc::clone(&objects),
            )),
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
            flushes: Arc::new(Semaphore::new(FLUSHES_WAITING)),
        })
    }

    #[must_use]
    pub(super) fn configured(mut self, every: Duration, replica_flags: Vec<u8>) -> Self {
        self.regimes.polled_every(every);
        self.replica_flags = replica_flags;
        self
    }

    pub(super) fn metrics(&self) -> Metrics {
        Metrics::observing(self.mismatches.clone(), self.restores.clone())
    }

    fn spec_only_checker(
        &self,
        received: &[u8],
        replica_flags: Vec<u8>,
    ) -> impl Fn() -> bool + Send + 'static {
        let received = received.to_vec();
        let generations = Arc::clone(&self.generations);
        let breaker = self.objects.breaker_settings();
        move || {
            let matches = |state| settings_digest(state, &breaker, &replica_flags) == received;
            if matches(SpecState::Unapplied) || matches(SpecState::Running(None)) {
                return true;
            }
            generations
                .known_digests()
                .into_iter()
                .rev()
                .any(|digest| matches(SpecState::Running(Some(digest))))
        }
    }

    pub(super) fn compare_gateway(&self, hello: &proto::Hello) -> (u64, Option<Mismatch>) {
        let (generation, spec) = self.generations.standing();
        let breaker = self.objects.breaker_settings();
        // A gateway that accepted no push may still run this controller's spec: one that refused
        // a push keeps its own, and the controller may have come back to it.
        let running = settings_digest(SpecState::Running(spec), &breaker, &[]);
        let digest = if hello.generation == 0 && hello.settings_digest != running {
            settings_digest(SpecState::Unapplied, &breaker, &[])
        } else {
            running
        };
        let mismatch = self.mismatches.compare(
            "gateway",
            &hello.gateway_id,
            &hello.settings_digest,
            &digest,
            || self.spec_only_checker(&hello.settings_digest, Vec::new()),
        );
        (generation, mismatch)
    }

    pub(super) fn replica_digest(&self, applied_seq: u64) -> Vec<u8> {
        settings_digest(
            spec_once_applied(applied_seq, self.generations.applied_or_file_digest()),
            &self.objects.breaker_settings(),
            &self.replica_flags,
        )
    }

    pub(super) fn compare_replica(&self, hello: &proto::ReplicaHello) -> Option<Mismatch> {
        self.mismatches.compare(
            "replica",
            &hello.replica_id,
            &hello.settings_digest,
            &self.replica_digest(hello.last_applied_seq),
            || self.spec_only_checker(&hello.settings_digest, self.replica_flags.clone()),
        )
    }

    /// The feed's task is started here, ahead of the election thread, so it lives at the replica's
    /// first take.
    pub(crate) fn elect(
        &self,
        mut elector: Elector,
        standing: watch::Sender<ElectionObservation>,
    ) -> io::Result<Running> {
        self.feed.start(self.role.clone(), Arc::clone(&self.store));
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

    pub(crate) fn hand_over(&self, term: u64) {
        if let Some(door) = self.election.get() {
            door.hand_over(term);
        }
    }

    pub(crate) fn hand_over_to(&self, term: u64, successor: String) {
        if let Some(door) = self.election.get() {
            let say = |left| door.hand_over_told(term, left);
            self.replication.names(term, successor, say);
        }
    }

    pub(crate) fn stream_ended(&self, ended: &Status, dialed: (Take, u64)) {
        if let (Some((named, left)), Some(door)) = (nomination(ended), self.election.get()) {
            let (take, under) = left.unwrap_or(dialed);
            door.named(named == self.controller_id, under, take);
        }
    }

    /// It asks no log: a call that needs a led store asks [`Self::led`].
    pub(crate) fn leading(&self, now: Instant) -> Option<u64> {
        self.lead.leading(now)
    }

    pub(crate) fn leader(&self, now: Instant) -> Leader {
        self.lead.leader(now)
    }

    pub(crate) fn leader_elsewhere(&self) -> Leader {
        self.lead.leader_elsewhere()
    }

    pub(crate) fn sync(&self, now: Instant) -> Option<(Duration, Lapse)> {
        self.follows.lag.read(now)
    }

    pub(crate) fn led(&self, now: Instant) -> Result<u64, NotLed> {
        self.lead.led(now)
    }

    fn followed(&self, now: Instant) -> Result<Option<u64>, Status> {
        match self.led(now) {
            Ok(term) => Ok(Some(term)),
            Err(NotLed::Elsewhere { .. }) => self.follows.at(now).map(|()| None),
            Err(refused) => Err(not_led(refused, Code::Unavailable, NOT_SYNCED)),
        }
    }

    fn writes_under(&self, now: Instant) -> Result<u64, Status> {
        self.led(now)
            .map_err(|refused| not_led(refused, Code::FailedPrecondition, DOES_NOT_LEAD))
    }

    pub(crate) fn register_worker(
        &self,
        by: &Principal,
        request: &proto::RegisterWorkerRequest,
    ) -> Result<proto::WorkerEvent, Status> {
        let leading = || self.writes_under(Instant::now());
        self.door.register(by, leading, request)
    }

    pub(crate) fn patch_worker(
        &self,
        by: &Principal,
        request: &proto::PatchWorkerRequest,
    ) -> Result<proto::WorkerEvent, Status> {
        let leading = || self.writes_under(Instant::now());
        self.door.patch(by, leading, request)
    }

    pub(crate) fn deregister_worker(
        &self,
        by: &Principal,
        request: &proto::DeregisterWorkerRequest,
    ) -> Result<proto::WorkerEvent, Status> {
        let leading = || self.writes_under(Instant::now());
        self.door.deregister(by, leading, request)
    }

    pub(crate) async fn flush_worker_cache(
        self: &Arc<Self>,
        worker_urls: Vec<String>,
        model: Option<String>,
    ) -> Result<u32, Status> {
        let Ok(permit) = Arc::clone(&self.flushes).try_acquire_owned() else {
            return Err(Status::resource_exhausted(format!(
                "{FLUSHES_WAITING} cache flushes wait their turn: ask again later"
            )));
        };
        let shared = Arc::clone(self);
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let model = model.as_deref();
            let all = worker_urls.is_empty();
            let (urls, ids, matched) = shared.objects.flush_targets(&worker_urls, model);
            if !ids.is_empty() {
                shared.store.with_snapshot(|world| {
                    world
                        .front()
                        .affinity()
                        .forget_prefixes_for_model(model, &ids);
                });
            }
            if let Some(trees) = shared.objects.sent_trees() {
                if all {
                    trees.forget_all(model);
                } else {
                    trees.forget_workers(&urls, model);
                }
            }
            matched
        })
        .await
        .map_err(|join| Status::internal(format!("the cache flush did not end: {join}")))
    }

    #[cfg(feature = "discovery")]
    pub(crate) fn replica_writer(self: &Arc<Self>) -> ReplicaMembershipWriter {
        let own = Arc::clone(self);
        ReplicaMembershipWriter::new(
            Arc::clone(&self.door),
            Principal::replica(&self.controller_id),
            move || own.writes_under(Instant::now()),
        )
    }

    pub(crate) fn spec_acks(&self) -> Vec<proto::GatewayAckRow> {
        let answers = self.gateways.answers();
        answers.into_iter().map(wire::ack_row).collect()
    }

    pub(crate) fn regimes(
        &self,
        models: &[String],
        generation: u64,
        now: Instant,
    ) -> Vec<proto::Regime> {
        let loads = Arc::clone(&self.loads.borrow());
        watch_regime::read(&self.objects, &loads, models, generation, now)
    }

    pub(crate) fn steps(&self) -> watch::Receiver<ElectionObservation> {
        self.lead.steps()
    }

    pub(crate) fn identity(&self) -> &str {
        self.lead.identity()
    }

    pub(crate) fn turned_of(&self, gateway: GatewayId) -> Arc<Turned> {
        self.store
            .with_snapshot(|world| world.front().turned_of(gateway))
    }

    pub(crate) fn named_sent(&self, frames: usize) {
        self.store
            .with_snapshot(|world| world.front().named_sent(frames));
    }

    pub(crate) fn hand(&self, gateway: GatewayId) -> LeaseHand {
        LeaseHand {
            store: Arc::clone(&self.store),
            hand: Hand::new(gateway),
            objects: Arc::clone(&self.objects),
            own_failed: OwnFailed::default(),
        }
    }

    pub(crate) fn follower(&self) -> Follower {
        Follower::new(
            Arc::clone(&self.store),
            Arc::clone(&self.log),
            Arc::clone(&self.objects),
        )
    }

    pub(crate) fn store_term(&self) -> u64 {
        self.store.term()
    }

    pub(crate) fn explained(
        &self,
        record: DecisionRecord,
        request_id: Vec<u8>,
        gateway_id: String,
    ) -> proto::DecisionRecord {
        self.store
            .deciding(|world| explained(record, world.spec().engine(), request_id, gateway_id))
    }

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

    /// The table reads the fence again under its lock at the same `now`: a write of the elector can
    /// fall between the stream's read and the table's.
    pub(crate) fn present(&self, gateway: GatewayId, now: Instant) -> Result<Presence, Status> {
        self.gateways
            .presence(gateway, now)
            .ok_or_else(|| Status::failed_precondition(decide::NO_SESSION))
    }

    pub(crate) fn welcome(
        &self,
        gateway: GatewayId,
        subject: &str,
        term: u64,
        now: Instant,
    ) -> Result<SessionPlace, Refused> {
        self.gateways.welcome(gateway, subject, term, now)
    }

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

    pub(crate) fn presence_task(
        &self,
        stop: watch::Receiver<bool>,
    ) -> impl Future<Output = ()> + Send + use<> {
        let gateways = Arc::clone(&self.gateways);
        async move { gateways.run(stop).await }
    }
}

pub(crate) struct LeaseHand {
    store: Arc<MemoryStore>,
    hand: Hand,
    objects: Arc<Objects<Members>>,
    own_failed: OwnFailed,
}

impl LeaseHand {
    pub(crate) fn dispatched(&self, frame: &proto::Dispatched, now: Instant) -> Result<(), Status> {
        lifecycle::dispatched(&self.store, &self.hand, frame, now)
    }

    pub(crate) fn completed(
        &mut self,
        frame: &proto::Completed,
    ) -> Result<Option<WorkerId>, Status> {
        let said = &mut self.own_failed;
        lifecycle::completed(&self.store, &self.hand, &self.objects, said, frame)
    }

    pub(crate) fn released(&self, frame: &proto::Released) -> Result<(), Status> {
        lifecycle::released(&self.store, &self.hand, frame)
    }

    /// Gives up `ticket`, which an answer to the hand's gateway minted
    /// and which did not leave ([`lifecycle::ticket_given_up`]).
    pub(crate) fn unheard(&self, ticket: u64) {
        let abandoned = ReleaseReason::Abandoned;
        lifecycle::ticket_given_up(&self.store, self.hand.gateway(), ticket, abandoned);
    }

    /// Asked ahead of the restore's first step, until it answers a step that was not whole.
    pub(crate) fn follow_keys(&self, pages: &mut Pages, read: &mut KeysRead) -> bool {
        pages.follow_keys(&self.store, read)
    }

    pub(crate) fn release_unlisted(
        &self,
        pages: &Pages,
        states_all: bool,
        replaced: impl Fn() -> bool,
    ) {
        hello_pages::release_unlisted(&self.store, &self.hand, pages, states_all, replaced);
    }

    pub(crate) fn release_held(&self, replaced: impl Fn() -> bool) {
        hello_pages::release_held(&self.store, &self.hand, replaced);
    }

    pub(crate) fn restored(&self, step: &[Asserted], now: Instant) -> u32 {
        let listed = |id, rank| self.objects.lists_rank(id, rank);
        hello_pages::restore(&self.store, &self.hand, listed, step, now)
    }

    pub(crate) fn pinned(&self, step: &[Pinned], now: Instant) -> u32 {
        let listed = |id, rank| self.objects.lists_rank(id, rank);
        hello_pages::restore_pins(&self.store, listed, step, now)
    }

    pub(crate) fn given_up(&self, leased: &wire::Leased, reason: ReleaseReason) {
        leased.given_up(&self.store, &self.hand, reason);
    }

    pub(crate) fn back(&mut self) {
        let empty = Hand::new(self.hand.gateway());
        let hand = mem::replace(&mut self.hand, empty);
        self.store.hand_back(hand);
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Call {
    Session,
    Decide,
    WatchWorkers,
    RegisterWorker,
    PatchWorker,
    DeregisterWorker,
    FlushWorkerCache,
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
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Call::Session => "Session",
            Call::Decide => "Decide",
            Call::WatchWorkers => "WatchWorkers",
            Call::RegisterWorker => "RegisterWorker",
            Call::PatchWorker => "PatchWorker",
            Call::DeregisterWorker => "DeregisterWorker",
            Call::FlushWorkerCache => "FlushWorkerCache",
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

    pub(crate) const fn scopes(self) -> &'static [Scope] {
        match self {
            Call::Session | Call::Decide | Call::WatchWorkers => &[Scope::Gateway],
            Call::FlushWorkerCache => &[Scope::Gateway, Scope::Control],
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

#[derive(Clone, PartialEq, prost::Message)]
struct RpcStatus {
    #[prost(int32, tag = "1")]
    code: i32,
    #[prost(string, tag = "2")]
    message: String,
    #[prost(message, repeated, tag = "3")]
    details: Vec<Any>,
}

#[derive(Clone, PartialEq, prost::Message)]
struct Any {
    #[prost(string, tag = "1")]
    type_url: String,
    #[prost(bytes = "vec", tag = "2")]
    value: Vec<u8>,
}

const NOT_LEADER: &str = "type.googleapis.com/smg.policy.v1.NotLeader";

const TAKE_LEFT: &str = "type.googleapis.com/smg.policy.v1.TakeLeft";

/// An empty leader address in the `NotLeader` says no leader is known.
pub(crate) fn not_leader(code: Code, message: impl Into<String>, leader_address: String) -> Status {
    let named = proto::NotLeader {
        leader_address,
        successor_id: String::new(),
    };
    detailed(code, message.into(), &named, None)
}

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

pub(crate) fn successor(ended: &Status) -> Option<String> {
    let named = detail(ended, NOT_LEADER)?;
    let named = proto::NotLeader::decode(named.as_slice()).ok()?;
    Some(named.successor_id).filter(|id| !id.is_empty())
}

/// Older leaders omit `TakeLeft`; an undecodable detail or a missing holder, stamp or term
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

fn detail(ended: &Status, url: &str) -> Option<Vec<u8>> {
    let details = RpcStatus::decode(ended.details()).ok()?;
    let found = details
        .details
        .into_iter()
        .find(|any| any.type_url == url)?;
    Some(found.value)
}

fn not_led(refused: NotLed, code: Code, message: &'static str) -> Status {
    match refused {
        NotLed::Store(NotLeading::NotYet) => Status::unavailable(NOT_IN_TERM),
        NotLed::Store(NotLeading::Follows(_)) => Status::unavailable(NO_TERM_LED),
        NotLed::Store(NotLeading::Past(_)) => Status::unavailable(TAKE_OVER),
        NotLed::Elsewhere { holder } => not_leader(code, message, holder),
    }
}

#[derive(Debug)]
pub(crate) struct Follows {
    lead: Leadership,
    lag: Arc<Lag>,
}

impl Follows {
    /// Its caller read the fence closed first.
    pub(crate) fn at(&self, now: Instant) -> Result<(), Status> {
        if self.lag.read(now).is_some_and(|(_, lapse)| lapse.synced()) {
            return Ok(());
        }
        let holder = self.lead.leader(now).address;
        Err(not_leader(Code::Unavailable, NOT_SYNCED, holder))
    }
}

pub(crate) struct Service {
    scopes: Vec<Scope>,
    shared: Arc<Shared>,
}

impl Service {
    pub(crate) fn new(scopes: Vec<Scope>, shared: Arc<Shared>) -> Self {
        Self { scopes, shared }
    }

    pub(crate) fn routes(self, layer: Layer) -> Routes {
        let service = Arc::new(self);
        // A `Decide` frame is held to its bound as received; every other message is under the
        // transport's own limit.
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
            Layer::Mtls => {
                let verified = |request: Request<()>| -> Result<Request<()>, Status> {
                    Ok(principal::mtls(request))
                };
                Routes::new(ByCall {
                    decide: InterceptedService::new(decide, verified),
                    rest: InterceptedService::new(rest, verified),
                })
            }
        }
    }

    pub(crate) fn admit<'a, T>(
        &self,
        call: Call,
        request: &'a Request<T>,
    ) -> Result<&'a Principal, Status> {
        self.check_scope(call)?;
        principal::principal(request)
    }

    fn check_scope(&self, call: Call) -> Result<(), Status> {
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
        Ok(())
    }

    fn sourceless<T, R>(&self, call: Call, request: &Request<T>) -> Result<R, Status> {
        self.admit(call, request)?;
        Err(Status::unimplemented(format!(
            "{} is not served by a controller started with no spec source",
            call.name()
        )))
    }

    /// The lease is taken before the store is told its term, and in between the answer is
    /// `UNAVAILABLE`. A session and a `Decide` read the fence alone.
    pub(crate) fn leading(&self, now: Instant) -> Result<u64, Status> {
        self.shared.writes_under(now)
    }

    /// The term is the store's, so a header names the term its rows were read under, never one the
    /// election saw ahead of the log.
    fn told_under(&self, now: Instant) -> Result<(bool, u64), Status> {
        Ok(match self.shared.followed(now)? {
            Some(term) => (true, term),
            None => (false, self.shared.store_term()),
        })
    }

    fn led(&self, now: Instant, code: Code, message: &'static str) -> Result<u64, Status> {
        self.shared
            .led(now)
            .map_err(|refused| not_led(refused, code, message))
    }

    fn leader_info(&self, now: Instant) -> proto::LeaderInfo {
        let shared = &self.shared;
        let Leader {
            controller_id,
            address,
            term,
            is_leader,
        } = shared.leader(now);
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
            // One lease covers every model until a lease per model group exists.
            groups: Vec::new(),
            protocol_min: PROTOCOL_FLOOR,
            protocol_max: PROTOCOL_VERSION,
        }
    }
}

/// Positions are of the decision's generation; only that generation can supply names.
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

fn validate_flush_worker_cache(asked: &proto::FlushWorkerCacheRequest) -> Result<(), Status> {
    if asked.worker_urls.len() > MAX_FLUSH_WORKERS {
        return Err(Status::invalid_argument(format!(
            "worker_urls: at most {MAX_FLUSH_WORKERS} worker URLs per call"
        )));
    }
    for url in &asked.worker_urls {
        if url.is_empty() || url.len() > WorkerFacts::URL_BYTES || blank(url) {
            return Err(Status::invalid_argument(format!(
                "worker_urls: each URL is 1 to {} bytes with no blank or control character",
                WorkerFacts::URL_BYTES
            )));
        }
    }
    if !asked.model.is_empty()
        && (asked.model.len() > WorkerFacts::NAME_BYTES || blank(&asked.model))
    {
        return Err(Status::invalid_argument(format!(
            "model: a model id is 1 to {} bytes with no blank or control character",
            WorkerFacts::NAME_BYTES
        )));
    }
    Ok(())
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
        let term = self.shared.followed(Instant::now())?;
        let asked = request.get_ref();
        let start = watch_workers::start(asked)?;
        let watching = self.shared.watch(term, by, start, &asked.models)?;
        let caught_up = watching.caught_up();
        let mut response = Response::new(watching);
        if caught_up {
            response
                .metadata_mut()
                .insert(WATCH_CAUGHT_UP, AsciiMetadataValue::from_static("1"));
        }
        Ok(response)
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

    async fn flush_worker_cache(
        &self,
        request: Request<proto::FlushWorkerCacheRequest>,
    ) -> Result<Response<proto::FlushWorkerCacheResponse>, Status> {
        let by = self
            .admit(Call::FlushWorkerCache, &request)?
            .subject
            .clone();
        let term = self.leading(Instant::now())?;
        let asked = request.into_inner();
        validate_flush_worker_cache(&asked)?;
        let model = (!asked.model.is_empty()).then_some(asked.model);
        let workers_flushed = self
            .shared
            .flush_worker_cache(asked.worker_urls, model.clone())
            .await?;
        if self.leading(Instant::now())? != term {
            return Err(Status::unavailable(TAKE_OVER));
        }
        info!(
            call = Call::FlushWorkerCache.name(),
            %by,
            term,
            model = model.as_deref().unwrap_or(""),
            workers_flushed,
            "controller worker cache flushed"
        );
        Ok(Response::new(proto::FlushWorkerCacheResponse {
            workers_flushed,
        }))
    }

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
            Ok(proto::ApplyMode::DryRun) => proto::ApplyMode::DryRun,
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
            // A form no one names takes no pass and no turn: the guard, then the form.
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

    /// No principal is read, since the answer tells a caller where to go before it holds a session.
    async fn leader(
        &self,
        _request: Request<proto::LeaderRequest>,
    ) -> Result<Response<proto::LeaderInfo>, Status> {
        Ok(Response::new(self.leader_info(Instant::now())))
    }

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
            // A lead that ended inside the wait refuses as a replica that does not lead.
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
        self.check_scope(Call::Replicate)?;
        let standby = ReplicaIdentity::from_request(&request)?;
        let term = self.leading(Instant::now())?;
        let shared = &self.shared;
        shared
            .replication
            .replicate(&shared.floors, term, &standby, request, |hello| {
                shared.compare_replica(hello)
            })
            .await
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/service/tests/mod.rs"]
mod tests;
