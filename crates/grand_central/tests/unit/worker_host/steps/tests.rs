use std::{collections::HashMap, sync::Arc, time::Duration};

use async_trait::async_trait;
use smg_worker::{
    connection::{
        engine::{EngineConnection, EngineConnector, ZmqLink},
        http_client::{WorkerHttpClientCache, WorkerHttpClientSettings},
    },
    identity::{
        basic::Worker,
        builder::{rank_url, BasicWorkerBuilder},
    },
    jobs::{WorkerJobAsker, WorkerRegistrationMode},
    model_card::ModelCard,
    registry::WorkerRegistry,
    settings::{RegistrationSettings, UnhealthyRemovalScope},
    worker::{HealthCheckConfig, RuntimeType, WorkerSpec, WorkerType},
    workflow::{
        find_workers_by_url, RegistrationGates, WorkerRegistrationWorkflowData,
        WorkerRemovalRequest, WorkerRemovalWorkflowData, WorkflowHost,
    },
};
use tokio::time::{self, Instant};
use wfaas::{
    BackoffStrategy, FailureAction, StepExecutor, StepId, StepResult, WorkflowContext,
    WorkflowEngine, WorkflowError, WorkflowId, WorkflowInstanceId, WorkflowStatus,
};

use super::*;
use crate::{
    store::{MemoryStore, Overload, ProviderKeyError, Registrant, WorkerFacts, WorkerStatus},
    worker_host::{
        facts, found,
        membership_writer::tests::{HolderDoor, StoreDoor},
        objects::tests::lay_standing,
        Members, MembershipWriteOutcome, MembershipWriteRefused, MembershipWriter, Objects, Over,
        Precondition, Remover, RowRevision,
    },
};

const URL: &str = "http://worker:8000";
const SCOPE: UnhealthyRemovalScope = UnhealthyRemovalScope::DiscoveryOwned;
type Registration = WorkerRegistrationWorkflowData<Host>;
type Removal = WorkerRemovalWorkflowData<Host>;

struct Host {
    registry: Arc<WorkerRegistry<Members>>,
    settings: RegistrationSettings,
    clients: WorkerHttpClientCache,
}

impl WorkflowHost for Host {
    type Generation = Members;
    type RegistrationNotes = ();

    fn worker_registry(&self) -> &Arc<WorkerRegistry<Members>> {
        &self.registry
    }

    fn worker_client_cache(&self) -> &WorkerHttpClientCache {
        &self.clients
    }

    fn registration_settings(&self) -> &RegistrationSettings {
        &self.settings
    }

    fn engine_connector(&self) -> Arc<dyn EngineConnector> {
        Arc::new(NoConnection)
    }
}

#[derive(Debug)]
struct NoConnection;

#[async_trait]
impl EngineConnector for NoConnection {
    async fn connect_grpc(
        &self,
        _: &str,
        _: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, String> {
        Err("no connection".to_owned())
    }

    async fn connect_zmq(&self, _: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        Err("no connection".to_owned())
    }

    async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
        Err("no connection".to_owned())
    }
}

struct Fixture {
    host: Arc<Host>,
    store: Arc<MemoryStore>,
    door: Arc<dyn MembershipWriter>,
    objects: Arc<Objects<Members>>,
}

impl Fixture {
    fn new() -> Self {
        let registry = Arc::new(WorkerRegistry::new());
        let objects = Arc::new(Objects::new(Arc::clone(&registry)));
        let store = Arc::new(MemoryStore::default());
        let door = Arc::new(HolderDoor::new(Arc::clone(&store), Arc::clone(&objects)));
        let host = Arc::new(Host {
            registry,
            settings: RegistrationSettings {
                dp_awareness: Default::default(),
                upstream_http2: false,
                health_check_timeout_secs: 5,
                startup_timeout_secs: 67,
                startup_delay_secs: 11,
                startup_check_interval_secs: 7,
                model_path: None,
                model_aliases: Default::default(),
                retry: Default::default(),
                retries_enabled: true,
                circuit_breaker: Default::default(),
                circuit_breaker_enabled: true,
                overload_defaults: Some(Default::default()),
                health: Default::default(),
                health_endpoint: "/health".to_owned(),
                zmq_startup_timeout_secs: 3,
                request_timeout_secs: 30,
                tls_only: false,
            },
            clients: WorkerHttpClientCache::new(WorkerHttpClientSettings {
                client_identity: None,
                ca_certificates: Vec::new(),
                upstream_http2: false,
                request_timeout_secs: 30,
                pool_idle_timeout_secs: 0,
            }),
        });
        Self {
            host,
            store,
            door,
            objects,
        }
    }

    fn registration(
        &self,
        asker: WorkerJobAsker,
        workers: Vec<Arc<dyn Worker>>,
    ) -> WorkflowContext<Registration> {
        let mut data = Registration::new(
            WorkerSpec::new(URL.to_owned()),
            WorkerRegistrationMode::Upsert,
            Arc::clone(&self.host),
            asker,
        );
        data.worker_kind = Some(WorkerKind::Local);
        data.actual_workers = Some(workers);
        WorkflowContext::new(WorkflowInstanceId::new(), data)
    }

    fn removal(
        &self,
        asker: WorkerJobAsker,
        selected: Vec<Arc<dyn Worker>>,
    ) -> WorkflowContext<Removal> {
        let mut data = Removal {
            asker,
            config: WorkerRemovalRequest {
                url: URL.to_owned(),
                expected_revisions: None,
            },
            host: Some(Arc::clone(&self.host)),
            workers_to_remove: None,
            worker_urls: Vec::new(),
            affected_models: Default::default(),
            actual_workers_to_remove: None,
            drained_workers: Vec::new(),
            removed_workers: Vec::new(),
        };
        data.keep_only(selected);
        WorkflowContext::new(WorkflowInstanceId::new(), data)
    }

    fn seed(
        &self,
        maker: &Registrant,
        worker: &dyn Worker,
    ) -> Result<MembershipWriteOutcome, MembershipWriteRefused> {
        self.door
            .found(maker, Precondition::Any, worker.url(), &|old| {
                found::stated(worker, old, None)
            })
    }

    /// A row that stands ahead of a case's job: written through the
    /// holder, as a control call's.
    fn laid(&self, facts: WorkerFacts) {
        let written = self.objects.upsert(&self.store, facts, Registrant::Control);
        written.expect("the store takes the write");
    }

    /// The fixture of a host whose door writes the store alone. The
    /// registry holds a row's object only where a case lays it. For
    /// the cases of a door's answer under an object that lags its row.
    fn around() -> Self {
        let mut fixture = Self::new();
        fixture.door = Arc::new(StoreDoor::new(Arc::clone(&fixture.store)));
        fixture
    }

    fn write(&self) -> WriteWorkersToStore<Members> {
        WriteWorkersToStore {
            door: Arc::clone(&self.door),
            objects: Arc::clone(&self.objects),
        }
    }

    fn drain(&self) -> DrainWorkersInStore<Members> {
        DrainWorkersInStore {
            door: Arc::clone(&self.door),
            objects: Arc::clone(&self.objects),
            scope: SCOPE,
        }
    }

    fn remove(&self) -> RemoveWorkersFromStore<Members> {
        RemoveWorkersFromStore {
            door: Arc::clone(&self.door),
            objects: Arc::clone(&self.objects),
            scope: SCOPE,
        }
    }
}

fn worker(url: &str, model: &str) -> Arc<dyn Worker> {
    let spec = WorkerSpec {
        models: vec![ModelCard::new(model)].into(),
        labels: [("tier".to_owned(), "gold".to_owned())].into(),
        ..WorkerSpec::new(url.to_owned())
    };
    Arc::new(<BasicWorkerBuilder>::from_spec(spec).build())
}

fn ranked_workers(width: usize) -> Vec<Arc<dyn Worker>> {
    ranked_at(URL, width)
}

fn ranked_at(url: &str, width: usize) -> Vec<Arc<dyn Worker>> {
    (0..width)
        .map(|rank| {
            let spec = WorkerSpec {
                worker_type: WorkerType::Prefill,
                models: vec![ModelCard::new("model")].into(),
                ..WorkerSpec::new(url.to_owned())
            };
            Arc::new(
                <BasicWorkerBuilder>::from_spec(spec)
                    .dp_config(rank, width)
                    .build(),
            ) as Arc<dyn Worker>
        })
        .collect()
}

#[tokio::test]
async fn four_rank_rows_stand_as_four_objects_under_their_ranks() {
    let f = Fixture::new();
    let mut workers = ranked_workers(4);
    workers.rotate_left(1);
    let mut cx = f.registration(WorkerJobAsker::Discovery, workers);
    // The engine is the built workers' base address, in any order of
    // the ranks, whatever address the job's configuration names.
    cx.data.config.url = "worker:8000".to_owned();
    f.write().execute(&mut cx).await.expect("written");

    let mut held = find_workers_by_url(&f.host.registry, URL);
    held.sort_by_key(|worker| worker.dp_rank());
    assert_eq!(held.len(), 4);
    for (rank, worker) in held.iter().enumerate() {
        assert_eq!(worker.url(), format!("{URL}@{rank}"));
        assert_eq!(worker.base_url(), URL);
        assert_eq!((worker.dp_rank(), worker.dp_size()), (Some(rank), Some(4)));
        assert_eq!(worker.worker_type(), &WorkerType::Prefill);
        let by_key = f
            .host
            .registry
            .get_by_url(worker.url())
            .expect("the rank's object");
        assert!(Arc::ptr_eq(worker, &by_key));
    }
}

/// A worker that serves several engines over one connection states
/// their count and no rank. It registers as one row under its own
/// address, and the object that stands for it holds no rank.
#[tokio::test]
async fn a_worker_that_states_a_width_and_no_rank_stands_as_one_row() {
    let f = Fixture::new();
    let spec = WorkerSpec {
        models: vec![ModelCard::new("model")].into(),
        dp_size: Some(4),
        ..WorkerSpec::new(URL.to_owned())
    };
    let built: Arc<dyn Worker> = Arc::new(<BasicWorkerBuilder>::from_spec(spec).build());
    assert_eq!((built.dp_rank(), built.dp_size()), (None, Some(4)));
    let mut cx = f.registration(WorkerJobAsker::Discovery, vec![built]);
    f.write().execute(&mut cx).await.expect("written");
    let row = f.objects.read_row_under(URL).expect("the worker's one row");
    assert_eq!((row.facts.dp_rank, row.facts.dp_size), (0, 4));
    assert_eq!(f.objects.all_rows(&f.store).1.len(), 1);
    let held = f
        .host
        .registry
        .get_by_url(URL)
        .expect("the worker's object");
    assert_eq!((held.dp_rank(), held.dp_size()), (None, Some(4)));
}

/// A join base drops an HTTP address's trailing slash and a row's facts
/// keep the address as written. The door reads the engine from the
/// facts, for a plain worker and for a ranked one.
#[tokio::test]
async fn a_worker_registered_with_a_trailing_slash_is_laid_under_its_address_as_written() {
    const SLASHED: &str = "http://worker:8000/";
    let f = Fixture::new();
    let plain = worker(SLASHED, "model");
    assert_eq!(plain.base_url(), URL);
    let mut cx = f.registration(WorkerJobAsker::Discovery, vec![plain]);
    f.write().execute(&mut cx).await.expect("a plain worker");
    let row = f.objects.read_row_under(SLASHED).expect("the plain row");
    assert_eq!(row.facts.engine, SLASHED);

    let f = Fixture::new();
    let mut cx = f.registration(WorkerJobAsker::Discovery, ranked_at(SLASHED, 2));
    f.write().execute(&mut cx).await.expect("a ranked worker");
    for rank in 0..2 {
        let row = f.objects.read_row_under(&rank_url(SLASHED, rank));
        assert_eq!(row.expect("the rank's row").facts.engine, SLASHED);
    }
}

#[test]
fn an_asker_registers_as_its_maker() {
    use WorkerJobAsker::{Api, Discovery, Health, Startup};

    for asker in [Api, Startup] {
        assert_eq!(
            registrant_of(&asker, URL).expect("a control maker"),
            Registrant::Control
        );
        assert!(matches!(
            remover_of(&asker, SCOPE),
            Remover::Registrant(Registrant::Control)
        ));
    }
    assert_eq!(DISCOVERY, "discovery");
    let discovered = Registrant::provider("discovery", URL).expect("a provider and key");
    assert_eq!(
        registrant_of(&Discovery, URL).expect("the discovery maker"),
        discovered
    );
    assert!(matches!(
        remover_of(&Discovery, SCOPE),
        Remover::Provider("discovery")
    ));
    assert!(matches!(
        registrant_of(&Health, URL),
        Err(RegistrantError::Health)
    ));
    assert!(matches!(
        registrant_of(&Discovery, ""),
        Err(RegistrantError::Unmade(ProviderKeyError::Key(_)))
    ));
    for scope in [
        UnhealthyRemovalScope::Disabled,
        SCOPE,
        UnhealthyRemovalScope::AllLocal,
    ] {
        assert!(matches!(remover_of(&Health, scope), Remover::Health(found) if found == scope));
    }
}

#[tokio::test]
async fn a_registration_writes_one_row_a_worker_under_its_askers_maker() {
    let f = Fixture::new();
    let urls = ["http://worker:8000@0", "http://worker:8000@1"];
    let workers = ranked_workers(2);
    let mut cx = f.registration(WorkerJobAsker::Discovery, workers.clone());
    assert_eq!(
        f.write().execute(&mut cx).await.expect("written"),
        StepResult::Success
    );

    let maker = Registrant::provider("discovery", URL).expect("the spec's address is the key");
    for (url, worker) in urls.into_iter().zip(workers) {
        let row = f
            .objects
            .read_row_under(url)
            .expect("the row for this worker");
        let expected = WorkerFacts {
            incarnation: row.facts.incarnation,
            ..found::stated(worker.as_ref(), None, None)
        };
        assert_eq!(row.facts, expected);
        assert_eq!(row.maker, maker);
        assert!(
            f.host.registry.get_by_url(url).is_some(),
            "laid by the write"
        );
    }
    assert_eq!(f.store.epoch(), 2);
    assert_eq!(cx.data.workers.expect("the written URLs").worker_urls, urls);
}

#[tokio::test]
async fn a_registration_that_is_not_local_is_skipped_and_writes_no_row() {
    let f = Fixture::new();
    for kind in [None, Some(WorkerKind::External)] {
        let mut cx = f.registration(WorkerJobAsker::Api, vec![worker(URL, "model")]);
        cx.data.worker_kind = kind;
        assert_eq!(
            f.write().execute(&mut cx).await.expect("skipped"),
            StepResult::Skip
        );
        assert!(cx.data.workers.is_none());
        // A run the host's steps have built nothing for yet is skipped as well.
        cx.data.actual_workers = None;
        assert_eq!(
            f.write().execute(&mut cx).await.expect("skipped"),
            StepResult::Skip
        );
    }
    assert_eq!(f.store.epoch(), 0);
}

#[tokio::test]
async fn a_registration_of_equal_facts_writes_nothing_and_succeeds() {
    let f = Fixture::new();
    let worker = worker(URL, "model");
    f.seed(&Registrant::Control, worker.as_ref())
        .expect("registered");
    let standing = f.objects.read_row_under(URL);
    let epoch = f.store.epoch();

    let mut cx = f.registration(WorkerJobAsker::Startup, vec![worker]);
    assert_eq!(
        f.write().execute(&mut cx).await.expect("unchanged"),
        StepResult::Success
    );
    assert_eq!(f.objects.read_row_under(URL), standing);
    assert_eq!(f.store.epoch(), epoch);
    assert_eq!(
        cx.data.workers.expect("the written URLs").worker_urls,
        [URL]
    );
}

#[tokio::test]
async fn a_row_already_draining_counts_as_drained_once_and_is_taken() {
    let f = Fixture::new();
    let worker = worker(URL, "model");
    f.seed(&Registrant::Control, worker.as_ref())
        .expect("registered");
    let live = f.host.registry.get_by_url(URL).expect("the held worker");
    let mut removal = f.removal(WorkerJobAsker::Api, vec![Arc::clone(&live)]);
    f.drain().execute(&mut removal).await.expect("first drain");
    let epoch = f.store.epoch();

    f.drain()
        .execute(&mut removal)
        .await
        .expect("already draining");
    assert_eq!(removal.data.drained_workers.len(), 1);
    assert!(Arc::ptr_eq(&removal.data.drained_workers[0], &live));
    assert_eq!(f.store.epoch(), epoch);
    assert!(f.objects.read_row_under(URL).is_some());
    f.remove().execute(&mut removal).await.expect("removed");
    assert!(f.objects.read_row_under(URL).is_none());
}

/// A source that says gone and then found inside the settle window: the
/// registration is another one, and the removal leaves its row.
#[tokio::test]
async fn a_worker_found_again_while_its_removal_settles_is_registered_anew_and_stays() {
    let f = Fixture::new();
    let worker = worker(URL, "model");
    f.seed(&Registrant::Control, worker.as_ref())
        .expect("registered");
    let live = f.host.registry.get_by_url(URL).expect("the held worker");
    let mut removal = f.removal(WorkerJobAsker::Api, vec![live]);
    f.drain().execute(&mut removal).await.expect("drained");
    let draining = f
        .objects
        .told_row_under(&f.store, URL)
        .expect("the draining row");
    assert_eq!(draining.status, WorkerStatus::Draining);

    // Equal facts, found again: the URL's next life, out of the drain.
    let mut cx = f.registration(WorkerJobAsker::Startup, vec![worker]);
    assert_eq!(
        f.write().execute(&mut cx).await.expect("registered anew"),
        StepResult::Success
    );
    let anew = f
        .objects
        .told_row_under(&f.store, URL)
        .expect("the new row");
    assert_ne!(anew.id, draining.id);
    assert_ne!(anew.status, WorkerStatus::Draining);
    assert_eq!(
        cx.data.workers.expect("the written URLs").worker_urls,
        [URL]
    );

    // The removal's guard names the row that left: the new one stays.
    f.remove().execute(&mut removal).await.expect("skipped");
    assert!(removal.data.removed_workers.is_empty());
    assert!(removal.data.worker_urls.is_empty());
    assert_eq!(f.objects.told_row_under(&f.store, URL), Some(anew));
}

/// The door answers that the row left, under an object the holder has
/// not dropped yet: the worker stays the job's at either step.
#[tokio::test]
async fn a_removal_keeps_a_worker_whose_row_left_under_its_object() {
    let f = Fixture::around();
    let built = worker(URL, "model");
    let maker = Registrant::Control;
    let by = Remover::Registrant(&maker);
    for at_the_drain in [true, false] {
        f.seed(&maker, built.as_ref()).expect("registered");
        lay_standing(&f.objects, &f.store);
        let live = f.host.registry.get_by_url(URL).expect("the held worker");
        let id = f.host.registry.get_id_by_url(URL).expect("its id");
        let seen = f.objects.standing_of(&id, &live).expect("its row");
        let mut removal = f.removal(WorkerJobAsker::Api, vec![Arc::clone(&live)]);
        if !at_the_drain {
            f.drain().execute(&mut removal).await.expect("drained");
            assert_eq!(removal.data.drained_workers.len(), 1);
        }
        f.door.gone(by, URL, seen).expect("the row left");
        if at_the_drain {
            f.drain().execute(&mut removal).await.expect("skipped");
            assert!(removal.data.drained_workers.is_empty());
        } else {
            f.remove().execute(&mut removal).await.expect("skipped");
            assert!(removal.data.removed_workers.is_empty());
        }
        assert_eq!(removal.data.worker_urls, [URL]);
    }
}

#[tokio::test]
async fn another_makers_row_fails_a_registration_with_the_stores_sentence() {
    let f = Fixture::new();
    let workers = ranked_workers(2);
    let available = workers[0].url().to_owned();
    let occupied = workers[1].url().to_owned();
    f.laid(facts(workers[1].as_ref(), None));
    let before = f.objects.read_row_under(&occupied);
    let mut cx = f.registration(WorkerJobAsker::Discovery, workers);
    let write = f.write();
    let error = write.execute(&mut cx).await.expect_err("another maker");
    assert_eq!(
        error.to_string(),
        "Step failed: write_workers_at_door - the row was made by a control call: its maker alone changes it"
    );
    assert!(!StepExecutor::<Registration>::is_retryable(&write, &error));
    assert_eq!(f.objects.read_row_under(&occupied), before);
    assert!(f.objects.read_row_under(&available).is_none());
    assert!(cx.data.workers.is_none());
}

#[tokio::test]
async fn a_fact_past_its_bound_fails_a_registration_by_its_name() {
    let f = Fixture::new();
    let mut cx = f.registration(WorkerJobAsker::Startup, vec![worker(URL, &"m".repeat(257))]);
    let write = f.write();
    let error = write
        .execute(&mut cx)
        .await
        .expect_err("model id is too long");
    assert!(
        matches!(&error, WorkflowError::StepFailed { step_id, message }
        if step_id == &StepId::new("write_workers_at_door") && message.starts_with("models"))
    );
    assert!(!StepExecutor::<Registration>::is_retryable(&write, &error));
    assert_eq!(f.store.epoch(), 0);
}

/// A found encoder's row weighs its end of the encode handoff. Two
/// workers that discovery finds hold the same labels, which fill their
/// rows and state the producer's role on a connector: a decode, whose row
/// states no end and weighs the row's bound, and an encoder, whose row
/// weighs its end more. The decode's job writes its row. The encoder's job
/// fails at the door's step by the row's name, in the store's words, is
/// tried no second time and writes nothing.
#[tokio::test]
async fn a_found_encoders_row_past_its_bound_fails_its_registration_by_the_rows_name() {
    let filled = |kind: WorkerType, last: usize| -> Arc<dyn Worker> {
        let mut built = <BasicWorkerBuilder>::new(URL)
            .model(ModelCard::new("model"))
            .worker_type(kind)
            .runtime_type(RuntimeType::Vllm)
            .label("supports_ec_transfer", "true")
            .label("ec_role", "ec_producer")
            .label("ec_connector", "c")
            .label("fill", "x".repeat(last));
        for at in 0..4 {
            built = built.label(format!("fill-{at}"), "x".repeat(3_900));
        }
        Arc::new(built.build())
    };
    let maker = Registrant::provider("discovery", URL).expect("the spec's address is the key");
    let weight = |built: &Arc<dyn Worker>| found::stated(built.as_ref(), None, None).weight(&maker);
    let last = WorkerFacts::ROW_BYTES - weight(&filled(WorkerType::Decode, 0));
    for (kind, fits) in [(WorkerType::Decode, true), (WorkerType::Encode, false)] {
        let f = Fixture::new();
        let mut cx = f.registration(WorkerJobAsker::Discovery, vec![filled(kind, last)]);
        let write = f.write();
        let answer = write.execute(&mut cx).await;
        if fits {
            assert_eq!(answer.expect("a row at its bound"), StepResult::Success);
            continue;
        }
        let error = answer.expect_err("a row past its bound");
        assert_eq!(
            error.to_string(),
            "Step failed: write_workers_at_door - row: a row is at most 16384 bytes on the wire"
        );
        assert!(!StepExecutor::<Registration>::is_retryable(&write, &error));
        assert_eq!(f.store.epoch(), 0);
    }
}

struct Shut(MembershipWriteRefused);

impl MembershipWriter for Shut {
    fn found(
        &self,
        _: &Registrant,
        _: Precondition,
        _: &str,
        _: &dyn Fn(Option<&WorkerFacts>) -> WorkerFacts,
    ) -> Result<MembershipWriteOutcome, MembershipWriteRefused> {
        Err(self.0.clone())
    }

    fn found_rows(
        &self,
        _: &Registrant,
        _: Precondition,
        _: &[Arc<dyn Worker>],
        _: Option<Over<'_>>,
    ) -> Result<Vec<MembershipWriteOutcome>, MembershipWriteRefused> {
        Err(self.0.clone())
    }

    fn drained(
        &self,
        _: Remover<'_>,
        _: &str,
        _: RowRevision,
    ) -> Result<MembershipWriteOutcome, MembershipWriteRefused> {
        Err(self.0.clone())
    }

    fn gone(
        &self,
        _: Remover<'_>,
        _: &str,
        _: RowRevision,
    ) -> Result<MembershipWriteOutcome, MembershipWriteRefused> {
        Err(self.0.clone())
    }
}

#[tokio::test]
async fn a_door_that_does_not_lead_fails_a_removal_step_with_no_second_attempt() {
    let f = Fixture::new();
    let built = worker(URL, "model");
    f.seed(&Registrant::Control, built.as_ref())
        .expect("registered");
    let live = f.host.registry.get_by_url(URL).expect("the held worker");
    let mut removal = f.removal(WorkerJobAsker::Api, vec![Arc::clone(&live)]);

    let door: Arc<dyn MembershipWriter> = Arc::new(Shut(MembershipWriteRefused::NotLeading(
        "follower".to_owned(),
    )));
    let drain = DrainWorkersInStore {
        door: Arc::clone(&door),
        ..f.drain()
    };
    let error = drain.execute(&mut removal).await.expect_err("a follower");
    assert!(!StepExecutor::<Removal>::is_retryable(&drain, &error));
    assert!(removal.data.drained_workers.is_empty());

    removal.data.drained_workers.push(live);
    let remove = RemoveWorkersFromStore { door, ..f.remove() };
    let error = remove.execute(&mut removal).await.expect_err("a follower");
    assert!(!StepExecutor::<Removal>::is_retryable(&remove, &error));
    assert!(removal.data.removed_workers.is_empty());
}

#[tokio::test]
async fn a_registration_retries_only_when_the_door_or_row_moved() {
    for (refusal, retryable) in [
        (
            MembershipWriteRefused::NotLeading("follower".to_owned()),
            true,
        ),
        (MembershipWriteRefused::Moved, true),
        (MembershipWriteRefused::Absent, false),
        (MembershipWriteRefused::OutOfScope, false),
    ] {
        let f = Fixture::new();
        let mut cx = f.registration(WorkerJobAsker::Api, vec![worker(URL, "model")]);
        let write = WriteWorkersToStore {
            door: Arc::new(Shut(refusal)),
            ..f.write()
        };
        let error = write.execute(&mut cx).await.expect_err("refused");
        assert!(matches!(&error, WorkflowError::StepFailed { step_id, .. }
            if step_id == &StepId::new("write_workers_at_door")));
        assert_eq!(
            StepExecutor::<Registration>::is_retryable(&write, &error),
            retryable
        );
    }
}

#[tokio::test]
async fn a_create_only_job_adds_a_row_and_fails_where_one_stands() {
    let f = Fixture::new();
    let mut cx = f.registration(WorkerJobAsker::Api, vec![worker(URL, "model")]);
    cx.data.registration_mode = WorkerRegistrationMode::CreateOnly;
    let write = f.write();
    assert_eq!(
        write.execute(&mut cx).await.expect("added"),
        StepResult::Success
    );
    let row = f.objects.read_row_under(URL).expect("the added row");
    assert_eq!(row.maker, Registrant::Control);

    let epoch = f.store.epoch();
    let error = write.execute(&mut cx).await.expect_err("the URL stands");
    assert_eq!(
        error.to_string(),
        "Step failed: write_workers_at_door - Worker http://worker:8000 already exists"
    );
    assert!(!StepExecutor::<Registration>::is_retryable(&write, &error));
    assert_eq!(f.store.epoch(), epoch);

    // Two ranks, the second standing with another label: the door
    // checks every rank in its one turn ahead of a write, so the first
    // is not written.
    let f = Fixture::new();
    let ranks = ranked_workers(2);
    f.laid(WorkerFacts {
        labels: [("tier".to_owned(), "gold".to_owned())].into(),
        ..facts(ranks[1].as_ref(), None)
    });
    let epoch = f.store.epoch();
    let mut cx = f.registration(WorkerJobAsker::Api, ranks);
    cx.data.registration_mode = WorkerRegistrationMode::CreateOnly;
    let error = f.write().execute(&mut cx).await.expect_err("a rank stands");
    assert_eq!(
        error.to_string(),
        "Step failed: write_workers_at_door - Worker http://worker:8000 already exists"
    );
    assert_eq!(f.store.epoch(), epoch);

    // The second standing as the job states it: the job is the same add
    // tried again, and it lays the first rank.
    let f = Fixture::new();
    let ranks = ranked_workers(2);
    f.laid(found::stated(ranks[1].as_ref(), None, None));
    let mut cx = f.registration(WorkerJobAsker::Api, ranks);
    cx.data.registration_mode = WorkerRegistrationMode::CreateOnly;
    f.write()
        .execute(&mut cx)
        .await
        .expect("the first rank laid");
    assert_eq!(f.objects.all_rows(&f.store).1.len(), 2);

    // Two free ranks are added whole.
    let f = Fixture::new();
    let mut cx = f.registration(WorkerJobAsker::Api, ranked_workers(2));
    cx.data.registration_mode = WorkerRegistrationMode::CreateOnly;
    f.write().execute(&mut cx).await.expect("two ranks added");
    assert_eq!(f.objects.all_rows(&f.store).1.len(), 2);
}

/// The registration step's write of an add, tried again, reads each rank
/// that stands as an upsert reads it. So a standing rank that states the
/// default window's own number is the job's own rank: the write lays the
/// rank that is left, and the rank that stood keeps its number.
#[tokio::test]
async fn an_add_tried_again_reads_a_standing_rank_as_an_upsert_does() {
    let number = u32::try_from(HealthCheckConfig::default().drain_settle_secs)
        .expect("the default window in a row's width");
    let f = Fixture::new();
    let ranks = ranked_workers(2);
    let own = found::stated(ranks[1].as_ref(), None, None);
    assert_eq!(own.drain_settle_secs, None);
    let standing = WorkerFacts {
        drain_settle_secs: Some(number),
        ..own
    };
    f.laid(standing.clone());
    let mut cx = f.registration(WorkerJobAsker::Api, ranks);
    cx.data.registration_mode = WorkerRegistrationMode::CreateOnly;
    f.write()
        .execute(&mut cx)
        .await
        .expect("the first rank laid");
    assert_eq!(f.objects.all_rows(&f.store).1.len(), 2);
    let kept = f
        .objects
        .read_row_under(&standing.key)
        .expect("the rank that stood");
    assert_eq!(kept.facts.drain_settle_secs, Some(number));
}

#[tokio::test]
async fn a_replacement_by_id_is_laid_over_the_row_behind_that_worker() {
    let f = Fixture::new();
    f.seed(&Registrant::Control, worker(URL, "model").as_ref())
        .expect("registered");
    let id = f.host.registry.get_id_by_url(URL).expect("the worker's id");
    let revision = f.host.registry.get(&id).expect("the worker").revision();
    let before = f.objects.read_row_under(URL).expect("the row");
    let by_id = |worker_id: &str, expected_revision| WorkerRegistrationMode::ReplaceById {
        worker_id: worker_id.to_owned(),
        expected_revision,
    };
    let relabelled = || -> Arc<dyn Worker> {
        let spec = WorkerSpec {
            models: vec![ModelCard::new("model")].into(),
            labels: [("tier".to_owned(), "silver".to_owned())].into(),
            ..WorkerSpec::new(URL.to_owned())
        };
        Arc::new(<BasicWorkerBuilder>::from_spec(spec).build())
    };
    let write = f.write();

    // Another revision than the job's, an id the registry does not
    // hold, a built worker at another URL, or two built workers: the
    // door is not asked.
    for (mode, workers, said) in [
        (
            by_id(id.as_str(), revision + 1),
            vec![relabelled()],
            "is no longer at revision",
        ),
        (
            by_id("no-such-id", revision),
            vec![relabelled()],
            "is no longer at revision",
        ),
        (
            by_id(id.as_str(), revision),
            vec![worker("http://other:8000", "model")],
            "is no longer at revision",
        ),
        (
            by_id(id.as_str(), revision),
            vec![relabelled(), relabelled()],
            "needs exactly one worker, got 2",
        ),
    ] {
        let mut cx = f.registration(WorkerJobAsker::Api, workers);
        cx.data.registration_mode = mode;
        let error = write.execute(&mut cx).await.expect_err("dropped");
        assert!(error.to_string().contains(said), "{error}");
        assert!(!StepExecutor::<Registration>::is_retryable(&write, &error));
    }
    assert_eq!(f.objects.read_row_under(URL).as_ref(), Some(&before));

    // The worker of that id at that revision: its row takes the new
    // labels in place, and the worker keeps its id in the registry.
    let mut cx = f.registration(WorkerJobAsker::Api, vec![relabelled()]);
    cx.data.registration_mode = by_id(id.as_str(), revision);
    assert_eq!(
        write.execute(&mut cx).await.expect("replaced"),
        StepResult::Success
    );
    let row = f.objects.read_row_under(URL).expect("the row");
    assert_eq!(row.id, before.id);
    assert_eq!(
        row.facts.labels.get("tier").map(String::as_str),
        Some("silver")
    );
    assert_eq!(f.host.registry.get_id_by_url(URL), Some(id.clone()));

    // The worker drains: its removal wins, and the replacement is told.
    let live = f.host.registry.get(&id).expect("the worker");
    let seen = f.objects.standing_of(&id, &live).expect("its row");
    f.door
        .drained(Remover::Registrant(&Registrant::Control), URL, seen)
        .expect("draining");
    let mut cx = f.registration(WorkerJobAsker::Api, vec![relabelled()]);
    cx.data.registration_mode = by_id(id.as_str(), live.revision());
    let error = write.execute(&mut cx).await.expect_err("draining");
    assert_eq!(
        error.to_string(),
        "Step failed: write_workers_at_door - Worker http://worker:8000 is draining, \
             so the replacement was dropped"
    );
}

/// A replacement by id is its maker's whole statement of what a
/// registration can state: a threshold it leaves out is cleared. An add
/// states its own. An upsert and an update in place keep the standing
/// row's.
#[tokio::test]
async fn a_replacement_by_id_clears_a_threshold_it_leaves_out_and_the_other_verbs_keep_it() {
    let f = Fixture::new();
    let limited = |waiting| -> Arc<dyn Worker> {
        let mut spec = WorkerSpec {
            models: vec![ModelCard::new("model")].into(),
            ..WorkerSpec::new(URL.to_owned())
        };
        spec.overload.waiting_requests = waiting;
        Arc::new(<BasicWorkerBuilder>::from_spec(spec).build())
    };
    let pair = || {
        f.objects
            .read_row_under(URL)
            .expect("the row")
            .facts
            .overload
    };
    let eight = Overload {
        waiting_requests: Some(8),
        ..Overload::default()
    };
    let standing = || {
        let id = f.host.registry.get_id_by_url(URL).expect("the worker's id");
        let live = f.host.registry.get(&id).expect("the worker");
        (id, live)
    };
    let write = f.write();

    // An add states its own pair.
    let mut cx = f.registration(WorkerJobAsker::Api, vec![limited(Some(8))]);
    cx.data.registration_mode = WorkerRegistrationMode::CreateOnly;
    write.execute(&mut cx).await.expect("added");
    assert_eq!(pair(), eight);

    // An upsert that leaves the threshold out keeps the row's.
    let mut cx = f.registration(WorkerJobAsker::Api, vec![limited(None)]);
    cx.data.registration_mode = WorkerRegistrationMode::Upsert;
    write.execute(&mut cx).await.expect("upserted");
    assert_eq!(pair(), eight);

    // So does an update in place.
    let (id, live) = standing();
    let seen = f.objects.standing_of(&id, &live).expect("its row");
    let over = Some(Over::Updated(&live));
    f.door
        .found_built(
            &Registrant::Control,
            Precondition::AtRevision(seen),
            &limited(None),
            over,
        )
        .expect("updated");
    assert_eq!(pair(), eight);

    // A replacement by id that leaves it out clears it.
    let (id, live) = standing();
    let by_id = |live: &Arc<dyn Worker>| WorkerRegistrationMode::ReplaceById {
        worker_id: id.as_str().to_owned(),
        expected_revision: live.revision(),
    };
    let mut cx = f.registration(WorkerJobAsker::Api, vec![limited(None)]);
    cx.data.registration_mode = by_id(&live);
    write.execute(&mut cx).await.expect("replaced");
    assert_eq!(pair(), Overload::default());
    let (_, live) = standing();

    // One that states a threshold sets it.
    let mut cx = f.registration(WorkerJobAsker::Api, vec![limited(Some(3))]);
    cx.data.registration_mode = by_id(&live);
    write.execute(&mut cx).await.expect("replaced again");
    assert_eq!(pair().waiting_requests, Some(3));
}

/// A row may state the drain window at the default's own number, as a
/// control call's registration does, and a built worker that waits the
/// default states no window of its own. An upsert and an update in place
/// keep the row's number. A replacement by id reads with no word of the
/// row: the row states the window the replacement's worker waits, as wide
/// as a row holds, or none at the default, whatever stood.
#[tokio::test]
async fn a_replacement_by_id_clears_a_window_at_the_default_and_the_other_verbs_keep_it() {
    let f = Fixture::new();
    let default = HealthCheckConfig::default().drain_settle_secs;
    let number = u32::try_from(default).expect("the default window in a row's width");
    let waiting = |window: u64| -> Arc<dyn Worker> {
        let spec = WorkerSpec {
            models: vec![ModelCard::new("model")].into(),
            ..WorkerSpec::new(URL.to_owned())
        };
        let checks = HealthCheckConfig {
            drain_settle_secs: window,
            ..HealthCheckConfig::default()
        };
        let built = <BasicWorkerBuilder>::from_spec(spec).health_config(checks);
        Arc::new(built.build())
    };
    let row = || f.objects.read_row_under(URL).expect("the row").facts;
    let standing = || {
        let id = f.host.registry.get_id_by_url(URL).expect("the worker's id");
        let live = f.host.registry.get(&id).expect("the worker");
        (id, live)
    };
    let write = f.write();

    // The row states the default's own number.
    f.laid(WorkerFacts {
        drain_settle_secs: Some(number),
        ..facts(waiting(default).as_ref(), None)
    });
    assert_eq!(row().drain_settle_secs, Some(number));

    // An upsert of a worker that waits the default keeps the row's.
    let mut cx = f.registration(WorkerJobAsker::Api, vec![waiting(default)]);
    cx.data.registration_mode = WorkerRegistrationMode::Upsert;
    write.execute(&mut cx).await.expect("upserted");
    assert_eq!(row().drain_settle_secs, Some(number));

    // So does an update in place.
    let (id, live) = standing();
    let seen = f.objects.standing_of(&id, &live).expect("its row");
    let over = Some(Over::Updated(&live));
    f.door
        .found_built(
            &Registrant::Control,
            Precondition::AtRevision(seen),
            &waiting(default),
            over,
        )
        .expect("updated");
    assert_eq!(row().drain_settle_secs, Some(number));

    // A replacement by id that waits another window states it over the
    // row's number.
    let (id, live) = standing();
    let by_id = |live: &Arc<dyn Worker>| WorkerRegistrationMode::ReplaceById {
        worker_id: id.as_str().to_owned(),
        expected_revision: live.revision(),
    };
    let mut cx = f.registration(WorkerJobAsker::Api, vec![waiting(default + 40)]);
    cx.data.registration_mode = by_id(&live);
    write.execute(&mut cx).await.expect("replaced");
    assert_eq!(row().drain_settle_secs, Some(number + 40));

    // One that waits the default states no window, whatever stood.
    f.laid(WorkerFacts {
        drain_settle_secs: Some(number),
        ..row()
    });
    assert_eq!(row().drain_settle_secs, Some(number));
    let (_, live) = standing();
    let mut cx = f.registration(WorkerJobAsker::Api, vec![waiting(default)]);
    cx.data.registration_mode = by_id(&live);
    write.execute(&mut cx).await.expect("replaced again");
    assert_eq!(row().drain_settle_secs, None);

    // Over a row that states none, one that waits another window sets it.
    let (_, live) = standing();
    let mut cx = f.registration(WorkerJobAsker::Api, vec![waiting(default + 40)]);
    cx.data.registration_mode = by_id(&live);
    write.execute(&mut cx).await.expect("replaced a third time");
    assert_eq!(row().drain_settle_secs, Some(number + 40));
}

/// At a step's second read a worker registered anew under the URL is
/// told from the one the step selected, and from one that left. A URL's
/// next life is laid in its old life's place: an object stands under the
/// id still, at another revision, and a step tells its worker moved by
/// that. A worker registered behind a removal stands under another id.
#[tokio::test]
async fn a_worker_registered_anew_between_a_steps_reads_is_told_from_one_gone() {
    let f = Fixture::new();
    f.seed(&Registrant::Control, worker(URL, "model").as_ref())
        .expect("registered");
    let first = f.host.registry.get_id_by_url(URL).expect("its id");
    let Held::Is(selected) = held(&f.host.registry, &first, URL) else {
        panic!("the worker stands under its id");
    };
    // What a step keeps of its first read: the id and the revision.
    let revision = selected.revision();

    // Other models: the URL's next life, in its old life's place.
    f.seed(&Registrant::Control, worker(URL, "other").as_ref())
        .expect("registered anew");
    let second = f.host.registry.get_id_by_url(URL).expect("its id still");
    assert_eq!(first, second, "the registry's id of the address");
    let Held::Is(moved) = held(&f.host.registry, &first, URL) else {
        panic!("the next life stands under the id");
    };
    assert!(!Arc::ptr_eq(&selected, &moved), "another object");
    assert_ne!(moved.revision(), revision, "the revision tells the move");

    let live = f.host.registry.get(&second).expect("the worker");
    let seen = f.objects.standing_of(&second, &live).expect("its row");
    f.door
        .gone(Remover::Registrant(&Registrant::Control), URL, seen)
        .expect("removed");
    assert!(matches!(held(&f.host.registry, &second, URL), Held::Gone));

    // Behind the removal a registration stands under a new id.
    f.seed(&Registrant::Control, worker(URL, "model").as_ref())
        .expect("registered again");
    let third = f.host.registry.get_id_by_url(URL).expect("the new id");
    assert_ne!(second, third);
    assert!(matches!(held(&f.host.registry, &second, URL), Held::Anew));
}

#[tokio::test]
async fn a_registration_needs_created_workers_and_an_asker_that_registers() {
    let f = Fixture::new();
    let mut cx = f.registration(WorkerJobAsker::Health, vec![worker(URL, "model")]);
    let write = f.write();
    let error = write
        .execute(&mut cx)
        .await
        .expect_err("health cannot register");
    assert!(matches!(&error, WorkflowError::StepFailed { step_id, .. }
        if step_id == &StepId::new("write_workers_at_door")));
    assert!(!StepExecutor::<Registration>::is_retryable(&write, &error));
    cx.data.actual_workers = None;
    let error = write
        .execute(&mut cx)
        .await
        .expect_err("nothing was created");
    assert!(matches!(&error, WorkflowError::ContextValueNotFound(name) if name == "workers"));
    assert!(!StepExecutor::<Registration>::is_retryable(&write, &error));
    assert_eq!(f.store.epoch(), 0);
}

#[tokio::test(start_paused = true)]
async fn a_removal_marks_its_rows_draining_and_takes_them_behind_the_workers_own_window() {
    let f = Fixture::new();
    // The registration states a drain window of thirty seconds: the row
    // carries it, and the object the holder builds settles by it.
    let checks = HealthCheckConfig {
        drain_settle_secs: 30,
        ..HealthCheckConfig::default()
    };
    let built = <BasicWorkerBuilder>::from_spec(WorkerSpec::new(URL.to_owned()))
        .health_config(checks)
        .build();
    let mut cx = f.registration(WorkerJobAsker::Api, vec![Arc::new(built)]);
    f.write().execute(&mut cx).await.expect("registered");
    let live = f.host.registry.get_by_url(URL).expect("the held worker");
    let workflow = removal_from_store::<Host>(Arc::clone(&f.door), Arc::clone(&f.objects), SCOPE);
    let engine = WorkflowEngine::new();
    engine
        .register_workflow(workflow)
        .expect("the removal definition");
    let data = f.removal(WorkerJobAsker::Api, Vec::new()).data;

    let at = Instant::now();
    let run = engine
        .start_workflow(WorkflowId::new("worker_removal"), data)
        .await
        .expect("started");
    time::sleep(Duration::from_secs(29)).await;
    assert_eq!(
        f.objects
            .told_row_under(&f.store, URL)
            .expect("drain is settling")
            .status,
        WorkerStatus::Draining
    );
    let timeout = Duration::from_secs(4);
    let state = time::timeout(
        timeout,
        engine.wait_for_terminal_state(run, "removal", timeout),
    )
    .await
    .expect("the settle window ended")
    .expect("the final removal state");
    assert_eq!(state.status, WorkflowStatus::Completed);
    assert!(at.elapsed() >= Duration::from_secs(30));
    let data = state.context.data;
    for workers in [&data.drained_workers, &data.removed_workers] {
        assert_eq!(workers.len(), 1);
        assert!(Arc::ptr_eq(&workers[0], &live));
    }
    assert!(f.objects.read_row_under(URL).is_none());
    assert!(
        f.host.registry.get_by_url(URL).is_none(),
        "gone with its row"
    );
}

#[tokio::test]
async fn a_removal_leaves_a_worker_its_pins_do_not_name() {
    let f = Fixture::new();
    f.seed(&Registrant::Control, worker(URL, "model").as_ref())
        .expect("registered");
    let live = f.host.registry.get_by_url(URL).expect("the held worker");
    let row = f.objects.read_row_under(URL);
    let mut cx = f.removal(WorkerJobAsker::Api, vec![live]);
    cx.data.config.expected_revisions = Some(HashMap::new());
    assert_eq!(
        f.drain().execute(&mut cx).await.expect("skipped"),
        StepResult::Success
    );
    assert!(cx.data.drained_workers.is_empty());
    assert!(cx.data.worker_urls.is_empty());
    assert_eq!(f.objects.read_row_under(URL), row);
}

#[tokio::test]
async fn a_removal_pinned_at_another_revision_of_the_object_leaves_the_row() {
    let f = Fixture::new();
    f.seed(&Registrant::Control, worker(URL, "model").as_ref())
        .expect("registered");
    let id = f.host.registry.get_id_by_url(URL).expect("the object id");
    let live = f.host.registry.get(&id).expect("the held worker");
    let old_pin = Some(live.revision() + 1);
    let row = f.objects.read_row_under(URL);
    let mut cx = f.removal(WorkerJobAsker::Api, vec![live]);
    cx.data.config.expected_revisions = Some([(id.as_str().to_owned(), old_pin)].into());
    assert_eq!(
        f.drain().execute(&mut cx).await.expect("skipped"),
        StepResult::Success
    );
    assert!(cx.data.drained_workers.is_empty());
    assert!(cx.data.worker_urls.is_empty());
    assert_eq!(f.objects.read_row_under(URL), row);
}

#[tokio::test]
async fn a_removal_leaves_workers_without_a_row() {
    let f = Fixture::new();
    let live = worker(URL, "model");
    f.host
        .registry
        .register(Arc::clone(&live))
        .expect("an object without a row");
    let door: Arc<dyn MembershipWriter> = Arc::new(Shut(MembershipWriteRefused::NotLeading(
        "follower".to_owned(),
    )));
    let drain = DrainWorkersInStore {
        door: Arc::clone(&door),
        ..f.drain()
    };
    let remove = RemoveWorkersFromStore { door, ..f.remove() };
    let mut removal = f.removal(WorkerJobAsker::Api, vec![Arc::clone(&live)]);
    assert_eq!(
        drain.execute(&mut removal).await.expect("no standing"),
        StepResult::Success
    );
    assert!(removal.data.drained_workers.is_empty());
    removal.data.drained_workers.push(live);
    assert_eq!(
        remove.execute(&mut removal).await.expect("no standing"),
        StepResult::Success
    );
    assert!(removal.data.removed_workers.is_empty());
    assert_eq!(f.store.epoch(), 0);
    // Not the store's worker: the job keeps it for the host's own steps.
    assert_eq!(removal.data.worker_urls, [URL]);

    // A worker gone from the registry stays the job's as well.
    let mut gone = f.removal(
        WorkerJobAsker::Api,
        vec![worker("http://gone:8000", "model")],
    );
    f.drain()
        .execute(&mut gone)
        .await
        .expect("nothing to drain");
    assert_eq!(gone.data.worker_urls, ["http://gone:8000"]);
}

#[cfg(feature = "controller")]
#[test]
fn a_removal_skip_logs_one_reason_and_masks_the_address() {
    use tracing::{
        subscriber::{self, NoSubscriber},
        Dispatch, Level,
    };

    let log = tempfile::NamedTempFile::new().expect("a file for this case");
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(Level::DEBUG)
        .with_ansi(false)
        .without_time()
        .with_writer(log.reopen().expect("the log writer"))
        .finish();
    let _beside = Dispatch::new(NoSubscriber::default());
    let _kept = subscriber::set_default(subscriber);

    let url = "http://user:secret@worker:8000/p?token=hidden";
    let answers = [
        (
            MembershipWriteRefused::Moved,
            "DEBUG",
            "the membership row moved",
            Left::Standing,
        ),
        (
            MembershipWriteRefused::Absent,
            "DEBUG",
            "no row is registered under the URL",
            Left::Gone,
        ),
        (
            MembershipWriteRefused::NotRegistrant("another maker's row".to_owned()),
            "WARN",
            "another maker's row",
            Left::Refused("another maker's row".to_owned()),
        ),
        (
            MembershipWriteRefused::OutOfScope,
            "WARN",
            "the row's maker is outside the health removal scope",
            Left::Refused("the row's maker is outside the health removal scope".to_owned()),
        ),
    ];
    for (refusal, _, _, left) in &answers {
        let answer = removal_answer("drain_workers_at_door", url, Err(refusal.clone()));
        assert_eq!(&answer.expect("left alone"), left);
    }
    let log = std::fs::read_to_string(log.path()).expect("the log text");
    assert_eq!(log.lines().count(), answers.len(), "{log}");
    for (line, (_, level, reason, _)) in log.lines().zip(answers) {
        assert!(line.contains(level) && line.contains(reason), "{line}");
        assert!(line.contains("http://***@worker:8000/p"), "{line}");
    }
    for unmasked in ["user", "secret", "hidden"] {
        assert!(!log.contains(unmasked), "{log}");
    }
}

/// A row that moved under the held object is left, and its worker leaves
/// the job at either step.
#[tokio::test]
async fn a_removal_leaves_a_row_that_moved_and_drops_its_worker_from_the_job() {
    let f = Fixture::around();
    let built = worker(URL, "model");
    f.seed(&Registrant::Control, built.as_ref())
        .expect("registered");
    lay_standing(&f.objects, &f.store);
    let live = f.host.registry.get_by_url(URL).expect("the held worker");
    f.door
        .found(&Registrant::Control, Precondition::Any, URL, &|old| {
            WorkerFacts {
                priority: 5,
                ..facts(built.as_ref(), old)
            }
        })
        .expect("the row moved in place");
    let row = f.store.by_key(URL);
    for at_the_drain in [true, false] {
        let mut removal = f.removal(WorkerJobAsker::Api, vec![Arc::clone(&live)]);
        if at_the_drain {
            f.drain().execute(&mut removal).await.expect("skipped");
            assert!(removal.data.drained_workers.is_empty());
        } else {
            removal.data.drained_workers.push(Arc::clone(&live));
            f.remove().execute(&mut removal).await.expect("skipped");
            assert!(removal.data.removed_workers.is_empty());
        }
        assert!(removal.data.worker_urls.is_empty());
        assert_eq!(f.store.by_key(URL), row);
    }
}

/// A removal the door refuses its asker fails the drain with the door's
/// sentence where the job drained nothing. Beside a worker the job
/// drained, the refused one leaves the job.
#[tokio::test]
async fn a_removal_the_door_refuses_its_asker_fails_with_the_doors_sentence() {
    let provider = Registrant::provider("discovery", URL).expect("a provider's maker");
    for (maker, asker, said) in [
        (
            provider.clone(),
            WorkerJobAsker::Api,
            "the row is provider discovery's: its worker is changed at the provider's source",
        ),
        (
            Registrant::Control,
            WorkerJobAsker::Health,
            "the row's maker is outside the health removal scope",
        ),
    ] {
        let f = Fixture::new();
        f.seed(&maker, worker(URL, "model").as_ref())
            .expect("registered");
        let live = f.host.registry.get_by_url(URL).expect("the held worker");
        let row = f.objects.read_row_under(URL);
        let mut removal = f.removal(asker, vec![live]);
        let drain = f.drain();
        let error = drain.execute(&mut removal).await.expect_err("refused");
        assert_eq!(
            error.to_string(),
            format!("Step failed: drain_workers_at_door - {said}")
        );
        assert!(!StepExecutor::<Removal>::is_retryable(&drain, &error));
        assert_eq!(f.objects.read_row_under(URL), row);
    }

    let f = Fixture::new();
    let other = "http://other:8000";
    f.seed(&Registrant::Control, worker(URL, "model").as_ref())
        .expect("registered");
    f.seed(&provider, worker(other, "model").as_ref())
        .expect("registered");
    let both = [URL, other].map(|url| f.host.registry.get_by_url(url).expect("held"));
    let mut removal = f.removal(WorkerJobAsker::Api, both.to_vec());
    f.drain().execute(&mut removal).await.expect("one drained");
    assert_eq!(removal.data.drained_workers.len(), 1);
    assert_eq!(removal.data.worker_urls, [URL]);
}

#[tokio::test]
async fn a_worker_registered_again_while_it_drains_is_not_taken() {
    let f = Fixture::new();
    let built = worker(URL, "model");
    f.seed(&Registrant::Control, built.as_ref())
        .expect("registered");
    let live = f.host.registry.get_by_url(URL).expect("the held worker");
    let mut removal = f.removal(WorkerJobAsker::Api, vec![live]);
    f.drain().execute(&mut removal).await.expect("drained");
    assert_eq!(removal.data.drained_workers.len(), 1);

    f.door
        .found(&Registrant::Control, Precondition::Any, URL, &|old| {
            WorkerFacts {
                priority: 5,
                ..facts(built.as_ref(), old)
            }
        })
        .expect("registered again");
    let replacement = f
        .host
        .registry
        .get_by_url(URL)
        .expect("the replacement at the URL");
    assert!(!Arc::ptr_eq(&replacement, &removal.data.drained_workers[0]));
    let row = f.objects.told_row_under(&f.store, URL);
    assert_eq!(
        f.remove().execute(&mut removal).await.expect("skipped"),
        StepResult::Success
    );
    assert!(removal.data.removed_workers.is_empty());
    assert!(removal.data.worker_urls.is_empty());
    assert_eq!(f.objects.told_row_under(&f.store, URL), row);
    // Other facts, found again: the row is out of the drain as well.
    let status = row.map(|row| row.status);
    assert_ne!(status, Some(WorkerStatus::Draining));
}

#[test]
fn the_lines_at_the_door_order_their_steps() {
    let f = Fixture::new();
    for (behind, dependencies) in [
        (&[][..], &["create_local_worker"][..]),
        (
            &["check_local_worker", "create_external_workers"][..],
            &["check_local_worker", "create_external_workers"][..],
        ),
    ] {
        let workflow = registration_into_store::<Host>(
            f.host.registration_settings(),
            RegistrationGates::default(),
            Arc::clone(&f.door),
            Arc::clone(&f.objects),
            behind,
        );
        assert_eq!(workflow.id, WorkflowId::new("worker_registration"));
        let worker_steps = [
            ("detect_connection_mode", None),
            ("detect_backend", Some("detect_connection_mode")),
            ("discover_metadata", Some("detect_backend")),
            ("discover_dp_info", Some("discover_metadata")),
            ("create_local_worker", Some("discover_dp_info")),
        ];
        assert_eq!(workflow.steps.len(), worker_steps.len() + 1);
        for (step, (id, dependency)) in workflow.steps.iter().zip(worker_steps) {
            assert_eq!(step.id, StepId::new(id));
            assert_eq!(
                step.depends_on,
                dependency.map(StepId::new).into_iter().collect::<Vec<_>>()
            );
            assert!(step.depends_on_any.is_empty());
        }
        let detection = &workflow.steps[0];
        assert_eq!(detection.delay, Some(Duration::from_secs(11)));
        assert_eq!(detection.timeout, Some(Duration::from_secs(67)));
        assert!(
            matches!(&detection.retry_policy, Some(policy) if policy.max_attempts == 9
            && matches!(policy.backoff, BackoffStrategy::Fixed(value) if value == Duration::from_secs(7)))
        );
        let write = workflow.steps.last().expect("the write step");
        assert_eq!(write.id, StepId::new("write_workers_at_door"));
        assert_eq!(
            write.depends_on,
            dependencies
                .iter()
                .map(|id| StepId::new(*id))
                .collect::<Vec<_>>()
        );
        assert!(write.depends_on_any.is_empty());
        assert_eq!(write.timeout, Some(Duration::from_secs(5)));
        assert!(matches!(write.on_failure, FailureAction::FailWorkflow));
        assert!(write.retry_policy.is_none());
        let retry = workflow.default_retry_policy;
        assert_eq!(retry.max_attempts, 3);
        assert!(
            matches!(retry.backoff, BackoffStrategy::Exponential { base, max }
            if base == Duration::from_secs(1) && max == Duration::from_secs(30))
        );
    }

    let gated = registration_into_store::<Host>(
        f.host.registration_settings(),
        RegistrationGates {
            detection: Some("classify_worker"),
            creation: Some("prepare_worker"),
        },
        Arc::clone(&f.door),
        Arc::clone(&f.objects),
        &[],
    );
    assert_eq!(gated.steps[0].depends_on, [StepId::new("classify_worker")]);
    assert_eq!(gated.steps[0].delay, None);
    assert_eq!(gated.steps[4].depends_on, [StepId::new("prepare_worker")]);

    let mut workflow = removal_from_store::<Host>(f.door, f.objects, SCOPE);
    assert_eq!(workflow.id, WorkflowId::new("worker_removal"));
    assert!(workflow.validate().is_ok());
    let edges = [
        ("find_workers_to_remove", None),
        ("settle_drained_workers", Some("drain_workers_at_door")),
        ("drain_workers_at_door", Some("find_workers_to_remove")),
        ("remove_workers_at_door", Some("settle_drained_workers")),
    ];
    assert_eq!(workflow.steps.len(), edges.len());
    for (step, (id, dependency)) in workflow.steps.iter().zip(edges) {
        assert_eq!(step.id, StepId::new(id));
        assert_eq!(
            step.depends_on,
            dependency.map(StepId::new).into_iter().collect::<Vec<_>>()
        );
        assert!(step.depends_on_any.is_empty());
        // The two writes at the door are this module's: ten seconds and
        // one attempt each. The other two steps are the worker crate's.
        if id.ends_with("_at_door") {
            assert!(matches!(step.on_failure, FailureAction::FailWorkflow));
            assert_eq!(step.timeout, Some(Duration::from_secs(10)));
            let retry = step.retry_policy.as_ref().expect("one attempt");
            assert_eq!(retry.max_attempts, 1);
            assert!(matches!(retry.backoff, BackoffStrategy::Fixed(value) if value.is_zero()));
        }
    }
}
