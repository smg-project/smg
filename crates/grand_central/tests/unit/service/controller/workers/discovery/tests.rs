use std::{collections::BTreeMap, error::Error, fs, io, path::PathBuf, time::Duration};

use rcgen::{BasicConstraints, CertificateParams, DnType, IsCa, Issuer, KeyPair};
use serde_json::json;
use smg_service_discovery::{
    testing::{Queued, RecordedJobs},
    FileDiscoveryConfig,
};
use tempfile::TempDir;
use tokio::{sync::oneshot, task::JoinSet};

use super::*;
use crate::{
    service::{
        controller::{
            config::tests::valid,
            workers::worker_objects::{
                tests::{engine, engine_asking},
                WorkerObjects,
            },
            Controller,
        },
        elector::{ElectError, ElectionSettings, Elector},
    },
    stages::registry::StageRegistry,
    store::{MemoryStore, Registrant, WorkerFacts, WorkerRow},
    worker_host::DISCOVERY,
};

#[path = "../../../../../../examples/own_client/client.rs"]
pub(super) mod client;
#[path = "../../../../../../examples/own_client/worker.rs"]
mod worker;

impl Discovery {
    fn new(settings: RuntimeDiscoveryConfig, host: Arc<Host>, fence: Arc<Fence>) -> Self {
        Self {
            settings,
            host,
            fence,
            _jobs: None,
            signals: None,
        }
    }
}

const WORKER: &str = "http://worker:8000";
const OTHER: &str = "http://other:8000";
const KEY: &str = "discovery-key";
const INTERVAL: Duration = Duration::from_secs(1);
const WAIT: Duration = Duration::from_secs(5);
const PASS: Duration = Duration::from_millis(1250);
/// What a served registration and a served removal each end within: a pass,
/// the worker's dial and, for a removal, its settle window.
const SERVED: Duration = Duration::from_secs(30);

struct ManifestFile(TempDir);

impl ManifestFile {
    fn path(&self) -> PathBuf {
        self.0.path().join("workers.json")
    }

    fn settings(&self) -> DiscoveryConfig {
        DiscoveryConfig::File(FileDiscoveryConfig {
            path: self.path(),
            check_interval_secs: INTERVAL.as_secs(),
        })
    }

    fn publish(&self, urls: &[&str]) -> io::Result<()> {
        let workers: Vec<_> = urls.iter().map(|url| json!({ "url": url })).collect();
        self.publish_text(&json!({ "version": 1, "workers": workers }).to_string())
    }

    fn publish_text(&self, text: &str) -> io::Result<()> {
        let incoming = self.0.path().join("incoming.json");
        fs::write(&incoming, text)?;
        fs::rename(incoming, self.path())
    }
}

struct Bed {
    file: ManifestFile,
    settings: RuntimeDiscoveryConfig,
    elector: Elector,
    standing: watch::Sender<ElectionObservation>,
    stop: watch::Sender<bool>,
    workers: WorkerObjects,
    store: Arc<MemoryStore>,
    host: Arc<Host>,
    jobs: Arc<RecordedJobs>,
    tasks: JoinSet<()>,
}

impl Bed {
    fn new() -> Result<Self, Box<dyn Error>> {
        Self::with_lease(ElectionSettings {
            duration: Duration::from_secs(60),
            renew_deadline: Duration::from_secs(30),
            ..ElectionSettings::default()
        })
    }

    fn with_lease(lease: ElectionSettings) -> Result<Self, Box<dyn Error>> {
        let file = ManifestFile(tempfile::tempdir()?);
        let settings = RuntimeDiscoveryConfig::from_config(&file.settings(), Some(Roles::Regular))?;
        let elector = Elector::alone("controller", lease)?;
        let (standing, _) = watch::channel(ElectionObservation::default());
        let (stop, _) = watch::channel(false);
        let store = Arc::new(MemoryStore::new());
        let workers = WorkerObjects::new(Arc::clone(&store));
        let host = Arc::new(Host::new(workers.holder(), Some(Credential::for_test(KEY))));
        let jobs = Arc::new(RecordedJobs::default());
        Ok(Self {
            file,
            settings,
            elector,
            standing,
            stop,
            workers,
            store,
            host,
            jobs,
            tasks: JoinSet::new(),
        })
    }

    fn take(&mut self) -> Result<(), ElectError> {
        self.elector.tick(Instant::now())?;
        self.standing.send_replace(ElectionObservation::default());
        Ok(())
    }

    fn leave(&mut self) -> Result<(), ElectError> {
        self.elector.step_down(None, Instant::now())?;
        self.standing.send_replace(ElectionObservation::default());
        Ok(())
    }

    fn discovery(&self) -> Discovery {
        Discovery::new(
            self.settings.clone(),
            Arc::clone(&self.host),
            self.elector.fence(),
        )
    }

    fn run(&mut self) {
        let discovery = self.discovery();
        let standing = self.standing.subscribe();
        let stop = self.stop.subscribe();
        self.tasks
            .spawn(async move { discovery.run(standing, stop).await });
    }

    fn install_queue(&self) -> bool {
        self.host.set_jobs(self.jobs.clone())
    }

    async fn wait_for_job(&self, index: usize) -> Option<Queued> {
        until(WAIT, || self.jobs.queued().into_iter().nth(index)).await
    }

    async fn stays_at(&self, count: usize) -> bool {
        until(PASS, || (self.jobs.queued().len() > count).then_some(()))
            .await
            .is_none()
    }

    fn row(&self, url: &str, labels: BTreeMap<String, String>) -> Option<WorkerRow> {
        self.row_by(url, labels, Registrant::Control)
    }

    fn found(&self, url: &str, labels: BTreeMap<String, String>) -> Option<WorkerRow> {
        let maker = Registrant::provider(DISCOVERY, url).ok()?;
        self.row_by(url, labels, maker)
    }

    fn row_by(
        &self,
        url: &str,
        labels: BTreeMap<String, String>,
        maker: Registrant,
    ) -> Option<WorkerRow> {
        let facts = WorkerFacts {
            key: url.to_owned(),
            engine: url.to_owned(),
            models: vec!["model".to_owned()],
            dp_size: 1,
            labels,
            ..WorkerFacts::default()
        };
        let objects = self.workers.objects();
        objects.upsert(&self.store, facts, maker)?;
        objects.read_row_under(url)
    }

    async fn stop(&mut self) -> Result<(), Box<dyn Error>> {
        self.stop.send_replace(true);
        time::timeout(WAIT, self.tasks.join_next())
            .await?
            .ok_or_else(|| io::Error::other("no discovery task"))??;
        Ok(())
    }
}

pub(super) async fn grpc_engine(model: &str) -> (String, oneshot::Sender<()>, JoinSet<()>) {
    let (url, stop, task) = engine(model).await;
    (url.replacen("http://", "grpc://", 1), stop, task)
}

async fn until<T>(bound: Duration, mut read: impl FnMut() -> Option<T>) -> Option<T> {
    time::timeout(bound, async {
        let mut tick = time::interval(Duration::from_millis(10));
        loop {
            if let Some(value) = read() {
                return value;
            }
            tick.tick().await;
        }
    })
    .await
    .ok()
}

#[tokio::test]
async fn a_leading_controller_registers_what_its_source_names_and_removes_what_it_drops(
) -> Result<(), Box<dyn Error>> {
    use smg_service_discovery::DiscoveryHost;

    let (url, _engine_stop, _engine) = grpc_engine("served").await;
    let file = ManifestFile(tempfile::tempdir()?);
    file.publish(&[url.as_str()])?;
    let mut config = valid();
    config.discovery = Some(DiscoverySettings::new(file.settings(), None, None)?);
    let controller = Controller::bind(config).await?;
    let discovery = controller.discovery.as_ref().expect("configured discovery");
    assert!(Arc::ptr_eq(&discovery.fence, &controller.fence()));
    assert!(discovery.host.jobs().is_some(), "the bind hands no queue");
    let workers = controller.workers();

    let (stop, stopped) = oneshot::channel();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let passes = async {
        let found = until(SERVED, || workers.read_row_under(&url)).await;
        let dropped = file.publish(&[]);
        let gone = until(SERVED, || {
            workers.read_row_under(&url).is_none().then_some(())
        })
        .await;
        let _ = stop.send(());
        (found, dropped, gone)
    };
    let (served, (found, dropped, gone)) = tokio::join!(serve, passes);
    served?;
    dropped?;
    let row = found.expect("the leader registered the manifest's worker");
    assert!(
        matches!(&row.maker, Registrant::Provider(by) if by.provider() == "discovery"),
        "{:?}",
        row.maker
    );
    assert_eq!(row.facts.models, ["served"]);
    assert!(
        gone.is_some(),
        "the worker the manifest dropped still stands"
    );
    Ok(())
}

#[tokio::test]
async fn a_controller_bound_with_a_hosts_connector_registers_a_found_worker_through_it(
) -> Result<(), Box<dyn Error>> {
    let told = worker::Told::of("made-up", 0, 0);
    let (address, _worker) = worker::serve(Arc::clone(&told)).await?;
    let url = format!("grpc://{address}");
    let file = ManifestFile(tempfile::tempdir()?);
    file.publish(&[url.as_str()])?;
    let mut config = valid();
    config.discovery = Some(DiscoverySettings::new(file.settings(), None, None)?);
    let catalog = StageRegistry::builtin();
    let controller = Controller::bind_dialing(config, catalog, Arc::new(client::Lines)).await?;
    let workers = controller.workers();

    let (stop, stopped) = oneshot::channel();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let passes = async {
        let found = until(SERVED, || workers.read_row_under(&url)).await;
        let _ = stop.send(());
        found
    };
    let (served, found) = tokio::join!(serve, passes);
    served?;
    let row = found.expect("the leader registered the manifest's worker");
    assert!(
        matches!(&row.maker, Registrant::Provider(by) if by.provider() == "discovery"),
        "{:?}",
        row.maker
    );
    assert_eq!(row.facts.models, ["made-up"]);
    let (health, model) = (told.asked("health"), told.asked("model"));
    assert!(health >= 1 && model >= 1, "asked: {health} and {model}");
    assert_eq!(told.asked_no_word(), 0, "a line of another protocol");
    Ok(())
}

async fn keyed_engine(model: &'static str) -> (String, impl Fn() -> usize, JoinSet<()>) {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    use axum::{
        extract::Request,
        http::{header::AUTHORIZATION, StatusCode},
        response::IntoResponse,
        Json, Router,
    };

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await;
    let listener = listener.expect("a port");
    let addr = listener.local_addr().expect("the port's address");
    let refused = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&refused);
    let routes = Router::new().fallback(move |request: Request| {
        let counted = Arc::clone(&counted);
        async move {
            let path = request.uri().path();
            if path == "/health" {
                return StatusCode::OK.into_response();
            }
            let sent = request.headers().get(AUTHORIZATION);
            if sent.map(|sent| sent.as_bytes()) != Some(format!("Bearer {KEY}").as_bytes()) {
                counted.fetch_add(1, Relaxed);
                return StatusCode::UNAUTHORIZED.into_response();
            }
            if path == "/v1/models" {
                let served = json!({ "id": model, "object": "model", "owned_by": "vllm" });
                return Json(json!({ "object": "list", "data": [served] })).into_response();
            }
            StatusCode::NOT_FOUND.into_response()
        }
    });
    let mut task = JoinSet::new();
    task.spawn(async move {
        let _ = axum::serve(listener, routes).await;
    });
    let refused = move || refused.load(Relaxed);
    (format!("http://{addr}"), refused, task)
}

#[tokio::test]
async fn a_leading_controller_calls_a_found_worker_with_its_worker_key(
) -> Result<(), Box<dyn Error>> {
    let (url, refused, _engine) = keyed_engine("served").await;
    let file = ManifestFile(tempfile::tempdir()?);
    file.publish(&[url.as_str()])?;
    let mut config = valid();
    config.discovery = Some(DiscoverySettings::new(
        file.settings(),
        None,
        Some(Credential::for_test(KEY)),
    )?);
    let controller = Controller::bind(config).await?;
    let _store = controller.store();
    let objects = controller.workers.holder();

    let (stop, stopped) = oneshot::channel();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let passes = async {
        let found = until(SERVED, || objects.read_row_under(&url)).await;
        let _ = stop.send(());
        found
    };
    let (served, found) = tokio::join!(serve, passes);
    served?;
    let row = found.expect("the leader registered the keyed engine's worker");
    assert!(
        matches!(&row.maker, Registrant::Provider(by) if by.provider() == "discovery"),
        "{:?}",
        row.maker
    );
    assert_eq!(row.facts.models, ["served"]);
    assert_eq!(refused(), 0, "a call went out with no key");
    let object = objects.registry().get_by_url(&row.facts.key);
    let object = object.expect("the found row's object");
    assert_eq!(object.api_key().map(String::as_str), Some(KEY));
    assert!(!format!("{row:?}").contains(KEY), "the row holds the key");
    Ok(())
}

#[tokio::test]
async fn a_controller_with_no_worker_key_registers_no_worker_that_asks_for_one(
) -> Result<(), Box<dyn Error>> {
    let (url, refused, _engine) = keyed_engine("served").await;
    let file = ManifestFile(tempfile::tempdir()?);
    file.publish(&[url.as_str()])?;
    let mut config = valid();
    config.discovery = Some(DiscoverySettings::new(file.settings(), None, None)?);
    let controller = Controller::bind(config).await?;
    let objects = controller.workers.holder();

    let (stop, stopped) = oneshot::channel();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let passes = async {
        let asked = until(SERVED, || (refused() > 0).then_some(())).await;
        time::sleep(PASS).await;
        let row = objects.read_row_under(&url);
        let _ = stop.send(());
        (asked, row)
    };
    let (served, (asked, row)) = tokio::join!(serve, passes);
    served?;
    assert!(asked.is_some(), "the engine refused no call");
    assert!(row.is_none(), "a row stands for the worker: {row:?}");
    Ok(())
}

#[tokio::test]
async fn a_controller_only_offers_grpc_workers_a_following_gateway_can_call(
) -> Result<(), Box<dyn Error>> {
    use smg_service_discovery::DiscoveryHost;
    use smg_worker::{
        jobs::{
            queue::{JobOutcomeError, JobQueue, JobQueueConfig},
            WorkerJob, WorkerJobAsker, WorkerRegistrationMode,
        },
        worker::WorkerSpec,
        workflow::DETECT_CONNECTION_MODE_STEP,
    };

    use crate::service::controller::State;

    for (credential, refused) in [
        (None, true),
        (Some("another-key"), true),
        (Some(KEY), false),
    ] {
        let (url, _stop, _engine) = engine_asking("served", Some(KEY)).await;
        let port = url.rsplit(':').next().and_then(|port| port.parse().ok());
        let engine = mock_worker::overrides::for_port(port.ok_or("the engine's port")?);
        let url = url.replacen("http://", "grpc://", 1);
        let file = ManifestFile(tempfile::tempdir()?);
        file.publish(&[])?;
        let settings =
            DiscoverySettings::new(file.settings(), None, credential.map(Credential::for_test))?;
        let mut config = valid();
        config.discovery = Some(settings.starting_by(StartTiming {
            timeout_secs: 3,
            check_interval_secs: 1,
            delay_secs: 0,
        }));
        let mut controller = Controller::bind(config).await?;
        controller.identity_as_told("gateway")?;
        #[cfg(feature = "follower")]
        let address = {
            use crate::service::controller::Scope;
            controller
                .addresses()
                .of(Scope::Gateway)
                .ok_or("no gateway listener")?
        };
        let discovery = controller.discovery.as_ref().expect("configured discovery");
        let mut spec = WorkerSpec::new(url.as_str());
        discovery.host.stamp(&mut spec);
        let host = discovery._jobs.as_ref().expect("registration host");
        let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(host));
        let register = |spec, asker| WorkerJob::Add {
            spec: Box::new(spec),
            mode: WorkerRegistrationMode::Upsert,
            asker,
            expected_pool_tls_digest: None,
        };
        let job = register(spec, WorkerJobAsker::Discovery);
        let objects = controller.workers();
        let mut readiness = controller.readiness();
        let served = controller.serve(async {
            assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
            let outcome = queue.submit_and_wait(job, SERVED).await;
            assert_eq!(readiness.state(), State::Leader);
            let Err(JobOutcomeError::Failed(why)) = outcome else {
                panic!("expected a failed registration, got {outcome:?}");
            };
            assert_eq!(engine.key_refusals() > 0, refused, "{why}");
            let reason = if refused {
                DETECT_CONNECTION_MODE_STEP
            } else {
                "following gateway"
            };
            assert!(why.contains(reason), "{why}");
            assert!(!why.contains(KEY) && !why.contains("another-key"));
            assert!(objects.read_row_under(&url).is_none());
            assert!(objects.registry().get_by_url(&url).is_none());
            #[cfg(feature = "follower")]
            if !refused {
                let (public, _stop, _engine) = grpc_engine("served").await;
                let control = register(WorkerSpec::new(public.as_str()), WorkerJobAsker::Api);
                queue
                    .submit_and_wait(control, SERVED)
                    .await
                    .expect("a public worker");
                time::timeout(SERVED, generate_through_follower(address, &public))
                    .await
                    .expect("the follower received the list and generated");
                assert_eq!(engine.key_refusals(), 0);
            }
        });
        // With every feature on, this future is over clippy's size limit: it goes on the heap.
        Box::pin(served).await?;
    }
    Ok(())
}

#[cfg(feature = "follower")]
async fn generate_through_follower(address: std::net::SocketAddr, public: &str) {
    use smg_grpc_client::{
        engine_port::GrpcConnector,
        vllm_proto::{self, generate_request::Input, generate_response::Response},
        VllmEngineClient,
    };
    use smg_worker::registry::WorkerRegistry;
    use tokio::sync::Notify;
    use tokio_stream::StreamExt;

    use crate::service::worker_follower::{LinkKeeper, WorkerFollowerSettings};

    let objects = Arc::new(
        Objects::<Members>::new(Arc::new(WorkerRegistry::new()))
            .with_connector(Arc::new(GrpcConnector)),
    );
    let settings = WorkerFollowerSettings::of(address.to_string(), None, "gateway-a".to_owned());
    let received = Arc::new(Notify::new());
    let signal = Arc::clone(&received);
    let keeper = LinkKeeper::start(
        settings,
        Arc::new(MemoryStore::new()),
        Arc::clone(&objects),
        move || signal.notify_one(),
    );
    received.notified().await;
    let workers = objects.registry().get_by_model("served");
    let [worker] = workers.as_ref() else {
        panic!("expected just the public worker, got {}", workers.len());
    };
    assert_eq!(worker.url(), public);
    let engine = worker
        .engine_connection()
        .await
        .expect("dial")
        .expect("gRPC")
        .downcast_arc::<VllmEngineClient>()
        .expect("vLLM");
    let request = vllm_proto::GenerateRequest {
        request_id: "followed".to_owned(),
        input: Some(Input::Tokenized(vllm_proto::TokenizedInput {
            input_ids: vec![1; 8],
            ..Default::default()
        })),
        sampling_params: Some(vllm_proto::SamplingParams {
            max_tokens: Some(1),
            ..Default::default()
        }),
        ..Default::default()
    };
    let mut stream = engine.generate(request).await.expect("generation");
    let frame = stream.next().await.expect("a frame").expect("generation");
    assert!(
        matches!(frame.response, Some(Response::Complete(done)) if !done.output_ids.is_empty())
    );
    assert!(stream.next().await.is_none());
    keeper.stop().await;
}

#[tokio::test]
async fn a_job_of_a_replica_that_leads_no_term_writes_nothing() -> Result<(), Box<dyn Error>> {
    use smg_service_discovery::DiscoveryHost;
    use smg_worker::{
        jobs::{WorkerJobAsker, WorkerRegistrationMode},
        worker::WorkerSpec,
    };

    let (url, _engine_stop, _engine) = grpc_engine("served").await;
    let file = ManifestFile(tempfile::tempdir()?);
    let mut config = valid();
    config.discovery = Some(DiscoverySettings::new(file.settings(), None, None)?);
    let controller = Controller::bind(config).await?;
    let discovery = controller.discovery.as_ref().expect("configured discovery");
    let jobs = discovery.host.jobs().expect("the queue of the bind");
    let written = controller.store.epoch();

    let asked = jobs.add_worker(
        WorkerSpec::new(url.as_str()),
        WorkerRegistrationMode::Upsert,
        WorkerJobAsker::Discovery,
    );
    assert_eq!(asked.await, Ok(true));
    let ended = until(SERVED, || (!jobs.job_in_flight(&url)).then_some(())).await;
    assert!(ended.is_some(), "the registration did not end");
    assert!(controller.store.by_key(&url).is_none());
    assert_eq!(controller.store.epoch(), written);
    Ok(())
}

#[tokio::test]
async fn a_replica_that_follows_starts_no_provider() -> Result<(), Box<dyn Error>> {
    let mut bed = Bed::new()?;
    bed.file.publish(&[WORKER])?;
    assert!(bed.install_queue());
    bed.standing.send_replace(ElectionObservation {
        holder: "controller".to_owned(),
        term: 1,
        looked: true,
        takeovers: [0; 2],
    });
    bed.run();
    assert!(bed.stays_at(0).await, "the follower queued a worker");
    assert_eq!(
        Arc::strong_count(&bed.host),
        2,
        "the follower started a provider"
    );
    bed.stop().await
}

#[tokio::test]
async fn a_lost_lead_ends_the_provider() -> Result<(), Box<dyn Error>> {
    let mut bed = Bed::new()?;
    bed.file.publish(&[WORKER])?;
    assert!(bed.install_queue());
    bed.take()?;
    bed.run();
    assert!(bed.wait_for_job(0).await.is_some());
    bed.jobs.hold(WORKER);

    bed.leave()?;
    let ended = until(PASS, || (Arc::strong_count(&bed.host) == 2).then_some(())).await;
    bed.file.publish(&[OTHER])?;
    assert!(
        bed.stays_at(1).await,
        "a provider queued a worker after losing the lead"
    );
    assert!(
        ended.is_some(),
        "the provider held the host after losing the lead"
    );
    bed.stop().await
}

#[tokio::test]
async fn a_closed_watch_ends_the_provider_and_the_runner_stays_until_the_stop(
) -> Result<(), Box<dyn Error>> {
    let mut bed = Bed::new()?;
    bed.file.publish(&[WORKER])?;
    assert!(bed.install_queue());
    bed.take()?;
    bed.run();
    assert!(bed.wait_for_job(0).await.is_some());
    bed.jobs.hold(WORKER);

    // The thread's end drops its sender. The provider's hold on the host
    // goes; the runner's own stays while it lives.
    let (gone, _) = watch::channel(ElectionObservation::default());
    drop(std::mem::replace(&mut bed.standing, gone));
    let ended = until(PASS, || (Arc::strong_count(&bed.host) <= 2).then_some(())).await;
    assert!(
        ended.is_some(),
        "the provider held the host after the watch closed"
    );
    assert!(
        time::timeout(PASS, bed.tasks.join_next()).await.is_err(),
        "the runner ended before the stop"
    );
    bed.stop().await
}

#[tokio::test]
async fn a_lead_that_ends_by_the_clock_ends_the_provider_with_no_word_from_the_election(
) -> Result<(), Box<dyn Error>> {
    let lead = Duration::from_secs(3);
    let mut bed = Bed::with_lease(ElectionSettings {
        duration: 2 * lead,
        renew_deadline: lead,
        ..ElectionSettings::default()
    })?;
    bed.file.publish(&[WORKER])?;
    assert!(bed.install_queue());
    bed.take()?;
    bed.run();
    assert!(bed.wait_for_job(0).await.is_some());
    bed.jobs.hold(WORKER);

    let ended = until(lead + PASS, || {
        (Arc::strong_count(&bed.host) == 2).then_some(())
    })
    .await;
    bed.file.publish(&[OTHER])?;
    assert!(
        bed.stays_at(1).await,
        "a provider queued a worker past the end of its lead"
    );
    assert!(
        ended.is_some(),
        "the provider held the host past the end of its lead"
    );
    bed.stop().await
}

#[tokio::test]
async fn a_second_take_starts_the_provider_again() -> Result<(), Box<dyn Error>> {
    let mut bed = Bed::new()?;
    bed.file.publish(&[WORKER])?;
    assert!(bed.install_queue());
    bed.take()?;
    bed.run();
    assert!(bed.wait_for_job(0).await.is_some());

    bed.file.publish_text("{")?;
    bed.leave()?;
    bed.take()?;
    assert!(bed.stays_at(1).await, "the old provider kept reconciling");
    bed.file.publish(&[OTHER])?;
    let Some(Queued::Add { spec, .. }) = bed.wait_for_job(1).await else {
        panic!("the next term did not start a provider");
    };
    assert_eq!(spec.url, OTHER);
    bed.stop().await
}

#[tokio::test]
async fn with_no_queue_a_pass_asks_nothing_and_asks_once_a_queue_stands(
) -> Result<(), Box<dyn Error>> {
    use smg_service_discovery::DiscoveryHost;
    use smg_worker::jobs::WorkerRegistrationMode::Upsert;

    let mut bed = Bed::new()?;
    bed.file.publish(&[WORKER])?;
    bed.take()?;
    bed.run();
    assert!(
        until(WAIT, || (Arc::strong_count(&bed.host) == 3).then_some(()))
            .await
            .is_some()
    );
    assert!(bed.stays_at(0).await);
    assert!(bed.host.jobs().is_none());
    assert!(bed.install_queue());
    let Some(Queued::Add { spec, mode, .. }) = bed.wait_for_job(0).await else {
        panic!("the next pass did not use the installed queue");
    };
    assert_eq!(spec.url, WORKER);
    assert!(
        spec.api_key.as_deref() == Some(KEY),
        "the worker key was not stamped"
    );
    assert_eq!(mode, Upsert);
    bed.stop().await?;
    assert_eq!(bed.jobs.queued().len(), 1);
    Ok(())
}

#[tokio::test]
async fn a_row_the_provider_registered_is_not_asked_again_and_one_it_no_longer_lists_is_removed(
) -> Result<(), Box<dyn Error>> {
    let mut bed = Bed::new()?;
    bed.file.publish(&[WORKER])?;
    assert!(bed.install_queue());
    bed.take()?;
    bed.run();
    let Some(Queued::Add { spec, .. }) = bed.wait_for_job(0).await else {
        panic!("expected the first pass to stamp the registration");
    };
    let row = bed
        .found(WORKER, spec.labels.into_iter().collect())
        .expect("owned row");
    let manual = bed.row(OTHER, BTreeMap::new()).expect("unlabelled row");
    let id = bed
        .workers
        .objects()
        .object(row.id)
        .expect("followed object");
    let revision = bed
        .workers
        .objects()
        .registry()
        .get_all_with_ids()
        .into_iter()
        .find_map(|(candidate, worker)| (candidate == id).then(|| worker.revision()))
        .expect("registry revision");

    assert!(
        bed.stays_at(1).await,
        "the same manifest queued another job"
    );
    // The queue holds a removal in flight once a pass asks for it, as a host's queue does, so a
    // second pass before the row is gone asks nothing.
    bed.jobs.hold_after_the_next_read("worker:8000");
    bed.file.publish(&[])?;
    let Some(Queued::Remove { url, guards, .. }) = bed.wait_for_job(1).await else {
        panic!("the provider did not remove its departed worker");
    };
    assert_eq!(url, "worker:8000");
    assert_eq!(guards, [(id, revision)]);
    let objects = bed.workers.objects();
    let removed = objects.remove(&bed.store, row.id, row.revision);
    assert!(removed.is_some());
    assert!(
        bed.stays_at(2).await,
        "a removal was queued for the unlabelled row"
    );
    assert!(bed.workers.objects().object(manual.id).is_some());
    bed.stop().await
}

#[tokio::test]
async fn stopping_waits_for_the_provider_to_release_the_host() -> Result<(), Box<dyn Error>> {
    let mut bed = Bed::new()?;
    bed.file.publish(&[WORKER])?;
    assert!(bed.install_queue());
    bed.take()?;
    let discovery = bed.discovery();
    let serve = async {
        discovery
            .run(bed.standing.subscribe(), bed.stop.subscribe())
            .await;
        Arc::strong_count(&bed.host)
    };
    let stop = async {
        assert!(bed.wait_for_job(0).await.is_some());
        bed.stop.send_replace(true);
    };
    let (remaining, ()) = time::timeout(WAIT, async { tokio::join!(serve, stop) }).await?;
    assert_eq!(remaining, 2);
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn a_failed_start_retries_at_the_check_interval_only_while_leading(
) -> Result<(), Box<dyn Error>> {
    use tokio::sync::mpsc;
    use tracing::instrument::WithSubscriber as _;

    let mut bed = Bed::new()?;
    bed.take()?;
    let discovery = bed.discovery();
    let term = bed
        .elector
        .fence()
        .leader_term(Instant::now())
        .expect("leading term");
    let log = bed.file.0.path().join("starts.log");
    let subscriber = tracing_subscriber::fmt()
        .without_time()
        .with_ansi(false)
        .with_writer(fs::File::create(&log)?)
        .finish();
    let (attempted, mut attempts) = mpsc::unbounded_channel();
    let refused = || async {
        let _ = attempted.send(time::Instant::now());
        Err(io::Error::other("start refused").into())
    };
    let retry = discovery
        .start(term, refused, false)
        .with_subscriber(subscriber);
    let lead = async {
        let first = attempts.recv().await.expect("first attempt");
        assert!(
            time::timeout(INTERVAL - Duration::from_millis(5), attempts.recv())
                .await
                .is_err(),
            "retried early"
        );
        assert_eq!(attempts.recv().await, Some(first + INTERVAL));
        bed.leave()
    };
    let (task, left) = time::timeout(WAIT, async { tokio::join!(retry, lead) }).await?;
    left?;
    assert!(task.is_none());
    assert!(attempts.try_recv().is_err(), "retried after the lead ended");
    let text = fs::read_to_string(log)?;
    assert_eq!(text.matches("ERROR").count(), 2);
    assert_eq!(text.matches("provider=\"file\"").count(), 2);
    Ok(())
}

#[tokio::test]
async fn a_provider_that_ends_by_itself_is_said_and_starts_again_after_the_check_interval(
) -> Result<(), Box<dyn Error>> {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use tokio::sync::mpsc;
    use tracing::instrument::WithSubscriber as _;

    let mut bed = Bed::new()?;
    bed.take()?;
    let discovery = bed.discovery();
    let log = bed.file.0.path().join("ends.log");
    let subscriber = tracing_subscriber::fmt()
        .without_time()
        .with_ansi(false)
        .with_writer(fs::File::create(&log)?)
        .finish();
    let count = AtomicUsize::new(0);
    let (started, mut starts) = mpsc::unbounded_channel();
    let start = || {
        let nth = count.fetch_add(1, Ordering::Relaxed);
        let _ = started.send(Instant::now());
        async move {
            #[expect(
                clippy::disallowed_methods,
                reason = "the runner holds the handle of the case's provider"
            )]
            let task = tokio::spawn(async move {
                assert_ne!(nth, 1, "the case's second provider panics");
            });
            Started::Ok(task)
        }
    };
    let serve = discovery
        .run_with(bed.standing.subscribe(), bed.stop.subscribe(), start)
        .with_subscriber(subscriber);
    let said = async {
        let said = until(WAIT, || {
            let text = fs::read_to_string(&log).ok()?;
            (text.matches("ERROR").count() >= 2).then_some(text)
        })
        .await;
        bed.stop.send_replace(true);
        said
    };
    let ((), said) = time::timeout(WAIT, async { tokio::join!(serve, said) }).await?;
    let text = said.expect("the two ends were not said");
    assert_eq!(text.matches("ended by itself").count(), 1);
    assert_eq!(text.matches("worker discovery failed").count(), 1);
    assert!(text.matches("provider=\"file\"").count() >= 2);
    let first = starts.recv().await.expect("the first start");
    let second = starts.recv().await.expect("the second start");
    assert!(
        second.duration_since(first) >= INTERVAL,
        "the provider started again before the check interval"
    );
    Ok(())
}

pub(super) struct Authority {
    issuer: Issuer<'static, KeyPair>,
    pub(super) pem: String,
}

impl Authority {
    pub(super) fn mint(name: &str) -> Self {
        let key = KeyPair::generate().expect("a key");
        let mut params = CertificateParams::new(Vec::<String>::new()).expect("no names");
        params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        params.distinguished_name.push(DnType::CommonName, name);
        let pem = params.self_signed(&key).expect("the authority").pem();
        Self {
            issuer: Issuer::new(params, key),
            pem,
        }
    }

    pub(super) fn issue(&self, name: &str) -> (String, String) {
        let key = KeyPair::generate().expect("a key");
        let mut params = CertificateParams::new(vec!["127.0.0.1".to_owned()]).expect("an address");
        params.distinguished_name.push(DnType::CommonName, name);
        let cert = params.signed_by(&key, &self.issuer).expect("a certificate");
        (cert.pem(), key.serialize_pem())
    }
}

async fn mutual_tls_engine(
    authority: &Authority,
    model: &'static str,
) -> (String, impl Fn() -> usize, JoinSet<()>) {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    use axum::{extract::Request, http::StatusCode, response::IntoResponse, Json, Router};
    use tonic::{
        service::Routes,
        transport::{server::TcpIncoming, Certificate, Identity, Server, ServerTlsConfig},
    };

    use crate::service::controller::tls::install_crypto_provider;

    install_crypto_provider();
    let (cert, key) = authority.issue("engine");
    let tls = ServerTlsConfig::new()
        .identity(Identity::from_pem(cert, key))
        .client_ca_root(Certificate::from_pem(&authority.pem));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await;
    let listener = listener.expect("a port");
    let addr = listener.local_addr().expect("the port's address");
    let answered = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&answered);
    let routes = Router::new().fallback(move |request: Request| {
        let counted = Arc::clone(&counted);
        async move {
            counted.fetch_add(1, Relaxed);
            match request.uri().path() {
                "/health" => StatusCode::OK.into_response(),
                "/v1/models" => {
                    let served = json!({ "id": model, "object": "model", "owned_by": "vllm" });
                    Json(json!({ "object": "list", "data": [served] })).into_response()
                }
                _ => StatusCode::NOT_FOUND.into_response(),
            }
        }
    });
    let mut task = JoinSet::new();
    task.spawn(async move {
        let server = Server::builder().accept_http1(true).tls_config(tls);
        let mut server = server.expect("the engine's TLS");
        let serving = server
            .add_routes(Routes::from(routes))
            .serve_with_incoming(TcpIncoming::from(listener));
        let _ = serving.await;
    });
    let answered = move || answered.load(Relaxed);
    (format!("https://{addr}"), answered, task)
}

#[tokio::test]
async fn a_leading_controller_dials_a_found_worker_with_its_client_identity(
) -> Result<(), Box<dyn Error>> {
    let authority = Authority::mint("engines");
    let (url, answered, _engine) = mutual_tls_engine(&authority, "served").await;
    let (cert, key) = authority.issue("controller");
    let identity = format!("{cert}{key}");
    let file = ManifestFile(tempfile::tempdir()?);
    file.publish(&[url.as_str()])?;
    let mut config = valid();
    let dial = ClientTls::for_test(Some(&identity), &[&authority.pem]);
    let settings = DiscoverySettings::new(file.settings(), None, None)?;
    config.discovery = Some(settings.dialing_with(dial));
    let controller = Controller::bind(config).await?;
    let _store = controller.store();
    let objects = controller.workers.holder();

    let (stop, stopped) = oneshot::channel();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let passes = async {
        let found = until(SERVED, || objects.read_row_under(&url)).await;
        let object = found
            .as_ref()
            .and_then(|row| objects.registry().get_by_url(&row.facts.key));
        let registered = answered();
        let healthy = match &object {
            Some(object) => Some(object.check_health_async().await),
            None => None,
        };
        let _ = stop.send(());
        (found, registered, healthy)
    };
    let (served, (found, registered, healthy)) = tokio::join!(serve, passes);
    served?;
    let row = found.expect("the leader registered the worker behind mutual TLS");
    assert_eq!(row.facts.models, ["served"]);
    assert!(matches!(healthy, Some(Ok(()))), "{healthy:?}");
    assert!(
        answered() > registered,
        "the object's check reached no engine"
    );
    Ok(())
}

#[tokio::test]
async fn a_controller_with_no_client_certificate_registers_no_worker_behind_mutual_tls(
) -> Result<(), Box<dyn Error>> {
    let authority = Authority::mint("engines");
    let (url, answered, _engine) = mutual_tls_engine(&authority, "served").await;
    let file = ManifestFile(tempfile::tempdir()?);
    file.publish(&[url.as_str()])?;
    let mut config = valid();
    let dial = ClientTls::for_test(None, &[&authority.pem]);
    let settings = DiscoverySettings::new(file.settings(), None, None)?;
    config.discovery = Some(settings.dialing_with(dial));
    let controller = Controller::bind(config).await?;
    let objects = controller.workers.holder();

    let (stop, stopped) = oneshot::channel();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let passes = async {
        // Two passes of the source, and the registration's first dial.
        time::sleep(PASS * 2).await;
        let row = objects.read_row_under(&url);
        let _ = stop.send(());
        row
    };
    let (served, row) = tokio::join!(serve, passes);
    served?;
    assert!(row.is_none(), "a row stands for the worker: {row:?}");
    assert_eq!(
        answered(),
        0,
        "the engine answered a caller with no certificate"
    );
    Ok(())
}

#[tokio::test]
async fn a_client_identity_that_is_no_pem_is_refused_at_the_bind() -> Result<(), Box<dyn Error>> {
    let file = ManifestFile(tempfile::tempdir()?);
    file.publish(&[WORKER])?;
    let mut config = valid();
    let dial = ClientTls::for_test(Some("no certificate and no key\n"), &[]);
    let settings = DiscoverySettings::new(file.settings(), None, None)?;
    config.discovery = Some(settings.dialing_with(dial));
    let refused = Controller::bind(config).await.err();
    let refused = refused.expect("the bind took an identity that is no PEM");
    let text = refused.to_string();
    assert!(text.contains("--client-cert-path"), "{text}");
    Ok(())
}

#[cfg(feature = "follower")]
async fn leading_over(
    file: &ManifestFile,
    gateway: Option<std::net::SocketAddr>,
    served: &mut JoinSet<()>,
) -> Result<(std::net::SocketAddr, Arc<MemoryStore>, oneshot::Sender<()>), Box<dyn Error>> {
    use crate::service::controller::{Scope, State};

    let mut config = valid();
    if let (Some(address), Some(listener)) = (gateway, config.listeners.first_mut()) {
        listener.addr = address;
    }
    config.discovery = Some(DiscoverySettings::new(file.settings(), None, None)?);
    let mut controller = Controller::bind(config).await?;
    controller.identity_as_told("gateway")?;
    let address = controller.addresses().of(Scope::Gateway);
    let address = address.ok_or("no gateway listener")?;
    let store = controller.store();
    let mut readiness = controller.readiness();
    let (stop, stopped) = oneshot::channel();
    served.spawn(async move {
        let ended = controller.serve(async {
            let _ = stopped.await;
        });
        ended.await.expect("the serve");
    });
    assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
    Ok((address, store, stop))
}

#[cfg(feature = "follower")]
#[tokio::test]
async fn a_controller_that_starts_again_hands_its_gateways_ready_rows() -> Result<(), Box<dyn Error>>
{
    use smg_worker::registry::WorkerRegistry;

    use crate::{
        service::worker_follower::{LinkKeeper, WorkerFollowerSettings},
        store::WorkerStatus,
    };

    let (url, _engine_stop, _engine) = grpc_engine("served").await;
    let file = ManifestFile(tempfile::tempdir()?);
    file.publish(&[url.as_str()])?;
    let mut served = JoinSet::new();
    let (address, _, stop) = leading_over(&file, None, &mut served).await?;

    let followed = Arc::new(MemoryStore::new());
    let objects = Arc::new(Objects::<Members>::new(Arc::new(WorkerRegistry::new())));
    let settings = WorkerFollowerSettings::of(address.to_string(), None, "gateway-a".to_owned());
    let keeper = LinkKeeper::start(settings, Arc::clone(&followed), Arc::clone(&objects), || {});
    let ready = || {
        let row = objects.told_row_under(&followed, &url);
        row.filter(|row| row.status == WorkerStatus::Ready)
    };
    let first = until(SERVED, ready).await;
    let first = first.ok_or("the first run's row was not ready in time")?;
    assert!(first.facts.health.probes, "its checks are on");

    let _ = stop.send(());
    let ended = time::timeout(WAIT, served.join_next()).await?;
    ended.ok_or("no served controller")??;
    file.publish(&[])?;
    let (_, run, stop) = leading_over(&file, Some(address), &mut served).await?;
    let mut gaps = 0;
    let mut kept = || {
        let row = ready();
        gaps += usize::from(row.is_none());
        row
    };
    let held = until(SERVED, || {
        kept();
        run.decides_nothing(Instant::now()).then_some(())
    })
    .await;
    file.publish(&[url.as_str()])?;
    let second = until(SERVED, || kept().filter(|row| row.id != first.id)).await;
    keeper.stop().await;
    let _ = stop.send(());
    let ended = time::timeout(WAIT, served.join_next()).await?;
    ended.ok_or("no served controller")??;
    held.ok_or("the second run did not hold the keeper's watch in time")?;
    let second = second.ok_or("the second run's row was not ready in time")?;
    assert_eq!(second.facts.key, url);
    assert_eq!(gaps, 0, "a read found the worker's row gone or unready");
    assert!(!run.decides_nothing(Instant::now()), "the list is proven");
    Ok(())
}

#[tokio::test]
async fn a_found_worker_back_in_service_states_its_engines_label_in_place(
) -> Result<(), Box<dyn Error>> {
    use smg_worker::{
        health::circuit_breaker::{CircuitBreakerConfig, CircuitState},
        registry::event::WorkerEvent,
        worker::WorkerStatus as ObjectStatus,
    };

    use crate::store::{HealthPolicy, WorkerStatus};

    const RUNNING: usize = 3;

    struct Seen {
        read: Option<(bool, bool)>,
        stood: Option<WorkerRow>,
        out: bool,
        opened: Option<CircuitState>,
        follows: bool,
        missed: usize,
        told: Vec<&'static str>,
        behind: Option<(usize, CircuitState)>,
        last: Option<WorkerRow>,
    }

    fn port_of(url: &str) -> u16 {
        let port = url.rsplit(':').next().and_then(|port| port.parse().ok());
        port.expect("the engine's port")
    }
    fn takes_images(port: u16, takes: bool) {
        let mut patch = serde_json::Map::new();
        patch.insert("supports_vision".to_owned(), json!(takes));
        mock_worker::overrides::for_port(port).patch_info(&patch);
    }

    let (blind, _blind_stop, _blind_engine) = grpc_engine("served").await;
    let (url, _engine_stop, _engine) = grpc_engine("served").await;
    takes_images(port_of(&blind), false);
    takes_images(port_of(&url), true);
    let file = ManifestFile(tempfile::tempdir()?);
    file.publish(&[blind.as_str(), url.as_str()])?;
    let mut config = valid();
    config.discovery = Some(DiscoverySettings::new(file.settings(), None, None)?);
    let controller = Controller::bind(config).await?;
    let (workers, store) = (controller.workers(), controller.store());
    let registry = Arc::clone(workers.registry());

    let (stop, stopped) = oneshot::channel();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let passes = async {
        let row = |url: &str| workers.read_row_under(url);
        let ready = |url: &str| row(url).filter(|row| row.status == WorkerStatus::Ready);
        let labelled = until(SERVED, || ready(&blind)).await;
        let found = until(SERVED, || ready(&url)).await;
        let read = labelled
            .zip(found.as_ref())
            .map(|(labelled, found)| (labelled.facts.vision, found.facts.vision));

        let stood = found.and_then(|found| {
            let mut fast = found.facts;
            fast.health = HealthPolicy {
                failure_threshold: 1,
                success_threshold: 1,
                check_interval_ms: 1_000,
                timeout_ms: 1_000,
                probes: true,
            };
            workers.upsert(&store, fast, found.maker)?;
            row(&url)
        });
        let object = registry.get_id_by_url(&url);
        let engine = mock_worker::overrides::for_port(port_of(&url));
        takes_images(port_of(&url), false);
        engine.set_serving(false);
        let out = until(SERVED, || {
            row(&url).filter(|row| row.status != WorkerStatus::Ready)
        })
        .await
        .is_some();

        let mut events = registry.subscribe_events();
        engine.set_serving(true);
        let returned = async {
            loop {
                match events.recv().await {
                    Ok(WorkerEvent::StatusChanged {
                        worker_id,
                        new_status: ObjectStatus::Ready,
                        ..
                    }) if Some(&worker_id) == object.as_ref() => break true,
                    Ok(_) => {}
                    Err(_) => break false,
                }
            }
        };
        let back = time::timeout(SERVED, returned).await.unwrap_or(false);
        let touched = registry.get_by_url(&url).filter(|_| back);
        let opened = touched.as_ref().map(|worker| {
            for _ in 0..RUNNING {
                worker.increment_load();
            }
            for _ in 0..CircuitBreakerConfig::default().failure_threshold {
                worker.record_circuit_breaker_outcome(false);
            }
            worker.circuit_breaker_state()
        });

        let mut missed = 0_usize;
        let follows = until(Duration::from_secs(10), || {
            let standing = row(&url);
            let is_ready = standing
                .as_ref()
                .is_some_and(|row| row.status == WorkerStatus::Ready);
            let stands = object.is_some() && registry.get_id_by_url(&url) == object;
            missed += usize::from(!(is_ready && stands));
            standing.filter(|row| !row.facts.vision)
        })
        .await
        .is_some();
        let laid = until(WAIT, || {
            let (touched, now) = (touched.as_ref()?, registry.get_by_url(&url)?);
            (!Arc::ptr_eq(touched, &now)).then_some(now)
        })
        .await;
        let behind = laid.map(|now| (now.load(), now.circuit_breaker_state()));
        let mut told = Vec::new();
        while let Ok(event) = events.try_recv() {
            let (name, id) = match event {
                WorkerEvent::Registered { worker_id, .. } => ("registered", worker_id),
                WorkerEvent::Replaced { worker_id, .. } => ("replaced", worker_id),
                WorkerEvent::Removed { worker_id, .. } => ("removed", worker_id),
                WorkerEvent::StatusChanged { worker_id, .. } => ("status", worker_id),
            };
            if Some(&id) == object.as_ref() {
                told.push(name);
            }
        }
        let last = row(&url);
        let _ = stop.send(());
        Seen {
            read,
            stood,
            out,
            opened,
            follows,
            missed,
            told,
            behind,
            last,
        }
    };
    let (served, seen) = tokio::join!(serve, passes);
    served?;
    assert_eq!(
        seen.read,
        Some((false, true)),
        "a registration reads the label its engine reports"
    );
    let stood = seen.stood.expect("the case's health checks were laid");
    assert!(seen.out, "the prober took the worker out");
    assert_eq!(
        seen.opened,
        Some(CircuitState::Open),
        "the worker came back into service, and the case opened its breaker"
    );
    let last = seen.last.expect("the row stands");
    assert!(
        seen.follows,
        "back in service the row still takes images: status={:?} revision={} supports_vision={:?}",
        last.status,
        last.revision,
        last.facts.labels.get("supports_vision")
    );
    assert_eq!(
        (last.id, last.facts.incarnation, last.revision),
        (stood.id, stood.facts.incarnation, stood.revision + 1),
        "the same life, by one write"
    );
    assert_eq!(last.status, WorkerStatus::Ready, "its status stands");
    assert_eq!(
        seen.missed, 0,
        "looks that found the worker gone or its row not ready"
    );
    assert_eq!(seen.told, ["replaced"], "one replacement, and no removal");
    assert_eq!(
        seen.behind,
        Some((RUNNING, CircuitState::Open)),
        "the object laid behind the read: its running count and its breaker"
    );
    Ok(())
}

#[tokio::test]
async fn a_pass_while_a_job_holds_an_owed_address_keeps_it_owed() -> Result<(), Box<dyn Error>> {
    use smg_worker::jobs::WorkerRegistrationMode::Upsert;

    let mut bed = Bed::new()?;
    bed.file.publish(&[WORKER])?;
    assert!(bed.install_queue());
    bed.take()?;
    bed.run();
    let Some(Queued::Add { spec, .. }) = bed.wait_for_job(0).await else {
        panic!("the first pass asked no registration");
    };
    let labels = spec.labels.into_iter().collect();
    bed.found(WORKER, labels).expect("the found worker's row");
    assert!(bed.stays_at(1).await, "a registered worker was asked again");

    bed.jobs.hold_for_another_job(WORKER);
    assert!(bed.host.owed().owe(WORKER, None));
    assert!(bed.stays_at(1).await, "a pass in the window asked a job");
    bed.jobs.release(WORKER);
    let Some(Queued::Add { spec, mode, .. }) = bed.wait_for_job(1).await else {
        panic!("the pass behind the job's end asked no registration");
    };
    assert_eq!((spec.url.as_str(), mode), (WORKER, Upsert));
    assert!(bed.stays_at(2).await, "the address was owed to one pass");
    bed.stop().await
}

#[tokio::test]
async fn a_found_worker_whose_engine_fails_an_info_call_is_registered_by_a_later_pass(
) -> Result<(), Box<dyn Error>> {
    use mock_worker::overrides::InfoAnswer;

    use crate::store::WorkerStatus;

    let (url, _engine_stop, _engine) = grpc_engine("served").await;
    let port = url.rsplit(':').next().and_then(|port| port.parse().ok());
    let engine = mock_worker::overrides::for_port(port.expect("the engine's port"));
    engine.set_model_info(InfoAnswer::Failing);
    let file = ManifestFile(tempfile::tempdir()?);
    file.publish(&[url.as_str()])?;
    let mut config = valid();
    config.discovery = Some(DiscoverySettings::new(file.settings(), None, None)?);
    let controller = Controller::bind(config).await?;
    let workers = controller.workers();

    let (stop, stopped) = oneshot::channel();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let passes = async {
        let unread = until(Duration::from_secs(3), || workers.read_row_under(&url)).await;
        engine.set_model_info(InfoAnswer::Served);
        let ready = || {
            let row = workers.read_row_under(&url);
            row.filter(|row| row.status == WorkerStatus::Ready)
        };
        let read = until(SERVED, ready).await;
        let _ = stop.send(());
        (unread, read)
    };
    let (served, (unread, read)) = tokio::join!(serve, passes);
    served?;
    let unread = unread.map(|row| (row.status, row.facts.models));
    assert_eq!(
        unread, None,
        "a row stands while the engine fails its model info"
    );
    let read = read.expect("the worker is registered once its engine serves its cards");
    assert_eq!(read.facts.models, ["served"]);
    Ok(())
}

#[cfg(feature = "follower")]
#[tokio::test]
async fn a_bare_discovered_worker_is_dialed_over_http2_by_a_follower_under_the_switch(
) -> Result<(), Box<dyn Error>> {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc,
    };

    use axum::{
        extract::Request,
        http::{StatusCode, Version},
        response::IntoResponse,
        Json, Router,
    };
    use smg_service_discovery::DiscoveryHost;
    use smg_worker::{
        connection::http_client::{WorkerHttpClientCache, WorkerHttpClientSettings},
        registry::WorkerRegistry,
        worker::ConnectionMode,
    };
    use tokio::{
        io::{AsyncReadExt as _, AsyncWriteExt as _},
        net::TcpListener,
    };

    use crate::{
        service::{
            controller::{Scope, State},
            worker_follower::{LinkKeeper, WorkerFollowerSettings},
        },
        worker_host::{Members, Objects},
    };

    let models = serde_json::json!({
        "object": "list",
        "data": [{ "id": "served", "object": "model", "owned_by": "vllm" }],
    });
    let mut servers = JoinSet::new();

    let (dual_tx, dual_rx) = mpsc::channel::<Version>();
    let dual_listener = TcpListener::bind("127.0.0.1:0").await?;
    let dual_bare = dual_listener.local_addr()?.to_string();
    let dual_url = format!("http://{dual_bare}");
    let dual_models = models.clone();
    servers.spawn(async move {
        let routes = Router::new().fallback(move |request: Request| {
            let dual_tx = dual_tx.clone();
            let dual_models = dual_models.clone();
            async move {
                match request.uri().path() {
                    "/health" => StatusCode::OK.into_response(),
                    "/v1/models" => Json(dual_models).into_response(),
                    "/generate" => {
                        let _ = dual_tx.send(request.version());
                        (StatusCode::OK, r#"{"text":"ok"}"#).into_response()
                    }
                    _ => StatusCode::NOT_FOUND.into_response(),
                }
            }
        });
        let _ = axum::serve(dual_listener, routes).await;
    });

    let (h1_tx, h1_rx) = mpsc::channel::<Version>();
    let h1_listener = TcpListener::bind("127.0.0.1:0").await?;
    let h1_bare = h1_listener.local_addr()?.to_string();
    let h1_url = format!("http://{h1_bare}");
    let h1_models = models.to_string();
    servers.spawn(async move {
        let mut callers = JoinSet::new();
        while let Ok((mut caller, _)) = h1_listener.accept().await {
            let h1_tx = h1_tx.clone();
            let h1_models = h1_models.clone();
            callers.spawn(async move {
                let (mut head, mut chunk) = (Vec::new(), [0_u8; 1024]);
                while !head.windows(4).any(|end| end == b"\r\n\r\n") {
                    match caller.read(&mut chunk).await {
                        Ok(read) if read > 0 => head.extend_from_slice(&chunk[..read]),
                        _ => return,
                    }
                }
                let head = String::from_utf8_lossy(&head);
                let body = match head.split(' ').nth(1) {
                    _ if head.starts_with("PRI ") => return,
                    Some("/health") => Some(String::new()),
                    Some("/v1/models") => Some(h1_models),
                    Some("/generate") => {
                        let _ = h1_tx.send(Version::HTTP_11);
                        Some(r#"{"text":"ok"}"#.to_owned())
                    }
                    _ => None,
                };
                let (status, body) = match body {
                    Some(body) => ("200 OK", body),
                    None => ("404 Not Found", String::new()),
                };
                let answer = format!(
                    "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
                     connection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = caller.write_all(answer.as_bytes()).await;
            });
        }
    });

    let (grpc_url, _grpc_stop, _grpc_task) = grpc_engine("served").await;
    let grpc_bare = grpc_url
        .strip_prefix("grpc://")
        .expect("grpc scheme")
        .to_owned();

    let h2_only_h1_rejects = Arc::new(AtomicUsize::new(0));
    let h2_only_listener = TcpListener::bind("127.0.0.1:0").await?;
    let h2_only_bare = h2_only_listener.local_addr()?.to_string();
    let h2_only_url = format!("http://{h2_only_bare}");
    let h2_only_models = models.clone();
    let h2_only_rejects = Arc::clone(&h2_only_h1_rejects);
    servers.spawn(async move {
        let routes = Router::new().fallback(move |request: Request| {
            let h2_only_models = h2_only_models.clone();
            let h2_only_rejects = Arc::clone(&h2_only_rejects);
            async move {
                if request.version() != Version::HTTP_2 {
                    h2_only_rejects.fetch_add(1, Ordering::Relaxed);
                    return StatusCode::HTTP_VERSION_NOT_SUPPORTED.into_response();
                }
                match request.uri().path() {
                    "/health" => StatusCode::OK.into_response(),
                    "/v1/models" => Json(h2_only_models).into_response(),
                    "/generate" => (StatusCode::OK, r#"{"text":"ok"}"#).into_response(),
                    _ => StatusCode::NOT_FOUND.into_response(),
                }
            }
        });
        let _ = axum::serve(h2_only_listener, routes).await;
    });

    let file = ManifestFile(tempfile::tempdir()?);
    file.publish(&[
        dual_bare.as_str(),
        h1_bare.as_str(),
        grpc_bare.as_str(),
        h2_only_bare.as_str(),
    ])?;
    let mut config = valid();
    let timing = StartTiming {
        timeout_secs: 2,
        delay_secs: 0,
        check_interval_secs: 1,
    };
    config.discovery =
        Some(DiscoverySettings::new(file.settings(), None, None)?.starting_by(timing));
    let mut controller = Controller::bind(config).await?;
    controller.identity_as_told("gateway")?;
    let jobs = controller
        .discovery
        .as_ref()
        .expect("configured discovery")
        .host
        .jobs()
        .expect("the queue of the bind");
    let gateway_addr = controller
        .addresses()
        .of(Scope::Gateway)
        .expect("gateway listener");
    let mut readiness = controller.readiness();

    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let follow = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let h2_only_ended = until(SERVED, || {
            (h2_only_h1_rejects.load(Ordering::Relaxed) >= 1 && !jobs.job_in_flight(&h2_only_bare))
                .then_some(())
        })
        .await;
        assert!(
            h2_only_ended.is_some(),
            "HTTP/2-only bare worker registration did not finish"
        );
        for (switch, expected_dual) in [(false, Version::HTTP_11), (true, Version::HTTP_2)] {
            let store = Arc::new(MemoryStore::new());
            let registry = Arc::new(WorkerRegistry::<Members>::new());
            let clients = Arc::new(WorkerHttpClientCache::new(WorkerHttpClientSettings {
                client_identity: None,
                ca_certificates: Vec::new(),
                upstream_http2: switch,
                request_timeout_secs: 10,
                pool_idle_timeout_secs: 30,
            }));
            let objects = Arc::new(Objects::new(Arc::clone(&registry)).with_http_clients(clients));
            let name = format!("gw-http2-{switch}");
            let peer = WorkerFollowerSettings::of(gateway_addr.to_string(), None, name);
            let keeper = LinkKeeper::start(peer, store, objects, || {});
            let ready = until(SERVED, || {
                let dual = registry.get_by_url(&dual_url)?;
                let h1 = registry.get_by_url(&h1_url)?;
                let grpc = registry.get_by_url(&grpc_url)?;
                (dual.is_healthy() && h1.is_healthy() && grpc.is_healthy())
                    .then_some((dual, h1, grpc))
            })
            .await;
            let (dual, h1, grpc) = ready.expect("all three bare-discovered workers followed");
            assert!(
                registry.get_by_url(&h2_only_url).is_none(),
                "HTTP/2-only worker must not be followed, switch {switch}"
            );
            assert!(h2_only_h1_rejects.load(Ordering::Relaxed) >= 3);
            assert_eq!(grpc.connection_mode(), &ConnectionMode::Grpc);
            assert_eq!(dual.http2(), switch, "bare dual worker, switch {switch}");
            assert!(!h1.http2(), "bare http1-only worker, switch {switch}");

            let dual_resp = dual
                .http_client()
                .post(dual.endpoint_url("/generate"))
                .send()
                .await
                .expect("dial bare dual worker");
            assert_eq!(dual_resp.status().as_u16(), 200);
            assert_eq!(dual_rx.try_recv(), Ok(expected_dual), "switch {switch}");

            let h1_resp = h1
                .http_client()
                .post(h1.endpoint_url("/generate"))
                .send()
                .await
                .expect("dial bare http1-only worker");
            assert_eq!(h1_resp.status().as_u16(), 200);
            assert_eq!(h1_rx.try_recv(), Ok(Version::HTTP_11), "switch {switch}");

            keeper.stop().await;
        }
        let _ = stop.send(());
    };
    let (served, ()) = tokio::join!(serve, follow);
    served?;
    servers.abort_all();
    Ok(())
}

#[cfg(feature = "follower")]
#[tokio::test]
async fn a_discovered_http2_worker_downgrading_to_http1_only_without_not_ready_revalidates_for_followers(
) -> Result<(), Box<dyn Error>> {
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        mpsc,
    };

    use axum::{
        extract::Request,
        http::{StatusCode, Version},
        response::IntoResponse,
        Json, Router,
    };
    use smg_worker::{
        connection::http_client::{WorkerHttpClientCache, WorkerHttpClientSettings},
        registry::{event::WorkerEvent, WorkerRegistry},
    };
    use tokio::net::TcpListener;

    use crate::{
        service::{
            controller::{Scope, State},
            worker_follower::{LinkKeeper, WorkerFollowerSettings},
        },
        store::{HealthPolicy, HttpVersion, WorkerStatus},
        worker_host::{Members, Objects},
    };

    let accept_http2 = Arc::new(AtomicBool::new(true));
    let (version_tx, version_rx) = mpsc::channel::<Version>();
    let models = json!({
        "object": "list",
        "data": [{ "id": "served", "object": "model", "owned_by": "vllm" }],
    });
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let url = format!("http://{}", listener.local_addr()?);
    let mut servers = JoinSet::new();
    servers.spawn({
        let accept_http2 = Arc::clone(&accept_http2);
        async move {
            let routes = Router::new().fallback(move |request: Request| {
                let accept_http2 = Arc::clone(&accept_http2);
                let version_tx = version_tx.clone();
                let models = models.clone();
                async move {
                    if !accept_http2.load(Ordering::Acquire) && request.version() == Version::HTTP_2
                    {
                        return StatusCode::HTTP_VERSION_NOT_SUPPORTED.into_response();
                    }
                    match request.uri().path() {
                        "/health" => StatusCode::OK.into_response(),
                        "/v1/models" => Json(models).into_response(),
                        "/generate" => {
                            let _ = version_tx.send(request.version());
                            (StatusCode::OK, r#"{"text":"ok"}"#).into_response()
                        }
                        _ => StatusCode::NOT_FOUND.into_response(),
                    }
                }
            });
            let _ = axum::serve(listener, routes).await;
        }
    });

    let file = ManifestFile(tempfile::tempdir()?);
    file.publish(&[url.as_str()])?;
    let mut config = valid();
    config.discovery = Some(DiscoverySettings::new(file.settings(), None, None)?);
    let mut controller = Controller::bind(config).await?;
    controller.identity_as_told("gateway")?;
    let gateway_addr = controller
        .addresses()
        .of(Scope::Gateway)
        .expect("gateway listener");
    let (workers, store) = (controller.workers(), controller.store());
    let mut readiness = controller.readiness();

    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let run = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let found = until(SERVED, || {
            workers
                .read_row_under(&url)
                .filter(|row| row.status == WorkerStatus::Ready)
        })
        .await
        .expect("discovered worker must register Ready");
        assert_eq!(found.facts.http_version, HttpVersion::Http2);

        let mut fast = found.facts;
        fast.health = HealthPolicy {
            failure_threshold: 3,
            success_threshold: 1,
            check_interval_ms: 1_000,
            timeout_ms: 1_000,
            probes: true,
        };
        workers
            .upsert(&store, fast, found.maker)
            .expect("fast health policy applied");

        let follower_store = Arc::new(MemoryStore::new());
        let follower_registry = Arc::new(WorkerRegistry::<Members>::new());
        let clients = Arc::new(WorkerHttpClientCache::new(WorkerHttpClientSettings {
            client_identity: None,
            ca_certificates: Vec::new(),
            upstream_http2: true,
            request_timeout_secs: 10,
            pool_idle_timeout_secs: 30,
        }));
        let follower_objects =
            Arc::new(Objects::new(Arc::clone(&follower_registry)).with_http_clients(clients));
        let peer = WorkerFollowerSettings::of(
            gateway_addr.to_string(),
            None,
            "gw-http2-downgrade".to_owned(),
        );
        let keeper = LinkKeeper::start(peer, follower_store, follower_objects, || {});

        let initial = until(SERVED, || {
            follower_registry
                .get_by_url(&url)
                .filter(|worker| worker.is_healthy() && worker.http2())
        })
        .await
        .expect("follower must dial dual-protocol worker over HTTP/2");
        let resp = initial
            .http_client()
            .post(initial.endpoint_url("/generate"))
            .send()
            .await
            .expect("initial HTTP/2 request");
        assert_eq!(resp.status().as_u16(), 200);
        assert_eq!(version_rx.try_recv(), Ok(Version::HTTP_2));

        let stood = workers
            .read_row_under(&url)
            .expect("row stands after fast health policy");
        let object_id = workers
            .registry()
            .get_id_by_url(&url)
            .expect("controller object id");
        let mut events = workers.registry().subscribe_events();
        let mut missed = 0_usize;
        accept_http2.store(false, Ordering::Release);

        let downgraded = until(Duration::from_secs(10), || {
            let row = workers.read_row_under(&url);
            let ready = row
                .as_ref()
                .is_some_and(|row| row.status == WorkerStatus::Ready);
            let same_object = workers.registry().get_id_by_url(&url).as_ref() == Some(&object_id);
            missed += usize::from(!(ready && same_object));
            let row = row?;
            let followed = follower_registry.get_by_url(&url)?;
            (row.status == WorkerStatus::Ready
                && row.facts.http_version == HttpVersion::Http11
                && followed.is_healthy()
                && !followed.http2())
            .then_some((row, followed))
        })
        .await;
        let (last_row, downgraded) = downgraded.expect(
            "direct HTTP/2 -> HTTP/1.1 downgrade without NotReady must revalidate row and follower",
        );
        let resp = downgraded
            .http_client()
            .post(downgraded.endpoint_url("/generate"))
            .send()
            .await
            .expect("post-downgrade HTTP/1.1 request");
        assert_eq!(resp.status().as_u16(), 200);
        assert_eq!(version_rx.try_recv(), Ok(Version::HTTP_11));

        let mut told = Vec::new();
        while let Ok(event) = events.try_recv() {
            let (name, id) = match event {
                WorkerEvent::Registered { worker_id, .. } => ("registered", worker_id),
                WorkerEvent::Replaced { worker_id, .. } => ("replaced", worker_id),
                WorkerEvent::Removed { worker_id, .. } => ("removed", worker_id),
                WorkerEvent::StatusChanged { worker_id, .. } => ("status", worker_id),
            };
            assert_eq!(id, object_id, "unexpected event for another worker: {name}");
            told.push(name);
        }
        assert_eq!(
            told,
            ["replaced"],
            "one in-place replacement without removal or status change"
        );
        assert_eq!(
            missed, 0,
            "worker must stay Ready under the same id throughout revalidation"
        );
        assert_eq!(
            (last_row.id, last_row.facts.incarnation, last_row.revision),
            (stood.id, stood.facts.incarnation, stood.revision + 1),
            "in-place revalidation keeps row id and incarnation with one revision step"
        );

        keeper.stop().await;
        let _ = stop.send(());
    };
    let (served, ()) = tokio::join!(serve, run);
    served?;
    servers.abort_all();
    Ok(())
}

#[tokio::test]
async fn an_unpublished_worker_repeatedly_marked_owed_is_still_removed(
) -> Result<(), Box<dyn Error>> {
    let mut bed = Bed::new()?;
    bed.file.publish(&[WORKER])?;
    assert!(bed.install_queue());
    bed.take()?;
    bed.run();
    let Some(Queued::Add { spec, .. }) = bed.wait_for_job(0).await else {
        panic!("the first pass asked no registration");
    };
    let labels = spec.labels.into_iter().collect();
    bed.found(WORKER, labels).expect("the found worker's row");
    assert!(bed.stays_at(1).await, "a registered worker was asked again");

    let owed = bed.host.owed();
    assert!(owed.owe(WORKER, None));
    let mut probes = JoinSet::new();
    probes.spawn(async move {
        let mut tick = time::interval(Duration::from_millis(50));
        loop {
            tick.tick().await;
            owed.owe(WORKER, None);
        }
    });
    bed.file.publish(&[])?;
    let removed = bed.wait_for_job(1).await;
    probes.abort_all();
    assert!(
        matches!(removed, Some(Queued::Remove { .. })),
        "unpublished worker must be removed even while probes mark it owed: {removed:?}"
    );
    bed.stop().await
}

fn parse_flags(args: &[&str]) -> Result<DiscoveryFlags, clap::Error> {
    use clap::Parser;

    #[derive(Parser)]
    struct Args {
        #[command(flatten)]
        flags: DiscoveryFlags,
    }
    Args::try_parse_from(std::iter::once("controller").chain(args.iter().copied()))
        .map(|args| args.flags)
}

#[tokio::test]
async fn a_leading_controller_registers_pd_workers_from_a_file_manifest_with_pd_disaggregation(
) -> Result<(), Box<dyn Error>> {
    use crate::engine::view::Role;

    let (prefill_url, _p_stop, _p_engine) = grpc_engine("served").await;
    let (decode_url, _d_stop, _d_engine) = grpc_engine("served").await;
    let file = ManifestFile(tempfile::tempdir()?);
    file.publish_text(
        &json!({
            "version": 1,
            "workers": [
                { "url": prefill_url, "worker_type": "prefill", "bootstrap_port": 8998 },
                { "url": decode_url, "worker_type": "decode" },
            ]
        })
        .to_string(),
    )?;
    let path = file.path();
    let path_str = path.to_str().expect("UTF-8 manifest path");
    let flags = parse_flags(&[
        "--discovery-provider",
        "file",
        "--discovery-file",
        path_str,
        "--discovery-check-interval-secs",
        "1",
        "--pd-disaggregation",
    ])?;
    let mut config = valid();
    config.discovery = flags.configured(|_| None)?;
    let controller = Controller::bind(config).await?;
    let workers = controller.workers();

    let (stop, stopped) = oneshot::channel();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let passes = async {
        let prefill = until(SERVED, || workers.read_row_under(&prefill_url)).await;
        let decode = until(SERVED, || workers.read_row_under(&decode_url)).await;
        let _ = stop.send(());
        (prefill, decode)
    };
    let (served, (prefill, decode)) = tokio::join!(serve, passes);
    served?;
    let prefill = prefill.expect("prefill worker registered");
    let decode = decode.expect("decode worker registered");
    assert_eq!(prefill.facts.role, Role::Prefill);
    assert_eq!(prefill.facts.bootstrap_port, Some(8998));
    assert_eq!(prefill.facts.models, ["served"]);
    assert_eq!(decode.facts.role, Role::Decode);
    assert_eq!(decode.facts.bootstrap_port, None);
    assert_eq!(decode.facts.models, ["served"]);
    Ok(())
}

#[tokio::test]
async fn a_leading_controller_registers_epd_workers_from_a_file_manifest_with_epd_disaggregation(
) -> Result<(), Box<dyn Error>> {
    use crate::engine::view::Role;

    let (encode_url, _e_stop, _e_engine) = grpc_engine("served").await;
    let (prefill_url, _p_stop, _p_engine) = grpc_engine("served").await;
    let (decode_url, _d_stop, _d_engine) = grpc_engine("served").await;
    let file = ManifestFile(tempfile::tempdir()?);
    file.publish_text(
        &json!({
            "version": 1,
            "workers": [
                { "url": encode_url, "worker_type": "encode", "bootstrap_port": 8997 },
                { "url": prefill_url, "worker_type": "prefill", "bootstrap_port": 8998 },
                { "url": decode_url, "worker_type": "decode" },
            ]
        })
        .to_string(),
    )?;
    let path = file.path();
    let path_str = path.to_str().expect("UTF-8 manifest path");
    let flags = parse_flags(&[
        "--discovery-provider",
        "file",
        "--discovery-file",
        path_str,
        "--discovery-check-interval-secs",
        "1",
        "--epd-disaggregation",
    ])?;
    let mut config = valid();
    config.discovery = flags.configured(|_| None)?;
    let controller = Controller::bind(config).await?;
    let workers = controller.workers();

    let (stop, stopped) = oneshot::channel();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let passes = async {
        let encode = until(SERVED, || workers.read_row_under(&encode_url)).await;
        let prefill = until(SERVED, || workers.read_row_under(&prefill_url)).await;
        let decode = until(SERVED, || workers.read_row_under(&decode_url)).await;
        let _ = stop.send(());
        (encode, prefill, decode)
    };
    let (served, (encode, prefill, decode)) = tokio::join!(serve, passes);
    served?;
    let encode = encode.expect("encode worker registered");
    let prefill = prefill.expect("prefill worker registered");
    let decode = decode.expect("decode worker registered");
    assert_eq!(encode.facts.role, Role::Encode);
    assert_eq!(encode.facts.bootstrap_port, Some(8997));
    assert_eq!(prefill.facts.role, Role::Prefill);
    assert_eq!(prefill.facts.bootstrap_port, Some(8998));
    assert_eq!(decode.facts.role, Role::Decode);
    assert_eq!(decode.facts.bootstrap_port, None);
    Ok(())
}

mod grpcs_tls;
mod written_rows;
