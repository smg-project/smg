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

/// The `own_client` example's client of a made-up protocol, taken in as it
/// stands: a host's own connector.
#[path = "../../../../../../examples/own_client/client.rs"]
pub(super) mod client;
/// That example's worker, which speaks the made-up protocol alone.
#[path = "../../../../../../examples/own_client/worker.rs"]
mod worker;

impl Discovery {
    /// A discovery over a host its case built, which hands that host a
    /// queue of its own.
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

    /// A bed whose lead ends `lease.renew_deadline` after a take, unless
    /// the case takes it again.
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

    /// The row a `RegisterWorker` call writes under `url`.
    fn row(&self, url: &str, labels: BTreeMap<String, String>) -> Option<WorkerRow> {
        self.row_by(url, labels, Registrant::Control)
    }

    /// The row the provider's registration of `url` writes.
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

/// A mock engine that serves `model` over gRPC, under the address a source
/// names it by: the scheme tells a registration how to dial the worker.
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

/// A controller that leads registers the worker its source names: the row
/// stands, made by the provider `discovery`. Once the source lists the
/// worker no more, the row is drained and taken out.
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

/// A controller bound with a host's connector registers what its source
/// names through that connector ([`Controller::bind_dialing`]). The
/// connector is the `own_client` example's, of a made-up protocol, and the
/// worker speaks that protocol alone. A registration's dial, its question
/// of the runtime and its read of the model all go through the client: the
/// row stands with the model the worker said, and no line of another
/// protocol reached the worker.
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

/// An HTTP engine that asks for a key, serving `model`: its health route
/// answers any caller, as an engine's does, and every other route answers
/// a caller that sends [`KEY`] alone. Beside its address: a read of how
/// many calls it has refused, and its task.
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

/// A controller started with a worker key calls the worker its source
/// names with it. The engine asks for the key on every route but its
/// health route, and refuses no call: the registration reads its model,
/// the row stands, made by the provider `discovery`, and the row's object
/// holds the key for the calls behind the registration. No row holds it.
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

/// The same engine before a controller started with no worker key: it
/// refuses the registration's reads, and no row is written.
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
        // The registration's later reads are refused as its first was.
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

/// The queue's jobs write under the term the replica leads, read at each
/// write as a control call's is. A controller that was bound and not served
/// leads no term: a registration its queue is asked dials the worker, and
/// its write is refused. No row is written.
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

/// The election thread's end closes the watch of its words. The provider
/// ends there, and the runner stays until the stop: the serve reads a task
/// that ends before the stop as a stopped listener, and the election's end
/// is the serve's own to say.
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
    // The election takes the lead once and is not heard again: no renewal
    // moves the fence's window and no word reaches the watch.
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

    // The old provider would keep the last good manifest across a bad read.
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
    // The queue holds the removal in flight once a pass has asked it, as a
    // host's queue does. The watch's pass and the tick's can both land
    // before the row is gone, and the second then asks nothing.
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
    // The first provider returns at once and the second panics.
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

/// An authority of a case, with the PEM of its certificate.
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

    /// A certificate for `127.0.0.1` and its key, as PEM.
    pub(super) fn issue(&self, name: &str) -> (String, String) {
        let key = KeyPair::generate().expect("a key");
        let mut params = CertificateParams::new(vec!["127.0.0.1".to_owned()]).expect("an address");
        params.distinguished_name.push(DnType::CommonName, name);
        let cert = params.signed_by(&key, &self.issuer).expect("a certificate");
        (cert.pem(), key.serialize_pem())
    }
}

/// An HTTP engine behind TLS, serving `model`: it answers a caller who
/// presents a certificate of `authority`, and its TLS takes no other.
/// Beside its address: a read of how many requests it has answered, and
/// its task.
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

/// A controller started with a client certificate, its key and a CA dials
/// the worker its source names with them. The engine stands behind TLS
/// under a private authority and answers only a caller who presents that
/// authority's certificate. The registration reads its model, the row
/// stands, and the row's object passes its own health check at the engine.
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
        // The row's object dials its worker by itself here.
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

/// The same engine before a controller that trusts the engine's authority
/// and presents no certificate: its dial does not pass the engine's TLS,
/// the engine answers no request, and no row is written.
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

/// A file that holds no PEM of its kind is refused at the bind, under the
/// flag of the certificate where an identity was given.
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

/// A controller over `file`'s source that leads, served on `gateway`
/// where one is given, in `served` until its stop is sent: the address of
/// its gateway listener, its store and its stop.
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

/// A controller that starts again hands its gateways ready rows, and no
/// list short of them. A gateway's keeper follows a controller over a
/// source that names one engine, and the worker's row is ready at its
/// registration's end, with its checks on. The controller stops, and
/// another run starts on its address with an empty store, over a source
/// that names no worker yet. The keeper resumes there from the first
/// run's place and is held: the new run's list is unproven. The source
/// then names the engine. The new run registers it, reads its rows
/// proven for the settle time and tells the keeper to start again, and
/// the keeper takes that list in one turn: the worker's row of that run,
/// under another id, ready too. No read of the keeper's store between
/// the two runs finds the worker's row gone or unready. Neither row
/// waits for a probe's second pass, which comes one check interval
/// behind a registration: 60 seconds by default.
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
    // Each read from here finds the worker's row, ready, or is counted.
    let mut gaps = 0;
    let mut kept = || {
        let row = ready();
        gaps += usize::from(row.is_none());
        row
    };
    // The keeper's resumed watch is the first that the new run holds:
    // from there that run decides nothing.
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

/// A found worker that comes back into service states the label its
/// engine reports then, and keeps what its id keeps. A controller finds
/// two workers by its file source. One engine says it takes no images and
/// the other says it takes them, and each row states its engine's word.
/// The second engine then says it takes no images, fails its health check
/// and passes it again: it may be another process at the address. The
/// probe loop asks the discovery's queue, the source's next pass registers
/// the worker again, and the row states the label its engine reports now.
///
/// That pass turns the row in place. Between the return and the read the
/// case counts three running requests on the worker and opens its breaker,
/// as a gateway's requests would. Behind the read the row has its id, its
/// life and its ready status, by one write, and the object laid for it has
/// the count and the open breaker. The registry is told one replacement
/// and no removal, and each look in between finds the worker under its id
/// with a ready row: no decision made during that pass finds it gone.
///
/// The case states one thing by its own hand: the second row's checks run
/// each second, and one check moves the worker. A found row states the
/// worker crate's defaults.
#[tokio::test]
async fn a_found_worker_back_in_service_states_its_engines_label_in_place(
) -> Result<(), Box<dyn Error>> {
    use smg_worker::{
        health::circuit_breaker::{CircuitBreakerConfig, CircuitState},
        registry::event::WorkerEvent,
        worker::WorkerStatus as ObjectStatus,
    };

    use crate::store::{HealthPolicy, WorkerStatus};

    /// The requests the case counts as running on the worker.
    const RUNNING: usize = 3;

    /// What the case saw of the second worker.
    struct Seen {
        /// Whether each row took images as its registration read it.
        read: Option<(bool, bool)>,
        /// The row under the case's checks, ahead of the outage.
        stood: Option<WorkerRow>,
        /// Whether the prober took the worker out.
        out: bool,
        /// The breaker as the case's hand left it at the return.
        opened: Option<CircuitState>,
        /// Whether the row stated the engine's new label behind the return.
        follows: bool,
        /// The looks between the return and the read that found the worker
        /// gone or its row not ready.
        missed: usize,
        /// What the registry told of the worker behind its return.
        told: Vec<&'static str>,
        /// The count and the breaker of the object laid behind the read.
        behind: Option<(usize, CircuitState)>,
        /// The row behind the read.
        last: Option<WorkerRow>,
    }

    /// The port of an engine's address.
    fn port_of(url: &str) -> u16 {
        let port = url.rsplit(':').next().and_then(|port| port.parse().ok());
        port.expect("the engine's port")
    }
    /// The engine at `port` reports from now on whether it takes images.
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

        // The case's own hand: a check each second, and one check moves
        // the worker. Every other fact is the registration's.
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

        // The return, as the registry tells it: the status of the
        // promotion, told ahead of the read that the probe loop then asks
        // for. Between the two, requests run on the worker and its breaker
        // opens.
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

        // The source's next pass registers the worker again: a pass each
        // second here, and the registration's dial behind it.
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
        // The object that the read's write laid in the place of the one
        // the case's hand touched.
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
    // The return's pass turned the row in place by one write: the same id
    // and the same life, so what is kept by the id stands.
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

/// A refresh job holds the address it owes until it ends, and a pass asks
/// no registration of an address that a job holds. A pass in that window
/// lists the worker as it stands, and the address stays owed. The pass
/// behind the job's end leaves the worker out and asks its registration
/// again, an upsert by the source's spec, once.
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

    // The refresh job owes the address, and holds it until it ends.
    bed.jobs.hold_for_another_job(WORKER);
    assert!(bed.host.owed().owe(WORKER));
    assert!(bed.stays_at(1).await, "a pass in the window asked a job");
    bed.jobs.release(WORKER);
    let Some(Queued::Add { spec, mode, .. }) = bed.wait_for_job(1).await else {
        panic!("the pass behind the job's end asked no registration");
    };
    assert_eq!((spec.url.as_str(), mode), (WORKER, Upsert));
    assert!(bed.stays_at(2).await, "the address was owed to one pass");
    bed.stop().await
}

/// A found worker whose engine fails its model info is registered by a
/// later pass of its source, once the engine serves its cards. A
/// controller finds one worker by its file source while the engine fails
/// that call. Three seconds of passes write no row: the worker does not
/// stand under no model of its own. The engine then serves its cards, and
/// the row stands ready under the engine's model.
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

mod written_rows;
