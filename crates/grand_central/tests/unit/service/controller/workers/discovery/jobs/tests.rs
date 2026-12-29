use std::{
    sync::{
        atomic::{AtomicUsize, Ordering::Relaxed},
        Arc,
    },
    time::{Duration, Instant},
};

use smg_service_discovery::{DiscoveryConfig, FileDiscoveryConfig};
use smg_worker::{
    health::overload::OverloadThresholds,
    identity::{basic::ConnectionMode, builder::rank_url},
    jobs::{
        queue::{JobOutcomeError, JobQueue, JobQueueConfig},
        WorkerJob, WorkerJobAsker, WorkerRegistrationMode,
    },
    worker::{HealthCheckConfig, WorkerSpec, WorkerUpdateRequest},
    workflow::{startup_attempts, DetectConnectionModeStep, DETECT_CONNECTION_MODE_STEP},
};
use tokio::{net::TcpListener, sync::watch, task::JoinSet};
use tonic::Status;
use wfaas::{BackoffStrategy, StepExecutor, StepId, WorkflowContext, WorkflowInstanceId};

use super::{
    super::{tests::grpc_engine, Discovery, DiscoverySettings},
    probed, ClientTls, Jobs, Members, MembershipWriter, Objects, Registration,
    RegistrationSettings, StartTiming, WorkerKind, WorkflowId, ENDED_RUN_KEPT,
    WORKER_REGISTRATION_WORKFLOW,
};
use crate::{
    service::{
        controller::{
            principal::Principal,
            replication::{election::LeasePlace, tests::journaled_from},
            workers::{
                membership::{
                    tests::lease_end::{EndsAhead, LeaseEnd},
                    MembershipCalls, ReplicaMembershipWriter,
                },
                worker_objects::{FoundDial, WorkerObjects},
            },
            Config,
        },
        elector::{ElectionSettings, Elector},
    },
    store::{
        HealthPolicy, HttpVersion, Journal, MemoryStore, Registrant, WorkerFacts, WorkerStatus,
    },
};

const TERM: u64 = 3;
/// Past a removal's settle window (the worker crate's default).
const WAIT: Duration = Duration::from_secs(30);

fn queue(leads: bool) -> (Arc<MemoryStore>, Arc<Jobs>, Arc<JobQueue<Jobs>>) {
    let (store, jobs) = host(leads, ENDED_RUN_KEPT);
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&jobs));
    (store, jobs, queue)
}

fn host(leads: bool, kept: Duration) -> (Arc<MemoryStore>, Arc<Jobs>) {
    let stated = (Config::DEFAULT_WORKER_OVERLOAD, StartTiming::default());
    host_stating(leads, kept, stated)
}

fn host_stating(
    leads: bool,
    kept: Duration,
    (overload, timing): (OverloadThresholds, StartTiming),
) -> (Arc<MemoryStore>, Arc<Jobs>) {
    let (store, objects, door) = door(leads);
    let dial = ClientTls::default();
    let jobs = Jobs::swept(
        &objects,
        door,
        overload,
        timing,
        &dial,
        Arc::default(),
        kept,
    );
    let jobs = jobs.expect("the two definitions");
    (store, jobs)
}

fn door(
    leads: bool,
) -> (
    Arc<MemoryStore>,
    Arc<Objects<Members>>,
    Arc<dyn MembershipWriter>,
) {
    door_of(leads, FoundDial::default())
}

fn door_of(
    leads: bool,
    found: FoundDial,
) -> (
    Arc<MemoryStore>,
    Arc<Objects<Members>>,
    Arc<dyn MembershipWriter>,
) {
    let overload = Config::DEFAULT_WORKER_OVERLOAD;
    door_over(leads, |store| {
        WorkerObjects::stating(store, overload, found)
    })
}

fn door_over(
    leads: bool,
    build: impl FnOnce(Arc<MemoryStore>) -> WorkerObjects,
) -> (
    Arc<MemoryStore>,
    Arc<Objects<Members>>,
    Arc<dyn MembershipWriter>,
) {
    let (store, log, _) = journaled_from(&LeasePlace::Process, 0);
    MemoryStore::set_term(store.as_ref(), TERM);
    let objects = build(Arc::clone(&store)).holder();
    let calls = MembershipCalls::based(Arc::clone(&store), log, 0, Arc::clone(&objects));
    let leading = move || {
        if leads {
            Ok(TERM)
        } else {
            Err(Status::failed_precondition("this replica does not lead"))
        }
    };
    let door =
        ReplicaMembershipWriter::new(Arc::new(calls), Principal::replica("controller-a"), leading);
    (store, objects, Arc::new(door))
}

fn timing_of(settings: &RegistrationSettings) -> (u64, u64, u64) {
    (
        settings.startup_timeout_secs,
        settings.startup_delay_secs,
        settings.startup_check_interval_secs,
    )
}

fn found(url: &str) -> WorkerJob {
    WorkerJob::Add {
        spec: Box::new(WorkerSpec::new(url)),
        mode: WorkerRegistrationMode::Upsert,
        asker: WorkerJobAsker::Discovery,
        expected_pool_tls_digest: None,
    }
}

fn found_with_health_timeout(url: &str, timeout_secs: u64) -> WorkerJob {
    let mut spec = WorkerSpec::new(url);
    spec.health.timeout_secs = Some(timeout_secs);
    WorkerJob::Add {
        spec: Box::new(spec),
        mode: WorkerRegistrationMode::Upsert,
        asker: WorkerJobAsker::Discovery,
        expected_pool_tls_digest: None,
    }
}

fn found_with_id(url: &str, discovery_id: &str) -> WorkerJob {
    let mut spec = WorkerSpec::new(url);
    spec.labels.insert(
        smg_service_discovery::DISCOVERY_ID_LABEL.to_owned(),
        discovery_id.to_owned(),
    );
    WorkerJob::Add {
        spec: Box::new(spec),
        mode: WorkerRegistrationMode::Upsert,
        asker: WorkerJobAsker::Discovery,
        expected_pool_tls_digest: None,
    }
}

const WORKER_KEY: &str = "discovery-key";

#[tokio::test]
async fn the_model_info_fallback_checks_the_original_address_and_key() {
    use smg_worker::{test_support::CountingConnector, worker::EngineDial};

    for (url, key, dials) in [
        ("grpc://engine:1", Some(WORKER_KEY), 1),
        ("engine:1", None, 1),
        ("engine:1", Some(WORKER_KEY), 0),
        ("https://engine:1", Some(WORKER_KEY), 0),
        ("grpc://engine:1", Some("bad\n"), 0),
    ] {
        let connector = CountingConnector::default();
        super::implements_no_model_info(&connector, url, "vllm", &EngineDial::for_key(key)).await;
        assert_eq!(connector.connects(), dials, "{url}");
    }
}

#[tokio::test]
async fn a_replica_checks_the_original_discovery_address_before_applying_its_key() {
    use crate::engine::WireModes;

    let grpc = "grpc://engine:50051";
    let http = "http://engine:50051";
    let bare = "engine:50051";
    for (original, engine, wire_modes, keyed) in [
        (grpc, grpc, WireModes::GRPC, true),
        (bare, grpc, WireModes::GRPC, false),
        (http, grpc, WireModes::GRPC, false),
        ("grpcs://engine:50051", grpc, WireModes::GRPC, false),
        (bare, http, WireModes::HTTP, true),
        (http, http, WireModes::HTTP, true),
    ] {
        for (dp_size, dp_rank) in [(1, 0_u16), (2, 0), (2, 1)] {
            let local = FoundDial {
                credential: Some(WORKER_KEY.to_owned()),
                ..FoundDial::default()
            };
            let (store, objects, _writer) = door_of(true, local);
            let key = if dp_size == 1 {
                engine.to_owned()
            } else {
                rank_url(engine, usize::from(dp_rank))
            };
            let facts = WorkerFacts {
                key: key.clone(),
                engine: engine.to_owned(),
                models: vec!["served".to_owned()],
                dp_size,
                dp_rank,
                wire_modes,
                engine_kind: "vllm".to_owned(),
                ..WorkerFacts::default()
            };
            let maker = Registrant::provider("discovery", original).expect("discovery");
            objects
                .upsert(&store, facts, maker)
                .expect("a discovery row");
            let worker = objects.registry().get_by_url(&key).expect("the worker");
            assert_eq!(
                worker.api_key().map(String::as_str),
                keyed.then_some(WORKER_KEY),
                "{original} as {key}"
            );
            assert_eq!(
                worker.engine_connector().is_some(),
                keyed,
                "{original} as {key}"
            );
            if !keyed {
                assert!(
                    worker.engine_connection().await.is_err(),
                    "{original} as {key}"
                );
            }
        }
    }
}

#[tokio::test]
async fn a_replica_with_a_key_refuses_an_existing_grpc_worker_with_an_http_url() {
    use crate::engine::WireModes;

    let (url, _stop, _engine) = grpc_engine("served").await;
    let url = url.replacen("grpc://", "http://", 1);
    let local = FoundDial {
        credential: Some(WORKER_KEY.to_owned()),
        ..FoundDial::default()
    };
    let (store, objects, _writer) = door_of(true, local);
    let facts = WorkerFacts {
        key: url.clone(),
        engine: url.clone(),
        models: vec!["served".to_owned()],
        dp_size: 1,
        wire_modes: WireModes::GRPC,
        engine_kind: "vllm".to_owned(),
        ..WorkerFacts::default()
    };
    let maker = Registrant::provider("discovery", &url).expect("a discovery row");
    objects
        .upsert(&store, facts, maker)
        .expect("the worker row");
    let worker = objects.registry().get_by_url(&url).expect("a worker");
    assert!(worker.api_key().is_none());
    let error = worker.engine_connection().await.err().expect("refused");
    assert!(
        error.to_string().contains("explicit grpc:// URL"),
        "{error}"
    );
    assert!(worker.engine_connector().is_none());
}

#[tokio::test]
async fn discovery_requires_a_grpc_url_for_a_key_before_queueing_the_job() {
    let (_store, jobs) = host(true, ENDED_RUN_KEPT);
    for (url, mode, reason) in [
        (
            "grpcs://engine:50051",
            ConnectionMode::Http,
            "authenticated TLS",
        ),
        (
            "http://engine:50051",
            ConnectionMode::Grpc,
            "explicit grpc:// URL",
        ),
    ] {
        let mut spec = WorkerSpec::new(url);
        spec.connection_mode = mode;
        spec.api_key = Some(WORKER_KEY.to_owned());
        let error = jobs
            .queue()
            .add_worker(
                spec,
                WorkerRegistrationMode::Upsert,
                WorkerJobAsker::Discovery,
            )
            .await
            .expect_err("no registration");
        assert!(error.contains(reason), "{error}");
        assert!(!error.contains(WORKER_KEY));
    }
}

async fn keyed_probe(jobs: Arc<Jobs>, url: &str) -> Result<ConnectionMode, String> {
    let mut spec = WorkerSpec::new(url);
    spec.api_key = Some(WORKER_KEY.to_owned());
    let mut data = Registration::new(
        probed(spec),
        WorkerRegistrationMode::Upsert,
        jobs,
        WorkerJobAsker::Discovery,
    );
    data.worker_kind = Some(WorkerKind::Local);
    let mut context = WorkflowContext::new(WorkflowInstanceId::new(), data);
    DetectConnectionModeStep
        .execute(&mut context)
        .await
        .map_err(|e| e.to_string())?;
    Ok(context.data.connection_mode.expect("detected protocol"))
}

#[tokio::test]
async fn a_keyed_grpc_probe_requires_an_explicit_grpc_url() {
    let (url, _stop, _engine) = grpc_engine("served").await;
    let (_store, jobs) = host(true, ENDED_RUN_KEPT);
    assert_eq!(
        keyed_probe(Arc::clone(&jobs), &url).await,
        Ok(ConnectionMode::Grpc)
    );
    let bare = url.trim_start_matches("grpc://");
    let error = keyed_probe(jobs, bare).await.expect_err("explicit URL");
    assert!(error.contains("answers gRPC"), "{error}");
    assert!(error.contains("explicit grpc:// URL"), "{error}");
    assert!(!error.contains(WORKER_KEY));
}

#[tokio::test]
async fn the_first_http_probe_sends_the_key_to_an_http_worker_at_a_bare_address_too() {
    use std::sync::mpsc;

    use axum::{http::HeaderMap, Router};

    let (_store, jobs) = host(true, ENDED_RUN_KEPT);
    for scheme in ["", "http://"] {
        let (sent, received) = mpsc::channel();
        let app = Router::new().fallback(move |headers: HeaderMap| {
            let _ = sent.send(headers.contains_key("authorization"));
            async move { [("content-type", "text/plain")] }
        });
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
        let address = listener.local_addr().expect("the address");
        let mut tasks = JoinSet::new();
        tasks.spawn(async move {
            axum::serve(listener, app).await.expect("the probe server");
        });
        let result = keyed_probe(Arc::clone(&jobs), &format!("{scheme}{address}")).await;
        assert_eq!(result, Ok(ConnectionMode::Http), "{scheme}");
        let keys: Vec<bool> = received.try_iter().collect();
        assert_eq!(
            keys.last(),
            Some(&true),
            "{scheme}: the HTTP probe carries the key"
        );
    }
}

#[tokio::test]
async fn a_registration_writes_the_workers_row_and_a_removal_takes_it_out() {
    let (url, _engine_stop, _engine) = grpc_engine("served").await;
    let (store, jobs, queue) = queue(true);

    queue
        .submit_and_wait(found(&url), WAIT)
        .await
        .expect("the registration");
    let row = jobs
        .objects
        .told_row_under(&store, &url)
        .expect("the worker's row");
    assert!(
        matches!(&row.maker, Registrant::Provider(by) if by.provider() == "discovery"),
        "{:?}",
        row.maker
    );
    assert_eq!(row.facts.models, ["served"]);
    assert!(jobs.registry.get_by_url(&url).is_some(), "the row's object");

    let gone = WorkerJob::Remove {
        url: url.clone(),
        expected_revisions: None,
        asker: WorkerJobAsker::Discovery,
    };
    let leaving = queue.submit_and_wait(gone, WAIT);
    let draining = async {
        loop {
            match jobs
                .objects
                .told_row_under(&store, &url)
                .map(|row| row.status)
            {
                Some(WorkerStatus::Draining) => break true,
                None => break false,
                Some(_) => tokio::time::sleep(Duration::from_millis(10)).await,
            }
        }
    };
    let (left, drained) = tokio::join!(leaving, draining);
    left.expect("the removal");
    assert!(drained, "the row left with no drain");
    assert!(jobs.objects.read_row_under(&url).is_none());
    assert!(jobs.registry.get_by_url(&url).is_none());
}

#[tokio::test]
async fn a_registrations_row_is_ready_when_its_job_answers() {
    let (url, _engine_stop, _engine) = grpc_engine("served").await;
    let (store, jobs, queue) = queue(true);

    queue
        .submit_and_wait(found(&url), WAIT)
        .await
        .expect("the registration");
    let row = jobs
        .objects
        .told_row_under(&store, &url)
        .expect("the worker's row");
    assert!(row.facts.health.probes, "its checks are on");
    assert_eq!(row.status, WorkerStatus::Ready);
    let object = jobs.registry.get_by_url(&url).expect("the row's object");
    assert!(object.is_healthy(), "the object is ready with its row");
}

async fn silent_worker() -> (String, impl Fn() -> usize, JoinSet<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let addr = listener.local_addr().expect("the port's address");
    let taken = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&taken);
    let mut task = JoinSet::new();
    task.spawn(async move {
        while listener.accept().await.is_ok() {
            counted.fetch_add(1, Relaxed);
        }
    });
    (format!("http://{addr}"), move || taken.load(Relaxed), task)
}

#[tokio::test]
async fn a_registration_over_another_makers_row_ends_ahead_of_its_dial() {
    const ENDED: &str = "the registration ended ahead of its dial: the row was made by a control \
                         call: its maker alone changes it";
    let (plain, plain_dialed, _plain) = silent_worker().await;
    let (ranked, ranked_dialed, _ranked) = silent_worker().await;
    let (free, free_dialed, _free) = silent_worker().await;
    let (own, own_dialed, _own) = silent_worker().await;
    let (store, jobs, queue) = queue(true);
    let stated = |key: String, engine: &str, rank: u16, size: u16| WorkerFacts {
        key,
        engine: engine.to_owned(),
        models: vec!["served".to_owned()],
        dp_rank: rank,
        dp_size: size,
        ..WorkerFacts::default()
    };
    let rows = [
        stated(plain.clone(), &plain, 0, 1),
        stated(rank_url(&ranked, 0), &ranked, 0, 2),
        stated(rank_url(&ranked, 1), &ranked, 1, 2),
    ];
    for facts in rows {
        let laid = jobs.objects.upsert(&store, facts, Registrant::Control);
        assert!(laid.is_some(), "a control call's row");
    }
    let found_before = Registrant::provider("discovery", own.as_str()).expect("a provider's key");
    let laid = jobs
        .objects
        .upsert(&store, stated(own.clone(), &own, 0, 1), found_before);
    assert!(laid.is_some(), "a discovery's row");
    let before = (store.epoch(), jobs.objects.read_row_under(&plain));
    assert!(before.1.is_some());

    for url in [&plain, &ranked] {
        let refused = queue.submit_and_wait(found(url), WAIT).await;
        assert!(
            matches!(&refused, Err(JobOutcomeError::Failed(why)) if why == ENDED),
            "{refused:?}"
        );
    }
    assert_eq!(
        (plain_dialed(), ranked_dialed()),
        (0, 0),
        "a worker was dialed"
    );
    assert_eq!((store.epoch(), jobs.objects.read_row_under(&plain)), before);

    for url in [&free, &own] {
        queue.submit(found(url)).await.expect("the job is queued");
    }
    let dialed = tokio::time::timeout(WAIT, async {
        while free_dialed() == 0 || own_dialed() == 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    });
    assert!(
        dialed.await.is_ok(),
        "a free address and a discovery's own were not both dialed"
    );
    assert_eq!((plain_dialed(), ranked_dialed()), (0, 0));
}

#[tokio::test]
async fn a_bare_address_meets_another_makers_row_under_either_wire() {
    const ENDED: &str = "the registration ended ahead of its dial: the row was made by a control \
                         call: its maker alone changes it";
    let (store, jobs, queue) = queue(true);
    for wire in ["grpc", "http"] {
        let (worker, dialed, _task) = silent_worker().await;
        let bare = worker.trim_start_matches("http://");
        let held = format!("{wire}://{bare}");
        let facts = WorkerFacts {
            key: held.clone(),
            engine: held.clone(),
            models: vec!["served".to_owned()],
            dp_size: 1,
            ..WorkerFacts::default()
        };
        let laid = jobs.objects.upsert(&store, facts, Registrant::Control);
        assert!(laid.is_some(), "a control call's row under {wire}");

        let refused = queue.submit_and_wait(found(bare), WAIT).await;
        assert!(
            matches!(&refused, Err(JobOutcomeError::Failed(why)) if why == ENDED),
            "{wire}: {refused:?}"
        );
        assert_eq!(dialed(), 0, "{wire}: the worker was dialed");
        assert!(
            jobs.objects.read_row_under(bare).is_none(),
            "{wire}: a row stands beside the call's under the bare address"
        );
    }
}

#[tokio::test]
async fn a_registration_behind_a_lost_lead_writes_nothing() {
    let (url, _engine_stop, _engine) = grpc_engine("served").await;
    let (store, _jobs, queue) = queue(false);
    let written = store.epoch();

    let refused = queue.submit_and_wait(found(&url), WAIT).await;
    assert!(
        matches!(&refused, Err(JobOutcomeError::Failed(why)) if why.contains("does not lead")),
        "{refused:?}"
    );
    assert!(store.by_key(&url).is_none());
    assert_eq!(store.epoch(), written);
}

#[tokio::test]
async fn a_removal_the_lease_refused_fails_its_job_though_the_lease_is_renewed_at_once() {
    tokio::join!(
        removal_refused_at(0, WorkerStatus::Ready),
        removal_refused_at(1, WorkerStatus::Draining),
    );
}

async fn removal_refused_at(ahead: usize, stands: WorkerStatus) {
    let (url, _engine_stop, _engine) = grpc_engine("served").await;
    let (_, log, _) = journaled_from(&LeasePlace::Process, 0);
    let journal = EndsAhead::of(Arc::clone(&log), "controller-a");
    let fence = journal.elector.lock().fence();
    log.fenced_by(Arc::clone(&fence));
    let told: Arc<dyn Journal> = Arc::<EndsAhead>::clone(&journal);
    let store = Arc::new(MemoryStore::journaled(told).with_decision_slots(1));
    MemoryStore::set_term(store.as_ref(), 1);
    let overload = Config::DEFAULT_WORKER_OVERLOAD;
    let objects = WorkerObjects::stating(Arc::clone(&store), overload, FoundDial::default());
    let objects = objects.holder();
    let calls = MembershipCalls::based(Arc::clone(&store), log, 0, Arc::clone(&objects));
    let leading = move || {
        let term = fence.leader_term(Instant::now());
        term.ok_or_else(|| Status::failed_precondition("this replica does not lead"))
    };
    let by = Principal::replica("controller-a");
    let door = Arc::new(ReplicaMembershipWriter::new(Arc::new(calls), by, leading));
    let (timing, dial) = (StartTiming::default(), ClientTls::default());
    let jobs = Jobs::new(&objects, door, overload, timing, &dial, Arc::default());
    let jobs = jobs.expect("the two definitions");
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&jobs));
    queue
        .submit_and_wait(found(&url), WAIT)
        .await
        .expect("the registration");
    let gone = || WorkerJob::Remove {
        url: url.clone(),
        expected_revisions: None,
        asker: WorkerJobAsker::Discovery,
    };

    journal.arm(ahead, LeaseEnd::RenewedLate);
    let refused = queue.submit_and_wait(gone(), WAIT).await;
    assert!(journal.met(), "write {ahead} of the removal: {refused:?}");
    let row = objects.told_row_under(&store, &url).expect("the row");
    assert_eq!(row.status, stands);
    assert!(
        matches!(&refused, Err(JobOutcomeError::Failed(why)) if why.contains("does not lead")),
        "write {ahead} of the removal: {refused:?}"
    );
    let again = queue.submit_and_wait(gone(), WAIT).await;
    again.expect("the next pass removes it");
    assert!(objects.told_row_under(&store, &url).is_none());
}

#[tokio::test]
async fn an_update_is_refused_and_a_labels_refresh_owes_a_found_workers_address() {
    const URL: &str = "http://worker:8000";
    let (url, _engine_stop, _engine) = grpc_engine("served").await;
    let (store, jobs, queue) = queue(true);
    queue
        .submit_and_wait(found(&url), WAIT)
        .await
        .expect("the registration");
    let stated = WorkerFacts {
        key: URL.to_owned(),
        engine: URL.to_owned(),
        models: vec!["m".to_owned()],
        dp_size: 1,
        ..WorkerFacts::default()
    };
    let laid = jobs.objects.upsert(&store, stated, Registrant::Control);
    assert!(laid.is_some(), "the stated row");
    let written = store.epoch();
    let asker = WorkerJobAsker::Health;

    let update = WorkerJob::Update {
        url: URL.to_owned(),
        update: Box::new(WorkerUpdateRequest {
            priority: Some(1),
            cost: None,
            labels: None,
            api_key: None,
            health: None,
        }),
        asker: asker.clone(),
    };
    let refused = queue.submit_and_wait(update, WAIT).await;
    let said = format!(
        "a controller's queue runs no {} job",
        WorkerJob::UPDATE_TYPE
    );
    assert!(
        matches!(&refused, Err(JobOutcomeError::Failed(why)) if why.contains(&said)),
        "{refused:?}"
    );

    let refresh = |url: &str| WorkerJob::RefreshLabels {
        url: url.to_owned(),
        asker: asker.clone(),
    };
    for address in [URL, "http://nobody:8000"] {
        let taken = queue.submit_and_wait(refresh(address), WAIT).await;
        assert!(taken.is_ok(), "a refresh is taken: {taken:?}");
    }
    assert!(
        jobs.owed.take_free(|_| false).is_empty(),
        "no row of the discovery stands there"
    );
    let taken = queue.submit_and_wait(refresh(&url), WAIT).await;
    assert!(taken.is_ok(), "a refresh is taken: {taken:?}");
    assert_eq!(
        jobs.owed.take_free(|_| false).len(),
        1,
        "the found worker's address is owed"
    );
    assert_eq!(store.epoch(), written, "a refresh writes nothing");
    let again = queue.submit_and_wait(found(&url), WAIT).await;
    assert!(again.is_ok(), "the registration again: {again:?}");
    assert_eq!(store.epoch(), written, "the same facts write nothing");
}

#[tokio::test]
async fn a_registrations_settings_state_the_starts_thresholds_and_its_timing() {
    // A job waits the delay plus the timeout plus 30 seconds, up to the most a wait holds.
    let started = OverloadThresholds {
        waiting_requests: Some(4),
        token_usage: None,
    };
    let stock = StartTiming::default();
    let (_, jobs) = host_stating(true, ENDED_RUN_KEPT, (started, stock));
    assert_eq!(jobs.settings.overload_defaults, Some(started));
    assert_eq!(timing_of(&jobs.settings), (1800, 0, 30));
    assert_eq!(jobs.registration_wait(), Duration::from_secs(1830));
    let fixed = super::settings(started, stock);
    assert_eq!(fixed.overload_defaults, Some(started));
    assert_eq!(timing_of(&fixed), (1800, 0, 30));
    assert!(fixed.upstream_http2);
    assert_eq!(fixed.health, HealthCheckConfig::default());

    let stated = StartTiming {
        timeout_secs: 600,
        delay_secs: 20,
        check_interval_secs: 5,
    };
    let (_, jobs) = host_stating(true, ENDED_RUN_KEPT, (started, stated));
    assert_eq!(timing_of(&jobs.settings), (600, 20, 5));
    assert_eq!(jobs.registration_wait(), Duration::from_secs(650));
    let other = super::settings(started, stated);
    assert!(other.upstream_http2);
    assert_eq!(other.health, fixed.health);
    assert_eq!(other.overload_defaults, Some(started));

    let most = StartTiming {
        timeout_secs: u64::MAX,
        delay_secs: 1,
        ..stock
    };
    let (_, jobs) = host_stating(true, ENDED_RUN_KEPT, (started, most));
    assert_eq!(jobs.registration_wait(), Duration::MAX);
}

#[tokio::test]
async fn a_discoverys_registrations_run_under_the_timing_its_settings_state() {
    let registering = |settings: &DiscoverySettings| {
        let (store, objects, door) = door(true);
        let lease = ElectionSettings {
            duration: Duration::from_secs(60),
            renew_deadline: Duration::from_secs(30),
            ..ElectionSettings::default()
        };
        let elector = Elector::alone("controller", lease).expect("an elector");
        let (_entries, entered) = watch::channel(0);
        let overload = Config::DEFAULT_WORKER_OVERLOAD;
        let entering = (&store, entered);
        let discovery = Discovery::registering(
            settings,
            &objects,
            door,
            elector.fence(),
            overload,
            entering,
        );
        let discovery = discovery.expect("a discovery that registers");
        let jobs = discovery._jobs.as_ref().expect("the host of its queue");
        timing_of(&jobs.settings)
    };
    let manifest = DiscoveryConfig::File(FileDiscoveryConfig {
        path: "/run/workers.json".into(),
        check_interval_secs: 1,
    });
    let stock = DiscoverySettings::new(manifest, None, None).expect("the file provider's settings");
    assert_eq!(registering(&stock), (1800, 0, 30));
    let stated = StartTiming {
        timeout_secs: 600,
        delay_secs: 20,
        check_interval_secs: 5,
    };
    assert_eq!(registering(&stock.starting_by(stated)), (600, 20, 5));
}

#[tokio::test]
async fn a_found_worker_is_waited_for_as_the_starts_timing_says() {
    let secs = Duration::from_secs;
    let first_dial = |timing: StartTiming| {
        let stated = (Config::DEFAULT_WORKER_OVERLOAD, timing);
        let (_store, jobs) = host_stating(true, ENDED_RUN_KEPT, stated);
        let (_other, objects, door) = door(true);
        let line = Jobs::registration_line(&jobs.settings, door, &objects);
        let first = line.steps.first().expect("the line's first step");
        assert_eq!(first.id, StepId::new(DETECT_CONNECTION_MODE_STEP));
        assert!(first.depends_on.is_empty(), "a step ahead of the dial");
        let tries = first.retry_policy.as_ref().expect("the dial's tries");
        assert_eq!(tries.max_attempts, startup_attempts(&jobs.settings));
        let pause = if let BackoffStrategy::Fixed(pause) = tries.backoff {
            Some(pause)
        } else {
            None
        };
        (first.delay, first.timeout, pause)
    };

    let stock = first_dial(StartTiming::default());
    assert_eq!(stock, (None, Some(secs(1800)), Some(secs(30))));
    let stated = first_dial(StartTiming {
        timeout_secs: 600,
        delay_secs: 20,
        check_interval_secs: 5,
    });
    assert_eq!(stated, (Some(secs(20)), Some(secs(600)), Some(secs(5))));
}

#[tokio::test(start_paused = true)]
async fn the_state_of_a_run_no_job_waits_for_is_swept_behind_its_end() {
    let (_store, jobs) = host(true, Duration::ZERO);
    let free = std::net::TcpListener::bind("127.0.0.1:0").expect("a port");
    let port = free.local_addr().expect("the port's address").port();
    drop(free);
    let mut data = Registration::new(
        WorkerSpec::new(format!("grpc://127.0.0.1:{port}")),
        WorkerRegistrationMode::Upsert,
        Arc::clone(&jobs),
        WorkerJobAsker::Discovery,
    );
    data.worker_kind = Some(WorkerKind::Local);
    let run = jobs
        .registration
        .start_workflow(WorkflowId::new(WORKER_REGISTRATION_WORKFLOW), data)
        .await
        .expect("the run starts");
    assert!(jobs.registration.get_status(run).await.is_ok());

    // The probes are spent well inside two hours of the paused clock.
    let swept = async {
        while jobs.registration.get_status(run).await.is_ok() {
            tokio::time::sleep(Duration::from_secs(5)).await;
        }
    };
    let gone = tokio::time::timeout(Duration::from_secs(7200), swept).await;
    assert!(gone.is_ok(), "no sweep took the state of the ended run");
}

fn models_of(model: &str) -> serde_json::Value {
    let served = serde_json::json!({ "id": model, "object": "model", "owned_by": "vllm" });
    serde_json::json!({ "object": "list", "data": [served] })
}

async fn http_engine(model: &'static str) -> (String, JoinSet<()>) {
    use axum::{extract::Request, http::StatusCode, response::IntoResponse, Json, Router};

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let addr = listener.local_addr().expect("the port's address");
    let routes = Router::new().fallback(move |request: Request| async move {
        match request.uri().path() {
            "/health" => StatusCode::OK.into_response(),
            "/v1/models" => Json(models_of(model)).into_response(),
            _ => StatusCode::NOT_FOUND.into_response(),
        }
    });
    let mut task = JoinSet::new();
    task.spawn(async move {
        let _ = axum::serve(listener, routes).await;
    });
    (format!("http://{addr}"), task)
}

async fn http1_engine(model: &'static str) -> (String, JoinSet<()>) {
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let addr = listener.local_addr().expect("the port's address");
    let mut task = JoinSet::new();
    task.spawn(async move {
        let mut callers = JoinSet::new();
        while let Ok((mut caller, _)) = listener.accept().await {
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
                    Some("/v1/models") => Some(models_of(model).to_string()),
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
    (format!("http://{addr}"), task)
}

async fn http2_only_engine(model: &'static str) -> (String, JoinSet<()>) {
    use axum::{
        extract::Request,
        http::{StatusCode, Version},
        response::IntoResponse,
        Json, Router,
    };

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let addr = listener.local_addr().expect("the port's address");
    let routes = Router::new().fallback(move |request: Request| async move {
        if request.version() != Version::HTTP_2 {
            return StatusCode::HTTP_VERSION_NOT_SUPPORTED.into_response();
        }
        match request.uri().path() {
            "/health" => StatusCode::OK.into_response(),
            "/v1/models" => Json(models_of(model)).into_response(),
            _ => StatusCode::NOT_FOUND.into_response(),
        }
    });
    let mut task = JoinSet::new();
    task.spawn(async move {
        let _ = axum::serve(listener, routes).await;
    });
    (format!("http://{addr}"), task)
}

#[tokio::test]
async fn an_http2_only_worker_is_refused_at_registration_for_bare_and_http_urls() {
    let (url, _engine_task) = http2_only_engine("served").await;
    let bare = url.strip_prefix("http://").expect("http scheme").to_owned();
    let timing = StartTiming {
        timeout_secs: 2,
        delay_secs: 0,
        check_interval_secs: 1,
    };
    let (store, jobs) = host_stating(
        true,
        ENDED_RUN_KEPT,
        (Config::DEFAULT_WORKER_OVERLOAD, timing),
    );
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&jobs));

    for address in [bare.as_str(), url.as_str()] {
        let outcome = queue.submit_and_wait(found(address), WAIT).await;
        assert!(
            matches!(&outcome, Err(JobOutcomeError::Failed(why)) if why.contains("HTTP/1.1")),
            "HTTP/2-only worker at {address} must be refused on HTTP/1.1 check: {outcome:?}"
        );
        assert!(
            jobs.objects.told_row_under(&store, &url).is_none(),
            "HTTP/2-only worker at {address} must write no row"
        );
        assert!(
            jobs.registry.get_by_url(&url).is_none(),
            "HTTP/2-only worker at {address} must leave no standing object"
        );
    }
}

#[tokio::test]
async fn a_keyed_bare_http2_only_worker_never_receives_the_key_over_http1() {
    use std::sync::atomic::{AtomicBool, Ordering};

    use axum::{
        extract::Request,
        http::{StatusCode, Version},
        response::IntoResponse,
        Json, Router,
    };

    let saw_key_on_http1 = Arc::new(AtomicBool::new(false));
    let saw_key = Arc::clone(&saw_key_on_http1);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let addr = listener.local_addr().expect("the port's address");
    let url = format!("http://{addr}");
    let bare = addr.to_string();
    let routes = Router::new().fallback(move |request: Request| {
        let saw_key = Arc::clone(&saw_key);
        async move {
            if request.version() != Version::HTTP_2 {
                if request.headers().contains_key("authorization") {
                    saw_key.store(true, Ordering::Release);
                }
                return StatusCode::HTTP_VERSION_NOT_SUPPORTED.into_response();
            }
            match request.uri().path() {
                "/health" => StatusCode::OK.into_response(),
                "/v1/models" => Json(models_of("served")).into_response(),
                _ => StatusCode::NOT_FOUND.into_response(),
            }
        }
    });
    let mut engine_task = JoinSet::new();
    engine_task.spawn(async move {
        let _ = axum::serve(listener, routes).await;
    });

    let timing = StartTiming {
        timeout_secs: 2,
        delay_secs: 0,
        check_interval_secs: 1,
    };
    let (store, jobs) = host_stating(
        true,
        ENDED_RUN_KEPT,
        (Config::DEFAULT_WORKER_OVERLOAD, timing),
    );
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&jobs));
    let mut spec = WorkerSpec::new(&bare);
    spec.api_key = Some(WORKER_KEY.to_owned());
    let job = WorkerJob::Add {
        spec: Box::new(spec),
        mode: WorkerRegistrationMode::Upsert,
        asker: WorkerJobAsker::Discovery,
        expected_pool_tls_digest: None,
    };
    let outcome = queue.submit_and_wait(job, WAIT).await;
    assert!(
        matches!(&outcome, Err(JobOutcomeError::Failed(why)) if why.contains("HTTP/1.1")),
        "keyed bare HTTP/2-only worker must be refused on HTTP/1.1 check: {outcome:?}"
    );
    assert!(
        !saw_key_on_http1.load(Ordering::Acquire),
        "API key must not be sent over HTTP/1.1 after a failed keyless HTTP/1.1 preflight"
    );
    assert!(jobs.objects.told_row_under(&store, &url).is_none());
}

#[tokio::test]
async fn a_transient_http1_health_failure_is_retried_during_discovery_registration() {
    use axum::{
        extract::Request,
        http::{StatusCode, Version},
        response::IntoResponse,
        Json, Router,
    };

    let h1_calls = Arc::new(AtomicUsize::new(0));
    let calls = Arc::clone(&h1_calls);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let addr = listener.local_addr().expect("the port's address");
    let url = format!("http://{addr}");
    let bare = addr.to_string();
    let routes = Router::new().fallback(move |request: Request| {
        let calls = Arc::clone(&calls);
        async move {
            if request.uri().path() == "/health" && request.version() != Version::HTTP_2 {
                let seen = calls.fetch_add(1, Relaxed);
                if seen < 2 {
                    return StatusCode::SERVICE_UNAVAILABLE.into_response();
                }
            }
            match request.uri().path() {
                "/health" => StatusCode::OK.into_response(),
                "/v1/models" => Json(models_of("served")).into_response(),
                _ => StatusCode::NOT_FOUND.into_response(),
            }
        }
    });
    let mut engine_task = JoinSet::new();
    engine_task.spawn(async move {
        let _ = axum::serve(listener, routes).await;
    });

    let timing = StartTiming {
        timeout_secs: 5,
        delay_secs: 0,
        check_interval_secs: 1,
    };
    let (store, jobs) = host_stating(
        true,
        ENDED_RUN_KEPT,
        (Config::DEFAULT_WORKER_OVERLOAD, timing),
    );
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&jobs));
    queue
        .submit_and_wait(found(&bare), WAIT)
        .await
        .expect("transient HTTP/1.1 health failure must retry and register");
    let row = jobs
        .objects
        .told_row_under(&store, &url)
        .expect("registered row");
    assert_eq!(row.facts.http_version, HttpVersion::Http2);
    assert!(h1_calls.load(Relaxed) >= 3);
}

#[tokio::test(start_paused = true)]
async fn a_timed_out_registration_cancels_its_workflow_before_releasing_the_url() {
    use std::sync::mpsc;

    use axum::{
        extract::Request,
        http::{StatusCode, Version},
        response::IntoResponse,
        Json, Router,
    };
    use smg_worker::jobs::WorkerJobs as _;
    use tokio::sync::Notify;
    use wfaas::{StateStore as _, StepStatus, WorkflowStatus};

    let h1_calls = Arc::new(AtomicUsize::new(0));
    let release_attempt2 = Arc::new(Notify::new());
    let calls = Arc::clone(&h1_calls);
    let release = Arc::clone(&release_attempt2);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let addr = listener.local_addr().expect("the port's address");
    let url = format!("http://{addr}");
    let bare = addr.to_string();
    let routes = Router::new().fallback(move |request: Request| {
        let calls = Arc::clone(&calls);
        let release = Arc::clone(&release);
        async move {
            if request.uri().path() == "/health" && request.version() != Version::HTTP_2 {
                let seen = calls.fetch_add(1, Relaxed);
                if seen == 0 {
                    return StatusCode::SERVICE_UNAVAILABLE.into_response();
                }
                if seen == 1 {
                    release.notified().await;
                    return StatusCode::SERVICE_UNAVAILABLE.into_response();
                }
            }
            match request.uri().path() {
                "/health" => StatusCode::OK.into_response(),
                "/v1/models" => Json(models_of("served")).into_response(),
                _ => StatusCode::NOT_FOUND.into_response(),
            }
        }
    });
    let mut engine_task = JoinSet::new();
    engine_task.spawn(async move {
        let _ = axum::serve(listener, routes).await;
    });

    let timing = StartTiming {
        timeout_secs: 20,
        delay_secs: 0,
        check_interval_secs: 40,
    };
    let (store, jobs) = host_stating(
        true,
        ENDED_RUN_KEPT,
        (Config::DEFAULT_WORKER_OVERLOAD, timing),
    );
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&jobs));
    // The runtime moves a paused clock past a request that is on its socket, but not past a blocking
    // task. This one holds the clock until the second attempt's request is with the server.
    let (let_clock_go, held) = mpsc::channel::<()>();
    let _holds_clock = tokio::task::spawn_blocking(move || held.recv());
    let mut submit = JoinSet::new();
    submit.spawn({
        let queue = Arc::clone(&queue);
        let bare = bare.clone();
        async move {
            queue
                .submit_and_wait(
                    found_with_health_timeout(&bare, 30),
                    Duration::from_secs(180),
                )
                .await
        }
    });

    let detect = StepId::new(DETECT_CONNECTION_MODE_STEP);
    let started = std::time::Instant::now();
    while h1_calls.load(Relaxed) < 2 {
        let states = jobs.registration.state_store().list_all().await;
        let states = states.expect("workflow states");
        let step = states.iter().find_map(|run| run.step_states.get(&detect));
        // Between two attempts no request is out: only then does the clock move.
        if step.is_some_and(|step| (step.status, step.attempt) == (StepStatus::Retrying, 1)) {
            tokio::time::advance(Duration::from_millis(100)).await;
        } else {
            tokio::task::yield_now().await;
        }
        let early = submit.try_join_next();
        assert!(early.is_none(), "registration ended early: {early:?}");
        assert!(started.elapsed() < Duration::from_secs(60), "{step:?}");
    }
    drop(let_clock_go);
    let mut cancelled = false;
    for _ in 0..150 {
        let states = jobs
            .registration
            .state_store()
            .list_all()
            .await
            .expect("workflow states");
        if states
            .iter()
            .any(|state| state.status == WorkflowStatus::Cancelled)
        {
            cancelled = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(cancelled, "timed-out registration must cancel its workflow");
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert!(
        queue.job_in_flight(&bare),
        "URL must remain in flight until the cancelled attempt exits"
    );
    assert!(
        submit.try_join_next().is_none(),
        "timed-out registration must wait for the cancelled attempt to exit"
    );

    release_attempt2.notify_one();
    let err = submit
        .join_next()
        .await
        .expect("submit task")
        .expect("submit join")
        .expect_err("registration must fail after timeout cancellation");
    assert!(
        err.to_string().contains("Workflow timeout")
            && err.to_string().contains("its run was cancelled"),
        "expected cancelled workflow timeout error: {err}"
    );
    assert!(!queue.job_in_flight(&bare));
    assert!(
        jobs.owed.take_free(|_| false).is_empty(),
        "a non-recovery timeout must not arm owed"
    );

    tokio::time::sleep(Duration::from_secs(50)).await;
    assert!(
        jobs.objects.told_row_under(&store, &url).is_none(),
        "timed-out registration must not publish a worker after returning failure"
    );
    assert_eq!(
        h1_calls.load(Relaxed),
        2,
        "cancelled registration must not run a third detection attempt"
    );
}

#[tokio::test(start_paused = true)]
async fn a_cancelled_recovery_registration_rearms_owed_only_while_discovery_owns_the_endpoint() {
    use std::sync::atomic::{AtomicBool, Ordering};

    use axum::{
        extract::Request,
        http::{StatusCode, Version},
        response::IntoResponse,
        Json, Router,
    };

    let http1_only = Arc::new(AtomicBool::new(false));
    let fail_budget = Arc::new(AtomicUsize::new(0));
    let mode_flag = Arc::clone(&http1_only);
    let budget = Arc::clone(&fail_budget);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let addr = listener.local_addr().expect("the port's address");
    let url = format!("http://{addr}");
    let bare = addr.to_string();
    let routes = Router::new().fallback(move |request: Request| {
        let mode_flag = Arc::clone(&mode_flag);
        let budget = Arc::clone(&budget);
        async move {
            if mode_flag.load(Ordering::Acquire) && request.version() == Version::HTTP_2 {
                return StatusCode::HTTP_VERSION_NOT_SUPPORTED.into_response();
            }
            if request.uri().path() == "/health" && request.version() != Version::HTTP_2 {
                let remaining = budget.load(Ordering::Acquire);
                if remaining > 0
                    && budget
                        .compare_exchange(
                            remaining,
                            remaining - 1,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                {
                    return StatusCode::SERVICE_UNAVAILABLE.into_response();
                }
            }
            match request.uri().path() {
                "/health" => StatusCode::OK.into_response(),
                "/v1/models" => Json(models_of("served")).into_response(),
                _ => StatusCode::NOT_FOUND.into_response(),
            }
        }
    });
    let mut engine_task = JoinSet::new();
    engine_task.spawn(async move {
        let _ = axum::serve(listener, routes).await;
    });

    let timing = StartTiming {
        timeout_secs: 5,
        delay_secs: 0,
        check_interval_secs: 30,
    };
    let (store, jobs) = host_stating(
        true,
        ENDED_RUN_KEPT,
        (Config::DEFAULT_WORKER_OVERLOAD, timing),
    );
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&jobs));
    queue
        .submit_and_wait(found(&bare), Duration::from_secs(120))
        .await
        .expect("initial dual-protocol registration");
    let row = jobs
        .objects
        .told_row_under(&store, &url)
        .expect("registered row");
    assert_eq!(row.facts.http_version, HttpVersion::Http2);

    http1_only.store(true, Ordering::Release);
    fail_budget.store(2, Ordering::Release);
    assert!(jobs.owed.owe(&url, None));
    assert_eq!(jobs.owed.take_free(|_| false).len(), 1);
    let err = queue
        .submit_and_wait(found(&bare), Duration::from_secs(120))
        .await
        .expect_err("recovery registration must cancel on timeout after two transient failures");
    assert_eq!(
        jobs.objects
            .told_row_under(&store, &url)
            .expect("standing row")
            .facts
            .http_version,
        HttpVersion::Http2
    );
    assert_eq!(
        jobs.owed.take_free(|_| false).len(),
        1,
        "cancelled recovery registration must re-arm owed while discovery still owns the endpoint"
    );
    assert!(
        err.to_string().contains("Workflow timeout")
            && err.to_string().contains("its run was cancelled"),
        "expected cancelled workflow timeout error: {err}"
    );

    queue
        .submit_and_wait(found(&bare), Duration::from_secs(120))
        .await
        .expect("next pass recovery registration must succeed and update HTTP version");
    let updated = jobs
        .objects
        .told_row_under(&store, &url)
        .expect("updated row");
    assert_eq!(updated.facts.http_version, HttpVersion::Http11);
    assert!(
        jobs.owed.take_free(|_| false).is_empty(),
        "successful recovery registration must not re-arm owed"
    );

    fail_budget.store(2, Ordering::Release);
    assert!(jobs.owed.owe(&url, None));
    assert_eq!(jobs.owed.take_free(|_| false).len(), 1);
    let mut submit = JoinSet::new();
    submit.spawn({
        let queue = Arc::clone(&queue);
        let bare = bare.clone();
        async move {
            queue
                .submit_and_wait(found(&bare), Duration::from_secs(120))
                .await
        }
    });
    while fail_budget.load(Ordering::Acquire) == 2 {
        tokio::select! {
            () = tokio::time::sleep(Duration::from_millis(10)) => {}
            early = submit.join_next() => {
                panic!("recovery registration ended before attempt 1 hit /health: {early:?}");
            }
        }
    }
    let standing = jobs
        .objects
        .told_row_under(&store, &url)
        .expect("standing row before removal");
    assert!(
        jobs.objects
            .remove(&store, standing.id, standing.revision)
            .is_some(),
        "remove standing discovery row while recovery is in flight"
    );
    let err = submit
        .join_next()
        .await
        .expect("submit task")
        .expect("submit join")
        .expect_err("recovery registration must still time out and cancel");
    assert!(
        err.to_string().contains("its run was cancelled"),
        "expected cancelled workflow timeout error: {err}"
    );
    assert!(
        jobs.owed.take_free(|_| false).is_empty(),
        "cancelled recovery registration must not re-arm owed once discovery no longer owns the endpoint"
    );
}

#[tokio::test(start_paused = true)]
async fn a_superseded_discovery_id_is_removed_across_consecutive_recovery_timeouts() {
    use std::{
        fs,
        sync::atomic::{AtomicBool, Ordering},
    };

    use axum::{
        extract::Request,
        http::{StatusCode, Version},
        response::IntoResponse,
        Json, Router,
    };
    use serde_json::json;
    use smg_service_discovery::{start_service_discovery, DISCOVERY_ID_LABEL};
    use tempfile::TempDir;

    let fail_h1 = Arc::new(AtomicBool::new(false));
    let h1_hits = Arc::new(AtomicUsize::new(0));
    let fail = Arc::clone(&fail_h1);
    let hits = Arc::clone(&h1_hits);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let addr = listener.local_addr().expect("the port's address");
    let url = format!("http://{addr}");
    let bare = addr.to_string();
    let routes = Router::new().fallback(move |request: Request| {
        let fail = Arc::clone(&fail);
        let hits = Arc::clone(&hits);
        async move {
            if request.uri().path() == "/health" && request.version() != Version::HTTP_2 {
                hits.fetch_add(1, Relaxed);
                if fail.load(Ordering::Acquire) {
                    return StatusCode::SERVICE_UNAVAILABLE.into_response();
                }
            }
            match request.uri().path() {
                "/health" => StatusCode::OK.into_response(),
                "/v1/models" => Json(models_of("served")).into_response(),
                _ => StatusCode::NOT_FOUND.into_response(),
            }
        }
    });
    let mut tasks = JoinSet::new();
    tasks.spawn(async move {
        let _ = axum::serve(listener, routes).await;
    });

    let dir = TempDir::new().expect("manifest dir");
    let manifest_path = dir.path().join("workers.json");
    let publish = |id: &str| {
        let incoming = dir.path().join("incoming.json");
        let body = json!({
            "version": 1,
            "workers": [{ "id": id, "url": &bare }]
        })
        .to_string();
        fs::write(&incoming, body).expect("write manifest");
        fs::rename(&incoming, &manifest_path).expect("rename manifest");
    };
    publish("pod-1:8000");

    let timing = StartTiming {
        timeout_secs: 5,
        delay_secs: 0,
        check_interval_secs: 30,
    };
    let manifest = DiscoveryConfig::File(FileDiscoveryConfig {
        path: manifest_path.clone(),
        check_interval_secs: 1,
    });
    let settings = DiscoverySettings::new(manifest, None, None)
        .expect("settings")
        .starting_by(timing);
    let (store, objects, writer) = door(true);
    let lease = ElectionSettings {
        duration: Duration::from_secs(60),
        renew_deadline: Duration::from_secs(30),
        ..ElectionSettings::default()
    };
    let elector = Elector::alone("controller", lease).expect("an elector");
    let (_entries, entered) = watch::channel(0);
    let discovery = Discovery::registering(
        &settings,
        &objects,
        writer,
        elector.fence(),
        Config::DEFAULT_WORKER_OVERLOAD,
        (&store, entered),
    )
    .expect("discovery");
    let reconciler = start_service_discovery(settings.runtime().clone(), discovery.host.clone())
        .await
        .expect("start file discovery");

    let mut pod1 = None;
    for _ in 0..200 {
        if let Some(row) = objects.told_row_under(&store, &url) {
            pod1 = Some(row);
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let pod1 = pod1.expect("pod-1 must register initially");
    assert_eq!(
        pod1.facts
            .labels
            .get(DISCOVERY_ID_LABEL)
            .map(String::as_str),
        Some("pod-1:8000")
    );
    assert_eq!(pod1.facts.http_version, HttpVersion::Http2);

    fail_h1.store(true, Ordering::Release);
    let hits_before = h1_hits.load(Relaxed);
    assert!(discovery.host.owed().owe(&url, None));
    let mut started_retry = false;
    for _ in 0..200 {
        if h1_hits.load(Relaxed) > hits_before {
            started_retry = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(started_retry, "recovery pass must start probing pod-1");

    publish("pod-2:8000");

    let mut removed = false;
    for _ in 0..1800 {
        if objects.told_row_under(&store, &url).is_none() {
            removed = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(
        removed,
        "superseded pod-1 row must be removed after UID change across consecutive timeouts"
    );

    let hits_after_removal = h1_hits.load(Relaxed);
    let mut pod2_timed_out = false;
    for _ in 0..800 {
        if h1_hits.load(Relaxed) >= hits_after_removal + 3 {
            pod2_timed_out = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(
        pod2_timed_out,
        "pod-2 must keep retrying after pod-1 is removed"
    );
    assert!(
        objects.told_row_under(&store, &url).is_none(),
        "no superseded row may stand while pod-2 times out"
    );

    fail_h1.store(false, Ordering::Release);
    let mut pod2 = None;
    for _ in 0..600 {
        if let Some(row) = objects.told_row_under(&store, &url) {
            pod2 = Some(row);
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let pod2 = pod2.expect("pod-2 must register once healthy");
    assert_eq!(
        pod2.facts
            .labels
            .get(DISCOVERY_ID_LABEL)
            .map(String::as_str),
        Some("pod-2:8000")
    );
    assert_ne!(pod2.id, pod1.id, "replacement pod must get a new row id");

    reconciler.abort();
    tasks.abort_all();
}

#[tokio::test]
async fn a_transient_discovery_id_change_preserves_a_recovery_refresh_across_a_b_a() {
    use std::{
        fs,
        sync::atomic::{AtomicBool, Ordering},
    };

    use async_trait::async_trait;
    use axum::{
        extract::Request,
        http::{StatusCode, Version},
        response::IntoResponse,
        Json, Router,
    };
    use serde_json::json;
    use smg_service_discovery::{
        start_service_discovery,
        testing::{Queued, RecordedJobs},
        DiscoveryHost, DISCOVERY_ID_LABEL,
    };
    use smg_worker::{
        identity::{basic::Worker, endpoint::EndpointKey},
        jobs::WorkerJobs,
        registry::{WorkerId, WorkerOrigin},
    };
    use tempfile::TempDir;
    use tokio::sync::Notify;

    use super::super::host::Host;

    struct NotifyingJobs {
        recorded: Arc<RecordedJobs>,
        submitted: Arc<Notify>,
    }

    #[async_trait]
    impl WorkerJobs for NotifyingJobs {
        async fn remove_workers_at(
            &self,
            url: String,
            guards: Vec<(WorkerId, u64)>,
            asker: WorkerJobAsker,
        ) -> Result<(), String> {
            let out = self.recorded.remove_workers_at(url, guards, asker).await;
            self.submitted.notify_waiters();
            out
        }

        async fn refresh_worker_labels(
            &self,
            url: String,
            asker: WorkerJobAsker,
        ) -> Result<bool, String> {
            self.recorded.refresh_worker_labels(url, asker).await
        }

        async fn add_worker(
            &self,
            spec: WorkerSpec,
            mode: WorkerRegistrationMode,
            asker: WorkerJobAsker,
        ) -> Result<bool, String> {
            let out = self.recorded.add_worker(spec, mode, asker).await;
            self.submitted.notify_waiters();
            out
        }

        async fn add_worker_with_pool_tls_digest(
            &self,
            spec: WorkerSpec,
            mode: WorkerRegistrationMode,
            asker: WorkerJobAsker,
            expected_pool_tls_digest: Option<[u8; 32]>,
        ) -> Result<bool, String> {
            let out = self
                .recorded
                .add_worker_with_pool_tls_digest(spec, mode, asker, expected_pool_tls_digest)
                .await;
            self.submitted.notify_waiters();
            out
        }

        fn job_in_flight(&self, url: &str) -> bool {
            self.recorded.job_in_flight(url)
        }
    }

    struct ObservingHost {
        inner: Arc<Host>,
        jobs: Arc<NotifyingJobs>,
    }

    impl DiscoveryHost for ObservingHost {
        fn workers(&self) -> Vec<(WorkerId, Arc<dyn Worker>)> {
            self.inner.workers()
        }

        fn origin_of(&self, worker_id: &WorkerId) -> Option<WorkerOrigin> {
            self.inner.origin_of(worker_id)
        }

        fn stamp(&self, spec: &mut WorkerSpec) {
            self.inner.stamp(spec);
        }

        fn jobs(&self) -> Option<Arc<dyn WorkerJobs>> {
            Some(Arc::clone(&self.jobs) as Arc<dyn WorkerJobs>)
        }

        fn take_refresh(&self, endpoint: &EndpointKey, discovery_id: &str) -> bool {
            self.inner.take_refresh(endpoint, discovery_id)
        }
    }

    let http1_only = Arc::new(AtomicBool::new(false));
    let mode_flag = Arc::clone(&http1_only);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let addr = listener.local_addr().expect("the port's address");
    let url = format!("http://{addr}");
    let bare = addr.to_string();
    let routes = Router::new().fallback(move |request: Request| {
        let mode_flag = Arc::clone(&mode_flag);
        async move {
            if mode_flag.load(Ordering::Acquire) && request.version() == Version::HTTP_2 {
                return StatusCode::HTTP_VERSION_NOT_SUPPORTED.into_response();
            }
            match request.uri().path() {
                "/health" => StatusCode::OK.into_response(),
                "/v1/models" => Json(models_of("served")).into_response(),
                _ => StatusCode::NOT_FOUND.into_response(),
            }
        }
    });
    let mut tasks = JoinSet::new();
    tasks.spawn(async move {
        let _ = axum::serve(listener, routes).await;
    });

    let dir = TempDir::new().expect("manifest dir");
    let manifest_path = dir.path().join("workers.json");
    let publish = |id: &str| {
        let incoming = dir.path().join("incoming.json");
        let body = json!({
            "version": 1,
            "workers": [{ "id": id, "url": &bare }]
        })
        .to_string();
        fs::write(&incoming, body).expect("write manifest");
        fs::rename(&incoming, &manifest_path).expect("rename manifest");
    };
    publish("pod-a:8000");

    let one_pass = DiscoverySettings::new(
        DiscoveryConfig::File(FileDiscoveryConfig {
            path: manifest_path.clone(),
            check_interval_secs: 60,
        }),
        None,
        None,
    )
    .expect("one-pass settings");
    let polling = DiscoverySettings::new(
        DiscoveryConfig::File(FileDiscoveryConfig {
            path: manifest_path.clone(),
            check_interval_secs: 1,
        }),
        None,
        None,
    )
    .expect("polling settings");
    let (store, objects, writer) = door(true);
    let lease = ElectionSettings {
        duration: Duration::from_secs(60),
        renew_deadline: Duration::from_secs(30),
        ..ElectionSettings::default()
    };
    let elector = Elector::alone("controller", lease).expect("an elector");
    let (_entries, entered) = watch::channel(0);
    let discovery = Discovery::registering(
        &one_pass,
        &objects,
        writer,
        elector.fence(),
        Config::DEFAULT_WORKER_OVERLOAD,
        (&store, entered),
    )
    .expect("discovery");
    let queue = discovery.queue().expect("discovery queue");

    let pass_init = start_service_discovery(one_pass.runtime().clone(), discovery.host.clone())
        .await
        .expect("start initial pass");
    let mut pod_a = None;
    for _ in 0..200 {
        if let Some(row) = objects.told_row_under(&store, &url) {
            pod_a = Some(row);
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let pod_a = pod_a.expect("pod-a must register initially");
    assert_eq!(
        pod_a
            .facts
            .labels
            .get(DISCOVERY_ID_LABEL)
            .map(String::as_str),
        Some("pod-a:8000")
    );
    assert_eq!(pod_a.facts.http_version, HttpVersion::Http2);
    pass_init.abort();
    let _ = pass_init.await;

    http1_only.store(true, Ordering::Release);
    assert!(queue
        .refresh_worker_labels(url.clone(), WorkerJobAsker::Health)
        .await
        .expect("queue refresh"));
    for _ in 0..200 {
        if !queue.job_in_flight(&url) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(
        !queue.job_in_flight(&url),
        "refresh job must finish arming owed"
    );

    publish("pod-b:8000");
    let recorded = Arc::new(RecordedJobs::default());
    let submitted = Arc::new(Notify::new());
    let observing = Arc::new(ObservingHost {
        inner: discovery.host.clone(),
        jobs: Arc::new(NotifyingJobs {
            recorded: Arc::clone(&recorded),
            submitted: Arc::clone(&submitted),
        }),
    });
    let pass_b = start_service_discovery(one_pass.runtime().clone(), observing)
        .await
        .expect("start transient pod-b pass");
    let saw_b = tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let notified = submitted.notified();
            tokio::pin!(notified);
            let queued = recorded.queued();
            if matches!(
                queued.as_slice(),
                [Queued::Remove { url: rem, .. }, Queued::Add { spec, .. }]
                    if rem == &bare
                        && spec.labels.get(DISCOVERY_ID_LABEL).map(String::as_str)
                            == Some("pod-b:8000")
            ) {
                break;
            }
            notified.await;
        }
    })
    .await;
    assert!(
        saw_b.is_ok(),
        "transient B pass must submit removal of A and add of B: {:?}",
        recorded.queued()
    );
    pass_b.abort();
    let _ = pass_b.await;

    let still_a = objects
        .told_row_under(&store, &url)
        .expect("pod-a row must remain stored until reverting pass");
    assert_eq!(still_a.id, pod_a.id);
    assert_eq!(
        still_a
            .facts
            .labels
            .get(DISCOVERY_ID_LABEL)
            .map(String::as_str),
        Some("pod-a:8000")
    );
    assert_eq!(still_a.facts.http_version, HttpVersion::Http2);
    assert_ne!(still_a.status, WorkerStatus::Draining);

    publish("pod-a:8000");
    let pass_a = start_service_discovery(polling.runtime().clone(), discovery.host.clone())
        .await
        .expect("start recovery pod-a pass");
    let mut refreshed = None;
    for _ in 0..300 {
        if let Some(row) = objects.told_row_under(&store, &url) {
            let id = row.facts.labels.get(DISCOVERY_ID_LABEL).map(String::as_str);
            if id == Some("pod-a:8000") && row.facts.http_version == HttpVersion::Http11 {
                refreshed = Some(row);
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let final_row = objects.told_row_under(&store, &url);
    let refreshed = refreshed.unwrap_or_else(|| {
        panic!(
            "transient A -> B -> A manifest flip must not drop A's HTTP/1.1 recovery refresh; final row: {:?}",
            final_row.map(|r| (r.facts.labels.get(DISCOVERY_ID_LABEL).cloned(), r.facts.http_version))
        )
    });
    assert_eq!(
        refreshed.id, pod_a.id,
        "reverting pass must refresh A in place via preserved owed mark"
    );

    pass_a.abort();
    let _ = pass_a.await;
    tasks.abort_all();
}

#[tokio::test(start_paused = true)]
async fn a_removed_worker_retires_its_owed_mark_after_b_fails_and_disappears_while_failed_removal_preserves_it(
) {
    use std::{
        fs,
        sync::atomic::{AtomicBool, Ordering},
    };

    use axum::{
        extract::Request,
        http::{StatusCode, Version},
        response::IntoResponse,
        Json, Router,
    };
    use serde_json::json;
    use smg_service_discovery::{start_service_discovery, DISCOVERY_ID_LABEL};
    use tempfile::TempDir;

    let http1_only = Arc::new(AtomicBool::new(false));
    let fail_all = Arc::new(AtomicBool::new(false));
    let fail_hits = Arc::new(AtomicUsize::new(0));
    let mode_flag = Arc::clone(&http1_only);
    let fail_flag = Arc::clone(&fail_all);
    let hits = Arc::clone(&fail_hits);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let addr = listener.local_addr().expect("the port's address");
    let url = format!("http://{addr}");
    let bare = addr.to_string();
    let routes = Router::new().fallback(move |request: Request| {
        let mode_flag = Arc::clone(&mode_flag);
        let fail_flag = Arc::clone(&fail_flag);
        let hits = Arc::clone(&hits);
        async move {
            if fail_flag.load(Ordering::Acquire) {
                hits.fetch_add(1, Relaxed);
                return StatusCode::SERVICE_UNAVAILABLE.into_response();
            }
            if mode_flag.load(Ordering::Acquire) && request.version() == Version::HTTP_2 {
                return StatusCode::HTTP_VERSION_NOT_SUPPORTED.into_response();
            }
            match request.uri().path() {
                "/health" => StatusCode::OK.into_response(),
                "/v1/models" => Json(models_of("served")).into_response(),
                _ => StatusCode::NOT_FOUND.into_response(),
            }
        }
    });
    let mut tasks = JoinSet::new();
    tasks.spawn(async move {
        let _ = axum::serve(listener, routes).await;
    });

    let dir = TempDir::new().expect("manifest dir");
    let manifest_path = dir.path().join("workers.json");
    let publish = |id: Option<&str>| {
        let incoming = dir.path().join("incoming.json");
        let body = match id {
            Some(id) => json!({ "version": 1, "workers": [{ "id": id, "url": &bare }] }),
            None => json!({ "version": 1, "workers": [] }),
        }
        .to_string();
        fs::write(&incoming, body).expect("write manifest");
        fs::rename(&incoming, &manifest_path).expect("rename manifest");
    };
    publish(Some("pod-a:8000"));

    let timing = StartTiming {
        timeout_secs: 2,
        delay_secs: 0,
        check_interval_secs: 1,
    };
    let settings = DiscoverySettings::new(
        DiscoveryConfig::File(FileDiscoveryConfig {
            path: manifest_path.clone(),
            check_interval_secs: 1,
        }),
        None,
        None,
    )
    .expect("settings")
    .starting_by(timing);

    let (store, log, _) = journaled_from(&LeasePlace::Process, 0);
    MemoryStore::set_term(store.as_ref(), TERM);
    let objects = WorkerObjects::stating(
        Arc::clone(&store),
        Config::DEFAULT_WORKER_OVERLOAD,
        FoundDial::default(),
    )
    .holder();
    let calls = MembershipCalls::based(Arc::clone(&store), log, 0, Arc::clone(&objects));
    let leads = Arc::new(AtomicBool::new(true));
    let leading_flag = Arc::clone(&leads);
    let writer: Arc<dyn MembershipWriter> = Arc::new(ReplicaMembershipWriter::new(
        Arc::new(calls),
        Principal::replica("controller-a"),
        move || {
            if leading_flag.load(Ordering::Acquire) {
                Ok(TERM)
            } else {
                Err(Status::failed_precondition("this replica does not lead"))
            }
        },
    ));
    let lease = ElectionSettings {
        duration: Duration::from_secs(60),
        renew_deadline: Duration::from_secs(30),
        ..ElectionSettings::default()
    };
    let elector = Elector::alone("controller", lease).expect("an elector");
    let (_entries, entered) = watch::channel(0);
    let discovery = Discovery::registering(
        &settings,
        &objects,
        writer,
        elector.fence(),
        Config::DEFAULT_WORKER_OVERLOAD,
        (&store, entered),
    )
    .expect("discovery");
    let queue = discovery.queue().expect("discovery queue");

    let pass_init = start_service_discovery(settings.runtime().clone(), discovery.host.clone())
        .await
        .expect("start initial pass");
    let mut pod_a = None;
    for _ in 0..200 {
        if let Some(row) = objects.told_row_under(&store, &url) {
            pod_a = Some(row);
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let pod_a = pod_a.expect("pod-a must register initially");
    assert_eq!(
        pod_a
            .facts
            .labels
            .get(DISCOVERY_ID_LABEL)
            .map(String::as_str),
        Some("pod-a:8000")
    );
    assert_eq!(pod_a.facts.http_version, HttpVersion::Http2);
    pass_init.abort();
    let _ = pass_init.await;

    http1_only.store(true, Ordering::Release);
    assert!(queue
        .refresh_worker_labels(url.clone(), WorkerJobAsker::Health)
        .await
        .expect("queue refresh"));
    for _ in 0..200 {
        if !queue.job_in_flight(&url) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(!queue.job_in_flight(&url));

    leads.store(false, Ordering::Release);
    let reg_id = objects.object(pod_a.id).expect("pod-a object id");
    let rev = objects.registry().get(&reg_id).expect("worker").revision();
    queue
        .remove_workers_at(bare.clone(), vec![(reg_id, rev)], WorkerJobAsker::Discovery)
        .await
        .expect("queue failing removal");
    for _ in 0..200 {
        if !queue.job_in_flight(&bare) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(!queue.job_in_flight(&bare));
    assert!(
        objects.told_row_under(&store, &url).is_some(),
        "failed removal must leave pod-a stored"
    );

    leads.store(true, Ordering::Release);
    let pass_recover = start_service_discovery(settings.runtime().clone(), discovery.host.clone())
        .await
        .expect("start recovery pass after failed removal");
    let mut refreshed = None;
    for _ in 0..300 {
        if let Some(row) = objects.told_row_under(&store, &url) {
            if row.facts.http_version == HttpVersion::Http11 {
                refreshed = Some(row);
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let refreshed = refreshed.expect("failed removal must preserve owed mark for A's recovery");
    assert_eq!(refreshed.id, pod_a.id);
    pass_recover.abort();
    let _ = pass_recover.await;

    assert!(queue
        .refresh_worker_labels(url.clone(), WorkerJobAsker::Health)
        .await
        .expect("queue second refresh"));
    for _ in 0..200 {
        if !queue.job_in_flight(&url) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(!queue.job_in_flight(&url));

    fail_all.store(true, Ordering::Release);
    publish(Some("pod-b:8000"));
    let reconciler = start_service_discovery(settings.runtime().clone(), discovery.host.clone())
        .await
        .expect("start churn reconciler");
    let mut removed = false;
    for _ in 0..400 {
        if objects.told_row_under(&store, &url).is_none() && fail_hits.load(Relaxed) > 0 {
            removed = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(
        removed,
        "pod-a must be removed and pod-b must attempt registration"
    );

    publish(None);
    for _ in 0..400 {
        if !queue.job_in_flight(&bare) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(!queue.job_in_flight(&bare));
    tokio::time::sleep(Duration::from_secs(2)).await;
    reconciler.abort();
    let _ = reconciler.await;

    assert!(objects.told_row_under(&store, &url).is_none());
    assert!(
        discovery.host.owed().take_free(|_| false).is_empty(),
        "owed mark must be retired once A's last row is removed and B fails and disappears"
    );
    tasks.abort_all();
}

#[tokio::test(start_paused = true)]
async fn removal_completion_retires_only_the_removed_endpoint_and_keeps_unrelated_marks_for_discovery_passes(
) {
    use std::collections::{BTreeMap, HashMap};

    use smg_service_discovery::DISCOVERY_ID_LABEL;
    use smg_worker::identity::endpoint::Endpoint;

    use crate::worker_host::DISCOVERY;

    let bare = "worker-a:8000";
    let other = "http://other-worker:8000";
    let key_other = Endpoint::parse_with_rank(other).expect("other").0.key();

    for url in ["http://worker-a:8000", "http://worker-a:8000/"] {
        let (store, jobs, queue) = queue(true);
        let maker = Registrant::provider(DISCOVERY, url).expect("discovery registrant");
        let rank = |rank: u16| WorkerFacts {
            key: rank_url(url, rank as usize),
            engine: url.to_owned(),
            models: vec!["served".to_owned()],
            dp_rank: rank,
            dp_size: 2,
            drain_settle_secs: Some(0),
            labels: BTreeMap::from([(DISCOVERY_ID_LABEL.to_owned(), "pod-a".to_owned())]),
            ..WorkerFacts::default()
        };
        let row0 = jobs
            .objects
            .upsert(&store, rank(0), maker.clone())
            .expect("rank 0");
        let row1 = jobs.objects.upsert(&store, rank(1), maker).expect("rank 1");

        assert!(jobs.owed.owe(url, Some("pod-a")));
        assert!(jobs.owed.owe(other, Some("pod-other")));

        let key_a = Endpoint::parse_with_rank(url).expect("url").0.key();

        let id0 = jobs.objects.object(row0.id()).expect("rank 0 object");
        let rev0 = jobs.registry.get(&id0).expect("rank 0 worker").revision();
        queue
            .submit_and_wait(
                WorkerJob::Remove {
                    url: bare.to_owned(),
                    expected_revisions: Some(HashMap::from([(
                        id0.as_str().to_owned(),
                        Some(rev0),
                    )])),
                    asker: WorkerJobAsker::Discovery,
                },
                WAIT,
            )
            .await
            .expect("remove rank 0");

        assert!(jobs.objects.object(row0.id()).is_none());
        assert!(jobs.objects.object(row1.id()).is_some());
        assert!(
            jobs.owed.take_free(|_| true).is_empty(),
            "{url}: held probe must not drop marks"
        );
        let remaining_after_rank0 = jobs.owed.take_free(|_| false);
        assert!(
            remaining_after_rank0.contains(&key_a),
            "{url}: partial rank removal must preserve owed mark while rank 1 still stands"
        );
        assert!(
            remaining_after_rank0.contains(&key_other),
            "{url}: completion-time cleanup must not sweep unrelated endpoints during partial removal"
        );

        assert!(jobs.owed.owe(url, Some("pod-a")));
        assert!(jobs.owed.owe(other, Some("pod-other")));

        let id1 = jobs.objects.object(row1.id()).expect("rank 1 object");
        let rev1 = jobs.registry.get(&id1).expect("rank 1 worker").revision();
        queue
            .submit_and_wait(
                WorkerJob::Remove {
                    url: bare.to_owned(),
                    expected_revisions: Some(HashMap::from([(
                        id1.as_str().to_owned(),
                        Some(rev1),
                    )])),
                    asker: WorkerJobAsker::Discovery,
                },
                WAIT,
            )
            .await
            .expect("remove rank 1");

        assert!(jobs.objects.object(row1.id()).is_none());
        let remaining_after_rank1 = jobs.owed.take_free(|_| false);
        assert!(
            !remaining_after_rank1.contains(&key_a),
            "{url}: removing the last rank must retire the removed endpoint's mark on completion"
        );
        assert!(
            remaining_after_rank1.contains(&key_other),
            "{url}: completion-time cleanup must not sweep unrelated endpoints; full sweeps belong to passes"
        );

        assert!(jobs.owed.owe(other, Some("pod-other")));
        jobs.owed.retain_standing(&jobs.objects);
        assert!(
            jobs.owed.take_free(|_| false).is_empty(),
            "{url}: discovery pass full sweep must retire the unrelated stale mark"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn a_cancelled_recovery_does_not_rearm_owed_when_the_stored_row_id_changes_mid_flight() {
    use std::sync::atomic::Ordering;

    use axum::{
        extract::Request,
        http::{StatusCode, Version},
        response::IntoResponse,
        Json, Router,
    };
    use smg_service_discovery::DISCOVERY_ID_LABEL;

    let fail_budget = Arc::new(AtomicUsize::new(0));
    let budget = Arc::clone(&fail_budget);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let addr = listener.local_addr().expect("the port's address");
    let url = format!("http://{addr}");
    let bare = addr.to_string();
    let routes = Router::new().fallback(move |request: Request| {
        let budget = Arc::clone(&budget);
        async move {
            if request.uri().path() == "/health" && request.version() != Version::HTTP_2 {
                let remaining = budget.load(Ordering::Acquire);
                if remaining > 0
                    && budget
                        .compare_exchange(
                            remaining,
                            remaining - 1,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                {
                    return StatusCode::SERVICE_UNAVAILABLE.into_response();
                }
            }
            match request.uri().path() {
                "/health" => StatusCode::OK.into_response(),
                "/v1/models" => Json(models_of("served")).into_response(),
                _ => StatusCode::NOT_FOUND.into_response(),
            }
        }
    });
    let mut engine_task = JoinSet::new();
    engine_task.spawn(async move {
        let _ = axum::serve(listener, routes).await;
    });

    let timing = StartTiming {
        timeout_secs: 5,
        delay_secs: 0,
        check_interval_secs: 30,
    };
    let (store, jobs) = host_stating(
        true,
        ENDED_RUN_KEPT,
        (Config::DEFAULT_WORKER_OVERLOAD, timing),
    );
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&jobs));
    queue
        .submit_and_wait(found_with_id(&bare, "pod-1:8000"), Duration::from_secs(120))
        .await
        .expect("initial pod-1 registration");

    fail_budget.store(2, Ordering::Release);
    assert!(jobs.owed.owe(&url, None));
    assert_eq!(jobs.owed.take_free(|_| false).len(), 1);
    let mut submit = JoinSet::new();
    submit.spawn({
        let queue = Arc::clone(&queue);
        let bare = bare.clone();
        async move {
            queue
                .submit_and_wait(found_with_id(&bare, "pod-1:8000"), Duration::from_secs(120))
                .await
        }
    });
    while fail_budget.load(Ordering::Acquire) == 2 {
        tokio::select! {
            () = tokio::time::sleep(Duration::from_millis(10)) => {}
            early = submit.join_next() => {
                panic!("recovery registration ended before attempt 1 hit /health: {early:?}");
            }
        }
    }

    let mut replacement = jobs
        .objects
        .told_row_under(&store, &url)
        .expect("standing pod-1 row");
    replacement
        .facts
        .labels
        .insert(DISCOVERY_ID_LABEL.to_owned(), "pod-2:8000".to_owned());
    assert!(
        jobs.objects
            .upsert(&store, replacement.facts, replacement.maker)
            .is_some(),
        "replace stored discovery row id while recovery is in flight"
    );
    assert_eq!(
        jobs.objects
            .told_row_under(&store, &url)
            .and_then(|row| row.facts.labels.get(DISCOVERY_ID_LABEL).cloned())
            .as_deref(),
        Some("pod-2:8000")
    );

    let err = submit
        .join_next()
        .await
        .expect("submit task")
        .expect("submit join")
        .expect_err("recovery registration must time out and cancel");
    assert!(
        err.to_string().contains("its run was cancelled"),
        "expected cancelled workflow timeout error: {err}"
    );
    assert!(
        jobs.owed.take_free(|_| false).is_empty(),
        "cancelled recovery must not re-arm owed when stored row holds a different discovery id"
    );
}

#[tokio::test]
async fn a_return_registration_for_another_discovery_id_is_refused_before_dialing_a_healthy_worker()
{
    use axum::{extract::Request, http::StatusCode, response::IntoResponse, Json, Router};
    use smg_service_discovery::DISCOVERY_ID_LABEL;

    let requests = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&requests);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let addr = listener.local_addr().expect("the port's address");
    let url = format!("http://{addr}");
    let bare = addr.to_string();
    let routes = Router::new().fallback(move |request: Request| {
        let seen = Arc::clone(&seen);
        async move {
            seen.fetch_add(1, Relaxed);
            match request.uri().path() {
                "/health" => StatusCode::OK.into_response(),
                "/v1/models" => Json(models_of("served")).into_response(),
                _ => StatusCode::NOT_FOUND.into_response(),
            }
        }
    });
    let mut engine_task = JoinSet::new();
    engine_task.spawn(async move {
        let _ = axum::serve(listener, routes).await;
    });

    let (store, jobs, queue) = queue(true);
    queue
        .submit_and_wait(found_with_id(&bare, "pod-1:8000"), WAIT)
        .await
        .expect("initial pod-1 registration");
    let pod1 = jobs
        .objects
        .told_row_under(&store, &url)
        .expect("standing pod-1 row");
    assert_eq!(
        pod1.facts
            .labels
            .get(DISCOVERY_ID_LABEL)
            .map(String::as_str),
        Some("pod-1:8000")
    );

    assert!(jobs.owed.owe(&url, None));
    assert_eq!(jobs.owed.take_free(|_| false).len(), 1);
    let requests_before = requests.load(Relaxed);

    let refused = queue
        .submit_and_wait(found_with_id(&bare, "pod-2:8000"), WAIT)
        .await;
    assert!(
        matches!(
            &refused,
            Err(JobOutcomeError::Failed(why)) if why.contains("another discovered instance")
        ),
        "mismatched discovery id behind a return must be refused: {refused:?}"
    );
    assert_eq!(
        requests.load(Relaxed),
        requests_before,
        "refused return registration must not dial the worker"
    );
    let standing = jobs
        .objects
        .told_row_under(&store, &url)
        .expect("pod-1 row must stay intact");
    assert_eq!(standing.id, pod1.id);
    assert_eq!(
        standing
            .facts
            .labels
            .get(DISCOVERY_ID_LABEL)
            .map(String::as_str),
        Some("pod-1:8000")
    );
    assert!(
        jobs.owed.take_free(|_| false).is_empty(),
        "refused mismatched return registration must not re-arm owed"
    );
}

#[tokio::test]
async fn a_slow_dual_protocol_health_and_read_do_not_share_confirm_engine_reads_timeout() {
    use std::sync::atomic::{AtomicBool, Ordering};

    use axum::{
        extract::Request,
        http::{StatusCode, Version},
        response::IntoResponse,
        Json, Router,
    };

    let slow = Arc::new(AtomicBool::new(false));
    let is_slow = Arc::clone(&slow);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let addr = listener.local_addr().expect("the port's address");
    let url = format!("http://{addr}");
    let bare = addr.to_string();
    let routes = Router::new().fallback(move |request: Request| {
        let is_slow = Arc::clone(&is_slow);
        async move {
            let slow_now = is_slow.load(Ordering::Acquire);
            match request.uri().path() {
                "/health" => {
                    if slow_now && request.version() != Version::HTTP_2 {
                        tokio::time::sleep(Duration::from_secs(10)).await;
                    }
                    StatusCode::OK.into_response()
                }
                "/v1/models" => {
                    if slow_now {
                        tokio::time::sleep(Duration::from_secs(1)).await;
                    }
                    Json(models_of("served")).into_response()
                }
                _ => StatusCode::NOT_FOUND.into_response(),
            }
        }
    });
    let mut engine_task = JoinSet::new();
    engine_task.spawn(async move {
        let _ = axum::serve(listener, routes).await;
    });

    let (store, jobs, queue) = queue(true);
    queue
        .submit_and_wait(found_with_health_timeout(&bare, 30), WAIT)
        .await
        .expect("initial registration");
    assert!(jobs.owed.owe(&url, None));
    assert_eq!(jobs.owed.take_free(|_| false).len(), 1);

    slow.store(true, Ordering::Release);
    queue
        .submit_and_wait(found_with_health_timeout(&bare, 30), WAIT)
        .await
        .expect(
            "10s HTTP/1.1 health check and 1s strict read must succeed within 30s health timeout",
        );
    let row = jobs
        .objects
        .told_row_under(&store, &url)
        .expect("standing row");
    assert_eq!(row.facts.http_version, HttpVersion::Http2);
}

#[tokio::test]
async fn a_dual_protocol_worker_restarting_as_http1_only_recovers_and_renegotiates() {
    use std::{
        sync::atomic::{AtomicU8, Ordering},
        time::Instant,
    };

    use axum::{
        extract::Request,
        http::{StatusCode, Version},
        response::IntoResponse,
        Json, Router,
    };

    use crate::service::controller::{replication::standby::Lag, workers::worker_objects::Prober};

    const DUAL: u8 = 0;
    const DOWN: u8 = 1;
    const HTTP1_ONLY: u8 = 2;

    let phase = Arc::new(AtomicU8::new(DUAL));
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let addr = listener.local_addr().expect("the port's address");
    let url = format!("http://{addr}");
    let bare = addr.to_string();
    let server_phase = Arc::clone(&phase);
    let mut engine_task = JoinSet::new();
    engine_task.spawn(async move {
        let routes = Router::new().fallback(move |request: Request| {
            let server_phase = Arc::clone(&server_phase);
            async move {
                let current = server_phase.load(Ordering::Acquire);
                if current == DOWN {
                    return StatusCode::SERVICE_UNAVAILABLE.into_response();
                }
                if current == HTTP1_ONLY && request.version() == Version::HTTP_2 {
                    return StatusCode::HTTP_VERSION_NOT_SUPPORTED.into_response();
                }
                match request.uri().path() {
                    "/health" => StatusCode::OK.into_response(),
                    "/v1/models" => Json(models_of("served")).into_response(),
                    _ => StatusCode::NOT_FOUND.into_response(),
                }
            }
        });
        let _ = axum::serve(listener, routes).await;
    });

    let (store, log, _) = journaled_from(&LeasePlace::Process, 0);
    let lease = ElectionSettings {
        duration: Duration::from_secs(60),
        renew_deadline: Duration::from_secs(30),
        ..ElectionSettings::default()
    };
    let mut elector = Elector::alone("controller-a", lease).expect("an elector");
    elector.tick(Instant::now()).expect("elector ticks");
    let term = elector.fence().term();
    MemoryStore::set_term(store.as_ref(), term);

    let workers = Arc::new(WorkerObjects::stating(
        Arc::clone(&store),
        Config::DEFAULT_WORKER_OVERLOAD,
        FoundDial::default(),
    ));
    let objects = workers.holder();
    let calls = MembershipCalls::based(Arc::clone(&store), log, 0, Arc::clone(&objects));
    let door: Arc<dyn MembershipWriter> = Arc::new(ReplicaMembershipWriter::new(
        Arc::new(calls),
        Principal::replica("controller-a"),
        move || Ok(term),
    ));
    let jobs = Jobs::swept(
        &objects,
        door,
        Config::DEFAULT_WORKER_OVERLOAD,
        StartTiming::default(),
        &ClientTls::default(),
        Arc::default(),
        ENDED_RUN_KEPT,
    )
    .expect("the two definitions");
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&jobs));
    let add_job = || {
        let mut spec = WorkerSpec::new(&bare);
        spec.health.check_interval_secs = Some(1);
        spec.health.failure_threshold = Some(1);
        spec.health.success_threshold = Some(1);
        WorkerJob::Add {
            spec: Box::new(spec),
            mode: WorkerRegistrationMode::Upsert,
            asker: WorkerJobAsker::Discovery,
            expected_pool_tls_digest: None,
        }
    };
    queue
        .submit_and_wait(add_job(), WAIT)
        .await
        .expect("dual-protocol registration");

    let row = objects
        .told_row_under(&store, &url)
        .expect("registered row");
    assert_eq!(row.status, WorkerStatus::Ready);
    assert_eq!(row.facts.http_version, HttpVersion::Http2);

    let (_heard, lag) = Lag::new(Duration::from_secs(1));
    let prober = Arc::new(
        Prober::new(Arc::clone(&workers), elector.fence(), lag)
            .asking(Arc::clone(&queue) as Arc<dyn smg_worker::jobs::WorkerJobs>),
    );
    let (role, led) = watch::channel(Some(term));
    let (stop, stopped) = watch::channel(false);
    let mut task = JoinSet::new();
    task.spawn({
        let prober = Arc::clone(&prober);
        async move { prober.run(stopped, led).await }
    });

    phase.store(DOWN, Ordering::Release);
    let deadline = Instant::now() + Duration::from_secs(5);
    while objects.told_row(&store, row.id).map(|row| row.status) != Some(WorkerStatus::NotReady)
        && Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert_eq!(
        objects.told_row(&store, row.id).map(|row| row.status),
        Some(WorkerStatus::NotReady),
        "worker must turn NotReady while down"
    );

    phase.store(HTTP1_ONLY, Ordering::Release);
    let deadline = Instant::now() + Duration::from_secs(5);
    while objects.told_row(&store, row.id).map(|row| row.status) != Some(WorkerStatus::Ready)
        && Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    let recovered = objects.told_row(&store, row.id).map(|row| row.status);
    assert_eq!(
        recovered,
        Some(WorkerStatus::Ready),
        "dual-protocol worker restarting as HTTP/1.1-only must return to Ready"
    );

    let deadline = Instant::now() + Duration::from_secs(5);
    let owed = loop {
        let taken = jobs.owed.take_free(|_| false);
        if !taken.is_empty() || Instant::now() >= deadline {
            break taken;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    };
    drop(role);
    stop.send_replace(true);
    let _ = task.join_next().await;

    assert!(!owed.is_empty(), "recovery must request re-registration");
    queue
        .submit_and_wait(add_job(), WAIT)
        .await
        .expect("re-registration after HTTP/1.1-only restart");
    let updated = objects.told_row(&store, row.id).expect("updated row");
    assert_eq!(updated.status, WorkerStatus::Ready);
    assert_eq!(updated.facts.http_version, HttpVersion::Http11);
    let object = jobs.registry.get_by_url(&url).expect("standing object");
    assert!(!object.http2(), "controller object must dial HTTP/1.1");
}

#[tokio::test]
async fn a_registrations_row_states_the_http_version_its_worker_answered() {
    use ConnectionMode::{Grpc, Http};

    let bare = |url: String| {
        let address = url.split_once("://").map(|(_, address)| address.to_owned());
        address.expect("a scheme")
    };
    let (both, _both_task) = http_engine("served").await;
    let (first_alone, _first_task) = http1_engine("served").await;
    let (grpc, _grpc_stop, _grpc_task) = grpc_engine("served").await;
    let (bare_both, _bare_both_task) = http_engine("served").await;
    let (bare_first, _bare_first_task) = http1_engine("served").await;
    let (bare_grpc, _bare_grpc_stop, _bare_grpc_task) = grpc_engine("served").await;
    let (bare_both, bare_first, bare_grpc) = (bare(bare_both), bare(bare_first), bare(bare_grpc));
    let (store, jobs, queue) = queue(true);

    let workers = [
        (&both, Http, HttpVersion::Http2),
        (&first_alone, Http, HttpVersion::Http11),
        (&grpc, Grpc, HttpVersion::Unknown),
        (&bare_grpc, Grpc, HttpVersion::Unknown),
        (&bare_both, Http, HttpVersion::Http2),
        (&bare_first, Http, HttpVersion::Http11),
    ];
    for (url, wire, answered) in workers {
        queue
            .submit_and_wait(found(url), WAIT)
            .await
            .expect("the registration");
        let http = format!("http://{url}");
        let stands_at = match url.contains("://") {
            true => url.clone(),
            false if jobs.registry.get_by_url(&http).is_some() => http,
            false => format!("grpc://{url}"),
        };
        let object = jobs.registry.get_by_url(&stands_at);
        let object = object.expect("the row's object");
        assert_eq!(object.connection_mode(), &wire, "{url}");
        assert!(!object.http2(), "{url}: dialed over HTTP/1.1 here");
        let row = jobs.objects.told_row_under(&store, &stands_at);
        let row = row.expect("the worker's row");
        assert_eq!(row.facts.models, ["served"], "{url}");
        assert_eq!(row.facts.http_version, answered, "{url}");
    }
}

#[tokio::test]
async fn a_registration_again_whose_engine_fails_an_info_call_leaves_the_standing_row() {
    use mock_worker::overrides::InfoAnswer;
    use smg_worker::health::circuit_breaker::{CircuitBreakerConfig, CircuitState};

    const RUNNING: usize = 3;

    let (url, _engine_stop, _engine) = grpc_engine("served").await;
    let (store, jobs, queue) = queue(true);
    queue
        .submit_and_wait(found(&url), WAIT)
        .await
        .expect("the registration");
    let stood = jobs.objects.read_row_under(&url).expect("the row");
    let object = jobs.registry.get_by_url(&url).expect("the object");
    let id = jobs.registry.get_id_by_url(&url);
    for _ in 0..RUNNING {
        object.increment_load();
    }
    for _ in 0..CircuitBreakerConfig::default().failure_threshold {
        object.record_circuit_breaker_outcome(false);
    }
    let mut events = jobs.registry.subscribe_events();
    let written = store.epoch();
    assert!(jobs.owed.owe(&url, None));
    assert_eq!(jobs.owed.take_free(|_| false).len(), 1, "one pass");

    let port = url.rsplit(':').next().and_then(|port| port.parse().ok());
    let engine = mock_worker::overrides::for_port(port.expect("the engine's port"));
    engine.set_model_info(InfoAnswer::Failing);
    let again = queue.submit_and_wait(found(&url), WAIT).await;
    let ended = matches!(
        &again,
        Err(JobOutcomeError::Failed(why))
            if why.contains(super::ROW_KEPT) && why.contains(super::UNREAD)
    );
    assert!(ended, "the job ends by the strict read: {again:?}");
    assert!(!jobs.owed.answer(&url), "the registration took the answer");
    let row = jobs.objects.read_row_under(&url).expect("the row stands");
    assert_eq!(
        (row.id, row.facts.incarnation, row.revision, row.status),
        (
            stood.id,
            stood.facts.incarnation,
            stood.revision,
            stood.status
        ),
        "the row as it stood"
    );
    assert_eq!(row.status, WorkerStatus::Ready);
    assert_eq!(
        (&row.facts.models, &row.facts.labels),
        (&stood.facts.models, &stood.facts.labels),
        "its model and its labels"
    );
    assert_eq!(store.epoch(), written, "nothing is written");
    let now = jobs.registry.get_by_url(&url).expect("the object stands");
    assert!(Arc::ptr_eq(&object, &now), "the object that stood");
    assert_eq!(jobs.registry.get_id_by_url(&url), id, "under its id");
    assert_eq!(
        (now.load(), now.circuit_breaker_state()),
        (RUNNING, CircuitState::Open),
        "its running count and its open breaker"
    );
    assert!(events.try_recv().is_err(), "the registry is told nothing");

    engine.set_model_info(InfoAnswer::Served);
    let again = queue.submit_and_wait(found(&url), WAIT).await;
    assert!(again.is_ok(), "the registration again: {again:?}");
    assert_eq!(store.epoch(), written, "the same facts write nothing");
}

#[tokio::test]
async fn an_engine_with_no_info_call_takes_a_changed_spec_and_keeps_its_row_behind_a_return() {
    use mock_worker::overrides::InfoAnswer;

    let (url, _engine_stop, _engine) = grpc_engine("served").await;
    let port = url.rsplit(':').next().and_then(|port| port.parse().ok());
    let engine = mock_worker::overrides::for_port(port.expect("the engine's port"));
    engine.set_model_info(InfoAnswer::Unimplemented);
    engine.set_server_info(InfoAnswer::Unimplemented);
    let (store, jobs, queue) = queue(true);
    queue
        .submit_and_wait(found(&url), WAIT)
        .await
        .expect("the registration");
    let stood = jobs.objects.read_row_under(&url).expect("the row");

    let mut spec = WorkerSpec::new(&url);
    spec.labels.insert("tier".to_owned(), "gold".to_owned());
    let changed = WorkerJob::Add {
        spec: Box::new(spec),
        mode: WorkerRegistrationMode::Upsert,
        asker: WorkerJobAsker::Discovery,
        expected_pool_tls_digest: None,
    };
    queue
        .submit_and_wait(changed, WAIT)
        .await
        .expect("the changed spec");
    let relabelled = jobs.objects.read_row_under(&url).expect("the row");
    let tier = relabelled.facts.labels.get("tier").map(String::as_str);
    assert_eq!(
        (relabelled.id, tier),
        (stood.id, Some("gold")),
        "the spec's label, in place"
    );
    let written = store.epoch();

    assert!(jobs.owed.owe(&url, None));
    assert_eq!(jobs.owed.take_free(|_| false).len(), 1, "one pass");
    let again = queue.submit_and_wait(found(&url), WAIT).await;
    let ended = matches!(
        &again,
        Err(JobOutcomeError::Failed(why))
            if why.contains(super::ROW_KEPT) && why.contains(super::UNREAD)
    );
    assert!(ended, "the job ends by the strict read: {again:?}");
    assert_eq!(store.epoch(), written, "nothing is written");
}

#[tokio::test]
async fn a_first_registration_whose_engine_fails_an_info_call_writes_no_row() {
    use mock_worker::overrides::InfoAnswer;

    let (url, _engine_stop, _engine) = grpc_engine("served").await;
    let port = url.rsplit(':').next().and_then(|port| port.parse().ok());
    let engine = mock_worker::overrides::for_port(port.expect("the engine's port"));
    engine.set_model_info(InfoAnswer::Failing);
    let (store, jobs, queue) = queue(true);
    let written = store.epoch();

    let first = queue.submit_and_wait(found(&url), WAIT).await;
    let ended = matches!(
        &first,
        Err(JobOutcomeError::Failed(why)) if why.contains(super::NO_ROW) && why.contains(super::UNREAD)
    );
    let row = jobs.objects.read_row_under(&url);
    let stated = row.map(|row| (row.status, row.facts.models, row.facts.labels.len()));
    assert!(
        ended && stated.is_none(),
        "a first registration over a failed info call: {first:?}; its row: {stated:?}"
    );
    assert_eq!(store.epoch(), written, "nothing is written");

    engine.set_model_info(InfoAnswer::Served);
    queue
        .submit_and_wait(found(&url), WAIT)
        .await
        .expect("the registration");
    let row = jobs.objects.read_row_under(&url).expect("the row");
    assert_eq!(row.facts.models, ["served"]);
}

#[tokio::test]
async fn a_first_registration_of_an_engine_with_no_model_info_stands_as_it_was_read() {
    use mock_worker::overrides::InfoAnswer;
    use smg_worker::UNKNOWN_MODEL_ID;

    let (bare, _bare_stop, _bare_engine) = grpc_engine("served").await;
    let (labelled, _labelled_stop, _labelled_engine) = grpc_engine("served").await;
    for url in [&bare, &labelled] {
        let port = url.rsplit(':').next().and_then(|port| port.parse().ok());
        let engine = mock_worker::overrides::for_port(port.expect("the engine's port"));
        engine.set_model_info(InfoAnswer::Unimplemented);
    }
    let (_store, jobs, queue) = queue(true);
    queue
        .submit_and_wait(found(&bare), WAIT)
        .await
        .expect("the registration");
    let mut spec = WorkerSpec::new(&labelled);
    spec.labels
        .insert("model_id".to_owned(), "stated".to_owned());
    let stated = WorkerJob::Add {
        spec: Box::new(spec),
        mode: WorkerRegistrationMode::Upsert,
        asker: WorkerJobAsker::Discovery,
        expected_pool_tls_digest: None,
    };
    queue
        .submit_and_wait(stated, WAIT)
        .await
        .expect("the registration of a stated model");
    let stands = |url: &str| {
        let row = jobs.objects.read_row_under(url).expect("the row");
        (row.status, row.facts.models)
    };
    let ready = |model: &str| (WorkerStatus::Ready, vec![model.to_owned()]);
    assert_eq!(stands(&bare), ready(UNKNOWN_MODEL_ID));
    assert_eq!(stands(&labelled), ready("stated"));
}

#[tokio::test]
async fn a_first_registration_that_read_its_model_leaves_a_failed_calls_gap_as_before() {
    use mock_worker::overrides::InfoAnswer;

    let (url, _engine_stop, _engine) = grpc_engine("served").await;
    let port = url.rsplit(':').next().and_then(|port| port.parse().ok());
    let engine = mock_worker::overrides::for_port(port.expect("the engine's port"));
    engine.set_server_info(InfoAnswer::Failing);
    let (_store, jobs, queue) = queue(true);
    queue
        .submit_and_wait(found(&url), WAIT)
        .await
        .expect("the registration");
    let row = jobs.objects.read_row_under(&url).expect("the row");
    assert_eq!(
        (row.status, row.facts.models),
        (WorkerStatus::Ready, vec!["served".to_owned()])
    );
    assert!(!row.facts.labels.is_empty(), "the model's labels");
}

#[tokio::test]
async fn a_changed_spec_whose_engine_fails_an_info_call_leaves_the_standing_row() {
    use mock_worker::overrides::InfoAnswer;

    let (url, _engine_stop, _engine) = grpc_engine("served").await;
    let port = url.rsplit(':').next().and_then(|port| port.parse().ok());
    let engine = mock_worker::overrides::for_port(port.expect("the engine's port"));
    let (store, jobs, queue) = queue(true);
    queue
        .submit_and_wait(found(&url), WAIT)
        .await
        .expect("the registration");
    let stood = jobs.objects.read_row_under(&url).expect("the row");
    let written = store.epoch();
    let changed = || {
        let mut spec = WorkerSpec::new(&url);
        spec.labels.insert("tier".to_owned(), "gold".to_owned());
        WorkerJob::Add {
            spec: Box::new(spec),
            mode: WorkerRegistrationMode::Upsert,
            asker: WorkerJobAsker::Discovery,
            expected_pool_tls_digest: None,
        }
    };

    engine.set_model_info(InfoAnswer::Failing);
    let again = queue.submit_and_wait(changed(), WAIT).await;
    let ended = matches!(
        &again,
        Err(JobOutcomeError::Failed(why)) if why.contains(super::ROW_KEPT) && why.contains(super::UNREAD)
    );
    let row = jobs.objects.read_row_under(&url);
    let stated = row.map(|row| (row.id == stood.id, row.facts.models, row.facts.labels.len()));
    assert!(
        ended && store.epoch() == written,
        "a changed spec over a failed info call: {again:?}; the same id, its models, its labels: {stated:?}"
    );

    engine.set_model_info(InfoAnswer::Served);
    queue
        .submit_and_wait(changed(), WAIT)
        .await
        .expect("the changed spec");
    let row = jobs.objects.read_row_under(&url).expect("the row");
    let tier = row.facts.labels.get("tier").map(String::as_str);
    assert_eq!(
        (row.id, row.facts.models, tier),
        (stood.id, stood.facts.models, Some("gold")),
        "the spec's label, in place"
    );
}

#[tokio::test]
async fn a_first_registration_over_http_tells_a_refused_route_from_one_not_offered() {
    use std::sync::atomic::AtomicU16;

    use axum::{extract::Request, http::StatusCode, response::IntoResponse, Json, Router};
    use smg_worker::worker::RuntimeType;

    async fn engine(describing: Arc<AtomicU16>) -> (String, JoinSet<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
        let addr = listener.local_addr().expect("the port's address");
        let routes = Router::new().fallback(move |request: Request| {
            let status = describing.load(Relaxed);
            async move {
                match (request.uri().path(), status) {
                    ("/health", _) => StatusCode::OK.into_response(),
                    ("/v1/models", 200) => Json(models_of("served")).into_response(),
                    (_, 200) => StatusCode::NOT_FOUND.into_response(),
                    (_, other) => StatusCode::from_u16(other)
                        .unwrap_or(StatusCode::NOT_FOUND)
                        .into_response(),
                }
            }
        });
        let mut task = JoinSet::new();
        task.spawn(async move {
            let _ = axum::serve(listener, routes).await;
        });
        (format!("http://{addr}"), task)
    }
    fn stated(url: &str) -> WorkerJob {
        let mut spec = WorkerSpec::new(url);
        spec.runtime_type = RuntimeType::Vllm;
        WorkerJob::Add {
            spec: Box::new(spec),
            mode: WorkerRegistrationMode::Upsert,
            asker: WorkerJobAsker::Discovery,
            expected_pool_tls_digest: None,
        }
    }

    let refused = Arc::new(AtomicU16::new(401));
    let (silent, _silent_task) = engine(Arc::new(AtomicU16::new(404))).await;
    let (guarded, _guarded_task) = engine(refused.clone()).await;
    let (store, jobs, queue) = queue(true);
    let stands = |url: &str| {
        let row = jobs.objects.read_row_under(url);
        row.map(|row| (row.status, row.facts.models, row.facts.labels.len()))
    };

    queue
        .submit_and_wait(stated(&silent), WAIT)
        .await
        .expect("the registration of an engine that offers no such route");
    let read = stands(&silent);
    let as_read = matches!(&read, Some((WorkerStatus::Ready, models, _)) if *models == ["unknown"]);
    assert!(
        as_read,
        "an engine that offers no describing route is written as it was read: {read:?}"
    );

    let written = store.epoch();
    let first = queue.submit_and_wait(stated(&guarded), WAIT).await;
    let ended = matches!(
        &first,
        Err(JobOutcomeError::Failed(why)) if why.contains(super::NO_ROW) && why.contains(super::UNREAD)
    );
    let row = stands(&guarded);
    assert!(
        ended && row.is_none(),
        "a first registration over refused routes: {first:?}; its row: {row:?}"
    );
    assert_eq!(store.epoch(), written, "nothing is written");

    refused.store(200, Relaxed);
    queue
        .submit_and_wait(stated(&guarded), WAIT)
        .await
        .expect("the registration");
    let row = jobs.objects.read_row_under(&guarded).expect("the row");
    assert_eq!(row.facts.models, ["served"]);
}

#[tokio::test]
async fn a_first_registration_whose_engine_hangs_on_a_route_ends_in_the_steps_sentence() {
    use std::sync::atomic::AtomicBool;

    use axum::{
        extract::Request,
        http::StatusCode,
        response::{IntoResponse, Response},
        Router,
    };
    use smg_worker::worker::RuntimeType;

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let addr = listener.local_addr().expect("the port's address");
    let hangs = Arc::new(AtomicBool::new(false));
    let routes = Router::new().fallback(move |request: Request| {
        let hangs = Arc::clone(&hangs);
        async move {
            match request.uri().path() {
                "/health" => StatusCode::OK.into_response(),
                // The line's read asks the list of models, then this path; from
                // here on the list is left unanswered.
                "/version" => {
                    hangs.store(true, Relaxed);
                    StatusCode::NOT_FOUND.into_response()
                }
                "/v1/models" if hangs.load(Relaxed) => std::future::pending::<Response>().await,
                "/v1/models" => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
                _ => StatusCode::NOT_FOUND.into_response(),
            }
        }
    });
    let mut engine = JoinSet::new();
    engine.spawn(async move {
        let _ = axum::serve(listener, routes).await;
    });
    let url = format!("http://{addr}");
    let mut spec = WorkerSpec::new(&url);
    spec.runtime_type = RuntimeType::Vllm;
    let found = WorkerJob::Add {
        spec: Box::new(spec),
        mode: WorkerRegistrationMode::Upsert,
        asker: WorkerJobAsker::Discovery,
        expected_pool_tls_digest: None,
    };
    let (store, jobs, queue) = queue(true);
    let written = store.epoch();

    // Three attempts of nine seconds each, a second apart.
    let first = queue.submit_and_wait(found, Duration::from_secs(60)).await;
    let ended = matches!(
        &first,
        Err(JobOutcomeError::Failed(why))
            if why.contains(super::NO_ROW) && why.contains(super::UNREAD) && why.contains("did not end")
    );
    let row = jobs.objects.read_row_under(&url);
    let row = row.map(|row| (row.status, row.facts.models, row.facts.labels.len()));
    assert!(
        ended && row.is_none(),
        "a first registration over a route that hangs: {first:?}; its row: {row:?}"
    );
    assert_eq!(store.epoch(), written, "nothing is written");
}

#[tokio::test]
async fn a_registration_asks_the_clients_its_rows_object_holds() {
    use smg_worker::worker::HttpPoolConfig;

    use super::{super::tests::Authority, clients};

    const URL: &str = "http://row:8000";
    fn jobs_over(
        objects: &Arc<Objects<Members>>,
        writer: Arc<dyn MembershipWriter>,
        dial: &ClientTls,
    ) -> Arc<Jobs> {
        let overload = Config::DEFAULT_WORKER_OVERLOAD;
        let timing = StartTiming::default();
        let owed = Arc::default();
        let jobs = Jobs::swept(
            objects,
            writer,
            overload,
            timing,
            dial,
            owed,
            ENDED_RUN_KEPT,
        );
        jobs.expect("the two definitions")
    }

    let (store, objects, writer) = door(true);
    let jobs = jobs_over(&objects, writer, &ClientTls::default());
    let own = objects.registration_clients(false, || panic!("the replica's own clients"));
    assert!(Arc::ptr_eq(&jobs.clients, &own));
    let stated = WorkerFacts {
        key: URL.to_string(),
        engine: URL.to_string(),
        incarnation: 1,
        models: vec!["m".to_string()],
        dp_size: 1,
        ..WorkerFacts::default()
    };
    let change = objects.upsert(&store, stated, Registrant::Control);
    assert!(change.is_some(), "the store took the row");
    let object = objects
        .registry()
        .get_by_url(URL)
        .expect("the row's object");
    let held = object.http_client_handle_if_initialized();
    let held = held.expect("a client from the row's lay");
    let asked = jobs.clients.get(&HttpPoolConfig::default(), false);
    assert!(Arc::ptr_eq(&held, &asked.expect("a client")));

    let authority = Authority::mint("engines");
    let dial = ClientTls::for_test(None, &[&authority.pem]);
    let found = Arc::new(clients(&dial));
    let handed = FoundDial {
        clients: Some(Arc::clone(&found)),
        ..FoundDial::default()
    };
    let (_store, objects, writer) = door_of(true, handed);
    let jobs = jobs_over(&objects, writer, &dial);
    assert!(Arc::ptr_eq(&jobs.clients, &found));

    let (_store, objects, writer) = door(true);
    let jobs = jobs_over(&objects, writer, &dial);
    let own = objects.registration_clients(false, || panic!("the replica's own clients"));
    assert!(!Arc::ptr_eq(&jobs.clients, &own));
}

#[tokio::test]
async fn a_registration_dials_through_the_connector_its_rows_object_dials_through() {
    use smg_worker::{connection::engine::EngineConnector, workflow::WorkflowHost};

    use super::super::tests::client::Lines;

    let jobs_over = |objects: &Arc<Objects<Members>>, writer| {
        let (overload, timing) = (Config::DEFAULT_WORKER_OVERLOAD, StartTiming::default());
        let dial = ClientTls::default();
        let owed = Arc::default();
        let jobs = Jobs::swept(
            objects,
            writer,
            overload,
            timing,
            &dial,
            owed,
            ENDED_RUN_KEPT,
        );
        jobs.expect("the two definitions")
    };

    let (_store, objects, writer) = door(true);
    let jobs = jobs_over(&objects, writer);
    let held = objects.registration_connector();
    assert_eq!(format!("{held:?}"), "GrpcConnector");
    assert!(Arc::ptr_eq(&jobs.engine_connector(), &held));

    let handed: Arc<dyn EngineConnector> = Arc::new(Lines);
    let (_store, objects, writer) = door_over(true, |store| {
        let overload = Config::DEFAULT_WORKER_OVERLOAD;
        let found = FoundDial::default();
        WorkerObjects::with_connector(store, Arc::clone(&handed), overload, found)
    });
    let jobs = jobs_over(&objects, writer);
    assert!(Arc::ptr_eq(&jobs.engine_connector(), &handed));
}

#[tokio::test]
async fn a_discovered_worker_row_takes_the_controllers_default_health_policy() {
    let (url, _engine_stop, _engine) = grpc_engine("served").await;
    let (store, jobs, queue) = queue(true);

    queue
        .submit_and_wait(found(&url), WAIT)
        .await
        .expect("the registration");

    let row = jobs
        .objects
        .told_row_under(&store, &url)
        .expect("the discovered row");
    assert_eq!(
        row.facts.health,
        HealthPolicy::default(),
        "discovered worker row health policy must match HealthPolicy::default()"
    );
    assert_eq!(jobs.settings.health_check_timeout_secs, 5);
    assert_eq!(jobs.settings.health.timeout_secs, 5);
}

#[tokio::test]
async fn an_owed_reregistration_downgrades_to_http11_while_the_caches_pooled_http2_client_stays_open(
) {
    use std::sync::atomic::{
        AtomicBool,
        Ordering::{AcqRel, Acquire, Release},
    };

    use axum::{extract::Request, http::StatusCode, response::IntoResponse, Json, Router};
    use smg_worker::worker::HttpPoolConfig;
    use tokio::{
        io::{copy_bidirectional, AsyncReadExt as _, AsyncWriteExt as _},
        net::TcpStream,
    };

    let h2_listener = TcpListener::bind("127.0.0.1:0").await.expect("h2 bind");
    let h2_addr = h2_listener.local_addr().expect("h2 addr");
    let front_listener = TcpListener::bind("127.0.0.1:0").await.expect("front bind");
    let front_addr = front_listener.local_addr().expect("front addr");
    let url = format!("http://{front_addr}");

    let accept_http2 = Arc::new(AtomicBool::new(true));
    let accepted_conns = Arc::new(AtomicUsize::new(0));
    let h2_rejects = Arc::new(AtomicUsize::new(0));
    let mut tasks = JoinSet::new();
    tasks.spawn(async move {
        let routes = Router::new().fallback(move |request: Request| async move {
            match request.uri().path() {
                "/health" => StatusCode::OK.into_response(),
                "/v1/models" => Json(models_of("served")).into_response(),
                _ => StatusCode::NOT_FOUND.into_response(),
            }
        });
        let _ = axum::serve(h2_listener, routes).await;
    });
    tasks.spawn({
        let accept_http2 = Arc::clone(&accept_http2);
        let accepted_conns = Arc::clone(&accepted_conns);
        let h2_rejects = Arc::clone(&h2_rejects);
        async move {
            let mut conns = JoinSet::new();
            while let Ok((mut client_stream, _)) = front_listener.accept().await {
                accepted_conns.fetch_add(1, AcqRel);
                let allow_h2 = accept_http2.load(Acquire);
                let h2_rejects = Arc::clone(&h2_rejects);
                conns.spawn(async move {
                    if allow_h2 {
                        if let Ok(mut upstream) = TcpStream::connect(h2_addr).await {
                            let _ = copy_bidirectional(&mut client_stream, &mut upstream).await;
                        }
                        return;
                    }
                    let mut head = Vec::new();
                    let mut chunk = [0_u8; 1024];
                    while head.len() < 4 {
                        match client_stream.read(&mut chunk).await {
                            Ok(n) if n > 0 => head.extend_from_slice(&chunk[..n]),
                            _ => return,
                        }
                    }
                    if head.starts_with(b"PRI ") {
                        h2_rejects.fetch_add(1, AcqRel);
                        let _ = client_stream
                            .write_all(
                                b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                            )
                            .await;
                    } else {
                        while !head.windows(4).any(|end| end == b"\r\n\r\n") {
                            match client_stream.read(&mut chunk).await {
                                Ok(n) if n > 0 => head.extend_from_slice(&chunk[..n]),
                                _ => return,
                            }
                        }
                        let head = String::from_utf8_lossy(&head);
                        let body = match head.split(' ').nth(1) {
                            Some("/health") => Some(String::new()),
                            Some("/v1/models") => Some(models_of("served").to_string()),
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
                        let _ = client_stream.write_all(answer.as_bytes()).await;
                    }
                    let _ = client_stream.shutdown().await;
                });
            }
        }
    });

    let (store, jobs, queue) = queue(true);
    queue
        .submit_and_wait(found(&url), WAIT)
        .await
        .expect("initial registration");
    let initial = jobs
        .objects
        .told_row_under(&store, &url)
        .expect("initial row");
    assert_eq!(initial.facts.http_version, HttpVersion::Http2);
    assert_eq!(initial.facts.models, ["served"]);

    let pooled_h2 = jobs
        .clients
        .get(&HttpPoolConfig::default(), true)
        .expect("shared pooled h2 client");
    let health_url = format!("{url}/health");
    let before = pooled_h2
        .get(&health_url)
        .send()
        .await
        .expect("pooled h2 before cutover");
    assert_eq!(before.status().as_u16(), 200);
    let _ = before.bytes().await;

    accept_http2.store(false, Release);

    let conns_before_reuse = accepted_conns.load(Acquire);
    let after = pooled_h2
        .get(&health_url)
        .send()
        .await
        .expect("pooled h2 connection stays open across cutover");
    assert_eq!(after.status().as_u16(), 200);
    let _ = after.bytes().await;
    assert_eq!(
        accepted_conns.load(Acquire),
        conns_before_reuse,
        "held pooled HTTP/2 client must reuse its established connection"
    );

    queue
        .submit_and_wait(
            WorkerJob::RefreshLabels {
                url: url.clone(),
                asker: WorkerJobAsker::Health,
            },
            WAIT,
        )
        .await
        .expect("refresh labels marks worker owed");
    assert_eq!(jobs.owed.take_free(|_| false).len(), 1);

    queue
        .submit_and_wait(found(&url), WAIT)
        .await
        .expect("owed re-registration");
    let conns_after_rereg = accepted_conns.load(Acquire);

    let downgraded = jobs
        .objects
        .told_row_under(&store, &url)
        .expect("re-registered row");
    assert_eq!(
        downgraded.facts.http_version,
        HttpVersion::Http11,
        "owed re-registration must downgrade to HTTP/1.1 even while the cache's pooled HTTP/2 client stays open"
    );
    assert!(
        h2_rejects.load(Acquire) >= 1,
        "owed re-registration must dial a fresh HTTP/2 connection instead of reusing the pooled stream"
    );
    assert_eq!(downgraded.facts.models, ["served"]);

    let still_open = pooled_h2
        .get(&health_url)
        .send()
        .await
        .expect("pooled h2 client remained open across owed re-registration");
    assert_eq!(still_open.status().as_u16(), 200);
    let _ = still_open.bytes().await;
    assert_eq!(
        accepted_conns.load(Acquire),
        conns_after_rereg,
        "pooled HTTP/2 client stayed open on its established connection"
    );

    tasks.abort_all();
}

#[tokio::test]
async fn bare_endpoint_ready_state_http_to_grpc_cutover_retires_old_http_row() {
    use std::sync::atomic::{
        AtomicBool,
        Ordering::{Acquire, Release},
    };

    use smg_service_discovery::{DiscoveryHost, DISCOVERY_ID_LABEL, DISCOVERY_PROVIDER_LABEL};
    use smg_worker::{identity::endpoint::Endpoint, jobs::WorkerJobs, worker::HttpPoolConfig};
    use tokio::{io::copy_bidirectional, net::TcpStream};

    use super::super::host::Host;
    use crate::engine::view::WireModes;

    let (http_backend, mut http_task) = http_engine("served").await;
    let http_addr = http_backend.trim_start_matches("http://").to_owned();
    let (grpc_backend, _grpc_stop, mut grpc_task) = grpc_engine("served").await;
    let grpc_addr = grpc_backend.trim_start_matches("grpc://").to_owned();

    let front = TcpListener::bind("127.0.0.1:0").await.expect("front bind");
    let front_addr = front.local_addr().expect("front addr");
    let bare = front_addr.to_string();
    let http_url = format!("http://{front_addr}");
    let grpc_url = format!("grpc://{front_addr}");

    let serve_grpc = Arc::new(AtomicBool::new(false));
    let mut proxy = JoinSet::new();
    proxy.spawn({
        let serve_grpc = Arc::clone(&serve_grpc);
        async move {
            let mut conns = JoinSet::new();
            while let Ok((mut client, _)) = front.accept().await {
                let target = if serve_grpc.load(Acquire) {
                    grpc_addr.clone()
                } else {
                    http_addr.clone()
                };
                conns.spawn(async move {
                    if let Ok(mut upstream) = TcpStream::connect(target).await {
                        let _ = copy_bidirectional(&mut client, &mut upstream).await;
                    }
                });
            }
        }
    });

    let (store, objects, writer) = door(true);
    let host = Host::new(Arc::clone(&objects), None);
    let jobs = Jobs::swept(
        &objects,
        writer,
        Config::DEFAULT_WORKER_OVERLOAD,
        StartTiming::default(),
        &ClientTls::default(),
        host.owed(),
        ENDED_RUN_KEPT,
    )
    .expect("the two definitions");
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&jobs));
    assert!(host.set_jobs(Arc::clone(&queue) as Arc<dyn WorkerJobs>));

    let bare_job = || {
        let mut spec = WorkerSpec::new(&bare);
        spec.labels
            .insert(DISCOVERY_PROVIDER_LABEL.to_owned(), "file".to_owned());
        spec.labels
            .insert(DISCOVERY_ID_LABEL.to_owned(), "pod-1".to_owned());
        WorkerJob::Add {
            spec: Box::new(spec),
            mode: WorkerRegistrationMode::Upsert,
            asker: WorkerJobAsker::Discovery,
            expected_pool_tls_digest: None,
        }
    };

    queue
        .submit_and_wait(bare_job(), WAIT)
        .await
        .expect("initial bare HTTP registration");
    let initial = objects
        .told_row_under(&store, &http_url)
        .expect("initial HTTP row");
    assert_eq!(initial.status, WorkerStatus::Ready);
    assert_eq!(initial.facts.http_version, HttpVersion::Http2);
    assert_eq!(objects.all_rows(&store).1.len(), 1);

    let pooled_http1 = jobs
        .clients
        .get(&HttpPoolConfig::default(), false)
        .expect("shared pooled http1 client");
    let health_url = format!("{http_url}/health");
    assert_eq!(
        pooled_http1
            .get(&health_url)
            .send()
            .await
            .expect("initial pooled HTTP/1.1 health")
            .status()
            .as_u16(),
        200
    );

    serve_grpc.store(true, Release);
    assert_eq!(
        pooled_http1
            .get(&health_url)
            .send()
            .await
            .expect("existing HTTP/1.1 connection stays healthy")
            .status()
            .as_u16(),
        200
    );
    assert_eq!(
        objects
            .told_row_under(&store, &http_url)
            .map(|row| row.status),
        Some(WorkerStatus::Ready),
        "HTTP row remains Ready before refresh"
    );

    queue
        .submit_and_wait(
            WorkerJob::RefreshLabels {
                url: http_url.clone(),
                asker: WorkerJobAsker::Health,
            },
            WAIT,
        )
        .await
        .expect("Ready-state refresh marks endpoint owed");
    let key = Endpoint::parse_with_rank(&bare).expect("bare key").0.key();
    assert!(
        host.take_refresh(&key, "pod-1"),
        "reconciler takes refresh mark for standing discovery id"
    );

    queue
        .submit_and_wait(bare_job(), WAIT)
        .await
        .expect("Ready-state HTTP -> gRPC cutover registration");

    let (_, rows) = objects.all_rows(&store);
    let urls: Vec<&str> = rows.iter().map(|row| row.facts.key.as_str()).collect();
    assert_eq!(
        urls,
        [grpc_url.as_str()],
        "HTTP -> gRPC cutover must retire the old HTTP row and leave only the gRPC row"
    );
    assert_eq!(rows[0].facts.wire_modes, WireModes::GRPC);
    assert_eq!(rows[0].status, WorkerStatus::Ready);
    assert!(
        objects.read_row_under(&http_url).is_none(),
        "old HTTP row must be removed from Objects"
    );
    assert!(
        jobs.registry.get_by_url(&http_url).is_none(),
        "old HTTP worker must be removed from registry"
    );
    assert!(
        jobs.registry.get_by_url(&grpc_url).is_some(),
        "new gRPC worker must stand in registry"
    );
    assert_eq!(jobs.registry.get_all().len(), 1);

    proxy.abort_all();
    http_task.abort_all();
    grpc_task.abort_all();
}
