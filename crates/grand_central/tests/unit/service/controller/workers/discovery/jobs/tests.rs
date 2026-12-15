use std::{
    sync::{
        atomic::{AtomicUsize, Ordering::Relaxed},
        Arc,
    },
    time::Duration,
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
                membership::{MembershipCalls, ReplicaMembershipWriter},
                worker_objects::{FoundDial, WorkerObjects},
            },
            Config,
        },
        elector::{ElectionSettings, Elector},
    },
    store::{HttpVersion, MemoryStore, Registrant, WorkerFacts, WorkerStatus},
};

const TERM: u64 = 3;
/// Past a removal's settle window, which is the worker crate's default.
const WAIT: Duration = Duration::from_secs(30);

/// A queue over a host as a controller builds it ([`host`]).
fn queue(leads: bool) -> (Arc<MemoryStore>, Arc<Jobs>, Arc<JobQueue<Jobs>>) {
    let (store, jobs) = host(leads, ENDED_RUN_KEPT);
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&jobs));
    (store, jobs, queue)
}

/// A host whose jobs write at the replica's own door, over a store that
/// stands in [`TERM`]. The door leads that term where `leads`, and refuses
/// as a replica that does not lead otherwise. An ended run's state stands
/// for `kept` ahead of its sweep. Its registrations run under the default
/// overload thresholds and the startup timing of a start that sets no
/// others.
fn host(leads: bool, kept: Duration) -> (Arc<MemoryStore>, Arc<Jobs>) {
    let stated = (Config::DEFAULT_WORKER_OVERLOAD, StartTiming::default());
    host_stating(leads, kept, stated)
}

/// [`host`] of a start that states `overload` and `timing`.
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

/// A store that stands in [`TERM`], the holder of its worker objects and
/// the replica's own door over both. The door leads that term where
/// `leads`, and refuses as a replica that does not lead otherwise.
fn door(
    leads: bool,
) -> (
    Arc<MemoryStore>,
    Arc<Objects<Members>>,
    Arc<dyn MembershipWriter>,
) {
    door_of(leads, FoundDial::default())
}

/// [`door`] over a holder whose start gave `found` for the workers its
/// discovery finds.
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

/// [`door`] over the holder `build` makes of the door's store.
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

/// The three numbers of a registration's startup timing, in seconds: its
/// timeout, its delay and its check interval.
fn timing_of(settings: &RegistrationSettings) -> (u64, u64, u64) {
    (
        settings.startup_timeout_secs,
        settings.startup_delay_secs,
        settings.startup_check_interval_secs,
    )
}

/// The registration a discovery pass asks for the worker at `url`.
fn found(url: &str) -> WorkerJob {
    WorkerJob::Add {
        spec: Box::new(WorkerSpec::new(url)),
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

/// A registration dials the worker and writes its row at the replica's own
/// door, made by the provider `discovery`. The replica's worker objects
/// hold the row when the job answers. A removal marks the row draining and
/// takes it out behind the worker's settle window.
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

/// The job dialed its worker and read its models, so the row it registers
/// is ready when the job answers, with its checks on and no probe run: a
/// worker takes traffic at its registration's end, as at a gateway. The
/// row's object is ready with it.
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

/// A listener that takes each caller's connection and closes it unanswered.
/// Beside its address: a read of how many connections it has taken, and
/// its task.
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

/// A registration that meets a row another maker holds at its address
/// ends ahead of its dial, with the store's sentence: the worker gets no
/// call of it, and the rows stay their maker's. The rows of a worker's
/// ranks hold its address the same. Where no row stands at the address,
/// and where the row there is the discovery's own, the job dials.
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

    // No row stands at the third address, and the fourth's row is the
    // discovery's own: each registration dials.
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

/// A source that lists an address with no scheme meets another maker's row
/// under either wire: the registration ends ahead of its dial.
#[tokio::test]
async fn a_bare_address_meets_another_makers_row_under_either_wire() {
    const ENDED: &str = "the registration ended ahead of its dial: the row was made by a control \
                         call: its maker alone changes it";
    use crate::engine::WireModes;
    let (store, jobs, queue) = queue(true);
    for (wire, wire_modes) in [("grpc", WireModes::GRPC), ("http", WireModes::HTTP)] {
        let (worker, dialed, _task) = silent_worker().await;
        let bare = worker.trim_start_matches("http://");
        let held = format!("{wire}://{bare}");
        let facts = WorkerFacts {
            key: held.clone(),
            engine: held.clone(),
            models: vec!["served".to_owned()],
            dp_size: 1,
            wire_modes,
            ..WorkerFacts::default()
        };
        let laid = jobs.objects.upsert(&store, facts, Registrant::Control);
        assert!(laid.is_some(), "a control call's row under {wire}");
        let before = (store.epoch(), jobs.objects.read_row_under(&held));
        assert!(before.1.is_some(), "{wire}: the call's row stands");

        let refused = queue.submit_and_wait(found(bare), WAIT).await;
        assert!(
            matches!(&refused, Err(JobOutcomeError::Failed(why)) if why == ENDED),
            "{wire}: {refused:?}"
        );
        assert_eq!(dialed(), 0, "{wire}: the worker was dialed");
        assert_eq!(
            (store.epoch(), jobs.objects.read_row_under(&held)),
            before,
            "{wire}: the store changed"
        );
    }
}

/// The door reads the term at the write. A job whose replica leads no more
/// by then fails with the door's refusal, and no row is written.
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

/// No asker of a controller sends an update: a queue that is sent one
/// answers that it runs none, and writes nothing. The probe loop sends a
/// labels refresh where a worker comes into service. The queue takes it
/// and writes nothing: it owes the address of a row this replica's
/// discovery made, and none where another maker's row stands or no row.
/// The registration that follows writes nothing where the engine reports
/// what the row states.
#[tokio::test]
async fn an_update_is_refused_and_a_labels_refresh_owes_a_found_workers_address() {
    const URL: &str = "http://worker:8000";
    let (url, _engine_stop, _engine) = grpc_engine("served").await;
    let (store, jobs, queue) = queue(true);
    queue
        .submit_and_wait(found(&url), WAIT)
        .await
        .expect("the registration");
    // A row the control door's maker states, at another address.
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
    // The pass that does not list the worker registers it again. Its
    // engine reports what the row states, and nothing is written.
    let again = queue.submit_and_wait(found(&url), WAIT).await;
    assert!(again.is_ok(), "the registration again: {again:?}");
    assert_eq!(store.epoch(), written, "the same facts write nothing");
}

/// A registration's settings state two things of the controller's start:
/// its default overload thresholds, and how long a worker that is still
/// starting is waited for. A start that states no timing waits as a gateway
/// that states none: no delay, a probe every 30 seconds, for 1800 seconds.
/// The rest is fixed: a probe of the worker's HTTP version, and the worker
/// crate's default checks on the row.
///
/// A job waits its worker's whole start: the delay and the timeout, and 30
/// seconds behind them. A sum past the most a wait holds stops there.
#[tokio::test]
async fn a_registrations_settings_state_the_starts_thresholds_and_its_timing() {
    let started = OverloadThresholds {
        waiting_requests: Some(4),
        token_usage: None,
    };
    let stock = StartTiming::default();
    let (_, jobs) = host_stating(true, ENDED_RUN_KEPT, (started, stock));
    assert_eq!(jobs.settings.overload_defaults, started);
    assert_eq!(timing_of(&jobs.settings), (1800, 0, 30));
    assert_eq!(jobs.registration_wait(), Duration::from_secs(1830));
    let fixed = super::settings(started, stock);
    assert_eq!(fixed.overload_defaults, started);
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
    assert_eq!(other.overload_defaults, started);

    let most = StartTiming {
        timeout_secs: u64::MAX,
        delay_secs: 1,
        ..stock
    };
    let (_, jobs) = host_stating(true, ENDED_RUN_KEPT, (started, most));
    assert_eq!(jobs.registration_wait(), Duration::MAX);
}

/// The timing a discovery's settings state is the one its registrations
/// run under: the discovery builds the host of its queue with it
/// ([`Discovery::registering`]). Settings that state none hand a gateway's
/// defaults.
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

/// The registration a host runs waits for a found worker as the start's
/// timing says. The line's first step is the dial that reads how the worker
/// speaks, and no step stands ahead of it. It is left for the delay, it runs
/// under the timeout, and a try that failed comes again behind the check
/// interval. A start that states no timing states no delay. How many tries
/// the timeout and the interval make is the worker crate's rule, as at a
/// gateway.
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

/// A job's wait can end ahead of its run, and nobody then takes the run's
/// state at its end. The host's engines sweep it. Here no job waits for a
/// registration of a worker nothing serves: the run fails once its probes
/// are spent, and its state is gone at the next sweep.
#[tokio::test(start_paused = true)]
async fn the_state_of_a_run_no_job_waits_for_is_swept_behind_its_end() {
    // An ended run's state is swept at the first sweep behind its end.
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

    // The probes are spent well inside two hours of the runtime's clock.
    let swept = async {
        while jobs.registration.get_status(run).await.is_ok() {
            tokio::time::sleep(Duration::from_secs(5)).await;
        }
    };
    let gone = tokio::time::timeout(Duration::from_secs(7200), swept).await;
    assert!(gone.is_ok(), "no sweep took the state of the ended run");
}

/// What an engine answers a registration's read of its models: `model`
/// alone.
fn models_of(model: &str) -> serde_json::Value {
    let served = serde_json::json!({ "id": model, "object": "model", "owned_by": "vllm" });
    serde_json::json!({ "object": "list", "data": [served] })
}

/// A stand-in engine that serves `model` over HTTP, on a clear-text URL:
/// its health route and its list of models, and no other route. It answers
/// HTTP/1.1, and HTTP/2 by prior knowledge. Beside its address: its task.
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

/// [`http_engine`] that answers HTTP/1.1 alone: a caller that opens with
/// HTTP/2's preface is closed unanswered. A connection takes one request.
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

/// A registration finds the HTTP version of a worker whose address states
/// `http://`, and the row it writes states it: HTTP/2 where the worker
/// answers the prior-knowledge probe, and HTTP/1.1 where it answers that
/// version alone. A worker on the gRPC wire states none.
///
/// An address with no scheme, as a discovery source lists one, is probed
/// over HTTP/1.1 alone beside gRPC. A gRPC server answers the HTTP/2 probe
/// with a status of success, and it stays a gRPC worker here. A worker that
/// would answer HTTP/2 states HTTP/1.1 under such an address.
///
/// The object that stands for each row is dialed over HTTP/1.1 all the
/// same: the controller's own clients are not built for HTTP/2 upstreams.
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
    let (bare_grpc, _bare_grpc_stop, _bare_grpc_task) = grpc_engine("served").await;
    let (bare_both, bare_grpc) = (bare(bare_both), bare(bare_grpc));
    let (store, jobs, queue) = queue(true);

    let workers = [
        (&both, Http, HttpVersion::Http2),
        (&first_alone, Http, HttpVersion::Http11),
        (&grpc, Grpc, HttpVersion::Unknown),
        (&bare_grpc, Grpc, HttpVersion::Unknown),
        (&bare_both, Http, HttpVersion::Http11),
    ];
    for (url, wire, answered) in workers {
        queue
            .submit_and_wait(found(url), WAIT)
            .await
            .expect("the registration");
        // A bare address stands under the scheme of the wire its
        // registration found.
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

/// A registration that a pass asks behind a return confirms what it read
/// of its engine. The engine fails its model info. The
/// line's own read leaves that gap, and would write the worker as another
/// one, under no model of its own and with no label. The strict read ends
/// the job instead, and nothing is written. The row has its id, its life,
/// its revision and its ready status. The object is the one that stood,
/// with its three running requests and its open breaker. The registry is
/// told nothing, so no decision finds the worker gone. Once the engine
/// serves its cards again, a registration again writes nothing: the engine
/// reports what the row states.
#[tokio::test]
async fn a_registration_again_whose_engine_fails_an_info_call_leaves_the_standing_row() {
    use mock_worker::overrides::InfoAnswer;
    use smg_worker::health::circuit_breaker::{CircuitBreakerConfig, CircuitState};

    /// The requests the case counts as running on the worker.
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
    // A pass leaves the owed worker out and asks its registration.
    assert!(jobs.owed.owe(&url));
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

/// An engine that implements no info call fails every strict read. A
/// registration again that no return asked, as a source's changed spec
/// asks one, is read once as before: it writes the spec's new label in
/// place. One that a pass asks behind a return ends with the row as it
/// stood: nothing says what the engine is now.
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

    // A source's changed spec: one label more, and no return asked it.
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

    // Behind a return a pass leaves the worker out and asks its registration.
    assert!(jobs.owed.owe(&url));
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

/// A found worker's first registration confirms what it read of its
/// engine. The engine fails its model info. The line's own read leaves
/// that gap, and would write the worker under no model of its own, ready
/// and with no label. The strict read ends the job instead, and no row is
/// written. Once the engine serves its cards, a registration writes the
/// worker under its model.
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

/// An engine that implements no model info has nothing to confirm: its
/// first registration stands as it was read, as before. The worker stands
/// ready under no model of its own, where a request that names no model
/// reaches it, or under the model its source states by a label.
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

/// A first registration whose read got the engine's model is not read
/// again: a call of it that failed leaves a gap, as before. The engine
/// fails its server info for good, beside a model info that answers. The
/// worker stands ready under its own model, with the model's labels.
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

/// A source's changed spec over a standing row is confirmed where its
/// read came back with nothing. The engine fails its model info while the
/// spec's new label is registered. The line's own read leaves that gap,
/// and would write the worker anew as another one, under no model of its
/// own. The strict read ends the job instead: the row stands as it was,
/// and nothing is written. Once the engine serves its cards, the changed
/// spec is registered in place.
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

/// A found worker's first registration over HTTP is confirmed by the same
/// rule. Each source states its engine's runtime, so no route is asked to
/// name it. One engine offers none of the routes that describe it: its
/// read has nothing to confirm, and its worker is written as it was read,
/// under no model of its own. The other refuses those routes: no row is
/// written. Once it answers them, a registration writes the worker under
/// its model.
#[tokio::test]
async fn a_first_registration_over_http_tells_a_refused_route_from_one_not_offered() {
    use std::sync::atomic::AtomicU16;

    use axum::{extract::Request, http::StatusCode, response::IntoResponse, Json, Router};
    use smg_worker::worker::RuntimeType;

    /// An engine over HTTP whose health route passes. Every other route
    /// answers `describing`'s status. At 200 it serves its list of models,
    /// and offers no other route.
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
    /// The registration a pass asks for the worker at `url`, whose source
    /// states its runtime.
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

/// A describing route that hangs ends a first registration in the step's
/// own sentence. The engine fails its list of models once, so the line's
/// read comes back with nothing, and leaves every later request for the
/// list unanswered. The step's read is bounded under the step's timeout:
/// each of its three attempts ends there, and the job says that no row is
/// written and that the read did not end.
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
                // The line's read asks the list of models, then this path:
                // from here on the list is left unanswered.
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

/// A registration asks the clients the replica's holder builds a found
/// row's object with. Where the start gave no client identity and no CA,
/// they are the holder's own: a registration's probe and a row's standing
/// object hold one client. Where the start gave a CA, they are the
/// holder's found clients, and clients of the jobs' own where the holder
/// was handed none.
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

    // No identity and no CA: the holder's own clients.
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

    // A CA, and a holder that was handed the start's found clients.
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

    // The same CA, and a holder that was handed none: the jobs' own.
    let (_store, objects, writer) = door(true);
    let jobs = jobs_over(&objects, writer, &dial);
    let own = objects.registration_clients(false, || panic!("the replica's own clients"));
    assert!(!Arc::ptr_eq(&jobs.clients, &own));
}

/// A registration dials through the connector the replica's holder builds
/// each row's object with. Under a stock bind that is the engine clients'
/// own. Where a bind stated a host's connector, it is that one
/// (`Controller::bind_dialing`).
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

    // A stock holder: the engine clients' connector, its objects' own.
    let (_store, objects, writer) = door(true);
    let jobs = jobs_over(&objects, writer);
    // Two asks answer one allocation: the stock holder was handed it.
    let held = objects.registration_connector();
    assert_eq!(format!("{held:?}"), "GrpcConnector");
    assert!(Arc::ptr_eq(&jobs.engine_connector(), &held));

    // A holder that a bind handed a host's connector.
    let handed: Arc<dyn EngineConnector> = Arc::new(Lines);
    let (_store, objects, writer) = door_over(true, |store| {
        let overload = Config::DEFAULT_WORKER_OVERLOAD;
        let found = FoundDial::default();
        WorkerObjects::with_connector(store, Arc::clone(&handed), overload, found)
    });
    let jobs = jobs_over(&objects, writer);
    assert!(Arc::ptr_eq(&jobs.engine_connector(), &handed));
}
