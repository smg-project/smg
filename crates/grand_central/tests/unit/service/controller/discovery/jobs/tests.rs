use std::{
    sync::{
        atomic::{AtomicUsize, Ordering::Relaxed},
        Arc,
    },
    time::Duration,
};

use smg_worker::{
    health::overload::OverloadThresholds,
    identity::builder::rank_url,
    jobs::{
        queue::{JobOutcomeError, JobQueue, JobQueueConfig},
        WorkerJob, WorkerJobAsker, WorkerRegistrationMode,
    },
    worker::{HealthCheckConfig, WorkerSpec, WorkerUpdateRequest},
};
use tokio::{net::TcpListener, task::JoinSet};
use tonic::Status;

use super::{
    super::tests::grpc_engine, ClientTls, Jobs, Registration, WorkerKind, WorkflowId,
    ENDED_RUN_KEPT, WORKER_REGISTRATION_WORKFLOW,
};
use crate::{
    service::controller::{
        decision_slots::tests::holder,
        election::LeasePlace,
        membership::{MembershipCalls, ReplicaMembershipWriter},
        principal::Principal,
        replication::tests::journaled_from,
        Config,
    },
    store::{MemoryStore, Registrant, WorkerFacts, WorkerStatus},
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
/// overload thresholds of a start that sets no others.
fn host(leads: bool, kept: Duration) -> (Arc<MemoryStore>, Arc<Jobs>) {
    host_stating(leads, kept, Config::DEFAULT_WORKER_OVERLOAD)
}

/// [`host`] of a start that states `overload`.
fn host_stating(
    leads: bool,
    kept: Duration,
    overload: OverloadThresholds,
) -> (Arc<MemoryStore>, Arc<Jobs>) {
    let (store, feed) = journaled_from(&LeasePlace::Process, 0);
    MemoryStore::set_term(store.as_ref(), TERM);
    let objects = holder(&store);
    let calls = MembershipCalls::based(Arc::clone(&store), feed.log, 0, Arc::clone(&objects));
    let leading = move || {
        if leads {
            Ok(TERM)
        } else {
            Err(Status::failed_precondition("this replica does not lead"))
        }
    };
    let door =
        ReplicaMembershipWriter::new(Arc::new(calls), Principal::replica("controller-a"), leading);
    let dial = ClientTls::default();
    let jobs = Jobs::swept(&objects, Arc::new(door), overload, &dial, kept);
    let jobs = jobs.expect("the two definitions");
    (store, jobs)
}

/// The registration a discovery pass asks for the worker at `url`.
fn found(url: &str) -> WorkerJob {
    WorkerJob::Add {
        spec: Box::new(WorkerSpec::new(url)),
        mode: WorkerRegistrationMode::Upsert,
        asker: WorkerJobAsker::Discovery,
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

/// No asker of a controller sends an update or a labels refresh. A queue
/// that is sent one answers that it runs none, and writes nothing.
#[tokio::test]
async fn an_update_and_a_labels_refresh_are_refused() {
    const URL: &str = "http://worker:8000";
    let (store, _jobs, queue) = queue(true);
    let written = store.epoch();
    let asker = WorkerJobAsker::Health;
    for (job, kind) in [
        (
            WorkerJob::Update {
                url: URL.to_owned(),
                update: Box::new(WorkerUpdateRequest {
                    priority: Some(1),
                    cost: None,
                    labels: None,
                    api_key: None,
                    health: None,
                }),
                asker: asker.clone(),
            },
            WorkerJob::UPDATE_TYPE,
        ),
        (
            WorkerJob::RefreshLabels {
                url: URL.to_owned(),
                asker: asker.clone(),
            },
            WorkerJob::REFRESH_LABELS_TYPE,
        ),
    ] {
        let refused = queue.submit_and_wait(job, WAIT).await;
        let said = format!("a controller's queue runs no {kind} job");
        assert!(
            matches!(&refused, Err(JobOutcomeError::Failed(why)) if why.contains(&said)),
            "{refused:?}"
        );
    }
    assert_eq!(store.epoch(), written);
}

/// The reference names what a controller fixes for a registration: a starting
/// worker is polled every 30 seconds for 1800 seconds from the job's start,
/// over HTTP/1.1, and its row states the worker crate's default checks. The
/// default overload thresholds are not fixed: a registration's settings
/// state the ones its host is built with, which are the start's.
#[tokio::test]
async fn a_registrations_settings_are_the_ones_the_reference_names() {
    let started = OverloadThresholds {
        waiting_requests: Some(4),
        token_usage: None,
    };
    let (_, jobs) = host_stating(true, ENDED_RUN_KEPT, started);
    assert_eq!(jobs.settings.overload_defaults, started);
    let fixed = super::settings(started);
    assert_eq!(fixed.overload_defaults, started);
    let timing = (
        fixed.startup_timeout_secs,
        fixed.startup_delay_secs,
        fixed.startup_check_interval_secs,
    );
    assert_eq!(timing, (1800, 0, 30));
    assert!(!fixed.upstream_http2);
    assert_eq!(fixed.health, HealthCheckConfig::default());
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
