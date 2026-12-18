//! The mock gRPC worker's registration requests no cache events, so the worker is unindexed.
//! Each replica requests a load-only stream when the monitor passed to `KvFeed::set_loads_wanted`
//! wants this worker's load.

use std::{rc::Rc, time::Instant};

use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusHandle};
use smg_worker::{identity::basic::Worker, kv_events::KvEventCollector, load::state::LoadReceiver};

use super::*;
use crate::{
    service::{
        controller::{
            config::Config,
            metrics::LoadTotals,
            readiness::Readiness,
            replication::election::{
                self, ElectionConfig, ElectionObservation, LeasePlace, Running,
            },
        },
        elector::ElectionSettings,
    },
    worker_host::KvHost,
};

/// The worker crate's count of the streams that connected to a worker.
const STREAMS: &str = "smg_kv_event_subscriptions_total";
/// The worker crate counts batches by disposition, including records the standby drops.
const BATCHES: &str = "smg_kv_event_batches_total";
const LOAD_ONLY: &str = "disposition=\"load_only\"";
/// The monitor tags streamed reports. Polled reports carry the engine's version.
const PUSHED: &str = "pushed";
const WHOLE: Duration = Duration::from_secs(30);
/// Allow a one-second pause on a busy host between lease renewals.
const QUICK: ElectionSettings = ElectionSettings {
    duration: Duration::from_millis(1_500),
    renew_period: Duration::from_millis(50),
    renew_deadline: Duration::from_secs(1),
};

struct Replica {
    url: String,
    record: WorkerFacts,
    store: Arc<MemoryStore>,
    objects: Arc<Objects<Members>>,
    collector: Arc<KvEventCollector<KvHost<Members>>>,
    readiness: Readiness,
    loads: LoadReceiver,
    counts: Box<dyn Fn() -> LoadTotals>,
    series: PrometheusHandle,
}

impl Replica {
    /// Match registration order so the connect signal readies the new object.
    fn lay(&self) {
        let record = self.record.clone();
        let written = self
            .objects
            .upsert(&self.store, record, Registrant::Control);
        let id = written.expect("the store takes the record").id();
        let revision = self.objects.read_row(id).expect("the record").revision;
        self.objects.connect_row(&self.store, id, revision);
        let status = self
            .objects
            .told_row(&self.store, id)
            .map(|record| record.status);
        assert_eq!(status, Some(WorkerStatus::Ready), "the worker is ready");
    }

    async fn until(&self, what: &str, holds: impl Fn() -> bool) {
        let held = timeout(WAIT * 2, async {
            while !holds() {
                sleep(POLL).await;
            }
        });
        assert!(held.await.is_ok(), "{what}");
    }

    async fn becomes(&self, state: State) {
        let what = format!("the replica's state is {}", state.as_str());
        self.until(&what, || self.readiness.state() == state).await;
    }

    fn worker(&self) -> Arc<dyn Worker> {
        let worker = self.objects.registry().get_by_url(&self.url);
        worker.expect("the record's object")
    }

    /// The monitor sets the flag on the first stream record it takes. Polls never set it.
    fn pushes(&self) -> bool {
        let state = self.worker().runtime_state();
        state.is_some_and(|state| state.pushes_load_records())
    }

    fn version(&self) -> Option<String> {
        let snapshot = self.loads.borrow();
        snapshot.get(&self.url).map(|report| report.version.clone())
    }

    /// A missing series counts as zero.
    fn count(&self, name: &str, label: &str) -> u64 {
        let worker = format!("worker=\"{}\"", self.url);
        let open = format!("{name}{{");
        let rendered = self.series.render();
        let read = rendered.lines().find_map(|line| {
            let (series, value) = line.rsplit_once(' ')?;
            let named = series.starts_with(&open) && series.contains(&worker);
            let counted = named && series.contains(label);
            counted.then(|| value.parse().ok()).flatten()
        });
        read.unwrap_or(0)
    }
}

/// The local recorder counts the worker's streams on the case's thread.
async fn served<F: Future<Output = ()>>(
    config: Config,
    streams_load: bool,
    case: impl FnOnce(Rc<Replica>) -> F,
) {
    let recorder = PrometheusBuilder::new().build_recorder();
    let series = recorder.handle();
    let _recording = metrics::set_default_local_recorder(&recorder);
    let listener = TcpListener::bind(("127.0.0.1", 0))
        .await
        .expect("the mock worker's listener binds");
    let addr = listener.local_addr().expect("the mock worker's address");
    // A port handed out again keeps a finished engine's overrides.
    mock_worker::overrides::fresh_for_port(addr.port());
    let url = format!("grpc://{addr}");
    let mock = Arc::new(MockConfig {
        model_id: MODEL.to_owned(),
        realistic: true,
        ..MockConfig::default()
    });
    let record = WorkerFacts {
        engine_kind: mock.grpc_wire.as_str().to_owned(),
        ..facts(&url, WireModes::GRPC, false)
    };
    let (stop_mock, mock_stopped) = oneshot::channel();
    let mut tasks = JoinSet::new();
    let shutdown = async move {
        let _ = mock_stopped.await;
    };
    if streams_load {
        tasks.spawn(grpc::serve_with_listener_until(mock, listener, shutdown));
    } else {
        tasks.spawn(grpc::serve_polled_until(mock, listener, shutdown));
    }

    let controller = Controller::bind(config)
        .await
        .expect("the controller binds");
    let replica = Rc::new(Replica {
        url,
        record,
        store: controller.store(),
        objects: controller.workers.holder(),
        collector: Arc::clone(controller.kv_feed.collector()),
        readiness: controller.readiness(),
        loads: controller.monitor.loads(),
        counts: Box::new(controller.monitor.counts()),
        series,
    });
    let (stop, stopped) = oneshot::channel();
    let serve = Box::pin(controller.serve(async {
        let _ = stopped.await;
    }));
    let case = async {
        case(replica).await;
        stop.send(()).expect("the controller is still serving");
    };
    let (result, ()) = timeout(WHOLE, async { tokio::join!(serve, case) })
        .await
        .expect("the case ends and the controller stops");
    result.expect("the controller stops cleanly");
    stop_mock
        .send(())
        .expect("the mock worker is still serving");
    timeout(WAIT, tasks.join_next())
        .await
        .expect("the mock worker stops")
        .expect("the mock worker's task")
        .expect("the mock worker stops cleanly");
}

/// Keep the directory alive for the file lease. The replica starts on standby until the
/// other election thread releases the lease.
async fn held_by_another() -> (tempfile::TempDir, Config, Running) {
    let directory = tempfile::tempdir().expect("a directory for the lease");
    let mut config = valid();
    config.election = ElectionConfig {
        lease: LeasePlace::File(directory.path().join("lease")),
        settings: QUICK,
        ..ElectionConfig::default()
    };
    let holder = "other@127.0.0.1:1";
    let other = election::elector(&config.election, holder.to_owned())
        .await
        .expect("the lease's directory stands");
    let (standing, mut stood) = watch::channel(ElectionObservation::default());
    let deadline = Instant::now() + WHOLE;
    let held = election::start(other, Arc::new(MemoryStore::new()), standing)
        .expect("the election's thread starts");

    let taken = stood.wait_for(|seen| seen.holder == holder);
    let taken = tokio::time::timeout_at(deadline.into(), taken).await;
    assert!(
        matches!(taken, Ok(Ok(_))),
        "the other holder takes the lease before the replica starts"
    );
    (directory, config, held)
}

/// Registration follows election, so only the group's initial poll can precede the record.
#[tokio::test]
async fn a_worker_that_is_not_indexed_streams_its_load_to_the_leader_ahead_of_the_next_poll() {
    served(valid(), true, |replica| async move {
        replica.becomes(State::Leader).await;
        replica.lay();
        let pushed = || replica.version().as_deref() == Some(PUSHED);
        let stands = "a record of the stream stands in the leader's snapshot";
        replica.until(stands, pushed).await;
        assert!(replica.pushes(), "the monitor marks the worker at a record");
        assert_eq!(replica.count(STREAMS, ""), 1, "one stream connects");
        let polls = (replica.counts)().polls;
        let asked = polls.polls + polls.fallbacks;
        assert!(asked <= 1, "a poll of the next tick came first: {polls:?}");
    })
    .await;
}

/// The mock sends the first record when the stream starts and the next one second later.
#[tokio::test]
async fn a_standby_holds_the_load_stream_and_drops_its_records() {
    let (_lease, config, mut other) = held_by_another().await;
    served(config, true, |replica| async move {
        replica.becomes(State::Follower).await;
        replica.lay();
        let came = || replica.count(BATCHES, LOAD_ONLY) >= 2;
        let comes = "two records of the stream come to the standby";
        replica.until(comes, came).await;
        assert_eq!(replica.count(STREAMS, ""), 1, "one stream connects");
        assert_eq!(replica.version(), None, "a standby published a report");
        assert!(!replica.pushes(), "a standby marked the worker");
        assert_eq!(replica.readiness.state(), State::Follower);
    })
    .await;
    other.stop();
    other.ended().await;
}

/// `Unimplemented` ends the stream task. A gRPC worker's load comes only from
/// its stream, so no tick polls this worker: it keeps the idle record it
/// started with, and the refusal alone gives the liveness sweep no reason to
/// flag it.
#[tokio::test]
async fn a_worker_that_serves_no_load_stream_is_never_polled_and_unjudged() {
    let mut config = valid();
    config.load_poll_interval = Duration::from_secs(1);
    served(config, false, |replica| async move {
        replica.becomes(State::Leader).await;
        replica.lay();
        let refused = async {
            loop {
                let (slot, _) = replica.collector.slot_ids(&replica.url).await;
                if slot.is_some() && replica.collector.task_ended(&replica.url).await {
                    break;
                }
                sleep(POLL).await;
            }
        };
        timeout(WAIT, refused)
            .await
            .expect("the stream's task ends at the worker's refusal");
        // Three of the monitor's ticks.
        sleep(Duration::from_secs(3)).await;
        let polls = (replica.counts)().polls;
        assert_eq!(polls, Default::default(), "a tick polled the gRPC worker");
        assert_eq!(replica.count(STREAMS, ""), 0, "a stream connected");
        let version = replica.version();
        let idle = version.as_deref().is_none_or(str::is_empty);
        assert!(
            idle,
            "a report other than the start's idle one: {version:?}"
        );
        assert!(!replica.pushes(), "the monitor marked the worker");
        let verdict = replica.worker().stall_reason();
        assert!(verdict.is_none(), "the sweep judged the worker");
    })
    .await;
}

#[tokio::test]
async fn a_take_reads_the_load_stream_its_standby_opened() {
    let (_lease, config, mut other) = held_by_another().await;
    served(config, true, |replica| async move {
        replica.becomes(State::Follower).await;
        replica.lay();
        let came = || replica.count(BATCHES, LOAD_ONLY) >= 1;
        let comes = "a record of the stream comes to the standby";
        replica.until(comes, came).await;
        assert!(!replica.pushes(), "a standby marked the worker");

        other.stop();
        replica.becomes(State::Leader).await;
        let pushed = || replica.version().as_deref() == Some(PUSHED);
        let stands = "a record of the stream stands in the new leader's snapshot";
        replica.until(stands, pushed).await;
        assert!(replica.pushes(), "the monitor marks the worker at a record");
        assert_eq!(replica.count(STREAMS, ""), 1, "the take connected a stream");
        other.ended().await;
    })
    .await;
}
