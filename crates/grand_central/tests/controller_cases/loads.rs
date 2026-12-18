//! The load monitor under a serve: its counts on the admin page, the overload
//! thresholds a start states, a document that switches the default off, the
//! overload word a regime stream tells of a worker the monitor judges, and
//! that worker's report and health in the operators' snapshot. Beside them,
//! the prober's count on that page, with a binding's shadow series, and an
//! admission's load limits, which read each report the monitor publishes.

use std::{
    io::Write,
    net::SocketAddr,
    sync::{
        atomic::{AtomicU32, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use axum::{routing::get, Router};
use openai_protocol::worker::RuntimeType;
use smg_grand_central::{
    document::{AppliedSpec, PolicySpec, ShadowSpec, API_VERSION},
    engine::{Role, WireModes, WorkerId},
    service::{
        controller::{Config, Controller, Scope, State},
        proto::{
            controller_frame, decide_answer, decision, gateway_frame,
            grand_central_client::GrandCentralClient, snapshot_request::Slice, DecideAnswer,
            DecideRequest, GatewayFrame, HealthFlag, Hello, OverloadRegime, RegimeRequest,
            RequestFacts, SnapshotRequest,
        },
    },
    store::{MemoryStore, Overload, Registrant, Signals, WorkerFacts},
    worker_host::{Members, Objects},
};
use smg_grpc_client::{vllm_proto, VllmEngineClient};
use smg_worker::health::overload::OverloadThresholds;
use tokio::{
    net::TcpListener,
    sync::{mpsc, oneshot},
    task::JoinSet,
    time::timeout,
};
use tonic::{codegen::tokio_stream::wrappers::ReceiverStream, Code, Streaming};

use crate::{
    config,
    engines::{mock_engine, polled_engine},
    net::{http_get, loopback},
    ready, stating,
};

/// A metrics body of the first gauge family: three requests running, five
/// waiting, three quarters of the KV cache in use.
const METRICS_TEXT: &str = "# HELP vllm:num_requests_running Requests running.\n\
                            vllm:num_requests_running{model_name=\"m\"} 3\n\
                            vllm:num_requests_waiting{model_name=\"m\"} 5\n\
                            vllm:kv_cache_usage_perc{model_name=\"m\"} 0.75\n";

/// An HTTP server answering `/metrics` with `body`, served until the
/// returned sender drops. Returns its base URL.
async fn metrics_server(
    body: &'static str,
) -> Result<(String, oneshot::Sender<()>), std::io::Error> {
    gauges_server(move || body.to_owned()).await
}

/// [`metrics_server`] whose body is what `page` answers at each read.
async fn gauges_server(
    page: impl Fn() -> String + Clone + Send + Sync + 'static,
) -> Result<(String, oneshot::Sender<()>), std::io::Error> {
    let listener = TcpListener::bind(loopback()).await?;
    let addr = listener.local_addr()?;
    let read = move || {
        let body = page();
        async move { body }
    };
    let app = Router::new().route("/metrics", get(read));
    let (stop, stopped) = oneshot::channel::<()>();
    let mut served = JoinSet::new();
    served.spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = stopped.await;
            })
            .await;
    });
    served.detach_all();
    Ok((format!("http://{addr}"), stop))
}

/// A ready worker at `key` on `wires`, of the first gauge family's engine
/// kind, with the queue bound `waiting` where the row states one.
fn ready_row(
    holder: &Objects<Members>,
    store: &MemoryStore,
    key: &str,
    wires: WireModes,
    waiting: Option<u32>,
) -> Option<WorkerId> {
    let stated = WorkerFacts {
        key: key.to_owned(),
        engine: key.to_owned(),
        incarnation: 1,
        role: Role::Single,
        wire_modes: wires,
        engine_kind: RuntimeType::Vllm.as_str().to_owned(),
        models: vec!["m".to_owned()],
        dp_size: 1,
        overload: Overload {
            waiting_requests: waiting,
            ..Overload::default()
        },
        ..WorkerFacts::default()
    };
    ready(holder, store, stated)
}

/// The value of the controller's series `name` on a metrics `page`.
fn series(page: &str, name: &str) -> Option<u64> {
    let line = format!("smg_grand_central_{name} ");
    let value = page.lines().find_map(|read| read.strip_prefix(&line))?;
    value.trim().parse().ok()
}

/// The serve runs the load monitor while the replica leads, and the admin
/// page's load series read the monitor's counts. A worker on a connection
/// that serves no stream of its load records is polled, and a worker with
/// a gauge page alone is read over HTTP. The monitor publishes a report of
/// each. The second's states its page's gauges, over the queue bound its
/// row states: one overload verdict moves, once.
#[tokio::test]
async fn the_serve_runs_the_load_monitor_and_renders_its_counts() {
    const PATIENCE: Duration = Duration::from_secs(30);

    let (addr, _engine) = polled_engine(1).await.expect("a mock engine");
    let (read, _server) = metrics_server(METRICS_TEXT)
        .await
        .expect("a metrics server");
    let polled = format!("http://{addr}");
    let mut configuration = config();
    configuration.load_poll_interval = Duration::from_secs(1);
    let controller = Controller::bind(configuration)
        .await
        .expect("the controller binds");
    let admin = controller.addresses().admin;
    let (store, loads) = (controller.store(), controller.loads());
    let holder = controller.workers();
    ready_row(&holder, &store, &polled, WireModes::GRPC, None).expect("the polled row");
    ready_row(&holder, &store, &read, WireModes::HTTP, Some(4)).expect("the read row");
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let probe = async {
        // Both reports are published, and the page has counted them.
        let started = Instant::now();
        let page = loop {
            let (status, page) = http_get(admin, "/metrics").await.expect("the metrics page");
            assert_eq!(status, 200);
            let reported = {
                let reports = loads.borrow();
                reports.report(&polled).is_some() && reports.report(&read).is_some()
            };
            let counted = [
                ("load_polls_total{mode=\"poll\"}", 1),
                ("load_scrapes_total", 1),
                ("load_rows_total", 2),
                ("overload_flips_total", 1),
            ]
            .iter()
            .all(|&(name, least)| series(&page, name).is_some_and(|count| count >= least));
            if reported && counted {
                break page;
            }
            assert!(
                started.elapsed() < PATIENCE,
                "the load monitor polls both workers from the serve: {page}"
            );
            tokio::time::sleep(Duration::from_millis(25)).await;
        };
        assert_eq!(
            series(&page, "load_scrape_failures_total{reason=\"no_load\"}"),
            Some(0),
            "{page}"
        );
        // The read worker stays over its bound: its verdict moved once,
        // however many reports followed.
        assert_eq!(series(&page, "overload_flips_total"), Some(1), "{page}");
        let gauges = loads.borrow().report(&read).and_then(|(report, _)| {
            let rank = report.loads.first()?;
            Some((rank.num_running_reqs, rank.num_waiting_reqs))
        });
        assert_eq!(gauges, Some((3, 5)), "the report states the page's gauges");
        stop.send(()).expect("the serve is listening for the stop");
    };
    let (served, ()) = tokio::join!(serve, probe);
    served.expect("a clean stop");
}

/// The serve joins its prober's count into the admin page. A row with no
/// verdict yet is probed at once while the replica leads, and the page
/// then shows the worker crate's series of health checks, under that
/// crate's own name. A spec whose binding names a shadow has the
/// binding's shadow series on the same page, at zero before any decision.
#[tokio::test]
async fn the_serve_renders_its_probers_count_beside_a_bindings_shadow_series() {
    const PATIENCE: Duration = Duration::from_secs(30);
    /// The series of a regular worker's probes, up to its result.
    const PROBED: &str = "smg_worker_health_checks_total{worker_type=\"regular\",result=";
    const SHADOW: &str =
        "smg_policy_shadow_decisions_total{binding=\"0\",side=\"single\",kind=\"agreed\"} 0\n";

    let (addr, _engine) = polled_engine(1).await.expect("a mock engine");
    let controller = Controller::bind(config())
        .await
        .expect("the controller binds");
    let admin = controller.addresses().admin;
    let (store, holder) = (controller.store(), controller.workers());
    let mut document = PolicySpec::preset("random").expect("a preset of this build");
    let twin = document.profiles.values().next().cloned();
    document
        .profiles
        .insert("twin".to_owned(), twin.expect("the preset's profile"));
    document.bindings[0].shadow = Some(ShadowSpec::Profile("twin".to_owned()));
    document.generation = 1;
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    store.apply(spec).expect("above the unbound start");
    // A row with no connect signal behind its write: no verdict stands.
    let key = format!("http://{addr}");
    let pending = WorkerFacts {
        key: key.clone(),
        engine: key,
        incarnation: 1,
        role: Role::Single,
        wire_modes: WireModes::GRPC,
        models: vec!["m".to_owned()],
        dp_size: 1,
        ..WorkerFacts::default()
    };
    let written = holder.upsert(&store, pending, Registrant::Control);
    written.expect("the store takes the write");
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let probe = async {
        let started = Instant::now();
        let page = loop {
            let (status, page) = http_get(admin, "/metrics").await.expect("the metrics page");
            assert_eq!(status, 200);
            // Either result of the probe counts: the page shows the count.
            let probes = page.lines().filter_map(|line| {
                let (_, count) = line.strip_prefix(PROBED)?.split_once("} ")?;
                count.trim().parse::<u64>().ok()
            });
            if probes.sum::<u64>() >= 1 {
                break page;
            }
            assert!(
                started.elapsed() < PATIENCE,
                "the serve's prober probes a pending row, and the page counts it: {page}"
            );
            tokio::time::sleep(Duration::from_millis(25)).await;
        };
        assert!(page.contains(SHADOW), "{page}");
        stop.send(()).expect("the serve is listening for the stop");
    };
    let (served, ()) = tokio::join!(serve, probe);
    served.expect("a clean stop");
}

/// A metrics body of the first gauge family that reads over both of a
/// start's default thresholds: nine requests waiting, nine tenths of the KV
/// cache in use.
const BUSY_METRICS_TEXT: &str = "vllm:num_requests_running{model_name=\"m\"} 3\n\
                                 vllm:num_requests_waiting{model_name=\"m\"} 9\n\
                                 vllm:kv_cache_usage_perc{model_name=\"m\"} 0.9\n";

/// A start states the two overload thresholds that a worker with none of
/// its own is judged by. One worker's page reads 5 queued requests and a
/// usage of 0.75, and its row states no threshold. A controller started
/// with a count of 4 vetoes it, and so does one started with a usage of
/// 0.7: each beside the other signal's default, and each alone. Under the
/// thresholds a start states by default, 8 queued requests and a usage of
/// 0.8, no verdict moves. A signal a start states none for has no default:
/// under a start that states neither, no verdict moves for a worker with no
/// threshold of its own whose page reads 9 queued requests and a usage of
/// 0.9.
#[tokio::test]
async fn a_start_states_the_overload_thresholds_a_worker_with_none_is_judged_by() {
    const PATIENCE: Duration = Duration::from_secs(30);

    let (calm, _calm) = metrics_server(METRICS_TEXT)
        .await
        .expect("a metrics server");
    let (busy, _busy) = metrics_server(BUSY_METRICS_TEXT)
        .await
        .expect("a metrics server");
    let stating = |waiting_requests, token_usage| OverloadThresholds {
        waiting_requests,
        token_usage,
    };
    let stock = Config::DEFAULT_WORKER_OVERLOAD;
    let starts = [
        (&calm, (5, 0.75), stating(Some(4), stock.token_usage), true),
        (
            &calm,
            (5, 0.75),
            stating(stock.waiting_requests, Some(0.7)),
            true,
        ),
        (&calm, (5, 0.75), stock, false),
        (&calm, (5, 0.75), stating(Some(4), None), true),
        (&calm, (5, 0.75), stating(None, Some(0.7)), true),
        (&busy, (9, 0.9), stating(None, None), false),
    ];
    for (worker, (queued, used), worker_overload, vetoed) in starts {
        let mut configuration = config();
        configuration.load_poll_interval = Duration::from_secs(1);
        configuration.worker_overload = worker_overload;
        let controller = Controller::bind(configuration)
            .await
            .expect("the controller binds");
        let admin = controller.addresses().admin;
        let (store, loads) = (controller.store(), controller.loads());
        let holder = controller.workers();
        ready_row(&holder, &store, worker, WireModes::HTTP, None).expect("the read row");
        let (stop, stopped) = oneshot::channel::<()>();
        let serve = controller.serve(async {
            let _ = stopped.await;
        });
        let probe = async {
            let started = Instant::now();
            let page = loop {
                let read = timeout(PATIENCE, http_get(admin, "/metrics"));
                let (status, page) = read
                    .await
                    .expect("the page answers inside the patience")
                    .expect("the metrics page");
                assert_eq!(status, 200);
                let reported = loads.borrow().report(worker).is_some();
                // Two reads of the worker's page are counted: the first
                // one's report is judged by then.
                let read_twice =
                    series(&page, "load_scrapes_total").is_some_and(|count| count >= 2);
                // A verdict that stands has moved an odd number of times:
                // once, and twice more where a read of the worker's page
                // failed between two good ones. The failed read lifts the
                // verdict and the next good one sets it again.
                let stands =
                    series(&page, "overload_flips_total").is_some_and(|flips| flips % 2 == 1);
                if reported && read_twice && (stands || !vetoed) {
                    break page;
                }
                assert!(
                    started.elapsed() < PATIENCE,
                    "{worker_overload:?} vetoes a worker at {queued} and {used}: {page}"
                );
                tokio::time::sleep(Duration::from_millis(25)).await;
            };
            let stated = loads
                .borrow()
                .report(worker)
                .map(|(report, _)| (report.total_waiting_reqs(), report.effective_kv_pressure()));
            assert!(
                stated.is_some_and(
                    |(waiting, usage)| waiting == queued && (usage - used).abs() < 1e-6
                ),
                "the report states the page's gauges: {stated:?}"
            );
            if !vetoed {
                // No failed read moves a verdict that never stood.
                assert_eq!(
                    series(&page, "overload_flips_total"),
                    Some(0),
                    "{worker_overload:?} at {queued} and {used}: {page}"
                );
            }
            stop.send(()).expect("the serve is listening for the stop");
        };
        let (served, ()) = tokio::join!(serve, probe);
        served.expect("a clean stop");
    }
}

/// A standalone controller reads the policy spec's overload switch at each
/// document that takes force. One worker's page reads 5 queued requests,
/// and its row states no threshold. A controller started with a count of 4
/// vetoes it under a spec file whose binding leaves the switch on. The file
/// is written again with the switch off while the controller runs: the
/// verdict leaves when the file's watch applies the document, and no later
/// read of the worker's page sets it again. Written again with the switch
/// on, the verdict returns at the next report.
#[tokio::test]
async fn a_document_that_switches_the_default_off_lifts_a_served_controllers_verdict() {
    use smg_grand_central::document::API_VERSION;

    const PATIENCE: Duration = Duration::from_secs(30);

    /// The admin page's two counts once `holds` says so of them: the reads
    /// of the worker's page, and the overload verdicts that moved.
    async fn counts(admin: SocketAddr, what: &str, holds: impl Fn(u64, u64) -> bool) -> (u64, u64) {
        let started = Instant::now();
        loop {
            let read = timeout(PATIENCE, http_get(admin, "/metrics"));
            let (status, page) = read
                .await
                .expect("the page answers inside the patience")
                .expect("the metrics page");
            assert_eq!(status, 200);
            let scrapes = series(&page, "load_scrapes_total").unwrap_or(0);
            let flips = series(&page, "overload_flips_total").unwrap_or(0);
            if holds(scrapes, flips) {
                return (scrapes, flips);
            }
            assert!(started.elapsed() < PATIENCE, "{what}: {page}");
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    }

    let (worker, _worker) = metrics_server(METRICS_TEXT)
        .await
        .expect("a metrics server");
    // The controller's source is a file: each document enters through its
    // door, as an operator's does.
    let switched = |enabled: bool| {
        format!(
            "apiVersion: {API_VERSION}\nprofiles:\n  p:\n    filter: [not-overloaded]\n    pick: random\nbindings:\n  - profile: p\n    overload:\n      enabled: {enabled}\n"
        )
    };
    let file = tempfile::NamedTempFile::new().expect("a policy file");
    std::fs::write(file.path(), switched(true)).expect("the document is written");
    let mut configuration = config();
    configuration.load_poll_interval = Duration::from_secs(1);
    configuration.worker_overload = OverloadThresholds {
        waiting_requests: Some(4),
        token_usage: None,
    };
    let mut controller = Controller::bind(configuration)
        .await
        .expect("the controller binds");
    controller
        .spec_file(file.path())
        .await
        .expect("the document validates");
    let admin = controller.addresses().admin;
    let (store, holder) = (controller.store(), controller.workers());
    ready_row(&holder, &store, &worker, WireModes::HTTP, None).expect("the read row");
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let probe = async {
        // A verdict that stands has moved an odd number of times, and one
        // that is off an even number: a failed read of the worker's page
        // lifts a verdict and the next good one sets it again.
        let stands = |_: u64, flips: u64| flips % 2 == 1;
        let (_, stood) = counts(admin, "the start's count vetoes the worker", stands).await;
        std::fs::write(file.path(), switched(false)).expect("the file is written again");
        let off = |_: u64, flips: u64| flips.is_multiple_of(2);
        let (read, lifted) = counts(admin, "the switch off lifts the verdict", off).await;
        assert!(lifted > stood, "the verdict moved: {stood} then {lifted}");
        // Two more reads of the worker's page: the object states no
        // threshold, so no report sets a verdict.
        let twice = |scrapes: u64, _: u64| scrapes >= read + 2;
        let (_, still) = counts(admin, "two more reads of the worker's page", twice).await;
        assert_eq!(still, lifted, "no read of the page set a verdict");
        std::fs::write(file.path(), switched(true)).expect("the file is written again");
        let (_, back) = counts(admin, "the switch on brings the verdict back", stands).await;
        assert!(back > still, "the verdict moved: {still} then {back}");
        stop.send(()).expect("the serve is listening for the stop");
    };
    let (served, ()) = tokio::join!(serve, probe);
    served.expect("a clean stop");
}

/// A served controller tells the overload word of a worker its load monitor
/// judges, over the wire. One worker's page reads 5 queued requests, and
/// the start vetoes a worker at 4. A regime stream on the control listener
/// names the worker's model and a model no worker serves: each tick is a
/// frame of each, by model. The worker is counted from the first frame,
/// and once the monitor has judged its report the frame reads saturated
/// with the report's queue. The stop ends the stream in its own words.
#[tokio::test]
async fn a_served_controller_tells_the_overload_word_of_a_worker_its_monitor_judges() {
    const PATIENCE: Duration = Duration::from_secs(30);

    let (worker, _worker) = metrics_server(METRICS_TEXT)
        .await
        .expect("a metrics server");
    let mut configuration = config();
    configuration.load_poll_interval = Duration::from_secs(1);
    configuration.worker_overload = OverloadThresholds {
        waiting_requests: Some(4),
        token_usage: Config::DEFAULT_WORKER_OVERLOAD.token_usage,
    };
    let mut controller = Controller::bind(configuration)
        .await
        .expect("the controller binds");
    controller
        .identity_as_told("control")
        .expect("a listener of the configuration");
    let addresses = controller.addresses();
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    ready_row(&holder, &store, &worker, WireModes::HTTP, None).expect("the ready row");
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let probe = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let addr = addresses
            .of(Scope::Control)
            .expect("every scope is mounted");
        let mut client = GrandCentralClient::connect(format!("http://{addr}"))
            .await
            .expect("the listener accepts");
        let mut asked = RegimeRequest::default();
        asked.models = vec!["m".to_owned(), "absent".to_owned()];
        asked.interval_ms = 0;
        let mut frames = client
            .watch_regime(stating(Some("autoscaler"), asked))
            .await
            .expect("the stream opens")
            .into_inner();
        let started = Instant::now();
        loop {
            let absent = timeout(PATIENCE, frames.message())
                .await
                .expect("a frame inside the patience")
                .expect("the stream stands")
                .expect("a frame");
            assert_eq!(
                (
                    absent.model_group.as_str(),
                    absent.regime(),
                    absent.healthy_workers
                ),
                ("absent", OverloadRegime::Saturated, 0),
                "{absent:?}"
            );
            let told = timeout(PATIENCE, frames.message())
                .await
                .expect("a frame inside the patience")
                .expect("the stream stands")
                .expect("a frame");
            assert_eq!(
                (
                    told.model_group.as_str(),
                    told.zone.as_str(),
                    told.healthy_workers
                ),
                ("m", "", 1),
                "{told:?}"
            );
            if told.regime() == OverloadRegime::Saturated {
                assert_eq!(told.queued, 5, "{told:?}");
                break;
            }
            assert_eq!(told.regime(), OverloadRegime::None, "{told:?}");
            assert!(
                started.elapsed() < PATIENCE,
                "the monitor judges the worker's report inside the patience: {told:?}"
            );
        }
        stop.send(()).expect("the serve is listening for the stop");
        // The stop's word ends the stream: a frame of a tick that fell due
        // ahead of it can come first.
        let ended = loop {
            let next = timeout(PATIENCE, frames.message())
                .await
                .expect("the stream ends inside the patience");
            match next {
                Ok(Some(_)) => {}
                Ok(None) => break None,
                Err(status) => break Some(status),
            }
        };
        let ended = ended.expect("the stream's last word");
        assert_eq!(
            (ended.code(), ended.message()),
            (
                Code::Aborted,
                "this replica no longer leads under the WatchRegime stream's term"
            )
        );
    };
    let (served, ()) = tokio::join!(serve, probe);
    served.expect("a clean stop");
}

/// A served controller tells a worker's load report and its health in the
/// operators' snapshot, over the wire. One worker's page reads 5 queued
/// requests, and the start vetoes a worker at 4. The health slice reads
/// the worker ready from the first answer, under its worker row's id.
///
/// Once the monitor has judged the report and published it, the health
/// reads overloaded too and the loads slice holds the worker's sample with
/// the report's queue. The monitor sets its verdict ahead of the
/// publication. An answer between the two reads overloaded with no sample,
/// and the case asks again inside the same patience.
#[tokio::test]
async fn a_served_controller_tells_a_workers_report_and_health_in_a_snapshot() {
    const PATIENCE: Duration = Duration::from_secs(30);

    let (worker, _worker) = metrics_server(METRICS_TEXT)
        .await
        .expect("a metrics server");
    let mut configuration = config();
    configuration.load_poll_interval = Duration::from_secs(1);
    configuration.worker_overload = OverloadThresholds {
        waiting_requests: Some(4),
        token_usage: Config::DEFAULT_WORKER_OVERLOAD.token_usage,
    };
    let mut controller = Controller::bind(configuration)
        .await
        .expect("the controller binds");
    controller
        .identity_as_told("control")
        .expect("a listener of the configuration");
    let addresses = controller.addresses();
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    ready_row(&holder, &store, &worker, WireModes::HTTP, None).expect("the ready row");
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let probe = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let addr = addresses
            .of(Scope::Control)
            .expect("every scope is mounted");
        let mut client = GrandCentralClient::connect(format!("http://{addr}"))
            .await
            .expect("the listener accepts");
        let mut asked = SnapshotRequest::default();
        asked.slices = vec![
            Slice::Workers.into(),
            Slice::Health.into(),
            Slice::Loads.into(),
        ];
        let (healthy, overloaded) = (HealthFlag::Healthy as u32, HealthFlag::Overloaded as u32);
        let started = Instant::now();
        loop {
            let answer = client
                .get_snapshot(stating(Some("operator"), asked.clone()))
                .await
                .expect("the snapshot is served")
                .into_inner();
            let [row] = answer.workers.as_slice() else {
                panic!("one worker row: {answer:?}");
            };
            let [health] = answer.health.as_slice() else {
                panic!("one health row: {answer:?}");
            };
            assert_eq!(health.worker_id, row.id, "{answer:?}");
            if health.health == healthy | overloaded {
                // The monitor sets the verdict ahead of publishing the
                // report, and a take reads the reports ahead of the
                // health: an answer across that instant holds no sample
                // yet, and the next one is asked.
                if let [sample] = answer.loads.as_slice() {
                    let load = sample.load.as_ref().expect("the report's row");
                    assert_eq!((sample.worker_id, load.queued), (row.id, 5), "{answer:?}");
                    break;
                }
                assert!(answer.loads.is_empty(), "{answer:?}");
            } else {
                assert_eq!(health.health, healthy, "{answer:?}");
            }
            assert!(
                started.elapsed() < PATIENCE,
                "the monitor judges the worker's report and tells it inside the patience: {answer:?}"
            );
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        stop.send(()).expect("the serve is listening for the stop");
    };
    let (served, ()) = tokio::join!(serve, probe);
    served.expect("a clean stop");
}

/// One frame of band zero for the model `m` on a gateway's decide stream:
/// whether its answer is a pick.
async fn placed(
    requests: &mpsc::Sender<DecideRequest>,
    answers: &mut Streaming<DecideAnswer>,
    id: u8,
) -> Result<bool, String> {
    let mut frame = DecideRequest::default();
    frame.request_id = vec![b'r', id];
    frame.facts = Some({
        let mut request_facts = RequestFacts::default();
        "m".clone_into(&mut request_facts.model);
        request_facts.priority = 0;
        request_facts.budget_micros = 1_470_000;
        request_facts
    });
    let sent = requests.send(frame).await;
    sent.map_err(|gone| format!("the decide stream: {gone}"))?;
    let answer = answers.message().await;
    let answer = answer.map_err(|status| format!("the decide stream: {status}"))?;
    let answer = answer.ok_or("the decide stream ended")?;
    let Some(decide_answer::Answer::Decision(answer)) = answer.answer else {
        return Ok(false);
    };
    Ok(matches!(answer.outcome, Some(decision::Outcome::Pick(_))))
}

/// The admin page at `admin` once it shows `row`, within `within`: an
/// error where a read fails, or where no read shows the row in time.
async fn page_showing(admin: SocketAddr, row: &str, within: Duration) -> Result<String, String> {
    let started = Instant::now();
    loop {
        let (status, page) = http_get(admin, "/metrics").await?;
        if status == 200 && page.contains(row) {
            return Ok(page);
        }
        if started.elapsed() >= within {
            return Err(format!("the page never showed {row}: {status} {page}"));
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
}

/// The serve tells its store's engine each report the load monitor
/// publishes, so an admission's load limits follow the workers' load. The
/// spec turns an admission on under `count-only`, with one load limit that
/// reads each worker's running requests against a limit of eight. A
/// worker's gauge page states three running requests, and a gateway's first
/// frame enters that worker in the load limit: the admin page shows the
/// load limit counting it, at three eighths.
///
/// The worker's page then states six. No decision restates a load limit behind
/// its list's first ask, so the page reads three quarters only where the
/// serve told the engine the monitor's next report. A second frame still
/// fits, and is counted `passed`.
#[tokio::test]
async fn the_serve_tells_an_admissions_lines_each_report_of_its_load_monitor() {
    const GATEWAY: &str = "gateway-a";
    const PATIENCE: Duration = Duration::from_secs(30);
    const LINE: &str = "{admission=\"batch\",model=\"m\",role=\"single\",load_limit=\"0\"}";
    const PASSED: &str =
        "smg_policy_admission_requests_total{admission=\"batch\",band=\"0\",result=\"passed\"} ";

    let running = Arc::new(AtomicU32::new(3));
    let stated = Arc::clone(&running);
    let gauges = move || {
        let running = stated.load(Ordering::Relaxed);
        format!(
            "vllm:num_requests_running{{model_name=\"m\"}} {running}\n\
             vllm:num_requests_waiting{{model_name=\"m\"}} 0\n\
             vllm:kv_cache_usage_perc{{model_name=\"m\"}} 0.5\n"
        )
    };
    let (read, _server) = gauges_server(gauges).await.expect("a metrics server");
    let mut configuration = config();
    configuration.load_poll_interval = Duration::from_secs(1);
    let mut controller = Controller::bind(configuration)
        .await
        .expect("the controller binds");
    controller
        .identity_as_told("gateway")
        .expect("the listener");
    let mut file = tempfile::NamedTempFile::new().expect("a policy file");
    write!(
        file,
        "apiVersion: {API_VERSION}
view:
  max_report_age_ms: 60000
profiles:
  p: {{pick: random}}
admissions:
  batch:
    load_limits:
      single:
        - limit: 8
          metrics: [{{name: load.running}}, {{name: sent.requests}}]
    scheduler:
      retry_after_s: {{min: 1, max: 2}}
      queues:
        - priority: 0
          size: 8
          timeout_ms: 60000
bindings:
  - profile: p
    admission: batch\n"
    )
    .expect("the document is written");
    controller
        .spec_file(file.path())
        .await
        .expect("a stock controller takes an admission under count-only");
    let addresses = controller.addresses();
    let (admin, gateway) = (addresses.admin, addresses.of(Scope::Gateway));
    let gateway = gateway.expect("the gateway listener");
    let (store, holder) = (controller.store(), controller.workers());
    ready_row(&holder, &store, &read, WireModes::HTTP, None).expect("the read row");
    let mut readiness = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let asked = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let mut client = GrandCentralClient::connect(format!("http://{gateway}"))
            .await
            .expect("the listener accepts");
        let (frames, sent) = mpsc::channel(4);
        let mut session = client
            .session(stating(Some(GATEWAY), ReceiverStream::new(sent)))
            .await
            .expect("a session")
            .into_inner();
        let mut hello = Hello::default();
        hello.gateway_id = GATEWAY.to_owned();
        hello.protocol_min = 2;
        hello.protocol_max = 2;
        frames
            .send({
                let mut built = GatewayFrame::default();
                built.frame = Some(gateway_frame::Frame::Hello(hello));
                built
            })
            .await
            .expect("the Hello");
        let welcome = session.message().await.expect("a frame");
        let welcome = welcome.expect("a Welcome").frame;
        assert!(matches!(welcome, Some(controller_frame::Frame::Welcome(_))));
        let (requests, sent) = mpsc::channel(4);
        let mut answers = client
            .decide(stating(Some(GATEWAY), ReceiverStream::new(sent)))
            .await
            .expect("a decide stream")
            .into_inner();

        let first = placed(&requests, &mut answers, 1).await;
        assert_eq!(first, Ok(true), "count-only places");
        let counted = format!("smg_policy_admission_load_limit_workers{LINE} 1\n");
        let shown = page_showing(admin, &counted, PATIENCE).await;
        shown.expect("the load limit counts the worker");
        let at = |ratio: &str| format!("smg_policy_admission_load_limit_use_ratio{LINE} {ratio}\n");
        let shown = page_showing(admin, &at("0.375"), PATIENCE).await;
        shown.expect("three of eight");

        running.store(6, Ordering::Relaxed);
        let shown = page_showing(admin, &at("0.75"), PATIENCE).await;
        shown.expect("the load limit follows the monitor's next report");
        let second = placed(&requests, &mut answers, 2).await;
        assert_eq!(second, Ok(true), "count-only places");
        let page = page_showing(admin, PASSED, PATIENCE).await;
        let page = page.expect("the admission's count");
        let passed = page
            .split(PASSED)
            .nth(1)
            .and_then(|rest| rest.lines().next());
        let passed: u64 = passed
            .and_then(|count| count.parse().ok())
            .expect("a count");
        assert!(passed >= 1, "the second frame fits the load limit: {page}");
    };
    let probe = async {
        let bounded = timeout(PATIENCE * 3, asked).await;
        bounded.expect("the frames are answered inside the patience");
        stop.send(()).expect("the serve is listening for the stop");
    };
    let (served, ()) = tokio::join!(serve, probe);
    served.expect("a clean stop");
}

/// The controller's `/metrics` page exports `smg_engine_token_usage`,
/// `smg_engine_cache_hit_rate`, and `smg_engine_kv_capacity_tokens` from held load snapshots.
#[tokio::test]
async fn the_serve_renders_engine_kv_usage_gauges() {
    const PATIENCE: Duration = Duration::from_secs(30);

    let (streaming_addr, _streaming) = mock_engine(1).await.expect("a streaming mock engine");
    let streaming = format!("http://{streaming_addr}");

    let mut configuration = config();
    configuration.load_poll_interval = Duration::from_secs(1);
    let controller = Controller::bind(configuration)
        .await
        .expect("the controller binds");
    let admin = controller.addresses().admin;
    let (store, loads, holder) = (controller.store(), controller.loads(), controller.workers());
    ready_row(&holder, &store, &streaming, WireModes::GRPC, None).expect("streaming row");

    let mut readiness = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let probe = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let started = Instant::now();
        let page = loop {
            let reported = loads.borrow().report(&streaming).is_some();
            let (status, page) = http_get(admin, "/metrics").await.expect("the metrics page");
            assert_eq!(status, 200);
            if reported
                && page.contains(&format!(
                    "smg_engine_running_requests{{worker=\"{streaming}\""
                ))
            {
                break page;
            }
            assert!(
                started.elapsed() < PATIENCE,
                "timed out waiting for load report: {page}"
            );
            tokio::time::sleep(Duration::from_millis(25)).await;
        };

        let labels = format!(r#"worker="{streaming}",model="m",dp_rank="0",role="null""#);
        for prefix in [
            format!("smg_engine_token_usage{{{labels}}} "),
            format!("smg_engine_cache_hit_rate{{{labels}}} "),
            format!("smg_engine_kv_capacity_tokens{{{labels}}} "),
        ] {
            assert!(
                page.lines().any(|line| line.starts_with(&prefix)),
                "missing expected series prefix `{prefix}` on controller /metrics:\n{page}"
            );
        }
        stop.send(()).expect("the serve is listening for the stop");
    };
    let (served, ()) = tokio::join!(serve, probe);
    served.expect("a clean stop");
}

/// The controller's `/metrics` page exports its `smg_kv_*` index and event series for its workers.
#[tokio::test]
async fn the_serve_renders_kv_index_and_event_series() {
    const PATIENCE: Duration = Duration::from_secs(30);

    let (streaming_addr, _streaming) = mock_engine(1).await.expect("a streaming mock engine");
    let (polled_addr, _polled) = polled_engine(1).await.expect("a polled mock engine");
    let streaming = format!("http://{streaming_addr}");
    let polled = format!("http://{polled_addr}");

    let mut configuration = config();
    configuration.load_poll_interval = Duration::from_secs(1);
    let controller = Controller::bind(configuration)
        .await
        .expect("the controller binds");
    let admin = controller.addresses().admin;
    let (store, loads, holder) = (controller.store(), controller.loads(), controller.workers());

    let register_events = |key: &str| {
        ready(
            &holder,
            &store,
            WorkerFacts {
                key: key.to_owned(),
                engine: key.to_owned(),
                incarnation: 1,
                role: Role::Single,
                wire_modes: WireModes::GRPC,
                engine_kind: RuntimeType::Vllm.as_str().to_owned(),
                models: vec!["m".to_owned()],
                dp_size: 1,
                signals: Signals {
                    events: true,
                    ..Signals::default()
                },
                ..WorkerFacts::default()
            },
        )
        .expect("events row")
    };
    let streaming_id = register_events(&streaming);
    register_events(&polled);

    let mut readiness = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let probe = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        // Drive one request through the streaming engine so it stores KV blocks.
        let client = VllmEngineClient::connect(&streaming)
            .await
            .expect("connect to mock engine");
        let mut stream = client
            .generate(vllm_proto::GenerateRequest {
                request_id: "kv-metrics-req".to_owned(),
                input: Some(vllm_proto::generate_request::Input::Tokenized(
                    vllm_proto::TokenizedInput {
                        original_text: String::new(),
                        input_ids: (1..=64).collect(),
                    },
                )),
                sampling_params: Some(vllm_proto::SamplingParams {
                    max_tokens: Some(4),
                    ..Default::default()
                }),
                stream: true,
                ..Default::default()
            })
            .await
            .expect("generate starts");
        while let Some(frame) = tokio_stream::StreamExt::next(&mut stream).await {
            frame.expect("stream frame");
        }

        let started = Instant::now();
        let page = loop {
            let reported = {
                let reports = loads.borrow();
                reports.report(&streaming).is_some() && reports.report(&polled).is_some()
            };
            let indexed = holder
                .kv_tables()
                .is_some_and(|tables| tables.indexed_blocks(streaming_id, 0) > 0);
            let (status, page) = http_get(admin, "/metrics").await.expect("the metrics page");
            assert_eq!(status, 200);
            if reported && indexed {
                break page;
            }
            assert!(
                started.elapsed() < PATIENCE,
                "timed out waiting for KV blocks: {page}"
            );
            tokio::time::sleep(Duration::from_millis(25)).await;
        };

        let expected_prefixes = [
            format!("smg_kv_index_blocks{{worker=\"{streaming}\"}} "),
            "smg_kv_index_entries{model=\"m\"} ".to_owned(),
            format!(
                "smg_kv_event_batches_total{{worker=\"{streaming}\",disposition=\"applied\"}} "
            ),
            format!(
                "smg_kv_event_resyncs_total{{worker=\"{streaming}\",reason=\"out_of_range\"}} "
            ),
            format!(
                "smg_kv_event_gaps_total{{worker=\"{streaming}\",outcome=\"replay_requested\"}} "
            ),
            format!("smg_kv_event_degraded_ranks{{worker=\"{streaming}\"}} 0"),
            format!("smg_kv_events_unavailable{{worker=\"{streaming}\"}} 0"),
        ];
        for prefix in &expected_prefixes {
            assert!(
                page.lines().any(|line| line.starts_with(prefix)),
                "missing expected series prefix `{prefix}` on controller /metrics:\n{page}"
            );
        }
        // `polled_engine` refuses `SubscribeKvEvents` with UNIMPLEMENTED asynchronously.
        let unavail = format!("smg_kv_events_unavailable{{worker=\"{polled}\"}} 1\n");
        page_showing(admin, &unavail, PATIENCE)
            .await
            .expect("unavailable KV events gauge for polled engine");
        stop.send(()).expect("the serve is listening for the stop");
    };
    let (served, ()) = tokio::join!(serve, probe);
    served.expect("a clean stop");
}
