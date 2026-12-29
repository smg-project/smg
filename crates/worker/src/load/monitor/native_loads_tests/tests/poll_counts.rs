//! The counts a host reads of a monitor's polls ([`WorkerMonitor::poll_totals`]): each moves where
//! a tick says its fact, and nowhere else.

use std::collections::VecDeque;

use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    sync::OnceCell,
};

use super::*;
use crate::{
    common_proto::KvEventBatch,
    connection::{
        engine::{AdminAnswer, EngineConnectionCache, HealthAnswer, LoadRecordStream},
        http_client::LazyHttpClient,
    },
    load::counts::{FailureTotals, PollTotals},
    worker::ProfileOptions,
};

/// What a scripted load read does at one call: it answers a report, it
/// refuses with a status of the engine's, or it never returns.
type Step = Option<Result<WorkerLoadResponse, tonic::Code>>;

/// An engine on a connection whose load read follows a script, one step a
/// call. Past the script it never returns. It answers no other call.
#[derive(Debug)]
struct Scripted(Mutex<VecDeque<Step>>);

fn unscripted<T>() -> Result<T, tonic::Status> {
    Err(tonic::Status::unimplemented(
        "the case scripts no such call",
    ))
}

#[async_trait::async_trait]
impl EngineConnection for Scripted {
    fn carries_admin_calls(&self) -> bool {
        false
    }

    fn is_alive(&self) -> bool {
        true
    }

    async fn health_answer(&self) -> Result<HealthAnswer, tonic::Status> {
        unscripted()
    }

    async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status> {
        let step = self.0.lock().pop_front().flatten();
        match step {
            Some(answer) => answer.map_err(|code| tonic::Status::new(code, "scripted")),
            None => std::future::pending().await,
        }
    }

    async fn flush_cache(&self, _timeout_s: f32) -> Result<AdminAnswer, tonic::Status> {
        unscripted()
    }

    async fn start_profile(&self, _options: &ProfileOptions) -> Result<AdminAnswer, tonic::Status> {
        unscripted()
    }

    async fn stop_profile(&self) -> Result<AdminAnswer, tonic::Status> {
        unscripted()
    }

    async fn model_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
        unscripted()
    }

    async fn server_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
        unscripted()
    }

    async fn subscribe_kv_events(
        &self,
        _start_seq: u64,
    ) -> Result<tonic::Streaming<KvEventBatch>, tonic::Status> {
        unscripted()
    }

    async fn subscribe_load_records(&self) -> Result<LoadRecordStream, tonic::Status> {
        unscripted()
    }
}

#[derive(Debug)]
struct NeverLoads;

#[async_trait::async_trait]
impl LoadSource for NeverLoads {
    async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status> {
        std::future::pending().await
    }
}

#[derive(Debug)]
struct Hands(Arc<Scripted>);

#[async_trait::async_trait]
impl EngineConnector for Hands {
    async fn connect_grpc(
        &self,
        _base_url: &str,
        _runtime: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, String> {
        Ok(Arc::clone(&self.0) as Arc<dyn EngineConnection>)
    }

    async fn connect_zmq(&self, _link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        Err("the case scripts no ZMQ link".to_string())
    }

    async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
        Ok(())
    }

    async fn http_load_source(
        &self,
        _base_url: &str,
        _runtime: RuntimeType,
    ) -> Option<Arc<dyn LoadSource>> {
        Some(Arc::new(NeverLoads))
    }
}

fn scripted(script: impl IntoIterator<Item = Step>) -> Arc<dyn EngineConnector> {
    Arc::new(Hands(Arc::new(Scripted(Mutex::new(
        script.into_iter().collect(),
    )))))
}

fn worker_on(
    url: &str,
    mode: ConnectionMode,
    runtime: RuntimeType,
    connector: Arc<dyn EngineConnector>,
) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(mode)
            .runtime_type(runtime)
            .model(ModelCard::new("a"))
            .engine_connector(connector)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    )
}

fn connected(url: &str, connector: Arc<dyn EngineConnector>) -> Arc<dyn Worker> {
    worker_on(url, ConnectionMode::Grpc, RuntimeType::Vllm, connector)
}

async fn spawn_page(status: StatusCode, body: &'static str) -> String {
    let app = axum::Router::new().route(
        "/metrics",
        axum::routing::get(move || async move { (status, body) }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind the page");
    let addr = listener.local_addr().expect("the page's address");
    #[expect(
        clippy::disallowed_methods,
        reason = "test stub server lives for the duration of the test process"
    )]
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve the page");
    });
    format!("http://{addr}")
}

async fn closed_address() -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    format!("http://{}", listener.local_addr().expect("an address"))
}

fn no_table_worker(url: &str) -> Arc<dyn Worker> {
    worker_on(
        url,
        ConnectionMode::Http,
        RuntimeType::Unspecified,
        Arc::new(SourceConnector::default()),
    )
}

fn clientless(url: &str, runtime: RuntimeType, rank: Option<(usize, usize)>) -> Arc<dyn Worker> {
    let mut builder = BasicWorkerBuilder::new(url)
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .runtime_type(runtime)
        .model(ModelCard::new("a"))
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        });
    if let Some((rank, size)) = rank {
        builder = builder.dp_config(rank, size);
    }
    let mut worker = builder.build();
    worker.http_client = Arc::new(LazyHttpClient::unbuildable());
    Arc::new(worker)
}

#[derive(Clone, Copy)]
enum Cut {
    Stalls,
    Closes,
}

async fn request_head(socket: &mut tokio::net::TcpStream) -> Option<String> {
    let mut head = Vec::new();
    let mut chunk = [0u8; 1024];
    while !head.windows(4).any(|end| end == b"\r\n\r\n") {
        match socket.read(&mut chunk).await {
            Ok(0) | Err(_) => return None,
            Ok(read) => head.extend_from_slice(&chunk[..read]),
        }
    }
    Some(String::from_utf8_lossy(&head).into_owned())
}

async fn spawn_cutting(cut: Cut) -> (String, Arc<Notify>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind the cutting engine");
    let addr = listener.local_addr().expect("its address");
    let asked = Arc::new(AtomicUsize::new(0));
    let sent_half = Arc::new(Notify::new());
    let told = Arc::clone(&sent_half);
    let whole = format!(
        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{NATIVE_DP_BODY}",
        NATIVE_DP_BODY.len()
    );
    let serve = move |mut socket: tokio::net::TcpStream| {
        let (asked, whole, told) = (Arc::clone(&asked), whole.clone(), Arc::clone(&told));
        async move {
            while let Some(head) = request_head(&mut socket).await {
                let answer = if !head.starts_with("GET /v1/loads") {
                    "HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\n\r\n"
                } else if asked.fetch_add(1, Ordering::SeqCst) == 0 {
                    whole.as_str()
                } else {
                    let half = &whole[..whole.len() - NATIVE_DP_BODY.len() / 2];
                    socket.write_all(half.as_bytes()).await.expect("half");
                    told.notify_one();
                    match cut {
                        Cut::Stalls => std::future::pending().await,
                        Cut::Closes => return,
                    }
                };
                socket.write_all(answer.as_bytes()).await.expect("answer");
            }
        }
    };
    #[expect(
        clippy::disallowed_methods,
        reason = "test stub server lives for the duration of the test process"
    )]
    tokio::spawn(async move {
        while let Ok((socket, _)) = listener.accept().await {
            tokio::spawn(serve(socket));
        }
    });
    (format!("http://{addr}"), sent_half)
}

async fn fetch_twice(counts: &PollCounts, url: &str) {
    let memo = DashMap::new();
    let ranks = two_ranks(url);
    for _ in 0..2 {
        WorkerMonitor::fetch_engine_loads(ranks.clone(), ConnectionMode::Http, &memo, counts).await;
    }
}

async fn fetch(counts: &PollCounts, worker: &Arc<dyn Worker>) {
    fetch_engine(counts, vec![Arc::clone(worker)]).await;
}

async fn fetch_engine(counts: &PollCounts, members: Vec<Arc<dyn Worker>>) {
    let memo = DashMap::new();
    let mode = *members[0].connection_mode();
    WorkerMonitor::fetch_engine_loads(members, mode, &memo, counts).await;
}

fn two_ranks(url: &str) -> Vec<Arc<dyn Worker>> {
    vec![gauge_dp_worker(url, 0, 2), gauge_dp_worker(url, 1, 2)]
}

#[tokio::test(start_paused = true)]
async fn a_fetch_over_a_connection_counts_its_failure_by_its_reason() {
    let counts = PollCounts::default();
    let engine = connected(
        "grpc://engine-a.invalid:50051",
        scripted([
            Some(Ok(host_answer(1))),
            Some(Err(tonic::Code::Unimplemented)),
            Some(Err(tonic::Code::Unavailable)),
            Some(Err(tonic::Code::InvalidArgument)),
        ]),
    );
    for _ in 0..5 {
        fetch(&counts, &engine).await;
    }
    let refused = SourceConnector::keeping(None) as Arc<dyn EngineConnector>;
    fetch(
        &counts,
        &connected("grpc://engine-b.invalid:50051", refused),
    )
    .await;
    fetch(
        &counts,
        &silent_worker("grpc://engine-c.invalid:50051", "a"),
    )
    .await;
    assert_eq!(
        counts.totals(),
        PollTotals {
            poll_failures: FailureTotals {
                transport: 2,
                answer: 1,
                deadline: 2,
                unsupported: 1,
                ..FailureTotals::default()
            },
            values_dropped: 1,
            ..PollTotals::default()
        }
    );

    let no_member = WorkerMonitor::fetch_backend_load(&[]).await;
    assert_eq!(no_member.err(), Some(FetchFailure::Client));
    let over_http = gauge_worker("http://engine-d.invalid:8000");
    let no_client = WorkerMonitor::fetch_backend_load(&[over_http]).await;
    assert_eq!(no_client.err(), Some(FetchFailure::Client));
}

fn rank_on(
    rank: usize,
    mode: ConnectionMode,
    link: impl FnOnce(BasicWorkerBuilder) -> BasicWorkerBuilder,
) -> Arc<dyn Worker> {
    let builder = BasicWorkerBuilder::new("grpc://engine-ranks.invalid:50051")
        .connection_mode(mode)
        .model(ModelCard::new("a"))
        .dp_config(rank, 2)
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        });
    Arc::new(link(builder).build())
}

fn monitor_of(
    ranks: &[Arc<dyn Worker>],
    mode: ConnectionMode,
) -> (Arc<WorkerMonitor>, WorkerGroupKey) {
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        10,
        false,
        false,
    ));
    for rank in ranks {
        rank.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(rank)).expect("registered");
        liveness::on_contact_failed(rank, "before the poll");
    }
    let group = WorkerGroupKey {
        model_id: "a".to_string(),
        worker_type: WorkerType::Regular,
        connection_mode: mode,
    };
    (monitor, group)
}

async fn poll_once(ranks: &[Arc<dyn Worker>], mode: ConnectionMode) -> Arc<WorkerMonitor> {
    let (monitor, group) = monitor_of(ranks, mode);
    let now = tokio::time::Instant::now().into_std();
    poll_group_once(&monitor, &group, monitor.interval(), now).await;
    monitor
}

#[tokio::test(start_paused = true)]
async fn a_poll_asks_each_grpc_rank_over_its_own_connection() {
    for broken in 0..2 {
        let ranks = [0, 1].map(|rank| {
            let answer = if rank == broken {
                Err(tonic::Code::Unavailable)
            } else {
                Ok(host_answer(2))
            };
            rank_on(rank, ConnectionMode::Grpc, |builder| {
                builder.engine_connector(scripted([Some(answer)]))
            })
        });
        let monitor = poll_once(&ranks, ConnectionMode::Grpc).await;
        let snapshot = monitor.load_snapshot();
        for (rank, worker) in ranks.iter().enumerate() {
            let runtime = worker.runtime_state().expect("runtime");
            assert_eq!(
                runtime.transport_failure_pending(),
                rank == broken,
                "rank {rank}, with the connection of rank {broken} broken"
            );
            let read = snapshot.get(worker.url()).map(|report| {
                let running = |load: &SchedulerLoadSnapshot| (load.dp_rank, load.num_running_reqs);
                report.loads.iter().map(running).collect::<Vec<_>>()
            });
            let own = vec![(rank as i32, 41 + 2 * rank as i32)];
            assert_eq!(read, (rank != broken).then_some(own), "rank {rank}");
        }
        assert_eq!(monitor.poll_counts.totals().poll_failures.transport, 1);
    }
}

#[tokio::test(start_paused = true)]
async fn a_grpc_rank_that_hangs_delays_no_other_rank() {
    let answers = || Some(Ok(host_answer(2)));
    let scripts = [vec![], vec![answers(), answers()]];
    let mut rank = 0..;
    let ranks = scripts.map(|script| {
        let rank = rank.next().expect("a rank");
        rank_on(rank, ConnectionMode::Grpc, |builder| {
            builder.engine_connector(scripted(script))
        })
    });
    let (monitor, group) = monitor_of(&ranks, ConnectionMode::Grpc);
    let mut open = OpenFetches::new(&monitor);
    let tick = Duration::from_millis(100);
    for asked in [2, 3] {
        let now = tokio::time::Instant::now();
        let ends = Some(now + tick);
        poll_group(
            &monitor,
            &group,
            tick,
            now.into_std(),
            &mut open,
            ends,
            None,
        )
        .await;
        let snapshot = monitor.load_snapshot();
        let sampled = snapshot.report(ranks[1].url()).map(|(_, at)| at);
        assert_eq!(sampled, Some(now.into_std()), "rank 1 is read on this tick");
        assert!(snapshot.get(ranks[0].url()).is_none());
        assert_eq!(monitor.poll_totals().polls, asked, "rank 0 is asked once");
    }
}

#[tokio::test(start_paused = true)]
async fn a_poll_asks_a_zmq_group_once_for_every_rank() {
    let once = Mutex::new(VecDeque::from([Some(Ok(host_answer(2)))]));
    let engine: Arc<dyn EngineConnection> = Arc::new(Scripted(once));
    let shared = Arc::new(EngineConnectionCache::new(OnceCell::from(engine)));
    let ranks = [0, 1].map(|rank| {
        rank_on(rank, ConnectionMode::Zmq, |builder| {
            builder.shared_engine_connection(Arc::clone(&shared))
        })
    });
    let monitor = poll_once(&ranks, ConnectionMode::Zmq).await;
    for worker in &ranks {
        let runtime = worker.runtime_state().expect("runtime");
        assert!(!runtime.transport_failure_pending(), "one connection");
        assert!(monitor.load_snapshot().get(worker.url()).is_some());
    }
}

#[tokio::test]
async fn a_read_over_http_counts_a_report_or_its_failure_by_its_reason() {
    let counts = PollCounts::default();
    let native = spawn_engine(StatusCode::OK, NATIVE_BODY).await;
    fetch(&counts, &gauge_worker(&native.url)).await;
    let gauges = spawn_engine(StatusCode::NOT_FOUND, "").await;
    fetch(&counts, &gauge_worker(&gauges.url)).await;
    let hosted = SourceConnector::keeping(Some(host_answer(1)));
    fetch(
        &counts,
        &hosted_worker("http://engine-a.invalid:8000", &hosted, None),
    )
    .await;
    let ranked = spawn_engine(StatusCode::OK, NATIVE_DP_BODY).await;
    fetch_engine(&counts, two_ranks(&ranked.url)).await;
    assert_eq!(
        counts.totals(),
        PollTotals {
            scrapes: 4,
            values_dropped: 1,
            ..PollTotals::default()
        },
        "four reports, and the one nameless value of the source's answer"
    );

    let refusing = spawn_page(StatusCode::INTERNAL_SERVER_ERROR, "").await;
    fetch(&counts, &gauge_worker(&refusing)).await;
    let bare = spawn_page(StatusCode::OK, "up 1\n").await;
    fetch(&counts, &gauge_worker(&bare)).await;
    fetch(&counts, &gauge_worker(&closed_address().await)).await;
    let second = worker_on(
        &bare,
        ConnectionMode::Http,
        RuntimeType::Sglang,
        Arc::new(SourceConnector::default()),
    );
    fetch(&counts, &second).await;
    fetch(&counts, &no_table_worker(&gauges.url)).await;
    fetch(&counts, &gauge_dp_worker(&gauges.url, 1, 2)).await;
    fetch_engine(&counts, two_ranks(&gauges.url)).await;
    let unread = SourceConnector::keeping(None);
    fetch(
        &counts,
        &hosted_worker("http://engine-b.invalid:8000", &unread, None),
    )
    .await;
    assert_eq!(
        counts.totals().scrape_failures,
        FailureTotals {
            transport: 1,
            answer: 2,
            no_load: 2,
            unsupported: 3,
            ..FailureTotals::default()
        }
    );
    assert_eq!(counts.totals().poll_failures, FailureTotals::default());
}

#[tokio::test]
async fn a_native_read_that_fails_counts_its_reason_once_an_engine() {
    let counts = PollCounts::default();
    let closed = closed_address().await;
    fetch(&counts, &gauge_dp_worker(&closed, 1, 2)).await;
    fetch(&counts, &no_table_worker(&closed)).await;
    let ranks = two_ranks(&closed);
    let answers =
        WorkerMonitor::fetch_engine_loads(ranks, ConnectionMode::Http, &DashMap::new(), &counts)
            .await;
    assert!(
        matches!(answers.as_slice(), [(_, None), (_, None)]),
        "each rank's report is missing"
    );
    let unreached = FailureTotals {
        transport: 3,
        ..FailureTotals::default()
    };
    assert_eq!(counts.totals().scrape_failures, unreached);

    let refusing = spawn_engine(StatusCode::INTERNAL_SERVER_ERROR, "").await;
    fetch(&counts, &gauge_dp_worker(&refusing.url, 1, 2)).await;
    fetch(&counts, &no_table_worker(&refusing.url)).await;
    fetch_engine(&counts, two_ranks(&refusing.url)).await;
    let refused = FailureTotals {
        answer: 3,
        ..unreached
    };
    assert_eq!(counts.totals().scrape_failures, refused);

    let turning = spawn_backend(
        &[(StatusCode::NOT_FOUND, "")],
        &[
            (StatusCode::OK, NATIVE_DP_BODY),
            (StatusCode::OK, UNREADABLE_NATIVE_BODY),
        ],
    )
    .await;
    fetch_twice(&counts, &turning.url).await;
    assert_eq!(
        counts.totals(),
        PollTotals {
            scrapes: 1,
            scrape_failures: FailureTotals {
                answer: 4,
                ..unreached
            },
            ..PollTotals::default()
        },
        "the route answered once: its unread body is one bad answer"
    );

    fetch_twice(&counts, &spawn_cutting(Cut::Closes).await.0).await;
    let strange = spawn_engine(StatusCode::OK, UNREADABLE_NATIVE_BODY).await;
    fetch_twice(&counts, &strange.url).await;
    assert_eq!(
        counts.totals(),
        PollTotals {
            scrapes: 2,
            scrape_failures: FailureTotals {
                transport: 4,
                answer: 5,
                unsupported: 1,
                ..FailureTotals::default()
            },
            ..PollTotals::default()
        },
        "a cut body, then a strange one and the route it leaves absent"
    );
}

#[tokio::test]
async fn a_native_read_that_fails_leaves_a_route_that_never_answered() {
    let counts = PollCounts::default();
    let (cutting, _) = spawn_cutting(Cut::Closes).await;
    fetch_engine(&counts, two_ranks(&cutting)).await;
    fetch_twice(&counts, &cutting).await;
    assert_eq!(
        counts.totals(),
        PollTotals {
            scrapes: 1,
            scrape_failures: FailureTotals {
                transport: 2,
                ..FailureTotals::default()
            },
            ..PollTotals::default()
        },
        "the second fetch asks the route again: no fetch finds it absent"
    );
}

#[tokio::test]
async fn a_native_body_that_stalls_behind_its_headers_counts_a_deadline() {
    let counts = PollCounts::default();
    let (stalling, sent_half) = spawn_cutting(Cut::Stalls).await;
    let timeout = async {
        sent_half.notified().await;
        for _ in 0..16 {
            tokio::task::yield_now().await;
        }
        tokio::time::pause();
        tokio::time::advance(REQUEST_TIMEOUT + Duration::from_secs(1)).await;
    };
    tokio::join!(fetch_twice(&counts, &stalling), timeout);
    assert_eq!(
        counts.totals(),
        PollTotals {
            scrapes: 1,
            scrape_failures: FailureTotals {
                deadline: 1,
                ..FailureTotals::default()
            },
            ..PollTotals::default()
        }
    );
}

#[tokio::test(start_paused = true)]
async fn a_read_over_http_that_a_timeout_ends_counts_a_deadline() {
    let counts = PollCounts::default();
    // A listener that takes no connection: the request is sent and nothing answers it.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let mute = format!("http://{}", listener.local_addr().expect("an address"));
    fetch(&counts, &gauge_worker(&mute)).await;
    fetch(&counts, &gauge_dp_worker(&mute, 1, 2)).await;
    let never = worker_on(
        "http://engine-a.invalid:8000",
        ConnectionMode::Http,
        RuntimeType::Vllm,
        scripted([]),
    );
    fetch(&counts, &never).await;
    let late = SourceConnector::keeping(Some(host_answer(1)));
    late.silent_asks.store(1, Ordering::Relaxed);
    fetch(
        &counts,
        &hosted_worker("http://engine-b.invalid:8000", &late, None),
    )
    .await;
    assert_eq!(
        counts.totals(),
        PollTotals {
            scrape_failures: FailureTotals {
                deadline: 3,
                client: 1,
                ..FailureTotals::default()
            },
            ..PollTotals::default()
        }
    );
    drop(listener);
}

#[tokio::test]
async fn a_read_of_a_worker_with_no_client_counts_the_hosts_failure() {
    let counts = PollCounts::default();
    let url = "http://engine-a.invalid:8000";
    fetch(&counts, &clientless(url, RuntimeType::Vllm, None)).await;
    fetch(&counts, &clientless(url, RuntimeType::Sglang, None)).await;
    fetch(&counts, &clientless(url, RuntimeType::Vllm, Some((1, 2)))).await;
    let memo = DashMap::new();
    let no_table = clientless(url, RuntimeType::Unspecified, None);
    for _ in 0..2 {
        let read = vec![Arc::clone(&no_table)];
        WorkerMonitor::fetch_engine_loads(read, ConnectionMode::Http, &memo, &counts).await;
    }
    assert!(
        memo.get(no_table.url())
            .is_none_or(|file| file.memo == NativeLoadsMemo::default()),
        "neither read files a route as absent"
    );
    let ranks = vec![
        clientless(url, RuntimeType::Vllm, Some((0, 2))),
        clientless(url, RuntimeType::Vllm, Some((1, 2))),
    ];
    let answers =
        WorkerMonitor::fetch_engine_loads(ranks, ConnectionMode::Http, &DashMap::new(), &counts)
            .await;
    assert!(
        matches!(answers.as_slice(), [(_, None), (_, None)]),
        "each rank's report is missing"
    );
    assert_eq!(
        counts.totals(),
        PollTotals {
            scrape_failures: FailureTotals {
                client: 6,
                ..FailureTotals::default()
            },
            ..PollTotals::default()
        }
    );
}

#[tokio::test]
async fn a_tick_reads_the_next_worker_behind_one_with_no_client() {
    let (registry, monitor) = monitor_with_readers(LoadReaders::Blind);
    let page = spawn_engine(StatusCode::OK, NATIVE_BODY).await;
    let unasked = clientless("http://engine-a.invalid:8000", RuntimeType::Vllm, None);
    let answering = gauge_worker(&page.url);
    for worker in [&unasked, &answering] {
        worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(worker)).unwrap();
    }
    let key = WorkerGroupKey {
        model_id: "a".to_string(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Http,
    };
    poll_group_once(&monitor, &key, Duration::from_secs(10), Instant::now()).await;
    assert_eq!(
        monitor.poll_totals(),
        PollTotals {
            scrapes: 1,
            scrape_failures: FailureTotals {
                client: 1,
                ..FailureTotals::default()
            },
            rows: 1,
            ..PollTotals::default()
        }
    );
    assert_eq!(page.probes.load(Ordering::SeqCst), 1, "the engine's route");
}

#[tokio::test(start_paused = true)]
async fn a_poll_retracts_a_quiet_ranks_receipt_only_when_it_retracts_the_row() {
    use tokio::time;

    let interval = Duration::from_secs(10);
    let key = WorkerGroupKey {
        model_id: "a".to_owned(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Grpc,
    };
    for (version, keep) in [((1, 2), true), ((2, 1), true), ((2, 2), false)] {
        for listed in [0, 1] {
            let (registry, monitor) = monitor_with_readers(LoadReaders::Blind);
            let worker = connected(
                "grpc://engine.invalid:50051",
                scripted([Some(Ok(host_answer(2)))]),
            );
            worker.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(&worker)).expect("registered");
            let start = time::Instant::now().into_std();
            let push =
                |rank, at| monitor.apply_pushed_load(&worker, rank, &PushedRecord::default(), at);
            push(1, start);
            push(2, start);
            let poll = |count, total, at, version| {
                let mut answer = host_answer(count);
                answer.dp_rank_count = total;
                for row in &mut answer.loads {
                    row.max_total_num_tokens = 100;
                }
                monitor.reconcile_poll(
                    &mut [(Arc::clone(&worker), Some(answer))],
                    at,
                    Some(version),
                );
            };
            poll(2, 3, start + 2 * interval, (2, 2));
            let asked = if keep { interval } else { 3 * interval };
            poll(listed, listed, start + asked, version);
            let tick = start + 4 * interval;
            push(0, tick);
            monitor.flush_pushed();
            let snapshot = monitor.load_state.snapshot();
            let report = snapshot.get(worker.url()).expect("the active rank pushed");
            for (rank, present) in [(0, true), (1, keep), (2, false)] {
                assert_eq!(report.loads.iter().any(|row| row.dp_rank == rank), present);
                assert_eq!(monitor.has_receipt(worker.url(), rank), present);
            }
            poll_group_once(&monitor, &key, interval, tick).await;
            let counts = monitor.poll_totals();
            assert_eq!(
                (counts.fallbacks, counts.suppressed),
                if keep { (1, 0) } else { (0, 1) }
            );
        }
    }
}

/// A group's tick counts each worker's poll decision where the group is on
/// a connection: polled with no record on file, polled behind records that
/// went quiet, and left to its stream. It counts the rank rows it hands
/// the publish and the named values the bounds took out of the answers.
/// The tick of a group over HTTP counts no decision: its read is counted
/// by its outcome.
#[tokio::test]
async fn a_tick_counts_the_decisions_of_a_group_on_a_connection_and_its_rows() {
    let (registry, monitor) = monitor_with_readers(LoadReaders::Blind);
    let answering = || scripted([Some(Ok(host_answer(1)))]);
    let polled = connected("grpc://engine-a.invalid:50051", answering());
    let quiet = connected("grpc://engine-b.invalid:50051", answering());
    let pushing = connected("grpc://engine-c.invalid:50051", scripted([]));
    let page = spawn_engine(StatusCode::OK, NATIVE_BODY).await;
    let over_http = gauge_worker(&page.url);
    for worker in [&polled, &quiet, &pushing, &over_http] {
        worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(worker)).unwrap();
    }
    let key = |connection_mode| WorkerGroupKey {
        model_id: "a".to_string(),
        worker_type: WorkerType::Regular,
        connection_mode,
    };
    let interval = Duration::from_secs(10);
    let tick = Instant::now();
    let long_ago = tick
        .checked_sub(3 * interval)
        .expect("the clock is older than three intervals");
    let record = PushedRecord::requests(1, 0);
    monitor.apply_pushed_load(&quiet, 0, &record, long_ago);
    monitor.apply_pushed_load(&pushing, 0, &record, tick);
    assert_eq!(monitor.poll_totals(), PollTotals::default(), "no tick yet");

    poll_group_once(&monitor, &key(ConnectionMode::Grpc), interval, tick).await;
    let on_connection = PollTotals {
        polls: 1,
        fallbacks: 1,
        suppressed: 1,
        rows: 2,
        values_dropped: 2,
        ..PollTotals::default()
    };
    assert_eq!(monitor.poll_totals(), on_connection);

    poll_group_once(&monitor, &key(ConnectionMode::Http), interval, tick).await;
    assert_eq!(
        monitor.poll_totals(),
        PollTotals {
            scrapes: 1,
            rows: 3,
            ..on_connection
        }
    );
}
