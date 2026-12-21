use std::net::SocketAddr;

#[cfg(unix)]
use smg_grand_central::{
    document::PolicySpec,
    engine::{AdmissionResult, InProcess},
};
#[cfg(unix)]
use smg_worker::{health::liveness, runtime::StallReason, test_support::RefusedAddress};
use tokio::sync::Notify;
#[cfg(unix)]
use tokio::{net::TcpStream, sync::watch};

use super::*;
#[cfg(unix)]
use crate::routers::common::placement::hold::{engine_under, until};

#[cfg(unix)]
struct KillableProxy {
    address: RefusedAddress,
    kill: watch::Sender<bool>,
    accept_task: tokio::task::JoinHandle<()>,
    active_conns: Arc<AtomicUsize>,
}

#[cfg(unix)]
impl KillableProxy {
    #[expect(
        clippy::disallowed_methods,
        reason = "bounded test proxy; terminated by KillableProxy::kill"
    )]
    fn start(backend: SocketAddr) -> Self {
        let address = RefusedAddress::reserve();
        let listener = address.listen();
        let (kill, mut kill_rx) = watch::channel(false);
        let active_conns = Arc::new(AtomicUsize::new(0));
        let active = Arc::clone(&active_conns);
        let accept_task = tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = kill_rx.changed() => break,
                    accepted = listener.accept() => {
                        let Ok((mut inbound, _)) = accepted else { break };
                        let mut rx = kill_rx.clone();
                        let active = Arc::clone(&active);
                        active.fetch_add(1, Ordering::SeqCst);
                        tokio::spawn(async move {
                            if let Ok(mut outbound) = TcpStream::connect(backend).await {
                                tokio::select! {
                                    _ = rx.changed() => {}
                                    _ = tokio::io::copy_bidirectional(&mut inbound, &mut outbound) => {}
                                }
                            }
                            drop(inbound);
                            active.fetch_sub(1, Ordering::SeqCst);
                        });
                    }
                }
            }
            drop(listener);
        });
        Self {
            address,
            kill,
            accept_task,
            active_conns,
        }
    }

    fn port(&self) -> u16 {
        self.address.port()
    }

    async fn kill(self) -> RefusedAddress {
        let _ = self.kill.send(true);
        let _ = self.accept_task.await;
        until("proxy connections closed", || {
            self.active_conns.load(Ordering::SeqCst) == 0
        })
        .await;
        while TcpStream::connect(self.address.addr()).await.is_ok() {
            tokio::task::yield_now().await;
        }
        self.address
    }
}

#[derive(Clone)]
struct ParkScheduler {
    started: Arc<AtomicUsize>,
    park_first: usize,
    release: Arc<Notify>,
    fail_stream: Option<Status>,
}

#[tonic::async_trait]
impl TokenSpeedScheduler for ParkScheduler {
    type GenerateStream = GenStream;
    type SubscribeKvEventsStream = KvEventStream;
    type GetTokenizerStream = TokenizerStream;

    #[expect(
        clippy::disallowed_methods,
        reason = "test stub stream task ends on release or channel close"
    )]
    async fn generate(
        &self,
        request: TonicRequest<ts::GenerateRequest>,
    ) -> Result<TonicResponse<Self::GenerateStream>, Status> {
        let request = request.into_inner();
        let prompt_tokens = request
            .tokenized
            .map(|t| u32::try_from(t.input_ids.len()).unwrap_or(u32::MAX))
            .unwrap_or(1);
        let seq = self.started.fetch_add(1, Ordering::SeqCst);
        let park = seq < self.park_first;
        let release = Arc::clone(&self.release);
        let fail_stream = self.fail_stream.clone();
        let request_id = request.request_id;
        let (tx, rx) = mpsc::channel(4);
        tokio::spawn(async move {
            let mut frames = generate_frames(&request_id, prompt_tokens, 0).into_iter();
            if let Some(first) = frames.next() {
                if tx.send(first).await.is_err() {
                    return;
                }
            }
            if park {
                release.notified().await;
            }
            if let Some(status) = fail_stream {
                let _ = tx.send(Err(status)).await;
                return;
            }
            for frame in frames {
                if tx.send(frame).await.is_err() {
                    return;
                }
            }
        });
        Ok(TonicResponse::new(Box::pin(ReceiverStream::new(rx))))
    }

    async fn health_check(
        &self,
        _request: TonicRequest<ts::HealthCheckRequest>,
    ) -> Result<TonicResponse<ts::HealthCheckResponse>, Status> {
        Ok(TonicResponse::new(ts::HealthCheckResponse {
            healthy: true,
            message: "ok".to_string(),
        }))
    }

    async fn abort(
        &self,
        _request: TonicRequest<ts::AbortRequest>,
    ) -> Result<TonicResponse<ts::AbortResponse>, Status> {
        Ok(TonicResponse::new(ts::AbortResponse {
            success: true,
            message: String::new(),
        }))
    }

    async fn get_model_info(
        &self,
        _request: TonicRequest<ts::GetModelInfoRequest>,
    ) -> Result<TonicResponse<ts::GetModelInfoResponse>, Status> {
        Ok(TonicResponse::new(ts::GetModelInfoResponse {
            model_path: MODEL.to_string(),
            tokenizer_path: MODEL.to_string(),
            served_model_name: MODEL.to_string(),
            model_type: "mock".to_string(),
            architectures: vec!["MockForCausalLM".to_string()],
            max_context_length: 32768,
            max_req_input_len: 32768,
            vocab_size: 32000,
            eos_token_ids: vec![2],
            pad_token_id: 0,
            bos_token_id: 1,
            weight_version: "mock".to_string(),
            default_sampling_params_json: String::new(),
            supports_vision: false,
            ..Default::default()
        }))
    }

    async fn get_server_info(
        &self,
        _request: TonicRequest<ts::GetServerInfoRequest>,
    ) -> Result<TonicResponse<ts::GetServerInfoResponse>, Status> {
        Ok(TonicResponse::new(ts::GetServerInfoResponse {
            max_total_num_tokens: 1_000_000,
            tokenspeed_version: "mock".to_string(),
            ..Default::default()
        }))
    }

    async fn get_loads(
        &self,
        _request: TonicRequest<ts::GetLoadsRequest>,
    ) -> Result<TonicResponse<ts::GetLoadsResponse>, Status> {
        Ok(TonicResponse::new(ts::GetLoadsResponse::default()))
    }

    async fn subscribe_kv_events(
        &self,
        _request: TonicRequest<common::SubscribeKvEventsRequest>,
    ) -> Result<TonicResponse<Self::SubscribeKvEventsStream>, Status> {
        Err(Status::unimplemented("kv events disabled in test"))
    }

    async fn flush_cache(
        &self,
        _request: TonicRequest<common::FlushCacheRequest>,
    ) -> Result<TonicResponse<common::FlushCacheResponse>, Status> {
        Err(Status::unimplemented("flush cache disabled in test"))
    }

    async fn start_profile(
        &self,
        _request: TonicRequest<common::StartProfileRequest>,
    ) -> Result<TonicResponse<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("profile disabled in test"))
    }

    async fn stop_profile(
        &self,
        _request: TonicRequest<common::StopProfileRequest>,
    ) -> Result<TonicResponse<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("profile disabled in test"))
    }

    async fn get_tokenizer(
        &self,
        _request: TonicRequest<common::GetTokenizerRequest>,
    ) -> Result<TonicResponse<Self::GetTokenizerStream>, Status> {
        Err(Status::unimplemented("tokenizer stream disabled in test"))
    }
}

async fn spawn_park_server(scheduler: ParkScheduler) -> SocketAddr {
    let router = Server::builder().add_service(TokenSpeedSchedulerServer::new(scheduler));
    let (addr, _server) = serve_on_loopback(router).await;
    addr
}

#[cfg(unix)]
fn in_flight_limit_spec(limit: u32) -> PolicySpec {
    let spec = serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "default": {
                "filter": ["healthy"],
                "score": ["least-requests"],
                "pick": "best"
            }
        },
        "admissions": {
            "gate": {
                "load_limits": {
                    "single": [{
                        "limit": limit,
                        "metrics": [{"name": "sent.in_flight"}]
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": {"min": 1, "max": 5},
                    "queues": [{
                        "priority": -1,
                        "size": 4,
                        "timeout_ms": 60_000
                    }]
                }
            }
        },
        "bindings": [{
            "match": {"model": "*"},
            "profile": "default",
            "admission": "gate"
        }]
    });
    serde_json::from_value(spec).expect("valid policy spec")
}

#[cfg(unix)]
fn held_count(engine: &InProcess) -> u64 {
    let mut held = 0;
    engine.admission_counts(|count| {
        if matches!(count.result, AdmissionResult::Held) {
            held += count.count;
        }
    });
    held
}

fn chat_request() -> Arc<ChatCompletionRequest> {
    Arc::new(
        serde_json::from_value(serde_json::json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .expect("chat request"),
    )
}

#[cfg(unix)]
fn bulk_headers() -> http::HeaderMap {
    let mut headers = http::HeaderMap::new();
    headers.insert("x-smg-priority", http::HeaderValue::from_static("bulk"));
    headers
}

fn register_default_breaker_worker(registry: &WorkerRegistry, port: u16) -> Arc<dyn Worker> {
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(MODEL))
            .circuit_breaker_config(CircuitBreakerConfig::default())
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    registry
        .register(Arc::clone(&worker))
        .expect("register default-breaker worker");
    worker
}

#[cfg(unix)]
#[expect(
    clippy::disallowed_methods,
    reason = "bounded concurrent test requests joined within the test"
)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn held_request_released_by_dead_worker_is_sent_to_survivor_under_default_breaker() {
    let a_started = Arc::new(AtomicUsize::new(0));
    let b_started = Arc::new(AtomicUsize::new(0));
    let release_a = Arc::new(Notify::new());
    let release_b = Arc::new(Notify::new());

    let backend_a = spawn_park_server(ParkScheduler {
        started: Arc::clone(&a_started),
        park_first: usize::MAX,
        release: Arc::clone(&release_a),
        fail_stream: None,
    })
    .await;
    let backend_b = spawn_park_server(ParkScheduler {
        started: Arc::clone(&b_started),
        park_first: 2,
        release: Arc::clone(&release_b),
        fail_stream: None,
    })
    .await;
    let proxy_a = KillableProxy::start(backend_a);

    let registry = Arc::new(WorkerRegistry::new());
    let worker_a = register_default_breaker_worker(&registry, proxy_a.port());
    let worker_b = register_default_breaker_worker(&registry, backend_b.port());

    let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    let engine = engine_under(&registry, &in_flight_limit_spec(2));
    policies.set_engine(engine);
    tokio::task::yield_now().await;

    let deps = PipelineDeps::new(
        Arc::clone(&registry),
        Arc::clone(&policies),
        None,
        None,
        Duration::from_secs(60),
    );
    let pipeline = Arc::new(
        RequestPipeline::build(Endpoint::Chat, Mode::Regular, &deps).expect("chat pipeline"),
    );
    let comps = components(Arc::clone(&registry)).await;

    let mut standing = Vec::new();
    for expected in 1..=4usize {
        let p = Arc::clone(&pipeline);
        let c = Arc::clone(&comps);
        standing.push(tokio::spawn(async move {
            p.execute_chat_for_responses(chat_request(), None, None, MODEL.to_string(), c, None)
                .await
        }));
        until("standing request at worker", || {
            worker_a.load() + worker_b.load() == expected
                && a_started.load(Ordering::SeqCst) + b_started.load(Ordering::SeqCst) == expected
        })
        .await;
    }
    assert_eq!(worker_a.load(), 2);
    assert_eq!(worker_b.load(), 2);

    let waiting = {
        let p = Arc::clone(&pipeline);
        let c = Arc::clone(&comps);
        tokio::spawn(async move {
            p.execute_chat_for_responses(
                chat_request(),
                None,
                Some(bulk_headers()),
                MODEL.to_string(),
                c,
                None,
            )
            .await
        })
    };
    until("waiting request held in admission queue", || {
        held_count(engine) == 1
    })
    .await;

    let _refused_a = proxy_a.kill().await;

    let waiting_result = tokio::time::timeout(CASE_CAP, waiting)
        .await
        .expect("waiting finishes within cap")
        .expect("waiting task joined");
    assert!(
        waiting_result.is_ok(),
        "held request must succeed on survivor b instead of failing on dead a: {:?}",
        waiting_result.err().map(|r| r.status())
    );
    assert_eq!(b_started.load(Ordering::SeqCst), 3);
    assert_eq!(worker_a.stall_reason(), Some(StallReason::Unreachable));
    assert_eq!(worker_a.circuit_breaker_state(), CircuitState::Closed);

    liveness::on_contact(&worker_a);
    assert_eq!(worker_a.stall_reason(), None);

    release_b.notify_waiters();
    for handle in standing {
        let _ = tokio::time::timeout(CASE_CAP, handle)
            .await
            .expect("standing request settles");
    }
}

#[tokio::test]
async fn application_errors_do_not_veto_worker_under_default_breaker() {
    let a_started = Arc::new(AtomicUsize::new(0));
    let b_started = Arc::new(AtomicUsize::new(0));
    let addr_a = spawn_park_server(ParkScheduler {
        started: Arc::clone(&a_started),
        park_first: 0,
        release: Arc::new(Notify::new()),
        fail_stream: Some(Status::internal("application failure")),
    })
    .await;
    let addr_b = spawn_park_server(ParkScheduler {
        started: Arc::clone(&b_started),
        park_first: 0,
        release: Arc::new(Notify::new()),
        fail_stream: None,
    })
    .await;

    let registry = Arc::new(WorkerRegistry::new());
    let worker_a = register_default_breaker_worker(&registry, addr_a.port());
    let _worker_b = register_default_breaker_worker(&registry, addr_b.port());

    let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    let deps = PipelineDeps::new(
        Arc::clone(&registry),
        policies,
        None,
        None,
        Duration::from_secs(60),
    );
    let pipeline =
        RequestPipeline::build(Endpoint::Chat, Mode::Regular, &deps).expect("chat pipeline");
    let comps = components(Arc::clone(&registry)).await;

    for _ in 0..2 {
        let _ = pipeline
            .execute_chat_for_responses(
                chat_request(),
                None,
                None,
                MODEL.to_string(),
                Arc::clone(&comps),
                None,
            )
            .await;
    }

    assert!(
        a_started.load(Ordering::SeqCst) >= 1,
        "worker a handled a request"
    );
    assert_eq!(worker_a.stall_reason(), None);
    assert!(worker_a.is_available());
    assert_eq!(worker_a.circuit_breaker_state(), CircuitState::Closed);
}

#[derive(Debug)]
struct BreakerAtDrop {
    states: Mutex<Vec<CircuitState>>,
}

impl RequestCompletionSink for BreakerAtDrop {
    fn request_completed(&self, worker: &dyn Worker) {
        self.states
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(worker.circuit_breaker_state());
    }
}

#[tokio::test]
async fn collected_stream_breaker_charge_runs_before_load_guard_release() {
    let addr = spawn_park_server(ParkScheduler {
        started: Arc::new(AtomicUsize::new(0)),
        park_first: 0,
        release: Arc::new(Notify::new()),
        fail_stream: Some(Status::internal("stream application error")),
    })
    .await;

    let registry = Arc::new(WorkerRegistry::new());
    let worker = register_worker_with_breaker(&registry, addr.port(), 1);
    let sink = Arc::new(BreakerAtDrop {
        states: Mutex::new(Vec::new()),
    });
    worker.set_completion_sink(Some(Arc::clone(&sink) as Arc<dyn RequestCompletionSink>));

    let deps = PipelineDeps::new(
        Arc::clone(&registry),
        Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
        None,
        None,
        Duration::from_secs(60),
    );
    let pipeline =
        RequestPipeline::build(Endpoint::Chat, Mode::Regular, &deps).expect("chat pipeline");
    let comps = components(Arc::clone(&registry)).await;

    let Err(err) = pipeline
        .execute_chat_for_responses(chat_request(), None, None, MODEL.to_string(), comps, None)
        .await
    else {
        panic!("application error must fail the request");
    };
    assert_eq!(err.status(), http::StatusCode::INTERNAL_SERVER_ERROR);

    let observed = sink
        .states
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    assert_eq!(
        observed,
        vec![CircuitState::Open],
        "breaker must already be Open when load_guards drops"
    );
}
