use std::{
    any::Any,
    collections::VecDeque,
    net::SocketAddr,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
    time::Duration,
};

use smg_grpc_client::{
    common_proto as common, engine_load::LOAD_SECTIONS, engine_port, mlx_proto, sglang_proto,
    tokenspeed_proto, trtllm_proto, vllm_proto, MlxEngineClient, SglangSchedulerClient,
};
use smg_worker::{
    connection::engine::{EngineConnection, EngineConnector, NoConnector, ZmqLink},
    health::{
        circuit_breaker::{CircuitBreakerConfig, CircuitState},
        liveness,
    },
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    kv_events::{
        port::{BatchFacts, BatchOutcome, KvCursor, KvEventSink, ResyncReason},
        KvEventCollector, KvEventFeed, KvEventHost, SubscriptionKind,
    },
    labels::SUPPORTS_VISION_LABEL,
    runtime::StallReason,
    worker::{ConnectionMode, HealthCheckConfig, ProfileOptions, RuntimeType, WorkerType},
};
use tokio::sync::{mpsc, oneshot};
use tokio_stream::{
    wrappers::{ReceiverStream, TcpListenerStream},
    StreamExt,
};
use tonic::{transport::Server, Code, Request, Response, Status};

const READY: &str = "OK";
const NO_STREAM: &str = "SubscribeKvEvents RPC not supported for MLX backend";
const MODEL: &str = "scripted-model";

const FAMILIES: [(RuntimeType, &str, bool, bool, bool); 5] = [
    (RuntimeType::Sglang, "sglang", true, true, true),
    (RuntimeType::Vllm, "vllm", true, true, true),
    (RuntimeType::Trtllm, "trtllm", true, false, true),
    (RuntimeType::Mlx, "mlx", false, false, false),
    (RuntimeType::TokenSpeed, "tokenspeed", true, true, true),
];

fn stated_value() -> common::NamedValue {
    common::NamedValue {
        name: "queue_age".to_string(),
        unit: "ms".to_string(),
        value: 6.5,
        age_ms: Some(37),
    }
}

type EventStream = ReceiverStream<Result<common::KvEventBatch, Status>>;

#[derive(Default)]
struct Seen {
    calls: Mutex<Vec<&'static str>>,
    load_sections: Mutex<Vec<String>>,
    flush: Mutex<Option<f32>>,
    profile: Mutex<Option<common::StartProfileRequest>>,
    /// Every subscription request, in order.
    subscribes: Mutex<Vec<common::SubscribeKvEventsRequest>>,
    sub_replies: Mutex<VecDeque<Vec<Result<common::KvEventBatch, Status>>>>,
    /// What the next subscription streams, for as long as its sender lives.
    open_stream: Mutex<Option<mpsc::Receiver<Result<common::KvEventBatch, Status>>>>,
    /// Plain TokenSpeed generation requests as received over gRPC.
    tokenspeed_generated: Mutex<Vec<tokenspeed_proto::GenerateRequest>>,
}

fn lock<T>(held: &Mutex<T>) -> MutexGuard<'_, T> {
    held.lock().unwrap_or_else(PoisonError::into_inner)
}

#[derive(Clone)]
struct Engine {
    health: &'static str,
    seen: Arc<Seen>,
}

impl Engine {
    fn note(&self, call: &'static str) {
        lock(&self.seen.calls).push(call);
    }

    fn flushed(
        &self,
        request: Request<common::FlushCacheRequest>,
    ) -> Response<common::FlushCacheResponse> {
        *lock(&self.seen.flush) = Some(request.into_inner().timeout_s);
        Response::new(common::FlushCacheResponse {
            success: true,
            message: "flushed".to_string(),
        })
    }

    fn profile_started(
        &self,
        request: Request<common::StartProfileRequest>,
    ) -> Response<common::ProfileResponse> {
        *lock(&self.seen.profile) = Some(request.into_inner());
        Response::new(common::ProfileResponse {
            success: true,
            message: "started".to_string(),
        })
    }

    fn profile_stopped() -> Response<common::ProfileResponse> {
        Response::new(common::ProfileResponse {
            success: false,
            message: "none in flight".to_string(),
        })
    }

    async fn subscribed(
        &self,
        request: Request<common::SubscribeKvEventsRequest>,
    ) -> Result<Response<EventStream>, Status> {
        let asked = request.into_inner();
        let scripted = lock(&self.seen.sub_replies).pop_front();
        let (tx, rx) = mpsc::channel(4);
        match scripted {
            Some(items) => {
                for item in items {
                    let _ = tx.send(item).await;
                }
            }
            None => {
                let batch = common::KvEventBatch {
                    sequence_number: asked.start_sequence_number,
                    ..Default::default()
                };
                tx.send(Ok(batch))
                    .await
                    .map_err(|_| Status::internal("the stream's reader is gone"))?;
            }
        }
        let rx = lock(&self.seen.open_stream).take().unwrap_or(rx);
        lock(&self.seen.subscribes).push(asked);
        Ok(Response::new(ReceiverStream::new(rx)))
    }
}

#[expect(
    clippy::expect_used,
    reason = "a host that gives the engines no port stops the case"
)]
async fn engines(health: &'static str) -> (String, Arc<Seen>) {
    let engine = Engine {
        health,
        seen: Arc::default(),
    };
    let seen = Arc::clone(&engine.seen);
    let router = Server::builder()
        .add_service(
            sglang_proto::sglang_scheduler_server::SglangSchedulerServer::new(engine.clone()),
        )
        .add_service(vllm_proto::vllm_engine_server::VllmEngineServer::new(
            engine.clone(),
        ))
        .add_service(
            tokenspeed_proto::token_speed_scheduler_server::TokenSpeedSchedulerServer::new(
                engine.clone(),
            ),
        )
        .add_service(trtllm_proto::trtllm_service_server::TrtllmServiceServer::new(engine.clone()))
        .add_service(mlx_proto::mlx_engine_server::MlxEngineServer::new(engine));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a port");
    let addr = listener.local_addr().expect("the port's address");
    #[expect(
        clippy::disallowed_methods,
        reason = "scripted engines for one test; they live until the test process exits"
    )]
    tokio::spawn(router.serve_with_incoming(TcpListenerStream::new(listener)));
    (format!("http://{addr}"), seen)
}

/// Without a rank-expanded worker or a sticky placement override, the plain
/// request's pin reaches the scheduler intact, on both gRPC sending paths.
#[tokio::test]
async fn plain_tokenspeed_generate_keeps_the_clients_dp_rank_on_the_wire() {
    use openai_protocol::generate::GenerateRequest;
    use serde_json::json;
    use smg_grpc_client::TokenSpeedSchedulerClient;

    let (url, seen) = engines(READY).await;
    let client = TokenSpeedSchedulerClient::connect(&url)
        .await
        .expect("connect the TokenSpeed scheduler");
    for framed in [false, true] {
        for stream in [false, true] {
            for rank in [None, Some(0), Some(7)] {
                let body: GenerateRequest = serde_json::from_value(json!({
                    "model": MODEL, "input_ids": [1, 2, 3], "stream": stream,
                    "data_parallel_rank": rank
                }))
                .expect("plain request");
                let request = TokenSpeedSchedulerClient::build_plain_generate_request(
                    format!("plain-{framed}-{stream}-{rank:?}"),
                    &body,
                    None,
                    vec![1, 2, 3],
                )
                .expect("build TokenSpeed request");
                let mut response = if framed {
                    client.generate_framed(request).await
                } else {
                    client.generate(request).await
                }
                .expect("scheduler took the request");
                assert!(response.next().await.is_none(), "a clean scripted end");
                let received = lock(&seen.tokenspeed_generated)
                    .last()
                    .cloned()
                    .expect("scheduler recorded the request");
                assert_eq!(received.stream, stream);
                assert_eq!(
                    received.data_parallel_rank, rank,
                    "framed={framed}, stream={stream}"
                );
            }
        }
    }
    assert_eq!(lock(&seen.tokenspeed_generated).len(), 12);
}

/// The port of `runtime`'s family at `url`.
#[expect(
    clippy::panic,
    reason = "a family that does not connect stops the case, by the runtime's name"
)]
async fn connect(url: &str, runtime: RuntimeType) -> Arc<dyn EngineConnection> {
    engine_port::connect(url, runtime)
        .await
        .unwrap_or_else(|reason| panic!("no connection for {runtime}: {reason}"))
}

fn assert_refused<T>(answer: Result<T, Status>, words: &str, seen: &Seen, served: usize) {
    let status = answer.err();
    assert_eq!(status.as_ref().map(Status::code), Some(Code::Unimplemented));
    assert_eq!(status.as_ref().map(Status::message), Some(words));
    assert_eq!(lock(&seen.calls).len(), served, "an engine was asked");
}

fn assert_lacks<T>(answer: Result<T, Status>, call: &str, seen: &Seen, served: usize) {
    let words = format!("{call} RPC not supported for this backend");
    assert_refused(answer, &words, seen, served);
}

#[tokio::test]
async fn each_runtime_connects_to_its_own_family() {
    let (url, seen) = engines(READY).await;
    for (runtime, family, ..) in FAMILIES {
        let port = connect(&url, runtime).await;
        port.health_answer().await.expect("a health answer");
        let served = lock(&seen.calls).last().copied();
        assert_eq!(
            served.and_then(|call| call.split_once(' ')),
            Some((family, "HealthCheck")),
            "{runtime}"
        );
        assert!(port.is_alive(), "{runtime}");
        assert!(port.carries_admin_calls(), "{runtime}");
    }
}

#[tokio::test]
async fn a_runtime_with_no_grpc_family_is_refused_by_name() {
    let (url, seen) = engines(READY).await;
    for runtime in [
        RuntimeType::Unspecified,
        RuntimeType::Generic,
        RuntimeType::External,
    ] {
        let refused = engine_port::connect(&url, runtime).await.err();
        assert_eq!(refused, Some(format!("Unknown runtime type: {runtime}")));
    }
    assert!(lock(&seen.calls).is_empty());
}

#[tokio::test]
async fn a_health_answer_carries_the_engines_verdict_and_its_words() {
    for health in [READY, "loading"] {
        let (url, _seen) = engines(health).await;
        for (runtime, ..) in FAMILIES {
            let port = connect(&url, runtime).await;
            let answer = port.health_answer().await.expect("a health answer");
            assert_eq!(
                (answer.healthy, answer.message.as_str()),
                (health == READY, health),
                "{runtime}"
            );
            let verdict = port.health_check().await.expect("a verdict");
            assert_eq!(verdict, health == READY, "{runtime}");
        }
    }
}

#[tokio::test]
async fn a_load_read_asks_every_section_and_answers_the_ranks() {
    let (url, seen) = engines(READY).await;
    for (runtime, _, loads, ..) in FAMILIES {
        let port = connect(&url, runtime).await;
        let served = lock(&seen.calls).len();
        let answer = port.get_loads().await;
        if loads {
            let answer = answer.expect("a load answer");
            assert_eq!(answer.dp_rank_count, 1, "{runtime}");
            let running: Vec<_> = answer
                .loads
                .iter()
                .map(|rank| rank.num_running_reqs)
                .collect();
            assert_eq!(running, [3], "{runtime}");
            let values: Vec<_> = answer
                .loads
                .iter()
                .flat_map(|rank| &rank.values)
                .map(|value| (&*value.name, &*value.unit, value.value, value.age_ms))
                .collect();
            let stated: &[(&str, &str, f64, Option<u32>)] = if runtime == RuntimeType::Trtllm {
                &[]
            } else {
                &[("queue_age", "ms", 6.5, Some(37))]
            };
            assert_eq!(values, stated, "{runtime}");
            assert_eq!(*lock(&seen.load_sections), LOAD_SECTIONS, "{runtime}");
            lock(&seen.load_sections).clear();
        } else {
            assert_lacks(answer, "GetLoads", &seen, served);
        }
    }
}

#[tokio::test]
async fn the_admin_calls_answer_the_engine_or_unimplemented() {
    let (url, seen) = engines(READY).await;
    let options = ProfileOptions {
        output_dir: Some("/tmp/profile".to_string()),
        start_step: Some(2),
        num_steps: Some(5),
        activities: Some(vec!["CPU".to_string()]),
        with_stack: Some(true),
        record_shapes: Some(false),
        profile_by_stage: true,
    };
    for (runtime, _, _, admin, _) in FAMILIES {
        let port = connect(&url, runtime).await;
        let served = lock(&seen.calls).len();
        if admin {
            let flushed = port.flush_cache(1.5).await.expect("a flush answer");
            assert_eq!(
                (flushed.success, flushed.message.as_str()),
                (true, "flushed")
            );
            assert_eq!(lock(&seen.flush).take(), Some(1.5), "{runtime}");
            let started = port.start_profile(&options).await.expect("a start answer");
            assert_eq!(
                (started.success, started.message.as_str()),
                (true, "started")
            );
            let asked = common::StartProfileRequest {
                output_dir: Some("/tmp/profile".to_string()),
                start_step: Some(2),
                num_steps: Some(5),
                activities: vec!["CPU".to_string()],
                with_stack: Some(true),
                record_shapes: Some(false),
                profile_by_stage: true,
            };
            assert_eq!(lock(&seen.profile).take(), Some(asked), "{runtime}");
            let stopped = port.stop_profile().await.expect("a stop answer");
            assert_eq!(
                (stopped.success, stopped.message.as_str()),
                (false, "none in flight"),
                "{runtime}"
            );
            assert_eq!(lock(&seen.calls).len(), served + 3, "{runtime}");
        } else {
            assert_lacks(port.flush_cache(1.5).await, "FlushCache", &seen, served);
            assert_lacks(
                port.start_profile(&options).await,
                "StartProfile",
                &seen,
                served,
            );
            assert_lacks(port.stop_profile().await, "StopProfile", &seen, served);
        }
    }
}

#[tokio::test]
async fn the_label_reads_answer_what_the_engine_reports() {
    let (url, _seen) = engines(READY).await;
    for (runtime, model_key, server_key, server_value) in [
        (RuntimeType::Sglang, "served_model_name", "version", "1.0"),
        (
            RuntimeType::Vllm,
            "served_model_name",
            "kv_engine_id",
            "engine-1",
        ),
        (RuntimeType::Trtllm, "model_id", "version", "1.0"),
        (RuntimeType::Mlx, "served_model_name", "server_type", "grpc"),
        (
            RuntimeType::TokenSpeed,
            "served_model_name",
            "version",
            "1.0",
        ),
    ] {
        let port = connect(&url, runtime).await;
        let model = port.model_labels().await.expect("the model's labels");
        assert_eq!(
            model.get(model_key).map(String::as_str),
            Some(MODEL),
            "{runtime}"
        );
        // No scripted engine sets its vision field. One family's conversion
        // keeps an unset field as a verdict, and the others drop it.
        assert_eq!(
            model.contains_key(SUPPORTS_VISION_LABEL),
            runtime == RuntimeType::Vllm,
            "{runtime}"
        );
        let server = port.server_labels().await.expect("the server's labels");
        assert_eq!(
            server.get(server_key).map(String::as_str),
            Some(server_value),
            "{runtime}"
        );
        let engine_id = port.kv_engine_id().await.expect("the engine id's read");
        assert_eq!(
            engine_id.as_deref(),
            (runtime == RuntimeType::Vllm).then_some("engine-1"),
            "{runtime}"
        );
    }
}

#[tokio::test]
async fn an_event_subscription_asks_for_the_load_records_first() {
    let (url, seen) = engines(READY).await;
    for (runtime, _, _, _, streams) in FAMILIES {
        let port = connect(&url, runtime).await;
        let served = lock(&seen.calls).len();
        if streams {
            let mut events = port.subscribe_kv_events(7).await.expect("the events");
            let batch = events.message().await.expect("a read").expect("a batch");
            assert_eq!(batch.sequence_number, 7, "{runtime}");
            let mut loads = port.subscribe_load_records().await.expect("the records");
            loads.next().await.expect("a batch").expect("a read");
            let asked = [
                common::SubscribeKvEventsRequest {
                    start_sequence_number: 7,
                    load_records_before_first_batch: true,
                    loads_only: false,
                    content_hashes_only: false,
                    publisher_incarnation: 0,
                },
                common::SubscribeKvEventsRequest {
                    start_sequence_number: 0,
                    load_records_before_first_batch: true,
                    loads_only: true,
                    content_hashes_only: false,
                    publisher_incarnation: 0,
                },
            ];
            assert_eq!(
                std::mem::take(&mut *lock(&seen.subscribes)),
                asked,
                "{runtime}"
            );
        } else {
            assert_refused(port.subscribe_kv_events(7).await, NO_STREAM, &seen, served);
            assert_refused(
                port.subscribe_load_records().await,
                NO_STREAM,
                &seen,
                served,
            );
        }
    }
}

#[tokio::test]
async fn the_grpc_connector_connects_dials_and_refuses_the_host_local_wire() {
    let (url, seen) = engines(READY).await;
    let connector = engine_port::GrpcConnector;
    let port = connector
        .connect_grpc(&url, RuntimeType::Vllm)
        .await
        .unwrap_or_else(|reason| panic!("no connection: {reason}"));
    assert!(port.health_check().await.expect("a verdict"));
    assert_eq!(lock(&seen.calls).last().copied(), Some("vllm HealthCheck"));

    let served = lock(&seen.calls).len();
    let bound = Duration::from_secs(5);
    connector.dial_grpc(&url, bound).await.expect("the dial");
    assert_eq!(lock(&seen.calls).len(), served);
    let closed = {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("a port");
        format!(
            "http://{}",
            listener.local_addr().expect("the port's address")
        )
    };
    assert!(connector.dial_grpc(&closed, bound).await.is_err());

    let link = ZmqLink {
        base_url: "tcp://127.0.0.1:1".to_string(),
        model_id: MODEL.to_string(),
        runtime: RuntimeType::Vllm,
        worker_type: WorkerType::Regular,
        handshake_address: None,
        engine_count: None,
        pinned_by_rank: false,
        startup: bound,
        request_timeout: None,
    };
    let refused = connector.connect_zmq(link).await.err();
    assert_eq!(refused.as_deref(), Some(engine_port::NO_HOST_LOCAL_WIRE));
}

#[tonic::async_trait]
impl sglang_proto::sglang_scheduler_server::SglangScheduler for Engine {
    type GenerateStream = ReceiverStream<Result<sglang_proto::GenerateResponse, Status>>;

    async fn generate(
        &self,
        _request: Request<sglang_proto::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        Err(Status::unimplemented("not scripted"))
    }

    async fn embed(
        &self,
        _request: Request<sglang_proto::EmbedRequest>,
    ) -> Result<Response<sglang_proto::EmbedResponse>, Status> {
        Err(Status::unimplemented("not scripted"))
    }

    async fn health_check(
        &self,
        _request: Request<sglang_proto::HealthCheckRequest>,
    ) -> Result<Response<sglang_proto::HealthCheckResponse>, Status> {
        self.note("sglang HealthCheck");
        Ok(Response::new(sglang_proto::HealthCheckResponse {
            healthy: self.health == READY,
            message: self.health.to_string(),
        }))
    }

    async fn abort(
        &self,
        _request: Request<sglang_proto::AbortRequest>,
    ) -> Result<Response<sglang_proto::AbortResponse>, Status> {
        Err(Status::unimplemented("not scripted"))
    }

    async fn get_model_info(
        &self,
        _request: Request<sglang_proto::GetModelInfoRequest>,
    ) -> Result<Response<sglang_proto::GetModelInfoResponse>, Status> {
        self.note("sglang GetModelInfo");
        Ok(Response::new(sglang_proto::GetModelInfoResponse {
            served_model_name: MODEL.to_string(),
            ..Default::default()
        }))
    }

    async fn get_server_info(
        &self,
        _request: Request<sglang_proto::GetServerInfoRequest>,
    ) -> Result<Response<sglang_proto::GetServerInfoResponse>, Status> {
        self.note("sglang GetServerInfo");
        Ok(Response::new(sglang_proto::GetServerInfoResponse {
            sglang_version: "1.0".to_string(),
            ..Default::default()
        }))
    }

    async fn get_loads(
        &self,
        request: Request<sglang_proto::GetLoadsRequest>,
    ) -> Result<Response<sglang_proto::GetLoadsResponse>, Status> {
        self.note("sglang GetLoads");
        *lock(&self.seen.load_sections) = request.into_inner().include;
        Ok(Response::new(sglang_proto::GetLoadsResponse {
            dp_rank_count: 1,
            loads: vec![sglang_proto::SchedulerLoad {
                num_running_reqs: 3,
                values: vec![stated_value()],
                ..Default::default()
            }],
            ..Default::default()
        }))
    }

    async fn flush_cache(
        &self,
        request: Request<common::FlushCacheRequest>,
    ) -> Result<Response<common::FlushCacheResponse>, Status> {
        self.note("sglang FlushCache");
        Ok(self.flushed(request))
    }

    async fn start_profile(
        &self,
        request: Request<common::StartProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        self.note("sglang StartProfile");
        Ok(self.profile_started(request))
    }

    async fn stop_profile(
        &self,
        _request: Request<common::StopProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        self.note("sglang StopProfile");
        Ok(Self::profile_stopped())
    }

    type GetTokenizerStream = ReceiverStream<Result<common::GetTokenizerChunk, Status>>;

    async fn get_tokenizer(
        &self,
        _request: Request<common::GetTokenizerRequest>,
    ) -> Result<Response<Self::GetTokenizerStream>, Status> {
        Err(Status::unimplemented("not scripted"))
    }

    type SubscribeKvEventsStream = EventStream;

    async fn subscribe_kv_events(
        &self,
        request: Request<common::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        self.note("sglang SubscribeKvEvents");
        self.subscribed(request).await
    }

    async fn load_lo_ra_adapter(
        &self,
        _request: Request<sglang_proto::LoadLoRaAdapterRequest>,
    ) -> Result<Response<sglang_proto::LoadLoRaAdapterResponse>, Status> {
        Err(Status::unimplemented("not scripted"))
    }

    async fn unload_lo_ra_adapter(
        &self,
        _request: Request<sglang_proto::UnloadLoRaAdapterRequest>,
    ) -> Result<Response<sglang_proto::UnloadLoRaAdapterResponse>, Status> {
        Err(Status::unimplemented("not scripted"))
    }

    async fn list_loaded_lo_ra_adapters(
        &self,
        _request: Request<sglang_proto::ListLoadedLoRaAdaptersRequest>,
    ) -> Result<Response<sglang_proto::ListLoadedLoRaAdaptersResponse>, Status> {
        Err(Status::unimplemented("not scripted"))
    }
}

#[tonic::async_trait]
impl vllm_proto::vllm_engine_server::VllmEngine for Engine {
    type GenerateStream = ReceiverStream<Result<vllm_proto::GenerateResponse, Status>>;

    async fn generate(
        &self,
        _request: Request<vllm_proto::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        Err(Status::unimplemented("not scripted"))
    }

    async fn embed(
        &self,
        _request: Request<vllm_proto::EmbedRequest>,
    ) -> Result<Response<vllm_proto::EmbedResponse>, Status> {
        Err(Status::unimplemented("not scripted"))
    }

    async fn health_check(
        &self,
        _request: Request<vllm_proto::HealthCheckRequest>,
    ) -> Result<Response<vllm_proto::HealthCheckResponse>, Status> {
        self.note("vllm HealthCheck");
        Ok(Response::new(vllm_proto::HealthCheckResponse {
            healthy: self.health == READY,
            message: self.health.to_string(),
        }))
    }

    async fn flush_cache(
        &self,
        request: Request<common::FlushCacheRequest>,
    ) -> Result<Response<common::FlushCacheResponse>, Status> {
        self.note("vllm FlushCache");
        Ok(self.flushed(request))
    }

    async fn start_profile(
        &self,
        request: Request<common::StartProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        self.note("vllm StartProfile");
        Ok(self.profile_started(request))
    }

    async fn stop_profile(
        &self,
        _request: Request<common::StopProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        self.note("vllm StopProfile");
        Ok(Self::profile_stopped())
    }

    async fn abort(
        &self,
        _request: Request<vllm_proto::AbortRequest>,
    ) -> Result<Response<vllm_proto::AbortResponse>, Status> {
        Err(Status::unimplemented("not scripted"))
    }

    async fn get_model_info(
        &self,
        _request: Request<vllm_proto::GetModelInfoRequest>,
    ) -> Result<Response<vllm_proto::GetModelInfoResponse>, Status> {
        self.note("vllm GetModelInfo");
        Ok(Response::new(vllm_proto::GetModelInfoResponse {
            served_model_name: MODEL.to_string(),
            ..Default::default()
        }))
    }

    async fn get_server_info(
        &self,
        _request: Request<vllm_proto::GetServerInfoRequest>,
    ) -> Result<Response<vllm_proto::GetServerInfoResponse>, Status> {
        self.note("vllm GetServerInfo");
        Ok(Response::new(vllm_proto::GetServerInfoResponse {
            kv_engine_id: "engine-1".to_string(),
            ..Default::default()
        }))
    }

    async fn get_loads(
        &self,
        request: Request<vllm_proto::GetLoadsRequest>,
    ) -> Result<Response<vllm_proto::GetLoadsResponse>, Status> {
        self.note("vllm GetLoads");
        *lock(&self.seen.load_sections) = request.into_inner().include;
        Ok(Response::new(vllm_proto::GetLoadsResponse {
            dp_rank_count: 1,
            loads: vec![vllm_proto::SchedulerLoad {
                num_running_reqs: 3,
                values: vec![stated_value()],
                ..Default::default()
            }],
            ..Default::default()
        }))
    }

    type GetTokenizerStream = ReceiverStream<Result<common::GetTokenizerChunk, Status>>;

    async fn get_tokenizer(
        &self,
        _request: Request<common::GetTokenizerRequest>,
    ) -> Result<Response<Self::GetTokenizerStream>, Status> {
        Err(Status::unimplemented("not scripted"))
    }

    type SubscribeKvEventsStream = EventStream;

    async fn subscribe_kv_events(
        &self,
        request: Request<common::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        self.note("vllm SubscribeKvEvents");
        self.subscribed(request).await
    }
}

#[tonic::async_trait]
impl tokenspeed_proto::token_speed_scheduler_server::TokenSpeedScheduler for Engine {
    type GenerateStream = ReceiverStream<Result<tokenspeed_proto::GenerateResponse, Status>>;

    async fn generate(
        &self,
        request: Request<tokenspeed_proto::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        self.note("tokenspeed Generate");
        lock(&self.seen.tokenspeed_generated).push(request.into_inner());
        let (_tx, rx) = mpsc::channel(1);
        Ok(Response::new(ReceiverStream::new(rx)))
    }

    async fn health_check(
        &self,
        _request: Request<tokenspeed_proto::HealthCheckRequest>,
    ) -> Result<Response<tokenspeed_proto::HealthCheckResponse>, Status> {
        self.note("tokenspeed HealthCheck");
        Ok(Response::new(tokenspeed_proto::HealthCheckResponse {
            healthy: self.health == READY,
            message: self.health.to_string(),
        }))
    }

    async fn abort(
        &self,
        _request: Request<tokenspeed_proto::AbortRequest>,
    ) -> Result<Response<tokenspeed_proto::AbortResponse>, Status> {
        Err(Status::unimplemented("not scripted"))
    }

    async fn get_model_info(
        &self,
        _request: Request<tokenspeed_proto::GetModelInfoRequest>,
    ) -> Result<Response<tokenspeed_proto::GetModelInfoResponse>, Status> {
        self.note("tokenspeed GetModelInfo");
        Ok(Response::new(tokenspeed_proto::GetModelInfoResponse {
            served_model_name: MODEL.to_string(),
            ..Default::default()
        }))
    }

    async fn get_server_info(
        &self,
        _request: Request<tokenspeed_proto::GetServerInfoRequest>,
    ) -> Result<Response<tokenspeed_proto::GetServerInfoResponse>, Status> {
        self.note("tokenspeed GetServerInfo");
        Ok(Response::new(tokenspeed_proto::GetServerInfoResponse {
            tokenspeed_version: "1.0".to_string(),
            ..Default::default()
        }))
    }

    async fn get_loads(
        &self,
        request: Request<tokenspeed_proto::GetLoadsRequest>,
    ) -> Result<Response<tokenspeed_proto::GetLoadsResponse>, Status> {
        self.note("tokenspeed GetLoads");
        *lock(&self.seen.load_sections) = request.into_inner().include;
        Ok(Response::new(tokenspeed_proto::GetLoadsResponse {
            dp_rank_count: 1,
            loads: vec![tokenspeed_proto::SchedulerLoad {
                num_running_reqs: 3,
                values: vec![stated_value()],
                ..Default::default()
            }],
            ..Default::default()
        }))
    }

    async fn flush_cache(
        &self,
        request: Request<common::FlushCacheRequest>,
    ) -> Result<Response<common::FlushCacheResponse>, Status> {
        self.note("tokenspeed FlushCache");
        Ok(self.flushed(request))
    }

    async fn start_profile(
        &self,
        request: Request<common::StartProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        self.note("tokenspeed StartProfile");
        Ok(self.profile_started(request))
    }

    async fn stop_profile(
        &self,
        _request: Request<common::StopProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        self.note("tokenspeed StopProfile");
        Ok(Self::profile_stopped())
    }

    type GetTokenizerStream = ReceiverStream<Result<common::GetTokenizerChunk, Status>>;

    async fn get_tokenizer(
        &self,
        _request: Request<common::GetTokenizerRequest>,
    ) -> Result<Response<Self::GetTokenizerStream>, Status> {
        Err(Status::unimplemented("not scripted"))
    }

    type SubscribeKvEventsStream = EventStream;

    async fn subscribe_kv_events(
        &self,
        request: Request<common::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        self.note("tokenspeed SubscribeKvEvents");
        self.subscribed(request).await
    }
}

#[tonic::async_trait]
impl trtllm_proto::trtllm_service_server::TrtllmService for Engine {
    type GenerateStream = ReceiverStream<Result<trtllm_proto::GenerateResponse, Status>>;

    async fn generate(
        &self,
        _request: Request<trtllm_proto::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        Err(Status::unimplemented("not scripted"))
    }

    async fn embed(
        &self,
        _request: Request<trtllm_proto::EmbedRequest>,
    ) -> Result<Response<trtllm_proto::EmbedResponse>, Status> {
        Err(Status::unimplemented("not scripted"))
    }

    async fn health_check(
        &self,
        _request: Request<trtllm_proto::HealthCheckRequest>,
    ) -> Result<Response<trtllm_proto::HealthCheckResponse>, Status> {
        self.note("trtllm HealthCheck");
        Ok(Response::new(trtllm_proto::HealthCheckResponse {
            status: self.health.to_string(),
        }))
    }

    async fn abort(
        &self,
        _request: Request<trtllm_proto::AbortRequest>,
    ) -> Result<Response<trtllm_proto::AbortResponse>, Status> {
        Err(Status::unimplemented("not scripted"))
    }

    async fn get_model_info(
        &self,
        _request: Request<trtllm_proto::GetModelInfoRequest>,
    ) -> Result<Response<trtllm_proto::GetModelInfoResponse>, Status> {
        self.note("trtllm GetModelInfo");
        Ok(Response::new(trtllm_proto::GetModelInfoResponse {
            model_id: MODEL.to_string(),
            ..Default::default()
        }))
    }

    async fn get_server_info(
        &self,
        _request: Request<trtllm_proto::GetServerInfoRequest>,
    ) -> Result<Response<trtllm_proto::GetServerInfoResponse>, Status> {
        self.note("trtllm GetServerInfo");
        Ok(Response::new(trtllm_proto::GetServerInfoResponse {
            version: "1.0".to_string(),
            ..Default::default()
        }))
    }

    async fn get_loads(
        &self,
        request: Request<trtllm_proto::GetLoadsRequest>,
    ) -> Result<Response<trtllm_proto::GetLoadsResponse>, Status> {
        self.note("trtllm GetLoads");
        *lock(&self.seen.load_sections) = request.into_inner().include;
        Ok(Response::new(trtllm_proto::GetLoadsResponse {
            dp_rank_count: 1,
            loads: vec![trtllm_proto::SchedulerLoad {
                num_running_reqs: 3,
                ..Default::default()
            }],
            ..Default::default()
        }))
    }

    type GetTokenizerStream = ReceiverStream<Result<common::GetTokenizerChunk, Status>>;

    async fn get_tokenizer(
        &self,
        _request: Request<common::GetTokenizerRequest>,
    ) -> Result<Response<Self::GetTokenizerStream>, Status> {
        Err(Status::unimplemented("not scripted"))
    }

    type SubscribeKvEventsStream = EventStream;

    async fn subscribe_kv_events(
        &self,
        request: Request<common::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        self.note("trtllm SubscribeKvEvents");
        self.subscribed(request).await
    }
}

#[tonic::async_trait]
impl mlx_proto::mlx_engine_server::MlxEngine for Engine {
    type GenerateStream = ReceiverStream<Result<mlx_proto::GenerateResponse, Status>>;

    async fn generate(
        &self,
        _request: Request<mlx_proto::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        Err(Status::unimplemented("not scripted"))
    }

    async fn health_check(
        &self,
        _request: Request<mlx_proto::HealthCheckRequest>,
    ) -> Result<Response<mlx_proto::HealthCheckResponse>, Status> {
        self.note("mlx HealthCheck");
        Ok(Response::new(mlx_proto::HealthCheckResponse {
            healthy: self.health == READY,
            message: self.health.to_string(),
        }))
    }

    async fn abort(
        &self,
        _request: Request<mlx_proto::AbortRequest>,
    ) -> Result<Response<mlx_proto::AbortResponse>, Status> {
        Err(Status::unimplemented("not scripted"))
    }

    async fn get_model_info(
        &self,
        _request: Request<mlx_proto::GetModelInfoRequest>,
    ) -> Result<Response<mlx_proto::GetModelInfoResponse>, Status> {
        self.note("mlx GetModelInfo");
        Ok(Response::new(mlx_proto::GetModelInfoResponse {
            served_model_name: MODEL.to_string(),
            ..Default::default()
        }))
    }

    async fn get_server_info(
        &self,
        _request: Request<mlx_proto::GetServerInfoRequest>,
    ) -> Result<Response<mlx_proto::GetServerInfoResponse>, Status> {
        self.note("mlx GetServerInfo");
        Ok(Response::new(mlx_proto::GetServerInfoResponse {
            server_type: "grpc".to_string(),
            ..Default::default()
        }))
    }

    type GetTokenizerStream = ReceiverStream<Result<common::GetTokenizerChunk, Status>>;

    async fn get_tokenizer(
        &self,
        _request: Request<common::GetTokenizerRequest>,
    ) -> Result<Response<Self::GetTokenizerStream>, Status> {
        Err(Status::unimplemented("not scripted"))
    }
}

struct RunningEngine {
    addr: SocketAddr,
    seen: Arc<Seen>,
    stop: oneshot::Sender<()>,
    task: tokio::task::JoinHandle<()>,
}

impl RunningEngine {
    #[expect(
        clippy::expect_used,
        reason = "a test server that cannot bind stops the case"
    )]
    async fn start(addr: Option<SocketAddr>) -> Self {
        let listener = match addr {
            Some(addr) => {
                let socket = tokio::net::TcpSocket::new_v4().expect("an IPv4 socket");
                socket.set_reuseaddr(true).expect("reuseaddr");
                socket.bind(addr).expect("rebind address");
                socket.listen(16).expect("listen")
            }
            None => tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("a loopback port"),
        };
        let bound = listener.local_addr().expect("bound address");
        let seen = Arc::new(Seen::default());
        let engine = Engine {
            health: READY,
            seen: Arc::clone(&seen),
        };
        let router = Server::builder()
            .add_service(sglang_proto::sglang_scheduler_server::SglangSchedulerServer::new(engine));
        let (stop, rx) = oneshot::channel::<()>();
        #[expect(
            clippy::disallowed_methods,
            reason = "test server stopped explicitly at the end of each phase"
        )]
        let task = tokio::spawn(async move {
            let _ = router
                .serve_with_incoming_shutdown(TcpListenerStream::new(listener), async move {
                    let _ = rx.await;
                })
                .await;
        });
        Self {
            addr: bound,
            seen,
            stop,
            task,
        }
    }

    fn url(&self) -> String {
        format!("grpc://{}", self.addr)
    }

    async fn stop(self) -> SocketAddr {
        let _ = self.stop.send(());
        let _ = self.task.await;
        self.addr
    }
}

fn grpc_worker(url: &str, api_key: Option<&str>) -> Arc<dyn Worker> {
    let mut builder = BasicWorkerBuilder::<NoConnector>::new(url)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Sglang)
        .engine_connector(Arc::new(engine_port::GrpcConnector))
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        })
        .circuit_breaker_config(CircuitBreakerConfig {
            failure_threshold: 1,
            ..Default::default()
        });
    if let Some(key) = api_key {
        builder = builder.api_key(key);
    }
    Arc::new(builder.build())
}

async fn wait_for(timeout: Duration, mut pred: impl FnMut() -> bool) -> bool {
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        if pred() {
            return true;
        }
        if tokio::time::Instant::now() >= deadline {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[tokio::test]
async fn primary_driver_drop_arms_unreachable_without_kv_errors_and_primary_reconnect_clears_it() {
    let server = RunningEngine::start(None).await;
    let worker = grpc_worker(&server.url(), None);
    let runtime = worker.runtime_state().expect("basic worker runtime");
    let conn = worker
        .engine_connection()
        .await
        .expect("connect")
        .expect("grpc connection");
    assert!(conn.health_answer().await.expect("health").healthy);

    let wait = (liveness::budgets().stall + Duration::from_millis(50))
        .saturating_sub(runtime.contact_age());
    tokio::time::sleep(wait).await;
    assert!(!runtime.transport_failure_pending());
    assert_eq!(worker.stall_reason(), None);

    let addr = server.stop().await;
    let armed = wait_for(Duration::from_secs(2), || {
        runtime.transport_failure_pending()
            && worker.stall_reason() == Some(StallReason::Unreachable)
    })
    .await;
    assert!(
        armed,
        "primary driver exit must arm transport_failure_pending and Unreachable without KV errors \
         (transport_failed={}, stall={:?}, contact_age={:?})",
        runtime.transport_failure_pending(),
        worker.stall_reason(),
        runtime.contact_age()
    );

    worker.record_circuit_breaker_outcome(false);
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Open);

    let restarted = RunningEngine::start(Some(addr)).await;
    assert!(conn.flush_cache(1.0).await.expect("reconnect rpc").success);
    assert!(
        !runtime.transport_failure_pending(),
        "primary reconnect must clear transport_failure_pending"
    );
    assert_eq!(
        worker.stall_reason(),
        None,
        "primary reconnect must lift Unreachable"
    );
    assert_eq!(
        worker.circuit_breaker_state(),
        CircuitState::Closed,
        "primary reconnect lifting Unreachable must reset the circuit breaker"
    );
    let _ = restarted.stop().await;
}

/// Load records reach no sink of the host.
struct NoIndex;

impl KvEventSink for NoIndex {
    type Batch = common::KvEventBatch;
    type Id = ();

    fn admit(&self, (): (), _: u16, _: BatchFacts, _: &Self::Batch) -> BatchOutcome {
        BatchOutcome::Applied
    }

    fn reconnected(&self, (): ()) {}

    fn resync(&self, (): (), _: Option<u16>, _: ResyncReason) {}

    fn cursor(&self, (): (), _: u16) -> Option<KvCursor> {
        None
    }

    fn removed(&self, (): ()) {}

    fn block_size(&self, _: &str) -> Option<u32> {
        None
    }

    fn set_block_size(&self, _: &str, _: u32) {}
}

impl KvEventHost for NoIndex {
    type Sink = Self;
    type Ticket = ();

    fn enroll(&self, _: &Arc<dyn Worker>, _: &str) {}

    fn open(&self, (): (), _: &Arc<dyn Worker>, _: &str) -> Option<KvEventFeed<Self>> {
        None
    }
}

/// Forwards each connection to `engine`; the handles end them one by one, in the order they came.
#[expect(
    clippy::expect_used,
    clippy::disallowed_methods,
    reason = "a relay for one test; it ends with the test's runtime"
)]
async fn relay_to(engine: SocketAddr) -> (String, Arc<Mutex<Vec<tokio::task::AbortHandle>>>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback port");
    let url = format!("grpc://{}", listener.local_addr().expect("bound address"));
    let links = Arc::new(Mutex::new(Vec::new()));
    let held = Arc::clone(&links);
    tokio::spawn(async move {
        while let Ok((mut near, _)) = listener.accept().await {
            let link = tokio::spawn(async move {
                if let Ok(mut far) = tokio::net::TcpStream::connect(engine).await {
                    let _ = tokio::io::copy_bidirectional(&mut near, &mut far).await;
                }
            });
            lock(&held).push(link.abort_handle());
        }
    });
    (url, links)
}

#[tokio::test]
async fn an_engines_answer_fails_every_rank_and_a_closed_connection_its_own_rank_alone() {
    for closed in [false, true] {
        let server = RunningEngine::start(None).await;
        let (url, links) = relay_to(server.addr).await;
        let ranks = [0, 1].map(|rank| -> Arc<dyn Worker> {
            let builder = BasicWorkerBuilder::<NoConnector>::new(url.as_str())
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .engine_connector(Arc::new(engine_port::GrpcConnector))
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                });
            Arc::new(builder.dp_config(rank, 2).build())
        });
        for rank in &ranks {
            let conn = rank
                .engine_connection()
                .await
                .expect("connect")
                .expect("grpc");
            assert!(conn.health_answer().await.expect("health").healthy);
        }
        assert_eq!(lock(&links).len(), 2, "a connection for each rank");

        let (keep, open) = mpsc::channel(1);
        if closed {
            *lock(&server.seen.open_stream) = Some(open);
        } else {
            let dead = || vec![Err(Status::unavailable("engine is not alive"))];
            lock(&server.seen.sub_replies).extend([dead(), dead(), dead(), dead()]);
        }
        let collector = KvEventCollector::new(Arc::new(NoIndex));
        for rank in &ranks {
            collector
                .on_worker_added(rank, SubscriptionKind::Loads)
                .await;
        }
        let errors = || -> u64 {
            let totals = ranks.each_ref().map(|rank| {
                let runtime = rank.runtime_state().expect("runtime");
                runtime
                    .kv_event_totals()
                    .map_or(0, |t| t.stream_errors.iter().sum())
            });
            totals.iter().sum()
        };
        if closed {
            // A record that the gateway has read proves that its end of the stream is open.
            tokio::time::sleep(Duration::from_millis(10)).await;
            let record = common::KvEventBatch {
                dp_rank: Some(1),
                load: Some(common::EngineLoad {
                    load_only: true,
                    ..Default::default()
                }),
                ..Default::default()
            };
            keep.send(Ok(record)).await.expect("the stream's reader");
            let runtime = ranks[1].runtime_state().expect("runtime");
            let read = || runtime.contact_age() > runtime.latest_contact_age();
            assert!(wait_for(Duration::from_secs(5), read).await);
            lock(&links)[0].abort();
        }
        assert!(
            wait_for(Duration::from_secs(5), || errors() > 0).await,
            "closed={closed}: the stream failed"
        );
        let failed = ranks.each_ref().map(|rank| {
            let runtime = rank.runtime_state().expect("runtime");
            runtime.transport_failure_pending()
        });
        assert_eq!(failed, [true, !closed], "closed={closed}");
        collector.stop().await;
        drop(keep);
        let _ = server.stop().await;
    }
}

#[tokio::test]
async fn primary_transport_liveness_tracks_adopted_replacement_and_ignores_retired_or_unadopted() {
    let server1 = RunningEngine::start(None).await;
    let old_worker = grpc_worker(&server1.url(), None);
    let conn1 = old_worker
        .engine_connection()
        .await
        .expect("connect")
        .expect("grpc connection");
    assert!(conn1.health_answer().await.expect("health").healthy);
    drop(conn1);

    let new_worker = grpc_worker(&server1.url(), None);
    assert!(new_worker.inherit_shared_state_from(old_worker.as_ref()));
    old_worker.abort_background_tasks();
    drop(old_worker);
    let new_rt = new_worker.runtime_state().expect("replacement runtime");
    let wait = (liveness::budgets().stall + Duration::from_millis(50))
        .saturating_sub(new_rt.contact_age());
    tokio::time::sleep(wait).await;

    let addr1 = server1.stop().await;
    let armed = wait_for(Duration::from_secs(2), || {
        new_rt.transport_failure_pending()
            && new_worker.stall_reason() == Some(StallReason::Unreachable)
    })
    .await;
    assert!(
        armed,
        "adopted channel must still drive liveness after compatible worker replacement"
    );
    new_worker.record_circuit_breaker_outcome(false);
    assert_eq!(new_worker.circuit_breaker_state(), CircuitState::Open);
    let restarted1 = RunningEngine::start(Some(addr1)).await;
    let new_conn = new_worker
        .engine_connection()
        .await
        .expect("adopted conn")
        .expect("grpc conn");
    assert!(
        new_conn
            .flush_cache(1.0)
            .await
            .expect("reconnect rpc")
            .success
    );
    assert_eq!(new_worker.stall_reason(), None);
    assert_eq!(new_worker.circuit_breaker_state(), CircuitState::Closed);
    let _ = restarted1.stop().await;

    let server2 = RunningEngine::start(None).await;
    let retired = grpc_worker(&server2.url(), None);
    let retired_conn = retired
        .engine_connection()
        .await
        .expect("connect")
        .expect("grpc conn");
    assert!(retired_conn.health_answer().await.expect("health").healthy);
    retired.abort_background_tasks();
    let _ = server2.stop().await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    let retired_rt = retired.runtime_state().expect("retired runtime");
    assert!(
        !retired_rt.transport_failure_pending(),
        "retired worker must ignore primary transport callbacks"
    );
    assert_eq!(retired.stall_reason(), None);
    drop(retired_conn);

    let server3 = RunningEngine::start(None).await;
    let keyed_old = grpc_worker(&server3.url(), Some("old-key"));
    let old_conn = keyed_old
        .engine_connection()
        .await
        .expect("connect")
        .expect("grpc conn");
    assert!(old_conn.health_answer().await.expect("health").healthy);
    let keyed_new = grpc_worker(&server3.url(), Some("new-key"));
    assert!(keyed_new.inherit_shared_state_from(keyed_old.as_ref()));
    keyed_old.abort_background_tasks();
    drop(keyed_old);
    let _ = server3.stop().await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    let keyed_rt = keyed_new.runtime_state().expect("replacement runtime");
    assert!(
        !keyed_rt.transport_failure_pending(),
        "unadopted channel from replaced worker must not poison replacement runtime"
    );
    drop(old_conn);
}

#[tokio::test]
async fn retired_worker_late_dial_does_not_overwrite_replacement_liveness_guard() {
    let server1 = RunningEngine::start(None).await;
    let old_unadopted = grpc_worker(&server1.url(), Some("old-key"));
    let new_unadopted = grpc_worker(&server1.url(), Some("new-key"));
    assert!(new_unadopted.inherit_shared_state_from(old_unadopted.as_ref()));
    old_unadopted.abort_background_tasks();
    let new_conn = new_unadopted
        .engine_connection()
        .await
        .expect("replacement connect")
        .expect("grpc conn");
    assert!(new_conn.health_answer().await.expect("health").healthy);
    let _late_old = old_unadopted
        .engine_connection()
        .await
        .expect("late retired dial")
        .expect("grpc conn");
    let new_rt = new_unadopted.runtime_state().expect("replacement runtime");
    let wait = (liveness::budgets().stall + Duration::from_millis(50))
        .saturating_sub(new_rt.contact_age());
    tokio::time::sleep(wait).await;
    let _ = server1.stop().await;
    let armed = wait_for(Duration::from_secs(2), || {
        new_rt.transport_failure_pending()
            && new_unadopted.stall_reason() == Some(StallReason::Unreachable)
    })
    .await;
    assert!(
        armed,
        "retired worker late dial (unadopted slot) must not disable replacement primary liveness"
    );

    let server2 = RunningEngine::start(None).await;
    let old_adopted = grpc_worker(&server2.url(), None);
    let new_adopted = grpc_worker(&server2.url(), None);
    assert!(new_adopted.inherit_shared_state_from(old_adopted.as_ref()));
    old_adopted.abort_background_tasks();
    let _first_from_retired = old_adopted
        .engine_connection()
        .await
        .expect("retired initializes adopted empty slot")
        .expect("grpc conn");
    let shared_conn = new_adopted
        .engine_connection()
        .await
        .expect("replacement shares adopted conn")
        .expect("grpc conn");
    assert!(shared_conn.health_answer().await.expect("health").healthy);
    let adopted_rt = new_adopted.runtime_state().expect("replacement runtime");
    let wait = (liveness::budgets().stall + Duration::from_millis(50))
        .saturating_sub(adopted_rt.contact_age());
    tokio::time::sleep(wait).await;
    let _ = server2.stop().await;
    let armed = wait_for(Duration::from_secs(2), || {
        adopted_rt.transport_failure_pending()
            && new_adopted.stall_reason() == Some(StallReason::Unreachable)
    })
    .await;
    assert!(
        armed,
        "retired worker late dial initializing adopted empty slot must not disable replacement primary liveness"
    );
}

#[tokio::test]
async fn subscription_empty_or_first_message_error_over_channel_leaves_unreachable_and_breaker_open(
) {
    let server = RunningEngine::start(None).await;
    let worker = grpc_worker(&server.url(), None);
    let conn = worker
        .engine_connection()
        .await
        .expect("connect")
        .expect("grpc conn");
    assert!(conn.health_answer().await.expect("health").healthy);

    let runtime = worker.runtime_state().expect("runtime");
    let wait = (liveness::budgets().stall + Duration::from_millis(50))
        .saturating_sub(runtime.contact_age());
    tokio::time::sleep(wait).await;
    let addr = server.stop().await;
    let armed = wait_for(Duration::from_secs(2), || {
        worker.stall_reason() == Some(StallReason::Unreachable)
    })
    .await;
    assert!(armed);
    worker.record_circuit_breaker_outcome(false);
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Open);

    let restarted = RunningEngine::start(Some(addr)).await;
    lock(&restarted.seen.sub_replies).push_back(vec![Err(Status::unavailable("first failed"))]);
    lock(&restarted.seen.sub_replies).push_back(Vec::new());
    lock(&restarted.seen.sub_replies).push_back(vec![Ok(common::KvEventBatch {
        sequence_number: 1,
        ..Default::default()
    })]);

    let mut failing = conn
        .subscribe_kv_events(0)
        .await
        .expect("initial headers arrive before first message error");
    assert!(
        matches!(failing.next().await, Some(Err(status)) if status.code() == Code::Unavailable)
    );
    assert_eq!(
        worker.stall_reason(),
        Some(StallReason::Unreachable),
        "stream failing on first message over Channel must not clear Unreachable"
    );
    assert_eq!(
        worker.circuit_breaker_state(),
        CircuitState::Open,
        "stream failing on first message over Channel must not reset circuit breaker"
    );

    let mut empty = conn
        .subscribe_load_records()
        .await
        .expect("initial headers arrive before empty stream ends");
    assert!(empty.next().await.is_none());
    assert_eq!(
        worker.stall_reason(),
        Some(StallReason::Unreachable),
        "empty subscription stream over Channel must not clear Unreachable"
    );
    assert_eq!(
        worker.circuit_breaker_state(),
        CircuitState::Open,
        "empty subscription stream over Channel must not reset circuit breaker"
    );

    let mut delivered = conn
        .subscribe_load_records()
        .await
        .expect("stream delivering batch");
    assert!(matches!(delivered.next().await, Some(Ok(_))));
    assert_eq!(
        worker.stall_reason(),
        Some(StallReason::Unreachable),
        "SubscribeKvEvents raw DATA over Channel leaves recovery to decoded subscription callbacks"
    );
    assert_eq!(
        worker.circuit_breaker_state(),
        CircuitState::Open,
        "SubscribeKvEvents raw DATA over Channel must not reset circuit breaker"
    );

    assert!(conn.flush_cache(1.0).await.expect("flush").success);
    assert_eq!(
        worker.stall_reason(),
        None,
        "foreground RPC over Channel clears Unreachable"
    );
    assert_eq!(
        worker.circuit_breaker_state(),
        CircuitState::Closed,
        "foreground RPC over Channel closes circuit breaker"
    );
    let _ = restarted.stop().await;
}

#[tokio::test]
async fn subscription_oversized_first_data_frame_over_channel_leaves_unreachable_and_breaker_open()
{
    use tonic::codegen::{http, Bytes};

    let server = RunningEngine::start(None).await;
    let worker = grpc_worker(&server.url(), None);
    let conn = worker
        .engine_connection()
        .await
        .expect("connect")
        .expect("grpc conn");
    assert!(conn.health_answer().await.expect("health").healthy);

    let runtime = worker.runtime_state().expect("runtime");
    let wait = (liveness::budgets().stall + Duration::from_millis(50))
        .saturating_sub(runtime.contact_age());
    tokio::time::sleep(wait).await;
    let addr = server.stop().await;
    let armed = wait_for(Duration::from_secs(2), || {
        worker.stall_reason() == Some(StallReason::Unreachable)
    })
    .await;
    assert!(armed);
    worker.record_circuit_breaker_outcome(false);
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Open);

    let listener = tokio::net::TcpListener::bind(addr).await.expect("rebind");
    let (stop_tx, mut stop_rx) = oneshot::channel::<()>();
    #[expect(clippy::disallowed_methods, reason = "test-only oversized frame peer")]
    let peer = tokio::spawn(async move {
        let (io, _) = listener.accept().await.expect("accept");
        let mut h2 = h2::server::handshake(io).await.expect("h2");
        let mut held = Vec::new();
        loop {
            tokio::select! {
                _ = &mut stop_rx => break,
                next = h2.accept() => {
                    let Some(Ok((req, mut respond))) = next else { break };
                    let reply = http::Response::builder()
                        .status(200)
                        .header("content-type", "application/grpc")
                        .body(())
                        .expect("response");
                    let mut send = respond.send_response(reply, false).expect("headers");
                    if req.uri().path().ends_with("/SubscribeKvEvents") {
                        send.send_data(Bytes::from_static(&[0, 0x04, 0x00, 0x00, 0x01, 0]), false)
                            .expect("oversized prefix");
                        held.push(send);
                    } else {
                        send.send_data(Bytes::from_static(&[0, 0, 0, 0, 2, 0x08, 0x01]), false)
                            .expect("health reply");
                        let mut trailers = http::HeaderMap::new();
                        trailers.insert("grpc-status", http::HeaderValue::from_static("0"));
                        send.send_trailers(trailers).expect("trailers");
                    }
                }
            }
        }
    });

    let mut oversized = conn
        .subscribe_kv_events(0)
        .await
        .expect("initial headers arrive before oversized DATA frame");
    let err = oversized
        .next()
        .await
        .expect("first item")
        .expect_err("oversized batch fails decoding");
    assert_eq!(err.code(), Code::OutOfRange);
    assert_eq!(
        worker.stall_reason(),
        Some(StallReason::Unreachable),
        "oversized SubscribeKvEvents DATA frame must not clear Unreachable"
    );
    assert!(
        runtime.transport_failure_pending(),
        "oversized SubscribeKvEvents DATA frame must not clear transport_failed"
    );
    assert_eq!(
        worker.circuit_breaker_state(),
        CircuitState::Open,
        "oversized SubscribeKvEvents DATA frame must not reset circuit breaker"
    );

    assert!(conn.flush_cache(1.0).await.expect("flush").success);
    assert_eq!(
        worker.stall_reason(),
        None,
        "foreground RPC on the same connection still confirms Connected"
    );
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);

    let _ = stop_tx.send(());
    let _ = peer.await;
}

#[tokio::test]
async fn partial_health_check_after_subscription_failure_leaves_unreachable_and_breaker_open() {
    use tonic::codegen::{http, Bytes};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (fail_sub_tx, fail_sub_rx) = oneshot::channel::<()>();
    let (stop_tx, mut stop_rx) = oneshot::channel::<()>();
    #[expect(clippy::disallowed_methods, reason = "test-only partial probe peer")]
    let peer = tokio::spawn(async move {
        let (io, _) = listener.accept().await.expect("accept");
        let mut h2 = h2::server::handshake(io).await.expect("h2");
        let mut fail_sub_rx = Some(fail_sub_rx);
        let mut sub_send: Option<h2::SendStream<Bytes>> = None;
        let mut held = Vec::new();
        let mut health_calls = 0usize;
        loop {
            tokio::select! {
                _ = &mut stop_rx => break,
                () = async {
                    if let Some(rx) = fail_sub_rx.as_mut() {
                        let _ = rx.await;
                    }
                }, if fail_sub_rx.is_some() && sub_send.is_some() => {
                    fail_sub_rx = None;
                    if let Some(mut send) = sub_send.take() {
                        let mut trailers = http::HeaderMap::new();
                        trailers.insert("grpc-status", http::HeaderValue::from_static("14"));
                        send.send_trailers(trailers).expect("sub unavailable");
                    }
                }
                next = h2.accept() => {
                    let Some(Ok((req, mut respond))) = next else { break };
                    let reply = http::Response::builder()
                        .status(200)
                        .header("content-type", "application/grpc")
                        .body(())
                        .expect("response");
                    let mut send = respond.send_response(reply, false).expect("headers");
                    let path = req.uri().path();
                    if path.ends_with("/SubscribeKvEvents") {
                        send.send_data(Bytes::from_static(&[0, 0, 0, 0, 0]), false)
                            .expect("sub record");
                        sub_send = Some(send);
                    } else if path.ends_with("/HealthCheck") {
                        health_calls += 1;
                        if health_calls == 1 {
                            send.send_data(Bytes::from_static(&[0, 0, 0, 0, 4, 0x08]), false)
                                .expect("partial health data");
                            held.push(send);
                        } else {
                            let body: &'static [u8] = if health_calls == 2 {
                                &[0, 0, 0, 0, 0]
                            } else {
                                &[0, 0, 0, 0, 2, 0x08, 0x01]
                            };
                            send.send_data(Bytes::from_static(body), false)
                                .expect("health reply");
                            let mut trailers = http::HeaderMap::new();
                            trailers.insert("grpc-status", http::HeaderValue::from_static("0"));
                            send.send_trailers(trailers).expect("health trailers");
                        }
                    } else {
                        send.send_data(Bytes::from_static(&[0, 0, 0, 0, 2, 0x08, 0x01]), false)
                            .expect("rpc reply");
                        let mut trailers = http::HeaderMap::new();
                        trailers.insert("grpc-status", http::HeaderValue::from_static("0"));
                        send.send_trailers(trailers).expect("rpc trailers");
                    }
                }
            }
        }
    });

    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::<NoConnector>::new(format!("grpc://{addr}"))
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Sglang)
            .engine_connector(Arc::new(engine_port::GrpcConnector))
            .health_config(HealthCheckConfig {
                timeout_secs: 1,
                disable_health_check: false,
                ..Default::default()
            })
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                ..Default::default()
            })
            .build(),
    );
    let runtime = worker.runtime_state().expect("runtime");
    let conn = worker
        .engine_connection()
        .await
        .expect("connect")
        .expect("grpc conn");

    let mut sub = conn.subscribe_kv_events(0).await.expect("sub headers");
    assert!(matches!(sub.next().await, Some(Ok(_))));
    liveness::on_contact(&worker);

    let wait = (liveness::budgets().stall + Duration::from_millis(50))
        .saturating_sub(runtime.contact_age());
    tokio::time::sleep(wait).await;
    let _ = fail_sub_tx.send(());
    let err = sub
        .next()
        .await
        .expect("sub error")
        .expect_err("unavailable");
    assert_eq!(err.code(), Code::Unavailable);
    liveness::on_contact_failed(&worker, "kv stream");
    assert_eq!(worker.stall_reason(), Some(StallReason::Unreachable));
    assert!(runtime.transport_failure_pending());
    worker.record_circuit_breaker_outcome(false);
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Open);

    assert!(
        worker.check_health_async().await.is_err(),
        "partial HealthCheck must time out"
    );
    assert_eq!(
        worker.stall_reason(),
        Some(StallReason::Unreachable),
        "partial timed-out HealthCheck DATA frame must not clear Unreachable"
    );
    assert!(
        runtime.transport_failure_pending(),
        "partial timed-out HealthCheck DATA frame must not clear transport_failed"
    );
    assert_eq!(
        worker.circuit_breaker_state(),
        CircuitState::Open,
        "partial timed-out HealthCheck DATA frame must not reset circuit breaker"
    );

    assert!(
        worker.check_health_async().await.is_err(),
        "unhealthy HealthCheck must fail"
    );
    assert_eq!(worker.stall_reason(), Some(StallReason::Unreachable));
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Open);

    assert!(
        worker.check_health_async().await.is_ok(),
        "passing HealthCheck decodes cleanly"
    );
    assert_eq!(
        worker.stall_reason(),
        Some(StallReason::Unreachable),
        "HealthCheck confirmation stays deferred to decoded probe handler"
    );
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Open);

    assert!(conn.flush_cache(1.0).await.expect("flush").success);
    assert_eq!(worker.stall_reason(), None);
    assert!(!runtime.transport_failure_pending());
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);

    let _ = stop_tx.send(());
    let _ = peer.await;
}

#[tokio::test]
async fn partial_generate_after_get_loads_failure_leaves_unreachable_and_breaker_open() {
    use mlx_proto::generate_response::Response as MlxResponse;
    use tonic::codegen::{http, Bytes};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (send_partial_tx, send_partial_rx) = oneshot::channel::<()>();
    let (send_rest_tx, send_rest_rx) = oneshot::channel::<()>();
    let (stop_tx, mut stop_rx) = oneshot::channel::<()>();
    #[expect(clippy::disallowed_methods, reason = "test-only partial generate peer")]
    let peer = tokio::spawn(async move {
        let (io, _) = listener.accept().await.expect("accept");
        let mut h2 = h2::server::handshake(io).await.expect("h2");
        let mut send_partial_rx = Some(send_partial_rx);
        let mut send_rest_rx = Some(send_rest_rx);
        let mut gen_send: Option<h2::SendStream<Bytes>> = None;
        let mut partial_sent = false;
        let mut load_calls = 0usize;
        loop {
            tokio::select! {
                _ = &mut stop_rx => break,
                () = async {
                    if let Some(rx) = send_partial_rx.as_mut() {
                        let _ = rx.await;
                    }
                }, if send_partial_rx.is_some() && gen_send.is_some() => {
                    send_partial_rx = None;
                    if let Some(send) = gen_send.as_mut() {
                        send.send_data(Bytes::from_static(&[0, 0, 0, 0, 4, 0x0a]), false)
                            .expect("partial generate data");
                        partial_sent = true;
                    }
                }
                () = async {
                    if let Some(rx) = send_rest_rx.as_mut() {
                        let _ = rx.await;
                    }
                }, if send_rest_rx.is_some() && partial_sent => {
                    send_rest_rx = None;
                    if let Some(mut send) = gen_send.take() {
                        send.send_data(Bytes::from_static(&[0x02, b'r', b'1']), false)
                            .expect("generate remainder");
                        let mut trailers = http::HeaderMap::new();
                        trailers.insert("grpc-status", http::HeaderValue::from_static("0"));
                        send.send_trailers(trailers).expect("generate trailers");
                    }
                }
                next = h2.accept() => {
                    let Some(Ok((req, mut respond))) = next else { break };
                    let path = req.uri().path();
                    if path.ends_with("/GetLoads") {
                        load_calls += 1;
                        if load_calls == 1 {
                            let reply = http::Response::builder()
                                .status(200)
                                .header("content-type", "application/grpc")
                                .body(())
                                .expect("response");
                            let mut send = respond.send_response(reply, false).expect("headers");
                            send.send_data(Bytes::from_static(&[0, 0, 0, 0, 0]), false)
                                .expect("loads data");
                            let mut trailers = http::HeaderMap::new();
                            trailers.insert("grpc-status", http::HeaderValue::from_static("0"));
                            send.send_trailers(trailers).expect("loads trailers");
                        } else {
                            let reply = http::Response::builder()
                                .status(200)
                                .header("content-type", "application/grpc")
                                .header("grpc-status", "14")
                                .body(())
                                .expect("response");
                            let _ = respond.send_response(reply, true);
                        }
                    } else if path.ends_with("/Generate") {
                        let reply = http::Response::builder()
                            .status(200)
                            .header("content-type", "application/grpc")
                            .body(())
                            .expect("response");
                        let send = respond.send_response(reply, false).expect("headers");
                        gen_send = Some(send);
                    } else {
                        let reply = http::Response::builder()
                            .status(200)
                            .header("content-type", "application/grpc")
                            .body(())
                            .expect("response");
                        let mut send = respond.send_response(reply, false).expect("headers");
                        send.send_data(Bytes::from_static(&[0, 0, 0, 0, 0]), false)
                            .expect("rpc data");
                        let mut trailers = http::HeaderMap::new();
                        trailers.insert("grpc-status", http::HeaderValue::from_static("0"));
                        send.send_trailers(trailers).expect("rpc trailers");
                    }
                }
            }
        }
    });

    let worker = grpc_worker(&format!("grpc://{addr}"), None);
    let runtime = worker.runtime_state().expect("runtime");
    let conn = worker
        .engine_connection()
        .await
        .expect("connect")
        .expect("grpc conn");
    let client = (&*conn as &dyn Any)
        .downcast_ref::<SglangSchedulerClient>()
        .expect("sglang client");

    let _ = conn.get_loads().await.expect("initial GetLoads ok");
    liveness::on_contact(&worker);

    let mut stream = client
        .generate(sglang_proto::GenerateRequest {
            request_id: "r1".to_string(),
            ..Default::default()
        })
        .await
        .expect("in-flight Generate headers");

    let wait = (liveness::budgets().stall + Duration::from_millis(50))
        .saturating_sub(runtime.contact_age());
    tokio::time::sleep(wait).await;

    let err = conn
        .get_loads()
        .await
        .expect_err("second GetLoads unavailable");
    assert_eq!(err.code(), Code::Unavailable);
    liveness::on_contact_failed(&worker, "load poll");
    worker.record_circuit_breaker_outcome(false);
    assert_eq!(worker.stall_reason(), Some(StallReason::Unreachable));
    assert!(runtime.transport_failure_pending());
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Open);

    let _ = send_partial_tx.send(());
    assert!(
        tokio::time::timeout(Duration::from_millis(120), stream.next())
            .await
            .is_err(),
        "partial Generate DATA frame must not yield a decoded message"
    );
    assert_eq!(
        worker.stall_reason(),
        Some(StallReason::Unreachable),
        "partial Generate DATA frame after GetLoads failure must not clear Unreachable"
    );
    assert!(
        runtime.transport_failure_pending(),
        "partial Generate DATA frame must not clear transport_failed"
    );
    assert_eq!(
        worker.circuit_breaker_state(),
        CircuitState::Open,
        "partial Generate DATA frame must not reset circuit breaker"
    );

    let _ = send_rest_tx.send(());
    let decoded = stream
        .next()
        .await
        .expect("decoded item")
        .expect("decoded GenerateResponse");
    assert_eq!(decoded.request_id, "r1");
    stream.mark_completed();
    assert_eq!(
        worker.stall_reason(),
        Some(StallReason::Unreachable),
        "Generate recovery stays deferred to decoded TrackedStream progress handler"
    );
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Open);

    liveness::on_token_progress_on(&runtime, &worker, liveness::now_ms());
    assert_eq!(worker.stall_reason(), None);
    assert!(!runtime.transport_failure_pending());
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);

    let _ = stop_tx.send(());
    let _ = peer.await;

    let mlx_listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("mlx bind");
    let mlx_addr = mlx_listener.local_addr().expect("mlx addr");
    let (mlx_partial_tx, mlx_partial_rx) = oneshot::channel::<()>();
    let (mlx_rest_tx, mlx_rest_rx) = oneshot::channel::<()>();
    let (mlx_stop_tx, mut mlx_stop_rx) = oneshot::channel::<()>();
    #[expect(clippy::disallowed_methods, reason = "test-only mlx generate peer")]
    let mlx_peer = tokio::spawn(async move {
        let (io, _) = mlx_listener.accept().await.expect("accept");
        let mut h2 = h2::server::handshake(io).await.expect("h2");
        let mut mlx_partial_rx = Some(mlx_partial_rx);
        let mut mlx_rest_rx = Some(mlx_rest_rx);
        let mut gen_send: Option<h2::SendStream<Bytes>> = None;
        let mut partial_sent = false;
        loop {
            tokio::select! {
                _ = &mut mlx_stop_rx => break,
                () = async {
                    if let Some(rx) = mlx_partial_rx.as_mut() {
                        let _ = rx.await;
                    }
                }, if mlx_partial_rx.is_some() && gen_send.is_some() => {
                    mlx_partial_rx = None;
                    if let Some(send) = gen_send.as_mut() {
                        send.send_data(Bytes::from_static(&[0, 0, 0, 0, 5, 0x0a]), false)
                            .expect("mlx partial");
                        partial_sent = true;
                    }
                }
                () = async {
                    if let Some(rx) = mlx_rest_rx.as_mut() {
                        let _ = rx.await;
                    }
                }, if mlx_rest_rx.is_some() && partial_sent => {
                    mlx_rest_rx = None;
                    if let Some(mut send) = gen_send.take() {
                        send.send_data(Bytes::from_static(&[0x03, 0x0a, 0x01, 0x07]), false)
                            .expect("mlx remainder");
                        let mut trailers = http::HeaderMap::new();
                        trailers.insert("grpc-status", http::HeaderValue::from_static("0"));
                        send.send_trailers(trailers).expect("mlx trailers");
                    }
                }
                next = h2.accept() => {
                    let Some(Ok((_req, mut respond))) = next else { break };
                    let reply = http::Response::builder()
                        .status(200)
                        .header("content-type", "application/grpc")
                        .body(())
                        .expect("response");
                    let send = respond.send_response(reply, false).expect("headers");
                    gen_send = Some(send);
                }
            }
        }
    });

    let mlx_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::<NoConnector>::new(format!("grpc://{mlx_addr}"))
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Mlx)
            .engine_connector(Arc::new(engine_port::GrpcConnector))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                ..Default::default()
            })
            .build(),
    );
    let mlx_rt = mlx_worker.runtime_state().expect("mlx runtime");
    let mlx_conn = mlx_worker
        .engine_connection()
        .await
        .expect("mlx connect")
        .expect("mlx conn");
    let mlx_client = (&*mlx_conn as &dyn Any)
        .downcast_ref::<MlxEngineClient>()
        .expect("mlx client");

    let wait = (liveness::budgets().stall + Duration::from_millis(50))
        .saturating_sub(mlx_rt.contact_age());
    tokio::time::sleep(wait).await;
    liveness::on_contact_failed(&mlx_worker, "primary transport");
    mlx_worker.record_circuit_breaker_outcome(false);
    assert_eq!(mlx_worker.stall_reason(), Some(StallReason::Unreachable));
    assert_eq!(mlx_worker.circuit_breaker_state(), CircuitState::Open);

    let mut mlx_stream = mlx_client
        .generate(mlx_proto::GenerateRequest {
            request_id: "m1".to_string(),
            ..Default::default()
        })
        .await
        .expect("mlx generate headers");
    let _ = mlx_partial_tx.send(());
    assert!(
        tokio::time::timeout(Duration::from_millis(120), mlx_stream.next())
            .await
            .is_err()
    );
    assert_eq!(mlx_worker.stall_reason(), Some(StallReason::Unreachable));
    assert_eq!(mlx_worker.circuit_breaker_state(), CircuitState::Open);

    let _ = mlx_rest_tx.send(());
    let mlx_decoded = mlx_stream
        .next()
        .await
        .expect("mlx decoded item")
        .expect("mlx decoded GenerateResponse");
    assert!(matches!(
        mlx_decoded.response,
        Some(MlxResponse::Chunk(chunk)) if chunk.token_ids == [7]
    ));
    mlx_stream.mark_completed();
    liveness::on_token_progress_on(&mlx_rt, &mlx_worker, liveness::now_ms());
    assert_eq!(mlx_worker.stall_reason(), None);
    assert!(!mlx_rt.transport_failure_pending());
    assert_eq!(mlx_worker.circuit_breaker_state(), CircuitState::Closed);

    let _ = mlx_stop_tx.send(());
    let _ = mlx_peer.await;
}

#[tokio::test]
async fn truncated_unary_flush_cache_after_get_loads_failure_leaves_unreachable_and_breaker_open() {
    use tonic::codegen::{http, Bytes};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (trunc_sent_tx, trunc_sent_rx) = oneshot::channel::<()>();
    let (send_trailers_tx, send_trailers_rx) = oneshot::channel::<()>();
    let (stop_tx, mut stop_rx) = oneshot::channel::<()>();
    #[expect(clippy::disallowed_methods, reason = "test-only truncated unary peer")]
    let peer = tokio::spawn(async move {
        let (io, _) = listener.accept().await.expect("accept");
        let mut h2 = h2::server::handshake(io).await.expect("h2");
        let mut trunc_sent_tx = Some(trunc_sent_tx);
        let mut send_trailers_rx = Some(send_trailers_rx);
        let mut delayed_flush: Option<h2::SendStream<Bytes>> = None;
        let mut load_calls = 0usize;
        let mut flush_calls = 0usize;
        loop {
            tokio::select! {
                _ = &mut stop_rx => break,
                () = async {
                    if let Some(rx) = send_trailers_rx.as_mut() {
                        let _ = rx.await;
                    }
                }, if send_trailers_rx.is_some() && delayed_flush.is_some() => {
                    send_trailers_rx = None;
                    if let Some(mut send) = delayed_flush.take() {
                        let mut trailers = http::HeaderMap::new();
                        trailers.insert("grpc-status", http::HeaderValue::from_static("0"));
                        send.send_trailers(trailers).expect("delayed flush trailers");
                    }
                }
                next = h2.accept() => {
                    let Some(Ok((req, mut respond))) = next else { break };
                    let path = req.uri().path();
                    if path.ends_with("/GetLoads") {
                        load_calls += 1;
                        if load_calls == 1 {
                            let reply = http::Response::builder()
                                .status(200)
                                .header("content-type", "application/grpc")
                                .body(())
                                .expect("response");
                            let mut send = respond.send_response(reply, false).expect("headers");
                            send.send_data(Bytes::from_static(&[0, 0, 0, 0, 0]), false)
                                .expect("loads data");
                            let mut trailers = http::HeaderMap::new();
                            trailers.insert("grpc-status", http::HeaderValue::from_static("0"));
                            send.send_trailers(trailers).expect("loads trailers");
                        } else {
                            let reply = http::Response::builder()
                                .status(200)
                                .header("content-type", "application/grpc")
                                .header("grpc-status", "14")
                                .body(())
                                .expect("response");
                            let _ = respond.send_response(reply, true);
                        }
                    } else if path.ends_with("/FlushCache") {
                        flush_calls += 1;
                        let reply = http::Response::builder()
                            .status(200)
                            .header("content-type", "application/grpc")
                            .body(())
                            .expect("response");
                        let mut send = respond.send_response(reply, false).expect("headers");
                        match flush_calls {
                            1 => {
                                send.send_data(Bytes::from_static(&[0]), false)
                                    .expect("truncated 1-byte data");
                                delayed_flush = Some(send);
                                if let Some(tx) = trunc_sent_tx.take() {
                                    let _ = tx.send(());
                                }
                            }
                            2 => {
                                send.send_data(Bytes::from_static(&[0, 0, 0, 0, 4, 0x08]), false)
                                    .expect("truncated payload");
                                let mut trailers = http::HeaderMap::new();
                                trailers.insert("grpc-status", http::HeaderValue::from_static("0"));
                                send.send_trailers(trailers).expect("trailers");
                            }
                            3 => {
                                send.send_data(
                                    Bytes::from_static(&[0, 0, 0, 0, 2, 0xff, 0xff]),
                                    false,
                                )
                                .expect("corrupt protobuf");
                                let mut trailers = http::HeaderMap::new();
                                trailers.insert("grpc-status", http::HeaderValue::from_static("0"));
                                send.send_trailers(trailers).expect("trailers");
                            }
                            _ => {
                                send.send_data(
                                    Bytes::from_static(&[0, 0, 0, 0, 2, 0x08, 0x01]),
                                    false,
                                )
                                .expect("valid FlushCacheResponse");
                                let mut trailers = http::HeaderMap::new();
                                trailers.insert("grpc-status", http::HeaderValue::from_static("0"));
                                send.send_trailers(trailers).expect("trailers");
                            }
                        }
                    }
                }
            }
        }
    });

    let worker = grpc_worker(&format!("grpc://{addr}"), None);
    let runtime = worker.runtime_state().expect("runtime");
    let conn = worker
        .engine_connection()
        .await
        .expect("connect")
        .expect("grpc conn");

    let _ = conn.get_loads().await.expect("initial GetLoads ok");
    liveness::on_contact(&worker);

    let flush_conn = Arc::clone(&conn);
    #[expect(clippy::disallowed_methods, reason = "test-only concurrent unary rpc")]
    let flush_task = tokio::spawn(async move { flush_conn.flush_cache(0.0).await });
    trunc_sent_rx.await.expect("1-byte FlushCache DATA sent");

    let wait = (liveness::budgets().stall + Duration::from_millis(50))
        .saturating_sub(runtime.contact_age());
    tokio::time::sleep(wait).await;

    let err = conn
        .get_loads()
        .await
        .expect_err("second GetLoads unavailable");
    assert_eq!(err.code(), Code::Unavailable);
    liveness::on_contact_failed(&worker, "load poll");
    worker.record_circuit_breaker_outcome(false);
    assert_eq!(worker.stall_reason(), Some(StallReason::Unreachable));
    assert!(runtime.transport_failure_pending());
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Open);

    let _ = send_trailers_tx.send(());
    let flush_err = flush_task
        .await
        .expect("flush task")
        .expect_err("1-byte truncated FlushCache must fail decoding");
    assert_eq!(flush_err.code(), Code::Internal);
    assert_eq!(
        worker.stall_reason(),
        Some(StallReason::Unreachable),
        "truncated 1-byte FlushCache with OK trailers must not clear Unreachable"
    );
    assert!(
        runtime.transport_failure_pending(),
        "truncated 1-byte FlushCache must not clear transport_failure_pending"
    );
    assert_eq!(
        worker.circuit_breaker_state(),
        CircuitState::Open,
        "truncated 1-byte FlushCache must not reset circuit breaker"
    );

    assert!(conn.flush_cache(0.0).await.is_err());
    assert_eq!(worker.stall_reason(), Some(StallReason::Unreachable));
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Open);

    assert!(conn.flush_cache(0.0).await.is_err());
    assert_eq!(worker.stall_reason(), Some(StallReason::Unreachable));
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Open);

    let ok = conn
        .flush_cache(0.0)
        .await
        .expect("complete decoded FlushCache succeeds");
    assert!(ok.success);
    assert_eq!(worker.stall_reason(), None);
    assert!(!runtime.transport_failure_pending());
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);

    let _ = stop_tx.send(());
    let _ = peer.await;
}
