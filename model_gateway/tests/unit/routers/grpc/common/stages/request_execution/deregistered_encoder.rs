use std::{
    path::Path,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

use axum::{http::StatusCode, response::Response};
use futures::stream::BoxStream;
use mock_worker::{
    config::{Config as MockConfig, Role, SchedulerWire},
    grpc::serve_with_listener,
    overrides::fresh_for_port,
};
use openai_protocol::worker::WorkerStatus;
use smg_grpc_client::{
    common_proto,
    sglang_encoder_proto::{
        self as sglang_enc,
        sglang_encoder_server::{SglangEncoder, SglangEncoderServer},
    },
    sglang_proto::{
        self,
        sglang_scheduler_client::SglangSchedulerClient as RawSglangClient,
        sglang_scheduler_server::{SglangScheduler, SglangSchedulerServer},
    },
    tokenspeed_encoder::tokenspeed_encoder_proto::{
        self as enc_proto,
        token_speed_encoder_server::{TokenSpeedEncoder, TokenSpeedEncoderServer},
    },
    tokenspeed_proto::{GenerateRequest, SamplingParams, TokenizedInput},
    vllm_proto, SglangSchedulerClient, TokenSpeedSchedulerClient, VllmEngineClient,
};
use smg_worker::{
    identity::basic::{ConnectionMode, RequestCompletionSink, RuntimeType, Worker, WorkerType},
    model_card::ModelCard,
    pd::prepared_input::CAPABILITY_LABEL,
    test_support::no_health_check,
};
use tokio::{
    net::TcpListener,
    sync::{mpsc, watch},
    task::JoinHandle,
};
use tonic::transport::Server;

use super::*;
use crate::{
    config::PolicyConfig,
    observability::metrics::metrics_labels,
    policies::PolicyRegistry,
    routers::{
        common::{
            pd_admission::{self, try_admit_decode, Tried},
            placement::{
                self,
                tests::{engine_registry, hearing_pairs_on, pairs_of},
                PipelinePin, Placed, PlacedPair, PlacementInputs, Stated, WireConstraint,
            },
            prefill_load::hold_unbounded,
            retry::is_retryable_response,
            snapshot::WorkerRegistry,
        },
        grpc::{
            backend_client::{BackendClient, BasicWorkerBuilder},
            client::GrpcClient,
            common::stages::{
                cache_partition::CachePartitionDemand,
                encode::{
                    self,
                    tests::{expire_prepared_plan, test_rendezvous_dispatch},
                },
                worker_selection::WorkerSelectionMode,
                ContextRequirements,
            },
            context::{
                DispatchMetadata, EncodeWorkerAssignment, RequestContext, RoutingSnapshot,
                WorkerSelection,
            },
            multimodal::ec_push::PushEncodePlan,
            proto_wrapper::{
                cleanup_mm_shm_handles, collect_vllm_generate_request_shm_handles,
                mm_shm_dev_writable, restage_plan_shm, write_tokenspeed_shm_with,
            },
            test_engine::serve_on_loopback,
            utils::error_reason_for_response,
        },
    },
};

const MODEL: &str = "m";

struct CountingEncoder {
    hits: Arc<AtomicUsize>,
    seen: mpsc::UnboundedSender<()>,
}

#[tonic::async_trait]
impl TokenSpeedEncoder for CountingEncoder {
    async fn encode(
        &self,
        _request: tonic::Request<enc_proto::EncodeRequest>,
    ) -> Result<tonic::Response<enc_proto::EncodeResponse>, tonic::Status> {
        self.hits.fetch_add(1, Ordering::SeqCst);
        let _ = self.seen.send(());
        Ok(tonic::Response::new(enc_proto::EncodeResponse {
            accepted: true,
        }))
    }
}

async fn spawn_encoder() -> (
    String,
    Arc<AtomicUsize>,
    mpsc::UnboundedReceiver<()>,
    JoinHandle<()>,
) {
    let hits = Arc::new(AtomicUsize::new(0));
    let (seen_tx, seen_rx) = mpsc::unbounded_channel();
    let service = TokenSpeedEncoderServer::new(CountingEncoder {
        hits: Arc::clone(&hits),
        seen: seen_tx,
    });
    let (addr, handle) = serve_on_loopback(Server::builder().add_service(service)).await;
    (format!("http://{addr}"), hits, seen_rx, handle)
}

#[expect(
    clippy::disallowed_methods,
    reason = "bounded test fixture; mock engine task is aborted before exit"
)]
async fn spawn_tokenspeed_side() -> (String, BackendClient, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock tokenspeed");
    let port = listener.local_addr().expect("mock addr").port();
    let config = Arc::new(MockConfig {
        admin_port: None,
        host: "127.0.0.1".to_owned(),
        http_base_port: 0,
        http_count: 0,
        grpc_base_port: port,
        grpc_count: 1,
        grpc_wire: SchedulerWire::TokenSpeed,
        zmq_handshake: None,
        zmq_count: 0,
        zmq_start_index: 0,
        model_id: MODEL.to_owned(),
        tokenizer_path: MODEL.to_owned(),
        gen_delay: Duration::ZERO,
        output_tokens: 1,
        realistic: false,
        ..MockConfig::default()
    });
    fresh_for_port(port);
    let handle = tokio::spawn(serve_with_listener(config, listener));
    let url = format!("http://127.0.0.1:{port}");
    let client = TokenSpeedSchedulerClient::connect(&url)
        .await
        .expect("connect mock tokenspeed");
    (
        url,
        BackendClient::Grpc(GrpcClient::TokenSpeed(client)),
        handle,
    )
}

fn ts_worker(url: &str, worker_type: WorkerType, window: Option<&str>) -> Arc<dyn Worker> {
    let mut builder = BasicWorkerBuilder::new(url)
        .model(ModelCard::new(MODEL))
        .worker_type(worker_type)
        .runtime_type(RuntimeType::TokenSpeed)
        .connection_mode(ConnectionMode::Grpc)
        .health_config(no_health_check());
    if let Some(w) = window {
        builder = builder.label("max_running_requests", w);
    }
    let worker = builder.build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

fn epd_plan(id: &str) -> ExecutionPlan {
    ExecutionPlan::EncodePrefillDecode {
        request: ProtoGenerateRequest::TokenSpeed(Box::new(GenerateRequest {
            request_id: id.to_owned(),
            tokenized: Some(TokenizedInput {
                original_text: "hi".to_owned(),
                input_ids: vec![1, 2],
            }),
            sampling_params: Some(SamplingParams {
                max_new_tokens: Some(4),
                n: 1,
                ..Default::default()
            }),
            stream: true,
            ..Default::default()
        })),
    }
}

fn epd_context(
    encoders: &[Arc<dyn Worker>],
    prefill: &Arc<dyn Worker>,
    decode: &Arc<dyn Worker>,
    clients: ClientSelection,
    attempt: u32,
) -> DispatchContext {
    let placed_prefill = Placed::from(Arc::clone(prefill));
    let placed_decode = Placed::from(Arc::clone(decode));
    let ((prefill_worker, decode_placed), ahead) = hold_unbounded(
        (placed_prefill, placed_decode),
        None,
        |(p, _)| p,
        |(p, d)| {
            let (worker, unsent, count) = p.unsent();
            ((worker, d), unsent, count)
        },
    );
    let assignments = encoders
        .iter()
        .enumerate()
        .map(|(item_index, worker)| EncodeWorkerAssignment {
            item_index,
            worker: Arc::clone(worker),
        })
        .collect();
    DispatchContext {
        root_request_id: None,
        request_id: None,
        cache_trace: None,
        attempt,
        ledger: AttemptLedger::default(),
        tried: Vec::new(),
        model_id: MODEL.to_owned(),
        dispatch_model: MODEL.to_owned(),
        streaming: true,
        created: 0,
        headers: None,
        caller: None,
        rate_limit_cell: None,
        routing: RoutingSnapshot {
            context_requirements: ContextRequirements::default(),
            routing_text: None,
            prefill_image_prefix: None,
            rid: None,
            cache_namespace: None,
            needs_vision: true,
            decode_needs_vision: false,
            language_model_reads_grids: true,
            cache_partition: CachePartitionDemand::default(),
            runtime_pin: None,
            compiled_reading: false,
        },
        wire: WireConstraint {
            runtime: RuntimeType::TokenSpeed,
            connection: ConnectionMode::Grpc,
            requires_media_refs: false,
            pipeline: PipelinePin::Any,
            hints: false,
            detail: false,
        },
        constraint_decided_on: None,
        tokenizer: None,
        workers: Some(WorkerSelection::Disaggregated {
            encode_assignments: Some(assignments),
            prefill: prefill_worker,
            decode: decode_placed,
            runtime_type: RuntimeType::TokenSpeed,
        }),
        pd_stated: Stated::nothing(),
        sticky_key: None,
        clients: Some(clients),
        encode_outputs: Some(EncodeOutputs::Rendezvous {
            bootstrap_info: Vec::new(),
            dispatch: test_rendezvous_dispatch(encoders),
        }),
        encode_watch: None,
        dispatch: Some(DispatchMetadata {
            request_id: "epd-wait-req".to_owned(),
            model: MODEL.to_owned(),
            created: 0,
            weight_version: None,
            selection: None,
        }),
        load_guards: None,
        multimodal_inflight: None,
        pd_prefill_guard: Some(ahead),
        requeue_hold: None,
        response: Default::default(),
    }
}

fn error_code(response: &Response) -> Option<String> {
    response
        .headers()
        .get(error::HEADER_X_SMG_ERROR_CODE)
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned)
}

async fn run_beside<T>(
    run: impl Future<Output = Result<(), Response>>,
    meanwhile: impl Future<Output = T>,
) -> (Result<(), Response>, T) {
    const LIMIT: Duration = Duration::from_secs(10);
    tokio::pin!(run, meanwhile);
    let stepped = tokio::time::timeout(LIMIT, async {
        tokio::select! {
            biased;
            stepped = &mut meanwhile => stepped,
            outcome = &mut run => {
                panic!("execute_plan ended before coordination finished: {outcome:?}")
            }
        }
    })
    .await
    .expect("coordination timed out");
    let outcome = tokio::time::timeout(LIMIT, run)
        .await
        .expect("execute_plan timed out");
    (outcome, stepped)
}

async fn assert_encode_succeeded(watch: &mut Option<EncodeWatch>) {
    let rx = &mut watch.as_mut().expect("encode watch present").watch;
    let closed = tokio::time::timeout(Duration::from_secs(5), async {
        while rx.changed().await.is_ok() {}
    })
    .await;
    assert!(closed.is_ok(), "encode supervisor timed out");
    assert!(
        rx.borrow().is_none(),
        "encode supervisor reported failure: {:?}",
        *rx.borrow()
    );
}

#[tokio::test]
async fn a_tokenspeed_epd_request_refuses_dispatch_when_a_pending_encoder_leaves_during_decode_wait(
) {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Leaves {
        Neither,
        FirstRemoved,
        FirstReplaced,
        SecondRemoved,
        SecondReplaced,
    }

    let _on = pd_admission::disable_for_thread(false);
    let _wait = pd_admission::wait_for_thread(Duration::from_secs(30));

    for leaves in [
        Leaves::Neither,
        Leaves::FirstRemoved,
        Leaves::FirstReplaced,
        Leaves::SecondRemoved,
        Leaves::SecondReplaced,
    ] {
        let (enc1_url, enc1_hits, mut enc1_seen, enc1_srv) = spawn_encoder().await;
        let (enc2_url, enc2_hits, mut enc2_seen, enc2_srv) = spawn_encoder().await;
        let (p_url, p_client, p_srv) = spawn_tokenspeed_side().await;
        let (d_url, d_client, d_srv) = spawn_tokenspeed_side().await;

        let registry = Arc::new(WorkerRegistry::new());
        let enc1 = ts_worker(&enc1_url, WorkerType::Encode, None);
        let enc2 = ts_worker(&enc2_url, WorkerType::Encode, None);
        let prefill = ts_worker(&p_url, WorkerType::Prefill, None);
        let decode = ts_worker(&d_url, WorkerType::Decode, Some("1"));
        for w in [&enc1, &enc2, &prefill, &decode] {
            registry.register(Arc::clone(w)).expect("register");
        }
        let stage = WorkerSelectionStage::new(
            Arc::clone(&registry),
            Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
            WorkerSelectionMode::EncodePrefillDecode,
            None,
        );
        let clients = ClientSelection::Disaggregated {
            prefill: p_client,
            decode: d_client,
        };
        let mut ctx = epd_context(
            &[Arc::clone(&enc1), Arc::clone(&enc2)],
            &prefill,
            &decode,
            clients,
            0,
        );
        let Tried::Claimed(room) = try_admit_decode(&decode, 1) else {
            panic!("decode has one room");
        };

        let run = execute_plan(
            &mut ctx,
            epd_plan("epd-wait"),
            true,
            None,
            GroupedDpSticky::default(),
            &stage,
        );
        let meanwhile = async {
            while decode.pd_waiting_rooms() == 0 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
            match leaves {
                Leaves::Neither => {}
                Leaves::FirstRemoved => {
                    assert!(registry.remove_by_url(enc1.url()).is_some());
                }
                Leaves::FirstReplaced => {
                    assert!(registry.remove_by_url(enc1.url()).is_some());
                    registry
                        .register(ts_worker(&enc1_url, WorkerType::Encode, None))
                        .expect("reregister enc1");
                }
                Leaves::SecondRemoved => {
                    assert!(registry.remove_by_url(enc2.url()).is_some());
                }
                Leaves::SecondReplaced => {
                    assert!(registry.remove_by_url(enc2.url()).is_some());
                    registry
                        .register(ts_worker(&enc2_url, WorkerType::Encode, None))
                        .expect("reregister enc2");
                }
            }
            drop(room);
        };
        let (outcome, ()) = run_beside(run, meanwhile).await;

        match leaves {
            Leaves::Neither => {
                outcome.expect("live encoders dispatch cleanly after decode wait");
                tokio::time::timeout(Duration::from_secs(5), enc1_seen.recv())
                    .await
                    .expect("enc1 called")
                    .expect("enc1 signal");
                tokio::time::timeout(Duration::from_secs(5), enc2_seen.recv())
                    .await
                    .expect("enc2 called")
                    .expect("enc2 signal");
                assert_eq!(enc1_hits.load(Ordering::SeqCst), 1);
                assert_eq!(enc2_hits.load(Ordering::SeqCst), 1);
                assert_encode_succeeded(&mut ctx.encode_watch).await;
            }
            _ => {
                let response =
                    outcome.expect_err("removed or replaced encoder must refuse dispatch");
                assert_eq!(
                    response.status(),
                    StatusCode::SERVICE_UNAVAILABLE,
                    "{leaves:?}"
                );
                assert_eq!(
                    error_code(&response).as_deref(),
                    Some("encode_worker_failed_to_start"),
                    "{leaves:?}"
                );
                assert_eq!(
                    error_reason_for_response(&response),
                    metrics_labels::REASON_NO_AVAILABLE_WORKERS,
                    "{leaves:?}"
                );
                assert!(
                    !is_retryable_response(&response),
                    "{leaves:?}: stale rendezvous encode must not retry"
                );
                tokio::task::yield_now().await;
                assert_eq!(
                    enc1_hits.load(Ordering::SeqCst),
                    0,
                    "{leaves:?}: enc1 must not receive RPC"
                );
                assert_eq!(
                    enc2_hits.load(Ordering::SeqCst),
                    0,
                    "{leaves:?}: enc2 must not receive RPC"
                );
                assert_eq!(decode.pd_admitted(), 0, "{leaves:?}: decode claim released");
                assert_eq!(
                    (decode.load(), enc1.load(), enc2.load()),
                    (0, 0, 0),
                    "{leaves:?}"
                );
            }
        }

        drop(ctx);
        if leaves != Leaves::Neither {
            assert_eq!(
                prefill.load(),
                0,
                "{leaves:?}: prefill guard released on drop"
            );
        }
        for h in [enc1_srv, enc2_srv, p_srv, d_srv] {
            h.abort();
        }
    }
}

#[tokio::test]
async fn a_tokenspeed_epd_retry_with_pending_encode_jobs_revalidates_encoders_without_waiting() {
    let _on = pd_admission::disable_for_thread(false);
    let _wait = pd_admission::wait_for_thread(Duration::from_secs(30));

    for removed in [false, true] {
        let (enc_url, enc_hits, mut enc_seen, enc_srv) = spawn_encoder().await;
        let (p_url, p_client, p_srv) = spawn_tokenspeed_side().await;
        let (d_url, d_client, d_srv) = spawn_tokenspeed_side().await;

        let registry = Arc::new(WorkerRegistry::new());
        let enc = ts_worker(&enc_url, WorkerType::Encode, None);
        let prefill = ts_worker(&p_url, WorkerType::Prefill, None);
        let decode = ts_worker(&d_url, WorkerType::Decode, Some("1"));
        for w in [&enc, &prefill, &decode] {
            registry.register(Arc::clone(w)).expect("register");
        }
        if removed {
            assert!(registry.remove_by_url(enc.url()).is_some());
        }
        let stage = WorkerSelectionStage::new(
            Arc::clone(&registry),
            Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
            WorkerSelectionMode::EncodePrefillDecode,
            None,
        );
        let clients = ClientSelection::Disaggregated {
            prefill: p_client,
            decode: d_client,
        };
        let mut ctx = epd_context(&[Arc::clone(&enc)], &prefill, &decode, clients, 1);

        let outcome = execute_plan(
            &mut ctx,
            epd_plan("epd-retry"),
            true,
            None,
            GroupedDpSticky::default(),
            &stage,
        )
        .await;

        if removed {
            let response = outcome.expect_err("retry with removed encoder must refuse");
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(
                error_code(&response).as_deref(),
                Some("encode_worker_failed_to_start")
            );
            assert!(!is_retryable_response(&response));
            tokio::task::yield_now().await;
            assert_eq!(enc_hits.load(Ordering::SeqCst), 0);
            assert_eq!(decode.pd_admitted(), 0);
            assert_eq!((decode.load(), enc.load()), (0, 0));
        } else {
            outcome.expect("retry with live encoder dispatches");
            tokio::time::timeout(Duration::from_secs(5), enc_seen.recv())
                .await
                .expect("enc called")
                .expect("enc signal");
            assert_eq!(enc_hits.load(Ordering::SeqCst), 1);
            assert_encode_succeeded(&mut ctx.encode_watch).await;
        }

        drop(ctx);
        if removed {
            assert_eq!(prefill.load(), 0);
        }
        for h in [enc_srv, p_srv, d_srv] {
            h.abort();
        }
    }
}

struct TestShmCleanup(Option<common_proto::ShmHandle>);

impl Drop for TestShmCleanup {
    fn drop(&mut self) {
        if let Some(handle) = self.0.take() {
            cleanup_mm_shm_handles(&[handle]);
        }
    }
}

#[expect(
    clippy::disallowed_methods,
    reason = "bounded test fixture; mock engine task is aborted before exit"
)]
async fn spawn_vllm_side() -> (String, BackendClient, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock vllm");
    let port = listener.local_addr().expect("mock addr").port();
    let config = Arc::new(MockConfig {
        admin_port: None,
        host: "127.0.0.1".to_owned(),
        http_base_port: 0,
        http_count: 0,
        grpc_base_port: port,
        grpc_count: 1,
        grpc_wire: SchedulerWire::Vllm,
        zmq_handshake: None,
        zmq_count: 0,
        zmq_start_index: 0,
        model_id: MODEL.to_owned(),
        tokenizer_path: MODEL.to_owned(),
        gen_delay: Duration::ZERO,
        output_tokens: 1,
        realistic: false,
        ..MockConfig::default()
    });
    fresh_for_port(port);
    let handle = tokio::spawn(serve_with_listener(config, listener));
    let url = format!("http://127.0.0.1:{port}");
    let client = VllmEngineClient::connect(&url)
        .await
        .expect("connect mock vllm");
    (url, BackendClient::Grpc(GrpcClient::Vllm(client)), handle)
}

fn vllm_worker(url: &str, worker_type: WorkerType, window: Option<&str>) -> Arc<dyn Worker> {
    let mut builder = BasicWorkerBuilder::new(url)
        .model(ModelCard::new(MODEL))
        .worker_type(worker_type)
        .runtime_type(RuntimeType::Vllm)
        .connection_mode(ConnectionMode::Grpc)
        .health_config(no_health_check());
    if let Some(w) = window {
        builder = builder.label("max_running_requests", w);
    }
    let worker = builder.build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

fn vllm_shm_plan(id: &str, handle: common_proto::ShmHandle, epd: bool) -> ExecutionPlan {
    let req = ProtoGenerateRequest::Vllm(Box::new(vllm_proto::GenerateRequest {
        request_id: id.to_owned(),
        mm_inputs: Some(vllm_proto::MultimodalInputs {
            pixel_values: Some(vllm_proto::TensorData {
                shape: vec![16],
                dtype: "uint8".to_owned(),
                payload: Some(vllm_proto::tensor_data::Payload::Shm(handle)),
            }),
            ..Default::default()
        }),
        sampling_params: Some(vllm_proto::SamplingParams {
            max_tokens: Some(4),
            n: 1,
            ..Default::default()
        }),
        stream: true,
        ..Default::default()
    }));
    if epd {
        ExecutionPlan::EncodePrefillDecode { request: req }
    } else {
        ExecutionPlan::PrefillDecode(req)
    }
}

#[tokio::test]
async fn a_vllm_push_request_unlinks_staged_shm_on_pre_dispatch_returns() {
    if !mm_shm_dev_writable() {
        return;
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Case {
        PushEncoderRemoved,
        AdmissionTimeout,
        PrefillRemovedTerminal,
        PrefillRemovedRetryable,
    }

    let _on = pd_admission::disable_for_thread(false);

    for case in [
        Case::PushEncoderRemoved,
        Case::AdmissionTimeout,
        Case::PrefillRemovedTerminal,
        Case::PrefillRemovedRetryable,
    ] {
        let wait_limit = if case == Case::AdmissionTimeout {
            Duration::from_millis(20)
        } else {
            Duration::from_secs(30)
        };
        let _wait = pd_admission::wait_for_thread(wait_limit);

        let (p_url, p_client, p_srv) = spawn_vllm_side().await;
        let (d_url, d_client, d_srv) = spawn_vllm_side().await;
        let registry = Arc::new(WorkerRegistry::new());
        let enc = vllm_worker("grpc://127.0.0.1:9", WorkerType::Encode, None);
        let prefill = vllm_worker(&p_url, WorkerType::Prefill, None);
        let decode = vllm_worker(&d_url, WorkerType::Decode, Some("1"));
        for w in [&enc, &prefill, &decode] {
            registry.register(Arc::clone(w)).expect("register");
        }
        let is_push = case != Case::PrefillRemovedRetryable;
        let stage = WorkerSelectionStage::new(
            Arc::clone(&registry),
            Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
            if is_push {
                WorkerSelectionMode::EncodePrefillDecode
            } else {
                WorkerSelectionMode::PrefillDecode
            },
            None,
        );
        let clients = ClientSelection::Disaggregated {
            prefill: p_client,
            decode: d_client,
        };
        let mut ctx = epd_context(
            if is_push {
                std::slice::from_ref(&enc)
            } else {
                &[]
            },
            &prefill,
            &decode,
            clients,
            0,
        );
        ctx.wire.runtime = RuntimeType::Vllm;
        ctx.workers = Some(WorkerSelection::Disaggregated {
            encode_assignments: is_push.then(|| {
                vec![EncodeWorkerAssignment {
                    item_index: 0,
                    worker: Arc::clone(&enc),
                }]
            }),
            prefill: Arc::clone(&prefill),
            decode: Placed::from(Arc::clone(&decode)),
            runtime_type: RuntimeType::Vllm,
        });
        ctx.encode_outputs = is_push.then(|| {
            EncodeOutputs::Push(PushEncodePlan {
                encoder: Arc::clone(&enc),
                destination: None,
                fanout: None,
            })
        });

        let handle = write_tokenspeed_shm_with(16, |buf| {
            buf.fill(7);
            Ok(())
        })
        .expect("stage shm");
        let shm_path = Path::new("/dev/shm").join(&handle.name);
        let _cleanup = TestShmCleanup(Some(handle.clone()));
        assert!(shm_path.exists(), "{case:?}: shm must exist before run");

        let Tried::Claimed(room) = try_admit_decode(&decode, 1) else {
            panic!("decode has one room");
        };
        let last_attempt = case != Case::PrefillRemovedRetryable;
        let mut plan = vllm_shm_plan("vllm-shm", handle, is_push);
        let retained = (!last_attempt).then(|| ShmGuard::of(plan.generate_requests_mut()));
        let attempt_plan = if retained.is_some() {
            let mut cloned = plan.clone();
            restage_plan_shm(&mut cloned).expect("restage attempt shm");
            cloned
        } else {
            plan
        };
        let attempt_path = match &attempt_plan {
            ExecutionPlan::PrefillDecode(ProtoGenerateRequest::Vllm(r)) => {
                collect_vllm_generate_request_shm_handles(r)
                    .into_iter()
                    .next()
                    .map(|h| Path::new("/dev/shm").join(h.name))
            }
            _ => None,
        };
        let outcome = if case == Case::AdmissionTimeout {
            let outcome = execute_plan(
                &mut ctx,
                attempt_plan,
                last_attempt,
                None,
                GroupedDpSticky::default(),
                &stage,
            )
            .await;
            drop(room);
            outcome
        } else {
            let run = execute_plan(
                &mut ctx,
                attempt_plan,
                last_attempt,
                None,
                GroupedDpSticky::default(),
                &stage,
            );
            let meanwhile = async {
                while decode.pd_waiting_rooms() == 0 {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
                if case == Case::PushEncoderRemoved {
                    assert!(registry.remove_by_url(enc.url()).is_some());
                } else {
                    assert!(registry.remove_by_url(prefill.url()).is_some());
                }
                drop(room);
            };
            run_beside(run, meanwhile).await.0
        };

        let response = outcome.expect_err("pre-dispatch check must refuse");
        assert_eq!(
            response.status(),
            StatusCode::SERVICE_UNAVAILABLE,
            "{case:?}"
        );
        if case == Case::PushEncoderRemoved {
            assert_eq!(
                error_code(&response).as_deref(),
                Some("encode_worker_failed_to_start")
            );
            assert!(!is_retryable_response(&response));
        }
        if case == Case::PrefillRemovedRetryable {
            assert!(is_retryable_response(&response));
            if let Some(path) = attempt_path {
                assert_ne!(path, shm_path);
                assert!(
                    !path.exists(),
                    "{case:?}: attempt's own unsent SHM must be unlinked on pre-dispatch return"
                );
            }
            assert!(
                shm_path.exists(),
                "{case:?}: retained ShmGuard must keep original SHM for the next attempt"
            );
            drop(retained);
            assert!(
                !shm_path.exists(),
                "{case:?}: dropping retained ShmGuard must unlink original SHM"
            );
        } else {
            assert!(
                !shm_path.exists(),
                "{case:?}: terminal pre-dispatch return must unlink staged SHM"
            );
        }

        drop(ctx);
        for h in [p_srv, d_srv] {
            h.abort();
        }
    }
}

#[cfg(feature = "gateway-api")]
#[tokio::test]
async fn pool_unavailable_on_non_last_attempt_unlinks_staged_shm() {
    use smg_worker::inference_pool::InferencePoolKey;

    use crate::{
        routers::{inference_pool::InferencePoolScope, TenantRequestMeta},
        tenant::TenantKey,
    };

    if !mm_shm_dev_writable() {
        return;
    }
    let (p_url, p_client, p_srv) = spawn_vllm_side().await;
    let (d_url, d_client, d_srv) = spawn_vllm_side().await;
    let registry = Arc::new(WorkerRegistry::new());
    let prefill = vllm_worker(&p_url, WorkerType::Prefill, None);
    let decode = vllm_worker(&d_url, WorkerType::Decode, None);
    registry.register(Arc::clone(&prefill)).expect("register p");
    registry.register(Arc::clone(&decode)).expect("register d");
    let stage = WorkerSelectionStage::new(
        Arc::clone(&registry),
        Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
        WorkerSelectionMode::PrefillDecode,
        None,
    );
    let clients = ClientSelection::Disaggregated {
        prefill: p_client,
        decode: d_client,
    };
    let mut ctx = epd_context(&[], &prefill, &decode, clients, 0);
    ctx.wire.runtime = RuntimeType::Vllm;
    ctx.caller = Some(
        TenantRequestMeta::new(TenantKey::new("test-tenant")).with_extension(Arc::new(
            InferencePoolScope::new(
                InferencePoolKey::new("ml", "empty").expect("pool key"),
                None,
            ),
        )),
    );
    ctx.workers = Some(WorkerSelection::Disaggregated {
        encode_assignments: None,
        prefill: Arc::clone(&prefill),
        decode: Placed::from(Arc::clone(&decode)),
        runtime_type: RuntimeType::Vllm,
    });
    let handle = write_tokenspeed_shm_with(16, |buf| {
        buf.fill(7);
        Ok(())
    })
    .expect("stage shm");
    let shm_path = Path::new("/dev/shm").join(&handle.name);
    let _cleanup = TestShmCleanup(Some(handle.clone()));
    let plan = vllm_shm_plan("vllm-pool-unavail", handle, false);
    let response = execute_plan(
        &mut ctx,
        plan,
        false,
        None,
        GroupedDpSticky::default(),
        &stage,
    )
    .await
    .expect_err("worker outside InferencePool must be refused");
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(!is_retryable_response(&response));
    assert!(
        !shm_path.exists(),
        "non-retryable pool_unavailable on non-last attempt must unlink staged SHM"
    );
    drop(ctx);
    for h in [p_srv, d_srv] {
        h.abort();
    }
}

struct CountingSglangEncoder {
    hits: Arc<AtomicUsize>,
    seen: mpsc::UnboundedSender<()>,
    gate: Option<(Arc<AtomicUsize>, usize, watch::Sender<bool>)>,
}

#[tonic::async_trait]
impl SglangEncoder for CountingSglangEncoder {
    async fn encode(
        &self,
        _request: tonic::Request<sglang_enc::EncodeRequest>,
    ) -> Result<tonic::Response<sglang_enc::EncodeResponse>, tonic::Status> {
        self.hits.fetch_add(1, Ordering::SeqCst);
        let _ = self.seen.send(());
        if let Some((total, expected, ready)) = &self.gate {
            if total.fetch_add(1, Ordering::SeqCst) + 1 >= *expected {
                let _ = ready.send(true);
            }
        }
        Ok(tonic::Response::new(sglang_enc::EncodeResponse::default()))
    }

    async fn send(
        &self,
        _request: tonic::Request<sglang_enc::SendRequest>,
    ) -> Result<tonic::Response<sglang_enc::SendResponse>, tonic::Status> {
        Err(tonic::Status::unimplemented("unused in unit test"))
    }

    async fn scheduler_receive_url(
        &self,
        _request: tonic::Request<sglang_enc::SchedulerReceiveUrlRequest>,
    ) -> Result<tonic::Response<sglang_enc::SchedulerReceiveUrlResponse>, tonic::Status> {
        Err(tonic::Status::unimplemented("unused in unit test"))
    }
}

fn sglang_prepared_cap(role: WorkerType, receive_endpoint: &str) -> String {
    let mut cap = encode::test_capability(role, 1);
    cap.bootstrap_host = "127.0.0.1".into();
    cap.bootstrap_port = 8998;
    cap.receive_endpoint = receive_endpoint.into();
    cap.ready = true;
    serde_json::to_string(&cap).expect("capability json")
}

fn sglang_prepared_worker(
    url: &str,
    role: WorkerType,
    receive_endpoint: &str,
    window: Option<&str>,
) -> Arc<dyn Worker> {
    let mut builder = BasicWorkerBuilder::new(url)
        .model(ModelCard::new(MODEL))
        .worker_type(role)
        .runtime_type(RuntimeType::Sglang)
        .connection_mode(ConnectionMode::Grpc)
        .health_config(no_health_check())
        .label("supports_vision", "true")
        .label("sglang_prepared_key", "same-pd-contract")
        .label(
            "mm_processor",
            if role == WorkerType::Encode {
                "smg"
            } else {
                ""
            },
        )
        .label("mm_media_ref_schemes", "http,https,data")
        .label(
            CAPABILITY_LABEL,
            sglang_prepared_cap(role, receive_endpoint),
        );
    if let Some(w) = window {
        builder = builder.label("max_running_requests", w);
    }
    let worker = builder.build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

async fn spawn_sglang_encoder(
    receive_endpoint: &str,
    gate: Option<(Arc<AtomicUsize>, usize, watch::Sender<bool>)>,
) -> (
    Arc<dyn Worker>,
    Arc<AtomicUsize>,
    mpsc::UnboundedReceiver<()>,
    JoinHandle<()>,
) {
    let hits = Arc::new(AtomicUsize::new(0));
    let (seen_tx, seen_rx) = mpsc::unbounded_channel();
    let service = SglangEncoderServer::new(CountingSglangEncoder {
        hits: Arc::clone(&hits),
        seen: seen_tx,
        gate,
    });
    let (addr, handle) = serve_on_loopback(Server::builder().add_service(service)).await;
    let worker = sglang_prepared_worker(
        &format!("grpc://{addr}"),
        WorkerType::Encode,
        receive_endpoint,
        None,
    );
    (worker, hits, seen_rx, handle)
}

struct GatedSglangPrefill {
    inner_url: String,
    gate: watch::Receiver<bool>,
}

#[tonic::async_trait]
impl SglangScheduler for GatedSglangPrefill {
    type GenerateStream = BoxStream<'static, Result<sglang_proto::GenerateResponse, tonic::Status>>;
    type GetTokenizerStream =
        BoxStream<'static, Result<common_proto::GetTokenizerChunk, tonic::Status>>;
    type SubscribeKvEventsStream =
        BoxStream<'static, Result<common_proto::KvEventBatch, tonic::Status>>;

    async fn generate(
        &self,
        request: tonic::Request<sglang_proto::GenerateRequest>,
    ) -> Result<tonic::Response<Self::GenerateStream>, tonic::Status> {
        let mut gate = self.gate.clone();
        gate.wait_for(|ready| *ready)
            .await
            .map_err(|_| tonic::Status::cancelled("encoder gate dropped"))?;
        let mut client = RawSglangClient::connect(self.inner_url.clone())
            .await
            .map_err(|e| tonic::Status::unavailable(e.to_string()))?;
        let stream = client.generate(request.into_inner()).await?.into_inner();
        Ok(tonic::Response::new(Box::pin(stream)))
    }

    async fn embed(
        &self,
        _: tonic::Request<sglang_proto::EmbedRequest>,
    ) -> Result<tonic::Response<sglang_proto::EmbedResponse>, tonic::Status> {
        Err(tonic::Status::unimplemented("unused in unit test"))
    }

    async fn health_check(
        &self,
        _: tonic::Request<sglang_proto::HealthCheckRequest>,
    ) -> Result<tonic::Response<sglang_proto::HealthCheckResponse>, tonic::Status> {
        Ok(tonic::Response::new(
            sglang_proto::HealthCheckResponse::default(),
        ))
    }

    async fn abort(
        &self,
        _: tonic::Request<sglang_proto::AbortRequest>,
    ) -> Result<tonic::Response<sglang_proto::AbortResponse>, tonic::Status> {
        Ok(tonic::Response::new(sglang_proto::AbortResponse {
            success: true,
            ..Default::default()
        }))
    }

    async fn get_model_info(
        &self,
        _: tonic::Request<sglang_proto::GetModelInfoRequest>,
    ) -> Result<tonic::Response<sglang_proto::GetModelInfoResponse>, tonic::Status> {
        Err(tonic::Status::unimplemented("unused in unit test"))
    }

    async fn get_server_info(
        &self,
        _: tonic::Request<sglang_proto::GetServerInfoRequest>,
    ) -> Result<tonic::Response<sglang_proto::GetServerInfoResponse>, tonic::Status> {
        Err(tonic::Status::unimplemented("unused in unit test"))
    }

    async fn get_loads(
        &self,
        _: tonic::Request<sglang_proto::GetLoadsRequest>,
    ) -> Result<tonic::Response<sglang_proto::GetLoadsResponse>, tonic::Status> {
        Err(tonic::Status::unimplemented("unused in unit test"))
    }

    async fn flush_cache(
        &self,
        _: tonic::Request<common_proto::FlushCacheRequest>,
    ) -> Result<tonic::Response<common_proto::FlushCacheResponse>, tonic::Status> {
        Err(tonic::Status::unimplemented("unused in unit test"))
    }

    async fn start_profile(
        &self,
        _: tonic::Request<common_proto::StartProfileRequest>,
    ) -> Result<tonic::Response<common_proto::ProfileResponse>, tonic::Status> {
        Err(tonic::Status::unimplemented("unused in unit test"))
    }

    async fn stop_profile(
        &self,
        _: tonic::Request<common_proto::StopProfileRequest>,
    ) -> Result<tonic::Response<common_proto::ProfileResponse>, tonic::Status> {
        Err(tonic::Status::unimplemented("unused in unit test"))
    }

    async fn get_tokenizer(
        &self,
        _: tonic::Request<common_proto::GetTokenizerRequest>,
    ) -> Result<tonic::Response<Self::GetTokenizerStream>, tonic::Status> {
        Err(tonic::Status::unimplemented("unused in unit test"))
    }

    async fn subscribe_kv_events(
        &self,
        _: tonic::Request<common_proto::SubscribeKvEventsRequest>,
    ) -> Result<tonic::Response<Self::SubscribeKvEventsStream>, tonic::Status> {
        Err(tonic::Status::unimplemented("unused in unit test"))
    }

    async fn load_lo_ra_adapter(
        &self,
        _: tonic::Request<sglang_proto::LoadLoRaAdapterRequest>,
    ) -> Result<tonic::Response<sglang_proto::LoadLoRaAdapterResponse>, tonic::Status> {
        Err(tonic::Status::unimplemented("unused in unit test"))
    }

    async fn unload_lo_ra_adapter(
        &self,
        _: tonic::Request<sglang_proto::UnloadLoRaAdapterRequest>,
    ) -> Result<tonic::Response<sglang_proto::UnloadLoRaAdapterResponse>, tonic::Status> {
        Err(tonic::Status::unimplemented("unused in unit test"))
    }

    async fn list_loaded_lo_ra_adapters(
        &self,
        _: tonic::Request<sglang_proto::ListLoadedLoRaAdaptersRequest>,
    ) -> Result<tonic::Response<sglang_proto::ListLoadedLoRaAdaptersResponse>, tonic::Status> {
        Err(tonic::Status::unimplemented("unused in unit test"))
    }
}

async fn spawn_gated_sglang_prefill(
    gate: watch::Receiver<bool>,
) -> (String, BackendClient, Vec<JoinHandle<()>>) {
    let (inner_url, _inner_client, inner_srv) = spawn_sglang_side(Role::Prefill).await;
    let service = SglangSchedulerServer::new(GatedSglangPrefill { inner_url, gate });
    let (addr, proxy_srv) = serve_on_loopback(Server::builder().add_service(service)).await;
    let url = format!("http://{addr}");
    let client = SglangSchedulerClient::connect(&url)
        .await
        .expect("connect gated sglang prefill");
    (
        url,
        BackendClient::Grpc(GrpcClient::Sglang(client)),
        vec![proxy_srv, inner_srv],
    )
}

#[expect(
    clippy::disallowed_methods,
    reason = "bounded test fixture; mock engine task is aborted before exit"
)]
async fn spawn_sglang_side(role: Role) -> (String, BackendClient, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock sglang");
    let port = listener.local_addr().expect("mock addr").port();
    let config = Arc::new(MockConfig {
        admin_port: None,
        host: "127.0.0.1".to_owned(),
        http_base_port: 0,
        http_count: 0,
        grpc_base_port: port,
        grpc_count: 1,
        grpc_wire: SchedulerWire::Sglang,
        role: Some(role),
        bootstrap_base_port: None,
        zmq_handshake: None,
        zmq_count: 0,
        zmq_start_index: 0,
        model_id: MODEL.to_owned(),
        tokenizer_path: MODEL.to_owned(),
        gen_delay: Duration::ZERO,
        output_tokens: 1,
        realistic: false,
        ..MockConfig::default()
    });
    fresh_for_port(port);
    let handle = tokio::spawn(serve_with_listener(config, listener));
    let url = format!("http://127.0.0.1:{port}");
    let client = SglangSchedulerClient::connect(&url)
        .await
        .expect("connect mock sglang");
    (url, BackendClient::Grpc(GrpcClient::Sglang(client)), handle)
}

fn prepared_image_and_two_videos_plan(n: u32) -> PreparedInputPlan {
    let req = Arc::new(
        serde_json::from_value(serde_json::json!({
            "model": MODEL,
            "n": n,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "https://example.test/img.png"}},
                {"type": "video_url", "video_url": {"url": "https://example.test/v1.mp4"}},
                {"type": "video_url", "video_url": {"url": "https://example.test/v2.mp4"}}
            ]}]
        }))
        .expect("chat request"),
    );
    let ctx = RequestContext::for_chat(req, None, MODEL.into(), encode::test_components());
    encode::plan_prepared_input(&ctx)
        .expect("valid prepared plan")
        .expect("media produces a prepared plan")
}

fn sglang_epd_plan(id: &str, n: u32) -> ExecutionPlan {
    ExecutionPlan::EncodePrefillDecode {
        request: ProtoGenerateRequest::Sglang(Box::new(sglang_proto::GenerateRequest {
            request_id: id.to_owned(),
            tokenized: Some(sglang_proto::TokenizedInput {
                original_text: "hi".to_owned(),
                input_ids: vec![1, 2],
            }),
            sampling_params: Some(sglang_proto::SamplingParams {
                max_new_tokens: Some(4),
                n,
                ..Default::default()
            }),
            disaggregated_params: Some(sglang_proto::DisaggregatedParams {
                bootstrap_host: "127.0.0.1".to_owned(),
                bootstrap_port: 8998,
                bootstrap_room: 17,
            }),
            stream: true,
            ..Default::default()
        })),
    }
}

#[tokio::test]
async fn a_prepared_input_epd_request_ignores_unused_departed_encoder_and_fails_over_used_one() {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Case {
        UnusedRemovedSingle,
        UnusedRemovedFanout,
        UsedRemovedSingleFailover,
        UsedReplacedSingleFailover,
        UsedRemovedFanoutNonRetryable,
    }

    let _on = pd_admission::disable_for_thread(false);
    let _wait = pd_admission::wait_for_thread(Duration::from_secs(30));

    for case in [
        Case::UnusedRemovedSingle,
        Case::UnusedRemovedFanout,
        Case::UsedRemovedSingleFailover,
        Case::UsedReplacedSingleFailover,
        Case::UsedRemovedFanoutNonRetryable,
    ] {
        let n = match case {
            Case::UnusedRemovedFanout | Case::UsedRemovedFanoutNonRetryable => 2,
            _ => 1,
        };
        let total_hits = Arc::new(AtomicUsize::new(0));
        let (gate_tx, gate_rx) = watch::channel(false);
        let enc_gate = Some((Arc::clone(&total_hits), (3 * n) as usize, gate_tx));
        let (enc_a, a_hits, mut a_seen, a_srv) =
            spawn_sglang_encoder("10.0.0.9:5000", enc_gate.clone()).await;
        let (enc_b, b_hits, mut b_seen, b_srv) =
            spawn_sglang_encoder("10.0.0.10:5000", enc_gate).await;
        let (enc_c, c_hits, _c_seen, c_srv) = spawn_sglang_encoder("10.0.0.11:5000", None).await;
        let (enc_spare, _spare_hits, _spare_seen, spare_srv) =
            spawn_sglang_encoder("10.0.0.12:5000", None).await;
        let (p_url, p_client, mut p_srvs) = spawn_gated_sglang_prefill(gate_rx).await;
        let (d_url, d_client, d_srv) = spawn_sglang_side(Role::Decode).await;

        let registry = Arc::new(WorkerRegistry::new());
        let prefill = sglang_prepared_worker(&p_url, WorkerType::Prefill, "10.0.0.9:5000", None);
        let decode = sglang_prepared_worker(&d_url, WorkerType::Decode, "10.0.0.9:5000", Some("2"));
        for w in [&enc_a, &enc_b, &enc_c, &enc_spare, &prefill, &decode] {
            registry.register(Arc::clone(w)).expect("register");
        }
        let stage = WorkerSelectionStage::new(
            Arc::clone(&registry),
            Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
            WorkerSelectionMode::EncodePrefillDecode,
            None,
        );
        let clients = ClientSelection::Disaggregated {
            prefill: p_client,
            decode: d_client,
        };
        let encoders = [Arc::clone(&enc_a), Arc::clone(&enc_b), Arc::clone(&enc_c)];
        let mut ctx = epd_context(&encoders, &prefill, &decode, clients, 0);
        ctx.wire.runtime = RuntimeType::Sglang;
        ctx.wire.requires_media_refs = true;
        ctx.workers = Some(WorkerSelection::Disaggregated {
            encode_assignments: Some(
                encoders
                    .iter()
                    .enumerate()
                    .map(|(item_index, worker)| EncodeWorkerAssignment {
                        item_index,
                        worker: Arc::clone(worker),
                    })
                    .collect(),
            ),
            prefill: Arc::clone(&prefill),
            decode: Placed::from(Arc::clone(&decode)),
            runtime_type: RuntimeType::Sglang,
        });
        ctx.encode_outputs = Some(EncodeOutputs::PreparedInput(Box::new(
            prepared_image_and_two_videos_plan(n),
        )));

        let Tried::Claimed(rooms) = try_admit_decode(&decode, 2) else {
            panic!("decode has two rooms");
        };
        let last_attempt = n > 1;
        let plan = sglang_epd_plan("sg-prep-wait", n);
        let run = execute_plan(
            &mut ctx,
            plan.clone(),
            last_attempt,
            None,
            GroupedDpSticky::default(),
            &stage,
        );
        let meanwhile = async {
            while decode.pd_waiting_rooms() == 0 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
            match case {
                Case::UnusedRemovedSingle | Case::UnusedRemovedFanout => {
                    assert!(registry.remove_by_url(enc_c.url()).is_some());
                }
                Case::UsedRemovedSingleFailover => {
                    assert!(registry.remove_by_url(enc_a.url()).is_some());
                }
                Case::UsedReplacedSingleFailover => {
                    assert!(registry.remove_by_url(enc_a.url()).is_some());
                    registry
                        .register(sglang_prepared_worker(
                            enc_a.url(),
                            WorkerType::Encode,
                            "10.0.0.9:5000",
                            None,
                        ))
                        .expect("reregister enc_a");
                }
                Case::UsedRemovedFanoutNonRetryable => {
                    assert!(registry.remove_by_url(enc_b.url()).is_some());
                }
            }
            drop(rooms);
        };
        let (outcome, ()) = run_beside(run, meanwhile).await;

        match case {
            Case::UnusedRemovedSingle | Case::UnusedRemovedFanout => {
                outcome.expect("unused departed encoder must not block prepared dispatch");
                for _ in 0..(2 * n) {
                    tokio::time::timeout(Duration::from_secs(5), a_seen.recv())
                        .await
                        .expect("enc_a called")
                        .expect("enc_a signal");
                }
                for _ in 0..n {
                    tokio::time::timeout(Duration::from_secs(5), b_seen.recv())
                        .await
                        .expect("enc_b called")
                        .expect("enc_b signal");
                }
                assert_eq!(a_hits.load(Ordering::SeqCst), (2 * n) as usize, "{case:?}");
                assert_eq!(b_hits.load(Ordering::SeqCst), n as usize, "{case:?}");
                assert_eq!(c_hits.load(Ordering::SeqCst), 0, "{case:?}");
                if n == 1 {
                    assert_encode_succeeded(&mut ctx.encode_watch).await;
                }
            }
            Case::UsedRemovedSingleFailover | Case::UsedReplacedSingleFailover => {
                let response = outcome.expect_err("used stale encoder must refuse dispatch");
                assert_eq!(
                    response.status(),
                    StatusCode::SERVICE_UNAVAILABLE,
                    "{case:?}"
                );
                assert_eq!(
                    error_code(&response).as_deref(),
                    Some("encode_worker_failed_to_start"),
                    "{case:?}"
                );
                assert!(
                    is_retryable_response(&response),
                    "{case:?}: single-sample prepared request must stay retryable for encoder failover"
                );
                let FailedEncode(failed_url) = response
                    .extensions()
                    .get::<FailedEncode>()
                    .expect("single-sample prepared refusal must attach FailedEncode");
                assert_eq!(failed_url, enc_a.base_url(), "{case:?}");
                assert!(
                    matches!(ctx.encode_outputs, Some(EncodeOutputs::PreparedInput(_))),
                    "{case:?}: prepared plan must stay retained for retry"
                );
                tokio::task::yield_now().await;
                assert_eq!(
                    (
                        a_hits.load(Ordering::SeqCst),
                        b_hits.load(Ordering::SeqCst),
                        c_hits.load(Ordering::SeqCst),
                    ),
                    (0, 0, 0),
                    "{case:?}: no encoder RPC may be sent"
                );

                // Exercise the pipeline's FailedEncode failover path: keep P/D, re-pick encoders.
                ctx.load_guards = None;
                ctx.pd_prefill_guard = None;
                assert_eq!(decode.pd_admitted(), 0, "{case:?}");
                assert_eq!(
                    (
                        prefill.load(),
                        decode.load(),
                        enc_a.load(),
                        enc_b.load(),
                        enc_c.load(),
                    ),
                    (0, 0, 0, 0, 0),
                    "{case:?}"
                );
                placement::note_tried(&mut ctx.tried, failed_url);
                if let Some(WorkerSelection::Disaggregated {
                    decode: kept_d,
                    encode_assignments,
                    ..
                }) = &mut ctx.workers
                {
                    *kept_d = Placed::from(Arc::clone(kept_d.worker()));
                    *encode_assignments = None;
                }
                stage
                    .reselect(&mut ctx, &plan)
                    .await
                    .expect("reselect must keep live P/D and pick live spare encoders");
                let picked = ctx.workers.as_ref().expect("reselected workers");
                assert!(Arc::ptr_eq(picked.prefill_worker().expect("p"), &prefill));
                assert!(Arc::ptr_eq(picked.decode_worker().expect("d"), &decode));
                let reselected = picked.encode_assignments().expect("reselected encoders");
                assert!(!reselected.is_empty());
                assert!(
                    reselected
                        .iter()
                        .all(|a| a.worker.base_url() != enc_a.base_url()),
                    "{case:?}: stale encoder URL must be excluded on failover"
                );
            }
            Case::UsedRemovedFanoutNonRetryable => {
                let response =
                    outcome.expect_err("used stale encoder must refuse fan-out dispatch");
                assert_eq!(
                    response.status(),
                    StatusCode::SERVICE_UNAVAILABLE,
                    "{case:?}"
                );
                assert_eq!(
                    error_code(&response).as_deref(),
                    Some("encode_worker_failed_to_start"),
                    "{case:?}"
                );
                assert!(
                    !is_retryable_response(&response),
                    "{case:?}: multi-sample prepared fan-out must remain non-retryable"
                );
                tokio::task::yield_now().await;
                assert_eq!(
                    (
                        a_hits.load(Ordering::SeqCst),
                        b_hits.load(Ordering::SeqCst),
                        c_hits.load(Ordering::SeqCst),
                    ),
                    (0, 0, 0),
                    "{case:?}: no fan-out child may dispatch when a used encoder is stale"
                );
                ctx.load_guards = None;
                ctx.pd_prefill_guard = None;
                assert_eq!(decode.pd_admitted(), 0);
                assert_eq!(
                    (
                        prefill.load(),
                        decode.load(),
                        enc_a.load(),
                        enc_b.load(),
                        enc_c.load(),
                    ),
                    (0, 0, 0, 0, 0),
                );
            }
        }

        drop(ctx);
        p_srvs.extend([a_srv, b_srv, c_srv, spare_srv, d_srv]);
        for h in p_srvs {
            h.abort();
        }
    }
}

#[tokio::test]
async fn a_stale_prepared_encoder_releases_leased_pair_without_recording_dispatch() {
    let _on = pd_admission::disable_for_thread(false);
    let _wait = pd_admission::wait_for_thread(Duration::from_secs(30));

    for n in [1u32, 2] {
        let (enc_a, a_hits, _a_seen, a_srv) = spawn_sglang_encoder("10.0.0.9:5000", None).await;
        let (enc_b, b_hits, _b_seen, b_srv) = spawn_sglang_encoder("10.0.0.10:5000", None).await;
        let (enc_c, c_hits, _c_seen, c_srv) = spawn_sglang_encoder("10.0.0.11:5000", None).await;
        let (p_url, p_client, p_srv) = spawn_sglang_side(Role::Prefill).await;
        let (d_url, d_client, d_srv) = spawn_sglang_side(Role::Decode).await;

        let registry = Arc::new(WorkerRegistry::new());
        let prefill = sglang_prepared_worker(&p_url, WorkerType::Prefill, "10.0.0.9:5000", None);
        let decode = sglang_prepared_worker(&d_url, WorkerType::Decode, "10.0.0.9:5000", Some("2"));
        for w in [&enc_a, &enc_b, &enc_c, &prefill, &decode] {
            registry.register(Arc::clone(w)).expect("register");
        }
        let policies = Arc::new(engine_registry());
        let heard = hearing_pairs_on(&policies, false);
        let said = || heard.lock().expect("heard").clone();
        let pairs = pairs_of(&registry, &policies);
        let pair = placement::select_pair(
            &registry,
            &policies,
            MODEL,
            &pairs,
            None,
            None,
            PlacementInputs::default(),
            Stated::nothing,
            None,
        )
        .expect("engine places leased pair");
        assert_eq!(said(), ["issued", "issued"], "n={n}");
        let ((leased_prefill, leased_decode), ahead) = hold_unbounded(
            pair,
            None,
            |pair: &PlacedPair| &pair.prefill,
            |pair: PlacedPair| {
                let (prefill, unsent, count) = pair.prefill.unsent();
                ((prefill, pair.decode), unsent, count)
            },
        );
        let stage = WorkerSelectionStage::new(
            Arc::clone(&registry),
            policies,
            WorkerSelectionMode::EncodePrefillDecode,
            None,
        );
        let clients = ClientSelection::Disaggregated {
            prefill: p_client,
            decode: d_client,
        };
        let encoders = [Arc::clone(&enc_a), Arc::clone(&enc_b), Arc::clone(&enc_c)];
        let mut ctx = epd_context(&encoders, &prefill, &decode, clients, 0);
        ctx.wire.runtime = RuntimeType::Sglang;
        ctx.wire.requires_media_refs = true;
        ctx.pd_prefill_guard = Some(ahead);
        ctx.workers = Some(WorkerSelection::Disaggregated {
            encode_assignments: Some(
                encoders
                    .iter()
                    .enumerate()
                    .map(|(item_index, worker)| EncodeWorkerAssignment {
                        item_index,
                        worker: Arc::clone(worker),
                    })
                    .collect(),
            ),
            prefill: leased_prefill,
            decode: leased_decode,
            runtime_type: RuntimeType::Sglang,
        });
        ctx.encode_outputs = Some(EncodeOutputs::PreparedInput(Box::new(
            prepared_image_and_two_videos_plan(n),
        )));

        let Tried::Claimed(rooms) = try_admit_decode(&decode, 2) else {
            panic!("decode has two rooms");
        };
        let stale_url = if n == 1 { enc_a.url() } else { enc_b.url() };
        let plan = sglang_epd_plan("sg-leased-stale", n);
        let run = execute_plan(
            &mut ctx,
            plan,
            n > 1,
            None,
            GroupedDpSticky::default(),
            &stage,
        );
        let meanwhile = async {
            while decode.pd_waiting_rooms() == 0 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
            assert!(registry.remove_by_url(stale_url).is_some());
            drop(rooms);
        };
        let (outcome, ()) = run_beside(run, meanwhile).await;

        let response = outcome.expect_err("stale prepared encoder must refuse");
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE, "n={n}");
        assert_eq!(
            error_code(&response).as_deref(),
            Some("encode_worker_failed_to_start"),
            "n={n}"
        );
        assert_eq!(is_retryable_response(&response), n == 1, "n={n}");
        let had_guards = ctx.load_guards.is_some();
        assert_eq!(
            (
                a_hits.load(Ordering::SeqCst),
                b_hits.load(Ordering::SeqCst),
                c_hits.load(Ordering::SeqCst),
            ),
            (0, 0, 0),
            "n={n}: no encoder RPC may be sent"
        );
        drop(ctx);
        assert_eq!(
            said()[2..],
            ["released Abandoned", "released Abandoned"],
            "n={n}: both leased sides must release unsent without recording dispatches or cancellations"
        );
        assert!(
            !had_guards,
            "n={n}: decode load guard must not be built before prepared encoder validation"
        );
        assert_eq!(
            (prefill.load(), decode.load(), decode.pd_admitted()),
            (0, 0, 0)
        );

        for h in [a_srv, b_srv, c_srv, p_srv, d_srv] {
            h.abort();
        }
    }
}

#[tokio::test]
async fn pending_prepared_encoder_check_acquires_no_load_guards() {
    #[derive(Debug, Default)]
    struct CountingSink(AtomicUsize);

    impl RequestCompletionSink for CountingSink {
        fn request_completed(&self, _worker: &dyn Worker) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let spy = Arc::new(CountingSink::default());
    let sink: Arc<dyn RequestCompletionSink> = Arc::clone(&spy) as Arc<dyn RequestCompletionSink>;
    let enc_a = sglang_prepared_worker(
        "grpc://127.0.0.1:19101",
        WorkerType::Encode,
        "10.0.0.1:5000",
        None,
    );
    let enc_b = sglang_prepared_worker(
        "grpc://127.0.0.1:19102",
        WorkerType::Encode,
        "10.0.0.2:5000",
        None,
    );
    let enc_c = sglang_prepared_worker(
        "grpc://127.0.0.1:19103",
        WorkerType::Encode,
        "10.0.0.3:5000",
        None,
    );
    let prefill = sglang_prepared_worker(
        "grpc://127.0.0.1:19104",
        WorkerType::Prefill,
        "10.0.0.1:5000",
        None,
    );
    let decode = sglang_prepared_worker(
        "grpc://127.0.0.1:19105",
        WorkerType::Decode,
        "10.0.0.1:5000",
        None,
    );
    for enc in [&enc_a, &enc_b, &enc_c] {
        enc.set_completion_sink(Some(Arc::clone(&sink)));
    }

    let registry = Arc::new(WorkerRegistry::new());
    for w in [&enc_a, &enc_b, &enc_c, &prefill, &decode] {
        registry.register(Arc::clone(w)).expect("register");
    }

    let (p_url, p_client, p_srv) = spawn_sglang_side(Role::Prefill).await;
    let (_d_url, d_client, d_srv) = spawn_sglang_side(Role::Decode).await;
    let _ = p_url;
    let clients = ClientSelection::Disaggregated {
        prefill: p_client,
        decode: d_client,
    };
    let encoders = [Arc::clone(&enc_a), Arc::clone(&enc_b), Arc::clone(&enc_c)];
    let mut ctx = epd_context(&encoders, &prefill, &decode, clients, 0);
    ctx.wire.runtime = RuntimeType::Sglang;
    ctx.wire.requires_media_refs = true;
    ctx.encode_outputs = Some(EncodeOutputs::PreparedInput(Box::new(
        prepared_image_and_two_videos_plan(1),
    )));
    let plan = sglang_epd_plan("sg-no-phantom-load", 1);

    pending_encoders_still_registered(&ctx, &plan, &registry, true)
        .expect("live active encoders must pass");
    assert_eq!(
        spy.0.load(Ordering::SeqCst),
        0,
        "registration check must not acquire or drop WorkerLoadGuard on encoders"
    );

    assert!(registry.remove_by_url(enc_c.url()).is_some());
    pending_encoders_still_registered(&ctx, &plan, &registry, true)
        .expect("unused third encoder departing must still pass");
    assert_eq!(
        spy.0.load(Ordering::SeqCst),
        0,
        "registration check with unused encoder removed must not cycle encoder load"
    );

    assert!(registry.remove_by_url(enc_b.url()).is_some());
    let err = pending_encoders_still_registered(&ctx, &plan, &registry, true)
        .expect_err("active second encoder departing must fail");
    assert_eq!(err.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(is_retryable_response(&err));
    assert_eq!(
        err.extensions().get::<FailedEncode>().map(|f| f.0.as_str()),
        Some(enc_b.base_url())
    );
    assert_eq!(
        spy.0.load(Ordering::SeqCst),
        0,
        "registration check rejecting stale encoder must not cycle encoder load"
    );

    let enc_d = sglang_prepared_worker(
        "grpc://127.0.0.1:19106",
        WorkerType::Encode,
        "10.0.0.4:5000",
        None,
    );
    let pool = [enc_a, enc_b, enc_c, enc_d];
    for images in 0..=3usize {
        for videos in 0..=3usize {
            if images + videos == 0 {
                continue;
            }
            let mut content = Vec::with_capacity(images + videos);
            for i in 0..images {
                content.push(serde_json::json!({
                    "type": "image_url",
                    "image_url": {"url": format!("https://example.test/i{i}.png")}
                }));
            }
            for v in 0..videos {
                content.push(serde_json::json!({
                    "type": "video_url",
                    "video_url": {"url": format!("https://example.test/v{v}.mp4")}
                }));
            }
            let req = Arc::new(
                serde_json::from_value(serde_json::json!({
                    "model": MODEL,
                    "messages": [{"role": "user", "content": content}]
                }))
                .expect("chat request"),
            );
            let rctx = RequestContext::for_chat(req, None, MODEL.into(), encode::test_components());
            let prepared = encode::plan_prepared_input(&rctx)
                .expect("valid plan")
                .expect("non-empty media plan");
            for num_enc in 1..=pool.len() {
                let mut assignments: Vec<_> = (0..num_enc)
                    .map(|item_index| EncodeWorkerAssignment {
                        item_index,
                        worker: Arc::clone(&pool[item_index]),
                    })
                    .collect();
                assignments.push(EncodeWorkerAssignment {
                    item_index: num_enc,
                    worker: Arc::clone(&pool[0]),
                });
                let workers = WorkerSelection::Disaggregated {
                    encode_assignments: Some(assignments),
                    prefill: Arc::clone(&prefill),
                    decode: Placed::from(Arc::clone(&decode)),
                    runtime_type: RuntimeType::Sglang,
                };
                let derived: Vec<_> = prepared
                    .active_encoders(&workers)
                    .into_iter()
                    .map(|w| w.url().to_owned())
                    .collect();
                let ExecutionPlan::EncodePrefillDecode {
                    request: ProtoGenerateRequest::Sglang(mut sg),
                } = sglang_epd_plan("sg-parity", 1)
                else {
                    panic!("expected SGLang EPD plan");
                };
                let laid_out: Vec<_> = prepared
                    .clone()
                    .job(&mut sg, &workers)
                    .expect("layout job")
                    .encoders()
                    .iter()
                    .map(|w| w.url().to_owned())
                    .collect();
                assert_eq!(
                    derived, laid_out,
                    "active_encoders must match laid-out job encoders for images={images} videos={videos} num_enc={num_enc}"
                );
            }
        }
    }

    for h in [p_srv, d_srv] {
        h.abort();
    }
}

#[tokio::test]
async fn an_expired_prepared_plan_rejects_with_terminal_504_before_encoder_or_dispatch_accounting()
{
    #[derive(Debug, Default)]
    struct CountingSink(AtomicUsize);

    impl RequestCompletionSink for CountingSink {
        fn request_completed(&self, _worker: &dyn Worker) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let _on = pd_admission::disable_for_thread(false);
    let _wait = pd_admission::wait_for_thread(Duration::from_secs(30));

    let mut failures = Vec::new();
    for (n, drop_encoder) in [(1u32, true), (1, false), (2, false)] {
        let label = format!("n={n} drop_encoder={drop_encoder}");
        let (enc_a, a_hits, _a_seen, a_srv) = spawn_sglang_encoder("10.0.0.9:5000", None).await;
        let (enc_b, b_hits, _b_seen, b_srv) = spawn_sglang_encoder("10.0.0.10:5000", None).await;
        let (enc_c, c_hits, _c_seen, c_srv) = spawn_sglang_encoder("10.0.0.11:5000", None).await;
        let (p_url, p_client, p_srv) = spawn_sglang_side(Role::Prefill).await;
        let (d_url, d_client, d_srv) = spawn_sglang_side(Role::Decode).await;

        let spy = Arc::new(CountingSink::default());
        let sink: Arc<dyn RequestCompletionSink> =
            Arc::clone(&spy) as Arc<dyn RequestCompletionSink>;
        for enc in [&enc_a, &enc_b, &enc_c] {
            enc.set_completion_sink(Some(Arc::clone(&sink)));
        }

        let registry = Arc::new(WorkerRegistry::new());
        let prefill = sglang_prepared_worker(&p_url, WorkerType::Prefill, "10.0.0.9:5000", None);
        let decode = sglang_prepared_worker(&d_url, WorkerType::Decode, "10.0.0.9:5000", Some("2"));
        for w in [&enc_a, &enc_b, &enc_c, &prefill, &decode] {
            registry.register(Arc::clone(w)).expect("register");
        }
        let policies = Arc::new(engine_registry());
        let heard = hearing_pairs_on(&policies, false);
        let said = || heard.lock().expect("heard").clone();
        let pairs = pairs_of(&registry, &policies);
        let pair = placement::select_pair(
            &registry,
            &policies,
            MODEL,
            &pairs,
            None,
            None,
            PlacementInputs::default(),
            Stated::nothing,
            None,
        )
        .expect("engine places leased pair");
        assert_eq!(said(), ["issued", "issued"], "{label}");
        let ((leased_prefill, leased_decode), ahead) = hold_unbounded(
            pair,
            None,
            |pair: &PlacedPair| &pair.prefill,
            |pair: PlacedPair| {
                let (prefill, unsent, count) = pair.prefill.unsent();
                ((prefill, pair.decode), unsent, count)
            },
        );
        let stage = WorkerSelectionStage::new(
            Arc::clone(&registry),
            policies,
            WorkerSelectionMode::EncodePrefillDecode,
            None,
        );
        let clients = ClientSelection::Disaggregated {
            prefill: p_client,
            decode: d_client,
        };
        let encoders = [Arc::clone(&enc_a), Arc::clone(&enc_b), Arc::clone(&enc_c)];
        let mut ctx = epd_context(&encoders, &prefill, &decode, clients, 0);
        ctx.wire.runtime = RuntimeType::Sglang;
        ctx.wire.requires_media_refs = true;
        ctx.pd_prefill_guard = Some(ahead);
        ctx.workers = Some(WorkerSelection::Disaggregated {
            encode_assignments: Some(
                encoders
                    .iter()
                    .enumerate()
                    .map(|(item_index, worker)| EncodeWorkerAssignment {
                        item_index,
                        worker: Arc::clone(worker),
                    })
                    .collect(),
            ),
            prefill: leased_prefill,
            decode: leased_decode,
            runtime_type: RuntimeType::Sglang,
        });
        let mut prepared = prepared_image_and_two_videos_plan(n);
        expire_prepared_plan(&mut prepared);
        ctx.encode_outputs = Some(EncodeOutputs::PreparedInput(Box::new(prepared)));

        let Tried::Claimed(rooms) = try_admit_decode(&decode, 2) else {
            panic!("decode has two rooms");
        };
        let plan = sglang_epd_plan("sg-expired", n);
        let run = execute_plan(
            &mut ctx,
            plan,
            n > 1,
            None,
            GroupedDpSticky::default(),
            &stage,
        );
        let meanwhile = async {
            while decode.pd_waiting_rooms() == 0 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
            if drop_encoder {
                assert!(registry.remove_by_url(enc_a.url()).is_some());
            }
            drop(rooms);
        };
        let (outcome, ()) = run_beside(run, meanwhile).await;

        let response = outcome.expect_err("expired prepared plan must fail");
        let had_guards = ctx.load_guards.is_some();
        let hits = (
            a_hits.load(Ordering::SeqCst),
            b_hits.load(Ordering::SeqCst),
            c_hits.load(Ordering::SeqCst),
        );
        drop(ctx);
        let events = said();
        if response.status() != StatusCode::GATEWAY_TIMEOUT {
            failures.push(format!("{label}: status={} != 504", response.status()));
        }
        if error_code(&response).as_deref() != Some("prepared_input") {
            failures.push(format!("{label}: code={:?}", error_code(&response)));
        }
        if is_retryable_response(&response) {
            failures.push(format!("{label}: expired 504 must be non-retryable"));
        }
        if response.extensions().get::<FailedEncode>().is_some() {
            failures.push(format!("{label}: expired 504 must not attach FailedEncode"));
        }
        if had_guards {
            failures.push(format!(
                "{label}: built decode load guard before expiry check"
            ));
        }
        if hits != (0, 0, 0) {
            failures.push(format!("{label}: encoder RPCs sent: {hits:?}"));
        }
        if spy.0.load(Ordering::SeqCst) != 0 {
            failures.push(format!(
                "{label}: encoder load guards cycled: {}",
                spy.0.load(Ordering::SeqCst)
            ));
        }
        if events[2..] != ["released Abandoned", "released Abandoned"] {
            failures.push(format!("{label}: leased events={:?}", &events[2..]));
        }
        if (prefill.load(), decode.load(), decode.pd_admitted()) != (0, 0, 0) {
            failures.push(format!(
                "{label}: residual loads ({}, {}, {})",
                prefill.load(),
                decode.load(),
                decode.pd_admitted()
            ));
        }

        for h in [a_srv, b_srv, c_srv, p_srv, d_srv] {
            h.abort();
        }
    }
    assert!(
        failures.is_empty(),
        "expired prepared-input deadline checks failed:\n{}",
        failures.join("\n")
    );
}
