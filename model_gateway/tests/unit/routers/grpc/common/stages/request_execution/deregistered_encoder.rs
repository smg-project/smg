use std::{
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

use axum::{http::StatusCode, response::Response};
use mock_worker::{
    config::{Config as MockConfig, SchedulerWire},
    grpc::serve_with_listener,
    overrides::fresh_for_port,
};
use openai_protocol::worker::WorkerStatus;
use smg_grpc_client::{
    tokenspeed_encoder::tokenspeed_encoder_proto::{
        self as enc_proto,
        token_speed_encoder_server::{TokenSpeedEncoder, TokenSpeedEncoderServer},
    },
    tokenspeed_proto::{GenerateRequest, SamplingParams, TokenizedInput},
    TokenSpeedSchedulerClient,
};
use smg_worker::{
    identity::basic::{ConnectionMode, RuntimeType, Worker, WorkerType},
    model_card::ModelCard,
    test_support::no_health_check,
};
use tokio::{net::TcpListener, sync::mpsc, task::JoinHandle};
use tonic::transport::Server;

use super::*;
use crate::{
    config::PolicyConfig,
    observability::metrics::metrics_labels,
    policies::PolicyRegistry,
    routers::{
        common::{
            pd_admission::{self, try_admit_decode, Tried},
            placement::{PipelinePin, Placed, Stated, WireConstraint},
            prefill_load::hold_unbounded,
            retry::is_retryable_response,
            snapshot::WorkerRegistry,
        },
        grpc::{
            backend_client::{BackendClient, BasicWorkerBuilder},
            client::GrpcClient,
            common::stages::{
                cache_partition::CachePartitionDemand, encode::tests::test_rendezvous_dispatch,
                worker_selection::WorkerSelectionMode, ContextRequirements,
            },
            context::{DispatchMetadata, EncodeWorkerAssignment, RoutingSnapshot, WorkerSelection},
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
        Ok(tonic::Response::new(enc_proto::EncodeResponse::default()))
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
