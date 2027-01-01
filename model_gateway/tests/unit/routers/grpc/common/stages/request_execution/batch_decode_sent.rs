use std::{
    pin::pin,
    sync::Arc,
    time::{Duration, Instant},
};

use axum::response::Response;
use futures::poll;
use mock_worker::{
    config::{Config as MockConfig, SchedulerWire},
    grpc::serve_with_listener,
    overrides::fresh_for_port,
};
use smg_grand_central::document::{AppliedSpec, PolicySpec};
use smg_grpc_client::{
    sglang_proto,
    vllm_proto::{
        generate_request::Input, GenerateRequest, MediaRefs, SamplingParams, TokenizedInput,
    },
    SglangSchedulerClient, VllmEngineClient,
};
use smg_worker::{
    identity::basic::{ConnectionMode, WorkerType, MORIIO_CONNECTOR},
    labels::SUPPORTS_VISION_LABEL,
    model_card::ModelCard,
    test_support::{no_health_check, without_runtime_state},
};
use tokio::{net::TcpListener, task::JoinHandle};

use super::*;
use crate::{
    policies::PolicyRegistry,
    routers::{
        common::{
            pair_index::PdWire,
            placement::{
                select_pair,
                tests::{engine_on, engine_registry, hearing_pairs_on, Heard},
                PipelinePin, PlacedPair, PlacementInputs, Stated, WireConstraint,
            },
            prefill_load::hold_unbounded,
            snapshot::{WorkerRegistry, WorkerRegistryExt},
        },
        grpc::{
            backend_client::BasicWorkerBuilder,
            client::GrpcClient,
            common::stages::{
                cache_partition::CachePartitionDemand, worker_selection::WorkerSelectionMode,
                ContextRequirements,
            },
            context::{DispatchMetadata, RoutingSnapshot},
        },
    },
};

const MODEL: &str = "m";

#[expect(
    clippy::disallowed_methods,
    reason = "bounded test fixture; mock engine task is aborted before exit"
)]
async fn spawn_mock_vllm() -> (BackendClient, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock worker");
    let port = listener.local_addr().expect("mock worker address").port();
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
        output_tokens: 2,
        realistic: false,
        ..MockConfig::default()
    });
    fresh_for_port(port);
    let engine = tokio::spawn(serve_with_listener(config, listener));
    let url = format!("http://127.0.0.1:{port}");
    let vllm = VllmEngineClient::connect(&url)
        .await
        .expect("connect mock vllm");
    (BackendClient::Grpc(GrpcClient::Vllm(vllm)), engine)
}

#[expect(
    clippy::disallowed_methods,
    reason = "bounded test fixture; mock engine task is aborted before exit"
)]
async fn spawn_mock_sglang() -> (BackendClient, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock worker");
    let port = listener.local_addr().expect("mock worker address").port();
    let config = Arc::new(MockConfig {
        admin_port: None,
        host: "127.0.0.1".to_owned(),
        http_base_port: 0,
        http_count: 0,
        grpc_base_port: port,
        grpc_count: 1,
        grpc_wire: SchedulerWire::Sglang,
        zmq_handshake: None,
        zmq_count: 0,
        zmq_start_index: 0,
        model_id: MODEL.to_owned(),
        tokenizer_path: MODEL.to_owned(),
        gen_delay: Duration::ZERO,
        output_tokens: 2,
        realistic: false,
        ..MockConfig::default()
    });
    fresh_for_port(port);
    let engine = tokio::spawn(serve_with_listener(config, listener));
    let url = format!("http://127.0.0.1:{port}");
    let sglang = SglangSchedulerClient::connect(&url)
        .await
        .expect("connect mock sglang");
    (BackendClient::Grpc(GrpcClient::Sglang(sglang)), engine)
}

fn pair_worker(
    url: &str,
    worker_type: WorkerType,
    runtime_type: RuntimeType,
    connector: &str,
    vision: Option<&str>,
    unobservable: bool,
) -> Arc<dyn Worker> {
    let mut builder = BasicWorkerBuilder::new(url)
        .model(ModelCard::new(MODEL))
        .worker_type(worker_type)
        .runtime_type(runtime_type)
        .connection_mode(ConnectionMode::Grpc)
        .health_config(no_health_check());
    if !connector.is_empty() {
        builder = builder.kv_connector(connector);
    }
    if let Some(vision) = vision {
        builder = builder.label(SUPPORTS_VISION_LABEL, vision);
    }
    let worker: Arc<dyn Worker> = Arc::new(builder.build());
    if unobservable {
        without_runtime_state(worker)
    } else {
        worker
    }
}

fn plain_pair_policies() -> Arc<PolicyRegistry> {
    let mut document =
        PolicySpec::pair_presets("round_robin", "round_robin").expect("pair presets");
    document.generation = 1;
    let spec = AppliedSpec::validate(&document).expect("valid spec");
    let policies = Arc::new(engine_registry());
    engine_on(&policies, spec);
    policies
}

fn leased_pair_policies() -> (Arc<PolicyRegistry>, Heard) {
    let policies = Arc::new(engine_registry());
    let heard = hearing_pairs_on(&policies, false);
    (policies, heard)
}

struct StatedPair {
    registry: Arc<WorkerRegistry>,
    workers: WorkerSelection,
    ahead: PrefillAhead,
    prefill_worker: Arc<dyn Worker>,
    decode_worker: Arc<dyn Worker>,
}

fn place_stated_pair(
    policies: &Arc<PolicyRegistry>,
    connector: &str,
    runtime_type: RuntimeType,
    decode_vision: Option<&str>,
    unobservable_prefill: bool,
) -> StatedPair {
    let registry = Arc::new(WorkerRegistry::new());
    let worker_runtime = match runtime_type {
        RuntimeType::Sglang => RuntimeType::Sglang,
        _ => RuntimeType::Vllm,
    };
    let prefill_worker = pair_worker(
        "grpc://p:30001",
        WorkerType::Prefill,
        worker_runtime,
        connector,
        None,
        unobservable_prefill,
    );
    let decode_worker = pair_worker(
        "grpc://d:30002",
        WorkerType::Decode,
        worker_runtime,
        connector,
        decode_vision,
        false,
    );
    registry
        .register(Arc::clone(&prefill_worker))
        .expect("register prefill");
    registry
        .register(Arc::clone(&decode_worker))
        .expect("register decode");
    let pairs = registry
        .get_routing_snapshot(MODEL)
        .pd_pairs(PdWire::Grpc, policies.pd_pairing_mode());
    let pair = select_pair(
        &registry,
        policies,
        MODEL,
        &pairs,
        None,
        None,
        PlacementInputs::default(),
        || Stated::of_limit(Some(64)),
        None,
    )
    .expect("places stated pair");
    let ((prefill, decode), ahead) = hold_unbounded(
        pair,
        None,
        |pair: &PlacedPair| &pair.prefill,
        |pair: PlacedPair| {
            let (prefill, unsent, count) = pair.prefill.unsent();
            ((prefill, pair.decode), unsent, count)
        },
    );
    let workers = WorkerSelection::Disaggregated {
        encode_assignments: None,
        prefill,
        decode,
        runtime_type,
    };
    StatedPair {
        registry,
        workers,
        ahead,
        prefill_worker,
        decode_worker,
    }
}

fn routing_snapshot(reads_grids: bool) -> RoutingSnapshot {
    RoutingSnapshot {
        context_requirements: ContextRequirements::default(),
        routing_text: None,
        prefill_image_prefix: None,
        rid: None,
        cache_namespace: None,
        needs_vision: false,
        decode_needs_vision: false,
        language_model_reads_grids: reads_grids,
        cache_partition: CachePartitionDemand::default(),
        runtime_pin: None,
        compiled_reading: false,
    }
}

fn wire_constraint(runtime: RuntimeType) -> WireConstraint {
    WireConstraint {
        runtime,
        connection: ConnectionMode::Grpc,
        requires_media_refs: false,
        pipeline: PipelinePin::Any,
        hints: false,
        detail: false,
    }
}

fn vllm_request(id: &str, with_media_refs: bool) -> ProtoGenerateRequest {
    ProtoGenerateRequest::Vllm(Box::new(GenerateRequest {
        request_id: id.to_owned(),
        stream: true,
        input: Some(Input::Tokenized(TokenizedInput {
            original_text: "hi".to_owned(),
            input_ids: vec![1, 2],
        })),
        sampling_params: Some(SamplingParams {
            max_tokens: Some(4),
            n: 1,
            ..Default::default()
        }),
        media_refs: with_media_refs.then(MediaRefs::default),
        ..Default::default()
    }))
}

fn error_code(response: &Response) -> Option<String> {
    response
        .headers()
        .get(error::HEADER_X_SMG_ERROR_CODE)
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned)
}

fn heard_of(heard: &Heard) -> Vec<String> {
    heard.lock().expect("stage heard").clone()
}

fn dispatch_context(
    workers: WorkerSelection,
    ahead: PrefillAhead,
    clients: ClientSelection,
    runtime: RuntimeType,
) -> DispatchContext {
    DispatchContext {
        root_request_id: None,
        request_id: None,
        cache_trace: None,
        attempt: 0,
        ledger: AttemptLedger::default(),
        tried: Vec::new(),
        model_id: MODEL.to_owned(),
        dispatch_model: MODEL.to_owned(),
        streaming: true,
        created: 0,
        headers: None,
        caller: None,
        rate_limit_cell: None,
        routing: routing_snapshot(false),
        wire: wire_constraint(runtime),
        constraint_decided_on: None,
        tokenizer: None,
        workers: Some(workers),
        pd_stated: Stated::nothing(),
        sticky_key: None,
        clients: Some(clients),
        encode_outputs: None,
        encode_watch: None,
        dispatch: Some(DispatchMetadata {
            request_id: "batch-req".to_owned(),
            model: MODEL.to_owned(),
            created: 0,
            weight_version: None,
            selection: None,
        }),
        load_guards: None,
        multimodal_inflight: None,
        pd_prefill_guard: Some(ahead),
        shm_guard: ShmCleanupGuard::default(),
        response: Default::default(),
    }
}

#[tokio::test]
async fn unkeyed_stated_sequential_pd_batch_consumes_behind_when_prefill_owes_no_send() {
    let (client, engine) = spawn_mock_vllm().await;
    let clients = ClientSelection::Disaggregated {
        prefill: client.clone(),
        decode: client,
    };

    for unobservable in [false, true] {
        let policies = plain_pair_policies();
        let StatedPair {
            registry,
            workers,
            ahead,
            prefill_worker,
            decode_worker,
        } = place_stated_pair(
            &policies,
            "NixlConnector",
            RuntimeType::Vllm,
            None,
            unobservable,
        );
        assert_eq!(
            ahead.ahead_of_its_send(|| Err("must skip when prefill owes no send")),
            Ok(()),
            "unobservable={unobservable}: prefill owes no send"
        );
        let decode_placed = workers.decode().expect("pair decode");
        assert_eq!(decode_placed.stated(), Stated::of_limit(Some(64)));
        assert!(decode_placed.owed_behind_prefill());
        assert!(!decode_placed.keeps_side());

        let requests = vec![vllm_request("s-0", false), vllm_request("s-1", false)];
        let plan = ExecutionPlan::Batch {
            kind: ExecutionPlanKind::PrefillDecode,
            shared_request_id: "batch-s".to_owned(),
            requests: requests.clone(),
        };
        assert!(decode_guard_is_made_ahead(&plan, &workers));

        let stage = WorkerSelectionStage::new(
            Arc::clone(&registry),
            Arc::clone(&policies),
            WorkerSelectionMode::PrefillDecode,
            None,
        );
        let routing = routing_snapshot(false);
        let mut guards = LoadGuards::behind_prefill(&workers, None, requests.len());
        let mut moved = None;
        let mut behind = Some(DecodeBehindPrefill {
            stage: &stage,
            model_id: MODEL,
            routing: &routing,
            headers: None,
            wire: wire_constraint(RuntimeType::Vllm),
            tried: &[],
            attempt: None,
            guards: &mut guards,
            moved: &mut moved,
        });

        let mut batch = execute_batch_dispatch(
            ExecutionPlanKind::PrefillDecode,
            requests,
            &clients,
            &workers,
            MODEL,
            Some(ahead),
            &AttemptLedger::default(),
            Instant::now(),
            &CacheSessionHeaders::new(None),
            &mut behind,
            false,
            &registry,
            &ShmCleanupGuard::default(),
        )
        .await
        .expect("stated unkeyed sequential PD batch dispatches");
        assert!(
            behind.is_none(),
            "unobservable={unobservable}: batch_decode_sent consumed behind"
        );

        let ExecutionResult::Batch { results } = &mut batch else {
            panic!("expected batch execution result");
        };
        assert_eq!(results.len(), 2);
        for result in results {
            let ExecutionResult::PrefillDecode { decode, .. } = result else {
                panic!("expected PD sub-result");
            };
            let mut saw_output = false;
            while let Some(item) = decode.next().await {
                saw_output |= item.expect("decode streams").carries_output_tokens();
            }
            assert!(saw_output, "each sub-request yields output tokens");
        }
        drop((batch, guards));
        assert_eq!(prefill_worker.load(), 0, "unobservable={unobservable}");
        assert_eq!(decode_worker.load(), 0, "unobservable={unobservable}");

        let StatedPair {
            registry,
            workers,
            ahead,
            prefill_worker,
            decode_worker,
        } = place_stated_pair(
            &policies,
            "NixlConnector",
            RuntimeType::Vllm,
            None,
            unobservable,
        );
        let stage = WorkerSelectionStage::new(
            Arc::clone(&registry),
            Arc::clone(&policies),
            WorkerSelectionMode::PrefillDecode,
            None,
        );
        let mut ctx = dispatch_context(workers, ahead, clients.clone(), RuntimeType::Vllm);
        execute_plan(&mut ctx, plan, true, None, GroupedDpSticky::Off, &stage)
            .await
            .expect("execute_plan dispatches stated unkeyed sequential PD batch");
        assert!(matches!(
            ctx.response.execution_result,
            Some(ExecutionResult::Batch { ref results }) if results.len() == 2
        ));
        drop(ctx);
        assert_eq!(prefill_worker.load(), 0, "unobservable={unobservable}");
        assert_eq!(decode_worker.load(), 0, "unobservable={unobservable}");
    }

    engine.abort();
}

#[tokio::test]
async fn unkeyed_stated_sequential_pd_batch_preserves_per_subrequest_refusal_and_releases_guards() {
    let (client, engine) = spawn_mock_vllm().await;
    let clients = ClientSelection::Disaggregated {
        prefill: client.clone(),
        decode: client,
    };

    for (runtime, connector, expected_code) in [
        (
            RuntimeType::Mlx,
            "NixlConnector",
            "runtime_pd_not_supported",
        ),
        (
            RuntimeType::Vllm,
            MORIIO_CONNECTOR,
            "moriio_grpc_pd_unsupported",
        ),
    ] {
        let policies = plain_pair_policies();
        let StatedPair {
            registry,
            workers,
            ahead,
            prefill_worker,
            decode_worker,
        } = place_stated_pair(&policies, connector, runtime, None, false);
        let stage = WorkerSelectionStage::new(
            Arc::clone(&registry),
            Arc::clone(&policies),
            WorkerSelectionMode::PrefillDecode,
            None,
        );
        let routing = routing_snapshot(false);
        let mut guards = LoadGuards::behind_prefill(&workers, None, 2);
        let mut moved = None;
        let mut behind = Some(DecodeBehindPrefill {
            stage: &stage,
            model_id: MODEL,
            routing: &routing,
            headers: None,
            wire: wire_constraint(runtime),
            tried: &[],
            attempt: None,
            guards: &mut guards,
            moved: &mut moved,
        });

        let Err(refused) = execute_batch_dispatch(
            ExecutionPlanKind::PrefillDecode,
            vec![vllm_request("r-0", false), vllm_request("r-1", false)],
            &clients,
            &workers,
            MODEL,
            Some(ahead),
            &AttemptLedger::default(),
            Instant::now(),
            &CacheSessionHeaders::new(None),
            &mut behind,
            false,
            &registry,
            &ShmCleanupGuard::default(),
        )
        .await
        else {
            panic!("{expected_code}: expected batch refusal");
        };
        assert_eq!(error_code(&refused).as_deref(), Some(expected_code));
        assert!(behind.is_none());
        drop((guards, workers));
        assert_eq!(prefill_worker.load(), 0, "{expected_code}");
        assert_eq!(decode_worker.load(), 0, "{expected_code}");
    }

    engine.abort();
}

#[tokio::test]
async fn owed_send_sequential_pd_batch_sends_decode_once_without_double_charging() {
    let (client, engine) = spawn_mock_vllm().await;
    let clients = ClientSelection::Disaggregated {
        prefill: client.clone(),
        decode: client,
    };
    let (policies, heard) = leased_pair_policies();
    let StatedPair {
        registry,
        workers,
        ahead,
        prefill_worker,
        decode_worker,
    } = place_stated_pair(&policies, "NixlConnector", RuntimeType::Vllm, None, false);
    assert_eq!(heard_of(&heard), ["limit 64", "issued", "issued"]);
    let stage = WorkerSelectionStage::new(
        Arc::clone(&registry),
        Arc::clone(&policies),
        WorkerSelectionMode::PrefillDecode,
        None,
    );
    let routing = routing_snapshot(false);
    let mut guards = LoadGuards::behind_prefill(&workers, None, 2);
    let mut moved = None;
    let mut behind = Some(DecodeBehindPrefill {
        stage: &stage,
        model_id: MODEL,
        routing: &routing,
        headers: None,
        wire: wire_constraint(RuntimeType::Vllm),
        tried: &[],
        attempt: None,
        guards: &mut guards,
        moved: &mut moved,
    });

    let mut batch = execute_batch_dispatch(
        ExecutionPlanKind::PrefillDecode,
        vec![vllm_request("l-0", false), vllm_request("l-1", false)],
        &clients,
        &workers,
        MODEL,
        Some(ahead),
        &AttemptLedger::default(),
        Instant::now(),
        &CacheSessionHeaders::new(None),
        &mut behind,
        false,
        &registry,
        &ShmCleanupGuard::default(),
    )
    .await
    .expect("leased sequential PD batch dispatches");
    assert!(behind.is_none());
    assert_eq!(
        heard_of(&heard),
        [
            "limit 64",
            "issued",
            "issued",
            "dispatched Decode",
            "dispatched Prefill",
            "completed Ok 200",
        ],
        "each side dispatches once and prefill completes before decode streams"
    );

    batch.report_through(workers.decode_end(Some(&guards)));
    assert_eq!(prefill_worker.load(), 0);
    assert_eq!(decode_worker.load(), 2);
    let ExecutionResult::Batch { results } = &mut batch else {
        panic!("expected batch result");
    };
    for result in results {
        let ExecutionResult::PrefillDecode { decode, .. } = result else {
            panic!("expected PD sub-result");
        };
        let mut saw_output = false;
        while let Some(item) = decode.next().await {
            saw_output |= item.expect("decode streams").carries_output_tokens();
        }
        assert!(saw_output, "each sub-request yields output tokens");
    }
    drop((batch, guards, workers));
    assert_eq!(prefill_worker.load(), 0);
    assert_eq!(decode_worker.load(), 0);
    let events = heard_of(&heard);
    assert_eq!(events.len(), 7, "events: {events:?}");
    assert_eq!(
        events
            .iter()
            .filter(|event| *event == "dispatched Decode")
            .count(),
        1
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| *event == "dispatched Prefill")
            .count(),
        1
    );
    assert!(
        events[6].starts_with("completed Ok 200"),
        "decode completed cleanly: {events:?}"
    );

    engine.abort();
}

#[tokio::test]
async fn owed_send_sequential_pd_batch_refusal_and_missing_prefill_guard_leave_decode_unsent() {
    let (client, engine) = spawn_mock_vllm().await;
    let clients = ClientSelection::Disaggregated {
        prefill: client.clone(),
        decode: client,
    };

    let (policies, heard) = leased_pair_policies();
    let StatedPair {
        registry,
        workers,
        ahead,
        prefill_worker,
        decode_worker,
    } = place_stated_pair(
        &policies,
        "NixlConnector",
        RuntimeType::Vllm,
        Some("false"),
        false,
    );
    let stage = WorkerSelectionStage::new(
        Arc::clone(&registry),
        Arc::clone(&policies),
        WorkerSelectionMode::PrefillDecode,
        None,
    );
    let routing = routing_snapshot(true);
    let mut guards = LoadGuards::behind_prefill(&workers, None, 2);
    let mut moved = None;
    let mut behind = Some(DecodeBehindPrefill {
        stage: &stage,
        model_id: MODEL,
        routing: &routing,
        headers: None,
        wire: wire_constraint(RuntimeType::Vllm),
        tried: &[],
        attempt: None,
        guards: &mut guards,
        moved: &mut moved,
    });
    let Err(refused) = execute_batch_dispatch(
        ExecutionPlanKind::PrefillDecode,
        vec![vllm_request("ok-0", false), vllm_request("bad-1", true)],
        &clients,
        &workers,
        MODEL,
        Some(ahead),
        &AttemptLedger::default(),
        Instant::now(),
        &CacheSessionHeaders::new(None),
        &mut behind,
        true,
        &registry,
        &ShmCleanupGuard::default(),
    )
    .await
    else {
        panic!("expected batch-wide refusal");
    };
    assert_eq!(
        error_code(&refused).as_deref(),
        Some("pd_decode_language_model_only_media_refs")
    );
    assert!(behind.is_some(), "refused batch leaves decode unsent");
    drop((guards, workers));
    assert_eq!(prefill_worker.load(), 0);
    assert_eq!(decode_worker.load(), 0);
    assert_eq!(
        heard_of(&heard),
        [
            "limit 64",
            "issued",
            "issued",
            "released Abandoned",
            "released Abandoned",
        ]
    );

    let (policies, heard) = leased_pair_policies();
    let StatedPair {
        registry,
        workers,
        ahead,
        prefill_worker,
        decode_worker,
    } = place_stated_pair(&policies, "NixlConnector", RuntimeType::Vllm, None, false);
    let stage = WorkerSelectionStage::new(
        Arc::clone(&registry),
        Arc::clone(&policies),
        WorkerSelectionMode::PrefillDecode,
        None,
    );
    let routing = routing_snapshot(false);
    let mut guards = LoadGuards::behind_prefill(&workers, None, 2);
    let mut moved = None;
    let mut behind = Some(DecodeBehindPrefill {
        stage: &stage,
        model_id: MODEL,
        routing: &routing,
        headers: None,
        wire: wire_constraint(RuntimeType::Vllm),
        tried: &[],
        attempt: None,
        guards: &mut guards,
        moved: &mut moved,
    });
    let Err(missing) = execute_batch_dispatch(
        ExecutionPlanKind::PrefillDecode,
        vec![vllm_request("m-0", false), vllm_request("m-1", false)],
        &clients,
        &workers,
        MODEL,
        None,
        &AttemptLedger::default(),
        Instant::now(),
        &CacheSessionHeaders::new(None),
        &mut behind,
        false,
        &registry,
        &ShmCleanupGuard::default(),
    )
    .await
    else {
        panic!("expected missing prefill admission error");
    };
    assert_eq!(
        error_code(&missing).as_deref(),
        Some("prefill_admission_missing")
    );
    assert!(
        behind.is_some(),
        "missing prefill guard must not call batch_decode_sent"
    );
    drop((guards, workers, ahead));
    assert_eq!(prefill_worker.load(), 0);
    assert_eq!(decode_worker.load(), 0);
    assert_eq!(
        heard_of(&heard),
        [
            "limit 64",
            "issued",
            "issued",
            "released Abandoned",
            "released Abandoned",
        ]
    );

    engine.abort();
}

#[tokio::test]
async fn sequential_pd_batch_cancel_or_early_drop_releases_all_loads_and_sides() {
    let (client, engine) = spawn_mock_vllm().await;
    let clients = ClientSelection::Disaggregated {
        prefill: client.clone(),
        decode: client,
    };

    for (leased, unobservable) in [(false, false), (false, true), (true, false)] {
        let (policies, heard) = if leased {
            let (policies, heard) = leased_pair_policies();
            (policies, Some(heard))
        } else {
            (plain_pair_policies(), None)
        };
        let StatedPair {
            registry,
            workers,
            ahead,
            prefill_worker,
            decode_worker,
        } = place_stated_pair(
            &policies,
            "NixlConnector",
            RuntimeType::Vllm,
            None,
            unobservable,
        );
        let stage = WorkerSelectionStage::new(
            Arc::clone(&registry),
            Arc::clone(&policies),
            WorkerSelectionMode::PrefillDecode,
            None,
        );
        let routing = routing_snapshot(false);
        let ledger = AttemptLedger::default();
        let headers = CacheSessionHeaders::new(None);
        let mut guards = LoadGuards::behind_prefill(&workers, None, 2);
        let mut moved = None;
        let mut behind = Some(DecodeBehindPrefill {
            stage: &stage,
            model_id: MODEL,
            routing: &routing,
            headers: None,
            wire: wire_constraint(RuntimeType::Vllm),
            tried: &[],
            attempt: None,
            guards: &mut guards,
            moved: &mut moved,
        });

        {
            let shm_guard = ShmCleanupGuard::default();
            let mut dispatch = pin!(execute_batch_dispatch(
                ExecutionPlanKind::PrefillDecode,
                vec![vllm_request("c-0", false), vllm_request("c-1", false)],
                &clients,
                &workers,
                MODEL,
                Some(ahead),
                &ledger,
                Instant::now(),
                &headers,
                &mut behind,
                false,
                &registry,
                &shm_guard,
            ));
            assert!(
                poll!(dispatch.as_mut()).is_pending(),
                "leased={leased} unobservable={unobservable}: dispatch suspends in flight"
            );
        }
        assert!(behind.is_none());
        drop((guards, workers));
        assert_eq!(
            prefill_worker.load(),
            0,
            "leased={leased} unobservable={unobservable}"
        );
        assert_eq!(
            decode_worker.load(),
            0,
            "leased={leased} unobservable={unobservable}"
        );
        if let Some(heard) = heard {
            assert_eq!(
                heard_of(&heard),
                [
                    "limit 64",
                    "issued",
                    "issued",
                    "dispatched Decode",
                    "dispatched Prefill",
                    "completed Cancelled",
                    "completed Cancelled",
                ]
            );
        }
    }

    engine.abort();
}

#[tokio::test]
async fn deregistered_decode_in_leased_pd_batch_releases_both_sides_without_dispatching() {
    let (client, engine) = spawn_mock_vllm().await;
    let clients = ClientSelection::Disaggregated {
        prefill: client.clone(),
        decode: client,
    };

    for n in [1_u32, 2_u32] {
        let (policies, heard) = leased_pair_policies();
        let StatedPair {
            registry,
            workers,
            ahead,
            prefill_worker,
            decode_worker,
        } = place_stated_pair(&policies, "NixlConnector", RuntimeType::Vllm, None, false);
        assert!(registry.remove_by_url(decode_worker.url()).is_some());

        let stage = WorkerSelectionStage::new(
            Arc::clone(&registry),
            Arc::clone(&policies),
            WorkerSelectionMode::PrefillDecode,
            None,
        );
        let routing = routing_snapshot(false);
        let mut guards = LoadGuards::behind_prefill(&workers, None, 2);
        let mut moved = None;
        let mut behind = Some(DecodeBehindPrefill {
            stage: &stage,
            model_id: MODEL,
            routing: &routing,
            headers: None,
            wire: wire_constraint(RuntimeType::Vllm),
            tried: &[],
            attempt: None,
            guards: &mut guards,
            moved: &mut moved,
        });
        let req = |id: &str| {
            ProtoGenerateRequest::Vllm(Box::new(GenerateRequest {
                request_id: id.to_owned(),
                stream: false,
                input: Some(Input::Tokenized(TokenizedInput {
                    original_text: "hi".to_owned(),
                    input_ids: vec![1, 2],
                })),
                sampling_params: Some(SamplingParams {
                    max_tokens: Some(4),
                    n,
                    ..Default::default()
                }),
                ..Default::default()
            }))
        };

        let Err(refused) = execute_batch_dispatch(
            ExecutionPlanKind::PrefillDecode,
            vec![req("d-0"), req("d-1")],
            &clients,
            &workers,
            MODEL,
            Some(ahead),
            &AttemptLedger::default(),
            Instant::now(),
            &CacheSessionHeaders::new(None),
            &mut behind,
            false,
            &registry,
            &ShmCleanupGuard::default(),
        )
        .await
        else {
            panic!("n={n}: expected deregistered decode refusal");
        };
        assert_eq!(
            error_code(&refused).as_deref(),
            Some("decode_worker_failed_to_start"),
            "n={n}"
        );
        assert!(
            behind.is_some(),
            "n={n}: deregistered decode must not consume behind or announce batch decode sent"
        );
        drop((guards, workers));
        assert_eq!(prefill_worker.load(), 0, "n={n}");
        assert_eq!(decode_worker.load(), 0, "n={n}");
        assert_eq!(
            heard_of(&heard),
            [
                "limit 64",
                "issued",
                "issued",
                "released Abandoned",
                "released Abandoned",
            ],
            "n={n}"
        );
    }

    engine.abort();
}

#[tokio::test]
async fn leased_parallel_pd_batch_with_replaced_decode_dispatches_through_execute_plan() {
    let (sglang_client, sglang_engine) = spawn_mock_sglang().await;
    let sglang_clients = ClientSelection::Disaggregated {
        prefill: sglang_client.clone(),
        decode: sglang_client,
    };

    let (policies, heard) = leased_pair_policies();
    let StatedPair {
        registry,
        workers,
        ahead,
        prefill_worker,
        decode_worker,
    } = place_stated_pair(&policies, "", RuntimeType::Sglang, None, false);
    assert!(registry.remove_by_url(decode_worker.url()).is_some());

    let sglang_req = |id: &str| {
        ProtoGenerateRequest::Sglang(Box::new(sglang_proto::GenerateRequest {
            request_id: id.to_owned(),
            stream: true,
            tokenized: Some(sglang_proto::TokenizedInput {
                original_text: "hi".to_owned(),
                input_ids: vec![1, 2],
            }),
            sampling_params: Some(sglang_proto::SamplingParams {
                max_new_tokens: Some(4),
                ..Default::default()
            }),
            ..Default::default()
        }))
    };
    let plan = ExecutionPlan::Batch {
        kind: ExecutionPlanKind::PrefillDecode,
        shared_request_id: "batch-sglang".to_owned(),
        requests: vec![sglang_req("p-0"), sglang_req("p-1")],
    };
    assert!(!decode_guard_is_made_ahead(&plan, &workers));

    let stage = WorkerSelectionStage::new(
        Arc::clone(&registry),
        Arc::clone(&policies),
        WorkerSelectionMode::PrefillDecode,
        None,
    );
    let mut ctx = dispatch_context(workers, ahead, sglang_clients, RuntimeType::Sglang);
    execute_plan(&mut ctx, plan, true, None, GroupedDpSticky::Off, &stage)
        .await
        .expect("leased parallel PD batch must not be rejected post-guard");

    if let Some(ExecutionResult::Batch { ref mut results }) = ctx.response.execution_result {
        assert_eq!(results.len(), 2);
        for result in results {
            let ExecutionResult::PrefillDecode { decode, .. } = result else {
                panic!("expected PD sub-result");
            };
            let mut saw_output = false;
            while let Some(item) = decode.next().await {
                saw_output |= item.expect("decode streams").carries_output_tokens();
            }
            assert!(saw_output, "each parallel sub-request yields output tokens");
        }
    } else {
        panic!("expected batch execution result");
    }
    drop(ctx);
    assert_eq!(prefill_worker.load(), 0);
    assert_eq!(decode_worker.load(), 0);
    let events = heard_of(&heard);
    assert!(
        events.iter().any(|event| event == "dispatched Decode"),
        "events: {events:?}"
    );
    assert!(
        events.iter().any(|event| event == "dispatched Prefill"),
        "events: {events:?}"
    );
    assert!(
        !events.iter().any(|event| event == "completed Cancelled"),
        "parallel batch must not record a fictitious cancellation: {events:?}"
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| event.starts_with("completed Ok 200"))
            .count(),
        2,
        "both sides complete cleanly: {events:?}"
    );

    let (vllm_client, vllm_engine) = spawn_mock_vllm().await;
    let vllm_clients = ClientSelection::Disaggregated {
        prefill: vllm_client.clone(),
        decode: vllm_client,
    };
    for n in [1_u32, 2_u32] {
        let (policies, heard) = leased_pair_policies();
        let StatedPair {
            registry,
            workers,
            ahead,
            prefill_worker,
            decode_worker,
        } = place_stated_pair(&policies, "NixlConnector", RuntimeType::Vllm, None, false);
        assert!(registry.remove_by_url(decode_worker.url()).is_some());

        let req = |id: &str| {
            ProtoGenerateRequest::Vllm(Box::new(GenerateRequest {
                request_id: id.to_owned(),
                stream: false,
                input: Some(Input::Tokenized(TokenizedInput {
                    original_text: "hi".to_owned(),
                    input_ids: vec![1, 2],
                })),
                sampling_params: Some(SamplingParams {
                    max_tokens: Some(4),
                    n,
                    ..Default::default()
                }),
                ..Default::default()
            }))
        };
        let plan = ExecutionPlan::Batch {
            kind: ExecutionPlanKind::PrefillDecode,
            shared_request_id: format!("batch-vllm-{n}"),
            requests: vec![req("v-0"), req("v-1")],
        };
        assert!(decode_guard_is_made_ahead(&plan, &workers));

        let stage = WorkerSelectionStage::new(
            Arc::clone(&registry),
            Arc::clone(&policies),
            WorkerSelectionMode::PrefillDecode,
            None,
        );
        let mut ctx = dispatch_context(workers, ahead, vllm_clients.clone(), RuntimeType::Vllm);
        let Err(refused) =
            execute_plan(&mut ctx, plan, true, None, GroupedDpSticky::Off, &stage).await
        else {
            panic!("n={n}: expected sequential deregistered decode refusal");
        };
        assert_eq!(
            error_code(&refused).as_deref(),
            Some("decode_worker_failed_to_start"),
            "n={n}"
        );
        drop(ctx);
        assert_eq!(prefill_worker.load(), 0, "n={n}");
        assert_eq!(decode_worker.load(), 0, "n={n}");
        assert_eq!(
            heard_of(&heard),
            [
                "limit 64",
                "issued",
                "issued",
                "released Abandoned",
                "released Abandoned",
            ],
            "n={n}: sequential refusal leaves both sides unsent"
        );
    }

    sglang_engine.abort();
    vllm_engine.abort();
}
