//! The count of a request the stage's gateway placed in its controller's
//! stead (`smg_policy_placed_without_controller_total`), on each way a gRPC
//! request goes out: one where its first leg is handed to the transport,
//! and none where the request returns ahead of every leg's send. Each
//! case's gateway asks a controller whose address nothing listens at, so
//! each ask comes back with no session.

use smg_grand_central::{
    document::{AppliedSpec, PolicySpec},
    service::worker_follower::LinkKeeper,
};
use smg_worker::test_support::RefusedAddress;

use super::*;
use crate::routers::{
    common::{
        attempt_ledger::AttemptLedger, placement::tests::engine_on, prefill_admission::PrefillAhead,
    },
    grpc::{
        common::stages::{
            encode,
            request_execution::{
                execute_batch_dispatch, execute_epd_dispatch, execute_pd_dispatch, execute_single,
            },
        },
        context::{
            ClientSelection, EncodeOutputs, EncodeWorkerAssignment, ExecutionPlanKind, LoadGuards,
            RequestContext,
        },
        multimodal::ec_push::PushEncodePlan,
        proto_wrapper::ProtoGenerateRequest,
        regular::stages::testing::mock_backend_client,
        zmq_client::CacheSessionHeaders,
    },
};

const FAMILY: &str = "smg_policy_placed_without_controller_total";

/// The stage's gateway under a controller whose address nothing listens
/// at: each ask comes back with no session.
fn under_no_session(stage: &WorkerSelectionStage) -> (LinkKeeper, RefusedAddress) {
    use smg_grand_central::{
        service::worker_follower::WorkerFollowerSettings, store::MemoryStore, worker_host::Objects,
    };

    let unserved = RefusedAddress::reserve();
    let address = unserved.addr().to_string();
    let settings = WorkerFollowerSettings::of(address, None, "gateway".to_owned());
    let objects = Arc::new(Objects::new(Arc::clone(&stage.worker_registry)));
    let store = Arc::new(MemoryStore::new());
    let mut keeper = LinkKeeper::start(settings, store, Arc::clone(&objects), || {});
    stage
        .policy_registry
        .set_controller(keeper.under_controller(objects));
    (keeper, unserved)
}

/// The page of the stage's engine.
fn page_of(stage: &WorkerSelectionStage) -> String {
    let mut page = String::new();
    let engine = stage.policy_registry.engine().expect("an engine");
    engine.render_series(&mut page);
    page
}

/// The count the stage's page reads under `no-session`: 0 where it writes
/// none.
fn counted(stage: &WorkerSelectionStage) -> u64 {
    let row = format!("{FAMILY}{{reason=\"no-session\"}} ");
    let page = page_of(stage);
    let count = page.lines().find_map(|line| line.strip_prefix(&row));
    count.map_or(0, |count| count.parse().expect("a count"))
}

/// A gateway under no session, and the one generate request it placed.
struct Single {
    stage: WorkerSelectionStage,
    keeper: LinkKeeper,
    _unserved: RefusedAddress,
    workers: WorkerSelection,
}

impl Single {
    async fn placed() -> Self {
        let (stage, policies) = stage_and_policies("test-model", 1);
        let document = PolicySpec::preset("round_robin").expect("a stock preset");
        engine_on(&policies, AppliedSpec::validate(&document).expect("valid"));
        let (keeper, _unserved) = under_no_session(&stage);
        let worker = single_placed(&stage).await;
        let workers = WorkerSelection::Single { worker };
        Self {
            stage,
            keeper,
            _unserved,
            workers,
        }
    }
}

/// A gateway under no session, and the prefill's load of the pair it
/// placed, which owes the count.
struct Pair {
    stage: WorkerSelectionStage,
    keeper: LinkKeeper,
    _unserved: RefusedAddress,
    ahead: PrefillAhead,
}

impl Pair {
    async fn placed() -> Self {
        let registry = Arc::new(WorkerRegistry::new());
        for (url, side) in [
            ("grpc://prefill:30000", WorkerType::Prefill),
            ("grpc://decode:30000", WorkerType::Decode),
        ] {
            registry.register(worker(url, side)).unwrap();
        }
        let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
        let document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
        engine_on(&policies, AppliedSpec::validate(&document).expect("valid"));
        let admission = Arc::new(PrefillAdmission::new(1, 1, Duration::from_secs(5)));
        let stage = pd_stage(Arc::clone(&registry), policies, admission);
        let (keeper, _unserved) = under_no_session(&stage);
        let mut ctx = prepared_ctx(registry, None);
        stage.execute(&mut ctx).await.expect("a pair");
        let ahead = ctx
            .state
            .pd_prefill_guard
            .take()
            .expect("the prefill's load");
        Self {
            stage,
            keeper,
            _unserved,
            ahead,
        }
    }
}

/// A pair of `runtime` whose sides are `prefill` and `decode`, with
/// `encoders` assigned the request's one item.
fn pair_of(
    runtime: RuntimeType,
    prefill: Arc<dyn Worker>,
    decode: Arc<dyn Worker>,
    encoders: &[Arc<dyn Worker>],
) -> WorkerSelection {
    let assignments = encoders.iter().map(|worker| EncodeWorkerAssignment {
        item_index: 0,
        worker: Arc::clone(worker),
    });
    WorkerSelection::Disaggregated {
        encode_assignments: Some(assignments.collect()).filter(|a: &Vec<_>| !a.is_empty()),
        prefill,
        decode: decode.into(),
        runtime_type: runtime,
    }
}

/// A gRPC worker of `runtime` on the side `role` at `url`.
fn side(url: &str, role: WorkerType, runtime: RuntimeType) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(role)
            .runtime_type(runtime)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .build(),
    )
}

/// A vLLM generate request of `n` samples.
fn vllm_request(n: u32) -> ProtoGenerateRequest {
    ProtoGenerateRequest::Vllm(Box::new(vllm::GenerateRequest {
        sampling_params: Some(vllm::SamplingParams {
            n,
            ..Default::default()
        }),
        ..Default::default()
    }))
}

/// One image's chat request, prepared for a prepared-input encoder.
fn prepared_input() -> Box<encode::PreparedInputPlan> {
    let request = Arc::new(
        serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
            ]}]
        }))
        .expect("a chat request"),
    );
    let ctx = RequestContext::for_chat(request, None, "m".into(), encode::test_components());
    let prepared = encode::plan_prepared_input(&ctx).expect("valid image ref prepares");
    Box::new(prepared.expect("image produces PreparedInput"))
}

/// A single request counts where it is sent, and not at the guards the
/// stage makes ahead of a dispatch that then refuses it.
#[tokio::test]
async fn a_single_request_counts_at_its_call_and_not_at_its_guards() {
    let (client, engine) = mock_backend_client("test-model").await;
    for (clients, expected) in [
        (
            ClientSelection::Single {
                client: client.clone(),
            },
            1,
        ),
        (
            ClientSelection::Disaggregated {
                prefill: client.clone(),
                decode: client.clone(),
            },
            0,
        ),
    ] {
        let single = Single::placed().await;
        let _guards = LoadGuards::scaled(&single.workers, None, 1);
        let mut clients = clients;
        let sent = execute_single(
            vllm_request(1),
            &mut clients,
            &single.workers,
            single.workers.take_count(),
            &AttemptLedger::default(),
            Instant::now(),
            &CacheSessionHeaders::new(None),
        )
        .await;
        assert_eq!(counted(&single.stage), expected, "{}", sent.is_ok());
        single.keeper.stop().await;
    }
    engine.abort();
}

/// A client of one mock SGLang engine on the direct ZMQ lane, with what
/// keeps the engine and its endpoints alive.
async fn zmq_client() -> (BackendClient, impl Sized) {
    use std::time::Duration;

    use engine_zmq_client::{
        mock_engine::{connect_to_frontend, default_ready_response},
        EngineId,
    };

    use crate::routers::grpc::zmq_client::{EosTokenIds, ZmqEngineClient};

    let dir = tempfile::tempdir().expect("a folder for the endpoints");
    let endpoint = |name: &str| format!("ipc://{}", dir.path().join(name).display());
    let (handshake, input, output) = (endpoint("hs"), endpoint("in"), endpoint("out"));
    let rank = connect_to_frontend(
        &handshake,
        EngineId::from_engine_index(0),
        default_ready_response(),
    );
    let connect = ZmqEngineClient::connect(
        &handshake,
        &input,
        &output,
        1,
        "test-model".to_owned(),
        EosTokenIds::default(),
        RuntimeType::Sglang,
        Duration::from_secs(10),
    );
    let (client, engine) = tokio::join!(connect, rank);
    let client = client.expect("the client connects");
    (
        BackendClient::Zmq(client),
        (dir, engine.expect("the engine connects")),
    )
}

/// A single request to a direct-ZMQ worker counts nothing where the
/// gateway's own side of that lane refuses it ahead of the engine's
/// adapter: a request built for no engine the lane serves.
#[tokio::test]
async fn a_zmq_request_refused_ahead_of_the_adapter_counts_nothing() {
    let (client, _engine) = zmq_client().await;
    let single = Single::placed().await;
    let mut clients = ClientSelection::Single { client };
    use smg_grpc_client::trtllm_proto::GenerateRequest;

    let request = GenerateRequest::default();
    let refused = execute_single(
        ProtoGenerateRequest::Trtllm(Box::new(request)),
        &mut clients,
        &single.workers,
        single.workers.take_count(),
        &AttemptLedger::default(),
        Instant::now(),
        &CacheSessionHeaders::new(None),
    )
    .await;
    assert!(refused.is_err(), "the lane serves no such request");
    assert_eq!(counted(&single.stage), 0);
    single.keeper.stop().await;
}

/// An SGLang generate request. The direct ZMQ lane carries it; with
/// `selected` token ids, the engine's adapter refuses it.
fn sglang_request(selected: Vec<u32>) -> ProtoGenerateRequest {
    use smg_grpc_client::sglang_proto::{GenerateRequest, TokenizedInput};

    ProtoGenerateRequest::Sglang(Box::new(GenerateRequest {
        request_id: "r".into(),
        tokenized: Some(TokenizedInput {
            input_ids: vec![1, 2],
            original_text: String::new(),
        }),
        token_ids_logprob: selected,
        ..Default::default()
    }))
}

/// A single request to a direct-ZMQ worker counts where the adapter hands
/// its frame to the engine, and nothing where the adapter refuses it.
#[tokio::test]
async fn a_zmq_request_counts_at_the_adapters_send_and_not_at_its_refusal() {
    for (selected, expected) in [(vec![], 1), (vec![5], 0)] {
        let (client, _engine) = zmq_client().await;
        let single = Single::placed().await;
        let mut clients = ClientSelection::Single { client };
        let sent = execute_single(
            sglang_request(selected),
            &mut clients,
            &single.workers,
            single.workers.take_count(),
            &AttemptLedger::default(),
            Instant::now(),
            &CacheSessionHeaders::new(None),
        )
        .await;
        assert_eq!(counted(&single.stage), expected, "{}", sent.is_ok());
        single.keeper.stop().await;
    }
}

/// A pair on the direct ZMQ lane counts nothing where the adapter refuses
/// both of its sides.
#[tokio::test]
async fn a_zmq_pair_the_adapter_refuses_counts_nothing() {
    let (client, _engine) = zmq_client().await;
    let pair = Pair::placed().await;
    let runtime = RuntimeType::Sglang;
    let workers = pair_of(
        runtime,
        side("grpc://p:1", WorkerType::Prefill, runtime),
        side("grpc://d:1", WorkerType::Decode, runtime),
        &[],
    );
    let mut clients = ClientSelection::Disaggregated {
        prefill: client.clone(),
        decode: client,
    };
    let sent = execute_pd_dispatch(
        sglang_request(vec![5]),
        &mut clients,
        &workers,
        "test-model",
        pair.ahead,
        &AttemptLedger::default(),
        None,
        None,
        None,
        None,
        false,
    )
    .await;
    assert!(sent.is_err(), "the adapter refuses both sides");
    assert_eq!(counted(&pair.stage), 0);
    pair.keeper.stop().await;
}

/// An embedding counts nothing on the direct ZMQ lane, which serves none.
#[tokio::test]
async fn a_zmq_embedding_counts_nothing() {
    use crate::routers::grpc::proto_wrapper::ProtoEmbedRequest;

    let (client, _engine) = zmq_client().await;
    let single = Single::placed().await;
    let request = ProtoEmbedRequest::Sglang(Box::default());
    let refused = client.embed(request, single.workers.take_count()).await;
    assert!(refused.is_err(), "the lane serves no embedding");
    assert_eq!(counted(&single.stage), 0);
    single.keeper.stop().await;
}

/// An encode frame counts nothing where the adapter refuses it: its
/// worker's engine speaks no TokenSpeed wire.
#[tokio::test]
async fn a_zmq_encode_frame_the_adapter_refuses_counts_nothing() {
    use crate::routers::grpc::{
        backend_client::send_tokenspeed_encode_frame, zmq_client::EncodeRendezvous,
    };

    let (client, _engine) = zmq_client().await;
    let single = Single::placed().await;
    let encoder = BasicWorkerBuilder::new("grpc://encoder:1")
        .worker_type(WorkerType::Encode)
        .engine_connection(client)
        .health_config(no_health_check())
        .build();
    let rendezvous = EncodeRendezvous {
        bootstrap_host: "encoder".into(),
        bootstrap_port: 1,
    };
    let count = single.workers.take_count();
    let sent = send_tokenspeed_encode_frame(&encoder, &rendezvous, Default::default(), count);
    let refused = sent.await.expect_err("the adapter refuses the frame");
    assert!(refused.contains("encode request to"), "{refused}");
    assert_eq!(counted(&single.stage), 0);
    single.keeper.stop().await;
}

/// A pair counts where its prefill is sent, and not where its runtime
/// refuses it ahead of either side.
#[tokio::test]
async fn a_pair_counts_at_its_prefills_call() {
    let (client, engine) = mock_backend_client("test-model").await;
    for (runtime, expected) in [(RuntimeType::Vllm, 1), (RuntimeType::Trtllm, 0)] {
        let pair = Pair::placed().await;
        let workers = pair_of(
            runtime,
            side("grpc://p:1", WorkerType::Prefill, runtime),
            side("grpc://d:1", WorkerType::Decode, runtime),
            &[],
        );
        let mut clients = ClientSelection::Disaggregated {
            prefill: client.clone(),
            decode: client.clone(),
        };
        let sent = execute_pd_dispatch(
            vllm_request(1),
            &mut clients,
            &workers,
            "test-model",
            pair.ahead,
            &AttemptLedger::default(),
            None,
            None,
            None,
            None,
            false,
        )
        .await;
        assert_eq!(
            counted(&pair.stage),
            expected,
            "{runtime:?}: {}",
            sent.is_ok()
        );
        pair.keeper.stop().await;
    }
    engine.abort();
}

/// A batch of a pair counts once, at the first sub-request sent, and
/// nothing where every sub-request refuses itself ahead of its send.
#[tokio::test]
async fn a_batch_counts_once_at_its_first_sub_requests_call() {
    let (client, engine) = mock_backend_client("test-model").await;
    for (runtime, expected) in [(RuntimeType::Vllm, 1), (RuntimeType::Trtllm, 0)] {
        let pair = Pair::placed().await;
        let workers = pair_of(
            runtime,
            side("grpc://p:1", WorkerType::Prefill, runtime),
            side("grpc://d:1", WorkerType::Decode, runtime),
            &[],
        );
        let clients = ClientSelection::Disaggregated {
            prefill: client.clone(),
            decode: client.clone(),
        };
        let sent = execute_batch_dispatch(
            ExecutionPlanKind::PrefillDecode,
            vec![vllm_request(1), vllm_request(1)],
            &clients,
            &workers,
            "test-model",
            Some(pair.ahead),
            &AttemptLedger::default(),
            Instant::now(),
            &CacheSessionHeaders::new(None),
            &mut None,
            false,
        )
        .await;
        assert_eq!(
            counted(&pair.stage),
            expected,
            "{runtime:?}: {}",
            sent.is_ok()
        );
        pair.keeper.stop().await;
    }
    engine.abort();
}

/// A batch of single requests counts once, its sub-requests sharing the
/// placement's count.
#[tokio::test]
async fn a_batch_of_single_requests_counts_once() {
    let (client, engine) = mock_backend_client("test-model").await;
    let single = Single::placed().await;
    let clients = ClientSelection::Single { client };
    let sent = execute_batch_dispatch(
        ExecutionPlanKind::Single,
        vec![vllm_request(1), vllm_request(1)],
        &clients,
        &single.workers,
        "test-model",
        None,
        &AttemptLedger::default(),
        Instant::now(),
        &CacheSessionHeaders::new(None),
        &mut None,
        false,
    )
    .await;
    assert_eq!(counted(&single.stage), 1, "{}", sent.is_ok());
    single.keeper.stop().await;
    engine.abort();
}

/// An encode request on a push handoff counts where its encoder is
/// called: a connected encoder's call counts, whatever it answers, and an
/// encoder the gateway has no connection to counts nothing.
#[tokio::test]
async fn a_push_request_counts_at_its_encoders_call() {
    let (client, engine) = mock_backend_client("test-model").await;
    let (encoder_client, encoder_engine) = mock_backend_client("test-model").await;
    for (connected, expected) in [(true, 1), (false, 0)] {
        let pair = Pair::placed().await;
        let runtime = RuntimeType::Vllm;
        let mut encoder = BasicWorkerBuilder::new("grpc://encoder:1")
            .worker_type(WorkerType::Encode)
            .runtime_type(runtime)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check());
        if connected {
            encoder = encoder.engine_connection(encoder_client.clone());
        }
        let encoder: Arc<dyn Worker> = Arc::new(encoder.build());
        let workers = pair_of(
            runtime,
            side("grpc://p:1", WorkerType::Prefill, runtime),
            side("grpc://d:1", WorkerType::Decode, runtime),
            std::slice::from_ref(&encoder),
        );
        let mut clients = ClientSelection::Disaggregated {
            prefill: client.clone(),
            decode: client.clone(),
        };
        let plan = PushEncodePlan {
            encoder,
            destination: None,
            fanout: None,
        };
        let sent = execute_epd_dispatch(
            vllm_request(1),
            &mut clients,
            &workers,
            "test-model",
            Some(EncodeOutputs::Push(plan)),
            &mut None,
            pair.ahead,
            &AttemptLedger::default(),
            None,
            false,
        )
        .await;
        assert_eq!(
            counted(&pair.stage),
            expected,
            "{connected}: {}",
            sent.is_ok()
        );
        pair.keeper.stop().await;
    }
    encoder_engine.abort();
    engine.abort();
}

/// An encode request on a prepared input counts nothing where its
/// encoders' job cannot be built: one request, and an n>1 request's
/// fan-out, whose job is built per sample ahead of any send.
#[tokio::test]
async fn a_prepared_request_whose_job_is_not_built_counts_nothing() {
    let (client, engine) = mock_backend_client("test-model").await;
    for n in [1, 2] {
        let pair = Pair::placed().await;
        let runtime = RuntimeType::Sglang;
        let workers = pair_of(
            runtime,
            side("grpc://p:1", WorkerType::Prefill, runtime),
            side("grpc://d:1", WorkerType::Decode, runtime),
            &[],
        );
        let mut clients = ClientSelection::Disaggregated {
            prefill: client.clone(),
            decode: client.clone(),
        };
        // A vLLM request takes no prepared input's job.
        let refused = execute_epd_dispatch(
            vllm_request(n),
            &mut clients,
            &workers,
            "test-model",
            Some(EncodeOutputs::PreparedInput(prepared_input())),
            &mut None,
            pair.ahead,
            &AttemptLedger::default(),
            None,
            false,
        )
        .await;
        assert!(refused.is_err(), "n={n}");
        assert_eq!(counted(&pair.stage), 0, "n={n}");
        pair.keeper.stop().await;
    }
    engine.abort();
}

/// A prepared-input worker of `role` that the gateway holds no client for.
fn unconnected_prepared(role: WorkerType) -> Arc<dyn Worker> {
    use smg_worker::pd::prepared_input::CAPABILITY_LABEL;

    let mut capability = encode::test_capability(role, 1);
    capability.bootstrap_host = "10.0.0.8".into();
    capability.bootstrap_port = 8998;
    capability.receive_endpoint = "10.0.0.9:5000".into();
    capability.ready = true;
    let label = serde_json::to_string(&capability).expect("the capability as JSON");
    Arc::new(
        BasicWorkerBuilder::new(format!("http://{}:1", capability.role))
            .worker_type(role)
            .runtime_type(RuntimeType::Sglang)
            .connection_mode(ConnectionMode::Http)
            .health_config(no_health_check())
            .label(CAPABILITY_LABEL, label)
            .build(),
    )
}

/// A prepared-input request whose encoder job is launched counts nothing
/// where no leg reaches a client: its encoder has none, and the
/// dispatch's clients are no pair's.
#[tokio::test]
async fn a_prepared_request_none_of_whose_legs_reaches_a_client_counts_nothing() {
    use smg_grpc_client::sglang_proto::{DisaggregatedParams, GenerateRequest};

    let (client, engine) = mock_backend_client("test-model").await;
    let pair = Pair::placed().await;
    let workers = pair_of(
        RuntimeType::Sglang,
        unconnected_prepared(WorkerType::Prefill),
        unconnected_prepared(WorkerType::Decode),
        &[unconnected_prepared(WorkerType::Encode)],
    );
    let mut clients = ClientSelection::Single { client };
    let request = GenerateRequest {
        request_id: "prepared".to_owned(),
        disaggregated_params: Some(DisaggregatedParams {
            bootstrap_host: "prefill".to_owned(),
            bootstrap_port: 8998,
            bootstrap_room: 17,
        }),
        ..Default::default()
    };
    let mut watch = None;
    let refused = execute_epd_dispatch(
        ProtoGenerateRequest::Sglang(Box::new(request)),
        &mut clients,
        &workers,
        "test-model",
        Some(EncodeOutputs::PreparedInput(prepared_input())),
        &mut watch,
        pair.ahead,
        &AttemptLedger::default(),
        None,
        false,
    )
    .await;
    assert!(refused.is_err(), "the clients are no pair's");
    assert!(watch.is_some(), "the encoder's job was launched");
    assert_eq!(counted(&pair.stage), 0);
    pair.keeper.stop().await;
    engine.abort();
}

/// The same request under a controller that gave no answer counts
/// once under `no-session` ([`doubted_pair_stage`]). The first ask,
/// which takes the answer, places nobody; the ask under the classic
/// lines' filter places the request and carries the first one's reason.
#[tokio::test]
async fn an_encode_request_its_second_ask_places_counts_once_under_no_session() {
    let model = "epd-two-runtimes-unanswered";
    let stage = doubted_pair_stage(model, true, true);
    let (keeper, _unserved) = under_no_session(&stage);
    let placed = asked_and_placed(&stage, model).await;
    let (_, prefill, _, _) = placed.unwrap_or_else(|_| panic!("the second ask places it"));
    assert_eq!(counted(&stage), 0, "the second ask has sent nothing");
    prefill.take_count().count();
    assert_eq!(counted(&stage), 1);
    keeper.stop().await;
}

/// A pair chosen only to explain a failed encode request counts no fallback or send.
#[tokio::test]
async fn a_refused_encode_request_counts_nothing_under_no_session() {
    let model = "epd-no-encoder-kept";
    let fleet = [
        (9720, WorkerType::Encode, "ECCPUConnector", "one", true),
        (9721, WorkerType::Prefill, "ECCPUConnector", "one", true),
        (9722, WorkerType::Decode, "ECCPUConnector", "one", true),
    ];
    let registry = hints_fleet(model, &fleet);
    let decode = registry
        .get_by_url("grpc://127.0.0.1:9722")
        .expect("decode");
    registry.set_worker_overloaded(&decode, true);
    let stage = WorkerSelectionStage::new(
        registry,
        Arc::new(policies_keeping_no_encoder()),
        WorkerSelectionMode::EncodePrefillDecode,
        None,
    );
    let (keeper, _unserved) = under_no_session(&stage);
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let _guard = metrics::set_default_local_recorder(&recorder);
    let refused = asked_and_placed(&stage, model).await;
    assert!(matches!(refused, Err(EpdSelectionFailure::Unavailable)));
    assert_eq!(overload_fallbacks(&recorder.handle().render()), 0);
    assert!(!page_of(&stage).contains(FAMILY), "{}", page_of(&stage));
    keeper.stop().await;
}

/// One generate request through the stage: the worker it selects.
async fn single_placed(stage: &WorkerSelectionStage) -> Placed {
    let mut ctx = prepared_ctx(Arc::clone(&stage.worker_registry), None);
    stage.execute(&mut ctx).await.expect("a worker");
    match ctx.state.workers.take() {
        Some(WorkerSelection::Single { worker }) => worker,
        _ => panic!("a single selection"),
    }
}

/// One image's encode request, asked of the stage's controller and
/// placed by what the ask holds.
async fn asked_and_placed(
    stage: &WorkerSelectionStage,
    model: &str,
) -> Result<PlacedEpdSelection, EpdSelectionFailure> {
    let policies = &stage.policy_registry;
    let decider = placement::OwnPlacer(policies.engine()).decider(policies);
    let placement::Decider::Controller(asking) = &decider else {
        panic!("the gateway is under a controller");
    };
    let (items, demand) = ([vec![1]], image_for_a_seeing_decode());
    let inputs = PlacementInputs::default();
    let ask = stage.ask_encode(asking, model, inputs, &items, demand, pictured(1));
    let answer = ask.expect("the request is asked").await;
    stage.placed_encode_prefill_decode_workers(
        model,
        inputs,
        &items,
        demand,
        None,
        || pictured(1),
        Some(answer),
    )
}

/// The registry of a gateway whose engine's encode profile keeps no
/// encoder: a filter of a host's own build keeps nobody.
fn policies_keeping_no_encoder() -> PolicyRegistry {
    use smg_grand_central::{
        engine::{Candidate, Constraints, Filter, RequestFacts},
        stages::StageRegistry,
    };

    use crate::config::types::RoutingKeyOverrideConfig;

    /// A filter that keeps nobody.
    #[derive(Debug)]
    struct KeepsNone;

    impl Filter for KeepsNone {
        fn name(&self) -> &'static str {
            "keeps_none"
        }

        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            false
        }
    }

    let mut stages = StageRegistry::builtin();
    let added = stages.filter("keeps_none", || Box::new(KeepsNone));
    assert!(added.is_ok(), "the name is free");
    let document = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin");
    let mut document = document.expect("the three sides' presets");
    let encode = document.profiles.get_mut("encode");
    encode
        .expect("the encode side's profile")
        .filter
        .push("keeps_none".into());
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let policies = PolicyRegistry::for_engine(
        PolicyConfig::RoundRobin,
        RoutingKeyOverrideConfig::default(),
    );
    engine_on(&policies, spec.expect("the stages hold the filter"));
    policies
}
