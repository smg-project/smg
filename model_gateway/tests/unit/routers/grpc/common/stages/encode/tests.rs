use super::*;
use crate::routers::grpc::{backend_client::BasicWorkerBuilder, context::EncodeWorkerAssignment};

fn ec_worker(url: &str, role: &str, labels: &[(&str, &str)]) -> Arc<dyn Worker> {
    let mut builder = BasicWorkerBuilder::new(url)
        .runtime_type(RuntimeType::Vllm)
        .label("ec_role", role)
        .label("ec_connector", "ECMooncakeConnector");
    for (key, value) in labels {
        builder = builder.label(*key, *value);
    }
    Arc::new(builder.build())
}

fn push_selection(encoders: Vec<Arc<dyn Worker>>, prefill: Arc<dyn Worker>) -> WorkerSelection {
    WorkerSelection::Disaggregated {
        encode_assignments: Some(
            encoders
                .into_iter()
                .enumerate()
                .map(|(item_index, worker)| EncodeWorkerAssignment { item_index, worker })
                .collect(),
        ),
        decode: Arc::clone(&prefill).into(),
        prefill,
        runtime_type: RuntimeType::Vllm,
    }
}

const CONSUMER: [(&str, &str); 2] = [
    ("supports_ec_transfer", "true"),
    ("ec_zmq_addrs", r#"["tcp://127.0.0.1:9101"]"#),
];

#[test]
fn a_push_handoff_plans_one_encoder_and_the_consumers_destination() {
    let encoder = ec_worker("grpc://127.0.0.1:9000", "ec_producer", &[]);
    let consumer = ec_worker("grpc://127.0.0.1:9001", "ec_consumer", &CONSUMER);
    let plan = plan_push(1, &push_selection(vec![encoder], consumer), None).expect("a plan");
    assert_eq!(plan.encoder.url(), "grpc://127.0.0.1:9000");
    assert_eq!(plan.destination.as_deref(), Some("tcp://127.0.0.1:9101"));
    assert!(plan.fanout.is_none());

    let pull = ec_worker(
        "grpc://127.0.0.1:9002",
        "ec_consumer",
        &[
            ("supports_ec_transfer", "true"),
            ("ec_connector", "ECCPUConnector"),
        ],
    );
    let encoder = ec_worker("grpc://127.0.0.1:9000", "ec_producer", &[]);
    let plan = plan_push(1, &push_selection(vec![encoder], pull), None).expect("a plan");
    assert!(plan.destination.is_none());
}

#[test]
fn a_push_handoff_refuses_what_it_cannot_carry() {
    use axum::http::StatusCode;
    let producer = || ec_worker("grpc://127.0.0.1:9000", "ec_producer", &[]);
    let consumer = ec_worker("grpc://127.0.0.1:9001", "ec_consumer", &CONSUMER);
    let refused = |n, encoders, prefill, anchor| {
        plan_push(n, &push_selection(encoders, prefill), anchor)
            .err()
            .expect("refused")
            .status()
    };
    assert_eq!(
        refused(2, vec![producer()], Arc::clone(&consumer), None),
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        refused(1, vec![producer(), producer()], Arc::clone(&consumer), None),
        StatusCode::INTERNAL_SERVER_ERROR
    );
    let no_transfer = ec_worker("grpc://127.0.0.1:9003", "ec_consumer", &[]);
    assert_eq!(
        refused(1, vec![producer()], no_transfer, None),
        StatusCode::SERVICE_UNAVAILABLE
    );
    let fanned = plan_push(
        1,
        &push_selection(vec![producer(), producer()], consumer),
        Some(7),
    )
    .expect("a fan-out plan");
    assert_eq!(
        fanned.fanout.map(|fanout| fanout.assignments.len()),
        Some(2)
    );
}

#[test]
fn empty_plan_is_empty_and_yields_no_jobs() {
    let plan = EncodePlan {
        bootstrap_info: Vec::new(),
        dispatch: EncodeDispatchPlan::new(Vec::new()),
    };
    assert!(plan.is_empty());
    let (bootstrap_info, dispatch) = plan.into_parts();
    assert!(bootstrap_info.is_empty());
    assert_eq!(dispatch.len(), 0);
    assert!(dispatch.into_jobs().is_empty());
}

#[tokio::test]
async fn a_zmq_encode_server_takes_its_items_inline_at_its_declared_rendezvous() {
    use std::time::Duration;

    use engine_zmq_client::{
        mock_engine::{connect_to_frontend, default_ready_response},
        protocol::{
            handshake::EngineCoreReadyResponse, tokenspeed::request::TokenSpeedRequestType,
        },
        EngineId,
    };
    use smg_worker::identity::basic::WorkerType;

    use crate::routers::grpc::{
        backend_client::BasicWorkerBuilder,
        context::EncodeWorkerAssignment,
        multimodal::single_image_intermediate,
        proto_wrapper::TokenSpeedTensorStorage,
        zmq_client::{EosTokenIds, ZmqEngineClient},
    };

    let dir = tempfile::tempdir().unwrap();
    let connected = |name: &'static str, role: WorkerType, ready: EngineCoreReadyResponse| {
        let dir = dir.path().join(name);
        async move {
            std::fs::create_dir_all(&dir).unwrap();
            let ep = |socket: &str| format!("ipc://{}", dir.join(socket).display());
            let (handshake, input, output) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
            let (client, rank) = tokio::join!(
                ZmqEngineClient::connect(
                    &handshake,
                    &input,
                    &output,
                    1,
                    "m".to_string(),
                    EosTokenIds::default(),
                    RuntimeType::TokenSpeed,
                    Duration::from_secs(10)
                ),
                connect_to_frontend(&handshake, EngineId::from_engine_index(0), ready),
            );
            let client = BackendClient::Zmq(client.expect("adapter connect"));
            let worker = BasicWorkerBuilder::new(ep("worker.ipc"))
                .connection_mode(ConnectionMode::Zmq)
                .runtime_type(RuntimeType::TokenSpeed)
                .worker_type(role)
                .build();
            worker
                .engine_connection
                .load_full()
                .set(Arc::new(client.clone()))
                .ok()
                .expect("cell empty");
            (
                Arc::new(worker) as Arc<dyn Worker>,
                client,
                rank.expect("mock engine"),
            )
        }
    };
    let encoder_ready = EngineCoreReadyResponse {
        request_types: vec!["encode".to_string()],
        disaggregation_mode: Some("encode".to_string()),
        bootstrap_host: Some("10.0.0.9".to_string()),
        bootstrap_port: Some(8998),
        ..default_ready_response()
    };
    let (encoder, _, mut encoder_rank) =
        connected("encode", WorkerType::Encode, encoder_ready).await;
    let (prefill, prefill_client, _prefill_rank) =
        connected("prefill", WorkerType::Prefill, default_ready_response()).await;
    let (decode, decode_client, _decode_rank) =
        connected("decode", WorkerType::Decode, default_ready_response()).await;
    let workers = WorkerSelection::Disaggregated {
        encode_assignments: Some(vec![EncodeWorkerAssignment {
            item_index: 0,
            worker: Arc::clone(&encoder),
        }]),
        prefill,
        decode: decode.into(),
        runtime_type: RuntimeType::TokenSpeed,
    };
    let clients = ClientSelection::Disaggregated {
        prefill: prefill_client,
        decode: decode_client,
    };
    let intermediate = MultimodalIntermediate::try_new(vec![single_image_intermediate()]).unwrap();

    let plan = build_plan(&intermediate, Some(&clients), Some(&workers)).expect("the plan");
    let (bootstrap_info, dispatch) = plan.into_parts();
    assert_eq!(bootstrap_info.len(), 1);
    assert_eq!(
        (
            bootstrap_info[0].item_index,
            bootstrap_info[0].bootstrap_host.as_str(),
            bootstrap_info[0].bootstrap_port
        ),
        (0, "10.0.0.9", 8998)
    );
    let mut jobs = dispatch.into_jobs();
    assert_eq!(jobs.len(), 1);
    let job = jobs.pop().unwrap();
    assert_eq!(job.bootstrap_room, bootstrap_info[0].bootstrap_room);
    match &job.target {
        EncodeTarget::Zmq { rendezvous } => {
            assert_eq!(job.worker.url(), encoder.url());
            assert_eq!(
                (
                    rendezvous.bootstrap_host.as_str(),
                    rendezvous.bootstrap_port
                ),
                ("10.0.0.9", 8998)
            );
        }
        EncodeTarget::Grpc => panic!("a gRPC target"),
    }
    let PreparedEncodeItem::TokenSpeed {
        item: Some(item),
        shm_enabled,
        ..
    } = &job.item
    else {
        panic!("an item")
    };
    assert!(!*shm_enabled, "inline on the ZMQ lane");
    assert!(matches!(
        item.encoder_input.storage,
        TokenSpeedTensorStorage::Inline(_)
    ));

    let (sent, frames) = tokio::join!(
        job.dispatch(CountAtSend::default()),
        encoder_rank.recv_request()
    );
    sent.expect("the frame left on the server's connection");
    let frames = frames.unwrap();
    assert_eq!(
        TokenSpeedRequestType::from_frame(frames[0].as_ref()),
        Some(TokenSpeedRequestType::Encode)
    );
    assert!(
        frames[1].windows(8).any(|window| window == b"10.0.0.9"),
        "the rendezvous rides the frame"
    );
}

#[tokio::test]
async fn an_encode_call_ends_with_its_request() {
    use std::{collections::HashMap, time::Duration};

    use tokenspeed_encoder::token_speed_encoder_server::{
        TokenSpeedEncoder, TokenSpeedEncoderServer,
    };
    use tokio::sync::{mpsc, oneshot};
    use tonic::transport::Server;

    use crate::routers::grpc::{
        common::stages::request_execution::launch_encode_dispatch,
        proto_wrapper::{TokenSpeedModality, TokenSpeedTensor},
        test_engine::serve_on_loopback,
    };

    struct Encoder {
        calls: mpsc::UnboundedSender<oneshot::Receiver<()>>,
    }

    #[tonic::async_trait]
    impl TokenSpeedEncoder for Encoder {
        async fn encode(
            &self,
            _request: tonic::Request<tokenspeed_encoder::EncodeRequest>,
        ) -> std::result::Result<tonic::Response<tokenspeed_encoder::EncodeResponse>, tonic::Status>
        {
            let (_held, dropped) = oneshot::channel();
            let _ = self.calls.send(dropped);
            std::future::pending().await
        }
    }

    let (calls, mut held) = mpsc::unbounded_channel();
    let service = TokenSpeedEncoderServer::new(Encoder { calls });
    let (address, _server) = serve_on_loopback(Server::builder().add_service(service)).await;
    let item = TokenSpeedMultimodalItem {
        modality: TokenSpeedModality::Image,
        encoder_input: TokenSpeedTensor::inline(vec![0u8; 4], vec![1], "float32".to_string()),
        model_specific_tensors: HashMap::new(),
        placeholder_token_id: None,
        mm_placeholders: Vec::new(),
        content_hash: Vec::new(),
    };
    let worker: Arc<dyn Worker> =
        Arc::new(BasicWorkerBuilder::new(format!("http://{address}")).build());
    let watch = launch_encode_dispatch(
        EncodeDispatchPlan::new(vec![PreparedEncodeJob {
            item: PreparedEncodeItem::tokenspeed(item, false, 0),
            target: EncodeTarget::Grpc,
            worker: Arc::clone(&worker),
            bootstrap_room: 42,
        }]),
        CountAtSend::default(),
    );
    let mut dropped = tokio::time::timeout(Duration::from_secs(5), held.recv())
        .await
        .expect("the encode send never reached the encoder")
        .expect("the encoder holds the call");
    assert_eq!(worker.load(), 1, "a call in flight counts in the load");

    assert!(
        tokio::time::timeout(Duration::from_millis(200), &mut dropped)
            .await
            .is_err(),
        "the call was dropped while its request still held the watch"
    );

    drop(watch);
    tokio::time::timeout(Duration::from_secs(5), dropped)
        .await
        .expect("the encoder still holds the call of a request that is over")
        .expect_err("a held call is dropped, never released");
    assert_eq!(worker.load(), 0, "the load goes with the call");
}

#[tokio::test]
async fn a_failed_encode_send_names_its_worker_masked() {
    use tokenspeed_encoder::token_speed_encoder_server::{
        TokenSpeedEncoder, TokenSpeedEncoderServer,
    };
    use tonic::transport::Server;

    use crate::routers::grpc::test_engine::serve_on_loopback;

    struct Encoder {
        fails: bool,
    }

    #[tonic::async_trait]
    impl TokenSpeedEncoder for Encoder {
        async fn encode(
            &self,
            _request: tonic::Request<tokenspeed_encoder::EncodeRequest>,
        ) -> std::result::Result<tonic::Response<tokenspeed_encoder::EncodeResponse>, tonic::Status>
        {
            if self.fails {
                return Err(tonic::Status::internal("bad value: my private prompt"));
            }
            Ok(tonic::Response::new(tokenspeed_encoder::EncodeResponse {
                accepted: false,
            }))
        }
    }

    let serving = |fails| async move {
        let service = TokenSpeedEncoderServer::new(Encoder { fails });
        let (address, _server) = serve_on_loopback(Server::builder().add_service(service)).await;
        address.port()
    };
    let (failing, declining) = (serving(true).await, serving(false).await);
    let refusing = 1;
    let with_secrets = |port: u16| format!("http://user:s3cret@127.0.0.1:{port}/?token=s3cret");
    let worker = |port, mode| {
        BasicWorkerBuilder::new(with_secrets(port))
            .connection_mode(mode)
            .runtime_type(RuntimeType::TokenSpeed)
            .build()
    };
    let request = tokenspeed_encoder::EncodeRequest::default;
    let rendezvous = EncodeRendezvous {
        bootstrap_host: "10.0.0.9".to_string(),
        bootstrap_port: 8998,
    };

    let mut failures = Vec::new();
    for (what, port) in [
        ("a refused connection", refusing),
        ("a failed call", failing),
        ("a declined request", declining),
    ] {
        let sent = send_tokenspeed_encode_rpc(
            &with_secrets(port),
            EngineDial::default(),
            request(),
            CountAtSend::default(),
        )
        .await;
        failures.push((what, port, sent.expect_err(what)));
    }
    for (what, port, mode) in [
        ("a worker out of reach", refusing, ConnectionMode::Grpc),
        (
            "a worker without a backend connection",
            refusing,
            ConnectionMode::Http,
        ),
        ("a worker off the ZMQ lane", declining, ConnectionMode::Grpc),
    ] {
        let sent = send_tokenspeed_encode_frame(
            &worker(port, mode),
            &rendezvous,
            request(),
            CountAtSend::default(),
        )
        .await;
        failures.push((what, port, sent.expect_err(what)));
    }
    let unmasked: Vec<_> = failures
        .iter()
        .filter(|(_, port, failure)| {
            let logged = failure.logged();
            logged.contains("my private prompt")
                || [failure.to_string(), logged].iter().any(|text| {
                    text.contains("s3cret")
                        || !text.contains(&format!("http://***@127.0.0.1:{port}"))
                })
        })
        .collect();
    assert!(
        unmasked.is_empty(),
        "encode failures that do not name their worker masked: {unmasked:#?}"
    );
}

fn grpc_encode_item() -> PreparedEncodeItem {
    use std::collections::HashMap;

    use crate::routers::grpc::proto_wrapper::{TokenSpeedModality, TokenSpeedTensor};

    let image = TokenSpeedMultimodalItem {
        modality: TokenSpeedModality::Image,
        encoder_input: TokenSpeedTensor::inline(vec![0; 4], vec![1], "float32".to_string()),
        model_specific_tensors: HashMap::new(),
        placeholder_token_id: None,
        mm_placeholders: vec![(4, 2)],
        content_hash: vec![7; 32],
    };
    PreparedEncodeItem::tokenspeed(image, false, 0)
}

#[tokio::test]
async fn an_encode_call_sends_the_workers_api_key() {
    use mock_worker::overrides::for_port;
    use smg_grpc_client::{
        channel::credential_refusal, tokenspeed_encoder::TokenSpeedEncoderClient,
    };

    use crate::routers::grpc::test_engine::mock_encoder_asking;

    const KEY: &str = "made-up-key";
    let (http_url, engine) = mock_encoder_asking(KEY).await;
    let address = http_url.parse::<http::Uri>().expect("mock URL");
    let encoder = for_port(address.port_u16().expect("mock port"));
    let url = http_url.replacen("http://", "grpc://", 1);
    let ambiguous = BasicWorkerBuilder::new(&http_url)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::TokenSpeed)
        .api_key(KEY)
        .build();
    let refusal = grpc_encode_item()
        .dispatch(&ambiguous, EncodeTarget::Grpc, 42, CountAtSend::default())
        .await
        .expect_err("the key needs an explicit grpc:// URL")
        .to_string();
    assert!(refusal.contains("explicit grpc:// URL"), "{refusal}");
    assert_eq!(encoder.key_refusals(), 0);
    let message = credential_refusal(tonic::Code::Unauthenticated).expect("redacted refusal");
    // The rows share one cached endpoint in order, so a refused row after a keyed one shows no
    // registration inherits a previous one's key.
    for (rank, key, accepted) in [
        (None, Some(KEY), true),
        (Some(0), Some(KEY), true),
        (Some(1), None, false),
        (None, None, false),
        (Some(1), Some(KEY), true),
        (Some(0), Some("wrong"), false),
        (None, Some(KEY), true),
        (None, Some(""), false),
    ] {
        let mut builder = BasicWorkerBuilder::new(&url)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed);
        if let Some(rank) = rank {
            builder = builder.dp_config(rank, 2);
        }
        if let Some(key) = key {
            builder = builder.api_key(key);
        }
        let before = encoder.key_refusals();
        let sent = grpc_encode_item()
            .dispatch(
                &builder.build(),
                EncodeTarget::Grpc,
                42,
                CountAtSend::default(),
            )
            .await;
        if accepted {
            sent.expect("the keyed encode call is accepted");
            assert_eq!(encoder.key_refusals(), before);
        } else {
            assert_eq!(encoder.key_refusals(), before + 1);
            let error = sent.expect_err("the encoder refused the call").to_string();
            assert_eq!(error, format!("encode RPC to {url} failed: {message}"));
        }
    }
    TokenSpeedEncoderClient::forget_cached(&url);
    engine.abort();
}

#[tokio::test]
async fn a_queued_encode_rechecks_its_own_pool_before_sending() {
    use std::collections::{HashMap, HashSet};

    use smg_grpc_client::tokenspeed_encoder::TokenSpeedEncoderClient;
    use smg_worker::{
        connection::backend_tls::{PoolBackendTlsRegistry, PoolTlsPolicyGuard},
        inference_pool::InferencePoolKey,
    };

    use crate::routers::grpc::test_engine::mock_encoder_asking;

    const KEY: &str = "made-up-key";
    let (url, engine) = mock_encoder_asking(KEY).await;
    let url = url.replacen("http://", "grpc://", 1);
    let pool = InferencePoolKey::new("ml", "encoders").expect("a pool");
    TokenSpeedEncoderClient::forget_cached(&url);
    // A cache hit must bind the caller's policy even when the pool was created without one.
    for (seed_unguarded, revoke) in [(false, true), (false, false), (true, true)] {
        if seed_unguarded {
            TokenSpeedEncoderClient::forget_cached(&url);
            let dial = EngineDial::for_key(Some(KEY));
            TokenSpeedEncoderClient::connect_cached_with(&url, &dial)
                .await
                .expect("an unused pool");
        }
        let registry = Arc::new(PoolBackendTlsRegistry::new());
        registry.replace_snapshot(HashMap::new(), HashSet::from([pool.clone()]));
        let guard = PoolTlsPolicyGuard::plaintext(Arc::clone(&registry), pool.clone());
        let worker = BasicWorkerBuilder::new(&url)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .api_key(KEY)
            .http_client_policy_guard(guard)
            .build();
        let send =
            grpc_encode_item().dispatch(&worker, EncodeTarget::Grpc, 42, CountAtSend::default());
        tokio::pin!(send);
        if revoke {
            assert!(futures::poll!(&mut send).is_pending());
            registry.replace(HashMap::new());
            let error = send
                .await
                .expect_err("the queued encode was sent")
                .to_string();
            assert!(error.contains(STALE_POOL_TLS_POLICY), "{error}");
        } else {
            send.await.expect("this pool allows plaintext");
        }
    }
    TokenSpeedEncoderClient::forget_cached(&url);
    engine.abort();
}

#[tokio::test]
async fn an_encode_call_is_not_sent_once_the_pool_revokes_plaintext() {
    use smg_worker::{
        connection::backend_tls::{PoolBackendTlsRegistry, PoolTlsPolicyGuard},
        inference_pool::InferencePoolKey,
    };

    use crate::routers::grpc::test_engine::mock_encoder_asking;

    const KEY: &str = "made-up-key";
    let (url, engine) = mock_encoder_asking(KEY).await;
    let url = url.replacen("http://", "grpc://", 1);
    // A registry whose snapshot names no pool allows the pool no plaintext.
    let registry = Arc::new(PoolBackendTlsRegistry::new());
    let pool = InferencePoolKey::new("ml", "encoders").expect("a pool key");
    let worker = BasicWorkerBuilder::new(&url)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::TokenSpeed)
        .api_key(KEY)
        .http_client_policy_guard(PoolTlsPolicyGuard::plaintext(registry, pool))
        .build();
    let sent = grpc_encode_item()
        .dispatch(&worker, EncodeTarget::Grpc, 42, CountAtSend::default())
        .await;
    let refused = sent.map_err(|failure| failure.to_string());
    assert_eq!(refused, Err(STALE_POOL_TLS_POLICY.to_string()));
    engine.abort();
}

#[tokio::test]
async fn encode_sends_that_meet_a_new_endpoint_together_share_its_pool() {
    use std::time::Duration;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback listener");
    let endpoint = format!("http://{}", listener.local_addr().expect("its address"));
    let sends = futures::future::join_all((0..32).map(|_| {
        tokio::time::timeout(
            Duration::from_millis(200),
            send_tokenspeed_encode_rpc(
                &endpoint,
                EngineDial::default(),
                tokenspeed_encoder::EncodeRequest::default(),
                CountAtSend::default(),
            ),
        )
    }));
    // Every dialled connection is held open, because one the peer closed would be dialled again.
    let dialled = async {
        let mut held = Vec::new();
        while let Ok(Ok((socket, _))) =
            tokio::time::timeout(Duration::from_millis(400), listener.accept()).await
        {
            held.push(socket);
        }
        held.len()
    };
    let (_, dialled) = tokio::join!(sends, dialled);
    assert_eq!(dialled, 4);
}

#[cfg(target_os = "linux")]
mod shm_lifecycle {
    use std::collections::HashMap;

    use smg_grpc_client::common_proto::ShmHandle;

    use super::*;
    use crate::routers::grpc::{
        context::{EncodeOutputs, ProcessingState},
        proto_wrapper::{
            mm_shm_dev_writable, write_tokenspeed_shm_with, TokenSpeedModality, TokenSpeedTensor,
        },
    };

    fn shm_path(name: &str) -> std::path::PathBuf {
        std::path::PathBuf::from("/dev/shm").join(name)
    }

    fn tokenspeed_item_backed_by_shm() -> (PreparedEncodeItem, std::path::PathBuf) {
        let payload = vec![7u8; 4096];
        let handle: ShmHandle = write_tokenspeed_shm_with(payload.len(), |out| {
            out.copy_from_slice(&payload);
            Ok(())
        })
        .expect("write /dev/shm segment");
        let path = shm_path(&handle.name);
        assert!(path.exists(), "SHM segment must exist after creation");

        let item = TokenSpeedMultimodalItem {
            modality: TokenSpeedModality::Image,
            encoder_input: TokenSpeedTensor::shm(handle, vec![1, 4096], "float32".to_string()),
            model_specific_tensors: HashMap::new(),
            placeholder_token_id: None,
            mm_placeholders: Vec::new(),
            content_hash: vec![1, 2, 3],
        };
        (
            PreparedEncodeItem::tokenspeed(
                item, /*shm_enabled=*/ true, /*shm_min_bytes=*/ 0,
            ),
            path,
        )
    }

    #[test]
    fn dropping_state_before_dispatch_reclaims_encode_shm() {
        if !mm_shm_dev_writable() {
            return;
        }

        let (item, path) = tokenspeed_item_backed_by_shm();
        let dispatch = EncodeDispatchPlan::new(vec![PreparedEncodeJob {
            item,
            target: EncodeTarget::Grpc,
            worker: Arc::new(BasicWorkerBuilder::new("http://encode-worker:9000").build()),
            bootstrap_room: 42,
        }]);
        assert!(!dispatch.is_empty());

        let state = ProcessingState {
            encode_outputs: Some(EncodeOutputs::Rendezvous {
                bootstrap_info: Vec::new(),
                dispatch,
            }),
            ..ProcessingState::default()
        };

        assert!(
            path.exists(),
            "SHM segment must stay live until the owning state drops"
        );

        drop(state);

        assert!(
            !path.exists(),
            "dropping the owning state before dispatch must unlink the encode SHM segment"
        );
    }

    #[tokio::test]
    async fn dispatch_reclaims_shm_via_send_path_guard() {
        if !mm_shm_dev_writable() {
            return;
        }

        let (item, path) = tokenspeed_item_backed_by_shm();

        let worker = BasicWorkerBuilder::new("http://127.0.0.1:1").build();
        let _ = item
            .dispatch(&worker, EncodeTarget::Grpc, 7, CountAtSend::default())
            .await;

        assert!(
            !path.exists(),
            "dispatch must reclaim the encode SHM segment (no leak, no double-unlink)"
        );
    }
}

/// PREPARED_INPUT_TIMEOUT must stay at or under 120 seconds, the span Grand Central's
/// `tracking::lease::REMEMBERED_FOR` remembers a late lease; raise the two together.
#[test]
fn a_prepared_inputs_budget_stays_inside_the_span_a_controller_remembers_a_late_lease() {
    assert!(
        PREPARED_INPUT_TIMEOUT <= Duration::from_secs(120),
        "raise Grand Central's `tracking::lease::REMEMBERED_FOR` with this budget"
    );
}

mod prepared_input_plan {
    use axum::http::StatusCode;
    use openai_protocol::worker::WorkerStatus;
    use prost::Message;
    use smg_grpc_client::common_proto as common;
    use smg_worker::{
        identity::basic::{ConnectionMode, RuntimeType},
        test_support::no_health_check,
    };

    use super::super::*;
    use crate::{
        config::types::PdPairingMode,
        routers::{
            common::snapshot::WorkerRegistry,
            error::extract_error_code_from_response,
            grpc::{backend_client::BasicWorkerBuilder, context::EncodeWorkerAssignment},
        },
        server::health::prepared_pipeline_ready as pipeline_ready,
    };

    fn worker_with_contract(
        role: &str,
        runtime: RuntimeType,
        update: impl FnOnce(&mut proto::Capabilities),
    ) -> Arc<dyn Worker> {
        let worker_type = match role {
            _ if role.starts_with("encoder") => WorkerType::Encode,
            "prefill" => WorkerType::Prefill,
            _ => WorkerType::Decode,
        };
        let mut cap = test_capability(worker_type, 1);
        cap.bootstrap_host = "10.0.0.8".into();
        cap.bootstrap_port = 8998;
        cap.receive_endpoint = "10.0.0.9:5000".into();
        cap.ready = true;
        update(&mut cap);
        Arc::new(
            BasicWorkerBuilder::new(format!("grpc://{role}.service:30000"))
                .runtime_type(runtime)
                .connection_mode(ConnectionMode::Grpc)
                .worker_type(worker_type)
                .health_config(no_health_check())
                .label(
                    prepared_input::CAPABILITY_LABEL,
                    serde_json::to_string(&cap).unwrap(),
                )
                .build(),
        )
    }

    fn ready_workers(make: impl Fn(&str) -> Arc<dyn Worker>) -> [Arc<dyn Worker>; 3] {
        let registry = WorkerRegistry::new();
        ["encoder", "prefill", "decode"].map(|role| {
            let worker = make(role);
            let id = registry.register(Arc::clone(&worker)).unwrap();
            registry.transition_status(&id, WorkerStatus::Ready);
            worker
        })
    }

    fn selection([encoder, prefill, decode]: [Arc<dyn Worker>; 3]) -> WorkerSelection {
        WorkerSelection::Disaggregated {
            encode_assignments: Some(vec![EncodeWorkerAssignment {
                item_index: 0,
                worker: encoder,
            }]),
            prefill,
            decode: decode.into(),
            runtime_type: RuntimeType::Sglang,
        }
    }

    fn base_gen_request() -> sglang_proto::GenerateRequest {
        sglang_proto::GenerateRequest {
            request_id: "client".into(),
            disaggregated_params: Some(sglang_proto::DisaggregatedParams {
                bootstrap_host: "prefill.service".into(),
                bootstrap_port: 8998,
                bootstrap_room: 17,
            }),
            ..Default::default()
        }
    }

    fn prepared() -> PreparedInputPlan {
        PreparedInputPlan {
            refs: vllm::MediaRefs {
                items: vec![vllm::MediaRef {
                    modality: common::Modality::Image as i32,
                    url: "data:image/png;base64,AAAA".into(),
                    ..Default::default()
                }],
            },
            details: vec![None],
            digests: vec![vec![1; 32]],
            deadline: Instant::now() + Duration::from_secs(30),
            request_deadline: None,
        }
    }

    #[test]
    fn prepared_input_keeps_openai_detail_and_rejects_unsupported_item_hints() {
        let context = |image_url| {
            let request = serde_json::from_value(serde_json::json!({
                "model": "test-model",
                "messages": [{
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": image_url}]
                }]
            }))
            .unwrap();
            RequestContext::for_chat(
                Arc::new(request),
                None,
                "test-model".into(),
                test_components(),
            )
        };
        let url = "data:image/png;base64,AAAA";
        let detailed = context(serde_json::json!({"url": url, "detail": "low"}));
        let prepared = plan_prepared_input(&detailed).unwrap().unwrap();
        assert_eq!(prepared.details, [Some(ImageDetail::Low)]);
        assert_eq!(prepared.hashes().len(), 1);

        let hinted = context(serde_json::json!({"url": url, "max_long_side_pixel": 504}));
        assert!(matches!(
            plan_prepared_input(&hinted),
            Err(PreparedInputError::MediaRefs(MmRefsError::HintUnsupported))
        ));
    }

    #[test]
    fn pipeline_ready_and_build_enforce_contract_and_pairing_compatibility() {
        let ok = ready_workers(|role| worker_with_contract(role, RuntimeType::Sglang, |_| {}));
        assert!(pipeline_ready(&ok, PdPairingMode::Lenient, false));
        assert!(pipeline_ready(&ok, PdPairingMode::Off, false));

        let overloaded_registry = WorkerRegistry::new();
        for w in &ok {
            overloaded_registry.register(Arc::clone(w)).unwrap();
        }
        overloaded_registry.set_worker_overloaded(&ok[0], true);
        assert!(pipeline_ready(&ok, PdPairingMode::Lenient, false));
        assert!(!pipeline_ready(&ok, PdPairingMode::Lenient, true));

        let mismatched_kv = ready_workers(|role| {
            worker_with_contract(role, RuntimeType::Sglang, |cap| {
                if role == "decode" {
                    cap.kv_backend = "nixl".into();
                }
            })
        });
        assert!(!pipeline_ready(&mismatched_kv, PdPairingMode::Off, false));
        assert_eq!(
            prepared()
                .job(&mut base_gen_request(), &selection(mismatched_kv))
                .err()
                .unwrap()
                .code(),
            tonic::Code::FailedPrecondition
        );

        let mismatched_embedding = ready_workers(|role| {
            worker_with_contract(role, RuntimeType::Sglang, |cap| {
                if role == "prefill" {
                    cap.embedding_backend = "zmq_to_scheduler".into();
                }
            })
        });
        assert!(!pipeline_ready(
            &mismatched_embedding,
            PdPairingMode::Lenient,
            false
        ));
    }

    #[test]
    fn native_encode_holds_encoder_load_guard_until_dropped() {
        let triplet = ready_workers(|role| worker_with_contract(role, RuntimeType::Sglang, |_| {}));
        let encoder = Arc::clone(&triplet[0]);
        assert_eq!(encoder.load(), 0);
        let plan = prepared()
            .job(&mut base_gen_request(), &selection(triplet))
            .unwrap();
        assert_eq!(encoder.load(), 1);
        drop(plan);
        assert_eq!(encoder.load(), 0);
    }

    const IMAGE: common::Modality = common::Modality::Image;
    const VIDEO: common::Modality = common::Modality::Video;

    fn prepared_over(media: &[(common::Modality, &str, Option<ImageDetail>)]) -> PreparedInputPlan {
        PreparedInputPlan {
            refs: vllm::MediaRefs {
                items: media
                    .iter()
                    .map(|(modality, url, _)| vllm::MediaRef {
                        modality: *modality as i32,
                        url: (*url).into(),
                        ..Default::default()
                    })
                    .collect(),
            },
            details: media.iter().map(|(_, _, detail)| *detail).collect(),
            digests: vec![vec![1; 32]],
            deadline: Instant::now() + Duration::from_secs(30),
            request_deadline: None,
        }
    }

    fn assert_wire_bytes(
        media: &[(common::Modality, &str, Option<ImageDetail>)],
        control: &[u8],
        parts: &[&[u8]],
    ) {
        let workers = selection(ready_workers(|role| {
            worker_with_contract(role, RuntimeType::Sglang, |_| {})
        }));
        let mut request = base_gen_request();
        request.mm_inputs = Some(Box::default());
        request.extra_mm_inputs = vec![sglang_proto::MultimodalInputs::default()];
        let mut plan = prepared_over(media);
        let original = plan.deadline;
        plan.limit_deadline(RequestDeadline::after(Duration::from_secs(600)));
        assert_eq!(plan.deadline, original);
        assert!(plan.request_deadline.is_none());
        let limit = RequestDeadline::after(Duration::from_secs(5));
        plan.limit_deadline(limit);
        let job = plan.job(&mut request, &workers).unwrap();
        assert_eq!(job.deadline(), limit.at());
        assert_eq!(request.request_id, "client");
        assert!(request.mm_inputs.is_none() && request.extra_mm_inputs.is_empty());

        let mut built = proto::PrefillStart::decode(request.prepared_control.as_slice()).unwrap();
        assert!((1..=5_000).contains(&built.timeout_ms));
        assert_eq!(job.timeout.as_millis() as u64, built.timeout_ms);
        built.timeout_ms = 1_500;
        let binding = built.binding.as_mut().unwrap();
        let attempt = binding.prefill_rid.strip_suffix("-p").unwrap().to_owned();
        assert_eq!(binding.decode_rid, format!("{attempt}-d"));
        binding.prefill_rid = "attempt-p".into();
        binding.decode_rid = "attempt-d".into();
        assert_eq!(built.encode_to_vec(), control);

        let sent: Vec<Vec<u8>> = job
            .parts
            .iter()
            .map(|part| {
                let mut part = part.request.clone();
                part.req_id = part.req_id.replacen(&attempt, "attempt", 1);
                part.encode_to_vec()
            })
            .collect();
        assert_eq!(sent, parts);
    }

    #[test]
    fn a_job_over_several_encoders_sends_each_part_to_the_encoder_of_its_place() {
        let registry = WorkerRegistry::new();
        let ready = |role: &str, endpoint: &str| {
            let worker = worker_with_contract(role, RuntimeType::Sglang, |cap| {
                cap.receive_endpoint = endpoint.into();
            });
            let id = registry.register(Arc::clone(&worker)).unwrap();
            registry.transition_status(&id, WorkerStatus::Ready);
            worker
        };
        let first = ready("encoder-a", "10.0.0.9:5000");
        let second = ready("encoder-b", "10.0.0.10:5000");
        let third = ready("encoder-c", "10.0.0.11:5000");
        let encode_assignments = [&first, &second, &first, &third, &second]
            .into_iter()
            .enumerate()
            .map(|(item_index, worker)| EncodeWorkerAssignment {
                item_index,
                worker: Arc::clone(worker),
            })
            .collect();
        let workers = WorkerSelection::Disaggregated {
            encode_assignments: Some(encode_assignments),
            prefill: ready("prefill", "10.0.0.9:5000"),
            decode: ready("decode", "10.0.0.9:5000").into(),
            runtime_type: RuntimeType::Sglang,
        };

        let mut request = base_gen_request();
        let job = prepared_over(&[
            (IMAGE, "a", None),
            (IMAGE, "b", None),
            (VIDEO, "v", None),
            (IMAGE, "c", None),
            (IMAGE, "d", None),
        ])
        .job(&mut request, &workers)
        .unwrap();

        let sent: Vec<(&str, &str, Vec<&str>)> = job
            .parts
            .iter()
            .map(|part| {
                (
                    part.worker.url(),
                    part.request.modality.as_str(),
                    part.request.mm_items.iter().map(String::as_str).collect(),
                )
            })
            .collect();
        assert_eq!(
            sent,
            [
                (first.url(), "image", vec!["a", "b"]),
                (second.url(), "image", vec!["c"]),
                (third.url(), "image", vec!["d"]),
                (first.url(), "video", vec!["v"]),
            ]
        );
        let control = proto::PrefillStart::decode(request.prepared_control.as_slice()).unwrap();
        assert_eq!(
            control.encoder_receive_endpoints,
            ["10.0.0.9:5000", "10.0.0.10:5000", "10.0.0.11:5000"]
        );
        assert_eq!(control.encoder_image_counts, [2, 1, 1]);
        assert_eq!(control.encoder_video_counts, [1, 0, 0]);

        assert_eq!([first.load(), second.load(), third.load()], [2, 1, 1]);
        drop(job);
        assert_eq!([first.load(), second.load(), third.load()], [0, 0, 0]);
    }

    #[test]
    fn a_job_takes_each_encoder_once_in_the_order_of_its_first_selection() {
        let registry = WorkerRegistry::new();
        let ready = |role: &str, endpoint: &str| {
            let worker = worker_with_contract(role, RuntimeType::Sglang, |cap| {
                cap.receive_endpoint = endpoint.into();
            });
            let id = registry.register(Arc::clone(&worker)).unwrap();
            registry.transition_status(&id, WorkerStatus::Ready);
            worker
        };
        let a = ready("encoder-a", "10.0.0.9:5000");
        let b = ready("encoder-b", "10.0.0.10:5000");
        let c = ready("encoder-c", "10.0.0.11:5000");
        let encode_assignments = [&c, &a, &c, &b, &a]
            .into_iter()
            .enumerate()
            .map(|(item_index, worker)| EncodeWorkerAssignment {
                item_index,
                worker: Arc::clone(worker),
            })
            .collect();
        let workers = WorkerSelection::Disaggregated {
            encode_assignments: Some(encode_assignments),
            prefill: ready("prefill", "10.0.0.9:5000"),
            decode: ready("decode", "10.0.0.9:5000").into(),
            runtime_type: RuntimeType::Sglang,
        };

        let mut request = base_gen_request();
        let job = prepared_over(&[
            (IMAGE, "p", None),
            (IMAGE, "q", None),
            (IMAGE, "r", None),
            (IMAGE, "s", None),
            (IMAGE, "t", None),
        ])
        .job(&mut request, &workers)
        .unwrap();

        let control = proto::PrefillStart::decode(request.prepared_control.as_slice()).unwrap();
        assert_eq!(
            control.encoder_receive_endpoints,
            ["10.0.0.11:5000", "10.0.0.9:5000", "10.0.0.10:5000"]
        );
        let sent: Vec<(&str, Vec<&str>)> = job
            .parts
            .iter()
            .map(|part| {
                (
                    part.worker.url(),
                    part.request.mm_items.iter().map(String::as_str).collect(),
                )
            })
            .collect();
        assert_eq!(
            sent,
            [
                (c.url(), vec!["p", "q"]),
                (a.url(), vec!["r", "s"]),
                (b.url(), vec!["t"]),
            ]
        );
    }

    #[test]
    fn prepared_job_encoders_exclude_selected_encoders_that_received_no_parts() {
        let registry = WorkerRegistry::new();
        let ready = |role: &str, endpoint: &str| {
            let worker = worker_with_contract(role, RuntimeType::Sglang, |cap| {
                cap.receive_endpoint = endpoint.into();
            });
            let id = registry.register(Arc::clone(&worker)).unwrap();
            registry.transition_status(&id, WorkerStatus::Ready);
            worker
        };
        let a = ready("encoder-a", "10.0.0.9:5000");
        let b = ready("encoder-b", "10.0.0.10:5000");
        let c = ready("encoder-c", "10.0.0.11:5000");
        let encode_assignments = [&a, &b, &c]
            .into_iter()
            .enumerate()
            .map(|(item_index, worker)| EncodeWorkerAssignment {
                item_index,
                worker: Arc::clone(worker),
            })
            .collect();
        let workers = WorkerSelection::Disaggregated {
            encode_assignments: Some(encode_assignments),
            prefill: ready("prefill", "10.0.0.9:5000"),
            decode: ready("decode", "10.0.0.9:5000").into(),
            runtime_type: RuntimeType::Sglang,
        };

        let mut request = base_gen_request();
        let job = prepared_over(&[
            (IMAGE, "https://example.test/img.png", None),
            (VIDEO, "https://example.test/v1.mp4", None),
            (VIDEO, "https://example.test/v2.mp4", None),
        ])
        .job(&mut request, &workers)
        .unwrap();

        let dispatched = job.encoders();
        assert_eq!(
            dispatched.iter().map(|w| w.url()).collect::<Vec<_>>(),
            vec![a.url(), b.url()],
            "unused encoder c received no part and must not be tracked as cold/warmed"
        );
    }

    #[test]
    fn prepared_job_negotiates_compact_layout_only_when_both_prefill_and_decode_support_it() {
        use prost::Message;
        use smg_grpc_client::sglang_managed::{proto as epd, LAYOUT, LAYOUT_COMPACT};

        for (p_compact, d_compact, expected_layout) in [
            (false, false, LAYOUT),
            (true, false, LAYOUT),
            (false, true, LAYOUT),
            (true, true, LAYOUT_COMPACT),
        ] {
            let registry = WorkerRegistry::new();
            let ready = |role: &str, compact: bool| {
                let worker = worker_with_contract(role, RuntimeType::Sglang, |cap| {
                    cap.receive_endpoint = "10.0.0.9:5000".into();
                    if compact {
                        cap.supported_layouts = vec![LAYOUT.into(), LAYOUT_COMPACT.into()];
                    }
                });
                let id = registry.register(Arc::clone(&worker)).unwrap();
                registry.transition_status(&id, WorkerStatus::Ready);
                worker
            };
            let enc = ready("encoder", false);
            let workers = WorkerSelection::Disaggregated {
                encode_assignments: Some(vec![EncodeWorkerAssignment {
                    item_index: 0,
                    worker: enc,
                }]),
                prefill: ready("prefill", p_compact),
                decode: ready("decode", d_compact).into(),
                runtime_type: RuntimeType::Sglang,
            };

            let mut request = base_gen_request();
            prepared_over(&[(IMAGE, "https://example.test/img.png", None)])
                .job(&mut request, &workers)
                .expect("mixed and matched compact layouts must both negotiate cleanly");
            let control = epd::PrefillStart::decode(request.prepared_control.as_slice()).unwrap();
            assert_eq!(
                control.binding.unwrap().layout_contract,
                expected_layout,
                "p_compact={p_compact}, d_compact={d_compact}"
            );
        }
    }

    #[test]
    fn build_writes_the_control_and_the_encode_parts_to_the_byte() {
        const A: &str = "https://example.test/a.png";
        const C: &str = "https://example.test/c.png";
        const D: &str = "data:image/png;base64,AAAA";
        const V: &str = "https://example.test/v.mp4";
        assert_wire_bytes(
            &[
                (IMAGE, A, Some(ImageDetail::Low)),
                (VIDEO, V, None),
                (IMAGE, D, Some(ImageDetail::Auto)),
                (IMAGE, C, None),
            ],
            b"\x08\x01\x10\xdc\x0b\x1a\x5c\x0a\x09attempt-p\x12\x09attempt-d\x1a\x16\x0a\x0fprefill.service\x10\xa6F\x18\x11\x22\x19sglang_native_manifest_v1*\x08qwen3-vl2\x07weights\x22\x0d10.0.0.9:5000(\x030\x01",
            &[
                b"\x0a\x1ahttps://example.test/a.png\x0a\x1adata:image/png;base64,AAAA\x0a\x1ahttps://example.test/c.png\x12\x16attempt-p_local_part_0\x18\x02*\x0810.0.0.8:\x05\x0a\x03low:\x06\x0a\x04auto:\x00B\x05image",
                b"\x0a\x1ahttps://example.test/v.mp4\x12\x16attempt-p_local_part_1\x18\x02 \x01*\x0810.0.0.8B\x05video",
            ],
        );
        assert_wire_bytes(
            &[(IMAGE, D, Some(ImageDetail::Auto)), (IMAGE, C, None)],
            b"\x08\x01\x10\xdc\x0b\x1a\x5c\x0a\x09attempt-p\x12\x09attempt-d\x1a\x16\x0a\x0fprefill.service\x10\xa6F\x18\x11\x22\x19sglang_native_manifest_v1*\x08qwen3-vl2\x07weights\x22\x0d10.0.0.9:5000(\x02",
            &[
                b"\x0a\x1adata:image/png;base64,AAAA\x0a\x1ahttps://example.test/c.png\x12\x16attempt-p_local_part_0\x18\x01*\x0810.0.0.8B\x05image",
            ],
        );
        assert_wire_bytes(
            &[(VIDEO, V, None)],
            b"\x08\x01\x10\xdc\x0b\x1a\x5c\x0a\x09attempt-p\x12\x09attempt-d\x1a\x16\x0a\x0fprefill.service\x10\xa6F\x18\x11\x22\x19sglang_native_manifest_v1*\x08qwen3-vl2\x07weights\x22\x0d10.0.0.9:50000\x01",
            &[
                b"\x0a\x1ahttps://example.test/v.mp4\x12\x16attempt-p_local_part_0\x18\x01*\x0810.0.0.8B\x05video",
            ],
        );
    }

    #[tokio::test]
    async fn dispatch_to_an_encoder_without_a_connection_says_so() {
        let encoder: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://encoder.service:30000")
                .worker_type(WorkerType::Encode)
                .health_config(no_health_check())
                .build(),
        );
        let job = PreparedInputJob {
            parts: vec![PreparedInputPart {
                worker: Arc::clone(&encoder),
                request: EncodeRequest::default(),
                _load_guard: WorkerLoadGuard::with_key(encoder, None),
            }],
            timeout: Duration::from_secs(1),
            deadline: tokio::time::Instant::now() + Duration::from_secs(1),
        };
        assert_eq!(
            job.dispatch(CountAtSend::default(), Charges::default())
                .await
                .unwrap_err()
                .to_string(),
            "encoder connection unavailable"
        );
    }

    fn prepare_chat_json(
        value: serde_json::Value,
    ) -> Result<Option<PreparedInputPlan>, PreparedInputError> {
        let req = Arc::new(serde_json::from_value(value).unwrap());
        let ctx = RequestContext::for_chat(req, None, "qwen3-vl".into(), test_components());
        plan_prepared_input(&ctx)
    }

    fn prepare_messages_json(
        value: serde_json::Value,
    ) -> Result<Option<PreparedInputPlan>, PreparedInputError> {
        let req = Arc::new(serde_json::from_value(value).unwrap());
        let ctx = RequestContext::for_messages_carrying_its_tools(
            req,
            None,
            "qwen3-vl".into(),
            test_components(),
        );
        plan_prepared_input(&ctx)
    }

    #[test]
    fn prepare_supports_detail_tools_video_and_messages() {
        let plain = prepare_chat_json(serde_json::json!({
            "model": "qwen3-vl",
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "https://example.test/a.png"}}
            ]}]
        }))
        .unwrap()
        .unwrap();
        let detailed = prepare_chat_json(serde_json::json!({
            "model": "qwen3-vl",
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "https://example.test/a.png", "detail": "high"}},
                {"type": "image_url", "image_url": {"url": "https://example.test/b.png", "detail": "low"}}
            ]}],
            "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
        }))
        .unwrap()
        .unwrap();
        assert_ne!(plain.hashes()[0], detailed.hashes()[0]);

        let workers = selection(ready_workers(|role| {
            worker_with_contract(role, RuntimeType::Sglang, |_| {})
        }));
        let plain_encode = plain.job(&mut base_gen_request(), &workers).unwrap();
        assert!(plain_encode.parts[0].request.item_options.is_empty());
        assert_eq!(plain_encode.parts[0].request.modality, "image");
        let encoded = detailed
            .job(&mut base_gen_request(), &workers)
            .unwrap()
            .parts
            .into_iter()
            .next()
            .unwrap()
            .request;
        assert_eq!(
            encoded
                .item_options
                .iter()
                .map(|o| o.detail.as_str())
                .collect::<Vec<_>>(),
            vec!["high", "low"]
        );

        let msg_prepared = prepare_messages_json(serde_json::json!({
            "model": "qwen3-vl",
            "max_tokens": 32,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AQ=="}},
                    {"type": "tool_result", "tool_use_id": "t1", "content": [
                        {"type": "image", "source": {"type": "url", "url": "https://example.test/tool.png"}}
                    ]}
                ]
            }]
        }))
        .unwrap()
        .unwrap();
        let msg_req = msg_prepared
            .job(&mut base_gen_request(), &workers)
            .unwrap()
            .parts
            .into_iter()
            .next()
            .unwrap()
            .request;
        assert_eq!(
            msg_req.mm_items,
            vec![
                "data:image/png;base64,AQ==",
                "https://example.test/tool.png"
            ]
        );

        assert!(prepare_chat_json(serde_json::json!({
            "model": "qwen3-vl",
            "n": 2,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap()
        .is_none());

        let multi_n = prepare_chat_json(serde_json::json!({
            "model": "qwen3-vl",
            "n": 3,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "https://example.test/a.png"}}
            ]}]
        }))
        .unwrap()
        .unwrap();
        assert_eq!(multi_n.refs.items.len(), 1);

        let sixty_four: Vec<_> = (0..64)
            .map(|i| serde_json::json!({"type": "image_url", "image_url": {"url": format!("https://example.test/{i}.png")}}))
            .collect();
        let many_images = prepare_chat_json(serde_json::json!({
            "model": "qwen3-vl",
            "messages": [{"role": "user", "content": sixty_four}]
        }))
        .unwrap()
        .unwrap();
        assert_eq!(many_images.refs.items.len(), 64);

        let video_only = prepare_chat_json(serde_json::json!({
            "model": "qwen3-vl",
            "messages": [{"role": "user", "content": [
                {"type": "video_url", "video_url": {"url": "https://example.test/clip.mp4"}}
            ]}]
        }))
        .unwrap()
        .unwrap();
        let mut video_gen = base_gen_request();
        let video_enc = video_only.job(&mut video_gen, &workers).unwrap();
        let video_ctrl =
            proto::PrefillStart::decode(video_gen.prepared_control.as_slice()).unwrap();
        assert_eq!((video_ctrl.image_count, video_ctrl.video_count), (0, 1));
        assert_eq!(video_enc.parts.len(), 1);
        assert_eq!(
            (
                video_enc.parts[0].request.modality.as_str(),
                video_enc.parts[0].request.num_parts,
                video_enc.parts[0].request.part_idx
            ),
            ("video", 1, 0)
        );

        let mixed = prepare_chat_json(serde_json::json!({
            "model": "qwen3-vl",
            "messages": [{"role": "user", "content": [
                {"type": "video_url", "video_url": {"url": "https://example.test/clip.mp4"}},
                {"type": "image_url", "image_url": {"url": "https://example.test/a.png", "detail": "high"}}
            ]}]
        }))
        .unwrap()
        .unwrap();
        let mut mixed_gen = base_gen_request();
        let mixed_enc = mixed.job(&mut mixed_gen, &workers).unwrap();
        let mixed_ctrl =
            proto::PrefillStart::decode(mixed_gen.prepared_control.as_slice()).unwrap();
        assert_eq!((mixed_ctrl.image_count, mixed_ctrl.video_count), (1, 1));
        assert_eq!(mixed_enc.parts.len(), 2);
        assert_eq!(
            (
                mixed_enc.parts[0].request.modality.as_str(),
                mixed_enc.parts[0].request.part_idx,
                mixed_enc.parts[0].request.num_parts,
                mixed_enc.parts[0].request.item_options.len()
            ),
            ("image", 0, 2, 1)
        );
        assert_eq!(
            (
                mixed_enc.parts[1].request.modality.as_str(),
                mixed_enc.parts[1].request.part_idx,
                mixed_enc.parts[1].request.num_parts,
                mixed_enc.parts[1].request.item_options.len()
            ),
            ("video", 1, 2, 0)
        );

        let video_detailed = prepare_chat_json(serde_json::json!({
            "model": "qwen3-vl",
            "messages": [{"role": "user", "content": [
                {"type": "video_url", "video_url": {"url": "https://example.test/clip.mp4", "detail": "high"}},
                {"type": "video_url", "video_url": {"url": "https://example.test/clip2.mp4", "detail": "default"}}
            ]}]
        }))
        .unwrap()
        .unwrap();
        let video_default_only = prepare_chat_json(serde_json::json!({
            "model": "qwen3-vl",
            "messages": [{"role": "user", "content": [
                {"type": "video_url", "video_url": {"url": "https://example.test/clip.mp4", "detail": "default"}}
            ]}]
        }))
        .unwrap()
        .unwrap();
        assert_ne!(video_detailed.hashes()[0], video_default_only.hashes()[0]);
        let video_detailed_req = video_detailed
            .job(&mut base_gen_request(), &workers)
            .unwrap()
            .parts
            .into_iter()
            .next()
            .unwrap()
            .request;
        assert_eq!(video_detailed_req.modality, "video");
        assert_eq!(
            video_detailed_req
                .item_options
                .iter()
                .map(|o| o.detail.as_str())
                .collect::<Vec<_>>(),
            vec!["high", "auto"]
        );
        let video_default_req = video_default_only
            .job(&mut base_gen_request(), &workers)
            .unwrap()
            .parts
            .into_iter()
            .next()
            .unwrap()
            .request;
        assert!(video_default_req.item_options.is_empty());

        for (bad, expect_capability) in [
            (
                serde_json::json!({"model": "qwen3-vl", "return_hidden_states": true, "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.test/a.png"}}]}]}),
                true,
            ),
            (
                serde_json::json!({"model": "qwen3-vl", "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": " https://example.test/a.png"}}]}]}),
                false,
            ),
            (
                serde_json::json!({"model": "qwen3-vl", "messages": [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "https://example.test/a.mp4", "fps": 2.0}}]}]}),
                false,
            ),
            (
                serde_json::json!({"model": "qwen3-vl", "messages": [{"role": "user", "content": [{"type": "audio_url", "audio_url": {"url": "https://example.test/a.wav"}}]}]}),
                true,
            ),
        ] {
            let err = prepare_chat_json(bad).err().unwrap();
            let resp = err.into_response();
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
            let code = extract_error_code_from_response(&resp);
            if expect_capability {
                assert_eq!(code, "sglang_epd_capability");
            } else {
                assert_ne!(code, "sglang_epd_capability");
            }
        }
    }

    #[test]
    fn a_chat_with_media_and_a_lora_adapter_is_refused_before_an_encoder_works() {
        let chat = |extra: serde_json::Value| {
            let mut request = serde_json::json!({
                "model": "qwen3-vl",
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "https://example.test/a.png"}}
                ]}]
            });
            for (key, value) in extra.as_object().unwrap() {
                request[key.as_str()] = value.clone();
            }
            prepare_chat_json(request)
        };

        let refused = chat(serde_json::json!({"lora_path": "adapter"}))
            .err()
            .unwrap();
        let PreparedInputError::Capability(status) = &refused else {
            panic!("a capability refusal, got {refused:?}");
        };
        assert_eq!(
            status.message(),
            "prepared-input does not support a LoRA adapter"
        );
        let response = refused.into_response();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            extract_error_code_from_response(&response),
            "sglang_epd_capability"
        );

        for served in [
            serde_json::json!({}),
            serde_json::json!({"lora_path": ""}),
            serde_json::json!({"lora_path": " "}),
            serde_json::json!({"n": 2}),
        ] {
            assert!(
                chat(served.clone()).unwrap().is_some(),
                "{served} stays planned"
            );
        }
        let messages = prepare_messages_json(serde_json::json!({
            "model": "qwen3-vl",
            "max_tokens": 32,
            "lora_path": "adapter",
            "messages": [{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AQ=="}}
            ]}]
        }));
        assert!(
            messages.unwrap().is_some(),
            "a messages request stays planned"
        );
    }

    #[tokio::test]
    async fn prepared_input_dispatch_counts_every_encode_rpc_per_worker_and_skips_refusals() {
        use openai_protocol::model_card::ModelCard;
        use smg_grpc_client::{
            sglang_encoder_proto::{
                self as enc,
                sglang_encoder_server::{SglangEncoder, SglangEncoderServer},
            },
            SglangSchedulerClient,
        };
        use tonic::transport::Server;

        use crate::{
            observability::metrics::test_support::worker_requests_total,
            routers::grpc::{
                regular::stages::testing::mock_backend_client, test_engine::serve_on_loopback,
            },
        };

        struct ScriptedEncoder;

        #[tonic::async_trait]
        impl SglangEncoder for ScriptedEncoder {
            async fn encode(
                &self,
                request: tonic::Request<EncodeRequest>,
            ) -> std::result::Result<tonic::Response<enc::EncodeResponse>, tonic::Status>
            {
                if request.into_inner().req_id == "fail" {
                    return Err(tonic::Status::internal("encoder failed"));
                }
                Ok(tonic::Response::new(enc::EncodeResponse::default()))
            }

            async fn send(
                &self,
                _: tonic::Request<enc::SendRequest>,
            ) -> std::result::Result<tonic::Response<enc::SendResponse>, tonic::Status>
            {
                Err(tonic::Status::unimplemented("unused"))
            }

            async fn scheduler_receive_url(
                &self,
                _: tonic::Request<enc::SchedulerReceiveUrlRequest>,
            ) -> std::result::Result<tonic::Response<enc::SchedulerReceiveUrlResponse>, tonic::Status>
            {
                Err(tonic::Status::unimplemented("unused"))
            }
        }

        const MODEL: &str = "prepared-encode-counter-model";
        let start_encoder = |endpoint: &'static str| async move {
            let (addr, server) = serve_on_loopback(
                Server::builder().add_service(SglangEncoderServer::new(ScriptedEncoder)),
            )
            .await;
            let client = SglangSchedulerClient::connect(&format!("http://{addr}"))
                .await
                .expect("connect mock SGLang encoder");
            let mut cap = test_capability(WorkerType::Encode, 1);
            cap.bootstrap_host = "10.0.0.8".into();
            cap.bootstrap_port = 8998;
            cap.receive_endpoint = endpoint.into();
            cap.ready = true;
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(format!("grpc://{addr}"))
                    .worker_type(WorkerType::Encode)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Sglang)
                    .model(ModelCard::new(MODEL))
                    .health_config(no_health_check())
                    .engine_connection(BackendClient::Grpc(GrpcClient::Sglang(client)))
                    .label(
                        prepared_input::CAPABILITY_LABEL,
                        serde_json::to_string(&cap).unwrap(),
                    )
                    .build(),
            );
            (worker, server)
        };

        let (enc_a, server_a) = start_encoder("10.0.0.9:5000").await;
        let (enc_b, server_b) = start_encoder("10.0.0.10:5000").await;
        let prefill = worker_with_contract("prefill", RuntimeType::Sglang, |_| {});
        let decode = worker_with_contract("decode", RuntimeType::Sglang, |_| {});
        let unconnected: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://prepared-unconnected:30000")
                .worker_type(WorkerType::Encode)
                .connection_mode(ConnectionMode::Http)
                .runtime_type(RuntimeType::Sglang)
                .model(ModelCard::new(MODEL))
                .health_config(no_health_check())
                .build(),
        );
        let (vllm_client, vllm_engine) = mock_backend_client(MODEL).await;
        let wrong_backend: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://prepared-wrong-backend:30000")
                .worker_type(WorkerType::Encode)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .model(ModelCard::new(MODEL))
                .health_config(no_health_check())
                .engine_connection(vllm_client)
                .build(),
        );

        let selection_for = |assigned: &[&Arc<dyn Worker>]| WorkerSelection::Disaggregated {
            encode_assignments: Some(
                assigned
                    .iter()
                    .enumerate()
                    .map(|(item_index, worker)| EncodeWorkerAssignment {
                        item_index,
                        worker: Arc::clone(worker),
                    })
                    .collect(),
            ),
            prefill: Arc::clone(&prefill),
            decode: Arc::clone(&decode).into(),
            runtime_type: RuntimeType::Sglang,
        };

        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let guard = metrics::set_default_local_recorder(&recorder);

        prepared_over(&[(IMAGE, "https://example.test/single.png", None)])
            .job(&mut base_gen_request(), &selection_for(&[&enc_a]))
            .expect("single-encoder job")
            .dispatch(CountAtSend::default(), Charges::default())
            .await
            .expect("single-encoder dispatch succeeds");

        let after_single = handle.render();
        assert_eq!(
            worker_requests_total(&after_single, enc_a.url(), MODEL),
            1,
            "single-E dispatch must increment enc_a once:\n{after_single}"
        );
        assert_eq!(
            worker_requests_total(&after_single, enc_b.url(), MODEL),
            0,
            "unselected enc_b must stay zero:\n{after_single}"
        );

        let stale_window = Duration::from_millis(25);
        let rt_a = enc_a.runtime_state().expect("enc_a runtime state");
        rt_a.note_load_record();
        liveness::on_contact_failed(&enc_a, "primary transport");
        tokio::time::sleep(Duration::from_millis(35)).await;
        prepared_over(&[(IMAGE, "https://example.test/sibling-fresh.png", None)])
            .job(&mut base_gen_request(), &selection_for(&[&enc_a]))
            .expect("sibling-freshness job")
            .dispatch(CountAtSend::default(), Charges::default())
            .await
            .expect("sibling encode succeeds");
        assert!(rt_a.latest_contact_age() < stale_window);
        assert!(rt_a.contact_age() >= stale_window);
        assert!(rt_a.transport_failure_pending());
        liveness::on_contact(&enc_a);

        // enc_a receives 1 image part + 1 video part (2 RPCs); enc_b receives 1 image part.
        prepared_over(&[
            (IMAGE, "https://example.test/1.png", None),
            (IMAGE, "https://example.test/2.png", None),
            (VIDEO, "https://example.test/v.mp4", None),
            (IMAGE, "https://example.test/3.png", None),
            (IMAGE, "https://example.test/4.png", None),
        ])
        .job(
            &mut base_gen_request(),
            &selection_for(&[&enc_a, &enc_b, &enc_a, &enc_b, &enc_a]),
        )
        .expect("sharded multi-encoder job")
        .dispatch(CountAtSend::default(), Charges::default())
        .await
        .expect("sharded multi-encoder dispatch succeeds");

        for (worker, expected_err) in [
            (&unconnected, "encoder connection unavailable"),
            (&wrong_backend, "encoder requires SGLang gRPC"),
        ] {
            let err = send_sglang_encode_rpc(
                worker.as_ref(),
                EncodeRequest::default(),
                Duration::from_secs(1),
                CountAtSend::default(),
                &Charges::default(),
            )
            .await
            .expect_err("refused encoder send");
            assert_eq!(err.to_string(), expected_err);
        }

        let post_send_err = send_sglang_encode_rpc(
            enc_b.as_ref(),
            EncodeRequest {
                req_id: "fail".into(),
                ..Default::default()
            },
            Duration::from_secs(1),
            CountAtSend::default(),
            &Charges::default(),
        )
        .await
        .expect_err("post-send encoder failure");
        assert!(
            post_send_err.to_string().contains("encoder failed"),
            "{post_send_err}"
        );

        let rendered = handle.render();
        drop(guard);

        assert_eq!(
            worker_requests_total(&rendered, enc_a.url(), MODEL),
            4,
            "enc_a must count 2 single-E + 2 sharded RPCs:\n{rendered}"
        );
        assert_eq!(
            worker_requests_total(&rendered, enc_b.url(), MODEL),
            2,
            "enc_b must count 1 sharded RPC + 1 post-send failure:\n{rendered}"
        );
        assert_eq!(
            worker_requests_total(&rendered, unconnected.url(), MODEL),
            0,
            "unconnected refusal must stay zero:\n{rendered}"
        );
        assert_eq!(
            worker_requests_total(&rendered, wrong_backend.url(), MODEL),
            0,
            "wrong-backend refusal must stay zero:\n{rendered}"
        );

        server_a.abort();
        server_b.abort();
        vllm_engine.abort();
    }
}

#[tokio::test]
async fn tokenspeed_grpc_encode_dispatch_counts_sent_rpcs_and_skips_pre_send_refusals() {
    use std::collections::HashMap;

    use openai_protocol::model_card::ModelCard;
    use smg_grpc_client::tokenspeed_encoder::TokenSpeedEncoderClient;
    use smg_worker::{
        connection::backend_tls::{PoolBackendTlsRegistry, PoolTlsPolicyGuard},
        inference_pool::InferencePoolKey,
    };
    use tokenspeed_encoder::token_speed_encoder_server::{
        TokenSpeedEncoder, TokenSpeedEncoderServer,
    };
    use tonic::transport::Server;

    use crate::{
        observability::metrics::test_support::worker_requests_total,
        routers::grpc::test_engine::serve_on_loopback,
    };

    struct ScriptedEncoder;

    #[tonic::async_trait]
    impl TokenSpeedEncoder for ScriptedEncoder {
        async fn encode(
            &self,
            request: tonic::Request<tokenspeed_encoder::EncodeRequest>,
        ) -> std::result::Result<tonic::Response<tokenspeed_encoder::EncodeResponse>, tonic::Status>
        {
            let accepted = request
                .into_inner()
                .items
                .first()
                .is_none_or(|item| item.bootstrap_room != 45);
            Ok(tonic::Response::new(tokenspeed_encoder::EncodeResponse {
                accepted,
            }))
        }
    }

    const MODEL: &str = "tokenspeed-grpc-encode-counter-model";
    let (addr, server) = serve_on_loopback(
        Server::builder().add_service(TokenSpeedEncoderServer::new(ScriptedEncoder)),
    )
    .await;
    let base_url = format!("grpc://{addr}");
    let builder = |url: String| {
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Encode)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(MODEL))
    };
    let ranked = builder(base_url.clone()).dp_config(1, 2).build();
    let empty_registry = Arc::new(PoolBackendTlsRegistry::new());
    empty_registry.replace(HashMap::new());
    let pool = InferencePoolKey::new("ml", "encoders").expect("pool key");
    let stale_tls = builder(base_url.clone())
        .http_client_policy_guard(PoolTlsPolicyGuard::plaintext(empty_registry, pool))
        .build();
    let bad_dial = builder(format!("http://{addr}"))
        .api_key("secret-key")
        .build();

    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let guard = metrics::set_default_local_recorder(&recorder);

    for room in [41, 42] {
        grpc_encode_item()
            .dispatch(&ranked, EncodeTarget::Grpc, room, CountAtSend::default())
            .await
            .expect("TokenSpeed gRPC encode dispatch succeeds");
    }
    let declined = grpc_encode_item()
        .dispatch(&ranked, EncodeTarget::Grpc, 45, CountAtSend::default())
        .await
        .expect_err("post-send encoder rejection");
    assert!(
        declined.to_string().contains("did not accept"),
        "{declined}"
    );
    assert_eq!(
        grpc_encode_item()
            .dispatch(&stale_tls, EncodeTarget::Grpc, 43, CountAtSend::default())
            .await
            .expect_err("stale TLS refused")
            .to_string(),
        STALE_POOL_TLS_POLICY
    );
    assert!(grpc_encode_item()
        .dispatch(&bad_dial, EncodeTarget::Grpc, 44, CountAtSend::default())
        .await
        .expect_err("ambiguous http:// key refused")
        .to_string()
        .contains("explicit grpc:// URL"));

    let rendered = handle.render();
    drop(guard);

    assert_eq!(
        worker_requests_total(&rendered, ranked.url(), MODEL),
        3,
        "DP-ranked gRPC encoder must count 2 accepted + 1 post-send rejected RPC under worker.url():\n{rendered}"
    );
    assert_eq!(
        worker_requests_total(&rendered, ranked.base_url(), MODEL),
        0,
        "stale-TLS worker and base_url must stay zero:\n{rendered}"
    );
    assert_eq!(
        worker_requests_total(&rendered, bad_dial.url(), MODEL),
        0,
        "EngineDial refusal must stay zero:\n{rendered}"
    );

    TokenSpeedEncoderClient::forget_cached(&base_url);
    server.abort();
}

#[tokio::test]
async fn tokenspeed_zmq_encode_dispatch_counts_sent_frames_and_skips_refused_sends() {
    use engine_zmq_client::{
        mock_engine::{connect_to_frontend, default_ready_response, sglang_ready_response},
        protocol::handshake::EngineCoreReadyResponse,
        EngineId,
    };
    use openai_protocol::model_card::ModelCard;

    use crate::{
        observability::metrics::test_support::worker_requests_total,
        routers::grpc::zmq_client::{EosTokenIds, ZmqEngineClient},
    };

    const MODEL: &str = "tokenspeed-zmq-encode-counter-model";
    let dir = tempfile::tempdir().unwrap();
    let connect = |name: &'static str, runtime: RuntimeType, ready: EngineCoreReadyResponse| {
        let sub = dir.path().join(name);
        async move {
            std::fs::create_dir_all(&sub).unwrap();
            let ep = |sock: &str| format!("ipc://{}", sub.join(sock).display());
            let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
            let (client, rank) = tokio::join!(
                ZmqEngineClient::connect(
                    &hs,
                    &inp,
                    &out,
                    1,
                    MODEL.to_owned(),
                    EosTokenIds::default(),
                    runtime,
                    Duration::from_secs(10),
                ),
                connect_to_frontend(&hs, EngineId::from_engine_index(0), ready),
            );
            let worker = BasicWorkerBuilder::new(ep("worker.ipc"))
                .worker_type(WorkerType::Encode)
                .connection_mode(ConnectionMode::Zmq)
                .runtime_type(runtime)
                .model(ModelCard::new(MODEL))
                .engine_connection(BackendClient::Zmq(client.expect("connect ZMQ")))
                .build();
            (worker, rank.expect("mock ZMQ engine"))
        }
    };

    let encoder_ready = EngineCoreReadyResponse {
        request_types: vec!["encode".to_string()],
        disaggregation_mode: Some("encode".to_string()),
        bootstrap_host: Some("10.0.0.9".to_string()),
        bootstrap_port: Some(8998),
        ..default_ready_response()
    };
    let (ts_encoder, mut ts_rank) = connect("ts", RuntimeType::TokenSpeed, encoder_ready).await;
    let (sglang_zmq, _sglang_rank) =
        connect("sglang", RuntimeType::Sglang, sglang_ready_response()).await;
    let unconnected = BasicWorkerBuilder::new("http://zmq-unconnected:30000")
        .worker_type(WorkerType::Encode)
        .connection_mode(ConnectionMode::Http)
        .runtime_type(RuntimeType::TokenSpeed)
        .model(ModelCard::new(MODEL))
        .build();
    let rendezvous = EncodeRendezvous {
        bootstrap_host: "10.0.0.9".to_string(),
        bootstrap_port: 8998,
    };

    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let guard = metrics::set_default_local_recorder(&recorder);

    let (sent, frames) = tokio::join!(
        grpc_encode_item().dispatch(
            &ts_encoder,
            EncodeTarget::Zmq {
                rendezvous: EncodeRendezvous {
                    bootstrap_host: rendezvous.bootstrap_host.clone(),
                    bootstrap_port: rendezvous.bootstrap_port,
                },
            },
            41,
            CountAtSend::default(),
        ),
        ts_rank.recv_request()
    );
    sent.expect("ZMQ TokenSpeed encode frame succeeds");
    frames.expect("mock engine received frame");

    for refused in [&ts_encoder, &sglang_zmq, &unconnected] {
        send_tokenspeed_encode_frame(
            refused,
            &rendezvous,
            tokenspeed_encoder::EncodeRequest::default(),
            CountAtSend::default(),
        )
        .await
        .expect_err("refused ZMQ encode send");
    }

    let rendered = handle.render();
    drop(guard);

    assert_eq!(
        worker_requests_total(&rendered, ts_encoder.url(), MODEL),
        1,
        "sent ZMQ encode frame must increment ts_encoder once (ignoring translation refusal):\n{rendered}"
    );
    assert_eq!(
        worker_requests_total(&rendered, sglang_zmq.url(), MODEL),
        0,
        "adapter-refused ZMQ encode must stay zero:\n{rendered}"
    );
    assert_eq!(
        worker_requests_total(&rendered, unconnected.url(), MODEL),
        0,
        "unconnected ZMQ encode must stay zero:\n{rendered}"
    );
}

#[test]
fn item_digest_uses_blake3_and_separates_modality_url_and_detail() {
    let image = vllm::MediaRef {
        modality: common_proto::Modality::Image as i32,
        url: "data:image/png;base64,AAAA".to_string(),
        ..Default::default()
    };
    let video = vllm::MediaRef {
        modality: common_proto::Modality::Video as i32,
        ..image.clone()
    };
    let other_url = vllm::MediaRef {
        url: "data:image/png;base64,AAAB".to_string(),
        ..image.clone()
    };

    let auto_none = item_digest(&image, None);
    let auto_some = item_digest(&image, Some(ImageDetail::Auto));
    let low = item_digest(&image, Some(ImageDetail::Low));
    let high = item_digest(&image, Some(ImageDetail::High));
    let video_auto = item_digest(&video, None);
    let other_auto = item_digest(&other_url, None);

    let mut expected = blake3::Hasher::new();
    expected.update(&image.modality.to_le_bytes());
    expected.update(&(image.url.len() as u64).to_le_bytes());
    expected.update(image.url.as_bytes());
    expected.update(&[0]);

    assert_eq!(auto_none.len(), 32);
    assert_eq!(auto_none, expected.finalize().as_bytes());
    assert_eq!(auto_none, auto_some);
    assert_ne!(auto_none, low);
    assert_ne!(auto_none, high);
    assert_ne!(low, high);
    assert_ne!(auto_none, video_auto);
    assert_ne!(auto_none, other_auto);
}

#[expect(
    clippy::disallowed_methods,
    reason = "bounded loopback h2 peer for test; ends with the test runtime"
)]
async fn multi_conn_peer(dies: bool) -> String {
    use smg_grpc_client::h2;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let url = format!("grpc://{}", listener.local_addr().expect("addr"));
    tokio::spawn(async move {
        while let Ok((socket, _)) = listener.accept().await {
            tokio::spawn(async move {
                let Ok(mut peer) = h2::server::handshake(socket).await else {
                    return;
                };
                if let Some(Ok((_req, mut answer))) = peer.accept().await {
                    if dies {
                        drop((answer, peer));
                        return;
                    }
                    answer.send_reset(h2::Reason::CANCEL);
                    let _ = std::future::poll_fn(|cx| peer.poll_closed(cx)).await;
                }
            });
        }
    });
    url
}

#[tokio::test]
async fn a_dead_encode_worker_cools_down_and_a_reset_leaves_it_in() {
    use std::collections::HashMap;

    use openai_protocol::model_card::ModelCard;
    use smg_grpc_client::SglangSchedulerClient;
    use smg_worker::{
        identity::basic::{ConnectionMode, WorkerLoadGuard, WorkerType},
        runtime::StallReason,
        test_support::no_health_check,
        worker::RuntimeType,
    };

    use crate::routers::grpc::proto_wrapper::{TokenSpeedModality, TokenSpeedTensor};

    // SGLang encode via PreparedInputPart::dispatch.
    for should_cool in [true, false] {
        let url = multi_conn_peer(should_cool).await;
        let client = SglangSchedulerClient::connect(&url).await.expect("connect");
        let encoder: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(&url)
                .worker_type(WorkerType::Encode)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .engine_connection(BackendClient::Grpc(GrpcClient::Sglang(client)))
                .build(),
        );
        let part = PreparedInputPart {
            worker: Arc::clone(&encoder),
            request: EncodeRequest::default(),
            _load_guard: WorkerLoadGuard::with_key(Arc::clone(&encoder), None),
        };
        let result = part
            .dispatch(
                Duration::from_secs(5),
                CountAtSend::default(),
                &Charges::default(),
            )
            .await;
        assert!(result.is_err(), "sglang cool={should_cool}");
        assert_eq!(
            encoder.is_available(),
            !should_cool,
            "sglang cool={should_cool}"
        );
        assert_eq!(
            encoder.stall_reason(),
            should_cool.then_some(StallReason::Unreachable),
            "sglang cool={should_cool}"
        );
    }

    // TokenSpeed gRPC encode via PreparedEncodeJob::dispatch.
    for should_cool in [true, false] {
        let url = multi_conn_peer(should_cool).await;
        let encoder: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(&url)
                .worker_type(WorkerType::Encode)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .build(),
        );
        let item = TokenSpeedMultimodalItem {
            modality: TokenSpeedModality::Image,
            encoder_input: TokenSpeedTensor::inline(vec![0; 4], vec![1], "float32".to_string()),
            model_specific_tensors: HashMap::new(),
            placeholder_token_id: None,
            mm_placeholders: Vec::new(),
            content_hash: Vec::new(),
        };
        let job = PreparedEncodeJob {
            item: PreparedEncodeItem::tokenspeed(item, false, usize::MAX),
            target: EncodeTarget::Grpc,
            worker: Arc::clone(&encoder),
            bootstrap_room: 1,
        };
        let result = job.dispatch(CountAtSend::default()).await;
        assert!(result.is_err(), "tokenspeed cool={should_cool}");
        assert_eq!(
            encoder.is_available(),
            !should_cool,
            "tokenspeed cool={should_cool}"
        );
    }
}

pub(crate) fn test_rendezvous_dispatch(workers: &[Arc<dyn Worker>]) -> EncodeDispatchPlan {
    use std::collections::HashMap;

    use crate::routers::grpc::proto_wrapper::{TokenSpeedModality, TokenSpeedTensor};

    EncodeDispatchPlan::new(
        workers
            .iter()
            .enumerate()
            .map(|(idx, worker)| PreparedEncodeJob {
                item: PreparedEncodeItem::tokenspeed(
                    TokenSpeedMultimodalItem {
                        modality: TokenSpeedModality::Image,
                        encoder_input: TokenSpeedTensor::inline(
                            vec![0u8; 4],
                            vec![1],
                            "float32".to_string(),
                        ),
                        model_specific_tensors: HashMap::new(),
                        placeholder_token_id: None,
                        mm_placeholders: Vec::new(),
                        content_hash: Vec::new(),
                    },
                    false,
                    usize::MAX,
                ),
                target: EncodeTarget::Grpc,
                worker: Arc::clone(worker),
                bootstrap_room: (idx + 1) as i64,
            })
            .collect(),
    )
}

pub(crate) fn expire_prepared_plan(plan: &mut PreparedInputPlan) {
    plan.deadline = Instant::now()
        .checked_sub(Duration::from_secs(1))
        .unwrap_or_else(Instant::now);
}
