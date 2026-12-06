//! Gateway-level integration test for the direct ZMQ backend
//! (`routers/grpc/zmq_client.rs`), driven against a real in-process mock
//! EngineCore (`mock-worker`'s `zmq` mode) over `ipc://` data-plane sockets.
//!
//! Everything below the router is real: the worker's background handshake
//! driver binds the frontend sockets, completes the vLLM handshake with the
//! mock engine(s), and streams `EngineCoreOutputs` back through the shared
//! gRPC request pipeline (`ConnectionMode::Zmq` rides `uses_grpc_pipeline`). Before this
//! suite, that whole path had CPU coverage only inside `engine-zmq-client`;
//! the gateway half was exercised only on GPU e2e lanes.
//!
//! Determinism relies on `mock-worker`'s canned (non-`realistic`) ZMQ mode: it
//! emits exactly `output_tokens` synthetic token ids then a `stop`-terminated
//! output, regardless of the prompt. The ids are outside `MockTokenizer`'s tiny
//! vocab, so decoded text is empty by construction -- the assertions are on
//! token accounting and stream shape, not on text.

use std::{ops::Range, sync::Arc, time::Duration};

use common::grpc_harness::{build_grpc_router, grpc_router_config, health_checks_off};
use openai_protocol::{generate::GenerateRequest, model_card::ModelCard};
use portpicker::pick_unused_port;
use serial_test::serial;
use smg::{
    config::{GroupedDpSticky, ParserChoice},
    middleware::{RouteRequestMeta, TenantKey},
    routers::{
        grpc::backend_client::{
            get_backend_client, BackendClient, BackendConnector, BasicWorkerBuilder,
        },
        RouterTrait,
    },
};
use smg_worker::{
    connection::engine::{EngineConnector, ZmqLink},
    identity::basic::{BasicWorker, ConnectionMode, RuntimeType, Worker, WorkerType},
};

use crate::common;

const MODEL: &str = "zmq-backend-test-model";
/// Canned tokens the mock engine emits per request.
const OUTPUT_TOKENS: u32 = 4;

/// A ZMQ frontend under test: the gateway's worker URL plus the TCP handshake
/// address the mock engines dial. The tempdir backs the `ipc://` data plane and
/// must stay alive for the test's whole body.
struct ZmqFixture {
    worker_url: String,
    handshake: String,
    _dir: tempfile::TempDir,
}

#[expect(
    clippy::expect_used,
    reason = "test helper - panicking on failure is intentional"
)]
fn zmq_fixture() -> ZmqFixture {
    let dir = tempfile::tempdir().expect("tempdir for ipc sockets");
    // The gateway derives `<path>-in.sock` / `-out.sock` from this base path.
    let worker_url = format!("ipc://{}", dir.path().join("engine").display());
    // Pin the handshake port rather than letting the gateway derive it from the
    // socket path: the derived port is a hash of a tempdir path, so it could
    // collide with anything else on the runner.
    let port = pick_unused_port().expect("no free port for the zmq handshake");
    ZmqFixture {
        worker_url,
        handshake: format!("tcp://127.0.0.1:{port}"),
        _dir: dir,
    }
}

/// Spawn `count` mock EngineCore ranks dialing `handshake`, canned mode.
/// Each rank runs until the test process exits.
fn start_mock_zmq_engines(handshake: &str, count: u16) {
    start_mock_zmq_engines_with_delay(handshake, count, Duration::ZERO);
}

/// [`start_mock_zmq_engines`] with `gen_delay` ahead of every canned token:
/// an engine that holds a request's first token for that long is silent on
/// its stream from the dispatch on.
fn start_mock_zmq_engines_with_delay(handshake: &str, count: u16, gen_delay: Duration) {
    start_mock_zmq_engines_from(handshake, 0, count, gen_delay);
}

/// [`start_mock_zmq_engines_with_delay`] with the ranks' engine indices (their
/// ZMQ identities) counted from `first`, as a headless vLLM group launched at
/// data-parallel start rank `first` numbers its engines.
#[expect(
    clippy::disallowed_methods,
    reason = "test helper - the mock engine tasks are fire-and-forget for the test process's lifetime"
)]
fn start_mock_zmq_engines_from(handshake: &str, first: u32, count: u16, gen_delay: Duration) {
    let cfg = Arc::new(mock_worker::config::Config {
        admin_port: None,
        context_length: 32768,
        host: "127.0.0.1".to_string(),
        http_base_port: 0,
        http_count: 0,
        grpc_base_port: 0,
        grpc_count: 0,
        zmq_handshake: Some(handshake.to_string()),
        zmq_count: count,
        zmq_start_index: first,
        model_id: MODEL.to_string(),
        tokenizer_path: MODEL.to_string(),
        gen_delay,
        output_tokens: OUTPUT_TOKENS,
        realistic: false,
        engine: mock_worker::engine::EngineParams::default(),
        ..mock_worker::config::Config::default()
    });
    for index in first..first + u32::from(count) {
        tokio::spawn(mock_worker::zmq::serve(
            cfg.clone(),
            handshake.to_string(),
            index,
        ));
    }
}

/// Build a real gRPC-pipeline router with a single ZMQ worker registered
/// against `fixture`. `engine_count > 1` registers a grouped worker: one
/// worker, one socket set, N engines dialing in.
async fn build_router(fixture: &ZmqFixture, engine_count: usize) -> Box<dyn RouterTrait> {
    build_router_with(
        fixture,
        engine_count,
        Duration::from_secs(60),
        GroupedDpSticky::Off,
    )
    .await
    .0
}

/// [`build_router`] under `request_timeout` (`--request-timeout-secs`), the
/// bound the registration step hands the ZMQ worker's link from the router
/// config; here the worker is built directly, so the test hands it over; and
/// with sticky requests to a grouped worker pinned to its engines as
/// `grouped_dp_sticky` says (`--grouped-dp-sticky`). The retry layer is off:
/// one attempt answers the client. The worker comes back with the router,
/// for a look at its load and its link.
async fn build_router_with(
    fixture: &ZmqFixture,
    engine_count: usize,
    request_timeout: Duration,
    grouped_dp_sticky: GroupedDpSticky,
) -> (Box<dyn RouterTrait>, Arc<BasicWorker>) {
    let config = grpc_router_config()
        .regular_mode(vec![])
        .random_policy()
        .grouped_dp_sticky(grouped_dp_sticky)
        .request_timeout_secs(request_timeout.as_secs())
        .worker_startup_timeout_secs(5)
        .worker_startup_check_interval_secs(1)
        .max_concurrent_requests(64)
        .queue_timeout_secs(60)
        .disable_retries()
        .build_unchecked();

    let mut builder = BasicWorkerBuilder::new(fixture.worker_url.clone())
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Zmq)
        .runtime_type(RuntimeType::Vllm)
        .zmq_handshake_address(fixture.handshake.clone())
        .zmq_request_timeout(request_timeout)
        .model(ModelCard::new(MODEL))
        .health_config(health_checks_off());
    if engine_count > 1 {
        builder = builder.zmq_engine_group(engine_count);
    }
    let worker = Arc::new(builder.build());
    let router =
        build_grpc_router(config, MODEL, vec![Arc::clone(&worker) as Arc<dyn Worker>]).await;

    // Acquisition fails fast while the background driver completes the
    // handshake; wait for it to land so requests hit a connected worker. The
    // budget covers a loaded CI runner, not the local ~100ms case.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(60);
    while !matches!(worker.engine_connection().await, Ok(Some(_))) {
        assert!(
            tokio::time::Instant::now() < deadline,
            "ZMQ handshake never completed against the mock engine(s)"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    (router, worker)
}

/// The worker idle again after a request the gateway cut, within a short
/// grace for the detached release: its load back at zero (the gateway's
/// slot), and its ZMQ link's in-flight accounting released (the engine
/// request retired by the abort the cut sent).
#[expect(
    clippy::expect_used,
    clippy::panic,
    reason = "test helper - panicking on failure is intentional"
)]
#[expect(
    clippy::print_stderr,
    reason = "the worker's state after the cut is the test's report"
)]
async fn expect_worker_idle(worker: &Arc<BasicWorker>, what: &str) {
    let settled = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        let link = get_backend_client(worker.as_ref())
            .await
            .ok()
            .flatten()
            .expect("the worker's link is up");
        let BackendClient::Zmq(zmq) = link.as_ref() else {
            panic!("the worker under test is a ZMQ worker");
        };
        let (load, pending, in_flight) = (
            worker.load(),
            zmq.prefill_pending_tokens(),
            zmq.output_silence(),
        );
        if load == 0 && pending == 0 && in_flight.is_none() {
            eprintln!("{what}: worker load {load}, prefill pending {pending} tokens, requests in flight on the link: none");
            return;
        }
        assert!(
            tokio::time::Instant::now() < settled,
            "{what}: the worker is not idle: load {load}, prefill pending {pending}, in flight for {in_flight:?}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

#[expect(
    clippy::unwrap_used,
    reason = "test helper - panicking on failure is intentional"
)]
fn generate_request(stream: bool) -> GenerateRequest {
    serde_json::from_value(serde_json::json!({
        "model": MODEL,
        "text": "Hello world",
        "stream": stream,
        "sampling_params": { "max_new_tokens": OUTPUT_TOKENS },
    }))
    .unwrap()
}

fn test_meta() -> RouteRequestMeta {
    RouteRequestMeta::new(TenantKey::from("zmq-backend-test"))
}

/// The full gateway path over ZMQ: router -> handshaked backend -> mock
/// EngineCore -> streamed outputs -> assembled non-streaming response. A regression
/// anywhere in the ipc:// bind, handshake, or output translation fails here on
/// CPU, without an H100 e2e lane.
#[tokio::test]
#[serial]
async fn non_streaming_generate_over_zmq() {
    let fixture = zmq_fixture();
    start_mock_zmq_engines(&fixture.handshake, 1);
    let router = build_router(&fixture, 1).await;

    let response = router
        .route_generate(None, &test_meta(), generate_request(false), MODEL)
        .await;
    assert_eq!(response.status(), http::StatusCode::OK);

    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("response body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("json body");
    let usage = json
        .pointer("/0/meta_info/completion_tokens")
        .or_else(|| json.pointer("/meta_info/completion_tokens"))
        .and_then(serde_json::Value::as_u64)
        .unwrap_or_else(|| panic!("no completion token count in {json}"));
    assert_eq!(
        usage,
        u64::from(OUTPUT_TOKENS),
        "canned mock engine emits exactly {OUTPUT_TOKENS} tokens"
    );
}

/// The streaming half of the same path: every engine output must reach the
/// client as its own SSE event, terminated by `[DONE]`. Non-streaming assembly
/// buffers the same outputs, so a stream that stalls mid-generation would pass
/// the test above and fail here.
#[tokio::test]
#[serial]
async fn streaming_generate_over_zmq() {
    let fixture = zmq_fixture();
    start_mock_zmq_engines(&fixture.handshake, 1);
    let router = build_router(&fixture, 1).await;

    let response = router
        .route_generate(None, &test_meta(), generate_request(true), MODEL)
        .await;
    assert_eq!(response.status(), http::StatusCode::OK);

    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("response body");
    let text = String::from_utf8(body.to_vec()).expect("utf8 sse body");
    assert!(
        text.contains("data: [DONE]"),
        "stream must terminate with [DONE]: {text}"
    );
    assert_eq!(
        text.matches("\"finish_reason\":null").count(),
        OUTPUT_TOKENS as usize,
        "one in-flight chunk per canned engine token: {text}"
    );
    assert_eq!(
        text.matches("\"finish_reason\":{\"type\":\"stop\"}")
            .count(),
        1,
        "exactly one terminal chunk: {text}"
    );
}

/// Two concurrent requests over one ZMQ transport must not cross-talk: the
/// connector demultiplexes outputs by request id off a single shared output
/// socket, so a mix-up here would show as a request never terminating.
#[tokio::test]
#[serial]
async fn concurrent_requests_share_one_zmq_transport() {
    let fixture = zmq_fixture();
    start_mock_zmq_engines(&fixture.handshake, 1);
    let router = build_router(&fixture, 1).await;

    let (first_meta, second_meta) = (test_meta(), test_meta());
    let (first_request, second_request) = (generate_request(false), generate_request(false));
    let (first, second) = tokio::join!(
        router.route_generate(None, &first_meta, first_request, MODEL),
        router.route_generate(None, &second_meta, second_request, MODEL),
    );
    assert_eq!(first.status(), http::StatusCode::OK);
    assert_eq!(second.status(), http::StatusCode::OK);
}

/// A grouped ZMQ worker: two engines dial one socket set and the connector
/// balances across them. This is the `dp_size`-on-one-worker topology
/// `zmq_engine_group` builds, exercised end-to-end through the router.
#[tokio::test]
#[serial]
async fn grouped_zmq_worker_serves_requests_from_either_rank() {
    let fixture = zmq_fixture();
    start_mock_zmq_engines(&fixture.handshake, 2);
    let router = build_router(&fixture, 2).await;

    for _ in 0..4 {
        let response = router
            .route_generate(None, &test_meta(), generate_request(false), MODEL)
            .await;
        assert_eq!(response.status(), http::StatusCode::OK);
    }
}

/// The first token of a scripted answer that names the engine serving a
/// request: the engine of index `i` answers `ENGINE_MARK + i`.
const ENGINE_MARK: u32 = 900;

/// Scripted answers that name the engine serving a request: the engine of
/// each index in `engines` answers its next `requests` requests with the one
/// token [`ENGINE_MARK`] plus its index. Dropped, the answers left are taken
/// back, so no later test is answered by them.
struct EngineMarks {
    engines: Range<u32>,
}

impl EngineMarks {
    #[expect(
        clippy::expect_used,
        reason = "test helper - panicking on failure is intentional"
    )]
    fn script(engines: Range<u32>, requests: usize) -> Self {
        for index in engines.clone() {
            let answers = (0..requests)
                .map(|_| {
                    mock_worker::script::Answer::parse(&serde_json::json!({
                        "output_ids": [ENGINE_MARK + index],
                        "finish_reason": "stop",
                    }))
                    .expect("a scripted answer")
                })
                .collect();
            mock_worker::script::enqueue(&format!("zmq:{index}"), answers)
                .expect("the engine is registered");
        }
        Self { engines }
    }

    /// The index of the engine that answered `response`.
    #[expect(
        clippy::expect_used,
        clippy::panic,
        reason = "test helper - panicking on failure is intentional"
    )]
    async fn engine_of(&self, response: axum::response::Response) -> u32 {
        assert_eq!(response.status(), http::StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("response body");
        let json: serde_json::Value = serde_json::from_slice(&body).expect("json body");
        let ids = json
            .pointer("/0/output_ids")
            .or_else(|| json.pointer("/output_ids"))
            .and_then(serde_json::Value::as_array)
            .unwrap_or_else(|| panic!("no output ids in {json}"));
        let [mark] = ids.as_slice() else {
            panic!("one scripted token expected in {json}");
        };
        let mark = mark
            .as_u64()
            .and_then(|mark| u32::try_from(mark).ok())
            .expect("a token id");
        let index = mark.checked_sub(ENGINE_MARK).expect("an engine's mark");
        assert!(self.engines.contains(&index), "{json}");
        index
    }
}

impl Drop for EngineMarks {
    fn drop(&mut self) {
        for index in self.engines.clone() {
            mock_worker::script::clear(&format!("zmq:{index}"));
        }
    }
}

/// Under `--grouped-dp-sticky hash` every request that carries a routing key
/// reaches the engine of a grouped worker its key hashes to,
/// `xxh3(key) % dp_size`, turn after turn: the gateway pins the request's
/// `data_parallel_rank` and the connector honours the pin. Each engine
/// answers with a token of its own, which names it.
#[tokio::test]
#[serial]
async fn a_routing_key_keeps_its_engine_of_a_grouped_worker() {
    const KEYS: [&str; 6] = ["conv-a", "conv-b", "conv-c", "conv-d", "conv-e", "conv-f"];
    const TURNS: usize = 3;
    let fixture = zmq_fixture();
    start_mock_zmq_engines(&fixture.handshake, 2);
    let (router, _worker) =
        build_router_with(&fixture, 2, Duration::from_secs(60), GroupedDpSticky::Hash).await;
    let marks = EngineMarks::script(0..2, KEYS.len() * TURNS);
    for key in KEYS {
        let hashed = (xxhash_rust::xxh3::xxh3_64(key.as_bytes()) % 2) as u32;
        for turn in 0..TURNS {
            let mut headers = http::HeaderMap::new();
            headers.insert("x-smg-routing-key", http::HeaderValue::from_static(key));
            let response = router
                .route_generate(Some(&headers), &test_meta(), generate_request(false), MODEL)
                .await;
            assert_eq!(
                marks.engine_of(response).await,
                hashed,
                "{key}, turn {turn}"
            );
        }
    }
}

/// A vLLM group whose engines are indexed from 2 (a headless group launched
/// at data-parallel start rank 2) has no engine of index 0 or 1, the ranks
/// its keys hash to. vLLM's connector matches a pin against the engine's
/// index and would refuse such a pin, so under `--grouped-dp-sticky hash`
/// the group's keyed requests are left unpinned and still served.
#[tokio::test]
#[serial]
async fn a_vllm_group_indexed_from_a_later_rank_serves_its_keys_unpinned() {
    const KEYS: [&str; 4] = ["conv-a", "conv-b", "conv-c", "conv-d"];
    let fixture = zmq_fixture();
    start_mock_zmq_engines_from(&fixture.handshake, 2, 2, Duration::ZERO);
    let (router, _worker) =
        build_router_with(&fixture, 2, Duration::from_secs(60), GroupedDpSticky::Hash).await;
    let marks = EngineMarks::script(2..4, KEYS.len());
    for key in KEYS {
        let mut headers = http::HeaderMap::new();
        headers.insert("x-smg-routing-key", http::HeaderValue::from_static(key));
        let response = router
            .route_generate(Some(&headers), &test_meta(), generate_request(false), MODEL)
            .await;
        marks.engine_of(response).await;
    }
}

/// An engine that goes silent on a request (here: one that holds the first
/// token well past the bound) no longer keeps the client waiting: the
/// gateway ends the request at `--request-timeout-secs` counted from its
/// dispatch, as it ends one to an HTTP worker. A streamed response ends with
/// the `stream_error` event naming the timeout, then `[DONE]`; a non-streamed
/// one is the 504 under `worker_stream_failed`. Either way the engine request
/// is aborted at the cut, not when the engine would have answered.
#[tokio::test]
#[serial]
#[expect(
    clippy::print_stderr,
    reason = "the measured times to the cut are the test's report"
)]
async fn a_silent_zmq_engine_ends_the_request_at_the_request_timeout() {
    const REQUEST_TIMEOUT: Duration = Duration::from_secs(1);
    // The mock holds every first token this long: longer than both requests
    // below take to be cut, so an answer never arrives in time.
    const FIRST_TOKEN_AFTER: Duration = Duration::from_secs(20);
    let fixture = zmq_fixture();
    start_mock_zmq_engines_with_delay(&fixture.handshake, 1, FIRST_TOKEN_AFTER);
    let (router, worker) =
        build_router_with(&fixture, 1, REQUEST_TIMEOUT, GroupedDpSticky::Off).await;

    let dispatched = tokio::time::Instant::now();
    let response = router
        .route_generate(None, &test_meta(), generate_request(true), MODEL)
        .await;
    assert_eq!(response.status(), http::StatusCode::OK);
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("response body");
    let cut_after = dispatched.elapsed();
    let text = String::from_utf8(body.to_vec()).expect("utf8 sse body");
    assert!(
        text.contains("\"type\":\"stream_error\"")
            && text.contains("Stream error: request timed out after 1s"),
        "the stream ends with the timeout's error event: {text}"
    );
    assert!(
        text.trim_end().ends_with("data: [DONE]"),
        "the error event is followed by [DONE]: {text}"
    );
    assert!(
        text.matches("\"finish_reason\":null").count() == 0,
        "no token reached the client before the cut: {text}"
    );
    assert!(
        cut_after >= REQUEST_TIMEOUT && cut_after < FIRST_TOKEN_AFTER / 2,
        "the stream ended {cut_after:?} after its dispatch, at the {REQUEST_TIMEOUT:?} bound"
    );
    eprintln!("streamed: the error event and [DONE] {cut_after:?} after the dispatch");
    expect_worker_idle(&worker, "streamed, after the cut").await;

    let dispatched = tokio::time::Instant::now();
    let response = router
        .route_generate(None, &test_meta(), generate_request(false), MODEL)
        .await;
    let cut_after = dispatched.elapsed();
    assert_eq!(response.status(), http::StatusCode::GATEWAY_TIMEOUT);
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("response body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("json error body");
    assert_eq!(
        json.pointer("/error/code")
            .and_then(serde_json::Value::as_str),
        Some("worker_stream_failed"),
        "{json}"
    );
    assert!(
        json.pointer("/error/message")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|message| message.contains("request timed out after 1s")),
        "{json}"
    );
    assert!(
        cut_after >= REQUEST_TIMEOUT && cut_after < FIRST_TOKEN_AFTER / 2,
        "the answer came {cut_after:?} after its dispatch, at the {REQUEST_TIMEOUT:?} bound"
    );
    eprintln!("non-streamed: the 504 {cut_after:?} after the dispatch");
    expect_worker_idle(&worker, "non-streamed, after the cut").await;
}

/// What a chat request's grammar tells the engine over the gateway's own
/// ZMQ link, read off the wire by a mock engine that takes the requests as a
/// real one would. A forced call whose tag the gateway led with the model's
/// thought for a worker that starts the grammar at the first token reaches
/// the engine with the gate behind its reasoning parser taken as passed
/// (`reasoning_ended = true`), streamed or not; a forced call the gateway
/// did not lead (a tool parser without a reasoning prefix, on a model
/// without a table), a response schema it did not shape (the same model),
/// and a request without a grammar say nothing of it, and the engine starts
/// the grammar where it does.
#[tokio::test]
#[serial]
async fn a_grammar_led_for_the_first_token_tells_the_engine_so_over_zmq() {
    grammar_over_zmq("glm47_moe", true).await;
    grammar_over_zmq("mistral", false).await;
}

/// [`a_grammar_led_for_the_first_token_tells_the_engine_so_over_zmq`] with the
/// legacy tool parser `parser`, whose forced call's tag the gateway leads with
/// the thought block for a first-token worker (`led`) or sends as built.
#[expect(
    clippy::expect_used,
    clippy::panic,
    reason = "test helper - panicking on failure is intentional"
)]
async fn grammar_over_zmq(parser: &str, led: bool) {
    use std::collections::{BTreeSet, HashMap};

    use engine_zmq_client::{
        mock_engine::{connect_to_frontend, default_ready_response, EngineInbound},
        protocol::vllm::output::{
            EngineCoreFinishReason, EngineCoreOutput, EngineCoreOutputs, RequestBatchOutputs,
        },
        EngineId,
    };
    use llm_tokenizer::{mock::MockTokenizer, traits::Tokenizer};

    let fixture = zmq_fixture();
    // A prompt that leaves the model inside its thought, and a worker that
    // says its grammar starts at the first token: a legacy tool parser with a
    // reasoning prefix leads the forced call's tag with the thought block.
    // The legacy path's wire semantics: pinned to `--parser legacy`, since under
    // the default parser a legacy name a table answers to (`glm47_moe`) reads
    // with that table and the gateway shapes the response schema itself.
    let config = grpc_router_config()
        .regular_mode(vec![])
        .random_policy()
        .parser(ParserChoice::Legacy)
        .tool_call_parser(parser)
        .worker_startup_timeout_secs(5)
        .worker_startup_check_interval_secs(1)
        .max_concurrent_requests(64)
        .queue_timeout_secs(60)
        .disable_retries()
        .build_unchecked();
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(
        MockTokenizer::new()
            .with_think_in_prefill(true)
            .with_prefill_opens_think_block(true),
    );
    let worker = Arc::new(
        BasicWorkerBuilder::new(fixture.worker_url.clone())
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Zmq)
            .runtime_type(RuntimeType::Vllm)
            .zmq_handshake_address(fixture.handshake.clone())
            .zmq_request_timeout(Duration::from_secs(60))
            .model(ModelCard::new(MODEL))
            .labels(HashMap::from([(
                "constrained_decoding_start".to_string(),
                "first_token".to_string(),
            )]))
            .health_config(health_checks_off())
            .build(),
    );
    let context = common::grpc_harness::grpc_test_context_with_tokenizer(config, MODEL, tokenizer);
    // The mock engine dials while the gateway binds and handshakes, as a real
    // one would.
    let (engine, router) = tokio::join!(
        connect_to_frontend(
            &fixture.handshake,
            EngineId::from_engine_index(0),
            default_ready_response(),
        ),
        async {
            let context = context.await;
            let router = common::grpc_harness::grpc_router(
                &context,
                vec![Arc::clone(&worker) as Arc<dyn Worker>],
            )
            .await;
            let deadline = tokio::time::Instant::now() + Duration::from_secs(60);
            while !matches!(worker.engine_connection().await, Ok(Some(_))) {
                assert!(
                    tokio::time::Instant::now() < deadline,
                    "ZMQ handshake never completed against the mock engine"
                );
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            router
        },
    );
    let (mut input, mut output) = engine.expect("the mock engine connects").split();
    // The engine's whole answer to a request: one token, then the stop.
    let answer = |request_id: &str| {
        EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 0,
            outputs: vec![EngineCoreOutput {
                request_id: request_id.into(),
                new_token_ids: vec![1],
                finish_reason: Some(EngineCoreFinishReason::Stop),
                ..Default::default()
            }],
            finished_requests: Some(BTreeSet::from([request_id.to_string()])),
            ..Default::default()
        })
    };

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Grammar {
        /// A forced call on the older registry's parser: led with the thought for the
        /// worker's start where the parser has a reasoning prefix, sent as built otherwise.
        LedCall,
        /// A response schema on a model without a table: sent as it is.
        BareSchema,
        /// No grammar at all.
        None,
    }
    let chat = |stream: bool, grammar: Grammar| -> openai_protocol::chat::ChatCompletionRequest {
        let mut body = serde_json::json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "Hello world"}],
            "max_tokens": OUTPUT_TOKENS,
            "stream": stream,
        });
        match grammar {
            Grammar::LedCall => {
                body["tools"] = serde_json::json!([{"type": "function", "function": {
                    "name": "get_weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                }}]);
                body["tool_choice"] = serde_json::json!("required");
            }
            Grammar::BareSchema => {
                body["response_format"] = serde_json::json!({
                    "type": "json_schema",
                    "json_schema": {"name": "weather", "schema": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    }},
                });
            }
            Grammar::None => {}
        }
        serde_json::from_value(body).expect("a chat request")
    };
    let meta = test_meta();
    for (stream, grammar) in [
        (false, Grammar::LedCall),
        (true, Grammar::LedCall),
        (false, Grammar::BareSchema),
        (true, Grammar::BareSchema),
        (false, Grammar::None),
        (true, Grammar::None),
    ] {
        let mut request = router.route_chat(None, &meta, Arc::new(chat(stream, grammar)), MODEL);
        // A streamed answer's response goes out once the request is at the
        // engine, before the engine answers; a non-streamed one only after.
        let (inbound, early) = if stream {
            let response = (&mut request).await;
            (input.recv().await, Some(response))
        } else {
            let inbound = tokio::select! {
                inbound = input.recv() => inbound,
                response = &mut request => {
                    let status = response.status();
                    let body = axum::body::to_bytes(response.into_body(), 1 << 16)
                        .await
                        .expect("response body");
                    panic!(
                        "answered before the engine saw it ({grammar:?}): {status} {}",
                        String::from_utf8_lossy(&body)
                    );
                }
            };
            (inbound, None)
        };
        let sent = match inbound.expect("the engine's next inbound") {
            EngineInbound::Add(sent) => sent,
            other => {
                panic!("expected an add-request (stream {stream}, {grammar:?}), got {other:?}")
            }
        };
        let constrained = sent
            .sampling_params
            .as_ref()
            .and_then(|params| params.structured_outputs.as_ref())
            .is_some();
        assert_eq!(
            constrained,
            grammar != Grammar::None,
            "stream {stream}, {grammar:?}: the grammar rides with the request"
        );
        assert_eq!(
            sent.reasoning_ended,
            (led && grammar == Grammar::LedCall).then_some(true),
            "stream {stream}, {grammar:?} ({parser}): only a grammar the gateway led for the first token says the gate is passed"
        );
        // The engine answers, and the request completes as any other.
        output
            .send_outputs(&answer(&sent.request_id))
            .await
            .expect("the answer is sent");
        let response = match early {
            Some(response) => response,
            None => (&mut request).await,
        };
        assert_eq!(
            response.status(),
            http::StatusCode::OK,
            "stream {stream}, {grammar:?}"
        );
        let body = axum::body::to_bytes(response.into_body(), 1 << 20)
            .await
            .expect("response body");
        let text = String::from_utf8_lossy(&body);
        if stream {
            assert!(
                text.contains("data: [DONE]") && !text.contains("\"error\""),
                "stream {stream}, {grammar:?}: {text}"
            );
        } else {
            assert!(
                text.contains("\"choices\""),
                "stream {stream}, {grammar:?}: {text}"
            );
        }
    }
}

/// A completion budget the window could never hold is refused at the gateway
/// on the direct ZMQ lane too, where no engine frontend sits behind the
/// gateway to refuse it: `400 context_length_exceeded` naming the window,
/// the budget and the field, before the engine is asked; a budget that fits
/// is served.
#[tokio::test]
#[serial]
async fn a_budget_beyond_the_window_is_refused_before_the_engine_over_zmq() {
    const WINDOW: u32 = 64;
    let fixture = zmq_fixture();
    start_mock_zmq_engines(&fixture.handshake, 1);
    let config = grpc_router_config()
        .regular_mode(vec![])
        .random_policy()
        .worker_startup_timeout_secs(5)
        .worker_startup_check_interval_secs(1)
        .max_concurrent_requests(64)
        .queue_timeout_secs(60)
        .disable_retries()
        .build_unchecked();
    let worker = Arc::new(
        BasicWorkerBuilder::new(fixture.worker_url.clone())
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Zmq)
            .runtime_type(RuntimeType::Vllm)
            .zmq_handshake_address(fixture.handshake.clone())
            .zmq_request_timeout(Duration::from_secs(60))
            .model(ModelCard::new(MODEL).with_context_length(WINDOW))
            .health_config(health_checks_off())
            .build(),
    );
    let router =
        build_grpc_router(config, MODEL, vec![Arc::clone(&worker) as Arc<dyn Worker>]).await;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(60);
    while !matches!(worker.engine_connection().await, Ok(Some(_))) {
        assert!(
            tokio::time::Instant::now() < deadline,
            "ZMQ handshake never completed against the mock engine"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let chat = |max_tokens: u32| -> openai_protocol::chat::ChatCompletionRequest {
        serde_json::from_value(serde_json::json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "Hello world"}],
            "max_tokens": max_tokens,
        }))
        .expect("a chat request")
    };

    let response = router
        .route_chat(None, &test_meta(), Arc::new(chat(WINDOW + 1)), MODEL)
        .await;
    assert_eq!(response.status(), http::StatusCode::BAD_REQUEST);
    let body = axum::body::to_bytes(response.into_body(), 1 << 16)
        .await
        .expect("response body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("a json error");
    assert_eq!(json["error"]["code"], "context_length_exceeded", "{json}");
    let message = json["error"]["message"].as_str().expect("message");
    assert!(
        message.contains(&format!("{WINDOW} tokens"))
            && message.contains(&format!("{} tokens for the completion", WINDOW + 1))
            && message.contains("max_tokens"),
        "the refusal names the window, the budget and the field: {message}"
    );

    let response = router
        .route_chat(None, &test_meta(), Arc::new(chat(WINDOW)), MODEL)
        .await;
    assert_eq!(response.status(), http::StatusCode::OK);
}

/// Usage over the direct ZMQ lane, on every route: the prompt count is the
/// number of ids the gateway sent when the engine's first output carries no
/// prefill stats (an engine's silence is not a zero), and the engine's own
/// count once it reports one. The engine is a raw mock EngineCore answering
/// each request with one token and a stop, with the stats or without, and
/// the ids it was sent are read off its inbound add.
#[tokio::test]
#[serial]
async fn usage_prompt_count_over_zmq_is_the_gateways_until_the_engine_reports_one() {
    use std::collections::BTreeSet;

    use engine_zmq_client::{
        mock_engine::{connect_to_frontend, default_ready_response, EngineInbound},
        protocol::vllm::{
            output::{
                EngineCoreFinishReason, EngineCoreOutput, EngineCoreOutputs, RequestBatchOutputs,
            },
            stats::PrefillStats,
        },
        EngineId,
    };
    use llm_tokenizer::{mock::MockTokenizer, traits::Tokenizer};
    use openai_protocol::{
        chat::ChatCompletionRequest, completion::CompletionRequest, messages::CreateMessageRequest,
        responses::ResponsesRequest,
    };

    let fixture = zmq_fixture();
    let config = grpc_router_config()
        .regular_mode(vec![])
        .random_policy()
        .worker_startup_timeout_secs(5)
        .worker_startup_check_interval_secs(1)
        .max_concurrent_requests(64)
        .queue_timeout_secs(60)
        .disable_retries()
        .build_unchecked();
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
    let worker = Arc::new(
        BasicWorkerBuilder::new(fixture.worker_url.clone())
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Zmq)
            .runtime_type(RuntimeType::Vllm)
            .zmq_handshake_address(fixture.handshake.clone())
            .zmq_request_timeout(Duration::from_secs(60))
            .model(ModelCard::new(MODEL))
            .health_config(health_checks_off())
            .build(),
    );
    let context = common::grpc_harness::grpc_test_context_with_tokenizer(config, MODEL, tokenizer);
    let (engine, router) = tokio::join!(
        connect_to_frontend(
            &fixture.handshake,
            EngineId::from_engine_index(0),
            default_ready_response(),
        ),
        async {
            let context = context.await;
            let router = common::grpc_harness::grpc_router(
                &context,
                vec![Arc::clone(&worker) as Arc<dyn Worker>],
            )
            .await;
            let deadline = tokio::time::Instant::now() + Duration::from_secs(60);
            while !matches!(worker.engine_connection().await, Ok(Some(_))) {
                assert!(
                    tokio::time::Instant::now() < deadline,
                    "ZMQ handshake never completed against the mock engine"
                );
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            router
        },
    );
    let (mut input, mut output) = engine.expect("the mock engine connects").split();
    // The engine's whole answer to a request: one token and the stop, the
    // prefill stats as the case says.
    let answer = |request_id: &str, reported: Option<u32>| {
        EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 0,
            outputs: vec![EngineCoreOutput {
                request_id: request_id.into(),
                new_token_ids: vec![1],
                finish_reason: Some(EngineCoreFinishReason::Stop),
                prefill_stats: reported.map(|num_prompt_tokens| PrefillStats {
                    num_prompt_tokens,
                    num_computed_tokens: num_prompt_tokens,
                    ..Default::default()
                }),
                ..Default::default()
            }],
            finished_requests: Some(BTreeSet::from([request_id.to_string()])),
            ..Default::default()
        })
    };
    let meta = test_meta();
    let user = "Hello world";
    for route in [
        "chat",
        "chat stream",
        "completions",
        "messages",
        "responses",
        "generate",
    ] {
        for reported in [None, Some(5)] {
            let stream = route == "chat stream";
            let mut request = match route {
                "chat" | "chat stream" => {
                    let mut body = serde_json::json!({
                        "model": MODEL,
                        "messages": [{"role": "user", "content": user}],
                        "max_tokens": 2,
                        "stream": stream,
                    });
                    if stream {
                        body["stream_options"] = serde_json::json!({"include_usage": true});
                    }
                    let body: ChatCompletionRequest =
                        serde_json::from_value(body).expect("a chat request");
                    router.route_chat(None, &meta, Arc::new(body), MODEL)
                }
                "completions" => {
                    let body: CompletionRequest = serde_json::from_value(serde_json::json!({
                        "model": MODEL,
                        "prompt": user,
                        "max_tokens": 2,
                    }))
                    .expect("a completion request");
                    router.route_completion(None, &meta, body, MODEL)
                }
                "messages" => {
                    let body: CreateMessageRequest = serde_json::from_value(serde_json::json!({
                        "model": MODEL,
                        "max_tokens": 2,
                        "messages": [{"role": "user", "content": user}],
                    }))
                    .expect("a messages request");
                    router.route_messages(None, &meta, Arc::new(body), MODEL)
                }
                "responses" => {
                    let body: ResponsesRequest = serde_json::from_value(serde_json::json!({
                        "model": MODEL,
                        "input": user,
                        "store": false,
                        "max_output_tokens": 2,
                    }))
                    .expect("a responses request");
                    router.route_responses(None, &meta, body, MODEL)
                }
                "generate" => {
                    let body: GenerateRequest = serde_json::from_value(serde_json::json!({
                        "model": MODEL,
                        "text": user,
                        "sampling_params": {"max_new_tokens": 2},
                    }))
                    .expect("a generate request");
                    router.route_generate(None, &meta, body, MODEL)
                }
                other => panic!("no such route: {other}"),
            };
            // A streamed answer's response goes out once the request is at
            // the engine, before the engine answers; a plain one only after.
            let (inbound, early) = if stream {
                let response = (&mut request).await;
                (input.recv().await, Some(response))
            } else {
                let inbound = tokio::select! {
                    inbound = input.recv() => inbound,
                    response = &mut request => {
                        let status = response.status();
                        let body = axum::body::to_bytes(response.into_body(), 1 << 16)
                            .await
                            .expect("response body");
                        panic!(
                            "{route}: answered before the engine saw it: {status} {}",
                            String::from_utf8_lossy(&body)
                        );
                    }
                };
                (inbound, None)
            };
            let sent = match inbound.expect("the engine's next inbound") {
                EngineInbound::Add(sent) => sent,
                other => panic!("{route}: expected an add-request, got {other:?}"),
            };
            let sent_ids = sent.prompt_token_ids.as_ref().map_or(0, Vec::len);
            assert!(sent_ids > 0, "{route}: the gateway sends the prompt's ids");
            let expected = reported.map_or(sent_ids as u64, u64::from);
            output
                .send_outputs(&answer(&sent.request_id, reported))
                .await
                .expect("the answer is sent");
            let response = match early {
                Some(response) => response,
                None => (&mut request).await,
            };
            assert_eq!(response.status(), http::StatusCode::OK, "{route}");
            let body = axum::body::to_bytes(response.into_body(), 1 << 20)
                .await
                .expect("response body");
            let text = String::from_utf8_lossy(&body);
            let usage: serde_json::Value = if stream {
                // The usage rides the last data chunk before `[DONE]`.
                text.lines()
                    .filter_map(|line| line.strip_prefix("data: "))
                    .filter_map(|data| serde_json::from_str::<serde_json::Value>(data).ok())
                    .rfind(|chunk| !chunk["usage"].is_null())
                    .unwrap_or_else(|| panic!("{route}: no usage chunk in {text}"))
            } else {
                serde_json::from_str(&text)
                    .unwrap_or_else(|error| panic!("{route}: {error} in {text}"))
            };
            let prompt_tokens = [
                "/usage/prompt_tokens",
                "/usage/input_tokens",
                "/meta_info/prompt_tokens",
                "/0/meta_info/prompt_tokens",
            ]
            .iter()
            .find_map(|pointer| usage.pointer(pointer))
            .and_then(serde_json::Value::as_u64)
            .unwrap_or_else(|| panic!("{route}: no prompt count in {usage}"));
            assert_eq!(
                prompt_tokens, expected,
                "{route}, prefill stats {reported:?}: the usage's prompt count is the gateway's \
                 {sent_ids} ids unless the engine reports its own"
            );
        }
    }
}

/// What the gateway's connector is handed for a worker of `worker_type` on
/// `fixture`'s sockets, as the worker's handshake driver fills it in.
fn zmq_link(fixture: &ZmqFixture, worker_type: WorkerType, engines: Option<usize>) -> ZmqLink {
    ZmqLink {
        pinned_by_rank: false,
        base_url: fixture.worker_url.clone(),
        model_id: MODEL.to_string(),
        runtime: RuntimeType::Vllm,
        worker_type,
        handshake_address: Some(fixture.handshake.clone()),
        engine_count: engines,
        startup: Duration::from_secs(60),
        request_timeout: None,
    }
}

/// Each case needs a fresh process because the gateway reads its settings once.
#[tokio::test]
async fn tokenspeed_checks_session_settings_before_the_zmq_handshake() {
    const EXPECTED: &str = "SMG_TEST_CACHE_SESSION_REGISTRATION_ERROR";
    if let Ok(expected) = std::env::var(EXPECTED) {
        let mut link = zmq_link(&zmq_fixture(), WorkerType::Regular, None);
        link.runtime = RuntimeType::TokenSpeed;
        link.base_url = "invalid-worker-url".to_owned();
        let error = BackendConnector.connect_zmq(link).await.err().unwrap();
        assert!(error.contains(&expected), "{error}");
        return;
    }

    let thread = std::thread::current();
    for (mode, header, expected) in [
        ("on", "thread-id", "SMG_TOKENSPEED_SESSION_CACHE must be"),
        (
            "demote",
            "bad name",
            "invalid SMG_TOKENSPEED_SESSION_ID_HEADER",
        ),
        ("off", "bad name", "ZMQ worker URL must be"),
    ] {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", thread.name().unwrap(), "--nocapture"])
            .env("SMG_TOKENSPEED_SESSION_CACHE", mode)
            .env("SMG_TOKENSPEED_SESSION_ID_HEADER", header)
            .env_remove("SMG_TOKENSPEED_PARENT_SESSION_ID_HEADER")
            .env(EXPECTED, expected)
            .status()
            .unwrap();
        assert!(status.success(), "mode={mode}, header={header}");
    }
}

/// The gateway's connector checks the role each engine declared against the
/// worker's once the handshake has landed: an engine that takes whole
/// requests is refused behind a worker registered as a decode worker.
#[tokio::test]
#[serial]
async fn the_gateways_connector_refuses_an_engine_of_another_role() {
    let fixture = zmq_fixture();
    start_mock_zmq_engines(&fixture.handshake, 1);

    let refusal = BackendConnector
        .connect_zmq(zmq_link(&fixture, WorkerType::Decode, None))
        .await
        .err()
        .expect("a whole-request engine behind a decode worker");
    assert!(
        refusal.contains("declared disaggregation role"),
        "{refusal}"
    );
}

/// The gateway's connector hands the worker's engine count to the handshake:
/// a link told two engines connects both, where two engines that declare no
/// group would each be taken alone.
#[tokio::test]
#[serial]
async fn the_gateways_connector_hands_the_engine_count_to_the_handshake() {
    let fixture = zmq_fixture();
    start_mock_zmq_engines(&fixture.handshake, 2);

    let connection = BackendConnector
        .connect_zmq(zmq_link(&fixture, WorkerType::Regular, Some(2)))
        .await
        .expect("two engines behind a link told two");
    let client = connection
        .downcast_arc::<BackendClient>()
        .expect("the gateway's own client");
    assert_eq!(client.connected_engines(), Some(2));
}

/// Rank workers pin each request to their rank, and vLLM matches a pin
/// against the engine's ZMQ index. A group indexed from 2 has no engine a
/// pin to rank 0 or 1 reaches, so the connector refuses it for rank workers
/// and still connects it for a grouped worker.
#[tokio::test]
#[serial]
async fn the_gateways_connector_refuses_rank_workers_a_group_their_pins_do_not_reach() {
    let fixture = zmq_fixture();
    start_mock_zmq_engines_from(&fixture.handshake, 2, 2, Duration::ZERO);
    let refusal = BackendConnector
        .connect_zmq(ZmqLink {
            pinned_by_rank: true,
            ..zmq_link(&fixture, WorkerType::Regular, Some(2))
        })
        .await
        .err()
        .expect("rank workers behind a group indexed from 2");
    assert!(
        refusal.contains("reaches only 0 of the 2 engines"),
        "{refusal}"
    );

    let fixture = zmq_fixture();
    start_mock_zmq_engines_from(&fixture.handshake, 2, 2, Duration::ZERO);
    BackendConnector
        .connect_zmq(zmq_link(&fixture, WorkerType::Regular, Some(2)))
        .await
        .expect("a grouped worker takes the same group");

    let fixture = zmq_fixture();
    start_mock_zmq_engines(&fixture.handshake, 2);
    BackendConnector
        .connect_zmq(ZmqLink {
            pinned_by_rank: true,
            ..zmq_link(&fixture, WorkerType::Regular, Some(2))
        })
        .await
        .expect("rank workers behind a group indexed from 0");
}
