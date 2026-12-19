//! The gRPC listener under TLS: who connects, what each client may call,
//! and what a change of the files does to a connection.
//!
//! Each test starts the vLLM servicer over the mock engine, with the files
//! of a test authority. The router dials it as the gateway does, through
//! the gateway's own channel.

use std::{collections::BTreeSet, time::Instant};

use engine_zmq_client::{
    mock_engine::{
        connect_to_frontend, default_ready_response, EngineInbound, MockEngineInput,
        MockEngineOutput,
    },
    protocol::{
        handshake::EngineCoreReadyResponse,
        vllm::output::{
            EngineCoreFinishReason, EngineCoreOutput, EngineCoreOutputs, RequestBatchOutputs,
        },
    },
    EngineId,
};
use smg_grpc_client::{
    common_proto as common, connect_channel_with_tls, vllm_proto as vllm,
    vllm_proto::vllm_engine_client::VllmEngineClient, Channel,
};
use smg_peer_tls::{
    testing::{
        any_name, bare_client, lines, Authority, Issued, Pair, PlainFiles, ENGINE, H2, ROUTER,
    },
    Connector, Refusal, POLL_INTERVAL,
};
use tokio::io::AsyncReadExt;
use tokio_rustls::TlsConnector;
use tonic::Code;
use tonic_health::pb::{health_client::HealthClient, HealthCheckRequest};

use super::*;
use crate::{
    testing::{handshake_address, servicer_config, Bounded},
    ServicerConfig, VllmModelInfo, VllmServicerConfig, VllmServicerServer,
};

/// A client that is no router: an operator, with a list of its own.
const OPERATOR: &str = "spiffe://example/operator";
/// A client the listener has no rule for.
const STRANGER: &str = "spiffe://example/gateway";

const GENERATE: &str = "/vllm.grpc.engine.VllmEngine/Generate";
const FLUSH_CACHE: &str = "/vllm.grpc.engine.VllmEngine/FlushCache";

/// What a router calls on an engine: every method of the service but the
/// three that change the engine for everyone (the cache flush and the two
/// of the profiler).
const ROUTER_METHODS: [&str; 9] = [
    GENERATE,
    "/vllm.grpc.engine.VllmEngine/Embed",
    "/vllm.grpc.engine.VllmEngine/Abort",
    "/vllm.grpc.engine.VllmEngine/HealthCheck",
    "/vllm.grpc.engine.VllmEngine/GetModelInfo",
    "/vllm.grpc.engine.VllmEngine/GetServerInfo",
    "/vllm.grpc.engine.VllmEngine/GetLoads",
    "/vllm.grpc.engine.VllmEngine/GetTokenizer",
    "/vllm.grpc.engine.VllmEngine/SubscribeKvEvents",
];

/// How long a change of the files may take to close a connection in a
/// test: the watch's poll, for a system whose file events come late, and a
/// margin for a busy machine.
const CHANGE_LIMIT: Duration = Duration::from_secs(POLL_INTERVAL.as_secs() + 10);

/// A client of the listener: its certificate, and its own files.
struct Client {
    issued: Issued,
    files: PlainFiles,
}

impl Client {
    /// A client named `name` under `authority`, which trusts `engine`.
    fn new(authority: &Authority, name: &str, engine: &Issued) -> Self {
        let issued = authority.issue(name);
        let files = PlainFiles::new(authority, &issued, &[&issued.serial, &engine.serial]);
        Self { issued, files }
    }

    fn connector(&self) -> Connector {
        self.files
            .trust()
            .connector(Names::one_of([ENGINE]).expect("names"), H2)
            .expect("a connector")
    }
}

/// The servicer under TLS over a mock engine, and the two sides' files.
struct Bed {
    pair: Pair,
    server: VllmServicerServer,
    engine_in: MockEngineInput,
    engine_out: MockEngineOutput,
    _dir: tempfile::TempDir,
}

/// The mock engine's handshake, naming a vLLM release before the cap on
/// distinct stop ids, as the vLLM servicer's own tests name one: no test
/// reads the `VLLM_MAX_STOP_TOKEN_IDS` of the shell that runs it.
fn ready_response() -> EngineCoreReadyResponse {
    EngineCoreReadyResponse {
        vllm_version: "0.33.0".to_string(),
        ..default_ready_response()
    }
}

impl Bed {
    /// The servicer with the router's rule alone.
    async fn start() -> Self {
        Self::start_with(Pair::new(), |_| {}).await
    }

    /// The servicer over the listener's files of `pair`, with the router's
    /// rule and what `change` makes of the setting.
    async fn start_with(pair: Pair, change: impl FnOnce(&mut ServicerTls)) -> Self {
        let dir = tempfile::tempdir().expect("a directory");
        let handshake = handshake_address(dir.path());
        let mut tls = ServicerTls::new(
            pair.listener_files.files(),
            vec![CallerRule::new(ROUTER, ROUTER_METHODS)],
        );
        change(&mut tls);
        let server = VllmServicerServer::start(config(dir.path(), &handshake, tls))
            .expect("the servicer starts");
        let engine =
            connect_to_frontend(&handshake, EngineId::from_engine_index(0), ready_response())
                .await
                .expect("the mock engine handshakes");
        while !server.engine_ready() {
            // A link that failed never comes ready: the wait ends on its
            // error, and says it.
            let failed = server.last_error().expect("the servicer's last error");
            assert_eq!(failed, None, "the engine's link failed");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let (engine_in, engine_out) = engine.split();
        Self {
            pair,
            server,
            engine_in,
            engine_out,
            _dir: dir,
        }
    }

    fn endpoint(&self) -> String {
        format!("grpcs://{}", self.server.address())
    }

    /// The router's channel, dialed as the gateway dials a worker.
    async fn router(&self) -> Channel {
        self.channel(&self.pair.connector(&[ENGINE])).await
    }

    async fn channel(&self, connector: &Connector) -> Channel {
        connect_channel_with_tls(&self.endpoint(), Duration::from_secs(10), connector)
            .await
            .expect("the dial passes")
    }

    /// A bare TCP connection to the listener.
    async fn tcp(&self) -> TcpStream {
        TcpStream::connect(self.server.address())
            .await
            .expect("a TCP connection")
    }

    /// The listener's own answer to a call of `method` by the client of
    /// `connector`, read over HTTP/2 by hand. The gateway's client hands
    /// on a refusal with words of its own, in case a worker repeats an API
    /// key in its answer: the listener's words are read past it.
    async fn answer_to(&self, connector: &Connector, method: &str) -> Status {
        let (stream, _live) = connector
            .connect(self.tcp().await)
            .await
            .expect("the handshake passes");
        let (requests, mut connection) = h2::client::handshake(stream)
            .await
            .expect("the HTTP/2 preface");
        let request = http::Request::post(format!("https://{}{method}", self.server.address()))
            .header("content-type", "application/grpc")
            .header("te", "trailers")
            .body(())
            .expect("a request");
        let call = async {
            let mut requests = requests.ready().await.expect("the connection takes a call");
            let (answer, _body) = requests
                .send_request(request, true)
                .expect("the call is sent");
            answer.await.expect("an answer")
        };
        let head = tokio::select! {
            ended = &mut connection => panic!("the connection ended under the call: {ended:?}"),
            head = call.bounded() => head,
        };
        Status::from_header_map(head.headers()).expect("the answer is a gRPC status")
    }
}

fn config(dir: &std::path::Path, handshake: &str, tls: ServicerTls) -> VllmServicerConfig {
    VllmServicerConfig {
        parallel_config: Default::default(),
        servicer: ServicerConfig {
            tls: Some(tls),
            ..servicer_config(dir, handshake)
        },
        model: VllmModelInfo {
            model_path: "org/model-a".to_string(),
            served_model_name: "served".to_string(),
            tokenizer_path: "org/model-a".to_string(),
            is_generation: true,
            max_context_length: 4096,
            vocab_size: 1024,
            data_parallel_size: 1,
            ..Default::default()
        },
        media_processor: None,
    }
}

fn generate_request(id: &str) -> vllm::GenerateRequest {
    vllm::GenerateRequest {
        request_id: id.to_string(),
        input: Some(vllm::generate_request::Input::Tokenized(
            vllm::TokenizedInput {
                original_text: String::new(),
                input_ids: vec![1, 2, 3],
            },
        )),
        sampling_params: Some(vllm::SamplingParams {
            max_tokens: Some(8),
            ..Default::default()
        }),
        stream: true,
        ..Default::default()
    }
}

/// One step of the mock engine for `request_id`: `tokens`, and the end of
/// the request with `finish`.
fn step(
    request_id: &str,
    tokens: Vec<u32>,
    finish: Option<EngineCoreFinishReason>,
) -> EngineCoreOutputs {
    EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        outputs: vec![EngineCoreOutput {
            request_id: request_id.into(),
            new_token_ids: tokens,
            finish_reason: finish,
            ..Default::default()
        }],
        finished_requests: finish.map(|_| BTreeSet::from([request_id.to_string()])),
        ..Default::default()
    })
}

fn chunk_tokens(response: vllm::GenerateResponse) -> Vec<u32> {
    match response.response {
        Some(vllm::generate_response::Response::Chunk(chunk)) => chunk.token_ids,
        other => panic!("expected a chunk, got {other:?}"),
    }
}

/// Whether the listener turned the connection away: the read ends or fails
/// with no byte of an answer.
async fn turned_away(stream: &mut (impl AsyncReadExt + Unpin)) -> bool {
    let mut byte = [0_u8; 1];
    !matches!(stream.read(&mut byte).bounded().await, Ok(read) if read > 0)
}

/// The code a call ended with, where it did not pass.
fn code_of<T>(answer: Result<T, Status>) -> Option<Code> {
    answer.err().map(|status| status.code())
}

/// The router's whole list reaches the handlers: a streamed generation
/// comes back token by token from the engine, and each other method is
/// answered by its handler, whatever the handler says.
#[tokio::test]
async fn every_method_of_the_router_list_reaches_its_handler() {
    let mut bed = Bed::start().await;
    let mut client = VllmEngineClient::new(bed.router().await);

    let mut stream = client
        .generate(generate_request("r1"))
        .await
        .expect("the call is accepted")
        .into_inner();
    match bed.engine_in.recv().bounded().await.expect("inbound") {
        EngineInbound::Add(request) => assert_eq!(request.request_id, "r1"),
        other => panic!("expected the request, got {other:?}"),
    }
    bed.engine_out
        .send_outputs(&step("r1", vec![10], None))
        .await
        .expect("a step");
    assert_eq!(
        chunk_tokens(
            stream
                .message()
                .bounded()
                .await
                .expect("a chunk")
                .expect("one")
        ),
        [10]
    );
    bed.engine_out
        .send_outputs(&step("r1", vec![11], Some(EngineCoreFinishReason::Length)))
        .await
        .expect("the last step");
    assert_eq!(
        chunk_tokens(
            stream
                .message()
                .bounded()
                .await
                .expect("a chunk")
                .expect("one")
        ),
        [11]
    );
    while stream.message().bounded().await.expect("the end").is_some() {}

    let info = client
        .get_model_info(vllm::GetModelInfoRequest::default())
        .await
        .expect("the model info")
        .into_inner();
    assert_eq!(info.model_path, "org/model-a");
    client
        .health_check(vllm::HealthCheckRequest::default())
        .await
        .expect("the health check");
    client
        .get_server_info(vllm::GetServerInfoRequest::default())
        .await
        .expect("the server info");
    client
        .get_loads(vllm::GetLoadsRequest::default())
        .await
        .expect("the loads");
    client
        .abort(vllm::AbortRequest::default())
        .await
        .expect("the abort of nothing");

    // The three whose handlers refuse this engine's request: the refusal
    // is the handler's own, not the listener's.
    let embed = code_of(client.embed(vllm::EmbedRequest::default()).await);
    assert_ne!(embed, Some(Code::PermissionDenied));
    let tokenizer = code_of(
        client
            .get_tokenizer(common::GetTokenizerRequest::default())
            .await,
    );
    assert_ne!(tokenizer, Some(Code::PermissionDenied));
    let events = code_of(
        client
            .subscribe_kv_events(common::SubscribeKvEventsRequest::default())
            .await,
    );
    assert_ne!(events, Some(Code::PermissionDenied));
    bed.server
        .stop(Duration::from_secs(5))
        .expect("a clean stop");
}

/// A call outside the list of its client's name is refused before any
/// handler, with the client and the method by name. Each name has its own
/// list, and a name with an empty one connects and calls nothing.
#[tokio::test]
async fn a_router_call_to_a_method_outside_the_list_is_refused() {
    let pair = Pair::new();
    let operator = Client::new(&pair.authority, OPERATOR, &pair.listener);
    let idle = Client::new(&pair.authority, "spiffe://example/idle", &pair.listener);
    pair.listener_files.put(
        "allow.txt",
        &lines(&[
            &pair.dialer.serial,
            &operator.issued.serial,
            &idle.issued.serial,
        ]),
    );
    let mut bed = Bed::start_with(pair, |tls| {
        tls.callers.push(CallerRule::new(OPERATOR, [FLUSH_CACHE]));
        tls.callers
            .push(CallerRule::new("spiffe://example/idle", [] as [&str; 0]));
    })
    .await;

    let channel = bed.router().await;
    let mut router = VllmEngineClient::new(channel.clone());
    let refused = router
        .flush_cache(common::FlushCacheRequest::default())
        .await
        .expect_err("a flush by a router");
    assert_eq!(refused.code(), Code::PermissionDenied);
    let said = bed
        .answer_to(&bed.pair.connector(&[ENGINE]), FLUSH_CACHE)
        .await;
    assert_eq!(said.code(), Code::PermissionDenied);
    assert_eq!(
        said.message(),
        format!("{ROUTER} may not call {FLUSH_CACHE}")
    );
    for outside in [
        code_of(
            router
                .start_profile(common::StartProfileRequest::default())
                .await,
        ),
        code_of(
            router
                .stop_profile(common::StopProfileRequest::default())
                .await,
        ),
        // The health service is a method like any other: a rule that does
        // not list it does not serve it.
        code_of(
            HealthClient::new(channel)
                .check(HealthCheckRequest::default())
                .await,
        ),
    ] {
        assert_eq!(outside, Some(Code::PermissionDenied));
    }
    // The connection is the router's still, for what it may call.
    router
        .health_check(vllm::HealthCheckRequest::default())
        .await
        .expect("the health check");
    // No refused call reached the engine.
    let quiet = timeout(Duration::from_millis(200), bed.engine_in.recv()).await;
    assert!(
        quiet.is_err(),
        "the engine heard of a refused call: {quiet:?}"
    );

    // The operator's list is its own: the same flush reaches the handler,
    // which asks the engine, and a generation is what the operator may not
    // call. The flush is left there: the mock engine does not answer it.
    let by_operator = operator.connector();
    let mut operator = VllmEngineClient::new(bed.channel(&by_operator).await);
    {
        let flush = operator.flush_cache(common::FlushCacheRequest::default());
        tokio::pin!(flush);
        let heard = tokio::select! {
            answer = &mut flush => panic!("the flush ended before the engine heard of it: {answer:?}"),
            inbound = bed.engine_in.recv().bounded() => inbound.expect("inbound"),
        };
        assert!(
            matches!(&heard, EngineInbound::Utility(call) if call.method == "reset_prefix_cache"),
            "{heard:?}"
        );
    }
    let refused = operator
        .generate(generate_request("r2"))
        .await
        .expect_err("a generation by an operator");
    assert_eq!(refused.code(), Code::PermissionDenied);
    let said = bed.answer_to(&by_operator, GENERATE).await;
    assert_eq!(said.code(), Code::PermissionDenied);
    assert_eq!(
        said.message(),
        format!("{OPERATOR} may not call {GENERATE}")
    );

    let mut idle = VllmEngineClient::new(bed.channel(&idle.connector()).await);
    let nothing = code_of(idle.health_check(vllm::HealthCheckRequest::default()).await);
    assert_eq!(nothing, Some(Code::PermissionDenied));

    // No refused call reached the engine: the flush was the last it heard.
    let quiet = timeout(Duration::from_millis(200), bed.engine_in.recv()).await;
    assert!(
        quiet.is_err(),
        "the engine heard of a refused call: {quiet:?}"
    );
    bed.server
        .stop(Duration::from_secs(5))
        .expect("a clean stop");
}

/// The listener serves no client outside the peer rules: one with no
/// certificate, one of another authority, one that is not on the allow
/// list, and one whose name has no rule. The router beside them is served.
#[tokio::test]
async fn a_client_without_a_certificate_is_refused() {
    let pair = Pair::new();
    let unlisted = Client::new(&pair.authority, ROUTER, &pair.listener);
    let stranger = Client::new(&pair.authority, STRANGER, &pair.listener);
    let other_authority = Authority::new();
    let foreign = other_authority.issue(ROUTER);
    let foreign_files = PlainFiles::new(
        &pair.authority,
        &foreign,
        &[&foreign.serial, &pair.listener.serial],
    );
    // The stranger and the router of the other authority are on the allow
    // list: the one is refused by its name alone, the other by its chain.
    pair.listener_files.put(
        "allow.txt",
        &lines(&[
            &pair.dialer.serial,
            &stranger.issued.serial,
            &foreign.serial,
        ]),
    );
    let bed = Bed::start_with(pair, |_| {}).await;

    // TLS 1.3 lets a client finish its side before the listener reads its
    // certificate: the refusal reaches it as the end of the connection.
    match TlsConnector::from(bare_client())
        .connect(any_name(), bed.tcp().await)
        .await
    {
        Err(_) => {}
        Ok(mut stream) => assert!(turned_away(&mut stream).await, "no certificate"),
    }

    let foreign_dial = foreign_files
        .trust()
        .connector(Names::one_of([ENGINE]).expect("names"), H2)
        .expect("a connector");
    for (case, connector) in [
        ("another authority", foreign_dial),
        ("not on the allow list", unlisted.connector()),
        ("a name with no rule", stranger.connector()),
    ] {
        match connector.connect(bed.tcp().await).await {
            Err(_) => {}
            Ok((mut stream, _live)) => assert!(turned_away(&mut stream).await, "{case}"),
        }
    }

    let mut router = VllmEngineClient::new(bed.router().await);
    router
        .health_check(vllm::HealthCheckRequest::default())
        .await
        .expect("the router is served");
    bed.server
        .stop(Duration::from_secs(5))
        .expect("a clean stop");
}

/// A connection that sends nothing is dropped when the handshake's time is
/// up, and not before.
#[tokio::test]
async fn a_connection_that_never_handshakes_is_dropped_at_the_timeout() {
    let limit = Duration::from_millis(400);
    let bed = Bed::start_with(Pair::new(), |tls| tls.handshake_timeout = limit).await;
    let mut silent = bed.tcp().await;
    let opened = Instant::now();
    assert!(turned_away(&mut silent).await);
    let held = opened.elapsed();
    assert!(
        held >= limit - Duration::from_millis(50),
        "dropped after {held:?}"
    );
    assert!(held < Duration::from_secs(10), "dropped after {held:?}");
    bed.server
        .stop(Duration::from_secs(5))
        .expect("a clean stop");
}

/// No more handshakes run at once than the bound. With every place held by
/// a connection that sends nothing, a router's dial waits, and it is served
/// once the silent ones ran out of time.
#[tokio::test]
async fn the_handshakes_in_flight_have_a_bound() {
    let limit = Duration::from_millis(1500);
    let bed = Bed::start_with(Pair::new(), |tls| {
        tls.handshake_timeout = limit;
        tls.max_handshakes = 2;
    })
    .await;
    let _silent = (bed.tcp().await, bed.tcp().await);
    let held = Instant::now();
    // Both are in their handshake before the router dials.
    tokio::time::sleep(Duration::from_millis(100)).await;

    let connector = bed.pair.connector(&[ENGINE]);
    let Err(waited) =
        connect_channel_with_tls(&bed.endpoint(), Duration::from_millis(400), &connector).await
    else {
        panic!("a third handshake ran beside the two of the bound");
    };
    assert!(held.elapsed() < limit, "{waited}");

    let mut router = VllmEngineClient::new(bed.router().await);
    assert!(held.elapsed() >= limit - Duration::from_millis(50));
    router
        .health_check(vllm::HealthCheckRequest::default())
        .await
        .expect("the router is served");
    bed.server
        .stop(Duration::from_secs(5))
        .expect("a clean stop");
}

/// A router whose serial number goes on the deny list loses its connection
/// with the call in flight on it, and connects no more. The servicer goes
/// on serving a router that passes.
#[tokio::test]
async fn a_revoked_router_loses_its_connection() {
    let pair = Pair::new();
    let second = Client::new(&pair.authority, ROUTER, &pair.listener);
    pair.listener_files.put(
        "allow.txt",
        &lines(&[&pair.dialer.serial, &second.issued.serial]),
    );
    let mut bed = Bed::start_with(pair, |_| {}).await;
    let mut revoked = VllmEngineClient::new(bed.router().await);
    let mut kept = VllmEngineClient::new(bed.channel(&second.connector()).await);
    let mut stream = revoked
        .generate(generate_request("r1"))
        .await
        .expect("the call is accepted")
        .into_inner();
    assert!(matches!(
        bed.engine_in.recv().bounded().await,
        Ok(EngineInbound::Add(_))
    ));

    bed.pair
        .listener_files
        .put("deny.txt", &lines(&[&bed.pair.dialer.serial]));
    let ended = timeout(CHANGE_LIMIT, stream.message())
        .await
        .expect("the call ends within the limit");
    assert!(ended.is_err(), "the call ended as if served: {ended:?}");

    // A new connection of the same router: the handshake is refused, which
    // a TLS 1.3 client learns at its first call.
    let again = connect_channel_with_tls(
        &bed.endpoint(),
        Duration::from_secs(10),
        &bed.pair.connector(&[ENGINE]),
    )
    .await;
    if let Ok(channel) = again {
        let call = VllmEngineClient::new(channel)
            .health_check(vllm::HealthCheckRequest::default())
            .await;
        assert!(call.is_err(), "a denied router is served");
    }

    kept.health_check(vllm::HealthCheckRequest::default())
        .await
        .expect("the other router keeps its connection");
    bed.server
        .stop(Duration::from_secs(5))
        .expect("a clean stop");
}

/// A client whose serial number goes on the deny list loses a connection
/// it has stopped reading. The task that drives the connection waits in a
/// write then, since the client takes no byte, and the refusal wakes it
/// there as it does in a read.
#[tokio::test]
async fn a_revoked_client_that_reads_nothing_loses_its_connection() {
    use tokio::{io::AsyncWriteExt, time::sleep};

    const LIMIT: Duration = Duration::from_secs(6);
    const WOKEN_WITHIN: Duration = Duration::from_secs(3);

    let pair = Pair::new();
    let listener = TlsListener::load(&ServicerTls::new(
        pair.listener_files.files(),
        vec![CallerRule::new(ROUTER, [GENERATE])],
    ))
    .expect("a listener");
    let tcp = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let address = tcp.local_addr().expect("an address");
    let mut incoming = std::pin::pin!(listener.incoming(tcp));
    // The client: a handshake, and then it reads nothing.
    let dial = async {
        let socket = TcpStream::connect(address).await.expect("a connection");
        pair.connector(&[ENGINE])
            .connect(socket)
            .await
            .expect("a handshake")
    };
    let (_client, accepted) = tokio::join!(dial, incoming.next());
    let mut io = accepted
        .expect("a connection")
        .expect("a client that passes");

    let asked = Instant::now();
    let writing = async {
        let block = [0_u8; 64 * 1024];
        timeout(LIMIT, async {
            loop {
                io.write_all(&block).await?;
                io.flush().await?;
            }
            #[expect(unreachable_code, reason = "the loop ends at the write that fails")]
            io::Result::Ok(())
        })
        .await
    };
    let denying = async {
        // The write is waiting by now: the client's socket is full.
        sleep(Duration::from_millis(500)).await;
        pair.listener_files
            .put("deny.txt", &lines(&[&pair.dialer.serial]));
        listener.trust.reload()
    };
    let (written, _) = tokio::join!(writing, denying);
    let took = asked.elapsed();
    assert!(took < WOKEN_WITHIN, "the refusal woke no write: {took:?}");
    let error = written
        .expect("a write that ends within its limit")
        .expect_err("a write to a refused client");
    assert_eq!(error.kind(), io::ErrorKind::ConnectionAborted);
    assert_eq!(refusal_in(&error), Some(Refusal::Denied));
}

/// The refusal inside the error of a guarded stream.
fn refusal_in(error: &io::Error) -> Option<Refusal> {
    error
        .get_ref()
        .and_then(|inner| inner.downcast_ref::<Refusal>())
        .copied()
}

/// The gateway's keep-alive is an HTTP/2 ping: the listener answers one
/// under TLS as the plain one does.
#[tokio::test]
async fn a_keep_alive_ping_is_answered_over_tls() {
    let bed = Bed::start().await;
    let (stream, _live) = bed
        .pair
        .connector(&[ENGINE])
        .connect(bed.tcp().await)
        .await
        .expect("the handshake passes");
    let (_requests, mut connection) = h2::client::handshake(stream)
        .await
        .expect("the HTTP/2 preface");
    let mut pings = connection.ping_pong().expect("the connection's pings");
    for _ in 0..3 {
        tokio::select! {
            ended = &mut connection => panic!("the connection ended under a ping: {ended:?}"),
            pong = pings.ping(h2::Ping::opaque()).bounded() => {
                pong.expect("the listener answers the ping");
            }
        }
    }
    bed.server
        .stop(Duration::from_secs(5))
        .expect("a clean stop");
}

/// A client whose certificate runs out of date has its connection retired:
/// open still, for the calls in flight on it. The listener serves those to
/// their end and takes no new call on the connection, which the client
/// learns by an `UNAVAILABLE`.
///
/// The listener here is the servicer's, over the health service alone: the
/// test holds its files' trust, to move the clock of the dates' check.
#[tokio::test]
async fn a_retired_connection_finishes_its_calls_and_takes_no_new_one() {
    use tonic_health::ServingStatus;

    const CHECK: &str = "/grpc.health.v1.Health/Check";
    const WATCH: &str = "/grpc.health.v1.Health/Watch";
    // The certificates of a pair are good for an hour.
    const OUT_OF_DATE: Duration = Duration::from_secs(2 * 60 * 60);

    let pair = Pair::new();
    let listener = TlsListener::load(&ServicerTls::new(
        pair.listener_files.files(),
        vec![CallerRule::new(ROUTER, [CHECK, WATCH])],
    ))
    .expect("files that read");
    let tcp = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let address = tcp.local_addr().expect("the port's address");
    let (reporter, health) = tonic_health::server::health_reporter();
    #[expect(clippy::disallowed_methods, reason = "test aborts this server task")]
    let served = tokio::spawn(
        tonic::transport::Server::builder()
            .layer(CallerLayer)
            .add_service(health)
            .serve_with_incoming(listener.incoming(tcp)),
    );

    let channel = connect_channel_with_tls(
        &format!("grpcs://{address}"),
        Duration::from_secs(10),
        &pair.connector(&[ENGINE]),
    )
    .await
    .expect("the dial passes");
    let mut client = HealthClient::new(channel);
    let request = || HealthCheckRequest {
        service: String::new(),
    };
    let mut watch = client
        .watch(request())
        .await
        .expect("the call is accepted")
        .into_inner();
    let status_of = |message: Result<Option<_>, Status>| {
        let message: tonic_health::pb::HealthCheckResponse =
            message.expect("the stream is open").expect("a status");
        message.status
    };
    assert_eq!(
        status_of(watch.message().bounded().await),
        ServingStatus::Serving as i32
    );
    client
        .check(request())
        .await
        .expect("a call on a connection that passes");

    smg_peer_tls::testing::check_dates_ahead(&listener.trust, OUT_OF_DATE);

    let refused = client
        .check(request())
        .await
        .expect_err("a retired connection took a new call");
    assert_eq!(refused.code(), Code::Unavailable, "{refused:?}");
    assert!(
        refused
            .message()
            .contains("is retired, as its certificate ran out of date"),
        "{refused:?}"
    );

    // The call in flight goes on: a change of the status reaches its stream.
    reporter
        .set_service_status("", ServingStatus::NotServing)
        .await;
    assert_eq!(
        status_of(watch.message().bounded().await),
        ServingStatus::NotServing as i32
    );
    served.abort();
}

/// A servicer whose TLS files do not read does not start, and says which
/// file.
#[test]
fn files_that_do_not_read_refuse_the_start() {
    let pair = Pair::new();
    let dir = tempfile::tempdir().expect("a directory");
    let mut files = pair.listener_files.files();
    files.private_key = dir.path().join("no-key.pem");
    let tls = ServicerTls::new(files, vec![CallerRule::new(ROUTER, ROUTER_METHODS)]);
    let config = config(dir.path(), &handshake_address(dir.path()), tls);
    let Err(ServicerError::Startup(reason)) = VllmServicerServer::start(config) else {
        panic!("a servicer without its key starts");
    };
    assert!(
        reason.starts_with("the TLS files of the gRPC listener: "),
        "{reason}"
    );
    assert!(reason.contains("no-key.pem"), "{reason}");
}

/// The setting is checked before anything is read or bound: a client to
/// serve, names that are rules, full method names, positive bounds.
#[test]
fn a_setting_that_cannot_serve_is_refused_by_name() {
    let pair = Pair::new();
    let valid = || {
        ServicerTls::new(
            pair.listener_files.files(),
            vec![CallerRule::new(ROUTER, ROUTER_METHODS)],
        )
    };
    valid().validate().expect("the router's rule");
    ServicerTls {
        callers: vec![
            CallerRule::new("spiffe://example/engine/{model}", [GENERATE]),
            CallerRule::new("spiffe://example/*", [] as [&str; 0]),
        ],
        ..valid()
    }
    .validate()
    .expect("a pattern, a prefix and an empty list");

    let refused = |change: fn(&mut ServicerTls)| {
        let mut tls = valid();
        change(&mut tls);
        let dir = tempfile::tempdir().expect("a directory");
        let config = config(dir.path(), &handshake_address(dir.path()), tls);
        match config.servicer.validate() {
            Err(ServicerError::InvalidConfig(reason)) => reason,
            other => panic!("expected a refused setting, got {other:?}"),
        }
    };
    assert_eq!(
        refused(|tls| tls.callers.clear()),
        "tls.callers must name at least one client"
    );
    assert_eq!(
        refused(|tls| tls.handshake_timeout = Duration::ZERO),
        "tls.handshake_timeout must be positive"
    );
    assert_eq!(
        refused(|tls| tls.max_handshakes = 0),
        "tls.max_handshakes must be positive"
    );
    let name = refused(|tls| tls.callers[0].name = "spiffe://example/*/router".to_string());
    assert!(
        name.starts_with("tls.callers: \"spiffe://example/*/router\": "),
        "{name}"
    );
    for method in [
        "Generate",
        "/Generate",
        "/vllm.grpc.engine.VllmEngine/",
        "//Generate",
        "/a/b/c",
    ] {
        let mut tls = valid();
        tls.callers[0].methods = vec![method.to_string()];
        let Err(ServicerError::InvalidConfig(reason)) = tls.validate() else {
            panic!("{method} passes for a full method name");
        };
        assert_eq!(
            reason,
            format!(
                "tls.callers: {ROUTER:?}: {method:?} is no full method name \
                 (/package.Service/Method)"
            )
        );
    }
}
