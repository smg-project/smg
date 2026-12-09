//! The workers' roles in a disaggregated fleet (`--worker-type`), on the gRPC
//! and the HTTP wire: what each side answers, what it advertises, and the
//! port a prefill worker binds.

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use anyhow::Context as _;
use futures::StreamExt as _;
use mock_worker::{
    config::{Config, ReplayConfig, Role, SchedulerWire},
    drain,
    grpc::{serve_with_listener, serve_with_listeners_until},
    http, script,
};
use prost::Message as _;
use serde_json::{json, Value};
use smg_grpc_client::{
    sglang_encoder_proto as sg_enc,
    sglang_managed::{proto as epd, LAYOUT, VERSION},
    sglang_proto as sg, tokenspeed_encoder_proto as enc, tokenspeed_proto as ts,
    vllm_proto as vllm, SglangSchedulerClient, TokenSpeedSchedulerClient,
};
use tokio::{
    io::AsyncReadExt,
    net::{TcpListener, TcpStream},
};
use tonic::transport::Channel;
use ts::generate_response::Response as GenResp;

mod common;
use common::{free_port, generate};

/// Serve one canned worker of `role` on a free port, as worker 0 of its
/// process (its gRPC port is the base port, so its bootstrap port is the
/// base bootstrap port): the worker's port and its task.
async fn serve(
    role: Role,
    bootstrap_base_port: Option<u16>,
    pairing_protocol: Option<&str>,
) -> anyhow::Result<(u16, tokio::task::JoinHandle<()>)> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .context("bind a free port")?;
    let port = listener.local_addr().context("listener address")?.port();
    let cfg = Config {
        model_id: "roles-test".to_string(),
        grpc_base_port: port,
        grpc_count: 1,
        output_tokens: 3,
        role: Some(role),
        bootstrap_base_port,
        pairing_protocol: pairing_protocol.map(str::to_string),
        ..Config::default()
    };
    #[expect(
        clippy::disallowed_methods,
        reason = "the test reads the end of the task or leaves it to the test process"
    )]
    let server = tokio::spawn(serve_with_listener(Arc::new(cfg), listener));
    Ok((port, server))
}

/// The gateway's client of the worker on `port`.
async fn connect(port: u16) -> anyhow::Result<TokenSpeedSchedulerClient> {
    TokenSpeedSchedulerClient::connect(&format!("http://127.0.0.1:{port}"))
        .await
        .map_err(anyhow::Error::from_boxed)
        .context("connect to the mock worker")
}

/// The gateway's client of a worker by `serve` that binds no bootstrap port,
/// and the worker's name.
async fn start(
    role: Role,
    pairing_protocol: Option<&str>,
) -> anyhow::Result<(TokenSpeedSchedulerClient, String)> {
    let (port, _) = serve(role, None, pairing_protocol).await?;
    Ok((connect(port).await?, format!("grpc:{port}")))
}

const BOOTSTRAP_PORT_DRAWS: usize = 3;

/// What `start` gives on a bootstrap port that `draw` drew, and that port.
/// Nothing holds a port between its draw and the worker's bind: where another
/// socket takes it meanwhile the worker stops at its bind and `start` gives
/// nothing, so the start is tried on a newly drawn port, on
/// `BOOTSTRAP_PORT_DRAWS` ports at most. An error of a start is handed up.
async fn on_a_bootstrap_port<T, Fut>(
    mut draw: impl FnMut() -> anyhow::Result<u16>,
    start: impl Fn(u16) -> Fut,
) -> anyhow::Result<(u16, T)>
where
    Fut: std::future::Future<Output = anyhow::Result<Option<T>>>,
{
    for _ in 0..BOOTSTRAP_PORT_DRAWS {
        let port = draw()?;
        if let Some(started) = start(port).await? {
            return Ok((port, started));
        }
    }
    anyhow::bail!("the worker stopped on each of {BOOTSTRAP_PORT_DRAWS} drawn bootstrap ports")
}

/// What the end of a worker's task says of its start: nothing started where
/// the worker returned, and a panic is handed up. A worker returns where it
/// could not bind a port, and for other reasons of its own as well (a script
/// that does not load, a capture file that does not open): it names the
/// cause in its error log alone, so every such return reads the same here.
/// A start asks it ahead of an answer it got: a stopped worker gave its port
/// back, and another worker may answer there.
async fn stopped<T>(server: tokio::task::JoinHandle<()>) -> anyhow::Result<Option<T>> {
    server.await.context("the worker's task")?;
    Ok(None)
}

/// The server info of a prefill worker by `serve` on `bootstrap_port`, or
/// nothing where the worker stopped before it answered.
async fn start_answering(bootstrap_port: u16) -> anyhow::Result<Option<ts::GetServerInfoResponse>> {
    let (port, server) = serve(Role::Prefill, Some(bootstrap_port), None).await?;
    let info = async {
        let client = connect(port).await?;
        client.get_server_info().await.context("server info")
    }
    .await;
    if server.is_finished() {
        return stopped(server).await;
    }
    info.map(Some)
}

fn request(id: &str, input_ids: &[u32], stream: bool) -> ts::GenerateRequest {
    ts::GenerateRequest {
        request_id: id.to_string(),
        tokenized: Some(ts::TokenizedInput {
            input_ids: input_ids.to_vec(),
            original_text: String::new(),
        }),
        sampling_params: Some(ts::SamplingParams::default()),
        stream,
        ..Default::default()
    }
}

/// The request with the rendezvous the gateway mints for a disaggregated
/// pair on this wire: the prefill side's bootstrap server and a room.
fn rendezvous(req: ts::GenerateRequest, port: i32) -> ts::GenerateRequest {
    rendezvous_room(req, port, 7)
}

/// The request with a rendezvous naming `room` at the bootstrap `port`.
fn rendezvous_room(mut req: ts::GenerateRequest, port: i32, room: i64) -> ts::GenerateRequest {
    req.kv_bootstrap_info = Some(ts::KvBootstrapInfo {
        bootstrap_host: "127.0.0.1".to_string(),
        bootstrap_port: port,
        bootstrap_room: room,
    });
    req
}

/// Serve one canned worker of `role` on the SGLang wire, on a free port:
/// the gateway's client for that wire.
async fn start_sglang(role: Role) -> anyhow::Result<SglangSchedulerClient> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .context("bind a free port")?;
    let port = listener.local_addr().context("listener address")?.port();
    let cfg = Config {
        model_id: "roles-test".to_string(),
        grpc_base_port: port,
        grpc_count: 1,
        output_tokens: 3,
        role: Some(role),
        grpc_wire: SchedulerWire::Sglang,
        ..Config::default()
    };
    #[expect(
        clippy::disallowed_methods,
        reason = "the server serves until the test process exits"
    )]
    let _server = tokio::spawn(serve_with_listener(Arc::new(cfg), listener));
    let client = SglangSchedulerClient::connect(&format!("http://127.0.0.1:{port}"))
        .await
        .map_err(anyhow::Error::from_boxed)
        .context("connect to the mock worker")?;
    Ok(client)
}

/// The SGLang wire's request with a rendezvous naming `room` at the
/// bootstrap port the gateway would name.
fn sglang_request(id: &str, room: i32) -> sg::GenerateRequest {
    sg::GenerateRequest {
        request_id: id.to_string(),
        tokenized: Some(sg::TokenizedInput {
            input_ids: vec![1, 2, 3],
            original_text: String::new(),
        }),
        sampling_params: Some(sg::SamplingParams::default()),
        disaggregated_params: Some(sg::DisaggregatedParams {
            bootstrap_host: "127.0.0.1".to_string(),
            bootstrap_port: 8998,
            bootstrap_room: room,
        }),
        ..Default::default()
    }
}

/// A server-arg value as a string: what the gateway flattens into a label.
fn server_arg(info: &ts::GetServerInfoResponse, key: &str) -> Option<String> {
    let value = info.server_args.as_ref()?.fields.get(key)?;
    match value.kind.as_ref()? {
        prost_types::value::Kind::StringValue(s) => Some(s.clone()),
        prost_types::value::Kind::NumberValue(n) => Some(n.to_string()),
        other => Some(format!("{other:?}")),
    }
}

#[tokio::test]
async fn a_prefill_worker_answers_the_prompt_side_alone_and_leaves_the_script_to_decode() {
    let (client, name) = start(Role::Prefill, None).await.expect("the worker starts");
    // The answer a test states is the decode side's: a prefill worker given
    // it keeps it where it is.
    let scripted = script::Answer::parse(&json!({"output_ids": [7, 8, 9]})).expect("an answer");
    script::enqueue(&name, vec![scripted]).expect("a known worker");

    for stream in [true, false] {
        let frames = generate(
            &client,
            rendezvous(request("pd-1", &[1, 2, 3, 4, 5], stream), 8998),
        )
        .await
        .expect("the worker answers");
        assert_eq!(
            frames.len(),
            1,
            "the prompt side's completion alone: {frames:?}"
        );
        let Some(GenResp::Complete(complete)) = &frames[0].response else {
            panic!("a Complete, not {:?}", frames[0]);
        };
        assert_eq!(frames[0].request_id, "pd-1");
        assert!(complete.output_ids.is_empty(), "no output: {complete:?}");
        assert_eq!(
            (
                complete.prompt_tokens,
                complete.completion_tokens,
                complete.cached_tokens
            ),
            (5, 0, 0)
        );
        assert_eq!(complete.finish_reason, "stop");
    }
    let state = script::status(&name).expect("a known worker");
    assert_eq!(
        (
            state["queued"].as_u64(),
            state["hits"].as_u64(),
            state["misses"].as_u64()
        ),
        (Some(1), Some(0), Some(0)),
        "the scripted answer waits for the decode side, and no miss is counted: {state}"
    );
}

/// The `stall_ms` of a scripted line is the decode side's as well: a prefill
/// worker never takes the line, so on either wire its completion comes long
/// before the hold would end and the line stays queued.
#[tokio::test]
async fn a_prefill_worker_answers_ahead_of_the_stall_its_scripted_line_states() {
    // A minute of hold that no prefill worker reads: each answer is awaited
    // a third of it at most.
    let bound = Duration::from_secs(20);

    let (client, name) = start(Role::Prefill, None)
        .await
        .expect("the gRPC worker starts");
    let stalled = script::Answer::parse(&json!({"output_ids": [7, 8, 9], "stall_ms": 60_000}))
        .expect("an answer");
    script::enqueue(&name, vec![stalled]).expect("a known worker");
    let frames = tokio::time::timeout(
        bound,
        generate(
            &client,
            rendezvous(request("pd-stall", &[1, 2, 3], true), 8998),
        ),
    )
    .await
    .expect("a gRPC prefill worker answers ahead of the stalled line")
    .expect("the worker answers");
    assert_eq!(
        frames.len(),
        1,
        "the prompt side's completion alone: {frames:?}"
    );
    let Some(GenResp::Complete(complete)) = &frames[0].response else {
        panic!("a Complete, not {:?}", frames[0]);
    };
    assert!(complete.output_ids.is_empty(), "no output: {complete:?}");
    assert_eq!(complete.finish_reason, "stop");
    let state = script::status(&name).expect("a known worker");
    assert_eq!(
        state["queued"].as_u64(),
        Some(1),
        "the stalled line is not taken: {state}"
    );

    let (bootstrap_port, (http_client, base, http_name)) =
        on_a_bootstrap_port(free_port, start_http_prefill)
            .await
            .expect("the HTTP worker starts");
    let stalled = script::Answer::parse(&json!({"output_text": "apricot", "stall_ms": 60_000}))
        .expect("an answer");
    script::enqueue(&http_name, vec![stalled]).expect("a known worker");
    let response = tokio::time::timeout(
        bound,
        chat(
            &http_client,
            &base,
            &disaggregated_chat(Some(7), Some(bootstrap_port), false),
        ),
    )
    .await
    .expect("an HTTP prefill worker answers ahead of the stalled line")
    .expect("the worker answers");
    assert_eq!(response.status(), 200);
    let text = response.text().await.expect("the body");
    let body: Value = serde_json::from_str(&text).expect("json");
    assert_eq!(body["choices"][0]["message"]["content"], "");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    let state = script::status(&http_name).expect("a known worker");
    assert_eq!(
        state["queued"].as_u64(),
        Some(1),
        "the stalled line is not taken: {state}"
    );
}

#[tokio::test]
async fn a_prefill_worker_binds_its_bootstrap_port_and_advertises_its_role() {
    let (bootstrap_port, info) = on_a_bootstrap_port(free_port, start_answering)
        .await
        .expect("the worker starts");

    // The gateway's probe: a connection the port accepts, then closes.
    let mut probe = TcpStream::connect(("127.0.0.1", bootstrap_port))
        .await
        .expect("the bootstrap port accepts a connection");
    let mut buf = [0u8; 1];
    assert_eq!(
        probe.read(&mut buf).await.expect("a clean close"),
        0,
        "the port says nothing and closes"
    );

    assert_eq!(
        server_arg(&info, "disaggregation_mode").as_deref(),
        Some("prefill")
    );
    assert_eq!(
        server_arg(&info, "disaggregation_bootstrap_port"),
        Some(bootstrap_port.to_string())
    );
    assert_eq!(
        server_arg(&info, "pairing_protocol"),
        None,
        "no protocol named, none advertised"
    );
}

/// A bootstrap port another socket took between its draw and the worker's
/// bind: the worker stops at its bind on either wire, and the start is tried
/// on a newly drawn port.
#[tokio::test]
async fn a_start_on_a_taken_bootstrap_port_draws_a_new_port() {
    let holder = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a port to hold");
    let taken = holder.local_addr().expect("the held address").port();
    let taken_first = || {
        let mut first = Some(taken);
        move || first.take().map_or_else(free_port, Ok)
    };

    let (port, _) = on_a_bootstrap_port(taken_first(), start_answering)
        .await
        .expect("the worker starts");
    assert_ne!(port, taken, "the gRPC worker serves on a port it bound");

    let (port, _) = on_a_bootstrap_port(taken_first(), start_http_prefill)
        .await
        .expect("the HTTP worker starts");
    assert_ne!(port, taken, "the HTTP worker serves on a port it bound");
}

/// A canned worker of `role` on `port` as worker 0 of its process, with the
/// base bootstrap port `bootstrap_base_port`.
fn worker_zero(port: u16, role: Role, bootstrap_base_port: Option<u16>) -> Config {
    Config {
        model_id: "roles-test".to_string(),
        grpc_base_port: port,
        grpc_count: 1,
        output_tokens: 3,
        role: Some(role),
        bootstrap_base_port,
        ..Config::default()
    }
}

/// Serve the worker `configure` makes of its free port and of the port of a
/// bootstrap listener bound here and handed over as it stands: the worker's
/// port, the bootstrap port and the worker's task.
async fn start_handed(
    configure: impl FnOnce(u16, u16) -> Config,
) -> anyhow::Result<(u16, u16, tokio::task::JoinHandle<()>)> {
    let bootstrap = TcpListener::bind("127.0.0.1:0")
        .await
        .context("bind a bootstrap port")?;
    let bootstrap_port = bootstrap.local_addr().context("bootstrap address")?.port();
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .context("bind a free port")?;
    let port = listener.local_addr().context("listener address")?.port();
    #[expect(
        clippy::disallowed_methods,
        reason = "the test reads the end of the task or leaves it to the test process"
    )]
    let server = tokio::spawn(serve_with_listeners_until(
        Arc::new(configure(port, bootstrap_port)),
        listener,
        bootstrap,
        std::future::pending(),
    ));
    Ok((port, bootstrap_port, server))
}

#[tokio::test]
async fn a_prefill_worker_answers_the_bootstrap_listener_its_caller_bound() {
    // The listener is bound before the worker exists and is never released:
    // no other bind can take its number between the pick and the worker.
    let (port, bootstrap_port, _server) =
        start_handed(|port, bootstrap| worker_zero(port, Role::Prefill, Some(bootstrap)))
            .await
            .expect("the worker starts");
    let client = TokenSpeedSchedulerClient::connect(&format!("http://127.0.0.1:{port}"))
        .await
        .expect("connect to the mock worker");

    let info = client.get_server_info().await.expect("server info");
    assert_eq!(
        server_arg(&info, "disaggregation_bootstrap_port"),
        Some(bootstrap_port.to_string())
    );
    // The gateway's probe: a connection the worker accepts, then closes.
    let mut probe = TcpStream::connect(("127.0.0.1", bootstrap_port))
        .await
        .expect("the bootstrap port accepts a connection");
    let mut buf = [0u8; 1];
    let read = tokio::time::timeout(Duration::from_secs(10), probe.read(&mut buf))
        .await
        .expect("the worker closes the connection")
        .expect("a clean close");
    assert_eq!(read, 0, "the port says nothing and closes");
}

/// A worker that does not number the port of the bootstrap listener handed
/// to it stops by itself, as on a bootstrap port it cannot bind: one that
/// numbers another port, one that numbers none, and a recorder, which binds
/// none whatever its configuration numbers.
#[tokio::test]
async fn a_worker_stops_on_a_bootstrap_listener_it_does_not_number() {
    stops_on_a_handed_listener("another port", |port, bootstrap| {
        worker_zero(port, Role::Prefill, Some(bootstrap ^ 1))
    })
    .await
    .expect("the worker is spawned");
    stops_on_a_handed_listener("no port", |port, _| worker_zero(port, Role::Decode, None))
        .await
        .expect("the worker is spawned");
    let dir = tempfile::tempdir().expect("temp dir");
    stops_on_a_handed_listener("a recorder", |port, bootstrap| Config {
        replay: ReplayConfig {
            record_upstream: Some(format!("grpc://127.0.0.1:{port}")),
            record: Some(dir.path().join("session.jsonl")),
            ..ReplayConfig::default()
        },
        ..worker_zero(port, Role::Prefill, Some(bootstrap))
    })
    .await
    .expect("the worker is spawned");
}

/// Hand a bootstrap listener to the worker `configure` makes of its own port
/// and of the listener's, and wait for the worker to stop by itself.
async fn stops_on_a_handed_listener(
    row: &str,
    configure: impl FnOnce(u16, u16) -> Config,
) -> anyhow::Result<()> {
    let (_, _, server) = start_handed(configure).await?;
    let stopped = tokio::time::timeout(Duration::from_secs(10), server).await;
    assert!(
        matches!(stopped, Ok(Ok(()))),
        "{row}: the worker serves on a listener it does not number: {stopped:?}"
    );
    Ok(())
}

#[tokio::test]
async fn a_decode_worker_generates_as_a_regular_worker_and_advertises_its_role() {
    let (client, _) = start(Role::Decode, Some("kv-v2"))
        .await
        .expect("the worker starts");

    let frames = generate(&client, rendezvous(request("pd-2", &[1, 2, 3], true), 8998))
        .await
        .expect("the worker answers");
    let chunks = frames
        .iter()
        .filter(|frame| matches!(frame.response, Some(GenResp::Chunk(_))))
        .count();
    let Some(GenResp::Complete(complete)) = &frames.last().expect("frames").response else {
        panic!("a Complete at the end, not {:?}", frames.last());
    };
    assert_eq!(chunks, 3, "the canned output, token by token: {frames:?}");
    assert_eq!(complete.output_ids, vec![100, 101, 102]);

    let info = client.get_server_info().await.expect("server info");
    assert_eq!(
        server_arg(&info, "disaggregation_mode").as_deref(),
        Some("decode")
    );
    assert_eq!(
        server_arg(&info, "disaggregation_bootstrap_port"),
        None,
        "a decode worker binds and advertises no bootstrap port"
    );
    assert_eq!(
        server_arg(&info, "pairing_protocol").as_deref(),
        Some("kv-v2"),
        "the pairing protocol the environment names, as the servicers report it"
    );
}

/// A realistic prefill worker on a free port and the admin API beside it:
/// the gateway's client and the worker's fault route.
async fn start_realistic_prefill(
) -> anyhow::Result<(TokenSpeedSchedulerClient, reqwest::Client, String)> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .context("bind a free port")?;
    let port = listener.local_addr().context("listener address")?.port();
    let cfg = Config {
        model_id: "roles-test".to_string(),
        grpc_base_port: port,
        grpc_count: 1,
        realistic: true,
        role: Some(Role::Prefill),
        ..Config::default()
    };
    #[expect(
        clippy::disallowed_methods,
        reason = "the server serves until the test process exits"
    )]
    let _server = tokio::spawn(serve_with_listener(Arc::new(cfg), listener));
    let client = TokenSpeedSchedulerClient::connect(&format!("http://127.0.0.1:{port}"))
        .await
        .map_err(anyhow::Error::from_boxed)
        .context("connect to the mock worker")?;
    let (http, fault) = fault_route(port).await?;
    Ok((client, http, fault))
}

/// The admin API beside the worker on gRPC `port`: an HTTP client and the
/// worker's fault route, on a port the server held before it was read.
async fn fault_route(port: u16) -> anyhow::Result<(reqwest::Client, String)> {
    let admin_port = common::start_admin(Config::default()).await?;
    let http = common::http_client();
    let fault = format!("http://127.0.0.1:{admin_port}/admin/fault/grpc:{port}");
    Ok((http, fault))
}

/// A realistic encode worker on the vLLM wire (the wire with an encode role)
/// and the admin API beside it: the gateway's client and the fault route.
async fn start_realistic_encoder() -> anyhow::Result<(
    vllm::vllm_engine_client::VllmEngineClient<Channel>,
    reqwest::Client,
    String,
)> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .context("bind a free port")?;
    let port = listener.local_addr().context("listener address")?.port();
    let cfg = Config {
        model_id: "roles-test".to_string(),
        grpc_base_port: port,
        grpc_count: 1,
        grpc_wire: SchedulerWire::Vllm,
        realistic: true,
        role: Some(Role::Encode),
        ..Config::default()
    };
    #[expect(
        clippy::disallowed_methods,
        reason = "the server serves until the test process exits"
    )]
    let _server = tokio::spawn(serve_with_listener(Arc::new(cfg), listener));
    let channel = Channel::from_shared(format!("http://127.0.0.1:{port}"))
        .context("endpoint")?
        .connect()
        .await
        .context("connect to the mock worker")?;
    let (http, fault) = fault_route(port).await?;
    Ok((
        vllm::vllm_engine_client::VllmEngineClient::new(channel),
        http,
        fault,
    ))
}

/// What the gateway sends an encoder: a tokenized prompt with one media
/// item under a placeholder and the pull connector's empty parameters.
fn encode_request(id: &str) -> vllm::GenerateRequest {
    vllm::GenerateRequest {
        request_id: id.to_string(),
        input: Some(vllm::generate_request::Input::Tokenized(
            vllm::TokenizedInput {
                original_text: String::new(),
                input_ids: vec![1, 2, 3],
            },
        )),
        sampling_params: Some(vllm::SamplingParams {
            max_tokens: Some(1),
            ..Default::default()
        }),
        mm_inputs: Some(vllm::MultimodalInputs {
            mm_hashes: vec!["roles-image".to_string()],
            mm_placeholders: vec![vllm::PlaceholderRange {
                offset: 1,
                length: 1,
            }],
            ..Default::default()
        }),
        ec_transfer_params_json: Some("{}".to_string()),
        ..Default::default()
    }
}

/// The encoder's one frame: its completion.
async fn encoder_completion(
    client: &mut vllm::vllm_engine_client::VllmEngineClient<Channel>,
    id: &str,
) -> anyhow::Result<vllm::GenerateComplete> {
    let mut stream = client
        .generate(encode_request(id))
        .await
        .context("the encoder's stream")?
        .into_inner();
    let frame = stream
        .message()
        .await
        .context("a frame")?
        .context("the encoder's completion")?;
    let Some(vllm::generate_response::Response::Complete(complete)) = frame.response else {
        anyhow::bail!("a Complete, not {frame:?}");
    };
    Ok(complete)
}

/// The worker's fault counters (`failed_total`, `cut_total`).
async fn fault_counts(http: &reqwest::Client, fault: &str) -> anyhow::Result<(u64, u64)> {
    let state: Value = http
        .get(fault)
        .send()
        .await
        .context("the fault state")?
        .json()
        .await
        .context("json")?;
    let worker = &state["workers"][0];
    Ok((
        worker["failed_total"].as_u64().context("failed_total")?,
        worker["cut_total"].as_u64().context("cut_total")?,
    ))
}

#[tokio::test]
async fn a_realistic_prefill_worker_honors_an_armed_fault_before_it_answers() {
    let (client, http, fault) = start_realistic_prefill()
        .await
        .expect("the prefill worker starts");

    // One 503 armed: the prompt side answers it before admission, as any
    // request of the realistic engine would, and the failure is counted.
    let armed = http
        .post(format!("{fault}/fail?status=503&count=1"))
        .send()
        .await
        .expect("arm the fault");
    assert_eq!(armed.status(), 200);
    let refused = client
        .generate(rendezvous(request("pd-f1", &[1, 2, 3], false), 8998))
        .await
        .err()
        .expect("the armed status, not a stream");
    assert_eq!(refused.code(), tonic::Code::Unavailable, "{refused:?}");
    assert_eq!(
        fault_counts(&http, &fault).await.expect("the fault counts"),
        (1, 0)
    );

    // Spent: the next request is the prompt side's completion as before.
    let frames = generate(
        &client,
        rendezvous(request("pd-f2", &[1, 2, 3], false), 8998),
    )
    .await
    .expect("the worker answers");
    let Some(GenResp::Complete(complete)) = &frames[0].response else {
        panic!("a Complete, not {:?}", frames[0]);
    };
    assert_eq!((complete.prompt_tokens, complete.completion_tokens), (3, 0));
    assert_eq!(complete.finish_reason, "stop");
}

#[tokio::test]
async fn a_realistic_prefill_worker_ends_the_prompt_side_with_error_on_an_armed_cut() {
    let (client, http, fault) = start_realistic_prefill()
        .await
        .expect("the prefill worker starts");

    // `finish=error` wins over the status, as on any worker: the prompt side
    // ends with `error` and the cut is counted, not a failure.
    let armed = http
        .post(format!("{fault}/fail?finish=error&status=503&count=1"))
        .send()
        .await
        .expect("arm the fault");
    assert_eq!(armed.status(), 200);
    let frames = generate(
        &client,
        rendezvous(request("pd-e1", &[1, 2, 3], false), 8998),
    )
    .await
    .expect("the worker answers");
    let Some(GenResp::Complete(complete)) = &frames[0].response else {
        panic!("a Complete, not {:?}", frames[0]);
    };
    assert_eq!(complete.finish_reason, "error");
    assert!(complete.output_ids.is_empty(), "no output: {complete:?}");
    assert_eq!(
        fault_counts(&http, &fault).await.expect("the fault counts"),
        (0, 1)
    );

    // A status cut: with no output to cut after it fires at once, as a cut.
    let armed = http
        .post(format!("{fault}/fail?status=502&after_tokens=4&count=1"))
        .send()
        .await
        .expect("arm the fault");
    assert_eq!(armed.status(), 200);
    let refused = client
        .generate(rendezvous(request("pd-e2", &[1, 2, 3], false), 8998))
        .await
        .err()
        .expect("the cut's status, not a stream");
    assert_eq!(refused.code(), tonic::Code::Unavailable, "{refused:?}");
    assert_eq!(
        fault_counts(&http, &fault).await.expect("the fault counts"),
        (0, 2)
    );
}

#[tokio::test]
async fn a_realistic_encode_worker_takes_the_fault_hooks_and_counts_in_flight() {
    let (mut client, http, fault) = start_realistic_encoder().await.expect("the encoder starts");

    // One 503 armed: the encoder refuses before it answers, as the prompt
    // side of a prefill worker does, and the failure is counted.
    let armed = http
        .post(format!("{fault}/fail?status=503&count=1"))
        .send()
        .await
        .expect("arm the fault");
    assert_eq!(armed.status(), 200);
    let refused = client
        .generate(encode_request("ec-f1"))
        .await
        .expect_err("the armed status, not a stream");
    assert_eq!(refused.code(), tonic::Code::Unavailable, "{refused:?}");
    assert_eq!(
        fault_counts(&http, &fault).await.expect("the fault counts"),
        (1, 0)
    );

    // An armed cut: the encoder's completion ends with `error` and the cut
    // is counted; the handles still come, the gateway reads the reason.
    let armed = http
        .post(format!("{fault}/fail?finish=error&status=503&count=1"))
        .send()
        .await
        .expect("arm the fault");
    assert_eq!(armed.status(), 200);
    let complete = encoder_completion(&mut client, "ec-e1")
        .await
        .expect("the encoder completes");
    assert_eq!(complete.finish_reason, "error");
    assert_eq!(
        fault_counts(&http, &fault).await.expect("the fault counts"),
        (1, 1)
    );

    // A stall: the request counts in flight while it waits, and no longer
    // once its completion is out. Sampled over the stall, so a request of
    // another worker in this process passing by cannot stand in for it.
    let armed = http
        .post(format!("{fault}/fail?status=0&stall_ms=1500&count=1"))
        .send()
        .await
        .expect("arm the stall");
    assert_eq!(armed.status(), 200);
    let (complete, during) = tokio::join!(
        async {
            encoder_completion(&mut client, "ec-s1")
                .await
                .expect("the encoder completes")
        },
        async {
            tokio::time::sleep(Duration::from_millis(300)).await;
            let mut during = usize::MAX;
            for _ in 0..5 {
                let now = drain::in_flight();
                assert!(now >= 1, "the stalled request is not counted in flight");
                during = during.min(now);
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
            during
        }
    );
    assert_eq!(complete.finish_reason, "stop");
    let deadline = Instant::now() + Duration::from_secs(5);
    while drain::in_flight() >= during {
        assert!(
            Instant::now() < deadline,
            "the completion is out but the request still counts in flight"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

#[tokio::test]
async fn a_realistic_encode_worker_checks_the_request_before_it_spends_a_fault() {
    let (mut client, http, fault) = start_realistic_encoder().await.expect("the encoder starts");
    let armed = http
        .post(format!("{fault}/fail?status=503&count=1"))
        .send()
        .await
        .expect("arm the fault");
    assert_eq!(armed.status(), 200);

    // A request without transfer parameters went to the wrong pool: refused
    // as such, the armed fault and its counters untouched.
    let mut wrong_pool = encode_request("ec-w1");
    wrong_pool.ec_transfer_params_json = None;
    let refused = client
        .generate(wrong_pool)
        .await
        .expect_err("the wrong pool, not a stream");
    assert_eq!(refused.code(), tonic::Code::InvalidArgument, "{refused:?}");
    assert_eq!(
        fault_counts(&http, &fault).await.expect("the fault counts"),
        (0, 0)
    );

    // The fault still waits for the next encode request.
    let refused = client
        .generate(encode_request("ec-w2"))
        .await
        .expect_err("the armed status, not a stream");
    assert_eq!(refused.code(), tonic::Code::Unavailable, "{refused:?}");
    assert_eq!(
        fault_counts(&http, &fault).await.expect("the fault counts"),
        (1, 0)
    );
}

/// A canned encode worker on the vLLM wire that holds each request for
/// `gen_delay` before its completion: the gateway's client.
async fn start_canned_encoder(
    gen_delay: Duration,
) -> anyhow::Result<vllm::vllm_engine_client::VllmEngineClient<Channel>> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .context("bind a free port")?;
    let port = listener.local_addr().context("listener address")?.port();
    let cfg = Config {
        model_id: "roles-test".to_string(),
        grpc_base_port: port,
        grpc_count: 1,
        grpc_wire: SchedulerWire::Vllm,
        role: Some(Role::Encode),
        gen_delay,
        ..Config::default()
    };
    #[expect(
        clippy::disallowed_methods,
        reason = "the server serves until the test process exits"
    )]
    let _server = tokio::spawn(serve_with_listener(Arc::new(cfg), listener));
    let channel = Channel::from_shared(format!("http://127.0.0.1:{port}"))
        .context("endpoint")?
        .connect()
        .await
        .context("connect to the mock worker")?;
    Ok(vllm::vllm_engine_client::VllmEngineClient::new(channel))
}

/// The worker's own running count, as its load report tells the gateway.
async fn running_reqs(
    client: &mut vllm::vllm_engine_client::VllmEngineClient<Channel>,
) -> anyhow::Result<i32> {
    let running = client
        .get_loads(vllm::GetLoadsRequest {
            dp_rank: None,
            ..Default::default()
        })
        .await
        .context("the load report")?
        .into_inner()
        .loads
        .remove(0)
        .num_running_reqs;
    Ok(running)
}

// ── The HTTP wire's roles ───────────────────────────────────────────────────

/// Serve one HTTP worker of `cfg`'s role on a free port, as worker 0 of its
/// process (its port is the base port, so its bootstrap port is the base
/// bootstrap port): the tests' client, the worker's base URL and its name, or
/// nothing where the worker stopped before it served.
async fn start_http_or_stopped(
    cfg: Config,
) -> anyhow::Result<Option<(reqwest::Client, String, String)>> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .context("bind a free port")?;
    let port = listener.local_addr().context("listener address")?.port();
    let cfg = Config {
        model_id: "roles-test".to_string(),
        http_base_port: port,
        http_count: 1,
        output_tokens: 3,
        ..cfg
    };
    #[expect(
        clippy::disallowed_methods,
        reason = "the test reads the end of the task or leaves it to the test process"
    )]
    let server = tokio::spawn(http::serve_with_listener(Arc::new(cfg), listener));
    let client = common::http_client();
    let base = format!("http://127.0.0.1:{port}");
    let up = async {
        loop {
            let answered = client.get(format!("{base}/health")).send().await.is_ok();
            if server.is_finished() {
                return stopped(server).await;
            }
            if answered {
                return Ok(Some(()));
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    };
    let up = tokio::time::timeout(Duration::from_secs(10), up)
        .await
        .context("the HTTP worker did not come up")??;
    Ok(up.map(|()| (client, base, format!("http:{port}"))))
}

/// An HTTP worker by `start_http_or_stopped` that serves.
async fn start_http(cfg: Config) -> anyhow::Result<(reqwest::Client, String, String)> {
    start_http_or_stopped(cfg)
        .await?
        .context("the HTTP worker stopped before it served")
}

/// An HTTP prefill worker on `bootstrap_port`, or nothing where it stopped
/// before it served.
async fn start_http_prefill(
    bootstrap_port: u16,
) -> anyhow::Result<Option<(reqwest::Client, String, String)>> {
    start_http_or_stopped(Config {
        role: Some(Role::Prefill),
        bootstrap_base_port: Some(bootstrap_port),
        ..Config::default()
    })
    .await
}

/// A realistic HTTP prefill worker on a free port and the admin API beside
/// it: the tests' client, the worker's base URL and its fault route.
async fn start_realistic_http_prefill() -> anyhow::Result<(reqwest::Client, String, String)> {
    let (client, base, name) = start_http(Config {
        realistic: true,
        role: Some(Role::Prefill),
        ..Config::default()
    })
    .await?;
    let admin_port = common::start_admin(Config::default()).await?;
    let fault = format!("http://127.0.0.1:{admin_port}/admin/fault/{name}");
    Ok((client, base, fault))
}

/// A chat request as the gateway's disaggregated dispatch sends it to both
/// sides: the prompt, and the rendezvous it injected (`room`, and the
/// prefill side's `port`).
fn disaggregated_chat(room: Option<u64>, port: Option<u16>, stream: bool) -> Value {
    let mut body = json!({
        "model": "roles-test",
        "messages": [{"role": "user", "content": "one two three"}],
        "max_tokens": 8,
        "stream": stream,
    });
    if let Some(room) = room {
        body["bootstrap_host"] = json!("127.0.0.1");
        body["bootstrap_room"] = json!(room);
    }
    if let Some(port) = port {
        body["bootstrap_port"] = json!(port);
    }
    body
}

async fn chat(
    client: &reqwest::Client,
    base: &str,
    body: &Value,
) -> anyhow::Result<reqwest::Response> {
    let response = client
        .post(format!("{base}/v1/chat/completions"))
        .json(body)
        .send()
        .await
        .context("the worker answers")?;
    Ok(response)
}

async fn server_info(client: &reqwest::Client, base: &str, route: &str) -> anyhow::Result<Value> {
    let info = client
        .get(format!("{base}/{route}"))
        .send()
        .await
        .context("server info")?
        .json()
        .await
        .context("json")?;
    Ok(info)
}

/// The worker's own running count, as its load report tells the gateway.
async fn http_running_reqs(client: &reqwest::Client, base: &str) -> anyhow::Result<u64> {
    let loads: Value = client
        .get(format!("{base}/v1/loads"))
        .send()
        .await
        .context("the load report")?
        .json()
        .await
        .context("json")?;
    loads["loads"][0]["num_running_reqs"]
        .as_u64()
        .context("num_running_reqs")
}

#[tokio::test]
async fn an_http_prefill_worker_binds_its_bootstrap_port_and_advertises_its_role() {
    let (bootstrap_port, (client, base, name)) = on_a_bootstrap_port(free_port, start_http_prefill)
        .await
        .expect("the HTTP worker starts");

    // The gateway's probe: a connection the port accepts, then closes.
    let mut probe = TcpStream::connect(("127.0.0.1", bootstrap_port))
        .await
        .expect("the bootstrap port accepts a connection");
    let mut buf = [0u8; 1];
    assert_eq!(
        probe.read(&mut buf).await.expect("a clean close"),
        0,
        "the port says nothing and closes"
    );

    let info = server_info(&client, &base, "server_info")
        .await
        .expect("the server info");
    assert_eq!(info["disaggregation_mode"], "prefill");
    assert_eq!(info["disaggregation_bootstrap_port"], bootstrap_port);
    assert_eq!(
        server_info(&client, &base, "get_server_info")
            .await
            .expect("the server info"),
        info,
        "the older spelling answers the same"
    );

    // The answer a test states is the decode side's: a prefill worker given
    // it keeps it where it is, and answers the prompt side's completion.
    let scripted = script::Answer::parse(&json!({"output_text": "apricot"})).expect("an answer");
    script::enqueue(&name, vec![scripted]).expect("a known worker");
    for stream in [false, true] {
        let response = chat(
            &client,
            &base,
            &disaggregated_chat(Some(7), Some(bootstrap_port), stream),
        )
        .await
        .expect("the worker answers");
        assert_eq!(response.status(), 200);
        let text = response.text().await.expect("the body");
        if stream {
            assert!(
                text.contains(r#""finish_reason":"stop""#) && text.contains("[DONE]"),
                "the finish frame and the end: {text}"
            );
            assert!(
                !text.contains(r#""content":"x""#),
                "no output on the prompt side: {text}"
            );
        } else {
            let body: Value = serde_json::from_str(&text).expect("json");
            assert_eq!(body["choices"][0]["message"]["content"], "");
            assert_eq!(body["choices"][0]["finish_reason"], "stop");
            assert_eq!(
                (
                    body["usage"]["prompt_tokens"].as_u64(),
                    body["usage"]["completion_tokens"].as_u64()
                ),
                (Some(3), Some(0)),
                "the prompt's words, no output: {body}"
            );
        }
    }
    let state = script::status(&name).expect("a known worker");
    assert_eq!(
        (
            state["queued"].as_u64(),
            state["hits"].as_u64(),
            state["misses"].as_u64()
        ),
        (Some(1), Some(0), Some(0)),
        "the scripted answer waits for the decode side, and no miss is counted: {state}"
    );

    // A request without the rendezvous went to the wrong pool; one naming
    // another port would send the decode partner elsewhere.
    let refused = chat(&client, &base, &disaggregated_chat(None, None, false))
        .await
        .expect("the worker answers");
    assert_eq!(refused.status(), 400);
    let refused = chat(
        &client,
        &base,
        &disaggregated_chat(Some(7), Some(bootstrap_port.wrapping_add(1)), false),
    )
    .await
    .expect("the worker answers");
    assert_eq!(refused.status(), 400);
}

#[tokio::test]
async fn an_http_decode_worker_generates_as_a_regular_worker_and_advertises_its_role() {
    let (client, base, _) = start_http(Config {
        role: Some(Role::Decode),
        ..Config::default()
    })
    .await
    .expect("the HTTP worker starts");

    let info = server_info(&client, &base, "server_info")
        .await
        .expect("the server info");
    assert_eq!(info["disaggregation_mode"], "decode");
    assert!(
        info.get("disaggregation_bootstrap_port").is_none(),
        "a decode worker binds and advertises no bootstrap port: {info}"
    );

    let response = chat(
        &client,
        &base,
        &disaggregated_chat(Some(7), Some(8998), true),
    )
    .await
    .expect("the worker answers");
    assert_eq!(response.status(), 200);
    let text = response.text().await.expect("the body");
    assert_eq!(
        text.matches(r#""content":"x""#).count(),
        3,
        "the canned output, token by token: {text}"
    );
    assert!(
        text.contains(r#""finish_reason":"stop""#) && text.contains("[DONE]"),
        "{text}"
    );
    let refused = chat(&client, &base, &disaggregated_chat(None, None, false))
        .await
        .expect("the worker answers");
    assert_eq!(
        refused.status(),
        400,
        "the decode side needs the rendezvous as the prefill side does"
    );
}

#[tokio::test]
async fn a_realistic_http_prefill_worker_honors_an_armed_fault_before_it_answers() {
    let (client, base, fault) = start_realistic_http_prefill()
        .await
        .expect("the prefill worker starts");
    let armed = client
        .post(format!("{fault}/fail?status=503&count=1"))
        .send()
        .await
        .expect("arm the fault");
    assert_eq!(armed.status(), 200);

    // A request without the rendezvous is refused before the hooks: the
    // armed fault and its counters wait for a request this side serves.
    let refused = chat(&client, &base, &disaggregated_chat(None, None, false))
        .await
        .expect("the worker answers");
    assert_eq!(refused.status(), 400);
    assert_eq!(
        fault_counts(&client, &fault)
            .await
            .expect("the fault counts"),
        (0, 0)
    );

    // The prompt side answers the armed status before admission, as any
    // request of the realistic engine would, and the failure is counted.
    let refused = chat(&client, &base, &disaggregated_chat(Some(1), None, false))
        .await
        .expect("the worker answers");
    assert_eq!(refused.status(), 503);
    assert_eq!(
        fault_counts(&client, &fault)
            .await
            .expect("the fault counts"),
        (1, 0)
    );

    // Spent: the next request is the prompt side's completion as before.
    let body: Value = chat(&client, &base, &disaggregated_chat(Some(2), None, false))
        .await
        .expect("the worker answers")
        .json()
        .await
        .expect("json");
    assert_eq!(
        (
            body["usage"]["prompt_tokens"].as_u64(),
            body["usage"]["completion_tokens"].as_u64()
        ),
        (Some(3), Some(0))
    );
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
}

#[tokio::test]
async fn a_realistic_http_prefill_worker_ends_the_prompt_side_with_error_on_an_armed_cut() {
    let (client, base, fault) = start_realistic_http_prefill()
        .await
        .expect("the prefill worker starts");

    // `finish=error` wins over the status, as on any worker: the prompt side
    // ends with `error` and the cut is counted, not a failure.
    let armed = client
        .post(format!("{fault}/fail?finish=error&status=503&count=1"))
        .send()
        .await
        .expect("arm the fault");
    assert_eq!(armed.status(), 200);
    let response = chat(&client, &base, &disaggregated_chat(Some(1), None, false))
        .await
        .expect("the worker answers");
    assert_eq!(response.status(), 200);
    let body: Value = response.json().await.expect("json");
    assert_eq!(body["choices"][0]["finish_reason"], "error");
    assert_eq!(body["choices"][0]["message"]["content"], "");
    assert_eq!(
        fault_counts(&client, &fault)
            .await
            .expect("the fault counts"),
        (0, 1)
    );

    // A status cut: with no output to cut after it fires at once, as a cut.
    let armed = client
        .post(format!("{fault}/fail?status=502&after_tokens=4&count=1"))
        .send()
        .await
        .expect("arm the fault");
    assert_eq!(armed.status(), 200);
    let refused = chat(&client, &base, &disaggregated_chat(Some(2), None, false))
        .await
        .expect("the worker answers");
    assert_eq!(refused.status(), 502);
    assert_eq!(
        fault_counts(&client, &fault)
            .await
            .expect("the fault counts"),
        (0, 2)
    );
}

#[tokio::test]
async fn a_canned_http_prefill_worker_reports_its_held_request_as_running() {
    let (client, base, _) = start_http(Config {
        role: Some(Role::Prefill),
        gen_delay: Duration::from_millis(1500),
        ..Config::default()
    })
    .await
    .expect("the HTTP worker starts");
    assert_eq!(
        http_running_reqs(&client, &base)
            .await
            .expect("the running count"),
        0
    );

    // Held for the canned delay, the request is the worker's one running
    // request in its own load report, and the report reads idle again once
    // the completion is out.
    let held = disaggregated_chat(Some(1), None, false);
    let (response, during) = tokio::join!(
        async {
            chat(&client, &base, &held)
                .await
                .expect("the worker answers")
        },
        async {
            // Sampled once the request is held, not after a fixed wait: a
            // slow box must not let a sample read the worker before then.
            tokio::time::timeout(Duration::from_secs(5), async {
                while http_running_reqs(&client, &base)
                    .await
                    .expect("the running count")
                    == 0
                {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .expect("the held request never showed in the worker's load report");
            let mut seen = Vec::new();
            for _ in 0..5 {
                seen.push(
                    http_running_reqs(&client, &base)
                        .await
                        .expect("the running count"),
                );
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
            seen
        }
    );
    assert_eq!(response.status(), 200);
    assert_eq!(
        during, [1; 5],
        "the held request is not the worker's one running request"
    );
    let deadline = Instant::now() + Duration::from_secs(5);
    while http_running_reqs(&client, &base)
        .await
        .expect("the running count")
        != 0
    {
        assert!(
            Instant::now() < deadline,
            "the completion is out but the worker still reports it running"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

#[tokio::test]
async fn a_canned_encode_worker_reports_its_held_request_as_running() {
    let mut client = start_canned_encoder(Duration::from_millis(1500))
        .await
        .expect("the encoder starts");
    let mut poller = client.clone();
    assert_eq!(running_reqs(&mut poller).await.expect("the load report"), 0);

    // Held for the canned delay, the request is the worker's one running
    // request in its own load report (whatever the process's other workers
    // carry), and the report reads idle again once the completion is out.
    let (complete, during) = tokio::join!(
        async {
            encoder_completion(&mut client, "ec-l1")
                .await
                .expect("the encoder completes")
        },
        async {
            // Sampled once the request is admitted, not after a fixed wait: a
            // slow box must not let a sample read the worker before it holds it.
            tokio::time::timeout(Duration::from_secs(5), async {
                while running_reqs(&mut poller).await.expect("the load report") == 0 {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .expect("the held request never showed in the worker's load report");
            let mut seen = Vec::new();
            for _ in 0..5 {
                seen.push(running_reqs(&mut poller).await.expect("the load report"));
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
            seen
        }
    );
    assert_eq!(complete.finish_reason, "stop");
    assert_eq!(
        during, [1; 5],
        "the held request is not the worker's one running request"
    );
    let deadline = Instant::now() + Duration::from_secs(5);
    while running_reqs(&mut poller).await.expect("the load report") != 0 {
        assert!(
            Instant::now() < deadline,
            "the completion is out but the worker still reports it running"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

#[tokio::test]
async fn a_disaggregated_worker_refuses_a_request_without_its_rendezvous() {
    for role in [Role::Prefill, Role::Decode] {
        let (client, _) = start(role, None).await.expect("the worker starts");
        // No rendezvous: the request would pair nowhere, as the engines'
        // disaggregated servers answer, and the refusal names the field.
        let refused = client
            .generate(request("pd-r1", &[1, 2, 3], false))
            .await
            .err()
            .expect("no rendezvous, not a stream");
        assert_eq!(
            refused.code(),
            tonic::Code::InvalidArgument,
            "{role:?}: {refused:?}"
        );
        assert!(
            refused.message().contains("kv_bootstrap_info"),
            "{refused:?}"
        );
        // A rendezvous with a port of 0 names none.
        let empty = client
            .generate(rendezvous(request("pd-r2", &[1, 2, 3], false), 0))
            .await
            .err()
            .expect("a port of 0, not a stream");
        assert_eq!(
            empty.code(),
            tonic::Code::InvalidArgument,
            "{role:?}: {empty:?}"
        );
        // The rendezvous the gateway mints: answered as before.
        let frames = generate(
            &client,
            rendezvous(request("pd-r3", &[1, 2, 3], false), 8998),
        )
        .await
        .expect("the worker answers");
        assert!(
            matches!(
                frames.last().and_then(|frame| frame.response.as_ref()),
                Some(GenResp::Complete(_))
            ),
            "{role:?}: {frames:?}"
        );
        // A room of 0 is a room the gateway can mint: taken like any other.
        let frames = generate(
            &client,
            rendezvous_room(request("pd-r4", &[1, 2, 3], false), 8998, 0),
        )
        .await
        .expect("the worker answers");
        assert!(
            matches!(
                frames.last().and_then(|frame| frame.response.as_ref()),
                Some(GenResp::Complete(_))
            ),
            "{role:?}: {frames:?}"
        );
    }
}

/// On the SGLang wire the gateway draws a room from 0 up, so 0 is a room
/// like any other: both disaggregated roles take it.
#[tokio::test]
async fn a_disaggregated_worker_takes_a_room_of_zero_on_the_sglang_wire() {
    for role in [Role::Prefill, Role::Decode] {
        let client = start_sglang(role).await.expect("the worker starts");
        let mut stream = client
            .generate(sglang_request("pd-sg-0", 0))
            .await
            .expect("a room of 0 names a rendezvous");
        let mut last = None;
        while let Some(frame) = stream.next().await {
            last = Some(frame.expect("a response frame"));
        }
        stream.mark_completed();
        assert!(
            matches!(
                last.as_ref().and_then(|frame| frame.response.as_ref()),
                Some(sg::generate_response::Response::Complete(_))
            ),
            "{role:?}: {last:?}"
        );
    }
}

/// The SGLang wire's encode worker serves the engine's encoder service on
/// the scheduler's port: the gateway's client for that wire hands it one
/// part of a request's media references, under any index below the
/// request's count of parts, and reads its acceptance; a part with no
/// request id, no media, another modality, no prefill host or an index at
/// or above the count is refused.
#[tokio::test]
async fn an_sglang_encode_worker_takes_one_part_of_a_requests_media_from_the_gateways_client() {
    let client = start_sglang(Role::Encode).await.expect("the worker starts");
    let part = sg_enc::EncodeRequest {
        mm_items: vec!["https://example.com/a.png".to_string()],
        req_id: "roles-sg-e1-p_local_part_0".to_string(),
        num_parts: 1,
        part_idx: 0,
        prefill_host: "127.0.0.1".to_string(),
        modality: "image".to_string(),
        ..Default::default()
    };
    let bound = Duration::from_secs(10);
    client
        .encode_native(part.clone(), bound)
        .await
        .expect("a part of one modality is accepted");
    client
        .encode_native(
            sg_enc::EncodeRequest {
                modality: String::new(),
                ..part.clone()
            },
            bound,
        )
        .await
        .expect("a part that names no modality is an image part");
    // Media split over several encoders reaches each as one part of the
    // request's parts: every index below the count is taken, whatever the
    // count.
    for (part_idx, num_parts) in [(1, 2), (0, 3), (2, 3)] {
        client
            .encode_native(
                sg_enc::EncodeRequest {
                    part_idx,
                    num_parts,
                    ..part.clone()
                },
                bound,
            )
            .await
            .unwrap_or_else(|status| {
                panic!("part {part_idx} of {num_parts} is accepted: {status:?}")
            });
    }
    for refused in [
        sg_enc::EncodeRequest {
            req_id: String::new(),
            ..part.clone()
        },
        sg_enc::EncodeRequest {
            mm_items: Vec::new(),
            ..part.clone()
        },
        sg_enc::EncodeRequest {
            modality: "audio".to_string(),
            ..part.clone()
        },
        sg_enc::EncodeRequest {
            part_idx: 1,
            ..part.clone()
        },
        sg_enc::EncodeRequest {
            prefill_host: String::new(),
            ..part.clone()
        },
        sg_enc::EncodeRequest {
            num_parts: 0,
            ..part.clone()
        },
        sg_enc::EncodeRequest {
            num_parts: 3,
            part_idx: 3,
            ..part.clone()
        },
    ] {
        let status = client
            .encode_native(refused, bound)
            .await
            .expect_err("a part the engine's encoder refuses");
        assert_eq!(status.code(), tonic::Code::InvalidArgument, "{status:?}");
    }
}

/// On the prepared-input road of the SGLang wire a prefill worker handed a
/// prepared control answers its layout before any frame, and a decode
/// worker handed that layout under the request id it names answers its
/// tokens; a prefill worker handed a control that names another request or
/// carries a binding that is not whole, and a decode worker handed the
/// control with no layout, refuse; a control of another version is answered
/// ahead of a media batch the worker refuses beside it.
#[tokio::test]
async fn an_sglang_prefill_worker_answers_the_layout_its_decode_worker_takes() {
    let whole = epd::PrefillStart {
        version: VERSION,
        timeout_ms: 120_000,
        binding: Some(epd::InputBinding {
            prefill_rid: "roles-sg-p1-p".to_string(),
            decode_rid: "roles-sg-p1-d".to_string(),
            bootstrap: Some(epd::Bootstrap {
                host: "127.0.0.1".to_string(),
                port: 8998,
                room: 7,
            }),
            layout_contract: LAYOUT.to_string(),
            processor_contract: "processor-1".to_string(),
            model_revision: "weights-1".to_string(),
        }),
        encoder_receive_endpoint: "127.0.0.1:9000".to_string(),
        image_count: 1,
        ..Default::default()
    };
    let control = whole.encode_to_vec();
    let prefill = start_sglang(Role::Prefill)
        .await
        .expect("the prefill worker starts");
    let mut renamed = sglang_request("roles-sg-p1", 7);
    renamed.prepared_control.clone_from(&control);
    let refused = prefill
        .generate(renamed)
        .await
        .err()
        .expect("a prepared request its control does not name is refused, not answered");
    assert_eq!(refused.code(), tonic::Code::InvalidArgument, "{refused:?}");
    let mut crossed = sglang_request("roles-sg-p1-p", 7);
    crossed.prepared_control = epd::PrefillStart {
        version: VERSION + 1,
        ..whole.clone()
    }
    .encode_to_vec();
    crossed.extra_mm_inputs = vec![sg::MultimodalInputs::default()];
    let refused = prefill
        .generate(crossed)
        .await
        .err()
        .expect("a control of another version beside a media batch is refused, not answered");
    assert_eq!(
        refused.code(),
        tonic::Code::FailedPrecondition,
        "the control is read ahead of the media batch: {refused:?}"
    );
    let mut loose = whole;
    loose.binding.as_mut().expect("the binding").bootstrap = None;
    let mut unwhole = sglang_request("roles-sg-p1-p", 7);
    unwhole.prepared_control = loose.encode_to_vec();
    let refused = prefill
        .generate(unwhole)
        .await
        .err()
        .expect("a control whose binding is not whole is refused, not answered");
    assert_eq!(refused.code(), tonic::Code::InvalidArgument, "{refused:?}");
    let mut start = sglang_request("roles-sg-p1-p", 7);
    start.prepared_control.clone_from(&control);
    let mut stream = prefill
        .generate(start)
        .await
        .expect("the prefill side answers");
    let first = stream
        .next()
        .await
        .expect("the layout")
        .expect("a response frame");
    assert!(
        first.response.is_none(),
        "the layout comes alone: {first:?}"
    );
    while let Some(frame) = stream.next().await {
        let frame = frame.expect("a response frame");
        assert!(
            frame.response.is_some() && frame.prepared_input.is_empty(),
            "the frames follow the layout: {frame:?}"
        );
    }
    stream.mark_completed();
    let layout = epd::PreparedDecodeInput::decode(first.prepared_input.as_slice())
        .expect("the layout decodes");
    assert_eq!(
        layout.unpadded_ids,
        [1, 2, 3],
        "the layout carries the prefill side's prompt"
    );

    let decode = start_sglang(Role::Decode)
        .await
        .expect("the decode worker starts");
    let mut taken = sglang_request("roles-sg-p1-d", 7);
    taken.tokenized = Some(sg::TokenizedInput::default());
    taken.prepared_control.clone_from(&control);
    taken.prepared_input.clone_from(&first.prepared_input);
    let mut stream = decode
        .generate(taken)
        .await
        .expect("the decode side takes the layout");
    let mut last = None;
    while let Some(frame) = stream.next().await {
        last = Some(frame.expect("a response frame"));
    }
    stream.mark_completed();
    assert!(
        matches!(
            last.as_ref().and_then(|frame| frame.response.as_ref()),
            Some(sg::generate_response::Response::Complete(_))
        ),
        "{last:?}"
    );

    let mut bare = sglang_request("roles-sg-p1-d", 7);
    bare.prepared_control = control;
    let refused = decode
        .generate(bare)
        .await
        .err()
        .expect("a prepared request with no layout is refused, not answered");
    assert_eq!(refused.code(), tonic::Code::InvalidArgument, "{refused:?}");
}

#[tokio::test]
async fn a_prefill_worker_refuses_a_rendezvous_naming_another_port() {
    let (port, bootstrap_port, _server) =
        start_handed(|port, bootstrap| worker_zero(port, Role::Prefill, Some(bootstrap)))
            .await
            .expect("the worker starts");
    let client = TokenSpeedSchedulerClient::connect(&format!("http://127.0.0.1:{port}"))
        .await
        .expect("connect to the mock worker");
    // Its decode partner would come to the named port for the handoff: a
    // port other than the one this worker bound is refused with both named.
    let elsewhere = client
        .generate(rendezvous(
            request("pd-p1", &[1, 2, 3], false),
            i32::from(bootstrap_port) + 1,
        ))
        .await
        .err()
        .expect("another port, not a stream");
    assert_eq!(
        elsewhere.code(),
        tonic::Code::InvalidArgument,
        "{elsewhere:?}"
    );
    assert!(
        elsewhere.message().contains(&bootstrap_port.to_string()),
        "{elsewhere:?}"
    );
    let frames = generate(
        &client,
        rendezvous(
            request("pd-p2", &[1, 2, 3], false),
            i32::from(bootstrap_port),
        ),
    )
    .await
    .expect("the worker answers");
    assert_eq!(
        frames.len(),
        1,
        "the prompt side's completion on its own port: {frames:?}"
    );
}
/// An encode worker on the TokenSpeed wire, canned or realistic, worker 0 of
/// its process with a bootstrap port, and the admin API beside it: the
/// scheduler client, the encoder client, the HTTP client, the fault route and
/// the worker's name.
async fn start_tokenspeed_encoder(
    realistic: bool,
) -> anyhow::Result<(
    TokenSpeedSchedulerClient,
    enc::token_speed_encoder_client::TokenSpeedEncoderClient<Channel>,
    reqwest::Client,
    String,
    String,
)> {
    // The bootstrap listener is bound here and handed over as it stands: no
    // other bind of this binary takes its number ahead of the worker.
    let (port, _, _server) = start_handed(|port, bootstrap| Config {
        model_id: "roles-test".to_string(),
        grpc_base_port: port,
        grpc_count: 1,
        grpc_wire: SchedulerWire::TokenSpeed,
        realistic,
        role: Some(Role::Encode),
        bootstrap_base_port: Some(bootstrap),
        ..Config::default()
    })
    .await?;
    let endpoint = format!("http://127.0.0.1:{port}");
    let scheduler = TokenSpeedSchedulerClient::connect(&endpoint)
        .await
        .map_err(anyhow::Error::from_boxed)
        .context("connect to the mock worker")?;
    let channel = Channel::from_shared(endpoint)
        .context("endpoint")?
        .connect()
        .await
        .context("connect to the encoder")?;
    let (http, fault) = fault_route(port).await?;
    Ok((
        scheduler,
        enc::token_speed_encoder_client::TokenSpeedEncoderClient::new(channel),
        http,
        fault,
        format!("grpc:{port}"),
    ))
}

/// A media item as the gateway builds it for the TokenSpeed wire: an image
/// with a content hash, an inline feature and one placeholder token at
/// `index` of the prompt (the worker checks the shape before it answers).
fn tokenspeed_media_item(index: usize) -> anyhow::Result<ts::MultimodalItem> {
    Ok(ts::MultimodalItem {
        modality: smg_grpc_client::common_proto::Modality::Image as i32,
        content_hash: vec![u8::try_from(index).context("a small index")? + 1; 8],
        encoder_input: Some(ts::TensorData {
            shape: vec![1, 4],
            dtype: "float32".to_string(),
            payload: Some(ts::tensor_data::Payload::Inline(vec![0; 16].into())),
        }),
        placeholders: vec![ts::PlaceholderRange {
            offset: u32::try_from(index).context("a small index")?,
            length: 1,
        }],
        ..Default::default()
    })
}

/// What the gateway sends a TokenSpeed encoder: the request's media items
/// and one rendezvous room per item.
fn tokenspeed_encode_request(
    id: &str,
    items: usize,
    rooms: &[i64],
) -> anyhow::Result<enc::EncodeRequest> {
    Ok(enc::EncodeRequest {
        request_id: id.to_string(),
        mm_inputs: Some(ts::MultimodalInputs {
            items: (0..items)
                .map(tokenspeed_media_item)
                .collect::<anyhow::Result<_>>()?,
        }),
        items: rooms
            .iter()
            .map(|&bootstrap_room| enc::EncodeItemAssignment { bootstrap_room })
            .collect(),
    })
}

/// The worker's `encodes` count off the admin API's ops status, as a bed
/// reads it.
async fn encodes_served(http: &reqwest::Client, fault: &str, name: &str) -> anyhow::Result<u64> {
    let base = fault
        .split("/admin/fault/")
        .next()
        .context("the admin base")?;
    let status: Value = http
        .get(format!("{base}/admin/ops/all"))
        .send()
        .await
        .context("the ops status")?
        .json()
        .await
        .context("json")?;
    let served = status["workers"]
        .as_array()
        .context("workers")?
        .iter()
        .find(|worker| worker["worker"] == name)
        .map_or(0, |worker| worker["encodes"].as_u64().unwrap_or(0));
    Ok(served)
}

async fn arm(http: &reqwest::Client, fault: &str, query: &str) -> anyhow::Result<()> {
    let armed = http
        .post(format!("{fault}/fail?{query}"))
        .send()
        .await
        .context("arm the fault")?;
    assert_eq!(armed.status(), 200);
    Ok(())
}

#[tokio::test]
async fn a_tokenspeed_encode_worker_accepts_the_media_rooms_counts_them_and_refuses_generate() {
    let (scheduler, mut encoder, http, fault, name) = start_tokenspeed_encoder(false)
        .await
        .expect("the encoder starts");

    // One media item in one room: accepted and counted.
    let before = encodes_served(&http, &fault, &name)
        .await
        .expect("the encode count");
    let answer = encoder
        .encode(tokenspeed_encode_request("ts-e1", 1, &[42]).expect("an encode request"))
        .await
        .expect("the encoder's answer")
        .into_inner();
    assert!(answer.accepted);
    assert_eq!(
        encodes_served(&http, &fault, &name)
            .await
            .expect("the encode count"),
        before + 1
    );

    // Rooms that do not match the items, no item at all, or a room of 0:
    // refused as malformed and not counted.
    for (items, rooms) in [(2usize, &[7i64][..]), (0, &[][..]), (1, &[0][..])] {
        let refused = encoder
            .encode(tokenspeed_encode_request("ts-e2", items, rooms).expect("an encode request"))
            .await
            .expect_err("a malformed encode request");
        assert_eq!(
            refused.code(),
            tonic::Code::InvalidArgument,
            "{items} item(s), rooms {rooms:?}: {refused:?}"
        );
    }
    assert_eq!(
        encodes_served(&http, &fault, &name)
            .await
            .expect("the encode count"),
        before + 1
    );

    // An item without its feature: the encode worker runs the tower on it
    // and has no room to fall back on, so the request is refused and not
    // counted.
    let mut featureless = tokenspeed_encode_request("ts-e3", 1, &[43]).expect("an encode request");
    featureless.mm_inputs.as_mut().expect("the items").items[0].encoder_input = None;
    let refused = encoder
        .encode(featureless)
        .await
        .expect_err("an item without its feature");
    assert_eq!(refused.code(), tonic::Code::InvalidArgument, "{refused:?}");
    assert!(
        refused.message().contains("media item 0")
            && refused.message().contains("no encoder input"),
        "{refused:?}"
    );
    assert_eq!(
        encodes_served(&http, &fault, &name)
            .await
            .expect("the encode count"),
        before + 1
    );

    // A `Generate` went to the wrong pool: this worker takes `Encode`.
    let wrong_pool = scheduler
        .generate(request("ts-g1", &[1, 2, 3], false))
        .await
        .err()
        .expect("the wrong pool, not a stream");
    assert_eq!(
        wrong_pool.code(),
        tonic::Code::FailedPrecondition,
        "{wrong_pool:?}"
    );

    // It advertises its role and the bootstrap port it bound, where the
    // prefill side's engine would come for the embedding.
    let info = scheduler.get_server_info().await.expect("server info");
    assert_eq!(
        server_arg(&info, "disaggregation_mode").as_deref(),
        Some("encode")
    );
    assert!(
        server_arg(&info, "disaggregation_bootstrap_port").is_some(),
        "{info:?}"
    );
}

/// The encoder servicer reads its feature through the generic tensor reader,
/// not the scheduler's feature path: an SHM handle in a dtype the scheduler
/// refuses for its feature is accepted here, with the byte length the
/// generic reader checks.
#[tokio::test]
async fn a_tokenspeed_encode_worker_reads_an_shm_feature_as_the_encoder_servicer_does() {
    let (_scheduler, mut encoder, http, fault, name) = start_tokenspeed_encoder(false)
        .await
        .expect("the encoder starts");
    let before = encodes_served(&http, &fault, &name)
        .await
        .expect("the encode count");
    let mut shm = tokenspeed_encode_request("ts-shm", 1, &[45]).expect("an encode request");
    shm.mm_inputs.as_mut().expect("the items").items[0].encoder_input = Some(ts::TensorData {
        shape: vec![1, 4],
        dtype: "float64".to_string(),
        payload: Some(ts::tensor_data::Payload::Shm(
            smg_grpc_client::common_proto::ShmHandle {
                name: "smg-mm-enc".to_string(),
                nbytes: 32,
                ..Default::default()
            },
        )),
    });
    let answer = encoder
        .encode(shm)
        .await
        .expect("a float64 SHM feature on the encoder")
        .into_inner();
    assert!(answer.accepted);
    assert_eq!(
        encodes_served(&http, &fault, &name)
            .await
            .expect("the encode count"),
        before + 1
    );

    let mut short = tokenspeed_encode_request("ts-shm-short", 1, &[46]).expect("an encode request");
    short.mm_inputs.as_mut().expect("the items").items[0].encoder_input = Some(ts::TensorData {
        shape: vec![1, 4],
        dtype: "float64".to_string(),
        payload: Some(ts::tensor_data::Payload::Shm(
            smg_grpc_client::common_proto::ShmHandle {
                name: "smg-mm-enc".to_string(),
                nbytes: 16,
                ..Default::default()
            },
        )),
    });
    let refused = encoder
        .encode(short)
        .await
        .expect_err("a byte length short of the shape");
    assert_eq!(refused.code(), tonic::Code::InvalidArgument, "{refused:?}");
    assert!(refused.message().contains("byte length 16"), "{refused:?}");
    assert_eq!(
        encodes_served(&http, &fault, &name)
            .await
            .expect("the encode count"),
        before + 1
    );
}

/// Both servicers pull a remote handle for the item's feature alone: the
/// encoder accepts a remote feature as the scheduler does, and a remote side
/// tensor is refused, as the generic reader's `tensor_payload_bytes` refuses
/// it on either.
#[tokio::test]
async fn a_tokenspeed_encode_worker_pulls_a_remote_feature_and_refuses_a_remote_side_tensor() {
    let (_scheduler, mut encoder, http, fault, name) = start_tokenspeed_encoder(false)
        .await
        .expect("the encoder starts");
    let before = encodes_served(&http, &fault, &name)
        .await
        .expect("the encode count");
    let remote = |nbytes: u64| {
        Some(ts::tensor_data::Payload::Remote(
            smg_grpc_client::common_proto::RemoteTensorHandle {
                transport: "nixl".to_string(),
                nbytes,
                ..Default::default()
            },
        ))
    };
    let mut feature = tokenspeed_encode_request("ts-remote", 1, &[47]).expect("an encode request");
    feature.mm_inputs.as_mut().expect("the items").items[0].encoder_input = Some(ts::TensorData {
        shape: vec![1, 4],
        dtype: "float16".to_string(),
        payload: remote(8),
    });
    let answer = encoder
        .encode(feature)
        .await
        .expect("a remote feature on the encoder")
        .into_inner();
    assert!(answer.accepted);
    assert_eq!(
        encodes_served(&http, &fault, &name)
            .await
            .expect("the encode count"),
        before + 1
    );

    let mut side =
        tokenspeed_encode_request("ts-remote-side", 1, &[48]).expect("an encode request");
    side.mm_inputs.as_mut().expect("the items").items[0]
        .model_specific_tensors
        .insert(
            "image_grid_thw".to_string(),
            ts::TensorData {
                shape: vec![1, 3],
                dtype: "int64".to_string(),
                payload: remote(24),
            },
        );
    let refused = encoder
        .encode(side)
        .await
        .expect_err("a remote side tensor the servicer refuses");
    assert_eq!(refused.code(), tonic::Code::InvalidArgument, "{refused:?}");
    assert!(
        refused.message().contains("image_grid_thw")
            && refused.message().contains("remote payload"),
        "{refused:?}"
    );
    assert_eq!(
        encodes_served(&http, &fault, &name)
            .await
            .expect("the encode count"),
        before + 1
    );
}

/// The engine's encoder takes exactly one media item under one room per
/// request, named by a request id: the mock refuses the rest as the engine's
/// adapter does, so a gateway that batched items into one `Encode` or dropped
/// the id would not pass the mock row.
#[tokio::test]
async fn a_tokenspeed_encode_worker_takes_one_item_in_one_room_with_a_request_id() {
    let (_scheduler, mut encoder, http, fault, name) = start_tokenspeed_encoder(false)
        .await
        .expect("the encoder starts");
    let before = encodes_served(&http, &fault, &name)
        .await
        .expect("the encode count");
    for (id, items, rooms) in [("ts-one-two", 2usize, &[7i64, 8][..]), ("", 1, &[9][..])] {
        let refused = encoder
            .encode(tokenspeed_encode_request(id, items, rooms).expect("an encode request"))
            .await
            .expect_err("refused as the engine's adapter refuses it");
        assert_eq!(
            refused.code(),
            tonic::Code::InvalidArgument,
            "{id:?}, {items} item(s), rooms {rooms:?}: {refused:?}"
        );
    }
    assert_eq!(
        encodes_served(&http, &fault, &name)
            .await
            .expect("the encode count"),
        before
    );
    let answer = encoder
        .encode(tokenspeed_encode_request("ts-one", 1, &[10]).expect("an encode request"))
        .await
        .expect("one item in one room with an id")
        .into_inner();
    assert!(answer.accepted);
    assert_eq!(
        encodes_served(&http, &fault, &name)
            .await
            .expect("the encode count"),
        before + 1
    );
}

#[tokio::test]
async fn a_realistic_tokenspeed_encode_worker_takes_the_fault_hooks() {
    let (_scheduler, mut encoder, http, fault, name) = start_tokenspeed_encoder(true)
        .await
        .expect("the encoder starts");

    // One 503 armed: refused before the answer, as the prompt side of a
    // prefill worker is, and the failure is counted.
    arm(&http, &fault, "status=503&count=1")
        .await
        .expect("the fault arms");
    let refused = encoder
        .encode(tokenspeed_encode_request("ts-f1", 1, &[1]).expect("an encode request"))
        .await
        .expect_err("the armed status, not an answer");
    assert_eq!(refused.code(), tonic::Code::Unavailable, "{refused:?}");
    assert_eq!(
        fault_counts(&http, &fault).await.expect("the fault counts"),
        (1, 0)
    );

    // An armed cut: the request is not accepted, the cut is counted, and the
    // side still ran for the bed that counts it.
    arm(&http, &fault, "finish=error&status=503&count=1")
        .await
        .expect("the fault arms");
    let before = encodes_served(&http, &fault, &name)
        .await
        .expect("the encode count");
    let answer = encoder
        .encode(tokenspeed_encode_request("ts-f2", 1, &[2]).expect("an encode request"))
        .await
        .expect("an answer")
        .into_inner();
    assert!(!answer.accepted, "the armed cut is the engine's refusal");
    assert_eq!(
        fault_counts(&http, &fault).await.expect("the fault counts"),
        (1, 1)
    );
    assert_eq!(
        encodes_served(&http, &fault, &name)
            .await
            .expect("the encode count"),
        before + 1
    );

    // A malformed request spends no armed fault: the fault waits for the
    // next well-formed one.
    arm(&http, &fault, "status=503&count=1")
        .await
        .expect("the fault arms");
    let malformed = encoder
        .encode(tokenspeed_encode_request("ts-f3", 2, &[3]).expect("an encode request"))
        .await
        .expect_err("a malformed encode request");
    assert_eq!(malformed.code(), tonic::Code::InvalidArgument);
    assert_eq!(
        fault_counts(&http, &fault).await.expect("the fault counts"),
        (1, 1)
    );
    let refused = encoder
        .encode(tokenspeed_encode_request("ts-f4", 1, &[4]).expect("an encode request"))
        .await
        .expect_err("the armed status, not an answer");
    assert_eq!(refused.code(), tonic::Code::Unavailable, "{refused:?}");
    assert_eq!(
        fault_counts(&http, &fault).await.expect("the fault counts"),
        (2, 1)
    );
}

#[tokio::test]
async fn a_tokenspeed_prefill_worker_checks_the_rooms_of_its_media_items() {
    let (client, _name) = start(Role::Prefill, None).await.expect("the worker starts");
    let room = |item_index: u32, bootstrap_room: i64| ts::EncodeItemBootstrapInfo {
        item_index,
        bootstrap_host: "127.0.0.1".to_string(),
        bootstrap_port: 8998,
        bootstrap_room,
    };
    // The prefill side's own rendezvous rides every request, as on the
    // gateway's wire: the rooms are read at the top of generate, the
    // rendezvous as the frames start, and a request without one ends there.
    let with_media = |id: &str, rooms: Option<Vec<ts::EncodeItemBootstrapInfo>>| {
        let mut req = rendezvous(request(id, &[1, 2, 3], false), 8998);
        req.mm_inputs = Some(ts::MultimodalInputs {
            items: (0..2)
                .map(tokenspeed_media_item)
                .collect::<anyhow::Result<_>>()
                .expect("the media items"),
        });
        req.encode_bootstrap_info = rooms.map(|items| ts::EncodeBootstrapInfo { items });
        req
    };

    // A room for each item: the prompt side's completion, as for any request.
    let frames = generate(
        &client,
        with_media("ts-p1", Some(vec![room(0, 11), room(1, 12)])),
    )
    .await
    .expect("the worker answers");
    let Some(GenResp::Complete(complete)) = &frames[0].response else {
        panic!("a Complete, not {:?}", frames[0]);
    };
    assert!(complete.output_ids.is_empty(), "no output: {complete:?}");
    assert_eq!(complete.finish_reason, "stop");

    // An item without a room, a room of 0, an item named twice, an index off
    // the end: refused, as the engine's prefill would wait on that room and
    // fail.
    for rooms in [
        vec![room(0, 11)],
        vec![room(0, 11), room(1, 0)],
        vec![room(0, 11), room(0, 12)],
        vec![room(0, 11), room(2, 12)],
    ] {
        let refused = client
            .generate(with_media("ts-p2", Some(rooms.clone())))
            .await
            .err()
            .expect("a refused handoff, not a stream");
        assert_eq!(
            refused.code(),
            tonic::Code::InvalidArgument,
            "rooms {rooms:?}: {refused:?}"
        );
    }

    // Rooms with no media at all: the first entry's index is out of range
    // (item 0 of 0), refused as a room off the end is.
    let mut no_media = with_media("ts-p4", Some(vec![room(0, 11)]));
    no_media.mm_inputs = None;
    let refused = client
        .generate(no_media)
        .await
        .err()
        .expect("a refused handoff, not a stream");
    assert_eq!(refused.code(), tonic::Code::InvalidArgument, "{refused:?}");
    assert!(
        refused.message().ends_with("names item 0 of 0"),
        "{refused:?}"
    );

    // No rooms at all: a request without an encoder, served as before.
    let frames = generate(&client, with_media("ts-p3", None))
        .await
        .expect("the worker answers");
    let Some(GenResp::Complete(complete)) = &frames[0].response else {
        panic!("a Complete, not {:?}", frames[0]);
    };
    assert_eq!(complete.finish_reason, "stop");
}

#[tokio::test]
async fn a_tokenspeed_prefill_worker_waits_for_the_encode_workers_bootstrap_room() {
    let (encode_scheduler, encoder, _http, _fault, encode_name) = start_tokenspeed_encoder(false)
        .await
        .expect("the encode worker starts");
    let info = encode_scheduler
        .get_server_info()
        .await
        .expect("the encode worker answers server info");
    let encode_bootstrap_port: i32 = server_arg(&info, "disaggregation_bootstrap_port")
        .expect("the encode worker advertises its bootstrap port")
        .parse()
        .expect("numeric bootstrap port");

    let (prefill, _prefill_name) = start(Role::Prefill, None)
        .await
        .expect("the prefill worker starts");
    let mut req = rendezvous(request("ts-rv-1", &[1, 2, 3], false), 8998);
    let mut item = tokenspeed_media_item(0).expect("the media item");
    item.encoder_input = None;
    req.mm_inputs = Some(ts::MultimodalInputs { items: vec![item] });
    req.encode_bootstrap_info = Some(ts::EncodeBootstrapInfo {
        items: vec![ts::EncodeItemBootstrapInfo {
            item_index: 0,
            bootstrap_host: "127.0.0.1".to_string(),
            bootstrap_port: encode_bootstrap_port,
            bootstrap_room: 77,
        }],
    });

    let mut prefill_fut = Box::pin(generate(&prefill, req));
    assert!(
        tokio::time::timeout(Duration::from_millis(100), &mut prefill_fut)
            .await
            .is_err(),
        "the prefill worker must wait on the encode bootstrap room before completing"
    );

    let mut encoder = encoder;
    let encoded = encoder
        .encode(tokenspeed_encode_request("ts-rv-1", 1, &[77]).expect("an encode request"))
        .await
        .expect("the encode worker accepts the room")
        .into_inner();
    assert!(encoded.accepted);

    let frames = tokio::time::timeout(Duration::from_secs(5), prefill_fut)
        .await
        .expect("prefill completes once the encode room arrives")
        .expect("the prefill worker answers");
    let Some(GenResp::Complete(complete)) = &frames[0].response else {
        panic!("a Complete, not {:?}", frames[0]);
    };
    assert_eq!(complete.finish_reason, "stop");
    let encodes_served = mock_worker::admin_ops::AdminOps::find(&encode_name)
        .map(|ops| ops.status()["encodes"].as_u64().unwrap_or(0))
        .unwrap_or(0);
    assert_eq!(
        encodes_served, 1,
        "the encode worker recorded the request before prefill completed"
    );
}

#[tokio::test]
async fn a_refused_tokenspeed_encode_does_not_unblock_prefill() {
    let (encode_scheduler, mut encoder, http, fault, encode_name) = start_tokenspeed_encoder(true)
        .await
        .expect("the encode worker starts");
    let info = encode_scheduler
        .get_server_info()
        .await
        .expect("the encode worker answers server info");
    let encode_bootstrap_port: i32 = server_arg(&info, "disaggregation_bootstrap_port")
        .expect("the encode worker advertises its bootstrap port")
        .parse()
        .expect("numeric bootstrap port");

    let armed = http
        .post(format!("{fault}/fail?finish=error&count=1"))
        .send()
        .await
        .expect("arm finish=error on encode worker");
    assert!(armed.status().is_success());

    let (prefill, _prefill_name) = start(Role::Prefill, None)
        .await
        .expect("the prefill worker starts");
    let mut req = rendezvous(request("ts-rv-refused", &[1, 2, 3], false), 8998);
    let mut item = tokenspeed_media_item(0).expect("the media item");
    item.encoder_input = None;
    req.mm_inputs = Some(ts::MultimodalInputs { items: vec![item] });
    req.encode_bootstrap_info = Some(ts::EncodeBootstrapInfo {
        items: vec![ts::EncodeItemBootstrapInfo {
            item_index: 0,
            bootstrap_host: "127.0.0.1".to_string(),
            bootstrap_port: encode_bootstrap_port,
            bootstrap_room: 88,
        }],
    });

    let mut prefill_fut = Box::pin(generate(&prefill, req));
    let refused = encoder
        .encode(tokenspeed_encode_request("ts-rv-refused", 1, &[88]).expect("an encode request"))
        .await
        .expect("the encode worker returns an EncodeResponse")
        .into_inner();
    assert!(!refused.accepted, "armed finish=error must refuse encode");

    let encodes_served = mock_worker::admin_ops::AdminOps::find(&encode_name)
        .map(|ops| ops.status()["encodes"].as_u64().unwrap_or(0))
        .unwrap_or(0);
    assert_eq!(encodes_served, 1, "refused encode still increments counter");

    assert!(
        tokio::time::timeout(Duration::from_millis(150), &mut prefill_fut)
            .await
            .is_err(),
        "prefill must remain blocked when encode was refused"
    );

    let accepted = encoder
        .encode(tokenspeed_encode_request("ts-rv-refused-2", 1, &[88]).expect("an encode request"))
        .await
        .expect("the second encode succeeds")
        .into_inner();
    assert!(accepted.accepted);

    let frames = tokio::time::timeout(Duration::from_secs(5), prefill_fut)
        .await
        .expect("prefill completes once an accepted encode records the room")
        .expect("the prefill worker answers");
    let Some(GenResp::Complete(complete)) = &frames[0].response else {
        panic!("a Complete, not {:?}", frames[0]);
    };
    assert_eq!(complete.finish_reason, "stop");
}

#[tokio::test]
async fn a_tokenspeed_prefill_worker_stops_cleanly_while_awaiting_encode_bootstrap() {
    let (encode_scheduler, _encoder, _http, _fault, _encode_name) = start_tokenspeed_encoder(false)
        .await
        .expect("the encode worker starts");
    let info = encode_scheduler
        .get_server_info()
        .await
        .expect("the encode worker answers server info");
    let encode_bootstrap_port: i32 = server_arg(&info, "disaggregation_bootstrap_port")
        .expect("the encode worker advertises its bootstrap port")
        .parse()
        .expect("numeric bootstrap port");

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind prefill gRPC listener");
    let prefill_port = listener.local_addr().expect("prefill addr").port();
    let cfg = Arc::new(Config {
        model_id: "roles-test".to_string(),
        grpc_base_port: prefill_port,
        grpc_count: 1,
        output_tokens: 3,
        role: Some(Role::Prefill),
        ..Config::default()
    });
    use tokio::sync::oneshot;

    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    #[expect(
        clippy::disallowed_methods,
        reason = "the test joins the server task after triggering shutdown"
    )]
    let server_task = tokio::spawn(mock_worker::grpc::serve_with_listener_until(
        cfg,
        listener,
        async move {
            let _ = shutdown_rx.await;
        },
    ));

    let prefill = connect(prefill_port).await.expect("connect to prefill");
    let mut req = rendezvous(request("ts-rv-stop", &[1, 2, 3], false), 8998);
    let mut item = tokenspeed_media_item(0).expect("the media item");
    item.encoder_input = None;
    req.mm_inputs = Some(ts::MultimodalInputs { items: vec![item] });
    req.encode_bootstrap_info = Some(ts::EncodeBootstrapInfo {
        items: vec![ts::EncodeItemBootstrapInfo {
            item_index: 0,
            bootstrap_host: "127.0.0.1".to_string(),
            bootstrap_port: encode_bootstrap_port,
            bootstrap_room: 99,
        }],
    });

    #[expect(
        clippy::disallowed_methods,
        reason = "the test awaits the RPC task immediately after triggering shutdown"
    )]
    let call_task = tokio::spawn(async move { prefill.generate(req).await });
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(!call_task.is_finished(), "prefill is waiting on room 99");

    let _ = shutdown_tx.send(());

    let call_result = tokio::time::timeout(Duration::from_secs(2), call_task)
        .await
        .expect("prefill RPC unblocks on shutdown")
        .expect("call task joins");
    let Err(status) = call_result else {
        panic!("stopping prefill must return Unavailable");
    };
    assert_eq!(status.code(), tonic::Code::Unavailable);
    assert!(
        status.message().contains("stopping"),
        "unexpected status: {status:?}"
    );

    tokio::time::timeout(Duration::from_secs(2), server_task)
        .await
        .expect("prefill server drains and exits cleanly")
        .expect("server task joins");
}
