//! A file of its own: a script is loaded for every worker of a process, so this replay shares none
//! with the tests of `record.rs`.

use std::{sync::Arc, time::Duration};

use anyhow::Context as _;
use futures::StreamExt as _;
use mock_worker::{
    config::{Config, ReplayConfig, SchedulerWire},
    grpc, script,
};
use smg_grpc_client::{
    vllm_proto as vllm, TokenSpeedSchedulerClient, TrtllmServiceClient, VllmEngineClient,
};
use tokio::{
    io::{AsyncReadExt as _, AsyncWriteExt as _},
    net::{TcpListener, TcpSocket},
};
use tonic_health::pb::{
    health_client::HealthClient,
    health_server::{Health, HealthServer},
};

fn config(model: &str, wire: SchedulerWire, replay: ReplayConfig) -> Config {
    Config {
        model_id: model.to_string(),
        tokenizer_path: "/nonexistent/tokenizer-dir".to_string(),
        output_tokens: 3,
        grpc_wire: wire,
        replay,
        ..Config::default()
    }
}

async fn start(cfg: Config) -> anyhow::Result<String> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .context("bind a free port")?;
    let port = listener.local_addr().context("listener address")?.port();
    #[expect(
        clippy::disallowed_methods,
        reason = "the server serves until the test process exits"
    )]
    let _server = tokio::spawn(grpc::serve_with_listener(Arc::new(cfg), listener));
    let address = format!("http://127.0.0.1:{port}");
    TokenSpeedSchedulerClient::connect(&address)
        .await
        .map_err(anyhow::Error::from_boxed)
        .context("connect to the worker")?;
    Ok(address)
}

async fn vllm_client(address: &str) -> anyhow::Result<VllmEngineClient> {
    VllmEngineClient::connect(address)
        .await
        .map_err(anyhow::Error::from_boxed)
        .context("connect to the worker")
}

async fn frames(
    client: &VllmEngineClient,
    req: vllm::GenerateRequest,
) -> anyhow::Result<Vec<vllm::GenerateResponse>> {
    let mut stream = client.generate(req).await.context("an answer")?;
    let mut frames = Vec::new();
    while let Some(frame) = stream.next().await {
        frames.push(*frame.context("a response frame")?);
    }
    stream.mark_completed();
    Ok(frames)
}

#[tokio::test]
async fn a_recording_on_the_vllm_wire_replays_and_shapes_the_model_of_another_wire(
) -> anyhow::Result<()> {
    let dir = tempfile::tempdir().context("temp dir")?;
    let record = dir.path().join("session.jsonl");
    // A line that states what its request asked is a recorded line however it came: posted through
    // the admin API it makes a miss fail on the process's gRPC workers, and dropping the queue does
    // not undo that.
    let plain = start(config(
        "plain",
        SchedulerWire::Vllm,
        ReplayConfig::default(),
    ))
    .await?;
    let port = plain.rsplit(':').next().context("the port of the worker")?;
    let worker = format!("grpc:{port}");
    let plain = vllm_client(&plain).await?;
    let miss = vllm::GenerateRequest {
        request_id: "a-miss".to_string(),
        input: Some(vllm::generate_request::Input::Tokenized(
            vllm::TokenizedInput {
                input_ids: vec![99],
                original_text: String::new(),
            },
        )),
        stream: true,
        ..Default::default()
    };
    let line = |line: serde_json::Value| {
        let line = script::Answer::parse(&line).map_err(anyhow::Error::msg)?;
        script::enqueue(&worker, vec![line]).context("a started worker")?;
        anyhow::Ok(())
    };
    line(serde_json::json!({"input_ids": [7], "output_ids": [1]}))?;
    assert!(
        !frames(&plain, miss.clone()).await?.is_empty(),
        "a line of a prompt alone: the engine answers a miss"
    );
    line(serde_json::json!({
        "input_ids": [7], "output_ids": [1], "recorded": {"asked": {"stream": true}},
    }))?;
    for dropped in [false, true] {
        if dropped {
            script::clear(&worker).context("a started worker")?;
        }
        let failed = match plain.generate(miss.clone()).await {
            Err(error) => error,
            Ok(_) => anyhow::bail!("a miss has no answer once a recorded line is held"),
        };
        assert_eq!(failed.code(), tonic::Code::Internal, "{failed}");
    }

    let engine = start(Config {
        supports_vision: Some(true),
        ..config("the-engine", SchedulerWire::Vllm, ReplayConfig::default())
    })
    .await?;
    let answer = script::Answer::parse(&serde_json::json!({"output_ids": [7, 8, 9]}))
        .map_err(anyhow::Error::msg)
        .context("an answer")?;
    let port = engine
        .rsplit(':')
        .next()
        .context("the port of the engine")?;
    script::enqueue(&format!("grpc:{port}"), vec![answer]).context("a started worker")?;
    let recorder = start(config(
        "the-recorder",
        SchedulerWire::Vllm,
        ReplayConfig {
            record_upstream: Some(engine.replacen("http://", "grpc://", 1)),
            record: Some(record.clone()),
            ..ReplayConfig::default()
        },
    ))
    .await?;
    let ask = vllm::GenerateRequest {
        request_id: "on-the-vllm-wire".to_string(),
        input: Some(vllm::generate_request::Input::Tokenized(
            vllm::TokenizedInput {
                input_ids: vec![11, 12, 13],
                original_text: String::new(),
            },
        )),
        stream: true,
        ..Default::default()
    };
    let through = vllm_client(&recorder).await?;
    let model = through.get_model_info().await.context("the model info")?;
    let server = through.get_server_info().await.context("the server info")?;
    let recorded = frames(&through, ask.clone()).await?;
    assert!(!recorded.is_empty(), "the engine answered");
    let written = || {
        std::fs::read_to_string(&record)
            .unwrap_or_default()
            .lines()
            .count()
    };
    for _ in 0..500 {
        if written() == 1 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(written(), 1, "one line for the one choice asked");

    let script = ReplayConfig {
        script: Some(record),
        ..ReplayConfig::default()
    };
    let replay = start(config("the-replay", SchedulerWire::Vllm, script.clone())).await?;
    let replay = vllm_client(&replay).await?;
    assert_eq!(frames(&replay, ask).await?, recorded);
    assert_eq!(
        replay.get_model_info().await.context("the model info")?,
        model
    );
    assert_eq!(
        replay.get_server_info().await.context("the server info")?,
        server
    );

    let other = start(config(
        "the-replay",
        SchedulerWire::TokenSpeed,
        script.clone(),
    ))
    .await?;
    let other = TokenSpeedSchedulerClient::connect(&other)
        .await
        .map_err(anyhow::Error::from_boxed)
        .context("connect to the worker")?;
    let stated = other.get_model_info().await.context("the model info")?;
    assert!(
        format!("{stated:?}").contains("supports_vision: true"),
        "what shapes a request is the recording's on another wire: {stated:?}"
    );

    let bounded = start(Config {
        context_length: 77,
        ..config("the-replay", SchedulerWire::Trtllm, script)
    })
    .await?;
    let bounded = TrtllmServiceClient::connect(&bounded)
        .await
        .map_err(anyhow::Error::from_boxed)
        .context("connect to the worker")?;
    let stated = bounded.get_model_info().await.context("the model info")?;
    assert_eq!(
        [stated.max_input_len, stated.max_seq_len, stated.vocab_size],
        [
            model.max_req_input_len,
            i32::try_from(model.max_context_length)?,
            i32::try_from(model.vocab_size)?,
        ],
        "the bounds of the recording on the TensorRT-LLM wire"
    );
    Ok(())
}

async fn echo(request: axum::extract::Request) -> axum::response::Response {
    let mut response = axum::response::Response::new(axum::body::Body::empty());
    let headers = response.headers_mut();
    let fixed = axum::http::HeaderValue::from_static;
    headers.insert("content-type", fixed("application/grpc"));
    headers.insert("grpc-status", fixed("0"));
    if let Some(asked) = request.headers().get("x-asked") {
        headers.insert("x-answered", asked.clone());
    }
    response
}

#[tokio::test]
async fn a_recorder_hands_the_metadata_of_a_call_both_ways() -> anyhow::Result<()> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .context("bind a free port")?;
    let engine = listener.local_addr().context("listener address")?.port();
    let routes = tonic::service::Routes::from(axum::Router::new().fallback(echo));
    #[expect(
        clippy::disallowed_methods,
        reason = "the server serves until the test process exits"
    )]
    let _engine = tokio::spawn(
        tonic::transport::Server::builder()
            .add_routes(routes)
            .serve_with_incoming(tokio_stream::wrappers::TcpListenerStream::new(listener)),
    );
    let dir = tempfile::tempdir().context("temp dir")?;
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .context("bind a free port")?;
    let recorder = listener.local_addr().context("listener address")?.port();
    let cfg = config(
        "the-recorder",
        SchedulerWire::Vllm,
        ReplayConfig {
            record_upstream: Some(format!("grpc://127.0.0.1:{engine}")),
            record: Some(dir.path().join("session.jsonl")),
            ..ReplayConfig::default()
        },
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "the server serves until the test process exits"
    )]
    let _recorder = tokio::spawn(grpc::serve_with_listener(Arc::new(cfg), listener));
    let channel = tonic::transport::Endpoint::from_shared(format!("http://127.0.0.1:{recorder}"))
        .context("the address of the recorder")?
        .connect()
        .await
        .context("connect to the recorder")?;
    let mut call = tonic::Request::new(tonic_health::pb::HealthCheckRequest {
        service: String::new(),
    });
    let asked = tonic::metadata::MetadataValue::from_static("forty-two");
    call.metadata_mut().insert("x-asked", asked);
    let answer = HealthClient::new(channel)
        .watch(call)
        .await
        .context("the engine answers through the recorder")?;
    let answered = answer.metadata().get("x-answered");
    assert_eq!(
        answered.and_then(|value| value.to_str().ok()),
        Some("forty-two"),
        "the engine read the metadata of the call, and the caller that of its answer"
    );
    Ok(())
}

async fn recorder(
    upstream: u16,
    limit: Option<usize>,
    dir: &std::path::Path,
) -> anyhow::Result<tonic::transport::Channel> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .context("bind a free port")?;
    let port = listener.local_addr().context("listener address")?.port();
    let mut cfg = config(
        "the-recorder",
        SchedulerWire::Vllm,
        ReplayConfig {
            record_upstream: Some(format!("grpc://127.0.0.1:{upstream}")),
            record: Some(dir.join("session.jsonl")),
            ..ReplayConfig::default()
        },
    );
    if let Some(limit) = limit {
        cfg.grpc_max_message_bytes = limit;
    }
    #[expect(
        clippy::disallowed_methods,
        reason = "the server serves until the test process exits"
    )]
    let _recorder = tokio::spawn(grpc::serve_with_listener(Arc::new(cfg), listener));
    tonic::transport::Endpoint::from_shared(format!("http://127.0.0.1:{port}"))
        .context("the address of the recorder")?
        .connect()
        .await
        .context("connect to the recorder")
}

fn check(service: String) -> tonic_health::pb::HealthCheckRequest {
    tonic_health::pb::HealthCheckRequest { service }
}

#[test]
fn a_request_message_over_the_size_limit_reads_its_status_through_the_recorder(
) -> anyhow::Result<()> {
    // A runtime of the test's own, let go without waiting for its threads: a recorder that did not
    // end the forwarded request would keep one busy forever.
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .context("a runtime")?;
    let told = runtime.block_on(async {
        let engine = start(config(
            "the-engine",
            SchedulerWire::Vllm,
            ReplayConfig::default(),
        ))
        .await?;
        let engine = engine
            .rsplit(':')
            .next()
            .context("the port of the engine")?;
        let dir = tempfile::tempdir().context("temp dir")?;
        let channel = recorder(engine.parse()?, Some(4096), dir.path()).await?;
        let bound = Duration::from_secs(10);
        let mut client = HealthClient::new(channel);
        let large = client.check(check("s".repeat(8192)));
        let refused = match tokio::time::timeout(bound, large).await {
            Err(_) => anyhow::bail!("the recorder answered nothing inside {bound:?}"),
            Ok(Ok(answer)) => anyhow::bail!("a message over the limit was answered: {answer:?}"),
            Ok(Err(status)) => status,
        };
        anyhow::ensure!(
            refused.code() == tonic::Code::OutOfRange,
            "the status of the message that did not read: {refused}"
        );
        let next = client.check(check(String::new()));
        tokio::time::timeout(bound, next)
            .await
            .context("the recorder serves the next call")?
            .context("the engine answers the next call")?;
        anyhow::Ok(())
    });
    runtime.shutdown_background();
    told
}

#[tokio::test]
async fn a_recorder_whose_engine_does_not_listen_says_so_at_the_first_call() -> anyhow::Result<()> {
    // A port bound and never listening, so a connect is refused and no other test of the process
    // draws it as a free port.
    let held = TcpSocket::new_v4().context("a TCP socket")?;
    held.bind("127.0.0.1:0".parse()?)
        .context("bind a free port")?;
    let closed = held.local_addr().context("the bound address")?.port();
    assert!(
        TcpListener::bind(("127.0.0.1", closed)).await.is_err(),
        "no other socket can take the port while the case runs"
    );
    let dir = tempfile::tempdir().context("temp dir")?;
    let channel = recorder(closed, None, dir.path()).await?;
    let Err(refused) = HealthClient::new(channel).check(check(String::new())).await else {
        anyhow::bail!("a call was answered with no engine behind the recorder");
    };
    assert_eq!(refused.code(), tonic::Code::Unavailable, "{refused}");
    assert!(
        refused.message().starts_with("the recorder's upstream"),
        "the failure is the recorder's to name: {refused}"
    );
    drop(held);
    Ok(())
}

async fn resets(listener: &TcpListener, reason: u32, answers: bool) -> std::io::Result<()> {
    let (mut engine, _) = listener.accept().await?;
    engine.read_exact(&mut [0; 24]).await?;
    engine.write_all(&[0, 0, 0, 4, 0, 0, 0, 0, 0]).await?;
    loop {
        let mut head = [0; 9];
        engine.read_exact(&mut head).await?;
        let [high, mid, low, kind, flags, stream @ ..] = head;
        let length = u32::from_be_bytes([0, high, mid, low]);
        let mut payload = vec![0; usize::try_from(length).unwrap_or(usize::MAX)];
        engine.read_exact(&mut payload).await?;
        match (kind, flags & 1) {
            (4, 0) => engine.write_all(&[0, 0, 0, 4, 1, 0, 0, 0, 0]).await?,
            (1, _) => {
                let mut frames = Vec::new();
                if answers {
                    // Headers that end no stream, as HPACK writes them:
                    // `:status: 200`, `content-type: application/grpc`.
                    frames.extend_from_slice(&[0, 0, 20, 1, 4]);
                    frames.extend_from_slice(&stream);
                    frames.extend_from_slice(&[0x88, 0x0f, 0x10, 0x10]);
                    frames.extend_from_slice(b"application/grpc");
                }
                frames.extend_from_slice(&[0, 0, 4, 3, 0]);
                frames.extend_from_slice(&stream);
                frames.extend_from_slice(&reason.to_be_bytes());
                engine.write_all(&frames).await?;
            }
            _ => {}
        }
    }
}

async fn reset(
    channel: tonic::transport::Channel,
    listener: &TcpListener,
    reason: u32,
    answers: bool,
) -> anyhow::Result<tonic::Status> {
    let mut client = HealthClient::new(channel);
    let call = client.check(check(String::new()));
    let told = tokio::time::timeout(Duration::from_secs(10), async {
        tokio::select! {
            told = call => told.err().context("a call the engine reset was answered"),
            ended = resets(listener, reason, answers) => {
                anyhow::bail!("the engine ended first: {ended:?}")
            }
        }
    });
    told.await
        .context("neither the call nor the engine ended")?
}

async fn a_reset_reads_its_code_through_the_recorder(answers: bool) -> anyhow::Result<()> {
    const CALM: u32 = 0xb;
    let engine = TcpListener::bind("127.0.0.1:0")
        .await
        .context("bind a free port")?;
    let port = engine.local_addr().context("listener address")?.port();
    let channel = tonic::transport::Endpoint::from_shared(format!("http://127.0.0.1:{port}"))
        .context("the address of the engine")?
        .connect_lazy();
    let direct = reset(channel, &engine, CALM, answers).await?;
    assert_eq!(direct.code(), tonic::Code::ResourceExhausted, "{direct}");
    let dir = tempfile::tempdir().context("temp dir")?;
    let through = recorder(port, None, dir.path()).await?;
    let recorded = reset(through, &engine, CALM, answers).await?;
    assert_eq!(recorded.code(), direct.code(), "{recorded}");
    assert!(
        recorded.message().starts_with("the recorder's upstream"),
        "the failure is the recorder's to name: {recorded}"
    );
    Ok(())
}

#[tokio::test]
async fn a_call_the_engine_resets_reads_its_code_through_the_recorder() -> anyhow::Result<()> {
    a_reset_reads_its_code_through_the_recorder(false).await
}

#[tokio::test]
async fn a_call_reset_behind_the_engines_headers_reads_alike() -> anyhow::Result<()> {
    a_reset_reads_its_code_through_the_recorder(true).await
}

struct Trailing;

#[tonic::async_trait]
impl Health for Trailing {
    type WatchStream = futures::stream::Iter<
        std::vec::IntoIter<Result<tonic_health::pb::HealthCheckResponse, tonic::Status>>,
    >;

    async fn check(
        &self,
        _request: tonic::Request<tonic_health::pb::HealthCheckRequest>,
    ) -> Result<tonic::Response<tonic_health::pb::HealthCheckResponse>, tonic::Status> {
        Err(tonic::Status::unimplemented(
            "this engine answers Watch alone",
        ))
    }

    async fn watch(
        &self,
        _request: tonic::Request<tonic_health::pb::HealthCheckRequest>,
    ) -> Result<tonic::Response<Self::WatchStream>, tonic::Status> {
        let mut trailers = tonic::metadata::MetadataMap::new();
        let ended = tonic::metadata::MetadataValue::from_static("well");
        trailers.insert("x-ended", ended);
        let ended = tonic::Status::with_metadata(tonic::Code::Ok, "", trailers);
        let answer = tonic_health::pb::HealthCheckResponse { status: 1 };
        Ok(tonic::Response::new(futures::stream::iter(vec![
            Ok(answer),
            Err(ended),
        ])))
    }
}

#[tokio::test]
async fn a_recorder_hands_on_the_trailers_of_a_call_that_ended_well() -> anyhow::Result<()> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .context("bind a free port")?;
    let engine = listener.local_addr().context("listener address")?.port();
    let service = HealthServer::new(Trailing);
    #[expect(
        clippy::disallowed_methods,
        reason = "the server serves until the test process exits"
    )]
    let _engine = tokio::spawn(
        tonic::transport::Server::builder()
            .add_service(service)
            .serve_with_incoming(tokio_stream::wrappers::TcpListenerStream::new(listener)),
    );
    let dir = tempfile::tempdir().context("temp dir")?;
    let channel = recorder(engine, None, dir.path()).await?;
    let mut answers = HealthClient::new(channel)
        .watch(check(String::new()))
        .await
        .context("the engine answers through the recorder")?
        .into_inner();
    let mut read = 0;
    while answers.message().await.context("an answer")?.is_some() {
        read += 1;
    }
    assert_eq!(read, 1, "the one answer of the engine");
    let trailers = answers.trailers().await.context("the end of the call")?;
    let ended = trailers
        .as_ref()
        .and_then(|trailers| trailers.get("x-ended"));
    assert_eq!(
        ended.and_then(|value| value.to_str().ok()),
        Some("well"),
        "the trailer of the engine behind its last message: {trailers:?}"
    );
    Ok(())
}
