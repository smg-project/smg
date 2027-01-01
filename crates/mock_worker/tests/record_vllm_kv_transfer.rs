//! A file of its own: a script is loaded for every worker of a process, so this replay shares none
//! with the other recording tests.

use std::{sync::Arc, time::Duration};

use anyhow::Context as _;
use futures::StreamExt as _;
use mock_worker::{
    config::{Config, ReplayConfig, SchedulerWire},
    grpc, script,
};
use smg_grpc_client::{vllm_proto as vllm, TokenSpeedSchedulerClient, VllmEngineClient};
use tokio::net::TcpListener;

fn config(model: &str, replay: ReplayConfig) -> Config {
    Config {
        model_id: model.to_string(),
        tokenizer_path: "/nonexistent/tokenizer-dir".to_string(),
        output_tokens: 2,
        grpc_wire: SchedulerWire::Vllm,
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

fn tokenized(id: &str, input_ids: &[u32]) -> vllm::GenerateRequest {
    vllm::GenerateRequest {
        request_id: id.to_string(),
        input: Some(vllm::generate_request::Input::Tokenized(
            vllm::TokenizedInput {
                input_ids: input_ids.to_vec(),
                original_text: String::new(),
            },
        )),
        stream: false,
        ..Default::default()
    }
}

async fn output_ids(
    client: &VllmEngineClient,
    req: vllm::GenerateRequest,
) -> anyhow::Result<Vec<u32>> {
    let mut stream = client.generate(req).await.context("an answer")?;
    let mut out = Vec::new();
    while let Some(frame) = stream.next().await {
        if let Some(vllm::generate_response::Response::Complete(complete)) =
            frame.context("a response frame")?.response
        {
            out = complete.output_ids;
        }
    }
    stream.mark_completed();
    Ok(out)
}

#[tokio::test]
async fn recorded_kv_transfer_refusals_do_not_poison_valid_replay_calls() -> anyhow::Result<()> {
    let dir = tempfile::tempdir().context("temp dir")?;
    let record = dir.path().join("kv-transfer.jsonl");

    let engine = start(config("the-engine", ReplayConfig::default())).await?;
    let port = engine.rsplit(':').next().context("engine port")?;
    script::enqueue(
        &format!("grpc:{port}"),
        vec![
            script::Answer::parse(&serde_json::json!({"output_ids": [10, 11]}))
                .map_err(anyhow::Error::msg)?,
            script::Answer::parse(&serde_json::json!({"output_ids": [20, 21]}))
                .map_err(anyhow::Error::msg)?,
        ],
    )
    .context("enqueue engine answers")?;

    let recorder = start(config(
        "the-recorder",
        ReplayConfig {
            record_upstream: Some(engine.replacen("http://", "grpc://", 1)),
            record: Some(record.clone()),
            ..ReplayConfig::default()
        },
    ))
    .await?;
    let through = vllm_client(&recorder).await?;

    let mut bad_legacy = tokenized("rec-legacy-bad", &[1, 2, 3]);
    bad_legacy.kv_transfer_params = Some(vllm::KvTransferParams {
        remote_host: "10.0.0.9".to_string(),
        remote_port: 65_536,
    });
    let err = through
        .generate(bad_legacy.clone())
        .await
        .err()
        .context("bad legacy port must be refused during recording")?;
    assert_eq!(err.code(), tonic::Code::InvalidArgument, "{err:?}");

    let mut good_legacy = tokenized("rec-legacy-good", &[1, 2, 3]);
    good_legacy.kv_transfer_params = Some(vllm::KvTransferParams {
        remote_host: "10.0.0.9".to_string(),
        remote_port: 5600,
    });
    assert_eq!(
        output_ids(&through, good_legacy.clone()).await?,
        vec![10, 11]
    );

    let mut bad_json = tokenized("rec-json-bad", &[4, 5, 6]);
    bad_json.kv_transfer_params_json = Some("[1]".to_string());
    let err = through
        .generate(bad_json.clone())
        .await
        .err()
        .context("non-object JSON must be refused during recording")?;
    assert_eq!(err.code(), tonic::Code::InvalidArgument, "{err:?}");

    let mut good_json = tokenized("rec-json-good", &[4, 5, 6]);
    good_json.kv_transfer_params_json = Some(r#"{"do_remote_prefill":true}"#.to_string());
    assert_eq!(output_ids(&through, good_json.clone()).await?, vec![20, 21]);

    let written = || {
        std::fs::read_to_string(&record)
            .unwrap_or_default()
            .lines()
            .count()
    };
    for _ in 0..500 {
        if written() == 4 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        written(),
        4,
        "four recorded lines (two refusals, two answers)"
    );

    let replay = start(config(
        "the-replay",
        ReplayConfig {
            script: Some(record),
            ..ReplayConfig::default()
        },
    ))
    .await?;
    let replay = vllm_client(&replay).await?;

    let err = replay
        .generate(bad_legacy)
        .await
        .err()
        .context("bad legacy port must be refused during replay")?;
    assert_eq!(err.code(), tonic::Code::InvalidArgument, "{err:?}");
    assert_eq!(
        err.message(),
        "Invalid kv_transfer_params: remote_host must be set and remote_port must be in [1, 65535]."
    );
    assert_eq!(
        output_ids(&replay, good_legacy).await?,
        vec![10, 11],
        "valid legacy call gets its own recorded answer, not the recorded refusal"
    );

    let err = replay
        .generate(bad_json)
        .await
        .err()
        .context("non-object JSON must be refused during replay")?;
    assert_eq!(err.code(), tonic::Code::InvalidArgument, "{err:?}");
    assert_eq!(
        err.message(),
        "kv_transfer_params_json must be a JSON object"
    );
    assert_eq!(
        output_ids(&replay, good_json).await?,
        vec![20, 21],
        "valid JSON call gets its own recorded answer, not the recorded refusal"
    );

    Ok(())
}
