use std::time::Duration;

use anyhow::Context as _;
use mock_worker::config::{Config, SchedulerWire};
use smg_grpc_client::{
    SglangSchedulerClient, TokenSpeedSchedulerClient, TrtllmServiceClient, VllmEngineClient,
};

mod common;

#[tokio::test]
async fn grpc_model_info_carries_the_models_sampling_defaults() {
    let client = common::start(Config {
        model_id: "a-model".to_string(),
        default_sampling_params_json: r#"{"temperature":0.7,"top_k":20}"#.to_string(),
        ..Config::default()
    })
    .await
    .expect("the worker starts");
    let info = client.get_model_info().await.expect("model info");
    assert_eq!(info.model_path, "a-model");
    assert_eq!(
        info.default_sampling_params_json,
        r#"{"temperature":0.7,"top_k":20}"#
    );
}

#[tokio::test]
async fn grpc_model_info_reports_no_sampling_defaults_when_the_model_declares_none() {
    let client = common::start(Config::default())
        .await
        .expect("the worker starts");
    let info = client.get_model_info().await.expect("model info");
    assert_eq!(info.default_sampling_params_json, "");
}

async fn start_worker(
    wire: SchedulerWire,
    flags: &[&str],
) -> anyhow::Result<(common::MockChild, String, [String; 2])> {
    let name = wire.as_str();
    let (child, [port], answer) = common::start_mock_on_ports_async(
        env!("CARGO_BIN_EXE_mock-worker"),
        common::MAX_BIND_ATTEMPTS,
        Duration::from_secs(10),
        common::free_ports,
        |&[port]| {
            ["--grpc-count", "1", "--grpc-wire", name, "--grpc-base-port"]
                .into_iter()
                .map(str::to_string)
                .chain([port.to_string()])
                .chain(flags.iter().map(|s| (*s).to_string()))
                .collect()
        },
        |&[port]| async move { stated(wire, &format!("http://127.0.0.1:{port}")).await },
    )
    .await
    .with_context(|| format!("no model info from the {name} worker"))?;
    let address = format!("http://127.0.0.1:{port}");
    Ok((
        child,
        address,
        answer.with_context(|| format!("model info of the {name} worker"))?,
    ))
}

async fn stated(wire: SchedulerWire, address: &str) -> Option<Result<[String; 2], tonic::Status>> {
    Some(match wire {
        SchedulerWire::Vllm => {
            let client = VllmEngineClient::connect(address).await.ok()?;
            let info = client.get_model_info().await;
            info.map(|info| [info.model_path, info.tokenizer_path])
        }
        SchedulerWire::TokenSpeed => {
            let client = TokenSpeedSchedulerClient::connect(address).await.ok()?;
            let info = client.get_model_info().await;
            info.map(|info| [info.model_path, info.tokenizer_path])
        }
        SchedulerWire::Sglang => {
            let client = SglangSchedulerClient::connect(address).await.ok()?;
            let info = client.get_model_info().await;
            info.map(|info| [info.model_path, info.tokenizer_path])
        }
        // The model info of this wire names the model alone: it states no tokenizer path.
        SchedulerWire::Trtllm => {
            let client = TrtllmServiceClient::connect(address).await.ok()?;
            let info = client.get_model_info().await;
            info.map(|info| [info.model_id, String::new()])
        }
    })
}

#[tokio::test]
async fn a_replay_states_the_recorded_tokenizer_path_unless_started_with_one_of_its_own(
) -> anyhow::Result<()> {
    const ENGINE: &str = "/engine-host/tokenizer";
    const REPLAY: &str = "/replay-host/tokenizer";
    let dir = tempfile::tempdir().context("temp dir")?;
    for wire in [
        SchedulerWire::Vllm,
        SchedulerWire::TokenSpeed,
        SchedulerWire::Sglang,
    ] {
        let name = wire.as_str();
        let (_engine_process, engine, engine_paths) =
            start_worker(wire, &["--model", "the-engine", "--tokenizer", ENGINE]).await?;
        assert_eq!(engine_paths, ["the-engine", ENGINE], "{name}");

        let record = dir.path().join(format!("{name}.jsonl"));
        let record = record.to_str().context("a UTF-8 path")?;
        let upstream = engine.replacen("http://", "grpc://", 1);
        let (_recorder_process, _recorder, recorder_paths) =
            start_worker(wire, &["--record-upstream", &upstream, "--record", record]).await?;
        assert_eq!(
            recorder_paths,
            ["the-engine", ENGINE],
            "{name}: the recorder hands on what the engine states"
        );

        for (tokenizer, states) in [
            (None, ENGINE),
            (Some("the-replay"), ENGINE),
            (Some(REPLAY), REPLAY),
        ] {
            let mut flags = vec!["--model", "the-replay", "--script", record];
            if let Some(tokenizer) = tokenizer {
                flags.extend(["--tokenizer", tokenizer]);
            }
            let (_replay_process, _replay, replay_paths) = start_worker(wire, &flags).await?;
            assert_eq!(
                replay_paths,
                ["the-engine", states],
                "{name}: a replay started with --tokenizer {tokenizer:?}"
            );
        }
    }
    Ok(())
}
