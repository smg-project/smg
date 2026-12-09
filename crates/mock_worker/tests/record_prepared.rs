//! A decode request of the SGLang wire's prepared-input road, recorded in
//! front of a decode worker and replayed by a second one with no engine
//! behind it: the line of the call is the one its replay looks up. A test
//! binary of its own: the recorded answers stand in the store of the
//! process, and the engine of this case answers before any is loaded.

use std::{sync::Arc, time::Duration};

use anyhow::Context as _;
use futures::StreamExt as _;
use mock_worker::{
    config::{Config, ReplayConfig, Role, SchedulerWire},
    grpc,
};
use prost::Message as _;
use smg_grpc_client::{
    sglang_managed::{proto as epd, LAYOUT, VERSION},
    sglang_proto as sg, SglangSchedulerClient,
};
use tokio::net::TcpListener;

/// Serve `cfg` as a gRPC worker of the SGLang wire on a free port: its
/// client and the port.
async fn start(cfg: Config) -> anyhow::Result<(SglangSchedulerClient, u16)> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .context("bind a free port")?;
    let port = listener.local_addr().context("listener address")?.port();
    let cfg = Config {
        grpc_wire: SchedulerWire::Sglang,
        ..cfg
    };
    #[expect(
        clippy::disallowed_methods,
        reason = "the server serves until the test process exits"
    )]
    let _server = tokio::spawn(grpc::serve_with_listener(Arc::new(cfg), listener));
    let client = SglangSchedulerClient::connect(&format!("http://127.0.0.1:{port}"))
        .await
        .map_err(anyhow::Error::from_boxed)
        .context("connect to the worker")?;
    Ok((client, port))
}

/// Drive `request` on `worker` to its end: the output ids it answers.
async fn answered(
    worker: &SglangSchedulerClient,
    request: sg::GenerateRequest,
) -> anyhow::Result<Vec<u32>> {
    use sg::generate_response::Response as Piece;
    let mut frames = worker
        .generate(request)
        .await
        .map_err(|refusal| anyhow::anyhow!("{refusal}"))?;
    let mut ids = Vec::new();
    while let Some(frame) = frames.next().await {
        if let Some(Piece::Complete(complete)) = frame?.response {
            ids.extend(complete.output_ids);
        }
    }
    Ok(ids)
}

/// A gateway sends the decode side of the prepared-input road a request with
/// its control, its input ids cleared and the layout its prefill side
/// exported. A recorder in front of a decode worker files the call under the
/// prompt ids of that layout, so a decode worker that replays the record
/// file finds the line and answers what the engine did.
#[tokio::test]
async fn a_recorded_prepared_decode_replays_with_no_engine_behind_it() -> anyhow::Result<()> {
    let dir = tempfile::tempdir().context("temp dir")?;
    let record = dir.path().join("session.jsonl");
    let (_, port) = start(Config {
        model_id: "the-engine".to_string(),
        role: Some(Role::Decode),
        ..Config::default()
    })
    .await?;
    let (recorder, _) = start(Config {
        replay: ReplayConfig {
            record_upstream: Some(format!("grpc://127.0.0.1:{port}")),
            record: Some(record.clone()),
            ..ReplayConfig::default()
        },
        ..Config::default()
    })
    .await?;
    let control = epd::PrefillStart {
        version: VERSION,
        timeout_ms: 120_000,
        binding: Some(epd::InputBinding {
            prefill_rid: "call-p".to_string(),
            decode_rid: "call-d".to_string(),
            bootstrap: Some(epd::Bootstrap {
                host: "127.0.0.1".to_string(),
                port: 8998,
                room: 7,
            }),
            layout_contract: LAYOUT.to_string(),
            processor_contract: "processor-1".to_string(),
            model_revision: "weights-1".to_string(),
        }),
        ..Default::default()
    };
    let layout = epd::PreparedDecodeInput {
        version: control.version,
        binding: control.binding.clone(),
        unpadded_ids: vec![1, 2, 3],
        ..Default::default()
    };
    let request = sg::GenerateRequest {
        request_id: "call-d".to_string(),
        tokenized: Some(sg::TokenizedInput {
            input_ids: Vec::new(),
            original_text: String::new(),
        }),
        sampling_params: Some(sg::SamplingParams::default()),
        disaggregated_params: Some(sg::DisaggregatedParams {
            bootstrap_host: "127.0.0.1".to_string(),
            bootstrap_port: 8998,
            bootstrap_room: 7,
        }),
        prepared_control: control.encode_to_vec(),
        prepared_input: layout.encode_to_vec(),
        ..Default::default()
    };
    let engine = answered(&recorder, request.clone())
        .await
        .context("the engine answers the call")?;
    // The recorder writes the line as the call ends.
    for _ in 0..500 {
        let text = std::fs::read_to_string(&record).unwrap_or_default();
        if text.ends_with('\n') {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let (replay, _) = start(Config {
        model_id: "the-replay".to_string(),
        role: Some(Role::Decode),
        replay: ReplayConfig {
            script: Some(record.clone()),
            ..ReplayConfig::default()
        },
        ..Config::default()
    })
    .await?;
    let replayed = answered(&replay, request)
        .await
        .context("the replay finds no line of the call")?;
    assert_eq!(replayed, engine, "the replay answers what the engine did");
    Ok(())
}
