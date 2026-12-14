//! Drive cancellation on both wires and read the worker's load and aborts.

use std::{future::ready, pin::pin, time::Duration};

use anyhow::Context as _;
use futures::{poll, StreamExt};
use mock_worker::{
    config::{Config, Role, SchedulerWire},
    engine::{EngineParams, TimingModel},
};
use serde_json::{json, Value};
use smg_grpc_client::{
    tokenspeed_proto as ts, tokenspeed_scheduler::AbortOnDropStream, vllm_proto as vllm,
    TokenSpeedSchedulerClient,
};
use tokio::{io::AsyncWriteExt, net::TcpStream, time::timeout};
use ts::generate_response::Response as GenResp;

mod common;
use common::{get_json, poll_status, start_admin, start_http, wait_for_status};

async fn start(max_running: usize, overhead_ms: f64) -> anyhow::Result<TokenSpeedSchedulerClient> {
    let cfg = Config {
        realistic: true,
        engine: EngineParams {
            max_running,
            request_overhead_ms: overhead_ms,
            timing: TimingModel::Linear {
                prefill_tps: 8000.0,
                decode_base_ms: 10.0,
                decode_per_req_ms: 0.0,
            },
            ..EngineParams::default()
        },
        ..Config::default()
    };
    common::start(cfg).await
}

fn request(id: &str, max_new: u32, stream: bool) -> ts::GenerateRequest {
    ts::GenerateRequest {
        request_id: id.to_string(),
        tokenized: Some(ts::TokenizedInput {
            input_ids: vec![1; 64],
            ..Default::default()
        }),
        sampling_params: Some(ts::SamplingParams {
            max_new_tokens: Some(max_new),
            ..Default::default()
        }),
        stream,
        ..Default::default()
    }
}

async fn complete(stream: &mut AbortOnDropStream) -> anyhow::Result<ts::GenerateComplete> {
    timeout(Duration::from_secs(2), async {
        while let Some(frame) = stream.next().await {
            if let Some(GenResp::Complete(done)) = frame?.response {
                assert!(stream.next().await.is_none(), "nothing follows completion");
                stream.mark_completed();
                return anyhow::Ok(done);
            }
        }
        anyhow::bail!("stream ended without a completion")
    })
    .await
    .context("the worker ends the stream promptly")?
}

async fn load(
    client: &TokenSpeedSchedulerClient,
    running: i32,
    waiting: i32,
) -> anyhow::Result<ts::SchedulerLoad> {
    timeout(Duration::from_secs(2), async {
        loop {
            let load = client.get_loads(vec![]).await?.loads.remove(0);
            if (load.num_running_reqs, load.num_waiting_reqs) == (running, waiting) {
                return anyhow::Ok(load);
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .context("the engine releases cancelled work")?
}

#[tokio::test]
async fn abort_ends_generation_without_affecting_another_request() {
    // Delayed delivery must keep tokens before the abort completion.
    let client = start(2, 50.0).await.expect("the worker starts");
    let mut cancelled = client
        .generate(request("cancelled", 4096, true))
        .await
        .unwrap();
    let mut other = client.generate(request("other", 16, true)).await.unwrap();
    let first = cancelled.next().await.unwrap().unwrap();
    assert!(matches!(first.response, Some(GenResp::Chunk(_))));
    client
        .abort_request("cancelled".into(), String::new())
        .await
        .unwrap();

    let done = complete(&mut cancelled)
        .await
        .expect("the stream completes");
    assert_eq!(done.finish_reason, "abort");
    assert!(done.completion_tokens < 4096);
    assert_eq!(done.output_ids.len(), done.completion_tokens as usize);
    assert_eq!(done.prompt_tokens, 64);

    // Repeated and unknown IDs are harmless; a completed request stays done.
    for id in ["cancelled", "missing"] {
        client
            .abort_request(id.into(), String::new())
            .await
            .unwrap();
    }
    let done = complete(&mut other).await.expect("the stream completes");
    assert_eq!(done.finish_reason, "length");
    assert_eq!(done.completion_tokens, 16);
    client
        .abort_request("other".into(), String::new())
        .await
        .unwrap();
    assert_eq!(
        load(&client, 0, 0)
            .await
            .expect("the load settles")
            .num_used_tokens,
        0
    );
}

#[tokio::test]
async fn abort_removes_a_queued_non_streaming_request() {
    let client = start(1, 0.0).await.expect("the worker starts");
    let mut running = client
        .generate(request("running", 4096, true))
        .await
        .unwrap();
    running.next().await.unwrap().unwrap();
    let mut queued = client
        .generate(request("queued", 4096, false))
        .await
        .unwrap();
    load(&client, 1, 1).await.expect("the load settles");

    client
        .abort_request("queued".into(), String::new())
        .await
        .unwrap();
    let done = complete(&mut queued).await.expect("the stream completes");
    assert_eq!(done.finish_reason, "abort");
    assert_eq!(done.completion_tokens, 0);
    assert!(done.output_ids.is_empty());
    assert_eq!(
        load(&client, 1, 0)
            .await
            .expect("the load settles")
            .num_waiting_uncached_tokens,
        0
    );

    drop(running);
    assert_eq!(
        load(&client, 0, 0)
            .await
            .expect("the load settles")
            .num_used_tokens,
        0
    );
}

#[tokio::test]
async fn dropping_the_client_stream_releases_engine_work() {
    let client = start(1, 0.0).await.expect("the worker starts");
    let mut stream = client
        .generate(request("dropped", 4096, true))
        .await
        .unwrap();
    stream.next().await.unwrap().unwrap();
    load(&client, 1, 0).await.expect("the load settles");
    drop(stream);
    assert_eq!(
        load(&client, 0, 0)
            .await
            .expect("the load settles")
            .num_used_tokens,
        0
    );
}

#[tokio::test]
async fn a_batched_grpc_abort_counts_every_id_and_keeps_the_newest() -> anyhow::Result<()> {
    let port = common::grpc_port(Config {
        grpc_wire: SchedulerWire::Vllm,
        role: Some(Role::Encode),
        ..Config::default()
    })
    .await?;
    let channel = tonic::transport::Endpoint::from_shared(format!("http://127.0.0.1:{port}"))?
        .connect()
        .await?;
    let mut grpc = vllm::vllm_engine_client::VllmEngineClient::new(channel);
    let admin = start_admin(Config::default()).await?;
    let ops = format!("http://127.0.0.1:{admin}/admin/ops/grpc:{port}");
    let http = common::http_client();
    let before = get_json(&http, &ops).await?["aborts"]["count"]
        .as_u64()
        .context("abort count")?;

    let ids: Vec<String> = (0..512).map(|i| format!("stopped-{i}")).collect();
    grpc.abort(vllm::AbortRequest {
        request_ids: ids.clone(),
    })
    .await?;
    let status = get_json(&http, &ops).await?;
    let aborts = &status["aborts"];
    assert_eq!(aborts["count"], before + ids.len() as u64);
    let kept = aborts["request_ids"]
        .as_array()
        .context("the retained ids")?;
    assert!((1..ids.len()).contains(&kept.len()), "{aborts}");
    assert_eq!(aborts["request_ids"], json!(&ids[ids.len() - kept.len()..]));
    Ok(())
}

#[tokio::test]
async fn status_checks_pause_only_after_a_miss() {
    for first_matches in [true, false] {
        let mut replies = [first_matches, true].into_iter();
        let read = || {
            let reply = replies.next().expect("at most two reads");
            ready(Ok(json!({ "done": reply })))
        };
        let check = poll_status(read, |status| status["done"].as_bool() == Some(true));
        assert_eq!(poll!(pin!(check)).is_ready(), first_matches);
        assert_eq!(
            replies.len(),
            1,
            "a second request must wait for the retry delay"
        );
    }
}

async fn pending_generate(base: &str) -> anyhow::Result<TcpStream> {
    let mut socket = TcpStream::connect(base.trim_start_matches("http://")).await?;
    socket
        .write_all(b"POST /generate HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}")
        .await?;
    Ok(socket)
}

async fn start_realistic_http() -> anyhow::Result<(String, String, String)> {
    let (base, worker) = start_http(Config {
        realistic: true,
        ..Config::default()
    })
    .await?;
    let port = start_admin(Config::default()).await?;
    Ok((base, worker, format!("http://127.0.0.1:{port}/admin")))
}

// A reused port can still name an older engine earlier in the fleet.
fn fault_count(status: &Value, key: &str) -> Option<u64> {
    status["workers"].as_array()?.last()?[key].as_u64()
}

#[tokio::test]
async fn a_disconnect_before_admission_leaves_both_counts_at_zero() -> anyhow::Result<()> {
    let (base, worker, admin) = start_realistic_http().await?;
    let ops = format!("{admin}/ops/{worker}");
    let fault = format!("{admin}/fault/{worker}");
    let http = common::http_client();
    let before = get_json(&http, &ops).await?;
    let requests = before["requests"].as_u64().context("requests")?;
    let aborts = before["aborts"]["count"].as_u64().context("abort count")?;
    http.post(format!("{fault}/fail?stall_ms=60000&count=1"))
        .send()
        .await?
        .error_for_status()?;
    let socket = pending_generate(&base).await?;
    wait_for_status(&http, &fault, |s| {
        fault_count(s, "stalled_total") == Some(1)
    })
    .await?;
    let stalled = get_json(&http, &ops).await?;
    assert_eq!(stalled["requests"], requests + 1);
    assert_eq!(stalled["in_flight"], 0);
    assert_eq!(stalled["peak_in_flight"], 0);
    drop(socket);
    let stopped = wait_for_status(&http, &ops, |s| s["aborts"]["count"] == aborts + 1).await?;
    assert_eq!(stopped["in_flight"], 0);
    assert_eq!(stopped["peak_in_flight"], 0);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn closing_a_pending_canned_answer_counts_an_unnamed_abort() -> anyhow::Result<()> {
    let (base, worker) = start_http(Config {
        gen_delay: Duration::from_secs(60),
        ..Config::default()
    })
    .await?;
    let admin = start_admin(Config::default()).await?;
    let ops = format!("http://127.0.0.1:{admin}/admin/ops/{worker}");
    let loads = format!("{base}/v1/loads");
    let http = common::http_client();
    let before = get_json(&http, &ops).await?;
    let requests = before["requests"].as_u64().context("requests")?;
    let aborts = before["aborts"]["count"].as_u64().context("abort count")?;

    let socket = pending_generate(&base).await?;
    let pending = wait_for_status(&http, &ops, |s| s["in_flight"] == 1).await?;
    assert_eq!(pending["requests"], requests + 1);
    assert_eq!(pending["peak_in_flight"], 1);
    assert_eq!(pending["aborts"], before["aborts"]);
    http.post(format!("http://127.0.0.1:{admin}/admin/reset/{worker}"))
        .send()
        .await?
        .error_for_status()?;
    let reset = get_json(&http, &ops).await?;
    assert_eq!(reset["in_flight"], 1);
    assert_eq!(reset["peak_in_flight"], 1);
    let busy = get_json(&http, &loads).await?;
    assert_eq!(busy["loads"][0]["num_running_reqs"], 1);
    drop(socket);
    let stopped = wait_for_status(&http, &ops, |s| s["aborts"]["count"] != aborts).await?;
    assert_eq!(stopped["in_flight"], 0);
    assert_eq!(stopped["peak_in_flight"], 1);
    let idle = get_json(&http, &loads).await?;
    assert_eq!(idle["loads"][0]["num_running_reqs"], 0);
    assert_eq!(stopped["aborts"]["count"], aborts + 1);
    assert_eq!(
        stopped["aborts"]["request_ids"]
            .as_array()
            .context("ids")?
            .last(),
        Some(&json!(""))
    );
    Ok(())
}

#[tokio::test]
async fn http_counts_streams_closed_by_the_client_once_each() -> anyhow::Result<()> {
    let (base, worker, admin) = start_realistic_http().await?;
    let ops = format!("{admin}/ops/{worker}");
    let fault = format!("{admin}/fault/{worker}");
    let http = common::http_client();
    let before = get_json(&http, &ops).await?["aborts"]["count"]
        .as_u64()
        .context("abort count")?;

    // Messages sends its opening events even while the engine is paused.
    http.post(format!("{fault}/pause"))
        .send()
        .await?
        .error_for_status()?;
    let mut stream = http
        .post(format!("{base}/v1/messages"))
        .header("x-request-id", "other-id")
        .json(&json!({"rid": "closed-messages", "stream": true}))
        .send()
        .await?
        .error_for_status()?;
    assert!(stream.chunk().await?.is_some());
    let other = http
        .post(format!("{base}/v1/messages"))
        .json(&json!({"rid": "kept", "stream": true, "max_tokens": 1}))
        .timeout(Duration::from_secs(10))
        .send()
        .await?
        .error_for_status()?;
    assert_eq!(get_json(&http, &ops).await?["in_flight"], 2);
    drop(stream);
    let stopped = wait_for_status(&http, &ops, |s| s["aborts"]["count"] != before).await?;
    assert_eq!(stopped["in_flight"], 1);
    assert_eq!(stopped["peak_in_flight"], 2);
    assert_eq!(stopped["aborts"]["count"], before + 1);
    http.post(format!("{fault}/resume"))
        .send()
        .await?
        .error_for_status()?;
    assert!(other.text().await?.contains("event: message_stop"));
    assert_eq!(get_json(&http, &ops).await?["in_flight"], 0);

    // The first choice holds its second piece until after the client leaves.
    let script = format!("{admin}/script/{worker}");
    http.post(&script)
        .json(&json!([
            {"output_text": ["one", "two"], "delay_ms": 60_000},
            {"output_text": "three"}
        ]))
        .send()
        .await?
        .error_for_status()?;
    let mut stream = http
        .post(format!("{base}/v1/completions"))
        .header("x-request-id", "closed-script")
        .json(&json!({"stream": true, "n": 2}))
        .send()
        .await?
        .error_for_status()?;
    assert!(stream.chunk().await?.is_some());
    assert_eq!(get_json(&http, &script).await?["hits"], 2);
    assert_eq!(get_json(&http, &ops).await?["in_flight"], 1);
    drop(stream);
    let stopped = wait_for_status(&http, &ops, |s| s["aborts"]["count"] != before + 1).await?;
    assert_eq!(stopped["in_flight"], 0);
    assert_eq!(stopped["aborts"]["count"], before + 2);
    let ids = stopped["aborts"]["request_ids"]
        .as_array()
        .context("the retained ids")?;
    assert!(
        ids.ends_with(&[json!("closed-messages"), json!("closed-script")]),
        "{ids:?}"
    );

    for stream in [false, true] {
        let answer = http
            .post(format!("{base}/v1/chat/completions"))
            .json(&json!({"rid": "finished", "max_tokens": 1, "stream": stream}))
            .send()
            .await?
            .error_for_status()?
            .text()
            .await?;
        if stream {
            assert!(answer.ends_with("data: [DONE]\n\n"), "{answer}");
        } else {
            assert_eq!(
                serde_json::from_str::<Value>(&answer)?["choices"][0]["finish_reason"],
                "stop"
            );
        }
    }
    let finished = get_json(&http, &ops).await?;
    assert_eq!(finished["in_flight"], 0);
    assert_eq!(finished["peak_in_flight"], 2);
    assert_eq!(finished["aborts"], stopped["aborts"]);
    Ok(())
}

#[tokio::test]
async fn a_worker_failure_releases_the_request_without_a_client_abort() -> anyhow::Result<()> {
    let (base, worker, admin) = start_realistic_http().await?;
    let ops = format!("{admin}/ops/{worker}");
    let fault = format!("{admin}/fault/{worker}");
    let http = common::http_client();
    let before = get_json(&http, &ops).await?;
    http.post(format!("{fault}/fail?after_tokens=1&status=503&count=2"))
        .send()
        .await?
        .error_for_status()?;
    let failed = http
        .post(format!("{base}/v1/completions"))
        .json(&json!({"max_tokens": 3}))
        .send()
        .await?;
    assert_eq!(failed.status(), 503);
    let after_failure = get_json(&http, &ops).await?;
    assert_eq!(after_failure["in_flight"], 0);
    assert_eq!(after_failure["peak_in_flight"], 1);

    http.post(format!("{fault}/pause"))
        .send()
        .await?
        .error_for_status()?;
    let mut cut = http
        .post(format!("{base}/v1/messages"))
        .json(&json!({"rid": "cut-by-worker", "max_tokens": 3, "stream": true}))
        .timeout(Duration::from_secs(10))
        .send()
        .await?
        .error_for_status()?;
    assert!(cut.chunk().await?.is_some());
    assert_eq!(get_json(&http, &ops).await?["in_flight"], 1);
    http.post(format!("{fault}/resume"))
        .send()
        .await?
        .error_for_status()?;
    assert!(cut.bytes().await.is_err(), "the worker cut its stream");
    let faults = get_json(&http, &fault).await?;
    assert_eq!(fault_count(&faults, "cut_total"), Some(2));
    let after_cut = get_json(&http, &ops).await?;
    assert_eq!(after_cut["in_flight"], 0);
    assert_eq!(after_cut["peak_in_flight"], 1);
    assert_eq!(after_cut["aborts"], before["aborts"]);
    Ok(())
}
