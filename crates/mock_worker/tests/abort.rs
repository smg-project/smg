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
    // A nonzero overhead queues tokens for delivery, and the abort's end must not overtake them.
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

const LONG_PROMPT: &str = "w0 w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12 w13 w14 w15 w16 w17 w18 w19";

struct RealisticHttp {
    http: reqwest::Client,
    base: String,
    ops: String,
    fault: String,
    loads: String,
}

impl RealisticHttp {
    async fn start(max_running: usize, decode_base_ms: f64) -> anyhow::Result<Self> {
        Self::start_with_overhead(max_running, decode_base_ms, 0.0).await
    }

    async fn start_with_overhead(
        max_running: usize,
        decode_base_ms: f64,
        request_overhead_ms: f64,
    ) -> anyhow::Result<Self> {
        let engine = EngineParams {
            max_running,
            request_overhead_ms,
            timing: TimingModel::Linear {
                prefill_tps: 8000.0,
                decode_base_ms,
                decode_per_req_ms: 0.0,
            },
            ..EngineParams::default()
        };
        let (base, worker) = start_http(Config {
            realistic: true,
            engine,
            ..Config::default()
        })
        .await?;
        let admin = format!(
            "http://127.0.0.1:{}/admin",
            start_admin(Config::default()).await?
        );
        Ok(Self {
            http: common::http_client(),
            ops: format!("{admin}/ops/{worker}"),
            fault: format!("{admin}/fault/{worker}"),
            loads: format!("{base}/v1/loads"),
            base,
        })
    }

    async fn fault_post(&self, tail: &str) -> anyhow::Result<()> {
        self.http
            .post(format!("{}/{tail}", self.fault))
            .send()
            .await?
            .error_for_status()?;
        Ok(())
    }

    async fn fence_engine(&self) -> anyhow::Result<()> {
        let before = fault_count(&get_json(&self.http, &self.fault).await?, "restarts")
            .context("restarts before fence")?;
        let body: Value = self
            .http
            .post(format!("{}/restart-publisher", self.fault))
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        let after = fault_count(&body, "restarts").context("restarts after fence")?;
        assert!(
            after > before,
            "restart-publisher fence did not advance restarts: {before} -> {after} ({body})"
        );
        Ok(())
    }

    async fn pause_and_fence(&self) -> anyhow::Result<()> {
        self.fault_post("pause").await?;
        // Waiting on restart-publisher ensures the current pass ended and the loop parked in pause.
        self.fence_engine().await
    }

    async fn post_json(&self, path: &str, body: &Value) -> anyhow::Result<reqwest::Response> {
        Ok(self
            .http
            .post(format!("{}{path}", self.base))
            .json(body)
            .send()
            .await?
            .error_for_status()?)
    }

    async fn post_raw(&self, path: &str, body: &Value) -> anyhow::Result<TcpStream> {
        let payload = body.to_string();
        let req = format!(
            "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{payload}",
            payload.len()
        );
        let mut socket = TcpStream::connect(self.base.trim_start_matches("http://")).await?;
        socket.write_all(req.as_bytes()).await?;
        Ok(socket)
    }

    async fn abort_count(&self) -> anyhow::Result<u64> {
        get_json(&self.http, &self.ops).await?["aborts"]["count"]
            .as_u64()
            .context("abort count")
    }

    async fn wait_running(&self, ctx: &str) -> anyhow::Result<Value> {
        wait_for_status(
            &self.http,
            &self.loads,
            |s| matches!(http_load_triple(s), Some((1, 0, used)) if used > 0),
        )
        .await
        .with_context(|| ctx.to_string())
    }

    async fn wait_load(&self, triple: (u64, u64, u64), ctx: &str) -> anyhow::Result<Value> {
        wait_for_status(&self.http, &self.loads, |s| {
            http_load_triple(s) == Some(triple)
        })
        .await
        .with_context(|| ctx.to_string())
    }

    async fn assert_ops(
        &self,
        in_flight: u64,
        aborts: u64,
        last_rid: Option<&str>,
    ) -> anyhow::Result<()> {
        let s = get_json(&self.http, &self.ops).await?;
        assert_eq!(s["in_flight"], in_flight, "{s}");
        assert_eq!(s["aborts"]["count"], aborts, "{s}");
        if let Some(rid) = last_rid {
            assert_eq!(
                s["aborts"]["request_ids"].as_array().context("ids")?.last(),
                Some(&json!(rid)),
                "{s}"
            );
        }
        Ok(())
    }
}

fn http_load_triple(status: &Value) -> Option<(u64, u64, u64)> {
    let row = &status["loads"][0];
    Some((
        row["num_running_reqs"].as_u64()?,
        row["num_waiting_reqs"].as_u64()?,
        row["num_used_tokens"].as_u64()?,
    ))
}

async fn assert_paused_drop_releases(stream: bool, tag: &str) -> anyhow::Result<()> {
    let w = RealisticHttp::start(4, 10.0).await?;
    let msg = json!([{"role": "user", "content": LONG_PROMPT}]);
    let routes = [
        (
            "/v1/chat/completions",
            "chat",
            json!({"messages": msg, "max_tokens": 4096, "stream": stream}),
        ),
        (
            "/v1/completions",
            "completions",
            json!({"prompt": LONG_PROMPT, "max_tokens": 4096, "stream": stream}),
        ),
        (
            "/generate",
            "generate",
            json!({"text": LONG_PROMPT, "sampling_params": {"max_new_tokens": 4096}, "stream": stream}),
        ),
        (
            "/v1/messages",
            "messages",
            json!({"messages": msg, "max_tokens": 4096, "stream": stream}),
        ),
    ];
    for (path, suffix, mut body) in routes {
        let rid = format!("{tag}-{suffix}");
        body["rid"] = json!(rid);
        let before = w.abort_count().await?;
        let held: Box<dyn std::any::Any> = if stream {
            let mut resp = w.post_json(path, &body).await?;
            assert!(resp.chunk().await?.is_some(), "{path}: first chunk");
            Box::new(resp)
        } else {
            Box::new(w.post_raw(path, &body).await?)
        };
        w.wait_running(&format!("{path}: running before pause"))
            .await?;
        w.pause_and_fence().await?;
        let paused = get_json(&w.http, &w.loads).await?;
        assert!(
            matches!(http_load_triple(&paused), Some((1, 0, used)) if used > 0),
            "{path}: paused load {paused}"
        );
        drop(held);
        w.wait_load((0, 0, 0), &format!("{path}: released while still paused"))
            .await?;
        w.assert_ops(0, before + 1, Some(&rid)).await?;
        w.fault_post("resume").await?;
    }
    Ok(())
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
                "length"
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
async fn dropped_http_stream_releases_paused_engine_on_every_route() -> anyhow::Result<()> {
    assert_paused_drop_releases(true, "stream-drop").await
}

#[tokio::test]
async fn dropped_non_streamed_http_request_releases_paused_engine() -> anyhow::Result<()> {
    assert_paused_drop_releases(false, "plain-drop").await
}

async fn assert_worker_cut_releases(stream: bool, max_tokens: u32) -> anyhow::Result<()> {
    let w = RealisticHttp::start(4, 400.0).await?;
    let before = get_json(&w.http, &w.ops).await?;
    w.fault_post("fail?after_tokens=1&status=503&count=1")
        .await?;

    if stream {
        let resp = w
            .post_json(
                "/v1/chat/completions",
                &json!({"rid": "cut-stream", "messages": [{"role": "user", "content": LONG_PROMPT}], "max_tokens": max_tokens, "stream": true}),
            )
            .await?;
        w.wait_running("streamed cut running").await?;
        w.fault_post("pause").await?;
        let cut = timeout(Duration::from_secs(5), resp.bytes())
            .await
            .context("timed out waiting for streamed worker cut")?;
        assert!(cut.is_err(), "streamed answer was cut");
    } else {
        let send = async {
            let resp = w
                .http
                .post(format!("{}/v1/completions", w.base))
                .json(&json!({"rid": "cut-plain", "prompt": LONG_PROMPT, "max_tokens": max_tokens, "stream": false}))
                .send()
                .await?;
            anyhow::Ok(resp.status())
        };
        let pause_running = async {
            w.wait_running("non-streamed cut running").await?;
            w.fault_post("pause").await
        };
        let (status, ()) = timeout(Duration::from_secs(5), async {
            tokio::try_join!(send, pause_running)
        })
        .await
        .context("timed out waiting for non-streamed worker cut")??;
        assert_eq!(status, 503);
    }

    let label = if stream { "streamed" } else { "non-streamed" };
    w.wait_load(
        (0, 0, 0),
        &format!("{label} cut (max_tokens={max_tokens}) released while paused"),
    )
    .await?;
    assert_eq!(
        fault_count(&get_json(&w.http, &w.fault).await?, "cut_total"),
        Some(1)
    );
    let after = get_json(&w.http, &w.ops).await?;
    assert_eq!(after["in_flight"], 0);
    assert_eq!(after["aborts"], before["aborts"]);
    w.fault_post("resume").await
}

#[tokio::test]
async fn worker_cut_releases_paused_engine_without_a_client_abort() -> anyhow::Result<()> {
    tokio::try_join!(
        assert_worker_cut_releases(true, 4096),
        assert_worker_cut_releases(false, 4096),
        assert_worker_cut_releases(true, 3),
        assert_worker_cut_releases(false, 3),
    )?;
    Ok(())
}

#[tokio::test]
async fn dropping_a_waiting_http_request_clears_the_queue_while_paused() -> anyhow::Result<()> {
    let w = RealisticHttp::start(1, 10.0).await?;
    let before = w.abort_count().await?;
    let msg = json!([{"role": "user", "content": LONG_PROMPT}]);

    let mut holder = w
        .post_json(
            "/v1/chat/completions",
            &json!({"rid": "holder", "messages": msg, "max_tokens": 4096, "stream": true}),
        )
        .await?;
    assert!(holder.chunk().await?.is_some());
    w.wait_running("holder running").await?;

    let waiter = w
        .post_json(
            "/v1/messages",
            &json!({"rid": "waiter", "messages": msg, "max_tokens": 4096, "stream": true}),
        )
        .await?;
    wait_for_status(&w.http, &w.loads, |s| {
        s["loads"][0]["num_running_reqs"] == 1
            && s["loads"][0]["num_waiting_reqs"] == 1
            && s["loads"][0]["num_waiting_uncached_tokens"]
                .as_u64()
                .is_some_and(|n| n > 0)
    })
    .await?;

    w.pause_and_fence().await?;
    drop(waiter);
    wait_for_status(&w.http, &w.loads, |s| {
        s["loads"][0]["num_running_reqs"] == 1
            && s["loads"][0]["num_waiting_reqs"] == 0
            && s["loads"][0]["num_waiting_uncached_tokens"] == 0
    })
    .await
    .context("waiting request cleared while paused")?;
    w.assert_ops(1, before + 1, Some("waiter")).await?;

    drop(holder);
    w.wait_load((0, 0, 0), "running request cleared while paused")
        .await?;
    w.assert_ops(0, before + 2, Some("holder")).await?;
    w.fault_post("resume").await
}

#[tokio::test]
async fn dropping_the_running_http_stream_frees_its_slot_while_paused() -> anyhow::Result<()> {
    let w = RealisticHttp::start(1, 10.0).await?;
    let before = w.abort_count().await?;
    let msg = json!([{"role": "user", "content": LONG_PROMPT}]);

    let mut blocker = w
        .post_json(
            "/v1/chat/completions",
            &json!({"rid": "blocker", "messages": msg, "max_tokens": 4096, "stream": true}),
        )
        .await?;
    assert!(blocker.chunk().await?.is_some());
    w.wait_running("blocker running").await?;

    let waiter = w
        .post_json(
            "/v1/chat/completions",
            &json!({"rid": "admitted-waiter", "messages": msg, "max_tokens": 4, "stream": true}),
        )
        .await?;
    wait_for_status(&w.http, &w.loads, |s| {
        s["loads"][0]["num_running_reqs"] == 1 && s["loads"][0]["num_waiting_reqs"] == 1
    })
    .await?;

    w.pause_and_fence().await?;
    drop(blocker);
    w.wait_load(
        (0, 1, 0),
        "blocker freed before resume while waiter stays queued",
    )
    .await?;

    w.fault_post("resume").await?;
    let body = waiter.text().await?;
    assert!(body.contains("\"finish_reason\":\"length\""), "{body}");
    assert!(body.ends_with("data: [DONE]\n\n"), "{body}");

    w.wait_load((0, 0, 0), "settled after waiter").await?;
    w.assert_ops(0, before + 1, Some("blocker")).await
}

async fn assert_idle_throughput(
    w: &RealisticHttp,
    expected_tp: f64,
    fence: bool,
    ctx: &str,
) -> anyhow::Result<()> {
    wait_for_status(&w.http, &w.loads, |s| {
        http_load_triple(s) == Some((0, 0, 0))
            && s["loads"][0]["gen_throughput"]
                .as_f64()
                .is_some_and(|tp| tp > 0.0)
    })
    .await
    .with_context(|| ctx.to_string())?;
    if fence {
        timeout(Duration::from_secs(5), w.fence_engine())
            .await
            .context("timed out fencing engine")??;
    } else {
        for _ in 0..16 {
            tokio::task::yield_now().await;
        }
    }
    let loads = timeout(Duration::from_secs(5), get_json(&w.http, &w.loads))
        .await
        .context("timed out reading loads")??;
    assert_eq!(http_load_triple(&loads), Some((0, 0, 0)), "{ctx}: {loads}");
    let tp = loads["loads"][0]["gen_throughput"]
        .as_f64()
        .context("gen_throughput")?;
    assert!(
        (tp - expected_tp).abs() < 1e-6,
        "{ctx}: expected untouched gen_throughput {expected_tp}, got {tp}"
    );
    Ok(())
}

async fn assert_stale_worker_cut(
    overhead_ms: f64,
    max_tokens: u32,
    expected_tp: f64,
    rid: &str,
) -> anyhow::Result<()> {
    for stream in [false, true] {
        let w = RealisticHttp::start_with_overhead(4, 10.0, overhead_ms).await?;
        let before = w.abort_count().await?;
        w.fault_post("fail?after_tokens=1&status=503&count=1")
            .await?;
        let req = json!({
            "rid": rid,
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": max_tokens,
            "stream": stream,
        });
        let resp = timeout(
            Duration::from_secs(5),
            w.http
                .post(format!("{}/v1/chat/completions", w.base))
                .json(&req)
                .send(),
        )
        .await
        .with_context(|| format!("{rid}: timed out waiting for response"))??;
        if stream {
            assert_eq!(resp.status(), 200);
            let cut = timeout(Duration::from_secs(5), resp.bytes())
                .await
                .with_context(|| format!("{rid}: timed out draining streamed cut"))?;
            assert!(cut.is_err(), "{rid}: streamed cut");
        } else {
            assert_eq!(resp.status(), 503);
        }

        assert_idle_throughput(&w, expected_tp, true, &format!("{rid} stream={stream}")).await?;
        assert_eq!(
            fault_count(&get_json(&w.http, &w.fault).await?, "cut_total"),
            Some(1)
        );
        w.assert_ops(0, before, None).await?;
    }
    Ok(())
}

#[tokio::test]
async fn a_worker_cut_on_the_last_token_leaves_throughput_and_load_unchanged() -> anyhow::Result<()>
{
    assert_stale_worker_cut(0.0, 2, 30.0, "last-token-cut").await?;

    // A client drop before that final token must still abort the running engine request.
    let w = RealisticHttp::start(4, 10.0).await?;
    let before = w.abort_count().await?;
    w.fault_post("fail?after_tokens=4095&status=503&count=1")
        .await?;
    let mut resp = w
        .post_json(
            "/v1/chat/completions",
            &json!({"rid": "drop-before-last-cut", "messages": [{"role": "user", "content": LONG_PROMPT}], "max_tokens": 4096, "stream": true}),
        )
        .await?;
    assert!(resp.chunk().await?.is_some());
    w.wait_running("running before early drop").await?;
    w.pause_and_fence().await?;
    drop(resp);
    w.wait_load(
        (0, 0, 0),
        "early client drop aborts even when a last-token cut is armed",
    )
    .await?;
    w.assert_ops(0, before + 1, Some("drop-before-last-cut"))
        .await?;
    w.fault_post("resume").await
}

#[tokio::test]
async fn a_worker_cut_with_delayed_delivery_leaves_throughput_and_load_unchanged(
) -> anyhow::Result<()> {
    assert_stale_worker_cut(100.0, 3, 51.0, "delayed-cut").await
}

#[tokio::test]
async fn a_normally_completed_http_request_leaves_throughput_and_load_unchanged(
) -> anyhow::Result<()> {
    for stream in [false, true] {
        let w = RealisticHttp::start(4, 10.0).await?;
        let before = w.abort_count().await?;
        let body = timeout(
            Duration::from_secs(5),
            async {
                w.post_json(
                    "/v1/chat/completions",
                    &json!({"rid": "clean-end", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 2, "stream": stream}),
                )
                .await?
                .text()
                .await
                .map_err(anyhow::Error::from)
            },
        )
        .await
        .context("timed out waiting for completed response")??;
        if stream {
            assert!(body.ends_with("data: [DONE]\n\n"), "{body}");
        } else {
            assert_eq!(
                serde_json::from_str::<Value>(&body)?["choices"][0]["finish_reason"],
                "length"
            );
        }

        assert_idle_throughput(
            &w,
            30.0,
            false,
            &format!("normal completion stream={stream}"),
        )
        .await?;
        w.assert_ops(0, before, None).await?;
    }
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
