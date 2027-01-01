//! Scripted output on the three wires: what `--script` and `POST /admin/script/{worker}` make a
//! worker answer, frame by frame, and what a request no script covers still gets.

use std::{
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::Arc,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::Context as _;
use engine_zmq_client::{
    connect_handshake,
    protocol::vllm::{
        logprobs::TokenLogprob,
        output::{EngineCoreFinishReason, RequestError, StopReason},
        request::EngineCoreRequest,
        sampling::EngineCoreSamplingParams,
    },
    EngineCoreClient,
};
use futures::StreamExt;
use mock_worker::{
    admin,
    config::{Config, ReplayConfig, Role, SchedulerWire},
    engine::{EngineParams, TimingModel},
    http, script, zmq,
};
use serde_json::{json, Value};
use smg_grpc_client::{
    sglang_proto as sg, tokenspeed_proto as ts, vllm_proto as vllm, SglangSchedulerClient,
    TokenSpeedSchedulerClient, VllmEngineClient,
};
use tokio::sync::oneshot;
use ts::generate_response::Response as GenResp;

mod common;
use common::{free_port, generate, http_running_settles_to, start_grpc, start_http};

const MODEL: &str = "script-test";

fn config(script: Option<PathBuf>) -> Config {
    Config {
        model_id: MODEL.to_string(),
        tokenizer_path: MODEL.to_string(),
        output_tokens: 3,
        replay: ReplayConfig {
            script,
            ..ReplayConfig::default()
        },
        ..Config::default()
    }
}

fn script_file(dir: &Path, name: &str, answers: &[Value]) -> anyhow::Result<PathBuf> {
    let path = dir.join(name);
    let text: String = answers.iter().map(|a| format!("{a}\n")).collect();
    std::fs::write(&path, text).context("write the script")?;
    Ok(path)
}

fn grpc_request(id: &str, input_ids: &[u32], stream: bool, logprobs: bool) -> ts::GenerateRequest {
    ts::GenerateRequest {
        request_id: id.to_string(),
        tokenized: Some(ts::TokenizedInput {
            input_ids: input_ids.to_vec(),
            original_text: String::new(),
        }),
        sampling_params: Some(ts::SamplingParams::default()),
        stream,
        return_logprob: logprobs,
        ..Default::default()
    }
}

fn chunk(
    id: &str,
    token_ids: Vec<u32>,
    prompt_tokens: u32,
    completion_tokens: u32,
    cached_tokens: u32,
    output_logprobs: Option<ts::OutputLogProbs>,
) -> ts::GenerateResponse {
    ts::GenerateResponse {
        request_id: id.to_string(),
        response: Some(GenResp::Chunk(ts::GenerateStreamChunk {
            token_ids,
            prompt_tokens,
            completion_tokens,
            cached_tokens,
            output_logprobs,
            index: 0,
            weight_version: None,
        })),
    }
}

fn logprobs(token_ids: &[u32], values: &[f32]) -> ts::OutputLogProbs {
    ts::OutputLogProbs {
        token_logprobs: values.to_vec(),
        token_ids: token_ids.to_vec(),
        top_logprobs: Vec::new(),
    }
}

#[tokio::test]
async fn grpc_streams_the_scripted_answer_frame_for_frame() {
    let dir = tempfile::tempdir().expect("temp dir");
    let script = script_file(
        dir.path(),
        "grpc.jsonl",
        &[json!({
            "input_ids": [1, 2, 3],
            "output_ids": [10, 11, 12],
            "finish_reason": "length",
            "matched_stop": "</s>",
            "cached_tokens": 2,
            "prompt_tokens": 7,
            "logprobs": [-0.5, -1.0, -1.5],
        })],
    )
    .expect("the script file");
    let (client, _) = start_grpc(config(Some(script)))
        .await
        .expect("the worker starts");

    let streamed = generate(&client, grpc_request("s", &[1, 2, 3], true, true))
        .await
        .expect("the worker answers");
    let complete = ts::GenerateResponse {
        request_id: "s".to_string(),
        response: Some(GenResp::Complete(ts::GenerateComplete {
            output_ids: vec![10, 11, 12],
            finish_reason: "length".to_string(),
            prompt_tokens: 7,
            completion_tokens: 3,
            cached_tokens: 2,
            output_logprobs: Some(logprobs(&[10, 11, 12], &[-0.5, -1.0, -1.5])),
            matched_stop: Some(ts::generate_complete::MatchedStop::MatchedStopStr(
                "</s>".to_string(),
            )),
            index: 0,
            weight_version: None,
            ..Default::default()
        })),
    };
    assert_eq!(
        streamed,
        vec![
            chunk("s", vec![10], 7, 1, 2, Some(logprobs(&[10], &[-0.5]))),
            chunk("s", vec![11], 7, 2, 2, Some(logprobs(&[11], &[-1.0]))),
            chunk("s", vec![12], 7, 3, 2, Some(logprobs(&[12], &[-1.5]))),
            complete.clone(),
        ]
    );

    let whole = generate(&client, grpc_request("w", &[1, 2, 3], false, false))
        .await
        .expect("the worker answers");
    let mut expected = complete;
    expected.request_id = "w".to_string();
    if let Some(GenResp::Complete(complete)) = &mut expected.response {
        complete.output_logprobs = None;
    }
    assert_eq!(whole, vec![expected]);
}

#[tokio::test]
async fn grpc_answers_a_prompt_the_script_misses_as_before_and_counts_the_miss() {
    let dir = tempfile::tempdir().expect("temp dir");
    let script = script_file(
        dir.path(),
        "miss.jsonl",
        &[json!({"input_ids": [4, 4], "output_ids": [40]})],
    )
    .expect("the script file");
    let (client, worker) = start_grpc(config(Some(script)))
        .await
        .expect("the worker starts");

    let frames = generate(&client, grpc_request("m", &[5, 5], true, false))
        .await
        .expect("the worker answers");
    let ids: Vec<u32> = frames
        .iter()
        .filter_map(|f| match &f.response {
            Some(GenResp::Chunk(chunk)) => Some(chunk.token_ids.clone()),
            _ => None,
        })
        .flatten()
        .collect();
    assert_eq!(ids, vec![100, 101, 102], "the canned answer");
    assert!(matches!(
        frames.last().and_then(|f| f.response.as_ref()),
        Some(GenResp::Complete(c)) if c.finish_reason == "stop" && c.output_ids == vec![100, 101, 102]
    ));
    generate(&client, grpc_request("h", &[4, 4], false, false))
        .await
        .expect("the worker answers");
    let state = script::status(&worker).expect("a started worker");
    assert_eq!(
        (state["hits"].as_u64(), state["misses"].as_u64()),
        (Some(1), Some(1))
    );
}

#[tokio::test]
async fn grpc_cuts_frames_by_chunk_tokens_and_pauses_between_them() {
    let dir = tempfile::tempdir().expect("temp dir");
    let script = script_file(
        dir.path(),
        "chunks.jsonl",
        &[
            json!({"input_ids": [6], "output_ids": [1, 2, 3, 4, 5], "chunk_tokens": 2, "delay_ms": 40}),
        ],
    ).expect("the script file");
    let (client, _) = start_grpc(config(Some(script)))
        .await
        .expect("the worker starts");
    let started = Instant::now();
    let frames = generate(&client, grpc_request("c", &[6], true, false))
        .await
        .expect("the worker answers");
    let elapsed = started.elapsed();
    let cuts: Vec<Vec<u32>> = frames
        .iter()
        .filter_map(|f| match &f.response {
            Some(GenResp::Chunk(chunk)) => Some(chunk.token_ids.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(cuts, vec![vec![1, 2], vec![3, 4], vec![5]]);
    assert!(
        elapsed >= Duration::from_millis(80),
        "two pauses of 40 ms before the second and third frames, took {elapsed:?}"
    );
}

#[tokio::test]
async fn grpc_encodes_a_scripted_text_with_the_workers_tokenizer() {
    let dir = tempfile::tempdir().expect("temp dir");
    std::fs::write(
        dir.path().join("tokenizer.json"),
        r#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"[UNK]":0,"the":1,"answer":2,"is":3,"42":4},"unk_token":"[UNK]"},"pre_tokenizer":{"type":"Whitespace"}}"#,
    )
    .expect("write the tokenizer");
    let cfg = Config {
        tokenizer_path: dir.path().display().to_string(),
        ..config(None)
    };
    let (client, worker) = start_grpc(cfg).await.expect("the worker starts");
    let state = script::enqueue(
        &worker,
        vec![script::Answer::parse(
            &json!({"output_text": "the answer is 42", "finish_reason": "stop"}),
        )
        .expect("a text answer")],
    )
    .expect("a started worker");
    assert_eq!(state["queued"], 1);

    let frames = generate(&client, grpc_request("t", &[7, 7], true, false))
        .await
        .expect("the worker answers");
    let ids: Vec<u32> = frames
        .iter()
        .filter_map(|f| match &f.response {
            Some(GenResp::Chunk(chunk)) => Some(chunk.token_ids.clone()),
            _ => None,
        })
        .flatten()
        .collect();
    assert_eq!(ids, vec![1, 2, 3, 4], "the text's ids, one chunk each");
    assert!(matches!(
        frames.last().and_then(|f| f.response.as_ref()),
        Some(GenResp::Complete(c)) if c.output_ids == vec![1, 2, 3, 4] && c.completion_tokens == 4
    ));
}

#[tokio::test]
async fn grpc_encodes_scripted_text_while_advertising_remote_tokenizer_path() {
    let dir = tempfile::tempdir().expect("temp dir");
    std::fs::write(
        dir.path().join("tokenizer.json"),
        r#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"[UNK]":0,"the":1,"answer":2,"is":3,"42":4},"unk_token":"[UNK]"},"pre_tokenizer":{"type":"Whitespace"}}"#,
    )
    .expect("write the tokenizer");
    let cfg = Config {
        tokenizer_path: dir.path().display().to_string(),
        advertised_tokenizer_path: Some("/nonexistent/tokenizer".to_string()),
        tokenizer_bundle: Some(dir.path().to_path_buf()),
        ..config(None)
    };
    let (client, worker) = start_grpc(cfg).await.expect("the worker starts");
    let info = client.get_model_info().await.expect("model info");
    assert_eq!(info.tokenizer_path, "/nonexistent/tokenizer");
    let bundle = client.get_tokenizer().await.expect("tokenizer bundle");
    let extracted =
        smg_grpc_client::tokenizer_bundle::extract_bundle_to_tempdir(&bundle).expect("extract");
    assert!(extracted.path().join("tokenizer.json").is_file());

    script::enqueue(
        &worker,
        vec![script::Answer::parse(
            &json!({"output_text": "the answer is 42", "finish_reason": "stop"}),
        )
        .expect("a text answer")],
    )
    .expect("a started worker");
    let frames = generate(&client, grpc_request("t", &[7, 7], true, false))
        .await
        .expect("the worker encodes output_text using its local tokenizer");
    assert!(matches!(
        frames.last().and_then(|f| f.response.as_ref()),
        Some(GenResp::Complete(c)) if c.output_ids == vec![1, 2, 3, 4] && c.completion_tokens == 4
    ));
}

#[tokio::test]
async fn grpc_streams_engine_output_the_workers_tokenizer_decodes() {
    let dir = tempfile::tempdir().expect("temp dir");
    let vocab: Vec<String> = (0..300).map(|id| format!(r#""w{id}":{id}"#)).collect();
    let special = r#"{"id":300,"content":"</s>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}"#;
    let model = format!(
        r#"{{"type":"WordLevel","vocab":{{{}}},"unk_token":"w0"}}"#,
        vocab.join(",")
    );
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[{special}],"normalizer":null,"pre_tokenizer":{{"type":"Whitespace"}},"post_processor":null,"decoder":null,"model":{model}}}"#
    );
    std::fs::write(dir.path().join("tokenizer.json"), json).expect("write the tokenizer");
    let cfg = Config {
        realistic: true,
        tokenizer_path: dir.path().display().to_string(),
        output_tokens: 48,
        engine: EngineParams {
            timing: TimingModel::Linear {
                prefill_tps: 8000.0,
                decode_base_ms: 1.0,
                decode_per_req_ms: 0.0,
            },
            ..EngineParams::default()
        },
        ..config(None)
    };
    let (client, _worker) = start_grpc(cfg).await.expect("the worker starts");

    let frames = generate(&client, grpc_request("t", &[7, 7], true, false))
        .await
        .expect("the worker answers");
    let ids: Vec<u32> = frames
        .iter()
        .filter_map(|f| match &f.response {
            Some(GenResp::Chunk(chunk)) => Some(chunk.token_ids.clone()),
            _ => None,
        })
        .flatten()
        .collect();
    assert_eq!(ids.len(), 48, "the worker's output tokens, streamed");
    assert!(
        ids.iter().all(|id| (100..300).contains(id)),
        "only ids the worker's tokenizer decodes: {ids:?}"
    );
}

#[tokio::test]
async fn grpc_fails_a_text_answer_it_cannot_encode_instead_of_answering_canned() {
    let cfg = Config {
        tokenizer_path: "/nonexistent/tokenizer-dir".to_string(),
        ..config(None)
    };
    let (client, worker) = start_grpc(cfg).await.expect("the worker starts");
    script::enqueue(
        &worker,
        vec![
            script::Answer::parse(&json!({"output_text": "no tokenizer here"}))
                .expect("a text answer"),
        ],
    )
    .expect("a started worker");
    let error = match client
        .generate(grpc_request("e", &[7, 7], false, false))
        .await
    {
        Err(error) => error,
        Ok(_) => panic!("the call must fail before any frame"),
    };
    assert_eq!(error.code(), tonic::Code::FailedPrecondition, "{error}");
    assert!(error.message().contains("tokenizer"), "{error}");
    let state = script::status(&worker).expect("a started worker");
    assert_eq!(
        state["queued"], 0,
        "the answer was taken, and the failure says so"
    );
}

#[tokio::test]
async fn the_admin_api_enqueues_answers_in_order_reads_the_counts_and_clears() {
    let (client, worker) = start_grpc(config(None)).await.expect("the worker starts");
    let admin_port = common::start_admin(config(None))
        .await
        .expect("the admin API starts");
    let http = common::http_client();
    let url = |worker: &str| format!("http://127.0.0.1:{admin_port}/admin/script/{worker}");

    let queued = http
        .post(url(&worker))
        .json(&json!([
            {"output_ids": [1], "finish_reason": "stop"},
            {"output_ids": [2], "finish_reason": "length"},
            {"input_ids": [8, 8, 8], "output_ids": [88]},
        ]))
        .send()
        .await
        .expect("enqueue");
    assert_eq!(queued.status(), 200);
    let state: Value = queued.json().await.expect("state json");
    assert_eq!(
        (state["worker"].as_str(), state["queued"].as_u64()),
        (Some(worker.as_str()), Some(2))
    );
    let shared: Value = http
        .get(url("all"))
        .send()
        .await
        .expect("shared status")
        .json()
        .await
        .expect("state json");
    assert_eq!(shared["worker"], "all");
    assert!(shared["keyed"].as_u64().unwrap_or(0) >= 1, "{shared}");

    let finish =
        |frames: &[ts::GenerateResponse]| match frames.last().and_then(|f| f.response.as_ref()) {
            Some(GenResp::Complete(c)) => (c.output_ids.clone(), c.finish_reason.clone()),
            other => panic!("no completion: {other:?}"),
        };
    let first = generate(&client, grpc_request("1", &[9], false, false))
        .await
        .expect("the worker answers");
    assert_eq!(finish(&first), (vec![1], "stop".to_string()));
    let second = generate(&client, grpc_request("2", &[9], false, false))
        .await
        .expect("the worker answers");
    assert_eq!(finish(&second), (vec![2], "length".to_string()));
    let keyed = generate(&client, grpc_request("3", &[8, 8, 8], false, false))
        .await
        .expect("the worker answers");
    assert_eq!(finish(&keyed), (vec![88], "stop".to_string()), "the key");
    let miss = generate(&client, grpc_request("4", &[9], false, false))
        .await
        .expect("the worker answers");
    assert_eq!(
        finish(&miss).0,
        vec![100, 101, 102],
        "nothing left: the canned answer"
    );

    let state: Value = http
        .get(url(&worker))
        .send()
        .await
        .expect("status")
        .json()
        .await
        .expect("state json");
    assert_eq!(state["queued"], 0);
    assert_eq!(state["hits"], 3);
    assert_eq!(state["misses"], 1);
    assert!(state["keyed"].as_u64().unwrap_or(0) >= 1);

    http.post(url(&worker))
        .json(&json!({"output_ids": [7]}))
        .send()
        .await
        .expect("enqueue");
    let cleared: Value = http
        .delete(url(&worker))
        .send()
        .await
        .expect("clear")
        .json()
        .await
        .expect("state json");
    assert_eq!(cleared["queued"], 0);
    let bad = http
        .post(url(&worker))
        .json(&json!([{"output_ids": [1]}, {"finish_reason": "stop"}]))
        .send()
        .await
        .expect("post");
    assert_eq!(bad.status(), 400);
    let why = bad.text().await.expect("text");
    assert!(why.starts_with("answer 1: "), "{why}");
    assert_eq!(
        script::status(&worker).expect("a started worker")["queued"],
        0,
        "a refused batch enqueues nothing"
    );

    for (method, name) in [("GET", "grpc:1"), ("POST", "grpc1"), ("DELETE", "http:2")] {
        let request = match method {
            "GET" => http.get(url(name)),
            "POST" => http.post(url(name)).json(&json!({"output_ids": [1]})),
            _ => http.delete(url(name)),
        };
        let response = request.send().await.expect(method);
        assert_eq!(response.status(), 404, "{method} {name}");
    }
}

#[tokio::test]
async fn the_admin_api_takes_a_script_body_of_two_mebibytes_and_refuses_one_byte_more() {
    // The HTTP framework's default body bound: the crate sets none of its own.
    const BOUND: usize = 2 * 1024 * 1024;
    let (_client, worker) = start_grpc(config(None)).await.expect("the worker starts");
    let admin_port = common::start_admin(config(None))
        .await
        .expect("the admin API starts");
    let http = common::http_client();
    let url = |worker: &str| format!("http://127.0.0.1:{admin_port}/admin/script/{worker}");
    let body_of = |len: usize| {
        let mut body = serde_json::to_vec(&json!({"output_ids": [1]})).expect("json");
        body.resize(len, b' ');
        body
    };
    let post = |worker: &str, body: Vec<u8>| {
        http.post(url(worker))
            .header("content-type", "application/json")
            .body(body)
            .send()
    };
    let at_the_bound = post(&worker, body_of(BOUND)).await.expect("post");
    assert_eq!(at_the_bound.status(), 200, "a body of 2 MiB is read");
    let state: Value = at_the_bound.json().await.expect("state json");
    assert_eq!(state["queued"].as_u64(), Some(1), "{state}");

    let above = post(&worker, body_of(BOUND + 1)).await.expect("post");
    assert_eq!(above.status(), 413, "one byte above the bound");
    assert_eq!(
        script::status(&worker).expect("a started worker")["queued"],
        1,
        "the refused post queued nothing"
    );
    // The body is read before the name is looked up.
    let unknown = post("grpc:1", body_of(BOUND + 1)).await.expect("post");
    assert_eq!(unknown.status(), 413, "an oversized post to no worker");
}

fn sse_data(body: &str) -> anyhow::Result<Vec<String>> {
    body.split("\n\n")
        .filter(|frame| !frame.is_empty())
        .map(|frame| {
            frame
                .strip_prefix("data: ")
                .map(str::to_string)
                .with_context(|| format!("not a data frame: {frame:?}"))
        })
        .collect()
}

#[tokio::test]
async fn the_admin_api_counts_the_requests_a_canned_worker_received() {
    let (client, grpc_worker) = start_grpc(config(None)).await.expect("the gRPC worker");
    let (base, http_worker) = start_http(config(None)).await.expect("the HTTP worker");
    let decode = Config {
        role: Some(Role::Decode),
        ..config(None)
    };
    let (decode_base, decode_worker) = start_http(decode).await.expect("the decode worker");
    let admin_port = common::start_admin(config(None))
        .await
        .expect("the admin API starts");
    let http = common::http_client();
    let admin = format!("http://127.0.0.1:{admin_port}/admin");

    let list = || async {
        http.get(format!("{admin}/fleet"))
            .send()
            .await
            .expect("the fleet list")
            .json::<Value>()
            .await
            .expect("the fleet list is JSON")
    };
    let received = |fleet: &Value, worker: &str| {
        fleet["workers"]
            .as_array()
            .and_then(|rows| rows.iter().find(|row| row["worker"] == worker))
            .and_then(|row| row["requests"].as_u64())
    };
    let before = list().await;

    for id in ["count-1", "count-2"] {
        generate(&client, grpc_request(id, &[5, 6, 7], false, false))
            .await
            .expect("the gRPC worker answers");
    }
    let asks =
        json!({"model": MODEL, "max_tokens": 4, "messages": [{"role": "user", "content": "hi"}]});
    for (url, status) in [
        (format!("{base}/v1/chat/completions"), 200),
        (format!("{base}/v1/messages"), 200),
        (format!("{decode_base}/v1/chat/completions"), 400),
    ] {
        let answer = http
            .post(&url)
            .json(&asks)
            .send()
            .await
            .expect("the HTTP worker answers");
        assert_eq!(answer.status(), status, "{url}");
    }

    let after = list().await;
    for (worker, sent) in [(&grpc_worker, 2), (&http_worker, 2), (&decode_worker, 1)] {
        let counted = received(&after, worker)
            .zip(received(&before, worker))
            .map(|(is, was)| is - was);
        assert_eq!(
            counted,
            Some(sent),
            "{worker} counts the requests it received on its row: {after}"
        );
    }
    let ops: Value = http
        .get(format!("{admin}/ops/{http_worker}"))
        .send()
        .await
        .expect("the ops status")
        .json()
        .await
        .expect("the ops status is JSON");
    assert_eq!(
        ops["requests"].as_u64(),
        received(&after, &http_worker),
        "the ops status reads the same count"
    );
}

#[tokio::test]
async fn http_delivers_the_scripted_text_as_frames_and_as_one_body() {
    let dir = tempfile::tempdir().expect("temp dir");
    let prompt = "hello scripted world";
    let script = script_file(
        dir.path(),
        "http.jsonl",
        &[json!({
            "input_ids": http::synth_token_ids(prompt),
            "output_ids": [20, 21],
            "output_text": ["Hello", " world"],
            "finish_reason": "stop",
            "matched_stop": "\n",
            "cached_tokens": 1,
            "logprobs": [-0.5, -1.0],
        })],
    )
    .expect("the script file");
    let (base, worker) = start_http(config(Some(script)))
        .await
        .expect("the worker starts");
    let http = common::http_client();
    let chat = |stream: bool| {
        json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": stream,
            "logprobs": true,
            "stream_options": {"include_usage": true},
        })
    };

    let now_secs = || {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs())
    };
    let before_stream = now_secs();
    let streamed = http
        .post(format!("{base}/v1/chat/completions"))
        .json(&chat(true))
        .send()
        .await
        .expect("stream");
    assert_eq!(streamed.status(), 200);
    assert!(streamed
        .headers()
        .get("content-type")
        .is_some_and(|v| v.to_str().unwrap_or("").starts_with("text/event-stream")));
    let frames = sse_data(&streamed.text().await.expect("body")).expect("the data frames");
    let after_stream = now_secs();
    assert_eq!(frames.len(), 6, "{frames:?}");
    let first_frame: Value = serde_json::from_str(&frames[0]).expect("a JSON frame");
    let stream_created = first_frame["created"]
        .as_u64()
        .expect("stream created timestamp");
    assert!(
        (before_stream..=after_stream).contains(&stream_created),
        "stream created {stream_created} outside [{before_stream}, {after_stream}]"
    );
    let chunk = |choice: Value| json!({"id": "chatcmpl-mock", "object": "chat.completion.chunk", "created": stream_created, "model": MODEL, "choices": [choice]});
    let logprob = |token: &str, value: f64| json!({"content": [{"token": token, "logprob": value, "bytes": null, "top_logprobs": []}]});
    let usage = json!({"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5, "prompt_tokens_details": {"cached_tokens": 1}});
    let finish =
        chunk(json!({"index": 0, "delta": {}, "finish_reason": "stop", "matched_stop": "\n"}));
    let expected = [
        chunk(
            json!({"index": 0, "delta": {"role": "assistant", "content": ""}, "logprobs": null, "finish_reason": null}),
        ),
        chunk(
            json!({"index": 0, "delta": {"content": "Hello"}, "finish_reason": null, "logprobs": logprob("Hello", -0.5)}),
        ),
        chunk(
            json!({"index": 0, "delta": {"content": " world"}, "finish_reason": null, "logprobs": logprob(" world", -1.0)}),
        ),
        finish,
    ];
    for (frame, expected) in frames.iter().zip(&expected) {
        let frame: Value = serde_json::from_str(frame).expect("a JSON frame");
        assert_eq!(&frame, expected);
    }
    let usage_chunk: Value = serde_json::from_str(&frames[4]).expect("a JSON frame");
    assert_eq!(
        usage_chunk,
        json!({"id": "chatcmpl-mock", "object": "chat.completion.chunk", "created": stream_created, "model": MODEL, "choices": [], "usage": usage}),
        "the usage rides in a chunk of its own after the finish frame"
    );
    assert_eq!(frames[5], "[DONE]");

    let before_whole = now_secs();
    let whole: Value = http
        .post(format!("{base}/v1/chat/completions"))
        .json(&chat(false))
        .send()
        .await
        .expect("completion")
        .json()
        .await
        .expect("body json");
    let after_whole = now_secs();
    let whole_created = whole["created"].as_u64().expect("whole created timestamp");
    assert!(
        (before_whole..=after_whole).contains(&whole_created),
        "whole created {whole_created} outside [{before_whole}, {after_whole}]"
    );
    assert_eq!(
        whole,
        json!({
            "id": "chatcmpl-mock", "object": "chat.completion", "created": whole_created, "model": MODEL,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "Hello world"},
                "finish_reason": "stop",
                "matched_stop": "\n",
                "logprobs": {"content": [
                    {"token": "Hello", "logprob": -0.5, "bytes": null, "top_logprobs": []},
                    {"token": " world", "logprob": -1.0, "bytes": null, "top_logprobs": []},
                ]},
            }],
            "usage": usage,
        })
    );

    let completion: Value = http
        .post(format!("{base}/v1/completions"))
        .json(&json!({"model": MODEL, "prompt": prompt, "logprobs": 1}))
        .send()
        .await
        .expect("completion")
        .json()
        .await
        .expect("body json");
    assert_eq!(completion["object"], "text_completion");
    assert_eq!(completion["choices"][0]["text"], "Hello world");
    assert_eq!(
        completion["choices"][0]["logprobs"]["tokens"],
        json!(["Hello", " world"])
    );
    assert_eq!(
        completion["choices"][0]["logprobs"]["token_logprobs"],
        json!([-0.5, -1.0])
    );

    let canned: Value = http
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({"model": MODEL, "messages": [{"role": "user", "content": "something else"}]}))
        .send()
        .await
        .expect("completion")
        .json()
        .await
        .expect("body json");
    assert_eq!(canned["choices"][0]["message"]["content"], "mock");
    let state = script::status(&worker).expect("a started worker");
    assert_eq!(
        (state["hits"].as_u64(), state["misses"].as_u64()),
        (Some(3), Some(1))
    );
}

#[tokio::test]
async fn zmq_pushes_the_scripted_tokens_with_their_stats_finish_and_stop() {
    let dir = tempfile::tempdir().expect("temp dir");
    let endpoint = |name: &str| format!("ipc://{}", dir.path().join(name).display());
    let (handshake, input, output) = (
        endpoint("hs.sock"),
        endpoint("in.sock"),
        endpoint("out.sock"),
    );
    let script = script_file(
        dir.path(),
        "zmq.jsonl",
        &[json!({
            "input_ids": [4, 5, 6],
            "output_ids": [20, 21],
            "finish_reason": "length",
            "matched_stop": 21,
            "cached_tokens": 1,
            "logprobs": [-0.25, -0.75],
        })],
    )
    .expect("the script file");
    // Rank 7 and prompts of this test's own: the store is process-wide.
    let rank = 7;
    #[expect(
        clippy::disallowed_methods,
        reason = "serve loops until the test drops its handles"
    )]
    let _engine = tokio::spawn(zmq::serve(
        Arc::new(config(Some(script))),
        handshake.clone(),
        rank,
    ));
    let transport = connect_handshake(&handshake, 1, &input, &output, Duration::from_secs(10))
        .await
        .expect("frontend handshake");
    let client = EngineCoreClient::new(transport);

    let collect = |request: EngineCoreRequest| async {
        let mut stream = client.submit(request).await.expect("submit");
        let mut outputs = Vec::new();
        while let Some(item) = stream.next().await {
            let output = item.expect("output ok");
            let finished = output.finished();
            outputs.push(output);
            if finished {
                break;
            }
        }
        outputs
    };

    let scripted = collect(EngineCoreRequest {
        request_id: "scripted".to_string(),
        prompt_token_ids: Some(vec![4, 5, 6]),
        sampling_params: Some(EngineCoreSamplingParams {
            logprobs: Some(0),
            ..Default::default()
        }),
        ..Default::default()
    })
    .await;
    assert_eq!(scripted.len(), 2, "{scripted:?}");
    let first = &scripted[0];
    assert_eq!(first.new_token_ids, vec![20]);
    assert_eq!(first.finish_reason, None);
    let prefill = first
        .prefill_stats
        .as_ref()
        .expect("prefill stats on the first batch");
    assert_eq!(
        (
            prefill.num_prompt_tokens,
            prefill.num_computed_tokens,
            prefill.num_cached_tokens,
        ),
        (3, 2, 1)
    );
    let logprobs = first
        .new_logprobs
        .as_ref()
        .expect("logprobs were asked for");
    assert_eq!(
        logprobs.positions[0].entries,
        vec![TokenLogprob {
            token_id: 20,
            logprob: -0.25,
            rank: 1
        }]
    );
    let last = &scripted[1];
    assert_eq!(last.new_token_ids, vec![21]);
    assert_eq!(last.finish_reason, Some(EngineCoreFinishReason::Length));
    assert_eq!(last.stop_reason, Some(StopReason::TokenId(21)));
    assert!(last.prefill_stats.is_none(), "the stats come once");

    let canned = collect(EngineCoreRequest {
        request_id: "canned".to_string(),
        prompt_token_ids: Some(vec![31, 32, 33]),
        ..Default::default()
    })
    .await;
    let tokens: Vec<u32> = canned
        .iter()
        .flat_map(|o| o.new_token_ids.clone())
        .collect();
    assert_eq!(tokens, vec![100, 101, 102]);
    assert!(canned.iter().all(|o| o.new_logprobs.is_none()));
    assert!(canned.iter().all(|o| o.prefill_stats.is_none()));
    let state = script::status(&format!("zmq:{rank}")).expect("a started rank");
    assert_eq!(
        (state["hits"].as_u64(), state["misses"].as_u64()),
        (Some(1), Some(1))
    );
}

#[tokio::test]
async fn grpc_cuts_a_scripted_answer_at_the_requests_max_new_tokens() {
    let dir = tempfile::tempdir().expect("temp dir");
    let script = script_file(
        dir.path(),
        "cut.jsonl",
        &[json!({
            "input_ids": [7, 8, 9],
            "output_ids": [30, 31, 32],
            "finish_reason": "stop",
            "matched_stop": 32,
            "logprobs": [-0.1, -0.2, -0.3],
        })],
    )
    .expect("the script file");
    let (client, _) = start_grpc(config(Some(script)))
        .await
        .expect("the worker starts");
    let limited = |limit: u32| {
        let mut request = grpc_request("c", &[7, 8, 9], true, true);
        request.sampling_params = Some(ts::SamplingParams {
            max_new_tokens: Some(limit),
            ..Default::default()
        });
        request
    };

    let streamed = generate(&client, limited(2))
        .await
        .expect("the worker answers");
    assert_eq!(
        streamed,
        vec![
            chunk("c", vec![30], 3, 1, 0, Some(logprobs(&[30], &[-0.1]))),
            chunk("c", vec![31], 3, 2, 0, Some(logprobs(&[31], &[-0.2]))),
            ts::GenerateResponse {
                request_id: "c".to_string(),
                response: Some(GenResp::Complete(ts::GenerateComplete {
                    output_ids: vec![30, 31],
                    finish_reason: "length".to_string(),
                    prompt_tokens: 3,
                    completion_tokens: 2,
                    cached_tokens: 0,
                    output_logprobs: Some(logprobs(&[30, 31], &[-0.1, -0.2])),
                    matched_stop: None,
                    index: 0,
                    weight_version: None,
                    ..Default::default()
                })),
            },
        ]
    );

    let whole = generate(&client, limited(5))
        .await
        .expect("the worker answers");
    assert!(matches!(
        whole.last().and_then(|f| f.response.as_ref()),
        Some(GenResp::Complete(c))
            if c.output_ids == vec![30, 31, 32]
                && c.finish_reason == "stop"
                && c.matched_stop == Some(ts::generate_complete::MatchedStop::MatchedTokenId(32))
    ));
}

#[tokio::test]
async fn grpc_cut_to_zero_reports_zero_tokens_when_text_is_one_string() {
    let dir = tempfile::tempdir().expect("temp dir");
    std::fs::write(
        dir.path().join("tokenizer.json"),
        r#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"[UNK]":0,"one":1,"two":2,"three":3},"unk_token":"[UNK]"},"pre_tokenizer":{"type":"Whitespace"}}"#,
    )
    .expect("write the tokenizer");
    let cfg = Config {
        tokenizer_path: dir.path().display().to_string(),
        ..config(None)
    };
    let (client, worker) = start_grpc(cfg).await.expect("the worker starts");
    script::enqueue(
        &worker,
        vec![
            script::Answer::parse(&json!({"output_ids": [30, 31, 32], "output_text": "one two three", "matched_stop": 32})).expect("ids+text"),
            script::Answer::parse(&json!({"output_text": "one two three"})).expect("text-only"),
        ],
    )
    .expect("a started worker");
    for id in ["ids-and-string", "encoded-text-only"] {
        let mut request = grpc_request(id, &[7, 8, 9], true, false);
        request.sampling_params = Some(ts::SamplingParams {
            max_new_tokens: Some(0),
            ..Default::default()
        });
        let frames = generate(&client, request)
            .await
            .expect("the worker answers");
        assert_eq!(frames.len(), 1, "{id}: no chunk at limit 0: {frames:?}");
        assert!(
            matches!(
                frames[0].response.as_ref(),
                Some(GenResp::Complete(c))
                    if c.output_ids.is_empty() && c.completion_tokens == 0 && c.finish_reason == "length" && c.matched_stop.is_none()
            ),
            "{id}: {frames:?}"
        );
    }
}

#[tokio::test]
async fn grpc_answers_an_empty_scripted_text_with_the_completion_alone() {
    let dir = tempfile::tempdir().expect("temp dir");
    std::fs::write(
        dir.path().join("tokenizer.json"),
        r#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"[UNK]":0,"the":1},"unk_token":"[UNK]"},"pre_tokenizer":{"type":"Whitespace"}}"#,
    )
    .expect("write the tokenizer");
    let cfg = Config {
        tokenizer_path: dir.path().display().to_string(),
        ..config(None)
    };
    let (client, worker) = start_grpc(cfg).await.expect("the worker starts");
    script::enqueue(
        &worker,
        vec![
            script::Answer::parse(&json!({"output_text": "", "finish_reason": "stop"}))
                .expect("an empty answer"),
        ],
    )
    .expect("a started worker");

    let frames = generate(&client, grpc_request("z", &[7, 7], true, false))
        .await
        .expect("the worker answers");
    assert_eq!(
        frames,
        vec![ts::GenerateResponse {
            request_id: "z".to_string(),
            response: Some(GenResp::Complete(ts::GenerateComplete {
                output_ids: Vec::new(),
                finish_reason: "stop".to_string(),
                prompt_tokens: 2,
                completion_tokens: 0,
                cached_tokens: 0,
                output_logprobs: None,
                matched_stop: None,
                index: 0,
                weight_version: None,
                ..Default::default()
            })),
        }],
        "no chunk, a completion of zero tokens"
    );
}

#[tokio::test]
async fn grpc_answers_a_zero_id_encoded_text_as_empty() {
    let dir = tempfile::tempdir().expect("temp dir");
    std::fs::write(
        dir.path().join("tokenizer.json"),
        r#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"[UNK]":0,"the":1},"unk_token":"[UNK]"},"pre_tokenizer":{"type":"Whitespace"}}"#,
    )
    .expect("write tokenizer");
    let cfg = Config {
        tokenizer_path: dir.path().display().to_string(),
        ..config(None)
    };
    let (client, worker) = start_grpc(cfg).await.expect("worker");
    let spec = [
        json!({"output_text": "   ", "finish_reason": "stop"}),
        json!({"output_text": [" ", " "], "finish_reason": "stop"}),
        json!({"output_text": [" ", " "], "finish_reason": "stop"}),
    ];
    script::enqueue(&worker, answers(&spec).expect("answers")).expect("started worker");
    for (id, limit) in [
        ("one-piece", None),
        ("two-pieces", None),
        ("limit-1", Some(1)),
    ] {
        let mut req = grpc_request(id, &[7, 7], true, false);
        req.sampling_params = limit.map(|n| ts::SamplingParams {
            max_new_tokens: Some(n),
            ..Default::default()
        });
        let frames = generate(&client, req).await.expect("answer");
        assert!(
            frames.len() == 1
                && matches!(
                    frames[0].response.as_ref(),
                    Some(GenResp::Complete(c)) if c.output_ids.is_empty() && c.completion_tokens == 0 && c.finish_reason == "stop"
                ),
            "{id}: {frames:?}"
        );
    }
}

#[tokio::test]
async fn http_cuts_a_scripted_text_at_the_requests_max_tokens() {
    let dir = tempfile::tempdir().expect("temp dir");
    let prompt = "count for me";
    let script = script_file(
        dir.path(),
        "http-cut.jsonl",
        &[json!({
            "input_ids": http::synth_token_ids(prompt),
            "output_text": ["one", " two", " three"],
            "finish_reason": "stop",
            "matched_stop": "\n",
        })],
    )
    .expect("the script file");
    let (base, _) = start_http(config(Some(script)))
        .await
        .expect("the worker starts");
    let http = common::http_client();
    let ask = |max_tokens: u32| {
        json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
        })
    };

    let cut: Value = http
        .post(format!("{base}/v1/chat/completions"))
        .json(&ask(2))
        .send()
        .await
        .expect("response")
        .json()
        .await
        .expect("a JSON body");
    assert_eq!(cut["choices"][0]["message"]["content"], "one two", "{cut}");
    assert_eq!(cut["choices"][0]["finish_reason"], "length", "{cut}");
    assert!(cut["choices"][0]["matched_stop"].is_null(), "{cut}");
    assert_eq!(cut["usage"]["completion_tokens"], 2, "{cut}");

    let whole: Value = http
        .post(format!("{base}/v1/chat/completions"))
        .json(&ask(8))
        .send()
        .await
        .expect("response")
        .json()
        .await
        .expect("a JSON body");
    assert_eq!(
        whole["choices"][0]["message"]["content"], "one two three",
        "{whole}"
    );
    assert_eq!(whole["choices"][0]["finish_reason"], "stop", "{whole}");
    assert_eq!(whole["usage"]["completion_tokens"], 3, "{whole}");
}

#[tokio::test]
async fn http_refuses_cutting_unmatched_text_above_zero_and_cuts_at_zero() {
    let (base, worker) = start_http(config(None)).await.expect("the worker starts");
    let http = common::http_client();
    let answer = |with_lp: bool| {
        let mut spec = json!({"output_ids": [30, 31, 32], "output_text": "one two three"});
        if with_lp {
            spec["logprobs"] = json!([-0.1, -0.2, -0.3]);
        }
        script::Answer::parse(&spec).expect("an answer")
    };
    let chat = |limit: Option<u32>, stream: bool, logprobs: bool| {
        let mut body = json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "count"}],
            "stream": stream,
            "logprobs": logprobs,
            "stream_options": {"include_usage": true},
        });
        if let Some(max_tokens) = limit {
            body["max_tokens"] = json!(max_tokens);
        }
        body
    };
    let chat_url = format!("{base}/v1/chat/completions");
    let cmpl_url = format!("{base}/v1/completions");

    script::enqueue(&worker, vec![answer(false), answer(false)]).expect("started worker");
    let refused = http
        .post(&chat_url)
        .json(&chat(Some(0), false, false))
        .send()
        .await
        .expect("resp");
    assert_eq!(refused.status(), 400);
    assert_eq!(
        refused.json::<Value>().await.expect("json"),
        json!({
            "error": {
                "message": "max_tokens must be at least 1, got 0.",
                "type": "BadRequestError",
                "param": "max_tokens",
                "code": 400,
            }
        })
    );

    let echo_zero = |stream: bool| {
        json!({
            "model": MODEL,
            "prompt": "count",
            "max_tokens": 0,
            "echo": true,
            "stream": stream,
            "stream_options": {"include_usage": true},
        })
    };
    let plain: Value = http
        .post(&cmpl_url)
        .json(&echo_zero(false))
        .send()
        .await
        .expect("resp")
        .json()
        .await
        .expect("json");
    assert_eq!(plain["choices"][0]["text"], "", "{plain}");
    assert_eq!(plain["choices"][0]["finish_reason"], "length", "{plain}");
    assert_eq!(plain["usage"]["completion_tokens"], 0, "{plain}");

    let body = http
        .post(&cmpl_url)
        .json(&echo_zero(true))
        .send()
        .await
        .expect("stream")
        .text()
        .await
        .expect("body");
    let frames = sse_data(&body).expect("SSE data");
    assert_eq!(frames.len(), 3, "finish, usage, [DONE]: {frames:?}");
    let finish: Value = serde_json::from_str(&frames[0]).expect("finish");
    assert_eq!(
        (
            &finish["choices"][0]["text"],
            &finish["choices"][0]["finish_reason"]
        ),
        (&json!(""), &json!("length"))
    );
    let usage: Value = serde_json::from_str(&frames[1]).expect("usage");
    assert_eq!(usage["usage"]["completion_tokens"], 0, "{usage}");
    assert_eq!(frames[2], "[DONE]");

    for (limit, stream, with_lp) in [
        (1, false, true),
        (1, true, true),
        (2, false, false),
        (2, true, false),
    ] {
        script::enqueue(&worker, vec![answer(with_lp)]).expect("started worker");
        let resp = http
            .post(&chat_url)
            .json(&chat(Some(limit), stream, with_lp))
            .send()
            .await
            .expect("resp");
        assert_eq!(resp.status(), 412, "limit={limit} stream={stream}");
        let why = resp.text().await.expect("body");
        assert!(why.contains("1 piece for 3 output_ids"), "{why}");
        assert!(why.contains(&format!("limit {limit}")), "{why}");
        assert!(why.contains("give one piece per id"), "{why}");
    }

    for limit in [Some(3), None] {
        script::enqueue(&worker, vec![answer(false)]).expect("started worker");
        let whole: Value = http
            .post(&chat_url)
            .json(&chat(limit, false, false))
            .send()
            .await
            .expect("resp")
            .json()
            .await
            .expect("json");
        assert_eq!(
            whole["choices"][0]["message"]["content"], "one two three",
            "{whole}"
        );
        assert_eq!(whole["choices"][0]["finish_reason"], "stop", "{whole}");
        assert_eq!(whole["usage"]["completion_tokens"], 3, "{whole}");
    }

    let messages_url = format!("{base}/v1/messages");
    for stream in [false, true] {
        script::enqueue(&worker, vec![answer(false)]).expect("started worker");
        let resp = http
            .post(&messages_url)
            .json(&json!({
                "model": MODEL,
                "messages": [{"role": "user", "content": "count"}],
                "max_tokens": 2,
                "stream": stream,
            }))
            .send()
            .await
            .expect("resp");
        assert_eq!(resp.status(), 412, "messages stream={stream}");
        let why = resp.text().await.expect("body");
        assert!(why.contains("1 piece for 3 output_ids"), "{why}");
    }
    script::enqueue(&worker, vec![answer(false)]).expect("started worker");
    let zero_msg: Value = http
        .post(&messages_url)
        .json(&json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "count"}],
            "max_tokens": 0,
        }))
        .send()
        .await
        .expect("resp")
        .json()
        .await
        .expect("json");
    assert_eq!(zero_msg["content"][0]["text"], "", "{zero_msg}");
    assert_eq!(zero_msg["stop_reason"], "max_tokens", "{zero_msg}");
    assert_eq!(zero_msg["usage"]["output_tokens"], 0, "{zero_msg}");
}

#[tokio::test]
async fn http_cut_refusal_spends_answers_and_allows_cuttable_shapes() {
    let (base, worker) = start_http(config(None)).await.expect("the worker starts");
    let http = common::http_client();
    let url = format!("{base}/v1/chat/completions");
    let ask = |n: u32| {
        json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "count"}],
            "max_tokens": 2,
            "n": n,
        })
    };

    for (spec, expected_text) in [
        (
            json!({"output_ids": [30, 31, 32], "output_text": ["one", " two", " three"]}),
            "one two",
        ),
        (json!({"output_text": ["one", " two", " three"]}), "one two"),
        (json!({"output_ids": [30, 31, 32], "output_text": ""}), ""),
    ] {
        script::enqueue(&worker, vec![script::Answer::parse(&spec).expect("answer")])
            .expect("started worker");
        let resp = http.post(&url).json(&ask(1)).send().await.expect("resp");
        assert_eq!(resp.status(), 200, "{spec}");
        let body: Value = resp.json().await.expect("json");
        assert_eq!(
            body["choices"][0]["message"]["content"], expected_text,
            "{body}"
        );
        assert_eq!(body["choices"][0]["finish_reason"], "length", "{body}");
        assert_eq!(body["usage"]["completion_tokens"], 2, "{body}");
    }

    let ok_choice =
        script::Answer::parse(&json!({"output_ids": [1, 2, 3], "output_text": ["a", "b", "c"]}))
            .expect("choice 0");
    let bad_choice =
        script::Answer::parse(&json!({"output_ids": [30, 31, 32], "output_text": "one two three"}))
            .expect("choice 1");
    let next_answer =
        script::Answer::parse(&json!({"output_text": "next"})).expect("following answer");
    script::enqueue(&worker, vec![ok_choice, bad_choice, next_answer]).expect("started worker");

    let refused = http.post(&url).json(&ask(2)).send().await.expect("resp");
    assert_eq!(refused.status(), 412);
    assert!(refused
        .text()
        .await
        .expect("body")
        .contains("1 piece for 3 output_ids"));

    let after: Value = http
        .post(&url)
        .json(&ask(1))
        .send()
        .await
        .expect("resp")
        .json()
        .await
        .expect("json");
    assert_eq!(after["choices"][0]["message"]["content"], "next", "{after}");

    let canned: Value = http
        .post(&url)
        .json(&ask(1))
        .send()
        .await
        .expect("resp")
        .json()
        .await
        .expect("json");
    assert_eq!(
        canned["choices"][0]["message"]["content"], "mock",
        "{canned}"
    );
}

#[tokio::test]
async fn zmq_cuts_a_scripted_answer_at_the_requests_max_tokens() {
    let dir = tempfile::tempdir().expect("temp dir");
    let endpoint = |name: &str| format!("ipc://{}", dir.path().join(name).display());
    let (handshake, input, output) = (
        endpoint("hs.sock"),
        endpoint("in.sock"),
        endpoint("out.sock"),
    );
    let script = script_file(
        dir.path(),
        "zmq-cut.jsonl",
        &[json!({
            "input_ids": [14, 15, 16],
            "output_ids": [40, 41, 42],
            "finish_reason": "stop",
            "matched_stop": 42,
        })],
    )
    .expect("the script file");
    // Rank 8 and prompts of this test's own: the store is process-wide.
    let rank = 8;
    #[expect(
        clippy::disallowed_methods,
        reason = "serve loops until the test drops its handles"
    )]
    let _engine = tokio::spawn(zmq::serve(
        Arc::new(config(Some(script))),
        handshake.clone(),
        rank,
    ));
    let transport = connect_handshake(&handshake, 1, &input, &output, Duration::from_secs(10))
        .await
        .expect("frontend handshake");
    let client = EngineCoreClient::new(transport);

    let mut stream = client
        .submit(EngineCoreRequest {
            request_id: "cut".to_string(),
            prompt_token_ids: Some(vec![14, 15, 16]),
            sampling_params: Some(EngineCoreSamplingParams {
                max_tokens: 2,
                ..Default::default()
            }),
            ..Default::default()
        })
        .await
        .expect("submit");
    let mut outputs = Vec::new();
    while let Some(item) = stream.next().await {
        let output = item.expect("output ok");
        let finished = output.finished();
        outputs.push(output);
        if finished {
            break;
        }
    }
    let tokens: Vec<u32> = outputs
        .iter()
        .flat_map(|o| o.new_token_ids.clone())
        .collect();
    assert_eq!(tokens, vec![40, 41], "cut after two tokens");
    let last = outputs.last().expect("a finishing batch");
    assert_eq!(last.finish_reason, Some(EngineCoreFinishReason::Length));
    assert_eq!(last.stop_reason, None, "no matched stop on a cut answer");
}

#[tokio::test]
async fn zmq_answers_a_zero_id_encoded_text_as_empty() {
    let dir = tempfile::tempdir().expect("temp dir");
    std::fs::write(
        dir.path().join("tokenizer.json"),
        r#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"[UNK]":0,"the":1},"unk_token":"[UNK]"},"pre_tokenizer":{"type":"Whitespace"}}"#,
    )
    .expect("write tokenizer");
    let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
    let (hs, input, output) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
    let cfg = Config {
        tokenizer_path: dir.path().display().to_string(),
        ..config(None)
    };
    let rank = 11;
    #[expect(clippy::disallowed_methods, reason = "serve loops until handles drop")]
    let _engine = tokio::spawn(zmq::serve(Arc::new(cfg), hs.clone(), rank));
    let transport = connect_handshake(&hs, 1, &input, &output, Duration::from_secs(10))
        .await
        .expect("handshake");
    let client = EngineCoreClient::new(transport);
    let spec = [
        json!({"output_text": "   ", "finish_reason": "stop"}),
        json!({"output_text": [" ", " "], "finish_reason": "stop"}),
    ];
    script::enqueue(&format!("zmq:{rank}"), answers(&spec).expect("answers")).expect("rank");
    for (id, limit) in [("uncut", None), ("limit-1", Some(1))] {
        let mut stream = client
            .submit(EngineCoreRequest {
                request_id: id.into(),
                prompt_token_ids: Some(vec![17, 18, 19]),
                sampling_params: limit.map(|max_tokens| EngineCoreSamplingParams {
                    max_tokens,
                    ..Default::default()
                }),
                ..Default::default()
            })
            .await
            .expect("submit");
        let out = stream.next().await.expect("batch").expect("output ok");
        assert!(
            out.finished() && out.new_token_ids.is_empty(),
            "{id}: {out:?}"
        );
        assert_eq!(
            out.finish_reason,
            Some(EngineCoreFinishReason::Stop),
            "{id}"
        );
    }
}

#[test]
fn the_binary_refuses_a_script_it_cannot_load_before_any_worker_starts() {
    let dir = tempfile::tempdir().expect("temp dir");
    let bad = script_file(dir.path(), "bad.jsonl", &[json!({"output_ids": [1]})])
        .expect("the script file");
    for (path, reason) in [
        (dir.path().join("missing.jsonl"), "No such file"),
        (bad, "needs key or input_ids"),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_mock-worker"))
            .args([
                "--grpc-base-port",
                &free_port().expect("a free port").to_string(),
                "--grpc-count",
                "1",
            ])
            .arg("--script")
            .arg(&path)
            .output()
            .expect("run the mock worker");
        assert_eq!(output.status.code(), Some(2), "{output:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("cannot load script"), "{stderr}");
        assert!(stderr.contains(reason), "{stderr}");
    }
}

#[test]
fn the_binary_refuses_a_recorder_that_cannot_start() {
    let dir = tempfile::tempdir().expect("temp dir");
    let record = dir.path().join("session.jsonl");
    for (upstream, path, reason) in [
        (
            "grpc://127.0.0.1:9",
            dir.path().join("missing").join("session.jsonl"),
            "No such file",
        ),
        ("127.0.0.1:9", record.clone(), "needs a scheme"),
        ("localhost:9", record.clone(), "needs a scheme"),
    ] {
        let mut child = Command::new(env!("CARGO_BIN_EXE_mock-worker"))
            .args([
                "--grpc-base-port",
                &free_port().expect("a free port").to_string(),
                "--grpc-count",
                "1",
                "--record-upstream",
                upstream,
            ])
            .arg("--record")
            .arg(&path)
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .expect("run the mock worker");
        let deadline = Instant::now() + Duration::from_secs(5);
        let code = loop {
            if let Some(status) = child.try_wait().expect("the exit of the mock worker") {
                break status.code();
            }
            if Instant::now() >= deadline {
                child.kill().expect("stop the mock worker");
                break None;
            }
            std::thread::sleep(Duration::from_millis(20));
        };
        let output = child
            .wait_with_output()
            .expect("what the mock worker wrote");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(code, Some(2), "{upstream}: {stderr}");
        assert!(stderr.contains("cannot start the recorder"), "{stderr}");
        assert!(stderr.contains(reason), "{stderr}");
    }
    assert!(
        !record.exists() && !record.with_extension("info.jsonl").exists(),
        "a refused address makes no file"
    );
}

async fn grpc_running_settles_to(
    client: &TokenSpeedSchedulerClient,
    running: i32,
) -> anyhow::Result<ts::SchedulerLoad> {
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            let load = client
                .get_loads(vec![])
                .await
                .context("loads")?
                .loads
                .remove(0);
            if load.num_running_reqs == running {
                return anyhow::Ok(load);
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .with_context(|| format!("the running count never read {running}"))?
}

#[tokio::test]
async fn grpc_reports_the_scripted_answers_in_flight_as_running() {
    let dir = tempfile::tempdir().expect("temp dir");
    let script = script_file(
        dir.path(),
        "running.jsonl",
        &[json!({
            "input_ids": [8],
            "output_ids": [1, 2, 3, 4, 5],
            "chunk_tokens": 1,
            "delay_ms": 40,
        })],
    )
    .expect("the script file");
    let (client, _) = start_grpc(config(Some(script)))
        .await
        .expect("the worker starts");
    let idle = grpc_running_settles_to(&client, 0)
        .await
        .expect("the running count settles");
    assert_eq!(idle.num_total_reqs, 0, "{idle:?}");

    let (frames, busy) = tokio::join!(
        async {
            generate(&client, grpc_request("r", &[8], true, false))
                .await
                .expect("the worker answers")
        },
        async {
            grpc_running_settles_to(&client, 1)
                .await
                .expect("the running count settles")
        }
    );
    assert_eq!(busy.num_total_reqs, 1, "{busy:?}");
    assert_eq!(busy.num_waiting_reqs, 0, "{busy:?}");
    assert_eq!(
        frames.len(),
        6,
        "five chunks and the completion: {frames:?}"
    );

    let idle = grpc_running_settles_to(&client, 0)
        .await
        .expect("the running count settles");
    assert_eq!(idle.num_total_reqs, 0, "{idle:?}");
}

#[tokio::test]
async fn a_worker_reports_its_own_requests_in_flight_not_the_process_total() {
    let dir = tempfile::tempdir().expect("temp dir");
    let script = script_file(
        dir.path(),
        "own.jsonl",
        &[json!({
            "input_ids": [8],
            "output_ids": [1, 2, 3, 4, 5],
            "chunk_tokens": 1,
            "delay_ms": 40,
        })],
    )
    .expect("the script file");
    let (serving, _) = start_grpc(config(Some(script)))
        .await
        .expect("the worker starts");
    let (other, _) = start_grpc(config(None)).await.expect("the worker starts");
    grpc_running_settles_to(&serving, 0)
        .await
        .expect("the running count settles");

    let (frames, (busy, idle)) = tokio::join!(
        async {
            generate(&serving, grpc_request("r", &[8], true, false))
                .await
                .expect("the worker answers")
        },
        async {
            let busy = grpc_running_settles_to(&serving, 1)
                .await
                .expect("the running count settles");
            let idle = other
                .get_loads(vec![])
                .await
                .expect("loads")
                .loads
                .remove(0);
            (busy, idle)
        }
    );
    assert_eq!(busy.num_total_reqs, 1, "{busy:?}");
    assert_eq!(
        idle.num_running_reqs, 0,
        "the other worker's own count: {idle:?}"
    );
    assert_eq!(idle.num_total_reqs, 0, "{idle:?}");
    assert_eq!(frames.len(), 6, "{frames:?}");
}

#[tokio::test]
async fn http_reports_the_scripted_answers_in_flight_as_running() {
    let dir = tempfile::tempdir().expect("temp dir");
    let prompt = "count me while I run";
    let script = script_file(
        dir.path(),
        "running.jsonl",
        &[json!({
            "input_ids": http::synth_token_ids(prompt),
            "output_ids": [20, 21, 22, 23, 24],
            "output_text": ["a", "b", "c", "d", "e"],
            "chunk_tokens": 1,
            "delay_ms": 40,
        })],
    )
    .expect("the script file");
    let (base, _) = start_http(config(Some(script)))
        .await
        .expect("the worker starts");
    let http = common::http_client();
    let idle = http_running_settles_to(&http, &base, 0)
        .await
        .expect("the running count settles");
    assert_eq!(idle["num_total_reqs"], 0, "{idle}");

    let request = json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": false,
    });
    let (response, busy) = tokio::join!(
        async {
            http.post(format!("{base}/v1/chat/completions"))
                .json(&request)
                .send()
                .await
                .expect("chat")
        },
        async {
            http_running_settles_to(&http, &base, 1)
                .await
                .expect("the running count settles")
        }
    );
    assert_eq!(response.status(), 200);
    assert_eq!(busy["num_total_reqs"], 1, "{busy}");
    assert_eq!(busy["num_waiting_reqs"], 0, "{busy}");
    let whole: Value = response.json().await.expect("a JSON body");
    assert_eq!(
        whole["choices"][0]["message"]["content"], "abcde",
        "{whole}"
    );

    let idle = http_running_settles_to(&http, &base, 0)
        .await
        .expect("the running count settles");
    assert_eq!(idle["num_total_reqs"], 0, "{idle}");
}

#[tokio::test]
async fn grpc_reports_top_alternatives_from_the_answers_own_tokens() {
    let dir = tempfile::tempdir().expect("temp dir");
    let script = script_file(
        dir.path(),
        "grpc-top.jsonl",
        &[json!({
            "input_ids": [70, 80, 90],
            "output_ids": [10, 11, 12],
            "finish_reason": "stop",
            "logprobs": [-0.5, -1.0, -1.5],
        })],
    )
    .expect("the script file");
    let (client, _) = start_grpc(config(Some(script)))
        .await
        .expect("the worker starts");
    let top = |values: &[f32], token_ids: &[u32]| ts::TopLogProbs {
        values: values.to_vec(),
        token_ids: token_ids.to_vec(),
    };
    let top_of = |responses: &[ts::GenerateResponse]| -> Vec<Vec<ts::TopLogProbs>> {
        responses
            .iter()
            .filter_map(|r| match &r.response {
                Some(GenResp::Complete(c)) => c.output_logprobs.clone(),
                Some(GenResp::Chunk(c)) => c.output_logprobs.clone(),
                None => None,
            })
            .map(|lp| lp.top_logprobs)
            .collect()
    };

    let mut request = grpc_request("two", &[70, 80, 90], false, true);
    request.top_logprobs_num = 2;
    let whole = generate(&client, request)
        .await
        .expect("the worker answers");
    assert_eq!(
        top_of(&whole),
        vec![vec![
            top(&[-0.5, -1.0], &[10, 11]),
            top(&[-1.0, -1.5], &[11, 12]),
            top(&[-1.5, -2.0], &[12, 10]),
        ]]
    );

    let mut request = grpc_request("five", &[70, 80, 90], false, true);
    request.top_logprobs_num = 5;
    let whole = generate(&client, request)
        .await
        .expect("the worker answers");
    assert_eq!(
        top_of(&whole),
        vec![vec![
            top(&[-0.5, -1.0, -1.5], &[10, 11, 12]),
            top(&[-1.0, -1.5, -2.0], &[11, 12, 10]),
            top(&[-1.5, -2.0, -2.5], &[12, 10, 11]),
        ]]
    );

    let mut request = grpc_request("stream", &[70, 80, 90], true, true);
    request.top_logprobs_num = 2;
    let streamed = generate(&client, request)
        .await
        .expect("the worker answers");
    assert_eq!(
        top_of(&streamed),
        vec![
            vec![top(&[-0.5, -1.0], &[10, 11])],
            vec![top(&[-1.0, -1.5], &[11, 12])],
            vec![top(&[-1.5, -2.0], &[12, 10])],
            vec![
                top(&[-0.5, -1.0], &[10, 11]),
                top(&[-1.0, -1.5], &[11, 12]),
                top(&[-1.5, -2.0], &[12, 10]),
            ],
        ]
    );
    let plain = generate(&client, grpc_request("plain", &[70, 80, 90], false, true))
        .await
        .expect("the worker answers");
    assert_eq!(top_of(&plain), vec![Vec::<ts::TopLogProbs>::new()]);
}

#[tokio::test]
async fn http_reports_top_alternatives_from_the_answers_own_pieces() {
    let dir = tempfile::tempdir().expect("temp dir");
    let prompt = "top alternatives please";
    let script = script_file(
        dir.path(),
        "http-top.jsonl",
        &[json!({
            "input_ids": http::synth_token_ids(prompt),
            "output_ids": [20, 21, 22],
            "output_text": ["Hello", " world", "!"],
            "finish_reason": "stop",
            "logprobs": [-0.5, -1.0, -1.5],
        })],
    )
    .expect("the script file");
    let (base, _worker) = start_http(config(Some(script)))
        .await
        .expect("the worker starts");
    let http = common::http_client();

    let chat: Value = http
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "logprobs": true,
            "top_logprobs": 2,
        }))
        .send()
        .await
        .expect("completion")
        .json()
        .await
        .expect("body json");
    let entry =
        |token: &str, logprob: f64| json!({"token": token, "logprob": logprob, "bytes": null});
    let content = &chat["choices"][0]["logprobs"]["content"];
    assert_eq!(
        content[0]["top_logprobs"],
        json!([entry("Hello", -0.5), entry(" world", -1.0)])
    );
    assert_eq!(
        content[2]["top_logprobs"],
        json!([entry("!", -1.5), entry("Hello", -2.0)]),
        "the last position wraps around the answer"
    );

    let completion: Value = http
        .post(format!("{base}/v1/completions"))
        .json(&json!({"model": MODEL, "prompt": prompt, "logprobs": 2}))
        .send()
        .await
        .expect("completion")
        .json()
        .await
        .expect("body json");
    assert_eq!(
        completion["choices"][0]["logprobs"]["top_logprobs"],
        json!([
            {"Hello": -0.5, " world": -1.0},
            {" world": -1.0, "!": -1.5},
            {"!": -1.5, "Hello": -2.0},
        ])
    );

    let streamed = http
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": true,
            "logprobs": true,
            "top_logprobs": 3,
        }))
        .send()
        .await
        .expect("stream");
    let frames = sse_data(&streamed.text().await.expect("body")).expect("the data frames");
    let second: Value = serde_json::from_str(&frames[2]).expect("a JSON frame");
    assert_eq!(
        second["choices"][0]["logprobs"]["content"][0]["top_logprobs"],
        json!([
            entry(" world", -1.0),
            entry("!", -1.5),
            entry("Hello", -2.0)
        ])
    );
}

#[tokio::test]
async fn zmq_reports_top_alternatives_with_their_ranks() {
    let dir = tempfile::tempdir().expect("temp dir");
    let endpoint = |name: &str| format!("ipc://{}", dir.path().join(name).display());
    let (handshake, input, output) = (
        endpoint("hs.sock"),
        endpoint("in.sock"),
        endpoint("out.sock"),
    );
    let script = script_file(
        dir.path(),
        "zmq-top.jsonl",
        &[json!({
            "input_ids": [44, 55, 66],
            "output_ids": [20, 21],
            "finish_reason": "stop",
            "logprobs": [-0.25, -0.75],
        })],
    )
    .expect("the script file");
    // Rank 9 and prompts of this test's own: the store is process-wide and a rank's entry is keyed
    // by its index, so two live ranks of one index would share it and the second one's start would
    // wipe the first's.
    let rank = 9;
    #[expect(
        clippy::disallowed_methods,
        reason = "serve loops until the test drops its handles"
    )]
    let _engine = tokio::spawn(zmq::serve(
        Arc::new(config(Some(script))),
        handshake.clone(),
        rank,
    ));
    let transport = connect_handshake(&handshake, 1, &input, &output, Duration::from_secs(10))
        .await
        .expect("frontend handshake");
    let client = EngineCoreClient::new(transport);
    let mut stream = client
        .submit(EngineCoreRequest {
            request_id: "top".to_string(),
            prompt_token_ids: Some(vec![44, 55, 66]),
            sampling_params: Some(EngineCoreSamplingParams {
                logprobs: Some(2),
                ..Default::default()
            }),
            ..Default::default()
        })
        .await
        .expect("submit");
    let first = stream
        .next()
        .await
        .expect("a first batch")
        .expect("output ok");
    let logprobs = first
        .new_logprobs
        .as_ref()
        .expect("logprobs were asked for");
    // The engine's `n + 1` columns per position: the sampled token's own,
    // then the ranked ones with the sampled token repeated at rank 1.
    assert_eq!(
        logprobs.positions[0].entries,
        vec![
            TokenLogprob {
                token_id: 20,
                logprob: -0.25,
                rank: 1
            },
            TokenLogprob {
                token_id: 20,
                logprob: -0.25,
                rank: 1
            },
            TokenLogprob {
                token_id: 21,
                logprob: -0.75,
                rank: 2
            },
        ],
        "the sampled token's own column, then the two ranked columns"
    );
    let second = stream
        .next()
        .await
        .expect("a second batch")
        .expect("output ok");
    let logprobs = second
        .new_logprobs
        .as_ref()
        .expect("logprobs ride on every frame");
    assert_eq!(
        logprobs.positions[0].entries,
        vec![
            TokenLogprob {
                token_id: 21,
                logprob: -0.75,
                rank: 1
            },
            TokenLogprob {
                token_id: 21,
                logprob: -0.75,
                rank: 1
            },
            TokenLogprob {
                token_id: 20,
                logprob: -1.25,
                rank: 2
            },
        ],
        "the second token's alternative wraps to the answer's first token"
    );
}

fn at_index(mut frame: ts::GenerateResponse, index: u32) -> ts::GenerateResponse {
    match frame.response.as_mut() {
        Some(GenResp::Chunk(chunk)) => chunk.index = index,
        Some(GenResp::Complete(complete)) => complete.index = index,
        _ => {}
    }
    frame
}

fn complete_at(
    id: &str,
    output_ids: Vec<u32>,
    prompt_tokens: u32,
    index: u32,
) -> ts::GenerateResponse {
    ts::GenerateResponse {
        request_id: id.to_string(),
        response: Some(GenResp::Complete(ts::GenerateComplete {
            completion_tokens: u32::try_from(output_ids.len()).unwrap_or(u32::MAX),
            output_ids,
            finish_reason: "stop".to_string(),
            prompt_tokens,
            cached_tokens: 0,
            output_logprobs: None,
            matched_stop: None,
            index,
            weight_version: None,
            ..Default::default()
        })),
    }
}

fn answers(values: &[Value]) -> anyhow::Result<Vec<script::Scripted>> {
    values
        .iter()
        .map(|value| script::Answer::parse(value).map_err(anyhow::Error::msg))
        .collect()
}

#[tokio::test]
async fn grpc_plays_one_scripted_answer_per_choice_in_order() {
    let (client, worker) = start_grpc(config(None)).await.expect("the worker starts");
    let sampled = |stream: bool| {
        let mut request = grpc_request("choices", &[51, 52, 53], stream, false);
        request.sampling_params = Some(ts::SamplingParams {
            n: 2,
            ..Default::default()
        });
        request
    };

    script::enqueue(
        &worker,
        answers(&[json!({"output_ids": [30, 31]}), json!({"output_ids": [32]})])
            .expect("the scripted answers"),
    )
    .expect("the worker is known");
    let streamed = generate(&client, sampled(true))
        .await
        .expect("the worker answers");
    assert_eq!(
        streamed,
        vec![
            chunk("choices", vec![30], 3, 1, 0, None),
            chunk("choices", vec![31], 3, 2, 0, None),
            complete_at("choices", vec![30, 31], 3, 0),
            at_index(chunk("choices", vec![32], 3, 1, 0, None), 1),
            complete_at("choices", vec![32], 3, 1),
        ]
    );

    script::enqueue(
        &worker,
        answers(&[json!({"output_ids": [40]}), json!({"output_ids": [41, 42]})])
            .expect("the scripted answers"),
    )
    .expect("the worker is known");
    let whole = generate(&client, sampled(false))
        .await
        .expect("the worker answers");
    assert_eq!(
        whole,
        vec![
            complete_at("choices", vec![40], 3, 0),
            complete_at("choices", vec![41, 42], 3, 1),
        ]
    );
}

#[tokio::test]
async fn grpc_fails_a_request_whose_choices_the_script_does_not_cover() {
    let (client, worker) = start_grpc(config(None)).await.expect("the worker starts");
    script::enqueue(
        &worker,
        answers(&[json!({"output_ids": [60]})]).expect("the scripted answers"),
    )
    .expect("the worker is known");
    let mut request = grpc_request("short", &[61, 62, 63], false, false);
    request.sampling_params = Some(ts::SamplingParams {
        n: 3,
        ..Default::default()
    });

    let status = client
        .generate(request)
        .await
        .err()
        .expect("one answer cannot serve three choices");
    assert_eq!(status.code(), tonic::Code::FailedPrecondition);
    assert!(
        status
            .message()
            .contains("n = 3 choices need 3 scripted answers for this prompt, 1 queued"),
        "{}",
        status.message()
    );
    let state = script::status(&worker).expect("the worker is known");
    assert_eq!(state["queued"], 1, "{state}");

    let mut request = grpc_request("many", &[61, 62, 63], false, false);
    request.sampling_params = Some(ts::SamplingParams {
        n: 129,
        ..Default::default()
    });
    let status = client
        .generate(request)
        .await
        .err()
        .expect("129 choices are above the limit");
    assert_eq!(status.code(), tonic::Code::FailedPrecondition);
    assert!(
        status
            .message()
            .contains("n = 129 choices is above the mock's limit of 128 per request"),
        "{}",
        status.message()
    );
    let state = script::status(&worker).expect("the worker is known");
    assert_eq!(state["queued"], 1, "{state}");

    let one = generate(&client, grpc_request("one", &[61, 62, 63], false, false))
        .await
        .expect("the worker answers");
    assert_eq!(one, vec![complete_at("one", vec![60], 3, 0)]);
    let mut request = grpc_request("unscripted", &[61, 62, 63], false, false);
    request.sampling_params = Some(ts::SamplingParams {
        n: 129,
        ..Default::default()
    });
    let canned = generate(&client, request)
        .await
        .expect("the worker answers");
    assert!(!canned.is_empty(), "the worker's other mode answered");
    let state = script::status(&worker).expect("the worker is known");
    assert_eq!(state["queued"], 0, "{state}");
}

#[tokio::test]
async fn http_fails_a_request_whose_choices_the_script_does_not_cover_without_a_retry() {
    let (base, worker) = start_http(config(None)).await.expect("the worker starts");
    let http = common::http_client();
    let deadline = Instant::now() + Duration::from_secs(5);
    while script::status(&worker).is_none() {
        assert!(
            Instant::now() < deadline,
            "the HTTP worker did not register"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    script::enqueue(
        &worker,
        answers(&[json!({"output_text": "one"})]).expect("the scripted answers"),
    )
    .expect("the worker is known");

    let response = http
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "pick two of one"}],
            "n": 2,
        }))
        .send()
        .await
        .expect("response");
    // 412, which the gateway does not retry: a retry would find the queue
    // empty and read a canned choice instead of this reason.
    assert_eq!(response.status(), reqwest::StatusCode::PRECONDITION_FAILED);
    let body = response.text().await.expect("the reason");
    assert!(
        body.contains("n = 2 choices need 2 scripted answers for this prompt, 1 queued"),
        "{body}"
    );
    let state = script::status(&worker).expect("the worker is known");
    assert_eq!(state["queued"], 1, "{state}");
}

#[tokio::test]
async fn http_plays_one_scripted_answer_per_choice() {
    let (base, worker) = start_http(config(None)).await.expect("the worker starts");
    let http = common::http_client();
    let deadline = Instant::now() + Duration::from_secs(5);
    while script::status(&worker).is_none() {
        assert!(
            Instant::now() < deadline,
            "the HTTP worker did not register"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let ask = |stream: bool| {
        json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "pick two"}],
            "n": 2,
            "stream": stream,
            "stream_options": {"include_usage": true},
        })
    };

    script::enqueue(
        &worker,
        answers(&[
            json!({"output_text": "one"}),
            json!({"output_text": ["two", " more"]}),
        ])
        .expect("the scripted answers"),
    )
    .expect("the worker is known");
    let whole: Value = http
        .post(format!("{base}/v1/chat/completions"))
        .json(&ask(false))
        .send()
        .await
        .expect("response")
        .json()
        .await
        .expect("a JSON body");
    assert_eq!(whole["choices"][0]["index"], 0, "{whole}");
    assert_eq!(whole["choices"][0]["message"]["content"], "one", "{whole}");
    assert_eq!(whole["choices"][1]["index"], 1, "{whole}");
    assert_eq!(
        whole["choices"][1]["message"]["content"], "two more",
        "{whole}"
    );
    assert_eq!(
        whole["choices"].as_array().map(Vec::len),
        Some(2),
        "{whole}"
    );
    assert_eq!(whole["usage"]["completion_tokens"], 3, "{whole}");

    script::enqueue(
        &worker,
        answers(&[
            json!({"output_text": "one"}),
            json!({"output_text": ["two", " more"]}),
        ])
        .expect("the scripted answers"),
    )
    .expect("the worker is known");
    let body = http
        .post(format!("{base}/v1/chat/completions"))
        .json(&ask(true))
        .send()
        .await
        .expect("response")
        .text()
        .await
        .expect("the stream");
    let frames: Vec<Value> = sse_data(&body)
        .expect("the data frames")
        .iter()
        .filter(|data| data.as_str() != "[DONE]")
        .map(|data| serde_json::from_str(data).expect("a JSON frame"))
        .collect();
    let choice_frames: Vec<(u64, String, Option<String>)> = frames
        .iter()
        .filter_map(|frame| frame["choices"].get(0))
        .map(|choice| {
            (
                choice["index"].as_u64().expect("an index"),
                choice["delta"]["content"]
                    .as_str()
                    .unwrap_or("")
                    .to_string(),
                choice["finish_reason"].as_str().map(str::to_string),
            )
        })
        .collect();
    assert_eq!(
        choice_frames,
        vec![
            (0, String::new(), None),
            (1, String::new(), None),
            (0, "one".to_string(), None),
            (0, String::new(), Some("stop".to_string())),
            (1, "two".to_string(), None),
            (1, " more".to_string(), None),
            (1, String::new(), Some("stop".to_string())),
        ],
        "{body}"
    );
    assert_eq!(frames[0]["choices"][0]["delta"]["role"], "assistant");
    assert_eq!(frames[1]["choices"][0]["delta"]["role"], "assistant");
    assert!(frames[2..].iter().all(|frame| {
        frame["choices"]
            .get(0)
            .and_then(|c| c["delta"].get("role"))
            .is_none()
    }));
    let usage = frames
        .iter()
        .find(|frame| !frame["usage"].is_null())
        .expect("the usage chunk");
    assert_eq!(usage["usage"]["completion_tokens"], 3, "{body}");
    assert_eq!(usage["choices"], json!([]), "{body}");
}

async fn post_http(url: String, body: &Value) -> anyhow::Result<reqwest::Response> {
    common::http_client()
        .post(url)
        .json(body)
        .send()
        .await
        .context("post")
}

async fn post_json(url: String, body: &Value) -> anyhow::Result<Value> {
    post_http(url, body).await?.json().await.context("json")
}

fn enqueue_specs(worker: &str, specs: &[Value]) -> anyhow::Result<()> {
    script::enqueue(worker, answers(specs)?).context("known worker")?;
    Ok(())
}

#[tokio::test]
async fn http_generate_plays_one_scripted_answer_per_sampling_params_n() -> anyhow::Result<()> {
    let (base, worker) = start_http(config(None)).await?;
    let specs = [
        json!({"output_text": "one"}),
        json!({"output_text": ["two", " more"]}),
    ];
    let ask = |stream: bool| {
        json!({
            "text": "pick two",
            "sampling_params": {"n": 2},
            "stream": stream,
            "stream_options": {"include_usage": true},
        })
    };

    enqueue_specs(&worker, &specs)?;
    let whole = post_json(format!("{base}/generate"), &ask(false)).await?;
    let items = whole.as_array().context("array of two choices")?;
    assert_eq!(items.len(), 2, "{whole}");
    assert_eq!(items[0]["text"], "one", "{whole}");
    assert_eq!(items[0]["output_ids"], json!([]), "{whole}");
    assert_eq!(items[0]["meta_info"]["prompt_tokens"], 2, "{whole}");
    assert_eq!(items[0]["meta_info"]["completion_tokens"], 1, "{whole}");
    assert_eq!(
        items[0]["meta_info"]["finish_reason"],
        json!({"type": "stop"}),
        "{whole}"
    );
    assert!(items[0].get("index").is_none(), "{whole}");
    assert_eq!(items[1]["text"], "two more", "{whole}");
    assert_eq!(items[1]["output_ids"], json!([]), "{whole}");
    assert_eq!(items[1]["meta_info"]["prompt_tokens"], 2, "{whole}");
    assert_eq!(items[1]["meta_info"]["completion_tokens"], 2, "{whole}");
    assert_eq!(
        items[1]["meta_info"]["finish_reason"],
        json!({"type": "stop"}),
        "{whole}"
    );
    assert!(items[1].get("index").is_none(), "{whole}");
    assert_eq!(items[0]["meta_info"]["id"], items[1]["meta_info"]["id"]);
    assert_eq!(script::status(&worker).context("known")?["hits"], 2);

    enqueue_specs(&worker, &specs)?;
    let body = post_http(format!("{base}/generate"), &ask(true))
        .await?
        .text()
        .await?;
    let data = sse_data(&body)?;
    let (last, rest) = data.split_last().context("events")?;
    assert_eq!(last, "[DONE]", "{body}");
    let frames: Vec<Value> = rest
        .iter()
        .map(|d| serde_json::from_str(d).context("json frame"))
        .collect::<anyhow::Result<_>>()?;
    let got: Vec<(u64, &str, &Value, u64)> = frames
        .iter()
        .map(|f| {
            Ok((
                f["index"].as_u64().context("index")?,
                f["text"].as_str().context("text")?,
                &f["meta_info"]["finish_reason"],
                f["meta_info"]["completion_tokens"]
                    .as_u64()
                    .context("completion_tokens")?,
            ))
        })
        .collect::<anyhow::Result<_>>()?;
    let stop = json!({"type": "stop"});
    assert_eq!(
        got,
        vec![
            (0, "one", &Value::Null, 1),
            (0, "one", &stop, 1),
            (1, "two", &Value::Null, 1),
            (1, "two more", &Value::Null, 2),
            (1, "two more", &stop, 2),
        ],
        "{body}"
    );
    let id0 = frames[0]["meta_info"]["id"].as_str().context("id")?;
    let base_id = id0.strip_suffix("-0").context("choice 0 suffix")?;
    let id1 = format!("{base_id}-1");
    assert!(frames[..2].iter().all(|f| f["meta_info"]["id"] == id0));
    assert!(frames[2..].iter().all(|f| f["meta_info"]["id"] == id1));
    assert!(frames.iter().all(|f| f["meta_info"]["prompt_tokens"] == 2
        && f.get("usage").is_none()
        && f.get("choices").is_none()));
    assert_eq!(script::status(&worker).context("known")?["hits"], 4);
    Ok(())
}

#[tokio::test]
async fn http_generate_refuses_a_nested_n_the_script_does_not_cover() -> anyhow::Result<()> {
    let (base, worker) = start_http(config(None)).await?;
    enqueue_specs(&worker, &[json!({"output_text": "one"})])?;
    let response = post_http(
        format!("{base}/generate"),
        &json!({"text": "pick two of one", "sampling_params": {"n": 2}}),
    )
    .await?;
    assert_eq!(response.status(), reqwest::StatusCode::PRECONDITION_FAILED);
    let body = response.text().await?;
    assert!(
        body.contains("n = 2 choices need 2 scripted answers for this prompt, 1 queued"),
        "{body}"
    );
    assert_eq!(script::status(&worker).context("known")?["queued"], 1);
    Ok(())
}

#[tokio::test]
async fn http_generate_ignores_top_level_n_beside_sampling_params_n() -> anyhow::Result<()> {
    let (base, worker) = start_http(config(None)).await?;
    let specs = [json!({"output_text": "one"}), json!({"output_text": "two"})];
    for (top, nested, want, left) in [(1, 2, 2, 0), (2, 1, 1, 1)] {
        enqueue_specs(&worker, &specs)?;
        let body = post_json(
            format!("{base}/generate"),
            &json!({"text": "nested wins", "n": top, "sampling_params": {"n": nested}}),
        )
        .await?;
        if want == 1 {
            assert!(body.is_object(), "{body}");
            assert_eq!(body["text"], "one", "{body}");
        } else {
            assert_eq!(body.as_array().map(Vec::len), Some(want), "{body}");
            assert_eq!(body[0]["text"], "one", "{body}");
            assert_eq!(body[1]["text"], "two", "{body}");
        }
        assert_eq!(script::status(&worker).context("known")?["queued"], left);
    }
    Ok(())
}

async fn http_admin_ready(http: &reqwest::Client, http_port: u16, admin_port: u16) -> bool {
    let h = http
        .get(format!("http://127.0.0.1:{http_port}/health"))
        .send()
        .await;
    let a = http
        .get(format!(
            "http://127.0.0.1:{admin_port}/admin/script/http:{http_port}"
        ))
        .send()
        .await;
    matches!((h, a), (Ok(hr), Ok(ar)) if hr.status().is_success() && ar.status().is_success())
}

#[tokio::test]
async fn http_generate_batch_refusal_follows_live_script_sources() -> anyhow::Result<()> {
    let http = common::http_client();
    let (_child, [http_port, admin_port], ()) = common::start_mock_on_ports_async(
        env!("CARGO_BIN_EXE_mock-worker"),
        common::MAX_BIND_ATTEMPTS,
        Duration::from_secs(10),
        common::free_ports,
        |&[h, a]| {
            [
                "--http-base-port",
                &h.to_string(),
                "--http-count",
                "1",
                "--grpc-count",
                "0",
                "--admin-port",
                &a.to_string(),
                "--model",
                MODEL,
            ]
            .into_iter()
            .map(str::to_string)
            .collect()
        },
        |&[h, a]| {
            let http = http.clone();
            async move { http_admin_ready(&http, h, a).await.then_some(()) }
        },
    )
    .await
    .context("mock-worker did not become ready")?;

    let base = format!("http://127.0.0.1:{http_port}");
    let worker = format!("http:{http_port}");
    let admin = |scope: &str| format!("http://127.0.0.1:{admin_port}/admin/script/{scope}");

    let batch = json!({"input_ids": [[1, 2], [3, 4]]});
    let status_of = |scope: String| {
        let http = &http;
        let url = admin(&scope);
        async move {
            let resp = http.get(url).send().await.context("get script status")?;
            anyhow::ensure!(resp.status().is_success(), "status: {}", resp.status());
            resp.json::<Value>().await.context("status json")
        }
    };
    let assert_canned_batch = |want_misses: u64| {
        let http = &http;
        let url = format!("{base}/generate");
        let batch = &batch;
        let worker = worker.clone();
        async move {
            let resp = http.post(url).json(batch).send().await.context("post")?;
            assert_eq!(resp.status(), 200);
            let body: Value = resp.json().await.context("json")?;
            assert_eq!(body["text"], "mock", "{body}");
            let st = status_of(worker).await?;
            assert_eq!(st["misses"], want_misses, "{st}");
            anyhow::Ok(())
        }
    };
    let assert_refused_batch = |scope: &str, field: &str, want_misses: u64| {
        let http = &http;
        let url = format!("{base}/generate");
        let batch = &batch;
        let scope = scope.to_string();
        let worker = worker.clone();
        let field = field.to_string();
        async move {
            let resp = http.post(url).json(batch).send().await.context("post")?;
            assert_eq!(resp.status(), 412, "scope={scope} field={field}");
            let why = resp.text().await.context("text")?;
            assert!(why.contains("batch") && why.contains("flat list"), "{why}");
            let scope_st = status_of(scope).await?;
            assert_eq!(scope_st[&field], 1, "source stays intact: {scope_st}");
            let worker_st = status_of(worker).await?;
            assert_eq!(worker_st["misses"], want_misses, "{worker_st}");
            anyhow::Ok(())
        }
    };

    assert_canned_batch(0).await?;

    let empty = http.post(admin(&worker)).json(&json!([])).send().await?;
    assert_eq!(empty.status(), 200);
    assert_canned_batch(1).await?;

    http.post(admin(&worker))
        .json(&json!([{"output_text": "own"}]))
        .send()
        .await?;
    assert_refused_batch(&worker, "queued", 1).await?;
    let hit = post_json(format!("{base}/generate"), &json!({"text": "go"})).await?;
    assert_eq!(hit["text"], "own", "{hit}");
    assert_canned_batch(2).await?;

    http.post(admin(&worker))
        .json(&json!([{"output_text": "cleared"}]))
        .send()
        .await?;
    assert_refused_batch(&worker, "queued", 2).await?;
    http.delete(admin(&worker)).send().await?;
    assert_canned_batch(3).await?;

    http.post(admin("all"))
        .json(&json!([{"output_text": "shared"}]))
        .send()
        .await?;
    assert_refused_batch("all", "queued", 3).await?;
    http.delete(admin("all")).send().await?;
    assert_canned_batch(4).await?;

    http.post(admin(&worker))
        .json(&json!([{"prompt_contains": "apricot", "output_text": "m"}]))
        .send()
        .await?;
    assert_refused_batch(&worker, "marked", 4).await?;
    http.delete(admin(&worker)).send().await?;
    assert_canned_batch(5).await?;

    http.post(admin("all"))
        .json(&json!([{"prompt_contains": "bramble", "output_text": "sm"}]))
        .send()
        .await?;
    assert_refused_batch("all", "marked", 5).await?;
    http.delete(admin("all")).send().await?;
    assert_canned_batch(6).await?;

    http.post(admin(&worker))
        .json(&json!([{"input_ids": [9, 9], "output_text": "keyed"}]))
        .send()
        .await?;
    assert_refused_batch(&worker, "keyed", 6).await?;
    let keyed = post_json(format!("{base}/generate"), &json!({"input_ids": [9, 9]})).await?;
    assert_eq!(keyed["text"], "keyed", "{keyed}");
    Ok(())
}

#[tokio::test]
async fn http_generate_batch_ignores_grpc_only_recording() -> anyhow::Result<()> {
    let dir = tempfile::tempdir().context("temp dir")?;
    let asked = json!({
        "stream": false,
        "max_new_tokens": null,
        "n": 0,
        "temperature": null,
        "top_p": null,
        "top_k": null,
        "seed": null,
        "stop": [],
        "stop_token_ids": [],
        "logprobs": null,
        "media": 0,
        "media_ids": [],
        "constraint": null,
    });
    let record = script_file(
        dir.path(),
        "recorded.jsonl",
        &[json!({
            "input_ids": [5, 6, 7],
            "output_ids": [41, 42],
            "finish_reason": "stop",
            "recorded": {"asked": asked},
        })],
    )?;

    let http = common::http_client();
    let record_arg = record.to_string_lossy().into_owned();
    let (_child, [http_port, grpc_port, admin_port], client) = common::start_mock_on_ports_async(
        env!("CARGO_BIN_EXE_mock-worker"),
        common::MAX_BIND_ATTEMPTS,
        Duration::from_secs(10),
        common::free_ports,
        |&[h, g, a]| {
            [
                "--http-base-port",
                &h.to_string(),
                "--http-count",
                "1",
                "--grpc-base-port",
                &g.to_string(),
                "--grpc-count",
                "1",
                "--admin-port",
                &a.to_string(),
                "--model",
                MODEL,
                "--script",
                &record_arg,
            ]
            .into_iter()
            .map(str::to_string)
            .collect()
        },
        |&[h, g, a]| {
            let http = http.clone();
            async move {
                if http_admin_ready(&http, h, a).await {
                    TokenSpeedSchedulerClient::connect(&format!("http://127.0.0.1:{g}"))
                        .await
                        .ok()
                } else {
                    None
                }
            }
        },
    )
    .await
    .context("mock-worker did not become ready")?;

    let base = format!("http://127.0.0.1:{http_port}");
    let http_worker = format!("http:{http_port}");
    let grpc_worker = format!("grpc:{grpc_port}");
    let admin = |scope: &str| format!("http://127.0.0.1:{admin_port}/admin/script/{scope}");

    let resp = http
        .post(format!("{base}/generate"))
        .json(&json!({"input_ids": [[1, 2], [3, 4]]}))
        .send()
        .await
        .context("post batch")?;
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.context("canned json")?;
    assert_eq!(body["text"], "mock", "{body}");
    let http_st: Value = http.get(admin(&http_worker)).send().await?.json().await?;
    assert_eq!(
        (&http_st["misses"], &http_st["keyed"]),
        (&json!(1), &json!(1)),
        "{http_st}"
    );

    let frames = generate(&client, grpc_request("rec", &[5, 6, 7], false, false))
        .await
        .context("grpc recorded call")?;
    assert!(
        matches!(
            frames.last().and_then(|f| f.response.as_ref()),
            Some(GenResp::Complete(c)) if c.output_ids == vec![41, 42]
        ),
        "recorded line stays available for gRPC: {frames:?}"
    );
    let grpc_st: Value = http.get(admin(&grpc_worker)).send().await?.json().await?;
    assert_eq!(
        (&grpc_st["hits"], &grpc_st["misses"]),
        (&json!(1), &json!(0)),
        "{grpc_st}"
    );
    Ok(())
}

#[tokio::test]
async fn http_completions_ignores_sampling_params_n() -> anyhow::Result<()> {
    let (base, worker) = start_http(config(None)).await?;
    enqueue_specs(
        &worker,
        &[json!({"output_text": "one"}), json!({"output_text": "two"})],
    )?;
    let body = post_json(
        format!("{base}/v1/completions"),
        &json!({"model": MODEL, "prompt": "pick two", "sampling_params": {"n": 2}}),
    )
    .await?;
    assert_eq!(body["choices"].as_array().map(Vec::len), Some(1), "{body}");
    assert_eq!(body["choices"][0]["text"], "one", "{body}");
    let status = script::status(&worker).context("known")?;
    assert_eq!(status["hits"], 1, "{status}");
    assert_eq!(status["queued"], 1, "{status}");
    Ok(())
}

#[tokio::test]
async fn grpc_serves_an_answer_filed_under_a_text_to_the_prompt_that_holds_it() {
    let dir = tempfile::tempdir().expect("temp dir");
    std::fs::write(
        dir.path().join("tokenizer.json"),
        r#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"[UNK]":0,"say":1,"apricot":2,"bramble":3},"unk_token":"[UNK]"},"pre_tokenizer":{"type":"Whitespace"}}"#,
    )
    .expect("write the tokenizer");
    let cfg = Config {
        tokenizer_path: dir.path().display().to_string(),
        ..config(None)
    };
    let (client, worker) = start_grpc(cfg).await.expect("the worker starts");
    let state = script::enqueue(
        &worker,
        answers(&[
            json!({"prompt_contains": "apricot", "output_ids": [20]}),
            json!({"prompt_contains": "bramble", "output_ids": [30]}),
        ])
        .expect("the scripted answers"),
    )
    .expect("a started worker");
    assert_eq!(state["queued"], 0, "{state}");
    assert_eq!(state["marked"], 2, "{state}");

    let output =
        |frames: Vec<ts::GenerateResponse>| match frames.last().and_then(|f| f.response.as_ref()) {
            Some(GenResp::Complete(complete)) => complete.output_ids.clone(),
            other => panic!("a Complete at the end, not {other:?}"),
        };
    assert_eq!(
        output(
            generate(&client, grpc_request("b", &[1, 3], false, false))
                .await
                .expect("the worker answers")
        ),
        vec![30]
    );
    assert_eq!(
        output(
            generate(&client, grpc_request("a", &[1, 2], false, false))
                .await
                .expect("the worker answers")
        ),
        vec![20]
    );
    assert_eq!(
        output(
            generate(&client, grpc_request("n", &[1, 1], false, false))
                .await
                .expect("the worker answers")
        ),
        vec![100, 101, 102]
    );
    let state = script::status(&worker).expect("a started worker");
    assert_eq!(
        state["marked"], 0,
        "each filed answer was served once: {state}"
    );
    assert_eq!(
        state["hits"], 2,
        "the two prompts that hold a filed text, not the miss: {state}"
    );
    assert_eq!(state["misses"], 1, "{state}");
}

#[tokio::test]
async fn http_serves_an_answer_filed_under_a_text_by_the_requests_own_text() {
    let (base, worker) = start_http(config(None)).await.expect("the worker starts");
    script::enqueue(
        &worker,
        answers(&[json!({"prompt_contains": "apricot", "output_text": "apricot it is"})])
            .expect("the scripted answers"),
    )
    .expect("a started worker");
    let http = common::http_client();
    let ask = |content: &str| {
        http.post(format!("{base}/v1/chat/completions"))
            .json(&json!({
                "model": MODEL,
                "messages": [{"role": "user", "content": content}],
            }))
    };

    let body: Value = ask("Repeat exactly this one word: apricot")
        .send()
        .await
        .expect("chat")
        .json()
        .await
        .expect("json");
    assert_eq!(
        body["choices"][0]["message"]["content"], "apricot it is",
        "{body}"
    );
    let state = script::status(&worker).expect("a started worker");
    assert_eq!(state["marked"], 0, "served once: {state}");
    assert_eq!(state["hits"], 1, "{state}");

    let body: Value = ask("Repeat exactly this one word: apricot")
        .send()
        .await
        .expect("chat")
        .json()
        .await
        .expect("json");
    assert_ne!(
        body["choices"][0]["message"]["content"], "apricot it is",
        "{body}"
    );
    assert_eq!(
        script::status(&worker).expect("a started worker")["misses"],
        1
    );
}

#[tokio::test]
async fn grpc_reads_the_rendered_prompt_beside_the_ids_and_fails_a_prompt_it_cannot_read() {
    let (client, worker) = start_grpc(config(None)).await.expect("the worker starts");
    script::enqueue(
        &worker,
        answers(&[json!({"prompt_contains": "apricot", "output_ids": [20]})])
            .expect("the scripted answers"),
    )
    .expect("a started worker");
    let mut rendered = grpc_request("r", &[1, 2], false, false);
    rendered
        .tokenized
        .as_mut()
        .expect("tokenized input")
        .original_text = "say apricot".to_string();
    let frames = generate(&client, rendered)
        .await
        .expect("the worker answers");
    match frames.last().and_then(|f| f.response.as_ref()) {
        Some(GenResp::Complete(complete)) => assert_eq!(complete.output_ids, vec![20]),
        other => panic!("a Complete at the end, not {other:?}"),
    }

    script::enqueue(
        &worker,
        answers(&[json!({"prompt_contains": "bramble", "output_ids": [30]})])
            .expect("the scripted answers"),
    )
    .expect("a started worker");
    let refused = client
        .generate(grpc_request("n", &[1, 3], false, false))
        .await
        .err()
        .expect("a failed request, not a stream");
    assert_eq!(
        refused.code(),
        tonic::Code::FailedPrecondition,
        "{refused:?}"
    );
    assert!(refused.message().contains("cannot be read"), "{refused:?}");
    let state = script::status(&worker).expect("a started worker");
    assert_eq!(state["marked"], 1, "the filed answer stays: {state}");
    assert_eq!(state["hits"], 1, "{state}");
}

#[tokio::test]
async fn grpc_holds_a_stalled_answer_and_its_status_before_the_call_answers() {
    let stall = Duration::from_millis(300);
    let (client, worker) = start_grpc(config(None)).await.expect("the worker starts");
    let stalled = answers(&[
        json!({"output_ids": [1, 2], "stall_ms": 300}),
        json!({"output_text": "", "stall_ms": 300,
               "status": {"code": 14, "message": "held and failed"}}),
        json!({"output_ids": [3], "stall_ms": 300}),
    ])
    .expect("the stalled answers");
    script::enqueue(&worker, stalled).expect("a started worker");

    let started = Instant::now();
    let mut stream = client
        .generate(grpc_request("held", &[9101], true, false))
        .await
        .expect("the call answers behind the hold");
    let head = started.elapsed();
    assert!(head >= stall, "the head of the call came after {head:?}");
    let mut ids = Vec::new();
    while let Some(frame) = stream.next().await {
        if let Some(GenResp::Chunk(chunk)) = frame.expect("a response frame").response {
            ids.extend(chunk.token_ids);
        }
    }
    stream.mark_completed();
    assert_eq!(ids, vec![1, 2]);

    let started = Instant::now();
    let refused = client
        .generate(grpc_request("held-and-failed", &[9102], true, false))
        .await
        .err()
        .expect("a failed request, not a stream");
    let waited = started.elapsed();
    assert!(refused.message().contains("held and failed"), "{refused:?}");
    assert!(waited >= stall, "the status came after {waited:?}");

    let left = tokio::time::timeout(
        Duration::from_millis(100),
        client.generate(grpc_request("left", &[9103], true, false)),
    )
    .await;
    assert!(left.is_err(), "a call held 300 ms answered inside 100 ms");
}

async fn stalled_worker(wire: SchedulerWire) -> anyhow::Result<String> {
    let cfg = Config {
        grpc_wire: wire,
        ..config(None)
    };
    let (_, worker) = start_grpc(cfg).await?;
    let stalled = answers(&[
        json!({"output_ids": [1, 2], "stall_ms": 300}),
        json!({"output_text": "", "stall_ms": 300,
               "status": {"code": 14, "message": "held and failed"}}),
        json!({"output_ids": [3], "stall_ms": 300}),
    ])?;
    script::enqueue(&worker, stalled).context("a started worker")?;
    Ok(format!(
        "http://127.0.0.1:{}",
        worker.trim_start_matches("grpc:")
    ))
}

#[tokio::test]
async fn the_vllm_wire_holds_a_stalled_answer_and_its_status() {
    let stall = Duration::from_millis(300);
    let address = stalled_worker(SchedulerWire::Vllm)
        .await
        .expect("the stalled worker");
    let client = VllmEngineClient::connect(&address)
        .await
        .expect("connect to the worker");
    let request = |id: &str, prompt: u32| vllm::GenerateRequest {
        request_id: id.to_string(),
        input: Some(vllm::generate_request::Input::Tokenized(
            vllm::TokenizedInput {
                input_ids: vec![prompt],
                original_text: String::new(),
            },
        )),
        stream: true,
        ..Default::default()
    };

    let started = Instant::now();
    let mut stream = client
        .generate(request("held", 9111))
        .await
        .expect("the call answers behind the hold");
    let head = started.elapsed();
    assert!(head >= stall, "the head of the call came after {head:?}");
    let mut ids = Vec::new();
    while let Some(frame) = stream.next().await {
        if let Some(vllm::generate_response::Response::Chunk(chunk)) =
            frame.expect("a response frame").response
        {
            ids.extend(chunk.token_ids);
        }
    }
    stream.mark_completed();
    assert_eq!(ids, vec![1, 2]);

    let started = Instant::now();
    let refused = client
        .generate(request("held-and-failed", 9112))
        .await
        .err()
        .expect("a failed request, not a stream");
    let waited = started.elapsed();
    assert!(refused.message().contains("held and failed"), "{refused:?}");
    assert!(waited >= stall, "the status came after {waited:?}");

    let left = tokio::time::timeout(
        Duration::from_millis(100),
        client.generate(request("left", 9113)),
    )
    .await;
    assert!(left.is_err(), "a call held 300 ms answered inside 100 ms");
}

#[tokio::test]
async fn the_sglang_wire_holds_a_stalled_answer_and_its_status() {
    let stall = Duration::from_millis(300);
    let address = stalled_worker(SchedulerWire::Sglang)
        .await
        .expect("the stalled worker");
    let client = SglangSchedulerClient::connect(&address)
        .await
        .expect("connect to the worker");
    let request = |id: &str, prompt: u32| sg::GenerateRequest {
        request_id: id.to_string(),
        tokenized: Some(sg::TokenizedInput {
            input_ids: vec![prompt],
            original_text: String::new(),
        }),
        sampling_params: Some(sg::SamplingParams::default()),
        stream: true,
        ..Default::default()
    };

    let started = Instant::now();
    let mut stream = client
        .generate(request("held", 9121))
        .await
        .expect("the call answers behind the hold");
    let head = started.elapsed();
    assert!(head >= stall, "the head of the call came after {head:?}");
    let mut ids = Vec::new();
    while let Some(frame) = stream.next().await {
        if let Some(sg::generate_response::Response::Chunk(chunk)) =
            frame.expect("a response frame").response
        {
            ids.extend(chunk.token_ids);
        }
    }
    stream.mark_completed();
    assert_eq!(ids, vec![1, 2]);

    let started = Instant::now();
    let refused = client
        .generate(request("held-and-failed", 9122))
        .await
        .err()
        .expect("a failed request, not a stream");
    let waited = started.elapsed();
    assert!(refused.message().contains("held and failed"), "{refused:?}");
    assert!(waited >= stall, "the status came after {waited:?}");

    let left = tokio::time::timeout(
        Duration::from_millis(100),
        client.generate(request("left", 9123)),
    )
    .await;
    assert!(left.is_err(), "a call held 300 ms answered inside 100 ms");
}

/// The pause runs from the worker's send of the first frame, so the gap a client sees may fall
/// short of it by that frame's way.
#[tokio::test]
async fn grpc_goes_silent_between_two_scripted_frames() {
    let (client, worker) = start_grpc(config(None)).await.expect("the worker starts");
    let silent =
        answers(&[json!({"output_ids": [1, 2, 3, 4, 5], "chunks": [2, 3], "delay_ms": 300})])
            .expect("the answer");
    script::enqueue(&worker, silent).expect("a started worker");
    let mut stream = client
        .generate(grpc_request("silent", &[9105], true, false))
        .await
        .expect("generate");
    let ids = |frame: ts::GenerateResponse| match frame.response {
        Some(GenResp::Chunk(chunk)) => chunk.token_ids,
        _ => Vec::new(),
    };
    let first = stream
        .next()
        .await
        .expect("a first frame")
        .expect("a response frame");
    let at_first = Instant::now();
    let second = stream
        .next()
        .await
        .expect("a second frame")
        .expect("a response frame");
    let silence = at_first.elapsed();
    assert_eq!(ids(*first), vec![1, 2]);
    assert_eq!(ids(*second), vec![3, 4, 5]);
    assert!(
        silence >= Duration::from_millis(200),
        "the second frame came {silence:?} behind the first"
    );
    while stream.next().await.is_some() {}
    stream.mark_completed();
}

#[tokio::test]
async fn http_holds_a_stalled_answer_before_the_response() {
    let stall = Duration::from_millis(300);
    let (base, worker) = start_http(config(None)).await.expect("the worker starts");
    let line = json!({"output_ids": [20, 21], "output_text": ["Hello", " world"], "stall_ms": 300});
    let stalled = answers(&[line.clone(), line.clone(), line]).expect("the stalled answers");
    script::enqueue(&worker, stalled).expect("a started worker");
    let http = common::http_client();
    let turn = json!([{"role": "user", "content": "hold on"}]);
    for (route, body) in [
        (
            "/v1/chat/completions",
            json!({"model": MODEL, "messages": turn, "stream": true}),
        ),
        (
            "/v1/chat/completions",
            json!({"model": MODEL, "messages": turn, "stream": false}),
        ),
        (
            "/v1/messages",
            json!({"model": MODEL, "max_tokens": 4, "messages": turn}),
        ),
    ] {
        let started = Instant::now();
        let response = http
            .post(format!("{base}{route}"))
            .json(&body)
            .send()
            .await
            .expect("the response");
        let head = started.elapsed();
        assert_eq!(response.status(), 200, "{route}");
        assert!(head >= stall, "the head of {route} came after {head:?}");
        let text = response.text().await.expect("the body");
        assert!(text.contains("Hello"), "{route}: {text}");
    }
}

#[tokio::test]
async fn zmq_holds_a_stalled_answer_before_its_first_batch() {
    let dir = tempfile::tempdir().expect("temp dir");
    let endpoint = |name: &str| format!("ipc://{}", dir.path().join(name).display());
    let (handshake, input, output) = (
        endpoint("hs.sock"),
        endpoint("in.sock"),
        endpoint("out.sock"),
    );
    let rank = 10;
    #[expect(
        clippy::disallowed_methods,
        reason = "serve loops until the test drops its handles"
    )]
    let _engine = tokio::spawn(zmq::serve(Arc::new(config(None)), handshake.clone(), rank));
    let transport = connect_handshake(&handshake, 1, &input, &output, Duration::from_secs(10))
        .await
        .expect("frontend handshake");
    let client = EngineCoreClient::new(transport);
    let stalled =
        answers(&[json!({"output_ids": [20, 21], "stall_ms": 300})]).expect("the stalled answer");
    script::enqueue(&format!("zmq:{rank}"), stalled).expect("a started rank");

    let started = Instant::now();
    let mut stream = client
        .submit(EngineCoreRequest {
            request_id: "stalled".to_string(),
            prompt_token_ids: Some(vec![9111, 9112]),
            sampling_params: Some(EngineCoreSamplingParams::default()),
            ..Default::default()
        })
        .await
        .expect("submit");
    let first = stream
        .next()
        .await
        .expect("a first batch")
        .expect("output ok");
    let waited = started.elapsed();
    assert_eq!(first.new_token_ids, vec![20]);
    assert!(
        waited >= Duration::from_millis(300),
        "the first batch came after {waited:?}"
    );
}

#[tokio::test]
async fn zmq_script_admin_delivers_error_cause_and_http_and_grpc_ignore_it() {
    let dir = tempfile::tempdir().expect("temp dir");
    let endpoint = |name: &str| format!("ipc://{}", dir.path().join(name).display());
    let (handshake, input, output) = (
        endpoint("hs.sock"),
        endpoint("in.sock"),
        endpoint("out.sock"),
    );
    let rank = 4_805u32;
    let cfg = Arc::new(config(None));

    let admin_listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind admin");
    let admin_port = admin_listener.local_addr().expect("admin addr").port();
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    #[expect(
        clippy::disallowed_methods,
        reason = "stopped and joined before returning"
    )]
    let admin_task = tokio::spawn(admin::serve_with_listener_until(
        cfg.clone(),
        admin_listener,
        async move {
            let _ = stop_rx.await;
        },
    ));

    #[expect(
        clippy::disallowed_methods,
        reason = "serve loops until the test drops its handles"
    )]
    let _engine = tokio::spawn(zmq::serve(cfg.clone(), handshake.clone(), rank));
    let transport = connect_handshake(&handshake, 1, &input, &output, Duration::from_secs(10))
        .await
        .expect("frontend handshake");
    let client = EngineCoreClient::new(transport);
    let (http_base, http_name) = start_http(config(None)).await.expect("start http");
    let (grpc_client, grpc_name) = start_grpc(config(None)).await.expect("start grpc");

    let http_client = common::http_client();
    let zmq_script_url = format!("http://127.0.0.1:{admin_port}/admin/script/zmq:{rank}");

    // Invalid `"error"` is rejected with 400 and leaves nothing queued.
    let bad = http_client
        .post(&zmq_script_url)
        .json(&json!({"error": {"code": ""}}))
        .send()
        .await
        .expect("post bad");
    assert_eq!(bad.status(), 400);
    assert_eq!(
        bad.text().await.expect("bad body"),
        "answer 0: error.code: must not be empty"
    );
    let status: Value = http_client
        .get(&zmq_script_url)
        .send()
        .await
        .expect("get status")
        .error_for_status()
        .expect("200")
        .json()
        .await
        .expect("json");
    assert_eq!(status["queued"], 0);

    // Valid error-only scripted answer delivers the exact RequestError over ZMQ.
    http_client
        .post(&zmq_script_url)
        .json(&json!({
            "error": {
                "code": "validation_error",
                "message": "admin scripted",
                "retryable": false
            }
        }))
        .send()
        .await
        .expect("post good")
        .error_for_status()
        .expect("200");

    let mut stream = client
        .submit(EngineCoreRequest {
            request_id: "admin-scr-err".to_string(),
            prompt_token_ids: Some(vec![9121, 9122]),
            sampling_params: Some(EngineCoreSamplingParams::default()),
            ..Default::default()
        })
        .await
        .expect("submit");
    let mut outputs = Vec::new();
    while let Some(item) = stream.next().await {
        outputs.push(item.expect("output ok"));
    }
    assert_eq!(outputs.len(), 1);
    assert_eq!(outputs[0].new_token_ids, Vec::<u32>::new());
    assert_eq!(
        outputs[0].finish_reason,
        Some(EngineCoreFinishReason::Error)
    );
    assert_eq!(outputs[0].prefill_stats, None);
    let want: RequestError = serde_json::from_value(json!({
        "code": "validation_error",
        "message": "admin scripted",
        "retryable": false
    }))
    .expect("RequestError");
    assert_eq!(outputs[0].error.as_deref(), Some(&want));

    let parse_sse = |text: &str| -> (Vec<Value>, bool) {
        let mut chunks = Vec::new();
        let mut saw_done = false;
        for line in text.lines() {
            if let Some(data) = line.strip_prefix("data: ") {
                if data == "[DONE]" {
                    saw_done = true;
                } else {
                    chunks.push(serde_json::from_str(data).expect("sse json chunk"));
                }
            }
        }
        (chunks, saw_done)
    };

    // HTTP accepts and ignores `"error"` with output_text and also for a token-less error-only
    // answer (`output_ids: []`, `output_text: None`) across completions (whole & streamed), chat
    // (whole & streamed), `/generate` (whole & streamed), and `/v1/messages` (whole & streamed).
    let http_script_url = format!("http://127.0.0.1:{admin_port}/admin/script/{http_name}");
    let error_only = json!({"error": {"code": "validation_error", "message": "ignored on http"}});
    http_client
        .post(&http_script_url)
        .json(&json!([
            {
                "output_text": "partial",
                "error": {"code": "validation_error", "message": "ignored on http"}
            },
            error_only,
            error_only,
            error_only,
            error_only,
            error_only,
            error_only,
            error_only,
            error_only
        ]))
        .send()
        .await
        .expect("post http")
        .error_for_status()
        .expect("200");

    let http_resp = http_client
        .post(format!("{http_base}/v1/completions"))
        .json(&json!({"model": MODEL, "prompt": "hi", "max_tokens": 4}))
        .send()
        .await
        .expect("http completion");
    assert_eq!(http_resp.status(), 200);
    let http_body: Value = http_resp.json().await.expect("http json");
    assert_eq!(http_body["choices"][0]["text"], "partial");
    assert_eq!(http_body["choices"][0]["finish_reason"], "error");

    // Token-less error-only on `/v1/completions` (whole).
    let comp_whole = http_client
        .post(format!("{http_base}/v1/completions"))
        .json(&json!({"model": MODEL, "prompt": "hi", "max_tokens": 4}))
        .send()
        .await
        .expect("completions whole");
    assert_eq!(comp_whole.status(), 200);
    let comp_whole_body: Value = comp_whole.json().await.expect("completions whole json");
    assert_eq!(comp_whole_body["choices"][0]["text"], "");
    assert_eq!(comp_whole_body["choices"][0]["finish_reason"], "error");
    assert_eq!(comp_whole_body["usage"]["completion_tokens"], 0);

    // Token-less error-only on `/v1/completions` (streamed).
    let comp_stream = http_client
        .post(format!("{http_base}/v1/completions"))
        .json(&json!({"model": MODEL, "prompt": "hi", "max_tokens": 4, "stream": true}))
        .send()
        .await
        .expect("completions stream");
    assert_eq!(comp_stream.status(), 200);
    let (comp_chunks, comp_done) =
        parse_sse(&comp_stream.text().await.expect("completions stream text"));
    assert!(comp_done, "completions stream must end with [DONE]");
    assert_eq!(comp_chunks.len(), 1);
    assert_eq!(
        comp_chunks[0]["choices"][0],
        json!({"index": 0, "text": "", "finish_reason": "error"})
    );

    // Token-less error-only on `/v1/chat/completions` (whole).
    let chat_whole = http_client
        .post(format!("{http_base}/v1/chat/completions"))
        .json(&json!({"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}))
        .send()
        .await
        .expect("chat whole");
    assert_eq!(chat_whole.status(), 200);
    let chat_whole_body: Value = chat_whole.json().await.expect("chat whole json");
    assert_eq!(
        chat_whole_body["choices"][0]["message"],
        json!({"role": "assistant", "content": ""})
    );
    assert_eq!(chat_whole_body["choices"][0]["finish_reason"], "error");
    assert_eq!(chat_whole_body["usage"]["completion_tokens"], 0);

    // Token-less error-only on `/v1/chat/completions` (streamed).
    let chat_stream = http_client
        .post(format!("{http_base}/v1/chat/completions"))
        .json(&json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4,
            "stream": true
        }))
        .send()
        .await
        .expect("chat stream");
    assert_eq!(chat_stream.status(), 200);
    let (chat_chunks, chat_done) = parse_sse(&chat_stream.text().await.expect("chat stream text"));
    assert!(chat_done, "chat stream must end with [DONE]");
    assert_eq!(chat_chunks.len(), 2);
    assert_eq!(
        chat_chunks[0]["choices"][0],
        json!({"index": 0, "delta": {"role": "assistant", "content": ""}, "logprobs": null, "finish_reason": null})
    );
    assert_eq!(
        chat_chunks[1]["choices"][0],
        json!({"index": 0, "delta": {}, "finish_reason": "error"})
    );

    // Token-less error-only on `/generate` (whole and streamed).
    let gen_whole = http_client
        .post(format!("{http_base}/generate"))
        .json(&json!({"text": "hi", "sampling_params": {"max_new_tokens": 4}}))
        .send()
        .await
        .expect("generate whole");
    assert_eq!(gen_whole.status(), 200);
    let gen_whole_body: Value = gen_whole.json().await.expect("generate whole json");
    assert_eq!(gen_whole_body["text"], "");
    assert_eq!(gen_whole_body["output_ids"], json!([]));
    assert_eq!(gen_whole_body["meta_info"]["finish_reason"], "error");
    assert_eq!(gen_whole_body["meta_info"]["completion_tokens"], 0);

    let gen_stream = http_client
        .post(format!("{http_base}/generate"))
        .json(&json!({"text": "hi", "sampling_params": {"max_new_tokens": 4}, "stream": true}))
        .send()
        .await
        .expect("generate stream");
    assert_eq!(gen_stream.status(), 200);
    let (gen_chunks, gen_done) = parse_sse(&gen_stream.text().await.expect("generate stream text"));
    assert!(gen_done, "generate stream must end with [DONE]");
    assert_eq!(gen_chunks.len(), 1);
    assert_eq!(gen_chunks[0]["text"], "");
    assert_eq!(gen_chunks[0]["output_ids"], json!([]));
    assert_eq!(gen_chunks[0]["meta_info"]["finish_reason"], "error");
    assert_eq!(gen_chunks[0]["meta_info"]["completion_tokens"], 0);

    // Token-less error-only on `/v1/messages` (whole and streamed): 500 with injected fault body,
    // as for any `error` finish.
    for stream in [false, true] {
        let msg_resp = http_client
            .post(format!("{http_base}/v1/messages"))
            .json(&json!({
                "model": MODEL,
                "max_tokens": 4,
                "messages": [{"role": "user", "content": "hi"}],
                "stream": stream
            }))
            .send()
            .await
            .expect("messages resp");
        assert_eq!(msg_resp.status(), 500, "stream={stream}");
        let msg_body: Value = msg_resp.json().await.expect("messages json");
        assert_eq!(
            msg_body,
            json!({"error": {"message": "injected", "type": "fault", "param": null, "code": 500}}),
            "stream={stream}"
        );
    }

    // gRPC accepts and ignores `"error"` with output_ids and also for a token-less error-only
    // answer (both unary and streamed).
    http_client
        .post(format!(
            "http://127.0.0.1:{admin_port}/admin/script/{grpc_name}"
        ))
        .json(&json!([
            {
                "output_ids": [7],
                "error": {"code": "validation_error", "message": "ignored on grpc"}
            },
            {"error": {"code": "validation_error", "message": "ignored tokenless grpc"}},
            {"error": {"code": "validation_error", "message": "ignored tokenless grpc stream"}}
        ]))
        .send()
        .await
        .expect("post grpc")
        .error_for_status()
        .expect("200");
    let grpc_frames = generate(
        &grpc_client,
        grpc_request("grpc-err-ignored", &[1, 2], false, false),
    )
    .await
    .expect("grpc frames");
    assert_eq!(grpc_frames.len(), 1);
    match grpc_frames[0].response.as_ref() {
        Some(GenResp::Complete(c)) => {
            assert_eq!(c.output_ids, vec![7]);
            assert_eq!(c.finish_reason, "error");
            assert_eq!(c.completion_tokens, 1);
        }
        other => panic!("expected Complete, got {other:?}"),
    }
    for (id, stream) in [
        ("grpc-err-tokenless-unary", false),
        ("grpc-err-tokenless-stream", true),
    ] {
        let frames = generate(&grpc_client, grpc_request(id, &[1, 2], stream, false))
            .await
            .expect("grpc tokenless frames");
        assert_eq!(frames.len(), 1, "{id}");
        match frames[0].response.as_ref() {
            Some(GenResp::Complete(c)) => {
                assert_eq!(c.output_ids, Vec::<u32>::new(), "{id}");
                assert_eq!(c.finish_reason, "error", "{id}");
                assert_eq!(c.completion_tokens, 0, "{id}");
            }
            other => panic!("{id}: expected Complete, got {other:?}"),
        }
    }

    let _ = stop_tx.send(());
    let _ = admin_task.await;
}
