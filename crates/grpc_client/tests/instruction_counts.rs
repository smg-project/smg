//! Counted modes for instruction-count measurement (`valgrind --tool=callgrind`) of token
//! response frame decode and text request encode across vLLM, TokenSpeed, TensorRT-LLM, and SGLang.

#![expect(clippy::expect_used, reason = "tests that stop on a broken setup")]
#![expect(
    clippy::panic,
    reason = "invalid wire names or counts fail the counted run loudly"
)]

use std::{
    hint::black_box,
    pin::pin,
    process::Command,
    task::{Context, Poll, Waker},
};

use bytes::Bytes;
use futures::{future::ready, stream, Stream as _};
use prost::Message;
use smg_grpc_client::{
    codec::{FrameDecoder, SizedProstCodec},
    sglang_proto, tokenspeed_proto, trtllm_proto, vllm_proto,
};
use tonic::{
    codec::{Codec, EncodeBody},
    codegen::{http::StatusCode, Body as _},
    Status, Streaming,
};

const REQUEST_ID: &str = "chatcmpl-0123456789abcdef0123456789abcdef";
const PROMPT_IDS_COUNT: usize = 256;
const PROMPT_TEXT_BYTES: usize = 1024;

fn counted(variable: &str) -> Option<u64> {
    let value = std::env::var_os(variable)?;
    let count = value.to_str().and_then(|text| text.parse().ok());
    Some(count.unwrap_or_else(|| panic!("{variable}={}: a number of runs", value.display())))
}

fn counted_wire() -> String {
    std::env::var("GRPC_COUNTED_WIRE").unwrap_or_else(|_| "vllm".to_string())
}

fn prompt_ids(count: usize) -> Vec<u32> {
    (0..count as u32)
        .map(|i| i.wrapping_mul(2_654_435_761) % 150_000 + 10)
        .collect()
}

fn prompt_text(bytes: usize) -> String {
    "a rendered conversation ".repeat(bytes / 24 + 1)[..bytes].to_string()
}

fn prost_frame<M: Message>(message: &M) -> Bytes {
    let payload = message.encode_to_vec();
    let mut frame = Vec::with_capacity(5 + payload.len());
    frame.push(0);
    frame.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    frame.extend_from_slice(&payload);
    Bytes::from(frame)
}

struct RepeatingFrameBody {
    frame: Bytes,
    remaining: u64,
}

impl http_body::Body for RepeatingFrameBody {
    type Data = Bytes;
    type Error = Status;

    fn poll_frame(
        mut self: std::pin::Pin<&mut Self>,
        _cx: &mut Context<'_>,
    ) -> Poll<Option<Result<http_body::Frame<Self::Data>, Self::Error>>> {
        if self.remaining == 0 {
            return Poll::Ready(None);
        }
        self.remaining -= 1;
        Poll::Ready(Some(Ok(http_body::Frame::data(self.frame.clone()))))
    }
}

fn encode_one_frame<Req, Resp>(message: Req) -> Bytes
where
    Req: Message + Send + 'static,
    Resp: Message + Default + Send + 'static,
{
    let mut codec = SizedProstCodec::<Req, Box<Resp>>::default();
    let source = stream::once(ready(Ok::<Req, Status>(message)));
    let mut body = pin!(EncodeBody::new_client(codec.encoder(), source, None, None));
    let mut cx = Context::from_waker(Waker::noop());
    match body.as_mut().poll_frame(&mut cx) {
        Poll::Ready(Some(Ok(frame))) => frame.into_data().expect("encoded data frame"),
        Poll::Ready(Some(Err(status))) => panic!("request encode failed: {status}"),
        Poll::Ready(None) => panic!("request encoder yielded no frame"),
        Poll::Pending => panic!("ready encode source never pends"),
    }
}

#[inline(never)]
fn counted_decode_loop<Resp>(mut responses: std::pin::Pin<&mut Streaming<Box<Resp>>>, count: u64)
where
    Resp: Message + Default + Send + 'static,
{
    let mut cx = Context::from_waker(Waker::noop());
    for _ in 0..count {
        match responses.as_mut().poll_next(&mut cx) {
            Poll::Ready(Some(Ok(message))) => {
                black_box(message);
            }
            Poll::Ready(Some(Err(status))) => panic!("response decode failed: {status}"),
            Poll::Ready(None) => panic!("response stream ended early"),
            Poll::Pending => panic!("ready decode body never pends"),
        }
    }
}

#[inline(never)]
fn counted_encode_loop<Req, Resp>(requests: Vec<Req>)
where
    Req: Message + Send + 'static,
    Resp: Message + Default + Send + 'static,
{
    for request in requests {
        black_box(encode_one_frame::<Req, Resp>(black_box(request)));
    }
}

fn run_counted_decodes<Resp>(template: &Resp, count: u64)
where
    Resp: Message + Default + Send + 'static,
{
    let frame = prost_frame(template);
    let mut responses = pin!(Streaming::new_response(
        FrameDecoder::<Box<Resp>>::default(),
        RepeatingFrameBody {
            frame,
            remaining: count + 1,
        },
        StatusCode::OK,
        None,
        None,
    ));
    let mut cx = Context::from_waker(Waker::noop());
    match responses.as_mut().poll_next(&mut cx) {
        Poll::Ready(Some(Ok(warm))) => {
            black_box(warm);
        }
        Poll::Ready(Some(Err(status))) => panic!("warm decode failed: {status}"),
        Poll::Ready(None) => panic!("warm stream ended early"),
        Poll::Pending => panic!("ready decode body never pends"),
    }
    counted_decode_loop(responses, count);
}

fn run_counted_encodes<Req, Resp>(template: &Req, count: u64)
where
    Req: Message + Clone + Send + 'static,
    Resp: Message + Default + Send + 'static,
{
    black_box(encode_one_frame::<Req, Resp>(template.clone()));
    let requests: Vec<Req> = (0..count).map(|_| template.clone()).collect();
    counted_encode_loop::<Req, Resp>(requests);
}

#[test]
fn counted_decodes() {
    let Some(count) = counted("GRPC_DECODE_COUNTED") else {
        return;
    };
    match counted_wire().as_str() {
        "vllm" => run_counted_decodes(
            &vllm_proto::GenerateResponse {
                response: Some(vllm_proto::generate_response::Response::Chunk(
                    vllm_proto::GenerateStreamChunk {
                        token_ids: vec![12345],
                        prompt_tokens: 80,
                        completion_tokens: 17,
                        cached_tokens: 64,
                        ..Default::default()
                    },
                )),
            },
            count,
        ),
        "tokenspeed" => run_counted_decodes(
            &tokenspeed_proto::GenerateResponse {
                request_id: REQUEST_ID.to_string(),
                response: Some(tokenspeed_proto::generate_response::Response::Chunk(
                    tokenspeed_proto::GenerateStreamChunk {
                        token_ids: vec![12345],
                        prompt_tokens: 80,
                        completion_tokens: 17,
                        cached_tokens: 64,
                        ..Default::default()
                    },
                )),
            },
            count,
        ),
        "trtllm" => run_counted_decodes(
            &trtllm_proto::GenerateResponse {
                request_id: REQUEST_ID.to_string(),
                response: Some(trtllm_proto::generate_response::Response::Chunk(
                    trtllm_proto::GenerateStreamChunk {
                        token_ids: vec![12345],
                        prompt_tokens: 80,
                        completion_tokens: 17,
                        cached_tokens: 64,
                        ..Default::default()
                    },
                )),
            },
            count,
        ),
        "sglang" => run_counted_decodes(
            &sglang_proto::GenerateResponse {
                request_id: REQUEST_ID.to_string(),
                response: Some(sglang_proto::generate_response::Response::Chunk(
                    sglang_proto::GenerateStreamChunk {
                        token_ids: vec![12345],
                        prompt_tokens: 80,
                        completion_tokens: 17,
                        cached_tokens: 64,
                        ..Default::default()
                    },
                )),
                ..Default::default()
            },
            count,
        ),
        other => panic!("GRPC_COUNTED_WIRE={other}: vllm, tokenspeed, trtllm or sglang"),
    }
}

#[test]
fn counted_encodes() {
    let Some(count) = counted("GRPC_ENCODE_COUNTED") else {
        return;
    };
    match counted_wire().as_str() {
        "vllm" => run_counted_encodes::<_, vllm_proto::GenerateResponse>(
            &vllm_proto::GenerateRequest {
                request_id: REQUEST_ID.to_string(),
                input: Some(vllm_proto::generate_request::Input::Tokenized(
                    vllm_proto::TokenizedInput {
                        original_text: prompt_text(PROMPT_TEXT_BYTES),
                        input_ids: prompt_ids(PROMPT_IDS_COUNT),
                    },
                )),
                sampling_params: Some(vllm_proto::SamplingParams {
                    temperature: Some(0.7),
                    top_p: 0.9,
                    max_tokens: Some(64),
                    ..Default::default()
                }),
                stream: true,
                ..Default::default()
            },
            count,
        ),
        "tokenspeed" => run_counted_encodes::<_, tokenspeed_proto::GenerateResponse>(
            &tokenspeed_proto::GenerateRequest {
                request_id: REQUEST_ID.to_string(),
                tokenized: Some(tokenspeed_proto::TokenizedInput {
                    input_ids: prompt_ids(PROMPT_IDS_COUNT),
                    original_text: prompt_text(PROMPT_TEXT_BYTES),
                }),
                sampling_params: Some(tokenspeed_proto::SamplingParams {
                    temperature: Some(0.7),
                    top_p: Some(0.9),
                    max_new_tokens: Some(64),
                    ..Default::default()
                }),
                stream: true,
                ..Default::default()
            },
            count,
        ),
        "trtllm" => run_counted_encodes::<_, trtllm_proto::GenerateResponse>(
            &trtllm_proto::GenerateRequest {
                request_id: REQUEST_ID.to_string(),
                tokenized: Some(trtllm_proto::TokenizedInput {
                    original_text: prompt_text(PROMPT_TEXT_BYTES),
                    input_token_ids: prompt_ids(PROMPT_IDS_COUNT),
                    ..Default::default()
                }),
                streaming: true,
                ..Default::default()
            },
            count,
        ),
        "sglang" => run_counted_encodes::<_, sglang_proto::GenerateResponse>(
            &sglang_proto::GenerateRequest {
                request_id: REQUEST_ID.to_string(),
                tokenized: Some(sglang_proto::TokenizedInput {
                    original_text: prompt_text(PROMPT_TEXT_BYTES),
                    input_ids: prompt_ids(PROMPT_IDS_COUNT),
                }),
                sampling_params: Some(sglang_proto::SamplingParams {
                    temperature: 0.7,
                    top_p: 0.9,
                    max_new_tokens: Some(64),
                    ..Default::default()
                }),
                stream: true,
                ..Default::default()
            },
            count,
        ),
        other => panic!("GRPC_COUNTED_WIRE={other}: vllm, tokenspeed, trtllm or sglang"),
    }
}

#[test]
fn a_count_that_is_not_a_whole_number_fails_the_run_by_name() {
    let counts = ["GRPC_DECODE_COUNTED", "GRPC_ENCODE_COUNTED"];
    if counts.iter().any(|count| std::env::var_os(count).is_some()) {
        return;
    }
    let mut child = Command::new(std::env::current_exe().expect("the test executable"));
    child
        .args(["--exact", "counted_decodes"])
        .env("GRPC_DECODE_COUNTED", "10_000");
    for variable in ["GRPC_ENCODE_COUNTED", "GRPC_COUNTED_WIRE"] {
        child.env_remove(variable);
    }
    let output = child.output().expect("the child run");
    let printed = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        !output.status.success(),
        "a count of 10_000 ran:\n{printed}"
    );
    assert!(
        printed.contains("GRPC_DECODE_COUNTED=10_000: a number of runs"),
        "the refusal names the variable and the value:\n{printed}"
    );
}
