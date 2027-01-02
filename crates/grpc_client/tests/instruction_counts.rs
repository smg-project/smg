//! Counted modes for Callgrind readings of token response frame decode (`FrameDecoder`) and text
//! request encode (`generate_framed` frame construction on vLLM, TokenSpeed, and SGLang;
//! `SizedProstCodec` on TensorRT-LLM). Set `GRPC_COUNTED_WIRE` (default `vllm`) and
//! `GRPC_DECODE_COUNTED` or `GRPC_ENCODE_COUNTED` to a run count, run that one test with `--exact`
//! under `valgrind --tool=callgrind --collect-atstart=no` with
//! `--toggle-collect='*counted_decode_loop*'` (or `'*counted_encode_loop*'`), and divide the
//! collected Ir by the count.

#![expect(
    clippy::panic,
    reason = "invalid wire names or counts fail the counted run loudly"
)]

mod common;

use std::{
    hint::black_box,
    pin::pin,
    process::Command,
    task::{Context, Poll, Waker},
};

use common::measure::{
    encode_one_frame, prost_frame, sglang_text_request, sglang_token_chunk,
    tokenspeed_text_request, tokenspeed_token_chunk, trtllm_text_request, trtllm_token_chunk,
    vllm_text_request, vllm_token_chunk, FramedClients, RepeatingFrameBody,
};
use futures::Stream as _;
use prost::Message;
use smg_grpc_client::{codec::FrameDecoder, trtllm_proto};
use tonic::{codegen::http::StatusCode, Streaming};

/// Caps cloned request inputs and retained outputs outside `counted_encode_loop`.
const ENCODE_BATCH_SIZE: usize = 256;

fn counted(variable: &str) -> Option<u64> {
    let value = std::env::var_os(variable)?;
    let count = value.to_str().and_then(|text| text.parse().ok());
    Some(count.unwrap_or_else(|| panic!("{variable}={}: a number of runs", value.display())))
}

fn counted_wire() -> String {
    let Some(value) = std::env::var_os("GRPC_COUNTED_WIRE") else {
        return "vllm".to_string();
    };
    value.into_string().unwrap_or_else(|raw| {
        panic!(
            "GRPC_COUNTED_WIRE={}: vllm, tokenspeed, trtllm or sglang",
            raw.display()
        )
    })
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
fn counted_encode_loop<Req, Out>(
    batch: &mut Vec<Req>,
    outputs: &mut Vec<Out>,
    encode: &impl Fn(Req) -> Out,
) {
    for request in batch.drain(..) {
        outputs.push(encode(black_box(request)));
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

fn run_counted_encodes<Req, Out>(template: &Req, count: u64, encode: impl Fn(Req) -> Out)
where
    Req: Clone,
{
    black_box(encode(template.clone()));
    let capacity = usize::try_from(count)
        .unwrap_or(ENCODE_BATCH_SIZE)
        .min(ENCODE_BATCH_SIZE);
    let mut batch = Vec::with_capacity(capacity);
    let mut outputs = Vec::with_capacity(capacity);
    let mut remaining = count;
    while remaining > 0 {
        let n =
            usize::try_from(remaining.min(ENCODE_BATCH_SIZE as u64)).unwrap_or(ENCODE_BATCH_SIZE);
        batch.resize_with(n, || template.clone());
        counted_encode_loop(&mut batch, &mut outputs, &encode);
        black_box(outputs.as_slice());
        outputs.clear();
        remaining -= n as u64;
    }
}

#[test]
fn counted_decodes() {
    let Some(count) = counted("GRPC_DECODE_COUNTED") else {
        return;
    };
    match counted_wire().as_str() {
        "vllm" => run_counted_decodes(&vllm_token_chunk(), count),
        "tokenspeed" => run_counted_decodes(&tokenspeed_token_chunk(), count),
        "trtllm" => run_counted_decodes(&trtllm_token_chunk(), count),
        "sglang" => run_counted_decodes(&sglang_token_chunk(), count),
        other => panic!("GRPC_COUNTED_WIRE={other}: vllm, tokenspeed, trtllm or sglang"),
    }
}

#[test]
fn counted_encodes() {
    let Some(count) = counted("GRPC_ENCODE_COUNTED") else {
        return;
    };
    match counted_wire().as_str() {
        "vllm" => {
            let clients = FramedClients::start();
            run_counted_encodes(&vllm_text_request(), count, |req| {
                clients.vllm.generate_framed(req)
            });
        }
        "tokenspeed" => {
            let clients = FramedClients::start();
            run_counted_encodes(&tokenspeed_text_request(), count, |req| {
                clients.tokenspeed.generate_framed(req)
            });
        }
        "trtllm" => run_counted_encodes(&trtllm_text_request(), count, |req| {
            encode_one_frame::<_, trtllm_proto::GenerateResponse>(req)
        }),
        "sglang" => {
            let clients = FramedClients::start();
            run_counted_encodes(&sglang_text_request(), count, |req| {
                clients.sglang.generate_framed(req)
            });
        }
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

#[cfg(unix)]
#[test]
fn a_non_utf8_wire_selection_fails_the_run_by_name() {
    use std::{ffi::OsStr, os::unix::ffi::OsStrExt as _};

    let counts = ["GRPC_DECODE_COUNTED", "GRPC_ENCODE_COUNTED"];
    if counts.iter().any(|count| std::env::var_os(count).is_some()) {
        return;
    }
    let mut child = Command::new(std::env::current_exe().expect("the test executable"));
    child
        .args(["--exact", "counted_decodes"])
        .env("GRPC_DECODE_COUNTED", "1")
        .env("GRPC_COUNTED_WIRE", OsStr::from_bytes(b"\xff"))
        .env_remove("GRPC_ENCODE_COUNTED");
    let output = child.output().expect("the child run");
    let printed = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        !output.status.success(),
        "a non-UTF-8 wire selection ran instead of failing:\n{printed}"
    );
    assert!(
        printed.contains("GRPC_COUNTED_WIRE="),
        "the refusal names GRPC_COUNTED_WIRE:\n{printed}"
    );
}
