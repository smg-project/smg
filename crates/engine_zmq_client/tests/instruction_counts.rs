//! Counted modes for a counter-based reading (`perf stat`): each runs a decode or encode `n` times
//! and exits; the count at `2n` less the count at `n`, over `n`, is the instructions of one.

#![expect(clippy::expect_used, reason = "tests that stop on a broken setup")]

mod common;

use std::{hint::black_box, process::Command};

use bytes::Bytes;
use common::{
    one_token_five_candidates, plain_step, sglang_add, slim_steps, tokenspeed_add, trtllm_add,
    vllm_add,
};
use engine_zmq_client::protocol::{
    sglang::{SglangLayout, SglangProtocol},
    tokenspeed::TokenSpeedProtocol,
    trtllm::TrtllmProtocol,
    vllm::{output::decode_engine_core_outputs, VllmProtocol},
    EngineProtocol,
};

#[test]
fn counted_decodes() {
    let Some(count) = counted("ZMQ_DECODE_COUNTED") else {
        return;
    };
    let frames = one_token_five_candidates();
    for _ in 0..count {
        black_box(decode_engine_core_outputs(black_box(&frames)).expect("decode"));
    }
}

#[expect(
    clippy::panic,
    reason = "a count that does not parse fails the run by name"
)]
fn counted(variable: &str) -> Option<u64> {
    let value = std::env::var_os(variable)?;
    let count = value.to_str().and_then(|text| text.parse().ok());
    Some(count.unwrap_or_else(|| panic!("{variable}={}: a number of runs", value.display())))
}

#[test]
fn a_count_that_is_not_a_whole_number_fails_the_run_by_name() {
    let counts = ["ZMQ_DECODE_COUNTED", "ZMQ_STEP_COUNTED", "ZMQ_ADD_COUNTED"];
    if counts.iter().any(|count| std::env::var_os(count).is_some()) {
        return;
    }
    let mut child = Command::new(std::env::current_exe().expect("the test executable"));
    child
        .args(["--exact", "counted_steps"])
        .env("ZMQ_STEP_COUNTED", "10_000");
    for variable in [
        "ZMQ_DECODE_COUNTED",
        "ZMQ_ADD_COUNTED",
        "ZMQ_STEP_OUTPUTS",
        "ZMQ_COUNTED_WIRE",
    ] {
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
        printed.contains("ZMQ_STEP_COUNTED=10_000: a number of runs"),
        "the refusal names the variable and the value:\n{printed}"
    );
}

fn counted_wire() -> String {
    std::env::var("ZMQ_COUNTED_WIRE").unwrap_or_else(|_| "vllm".to_string())
}

#[test]
fn counted_steps() {
    let Some(count) = counted("ZMQ_STEP_COUNTED") else {
        return;
    };
    let outputs = std::env::var("ZMQ_STEP_OUTPUTS").map_or(1, |value| {
        value
            .parse()
            .expect("ZMQ_STEP_OUTPUTS: a number of outputs")
    });
    match counted_wire().as_str() {
        "vllm" => count_decodes::<VllmProtocol>(count, &plain_step(outputs), &Default::default()),
        "tokenspeed" => count_decodes::<TokenSpeedProtocol>(
            count,
            &slim_steps(outputs, "").1,
            &Default::default(),
        ),
        "trtllm" => count_decodes::<TrtllmProtocol>(count, &slim_steps(outputs, "").0, &()),
        "sglang" => count_decodes::<SglangProtocol>(
            count,
            &slim_steps(outputs, "").0,
            &SglangLayout::default(),
        ),
        other => panic!("ZMQ_COUNTED_WIRE={other}: vllm, tokenspeed, trtllm or sglang"),
    }
}

#[test]
fn counted_adds() {
    let Some(count) = counted("ZMQ_ADD_COUNTED") else {
        return;
    };
    match counted_wire().as_str() {
        "vllm" => count_encodes::<VllmProtocol>(count, &vllm_add(), &Default::default()),
        "tokenspeed" => {
            count_encodes::<TokenSpeedProtocol>(count, &tokenspeed_add(), &Default::default());
        }
        "trtllm" => count_encodes::<TrtllmProtocol>(count, &trtllm_add(), &()),
        "sglang" => count_encodes::<SglangProtocol>(count, &sglang_add(), &SglangLayout::default()),
        other => panic!("ZMQ_COUNTED_WIRE={other}: vllm, tokenspeed, trtllm or sglang"),
    }
}

fn count_decodes<P: EngineProtocol>(count: u64, frames: &[Bytes], layout: &P::Layout) {
    for _ in 0..count {
        black_box(P::decode_batch(black_box(frames), black_box(layout)).expect("decode"));
    }
}

fn count_encodes<P: EngineProtocol>(count: u64, request: &P::Request, layout: &P::Layout) {
    for _ in 0..count {
        black_box(P::encode_add(black_box(request), black_box(layout)).expect("encode"));
    }
}
