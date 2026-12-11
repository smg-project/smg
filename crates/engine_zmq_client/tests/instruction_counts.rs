//! The counted modes of the wire crate, for a counter-based reading
//! (`perf stat`): each runs a decode or an encode of the allocation pins'
//! inputs `n` times and exits, and the count at `2n` less the count at `n`,
//! over `n`, reads the instructions of one. A separate executable, without
//! the counting allocator of the pins, so a count holds the decode or the
//! encode on the system allocator and no counter update at each allocation
//! and free.
//!
//! `ZMQ_DECODE_COUNTED=<n>` decodes one vLLM output with inline logprobs;
//! `ZMQ_STEP_COUNTED=<n>` and `ZMQ_ADD_COUNTED=<n>` do the same for a plain
//! step's decode and the add-request's encode on the wire `ZMQ_COUNTED_WIRE`
//! names. Without its variable a mode returns at once, and a value that is
//! not a whole number fails the run by name.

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

/// `ZMQ_DECODE_COUNTED=<n>`: the decode `n` times, for a counter-based
/// reading of the instructions per decode (the difference of two counts).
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

/// The count a counted mode's variable holds, `None` while the variable is
/// unset. A value that is not a whole number fails the run by name.
#[expect(
    clippy::panic,
    reason = "a count that does not parse fails the run by name"
)]
fn counted(variable: &str) -> Option<u64> {
    let value = std::env::var_os(variable)?;
    let count = value.to_str().and_then(|text| text.parse().ok());
    Some(count.unwrap_or_else(|| panic!("{variable}={}: a number of runs", value.display())))
}

/// A count that is not a whole number fails the run by name: this executable
/// run again as a child, `counted_steps` alone, with `ZMQ_STEP_COUNTED=10_000`
/// and no other variable of the counted modes, fails and prints the variable
/// and the value. A run with a count variable set is a counted one and skips
/// the case, so a count never holds the child.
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

/// The wire of the counted step and add, `vllm` by default.
fn counted_wire() -> String {
    std::env::var("ZMQ_COUNTED_WIRE").unwrap_or_else(|_| "vllm".to_string())
}

/// `ZMQ_STEP_COUNTED=<n>`: the decode of one step of `ZMQ_STEP_OUTPUTS` plain
/// outputs (one by default) `n` times on the wire `ZMQ_COUNTED_WIRE` names,
/// from the frames the step pins decode. TensorRT-LLM reads the slim frames
/// of SGLang, with the same decoder.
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

/// `ZMQ_ADD_COUNTED=<n>`: the encode of the add-request the encode pin holds
/// (8,192 token ids) `n` times on the wire `ZMQ_COUNTED_WIRE` names, SGLang's
/// in its default layout.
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

/// One step's decode `count` times on wire `P`.
fn count_decodes<P: EngineProtocol>(count: u64, frames: &[Bytes], layout: &P::Layout) {
    for _ in 0..count {
        black_box(P::decode_batch(black_box(frames), black_box(layout)).expect("decode"));
    }
}

/// One add-request's encode `count` times on wire `P`.
fn count_encodes<P: EngineProtocol>(count: u64, request: &P::Request, layout: &P::Layout) {
    for _ in 0..count {
        black_box(P::encode_add(black_box(request), black_box(layout)).expect("encode"));
    }
}
