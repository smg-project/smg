//! Pins the allocations of the decode of an output with logprobs, the decode of a step of plain
//! outputs on every wire and the encode of an add-request, so a change that adds a copy fails a
//! test.

#![expect(clippy::expect_used, reason = "tests that stop on a broken setup")]
#![expect(
    clippy::print_stderr,
    reason = "the count a pin reads is printed for the Numbers table"
)]

mod common;

use bytes::Bytes;
use common::{
    counting_alloc::{bytes, calls, Counting},
    one_token_five_candidates, plain_step, sglang_add, slim_steps, tokenspeed_add, trtllm_add,
    vllm_add,
};
use engine_zmq_client::protocol::{
    sglang::{SglangLayout, SglangProtocol},
    tokenspeed::TokenSpeedProtocol,
    trtllm::TrtllmProtocol,
    vllm::{
        logprobs::Logprobs, output::decode_engine_core_outputs,
        structured_outputs::choice_as_grammar, VllmProtocol,
    },
    EngineProtocol,
};

#[global_allocator]
static GLOBAL: Counting = Counting;

fn allocations_during<T>(work: impl FnOnce() -> T) -> (T, usize) {
    let before = calls();
    let out = work();
    (out, calls() - before)
}

/// One output with inline logprobs allocates the outputs vector, the batch, token ids, the boxed
/// logprobs payload, three shape vectors, three decoded columns, positions and entries.
#[test]
fn decoding_one_output_with_inline_logprobs_allocates_this_much() {
    let frames = one_token_five_candidates();
    let warm = decode_engine_core_outputs(&frames).expect("decode");
    let (decoded, allocations) = allocations_during(|| decode_engine_core_outputs(&frames));
    let decoded = decoded.expect("decode");
    assert_eq!(decoded, warm);
    let outputs = &decoded.as_request_batch().expect("a batch").outputs;
    assert_eq!(outputs[0].new_logprobs.as_ref().map(Logprobs::len), Some(1));
    eprintln!("allocation calls per decode: {allocations}");
    assert_eq!(allocations, 12, "allocation calls per decode");
}

fn decode_allocations<P: EngineProtocol>(frames: &[Bytes], layout: &P::Layout) -> (usize, usize) {
    P::decode_batch(frames, layout).expect("decode");
    let (decoded, allocations) = allocations_during(|| P::decode_batch(frames, layout));
    (decoded.expect("decode").outputs.len(), allocations)
}

#[test]
fn decoding_a_step_of_plain_outputs_allocates_one_block_per_output() {
    let mut rows = Vec::new();
    for (outputs, expected) in [(1, 3), (32, 34)] {
        let frames = plain_step(outputs);
        let (decoded, allocations) =
            decode_allocations::<VllmProtocol>(&frames, &Default::default());
        assert_eq!(decoded, outputs);
        rows.push((outputs, allocations, expected));
    }
    for (outputs, allocations, _) in &rows {
        eprintln!("allocation calls per decode of {outputs} plain outputs: {allocations}");
    }
    for (outputs, allocations, expected) in rows {
        assert_eq!(
            allocations, expected,
            "allocation calls per decode of {outputs} plain outputs"
        );
    }
}

#[test]
fn decoding_a_slim_step_of_plain_outputs_allocates_no_string_per_id() {
    let outputs = 32;
    let (sglang_allocations, tokenspeed_allocations) = slim_decode_allocations(outputs, "");
    eprintln!(
        "allocation calls per decode of {outputs} plain outputs, slim batches: sglang {sglang_allocations}, tokenspeed {tokenspeed_allocations}"
    );
    assert_eq!(
        sglang_allocations, SGLANG_SLIM_STEP_ALLOCATIONS,
        "sglang slim step of {outputs}"
    );
    assert_eq!(
        tokenspeed_allocations, TOKENSPEED_SLIM_STEP_ALLOCATIONS,
        "tokenspeed slim step of {outputs}"
    );
}

#[test]
fn decoding_a_slim_step_of_finished_outputs_copies_no_id() {
    let outputs = 32;
    let (sglang_allocations, tokenspeed_allocations) = slim_decode_allocations(outputs, "stop");
    eprintln!(
        "allocation calls per decode of {outputs} finished outputs, slim batches: sglang {sglang_allocations}, tokenspeed {tokenspeed_allocations}"
    );
    assert_eq!(
        sglang_allocations, SGLANG_SLIM_FINISHED_STEP_ALLOCATIONS,
        "sglang finished slim step of {outputs}"
    );
    assert_eq!(
        tokenspeed_allocations, TOKENSPEED_SLIM_FINISHED_STEP_ALLOCATIONS,
        "tokenspeed finished slim step of {outputs}"
    );
}

fn slim_decode_allocations(outputs: usize, reason: &str) -> (usize, usize) {
    let (sglang, tokenspeed) = slim_steps(outputs, reason);
    let (decoded, sglang_allocations) =
        decode_allocations::<SglangProtocol>(&sglang, &SglangLayout::default());
    assert_eq!(decoded, outputs);
    let (decoded, tokenspeed_allocations) =
        decode_allocations::<TokenSpeedProtocol>(&tokenspeed, &Default::default());
    assert_eq!(decoded, outputs);
    (sglang_allocations, tokenspeed_allocations)
}

const SGLANG_SLIM_STEP_ALLOCATIONS: usize = 45;
const TOKENSPEED_SLIM_STEP_ALLOCATIONS: usize = 43;

const SGLANG_SLIM_FINISHED_STEP_ALLOCATIONS: usize = 78;
const TOKENSPEED_SLIM_FINISHED_STEP_ALLOCATIONS: usize = 76;

#[test]
fn decoding_tokenspeed_request_timing_allocates_zero_strings() {
    use engine_zmq_client::protocol::tokenspeed::output::{
        SlimOutputLayout, BATCH_TOKEN_ID_OUT_SLIM_TAG,
    };

    let outputs = 32;
    let layout = SlimOutputLayout {
        request_timing: Some(13),
        ..Default::default()
    };
    let build_frame = |reason: &str, timing_col: serde_json::Value| -> Vec<Bytes> {
        let rids: Vec<String> = (0..outputs)
            .map(|i| format!("req-0123456789abcdef0123456789abcdef{i:06}"))
            .collect();
        let output_ids: Vec<Vec<u32>> = (0..outputs).map(|i| vec![100 + i as u32]).collect();
        let reasons = vec![reason; outputs];
        let zeros = vec![0u32; outputs];
        let empty: Vec<Vec<u32>> = vec![Vec::new(); outputs];
        let frame = serde_json::json!([
            BATCH_TOKEN_ID_OUT_SLIM_TAG,
            rids,
            output_ids,
            reasons,
            zeros,
            zeros,
            zeros,
            empty,
            empty,
            0,
            0,
            0,
            0,
            0,
            timing_col,
        ]);
        let bytes = rmp_serde::to_vec(&frame).expect("encode");
        vec![Bytes::from(bytes)]
    };

    let timing_entry = || {
        serde_json::json!({
            "role": "plain",
            "dp_rank": 0,
            "tp_rank": 0,
            "clock": {
                "host_id": "worker-a",
                "process_instance_id": "proc-a",
                "clock_sync": "unknown",
                "clock_uncertainty_ns": "17",
            },
            "events": {
                "accepted": {"ts_unix_ns": "1700000000000000001", "ts_mono_ns": "9007199254740993"},
                "kv_ready": {"ts_unix_ns": "1700000000200000002", "ts_mono_ns": "9007199454740994"},
                "finished": {"ts_unix_ns": "1700000000500000003", "ts_mono_ns": "9007199754740995"},
            },
            "kv_output_tokens": 1,
            "e2e_latency_s": 0.5,
        })
    };

    let empty_frame = build_frame("", serde_json::json!([]));
    let (decoded, empty_allocs) = decode_allocations::<TokenSpeedProtocol>(&empty_frame, &layout);
    assert_eq!(decoded, outputs);
    assert_eq!(
        empty_allocs, TOKENSPEED_SLIM_STEP_ALLOCATIONS,
        "empty request_timing column must allocate 0 extra blocks"
    );

    let one_col: Vec<serde_json::Value> = (0..outputs)
        .map(|i| {
            if i == 0 {
                timing_entry()
            } else {
                serde_json::Value::Null
            }
        })
        .collect();
    let one_frame = build_frame("stop", serde_json::Value::Array(one_col));
    let (decoded, one_allocs) = decode_allocations::<TokenSpeedProtocol>(&one_frame, &layout);
    assert_eq!(decoded, outputs);
    assert_eq!(
        one_allocs,
        TOKENSPEED_SLIM_FINISHED_STEP_ALLOCATIONS + 1,
        "terminal request_timing must allocate only the column Vec and 0 Strings"
    );

    let all_col: Vec<serde_json::Value> = (0..outputs).map(|_| timing_entry()).collect();
    let all_frame = build_frame("stop", serde_json::Value::Array(all_col));
    let (decoded, all_allocs) = decode_allocations::<TokenSpeedProtocol>(&all_frame, &layout);
    assert_eq!(decoded, outputs);
    assert_eq!(
        all_allocs,
        TOKENSPEED_SLIM_FINISHED_STEP_ALLOCATIONS + 1,
        "32 terminal request_timing rows must still allocate only 1 Vec and 0 Strings"
    );
}

fn encode_allocations<P: EngineProtocol>(
    request: &P::Request,
    layout: &P::Layout,
) -> (Vec<u8>, usize, usize) {
    P::encode_add(request, layout).expect("encode");
    let bytes_before = bytes();
    let (encoded, allocations) = allocations_during(|| P::encode_add(request, layout));
    let bytes = bytes() - bytes_before;
    let (payload, aux_frames) = encoded.expect("encode");
    assert!(
        aux_frames.is_empty(),
        "a text request rides in its one frame"
    );
    (payload, allocations, bytes)
}

#[test]
fn encoding_an_add_request_allocates_once_on_every_wire() {
    let mut rows = Vec::new();
    let request = vllm_add();
    let (payload, allocations, bytes) =
        encode_allocations::<VllmProtocol>(&request, &Default::default());
    assert_eq!(payload, rmp_serde::to_vec_named(&request).expect("encode"));
    rows.push(("vllm", payload.len(), allocations, bytes));

    let request = sglang_add();
    for tensor_aux_frames in [true, false] {
        let layout = SglangLayout {
            tensor_aux_frames,
            ..SglangLayout::default()
        };
        let (payload, allocations, bytes) = encode_allocations::<SglangProtocol>(&request, &layout);
        assert_eq!(payload, rmp_serde::to_vec_named(&request).expect("encode"));
        let wire = if tensor_aux_frames {
            "sglang, aux-frame layout"
        } else {
            "sglang, inline layout"
        };
        rows.push((wire, payload.len(), allocations, bytes));
    }

    let request = tokenspeed_add();
    let (payload, allocations, bytes) =
        encode_allocations::<TokenSpeedProtocol>(&request, &Default::default());
    assert_eq!(payload, rmp_serde::to_vec_named(&request).expect("encode"));
    rows.push(("tokenspeed", payload.len(), allocations, bytes));

    let request = trtllm_add();
    let (payload, allocations, bytes) = encode_allocations::<TrtllmProtocol>(&request, &());
    assert_eq!(payload, rmp_serde::to_vec_named(&request).expect("encode"));
    rows.push(("trtllm", payload.len(), allocations, bytes));

    for (wire, payload_bytes, allocations, bytes) in &rows {
        eprintln!(
            "allocation calls per add-request encode, {wire}: {allocations} ({bytes} bytes requested for a {payload_bytes}-byte payload)"
        );
    }
    for (wire, _, allocations, _) in &rows {
        assert_eq!(
            *allocations, 1,
            "allocation calls per add-request encode, {wire}"
        );
    }
}

#[test]
fn choice_as_grammar_allocates_once() {
    let empty: Vec<String> = Vec::new();
    let three: Vec<String> = ["positive", "negative", "neutral"]
        .into_iter()
        .map(str::to_string)
        .collect();
    let twenty: Vec<String> = (0..20).map(|i| format!("category_{i:02}")).collect();
    let escaped: Vec<String> = vec![
        "say \"hi\"\nline\\two\t\x00\x1f\x7f".to_string(),
        "café\r\n日本語".to_string(),
    ];

    for (label, choices) in [
        ("empty", &empty),
        ("3 plain", &three),
        ("20 plain", &twenty),
        ("escaped+ctrl+utf8", &escaped),
    ] {
        let (grammar, allocations) = allocations_during(|| choice_as_grammar(choices));
        assert_eq!(
            allocations, 1,
            "choice_as_grammar ({label}) must allocate once"
        );
        assert_eq!(grammar.capacity(), grammar.len(), "{label}");
    }
}

#[test]
fn kv_transfer_remote_prefill_flag_check_allocates_nothing() {
    use engine_zmq_client::protocol::vllm::kv_transfer_json_has_remote_prefill;

    let blocks: Vec<u32> = (0..2_000).collect();
    let decode = serde_json::json!({
        "do_remote_prefill": true,
        "do_remote_decode": false,
        "remote_host": "10.0.0.1",
        "remote_port": 5600,
        "remote_engine_id": "prefill-0\nline",
        "remote_block_ids": blocks,
    })
    .to_string();
    let prefill = r#"{"do_remote_decode":true,"do_remote_prefill":false}"#;

    let (is_decode, allocs_decode) =
        allocations_during(|| kv_transfer_json_has_remote_prefill(&decode));
    assert!(is_decode);
    assert_eq!(
        allocs_decode, 0,
        "PD decode JSON flag scan must not allocate"
    );

    let (is_prefill, allocs_prefill) =
        allocations_during(|| kv_transfer_json_has_remote_prefill(prefill));
    assert!(!is_prefill);
    assert_eq!(
        allocs_prefill, 0,
        "PD prefill JSON flag scan must not allocate"
    );
}
