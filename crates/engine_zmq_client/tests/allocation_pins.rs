//! What the decode of an output with logprobs, the decode of a step of plain
//! outputs on every wire and the encode of an add-request allocate, pinned at
//! today's counts, so the next change that adds a copy fails a test rather
//! than moving a bench inside its noise. A separate executable, so it can
//! declare the counting allocator the pin needs. The counted modes that read
//! the instructions of the same decodes and encodes stand in
//! `instruction_counts`, an executable without it.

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
    vllm::{logprobs::Logprobs, output::decode_engine_core_outputs, VllmProtocol},
    EngineProtocol,
};

#[global_allocator]
static GLOBAL: Counting = Counting;

/// What `work` returns, and the allocation calls this thread made during it.
fn allocations_during<T>(work: impl FnOnce() -> T) -> (T, usize) {
    let before = calls();
    let out = work();
    (out, calls() - before)
}

/// Decoding one output whose logprobs ride inline: the outputs vector, the
/// token ids, the boxed logprobs payload, the three arrays' shape vectors,
/// the three decoded columns, the positions and the entries. The request id
/// is a view of the frame, as are the arrays' raw views, and the arrays'
/// dtypes are borrowed spellings, so none of those allocates (the frame's
/// shared header is made by the first decode of a frame, here the warm one).
/// The three field names a failed decode would name are formatted on the
/// error path alone. Before the view, the request id was one more (thirteen).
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

/// One warm decode, then the counted one: the batch and the allocation calls
/// of one step's decode on wire `P`.
fn decode_allocations<P: EngineProtocol>(frames: &[Bytes], layout: &P::Layout) -> (usize, usize) {
    P::decode_batch(frames, layout).expect("decode");
    let (decoded, allocations) = allocations_during(|| P::decode_batch(frames, layout));
    (decoded.expect("decode").outputs.len(), allocations)
}

/// Decoding a step of plain outputs allocates one block per output (its
/// token ids) and two per step (the outputs vector and the batch): the
/// request id of every output is a view of the message's frame, not a string
/// of its own. One output reads three; thirty-two read thirty-four. Before
/// the view, every output's id was one allocation more (four and sixty-six).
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

/// The slim batches of the other two wires carry their request ids as a
/// column: a step of thirty-two plain outputs decodes its ids as views of the
/// frame too, so the column's vector is the one block the ids cost; the rest
/// is the batch's other columns (one vector each, a token vector per output).
/// Before the view, every id was one allocation more (thirty-two more per
/// step).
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

/// A slim step whose thirty-two outputs all finish costs each wire the finish
/// reasons' strings on top of the plain step, and nothing for the finished
/// list: its ids are the outputs' own, shared. Before, every finish copied
/// its id once more (thirty-two more per step).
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

/// The allocation calls of one slim step's decode on each wire, the output
/// count checked on both.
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

/// What a slim step of thirty-two plain outputs costs on each wire with the
/// ids as frame views: a token vector per output, one vector per filled
/// column (ten on the first wire, eight on the second) and three blocks of
/// the step's own. Before the view every id was one more (seventy-seven and
/// seventy-five).
const SGLANG_SLIM_STEP_ALLOCATIONS: usize = 45;
const TOKENSPEED_SLIM_STEP_ALLOCATIONS: usize = 43;

/// The same step with every output finished: the plain step plus one string
/// per finish reason and the finished list's one vector (45 + 32 + 1 and
/// 43 + 32 + 1). Before the shared ids, every finish copied its id into the
/// finished list once more and the list grew by doubling to thirty-two
/// (thirty-two and three calls more on each wire).
const SGLANG_SLIM_FINISHED_STEP_ALLOCATIONS: usize = 78;
const TOKENSPEED_SLIM_FINISHED_STEP_ALLOCATIONS: usize = 76;

/// One warm encode, then the counted one: the payload, the allocation calls
/// and the bytes requested by one add-request encode on wire `P`.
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

/// Encoding one add-request of 8,192 token ids allocates its payload buffer
/// once on every wire: the buffer is sized from the prompt before the write.
/// A buffer grown from empty costs one allocation per doubling instead
/// (twelve for this prompt) and asks the allocator for a third more bytes
/// than the payload. The bytes on the wire are the request's plain msgpack
/// encoding either way.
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
