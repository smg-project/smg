//! Pins crate-level heap allocation calls and bytes across vLLM, TokenSpeed, TensorRT-LLM, and
//! SGLang for `SizedProstCodec` text encoding, `generate_framed` synchronous frame construction
//! (`Frames::whole` for text, `Frames::for_message` for 64 KiB tensors), `FrameDecoder` token
//! chunk decoding, and `SizedProstCodec` 64 KiB tensor encoding.

#![expect(
    clippy::panic,
    reason = "invalid frames or harness bugs must fail the pin run loudly"
)]
#![expect(
    clippy::print_stderr,
    reason = "the per-row counts and RESULT line are printed for the measure"
)]
#![expect(
    unsafe_code,
    reason = "a counting global allocator is the only way to count per-call allocations"
)]

mod common;

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    hint::black_box,
    pin::pin,
    task::{Context, Poll, Waker},
};

use bytes::Bytes;
use common::measure::{
    assert_wire_bytes_eq, encode_one_frame, prost_frame, sglang_short_text_request,
    sglang_tensor_request, sglang_text_request, sglang_token_chunk, tokenspeed_short_text_request,
    tokenspeed_tensor_request, tokenspeed_text_request, tokenspeed_token_chunk,
    trtllm_short_text_request, trtllm_tensor_request, trtllm_text_request, trtllm_token_chunk,
    vllm_short_text_request, vllm_tensor_request, vllm_text_request, vllm_token_chunk,
    FramedClients, RepeatingFrameBody, SGLANG_GENERATE_PATH, TENSOR_BYTES,
    TOKENSPEED_GENERATE_PATH, VLLM_GENERATE_PATH,
};
use futures::{Stream as _, StreamExt as _};
use prost::Message;
use smg_grpc_client::{
    codec::FrameDecoder, sglang_proto, tokenspeed_proto, trtllm_proto, vllm_proto,
};
use tonic::{codegen::http::StatusCode, Streaming};

const MEASURE_RUNS: usize = 3;
const PIN_COUNT: usize = 15;

const PIN_TEXT_CODEC_VLLM: (usize, usize) = (3, 27_434);
const PIN_TEXT_CODEC_TOKENSPEED: (usize, usize) = (3, 27_434);
const PIN_TEXT_CODEC_TRTLLM: (usize, usize) = (3, 27_420);
const PIN_TEXT_CODEC_SGLANG: (usize, usize) = (3, 27_435);

const PIN_TEXT_FRAMES_VLLM: (usize, usize) = (4, 27_467);
const PIN_TEXT_FRAMES_TOKENSPEED: (usize, usize) = (4, 27_467);
const PIN_TEXT_FRAMES_SGLANG: (usize, usize) = (4, 27_468);

const PIN_TOKEN_DECODE_VLLM: (usize, usize) = (2, 728);
const PIN_TOKEN_DECODE_TOKENSPEED: (usize, usize) = (3, 273);
const PIN_TOKEN_DECODE_TRTLLM: (usize, usize) = (3, 337);
const PIN_TOKEN_DECODE_SGLANG: (usize, usize) = (3, 825);

const PIN_TENSOR_FRAMES_VLLM: (usize, usize) = (4, 861);
const PIN_TENSOR_FRAMES_TOKENSPEED: (usize, usize) = (4, 865);
const PIN_TENSOR_FRAMES_SGLANG: (usize, usize) = (4, 862);
const PIN_TENSOR_CODEC_TRTLLM: (usize, usize) = (3, 74_294);

const PIN_SHORT_TEXT_CODEC: (usize, usize) = (2, 8_232);
const PIN_SHORT_TEXT_FRAMES: (usize, usize) = (4, 8_289);

const BUDGET_SHORT_TEXT_CODEC: &str = "counts tonic EncodeBody's 8 KiB buffer and bytes' 40 B \
    shared header on split_to for a <= 8 KiB prompt (no growth in encode_prompt_request); an \
    excessive minimum reservation in codec.rs raises calls and bytes";

const BUDGET_SHORT_TEXT_FRAMES: &str = "counts synchronous generate_framed frame construction via \
    Frames::whole for a <= 8 KiB prompt (request_id clone, 8 KiB scratch BytesMut, bytes' 24 B \
    shared box on freeze when len < cap, and the 1-element Vec<Bytes>; no growth in \
    encode_prompt_request); an excessive minimum reservation in codec.rs raises calls and bytes";

const BUDGET_TEXT_CODEC: &str = "counts tonic EncodeBody's 8 KiB buffer, one buf.reserve growth \
    in encode_prompt_request for the ~19 KiB prompt, and bytes' 40 B shared header on split_to \
    (codec path only, not boxed_generate); deleting buf.reserve adds 1 call (~30 KiB), and a \
    tonic or bytes buffer change shifts the base allocation";

const BUDGET_TEXT_FRAMES: &str = "counts synchronous generate_framed frame construction via \
    Frames::whole (request_id clone, 8 KiB scratch BytesMut, one buf.reserve growth in \
    encode_prompt_request, and the 1-element Vec<Bytes>; does not poll the future or cover \
    call_with_frames); deleting buf.reserve adds 2 calls (~30 KiB)";

const BUDGET_TOKEN_DECODE: &str =
    "counts FrameDecoder::decode for one Box<GenerateResponse> token \
    chunk (the response Box, token_ids Vec, and request_id String where present); an extra decode \
    copy or scratch allocation raises the calls, while a proto field that grows GenerateResponse \
    (sized by its largest oneof variant, GenerateComplete) moves only the bytes: re-pin those";

const BUDGET_TENSOR_FRAMES: &str = "counts synchronous generate_framed frame construction via \
    Frames::for_message (request_id clone, header-only scratch BytesMut, 8-slot Vec<Bytes>, and \
    bytes' shared header; does not poll the future or cover call_with_frames); copying the 64 KiB \
    inline tensor raises bytes above 64 KiB";

const BUDGET_TENSOR_CODEC_TRTLLM: &str = "counts tonic EncodeBody's 8 KiB buffer, one buf.reserve \
    growth in SizedProstEncoder::encode for the 64 KiB tensor plus trailing stop/stop_token_ids \
    fields, and bytes' 40 B shared header (codec path only, not boxed_generate); deleting the \
    media reservation adds a second growth after multimodal_input (+1 call, ~132 KiB)";

thread_local! {
    static CALLS: Cell<usize> = const { Cell::new(0) };
    static BYTES: Cell<usize> = const { Cell::new(0) };
}

fn record_alloc(size: usize) {
    CALLS.with(|calls| calls.set(calls.get() + 1));
    BYTES.with(|total| total.set(total.get() + size));
}

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        // SAFETY: forwards the caller's layout contract unchanged to System.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        // SAFETY: forwards the caller's layout contract unchanged to System.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: ptr came from System with this layout.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc(new_size);
        // SAFETY: ptr came from System with this layout and caller upholds new_size.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

#[derive(Clone, Copy, Debug)]
struct Measured {
    calls: usize,
    bytes: usize,
}

fn measure_allocations<T>(work: impl FnOnce() -> T) -> (T, Measured) {
    let calls_before = CALLS.with(Cell::get);
    let bytes_before = BYTES.with(Cell::get);
    let out = work();
    let measured = Measured {
        calls: CALLS.with(Cell::get) - calls_before,
        bytes: BYTES.with(Cell::get) - bytes_before,
    };
    (out, measured)
}

fn poll_one_message<Resp: Message + Default>(
    stream: std::pin::Pin<&mut Streaming<Box<Resp>>>,
) -> Box<Resp> {
    let mut cx = Context::from_waker(Waker::noop());
    match stream.poll_next(&mut cx) {
        Poll::Ready(Some(Ok(message))) => message,
        Poll::Ready(Some(Err(status))) => panic!("response decode failed: {status}"),
        Poll::Ready(None) => panic!("response stream ended early"),
        Poll::Pending => panic!("ready decode body never pends"),
    }
}

fn measure_codec_encode<Req, Resp>(label: &str, template: &Req, seed: bool) -> Measured
where
    Req: Message + Clone + Send + 'static,
    Resp: Message + Default + Send + 'static,
{
    let expected = prost_frame(template);
    let _ = black_box(encode_one_frame::<Req, Resp>(template.clone()));
    let request = template.clone();
    let (wire, measured) = measure_allocations(|| {
        if seed {
            black_box(Box::new(1u8));
        }
        encode_one_frame::<Req, Resp>(request)
    });
    assert_wire_bytes_eq(label, wire.as_ref(), expected.as_ref());
    measured
}

fn measure_frame_decode<Resp>(template: &Resp, seed: bool) -> Measured
where
    Resp: Message + Default + PartialEq + std::fmt::Debug + Send + 'static,
{
    let frame = prost_frame(template);
    let mut responses = pin!(Streaming::new_response(
        FrameDecoder::<Box<Resp>>::default(),
        RepeatingFrameBody {
            frame,
            remaining: 2,
        },
        StatusCode::OK,
        None,
        None,
    ));
    let warm = poll_one_message(responses.as_mut());
    assert_eq!(*warm, *template);
    let (decoded, measured) = measure_allocations(|| {
        if seed {
            black_box(Box::new(1u8));
        }
        poll_one_message(responses.as_mut())
    });
    assert_eq!(*decoded, *template);
    measured
}

fn measure_framed_call<Req, Fut>(template: &Req, seed: bool, call: impl Fn(Req) -> Fut) -> Measured
where
    Req: Clone,
{
    drop(black_box(call(template.clone())));
    let request = template.clone();
    let (future, measured) = measure_allocations(|| {
        if seed {
            black_box(Box::new(1u8));
        }
        call(request)
    });
    drop(black_box(future));
    measured
}

struct PinRow {
    path: &'static str,
    engine: &'static str,
    measured: Measured,
    expected_calls: usize,
    #[cfg_attr(
        not(target_pointer_width = "64"),
        expect(dead_code, reason = "exact byte pins are 64-bit layout specific")
    )]
    expected_bytes: usize,
    zero_copy_tensor: bool,
    budget_note: &'static str,
}

fn collect_all_pins(clients: &FramedClients, tensor: &Bytes, seed: bool) -> Vec<PinRow> {
    let vllm_text = vllm_text_request();
    let ts_text = tokenspeed_text_request();
    let trt_text = trtllm_text_request();
    let sg_text = sglang_text_request();

    let vllm_chunk = vllm_token_chunk();
    let ts_chunk = tokenspeed_token_chunk();
    let trt_chunk = trtllm_token_chunk();
    let sg_chunk = sglang_token_chunk();

    let vllm_mm = vllm_tensor_request(tensor.clone());
    let ts_mm = tokenspeed_tensor_request(tensor.clone());
    let trt_mm = trtllm_tensor_request(tensor.clone());
    let sg_mm = sglang_tensor_request(tensor.clone());

    vec![
        PinRow {
            path: "text_codec",
            engine: "vllm",
            measured: measure_codec_encode::<_, vllm_proto::GenerateResponse>(
                "text_codec/vllm",
                &vllm_text,
                seed,
            ),
            expected_calls: PIN_TEXT_CODEC_VLLM.0,
            expected_bytes: PIN_TEXT_CODEC_VLLM.1,
            zero_copy_tensor: false,
            budget_note: BUDGET_TEXT_CODEC,
        },
        PinRow {
            path: "text_codec",
            engine: "tokenspeed",
            measured: measure_codec_encode::<_, tokenspeed_proto::GenerateResponse>(
                "text_codec/tokenspeed",
                &ts_text,
                seed,
            ),
            expected_calls: PIN_TEXT_CODEC_TOKENSPEED.0,
            expected_bytes: PIN_TEXT_CODEC_TOKENSPEED.1,
            zero_copy_tensor: false,
            budget_note: BUDGET_TEXT_CODEC,
        },
        PinRow {
            path: "text_codec",
            engine: "trtllm",
            measured: measure_codec_encode::<_, trtllm_proto::GenerateResponse>(
                "text_codec/trtllm",
                &trt_text,
                seed,
            ),
            expected_calls: PIN_TEXT_CODEC_TRTLLM.0,
            expected_bytes: PIN_TEXT_CODEC_TRTLLM.1,
            zero_copy_tensor: false,
            budget_note: BUDGET_TEXT_CODEC,
        },
        PinRow {
            path: "text_codec",
            engine: "sglang",
            measured: measure_codec_encode::<_, sglang_proto::GenerateResponse>(
                "text_codec/sglang",
                &sg_text,
                seed,
            ),
            expected_calls: PIN_TEXT_CODEC_SGLANG.0,
            expected_bytes: PIN_TEXT_CODEC_SGLANG.1,
            zero_copy_tensor: false,
            budget_note: BUDGET_TEXT_CODEC,
        },
        PinRow {
            path: "text_frames",
            engine: "vllm",
            measured: measure_framed_call(&vllm_text, seed, |req| {
                clients.vllm.generate_framed(req)
            }),
            expected_calls: PIN_TEXT_FRAMES_VLLM.0,
            expected_bytes: PIN_TEXT_FRAMES_VLLM.1,
            zero_copy_tensor: false,
            budget_note: BUDGET_TEXT_FRAMES,
        },
        PinRow {
            path: "text_frames",
            engine: "tokenspeed",
            measured: measure_framed_call(&ts_text, seed, |req| {
                clients.tokenspeed.generate_framed(req)
            }),
            expected_calls: PIN_TEXT_FRAMES_TOKENSPEED.0,
            expected_bytes: PIN_TEXT_FRAMES_TOKENSPEED.1,
            zero_copy_tensor: false,
            budget_note: BUDGET_TEXT_FRAMES,
        },
        PinRow {
            path: "text_frames",
            engine: "sglang",
            measured: measure_framed_call(&sg_text, seed, |req| {
                clients.sglang.generate_framed(req)
            }),
            expected_calls: PIN_TEXT_FRAMES_SGLANG.0,
            expected_bytes: PIN_TEXT_FRAMES_SGLANG.1,
            zero_copy_tensor: false,
            budget_note: BUDGET_TEXT_FRAMES,
        },
        PinRow {
            path: "token_decode",
            engine: "vllm",
            measured: measure_frame_decode(&vllm_chunk, seed),
            expected_calls: PIN_TOKEN_DECODE_VLLM.0,
            expected_bytes: PIN_TOKEN_DECODE_VLLM.1,
            zero_copy_tensor: false,
            budget_note: BUDGET_TOKEN_DECODE,
        },
        PinRow {
            path: "token_decode",
            engine: "tokenspeed",
            measured: measure_frame_decode(&ts_chunk, seed),
            expected_calls: PIN_TOKEN_DECODE_TOKENSPEED.0,
            expected_bytes: PIN_TOKEN_DECODE_TOKENSPEED.1,
            zero_copy_tensor: false,
            budget_note: BUDGET_TOKEN_DECODE,
        },
        PinRow {
            path: "token_decode",
            engine: "trtllm",
            measured: measure_frame_decode(&trt_chunk, seed),
            expected_calls: PIN_TOKEN_DECODE_TRTLLM.0,
            expected_bytes: PIN_TOKEN_DECODE_TRTLLM.1,
            zero_copy_tensor: false,
            budget_note: BUDGET_TOKEN_DECODE,
        },
        PinRow {
            path: "token_decode",
            engine: "sglang",
            measured: measure_frame_decode(&sg_chunk, seed),
            expected_calls: PIN_TOKEN_DECODE_SGLANG.0,
            expected_bytes: PIN_TOKEN_DECODE_SGLANG.1,
            zero_copy_tensor: false,
            budget_note: BUDGET_TOKEN_DECODE,
        },
        PinRow {
            path: "tensor_frames_64k",
            engine: "vllm",
            measured: measure_framed_call(&vllm_mm, seed, |req| clients.vllm.generate_framed(req)),
            expected_calls: PIN_TENSOR_FRAMES_VLLM.0,
            expected_bytes: PIN_TENSOR_FRAMES_VLLM.1,
            zero_copy_tensor: true,
            budget_note: BUDGET_TENSOR_FRAMES,
        },
        PinRow {
            path: "tensor_frames_64k",
            engine: "tokenspeed",
            measured: measure_framed_call(&ts_mm, seed, |req| {
                clients.tokenspeed.generate_framed(req)
            }),
            expected_calls: PIN_TENSOR_FRAMES_TOKENSPEED.0,
            expected_bytes: PIN_TENSOR_FRAMES_TOKENSPEED.1,
            zero_copy_tensor: true,
            budget_note: BUDGET_TENSOR_FRAMES,
        },
        PinRow {
            path: "tensor_codec_64k",
            engine: "trtllm",
            measured: measure_codec_encode::<_, trtllm_proto::GenerateResponse>(
                "tensor_codec_64k/trtllm",
                &trt_mm,
                seed,
            ),
            expected_calls: PIN_TENSOR_CODEC_TRTLLM.0,
            expected_bytes: PIN_TENSOR_CODEC_TRTLLM.1,
            zero_copy_tensor: false,
            budget_note: BUDGET_TENSOR_CODEC_TRTLLM,
        },
        PinRow {
            path: "tensor_frames_64k",
            engine: "sglang",
            measured: measure_framed_call(&sg_mm, seed, |req| clients.sglang.generate_framed(req)),
            expected_calls: PIN_TENSOR_FRAMES_SGLANG.0,
            expected_bytes: PIN_TENSOR_FRAMES_SGLANG.1,
            zero_copy_tensor: true,
            budget_note: BUDGET_TENSOR_FRAMES,
        },
    ]
}

#[test]
fn encode_decode_and_framed_tensor_allocations_hold_on_every_engine() {
    let clients = FramedClients::start();
    let tensor = Bytes::from(vec![9u8; TENSOR_BYTES]);
    let samples: Vec<Vec<PinRow>> = (0..MEASURE_RUNS)
        .map(|_| collect_all_pins(&clients, &tensor, false))
        .collect();
    for rows in &samples {
        assert_eq!(rows.len(), PIN_COUNT);
    }

    let mut run_calls = Vec::with_capacity(MEASURE_RUNS);
    let mut run_bytes = Vec::with_capacity(MEASURE_RUNS);
    for rows in &samples {
        run_calls.push(rows.iter().map(|row| row.measured.calls).sum::<usize>());
        run_bytes.push(rows.iter().map(|row| row.measured.bytes).sum::<usize>());
    }
    let min_total_calls = run_calls.iter().copied().min().unwrap_or(0);
    let max_total_calls = run_calls.iter().copied().max().unwrap_or(0);
    let max_total_bytes = run_bytes.iter().copied().max().unwrap_or(0);
    let calls_spread = max_total_calls - min_total_calls;

    for idx in 0..PIN_COUNT {
        let first = &samples[0][idx];
        let row_min_calls = samples
            .iter()
            .map(|r| r[idx].measured.calls)
            .min()
            .unwrap_or(0);
        let row_max_calls = samples
            .iter()
            .map(|r| r[idx].measured.calls)
            .max()
            .unwrap_or(0);
        let row_max_bytes = samples
            .iter()
            .map(|r| r[idx].measured.bytes)
            .max()
            .unwrap_or(0);
        eprintln!(
            "pin path={} engine={} calls={} bytes={} spread={}",
            first.path,
            first.engine,
            row_max_calls,
            row_max_bytes,
            row_max_calls - row_min_calls
        );
    }

    for (run, rows) in samples.iter().enumerate() {
        for row in rows {
            assert_eq!(
                row.measured.calls,
                row.expected_calls,
                "allocation-call pin mismatch for {} on {} (run {}): got {} calls ({} B), \
                 expected {} calls; {}",
                row.path,
                row.engine,
                run + 1,
                row.measured.calls,
                row.measured.bytes,
                row.expected_calls,
                row.budget_note
            );
            #[cfg(target_pointer_width = "64")]
            assert_eq!(
                row.measured.bytes,
                row.expected_bytes,
                "allocation-byte pin mismatch for {} on {} (run {}): got {} B ({} calls), \
                 expected {} B ({} calls); {}",
                row.path,
                row.engine,
                run + 1,
                row.measured.bytes,
                row.measured.calls,
                row.expected_bytes,
                row.expected_calls,
                row.budget_note
            );
            if row.zero_copy_tensor {
                assert!(
                    row.measured.bytes < TENSOR_BYTES,
                    "framed tensor construction copied the 64 KiB payload on {}: {} bytes",
                    row.engine,
                    row.measured.bytes
                );
            }
        }
    }

    eprintln!(
        "RESULT metric=crate-encode-decode-allocations value={max_total_calls} \
         unit=allocation_calls spread={calls_spread} bytes={max_total_bytes}"
    );
}

#[test]
fn one_seeded_allocation_breaks_every_pin() {
    let clients = FramedClients::start();
    let tensor = Bytes::from(vec![9u8; TENSOR_BYTES]);
    let rows = collect_all_pins(&clients, &tensor, true);
    assert_eq!(rows.len(), PIN_COUNT);
    for row in &rows {
        assert_eq!(
            row.measured.calls,
            row.expected_calls + 1,
            "seeded allocation was not caught on {} for {}",
            row.path,
            row.engine
        );
        #[cfg(target_pointer_width = "64")]
        assert_eq!(
            row.measured.bytes,
            row.expected_bytes + 1,
            "seeded byte count was not caught on {} for {}",
            row.path,
            row.engine
        );
    }
}

#[test]
fn short_text_prompts_stay_within_initial_buffer() {
    let clients = FramedClients::start();
    let vllm_short = vllm_short_text_request();
    let ts_short = tokenspeed_short_text_request();
    let trt_short = trtllm_short_text_request();
    let sg_short = sglang_short_text_request();

    let rows = [
        PinRow {
            path: "short_text_codec",
            engine: "vllm",
            measured: measure_codec_encode::<_, vllm_proto::GenerateResponse>(
                "short_text_codec/vllm",
                &vllm_short,
                false,
            ),
            expected_calls: PIN_SHORT_TEXT_CODEC.0,
            expected_bytes: PIN_SHORT_TEXT_CODEC.1,
            zero_copy_tensor: false,
            budget_note: BUDGET_SHORT_TEXT_CODEC,
        },
        PinRow {
            path: "short_text_codec",
            engine: "tokenspeed",
            measured: measure_codec_encode::<_, tokenspeed_proto::GenerateResponse>(
                "short_text_codec/tokenspeed",
                &ts_short,
                false,
            ),
            expected_calls: PIN_SHORT_TEXT_CODEC.0,
            expected_bytes: PIN_SHORT_TEXT_CODEC.1,
            zero_copy_tensor: false,
            budget_note: BUDGET_SHORT_TEXT_CODEC,
        },
        PinRow {
            path: "short_text_codec",
            engine: "trtllm",
            measured: measure_codec_encode::<_, trtllm_proto::GenerateResponse>(
                "short_text_codec/trtllm",
                &trt_short,
                false,
            ),
            expected_calls: PIN_SHORT_TEXT_CODEC.0,
            expected_bytes: PIN_SHORT_TEXT_CODEC.1,
            zero_copy_tensor: false,
            budget_note: BUDGET_SHORT_TEXT_CODEC,
        },
        PinRow {
            path: "short_text_codec",
            engine: "sglang",
            measured: measure_codec_encode::<_, sglang_proto::GenerateResponse>(
                "short_text_codec/sglang",
                &sg_short,
                false,
            ),
            expected_calls: PIN_SHORT_TEXT_CODEC.0,
            expected_bytes: PIN_SHORT_TEXT_CODEC.1,
            zero_copy_tensor: false,
            budget_note: BUDGET_SHORT_TEXT_CODEC,
        },
        PinRow {
            path: "short_text_frames",
            engine: "vllm",
            measured: measure_framed_call(&vllm_short, false, |req| {
                clients.vllm.generate_framed(req)
            }),
            expected_calls: PIN_SHORT_TEXT_FRAMES.0,
            expected_bytes: PIN_SHORT_TEXT_FRAMES.1,
            zero_copy_tensor: false,
            budget_note: BUDGET_SHORT_TEXT_FRAMES,
        },
        PinRow {
            path: "short_text_frames",
            engine: "tokenspeed",
            measured: measure_framed_call(&ts_short, false, |req| {
                clients.tokenspeed.generate_framed(req)
            }),
            expected_calls: PIN_SHORT_TEXT_FRAMES.0,
            expected_bytes: PIN_SHORT_TEXT_FRAMES.1,
            zero_copy_tensor: false,
            budget_note: BUDGET_SHORT_TEXT_FRAMES,
        },
        PinRow {
            path: "short_text_frames",
            engine: "sglang",
            measured: measure_framed_call(&sg_short, false, |req| {
                clients.sglang.generate_framed(req)
            }),
            expected_calls: PIN_SHORT_TEXT_FRAMES.0,
            expected_bytes: PIN_SHORT_TEXT_FRAMES.1,
            zero_copy_tensor: false,
            budget_note: BUDGET_SHORT_TEXT_FRAMES,
        },
    ];

    for row in &rows {
        assert_eq!(
            row.measured.calls,
            row.expected_calls,
            "allocation-call pin mismatch for {} on {}: got {} calls ({} B), expected {} calls; {}",
            row.path,
            row.engine,
            row.measured.calls,
            row.measured.bytes,
            row.expected_calls,
            row.budget_note
        );
        #[cfg(target_pointer_width = "64")]
        assert_eq!(
            row.measured.bytes,
            row.expected_bytes,
            "allocation-byte pin mismatch for {} on {}: got {} B ({} calls), expected {} B ({} calls); {}",
            row.path,
            row.engine,
            row.measured.bytes,
            row.measured.calls,
            row.expected_bytes,
            row.expected_calls,
            row.budget_note
        );
    }
}

#[test]
fn framed_wire_bytes_match_prost_on_every_framed_engine() {
    let mut clients = FramedClients::start();
    let tensor = Bytes::from(vec![9u8; TENSOR_BYTES]);

    let vllm_text = vllm_text_request();
    let ts_text = tokenspeed_text_request();
    let sg_text = sglang_text_request();
    let vllm_text_expected = prost_frame(&vllm_text);
    let ts_text_expected = prost_frame(&ts_text);
    let sg_text_expected = prost_frame(&sg_text);

    let vllm_mm = vllm_tensor_request(tensor.clone());
    let ts_mm = tokenspeed_tensor_request(tensor.clone());
    let sg_mm = sglang_tensor_request(tensor);
    let vllm_mm_expected = prost_frame(&vllm_mm);
    let ts_mm_expected = prost_frame(&ts_mm);
    let sg_mm_expected = prost_frame(&sg_mm);

    clients.runtime.block_on(async {
        let mut s = clients
            .vllm
            .generate_framed(vllm_text)
            .await
            .expect("vllm framed text call");
        assert!(s.next().await.is_none());
        s.mark_completed();
        let (path, wire) = clients.wire_rx.recv().await.expect("vllm text wire bytes");
        assert_eq!(path, VLLM_GENERATE_PATH);
        assert_wire_bytes_eq("text_frames/vllm", &wire, vllm_text_expected.as_ref());

        let mut s = clients
            .tokenspeed
            .generate_framed(ts_text)
            .await
            .expect("tokenspeed framed text call");
        assert!(s.next().await.is_none());
        s.mark_completed();
        let (path, wire) = clients
            .wire_rx
            .recv()
            .await
            .expect("tokenspeed text wire bytes");
        assert_eq!(path, TOKENSPEED_GENERATE_PATH);
        assert_wire_bytes_eq("text_frames/tokenspeed", &wire, ts_text_expected.as_ref());

        let mut s = clients
            .sglang
            .generate_framed(sg_text)
            .await
            .expect("sglang framed text call");
        assert!(s.next().await.is_none());
        s.mark_completed();
        let (path, wire) = clients
            .wire_rx
            .recv()
            .await
            .expect("sglang text wire bytes");
        assert_eq!(path, SGLANG_GENERATE_PATH);
        assert_wire_bytes_eq("text_frames/sglang", &wire, sg_text_expected.as_ref());

        let mut s = clients
            .vllm
            .generate_framed(vllm_mm)
            .await
            .expect("vllm framed tensor call");
        assert!(s.next().await.is_none());
        s.mark_completed();
        let (path, wire) = clients
            .wire_rx
            .recv()
            .await
            .expect("vllm tensor wire bytes");
        assert_eq!(path, VLLM_GENERATE_PATH);
        assert_wire_bytes_eq("tensor_frames_64k/vllm", &wire, vllm_mm_expected.as_ref());

        let mut s = clients
            .tokenspeed
            .generate_framed(ts_mm)
            .await
            .expect("tokenspeed framed tensor call");
        assert!(s.next().await.is_none());
        s.mark_completed();
        let (path, wire) = clients
            .wire_rx
            .recv()
            .await
            .expect("tokenspeed tensor wire bytes");
        assert_eq!(path, TOKENSPEED_GENERATE_PATH);
        assert_wire_bytes_eq(
            "tensor_frames_64k/tokenspeed",
            &wire,
            ts_mm_expected.as_ref(),
        );

        let mut s = clients
            .sglang
            .generate_framed(sg_mm)
            .await
            .expect("sglang framed tensor call");
        assert!(s.next().await.is_none());
        s.mark_completed();
        let (path, wire) = clients
            .wire_rx
            .recv()
            .await
            .expect("sglang tensor wire bytes");
        assert_eq!(path, SGLANG_GENERATE_PATH);
        assert_wire_bytes_eq("tensor_frames_64k/sglang", &wire, sg_mm_expected.as_ref());
    });
}
