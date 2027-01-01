//! Pins crate-level allocation calls for text request encode, token response frame decode, and
//! 64 KiB tensor encode across vLLM, TokenSpeed, TensorRT-LLM, and SGLang.

#![expect(clippy::expect_used, reason = "tests that stop on a broken setup")]
#![expect(
    clippy::panic,
    reason = "invalid frames or harness bugs must fail the pin run loudly"
)]
#![expect(
    clippy::print_stderr,
    reason = "the counts and RESULT line are printed for the measure"
)]
#![expect(
    unsafe_code,
    reason = "a counting global allocator is the only way to count per-call allocations"
)]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    hint::black_box,
    pin::pin,
    sync::Arc,
    task::{Context, Poll, Waker},
};

use bytes::Bytes;
use futures::{future::ready, stream, Stream as _, StreamExt as _};
use prost::Message;
use smg_grpc_client::{
    codec::{FrameDecoder, SizedProstCodec},
    connect_channel, h2, sglang_proto, tokenspeed_proto, trtllm_proto, vllm_proto,
    NoopTraceInjector, SglangSchedulerClient, TokenSpeedSchedulerClient, VllmEngineClient,
};
use tokio::sync::mpsc;
use tonic::{
    codec::{Codec, EncodeBody},
    codegen::{
        http::{self, StatusCode},
        Body as _,
    },
    Status, Streaming,
};

const REQUEST_ID: &str = "chatcmpl-0123456789abcdef0123456789abcdef";
const PROMPT_IDS_COUNT: usize = 256;
const PROMPT_TEXT_BYTES: usize = 1024;
const MM_IDS_COUNT: usize = 64;
const MM_TEXT_BYTES: usize = 256;
const TENSOR_BYTES: usize = 64 * 1024;

const PIN_TEXT_ENCODE_VLLM: usize = 2;
const PIN_TEXT_ENCODE_TOKENSPEED: usize = 2;
const PIN_TEXT_ENCODE_TRTLLM: usize = 2;
const PIN_TEXT_ENCODE_SGLANG: usize = 2;

const PIN_TOKEN_DECODE_VLLM: usize = 2;
const PIN_TOKEN_DECODE_TOKENSPEED: usize = 3;
const PIN_TOKEN_DECODE_TRTLLM: usize = 3;
const PIN_TOKEN_DECODE_SGLANG: usize = 3;

const PIN_TENSOR_ENCODE_VLLM: usize = 4;
const PIN_TENSOR_ENCODE_TOKENSPEED: usize = 4;
const PIN_TENSOR_ENCODE_TRTLLM: usize = 3;
const PIN_TENSOR_ENCODE_SGLANG: usize = 4;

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

fn prompt_ids(count: usize) -> Vec<u32> {
    (0..count as u32)
        .map(|i| i.wrapping_mul(2_654_435_761) % 150_000 + 10)
        .collect()
}

fn prompt_text(bytes: usize) -> String {
    "a rendered conversation ".repeat(bytes / 24 + 1)[..bytes].to_string()
}

fn prost_frame<M: Message>(message: &M) -> Vec<u8> {
    let payload = message.encode_to_vec();
    let mut frame = Vec::with_capacity(5 + payload.len());
    frame.push(0);
    frame.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    frame.extend_from_slice(&payload);
    frame
}

fn vllm_text_request() -> vllm_proto::GenerateRequest {
    vllm_proto::GenerateRequest {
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
    }
}

fn tokenspeed_text_request() -> tokenspeed_proto::GenerateRequest {
    tokenspeed_proto::GenerateRequest {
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
    }
}

fn trtllm_text_request() -> trtllm_proto::GenerateRequest {
    trtllm_proto::GenerateRequest {
        request_id: REQUEST_ID.to_string(),
        tokenized: Some(trtllm_proto::TokenizedInput {
            original_text: prompt_text(PROMPT_TEXT_BYTES),
            input_token_ids: prompt_ids(PROMPT_IDS_COUNT),
            ..Default::default()
        }),
        streaming: true,
        ..Default::default()
    }
}

fn sglang_text_request() -> sglang_proto::GenerateRequest {
    sglang_proto::GenerateRequest {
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
    }
}

fn vllm_token_chunk() -> vllm_proto::GenerateResponse {
    vllm_proto::GenerateResponse {
        response: Some(vllm_proto::generate_response::Response::Chunk(
            vllm_proto::GenerateStreamChunk {
                token_ids: vec![12345],
                prompt_tokens: 80,
                completion_tokens: 17,
                cached_tokens: 64,
                ..Default::default()
            },
        )),
    }
}

fn tokenspeed_token_chunk() -> tokenspeed_proto::GenerateResponse {
    tokenspeed_proto::GenerateResponse {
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
    }
}

fn trtllm_token_chunk() -> trtllm_proto::GenerateResponse {
    trtllm_proto::GenerateResponse {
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
    }
}

fn sglang_token_chunk() -> sglang_proto::GenerateResponse {
    sglang_proto::GenerateResponse {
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
    }
}

fn vllm_tensor_request(tensor: Bytes) -> vllm_proto::GenerateRequest {
    vllm_proto::GenerateRequest {
        request_id: REQUEST_ID.to_string(),
        input: Some(vllm_proto::generate_request::Input::Tokenized(
            vllm_proto::TokenizedInput {
                original_text: prompt_text(MM_TEXT_BYTES),
                input_ids: prompt_ids(MM_IDS_COUNT),
            },
        )),
        mm_inputs: Some(vllm_proto::MultimodalInputs {
            pixel_values: Some(vllm_proto::TensorData {
                shape: vec![1, 1, (TENSOR_BYTES / 4) as u32],
                dtype: "float32".to_string(),
                payload: Some(vllm_proto::tensor_data::Payload::Inline(tensor)),
            }),
            ..Default::default()
        }),
        stream: true,
        ..Default::default()
    }
}

fn tokenspeed_tensor_request(tensor: Bytes) -> tokenspeed_proto::GenerateRequest {
    tokenspeed_proto::GenerateRequest {
        request_id: REQUEST_ID.to_string(),
        tokenized: Some(tokenspeed_proto::TokenizedInput {
            input_ids: prompt_ids(MM_IDS_COUNT),
            original_text: prompt_text(MM_TEXT_BYTES),
        }),
        mm_inputs: Some(tokenspeed_proto::MultimodalInputs {
            items: vec![tokenspeed_proto::MultimodalItem {
                encoder_input: Some(tokenspeed_proto::TensorData {
                    shape: vec![1, 1, (TENSOR_BYTES / 4) as u32],
                    dtype: "float32".to_string(),
                    payload: Some(tokenspeed_proto::tensor_data::Payload::Inline(tensor)),
                }),
                ..Default::default()
            }],
        }),
        stream: true,
        ..Default::default()
    }
}

fn trtllm_tensor_request(tensor: Bytes) -> trtllm_proto::GenerateRequest {
    trtllm_proto::GenerateRequest {
        request_id: REQUEST_ID.to_string(),
        tokenized: Some(trtllm_proto::TokenizedInput {
            original_text: prompt_text(MM_TEXT_BYTES),
            input_token_ids: prompt_ids(MM_IDS_COUNT),
            ..Default::default()
        }),
        multimodal_input: Some(trtllm_proto::MultimodalInput {
            image_data: vec![tensor],
        }),
        streaming: true,
        ..Default::default()
    }
}

fn sglang_tensor_request(tensor: Bytes) -> sglang_proto::GenerateRequest {
    sglang_proto::GenerateRequest {
        request_id: REQUEST_ID.to_string(),
        tokenized: Some(sglang_proto::TokenizedInput {
            original_text: prompt_text(MM_TEXT_BYTES),
            input_ids: prompt_ids(MM_IDS_COUNT),
        }),
        mm_inputs: Some(Box::new(sglang_proto::MultimodalInputs {
            pixel_values: Some(sglang_proto::TensorData {
                data: tensor,
                shape: vec![1, 1, (TENSOR_BYTES / 4) as u32],
                dtype: "float32".to_string(),
            }),
            ..Default::default()
        })),
        stream: true,
        ..Default::default()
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
    let first = match body.as_mut().poll_frame(&mut cx) {
        Poll::Ready(Some(Ok(frame))) => frame.into_data().expect("encoded data frame"),
        Poll::Ready(Some(Err(status))) => panic!("request encode failed: {status}"),
        Poll::Ready(None) => panic!("request encoder yielded no frame"),
        Poll::Pending => panic!("ready encode source never pends"),
    };
    match body.as_mut().poll_frame(&mut cx) {
        Poll::Ready(None) => first,
        Poll::Ready(Some(Ok(extra))) => {
            let mut joined = Vec::from(first);
            if let Ok(data) = extra.into_data() {
                joined.extend_from_slice(&data);
            }
            loop {
                match body.as_mut().poll_frame(&mut cx) {
                    Poll::Ready(Some(Ok(frame))) => {
                        if let Ok(data) = frame.into_data() {
                            joined.extend_from_slice(&data);
                        }
                    }
                    Poll::Ready(Some(Err(status))) => panic!("request encode failed: {status}"),
                    Poll::Ready(None) => return Bytes::from(joined),
                    Poll::Pending => panic!("ready encode source never pends"),
                }
            }
        }
        Poll::Ready(Some(Err(status))) => panic!("request encode failed: {status}"),
        Poll::Pending => panic!("ready encode source never pends"),
    }
}

struct RepeatingFrameBody {
    frame: Bytes,
    remaining: usize,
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

fn measure_codec_encode<Req, Resp>(template: &Req, seed: bool) -> Measured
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
    assert_eq!(wire.as_ref(), expected.as_slice(), "wire bytes match prost");
    measured
}

fn measure_frame_decode<Resp>(template: &Resp, seed: bool) -> Measured
where
    Resp: Message + Default + PartialEq + std::fmt::Debug + Send + 'static,
{
    let frame = Bytes::from(prost_frame(template));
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

struct FramedClients {
    vllm: VllmEngineClient,
    tokenspeed: TokenSpeedSchedulerClient,
    sglang: SglangSchedulerClient,
    wire_rx: mpsc::UnboundedReceiver<Vec<u8>>,
    server: tokio::task::JoinHandle<()>,
    runtime: tokio::runtime::Runtime,
}

impl FramedClients {
    fn start() -> Self {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("current-thread runtime");
        let (wire_rx, server, channel) = runtime.block_on(async {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind loopback h2 server");
            let addr = listener.local_addr().expect("loopback address");
            let (tx, rx) = mpsc::unbounded_channel();
            #[expect(
                clippy::disallowed_methods,
                reason = "loopback h2 capture server aborted on FramedClients drop"
            )]
            let server = tokio::spawn(async move {
                let Ok((socket, _)) = listener.accept().await else {
                    return;
                };
                let Ok(mut conn) = h2::server::handshake(socket).await else {
                    return;
                };
                while let Some(Ok((req, mut respond))) = conn.accept().await {
                    let tx = tx.clone();
                    #[expect(
                        clippy::disallowed_methods,
                        reason = "per-stream reader so the h2 connection keeps driving frames"
                    )]
                    tokio::spawn(async move {
                        let mut body = req.into_body();
                        let mut wire = Vec::new();
                        while let Some(Ok(chunk)) = body.data().await {
                            wire.extend_from_slice(&chunk);
                            let _ = body.flow_control().release_capacity(chunk.len());
                        }
                        let _ = tx.send(wire);
                        let response = http::Response::builder()
                            .status(StatusCode::OK)
                            .header("content-type", "application/grpc")
                            .body(())
                            .expect("valid grpc response head");
                        if let Ok(mut send) = respond.send_response(response, false) {
                            let mut trailers = http::HeaderMap::new();
                            trailers.insert("grpc-status", http::HeaderValue::from_static("0"));
                            let _ = send.send_trailers(trailers);
                        }
                    });
                }
            });
            let endpoint = format!("http://{addr}");
            let channel = connect_channel(&endpoint)
                .await
                .expect("connect loopback channel");
            (rx, server, channel)
        });
        let trace = Arc::new(NoopTraceInjector);
        Self {
            vllm: VllmEngineClient::from_channel(channel.clone(), trace.clone()),
            tokenspeed: TokenSpeedSchedulerClient::from_channel(channel.clone(), trace.clone()),
            sglang: SglangSchedulerClient::from_channel(channel, trace),
            wire_rx,
            server,
            runtime,
        }
    }
}

impl Drop for FramedClients {
    fn drop(&mut self) {
        self.server.abort();
    }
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
    zero_copy_tensor: bool,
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
            path: "text_encode",
            engine: "vllm",
            measured: measure_codec_encode::<_, vllm_proto::GenerateResponse>(&vllm_text, seed),
            expected_calls: PIN_TEXT_ENCODE_VLLM,
            zero_copy_tensor: false,
        },
        PinRow {
            path: "text_encode",
            engine: "tokenspeed",
            measured: measure_codec_encode::<_, tokenspeed_proto::GenerateResponse>(&ts_text, seed),
            expected_calls: PIN_TEXT_ENCODE_TOKENSPEED,
            zero_copy_tensor: false,
        },
        PinRow {
            path: "text_encode",
            engine: "trtllm",
            measured: measure_codec_encode::<_, trtllm_proto::GenerateResponse>(&trt_text, seed),
            expected_calls: PIN_TEXT_ENCODE_TRTLLM,
            zero_copy_tensor: false,
        },
        PinRow {
            path: "text_encode",
            engine: "sglang",
            measured: measure_codec_encode::<_, sglang_proto::GenerateResponse>(&sg_text, seed),
            expected_calls: PIN_TEXT_ENCODE_SGLANG,
            zero_copy_tensor: false,
        },
        PinRow {
            path: "token_decode",
            engine: "vllm",
            measured: measure_frame_decode(&vllm_chunk, seed),
            expected_calls: PIN_TOKEN_DECODE_VLLM,
            zero_copy_tensor: false,
        },
        PinRow {
            path: "token_decode",
            engine: "tokenspeed",
            measured: measure_frame_decode(&ts_chunk, seed),
            expected_calls: PIN_TOKEN_DECODE_TOKENSPEED,
            zero_copy_tensor: false,
        },
        PinRow {
            path: "token_decode",
            engine: "trtllm",
            measured: measure_frame_decode(&trt_chunk, seed),
            expected_calls: PIN_TOKEN_DECODE_TRTLLM,
            zero_copy_tensor: false,
        },
        PinRow {
            path: "token_decode",
            engine: "sglang",
            measured: measure_frame_decode(&sg_chunk, seed),
            expected_calls: PIN_TOKEN_DECODE_SGLANG,
            zero_copy_tensor: false,
        },
        PinRow {
            path: "tensor_encode_64k",
            engine: "vllm",
            measured: measure_framed_call(&vllm_mm, seed, |req| clients.vllm.generate_framed(req)),
            expected_calls: PIN_TENSOR_ENCODE_VLLM,
            zero_copy_tensor: true,
        },
        PinRow {
            path: "tensor_encode_64k",
            engine: "tokenspeed",
            measured: measure_framed_call(&ts_mm, seed, |req| {
                clients.tokenspeed.generate_framed(req)
            }),
            expected_calls: PIN_TENSOR_ENCODE_TOKENSPEED,
            zero_copy_tensor: true,
        },
        PinRow {
            path: "tensor_encode_64k",
            engine: "trtllm",
            measured: measure_codec_encode::<_, trtllm_proto::GenerateResponse>(&trt_mm, seed),
            expected_calls: PIN_TENSOR_ENCODE_TRTLLM,
            zero_copy_tensor: false,
        },
        PinRow {
            path: "tensor_encode_64k",
            engine: "sglang",
            measured: measure_framed_call(&sg_mm, seed, |req| clients.sglang.generate_framed(req)),
            expected_calls: PIN_TENSOR_ENCODE_SGLANG,
            zero_copy_tensor: true,
        },
    ]
}

#[test]
fn encode_decode_and_framed_tensor_allocations_hold_on_every_engine() {
    let clients = FramedClients::start();
    let tensor = Bytes::from(vec![9u8; TENSOR_BYTES]);
    let rows = collect_all_pins(&clients, &tensor, false);
    assert_eq!(rows.len(), 12);

    let mut total_calls = 0usize;
    let mut total_bytes = 0usize;
    for row in &rows {
        total_calls += row.measured.calls;
        total_bytes += row.measured.bytes;
        eprintln!(
            "pin path={} engine={} calls={} bytes={}",
            row.path, row.engine, row.measured.calls, row.measured.bytes
        );
    }
    eprintln!(
        "RESULT metric=crate-encode-decode-allocations value={total_calls} unit=allocation_calls spread=0 bytes={total_bytes}"
    );

    for row in &rows {
        assert_eq!(
            row.measured.calls, row.expected_calls,
            "pin mismatch for {} on {}",
            row.path, row.engine
        );
        if row.zero_copy_tensor {
            assert!(
                row.measured.bytes < TENSOR_BYTES,
                "framed tensor encode copied the 64 KiB payload on {}: {} bytes",
                row.engine,
                row.measured.bytes
            );
        }
    }
}

#[test]
fn one_seeded_allocation_breaks_every_pin() {
    let clients = FramedClients::start();
    let tensor = Bytes::from(vec![9u8; TENSOR_BYTES]);
    let rows = collect_all_pins(&clients, &tensor, true);
    assert_eq!(rows.len(), 12);
    for row in &rows {
        assert_eq!(
            row.measured.calls,
            row.expected_calls + 1,
            "seeded allocation was not caught on {} for {}",
            row.path,
            row.engine
        );
    }
}

#[test]
fn framed_tensor_wire_bytes_match_prost_on_every_framed_engine() {
    let mut clients = FramedClients::start();
    let tensor = Bytes::from(vec![9u8; TENSOR_BYTES]);
    let vllm_mm = vllm_tensor_request(tensor.clone());
    let ts_mm = tokenspeed_tensor_request(tensor.clone());
    let sg_mm = sglang_tensor_request(tensor);

    let vllm_expected = prost_frame(&vllm_mm);
    let ts_expected = prost_frame(&ts_mm);
    let sg_expected = prost_frame(&sg_mm);

    clients.runtime.block_on(async {
        let mut s = clients
            .vllm
            .generate_framed(vllm_mm)
            .await
            .expect("vllm framed call");
        assert!(s.next().await.is_none());
        assert_eq!(
            clients.wire_rx.recv().await.expect("vllm wire bytes"),
            vllm_expected
        );

        let mut s = clients
            .tokenspeed
            .generate_framed(ts_mm)
            .await
            .expect("tokenspeed framed call");
        assert!(s.next().await.is_none());
        assert_eq!(
            clients.wire_rx.recv().await.expect("tokenspeed wire bytes"),
            ts_expected
        );

        let mut s = clients
            .sglang
            .generate_framed(sg_mm)
            .await
            .expect("sglang framed call");
        assert!(s.next().await.is_none());
        assert_eq!(
            clients.wire_rx.recv().await.expect("sglang wire bytes"),
            sg_expected
        );
    });
}
