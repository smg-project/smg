//! Shared request/response fixtures, codec helpers, and loopback framed clients for the crate's
//! allocation-pin and Callgrind instruction-count harnesses.

use std::{
    pin::pin,
    sync::Arc,
    task::{Context, Poll, Waker},
};

use bytes::Bytes;
use futures::{future::ready, stream};
use prost::Message;
use smg_grpc_client::{
    codec::SizedProstCodec, connect_channel, h2, sglang_proto, tokenspeed_proto, trtllm_proto,
    vllm_proto, NoopTraceInjector, SglangSchedulerClient, TokenSpeedSchedulerClient,
    VllmEngineClient,
};
use tokio::sync::mpsc;
use tonic::{
    codec::{Codec, EncodeBody},
    codegen::{
        http::{self, StatusCode},
        Body as _,
    },
    Status,
};

pub const REQUEST_ID: &str = "chatcmpl-0123456789abcdef0123456789abcdef";
/// With `PROMPT_TEXT_BYTES`, encodes to ~19 KiB, above 16 KiB (twice tonic's 8 KiB eager
/// buffer): up to 16 KiB the first growth lands on 16 KiB with or without
/// `encode_prompt_request`'s reservation, so deleting it moves pins only above 16 KiB.
pub const PROMPT_IDS_COUNT: usize = 3072;
pub const PROMPT_TEXT_BYTES: usize = 10 * 1024;
pub const SHORT_PROMPT_IDS_COUNT: usize = 256;
pub const SHORT_PROMPT_TEXT_BYTES: usize = 1024;
pub const MM_IDS_COUNT: usize = 64;
pub const MM_TEXT_BYTES: usize = 256;
pub const TENSOR_BYTES: usize = 64 * 1024;

pub const VLLM_GENERATE_PATH: &str = "/vllm.grpc.engine.VllmEngine/Generate";
pub const TOKENSPEED_GENERATE_PATH: &str =
    "/tokenspeed.grpc.scheduler.TokenSpeedScheduler/Generate";
pub const SGLANG_GENERATE_PATH: &str = "/sglang.grpc.scheduler.SglangScheduler/Generate";

pub fn prompt_ids(count: usize) -> Vec<u32> {
    (0..count as u32)
        .map(|i| i.wrapping_mul(2_654_435_761) % 150_000 + 10)
        .collect()
}

pub fn prompt_text(bytes: usize) -> String {
    "a rendered conversation ".repeat(bytes / 24 + 1)[..bytes].to_string()
}

pub fn prost_frame<M: Message>(message: &M) -> Bytes {
    let payload = message.encode_to_vec();
    let mut frame = Vec::with_capacity(5 + payload.len());
    frame.push(0);
    frame.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    frame.extend_from_slice(&payload);
    Bytes::from(frame)
}

fn vllm_text_request_sized(ids: usize, text_bytes: usize) -> vllm_proto::GenerateRequest {
    vllm_proto::GenerateRequest {
        request_id: REQUEST_ID.to_string(),
        input: Some(vllm_proto::generate_request::Input::Tokenized(
            vllm_proto::TokenizedInput {
                original_text: prompt_text(text_bytes),
                input_ids: prompt_ids(ids),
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

pub fn vllm_text_request() -> vllm_proto::GenerateRequest {
    vllm_text_request_sized(PROMPT_IDS_COUNT, PROMPT_TEXT_BYTES)
}

pub fn vllm_short_text_request() -> vllm_proto::GenerateRequest {
    vllm_text_request_sized(SHORT_PROMPT_IDS_COUNT, SHORT_PROMPT_TEXT_BYTES)
}

fn tokenspeed_text_request_sized(
    ids: usize,
    text_bytes: usize,
) -> tokenspeed_proto::GenerateRequest {
    tokenspeed_proto::GenerateRequest {
        request_id: REQUEST_ID.to_string(),
        tokenized: Some(tokenspeed_proto::TokenizedInput {
            input_ids: prompt_ids(ids),
            original_text: prompt_text(text_bytes),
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

pub fn tokenspeed_text_request() -> tokenspeed_proto::GenerateRequest {
    tokenspeed_text_request_sized(PROMPT_IDS_COUNT, PROMPT_TEXT_BYTES)
}

pub fn tokenspeed_short_text_request() -> tokenspeed_proto::GenerateRequest {
    tokenspeed_text_request_sized(SHORT_PROMPT_IDS_COUNT, SHORT_PROMPT_TEXT_BYTES)
}

fn trtllm_text_request_sized(ids: usize, text_bytes: usize) -> trtllm_proto::GenerateRequest {
    trtllm_proto::GenerateRequest {
        request_id: REQUEST_ID.to_string(),
        tokenized: Some(trtllm_proto::TokenizedInput {
            original_text: prompt_text(text_bytes),
            input_token_ids: prompt_ids(ids),
            ..Default::default()
        }),
        streaming: true,
        ..Default::default()
    }
}

pub fn trtllm_text_request() -> trtllm_proto::GenerateRequest {
    trtllm_text_request_sized(PROMPT_IDS_COUNT, PROMPT_TEXT_BYTES)
}

pub fn trtllm_short_text_request() -> trtllm_proto::GenerateRequest {
    trtllm_text_request_sized(SHORT_PROMPT_IDS_COUNT, SHORT_PROMPT_TEXT_BYTES)
}

fn sglang_text_request_sized(ids: usize, text_bytes: usize) -> sglang_proto::GenerateRequest {
    sglang_proto::GenerateRequest {
        request_id: REQUEST_ID.to_string(),
        tokenized: Some(sglang_proto::TokenizedInput {
            original_text: prompt_text(text_bytes),
            input_ids: prompt_ids(ids),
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

pub fn sglang_text_request() -> sglang_proto::GenerateRequest {
    sglang_text_request_sized(PROMPT_IDS_COUNT, PROMPT_TEXT_BYTES)
}

pub fn sglang_short_text_request() -> sglang_proto::GenerateRequest {
    sglang_text_request_sized(SHORT_PROMPT_IDS_COUNT, SHORT_PROMPT_TEXT_BYTES)
}

pub fn vllm_token_chunk() -> vllm_proto::GenerateResponse {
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

pub fn tokenspeed_token_chunk() -> tokenspeed_proto::GenerateResponse {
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

pub fn trtllm_token_chunk() -> trtllm_proto::GenerateResponse {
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

pub fn sglang_token_chunk() -> sglang_proto::GenerateResponse {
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

pub fn vllm_tensor_request(tensor: Bytes) -> vllm_proto::GenerateRequest {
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

pub fn tokenspeed_tensor_request(tensor: Bytes) -> tokenspeed_proto::GenerateRequest {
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

/// Populates `stop` and `stop_token_ids` (tags 21-22) after `multimodal_input` (tag 15) so
/// removing the media reservation in `SizedProstEncoder` forces a second buffer growth.
pub fn trtllm_tensor_request(tensor: Bytes) -> trtllm_proto::GenerateRequest {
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
        stop: vec!["<|eot_id|>".to_string()],
        stop_token_ids: vec![128_001, 128_009],
        ..Default::default()
    }
}

pub fn sglang_tensor_request(tensor: Bytes) -> sglang_proto::GenerateRequest {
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

#[expect(clippy::expect_used, reason = "harness stops on a broken frame")]
#[expect(clippy::panic, reason = "harness stops on an encoder error")]
pub fn encode_one_frame<Req, Resp>(message: Req) -> Bytes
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

pub struct RepeatingFrameBody {
    pub frame: Bytes,
    pub remaining: u64,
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

pub struct FramedClients {
    pub vllm: VllmEngineClient,
    pub tokenspeed: TokenSpeedSchedulerClient,
    pub sglang: SglangSchedulerClient,
    pub wire_rx: mpsc::UnboundedReceiver<(String, Vec<u8>)>,
    server: tokio::task::JoinHandle<()>,
    pub runtime: tokio::runtime::Runtime,
}

impl FramedClients {
    #[expect(
        clippy::expect_used,
        reason = "harness stops on loopback setup failure"
    )]
    pub fn start() -> Self {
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
                    let path = req.uri().path().to_owned();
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
                        let _ = tx.send((path, wire));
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

#[expect(
    clippy::panic,
    reason = "byte mismatch fails the wire-parity check loudly"
)]
pub fn assert_wire_bytes_eq(label: &str, actual: &[u8], expected: &[u8]) {
    if actual == expected {
        return;
    }
    let first_diff = actual
        .iter()
        .zip(expected.iter())
        .position(|(a, b)| a != b)
        .unwrap_or_else(|| actual.len().min(expected.len()));
    let actual_byte = actual.get(first_diff);
    let expected_byte = expected.get(first_diff);
    panic!(
        "{label}: wire bytes differ at byte {first_diff} (actual len {}, expected len {}, \
         actual={actual_byte:?}, expected={expected_byte:?})",
        actual.len(),
        expected.len()
    );
}
