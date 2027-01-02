//! The joined frames must be prost's encoding byte for byte: prost writes fields in field-number
//! order, and the tags below hand-mirror the protos' field numbers. Every message on a path is
//! destructured by an exhaustive pattern, so a new proto field stops this module from compiling
//! until the layout places it.

use std::{future::poll_fn, time::Duration};

use bytes::{BufMut, Bytes, BytesMut};
use http_body_util::{BodyExt, LengthLimitError, Limited, StreamBody};
use prost::{
    encoding::{encode_key, encode_varint, encoded_len_varint, key_len, string, WireType},
    Message,
};
use tonic::{
    client::GrpcService,
    codec::Streaming,
    codegen::http::{self, header::HeaderValue, Method, Request as HttpRequest, Version},
    metadata::MetadataMap,
    Response, Status,
};

use crate::{
    channel::Channel,
    codec::{encode_prompt_carrier, reserves_for, FrameDecoder, EAGER_BUFFER_BYTES},
    sglang_proto as sg,
    tokenspeed_scheduler::tokenspeed_proto as ts,
    vllm_proto as vllm,
};

const FRAME_MIN_BYTES: usize = 64 * 1024;

const PREFIX_BYTES: usize = 5;

struct Frames {
    scratch: BytesMut,
    frames: Vec<Bytes>,
}

impl Frames {
    fn for_message(len: usize, framed_bytes: usize) -> Result<Self, Status> {
        let prefix = prefix_of(len)?;
        let mut out = Self {
            scratch: BytesMut::with_capacity(PREFIX_BYTES + len - framed_bytes),
            frames: Vec::with_capacity(8),
        };
        out.scratch.put_u8(0);
        out.scratch.put_u32(prefix);
        Ok(out)
    }

    fn whole<M: Message + 'static>(mut message: M) -> Result<Vec<Bytes>, Status> {
        let mut scratch = if reserves_for(&message) {
            BytesMut::with_capacity(PREFIX_BYTES + message.encoded_len())
        } else {
            BytesMut::with_capacity(EAGER_BUFFER_BYTES)
        };
        scratch.put_bytes(0, PREFIX_BYTES);
        if !encode_prompt_carrier(&mut message, &mut scratch) {
            message.encode_raw(&mut scratch);
        }
        let prefix = prefix_of(scratch.len() - PREFIX_BYTES)?;
        scratch[1..PREFIX_BYTES].copy_from_slice(&prefix.to_be_bytes());
        Ok(vec![scratch.freeze()])
    }

    fn flush(&mut self) {
        if !self.scratch.is_empty() {
            self.frames.push(self.scratch.split().freeze());
        }
    }

    fn payload(&mut self, payload: Bytes) {
        self.flush();
        self.frames.push(payload);
    }

    fn length_delimited(&mut self, tag: u32, len: usize) {
        encode_key(tag, WireType::LengthDelimited, &mut self.scratch);
        encode_varint(len as u64, &mut self.scratch);
    }

    fn finish(mut self) -> Vec<Bytes> {
        self.flush();
        self.frames
    }
}

/// The refusal tonic's encoder gives a message longer than the four-byte prefix can carry.
fn prefix_of(len: usize) -> Result<u32, Status> {
    u32::try_from(len).map_err(|_| {
        Status::resource_exhausted(format!(
            "Cannot return body with more than 4GB of data: {len} bytes"
        ))
    })
}

/// prost writes the key as field 1 unless it is empty and the value as field 2 unless it is the
/// default.
fn map_entry_frames<M: Message>(
    tag: u32,
    key: String,
    value: M,
    out: &mut Frames,
    value_body: fn(M, &mut Frames),
) {
    let key_bytes = if key.is_empty() {
        0
    } else {
        string::encoded_len(1, &key)
    };
    let inner_len = value.encoded_len();
    let value_bytes = if inner_len == 0 {
        0
    } else {
        key_len(2) + encoded_len_varint(inner_len as u64) + inner_len
    };
    out.length_delimited(tag, key_bytes + value_bytes);
    if key_bytes != 0 {
        string::encode(1, &key, &mut out.scratch);
    }
    if inner_len != 0 {
        out.length_delimited(2, inner_len);
        value_body(value, out);
    }
}

pub(crate) fn tokenspeed_frames(req: ts::GenerateRequest) -> Result<Vec<Bytes>, Status> {
    let framed_bytes: usize = req
        .mm_inputs
        .as_ref()
        .map_or(0, |mm| mm.items.iter().filter_map(framed_payload_len).sum());
    if framed_bytes == 0 {
        return Frames::whole(req);
    }
    let mut out = Frames::for_message(req.encoded_len(), framed_bytes)?;
    let mm_len = req.mm_inputs.as_ref().map_or(0, Message::encoded_len);
    // Exhaustive: a field added to the message does not compile until the layout places it.
    let ts::GenerateRequest {
        request_id,
        tokenized,
        sampling_params,
        return_logprob,
        logprob_start_len,
        top_logprobs_num,
        token_ids_logprob,
        stream,
        mm_inputs,
        encode_bootstrap_info,
        kv_bootstrap_info,
        data_parallel_rank,
        peer_prefix_hint,
    } = req;
    // Fields 1-8, in prost's order, moved.
    ts::GenerateRequest {
        request_id,
        tokenized,
        sampling_params,
        return_logprob,
        logprob_start_len,
        top_logprobs_num,
        token_ids_logprob,
        stream,
        ..Default::default()
    }
    .encode_raw(&mut out.scratch);
    out.length_delimited(9, mm_len);
    let items = match mm_inputs {
        Some(ts::MultimodalInputs { items }) => items,
        None => Vec::new(),
    };
    for item in items {
        item_frames(item, &mut out);
    }
    // Fields 10-13.
    ts::GenerateRequest {
        encode_bootstrap_info,
        kv_bootstrap_info,
        data_parallel_rank,
        peer_prefix_hint,
        ..Default::default()
    }
    .encode_raw(&mut out.scratch);
    Ok(out.finish())
}

fn item_frames(item: ts::MultimodalItem, out: &mut Frames) {
    let item_len = item.encoded_len();
    let tensor_len = item.encoder_input.as_ref().map_or(0, Message::encoded_len);
    let ts::MultimodalItem {
        modality,
        content_hash,
        encoder_input,
        model_specific_tensors,
        placeholders,
        placeholder_token_id,
    } = item;
    let (tensor, payload) = match encoder_input {
        Some(ts::TensorData {
            shape,
            dtype,
            payload: Some(ts::tensor_data::Payload::Inline(bytes)),
        }) if frames_its_own(&bytes) => (
            ts::TensorData {
                shape,
                dtype,
                payload: None,
            },
            bytes,
        ),
        encoder_input => {
            let item = ts::MultimodalItem {
                modality,
                content_hash,
                encoder_input,
                model_specific_tensors,
                placeholders,
                placeholder_token_id,
            };
            out.length_delimited(1, item_len);
            item.encode_raw(&mut out.scratch);
            return;
        }
    };
    out.length_delimited(1, item_len);
    ts::MultimodalItem {
        modality,
        content_hash,
        ..Default::default()
    }
    .encode_raw(&mut out.scratch);
    // The payload oneof is the tensor's last field, so it follows the tensor's other fields.
    out.length_delimited(3, tensor_len);
    tensor.encode_raw(&mut out.scratch);
    out.length_delimited(3, payload.len());
    out.payload(payload);
    ts::MultimodalItem {
        model_specific_tensors,
        placeholders,
        placeholder_token_id,
        ..Default::default()
    }
    .encode_raw(&mut out.scratch);
}

fn frames_its_own(bytes: &Bytes) -> bool {
    bytes.len() >= FRAME_MIN_BYTES
}

fn framed_payload_len(item: &ts::MultimodalItem) -> Option<usize> {
    match item.encoder_input.as_ref()?.payload.as_ref()? {
        ts::tensor_data::Payload::Inline(bytes) if frames_its_own(bytes) => Some(bytes.len()),
        _ => None,
    }
}

pub(crate) fn vllm_frames(req: vllm::GenerateRequest) -> Result<Vec<Bytes>, Status> {
    let framed_bytes = req.mm_inputs.as_ref().map_or(0, framed_inputs_len)
        + req
            .extra_mm_inputs
            .iter()
            .map(framed_inputs_len)
            .sum::<usize>();
    if framed_bytes == 0 {
        return Frames::whole(req);
    }
    let mut out = Frames::for_message(req.encoded_len(), framed_bytes)?;
    // Exhaustive: a field added to the message does not compile until the layout places it.
    let vllm::GenerateRequest {
        request_id,
        input,
        sampling_params,
        stream,
        kv_transfer_params,
        mm_inputs,
        kv_transfer_params_json,
        data_parallel_rank,
        media_refs,
        extra_mm_inputs,
        ec_transfer_params_json,
        chat_template_kwargs_json,
        cache_salt,
    } = req;
    vllm::GenerateRequest {
        request_id,
        sampling_params,
        stream,
        kv_transfer_params,
        input,
        ..Default::default()
    }
    .encode_raw(&mut out.scratch);
    if let Some(inputs) = mm_inputs {
        out.length_delimited(7, inputs.encoded_len());
        inputs_frames(inputs, &mut out);
    }
    vllm::GenerateRequest {
        kv_transfer_params_json,
        data_parallel_rank,
        media_refs,
        ..Default::default()
    }
    .encode_raw(&mut out.scratch);
    for inputs in extra_mm_inputs {
        out.length_delimited(11, inputs.encoded_len());
        inputs_frames(inputs, &mut out);
    }
    vllm::GenerateRequest {
        ec_transfer_params_json,
        chat_template_kwargs_json,
        cache_salt,
        ..Default::default()
    }
    .encode_raw(&mut out.scratch);
    Ok(out.finish())
}

/// One media input of a vLLM request, its field key and length already written.
fn inputs_frames(inputs: vllm::MultimodalInputs, out: &mut Frames) {
    if framed_inputs_len(&inputs) == 0 {
        inputs.encode_raw(&mut out.scratch);
        return;
    }
    let vllm::MultimodalInputs {
        pixel_values,
        model_specific_tensors,
        im_token_id,
        mm_placeholders,
        mm_hashes,
        batched_keys,
        flat_keys,
        keep_on_cpu_keys,
        modality,
        encoder_input_key,
    } = inputs;
    if let Some(tensor) = pixel_values {
        out.length_delimited(2, tensor.encoded_len());
        tensor_body(tensor, out);
    }
    for (key, tensor) in model_specific_tensors {
        map_entry_frames(3, key, tensor, out, tensor_body);
    }
    vllm::MultimodalInputs {
        im_token_id,
        mm_placeholders,
        mm_hashes,
        batched_keys,
        flat_keys,
        keep_on_cpu_keys,
        modality,
        encoder_input_key,
        ..Default::default()
    }
    .encode_raw(&mut out.scratch);
}

/// The payload oneof is the vLLM tensor's first field, so it comes before shape and dtype.
fn tensor_body(tensor: vllm::TensorData, out: &mut Frames) {
    match tensor {
        vllm::TensorData {
            shape,
            dtype,
            payload: Some(vllm::tensor_data::Payload::Inline(bytes)),
        } if frames_its_own(&bytes) => {
            out.length_delimited(1, bytes.len());
            out.payload(bytes);
            vllm::TensorData {
                shape,
                dtype,
                payload: None,
            }
            .encode_raw(&mut out.scratch);
        }
        tensor => tensor.encode_raw(&mut out.scratch),
    }
}

fn framed_inputs_len(inputs: &vllm::MultimodalInputs) -> usize {
    inputs.pixel_values.as_ref().map_or(0, framed_tensor_len)
        + inputs
            .model_specific_tensors
            .values()
            .map(framed_tensor_len)
            .sum::<usize>()
}

fn framed_tensor_len(tensor: &vllm::TensorData) -> usize {
    match &tensor.payload {
        Some(vllm::tensor_data::Payload::Inline(bytes)) if frames_its_own(bytes) => bytes.len(),
        _ => 0,
    }
}

pub(crate) fn sglang_frames(req: sg::GenerateRequest) -> Result<Vec<Bytes>, Status> {
    let framed_bytes = req.mm_inputs.as_deref().map_or(0, sglang_framed_inputs_len)
        + req
            .extra_mm_inputs
            .iter()
            .map(sglang_framed_inputs_len)
            .sum::<usize>();
    if framed_bytes == 0 {
        return Frames::whole(req);
    }
    let mut out = Frames::for_message(req.encoded_len(), framed_bytes)?;
    // Exhaustive: a field added to the message does not compile until the layout places it.
    let sg::GenerateRequest {
        request_id,
        tokenized,
        mm_inputs,
        sampling_params,
        return_logprob,
        logprob_start_len,
        top_logprobs_num,
        token_ids_logprob,
        return_hidden_states,
        disaggregated_params,
        custom_logit_processor,
        timestamp,
        log_metrics,
        input_embeds,
        lora_id,
        data_parallel_rank,
        stream,
        require_reasoning,
        return_media_identity,
        media_identity,
        extra_mm_inputs,
        prepared_control,
        prepared_input,
        cache_partition,
    } = req;
    sg::GenerateRequest {
        request_id,
        tokenized,
        ..Default::default()
    }
    .encode_raw(&mut out.scratch);
    if let Some(inputs) = mm_inputs {
        out.length_delimited(3, inputs.encoded_len());
        sglang_inputs_frames(*inputs, &mut out);
    }
    sg::GenerateRequest {
        sampling_params,
        return_logprob,
        logprob_start_len,
        top_logprobs_num,
        token_ids_logprob,
        return_hidden_states,
        disaggregated_params,
        custom_logit_processor,
        timestamp,
        log_metrics,
        input_embeds,
        lora_id,
        data_parallel_rank,
        stream,
        require_reasoning,
        return_media_identity,
        media_identity,
        ..Default::default()
    }
    .encode_raw(&mut out.scratch);
    for inputs in extra_mm_inputs {
        out.length_delimited(21, inputs.encoded_len());
        sglang_inputs_frames(inputs, &mut out);
    }
    sg::GenerateRequest {
        prepared_control,
        prepared_input,
        cache_partition,
        ..Default::default()
    }
    .encode_raw(&mut out.scratch);
    Ok(out.finish())
}

/// One media input of an SGLang request, its field key and length already written.
fn sglang_inputs_frames(inputs: sg::MultimodalInputs, out: &mut Frames) {
    if sglang_framed_inputs_len(&inputs) == 0 {
        inputs.encode_raw(&mut out.scratch);
        return;
    }
    let sg::MultimodalInputs {
        image_urls,
        video_urls,
        audio_urls,
        pixel_values,
        image_data,
        video_data,
        audio_data,
        modalities,
        model_specific_tensors,
        im_token_id,
        mm_placeholders,
        feature_hash,
    } = inputs;
    sg::MultimodalInputs {
        image_urls,
        video_urls,
        audio_urls,
        ..Default::default()
    }
    .encode_raw(&mut out.scratch);
    if let Some(tensor) = pixel_values {
        out.length_delimited(4, tensor.encoded_len());
        sglang_tensor_body(tensor, out);
    }
    // The raw media lists are owned byte vectors, not shared buffers; they stay in the scratch.
    sg::MultimodalInputs {
        image_data,
        video_data,
        audio_data,
        modalities,
        ..Default::default()
    }
    .encode_raw(&mut out.scratch);
    for (key, tensor) in model_specific_tensors {
        map_entry_frames(9, key, tensor, out, sglang_tensor_body);
    }
    sg::MultimodalInputs {
        im_token_id,
        mm_placeholders,
        feature_hash,
        ..Default::default()
    }
    .encode_raw(&mut out.scratch);
}

/// The payload is the SGLang tensor's first field, a plain bytes field.
fn sglang_tensor_body(tensor: sg::TensorData, out: &mut Frames) {
    if !frames_its_own(&tensor.data) {
        tensor.encode_raw(&mut out.scratch);
        return;
    }
    let sg::TensorData { data, shape, dtype } = tensor;
    out.length_delimited(1, data.len());
    out.payload(data);
    // An empty bytes field is not written, so the copy holds the two fields
    // after the payload alone.
    sg::TensorData {
        data: Bytes::new(),
        shape,
        dtype,
    }
    .encode_raw(&mut out.scratch);
}

fn sglang_framed_inputs_len(inputs: &sg::MultimodalInputs) -> usize {
    inputs
        .pixel_values
        .as_ref()
        .map_or(0, sglang_framed_tensor_len)
        + inputs
            .model_specific_tensors
            .values()
            .map(sglang_framed_tensor_len)
            .sum::<usize>()
}

fn sglang_framed_tensor_len(tensor: &sg::TensorData) -> usize {
    if frames_its_own(&tensor.data) {
        tensor.data.len()
    } else {
        0
    }
}

pub(crate) async fn call_with_frames<R>(
    channel: &Channel,
    path: &'static str,
    headers: http::HeaderMap,
    frames: Vec<Bytes>,
    max_decoding_message_size: Option<usize>,
) -> Result<Response<Streaming<R>>, Status>
where
    R: Message + Default + Send + 'static,
{
    let body = tonic::body::Body::new(StreamBody::new(futures::stream::iter(
        frames
            .into_iter()
            .map(|frame| Ok::<_, Status>(http_body::Frame::data(frame))),
    )));
    let request = call_request(path, headers, body)?;
    let mut channel = channel.clone();
    poll_fn(|cx| GrpcService::<tonic::body::Body>::poll_ready(&mut channel, cx))
        .await
        .map_err(|error| Status::unknown(format!("Service was not ready: {error}")))?;
    let response = GrpcService::<tonic::body::Body>::call(&mut channel, request)
        .await
        .map_err(Status::from_error)?;
    response_stream(response, max_decoding_message_size).await
}

/// The constant `path` is read in place: text given to a request builder is parsed into a heap copy
/// the channel's clone turns into a shared buffer, two allocations a call.
fn call_request<B>(
    path: &'static str,
    headers: http::HeaderMap,
    body: B,
) -> Result<HttpRequest<B>, Status> {
    let path = http::uri::PathAndQuery::from_maybe_shared(Bytes::from_static(path.as_bytes()))
        .map_err(|error| Status::internal(format!("framed request: {error}")))?;
    let mut request = HttpRequest::new(body);
    *request.method_mut() = Method::POST;
    *request.uri_mut() = http::Uri::from(path);
    *request.version_mut() = Version::HTTP_2;
    let request_headers = request.headers_mut();
    *request_headers = headers;
    request_headers.insert(http::header::TE, HeaderValue::from_static("trailers"));
    request_headers.insert(
        http::header::CONTENT_TYPE,
        HeaderValue::from_static("application/grpc"),
    );
    Ok(request)
}

const MAX_ERROR_BODY_BYTES: usize = 64 * 1024;
/// A status in the headers is a trailers-only response: the error it names, or an empty stream when
/// OK. Non-200 HTTP responses check bounded trailers and fail before returning an accepted stream.
async fn response_stream<B, R>(
    response: http::Response<B>,
    max_decoding_message_size: Option<usize>,
) -> Result<Response<Streaming<R>>, Status>
where
    B: http_body::Body + Send + 'static,
    B::Data: Send,
    B::Error: Into<Box<dyn std::error::Error + Send + Sync>> + Send,
    R: Message + Default + Send + 'static,
{
    let decoder = FrameDecoder::<R>::default();
    let (head, body) = response.into_parts();
    let stream = if let Some(status) = Status::from_header_map(&head.headers) {
        if status.code() != tonic::Code::Ok {
            return Err(status);
        }
        if head.status != http::StatusCode::OK {
            return Err(non_200_error::<B>(head, None).await);
        }
        Streaming::new_empty(decoder, body)
    } else if head.status != http::StatusCode::OK {
        return Err(non_200_error(head, Some(body)).await);
    } else {
        Streaming::new_response(decoder, body, head.status, None, max_decoding_message_size)
    };
    Ok(Response::from_parts(
        MetadataMap::from_headers(head.headers),
        stream,
        head.extensions,
    ))
}

async fn non_200_error<B: http_body::Body>(head: http::response::Parts, body: Option<B>) -> Status
where
    B::Error: Into<Box<dyn std::error::Error + Send + Sync>>,
{
    use tonic::Code;
    let mut missing = body.is_some();
    let wait = head.headers.get("content-type").map_or(Some(false), |v| {
        let b = v.as_bytes();
        let m = b[..b.iter().position(|&c| c == b';').unwrap_or(b.len())].trim_ascii();
        let ok = m.len() >= 16 && m[..16].eq_ignore_ascii_case(b"application/grpc");
        (ok && matches!(m.get(16), None | Some(b'+'))).then_some(true)
    });
    if let (Some(wait), Some(body)) = (wait, body.filter(|b| !b.is_end_stream())) {
        let r = Limited::new(body, MAX_ERROR_BODY_BYTES).collect();
        match if wait {
            tokio::time::timeout(Duration::from_secs(2), r).await.ok()
        } else {
            futures::FutureExt::now_or_never(r)
        } {
            Some(Ok(c)) => match c.trailers().and_then(Status::from_header_map) {
                Some(s) if s.code() != Code::Ok => return s,
                Some(_) => missing = false,
                None => {}
            },
            Some(Err(e)) if !e.is::<LengthLimitError>() => return Status::from_error(e),
            Some(Err(_)) | None => {}
        }
    }
    let n = head.status.as_u16();
    let code = match n {
        400 => Code::Internal,
        401 => Code::Unauthenticated,
        403 => Code::PermissionDenied,
        404 => Code::Unimplemented,
        429 | 502 | 503 | 504 => Code::Unavailable,
        _ => Code::Unknown,
    };
    let msg = if missing {
        format!("grpc-status header missing, mapped from HTTP status code {n}")
    } else {
        format!("unexpected HTTP status code {n}")
    };
    Status::with_metadata(code, msg, MetadataMap::from_headers(head.headers))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::{codec::scratch_capacity, common_proto::ShmHandle};

    const CLASS_1080P: usize = 1920 * 1080 * 3 * 4;
    const CLASS_4K: usize = 4096 * 2304 * 3 * 4;

    fn inline_item(fill: u8, len: usize) -> ts::MultimodalItem {
        ts::MultimodalItem {
            content_hash: vec![fill; 4],
            encoder_input: Some(ts::TensorData {
                shape: vec![1, (len / 4) as u32],
                dtype: "float32".into(),
                payload: Some(ts::tensor_data::Payload::Inline(Bytes::from(vec![
                    fill;
                    len
                ]))),
            }),
            placeholder_token_id: Some(7),
            ..Default::default()
        }
    }

    fn shm_item() -> ts::MultimodalItem {
        ts::MultimodalItem {
            content_hash: vec![9; 4],
            encoder_input: Some(ts::TensorData {
                shape: vec![3, 224, 224],
                dtype: "bfloat16".into(),
                payload: Some(ts::tensor_data::Payload::Shm(ShmHandle {
                    name: "/smg-encoder-input".into(),
                    offset: 4096,
                    nbytes: 301_056,
                    owner_id: "gateway".into(),
                })),
            }),
            ..Default::default()
        }
    }

    fn request(items: Vec<ts::MultimodalItem>) -> ts::GenerateRequest {
        ts::GenerateRequest {
            request_id: "r".into(),
            mm_inputs: Some(ts::MultimodalInputs { items }),
            ..Default::default()
        }
    }

    fn request_with_every_field() -> ts::GenerateRequest {
        let mut item = inline_item(1, FRAME_MIN_BYTES + 3);
        item.modality = 1;
        item.model_specific_tensors = HashMap::from([(
            "image_grid_thw".to_string(),
            ts::TensorData {
                shape: vec![1, 3],
                dtype: "int64".into(),
                payload: Some(ts::tensor_data::Payload::Inline(Bytes::from(vec![0u8; 24]))),
            },
        )]);
        item.placeholders = vec![ts::PlaceholderRange {
            offset: 3,
            length: 64,
        }];
        ts::GenerateRequest {
            request_id: "every-field".into(),
            tokenized: Some(ts::TokenizedInput::default()),
            sampling_params: Some(ts::SamplingParams::default()),
            return_logprob: true,
            logprob_start_len: Some(2),
            top_logprobs_num: 5,
            token_ids_logprob: vec![11, 12],
            stream: true,
            mm_inputs: Some(ts::MultimodalInputs {
                items: vec![item, shm_item()],
            }),
            encode_bootstrap_info: Some(ts::EncodeBootstrapInfo::default()),
            kv_bootstrap_info: Some(ts::KvBootstrapInfo {
                bootstrap_host: "decode-0".into(),
                bootstrap_port: 8998,
                bootstrap_room: 42,
            }),
            data_parallel_rank: Some(1),
            peer_prefix_hint: Some(ts::PeerPrefixHint {
                holder: "10.0.0.2:7100/1".into(),
                expected_tokens: 4096,
            }),
        }
    }

    fn joined(frames: &[Bytes]) -> (u32, Vec<u8>) {
        let all: Vec<u8> = frames.iter().flat_map(|f| f.iter().copied()).collect();
        assert_eq!(all[0], 0, "no compression flag");
        let len = u32::from_be_bytes([all[1], all[2], all[3], all[4]]);
        (len, all[5..].to_vec())
    }

    fn frames_of(req: &ts::GenerateRequest) -> Vec<Bytes> {
        tokenspeed_frames(req.clone()).expect("a request the prefix can carry")
    }

    fn first_payload(req: &ts::GenerateRequest) -> &Bytes {
        match &req.mm_inputs.as_ref().unwrap().items[0]
            .encoder_input
            .as_ref()
            .unwrap()
            .payload
        {
            Some(ts::tensor_data::Payload::Inline(bytes)) => bytes,
            _ => panic!("an inline payload"),
        }
    }

    fn assert_identical<M>(req: &M, frames: &[Bytes])
    where
        M: Message + Default + PartialEq + std::fmt::Debug,
    {
        let (len, body) = joined(frames);
        assert_eq!(len as usize, req.encoded_len(), "the length prefix");
        assert!(
            body == req.encode_to_vec(),
            "the body is not prost's encoding byte for byte"
        );
        let decoded = M::decode(body.as_slice()).expect("the body decodes");
        assert_eq!(&decoded, req);
    }

    #[test]
    fn a_request_without_media_is_one_frame_of_the_plain_encoding() {
        let req = ts::GenerateRequest {
            request_id: "text".into(),
            stream: true,
            ..Default::default()
        };
        let frames = frames_of(&req);
        assert_eq!(frames.len(), 1);
        assert_identical(&req, &frames);
    }

    #[test]
    fn payloads_below_the_frame_size_stay_inline_in_one_frame() {
        let req = request(vec![
            inline_item(1, 10),
            inline_item(2, FRAME_MIN_BYTES - 1),
        ]);
        let frames = frames_of(&req);
        assert_eq!(frames.len(), 1);
        assert_identical(&req, &frames);
    }

    #[test]
    fn one_large_part_rides_as_its_own_frame_and_shares_its_memory() {
        let req = request(vec![inline_item(1, CLASS_1080P)]);
        let frames = frames_of(&req);
        assert_eq!(frames.len(), 3, "prefix and head, the payload, the tail");
        assert_eq!(
            frames[1].as_ptr(),
            first_payload(&req).as_ptr(),
            "the payload frame is the payload's memory"
        );
        assert_eq!(frames[1].len(), CLASS_1080P);
        assert_identical(&req, &frames);
    }

    #[test]
    fn many_parts_keep_their_order_with_small_and_shared_memory_parts_between() {
        let req = request(vec![
            inline_item(1, FRAME_MIN_BYTES + 3),
            inline_item(2, 10),
            shm_item(),
            inline_item(3, FRAME_MIN_BYTES),
        ]);
        let frames = frames_of(&req);
        assert_eq!(
            frames.len(),
            5,
            "prefix and head, payload, the middle, payload, tail"
        );
        assert_identical(&req, &frames);
    }

    #[test]
    fn every_field_set_keeps_prosts_field_order_around_the_media_path() {
        let req = request_with_every_field();
        let frames = frames_of(&req);
        assert_eq!(frames.len(), 3);
        assert_identical(&req, &frames);
    }

    #[test]
    fn a_plain_request_is_one_frame_of_exactly_its_length() {
        let req = request_with_every_field();
        let plain = ts::GenerateRequest {
            mm_inputs: None,
            ..req
        };
        let frames = frames_of(&plain);
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].len(), PREFIX_BYTES + plain.encoded_len());
        assert_identical(&plain, &frames);
    }

    fn prompt() -> ts::TokenizedInput {
        ts::TokenizedInput {
            input_ids: (0..1_114u32)
                .map(|i| i.wrapping_mul(2_654_435_761) % 150_000 + 10)
                .collect(),
            original_text: "a rendered conversation ".repeat(175),
        }
    }

    /// On a fresh thread the one-pass writer's scratch holds its packed ids afterwards.
    #[test]
    fn a_text_only_prompt_is_one_frame_through_the_one_pass_writer() {
        std::thread::spawn(|| {
            let req = ts::GenerateRequest {
                request_id: "chatcmpl-0123456789abcdef".into(),
                tokenized: Some(prompt()),
                sampling_params: Some(ts::SamplingParams::default()),
                stream: true,
                ..Default::default()
            };
            let frames = frames_of(&req);
            assert_eq!(frames.len(), 1);
            assert_eq!(frames[0].len(), PREFIX_BYTES + req.encoded_len());
            assert_identical(&req, &frames);
            let ids = scratch_capacity();
            assert!(ids > 0, "the one-pass writer packed the ids: {ids}");
        })
        .join()
        .expect("the text-only pin holds");
    }

    #[test]
    fn a_request_with_media_never_reaches_the_one_pass_writer() {
        std::thread::spawn(|| {
            for items in [
                vec![inline_item(1, CLASS_1080P)],
                vec![inline_item(2, FRAME_MIN_BYTES - 1)],
                vec![shm_item()],
            ] {
                let req = ts::GenerateRequest {
                    tokenized: Some(prompt()),
                    ..request(items)
                };
                assert_identical(&req, &frames_of(&req));
            }
            assert_eq!(scratch_capacity(), 0);
        })
        .join()
        .expect("the media pin holds");
    }

    fn trailers_only(status: &str, message: Option<&str>) -> http::Response<tonic::body::Body> {
        let mut response = http::Response::builder()
            .status(200)
            .header("content-type", "application/grpc")
            .header("grpc-status", status);
        if let Some(message) = message {
            response = response.header("grpc-message", message);
        }
        response.body(tonic::body::Body::empty()).unwrap()
    }

    #[tokio::test]
    async fn a_trailers_only_ok_response_keeps_metadata_on_the_empty_stream() {
        use crate::vllm_engine::RANKED_LOGPROBS_HEADER;

        let mut wire = trailers_only("0", None);
        wire.headers_mut()
            .insert(RANKED_LOGPROBS_HEADER, HeaderValue::from_static("1"));
        let response = response_stream::<_, vllm::GenerateResponse>(wire, None)
            .await
            .expect("an OK status in the headers is not an error");
        assert_eq!(
            response
                .metadata()
                .get(RANKED_LOGPROBS_HEADER)
                .expect("version"),
            "1"
        );
        let mut stream = response.into_inner();
        assert!(
            stream.message().await.expect("a clean end").is_none(),
            "no message, no error"
        );
    }

    #[tokio::test]
    async fn a_trailers_only_error_is_the_status_it_names() {
        let error = response_stream::<_, ts::GenerateResponse>(
            trailers_only("14", Some("engine away")),
            None,
        )
        .await
        .expect_err("the status in the headers");
        assert_eq!(error.code(), tonic::Code::Unavailable);
        assert_eq!(error.message(), "engine away");
    }

    #[tokio::test]
    async fn non_200_response_without_grpc_status_is_rejected_at_headers() {
        for (http_status, expected_code) in [
            (http::StatusCode::BAD_REQUEST, tonic::Code::Internal),
            (http::StatusCode::UNAUTHORIZED, tonic::Code::Unauthenticated),
            (http::StatusCode::FORBIDDEN, tonic::Code::PermissionDenied),
            (http::StatusCode::NOT_FOUND, tonic::Code::Unimplemented),
            (
                http::StatusCode::TOO_MANY_REQUESTS,
                tonic::Code::Unavailable,
            ),
            (http::StatusCode::BAD_GATEWAY, tonic::Code::Unavailable),
            (
                http::StatusCode::SERVICE_UNAVAILABLE,
                tonic::Code::Unavailable,
            ),
            (http::StatusCode::GATEWAY_TIMEOUT, tonic::Code::Unavailable),
            (
                http::StatusCode::INTERNAL_SERVER_ERROR,
                tonic::Code::Unknown,
            ),
        ] {
            let wire = http::Response::builder()
                .status(http_status)
                .body(tonic::body::Body::empty())
                .unwrap();
            let err = response_stream::<_, vllm::GenerateResponse>(wire, None)
                .await
                .expect_err("non-200 HTTP response without grpc-status must fail at headers");
            assert_eq!(err.code(), expected_code, "status {http_status}");
            assert_eq!(
                err.message(),
                format!(
                    "grpc-status header missing, mapped from HTTP status code {}",
                    http_status.as_u16()
                )
            );
        }

        let with_grpc_err = http::Response::builder()
            .status(http::StatusCode::SERVICE_UNAVAILABLE)
            .header("grpc-status", "8")
            .header("grpc-message", "quota")
            .body(tonic::body::Body::empty())
            .unwrap();
        let err = response_stream::<_, vllm::GenerateResponse>(with_grpc_err, None)
            .await
            .expect_err("non-OK grpc-status takes precedence on non-200 HTTP");
        assert_eq!(err.code(), tonic::Code::ResourceExhausted);
        assert_eq!(err.message(), "quota");

        let bogus_ok = http::Response::builder()
            .status(http::StatusCode::SERVICE_UNAVAILABLE)
            .header("grpc-status", "0")
            .body(tonic::body::Body::empty())
            .unwrap();
        let err = response_stream::<_, vllm::GenerateResponse>(bogus_ok, None)
            .await
            .expect_err("non-200 HTTP with grpc-status 0 must not return an OK stream");
        assert_eq!(err.code(), tonic::Code::Unavailable);
    }

    #[tokio::test]
    async fn non_200_response_prefers_error_trailers_with_bounded_reads() {
        let with_trailers =
            |status: http::StatusCode, chunks: Vec<Bytes>, trailers: http::HeaderMap| {
                let mut frames: Vec<Result<http_body::Frame<Bytes>, Status>> = chunks
                    .into_iter()
                    .map(|b| Ok(http_body::Frame::data(b)))
                    .collect();
                frames.push(Ok(http_body::Frame::trailers(trailers)));
                let body = tonic::body::Body::new(StreamBody::new(futures::stream::iter(frames)));
                http::Response::builder()
                    .status(status)
                    .header("content-type", "application/grpc")
                    .body(body)
                    .unwrap()
            };

        let mut trailers = http::HeaderMap::new();
        trailers.insert("grpc-status", HeaderValue::from_static("3"));
        trailers.insert("grpc-message", HeaderValue::from_static("bad prompt"));
        let wire = with_trailers(http::StatusCode::BAD_REQUEST, vec![], trailers.clone());
        let err = response_stream::<_, vllm::GenerateResponse>(wire, None)
            .await
            .expect_err("HTTP 400 with InvalidArgument trailers must return Err");
        assert_eq!(err.code(), tonic::Code::InvalidArgument);
        assert_eq!(err.message(), "bad prompt");

        let wire = with_trailers(
            http::StatusCode::BAD_REQUEST,
            vec![Bytes::from_static(b"small error body")],
            trailers,
        );
        let err = response_stream::<_, vllm::GenerateResponse>(wire, None)
            .await
            .expect_err("HTTP 400 with bounded body and InvalidArgument trailers");
        assert_eq!(err.code(), tonic::Code::InvalidArgument);
        assert_eq!(err.message(), "bad prompt");

        let mut ok_trailers = http::HeaderMap::new();
        ok_trailers.insert("grpc-status", HeaderValue::from_static("0"));
        let wire = with_trailers(http::StatusCode::SERVICE_UNAVAILABLE, vec![], ok_trailers);
        let err = response_stream::<_, vllm::GenerateResponse>(wire, None)
            .await
            .expect_err("HTTP 503 with grpc-status 0 trailer must still fail");
        assert_eq!(err.code(), tonic::Code::Unavailable);

        let mut big_trailers = http::HeaderMap::new();
        big_trailers.insert("grpc-status", HeaderValue::from_static("3"));
        let wire = with_trailers(
            http::StatusCode::SERVICE_UNAVAILABLE,
            vec![Bytes::from(vec![b'x'; MAX_ERROR_BODY_BYTES + 1])],
            big_trailers,
        );
        let err = response_stream::<_, vllm::GenerateResponse>(wire, None)
            .await
            .expect_err("oversized non-200 body must stop at byte limit");
        assert_eq!(err.code(), tonic::Code::Unavailable);
        assert!(!crate::is_transport_failure(&err));

        tokio::time::pause();
        let pending_body = tonic::body::Body::new(StreamBody::new(futures::stream::pending::<
            Result<http_body::Frame<Bytes>, Status>,
        >()));
        let wire = http::Response::builder()
            .status(http::StatusCode::SERVICE_UNAVAILABLE)
            .header("content-type", "application/grpc")
            .body(pending_body)
            .unwrap();
        let err = response_stream::<_, vllm::GenerateResponse>(wire, None)
            .await
            .expect_err("stalled non-200 gRPC body must time out and fall back to HTTP status");
        assert_eq!(err.code(), tonic::Code::Unavailable);
        assert!(!crate::is_transport_failure(&err));
    }

    #[tokio::test(start_paused = true)]
    async fn non_200_non_grpc_stalled_body_rejects_immediately() {
        let start = tokio::time::Instant::now();
        for content_type in [Some("text/plain"), Some("text/html; charset=utf-8"), None] {
            let pending_body = tonic::body::Body::new(StreamBody::new(futures::stream::pending::<
                Result<http_body::Frame<Bytes>, Status>,
            >()));
            let mut builder =
                http::Response::builder().status(http::StatusCode::SERVICE_UNAVAILABLE);
            if let Some(ct) = content_type {
                builder = builder.header("content-type", ct);
            }
            let wire = builder.body(pending_body).unwrap();
            let err = response_stream::<_, vllm::GenerateResponse>(wire, None)
                .await
                .expect_err("non-gRPC non-200 must reject immediately");
            assert_eq!(err.code(), tonic::Code::Unavailable, "ct={content_type:?}");
            assert_eq!(
                tokio::time::Instant::now(),
                start,
                "non-gRPC non-200 must not wait for stalled body (ct={content_type:?})"
            );
        }

        let mut trailers = http::HeaderMap::new();
        trailers.insert("grpc-status", HeaderValue::from_static("3"));
        trailers.insert("grpc-message", HeaderValue::from_static("bad proto"));
        let frames: Vec<Result<http_body::Frame<Bytes>, Status>> =
            vec![Ok(http_body::Frame::trailers(trailers))];
        let body = tonic::body::Body::new(StreamBody::new(futures::stream::iter(frames)));
        let wire = http::Response::builder()
            .status(http::StatusCode::BAD_REQUEST)
            .header("content-type", "application/grpc+proto; charset=utf-8")
            .body(body)
            .unwrap();
        let err = response_stream::<_, vllm::GenerateResponse>(wire, None)
            .await
            .expect_err("application/grpc+proto non-200 must still inspect trailers");
        assert_eq!(err.code(), tonic::Code::InvalidArgument);
        assert_eq!(err.message(), "bad proto");
    }

    #[tokio::test]
    async fn non_200_missing_content_type_preserves_ready_trailers_and_resets() {
        use tokio::net::TcpListener;

        let mut trailers = http::HeaderMap::new();
        trailers.insert("grpc-status", HeaderValue::from_static("14"));
        trailers.insert("grpc-message", HeaderValue::from_static("upstream down"));
        let frames: Vec<Result<http_body::Frame<Bytes>, Status>> = vec![
            Ok(http_body::Frame::data(Bytes::from_static(
                b"0123456789abcdef",
            ))),
            Ok(http_body::Frame::trailers(trailers.clone())),
        ];
        let body = tonic::body::Body::new(StreamBody::new(futures::stream::iter(frames)));
        let wire = http::Response::builder()
            .status(http::StatusCode::NOT_FOUND)
            .body(body)
            .unwrap();
        let err = response_stream::<_, vllm::GenerateResponse>(wire, None)
            .await
            .expect_err("HTTP 404 without content-type must inspect ready trailers");
        assert_eq!(
            err.code(),
            tonic::Code::Unavailable,
            "missing content-type with ready grpc-status 14 trailer must return Unavailable, not Unimplemented"
        );
        assert_eq!(err.message(), "upstream down");

        let big_frames: Vec<Result<http_body::Frame<Bytes>, Status>> = vec![
            Ok(http_body::Frame::data(Bytes::from(vec![
                b'x';
                MAX_ERROR_BODY_BYTES
                    + 1
            ]))),
            Ok(http_body::Frame::trailers(trailers.clone())),
        ];
        let big_wire = http::Response::builder()
            .status(http::StatusCode::NOT_FOUND)
            .body(tonic::body::Body::new(StreamBody::new(
                futures::stream::iter(big_frames),
            )))
            .unwrap();
        let err = response_stream::<_, vllm::GenerateResponse>(big_wire, None)
            .await
            .expect_err("oversized body without content-type falls back to HTTP status");
        assert_eq!(err.code(), tonic::Code::Unimplemented);
        assert!(!crate::is_transport_failure(&err));

        let plain_frames: Vec<Result<http_body::Frame<Bytes>, Status>> = vec![
            Ok(http_body::Frame::data(Bytes::from_static(b"plain"))),
            Ok(http_body::Frame::trailers(trailers)),
        ];
        let plain_wire = http::Response::builder()
            .status(http::StatusCode::NOT_FOUND)
            .header("content-type", "text/plain")
            .body(tonic::body::Body::new(StreamBody::new(
                futures::stream::iter(plain_frames),
            )))
            .unwrap();
        let err = response_stream::<_, vllm::GenerateResponse>(plain_wire, None)
            .await
            .expect_err("explicit text/plain skips trailer inspection");
        assert_eq!(err.code(), tonic::Code::Unimplemented);

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let url = format!("http://{}", listener.local_addr().expect("addr"));
        #[expect(clippy::disallowed_methods, reason = "test-only h2 trailer peer")]
        let trailer_srv = tokio::spawn(async move {
            let (io, _) = listener.accept().await.expect("accept");
            let mut h2 = h2::server::handshake(io).await.expect("h2");
            if let Some(Ok((_req1, mut respond1))) = h2.accept().await {
                let reply1 = http::Response::builder()
                    .status(http::StatusCode::NOT_FOUND)
                    .body(())
                    .expect("reply1");
                if let Ok(mut send1) = respond1.send_response(reply1, false) {
                    send1.reserve_capacity(16);
                    send1
                        .send_data(Bytes::from(vec![b'x'; 16]), false)
                        .expect("send data");
                    let mut t = http::HeaderMap::new();
                    t.insert("grpc-status", HeaderValue::from_static("14"));
                    send1.send_trailers(t).expect("send trailers");
                }
                if let Some(Ok((_req2, mut respond2))) = h2.accept().await {
                    let reply2 = http::Response::builder()
                        .status(http::StatusCode::OK)
                        .header("content-type", "application/grpc")
                        .header("grpc-status", "0")
                        .body(())
                        .expect("reply2");
                    let _ = respond2.send_response(reply2, true);
                }
            }
            let _ = poll_fn(|cx| h2.poll_closed(cx)).await;
        });

        let dial = smg_worker::worker::EngineDial::default();
        let mk_req = || {
            call_request(
                "/vllm.grpc.engine.VllmEngine/Generate",
                http::HeaderMap::new(),
                tonic::body::Body::empty(),
            )
            .expect("req")
        };
        let mut channel =
            Channel::unconnected_with(&url, crate::DEFAULT_CONNECT_TIMEOUT, &dial).expect("chan");
        poll_fn(|cx| GrpcService::<tonic::body::Body>::poll_ready(&mut channel, cx))
            .await
            .expect("ready1");
        let response = GrpcService::<tonic::body::Body>::call(&mut channel, mk_req())
            .await
            .expect("HTTP 404 head");
        poll_fn(|cx| GrpcService::<tonic::body::Body>::poll_ready(&mut channel, cx))
            .await
            .expect("ready2");
        let _ = GrpcService::<tonic::body::Body>::call(&mut channel, mk_req())
            .await
            .expect("barrier ensures stream 1 trailers are buffered");
        let err = response_stream::<_, vllm::GenerateResponse>(response, None)
            .await
            .expect_err("wire HTTP 404 without content-type and ready 14 trailer");
        assert_eq!(err.code(), tonic::Code::Unavailable);
        drop(channel);
        let _ = trailer_srv.await;

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind reset");
        let url = format!("http://{}", listener.local_addr().expect("addr"));
        #[expect(clippy::disallowed_methods, reason = "test-only h2 reset peer")]
        let reset_srv = tokio::spawn(async move {
            let (io, _) = listener.accept().await.expect("accept");
            let mut h2 = h2::server::handshake(io).await.expect("h2");
            let Some(Ok((_req1, mut respond1))) = h2.accept().await else {
                return;
            };
            let reply1 = http::Response::builder()
                .status(http::StatusCode::NOT_FOUND)
                .body(())
                .expect("reply1");
            let Ok(mut send1) = respond1.send_response(reply1, false) else {
                return;
            };
            if let Some(Ok((_req2, mut respond2))) = h2.accept().await {
                send1.send_reset(h2::Reason::CANCEL);
                let reply2 = http::Response::builder()
                    .status(http::StatusCode::OK)
                    .header("content-type", "application/grpc")
                    .header("grpc-status", "0")
                    .body(())
                    .expect("reply2");
                let _ = respond2.send_response(reply2, true);
            }
            let _ = poll_fn(|cx| h2.poll_closed(cx)).await;
        });

        let mut channel =
            Channel::unconnected_with(&url, crate::DEFAULT_CONNECT_TIMEOUT, &dial).expect("chan");
        poll_fn(|cx| GrpcService::<tonic::body::Body>::poll_ready(&mut channel, cx))
            .await
            .expect("ready1");
        let resp1 = GrpcService::<tonic::body::Body>::call(&mut channel, mk_req())
            .await
            .expect("resp1");
        poll_fn(|cx| GrpcService::<tonic::body::Body>::poll_ready(&mut channel, cx))
            .await
            .expect("ready2");
        let _ = GrpcService::<tonic::body::Body>::call(&mut channel, mk_req())
            .await
            .expect("barrier ensures RST_STREAM on stream 1 is buffered");
        let err = response_stream::<_, vllm::GenerateResponse>(resp1, None)
            .await
            .expect_err("buffered RST_STREAM without content-type must preserve transport error");
        assert_eq!(err.code(), tonic::Code::Cancelled);
        assert!(
            crate::is_transport_failure(&err),
            "missing content-type with ready RST_STREAM must keep h2 transport source"
        );
        drop(channel);
        let _ = reset_srv.await;
    }

    #[tokio::test]
    async fn non_200_grpc_trailer_read_propagates_h2_reset_with_transport_source() {
        use tokio::{net::TcpListener, sync::oneshot};

        for (reason, expected_code) in [
            (h2::Reason::CANCEL, tonic::Code::Cancelled),
            (h2::Reason::INTERNAL_ERROR, tonic::Code::Internal),
        ] {
            let (reset_tx, reset_rx) = oneshot::channel::<()>();
            let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
            let url = format!("http://{}", listener.local_addr().expect("addr"));
            #[expect(clippy::disallowed_methods, reason = "test-only h2 reset peer")]
            let server = tokio::spawn(async move {
                let (io, _) = listener.accept().await.expect("accept");
                let mut h2 = h2::server::handshake(io).await.expect("h2");
                if let Some(Ok((_req, mut respond))) = h2.accept().await {
                    let reply = http::Response::builder()
                        .status(http::StatusCode::BAD_REQUEST)
                        .header("content-type", "application/grpc")
                        .body(())
                        .expect("reply");
                    if let Ok(mut send) = respond.send_response(reply, false) {
                        #[expect(
                            clippy::disallowed_methods,
                            reason = "test-only delayed h2 reset"
                        )]
                        tokio::spawn(async move {
                            let _ = reset_rx.await;
                            send.send_reset(reason);
                        });
                    }
                }
                let _ = poll_fn(|cx| h2.poll_closed(cx)).await;
            });

            let dial = smg_worker::worker::EngineDial::default();
            let mut channel =
                Channel::unconnected_with(&url, crate::DEFAULT_CONNECT_TIMEOUT, &dial)
                    .expect("channel");
            let request = call_request(
                "/vllm.grpc.engine.VllmEngine/Generate",
                http::HeaderMap::new(),
                tonic::body::Body::empty(),
            )
            .expect("request");
            poll_fn(|cx| GrpcService::<tonic::body::Body>::poll_ready(&mut channel, cx))
                .await
                .expect("ready");
            let response = GrpcService::<tonic::body::Body>::call(&mut channel, request)
                .await
                .expect("HTTP 400 response head");
            assert_eq!(response.status(), http::StatusCode::BAD_REQUEST);
            let _ = reset_tx.send(());
            let err = response_stream::<_, vllm::GenerateResponse>(response, None)
                .await
                .expect_err("HTTP 400 followed by RST_STREAM must fail");
            assert_eq!(err.code(), expected_code, "reason={reason:?}");
            assert!(
                crate::is_transport_failure(&err),
                "HTTP 400 followed by RST_STREAM({reason:?}) must preserve h2 transport error source"
            );
            drop(channel);
            let _ = server.await;
        }
    }

    #[tokio::test]
    async fn response_stream_decodes_oversized_sglang_prepared_input_with_limit() {
        use crate::sglang_proto;

        let prepared_input = vec![7u8; 5 * 1024 * 1024];
        let payload = sglang_proto::GenerateResponse {
            request_id: "req-oversized-manifest".to_string(),
            prepared_input: prepared_input.clone(),
            ..Default::default()
        }
        .encode_to_vec();
        let mut framed = Vec::with_capacity(5 + payload.len());
        framed.push(0);
        framed.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        framed.extend_from_slice(&payload);

        let build_response = |body_bytes: Vec<u8>| {
            let body = tonic::body::Body::new(http_body_util::Full::new(Bytes::from(body_bytes)));
            http::Response::builder()
                .status(200)
                .header("content-type", "application/grpc")
                .body(body)
                .unwrap()
        };

        let mut unlimited = response_stream::<_, Box<sglang_proto::GenerateResponse>>(
            build_response(framed.clone()),
            Some(36 * 1024 * 1024),
        )
        .await
        .expect("stream builds")
        .into_inner();
        let item = unlimited
            .message()
            .await
            .expect("decodes above 4 MiB")
            .expect("one response");
        assert_eq!(item.prepared_input.len(), prepared_input.len());

        let mut capped =
            response_stream::<_, Box<sglang_proto::GenerateResponse>>(build_response(framed), None)
                .await
                .expect("stream builds")
                .into_inner();
        let err = capped
            .message()
            .await
            .expect_err("default 4 MiB limit rejects >4 MiB message");
        assert_eq!(err.code(), tonic::Code::OutOfRange);
    }

    #[test]
    fn the_largest_tensor_class_is_one_frame_of_its_own() {
        let req = request(vec![inline_item(5, CLASS_4K)]);
        let frames = frames_of(&req);
        assert_eq!(frames.len(), 3);
        assert_eq!(frames[1].len(), CLASS_4K);
        assert_identical(&req, &frames);
    }

    mod vllm_wire {
        use std::collections::HashMap;

        use bytes::Bytes;
        use prost::Message;

        use super::{assert_identical, joined, CLASS_1080P, CLASS_4K};
        use crate::{
            codec::scratch_capacity,
            common_proto::{RemoteTensorHandle, ShmHandle},
            framed::{vllm_frames, FRAME_MIN_BYTES, PREFIX_BYTES},
            vllm_proto as vllm,
        };

        fn inline_tensor(fill: u8, len: usize) -> vllm::TensorData {
            vllm::TensorData {
                shape: vec![1, (len / 4) as u32],
                dtype: "float32".into(),
                payload: Some(vllm::tensor_data::Payload::Inline(Bytes::from(vec![
                    fill;
                    len
                ]))),
            }
        }

        fn shm_tensor() -> vllm::TensorData {
            vllm::TensorData {
                shape: vec![3, 224, 224],
                dtype: "bfloat16".into(),
                payload: Some(vllm::tensor_data::Payload::Shm(ShmHandle {
                    name: "/smg-pixel-values".into(),
                    offset: 4096,
                    nbytes: 301_056,
                    owner_id: "gateway".into(),
                })),
            }
        }

        fn remote_tensor() -> vllm::TensorData {
            vllm::TensorData {
                shape: vec![1, 1176],
                dtype: "float32".into(),
                payload: Some(vllm::tensor_data::Payload::Remote(RemoteTensorHandle {
                    transport: "nixl".into(),
                    descriptor: vec![7; 16],
                    nbytes: 4704,
                })),
            }
        }

        fn inputs(
            pixel_values: Option<vllm::TensorData>,
            tensors: impl IntoIterator<Item = (&'static str, vllm::TensorData)>,
        ) -> vllm::MultimodalInputs {
            vllm::MultimodalInputs {
                pixel_values,
                model_specific_tensors: tensors
                    .into_iter()
                    .map(|(key, tensor)| (key.to_string(), tensor))
                    .collect(),
                ..Default::default()
            }
        }

        fn request(mm_inputs: vllm::MultimodalInputs) -> vllm::GenerateRequest {
            vllm::GenerateRequest {
                request_id: "r".into(),
                mm_inputs: Some(mm_inputs),
                ..Default::default()
            }
        }

        fn inputs_with_every_field(fill: u8) -> vllm::MultimodalInputs {
            vllm::MultimodalInputs {
                pixel_values: Some(inline_tensor(fill, FRAME_MIN_BYTES + 3)),
                model_specific_tensors: HashMap::from([
                    ("image_grid_thw".to_string(), inline_tensor(fill, 24)),
                    (String::new(), inline_tensor(fill, FRAME_MIN_BYTES)),
                    ("empty".to_string(), vllm::TensorData::default()),
                    ("shm".to_string(), shm_tensor()),
                ]),
                im_token_id: Some(151_655),
                mm_placeholders: vec![vllm::PlaceholderRange {
                    offset: 3,
                    length: 64,
                }],
                mm_hashes: vec!["h1".into()],
                batched_keys: vec!["pixel_values".into()],
                flat_keys: HashMap::from([("image_grid_thw".to_string(), "x".to_string())]),
                keep_on_cpu_keys: vec!["image_grid_thw".into()],
                modality: 1,
                encoder_input_key: Some("pixel_values".into()),
            }
        }

        fn request_with_every_field() -> vllm::GenerateRequest {
            vllm::GenerateRequest {
                request_id: "every-field".into(),
                sampling_params: Some(vllm::SamplingParams::default()),
                stream: true,
                kv_transfer_params: Some(vllm::KvTransferParams {
                    remote_host: "decode-0".into(),
                    remote_port: 8998,
                }),
                mm_inputs: Some(inputs_with_every_field(1)),
                extra_mm_inputs: vec![
                    inputs_with_every_field(2),
                    vllm::MultimodalInputs::default(),
                ],
                ec_transfer_params_json: Some("{\"ec\":1}".into()),
                kv_transfer_params_json: Some("{}".into()),
                data_parallel_rank: Some(1),
                media_refs: Some(vllm::MediaRefs::default()),
                chat_template_kwargs_json: Some("{}".into()),
                cache_salt: Some("tenant-a".into()),
                input: Some(vllm::generate_request::Input::Tokenized(
                    vllm::TokenizedInput {
                        original_text: "hi".into(),
                        input_ids: vec![1, 2],
                    },
                )),
            }
        }

        fn frames_of(req: &vllm::GenerateRequest) -> Vec<Bytes> {
            vllm_frames(req.clone()).expect("a request the prefix can carry")
        }

        fn payload_of(tensor: &vllm::TensorData) -> &Bytes {
            match &tensor.payload {
                Some(vllm::tensor_data::Payload::Inline(bytes)) => bytes,
                _ => panic!("an inline payload"),
            }
        }

        #[test]
        fn a_request_without_media_is_one_frame_of_the_plain_encoding() {
            let req = vllm::GenerateRequest {
                request_id: "text".into(),
                stream: true,
                ..Default::default()
            };
            let frames = frames_of(&req);
            assert_eq!(frames.len(), 1);
            assert_identical(&req, &frames);
        }

        #[test]
        fn payloads_below_the_frame_size_stay_inline_in_one_frame() {
            let mut req = request(inputs(
                Some(inline_tensor(1, 10)),
                [("image_grid_thw", inline_tensor(2, FRAME_MIN_BYTES - 1))],
            ));
            req.extra_mm_inputs = vec![inputs(Some(inline_tensor(3, 16)), [])];
            let frames = frames_of(&req);
            assert_eq!(frames.len(), 1);
            assert_eq!(frames[0].len(), PREFIX_BYTES + req.encoded_len());
            assert_identical(&req, &frames);
        }

        #[test]
        fn large_pixel_values_ride_as_their_own_frame_led_by_their_key() {
            let req = request(inputs(Some(inline_tensor(1, CLASS_1080P)), []));
            let frames = frames_of(&req);
            assert_eq!(frames.len(), 3, "prefix and head, the payload, the tail");
            let pixel_values = req
                .mm_inputs
                .as_ref()
                .unwrap()
                .pixel_values
                .as_ref()
                .unwrap();
            assert_eq!(
                frames[1].as_ptr(),
                payload_of(pixel_values).as_ptr(),
                "the payload frame is the payload's memory"
            );
            assert_eq!(frames[1].len(), CLASS_1080P);
            assert_eq!(
                frames[2][0], 0x12,
                "the tensor's shape (field 2) follows its payload (field 1)"
            );
            assert_identical(&req, &frames);
        }

        #[test]
        fn map_entries_keep_the_maps_order_around_an_empty_key_and_a_default_value() {
            let req = request(inputs(
                None,
                [
                    ("", inline_tensor(1, FRAME_MIN_BYTES + 1)),
                    ("empty", vllm::TensorData::default()),
                    ("image_grid_thw", inline_tensor(2, 24)),
                    ("second_image", inline_tensor(3, FRAME_MIN_BYTES)),
                ],
            ));
            let frames = frames_of(&req);
            assert_eq!(
                frames.len(),
                5,
                "prefix and head, a payload, the entries between, a payload, the tail"
            );
            assert_identical(&req, &frames);
        }

        #[test]
        fn extra_media_inputs_follow_the_fields_between_with_frames_of_their_own() {
            let req = vllm::GenerateRequest {
                request_id: "extra".into(),
                mm_inputs: Some(vllm::MultimodalInputs::default()),
                extra_mm_inputs: vec![
                    inputs(
                        Some(inline_tensor(1, 16)),
                        [("image_grid_thw", inline_tensor(1, 24))],
                    ),
                    inputs(
                        None,
                        [("video_grid_thw", inline_tensor(2, FRAME_MIN_BYTES + 5))],
                    ),
                    inputs(Some(inline_tensor(3, CLASS_1080P)), []),
                ],
                ec_transfer_params_json: Some("{\"ec\":1}".into()),
                kv_transfer_params_json: Some("{}".into()),
                data_parallel_rank: Some(2),
                media_refs: Some(vllm::MediaRefs::default()),
                chat_template_kwargs_json: Some("{}".into()),
                ..Default::default()
            };
            let frames = frames_of(&req);
            assert_eq!(frames.len(), 5);
            assert_identical(&req, &frames);
        }

        #[test]
        fn shared_memory_and_remote_payloads_stay_in_the_scratch() {
            let req = request(inputs(
                Some(shm_tensor()),
                [
                    ("remote", remote_tensor()),
                    ("pixel_values_2", inline_tensor(4, FRAME_MIN_BYTES)),
                ],
            ));
            let frames = frames_of(&req);
            assert_eq!(frames.len(), 3);
            assert_identical(&req, &frames);
        }

        #[test]
        fn every_field_set_keeps_prosts_field_order_around_both_media_paths() {
            let req = request_with_every_field();
            let frames = frames_of(&req);
            // Two large inline tensors in each of the two media inputs that hold them: prefix and
            // head, then a payload and the bytes after it, four times.
            assert_eq!(frames.len(), 9);
            assert_identical(&req, &frames);
        }

        #[test]
        fn a_plain_request_is_one_frame_of_exactly_its_length() {
            let plain = vllm::GenerateRequest {
                mm_inputs: None,
                extra_mm_inputs: Vec::new(),
                ..request_with_every_field()
            };
            let frames = frames_of(&plain);
            assert_eq!(frames.len(), 1);
            assert_eq!(frames[0].len(), PREFIX_BYTES + plain.encoded_len());
            assert_identical(&plain, &frames);
        }

        fn prompt() -> vllm::generate_request::Input {
            vllm::generate_request::Input::Tokenized(vllm::TokenizedInput {
                original_text: "a rendered conversation ".repeat(175),
                input_ids: (0..1_114u32)
                    .map(|i| i.wrapping_mul(2_654_435_761) % 150_000 + 10)
                    .collect(),
            })
        }

        #[test]
        fn a_text_only_prompt_is_one_frame_through_the_one_pass_writer() {
            std::thread::spawn(|| {
                let req = vllm::GenerateRequest {
                    request_id: "chatcmpl-0123456789abcdef".into(),
                    input: Some(prompt()),
                    sampling_params: Some(vllm::SamplingParams::default()),
                    stream: true,
                    ..Default::default()
                };
                let frames = frames_of(&req);
                assert_eq!(frames.len(), 1);
                assert_eq!(frames[0].len(), PREFIX_BYTES + req.encoded_len());
                assert_identical(&req, &frames);
                let ids = scratch_capacity();
                assert!(ids > 0, "the one-pass writer packed the ids: {ids}");
            })
            .join()
            .expect("the text-only pin holds");
        }

        #[test]
        fn a_request_with_media_never_reaches_the_one_pass_writer() {
            std::thread::spawn(|| {
                let extra = vllm::GenerateRequest {
                    extra_mm_inputs: vec![inputs(Some(inline_tensor(3, CLASS_1080P)), [])],
                    ..Default::default()
                };
                let reference = vllm::GenerateRequest {
                    media_refs: Some(vllm::MediaRefs {
                        items: vec![vllm::MediaRef {
                            modality: 1,
                            url: "data:image/png;base64,iVBORw0KGgo=".into(),
                            ..Default::default()
                        }],
                    }),
                    ..Default::default()
                };
                for media in [
                    request(inputs(Some(inline_tensor(1, CLASS_1080P)), [])),
                    request(inputs(Some(inline_tensor(2, FRAME_MIN_BYTES - 1)), [])),
                    extra,
                    reference,
                ] {
                    let req = vllm::GenerateRequest {
                        input: Some(prompt()),
                        ..media
                    };
                    assert_identical(&req, &frames_of(&req));
                }
                assert_eq!(scratch_capacity(), 0);
            })
            .join()
            .expect("the media pin holds");
        }

        #[test]
        fn the_largest_tensor_class_is_one_frame_of_its_own() {
            let req = request(inputs(Some(inline_tensor(5, CLASS_4K)), []));
            let frames = frames_of(&req);
            assert_eq!(frames.len(), 3);
            assert_eq!(frames[1].len(), CLASS_4K);
            assert_identical(&req, &frames);
        }

        #[test]
        fn the_joined_frames_start_with_the_prefix_of_the_whole_message() {
            let req = request_with_every_field();
            let (len, body) = joined(&frames_of(&req));
            assert_eq!(len as usize, body.len());
        }
    }

    mod sglang_wire {
        use std::collections::HashMap;

        use bytes::Bytes;
        use prost::Message;

        use super::{assert_identical, joined, CLASS_1080P, CLASS_4K};
        use crate::{
            codec::scratch_capacity,
            framed::{sglang_frames, FRAME_MIN_BYTES, PREFIX_BYTES},
            sglang_proto as sg,
        };

        fn inline_tensor(fill: u8, len: usize) -> sg::TensorData {
            sg::TensorData {
                data: Bytes::from(vec![fill; len]),
                shape: vec![1, (len / 4) as u32],
                dtype: "float32".into(),
            }
        }

        fn inputs(
            pixel_values: Option<sg::TensorData>,
            tensors: impl IntoIterator<Item = (&'static str, sg::TensorData)>,
        ) -> sg::MultimodalInputs {
            sg::MultimodalInputs {
                pixel_values,
                model_specific_tensors: tensors
                    .into_iter()
                    .map(|(key, tensor)| (key.to_string(), tensor))
                    .collect(),
                ..Default::default()
            }
        }

        fn request(mm_inputs: sg::MultimodalInputs) -> sg::GenerateRequest {
            sg::GenerateRequest {
                request_id: "r".into(),
                mm_inputs: Some(Box::new(mm_inputs)),
                ..Default::default()
            }
        }

        fn inputs_with_every_field(fill: u8) -> sg::MultimodalInputs {
            sg::MultimodalInputs {
                image_urls: vec!["image-1".into()],
                video_urls: vec!["video-1".into()],
                audio_urls: vec!["audio-1".into()],
                pixel_values: Some(inline_tensor(fill, FRAME_MIN_BYTES + 3)),
                image_data: vec![vec![fill; 3]],
                video_data: vec![vec![fill; 2]],
                audio_data: vec![vec![fill; 1]],
                modalities: vec!["image".into()],
                model_specific_tensors: HashMap::from([
                    ("image_grid_thw".to_string(), inline_tensor(fill, 24)),
                    (String::new(), inline_tensor(fill, FRAME_MIN_BYTES)),
                    ("empty".to_string(), sg::TensorData::default()),
                ]),
                im_token_id: Some(151_655),
                mm_placeholders: vec![sg::PlaceholderRange {
                    offset: 3,
                    length: 64,
                }],
                feature_hash: Some(7),
            }
        }

        fn request_with_every_field() -> sg::GenerateRequest {
            sg::GenerateRequest {
                request_id: "every-field".into(),
                tokenized: Some(sg::TokenizedInput {
                    original_text: "hi".into(),
                    input_ids: vec![1, 2],
                }),
                mm_inputs: Some(Box::new(inputs_with_every_field(1))),
                sampling_params: Some(sg::SamplingParams::default()),
                return_logprob: true,
                logprob_start_len: 2,
                top_logprobs_num: 5,
                token_ids_logprob: vec![11, 12],
                return_hidden_states: true,
                disaggregated_params: Some(sg::DisaggregatedParams {
                    bootstrap_host: "decode-0".into(),
                    bootstrap_port: 8998,
                    bootstrap_room: 42,
                }),
                custom_logit_processor: "processor".into(),
                timestamp: Some(prost_types::Timestamp {
                    seconds: 1,
                    nanos: 2,
                }),
                log_metrics: true,
                input_embeds: vec![0.5, 1.5],
                lora_id: "lora".into(),
                data_parallel_rank: Some(1),
                stream: true,
                require_reasoning: true,
                return_media_identity: true,
                media_identity: Some(Box::new(sg::MediaIdentity {
                    version: 1,
                    ..Default::default()
                })),
                extra_mm_inputs: vec![inputs_with_every_field(2), sg::MultimodalInputs::default()],
                prepared_control: vec![7, 8],
                prepared_input: vec![9, 10],
                cache_partition: Some(Box::new(sg::CachePartition {
                    cache_salt: Some("salt".into()),
                    extra_key: Some("key".into()),
                })),
            }
        }

        fn frames_of(req: &sg::GenerateRequest) -> Vec<Bytes> {
            sglang_frames(req.clone()).expect("a request the prefix can carry")
        }

        #[test]
        fn a_request_without_media_is_one_frame_of_the_plain_encoding() {
            let req = sg::GenerateRequest {
                request_id: "text".into(),
                stream: true,
                ..Default::default()
            };
            let frames = frames_of(&req);
            assert_eq!(frames.len(), 1);
            assert_identical(&req, &frames);
        }

        #[test]
        fn payloads_below_the_frame_size_stay_inline_in_one_frame() {
            let mut req = request(inputs(
                Some(inline_tensor(1, 10)),
                [("image_grid_thw", inline_tensor(2, FRAME_MIN_BYTES - 1))],
            ));
            req.extra_mm_inputs = vec![inputs(Some(inline_tensor(3, 16)), [])];
            let frames = frames_of(&req);
            assert_eq!(frames.len(), 1);
            assert_eq!(frames[0].len(), PREFIX_BYTES + req.encoded_len());
            assert_identical(&req, &frames);
        }

        #[test]
        fn large_pixel_values_ride_as_their_own_frame_led_by_their_key() {
            let req = request(inputs(Some(inline_tensor(1, CLASS_1080P)), []));
            let frames = frames_of(&req);
            assert_eq!(frames.len(), 3, "prefix and head, the payload, the tail");
            let pixel_values = req
                .mm_inputs
                .as_ref()
                .unwrap()
                .pixel_values
                .as_ref()
                .unwrap();
            assert_eq!(
                frames[1].as_ptr(),
                pixel_values.data.as_ptr(),
                "the payload frame is the payload's memory"
            );
            assert_eq!(frames[1].len(), CLASS_1080P);
            assert_eq!(
                frames[2][0], 0x12,
                "the tensor's shape (field 2) follows its payload (field 1)"
            );
            assert_identical(&req, &frames);
        }

        #[test]
        fn map_entries_keep_the_maps_order_around_an_empty_key_and_a_default_value() {
            let req = request(inputs(
                None,
                [
                    ("", inline_tensor(1, FRAME_MIN_BYTES + 1)),
                    ("empty", sg::TensorData::default()),
                    ("image_grid_thw", inline_tensor(2, 24)),
                    ("second_image", inline_tensor(3, FRAME_MIN_BYTES)),
                ],
            ));
            let frames = frames_of(&req);
            assert_eq!(
                frames.len(),
                5,
                "prefix and head, a payload, the entries between, a payload, the tail"
            );
            assert_identical(&req, &frames);
        }

        #[test]
        fn extra_media_inputs_follow_the_fields_between_with_frames_of_their_own() {
            let req = sg::GenerateRequest {
                request_id: "extra".into(),
                mm_inputs: Some(Box::default()),
                sampling_params: Some(sg::SamplingParams::default()),
                disaggregated_params: Some(sg::DisaggregatedParams::default()),
                timestamp: Some(prost_types::Timestamp {
                    seconds: 3,
                    nanos: 4,
                }),
                lora_id: "lora".into(),
                data_parallel_rank: Some(2),
                media_identity: Some(Box::default()),
                extra_mm_inputs: vec![
                    inputs(
                        Some(inline_tensor(1, 16)),
                        [("image_grid_thw", inline_tensor(1, 24))],
                    ),
                    inputs(
                        None,
                        [("video_grid_thw", inline_tensor(2, FRAME_MIN_BYTES + 5))],
                    ),
                    inputs(Some(inline_tensor(3, CLASS_1080P)), []),
                ],
                ..Default::default()
            };
            let frames = frames_of(&req);
            assert_eq!(frames.len(), 5);
            assert_identical(&req, &frames);
        }

        #[test]
        fn raw_media_lists_stay_in_the_scratch_beside_a_framed_tensor() {
            let mut media = inputs(Some(inline_tensor(1, FRAME_MIN_BYTES)), []);
            media.image_data = vec![vec![9; 100 * 1024]];
            media.modalities = vec!["image".into()];
            let req = request(media);
            let frames = frames_of(&req);
            assert_eq!(frames.len(), 3);
            assert!(
                frames[2].len() > 100 * 1024,
                "the raw image bytes are in the tail, not a frame"
            );
            assert_identical(&req, &frames);
        }

        #[test]
        fn every_field_set_keeps_prosts_field_order_around_both_media_paths() {
            let req = request_with_every_field();
            let frames = frames_of(&req);
            // Two large inline tensors in each of the two media inputs that hold them: prefix and
            // head, then a payload and the bytes after it, four times.
            assert_eq!(frames.len(), 9);
            assert_identical(&req, &frames);
        }

        #[test]
        fn a_plain_request_is_one_frame_of_exactly_its_length() {
            let plain = sg::GenerateRequest {
                mm_inputs: None,
                extra_mm_inputs: Vec::new(),
                ..request_with_every_field()
            };
            let frames = frames_of(&plain);
            assert_eq!(frames.len(), 1);
            assert_eq!(frames[0].len(), PREFIX_BYTES + plain.encoded_len());
            assert_identical(&plain, &frames);
        }

        fn prompt() -> sg::TokenizedInput {
            sg::TokenizedInput {
                original_text: "a rendered conversation ".repeat(175),
                input_ids: (0..1_114u32)
                    .map(|i| i.wrapping_mul(2_654_435_761) % 150_000 + 10)
                    .collect(),
            }
        }

        #[test]
        fn a_text_only_prompt_is_one_frame_through_the_one_pass_writer() {
            std::thread::spawn(|| {
                let req = sg::GenerateRequest {
                    request_id: "chatcmpl-0123456789abcdef".into(),
                    tokenized: Some(prompt()),
                    sampling_params: Some(sg::SamplingParams::default()),
                    stream: true,
                    ..Default::default()
                };
                let frames = frames_of(&req);
                assert_eq!(frames.len(), 1);
                assert_eq!(frames[0].len(), PREFIX_BYTES + req.encoded_len());
                assert_identical(&req, &frames);
                let ids = scratch_capacity();
                assert!(ids > 0, "the one-pass writer packed the ids: {ids}");
            })
            .join()
            .expect("the text-only pin holds");
        }

        #[test]
        fn a_request_with_media_never_reaches_the_one_pass_writer() {
            std::thread::spawn(|| {
                let extra_framed = sg::GenerateRequest {
                    extra_mm_inputs: vec![inputs(Some(inline_tensor(3, CLASS_1080P)), [])],
                    ..Default::default()
                };
                let extra_inline = sg::GenerateRequest {
                    extra_mm_inputs: vec![inputs(Some(inline_tensor(4, 16)), [])],
                    ..Default::default()
                };
                let mut raw = inputs(None, []);
                raw.image_data = vec![vec![9; 1024]];
                let mut reference = inputs(None, []);
                reference.image_urls = vec!["data:image/png;base64,iVBORw0KGgo=".into()];
                for media in [
                    request(inputs(Some(inline_tensor(1, CLASS_1080P)), [])),
                    request(inputs(Some(inline_tensor(2, FRAME_MIN_BYTES - 1)), [])),
                    extra_framed,
                    extra_inline,
                    request(raw),
                    request(reference),
                ] {
                    let req = sg::GenerateRequest {
                        tokenized: Some(prompt()),
                        ..media
                    };
                    assert_identical(&req, &frames_of(&req));
                }
                assert_eq!(scratch_capacity(), 0);
            })
            .join()
            .expect("the media pin holds");
        }

        #[test]
        fn the_largest_tensor_class_is_one_frame_of_its_own() {
            let req = request(inputs(Some(inline_tensor(5, CLASS_4K)), []));
            let frames = frames_of(&req);
            assert_eq!(frames.len(), 3);
            assert_eq!(frames[1].len(), CLASS_4K);
            assert_identical(&req, &frames);
        }

        #[test]
        fn the_joined_frames_start_with_the_prefix_of_the_whole_message() {
            let req = request_with_every_field();
            let (len, body) = joined(&frames_of(&req));
            assert_eq!(len as usize, body.len());
        }
    }

    #[test]
    fn the_call_request_reads_its_path_in_place() {
        const PATH: &str = "/package.Service/Method";
        let mut headers = http::HeaderMap::new();
        headers.insert("x-request-id", HeaderValue::from_static("r-1"));
        let request = call_request(PATH, headers, ()).expect("the path parses");
        assert_eq!(request.method(), Method::POST);
        assert_eq!(request.version(), Version::HTTP_2);
        assert_eq!(request.uri().path(), PATH);
        assert!(
            std::ptr::eq(request.uri().path().as_ptr(), PATH.as_ptr()),
            "the request's path is a copy on the heap, not the constant's own bytes"
        );
        // The channel's clone, taken to put the origin in front of the path.
        let cloned = request.uri().path_and_query().cloned().expect("a path");
        assert!(std::ptr::eq(cloned.as_str().as_ptr(), PATH.as_ptr()));
        assert_eq!(request.headers()["x-request-id"], "r-1");
        assert_eq!(request.headers()[http::header::TE], "trailers");
        assert_eq!(
            request.headers()[http::header::CONTENT_TYPE],
            "application/grpc"
        );
    }

    #[test]
    fn a_path_that_does_not_parse_is_the_call_s_internal_status() {
        let status = call_request("/a path", http::HeaderMap::new(), ())
            .expect_err("a space is not a path character");
        assert_eq!(status.code(), tonic::Code::Internal);
        assert!(
            status.message().starts_with("framed request: "),
            "{}",
            status.message()
        );
    }
}

#[cfg(test)]
mod map_entry_tests;
