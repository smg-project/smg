//! [`SizedProstEncoder`] must match prost byte for byte when reserving space for media or packing
//! tokenized text prompts.

use std::{any::Any, cell::RefCell, marker::PhantomData};

use prost::{
    bytes::{Buf, BufMut, BytesMut},
    encoding::{encode_key, encode_varint, encoded_len_varint, key_len, WireType},
    Message,
};
use tonic::{
    codec::{BufferSettings, Codec, DecodeBuf, Decoder, EncodeBuf, Encoder},
    Status,
};

use crate::{mlx_proto, sglang_proto, tokenspeed_proto, trtllm_proto, vllm_proto};

/// Match the private eager capacity of tonic's default `BufferSettings`.
pub(crate) const EAGER_BUFFER_BYTES: usize = 8 * 1024;

/// Engine codec with [`SizedProstEncoder`] for requests and [`FrameDecoder`] for responses.
#[derive(Debug, Clone)]
pub struct SizedProstCodec<T, U> {
    _pd: PhantomData<(T, U)>,
}

impl<T, U> Default for SizedProstCodec<T, U> {
    fn default() -> Self {
        Self { _pd: PhantomData }
    }
}

impl<T, U> Codec for SizedProstCodec<T, U>
where
    T: Message + Send + 'static,
    U: Message + Default + Send + 'static,
{
    type Encode = T;
    type Decode = U;
    type Encoder = SizedProstEncoder<T>;
    type Decoder = FrameDecoder<U>;

    fn encoder(&mut self) -> Self::Encoder {
        SizedProstEncoder { _pd: PhantomData }
    }

    fn decoder(&mut self) -> Self::Decoder {
        FrameDecoder::default()
    }
}

/// Limit slice decoding because prost copies even `Bytes` fields from a slice.
const IN_PLACE_UP_TO: usize = 1024;

/// Messages and error statuses must agree with tonic's stock prost decoder.
#[derive(Debug, Clone, Default)]
pub struct FrameDecoder<U> {
    _pd: PhantomData<U>,
}

impl<U: Message + Default> Decoder for FrameDecoder<U> {
    type Item = U;
    type Error = Status;

    fn decode(&mut self, buf: &mut DecodeBuf<'_>) -> Result<Option<Self::Item>, Self::Error> {
        let len = buf.remaining();
        let chunk = buf.chunk();
        let decoded = if len <= IN_PLACE_UP_TO && chunk.len() == len {
            let decoded = U::decode(chunk);
            buf.advance(len);
            decoded
        } else {
            U::decode(buf.copy_to_bytes(len))
        };
        decoded
            .map(Some)
            .map_err(|error| Status::internal(error.to_string()))
    }

    fn buffer_settings(&self) -> BufferSettings {
        BufferSettings::default()
    }
}

/// The request encoder of [`SizedProstCodec`]: it reserves the whole frame for a generate request
/// with media and packs the ids of a text-only request's tokenized prompt itself.
#[derive(Debug, Clone)]
pub struct SizedProstEncoder<T> {
    _pd: PhantomData<T>,
}

impl<T: Message + 'static> Encoder for SizedProstEncoder<T> {
    type Item = T;
    type Error = Status;

    fn encode(&mut self, mut item: Self::Item, buf: &mut EncodeBuf<'_>) -> Result<(), Self::Error> {
        if reserves_for(&item) {
            buf.reserve(item.encoded_len());
        }
        if !encode_prompt_carrier(&mut item, buf) {
            item.encode_raw(buf);
        }
        Ok(())
    }

    fn buffer_settings(&self) -> BufferSettings {
        BufferSettings::default()
    }
}

pub(crate) trait ReserveBuf: BufMut {
    fn reserve(&mut self, additional: usize);
}

impl ReserveBuf for EncodeBuf<'_> {
    fn reserve(&mut self, additional: usize) {
        EncodeBuf::reserve(self, additional);
    }
}

impl ReserveBuf for BytesMut {
    fn reserve(&mut self, additional: usize) {
        BytesMut::reserve(self, additional);
    }
}

thread_local! {
    static PACKED: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// Per-thread retention limit in bytes. If capacity exceeds it after a write,
/// discard the whole buffer, even if the packed ids would fit.
const SCRATCH_CAP: usize = 1 << 20;

#[cfg(test)]
pub(crate) fn scratch_capacity() -> usize {
    PACKED.with(|packed| packed.borrow().capacity())
}

pub(crate) fn with_packed<T>(ids: &[u32], read: impl FnOnce(&[u8]) -> T) -> T {
    PACKED.with(|packed| {
        let mut packed = packed.borrow_mut();
        let written = pack_ids(ids, &mut packed);
        let out = read(&packed[..written]);
        if packed.capacity() > SCRATCH_CAP {
            *packed = Vec::new();
        }
        out
    })
}

fn string_field_len(tag: u32, value: &str) -> usize {
    if value.is_empty() {
        0
    } else {
        key_len(tag) + encoded_len_varint(value.len() as u64) + value.len()
    }
}

const PAIRED_FROM: usize = 8;

fn pack_ids(ids: &[u32], packed: &mut Vec<u8>) -> usize {
    let narrow = if ids.len() < PAIRED_FROM {
        pack_narrow::<false>(ids, packed)
    } else {
        pack_narrow::<true>(ids, packed)
    };
    if let Some(written) = narrow {
        return written;
    }
    let len: usize = ids
        .iter()
        .map(|&id| encoded_len_varint(u64::from(id)))
        .sum();
    packed.resize(packed.len().max(len), 0);
    let mut at = 0;
    for &id in ids {
        let mut value = id;
        while value >= 0x80 {
            packed[at] = (value as u8) | 0x80;
            value >>= 7;
            at += 1;
        }
        packed[at] = value as u8;
        at += 1;
    }
    debug_assert_eq!(at, len);
    len
}

/// Return `None` without changing `packed` if any id needs more than three bytes.
/// The spare byte lets the last four-byte write fit even when every id needs three.
#[inline]
fn pack_narrow<const PAIRED: bool>(ids: &[u32], packed: &mut Vec<u8>) -> Option<usize> {
    if ids.iter().fold(0, |all, &id| all | id) >= 1 << 21 {
        return None;
    }
    let room = ids.len() * 3 + 1;
    packed.resize(packed.len().max(room), 0);
    let mut out = &mut packed[..room];
    let word_of = |id: u32| {
        let width = 1 + usize::from(id >= 1 << 7) + usize::from(id >= 1 << 14);
        let spread = id + (id & !0x7f);
        let spread = spread + (spread & !0x7fff);
        (spread | [0, 0, 0x80, 0x8080][width], width)
    };
    let mut singles = ids;
    if PAIRED {
        // With an even count, the last pair may have only seven bytes left for
        // an eight-byte write. Finish it with two four-byte writes.
        let (pairs, last) = ids.split_at(ids.len().saturating_sub(1) & !1);
        for &[first, second] in pairs.as_chunks::<2>().0 {
            let (first, first_width) = word_of(first);
            let (second, second_width) = word_of(second);
            let word = u64::from(first) | u64::from(second) << (8 * first_width);
            out[..8].copy_from_slice(&word.to_le_bytes());
            out = &mut std::mem::take(&mut out)[first_width + second_width..];
        }
        singles = last;
    }
    for &id in singles {
        let (word, width) = word_of(id);
        out[..4].copy_from_slice(&word.to_le_bytes());
        out = &mut std::mem::take(&mut out)[width..];
    }
    let spare = out.len();
    Some(room - spare)
}

/// The caller must strip `text` and `ids` from `message` and supply their wire tags.
struct Prompt<'a, P> {
    request_id: &'a str,
    message: &'a P,
    text_tag: u32,
    text: &'a str,
    ids_tag: u32,
    ids: &'a [u32],
}

fn put_string(tag: u32, value: &str, buf: &mut impl BufMut) {
    if !value.is_empty() {
        encode_key(tag, WireType::LengthDelimited, buf);
        encode_varint(value.len() as u64, buf);
        buf.put_slice(value.as_bytes());
    }
}

fn put_ids(tag: u32, packed: &[u8], buf: &mut impl BufMut) {
    if !packed.is_empty() {
        encode_key(tag, WireType::LengthDelimited, buf);
        encode_varint(packed.len() as u64, buf);
        buf.put_slice(packed);
    }
}

/// Every supported wire must use `REQUEST_ID_TAG` then `PROMPT_TAG` before higher tags; text and
/// ids have the two lowest prompt tags, in an order that varies by engine. The caller must take the
/// request id, the prompt and the prompt's text and ids out of their messages, or prost writes
/// them a second time.
fn encode_prompt_request<R: Message, P: Message, B: ReserveBuf>(
    request: &R,
    prompt: Prompt<'_, P>,
    buf: &mut B,
) {
    let id_field = string_field_len(REQUEST_ID_TAG, prompt.request_id);
    let text_field = string_field_len(prompt.text_tag, prompt.text);
    let prompt_rest = prompt.message.encoded_len();
    PACKED.with(|packed| {
        let mut packed = packed.borrow_mut();
        let written = pack_ids(prompt.ids, &mut packed);
        let packed_ids = &packed[..written];
        let ids_field = if packed_ids.is_empty() {
            0
        } else {
            key_len(prompt.ids_tag) + encoded_len_varint(written as u64) + written
        };
        let prompt_len = text_field + ids_field + prompt_rest;
        let prompt_field = key_len(PROMPT_TAG) + encoded_len_varint(prompt_len as u64) + prompt_len;
        buf.reserve(id_field + prompt_field + request.encoded_len());
        put_string(REQUEST_ID_TAG, prompt.request_id, buf);
        encode_key(PROMPT_TAG, WireType::LengthDelimited, buf);
        encode_varint(prompt_len as u64, buf);
        if prompt.text_tag < prompt.ids_tag {
            put_string(prompt.text_tag, prompt.text, buf);
            put_ids(prompt.ids_tag, packed_ids, buf);
        } else {
            put_ids(prompt.ids_tag, packed_ids, buf);
            put_string(prompt.text_tag, prompt.text, buf);
        }
        if packed.capacity() > SCRATCH_CAP {
            *packed = Vec::new();
        }
    });
    prompt.message.encode_raw(buf);
    request.encode_raw(buf);
}

const REQUEST_ID_TAG: u32 = 1;

const PROMPT_TAG: u32 = 2;

/// On `false`, the item is unchanged; on `true`, the writer encoded the item and took its request
/// id and prompt, so do not encode it again.
pub(crate) fn encode_prompt_carrier<T: 'static, B: ReserveBuf>(item: &mut T, buf: &mut B) -> bool {
    if reserves_for(&*item) {
        return false;
    }
    let item: &mut dyn Any = item;
    if let Some(request) = item.downcast_mut::<vllm_proto::GenerateRequest>() {
        use vllm_proto::generate_request::Input;
        let mut prompt = match request.input.take() {
            Some(Input::Tokenized(prompt)) => prompt,
            other => {
                request.input = other;
                return false;
            }
        };
        let ids = std::mem::take(&mut prompt.input_ids);
        let text = std::mem::take(&mut prompt.original_text);
        let request_id = std::mem::take(&mut request.request_id);
        encode_prompt_request(
            request,
            Prompt {
                request_id: &request_id,
                message: &prompt,
                text_tag: 1,
                text: &text,
                ids_tag: 2,
                ids: &ids,
            },
            buf,
        );
        return true;
    }
    if let Some(request) = item.downcast_mut::<mlx_proto::GenerateRequest>() {
        use mlx_proto::generate_request::Input;
        let mut prompt = match request.input.take() {
            Some(Input::Tokenized(prompt)) => prompt,
            other => {
                request.input = other;
                return false;
            }
        };
        let ids = std::mem::take(&mut prompt.input_ids);
        let text = std::mem::take(&mut prompt.original_text);
        let request_id = std::mem::take(&mut request.request_id);
        encode_prompt_request(
            request,
            Prompt {
                request_id: &request_id,
                message: &prompt,
                text_tag: 1,
                text: &text,
                ids_tag: 2,
                ids: &ids,
            },
            buf,
        );
        return true;
    }
    if let Some(request) = item.downcast_mut::<sglang_proto::GenerateRequest>() {
        let Some(mut prompt) = request.tokenized.take() else {
            return false;
        };
        let ids = std::mem::take(&mut prompt.input_ids);
        let text = std::mem::take(&mut prompt.original_text);
        let request_id = std::mem::take(&mut request.request_id);
        encode_prompt_request(
            request,
            Prompt {
                request_id: &request_id,
                message: &prompt,
                text_tag: 1,
                text: &text,
                ids_tag: 2,
                ids: &ids,
            },
            buf,
        );
        return true;
    }
    if let Some(request) = item.downcast_mut::<tokenspeed_proto::GenerateRequest>() {
        let Some(mut prompt) = request.tokenized.take() else {
            return false;
        };
        let ids = std::mem::take(&mut prompt.input_ids);
        let text = std::mem::take(&mut prompt.original_text);
        let request_id = std::mem::take(&mut request.request_id);
        encode_prompt_request(
            request,
            Prompt {
                request_id: &request_id,
                message: &prompt,
                text_tag: 2,
                text: &text,
                ids_tag: 1,
                ids: &ids,
            },
            buf,
        );
        return true;
    }
    if let Some(request) = item.downcast_mut::<trtllm_proto::GenerateRequest>() {
        let Some(mut prompt) = request.tokenized.take() else {
            return false;
        };
        let ids = std::mem::take(&mut prompt.input_token_ids);
        let text = std::mem::take(&mut prompt.original_text);
        let request_id = std::mem::take(&mut request.request_id);
        // The query ids, field 3, stay in the message: prost writes them last.
        encode_prompt_request(
            request,
            Prompt {
                request_id: &request_id,
                message: &prompt,
                text_tag: 1,
                text: &text,
                ids_tag: 2,
                ids: &ids,
            },
            buf,
        );
        return true;
    }
    false
}

pub(crate) fn reserves_for<T: 'static>(item: &T) -> bool {
    let item: &dyn Any = item;
    if let Some(request) = item.downcast_ref::<tokenspeed_proto::GenerateRequest>() {
        return request.mm_inputs.is_some();
    }
    if let Some(request) = item.downcast_ref::<vllm_proto::GenerateRequest>() {
        return request.mm_inputs.is_some()
            || !request.extra_mm_inputs.is_empty()
            || request.media_refs.is_some();
    }
    if let Some(request) = item.downcast_ref::<sglang_proto::GenerateRequest>() {
        return request.mm_inputs.is_some() || !request.extra_mm_inputs.is_empty();
    }
    if let Some(request) = item.downcast_ref::<sglang_proto::EmbedRequest>() {
        return request.mm_inputs.is_some();
    }
    if let Some(request) = item.downcast_ref::<trtllm_proto::GenerateRequest>() {
        return request.multimodal_input.is_some();
    }
    !(item.is::<vllm_proto::EmbedRequest>()
        || item.is::<trtllm_proto::EmbedRequest>()
        || item.is::<mlx_proto::GenerateRequest>())
}

#[cfg(test)]
mod tests {
    use std::{
        fmt::Debug,
        pin::pin,
        task::{Context, Poll},
    };

    use futures::{future::ready, stream, Stream};
    use prost::bytes::Bytes;
    use tonic::{
        codec::{CompressionEncoding, EncodeBody},
        codegen::{
            http::{HeaderMap, HeaderValue, StatusCode},
            Body,
        },
        Code,
    };
    use tonic_prost::ProstCodec;

    use super::*;
    use crate::{
        common_proto::{
            kv_cache_event::Data, EngineLoad, KvBlock, KvBlocksStored, KvCacheEvent, KvEventBatch,
            Modality,
        },
        mlx_proto, sglang_proto, tokenspeed_encoder_proto, tokenspeed_proto,
        tokenspeed_scheduler::tokenspeed_proto::{tensor_data::Payload, TensorData},
        trtllm_proto, vllm_proto,
    };

    fn tensor() -> TensorData {
        TensorData {
            shape: vec![2, 2],
            dtype: "bfloat16".to_string(),
            payload: Some(Payload::Inline(Bytes::from(vec![1u8, 2, 3, 4, 5, 6, 7, 8]))),
        }
    }

    #[test]
    fn a_bytes_payload_encodes_as_the_bytes_field() {
        let mut expected = vec![0x0a, 2, 2, 2];
        expected.extend_from_slice(&[0x12, 8]);
        expected.extend_from_slice(b"bfloat16");
        expected.extend_from_slice(&[0x1a, 8, 1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(tensor().encode_to_vec(), expected);
    }

    fn event_batch(blocks: u32) -> KvEventBatch {
        KvEventBatch {
            sequence_number: 1234,
            timestamp: 1_763_280_000.125,
            events: vec![KvCacheEvent {
                event_id: 5678,
                data: Some(Data::Stored(KvBlocksStored {
                    blocks: (0..blocks)
                        .map(|block| KvBlock {
                            block_hash: -6_548_723_112_998_741_231 + i64::from(block),
                            token_ids: (0..16).map(|id| 1000 + 7919 * id + block).collect(),
                            block_size: 16,
                            ..Default::default()
                        })
                        .collect(),
                    parent_block_hash: Some(3_874_665_120_098_432_117),
                    ..Default::default()
                })),
            }],
            dp_rank: Some(0),
            load: Some(EngineLoad {
                running_requests: 3,
                waiting_requests: 1,
                token_usage: 0.25,
                gen_throughput: 100.0,
                max_running_requests: 4096,
                age_ms: 2,
                sample: 99,
                cache_hit_rate: Some(0.5),
                num_used_tokens: Some(1024),
                max_total_num_tokens: Some(2_097_152),
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    fn generate_chunk() -> Box<tokenspeed_proto::GenerateResponse> {
        Box::new(tokenspeed_proto::GenerateResponse {
            request_id: "chatcmpl-0123456789abcdef0123456789abcdef".to_string(),
            response: Some(tokenspeed_proto::generate_response::Response::Chunk(
                tokenspeed_proto::GenerateStreamChunk {
                    token_ids: vec![12345],
                    prompt_tokens: 80,
                    completion_tokens: 17,
                    cached_tokens: 64,
                    ..Default::default()
                },
            )),
        })
    }

    fn frame(flag: u8, len: usize, payload: &[u8]) -> Bytes {
        let mut frame = vec![flag];
        frame.extend_from_slice(&(len as u32).to_be_bytes());
        frame.extend_from_slice(payload);
        Bytes::from(frame)
    }

    type Ended = Option<(Code, String)>;

    fn received<D>(
        decoder: D,
        chunks: &[Bytes],
        encoding: Option<CompressionEncoding>,
    ) -> (Vec<D::Item>, Ended)
    where
        D: Decoder<Error = Status> + Send + 'static,
    {
        let mut trailers = HeaderMap::new();
        trailers.insert("grpc-status", HeaderValue::from_static("0"));
        let frames: Vec<_> = chunks
            .iter()
            .cloned()
            .map(http_body::Frame::data)
            .chain(std::iter::once(http_body::Frame::trailers(trailers)))
            .map(Ok::<_, Status>)
            .collect();
        let body = http_body_util::StreamBody::new(stream::iter(frames));
        let mut responses = pin!(tonic::Streaming::new_response(
            decoder,
            body,
            StatusCode::OK,
            encoding,
            None,
        ));
        let mut cx = Context::from_waker(std::task::Waker::noop());
        let mut messages = Vec::new();
        loop {
            match responses.as_mut().poll_next(&mut cx) {
                Poll::Ready(Some(Ok(message))) => messages.push(message),
                Poll::Ready(Some(Err(status))) => {
                    return (messages, Some((status.code(), status.message().to_owned())))
                }
                Poll::Ready(None) => return (messages, None),
                Poll::Pending => panic!("a ready body never pends"),
            }
        }
    }

    fn through_both<U>(chunks: &[Bytes], encoding: Option<CompressionEncoding>) -> (Vec<U>, Ended)
    where
        U: Message + Default + PartialEq + Debug + Send + 'static,
    {
        let stock = received(
            ProstCodec::<(), U>::raw_decoder(BufferSettings::default()),
            chunks,
            encoding,
        );
        let ours = received(FrameDecoder::<U>::default(), chunks, encoding);
        assert_eq!(ours, stock);
        ours
    }

    fn decodes_alike_however_cut<U>(messages: Vec<U>)
    where
        U: Message + Default + PartialEq + Clone + Debug + Send + 'static,
    {
        let bytes: Vec<u8> = messages.iter().flat_map(prost_frame).collect();
        for cut in 0..=bytes.len() {
            let (head, tail) = bytes.split_at(cut);
            let chunks = [Bytes::copy_from_slice(head), Bytes::copy_from_slice(tail)];
            assert_eq!(
                through_both::<U>(&chunks, None),
                (messages.clone(), None),
                "cut at {cut}"
            );
        }
        let single: Vec<Bytes> = bytes.iter().map(|&byte| Bytes::from(vec![byte])).collect();
        assert_eq!(through_both::<U>(&single, None), (messages, None));
    }

    #[test]
    fn frames_cut_at_every_offset_decode_as_prosts_decoder_reads_them() {
        decodes_alike_however_cut(vec![generate_chunk(), Box::default(), generate_chunk()]);
        decodes_alike_however_cut(vec![
            event_batch(1),
            KvEventBatch::default(),
            event_batch(3),
        ]);
    }

    fn refused_cuts<U>(message: &U) -> (usize, usize)
    where
        U: Message + Default + PartialEq + Debug + Send + 'static,
    {
        let payload = message.encode_to_vec();
        let refused = (0..payload.len())
            .filter(|&cut| {
                let (head, _) = payload.split_at(cut);
                through_both::<U>(&[frame(0, cut, head)], None).1.is_some()
            })
            .count();
        (refused, payload.len())
    }

    #[test]
    fn a_frame_prost_refuses_ends_the_stream_with_prosts_status() {
        for (refused, cuts) in [
            refused_cuts(&generate_chunk()),
            refused_cuts(&event_batch(2)),
        ] {
            assert!(refused > cuts / 2, "{refused} of {cuts} cuts refused");
        }
        for malformed in [
            &[0x0f][..],
            &[0x1a, 0x7f, 0x01][..],
            &[0x0a, 0x02, 0xff, 0xfe][..],
        ] {
            let chunks = [frame(0, malformed.len(), malformed)];
            let (messages, ended) =
                through_both::<Box<tokenspeed_proto::GenerateResponse>>(&chunks, None);
            assert!(messages.is_empty(), "{malformed:?}");
            assert_eq!(
                ended.map(|(code, _)| code),
                Some(Code::Internal),
                "{malformed:?}"
            );
        }
    }

    #[test]
    fn a_message_at_the_receive_limit_decodes_and_a_byte_more_is_refused() {
        const LIMIT: usize = 4 * 1024 * 1024;
        let message = |id_len: usize| tokenspeed_proto::GenerateResponse {
            request_id: "r".repeat(id_len),
            response: None,
        };
        let largest = message(LIMIT - 5);
        assert_eq!(largest.encoded_len(), LIMIT);
        let chunks = [Bytes::from(prost_frame(&largest))];
        let (messages, ended) = through_both::<tokenspeed_proto::GenerateResponse>(&chunks, None);
        assert_eq!(ended, None);
        assert!(messages == [largest]);

        let chunks = [Bytes::from(prost_frame(&message(LIMIT - 4)))];
        let (messages, ended) = through_both::<tokenspeed_proto::GenerateResponse>(&chunks, None);
        assert!(messages.is_empty());
        assert_eq!(ended.map(|(code, _)| code), Some(Code::OutOfRange));
    }

    #[test]
    fn a_short_frame_is_read_in_place_and_a_long_one_split_off() {
        for (len, shared) in [(IN_PLACE_UP_TO, false), (IN_PLACE_UP_TO + 1, true)] {
            let tensor = TensorData {
                payload: Some(Payload::Inline(Bytes::from(vec![7; len - 3]))),
                ..Default::default()
            };
            assert_eq!(tensor.encoded_len(), len);
            let data = http_body::Frame::data(Bytes::from(prost_frame(&tensor)));
            let body = http_body_util::StreamBody::new(stream::iter([Ok::<_, Status>(data)]));
            let mut responses = pin!(tonic::Streaming::new_response(
                FrameDecoder::<TensorData>::default(),
                body,
                StatusCode::OK,
                None,
                None,
            ));
            let mut cx = Context::from_waker(std::task::Waker::noop());
            let Poll::Ready(Some(Ok(decoded))) = responses.as_mut().poll_next(&mut cx) else {
                panic!("a whole frame decodes");
            };
            assert_eq!(decoded, tensor);
            let Some(Payload::Inline(payload)) = &decoded.payload else {
                panic!("the payload is inline");
            };
            // The stream, and with it tonic's buffer, is still alive here.
            assert_eq!(!payload.is_unique(), shared, "a frame of {len} bytes");
        }
    }

    #[test]
    fn the_compressed_flag_is_read_as_the_stock_codec_reads_it() {
        let batch = event_batch(2);
        let payload = batch.encode_to_vec();
        for flag in [1, 2] {
            let chunks = [frame(flag, payload.len(), &payload)];
            let (messages, ended) = through_both::<KvEventBatch>(&chunks, None);
            assert!(messages.is_empty(), "flag {flag}");
            assert_eq!(
                ended.map(|(code, _)| code),
                Some(Code::Internal),
                "flag {flag}"
            );
        }
        let gzip = Some(CompressionEncoding::Gzip);
        let codec = ProstCodec::<KvEventBatch, KvEventBatch>::default();
        let deflated = encoded_wire_bytes(codec, batch.clone(), gzip);
        assert_eq!(
            deflated.first(),
            Some(&1),
            "the encoder set the compressed flag"
        );
        assert_eq!(
            through_both::<KvEventBatch>(&[Bytes::from(deflated)], gzip),
            (vec![batch], None)
        );
    }

    #[test]
    #[ignore = "a cost, not a check"]
    fn cost_per_decoded_frame() {
        let frames: usize = std::env::var("DECODED_FRAMES")
            .ok()
            .and_then(|n| n.parse().ok())
            .unwrap_or(20_000);
        let batches = vec![Bytes::from(prost_frame(&event_batch(1))); frames];
        let (decoded, _) = through_both::<KvEventBatch>(&batches, None);
        assert_eq!(decoded.len(), frames);
        let chunks = vec![Bytes::from(prost_frame(&generate_chunk())); frames];
        let (decoded, _) = through_both::<Box<tokenspeed_proto::GenerateResponse>>(&chunks, None);
        assert_eq!(decoded.len(), frames);
    }

    #[test]
    #[ignore = "a cost, not a check"]
    fn cost_per_packed_id() {
        let number = |name: &str, default: usize| {
            std::env::var(name)
                .ok()
                .and_then(|n| n.parse().ok())
                .unwrap_or(default)
        };
        let mix = std::env::var("PACK_MIX").unwrap_or_else(|_| "text".to_string());
        assert!(
            ["two", "three", "four", "text", "wide"].contains(&mix.as_str()),
            "PACK_MIX names no mix: {mix}"
        );
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut draw = |low: u32, high: u32| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            low + (state >> 33) as u32 % (high - low)
        };
        let ids: Vec<u32> = (0..number("PACK_IDS", 3_500))
            .map(|_| match (mix.as_str(), draw(0, 100)) {
                ("two", _) => draw(1 << 7, 1 << 14),
                ("three", _) => draw(1 << 14, 150_000),
                ("four", _) | ("wide", 99) => draw(1 << 21, u32::MAX),
                (_, 0..=2) => draw(0, 1 << 7),
                (_, 3..=70) => draw(1 << 7, 1 << 14),
                _ => draw(1 << 14, 150_000),
            })
            .collect();
        let loops = number("PACK_LOOPS", 100);
        let mut packed = Vec::new();
        let mut bytes = 0;
        for _ in 0..loops {
            let written = pack_ids(std::hint::black_box(&ids), &mut packed);
            bytes += std::hint::black_box(&packed[..written]).len();
        }
        let len: usize = ids
            .iter()
            .map(|&id| encoded_len_varint(u64::from(id)))
            .sum();
        assert_eq!(bytes, len * loops);
    }

    fn wire_bytes<C, T>(codec: C, message: T) -> Vec<u8>
    where
        C: Codec<Encode = T>,
        T: Send + 'static,
    {
        encoded_wire_bytes(codec, message, None)
    }

    fn encoded_wire_bytes<C, T>(
        mut codec: C,
        message: T,
        encoding: Option<CompressionEncoding>,
    ) -> Vec<u8>
    where
        C: Codec<Encode = T>,
        T: Send + 'static,
    {
        let source = stream::once(ready(Ok::<T, Status>(message)));
        let mut body = pin!(EncodeBody::new_client(
            codec.encoder(),
            source,
            encoding,
            None
        ));
        let mut cx = Context::from_waker(std::task::Waker::noop());
        let mut bytes = Vec::new();
        loop {
            match body.as_mut().poll_frame(&mut cx) {
                Poll::Ready(Some(Ok(frame))) => {
                    if let Ok(data) = frame.into_data() {
                        bytes.extend_from_slice(&data);
                    }
                }
                Poll::Ready(Some(Err(status))) => panic!("the request body failed: {status}"),
                Poll::Ready(None) => return bytes,
                Poll::Pending => panic!("a ready source never pends"),
            }
        }
    }

    fn prost_frame<T: Message>(message: &T) -> Vec<u8> {
        let payload = message.encode_to_vec();
        let mut frame = vec![0u8];
        frame.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        frame.extend_from_slice(&payload);
        frame
    }

    fn frames_as_prost_does<T>(message: T)
    where
        T: Message + Clone + Default + Send + 'static,
    {
        let expected = prost_frame(&message);
        assert_eq!(
            wire_bytes(SizedProstCodec::<T, T>::default(), message.clone()),
            expected
        );
        assert_eq!(wire_bytes(ProstCodec::<T, T>::default(), message), expected);
    }

    fn prompt_ids(count: usize) -> Vec<u32> {
        (0..count as u32)
            .map(|i| i.wrapping_mul(2_654_435_761) % 150_000 + 10)
            .collect()
    }

    fn prompt_text(bytes: usize) -> String {
        "a rendered conversation ".repeat(bytes / 24 + 1)[..bytes].to_string()
    }

    fn inline_payload(bytes: usize) -> Bytes {
        Bytes::from(vec![9u8; bytes])
    }

    fn tokenspeed_multimodal(bytes: usize) -> tokenspeed_proto::MultimodalInputs {
        tokenspeed_proto::MultimodalInputs {
            items: vec![tokenspeed_proto::MultimodalItem {
                encoder_input: Some(TensorData {
                    shape: vec![1, 1, bytes as u32 / 4],
                    dtype: "float32".to_string(),
                    payload: Some(Payload::Inline(inline_payload(bytes))),
                }),
                ..Default::default()
            }],
        }
    }

    fn vllm_multimodal(bytes: usize) -> vllm_proto::MultimodalInputs {
        vllm_proto::MultimodalInputs {
            pixel_values: Some(vllm_proto::TensorData {
                shape: vec![1, 1, bytes as u32 / 4],
                dtype: "float32".to_string(),
                payload: Some(vllm_proto::tensor_data::Payload::Inline(inline_payload(
                    bytes,
                ))),
            }),
            ..Default::default()
        }
    }

    fn sglang_multimodal(bytes: usize) -> sglang_proto::MultimodalInputs {
        sglang_proto::MultimodalInputs {
            pixel_values: Some(sglang_proto::TensorData {
                data: inline_payload(bytes),
                shape: vec![1, 1, bytes as u32 / 4],
                dtype: "float32".to_string(),
            }),
            ..Default::default()
        }
    }

    #[test]
    fn the_reservation_follows_the_message_shape() {
        assert!(!reserves_for(&tokenspeed_proto::GenerateRequest::default()));
        assert!(!reserves_for(&vllm_proto::GenerateRequest::default()));
        assert!(!reserves_for(&sglang_proto::GenerateRequest::default()));
        assert!(!reserves_for(&trtllm_proto::GenerateRequest::default()));
        assert!(!reserves_for(&mlx_proto::GenerateRequest::default()));
        assert!(!reserves_for(&vllm_proto::EmbedRequest::default()));
        assert!(!reserves_for(&sglang_proto::EmbedRequest::default()));
        assert!(!reserves_for(&trtllm_proto::EmbedRequest::default()));

        assert!(reserves_for(&tokenspeed_proto::GenerateRequest {
            mm_inputs: Some(tokenspeed_multimodal(8)),
            ..Default::default()
        }));
        assert!(reserves_for(&vllm_proto::GenerateRequest {
            mm_inputs: Some(vllm_multimodal(8)),
            ..Default::default()
        }));
        assert!(reserves_for(&vllm_proto::GenerateRequest {
            extra_mm_inputs: vec![vllm_multimodal(8)],
            ..Default::default()
        }));
        assert!(reserves_for(&vllm_proto::GenerateRequest {
            media_refs: Some(vllm_proto::MediaRefs {
                items: vec![vllm_proto::MediaRef {
                    modality: Modality::Image as i32,
                    url: "data:image/png;base64,iVBORw0KGgo=".to_string(),
                    ..Default::default()
                }],
            }),
            ..Default::default()
        }));
        assert!(reserves_for(&sglang_proto::GenerateRequest {
            mm_inputs: Some(Box::new(sglang_multimodal(8))),
            ..Default::default()
        }));
        assert!(reserves_for(&sglang_proto::GenerateRequest {
            extra_mm_inputs: vec![sglang_multimodal(8)],
            ..Default::default()
        }));
        assert!(reserves_for(&sglang_proto::EmbedRequest {
            mm_inputs: Some(sglang_multimodal(8)),
            ..Default::default()
        }));
        assert!(reserves_for(&trtllm_proto::GenerateRequest {
            multimodal_input: Some(trtllm_proto::MultimodalInput::default()),
            ..Default::default()
        }));

        assert!(reserves_for(
            &tokenspeed_encoder_proto::EncodeRequest::default()
        ));
        assert!(reserves_for(&tensor()));
        assert!(reserves_for(&vllm_proto::HealthCheckRequest::default()));
    }

    #[test]
    fn a_generate_request_frames_as_prosts_bytes_behind_the_five_byte_header() {
        let request_id = "chatcmpl-0123456789abcdef0123456789abcdef".to_string();
        frames_as_prost_does(tokenspeed_proto::GenerateRequest {
            request_id: request_id.clone(),
            tokenized: Some(tokenspeed_proto::TokenizedInput {
                input_ids: prompt_ids(1_114),
                original_text: prompt_text(4_196),
            }),
            sampling_params: Some(tokenspeed_proto::SamplingParams {
                temperature: Some(0.7),
                top_p: Some(0.9),
                max_new_tokens: Some(64),
                ..Default::default()
            }),
            ..Default::default()
        });
        frames_as_prost_does(vllm_proto::GenerateRequest {
            request_id: request_id.clone(),
            input: Some(vllm_proto::generate_request::Input::Tokenized(
                vllm_proto::TokenizedInput {
                    original_text: prompt_text(4_196),
                    input_ids: prompt_ids(1_114),
                },
            )),
            sampling_params: Some(vllm_proto::SamplingParams {
                temperature: Some(0.7),
                top_p: 0.9,
                max_tokens: Some(64),
                ..Default::default()
            }),
            ..Default::default()
        });
        frames_as_prost_does(mlx_proto::GenerateRequest {
            request_id: request_id.clone(),
            input: Some(mlx_proto::generate_request::Input::Tokenized(
                mlx_proto::TokenizedInput {
                    original_text: prompt_text(4_196),
                    input_ids: prompt_ids(1_114),
                },
            )),
            sampling_params: Some(mlx_proto::SamplingParams {
                temperature: Some(0.7),
                top_p: 0.9,
                ..Default::default()
            }),
            ..Default::default()
        });
        frames_as_prost_does(trtllm_proto::GenerateRequest {
            request_id: request_id.clone(),
            tokenized: Some(trtllm_proto::TokenizedInput {
                original_text: prompt_text(4_196),
                input_token_ids: prompt_ids(1_114),
                ..Default::default()
            }),
            ..Default::default()
        });
        frames_as_prost_does(sglang_proto::GenerateRequest {
            request_id,
            tokenized: Some(sglang_proto::TokenizedInput {
                original_text: prompt_text(4_196),
                input_ids: prompt_ids(1_114),
            }),
            sampling_params: Some(sglang_proto::SamplingParams {
                temperature: 0.7,
                top_p: 0.9,
                max_new_tokens: Some(64),
                ..Default::default()
            }),
            ..Default::default()
        });
    }

    #[test]
    fn a_request_with_multimodal_inputs_frames_as_prosts_bytes() {
        let request_id = "chatcmpl-0123456789abcdef0123456789abcdef".to_string();
        frames_as_prost_does(tokenspeed_proto::GenerateRequest {
            request_id: request_id.clone(),
            tokenized: Some(tokenspeed_proto::TokenizedInput {
                input_ids: prompt_ids(77),
                original_text: prompt_text(448),
            }),
            mm_inputs: Some(tokenspeed_multimodal(64 * 1024)),
            ..Default::default()
        });
        frames_as_prost_does(vllm_proto::GenerateRequest {
            request_id: request_id.clone(),
            input: Some(vllm_proto::generate_request::Input::Tokenized(
                vllm_proto::TokenizedInput {
                    original_text: prompt_text(448),
                    input_ids: prompt_ids(77),
                },
            )),
            mm_inputs: Some(vllm_multimodal(64 * 1024)),
            ..Default::default()
        });
        frames_as_prost_does(trtllm_proto::GenerateRequest {
            request_id: request_id.clone(),
            tokenized: Some(trtllm_proto::TokenizedInput {
                original_text: prompt_text(448),
                input_token_ids: prompt_ids(77),
                ..Default::default()
            }),
            multimodal_input: Some(trtllm_proto::MultimodalInput {
                image_data: vec![inline_payload(64 * 1024)],
            }),
            ..Default::default()
        });
        frames_as_prost_does(sglang_proto::GenerateRequest {
            request_id,
            tokenized: Some(sglang_proto::TokenizedInput {
                original_text: prompt_text(448),
                input_ids: prompt_ids(77),
            }),
            mm_inputs: Some(Box::new(sglang_multimodal(64 * 1024))),
            ..Default::default()
        });
    }

    #[test]
    fn a_message_beyond_the_eager_buffer_frames_the_same_bytes() {
        frames_as_prost_does(tokenspeed_proto::GenerateRequest {
            tokenized: Some(tokenspeed_proto::TokenizedInput {
                input_ids: prompt_ids(20_000),
                original_text: prompt_text(60_000),
            }),
            ..Default::default()
        });
        frames_as_prost_does(TensorData {
            shape: vec![1, 128, 128],
            dtype: "float32".to_string(),
            payload: Some(Payload::Inline(Bytes::from(vec![9u8; 64 * 1024]))),
        });
    }

    #[test]
    fn every_id_under_two_to_the_21_frames_as_prosts_bytes() {
        frames_as_prost_does(tokenspeed_proto::GenerateRequest {
            request_id: "r".to_string(),
            tokenized: Some(tokenspeed_proto::TokenizedInput {
                input_ids: (0..1 << 21).rev().collect(),
                original_text: "two words".to_string(),
            }),
            ..Default::default()
        });
    }

    #[test]
    fn ids_of_every_pair_of_widths_frame_as_prosts_bytes() {
        let widest = [127u32, 16_383, 2_097_151];
        for first in widest {
            for second in widest {
                for count in 1..PAIRED_FROM + 6 {
                    frames_as_prost_does(tokenspeed_proto::GenerateRequest {
                        request_id: "r".to_string(),
                        tokenized: Some(tokenspeed_proto::TokenizedInput {
                            input_ids: [first, second].into_iter().cycle().take(count).collect(),
                            original_text: "two words".to_string(),
                        }),
                        ..Default::default()
                    });
                }
            }
        }
    }

    #[test]
    fn prompt_ids_of_every_varint_width_frame_as_prosts_bytes() {
        let widths = vec![
            0u32,
            1,
            127,
            128,
            300,
            16_383,
            16_384,
            2_097_151,
            2_097_152,
            u32::MAX,
        ];
        let narrow = widths[..8].to_vec();
        let widest_narrow = vec![2_097_151];
        let narrowest_wide = vec![2_097_152];
        for ids in [widest_narrow, widths, narrow, narrowest_wide, Vec::new()] {
            frames_as_prost_does(tokenspeed_proto::GenerateRequest {
                request_id: "r".to_string(),
                tokenized: Some(tokenspeed_proto::TokenizedInput {
                    input_ids: ids.clone(),
                    original_text: "two words".to_string(),
                }),
                ..Default::default()
            });
            frames_as_prost_does(vllm_proto::GenerateRequest {
                request_id: "r".to_string(),
                input: Some(vllm_proto::generate_request::Input::Tokenized(
                    vllm_proto::TokenizedInput {
                        original_text: "two words".to_string(),
                        input_ids: ids.clone(),
                    },
                )),
                ..Default::default()
            });
            frames_as_prost_does(sglang_proto::GenerateRequest {
                request_id: "r".to_string(),
                tokenized: Some(sglang_proto::TokenizedInput {
                    original_text: "two words".to_string(),
                    input_ids: ids.clone(),
                }),
                ..Default::default()
            });
            frames_as_prost_does(trtllm_proto::GenerateRequest {
                request_id: "r".to_string(),
                tokenized: Some(trtllm_proto::TokenizedInput {
                    original_text: "two words".to_string(),
                    input_token_ids: ids.clone(),
                    query_token_ids: vec![7, 300],
                }),
                ..Default::default()
            });
            frames_as_prost_does(mlx_proto::GenerateRequest {
                request_id: "r".to_string(),
                input: Some(mlx_proto::generate_request::Input::Tokenized(
                    mlx_proto::TokenizedInput {
                        original_text: "two words".to_string(),
                        input_ids: ids,
                    },
                )),
                ..Default::default()
            });
        }
    }

    #[test]
    fn a_request_without_prompt_ids_frames_as_prosts_bytes() {
        frames_as_prost_does(vllm_proto::GenerateRequest {
            request_id: "r".to_string(),
            input: Some(vllm_proto::generate_request::Input::Text(prompt_text(300))),
            ..Default::default()
        });
        frames_as_prost_does(mlx_proto::GenerateRequest {
            input: Some(mlx_proto::generate_request::Input::Text(prompt_text(300))),
            ..Default::default()
        });
        frames_as_prost_does(sglang_proto::GenerateRequest {
            request_id: "r".to_string(),
            ..Default::default()
        });
        frames_as_prost_does(trtllm_proto::GenerateRequest::default());
    }

    #[test]
    fn a_prompt_behind_an_empty_request_id_frames_as_prosts_bytes() {
        let ids = vec![1u32, 300];
        frames_as_prost_does(tokenspeed_proto::GenerateRequest {
            tokenized: Some(tokenspeed_proto::TokenizedInput {
                input_ids: ids.clone(),
                original_text: "two words".to_string(),
            }),
            stream: true,
            ..Default::default()
        });
        frames_as_prost_does(vllm_proto::GenerateRequest {
            input: Some(vllm_proto::generate_request::Input::Tokenized(
                vllm_proto::TokenizedInput {
                    original_text: "two words".to_string(),
                    input_ids: ids.clone(),
                },
            )),
            stream: true,
            ..Default::default()
        });
        frames_as_prost_does(sglang_proto::GenerateRequest {
            tokenized: Some(sglang_proto::TokenizedInput {
                original_text: "two words".to_string(),
                input_ids: ids.clone(),
            }),
            stream: true,
            ..Default::default()
        });
        frames_as_prost_does(trtllm_proto::GenerateRequest {
            tokenized: Some(trtllm_proto::TokenizedInput {
                original_text: "two words".to_string(),
                input_token_ids: ids.clone(),
                query_token_ids: vec![7, 300],
            }),
            streaming: true,
            ..Default::default()
        });
        frames_as_prost_does(mlx_proto::GenerateRequest {
            input: Some(mlx_proto::generate_request::Input::Tokenized(
                mlx_proto::TokenizedInput {
                    original_text: "two words".to_string(),
                    input_ids: ids,
                },
            )),
            stream: true,
            ..Default::default()
        });
    }

    #[test]
    fn a_large_constraint_behind_a_short_prompt_frames_as_prosts_bytes_outside_the_scratch() {
        std::thread::spawn(|| {
            let schema = r#"{"type":"object","properties":{}}"#.repeat(SCRATCH_CAP / 32 + 1);
            assert!(schema.len() > SCRATCH_CAP);
            frames_as_prost_does(vllm_proto::GenerateRequest {
                request_id: "r".to_string(),
                input: Some(vllm_proto::generate_request::Input::Tokenized(
                    vllm_proto::TokenizedInput {
                        original_text: prompt_text(256),
                        input_ids: prompt_ids(64),
                    },
                )),
                sampling_params: Some(vllm_proto::SamplingParams {
                    constraint: Some(vllm_proto::sampling_params::Constraint::JsonSchema(
                        schema.clone(),
                    )),
                    ..Default::default()
                }),
                stream: true,
                ..Default::default()
            });
            frames_as_prost_does(sglang_proto::GenerateRequest {
                request_id: "r".to_string(),
                tokenized: Some(sglang_proto::TokenizedInput {
                    original_text: prompt_text(256),
                    input_ids: prompt_ids(64),
                }),
                sampling_params: Some(sglang_proto::SamplingParams {
                    constraint: Some(sglang_proto::sampling_params::Constraint::JsonSchema(
                        schema.clone(),
                    )),
                    ..Default::default()
                }),
                stream: true,
                ..Default::default()
            });
            frames_as_prost_does(tokenspeed_proto::GenerateRequest {
                request_id: "r".to_string(),
                tokenized: Some(tokenspeed_proto::TokenizedInput {
                    input_ids: prompt_ids(64),
                    original_text: prompt_text(256),
                }),
                sampling_params: Some(tokenspeed_proto::SamplingParams {
                    constraint: Some(tokenspeed_proto::sampling_params::Constraint::JsonSchema(
                        schema,
                    )),
                    ..Default::default()
                }),
                stream: true,
                ..Default::default()
            });
            let ids = scratch_capacity();
            assert!(
                (1..4096).contains(&ids),
                "the scratch holds the packed ids alone: {ids}"
            );
        })
        .join()
        .expect("the remainder pins hold");
    }

    #[test]
    fn a_smaller_request_after_a_large_one_frames_its_own_bytes() {
        for count in [5_000usize, 3, 700] {
            frames_as_prost_does(tokenspeed_proto::GenerateRequest {
                request_id: "r".to_string(),
                tokenized: Some(tokenspeed_proto::TokenizedInput {
                    input_ids: prompt_ids(count),
                    original_text: prompt_text(count * 3),
                }),
                ..Default::default()
            });
        }
    }

    #[test]
    fn a_multimodal_request_never_reaches_the_scratch() {
        std::thread::spawn(|| {
            let request_id = "chatcmpl-0123456789abcdef0123456789abcdef".to_string();
            frames_as_prost_does(vllm_proto::GenerateRequest {
                request_id: request_id.clone(),
                input: Some(vllm_proto::generate_request::Input::Tokenized(
                    vllm_proto::TokenizedInput {
                        original_text: prompt_text(448),
                        input_ids: prompt_ids(77),
                    },
                )),
                mm_inputs: Some(vllm_multimodal(SCRATCH_CAP + 1)),
                ..Default::default()
            });
            frames_as_prost_does(sglang_proto::GenerateRequest {
                request_id: request_id.clone(),
                tokenized: Some(sglang_proto::TokenizedInput {
                    original_text: prompt_text(448),
                    input_ids: prompt_ids(77),
                }),
                mm_inputs: Some(Box::new(sglang_multimodal(SCRATCH_CAP + 1))),
                ..Default::default()
            });
            frames_as_prost_does(tokenspeed_proto::GenerateRequest {
                request_id: request_id.clone(),
                tokenized: Some(tokenspeed_proto::TokenizedInput {
                    input_ids: prompt_ids(77),
                    original_text: prompt_text(448),
                }),
                mm_inputs: Some(tokenspeed_multimodal(SCRATCH_CAP + 1)),
                ..Default::default()
            });
            frames_as_prost_does(trtllm_proto::GenerateRequest {
                request_id,
                tokenized: Some(trtllm_proto::TokenizedInput {
                    original_text: prompt_text(448),
                    input_token_ids: prompt_ids(77),
                    ..Default::default()
                }),
                multimodal_input: Some(trtllm_proto::MultimodalInput {
                    image_data: vec![inline_payload(SCRATCH_CAP + 1)],
                }),
                ..Default::default()
            });
            assert_eq!(scratch_capacity(), 0);
        })
        .join()
        .expect("the multimodal pins hold");
    }

    #[test]
    fn a_prompt_beyond_the_scratch_cap_frames_as_prosts_bytes_and_is_not_kept() {
        std::thread::spawn(|| {
            frames_as_prost_does(tokenspeed_proto::GenerateRequest {
                request_id: "r".to_string(),
                tokenized: Some(tokenspeed_proto::TokenizedInput {
                    input_ids: prompt_ids(400_000),
                    original_text: prompt_text(SCRATCH_CAP + 1),
                }),
                ..Default::default()
            });
            assert_eq!(scratch_capacity(), 0, "the outsized ids are released");
            frames_as_prost_does(tokenspeed_proto::GenerateRequest {
                request_id: "r".to_string(),
                tokenized: Some(tokenspeed_proto::TokenizedInput {
                    input_ids: prompt_ids(77),
                    original_text: prompt_text(SCRATCH_CAP + 1),
                }),
                ..Default::default()
            });
            let ids = scratch_capacity();
            assert!(
                (1..=3 * 77 + 1).contains(&ids),
                "the text never enters the scratch, which holds the ids' room alone: {ids}"
            );
        })
        .join()
        .expect("the cap pins hold");
    }
}

#[cfg(test)]
mod packed_scratch_tests;
