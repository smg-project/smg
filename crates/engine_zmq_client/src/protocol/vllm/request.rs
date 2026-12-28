// Ported from the Apache-2.0 reference `vllm-engine-core-client`
// (vllm-project/vllm): protocol/request.rs.

use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap},
};

use bytemuck::cast_slice;
use bytes::Bytes;
use serde::{ser::SerializeTuple, Deserialize, Serialize, Serializer};
use serde_default::DefaultFromSerde;
use serde_tuple::{Deserialize_tuple, Serialize_tuple};

use crate::{
    codec::{
        dtype::{parse_dtype, Endianness, ScalarType},
        tensor::{serialize_ext, TensorFields, WireArrayData, CUSTOM_TYPE_RAW_VIEW},
        OpaqueValue,
    },
    protocol::vllm::{
        lora, multimodal::MmFeatures, pooling::PoolingParams, sampling::EngineCoreSamplingParams,
        VllmLayout,
    },
    Error, Result,
};

/// Single-byte protocol constants sent as a raw ZMQ frame, with no encoding step. Mirrors
/// Python `EngineCoreRequestType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum EngineCoreRequestType {
    Add = 0,
    Abort = 1,
    StartDpWave = 2,
    Utility = 3,
}

impl EngineCoreRequestType {
    /// Decode the single-byte request-type frame; `None` when the frame names no known type.
    pub fn from_frame(frame: &[u8]) -> Option<Self> {
        let [value] = frame else {
            return None;
        };
        match value {
            0 => Some(Self::Add),
            1 => Some(Self::Abort),
            2 => Some(Self::StartDpWave),
            3 => Some(Self::Utility),
            _ => None,
        }
    }

    /// Encode as the single-byte frame used on the engine input socket.
    pub fn to_frame(self) -> Bytes {
        Bytes::from_static(match self {
            Self::Add => b"\x00",
            Self::Abort => b"\x01",
            Self::StartDpWave => b"\x02",
            Self::Utility => b"\x03",
        })
    }
}

/// Extra kwargs consumed by engine-side reasoning parsers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReasoningParserKwargs {
    pub chat_template_kwargs: HashMap<String, serde_json::Value>,
}

/// A request's `mm_features`: built by this client from preprocessed tensors (`Typed`), or the
/// msgpack vLLM's own input processor wrote, relayed as it is (`Raw`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MmFeaturesPayload {
    Typed(MmFeatures),
    Raw(OpaqueValue),
}

impl From<MmFeatures> for MmFeaturesPayload {
    fn from(features: MmFeatures) -> Self {
        Self::Typed(features)
    }
}

impl MmFeaturesPayload {
    /// The features when this client built them.
    pub fn typed(&self) -> Option<&MmFeatures> {
        match self {
            Self::Typed(features) => Some(features),
            Self::Raw(_) => None,
        }
    }
}

/// A msgspec `array_like=True` struct: a positional msgpack array of exactly 21 elements whose
/// field order is the wire contract; mirrors Python `EngineCoreRequest`.
#[derive(Debug, Clone, PartialEq, Deserialize_tuple, DefaultFromSerde)]
pub struct EngineCoreRequest {
    pub request_id: String,
    #[serde(deserialize_with = "deserialize_prompt_token_ids")]
    pub prompt_token_ids: Option<Vec<u32>>,
    /// Multimodal features, one per input item, sorted by placeholder offset.
    pub mm_features: Option<MmFeaturesPayload>,
    pub sampling_params: Option<EngineCoreSamplingParams>,
    pub pooling_params: Option<PoolingParams>,
    pub arrival_time: f64,
    /// The adapter the request names, in the positions of vLLM 0.31 (see
    /// [`lora::LoraRequest`]): leave it unset toward a release from 0.32 on.
    #[serde(default)]
    pub lora_request: Option<lora::LoraRequest>,
    #[serde(default)]
    pub cache_salt: Option<String>,
    #[serde(default)]
    pub data_parallel_rank: Option<u32>,
    #[serde(default)]
    pub prompt_embeds: Option<OpaqueValue>,
    /// `Some(true)` is a real token id, `Some(false)` uses a `prompt_embeds` entry; `None` for
    /// pure-tokens and pure-embeds requests.
    #[serde(default)]
    pub prompt_is_token_ids: Option<Vec<bool>>,
    #[serde(default)]
    pub client_index: u32,
    #[serde(default)]
    pub current_wave: u32,
    #[serde(default)]
    pub priority: i32,
    #[serde(default)]
    pub trace_headers: Option<BTreeMap<String, String>>,
    #[serde(default)]
    pub resumable: bool,
    #[serde(default)]
    pub external_req_id: Option<String>,
    #[serde(default)]
    pub reasoning_ended: Option<bool>,
    #[serde(default)]
    pub reasoning_parser_kwargs: Option<ReasoningParserKwargs>,
    /// If `true`, add to the waiting queue and immediately abort, so
    /// connector-side cleanup runs via the standard `request_finished` hook.
    #[serde(default)]
    pub abort_immediately: bool,
    #[serde(default)]
    pub session_id: Option<String>,
}

impl EngineCoreRequest {
    /// An error when the request sets `prompt_embeds`, which this client does not support.
    pub fn validate(&self) -> Result<()> {
        if self.prompt_embeds.is_some() {
            return Err(Error::UnsupportedField {
                context: "EngineCoreRequest",
                field: "prompt_embeds",
            });
        }
        Ok(())
    }

    pub(super) fn on_wire(&self, layout: VllmLayout) -> OnWire<'_> {
        OnWire {
            request: Cow::Borrowed(self),
            layout,
        }
    }
}

/// The list form, which every release before 0.34 reads.
impl Serialize for EngineCoreRequest {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        self.on_wire(VllmLayout::TokenList).serialize(serializer)
    }
}

#[derive(Debug, Clone)]
pub(super) struct OnWire<'a> {
    request: Cow<'a, EngineCoreRequest>,
    layout: VllmLayout,
}

impl Serialize for OnWire<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        // Every field is named: one added to the struct does not compile until it is written here.
        let EngineCoreRequest {
            request_id,
            prompt_token_ids,
            mm_features,
            sampling_params,
            pooling_params,
            arrival_time,
            lora_request,
            cache_salt,
            data_parallel_rank,
            prompt_embeds,
            prompt_is_token_ids,
            client_index,
            current_wave,
            priority,
            trace_headers,
            resumable,
            external_req_id,
            reasoning_ended,
            reasoning_parser_kwargs,
            abort_immediately,
            session_id,
        } = &*self.request;
        let mut wire = serializer.serialize_tuple(21)?;
        wire.serialize_element(request_id)?;
        match (prompt_token_ids, self.layout) {
            (Some(ids), VllmLayout::TokenArray | VllmLayout::PackedLogprobs) => {
                wire.serialize_element(&TokenArray(ids))?;
            }
            (ids, _) => wire.serialize_element(ids)?,
        }
        wire.serialize_element(mm_features)?;
        wire.serialize_element(sampling_params)?;
        wire.serialize_element(pooling_params)?;
        wire.serialize_element(arrival_time)?;
        wire.serialize_element(lora_request)?;
        wire.serialize_element(cache_salt)?;
        wire.serialize_element(data_parallel_rank)?;
        wire.serialize_element(prompt_embeds)?;
        wire.serialize_element(prompt_is_token_ids)?;
        wire.serialize_element(client_index)?;
        wire.serialize_element(current_wave)?;
        wire.serialize_element(priority)?;
        wire.serialize_element(trace_headers)?;
        wire.serialize_element(resumable)?;
        wire.serialize_element(external_req_id)?;
        wire.serialize_element(reasoning_ended)?;
        wire.serialize_element(reasoning_parser_kwargs)?;
        wire.serialize_element(abort_immediately)?;
        wire.serialize_element(session_id)?;
        wire.end()
    }
}

impl TensorFields for OnWire<'_> {
    fn for_each_tensor(&self, visit: &mut dyn FnMut(&WireArrayData)) {
        self.request.for_each_tensor(visit);
    }

    fn for_each_tensor_mut(&mut self, visit: &mut dyn FnMut(&mut WireArrayData)) {
        self.request.to_mut().for_each_tensor_mut(visit);
    }
}

/// Prompt token ids as 0.34 reads them: an inline `int32` raw view; the engine's decoder reads
/// inline data at any size.
struct TokenArray<'a>(&'a [u32]);

impl Serialize for TokenArray<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        struct RawView<'a>(&'a [u8]);

        impl Serialize for RawView<'_> {
            fn serialize<S: Serializer>(
                &self,
                serializer: S,
            ) -> std::result::Result<S::Ok, S::Error> {
                serialize_ext(CUSTOM_TYPE_RAW_VIEW, self.0, serializer)
            }
        }

        // numpy's spelling of the host's `int32`; a token id is below 2^31, so the bytes of its
        // `u32` are that `int32`.
        const INT32: &str = if cfg!(target_endian = "little") {
            "<i4"
        } else {
            ">i4"
        };

        let mut array = serializer.serialize_tuple(3)?;
        array.serialize_element(INT32)?;
        array.serialize_element(&[self.0.len()])?;
        array.serialize_element(&RawView(cast_slice(self.0)))?;
        array.end()
    }
}

/// Accept both the legacy `Vec<u32>` list (vLLM <= 0.33) and the `(dtype, shape, raw_view)` int32
/// array tuple (vLLM >= 0.34) for `EngineCoreRequest.prompt_token_ids`.
fn deserialize_prompt_token_ids<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<Vec<u32>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::{self, SeqAccess, Visitor};

    enum FirstElem {
        Token(u32),
        Dtype(String),
    }

    impl<'de> Deserialize<'de> for FirstElem {
        fn deserialize<D2: serde::Deserializer<'de>>(
            d: D2,
        ) -> std::result::Result<Self, D2::Error> {
            struct FirstVisitor;

            impl Visitor<'_> for FirstVisitor {
                type Value = FirstElem;

                fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                    f.write_str("a token id or a dtype string")
                }

                fn visit_u64<E: de::Error>(self, v: u64) -> std::result::Result<Self::Value, E> {
                    u32::try_from(v)
                        .map(FirstElem::Token)
                        .map_err(|_| E::custom(format!("token id {v} out of range for u32")))
                }

                fn visit_i64<E: de::Error>(self, v: i64) -> std::result::Result<Self::Value, E> {
                    u32::try_from(v)
                        .map(FirstElem::Token)
                        .map_err(|_| E::custom(format!("token id {v} out of range for u32")))
                }

                fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<Self::Value, E> {
                    Ok(FirstElem::Dtype(v.to_owned()))
                }

                fn visit_string<E: de::Error>(
                    self,
                    v: String,
                ) -> std::result::Result<Self::Value, E> {
                    Ok(FirstElem::Dtype(v))
                }
            }

            d.deserialize_any(FirstVisitor)
        }
    }

    struct TokensVisitor;

    impl<'de> Visitor<'de> for TokensVisitor {
        type Value = Vec<u32>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a token list or a (dtype, shape, raw_view) int32 array tuple")
        }

        fn visit_seq<A: SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> std::result::Result<Self::Value, A::Error> {
            let Some(first) = seq.next_element::<FirstElem>()? else {
                return Ok(Vec::new());
            };
            match first {
                FirstElem::Token(head) => {
                    const MAX_PREALLOC_TOKENS: usize = 4096;
                    let cap = seq
                        .size_hint()
                        .unwrap_or(0)
                        .saturating_add(1)
                        .min(MAX_PREALLOC_TOKENS);
                    let mut out = Vec::with_capacity(cap);
                    out.push(head);
                    while let Some(token) = seq.next_element::<u32>()? {
                        out.push(token);
                    }
                    Ok(out)
                }
                FirstElem::Dtype(dtype) => {
                    let shape: Vec<usize> = seq
                        .next_element()?
                        .ok_or_else(|| de::Error::invalid_length(1, &self))?;
                    let data: WireArrayData = seq
                        .next_element()?
                        .ok_or_else(|| de::Error::invalid_length(2, &self))?;
                    if seq.next_element::<de::IgnoredAny>()?.is_some() {
                        return Err(de::Error::custom(
                            "prompt_token_ids array tuple must have exactly 3 elements",
                        ));
                    }
                    let [len] = shape.as_slice() else {
                        return Err(de::Error::custom(format!(
                            "prompt_token_ids array must be 1-D, got shape {shape:?}"
                        )));
                    };
                    let (scalar, endianness) =
                        parse_dtype(&dtype, "prompt_token_ids").map_err(de::Error::custom)?;
                    if scalar != ScalarType::I32 {
                        return Err(de::Error::custom(format!(
                            "prompt_token_ids array expects int32 dtype, got {dtype:?}"
                        )));
                    }
                    let WireArrayData::RawView(bytes) = data else {
                        return Err(de::Error::custom(
                            "aux-frame prompt_token_ids arrays are not supported",
                        ));
                    };
                    let expected_bytes = len.checked_mul(4).ok_or_else(|| {
                        de::Error::custom("prompt_token_ids byte length overflow")
                    })?;
                    if bytes.len() != expected_bytes {
                        return Err(de::Error::custom(format!(
                            "prompt_token_ids array byte length {} does not match shape [{len}]",
                            bytes.len()
                        )));
                    }
                    let mut out = Vec::with_capacity(*len);
                    for &raw in bytes.as_chunks::<4>().0 {
                        let signed = match endianness {
                            Endianness::Little => i32::from_le_bytes(raw),
                            Endianness::Big => i32::from_be_bytes(raw),
                            Endianness::Native => i32::from_ne_bytes(raw),
                        };
                        out.push(u32::try_from(signed).map_err(|_| {
                            de::Error::custom(format!("negative prompt token id {signed}"))
                        })?);
                    }
                    Ok(out)
                }
            }
        }
    }

    struct OptVisitor;

    impl<'de> Visitor<'de> for OptVisitor {
        type Value = Option<Vec<u32>>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("optional prompt_token_ids")
        }

        fn visit_none<E: de::Error>(self) -> std::result::Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_unit<E: de::Error>(self) -> std::result::Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_some<D2: serde::Deserializer<'de>>(
            self,
            d: D2,
        ) -> std::result::Result<Self::Value, D2::Error> {
            d.deserialize_seq(TokensVisitor).map(Some)
        }
    }

    deserializer.deserialize_option(OptVisitor)
}

impl TensorFields for EngineCoreRequest {
    /// Raw features are the encoder's own bytes, already split the way it chose: left as they are.
    fn for_each_tensor(&self, visit: &mut dyn FnMut(&WireArrayData)) {
        if let Some(MmFeaturesPayload::Typed(features)) = &self.mm_features {
            features.for_each_tensor(visit);
        }
    }

    fn for_each_tensor_mut(&mut self, visit: &mut dyn FnMut(&mut WireArrayData)) {
        if let Some(MmFeaturesPayload::Typed(features)) = &mut self.mm_features {
            features.for_each_tensor_mut(visit);
        }
    }
}

/// A utility RPC to one engine (`EngineCoreRequestType::Utility`): the positional tuple vLLM's
/// client sends, `(client_index, call_id, method, args)`.
#[derive(Debug, Clone, PartialEq, Serialize_tuple, Deserialize_tuple)]
pub struct UtilityCall {
    pub client_index: u32,
    /// Correlates the reply. vLLM reserves negative ids for notices an engine sends unprompted,
    /// so callers issue positive ones.
    pub call_id: i64,
    pub method: String,
    pub args: Vec<OpaqueValue>,
}

#[cfg(test)]
mod tests {
    use rmpv::Value;

    use super::*;
    use crate::codec::{decode_msgpack, decode_value, encode_msgpack, hex};

    #[test]
    fn utility_call_encodes_as_vllm_client_does() {
        let call = UtilityCall {
            client_index: 0,
            call_id: 0x0123_4567_89AB_CDEF,
            method: "reset_prefix_cache".to_string(),
            args: vec![Value::from(false), Value::from(false)],
        };
        let golden = hex("9400cf0123456789abcdefb272657365745f7072656669785f636163686592c2c2");
        assert_eq!(encode_msgpack(&call).unwrap(), golden);
        assert_eq!(decode_msgpack::<UtilityCall>(&golden).unwrap(), call);

        let first = UtilityCall { call_id: 1, ..call };
        assert_eq!(
            encode_msgpack(&first).unwrap(),
            hex("940001b272657365745f7072656669785f636163686592c2c2")
        );
    }

    #[test]
    fn prompt_token_ids_decode_both_token_list_and_token_array() {
        for tokens in [
            None,
            Some(vec![]),
            Some(vec![0]),
            Some(vec![10, 99, 151_676]),
            Some((0..5000).collect()),
        ] {
            let req = EngineCoreRequest {
                request_id: "r1".to_string(),
                prompt_token_ids: tokens,
                ..EngineCoreRequest::default()
            };
            for layout in [VllmLayout::TokenList, VllmLayout::TokenArray] {
                let bytes = encode_msgpack(&req.on_wire(layout)).unwrap();
                let decoded: EngineCoreRequest = decode_msgpack(&bytes).unwrap();
                assert_eq!(decoded, req, "layout={layout:?}");
            }
        }
    }

    #[test]
    fn prompt_token_ids_rejects_oversized_untrusted_length_headers() {
        // 21-tuple, empty request_id, array32 claiming 0xffffffff tokens with only 1 present.
        let truncated_list = hex("dc0015a0ddffffffff01");
        assert!(decode_msgpack::<EngineCoreRequest>(&truncated_list).is_err());

        // 21-tuple, empty request_id, ("<i4", [u64::MAX], ext(3, b"")) overflows len * 4.
        let overflow_array = hex("dc0015a093a33c693491cfffffffffffffffffc70003");
        let err = decode_msgpack::<EngineCoreRequest>(&overflow_array)
            .unwrap_err()
            .to_string();
        assert!(err.contains("overflow"), "{err}");

        // 21-tuple, empty request_id, ("<i4", [0x0100_0000], ext(3, b"")) mismatches byte length.
        let mismatch_array = hex("dc0015a093a33c693491ce01000000c70003");
        let err = decode_msgpack::<EngineCoreRequest>(&mismatch_array)
            .unwrap_err()
            .to_string();
        assert!(err.contains("does not match shape"), "{err}");
    }

    #[test]
    fn request_type_frames_roundtrip() {
        for ty in [
            EngineCoreRequestType::Add,
            EngineCoreRequestType::Abort,
            EngineCoreRequestType::StartDpWave,
            EngineCoreRequestType::Utility,
        ] {
            assert_eq!(EngineCoreRequestType::from_frame(&ty.to_frame()), Some(ty));
        }
        assert_eq!(EngineCoreRequestType::Add.to_frame().as_ref(), b"\x00");
        assert_eq!(EngineCoreRequestType::from_frame(b"\x09"), None);
        assert_eq!(EngineCoreRequestType::from_frame(b""), None);
    }

    #[test]
    fn engine_core_request_serializes_as_full_array() {
        let request = EngineCoreRequest {
            request_id: "req-1".to_string(),
            prompt_token_ids: Some(vec![1, 2, 3]),
            sampling_params: Some(EngineCoreSamplingParams {
                max_tokens: 8,
                ..EngineCoreSamplingParams::for_test()
            }),
            arrival_time: 1234.5,
            lora_request: Some(lora::LoraRequest::new(
                "adapter".to_string(),
                11,
                "/adapters/a".to_string(),
                true,
                false,
            )),
            cache_salt: Some("salt".to_string()),
            data_parallel_rank: Some(1),
            prompt_is_token_ids: Some(vec![true, true, true]),
            client_index: 7,
            current_wave: 9,
            trace_headers: Some(BTreeMap::from([(
                "traceparent".to_string(),
                "00-ab".to_string(),
            )])),
            resumable: true,
            external_req_id: Some("ext-1".to_string()),
            reasoning_ended: Some(true),
            reasoning_parser_kwargs: Some(ReasoningParserKwargs {
                chat_template_kwargs: HashMap::from([(
                    "enable_thinking".to_string(),
                    serde_json::json!(false),
                )]),
            }),
            session_id: Some("sess-1".to_string()),
            ..EngineCoreRequest::default()
        };

        let encoded = encode_msgpack(&request).unwrap();
        let value = decode_value(&encoded).unwrap();
        let array = match value {
            Value::Array(array) => array,
            other => panic!("expected array, got {other:?}"),
        };

        assert_eq!(array.len(), 21);
        assert_eq!(array[0], Value::from("req-1"));
        assert_eq!(array[2], Value::Nil); // mm_features
        assert_eq!(array[4], Value::Nil); // pooling_params
        assert_eq!(array[10], Value::Array(vec![Value::from(true); 3])); // prompt_is_token_ids
        assert_eq!(array[11], Value::from(7)); // client_index

        let decoded: EngineCoreRequest = decode_msgpack(&encoded).unwrap();
        assert_eq!(decoded, request);
    }

    #[test]
    fn pooling_request_nests_vllm_encoded_pooling_params() {
        let request = EngineCoreRequest {
            request_id: "emb-1".to_string(),
            prompt_token_ids: Some(vec![101, 2088, 102]),
            pooling_params: Some(PoolingParams::embed()),
            arrival_time: 1.0,
            ..EngineCoreRequest::default()
        };
        let encoded = encode_msgpack(&request).unwrap();
        let Value::Array(array) = decode_value(&encoded).unwrap() else {
            panic!("expected array");
        };
        assert_eq!(array[3], Value::Nil); // sampling_params
        let mut nested = Vec::new();
        rmpv::encode::write_value(&mut nested, &array[4]).unwrap();
        assert_eq!(
            nested,
            b"\x9a\xc3\xc0\xc0\xc0\xa5embed\xc2\xc2\xc0\xc0\x02".to_vec()
        );
        let decoded: EngineCoreRequest = decode_msgpack(&encoded).unwrap();
        assert_eq!(decoded, request);
    }

    #[test]
    fn validate_rejects_prompt_embeds() {
        let request = EngineCoreRequest {
            prompt_embeds: Some(Value::from(1)),
            ..EngineCoreRequest::default()
        };
        assert!(request.validate().is_err());
        assert!(EngineCoreRequest::default().validate().is_ok());
    }
}
