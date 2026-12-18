//! TokenSpeed tokenized generate request — the native `TokenizedGenerateReqInput`
//! from `io_struct.py`, a tagged `msgspec.Struct(array_like=True)`: on the wire
//! it is a positional msgpack array with the class-name tag string as element 0.
//! **Field order is the wire contract** — do not reorder.

use bytes::Bytes;
use serde::{
    de::{IgnoredAny, SeqAccess, Visitor},
    ser::SerializeTuple,
    Deserialize, Deserializer, Serialize, Serializer,
};

use crate::{
    codec::{
        add_request_capacity, encode_msgpack_with_capacity,
        tensor::{encode_with_aux_frames_by, TensorFields, WireArrayData},
    },
    protocol::{
        positional::{drain_trailing, expect_tag, next_field},
        tokenspeed::{
            multimodal::{TokenSpeedWireMmInputs, TokenSpeedWireMmItem},
            sampling::SamplingParams,
        },
    },
};

/// The msgspec tag for [`TokenizedGenerateReqInput`] (element 0 on the wire).
pub const TOKENIZED_GENERATE_REQ_INPUT_TAG: &str = "TokenizedGenerateReqInput";

/// Request types are single-byte protocol constants sent as a raw ZMQ frame
/// ahead of the msgpack payload (TokenSpeed's `REQ_TYPE_ADD`/`REQ_TYPE_ABORT`/
/// `REQ_TYPE_CONTROL`/`REQ_TYPE_ENCODE`), so the receiver can dispatch without
/// decoding first. The wire's full set: add 0, abort 1, control 2 (the
/// scheduler's control call), encode 3 (a disaggregated encode worker's
/// request). A disaggregated encode worker takes [`Encode`](Self::Encode)
/// alone, as its handshake lists
/// ([`EngineCoreReadyResponse::request_types`](crate::protocol::handshake::EngineCoreReadyResponse::request_types)).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TokenSpeedRequestType {
    Add = 0,
    Abort = 1,
    /// A control call for a scheduler of the control-wire revision:
    /// `(call_id, method, args)`, answered by a `ControlReplySlim` under the
    /// same call id on the output socket. Sent only to a scheduler whose
    /// handshake declared that reply.
    Control = 2,
    Encode = 3,
}

impl TokenSpeedRequestType {
    /// Decode the single-byte request-type frame. `None` for unrecognized values.
    pub fn from_frame(frame: &[u8]) -> Option<Self> {
        let [value] = frame else {
            return None;
        };
        match value {
            0 => Some(Self::Add),
            1 => Some(Self::Abort),
            2 => Some(Self::Control),
            3 => Some(Self::Encode),
            _ => None,
        }
    }

    /// Encode as the single-byte frame used on the engine input socket.
    pub fn to_frame(self) -> Bytes {
        Bytes::from_static(match self {
            Self::Add => b"\x00",
            Self::Abort => b"\x01",
            Self::Control => b"\x02",
            Self::Encode => b"\x03",
        })
    }
}

/// The msgspec tag for [`TokenSpeedEncodeRequest`] (element 0 on the wire).
pub const ENCODE_REQUEST_TAG: &str = "EncodeRequest";

/// An encode worker's request: the engine's `EncodeRequest`
/// (`runtime/epd/encode_worker.py`), a tagged positional struct on the same
/// base as the generate request, so the wire is the tag, the base's two
/// unset fields (`rid`, `http_worker_ipc`), then its own five in declaration
/// order. `bootstrap_host`/`port` are the encode worker's own rendezvous (it
/// hosts the transfer the prefill side pulls from), `bootstrap_room` the
/// request's room; the items are the generate request's multimodal items
/// with their features set (the worker runs the tower on them). Nothing
/// answers it: the embedding reaches the prefill peer over the transfer
/// engine.
#[derive(Debug, Clone, PartialEq)]
pub struct TokenSpeedEncodeRequest {
    pub request_id: String,
    pub bootstrap_host: String,
    pub bootstrap_port: i32,
    pub bootstrap_room: i64,
    pub items: Vec<TokenSpeedWireMmItem>,
}

impl TensorFields for TokenSpeedEncodeRequest {
    /// The items' features and model-specific tensors, in item order.
    fn for_each_tensor(&self, visit: &mut dyn FnMut(&WireArrayData)) {
        self.items.for_each_tensor(visit);
    }

    fn for_each_tensor_mut(&mut self, visit: &mut dyn FnMut(&mut WireArrayData)) {
        self.items.for_each_tensor_mut(visit);
    }
}

impl Serialize for TokenSpeedEncodeRequest {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        const NIL: Option<()> = None;
        let mut tuple = serializer.serialize_tuple(8)?;
        tuple.serialize_element(ENCODE_REQUEST_TAG)?;
        tuple.serialize_element(&NIL)?; // rid
        tuple.serialize_element(&NIL)?; // http_worker_ipc
        tuple.serialize_element(&self.request_id)?;
        tuple.serialize_element(&self.bootstrap_host)?;
        tuple.serialize_element(&self.bootstrap_port)?;
        tuple.serialize_element(&self.bootstrap_room)?;
        tuple.serialize_element(&self.items)?;
        tuple.end()
    }
}

/// TokenSpeed tokenized generate request sent from frontend to engine.
///
/// Untimed text ends at `stream` (11 elements including the tag); timed text
/// extends through `created_time` (16 elements).
/// A multimodal or disaggregated request extends through `multimodal_inputs`
/// (23 elements). A cache retention identity extends either form through
/// `cache_session_id` (26 elements). The engine fills omitted trailing fields
/// from their defaults.
#[derive(Debug, Clone, PartialEq)]
pub struct TokenizedGenerateReqInput {
    /// Request id (the routing/registry key).
    pub rid: String,
    /// In-process HTTP-worker return address; unused on this transport.
    pub http_worker_ipc: Option<String>,
    /// Original prompt text. `None` on the token-id path (SMG detokenizes
    /// downstream of the engine, so only ids are sent).
    pub input_text: Option<String>,
    /// Pre-tokenized prompt token ids (SMG tokenizes upstream).
    pub input_ids: Vec<u32>,
    /// Sampling parameters (nested untagged positional array).
    pub sampling_params: SamplingParams,
    /// Whether to return the sampled token's logprob for this request.
    pub return_logprob: bool,
    /// Prompt-logprob start offset. Neutral `-1`: prompt logprobs are not
    /// supported on this wire.
    pub logprob_start_len: i32,
    /// Output top-k logprob count. Neutral `0`: only the sampled token's
    /// logprob is materialized.
    pub top_logprobs_num: u32,
    /// Token ids to report logprobs for. Neutral `None`: not supported.
    pub token_ids_logprob: Option<Vec<u32>>,
    /// Whether to stream outputs incrementally.
    pub stream: bool,
    /// Unix wall-clock seconds at this adapter's translation entry (wire index
    /// 15), used by the engine's request statistics. Zero means unavailable.
    /// This is local to each role, not the gateway's end-to-end start time.
    pub created_time: f64,
    /// Original tokenizer-valid prompt ids, pre pad-substitution (wire index
    /// 21). The engine detokenizes from these; the scheduler uses `input_ids`.
    /// Required whenever `multimodal_inputs` is set.
    pub input_ids_unpadded: Option<Vec<u32>>,
    /// Multimodal payload (wire index 22). When set, `input_ids` must already
    /// carry the pad-substituted placeholder ranges — the msgpack transport
    /// bypasses the engine's `InputProcessor`, which does that rewriting on
    /// other paths.
    pub multimodal_inputs: Option<TokenSpeedWireMmInputs>,
    /// The prefill/decode rendezvous of a disaggregated request (wire indices
    /// 16-18): the prefill side's bootstrap server and the room both sides
    /// meet in, as the gateway hands them to each side. All `None` on an
    /// aggregated request. The host is `None` for an empty string, the port
    /// and the room ride as given (0 kept): the Python servicer's rule.
    pub bootstrap_host: Option<String>,
    pub bootstrap_port: Option<i32>,
    pub bootstrap_room: Option<i64>,
    /// The engine index this request goes out on (the connector's identity
    /// of that engine): the attention data-parallel rank the sender decided
    /// (a disaggregated request by its room's residue, the engine's own
    /// dispatch rule; an aggregated one by its pin), already mapped through
    /// `RankIndices`, the order the engines declared at their handshake. Not
    /// a wire field (a scheduler rank reads no such slot of its own request)
    /// and not the proto's `data_parallel_rank`: a rank written here unmapped
    /// selects the wrong engine wherever the handshake order differs from
    /// the rank order.
    pub data_parallel_rank: Option<u32>,
}

impl Default for TokenizedGenerateReqInput {
    fn default() -> Self {
        Self {
            rid: String::new(),
            http_worker_ipc: None,
            input_text: None,
            input_ids: Vec::new(),
            sampling_params: SamplingParams::default(),
            return_logprob: false,
            // Neutral logprob carry-over values, mirroring the engine's own
            // input processor.
            logprob_start_len: -1,
            top_logprobs_num: 0,
            token_ids_logprob: None,
            stream: false,
            created_time: 0.0,
            input_ids_unpadded: None,
            multimodal_inputs: None,
            bootstrap_host: None,
            bootstrap_port: None,
            bootstrap_room: None,
            data_parallel_rank: None,
        }
    }
}

impl TensorFields for TokenizedGenerateReqInput {
    /// The multimodal payload's tensors; a text request has none.
    fn for_each_tensor(&self, visit: &mut dyn FnMut(&WireArrayData)) {
        self.multimodal_inputs.for_each_tensor(visit);
    }

    fn for_each_tensor_mut(&mut self, visit: &mut dyn FnMut(&mut WireArrayData)) {
        self.multimodal_inputs.for_each_tensor_mut(visit);
    }
}

impl Serialize for TokenizedGenerateReqInput {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.serialize_for_session(serializer, None)
    }
}

// Only tagged submissions extend the positional request. Keep the wire-only ID
// out of the public request type used by regular clients.
#[derive(Debug)]
struct TaggedRequest<'a> {
    request: &'a TokenizedGenerateReqInput,
    session_id: &'a str,
}

impl Serialize for TaggedRequest<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.request
            .serialize_for_session(serializer, Some(self.session_id))
    }
}

// msgspec omits trailing fields. Each group names the fields added by one wire
// form and supplies their values. The handshake and encoder use this same order.
macro_rules! positional_fields {
    ($names:ident, $write:ident($source:ident: $ty:ty) { $($name:ident: $value:expr),+ $(,)? }) => {
        const $names: &[&str] = &[$(stringify!($name)),+];

        fn $write<T: SerializeTuple>(tuple: &mut T, $source: $ty) -> Result<(), T::Error> {
            $(tuple.serialize_element(&$value)?;)+
            Ok(())
        }
    };
}

positional_fields!(TEXT_FIELDS, write_text(req: &TokenizedGenerateReqInput) {
    rid: req.rid,
    http_worker_ipc: req.http_worker_ipc,
    input_text: req.input_text,
    input_ids: req.input_ids,
    sampling_params: req.sampling_params,
    return_logprob: req.return_logprob,
    logprob_start_len: req.logprob_start_len,
    top_logprobs_num: req.top_logprobs_num,
    token_ids_logprob: req.token_ids_logprob,
    stream: req.stream,
});

const NIL: Option<()> = None;

positional_fields!(TIMED_FIELDS, write_timed(req: &TokenizedGenerateReqInput) {
    input_embeds: NIL,
    session_params: NIL,
    custom_logit_processor: NIL,
    return_hidden_states: false,
    created_time: req.created_time,
});

positional_fields!(EXTENDED_FIELDS, write_extended(req: &TokenizedGenerateReqInput) {
    bootstrap_host: req.bootstrap_host,
    bootstrap_port: req.bootstrap_port,
    bootstrap_room: req.bootstrap_room,
    input_multi_ids: NIL,
    input_extra_infos: NIL,
    input_ids_unpadded: req.input_ids_unpadded,
    multimodal_inputs: req.multimodal_inputs,
});

positional_fields!(SESSION_FIELDS, write_session(id: &str) {
    validation_error: NIL,
    data_parallel_rank: NIL, // The socket selects the rank.
    cache_session_id: id,
});

/// Later fields are optional, but the full prefix we send must agree with the worker.
pub(super) fn supports_cache_session_id(declared: &[String]) -> bool {
    let mut fields = declared.iter();
    TEXT_FIELDS
        .iter()
        .chain(TIMED_FIELDS)
        .chain(EXTENDED_FIELDS)
        .chain(SESSION_FIELDS)
        .all(|name| fields.next().is_some_and(|field| field == name))
}

impl TokenizedGenerateReqInput {
    pub(crate) fn encode_for_session(
        &self,
        session_id: &str,
    ) -> crate::error::Result<(Vec<u8>, Vec<Bytes>)> {
        let capacity = add_request_capacity(self.input_ids.len());
        encode_with_aux_frames_by(self, |request| {
            encode_msgpack_with_capacity(
                &TaggedRequest {
                    request,
                    session_id,
                },
                capacity,
            )
        })
    }

    fn serialize_for_session<S: Serializer>(
        &self,
        serializer: S,
        session_id: Option<&str>,
    ) -> Result<S::Ok, S::Error> {
        let extended = session_id.is_some()
            || self.multimodal_inputs.is_some()
            || self.input_ids_unpadded.is_some()
            || self.bootstrap_host.is_some()
            || self.bootstrap_port.is_some()
            || self.bootstrap_room.is_some();
        let mut length = 1 + TEXT_FIELDS.len();
        let timed = extended || self.created_time != 0.0;
        if timed {
            length += TIMED_FIELDS.len();
        }
        if extended {
            length += EXTENDED_FIELDS.len();
        }
        if session_id.is_some() {
            length += SESSION_FIELDS.len();
        }
        let mut tuple = serializer.serialize_tuple(length)?;
        tuple.serialize_element(TOKENIZED_GENERATE_REQ_INPUT_TAG)?;
        write_text(&mut tuple, self)?;
        if timed {
            write_timed(&mut tuple, self)?;
        }
        if extended {
            write_extended(&mut tuple, self)?;
        }
        if let Some(id) = session_id {
            write_session(&mut tuple, id)?;
        }
        tuple.end()
    }
}

impl<'de> Deserialize<'de> for TokenizedGenerateReqInput {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ReqVisitor;

        impl<'de> Visitor<'de> for ReqVisitor {
            type Value = TokenizedGenerateReqInput;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "a tagged TokenizedGenerateReqInput positional array")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                expect_tag(&mut seq, TOKENIZED_GENERATE_REQ_INPUT_TAG)?;
                let mut request = TokenizedGenerateReqInput {
                    rid: next_field(&mut seq, "rid")?,
                    http_worker_ipc: next_field(&mut seq, "http_worker_ipc")?,
                    input_text: next_field(&mut seq, "input_text")?,
                    input_ids: next_field(&mut seq, "input_ids")?,
                    sampling_params: next_field(&mut seq, "sampling_params")?,
                    return_logprob: next_field(&mut seq, "return_logprob")?,
                    logprob_start_len: next_field(&mut seq, "logprob_start_len")?,
                    top_logprobs_num: next_field(&mut seq, "top_logprobs_num")?,
                    token_ids_logprob: next_field(&mut seq, "token_ids_logprob")?,
                    stream: next_field(&mut seq, "stream")?,
                    created_time: 0.0,
                    // Send-only fields: the decoder models the text prefix,
                    // reads the rendezvous slots when the array reaches them,
                    // and drains the rest.
                    input_ids_unpadded: None,
                    multimodal_inputs: None,
                    bootstrap_host: None,
                    bootstrap_port: None,
                    bootstrap_room: None,
                    data_parallel_rank: None,
                };
                // Skip 11-14, then read the time at 15 and rendezvous at
                // 16-18. An untimed text array ends before these fields.
                let mut skipped = 0;
                while skipped < 4 && seq.next_element::<IgnoredAny>()?.is_some() {
                    skipped += 1;
                }
                if skipped == 4 {
                    request.created_time = seq.next_element::<f64>()?.unwrap_or(0.0);
                    request.bootstrap_host = seq.next_element::<Option<String>>()?.flatten();
                    request.bootstrap_port = seq.next_element::<Option<i32>>()?.flatten();
                    request.bootstrap_room = seq.next_element::<Option<i64>>()?.flatten();
                }
                drain_trailing(&mut seq)?;
                Ok(request)
            }
        }

        deserializer.deserialize_seq(ReqVisitor)
    }
}

#[cfg(test)]
mod tests {
    use rmpv::Value;

    use super::*;
    use crate::{
        codec::{decode_msgpack, decode_value, encode_msgpack, hex},
        protocol::tokenspeed::sampling::TOP_K_DISABLED,
    };

    /// A full-length (24-element) request array captured from the Python
    /// encoder: rid "vec-1", input_ids [1, 2, 3], normalized SamplingParams
    /// (temperature 0.5, top_p 0.9, top_k disabled, max_new_tokens 8,
    /// stop_token_ids {2}, seed 42), return_logprob, stream.
    const PYTHON_REQUEST_VECTOR: &str =
        "dc0018b9546f6b656e697a656447656e6572617465526571496e707574a57665632d31c0c0\
         93010203dc001d08c09102cb3fe0000000000000cb3feccccccccccccdce40000000cb0000\
         000000000000cb0000000000000000cb0000000000000000cb3ff000000000000000c0c0c0\
         c0c2c3c3c2c0c0c0c02ac0019000c3c3ff00c0c3c0c0c0c2cb0000000000000000c0c0c0c0\
         c0c0c0c0";

    /// The logical request behind [`PYTHON_REQUEST_VECTOR`], built through the
    /// same normalization path SMG uses.
    fn vector_request() -> TokenizedGenerateReqInput {
        let mut sampling_params = SamplingParams {
            max_new_tokens: Some(8),
            stop_token_ids: Some(vec![2]),
            temperature: 0.5,
            top_p: 0.9,
            seed: Some(42),
            ..SamplingParams::default()
        };
        sampling_params.normalize();
        TokenizedGenerateReqInput {
            rid: "vec-1".to_string(),
            input_ids: vec![1, 2, 3],
            sampling_params,
            return_logprob: true,
            stream: true,
            ..TokenizedGenerateReqInput::default()
        }
    }

    #[test]
    fn request_type_frames_roundtrip() {
        for ty in [
            TokenSpeedRequestType::Add,
            TokenSpeedRequestType::Abort,
            TokenSpeedRequestType::Encode,
        ] {
            assert_eq!(TokenSpeedRequestType::from_frame(&ty.to_frame()), Some(ty));
        }
        assert_eq!(TokenSpeedRequestType::Add.to_frame().as_ref(), b"\x00");
        assert_eq!(TokenSpeedRequestType::Abort.to_frame().as_ref(), b"\x01");
        assert_eq!(TokenSpeedRequestType::Encode.to_frame().as_ref(), b"\x03");
        assert_eq!(TokenSpeedRequestType::from_frame(b"\x09"), None);
        assert_eq!(TokenSpeedRequestType::from_frame(b""), None);
    }

    /// The pinned cross-language vector decodes field-for-field: the Python
    /// side emits all 24 elements, and the modeled 11-element prefix plus
    /// trailing-field skip must recover every field SMG cares about.
    #[test]
    fn python_request_vector_decodes() {
        let decoded: TokenizedGenerateReqInput =
            decode_msgpack(&hex(PYTHON_REQUEST_VECTOR)).unwrap();
        assert_eq!(decoded.rid, "vec-1");
        assert_eq!(decoded.http_worker_ipc, None);
        assert_eq!(decoded.input_text, None);
        assert_eq!(decoded.input_ids, vec![1, 2, 3]);
        assert!(decoded.return_logprob);
        assert_eq!(decoded.logprob_start_len, -1);
        assert_eq!(decoded.top_logprobs_num, 0);
        assert_eq!(decoded.token_ids_logprob, None);
        assert!(decoded.stream);

        let sp = &decoded.sampling_params;
        assert_eq!(sp.max_new_tokens, Some(8));
        assert_eq!(sp.stop_token_ids, Some(vec![2]));
        assert_eq!(sp.temperature, 0.5);
        assert_eq!(sp.top_p, 0.9);
        assert_eq!(sp.top_k, TOP_K_DISABLED);
        assert_eq!(sp.seed, Some(42));
        assert_eq!(sp.n, 1);
        assert_eq!(sp.stop_strs, Vec::<String>::new());
        assert!(sp.is_normalized);

        // Full struct equality against the same logical request built in Rust.
        assert_eq!(decoded, vector_request());
    }

    /// The encoder emits the shortest valid prefix: an 11-element array
    /// (tag + fields through `stream`) that decodes back to the same request
    /// the full-length Python vector decodes to. The nested sampling params
    /// are always sent in full (29 elements), since `is_normalized` — the
    /// last field — is always set.
    #[test]
    fn encoder_emits_tagged_prefix_through_stream() {
        let request = vector_request();
        let encoded = encode_msgpack(&request).unwrap();

        let Value::Array(array) = decode_value(&encoded).unwrap() else {
            panic!("expected positional array");
        };
        assert_eq!(array.len(), 11);
        assert_eq!(array[0], Value::from(TOKENIZED_GENERATE_REQ_INPUT_TAG));
        assert_eq!(array[1], Value::from("vec-1"));
        let Value::Array(sampling) = &array[5] else {
            panic!("expected nested sampling params array, got {:?}", array[5]);
        };
        assert_eq!(sampling.len(), 29);
        assert_eq!(array[10], Value::from(true)); // stream

        // Round-trip: the prefix encoding is semantically identical to the
        // full-length Python encoding.
        let roundtripped: TokenizedGenerateReqInput = decode_msgpack(&encoded).unwrap();
        assert_eq!(roundtripped, request);
        let from_vector: TokenizedGenerateReqInput =
            decode_msgpack(&hex(PYTHON_REQUEST_VECTOR)).unwrap();
        assert_eq!(roundtripped, from_vector);
    }

    #[test]
    fn timestamp_keeps_text_pd_and_cache_session_wire_positions() {
        for pd in [false, true] {
            for session in [false, true] {
                let mut request = vector_request();
                request.created_time = 1_795_944_297.125;
                if pd {
                    request.bootstrap_host = Some("127.0.0.1".to_string());
                    request.bootstrap_port = Some(8998);
                    request.bootstrap_room = Some(42);
                }
                let encoded = if session {
                    let (bytes, auxiliary) = request.encode_for_session("retained").unwrap();
                    assert!(auxiliary.is_empty());
                    bytes
                } else {
                    encode_msgpack(&request).unwrap()
                };
                let Value::Array(array) = decode_value(&encoded).unwrap() else {
                    panic!("expected positional array");
                };
                assert_eq!(
                    array.len(),
                    if session {
                        26
                    } else if pd {
                        23
                    } else {
                        16
                    }
                );
                assert_eq!(array[15], Value::from(request.created_time));
                if pd {
                    assert_eq!(array[16], Value::from("127.0.0.1"));
                    assert_eq!(array[17], Value::from(8998));
                    assert_eq!(array[18], Value::from(42));
                }
                if session {
                    assert_eq!(array[23], Value::Nil);
                    assert_eq!(array[24], Value::Nil);
                    assert_eq!(array[25], Value::from("retained"));
                }
                let decoded: TokenizedGenerateReqInput = decode_msgpack(&encoded).unwrap();
                assert_eq!(decoded, request);
            }
        }
    }

    #[test]
    fn omitted_time_defaults_to_zero_without_shifting_later_fields() {
        let mut request = vector_request();
        request.created_time = 42.125;
        let Value::Array(array) = decode_value(&encode_msgpack(&request).unwrap()).unwrap() else {
            panic!("expected positional array");
        };
        for length in 11..=16 {
            let prefix = Value::Array(array[..length].to_vec());
            let mut bytes = Vec::new();
            rmpv::encode::write_value(&mut bytes, &prefix).unwrap();
            let decoded: TokenizedGenerateReqInput = decode_msgpack(&bytes).unwrap();
            assert_eq!(
                decoded.created_time,
                if length == 16 { 42.125 } else { 0.0 }
            );
            assert_eq!(decoded.bootstrap_host, None);
        }
    }

    /// A multimodal request must reach wire index 22 (`multimodal_inputs`),
    /// emitting the engine's declared defaults for the unmodeled fields in
    /// between; a text request keeps the 11-element prefix (previous test).
    #[test]
    fn mm_request_emits_wire_arity_through_multimodal_inputs() {
        use std::collections::BTreeMap;

        use crate::{
            codec::tensor::WireTensor,
            protocol::tokenspeed::multimodal::{
                mm_pad_value, TokenSpeedWireMmInputs, TokenSpeedWireMmItem, TokenSpeedWireModality,
            },
        };

        let pad = mm_pad_value(TokenSpeedWireModality::Image, 0xDEAD_BEEF);
        let mut model_specific_data = BTreeMap::new();
        model_specific_data.insert(
            "vit_grid".to_string(),
            WireTensor::from_raw(
                "uint32",
                vec![1, 3],
                vec![1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0],
            ),
        );
        let mut request = vector_request();
        request.rid = "mm-1".to_string();
        request.input_ids = vec![10, pad, pad, pad, 50];
        request.input_ids_unpadded = Some(vec![10, 20, 30, 40, 50]);
        request.multimodal_inputs = Some(TokenSpeedWireMmInputs {
            mm_items: vec![TokenSpeedWireMmItem {
                modality: TokenSpeedWireModality::Image,
                hash: 0xDEAD_BEEF,
                pad_value: pad,
                offsets: vec![(1, 3)],
                feature: Some(WireTensor::from_raw(
                    "bfloat16",
                    vec![3, 2],
                    (0u8..12).collect(),
                )),
                model_specific_data,
                encode_handshake: None,
            }],
            im_token_id: Some(9),
            video_token_id: None,
            ..Default::default()
        });

        let encoded = encode_msgpack(&request).unwrap();

        // Pinned cross-language vector: these exact bytes were decoded
        // field-for-field by TokenSpeed's own `MsgpackDecoder` (msgspec
        // 0.21.1, tokenspeed eaf66b5b) — including tensor dtypes/values and
        // `set_pad_value()` independently reproducing `pad_value`.
        const TS_MM_VECTOR: &str =
            "dc0017b9546f6b656e697a656447656e6572617465526571496e707574a46d6d2d31c0c0950\
             ace09811a46ce09811a46ce09811a4632dc001d08c09102cb3fe0000000000000cb3feccccc\
             cccccccdce40000000cb0000000000000000cb0000000000000000cb0000000000000000cb3\
             ff000000000000000c0c0c0c0c2c3c3c2c0c0c0c02ac0019000c3c3ff00c0c3c0c0c0c2cb00\
             00000000000000c0c0c0c0c0950a141e283297919a01cedeadbeefce09811a469192010393a\
             862666c6f61743136920302c70c03000102030405060708090a0bc081a87669745f67726964\
             93a675696e743332920103c70c03010000000200000003000000c0c0c009c0c0c0c0c0";
        assert_eq!(encoded, hex(TS_MM_VECTOR));

        let Value::Array(array) = decode_value(&encoded).unwrap() else {
            panic!("expected positional array");
        };
        assert_eq!(array.len(), 23);
        assert_eq!(array[0], Value::from(TOKENIZED_GENERATE_REQ_INPUT_TAG));
        // Unmodeled fields between `stream` (10) and `input_ids_unpadded` (21)
        // carry the engine defaults.
        for nil_index in [11usize, 12, 13, 16, 17, 18, 19, 20] {
            assert_eq!(array[nil_index], Value::Nil, "index {nil_index}");
        }
        assert_eq!(array[14], Value::from(false)); // return_hidden_states
        assert_eq!(array[15], Value::from(0.0f64)); // created_time
        assert!(matches!(&array[21], Value::Array(ids) if ids.len() == 5));
        assert!(matches!(&array[22], Value::Array(mm) if mm.len() == 7));

        // SMG never receives requests: the decoder models the text prefix and
        // drains the multimodal tail.
        let decoded: TokenizedGenerateReqInput = decode_msgpack(&encoded).unwrap();
        assert_eq!(decoded.input_ids, request.input_ids);
        assert_eq!(decoded.input_ids_unpadded, None);
        assert_eq!(decoded.multimodal_inputs, None);

        // A timestamp changes only its own slot in the pinned MM vector.
        request.created_time = 42.125;
        let Value::Array(timed) = decode_value(&encode_msgpack(&request).unwrap()).unwrap() else {
            panic!("expected positional array");
        };
        assert_eq!(timed.len(), array.len());
        for (index, value) in array.iter().enumerate() {
            assert_eq!(
                timed[index],
                if index == 15 {
                    Value::from(42.125)
                } else {
                    value.clone()
                }
            );
        }
    }

    /// A disaggregated request reaches wire index 22 like a multimodal one,
    /// with the rendezvous in the engine's own slots (`bootstrap_host` 16,
    /// `bootstrap_port` 17, `bootstrap_room` 18) and the engine's defaults
    /// around them; the decoder reads the three back, and a text request
    /// still keeps the 11-element prefix.
    #[test]
    fn a_disaggregated_request_emits_its_rendezvous_in_the_engines_slots() {
        let mut request = vector_request();
        request.rid = "pd-1".to_string();
        request.bootstrap_host = Some("10.0.0.7".to_string());
        request.bootstrap_port = Some(8998);
        request.bootstrap_room = Some(6_148_914_691_236_517_205);
        request.data_parallel_rank = Some(1);
        let encoded = encode_msgpack(&request).unwrap();

        let Value::Array(array) = decode_value(&encoded).unwrap() else {
            panic!("expected positional array");
        };
        assert_eq!(array.len(), 23);
        assert_eq!(array[16], Value::from("10.0.0.7"));
        assert_eq!(array[17], Value::from(8998));
        assert_eq!(array[18], Value::from(6_148_914_691_236_517_205i64));
        for nil_index in [11usize, 12, 13, 19, 20, 21, 22] {
            assert_eq!(array[nil_index], Value::Nil, "index {nil_index}");
        }
        assert_eq!(array[14], Value::from(false)); // return_hidden_states
        assert_eq!(array[15], Value::from(0.0f64)); // created_time

        // The rendezvous decodes back; the placement is the sender's alone.
        let decoded: TokenizedGenerateReqInput = decode_msgpack(&encoded).unwrap();
        assert_eq!(decoded.bootstrap_host.as_deref(), Some("10.0.0.7"));
        assert_eq!(decoded.bootstrap_port, Some(8998));
        assert_eq!(decoded.bootstrap_room, Some(6_148_914_691_236_517_205));
        assert_eq!(decoded.data_parallel_rank, None);
        assert_eq!(decoded.input_ids, request.input_ids);

        // The Python servicer's rule: a missing host is nil, a zero port or
        // room is kept.
        let mut zeroes = vector_request();
        zeroes.bootstrap_port = Some(0);
        zeroes.bootstrap_room = Some(0);
        let encoded = encode_msgpack(&zeroes).unwrap();
        let Value::Array(array) = decode_value(&encoded).unwrap() else {
            panic!("expected positional array");
        };
        assert_eq!(array.len(), 23);
        assert_eq!(array[16], Value::Nil);
        assert_eq!(array[17], Value::from(0));
        assert_eq!(array[18], Value::from(0i64));
        let decoded: TokenizedGenerateReqInput = decode_msgpack(&encoded).unwrap();
        assert_eq!(
            (
                decoded.bootstrap_host,
                decoded.bootstrap_port,
                decoded.bootstrap_room
            ),
            (None, Some(0), Some(0))
        );

        // A text request keeps the short prefix and decodes with no rendezvous.
        let short = encode_msgpack(&vector_request()).unwrap();
        let Value::Array(array) = decode_value(&short).unwrap() else {
            panic!("expected positional array");
        };
        assert_eq!(array.len(), 11);
        let decoded: TokenizedGenerateReqInput = decode_msgpack(&short).unwrap();
        assert_eq!(decoded.bootstrap_room, None);
        assert_eq!(decoded, vector_request());
    }

    #[test]
    fn decode_rejects_wrong_tag() {
        let mut request_bytes = hex(PYTHON_REQUEST_VECTOR);
        // Corrupt one tag byte: "TokenizedGenerateReqInput" -> "TOkenized...".
        request_bytes[5] = b'O';
        let error = decode_msgpack::<TokenizedGenerateReqInput>(&request_bytes).unwrap_err();
        let rendered = error.to_string();
        assert!(rendered.contains("wrong msgspec tag"), "{rendered}");
        assert!(rendered.contains("TokenizedGenerateReqInput"), "{rendered}");
    }

    #[test]
    fn decode_rejects_truncated_prefix() {
        // Missing modeled fields (here: everything after input_ids) must fail
        // loudly, not silently default.
        let truncated = Value::Array(vec![
            Value::from(TOKENIZED_GENERATE_REQ_INPUT_TAG),
            Value::from("r1"),
            Value::Nil,
            Value::Nil,
            Value::Array(vec![Value::from(1)]),
        ]);
        let mut bytes = Vec::new();
        rmpv::encode::write_value(&mut bytes, &truncated).unwrap();
        let error = decode_msgpack::<TokenizedGenerateReqInput>(&bytes).unwrap_err();
        assert!(
            error.to_string().contains("missing positional field"),
            "{error}"
        );
    }

    fn encode_item(feature_bytes: usize) -> TokenSpeedWireMmItem {
        use crate::{
            codec::tensor::WireTensor,
            protocol::tokenspeed::multimodal::{mm_pad_value, TokenSpeedWireModality},
        };

        let mut model_specific_data = std::collections::BTreeMap::new();
        model_specific_data.insert(
            "vit_grid".to_string(),
            WireTensor::from_raw(
                "uint32",
                vec![1, 3],
                vec![1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0],
            ),
        );
        TokenSpeedWireMmItem {
            modality: TokenSpeedWireModality::Image,
            hash: 0xDEAD_BEEF,
            pad_value: mm_pad_value(TokenSpeedWireModality::Image, 0xDEAD_BEEF),
            offsets: vec![(1, 3)],
            feature: Some(WireTensor::from_raw(
                "bfloat16",
                vec![feature_bytes / 2, 1],
                (0..feature_bytes).map(|i| i as u8).collect(),
            )),
            model_specific_data,
            encode_handshake: None,
        }
    }

    /// The engine's `EncodeRequest` is a tagged positional struct on the
    /// generate request's base: the tag, the base's two unset fields, then
    /// request id, rendezvous host, port and room, then the items (the
    /// prefix the engine's own wire test pins as
    /// `["EncodeRequest", None, None, "e1", "h", 1, 7]`).
    #[test]
    fn encode_request_emits_the_engines_tagged_tuple() {
        let request = TokenSpeedEncodeRequest {
            request_id: "e1".to_string(),
            bootstrap_host: "h".to_string(),
            bootstrap_port: 1,
            bootstrap_room: 7,
            items: vec![encode_item(12)],
        };
        let encoded = encode_msgpack(&request).unwrap();
        let Value::Array(array) = decode_value(&encoded).unwrap() else {
            panic!("expected positional array");
        };
        assert_eq!(array.len(), 8);
        assert_eq!(array[0], Value::from(ENCODE_REQUEST_TAG));
        assert_eq!(array[1], Value::Nil); // rid
        assert_eq!(array[2], Value::Nil); // http_worker_ipc
        assert_eq!(array[3], Value::from("e1"));
        assert_eq!(array[4], Value::from("h"));
        assert_eq!(array[5], Value::from(1));
        assert_eq!(array[6], Value::from(7));
        let Value::Array(items) = &array[7] else {
            panic!("expected the items array");
        };
        assert_eq!(items.len(), 1);
        // One multimodal item is the generate request's 10-slot item.
        assert!(matches!(&items[0], Value::Array(item) if item.len() == 10));
    }

    /// An item's feature at the auxiliary bar leaves the payload as a frame,
    /// as a generate request's multimodal tensors do; a smaller one stays
    /// inline.
    #[test]
    fn encode_request_rides_a_large_feature_as_an_auxiliary_frame() {
        use crate::codec::tensor::{encode_with_aux_frames, TENSOR_AUX_MIN_BYTES};

        let small = TokenSpeedEncodeRequest {
            request_id: "e1".to_string(),
            bootstrap_host: "h".to_string(),
            bootstrap_port: 1,
            bootstrap_room: 7,
            items: vec![encode_item(12)],
        };
        let (_, frames) = encode_with_aux_frames(&small, 0).unwrap();
        assert!(frames.is_empty());

        let large = TokenSpeedEncodeRequest {
            items: vec![encode_item(TENSOR_AUX_MIN_BYTES)],
            ..small
        };
        let (payload, frames) = encode_with_aux_frames(&large, 0).unwrap();
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].len(), TENSOR_AUX_MIN_BYTES);
        assert!(payload.len() < TENSOR_AUX_MIN_BYTES);
    }
}
