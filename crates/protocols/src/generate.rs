use std::{collections::HashMap, fmt, marker::PhantomData, sync::Arc};

use serde::{
    de,
    ser::{SerializeSeq, SerializeStruct},
    Deserialize, Deserializer, Serialize,
};
use serde_json::{Map, Value};
use validator::{Validate, ValidateArgs, ValidationError, ValidationErrors};

use super::{
    common::{
        default_true, deserialize_null_as_false, invalid, invalid_at, is_false, join_ids, on_field,
        validate_batch_len, CachePartition, GenerationRequest, InputIds,
    },
    sampling_params::SamplingParams,
};
use crate::validated::Normalizable;

/// A request to the native generate route: the input as text, token ids or
/// embeddings with its media, the model, the sampling parameters, and the
/// log-probability, hidden-state, session and adapter options.
#[derive(Clone, Debug, Serialize, schemars::JsonSchema)]
pub struct GenerateRequest {
    /// Text input - the native format
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,

    #[serde(
        default = "super::common::default_unknown_model",
        skip_serializing_if = "super::common::is_unknown_model"
    )]
    pub model: String,

    /// Input IDs for tokenized input
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_ids: Option<InputIds>,

    /// Input embeddings for direct embedding input
    /// Can be a 2D array (single request) or 3D array (batch of requests)
    /// Placeholder for future use
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_embeds: Option<Value>,

    /// Image input data
    /// Can be an image instance, file name, URL, or base64 encoded string
    /// Supports single images, lists of images, or nested lists for batch processing
    /// Placeholder for future use
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_data: Option<Value>,

    /// Video input data
    /// Can be a file name, URL, or base64 encoded string
    /// Supports single videos, lists of videos, or nested lists for batch processing
    /// Placeholder for future use
    #[serde(skip_serializing_if = "Option::is_none")]
    pub video_data: Option<Value>,

    /// Audio input data
    /// Can be a file name, URL, or base64 encoded string
    /// Supports single audio files, lists of audio, or nested lists for batch processing
    /// Placeholder for future use
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_data: Option<Value>,

    /// Sampling parameters (the native API's style)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sampling_params: Option<SamplingParams>,

    /// Whether to return logprobs
    #[serde(skip_serializing_if = "Option::is_none")]
    pub return_logprob: Option<bool>,

    /// If return logprobs, the start location in the prompt for returning logprobs.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprob_start_len: Option<i32>,

    /// If return logprobs, the number of top logprobs to return at each position.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_logprobs_num: Option<i32>,

    /// If return logprobs, the token ids to return logprob for.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub token_ids_logprob: Option<Vec<u32>>,

    /// Whether to detokenize tokens in text in the returned logprobs.
    #[serde(default)]
    pub return_text_in_logprobs: bool,

    /// Return the full prompt token ids with each non-streaming response.
    /// The gateway's gRPC path returns them and refuses the flag on a
    /// stream; an HTTP router forwards the flag to the worker.
    #[serde(
        default,
        deserialize_with = "deserialize_null_as_false",
        skip_serializing_if = "is_false"
    )]
    pub return_prompt_token_ids: bool,

    /// Whether to stream the response
    #[serde(default, deserialize_with = "deserialize_null_as_false")]
    pub stream: bool,

    /// Whether to log metrics for this request (e.g. health_generate calls do not log metrics)
    #[serde(default = "default_true")]
    pub log_metrics: bool,

    /// Return model hidden states
    #[serde(default, skip_serializing_if = "is_false")]
    pub return_hidden_states: bool,

    /// The modalities of the image data [image, multi-images, video]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub modalities: Option<Vec<String>>,

    /// Session parameters for continual prompting
    #[serde(skip_serializing_if = "Option::is_none")]
    #[serde(serialize_with = "crate::common::serialize_with_sorted_keys")]
    pub session_params: Option<HashMap<String, Value>>,

    /// Path to LoRA adapter(s) for model customization
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lora_path: Option<String>,

    /// LoRA adapter ID (if pre-loaded)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lora_id: Option<String>,

    /// Custom logit processor for advanced sampling control. Must be a serialized instance
    /// of the engine's `CustomLogitProcessor` (srt/sampling/custom_logit_processor.py).
    /// Use the processor's `to_str()` method to generate the serialized string.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub custom_logit_processor: Option<String>,

    /// For disaggregated inference
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bootstrap_host: Option<String>,

    /// For disaggregated inference
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bootstrap_port: Option<i32>,

    /// For disaggregated inference
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bootstrap_room: Option<i32>,

    /// For disaggregated inference
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bootstrap_pair_key: Option<String>,

    /// Data parallel rank routing
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data_parallel_rank: Option<i32>,

    /// Background response
    #[serde(default)]
    pub background: bool,

    /// Conversation ID for tracking
    #[serde(skip_serializing_if = "Option::is_none")]
    pub conversation_id: Option<String>,

    /// Priority for the request
    #[serde(skip_serializing_if = "Option::is_none")]
    pub priority: Option<i32>,

    /// Extra key for classifying the request (e.g. cache_salt)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extra_key: Option<String>,

    /// Whether to disallow logging for this request (e.g. due to ZDR)
    #[serde(default)]
    pub no_logs: bool,

    /// Custom metric labels
    #[serde(skip_serializing_if = "Option::is_none")]
    #[serde(serialize_with = "crate::common::serialize_with_sorted_keys")]
    pub custom_labels: Option<HashMap<String, String>>,

    /// Whether to return bytes for image generation
    #[serde(default)]
    pub return_bytes: bool,

    /// Whether to return entropy
    #[serde(default)]
    pub return_entropy: bool,

    /// Request ID for tracking (inherited from BaseReq in Python)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rid: Option<String>,

    /// Additional fields not explicitly defined above (e.g. engine-specific parameters)
    #[serde(flatten)]
    pub other: Map<String, Value>,
}

#[inline(always)]
fn write_fresh_field<T>(slot: &mut T, value: T) {
    std::mem::forget(std::mem::replace(slot, value));
}

struct NullAsFalseSeed;

impl<'de> de::DeserializeSeed<'de> for NullAsFalseSeed {
    type Value = bool;

    #[inline]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserialize_null_as_false(deserializer)
    }
}

// Distinct `const SLOT` values give each `deserialize_option`/`visit_some` call site
// its own single-caller monomorphization so LLVM inlines it; keep each slot unique.
struct OptSeed<const SLOT: u8, T>(PhantomData<T>);

impl<'de, const SLOT: u8, T: Deserialize<'de>> de::DeserializeSeed<'de> for OptSeed<SLOT, T> {
    type Value = Option<T>;

    #[inline(always)]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Option<T>, D::Error> {
        deserializer.deserialize_option(self)
    }
}

impl<'de, const SLOT: u8, T: Deserialize<'de>> de::Visitor<'de> for OptSeed<SLOT, T> {
    type Value = Option<T>;

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("option")
    }

    #[inline(always)]
    fn visit_none<E: de::Error>(self) -> Result<Option<T>, E> {
        Ok(None)
    }

    #[inline(always)]
    fn visit_unit<E: de::Error>(self) -> Result<Option<T>, E> {
        Ok(None)
    }

    #[inline(always)]
    fn visit_some<D: Deserializer<'de>>(self, deserializer: D) -> Result<Option<T>, D::Error> {
        T::deserialize(deserializer).map(Some)
    }
}

macro_rules! sampling_field_value {
    (opt_f32($slot:literal), $map:expr) => {
        $map.next_value_seed(OptSeed::<$slot, f32>(PhantomData))
    };
    (opt_u32($slot:literal), $map:expr) => {
        $map.next_value_seed(OptSeed::<$slot, u32>(PhantomData))
    };
    (opt_bool($slot:literal), $map:expr) => {
        $map.next_value_seed(OptSeed::<$slot, bool>(PhantomData))
    };
    (plain, $map:expr) => {
        $map.next_value()
    };
}

macro_rules! sampling_params_other_fields {
    ($( $var:ident => $field:ident : $kind:ident $(($slot:literal))? ),* $(,)?) => {
        #[derive(Clone, Copy)]
        #[repr(u8)]
        enum SamplingField {
            Temperature = 0,
            MaxNewTokens = 1,
            $( $var, )*
        }

        impl SamplingField {
            const FIELDS: &'static [&'static str] = &[
                "temperature",
                "max_new_tokens",
                $( stringify!($field), )*
            ];

            const ALL: &'static [Self] = &[
                Self::Temperature,
                Self::MaxNewTokens,
                $( Self::$var, )*
            ];

            #[inline(always)]
            const fn bit(self) -> u32 {
                1u32 << (self as u8)
            }

            #[cold]
            fn from_index(index: u64) -> Option<Self> {
                usize::try_from(index)
                    .ok()
                    .and_then(|idx| Self::ALL.get(idx).copied())
            }

            #[cold]
            const fn name(self) -> &'static str {
                match self {
                    Self::Temperature => "temperature",
                    Self::MaxNewTokens => "max_new_tokens",
                    $( Self::$var => stringify!($field), )*
                }
            }

            #[inline(always)]
            fn from_str(key: &str) -> Option<Self> {
                match key {
                    "temperature" => Some(Self::Temperature),
                    "max_new_tokens" => Some(Self::MaxNewTokens),
                    $( stringify!($field) => Some(Self::$var), )*
                    _ => None,
                }
            }
        }

        #[inline(never)]
        fn finish_sampling_params_full<'de, A: de::MapAccess<'de>>(
            mut field: SamplingField,
            mut map: A,
            sp: &mut SamplingParams,
            mut seen: u32,
        ) -> Result<(), A::Error> {
            loop {
                match field {
                    SamplingField::Temperature => {
                        sp.temperature = map.next_value_seed(OptSeed::<8, f32>(PhantomData))?;
                    }
                    SamplingField::MaxNewTokens => {
                        sp.max_new_tokens = map.next_value_seed(OptSeed::<9, u32>(PhantomData))?;
                    }
                    $(
                        SamplingField::$var => {
                            write_fresh_field(&mut sp.$field, sampling_field_value!($kind $(($slot))?, map)?);
                        }
                    )*
                }
                loop {
                    let Some(next) = map.next_key_seed(SamplingKeySeed::<false>)? else {
                        return Ok(());
                    };
                    match next {
                        Some(known) => {
                            let bit = known.bit();
                            if seen & bit != 0 {
                                return Err(de::Error::duplicate_field(known.name()));
                            }
                            seen |= bit;
                            field = known;
                            break;
                        }
                        None => {
                            let _: de::IgnoredAny = map.next_value()?;
                        }
                    }
                }
            }
        }

        const _: fn(&SamplingParams) = |sp| {
            let SamplingParams { temperature: _, max_new_tokens: _, $( $field: _, )* } = sp;
        };

        const _: () = assert!(SamplingField::FIELDS.len() <= u32::BITS as usize);
    };
}

sampling_params_other_fields! {
    TopP => top_p : opt_f32(3),
    TopK => top_k : plain,
    FrequencyPenalty => frequency_penalty : opt_f32(4),
    PresencePenalty => presence_penalty : opt_f32(5),
    RepetitionPenalty => repetition_penalty : opt_f32(6),
    Stop => stop : plain,
    IgnoreEos => ignore_eos : opt_bool(10),
    SkipSpecialTokens => skip_special_tokens : opt_bool(11),
    JsonSchema => json_schema : plain,
    Regex => regex : plain,
    Ebnf => ebnf : plain,
    MinP => min_p : opt_f32(7),
    MinNewTokens => min_new_tokens : opt_u32(12),
    StopTokenIds => stop_token_ids : plain,
    NoStopTrim => no_stop_trim : opt_bool(13),
    N => n : opt_u32(14),
    SamplingSeed => sampling_seed : plain,
    CustomParams => custom_params : plain,
}

struct SamplingKeySeed<const FAST: bool>;

impl<'de, const FAST: bool> de::DeserializeSeed<'de> for SamplingKeySeed<FAST> {
    type Value = Option<SamplingField>;

    #[inline(always)]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_identifier(self)
    }
}

impl<'de, const FAST: bool> de::Visitor<'de> for SamplingKeySeed<FAST> {
    type Value = Option<SamplingField>;

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("field identifier")
    }

    #[inline(always)]
    fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
        if FAST {
            match value {
                "temperature" => Ok(Some(SamplingField::Temperature)),
                "max_new_tokens" => Ok(Some(SamplingField::MaxNewTokens)),
                other => Ok(SamplingField::from_str(other)),
            }
        } else {
            Ok(SamplingField::from_str(value))
        }
    }

    #[inline(always)]
    fn visit_borrowed_str<E: de::Error>(self, value: &'de str) -> Result<Self::Value, E> {
        self.visit_str(value)
    }

    #[cold]
    fn visit_u64<E: de::Error>(self, value: u64) -> Result<Self::Value, E> {
        Ok(SamplingField::from_index(value))
    }

    #[cold]
    fn visit_bytes<E: de::Error>(self, value: &[u8]) -> Result<Self::Value, E> {
        Ok(std::str::from_utf8(value)
            .ok()
            .and_then(SamplingField::from_str))
    }
}

struct SamplingOptSeed<'a>(&'a mut Option<SamplingParams>);

impl<'de> de::DeserializeSeed<'de> for SamplingOptSeed<'_> {
    type Value = ();

    #[inline(always)]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_option(self)
    }
}

impl<'de> de::Visitor<'de> for SamplingOptSeed<'_> {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("option")
    }

    #[inline(always)]
    fn visit_none<E: de::Error>(self) -> Result<(), E> {
        Ok(())
    }

    #[inline(always)]
    fn visit_unit<E: de::Error>(self) -> Result<(), E> {
        Ok(())
    }

    #[inline(always)]
    fn visit_some<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_struct(
            "SamplingParams",
            SamplingField::FIELDS,
            SamplingParamsHotVisitor(self.0),
        )
    }
}

struct SamplingParamsHotVisitor<'a>(&'a mut Option<SamplingParams>);

impl<'de> de::Visitor<'de> for SamplingParamsHotVisitor<'_> {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("struct SamplingParams")
    }

    #[cold]
    #[inline(never)]
    fn visit_seq<A: de::SeqAccess<'de>>(self, seq: A) -> Result<(), A::Error> {
        *self.0 = Some(SamplingParams::deserialize(
            de::value::SeqAccessDeserializer::new(seq),
        )?);
        Ok(())
    }

    #[inline]
    fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        let mut seen: u32 = 0;
        let mut temperature: Option<f32> = None;
        let mut max_new_tokens: Option<u32> = None;

        while let Some(field) = map.next_key_seed(SamplingKeySeed::<true>)? {
            match field {
                Some(SamplingField::Temperature) => {
                    if seen & SamplingField::Temperature.bit() != 0 {
                        return Err(de::Error::duplicate_field("temperature"));
                    }
                    seen |= SamplingField::Temperature.bit();
                    temperature = map.next_value_seed(OptSeed::<1, f32>(PhantomData))?;
                }
                Some(SamplingField::MaxNewTokens) => {
                    if seen & SamplingField::MaxNewTokens.bit() != 0 {
                        return Err(de::Error::duplicate_field("max_new_tokens"));
                    }
                    seen |= SamplingField::MaxNewTokens.bit();
                    max_new_tokens = map.next_value_seed(OptSeed::<2, u32>(PhantomData))?;
                }
                Some(other) => {
                    seen |= other.bit();
                    let sp = self.0.insert(SamplingParams {
                        temperature,
                        max_new_tokens,
                        ..SamplingParams::default()
                    });
                    return finish_sampling_params_full(other, map, sp, seen);
                }
                None => {
                    let _: de::IgnoredAny = map.next_value()?;
                }
            }
        }
        *self.0 = Some(SamplingParams {
            temperature,
            max_new_tokens,
            ..SamplingParams::default()
        });
        Ok(())
    }
}

type SpNums = (Option<f32>, Option<u32>);

#[inline(always)]
fn empty_generate_request() -> GenerateRequest {
    gen_with::<false>(String::new(), None, (None, None))
}

#[inline(always)]
fn gen_with<const SP: bool>(model: String, text: Option<String>, n: SpNums) -> GenerateRequest {
    let other = Map::new();
    let sampling_params = SP.then(|| {
        let mut p = SamplingParams::default();
        (p.temperature, p.max_new_tokens) = n;
        p
    });
    GenerateRequest {
        text,
        model,
        input_ids: None,
        input_embeds: None,
        image_data: None,
        video_data: None,
        audio_data: None,
        sampling_params,
        return_logprob: None,
        logprob_start_len: None,
        top_logprobs_num: None,
        token_ids_logprob: None,
        return_text_in_logprobs: false,
        return_prompt_token_ids: false,
        stream: false,
        log_metrics: default_true(),
        return_hidden_states: false,
        modalities: None,
        session_params: None,
        lora_path: None,
        lora_id: None,
        custom_logit_processor: None,
        bootstrap_host: None,
        bootstrap_port: None,
        bootstrap_room: None,
        bootstrap_pair_key: None,
        data_parallel_rank: None,
        background: false,
        conversation_id: None,
        priority: None,
        extra_key: None,
        no_logs: false,
        custom_labels: None,
        return_bytes: false,
        return_entropy: false,
        rid: None,
        other,
    }
}

macro_rules! generate_field_value {
    (plain, $map:expr) => {
        $map.next_value()
    };
    (null_false, $map:expr) => {
        $map.next_value_seed(NullAsFalseSeed)
    };
}

macro_rules! generate_request_fields {
    ($( $variant:ident => $field:ident : $kind:ident ),* $(,)?) => {
        #[derive(Clone, Copy)]
        #[repr(u8)]
        enum GenerateRequestField {
            Text = 0,
            Model = 1,
            SamplingParams = 2,
            $( $variant, )*
        }

        impl GenerateRequestField {
            const COUNT: usize = 3 + [$( stringify!($field) ),*].len();

            #[inline(always)]
            const fn bit(self) -> u64 {
                1u64 << (self as u8)
            }

            #[cold]
            const fn name(self) -> &'static str {
                match self {
                    Self::Text => "text",
                    Self::Model => "model",
                    Self::SamplingParams => "sampling_params",
                    $( Self::$variant => stringify!($field), )*
                }
            }

            #[inline]
            fn from_str(key: &str) -> Option<Self> {
                match key {
                    "text" => Some(Self::Text),
                    "model" => Some(Self::Model),
                    "sampling_params" => Some(Self::SamplingParams),
                    $( stringify!($field) => Some(Self::$variant), )*
                    _ => None,
                }
            }
        }

        const _: () = assert!(GenerateRequestField::COUNT <= u64::BITS as usize);

        #[inline(never)]
        fn finish_generate_request_with_optional_fields<'de, A: de::MapAccess<'de>>(
            mut field: GenerateRequestField,
            map: &mut A,
            req: &mut GenerateRequest,
            mut seen: u64,
        ) -> Result<u64, A::Error> {
            let mut unknown_key: Option<String> = None;
            loop {
                match field {
                    GenerateRequestField::Text => {
                        write_fresh_field(&mut req.text, map.next_value()?);
                    }
                    GenerateRequestField::Model => {
                        write_fresh_field(&mut req.model, map.next_value()?);
                    }
                    GenerateRequestField::SamplingParams => {
                        map.next_value_seed(SamplingOptSeed(&mut req.sampling_params))?;
                    }
                    $(
                        GenerateRequestField::$variant => {
                            write_fresh_field(
                                &mut req.$field,
                                generate_field_value!($kind, map)?,
                            );
                        }
                    )*
                }
                loop {
                    let Some(next) = map.next_key_seed(GenerateRequestKeySeed::<false>(&mut unknown_key))?
                    else {
                        return Ok(seen);
                    };
                    match next {
                        Some(known) => {
                            let bit = known.bit();
                            if seen & bit != 0 {
                                return Err(de::Error::duplicate_field(known.name()));
                            }
                            seen |= bit;
                            field = known;
                            break;
                        }
                        None => {
                            insert_unknown_generate_field(&mut req.other, &mut unknown_key, map)?;
                        }
                    }
                }
            }
        }

        const _: fn(&GenerateRequest) = |req| {
            let GenerateRequest {
                text: _,
                model: _,
                sampling_params: _,
                $( $field: _, )*
                other: _,
            } = req;
        };
    };
}

generate_request_fields! {
    InputIds => input_ids : plain,
    InputEmbeds => input_embeds : plain,
    ImageData => image_data : plain,
    VideoData => video_data : plain,
    AudioData => audio_data : plain,
    ReturnLogprob => return_logprob : plain,
    LogprobStartLen => logprob_start_len : plain,
    TopLogprobsNum => top_logprobs_num : plain,
    TokenIdsLogprob => token_ids_logprob : plain,
    ReturnTextInLogprobs => return_text_in_logprobs : plain,
    ReturnPromptTokenIds => return_prompt_token_ids : null_false,
    Stream => stream : null_false,
    LogMetrics => log_metrics : plain,
    ReturnHiddenStates => return_hidden_states : plain,
    Modalities => modalities : plain,
    SessionParams => session_params : plain,
    LoraPath => lora_path : plain,
    LoraId => lora_id : plain,
    CustomLogitProcessor => custom_logit_processor : plain,
    BootstrapHost => bootstrap_host : plain,
    BootstrapPort => bootstrap_port : plain,
    BootstrapRoom => bootstrap_room : plain,
    BootstrapPairKey => bootstrap_pair_key : plain,
    DataParallelRank => data_parallel_rank : plain,
    Background => background : plain,
    ConversationId => conversation_id : plain,
    Priority => priority : plain,
    ExtraKey => extra_key : plain,
    NoLogs => no_logs : plain,
    CustomLabels => custom_labels : plain,
    ReturnBytes => return_bytes : plain,
    ReturnEntropy => return_entropy : plain,
    Rid => rid : plain,
}

#[cold]
#[inline(never)]
fn store_unknown_generate_key(slot: &mut Option<String>, key: &str) {
    *slot = Some(key.to_owned());
}

#[inline(never)]
fn lookup_other_generate_key(slot: &mut Option<String>, key: &str) -> Option<GenerateRequestField> {
    if let Some(field) = GenerateRequestField::from_str(key) {
        return Some(field);
    }
    *slot = Some(key.to_owned());
    None
}

struct GenerateRequestKeySeed<'a, const FAST: bool>(&'a mut Option<String>);

impl<'de, const FAST: bool> de::DeserializeSeed<'de> for GenerateRequestKeySeed<'_, FAST> {
    type Value = Option<GenerateRequestField>;

    #[inline(always)]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_str(self)
    }
}

impl<'de, const FAST: bool> de::Visitor<'de> for GenerateRequestKeySeed<'_, FAST> {
    type Value = Option<GenerateRequestField>;

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("field identifier")
    }

    #[inline(always)]
    fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
        if FAST {
            match value {
                "text" => Ok(Some(GenerateRequestField::Text)),
                "model" => Ok(Some(GenerateRequestField::Model)),
                "sampling_params" => Ok(Some(GenerateRequestField::SamplingParams)),
                other => Ok(lookup_other_generate_key(self.0, other)),
            }
        } else if let Some(field) = GenerateRequestField::from_str(value) {
            Ok(Some(field))
        } else {
            store_unknown_generate_key(self.0, value);
            Ok(None)
        }
    }

    #[inline(always)]
    fn visit_borrowed_str<E: de::Error>(self, value: &'de str) -> Result<Self::Value, E> {
        self.visit_str(value)
    }

    fn visit_string<E: de::Error>(self, value: String) -> Result<Self::Value, E> {
        if let Some(field) = GenerateRequestField::from_str(&value) {
            return Ok(Some(field));
        }
        *self.0 = Some(value);
        Ok(None)
    }

    fn visit_bytes<E: de::Error>(self, value: &[u8]) -> Result<Self::Value, E> {
        match std::str::from_utf8(value) {
            Ok(text) => self.visit_str(text),
            Err(_) => Err(de::Error::invalid_value(
                de::Unexpected::Bytes(value),
                &self,
            )),
        }
    }
}

#[cold]
#[inline(never)]
fn insert_unknown_generate_field<'de, A: de::MapAccess<'de>>(
    other: &mut Map<String, Value>,
    unknown_key: &mut Option<String>,
    map: &mut A,
) -> Result<(), A::Error> {
    let key = unknown_key.take().unwrap_or_default();
    let value = map.next_value()?;
    other.insert(key, value);
    Ok(())
}

struct GenerateRequestVisitor<'a>(&'a mut GenerateRequest);

impl<'de> de::Visitor<'de> for GenerateRequestVisitor<'_> {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("struct GenerateRequest")
    }

    #[inline(never)]
    fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        let req = self.0;
        let mut seen: u64 = 0;
        let mut unknown_key: Option<String> = None;
        while let Some(field) =
            map.next_key_seed(GenerateRequestKeySeed::<true>(&mut unknown_key))?
        {
            match field {
                Some(known) => {
                    let bit = known.bit();
                    if seen & bit != 0 {
                        return Err(de::Error::duplicate_field(known.name()));
                    }
                    seen |= bit;
                    match known {
                        GenerateRequestField::Text => {
                            write_fresh_field(&mut req.text, map.next_value()?);
                        }
                        GenerateRequestField::Model => {
                            write_fresh_field(&mut req.model, map.next_value()?);
                        }
                        GenerateRequestField::SamplingParams => {
                            map.next_value_seed(SamplingOptSeed(&mut req.sampling_params))?;
                        }
                        optional => {
                            seen = finish_generate_request_with_optional_fields(
                                optional, &mut map, req, seen,
                            )?;
                            break;
                        }
                    }
                }
                None => {
                    insert_unknown_generate_field(&mut req.other, &mut unknown_key, &mut map)?;
                }
            }
        }
        if seen & GenerateRequestField::Model.bit() == 0 {
            req.model = super::common::default_unknown_model();
        }
        Ok(())
    }
}

impl GenerateRequest {
    #[inline(always)]
    pub(crate) fn deserialize_into<'de, D: Deserializer<'de>>(
        &mut self,
        deserializer: D,
    ) -> Result<(), D::Error> {
        deserializer.deserialize_map(GenerateRequestVisitor(self))
    }
}

impl<'de> Deserialize<'de> for GenerateRequest {
    #[inline(always)]
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut out: Result<Self, D::Error> = Ok(empty_generate_request());
        if let Ok(req) = &mut out {
            if let Err(err) = req.deserialize_into(deserializer) {
                out = Err(err);
            }
        }
        out
    }
}

#[cfg(feature = "axum")]
pub(crate) mod fast_json {
    use std::borrow::Cow;

    use super::*;

    #[inline(never)]
    fn write_hot_sp(slot: &mut Option<SamplingParams>, vals: (Option<f32>, Option<u32>)) {
        let mut sp = SamplingParams::default();
        (sp.temperature, sp.max_new_tokens) = vals;
        write_fresh_field(slot, Some(sp));
    }

    struct Cursor<'a>(&'a str);

    impl<'a> Cursor<'a> {
        #[inline(always)]
        fn skip_ws(&mut self) {
            if self.0.as_bytes().first().is_some_and(|&b| b <= b' ') {
                self.skip_ws_slow();
            }
        }

        #[cold]
        #[inline(never)]
        fn skip_ws_slow(&mut self) {
            while let Some(b' ' | b'\t' | b'\n' | b'\r') = self.0.as_bytes().first() {
                self.0 = &self.0[1..];
            }
        }

        #[inline(always)]
        fn sep(&mut self, byte: u8) -> Option<()> {
            self.skip_ws();
            self.0 = self.0.strip_prefix(byte as char)?;
            self.skip_ws();
            Some(())
        }

        #[inline(always)]
        fn next_or_end(&mut self, close: u8) -> Option<bool> {
            self.skip_ws();
            if let Some(rest) = self.0.strip_prefix(',') {
                self.0 = rest;
                self.skip_ws();
                return Some(true);
            }
            self.0 = self.0.strip_prefix(close as char)?;
            Some(false)
        }

        #[inline(always)]
        fn read_str(&mut self, rest: &'a str) -> Result<&'a str, bool> {
            let (bytes, mut off) = (rest.as_bytes(), 0usize);
            #[cfg(target_endian = "little")]
            for &c in bytes.as_chunks::<8>().0 {
                let w = u64::from_le_bytes(c);
                let z = |v: u64| v.wrapping_sub(0x0101_0101_0101_0101) & !v & 0x8080_8080_8080_8080;
                let ctrl = w.wrapping_sub(0x2020_2020_2020_2020) & !w & 0x8080_8080_8080_8080;
                let m = ctrl | z(w ^ 0x2222_2222_2222_2222) | z(w ^ 0x5C5C_5C5C_5C5C_5C5C);
                if m != 0 {
                    off += (m.trailing_zeros() >> 3) as usize;
                    break;
                }
                off += 8;
            }
            for &b in &bytes[off..] {
                if b == b'"' {
                    self.0 = &rest[off + 1..];
                    return Ok(&rest[..off]);
                } else if b == b'\\' || b < 0x20 {
                    return Err(b == b'\\');
                }
                off += 1;
            }
            Err(false)
        }

        #[cold]
        #[inline(never)]
        fn read_escaped_str(&mut self) -> Option<String> {
            let (mut s, mut out) = (self.0.strip_prefix('"')?, String::with_capacity(64));
            loop {
                let i = s
                    .as_bytes()
                    .iter()
                    .position(|&c| c == b'"' || c == b'\\' || c < 0x20)?;
                out.push_str(&s[..i]);
                if s.as_bytes()[i] == b'"' {
                    self.0 = &s[i + 1..];
                    return Some(out);
                }
                let &esc = (s.as_bytes()[i] == b'\\').then(|| s.as_bytes().get(i + 1))??;
                s = s.get(i + 2..)?;
                out.push(match b"\"\\/bfnrt".iter().position(|&c| c == esc) {
                    Some(p) => b"\"\\/\x08\x0c\n\r\t"[p] as char,
                    None if esc == b'u' => {
                        let (mut cp, rest) = (hex4(s)?, &s[4..]);
                        s = rest;
                        if (0xD800..=0xDBFF).contains(&cp) {
                            let lo = hex4(s.strip_prefix("\\u")?)?;
                            s = (0xDC00..=0xDFFF).contains(&lo).then(|| &s[6..])?;
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                        }
                        char::from_u32(cp)?
                    }
                    None => return None,
                });
            }
        }

        #[inline(always)]
        fn read_cow_str(&mut self) -> Option<Cow<'a, str>> {
            match self.read_str(self.0.strip_prefix('"')?) {
                Ok(s) => Some(Cow::Borrowed(s)),
                Err(true) => Some(Cow::Owned(self.read_escaped_str()?)),
                Err(false) => None,
            }
        }

        #[inline(always)]
        fn strip_key(&mut self, prefix: &str, name: &'a str) -> Option<Cow<'a, str>> {
            self.0 = self.0.strip_prefix(prefix)?;
            self.skip_ws();
            Some(Cow::Borrowed(name))
        }

        fn read_opt_input_ids(&mut self) -> Option<Option<InputIds>> {
            let saved = self.0;
            if let Some(rest) = self.0.strip_prefix('[') {
                self.0 = rest;
                self.skip_ws();
                let mut ids = Vec::new();
                while let Some(Some((v, _))) = self.read_opt_num(false) {
                    let (Ok(id), Some(m)) = (i32::try_from(v), self.next_or_end(b']')) else {
                        break;
                    };
                    ids.push(id);
                    if !m {
                        return Some(Some(InputIds::Single(ids)));
                    }
                }
                self.0 = saved;
            }
            self.res()
        }

        fn read_val<const MAX: u8>(&mut self) -> Option<Value> {
            if self.0.starts_with('"') {
                return Some(Value::String(self.read_cow_str()?.into_owned()));
            }
            self.read_opt_bool()
                .map(|b| b.map_or(Value::Null, Value::Bool))
                .or_else(|| self.res::<Val<MAX>>().map(|v| v.0))
        }

        fn read_session_params(&mut self) -> Option<Option<HashMap<String, Value>>> {
            self.skip_ws();
            if self.0.strip_prefix("null").map(|r| self.0 = r).is_some() {
                return Some(None);
            }
            self.sep(b'{')?;
            let mut map = HashMap::new();
            if self.0.strip_prefix('}').map(|x| self.0 = x).is_none() {
                loop {
                    let k = self.read_key()?;
                    (!k.starts_with("$serde_json::private::")).then_some(())?;
                    map.insert(k.into_owned(), self.read_val::<126>()?);
                    if !self.next_or_end(b'}')? {
                        break;
                    }
                }
            }
            Some(Some(map))
        }

        #[inline(always)]
        fn read_key(&mut self) -> Option<Cow<'a, str>> {
            let k = self.read_cow_str()?;
            self.sep(b':')?;
            Some(k)
        }

        #[inline(never)]
        fn res<R: Deserialize<'a>>(&mut self) -> Option<R> {
            let _g = crate::kind_read::enter_direct::<GenerateRequest>();
            let mut stream = serde_json::Deserializer::from_str(self.0).into_iter::<R>();
            let val = stream.next()?.ok()?;
            self.0 = self.0.get(stream.byte_offset()..)?;
            Some(val)
        }

        #[inline(always)]
        fn read_opt_num(&mut self, allow_frac: bool) -> Option<Option<(u64, usize)>> {
            let (b, &b0) = (self.0.as_bytes(), self.0.as_bytes().first()?);
            if !b0.is_ascii_digit() {
                self.0 = self.0.strip_prefix("null")?;
                return Some(None);
            }
            let (mut val, mut i, mut frac) = (u64::from(b0 - b'0'), 1usize, 0usize);
            while b0 != b'0' && b.get(i).is_some_and(u8::is_ascii_digit) {
                (!allow_frac || i < 9).then_some(())?;
                val = val.checked_mul(10)?.checked_add(u64::from(b[i] - b'0'))?;
                (allow_frac || val <= u64::from(u32::MAX)).then_some(())?;
                i += 1;
            }
            if allow_frac && b.get(i) == Some(&b'.') {
                i += 1;
                while b.get(i).is_some_and(u8::is_ascii_digit) {
                    (frac < 4 && i <= 10).then(|| frac += 1)?;
                    val = val * 10 + u64::from(b[i] - b'0');
                    i += 1;
                }
                (frac > 0).then_some(())?;
            }
            (!matches!(b.get(i), Some(b'0'..=b'9' | b'.' | b'e' | b'E'))).then_some(())?;
            self.0 = &self.0[i..];
            Some(Some((val, frac)))
        }

        #[inline(always)]
        fn read_opt_f32(&mut self) -> Option<Option<f32>> {
            self.read_opt_num(true)
                .map(|n| n.map(|(v, f)| ((v as f64) / [1.0, 1e1, 1e2, 1e3, 1e4][f]) as f32))
                .or_else(|| self.res())
        }

        #[inline(always)]
        fn read_opt_bool(&mut self) -> Option<Option<bool>> {
            let (n, val) = match self.0.as_bytes() {
                [b't', b'r', b'u', b'e', ..] => (4, Some(true)),
                [b'f', b'a', b'l', b's', b'e', ..] => (5, Some(false)),
                [b'n', b'u', b'l', b'l', ..] => (4, None),
                _ => return None,
            };
            self.0 = &self.0[n..];
            Some(val)
        }

        #[cold]
        #[inline(never)]
        fn read_opt_stop(&mut self) -> Option<Option<crate::common::StringOrArray>> {
            use crate::common::StringOrArray as S;
            self.skip_ws();
            if self.0.strip_prefix("null").map(|r| self.0 = r).is_some() {
                return Some(None);
            }
            if self.0.starts_with('"') {
                return Some(Some(S::String(self.read_cow_str()?.into_owned())));
            }
            self.sep(b'[')?;
            let mut out = Vec::new();
            if self.0.strip_prefix(']').map(|r| self.0 = r).is_none() {
                loop {
                    out.push(self.read_cow_str()?.into_owned());
                    if !self.next_or_end(b']')? {
                        break;
                    }
                }
            }
            Some(Some(S::Array(out)))
        }

        #[cold]
        #[inline(never)]
        fn sp_seq(&mut self, slot: &mut Option<SamplingParams>) -> Option<()> {
            macro_rules! seq {
                ($($a:ident),*; $($b:ident),*) => {{ self.sep(b'[')?; let mut p = SamplingParams::default(); $(if let Some(r) = self.0.strip_prefix("null") { self.0 = r; } else { write_fresh_field(&mut p.$a, self.res()?); } self.sep(b',')?;)* write_fresh_field(&mut p.stop, self.read_opt_stop()?); self.sep(b',')?; $(if let Some(r) = self.0.strip_prefix("null") { self.0 = r; } else { write_fresh_field(&mut p.$b, self.res()?); } self.sep(b',')?;)* if let Some(r) = self.0.strip_prefix("null") { self.0 = r; } else { matches!(self.0.as_bytes().first(), Some(b'{')).then_some(())?; write_fresh_field(&mut p.custom_params, match self.res::<Val<126>>()?.0 { Value::Object(m) => Some(m), _ => return None }); } self.sep(b']')?; write_fresh_field(slot, Some(p)); Some(()) }};
            }
            seq! { temperature, max_new_tokens, top_p, top_k, frequency_penalty, presence_penalty, repetition_penalty; ignore_eos, skip_special_tokens, json_schema, regex, ebnf, min_p, min_new_tokens, stop_token_ids, no_stop_trim, n, sampling_seed }
        }

        #[inline(always)]
        fn try_hot_sampling_params(&mut self, slot: &mut Option<SamplingParams>) -> Option<()> {
            if self.0.strip_prefix("null").map(|r| self.0 = r).is_some() {
                return Some(());
            }
            if self.0.starts_with('[') {
                return self.sp_seq(slot);
            }
            self.sep(b'{')?;
            let (mut seen, mut temp, mut max_tok) = (0u32, None, None);
            if self.0.strip_prefix('}').map(|r| self.0 = r).is_none() {
                use SamplingField as S;
                loop {
                    let key = self
                        .strip_key(r#""max_new_tokens":"#, "max_new_tokens")
                        .or_else(|| self.strip_key(r#""temperature":"#, "temperature"))
                        .or_else(|| self.read_key())?;
                    match &*key {
                        "max_new_tokens" if seen & S::MaxNewTokens.bit() == 0 => {
                            seen |= S::MaxNewTokens.bit();
                            max_tok = self.read_opt_num(false)?.map(|(v, _)| v as u32);
                        }
                        "temperature" if seen & S::Temperature.bit() == 0 => {
                            seen |= S::Temperature.bit();
                            temp = self.read_opt_f32()?;
                        }
                        "max_new_tokens" | "temperature" => return None,
                        _ => {
                            write_hot_sp(slot, (temp, max_tok));
                            return self.sp(key, slot.as_mut()?, seen);
                        }
                    }
                    if !self.next_or_end(b'}')? {
                        break;
                    }
                }
            }
            write_hot_sp(slot, (temp, max_tok));
            Some(())
        }

        #[inline(never)]
        fn sp(&mut self, mut k: Cow<'a, str>, p: &mut SamplingParams, mut m: u32) -> Option<()> {
            macro_rules! sp_fields {
                (f: [$($f:ident => $ff:ident),*], u: [$($u:ident => $fu:ident),*], b: [$($b:ident => $fb:ident),*], s: [$($s:ident => $fs:ident),*]) => { loop {
                    if let Some(field) = SamplingField::from_str(&k) { (m & field.bit() == 0).then(|| m |= field.bit())?; match field {
                        $(SamplingField::$f => p.$ff = self.read_opt_f32()?,)* $(SamplingField::$u => p.$fu = self.read_opt_num(false)?.map(|(v, _)| v as u32),)*
                        $(SamplingField::$b => p.$fb = self.read_opt_bool()?,)* $(SamplingField::$s => write_fresh_field(&mut p.$fs, self.res()?),)*
                        SamplingField::Stop => write_fresh_field(&mut p.stop, self.read_opt_stop()?),
                        SamplingField::CustomParams => { self.skip_ws(); matches!(self.0.as_bytes().first(), Some(b'{' | b'n')).then_some(())?; write_fresh_field(&mut p.custom_params, match self.res::<Val<126>>()?.0 { Value::Null => None, Value::Object(m) => Some(m), _ => return None }); }
                    } } else { let _: de::IgnoredAny = self.res()?; }
                    if !self.next_or_end(b'}')? { return Some(()); } k = self.read_key()?;
                } };
            }
            sp_fields! {
                f: [Temperature => temperature, TopP => top_p, FrequencyPenalty => frequency_penalty, PresencePenalty => presence_penalty, RepetitionPenalty => repetition_penalty, MinP => min_p],
                u: [MaxNewTokens => max_new_tokens, MinNewTokens => min_new_tokens, N => n],
                b: [IgnoreEos => ignore_eos, SkipSpecialTokens => skip_special_tokens, NoStopTrim => no_stop_trim],
                s: [TopK => top_k, JsonSchema => json_schema, Regex => regex, Ebnf => ebnf, StopTokenIds => stop_token_ids, SamplingSeed => sampling_seed]
            }
        }

        #[inline(never)]
        fn opt(&mut self, k: Cow<'a, str>, r: &mut GenerateRequest, m: &mut u64) -> Option<()> {
            use GenerateRequestField as F;
            let Some(field) = F::from_str(&k) else {
                r.other.insert(k.into_owned(), self.read_val::<127>()?);
                return Some(());
            };
            (*m & field.bit() == 0).then(|| *m |= field.bit())?;
            macro_rules! opt_fields {
                (nf: [$($nf:ident => $fnf:ident),*], b: [$($b:ident => $fb:ident),*], ob: [$($ob:ident => $fob:ident),*], v: [$($v:ident => $fv:ident),*], s: [$($s:ident => $fs:ident),*]) => { match field {
                    $(F::$nf => r.$fnf = self.read_opt_bool()?.unwrap_or(false),)* $(F::$b => r.$fb = self.read_opt_bool()??,)* $(F::$ob => r.$fob = self.read_opt_bool()?,)*
                    $(F::$v => write_fresh_field(&mut r.$fv, match self.res::<Val<127>>()?.0 { Value::Null => None, v => Some(v) }),)*
                    F::SessionParams => write_fresh_field(&mut r.session_params, self.read_session_params()?),
                    F::InputIds => write_fresh_field(&mut r.input_ids, self.read_opt_input_ids()?),
                    F::Rid => if self.0.strip_prefix("null").map(|x| self.0 = x).is_none() { write_fresh_field(&mut r.rid, Some(self.read_cow_str()?.into_owned())); },
                    $(F::$s => write_fresh_field(&mut r.$fs, self.res()?),)*
                    F::Model => write_fresh_field(&mut r.model, self.read_cow_str()?.into_owned()),
                    F::Text => if self.0.strip_prefix("null").map(|x| self.0 = x).is_none() { write_fresh_field(&mut r.text, Some(self.read_cow_str()?.into_owned())); },
                    F::SamplingParams => self.try_hot_sampling_params(&mut r.sampling_params)?,
                } };
            }
            opt_fields! {
                nf: [ReturnPromptTokenIds => return_prompt_token_ids, Stream => stream],
                b: [ReturnTextInLogprobs => return_text_in_logprobs, LogMetrics => log_metrics, ReturnHiddenStates => return_hidden_states, Background => background, NoLogs => no_logs, ReturnBytes => return_bytes, ReturnEntropy => return_entropy],
                ob: [ReturnLogprob => return_logprob],
                v: [InputEmbeds => input_embeds, ImageData => image_data, VideoData => video_data, AudioData => audio_data],
                s: [LogprobStartLen => logprob_start_len, TopLogprobsNum => top_logprobs_num, TokenIdsLogprob => token_ids_logprob, Modalities => modalities, LoraPath => lora_path, LoraId => lora_id, CustomLogitProcessor => custom_logit_processor, BootstrapHost => bootstrap_host, BootstrapPort => bootstrap_port, BootstrapRoom => bootstrap_room, BootstrapPairKey => bootstrap_pair_key, DataParallelRank => data_parallel_rank, ConversationId => conversation_id, Priority => priority, ExtraKey => extra_key, CustomLabels => custom_labels]
            }
            Some(())
        }
    }

    fn hex4(s: &str) -> Option<u32> {
        let h = s.get(..4).filter(|x| !x.starts_with('+'))?;
        u32::from_str_radix(h, 16).ok()
    }

    macro_rules! seed_vis {
        ($t:ty => $v:ty, $m:ident { $($f:ident($($a:ident: $at:ty)?) => $e:expr;)* } $($extra:tt)*) => {
            impl<'de> de::DeserializeSeed<'de> for $t { type Value = $v; #[inline(always)] fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<$v, D::Error> { d.$m(self) } }
            impl<'de> de::Visitor<'de> for $t { type Value = $v; fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result { f.write_str("json") } $(#[inline(always)] fn $f<E: de::Error>(self, $($a: $at)?) -> Result<$v, E> { Ok($e) })* $($extra)* }
        };
    }

    struct Val<const MAX: u8>(Value);
    impl<'de, const MAX: u8> Deserialize<'de> for Val<MAX> {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            de::DeserializeSeed::deserialize(Depth(MAX), d).map(Self)
        }
    }

    struct Key;
    seed_vis! { Key => String, deserialize_string { visit_str(v: &str) => v.to_owned(); visit_string(v: String) => v; } }

    struct Depth(u8);
    seed_vis! {
        Depth => Value, deserialize_any {
            visit_unit() => Value::Null; visit_bool(v: bool) => Value::Bool(v);
            visit_i64(v: i64) => Value::Number(v.into()); visit_u64(v: u64) => Value::Number(v.into());
            visit_f64(v: f64) => serde_json::Number::from_f64(v).map_or(Value::Null, Value::Number);
            visit_str(v: &str) => Value::String(v.into()); visit_string(v: String) => Value::String(v);
        }
        #[inline(always)] fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
            let (d, mut out) = (self.0.checked_sub(2).ok_or_else(|| de::Error::custom("d"))? + 1, Vec::new());
            while let Some(v) = seq.next_element_seed(Self(d))? { out.push(v); } Ok(Value::Array(out))
        }
        #[inline(always)] fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<Value, A::Error> {
            let (d, mut out) = (self.0.checked_sub(2).ok_or_else(|| de::Error::custom("d"))? + 1, Map::new());
            while let Some(k) = map.next_key_seed(Key)? { if k.starts_with("$serde_json::private::") { return Err(de::Error::custom("s")); } out.insert(k, map.next_value_seed(Self(d))?); }
            Ok(Value::Object(out))
        }
    }

    use std::task::Poll;

    use crate::{
        completion::fast_json::{scan_qstr, skip_ws_b, skip_ws_b_slow},
        validated::{check, poll_stock_ready, ValidatedJson},
    };

    pub(crate) type GeneratePoll =
        Poll<Result<ValidatedJson<GenerateRequest>, axum::response::Response>>;

    const T_BIT: u64 = GenerateRequestField::Text.bit();
    const M_BIT: u64 = GenerateRequestField::Model.bit();
    const SP_BIT: u64 = GenerateRequestField::SamplingParams.bit();

    #[inline(always)]
    fn strip_key_b<'a>(s: &'a [u8], kc: &[u8]) -> Option<&'a [u8]> {
        s.strip_prefix(kc)
            .or_else(|| skip_ws_b_slow(s.strip_prefix(&kc[..kc.len() - 1])?).strip_prefix(b":"))
            .map(skip_ws_b)
    }

    #[inline(always)]
    fn next_b(s: &mut &[u8]) -> Option<bool> {
        let t = skip_ws_b(s);
        *s = t
            .strip_prefix(b",")
            .map_or_else(|| t.strip_prefix(b"}"), |a| Some(skip_ws_b(a)))?;
        Some(t.starts_with(b","))
    }

    #[derive(Default)]
    struct HotScan {
        spans: [(usize, usize); 2],
        nums: SpNums,
        sp: (u8, u32),
        cold_off: usize,
        seen: u64,
    }

    #[inline(always)]
    fn scan_sp_hot<'a>(t: &'a str, s: &mut &'a [u8], o: &mut HotScan) -> Option<bool> {
        let (base, mut sp_seen) = (t.as_ptr() as usize, 0u32);
        loop {
            if let Some(u) = strip_key_b(s, b"\"max_new_tokens\":") {
                (sp_seen & SamplingField::MaxNewTokens.bit() == 0)
                    .then(|| sp_seen |= SamplingField::MaxNewTokens.bit())?;
                let mut c = Cursor(&t[u.as_ptr() as usize - base..]);
                let v = c.read_opt_num(false)?.map(|(x, _)| x as u32);
                (o.nums.1, *s) = (v, c.0.as_bytes());
            } else if let Some(u) = strip_key_b(s, b"\"temperature\":") {
                (sp_seen & SamplingField::Temperature.bit() == 0)
                    .then(|| sp_seen |= SamplingField::Temperature.bit())?;
                let mut c = Cursor(&t[u.as_ptr() as usize - base..]);
                (o.nums.0, *s) = (c.read_opt_f32()?, c.0.as_bytes());
            } else {
                o.sp = (2, sp_seen);
                return Some(false);
            }
            if !next_b(s)? {
                return Some(true);
            }
        }
    }

    #[inline(never)]
    fn scan_hot(text: &str, out: &mut HotScan) -> Option<bool> {
        let (bytes, base) = (text.as_bytes(), text.as_ptr() as usize);
        let bail = |o: &mut HotScan, s: &[u8], seen| {
            (o.cold_off, o.seen) = (s.as_ptr() as usize - base, seen);
            Some(false)
        };
        let mut s = skip_ws_b(skip_ws_b(bytes).strip_prefix(b"{")?);
        let mut seen = 0u64;
        loop {
            match *s.get(1)? {
                b1 @ (b'm' | b't') => {
                    let (bit, idx, Some(v)) = (if b1 == b'm' {
                        (M_BIT, 0, strip_key_b(s, b"\"model\":"))
                    } else {
                        (T_BIT, 1, strip_key_b(s, b"\"text\":"))
                    }) else {
                        return bail(out, s, seen);
                    };
                    (seen & bit == 0).then_some(())?;
                    match scan_qstr(v) {
                        Some(Ok((val, a))) => {
                            let o = val.as_ptr() as usize - base;
                            (seen, out.spans[idx], s) = (seen | bit, (o, o + val.len()), a);
                        }
                        None | Some(Err(true)) => return bail(out, s, seen),
                        Some(Err(false)) => return None,
                    }
                }
                b's' => {
                    let Some(v) = strip_key_b(s, b"\"sampling_params\":") else {
                        return bail(out, s, seen);
                    };
                    (seen & SP_BIT == 0).then_some(())?;
                    if let Some(a) = v.strip_prefix(b"null") {
                        (seen, out.sp.0, s) = (seen | SP_BIT, 0, a);
                    } else if let Some(a) = v.strip_prefix(b"{") {
                        (seen, out.sp.0, s) = (seen | SP_BIT, 1, skip_ws_b(a));
                        if let Some(after) = s.strip_prefix(b"}") {
                            s = after;
                        } else if !scan_sp_hot(text, &mut s, out)? {
                            return bail(out, s, seen);
                        }
                    } else {
                        return bail(out, s, seen);
                    }
                }
                _ => return bail(out, s, seen),
            }
            if !next_b(&mut s)? {
                break;
            }
        }
        (out.cold_off, out.seen) = (usize::MAX, seen);
        let valid = seen & T_BIT != 0
            && out.spans[1].0 != out.spans[1].1
            && !out.nums.0.is_some_and(|v| !(v.is_finite() && v >= 0.0));
        skip_ws_b(s).is_empty().then_some(valid)
    }

    #[inline(always)]
    fn slice_opt(t: &str, seen: u64, bit: u64, sp: (usize, usize)) -> Option<String> {
        (seen & bit != 0).then(|| t[sp.0..sp.1].to_owned())
    }

    #[cold]
    #[inline(never)]
    fn poll_cold_or_stock(text: &str, o: &HotScan) -> GeneratePoll {
        let [ms, ts] = o.spans;
        let m = slice_opt(text, o.seen, M_BIT, ms).unwrap_or_default();
        let p = slice_opt(text, o.seen, T_BIT, ts);
        let mut slot = Poll::Ready(Ok(ValidatedJson(gen_with::<false>(m, p, (None, None)))));
        if let Poll::Ready(Ok(ValidatedJson(req))) = &mut slot {
            if o.sp.0 != 0 {
                write_hot_sp(&mut req.sampling_params, o.nums);
            }
            let mut seen = o.seen;
            let tail = text.get(o.cold_off..).and_then(|s| {
                let (mut cur, mut more) = (Cursor(s), true);
                if o.sp.0 == 2 {
                    let k = cur.read_key()?;
                    cur.sp(k, req.sampling_params.as_mut()?, o.sp.1)?;
                    more = cur.next_or_end(b'}')?;
                }
                while more {
                    let k = cur.read_key()?;
                    cur.opt(k, req, &mut seen)?;
                    more = cur.next_or_end(b'}')?;
                }
                cur.skip_ws();
                cur.0.is_empty().then_some(())
            });
            if o.cold_off == usize::MAX || tail.is_some() {
                if seen & M_BIT == 0 {
                    req.model = crate::common::default_unknown_model();
                }
                if let Err(err) = check(req) {
                    return Poll::Ready(Err(err));
                }
                return slot;
            }
        }
        poll_stock_ready(axum::body::Bytes::copy_from_slice(text.as_bytes()))
    }

    #[inline(never)]
    fn ready_hot_sp(m: String, p: String, sp: SpNums) -> GeneratePoll {
        Poll::Ready(Ok(ValidatedJson(gen_with::<true>(m, Some(p), sp))))
    }

    /// Direct `Poll::Ready` fill path for [`GenerateRequest`], writing the hot
    /// `model`/`text`/`sampling_params` request directly into the caller's
    /// return slot and outlining cold optional/fallback paths so `poll` holds
    /// no full [`GenerateRequest`] stack slot.
    #[inline(always)]
    pub(crate) fn typed_poll_generate(bytes: axum::body::Bytes) -> GeneratePoll {
        let b: &[u8] = &bytes;
        let ok = (b.first() == Some(&b'{') && b.last() == Some(&b'}'))
            || matches!(b.trim_ascii(), [b'{', .., b'}']);
        let Some(text) = ok.then(|| std::str::from_utf8(b).ok()).flatten() else {
            return poll_stock_ready(bytes);
        };
        let mut out = HotScan::default();
        let Some(is_hot) = scan_hot(text, &mut out) else {
            return poll_stock_ready(bytes);
        };
        if !is_hot {
            return poll_cold_or_stock(text, &out);
        }
        let [ms, ts] = out.spans;
        let m = slice_opt(text, out.seen, M_BIT, ms)
            .unwrap_or_else(crate::common::default_unknown_model);
        let p = text[ts.0..ts.1].to_owned();
        let (sp, nums) = (out.sp.0, out.nums);
        drop(bytes);
        let res = if sp == 0 {
            Poll::Ready(Ok(ValidatedJson(gen_with::<false>(
                m,
                Some(p),
                (None, None),
            ))))
        } else {
            ready_hot_sp(m, p, nums)
        };
        #[cfg(debug_assertions)]
        if let Poll::Ready(Ok(ValidatedJson(ref req))) = res {
            debug_assert!(req.validate().is_ok());
        }
        res
    }
}

#[cfg(feature = "axum")]
pub(crate) use fast_json::typed_poll_generate;

#[cold]
#[inline(never)]
fn nested_sampling_params_error(nested: ValidationErrors) -> ValidationErrors {
    let mut errors = ValidationErrors::new();
    errors.merge_self("sampling_params", Err(nested));
    errors
}

#[cold]
#[inline(never)]
fn generate_schema_error(err: ValidationError) -> ValidationErrors {
    let mut errors = ValidationErrors::new();
    errors.add("__all__", err);
    errors
}

impl Validate for GenerateRequest {
    fn validate(&self) -> Result<(), ValidationErrors> {
        if let Some(ref params) = self.sampling_params {
            if let Err(nested) = params.validate() {
                return Err(nested_sampling_params_error(nested));
            }
        }
        if let Err(err) = validate_generate_request(self) {
            return Err(generate_schema_error(err));
        }
        Ok(())
    }
}

impl<'v_a> ValidateArgs<'v_a> for GenerateRequest {
    type Args = ();

    fn validate_with_args(&self, (): ()) -> Result<(), ValidationErrors> {
        self.validate()
    }
}

impl GenerateRequest {
    /// The media fields of the request that carry something: `image_data`,
    /// `video_data` and `audio_data` when present and naming an item (a null,
    /// an empty list, or a list of nulls and empty lists is no media; any
    /// other value, an empty string included, is, as the engine reads it).
    /// One definition for every path that reads media.
    pub fn media_fields(&self) -> Vec<&'static str> {
        [
            ("image_data", &self.image_data),
            ("video_data", &self.video_data),
            ("audio_data", &self.audio_data),
        ]
        .into_iter()
        .filter(|(_, value)| value.as_ref().is_some_and(value_carries_media))
        .map(|(name, _)| name)
        .collect()
    }

    /// Whether a media field of the request carries an item.
    pub fn carries_media(&self) -> bool {
        !self.media_fields().is_empty()
    }
}

/// Whether `value` names media as the engine reads it: anything but a null,
/// or a list, nested to any depth, one of whose items does.
fn value_carries_media(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Array(items) => items.iter().any(value_carries_media),
        _ => true,
    }
}

impl Normalizable for GenerateRequest {
    // Use default no-op implementation - no normalization needed for GenerateRequest
}

/// Validation function for GenerateRequest: a body with no prompt at all is
/// refused, an empty `text` with no ids and no media item is refused (beside
/// ids the engine serves the ids without reading the text; a media-only
/// prompt is sent with an empty `text`, as the engine reads it; a body with
/// two of `text`, `input_ids` and `input_embeds` is served, the engine taking
/// the ids over the text and the embeds only without a text), an empty
/// `input_ids` is refused as the chat route refuses an empty `messages`, a
/// batch of more id lists or embeds prompts than the completions route takes
/// prompts is refused as that route refuses it, and a negative id in
/// `input_ids` is refused.
fn validate_generate_request(req: &GenerateRequest) -> Result<(), ValidationError> {
    // `input_embeds` is a prompt on the paths that forward the body as-is.
    if req.text.is_none() && req.input_ids.is_none() && req.input_embeds.is_none() {
        return Err(invalid(
            "missing_required_parameter",
            "One of 'text', 'input_ids' or 'input_embeds' is required.",
        ));
    }
    // Beside ids the engine serves the ids without reading the text; the embeds rescue nothing, as
    // with a text present the engine drops them.
    if req.text.as_deref() == Some("") && req.input_ids.is_none() && !req.carries_media() {
        return Err(invalid_at(
            "text",
            "prompt_empty",
            "Invalid 'text': empty string. Expected a prompt with minimum length 1, but got an empty string instead.",
        ));
    }

    let no_ids = match &req.input_ids {
        Some(InputIds::Single(ids)) => ids.is_empty(),
        Some(InputIds::Batch(sequences)) => {
            sequences.is_empty() || sequences.iter().any(Vec::is_empty)
        }
        None => false,
    };
    if no_ids {
        return Err(invalid_at(
            "input_ids",
            "empty_array",
            "Invalid 'input_ids': empty array. Expected an array with minimum length 1, but got an empty array instead.",
        ));
    }

    if let Some(InputIds::Batch(sequences)) = &req.input_ids {
        validate_batch_len("input_ids", sequences.len()).map_err(|e| on_field(e, "input_ids"))?;
    }
    // The list is one prompt only where the first value of its first vector is a float; any other
    // list of lists, an empty first one too, is a batch of its length.
    if let Some(Value::Array(prompts)) = &req.input_embeds {
        let batch = prompts
            .first()
            .and_then(Value::as_array)
            .is_some_and(|vectors| vectors.first().is_none_or(|v| !v.is_f64()));
        if batch {
            validate_batch_len("input_embeds", prompts.len())
                .map_err(|e| on_field(e, "input_embeds"))?;
        }
    }

    // Refused here because the HTTP routers key the routing tokens with a cast that would wrap a
    // negative id.
    let negative = match &req.input_ids {
        Some(InputIds::Single(ids)) => ids.iter().copied().find(|&id| id < 0),
        Some(InputIds::Batch(sequences)) => sequences.iter().flatten().copied().find(|&id| id < 0),
        None => None,
    };
    if let Some(id) = negative {
        return Err(invalid_at(
            "input_ids",
            "integer_below_min_value",
            format!("Invalid 'input_ids': a token id must be non-negative, but got {id} instead."),
        ));
    }

    Ok(())
}

impl GenerateRequest {
    /// The choices the request asks for: the sampling `n`, one when absent or zero.
    pub fn choices(&self) -> u32 {
        self.sampling_params
            .as_ref()
            .and_then(|params| params.n)
            .filter(|&n| n > 0)
            .unwrap_or(1)
    }
}

impl GenerationRequest for GenerateRequest {
    fn rid(&self) -> Option<&str> {
        self.rid.as_deref()
    }

    fn max_output_tokens(&self) -> Option<u32> {
        self.sampling_params
            .as_ref()
            .and_then(|params| params.max_new_tokens)
    }

    fn is_stream(&self) -> bool {
        self.stream
    }

    fn cache_partition(&self) -> CachePartition<'_> {
        CachePartition {
            // Another engine's `cache_salt` is a passthrough extension on this protocol.
            cache_salt: self.other.get("cache_salt").and_then(Value::as_str),
            extra_key: self.extra_key.as_deref(),
            lora_path: self.lora_path.as_deref().or(self.lora_id.as_deref()),
        }
    }

    fn get_model(&self) -> Option<&str> {
        Some(self.model.as_str())
    }

    fn extract_text_for_routing(&self) -> String {
        if let Some(ref text) = self.text {
            return text.clone();
        }

        if let Some(ref input_ids) = self.input_ids {
            return match input_ids {
                InputIds::Single(ids) => join_ids(ids),
                InputIds::Batch(batches) => join_ids(batches.iter().flatten()),
            };
        }

        String::new()
    }

    fn routing_tokens(&self) -> Option<&[i32]> {
        // Token ids win over text: they key routing on what the backend KV cache keys on.
        match &self.input_ids {
            Some(InputIds::Single(ids)) if !ids.is_empty() => Some(ids),
            // A batch is dispatched to a single worker; the first sequence is
            // the best available affinity signal.
            Some(InputIds::Batch(seqs)) => seqs
                .first()
                .map(Vec::as_slice)
                .filter(|ids| !ids.is_empty()),
            _ => None,
        }
    }
}

/// Native generate response (single completion or array for n>1)
///
/// Format for n=1:
/// ```json
/// {
///   "text": "...",
///   "output_ids": [...],
///   "meta_info": { ... }
/// }
/// ```
///
/// Format for n>1:
/// ```json
/// [
///   {"text": "...", "output_ids": [...], "meta_info": {...}},
///   {"text": "...", "output_ids": [...], "meta_info": {...}}
/// ]
/// ```
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
pub struct GenerateResponse {
    pub text: String,
    pub output_ids: Vec<u32>,
    /// The prompt token ids sent to the engine, when requested. The
    /// gateway's gRPC path fills them; through an HTTP router the answer
    /// carries them only if the worker returns them.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::common::deserialize_optional_arc_slice"
    )]
    pub prompt_token_ids: Option<Arc<[u32]>>,
    pub meta_info: GenerateMetaInfo,
}

/// Metadata for a single generate completion
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
pub struct GenerateMetaInfo {
    pub id: String,
    pub finish_reason: GenerateFinishReason,
    pub prompt_tokens: u32,
    pub weight_version: String,
    pub input_token_logprobs: Option<Vec<Vec<Option<f64>>>>,
    pub output_token_logprobs: Option<Vec<Vec<Option<f64>>>>,
    pub completion_tokens: u32,
    pub cached_tokens: u32,
    pub reasoning_tokens: Option<u32>,
    pub e2e_latency: f64,
    pub matched_stop: Option<Value>,
}

/// Finish reason for generate endpoint
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum GenerateFinishReason {
    Length {
        #[serde(rename = "type")]
        finish_type: GenerateFinishType,
        length: u32,
    },
    Stop {
        #[serde(rename = "type")]
        finish_type: GenerateFinishType,
    },
    Other(Value),
}

/// The kind of a generate finish reason as the wire names it: `length` (the
/// token cap reached) or `stop` (a stop condition met).
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum GenerateFinishType {
    Length,
    Stop,
}

// Distinct const slots give each hot `SerializeStruct::serialize_field` and
// `SerializeSeq::serialize_element` call a single monomorphized site so LLVM
// inlines field framing without altering wire JSON or Serde data-model events.
#[repr(transparent)]
struct SerSlot<const SLOT: u8, T>(T);

impl<const SLOT: u8, T: Serialize> Serialize for SerSlot<SLOT, T> {
    #[inline(always)]
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.serialize(serializer)
    }
}

#[repr(transparent)]
struct SerSome<const SLOT: u8, T>(T);

impl<const SLOT: u8, T: Serialize> Serialize for SerSome<SLOT, T> {
    #[inline(always)]
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_some(&self.0)
    }
}

#[repr(transparent)]
struct InlineU32Slice<'a, const SLOT: u8>(&'a [u32]);

impl<const SLOT: u8> Serialize for InlineU32Slice<'_, SLOT> {
    #[inline(always)]
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(self.0.len()))?;
        for &id in self.0 {
            seq.serialize_element(&SerSlot::<SLOT, _>(id))?;
        }
        seq.end()
    }
}

impl Serialize for GenerateResponse {
    #[inline]
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Self {
            text,
            output_ids,
            prompt_token_ids,
            meta_info,
        } = self;
        let len = 3 + usize::from(prompt_token_ids.is_some());
        let mut s = serializer.serialize_struct("GenerateResponse", len)?;
        s.serialize_field("text", &SerSlot::<0, _>(text.as_str()))?;
        s.serialize_field("output_ids", &InlineU32Slice::<1>(output_ids.as_slice()))?;
        if let Some(ids) = prompt_token_ids {
            s.serialize_field(
                "prompt_token_ids",
                &SerSome::<2, _>(InlineU32Slice::<3>(ids.as_ref())),
            )?;
        } else {
            s.skip_field("prompt_token_ids")?;
        }
        s.serialize_field("meta_info", &SerSlot::<4, _>(meta_info))?;
        s.end()
    }
}

impl Serialize for GenerateMetaInfo {
    #[inline]
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Self {
            id,
            finish_reason,
            prompt_tokens,
            weight_version,
            input_token_logprobs,
            output_token_logprobs,
            completion_tokens,
            cached_tokens,
            reasoning_tokens,
            e2e_latency,
            matched_stop,
        } = self;
        let len = 7
            + usize::from(input_token_logprobs.is_some())
            + usize::from(output_token_logprobs.is_some())
            + usize::from(reasoning_tokens.is_some())
            + usize::from(matched_stop.is_some());
        let mut s = serializer.serialize_struct("GenerateMetaInfo", len)?;
        s.serialize_field("id", &SerSlot::<5, _>(id.as_str()))?;
        s.serialize_field("finish_reason", &SerSlot::<6, _>(finish_reason))?;
        s.serialize_field("prompt_tokens", &SerSlot::<7, _>(*prompt_tokens))?;
        s.serialize_field("weight_version", &SerSlot::<8, _>(weight_version.as_str()))?;
        if let Some(lp) = input_token_logprobs {
            s.serialize_field("input_token_logprobs", &SerSome::<9, _>(lp))?;
        } else {
            s.skip_field("input_token_logprobs")?;
        }
        if let Some(lp) = output_token_logprobs {
            s.serialize_field("output_token_logprobs", &SerSome::<10, _>(lp))?;
        } else {
            s.skip_field("output_token_logprobs")?;
        }
        s.serialize_field("completion_tokens", &SerSlot::<11, _>(*completion_tokens))?;
        s.serialize_field("cached_tokens", &SerSlot::<12, _>(*cached_tokens))?;
        if let Some(v) = *reasoning_tokens {
            s.serialize_field("reasoning_tokens", &SerSome::<13, _>(v))?;
        } else {
            s.skip_field("reasoning_tokens")?;
        }
        s.serialize_field("e2e_latency", &SerSlot::<14, _>(*e2e_latency))?;
        if let Some(stop) = matched_stop {
            s.serialize_field("matched_stop", &SerSome::<15, _>(stop))?;
        } else {
            s.skip_field("matched_stop")?;
        }
        s.end()
    }
}

impl Serialize for GenerateFinishReason {
    #[inline]
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Length {
                finish_type,
                length,
            } => {
                let mut s = serializer.serialize_struct("GenerateFinishReason", 2)?;
                s.serialize_field("type", &SerSlot::<16, _>(finish_type))?;
                s.serialize_field("length", &SerSlot::<17, _>(*length))?;
                s.end()
            }
            Self::Stop { finish_type } => {
                let mut s = serializer.serialize_struct("GenerateFinishReason", 1)?;
                s.serialize_field("type", &SerSlot::<18, _>(finish_type))?;
                s.end()
            }
            Self::Other(value) => value.serialize(serializer),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req() -> GenerateRequest {
        serde_json::from_value(serde_json::json!({"model": "m"})).expect("minimal request")
    }

    #[test]
    fn false_return_flags_are_omitted_and_absent_flags_read_false() {
        let r = req();
        let v = serde_json::to_value(&r).expect("serialize");
        assert!(v.get("return_hidden_states").is_none());
        assert!(v.get("return_prompt_token_ids").is_none());

        let back: GenerateRequest = serde_json::from_value(v).expect("roundtrip");
        assert!(!back.return_hidden_states);
        assert!(!back.return_prompt_token_ids);
    }

    /// A client that writes the unset flag as `null` gets the request an
    /// absent key gives; a wrong type is still refused.
    #[test]
    fn return_prompt_token_ids_null_reads_as_an_absent_flag_does() {
        let body = |flag: Value| serde_json::json!({"model": "m", "return_prompt_token_ids": flag});
        let nulled: GenerateRequest = serde_json::from_value(body(Value::Null)).expect("null");
        assert!(!nulled.return_prompt_token_ids);
        assert!(!nulled.other.contains_key("return_prompt_token_ids"));
        assert_eq!(
            serde_json::to_value(&nulled).expect("serialize"),
            serde_json::to_value(req()).expect("serialize")
        );
        assert!(serde_json::from_value::<GenerateRequest>(body("yes".into())).is_err());
    }

    #[test]
    fn true_return_flags_round_trip() {
        let mut r = req();
        r.return_hidden_states = true;
        r.return_prompt_token_ids = true;
        let v = serde_json::to_value(&r).expect("serialize");
        assert_eq!(v["return_hidden_states"], true);
        assert_eq!(v["return_prompt_token_ids"], true);

        let back: GenerateRequest = serde_json::from_value(v).expect("roundtrip");
        assert!(back.return_hidden_states);
        assert!(back.return_prompt_token_ids);
    }

    #[test]
    fn routing_tokens_from_single_input_ids() {
        let mut r = req();
        r.input_ids = Some(InputIds::Single(vec![1, 2, 3]));
        assert_eq!(r.routing_tokens(), Some(&[1, 2, 3][..]));
    }

    #[test]
    fn a_negative_input_id_is_refused_single_or_batched() {
        let mut r = req();
        r.input_ids = Some(InputIds::Single(vec![1, -2, 3]));
        let err = validate_generate_request(&r).expect_err("a negative id is no token");
        assert_eq!(err.code, "integer_below_min_value");
        assert_eq!(
            err.params.get("field").map(ToString::to_string).as_deref(),
            Some("\"input_ids\"")
        );
        assert!(
            err.message.as_deref().unwrap_or("").contains("-2"),
            "the message names the offending id: {err:?}"
        );

        r.input_ids = Some(InputIds::Batch(vec![vec![1], vec![2, -3]]));
        assert!(validate_generate_request(&r).is_err());

        r.input_ids = Some(InputIds::Single(vec![1, 2, 3]));
        assert!(validate_generate_request(&r).is_ok());
    }

    #[test]
    fn a_batch_of_id_lists_is_bounded_as_a_batch_of_prompts() {
        let mut r = req();
        r.input_ids = Some(InputIds::Batch(vec![
            vec![1];
            crate::common::MAX_BATCH_PROMPTS
        ]));
        assert!(validate_generate_request(&r).is_ok());

        r.input_ids = Some(InputIds::Batch(vec![
            vec![1];
            crate::common::MAX_BATCH_PROMPTS + 1
        ]));
        let err = validate_generate_request(&r).expect_err("one list past the bound");
        assert_eq!(err.code, "array_above_max_length");
        assert_eq!(
            err.params.get("field").map(ToString::to_string).as_deref(),
            Some("\"input_ids\"")
        );
        assert!(
            err.message.as_deref().unwrap_or("").contains("'input_ids'"),
            "the message names the field: {err:?}"
        );
    }

    #[test]
    fn a_batch_of_embeds_is_bounded_as_a_batch_of_prompts() {
        let batch = |n: usize| Some(Value::Array(vec![serde_json::json!([[0.5]]); n]));
        let mut r = req();
        r.input_embeds = batch(crate::common::MAX_BATCH_PROMPTS);
        assert!(validate_generate_request(&r).is_ok());

        r.input_embeds = batch(crate::common::MAX_BATCH_PROMPTS + 1);
        let err = validate_generate_request(&r).expect_err("one prompt past the bound");
        assert_eq!(err.code, "array_above_max_length");
        assert_eq!(
            err.params.get("field").map(ToString::to_string).as_deref(),
            Some("\"input_embeds\"")
        );

        // The embeds of one prompt (two levels) are no batch, however many vectors they hold.
        r.input_embeds = Some(Value::Array(vec![
            serde_json::json!([0.5]);
            crate::common::MAX_BATCH_PROMPTS + 1
        ]));
        assert!(validate_generate_request(&r).is_ok());

        let mut prompts = vec![serde_json::json!([1])];
        prompts.extend(vec![
            serde_json::json!([[0.5]]);
            crate::common::MAX_BATCH_PROMPTS
        ]);
        r.input_embeds = Some(Value::Array(prompts));
        let field = validate_generate_request(&r)
            .err()
            .and_then(|e| e.params.get("field").map(ToString::to_string));
        assert_eq!(field.as_deref(), Some("\"input_embeds\""));
    }

    #[test]
    fn an_id_batch_is_counted_by_its_lists_not_its_ids() {
        let mut r = req();
        r.input_ids = Some(InputIds::Batch(vec![
            vec![1, 2];
            crate::common::MAX_BATCH_PROMPTS
        ]));
        assert!(validate_generate_request(&r).is_ok());
    }

    #[test]
    fn an_embeds_batch_is_counted_by_its_prompts_not_their_vectors() {
        let mut r = req();
        r.input_embeds = Some(Value::Array(vec![
            serde_json::json!([[0.5], [0.5]]);
            crate::common::MAX_BATCH_PROMPTS
        ]));
        assert!(validate_generate_request(&r).is_ok());
    }

    #[test]
    fn an_embeds_list_led_by_an_empty_prompt_is_a_batch() {
        let mut prompts = vec![serde_json::json!([])];
        prompts.extend(vec![
            serde_json::json!([[0.5]]);
            crate::common::MAX_BATCH_PROMPTS
        ]);
        let mut r = req();
        r.input_embeds = Some(Value::Array(prompts));
        let err = validate_generate_request(&r).expect_err("one prompt past the bound");
        assert_eq!(err.code, "array_above_max_length");
        assert_eq!(
            err.params.get("field").map(ToString::to_string).as_deref(),
            Some("\"input_embeds\"")
        );
    }

    #[test]
    fn an_embeds_list_of_bare_values_is_no_batch() {
        let mut r = req();
        r.input_embeds = Some(Value::Array(vec![
            serde_json::json!(0.5);
            crate::common::MAX_BATCH_PROMPTS + 1
        ]));
        assert!(validate_generate_request(&r).is_ok());
    }

    #[test]
    fn routing_tokens_prefer_input_ids_over_text() {
        let mut r = req();
        r.text = Some("hello".to_string());
        r.input_ids = Some(InputIds::Single(vec![1, 2, 3]));
        assert_eq!(r.routing_tokens(), Some(&[1, 2, 3][..]));

        r.input_ids = Some(InputIds::Batch(vec![vec![4, 5], vec![6]]));
        assert_eq!(r.routing_tokens(), Some(&[4, 5][..]));
    }

    #[test]
    fn routing_tokens_none_for_empty_input_ids_with_text() {
        let mut r = req();
        r.text = Some("hello".to_string());
        r.input_ids = Some(InputIds::Single(vec![]));
        assert_eq!(r.routing_tokens(), None);
        assert_eq!(r.extract_text_for_routing(), "hello");
    }

    #[test]
    fn routing_tokens_from_batch_first_sequence() {
        let mut r = req();
        r.input_ids = Some(InputIds::Batch(vec![vec![1, 2], vec![3, 4]]));
        assert_eq!(r.routing_tokens(), Some(&[1, 2][..]));
    }

    #[test]
    fn routing_tokens_none_for_empty_inputs() {
        let mut r = req();
        r.input_ids = Some(InputIds::Batch(vec![]));
        assert_eq!(r.routing_tokens(), None);

        let mut r = req();
        r.input_ids = Some(InputIds::Batch(vec![vec![], vec![1]]));
        assert_eq!(r.routing_tokens(), None);

        let r = req();
        assert_eq!(r.routing_tokens(), None);
    }

    #[test]
    fn absent_model_reads_as_the_wildcard_and_is_not_serialized_back() {
        let request: GenerateRequest =
            serde_json::from_value(serde_json::json!({ "text": "hi" })).unwrap();
        assert_eq!(request.model, crate::UNKNOWN_MODEL_ID);
        let v = serde_json::to_value(&request).unwrap();
        assert!(
            v.get("model").is_none(),
            "wildcard placeholder serialized: {v}"
        );

        let explicit: GenerateRequest =
            serde_json::from_value(serde_json::json!({ "text": "hi", "model": "m" })).unwrap();
        let v = serde_json::to_value(&explicit).unwrap();
        assert_eq!(v["model"], "m");
    }

    #[test]
    fn cache_partition_uses_the_typed_extra_key_and_falls_back_to_lora_id() {
        let request: GenerateRequest = serde_json::from_value(serde_json::json!({
            "text": "hi",
            "extra_key": "k",
            "lora_id": "adapter-id",
            "cache_salt": "tenant-a"
        }))
        .unwrap();
        let partition = request.cache_partition();
        assert_eq!(partition.cache_salt, Some("tenant-a"));
        assert_eq!(partition.extra_key, Some("k"));
        assert_eq!(partition.lora_path, Some("adapter-id"));

        let typed_path: GenerateRequest = serde_json::from_value(serde_json::json!({
            "text": "hi",
            "lora_path": "adapter-path",
            "lora_id": "adapter-id"
        }))
        .unwrap();
        assert_eq!(typed_path.cache_partition().lora_path, Some("adapter-path"));
        assert!(typed_path.cache_partition().cache_salt.is_none());
    }

    /// The sampling `n` is the number of choices; absent and zero both mean one.
    #[test]
    fn a_generate_request_asks_for_at_least_one_choice() {
        assert_eq!(req().choices(), 1);
        let with_n = |n: u32| -> GenerateRequest {
            serde_json::from_value(serde_json::json!({"model": "m", "sampling_params": {"n": n}}))
                .expect("a generate request")
        };
        assert_eq!(with_n(0).choices(), 1);
        assert_eq!(with_n(4).choices(), 4);
    }

    /// The rules of `sampling_params` run on the request as the chat route's
    /// run on its fields, with the chat route's bounds on `n`, and an
    /// empty `input_ids` is refused as the chat route refuses an empty
    /// `messages`; a request within the rules passes.
    #[test]
    fn a_generate_request_runs_the_rules_the_chat_route_runs() {
        use validator::ValidationErrorsKind;

        let request = |value: Value| -> GenerateRequest {
            serde_json::from_value(value).expect("a generate request")
        };
        let within = request(serde_json::json!({
            "model": "m",
            "text": "hi",
            "sampling_params": {"temperature": 0.5, "top_p": 0.9, "n": 128, "max_new_tokens": 4}
        }));
        assert!(
            within.validate().is_ok(),
            "a request within the rules passes"
        );

        for (field, value, code) in [
            ("temperature", serde_json::json!(-1), "range"),
            ("top_p", serde_json::json!(2), "decimal_above_max_value"),
            ("n", serde_json::json!(0), "range"),
            ("n", serde_json::json!(129), "range"),
        ] {
            let refused = request(serde_json::json!({
                "model": "m",
                "text": "hi",
                "sampling_params": {field: value, "max_new_tokens": 4}
            }));
            let errors = refused.validate().expect_err(field);
            let Some(ValidationErrorsKind::Struct(nested)) = errors.errors().get("sampling_params")
            else {
                panic!("{field}: the refusal is under sampling_params: {errors:?}");
            };
            let Some(ValidationErrorsKind::Field(found)) = nested.errors().get(field) else {
                panic!("{field}: the refusal names the field: {nested:?}");
            };
            assert_eq!(found[0].code, code, "{field}");
        }

        let empty = request(serde_json::json!({"model": "m", "input_ids": []}));
        let errors = empty.validate().expect_err("an empty input_ids is refused");
        let Some(ValidationErrorsKind::Field(found)) = errors.errors().get("__all__") else {
            panic!("the refusal is a rule over the request: {errors:?}");
        };
        assert_eq!(found[0].code, "empty_array");
        assert_eq!(found[0].params["field"], "input_ids");
    }

    /// A body with `text`, `input_ids` or `input_embeds` alone passes, as does
    /// a body with two prompts (the engine taking the ids over the text and
    /// the embeds only without a text), an empty `text` beside ids (served
    /// from the ids) and an empty `text` beside a media item (the media-only
    /// prompt); an empty `text` alone or beside embeds alone is refused under
    /// `text`, an empty `input_ids` beside an empty `text` under `input_ids`,
    /// a body with no prompt at all as a rule over the request, and a
    /// cross-field sampling rule names its field.
    #[test]
    fn a_generate_request_is_refused_without_a_prompt_or_with_an_empty_text() {
        use validator::ValidationErrorsKind;

        let request = |value: Value| -> GenerateRequest {
            serde_json::from_value(value).expect("a generate request")
        };
        for served in [
            serde_json::json!({"model": "m", "text": "hi"}),
            serde_json::json!({"model": "m", "input_ids": [1, 2]}),
            serde_json::json!({"model": "m", "input_embeds": [[0.1, 0.2]]}),
            serde_json::json!({"model": "m", "text": "hi", "input_ids": [1, 2]}),
            serde_json::json!({"model": "m", "text": "", "input_ids": [1, 2]}),
            serde_json::json!({"model": "m", "text": "", "audio_data": "a.wav"}),
            serde_json::json!({"model": "m", "text": "", "image_data": [[null, "a.png"]]}),
        ] {
            assert!(request(served.clone()).validate().is_ok(), "{served}");
        }
        for (body, field, code) in [
            (
                serde_json::json!({"model": "m", "text": ""}),
                "text",
                "prompt_empty",
            ),
            (
                serde_json::json!({"model": "m", "text": "", "audio_data": [null, []]}),
                "text",
                "prompt_empty",
            ),
            (
                serde_json::json!({"model": "m", "text": "", "input_embeds": [[0.1, 0.2]]}),
                "text",
                "prompt_empty",
            ),
            (
                serde_json::json!({"model": "m", "text": "", "input_ids": []}),
                "input_ids",
                "empty_array",
            ),
        ] {
            let errors = request(body.clone()).validate().expect_err("refused");
            let Some(ValidationErrorsKind::Field(found)) = errors.errors().get("__all__") else {
                panic!("{body}: the refusal is a rule over the request: {errors:?}");
            };
            assert_eq!(found[0].code, code, "{body}");
            assert_eq!(found[0].params["field"], field, "{body}");
        }

        let none =
            request(serde_json::json!({"model": "m", "sampling_params": {"max_new_tokens": 4}}));
        let errors = none.validate().expect_err("no prompt at all is refused");
        let Some(ValidationErrorsKind::Field(found)) = errors.errors().get("__all__") else {
            panic!("the refusal is a rule over the request: {errors:?}");
        };
        assert_eq!(found[0].code, "missing_required_parameter");
        assert_eq!(
            found[0].message.as_deref(),
            Some("One of 'text', 'input_ids' or 'input_embeds' is required.")
        );

        let crossed = request(serde_json::json!({
            "model": "m",
            "text": "hi",
            "sampling_params": {"min_new_tokens": 8, "max_new_tokens": 4}
        }));
        let errors = crossed.validate().expect_err("min above max is refused");
        let Some(ValidationErrorsKind::Struct(nested)) = errors.errors().get("sampling_params")
        else {
            panic!("the refusal is under sampling_params: {errors:?}");
        };
        let Some(ValidationErrorsKind::Field(found)) = nested.errors().get("__all__") else {
            panic!("the refusal is the cross-field rule: {nested:?}");
        };
        assert_eq!(found[0].code, "invalid_value");
        assert_eq!(found[0].params["field"], "min_new_tokens");
    }

    /// A body names media when one of the three fields carries something; a
    /// text-only body, a null, an empty list and a list of nulls and empty
    /// lists do not.
    #[test]
    fn the_media_fields_that_carry_something_are_named() {
        let request = |extra: Value| -> GenerateRequest {
            let mut body = serde_json::json!({"model": "m", "text": "hi"});
            body.as_object_mut()
                .expect("an object")
                .extend(extra.as_object().expect("an object").clone());
            serde_json::from_value(body).expect("a generate request")
        };
        assert!(request(serde_json::json!({})).media_fields().is_empty());
        assert!(request(serde_json::json!({"image_data": null}))
            .media_fields()
            .is_empty());
        assert!(request(serde_json::json!({"image_data": []}))
            .media_fields()
            .is_empty());
        assert!(request(serde_json::json!({"image_data": [null]}))
            .media_fields()
            .is_empty());
        assert!(request(serde_json::json!({"video_data": [[]]}))
            .media_fields()
            .is_empty());
        assert!(
            request(serde_json::json!({"audio_data": [null, [], [null]]}))
                .media_fields()
                .is_empty()
        );
        assert_eq!(
            request(serde_json::json!({"image_data": [[null, "a.png"]]})).media_fields(),
            ["image_data"]
        );
        assert_eq!(
            request(serde_json::json!({"image_data": "data:image/png;base64,iVBORw0KGgo="}))
                .media_fields(),
            ["image_data"]
        );
        assert_eq!(
            request(serde_json::json!({"video_data": ["clip.mp4"], "audio_data": "a.wav"}))
                .media_fields(),
            ["video_data", "audio_data"]
        );
        assert_eq!(
            request(serde_json::json!({"audio_data": ""})).media_fields(),
            ["audio_data"]
        );
        assert_eq!(
            request(serde_json::json!({"audio_data": [""]})).media_fields(),
            ["audio_data"]
        );
        assert_eq!(
            request(serde_json::json!({"image_data": {"url": "a.png"}})).media_fields(),
            ["image_data"]
        );
        assert!(request(serde_json::json!({"audio_data": "a.wav"})).carries_media());
    }

    #[cfg(feature = "axum")]
    #[tokio::test]
    async fn direct_sret_generate_fast_path_matches_stock_across_hot_cold_and_boundary_cases() {
        use axum::{
            body::Body,
            extract::FromRequest,
            http::{header::CONTENT_TYPE, Request},
        };

        use crate::validated::{RejectionCode, ValidatedJson};

        async fn extract_with_ct(
            raw: &[u8],
            ct: &str,
        ) -> Result<GenerateRequest, (u16, Option<String>, Vec<u8>)> {
            let req = Request::builder()
                .method("POST")
                .header(CONTENT_TYPE, ct)
                .body(Body::from(raw.to_vec()))
                .expect("request builds");
            match ValidatedJson::<GenerateRequest>::from_request(req, &()).await {
                Ok(ValidatedJson(g)) => Ok(g),
                Err(resp) => {
                    let status = resp.status().as_u16();
                    let code = resp
                        .extensions()
                        .get::<RejectionCode>()
                        .map(|c| c.0.clone());
                    let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
                        .await
                        .unwrap_or_default()
                        .to_vec();
                    Err((status, code, body))
                }
            }
        }

        let long_ascii = format!(
            r#"{{"model":"m","text":"{}","sampling_params":{{"max_new_tokens":64,"temperature":0.75}}}}"#,
            "a".repeat(300)
        );
        let late_escape = format!(
            r#"{{"model":"m","text":"{}\nend","sampling_params":{{"max_new_tokens":16,"temperature":0}}}}"#,
            "x".repeat(200)
        );
        let depth_127 = format!(
            r#"{{"model":"m","text":"hi","x":{}{}}}"#,
            "[".repeat(127),
            "]".repeat(127)
        );
        let depth_128 = format!(
            r#"{{"model":"m","text":"hi","x":{}{}}}"#,
            "[".repeat(128),
            "]".repeat(128)
        );
        let cases: &[&[u8]] = &[
            br#"{"model":"m","text":"The capital of France is","sampling_params":{"max_new_tokens":16,"temperature":0}}"#,
            br#"{"text":"Hello world"}"#,
            br#"{"model":"m","text":"Hello world"}"#,
            br#"{"model":"m","text":"Hello","sampling_params":{}}"#,
            br#"{"model":"m","text":"Hello","sampling_params":null}"#,
            br#"{"sampling_params":{"temperature":0.5,"max_new_tokens":32},"text":"Reversed","model":"m"}"#,
            br#"{"model":"m","text":"hi","sampling_params":{"max_new_tokens":0,"temperature":0}}"#,
            br#"{"model":"m","text":"hi","sampling_params":{"max_new_tokens":4294967295,"temperature":100.5}}"#,
            br#"{"model":"m","text":"hi","sampling_params":{"max_new_tokens":4294967296}}"#,
            br#"{"model":"m","text":"hi","sampling_params":{"max_new_tokens":-1}}"#,
            br#"{"model":"m","text":"hi","sampling_params":{"max_new_tokens":01}}"#,
            br#"{"model":"m","text":"hi","sampling_params":{"temperature":00}}"#,
            br#"{"model":"m","text":"hi","sampling_params":{"temperature":-0.0}}"#,
            br#"{"model":"m","text":"hi","sampling_params":{"temperature":-0.5}}"#,
            br#"{"model":"m","text":"hi","sampling_params":{"temperature":1e-2,"max_new_tokens":null}}"#,
            br#"{"model":"m","text":"hi","sampling_params":{"temperature":0.}}"#,
            br#"{"model":"m","text":"hi","sampling_params":{"max_new_tokens":16,"temperature":0.7,"top_p":0.9,"ignore_eos":true},"stream":true}"#,
            br#"{"model":"m","text":"hi","sampling_params":{"max_new_tokens":16,"stop":["END"]}}"#,
            br#"{"model":"m","text":"hi","sampling_params":[0.5,16,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null]}"#,
            br#"{"model":"m","input_ids":[1,2,3],"sampling_params":{"max_new_tokens":16,"temperature":0}}"#,
            br#"{"model":"m","input_ids":[[1,2],[3,4]]}"#,
            br#"{"model":"m","input_ids":[1,"bad"]}"#,
            br#"{"model":"m","input_ids":[-1]}"#,
            br#"{"model":"m","text":"hi","session_params":{"s":"v","b":true,"n":null,"k":4}}"#,
            br#"{"model":"m","text":"hi","session_params":{"$serde_json::private::RawValue":"[]"}}"#,
            br#"{"model":"m","text":"hi","session_params":null}"#,
            br#"{"model":"m","text":null,"input_ids":[1,2]}"#,
            br#"{"model":"m","text":null}"#,
            br#"{"model":"m","text":""}"#,
            br#"{"model":"m","text":"","image_data":"img.png"}"#,
            br#"{"model":"m"}"#,
            b"{}",
            br#"{"model":"a","model":"b","text":"hi"}"#,
            br#"{"model":"m","text":"a","text":"b"}"#,
            br#"{"model":"m","text":"hi","sampling_params":{},"sampling_params":{}}"#,
            br#"{"model":"m","text":"hi","sampling_params":{"temperature":0,"temperature":1}}"#,
            br#"{"model":"m","text":"hi","sampling_params":{"max_new_tokens":1,"max_new_tokens":2}}"#,
            br#"{"\u006dodel":"m","text":"hi"}"#,
            br#"{"model":"m","text":"hi","sampling_params":{"\u0074emperature":0.5}}"#,
            br#"{"model":"m","text":"line1\n\"q\"\\end\uD83D\uDE00"}"#,
            br#"{"model":"m","text":"\uD800"}"#,
            b"{\"model\":\"m\",\"text\":\"a\x01b\"}",
            b"{\"model\":\"m\",\"text\":\"bad\xff\"}",
            b"{\"model\":\"m\",\"text\":\"hi\",\"rid\":\"\xff\"}",
            r#"{"model":"m","text":"こんにちは世界 café"}"#.as_bytes(),
            br#"{"model":"m","text":"hi","x":{"$serde_json::private::RawValue":"[]"}}"#,
            br#"{"model":"m","text":"hi","sampling_params":{"custom_params":{"$serde_json::private::RawValue":"[]"}}}"#,
            br#"{"model":"m","text":"hi"} trailing"#,
            br#"{"model":"m","text":"hi",}"#,
            br#"{"model":"m","text":123}"#,
            long_ascii.as_bytes(),
            late_escape.as_bytes(),
            depth_127.as_bytes(),
            depth_128.as_bytes(),
        ];

        for &raw in cases {
            let fast = extract_with_ct(raw, "application/json").await;
            let stock = extract_with_ct(raw, "application/vnd.api+json").await;
            match (fast, stock) {
                (Ok(a), Ok(b)) => assert_eq!(
                    serde_json::to_string(&a).expect("ser a"),
                    serde_json::to_string(&b).expect("ser b"),
                    "wire mismatch raw={:?}",
                    String::from_utf8_lossy(raw)
                ),
                (Err(a), Err(b)) => assert_eq!(
                    a,
                    b,
                    "rejection mismatch raw={:?}",
                    String::from_utf8_lossy(raw)
                ),
                (a, b) => panic!(
                    "ok/err mismatch ({}, {}) raw={:?}",
                    a.is_ok(),
                    b.is_ok(),
                    String::from_utf8_lossy(raw)
                ),
            }
        }
    }
}
