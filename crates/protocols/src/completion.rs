use std::{borrow::Cow, collections::HashMap, marker::PhantomData};

use serde::{
    de::{self, SeqAccess, Visitor},
    ser::SerializeStruct,
    Deserialize, Deserializer, Serialize, Serializer,
};
use serde_json::{Map, Value};
use validator::{Validate, ValidateArgs, ValidationErrors};

use super::{
    common::*,
    sampling_params::{validate_top_k_value, validate_top_p_value},
};
use crate::{
    common::{invalid, validate_batch_len},
    validated::Normalizable,
};

/// A request to the completions route: the model, the prompt (a text, texts,
/// token ids or lists of them) and the sampling and streaming parameters,
/// validated together before dispatch.
#[serde_with::skip_serializing_none]
// Hand-written `Deserialize` and `Validate` below mirror field attributes and
// `#[schemars(range(...))]` preserves OpenAPI bounds (kept out of `///`).
#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
pub struct CompletionRequest {
    /// ID of the model to use (required for OpenAI, optional for some serving engines)
    pub model: String,

    /// The prompt(s) to generate completions for: a string, an array of
    /// strings, an array of token ids, or an array of token id arrays
    pub prompt: CompletionPrompt,

    /// Generates `best_of` completions server-side and returns the "best"
    #[schemars(range(min = 0, max = 20))]
    pub best_of: Option<u32>,

    /// Echo back the prompt in addition to the completion. A `null` reads as
    /// the default, as the public API allows.
    #[serde(default, deserialize_with = "deserialize_null_as_false")]
    pub echo: bool,

    /// Number between -2.0 and 2.0. Positive values penalize new tokens based on their existing frequency in the text so far
    #[schemars(range(min = -2.0, max = 2.0))]
    pub frequency_penalty: Option<f32>,

    /// Modify the likelihood of specified tokens appearing in the completion:
    /// token id to a bias in -100..=100, applied by the engine's sampler
    #[serde(serialize_with = "crate::common::serialize_with_sorted_keys")]
    pub logit_bias: Option<HashMap<String, f32>>,

    /// Include the log probabilities on the `logprobs` most likely tokens
    /// (0 to 20, as chat's `top_logprobs`)
    #[schemars(range(min = 0, max = 20))]
    pub logprobs: Option<u32>,

    /// The maximum number of tokens to generate. A zero is a request in its
    /// own right, not a value to refuse: with `echo` and `logprobs` it scores
    /// the prompt and generates nothing (the loglikelihood shape evaluation
    /// harnesses send), a prefill-only turn for the engines that take one.
    /// The bound starts at zero for that reason, where the chat route's
    /// starts at one.
    #[schemars(range(min = 0))]
    pub max_tokens: Option<u32>,

    /// How many completions to generate for each prompt
    #[schemars(range(min = 1, max = 128))]
    pub n: Option<u32>,

    /// Number between -2.0 and 2.0. Positive values penalize new tokens based on whether they appear in the text so far
    #[schemars(range(min = -2.0, max = 2.0))]
    pub presence_penalty: Option<f32>,

    /// If specified, our system will make a best effort to sample deterministically
    pub seed: Option<i64>,

    /// Up to 4 sequences where the API will stop generating further tokens
    pub stop: Option<StringOrArray>,

    /// Whether to stream back partial progress
    #[serde(default, deserialize_with = "deserialize_null_as_false")]
    pub stream: bool,

    /// Options for streaming response
    pub stream_options: Option<StreamOptions>,

    /// The suffix that comes after a completion of inserted text
    pub suffix: Option<String>,

    /// What sampling temperature to use, between 0 and 2
    #[schemars(range(min = 0.0, max = 2.0))]
    pub temperature: Option<f32>,

    /// An alternative to sampling with temperature (nucleus sampling)
    pub top_p: Option<f32>,

    /// A unique identifier representing your end-user
    pub user: Option<String>,

    /// Top-k sampling parameter (-1 to disable)
    pub top_k: Option<i32>,

    /// Min-p nucleus sampling parameter
    #[schemars(range(min = 0.0, max = 1.0))]
    pub min_p: Option<f32>,

    /// Minimum number of tokens to generate
    #[schemars(range(min = 0))]
    pub min_tokens: Option<u32>,

    /// Repetition penalty for reducing repetitive text
    #[schemars(range(min = 0.0, max = 2.0))]
    pub repetition_penalty: Option<f32>,

    /// Regex constraint for output generation
    pub regex: Option<String>,

    /// EBNF grammar constraint for structured output
    pub ebnf: Option<String>,

    /// JSON schema constraint for structured output
    pub json_schema: Option<String>,

    /// Specific token IDs to use as stop conditions
    pub stop_token_ids: Option<Vec<u32>>,

    /// Skip trimming stop tokens from output
    #[serde(
        default,
        deserialize_with = "deserialize_null_as_false",
        skip_serializing_if = "is_false"
    )]
    pub no_stop_trim: bool,

    /// Ignore end-of-sequence tokens during generation
    #[serde(
        default,
        deserialize_with = "deserialize_null_as_false",
        skip_serializing_if = "is_false"
    )]
    pub ignore_eos: bool,

    /// Skip special tokens during detokenization. Serialized only when
    /// `false`: `true` is what the engine applies without the field.
    #[serde(
        default = "default_true",
        deserialize_with = "deserialize_null_as_true",
        skip_serializing_if = "is_true"
    )]
    pub skip_special_tokens: bool,

    /// Path to LoRA adapter(s) for model customization
    pub lora_path: Option<String>,

    /// Session parameters for continual prompting
    #[serde(serialize_with = "crate::common::serialize_with_sorted_keys")]
    pub session_params: Option<HashMap<String, Value>>,

    /// Return model hidden states
    #[serde(
        default,
        deserialize_with = "deserialize_null_as_false",
        skip_serializing_if = "is_false"
    )]
    pub return_hidden_states: bool,

    /// Sampling seed for deterministic outputs
    pub sampling_seed: Option<u64>,

    /// Request ID forwarded to the backend for log correlation (an engine extension)
    pub rid: Option<String>,

    /// Additional fields including bootstrap info for PD routing
    #[serde(flatten)]
    pub other: Map<String, Value>,
}

impl Normalizable for CompletionRequest {}

#[inline(always)]
fn write_fresh_field<T>(slot: &mut T, value: T) {
    std::mem::forget(std::mem::replace(slot, value));
}

struct NullBoolSeed(bool);

impl<'de> de::DeserializeSeed<'de> for NullBoolSeed {
    type Value = bool;

    #[inline]
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        if self.0 {
            deserialize_null_as_true(d)
        } else {
            deserialize_null_as_false(d)
        }
    }
}

struct OptSeed<const SLOT: u8, T>(PhantomData<T>);

impl<'de, const SLOT: u8, T: Deserialize<'de>> de::DeserializeSeed<'de> for OptSeed<SLOT, T> {
    type Value = Option<T>;

    #[inline(always)]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Option<T>, D::Error> {
        deserializer.deserialize_option(self)
    }
}

impl<'de, const SLOT: u8, T: Deserialize<'de>> Visitor<'de> for OptSeed<SLOT, T> {
    type Value = Option<T>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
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

macro_rules! completion_request_fields {
    (@read plain, $map:expr) => { $map.next_value() };
    (@read null_false, $map:expr) => { $map.next_value_seed(NullBoolSeed(false)) };
    (@read null_true, $map:expr) => { $map.next_value_seed(NullBoolSeed(true)) };
    (@fast plain, $b:expr, $s:expr) => { fast_json::read_plain_field($b, $s) };
    (@fast null_false, $b:expr, $s:expr) => { fast_json::read_bool_field($b, $s, false) };
    (@fast null_true, $b:expr, $s:expr) => { fast_json::read_bool_field($b, $s, true) };
    (@init plain) => { None };
    (@init null_false) => { false };
    (@init null_true) => { default_true() };
    ($( $variant:ident => $field:ident : $kind:ident ),* $(,)?) => {
        #[derive(Clone, Copy)]
        #[repr(u8)]
        enum CompletionRequestField {
            Model = 0, Prompt = 1,
            $( $variant, )*
        }

        impl CompletionRequestField {
            const COUNT: usize = 2 + [$( stringify!($field) ),*].len();
            #[cold]
            const fn name(self) -> &'static str {
                match self {
                    Self::Model => "model",
                    Self::Prompt => "prompt",
                    $( Self::$variant => stringify!($field), )*
                }
            }
            #[inline]
            fn from_str(key: &str) -> Option<Self> {
                match key {
                    "model" => Some(Self::Model),
                    "prompt" => Some(Self::Prompt),
                    "max_tokens" => Some(Self::MaxTokens),
                    "temperature" => Some(Self::Temperature),
                    _ => Self::optional_from_str(key),
                }
            }

            #[cold]
            #[inline(never)]
            fn optional_from_str(key: &str) -> Option<Self> {
                match key {
                    $( stringify!($field) => Some(Self::$variant), )*
                    _ => None,
                }
            }
        }

        const _: () = assert!(CompletionRequestField::COUNT <= u64::BITS as usize);

        #[inline(always)]
        fn completion_request_with(
            model: String,
            prompt: CompletionPrompt,
            max_tokens: Option<u32>,
            temperature: Option<f32>,
        ) -> CompletionRequest {
            let other = Map::new();
            let mut req = CompletionRequest {
                model,
                prompt,
                $( $field: completion_request_fields!(@init $kind), )*
                other,
            };
            req.max_tokens = max_tokens;
            req.temperature = temperature;
            req
        }

        #[cfg(feature = "axum")] #[inline(never)]
        fn fast_read_optional<'a>(f: CompletionRequestField, s: &'a str, r: &mut CompletionRequest) -> Option<&'a str> {
            match f {
                CompletionRequestField::Model => fast_json::read_plain_field(s, &mut r.model),
                CompletionRequestField::Prompt => fast_json::read_plain_field(s, &mut r.prompt),
                $( CompletionRequestField::$variant => completion_request_fields!(@fast $kind, s, &mut r.$field), )*
            }
        }

        #[cold]
        #[inline(never)]
        fn read_prompt<'de, A: de::MapAccess<'de>>(map: &mut A, slot: &mut CompletionPrompt) -> Result<(), A::Error> {
            write_fresh_field(slot, map.next_value()?);
            Ok(())
        }

        #[inline(never)]
        fn finish_completion_optional<'de, A: de::MapAccess<'de>>(
            mut field: CompletionRequestField,
            map: &mut A,
            req: &mut CompletionRequest,
            mut seen: u64,
        ) -> Result<u64, A::Error> {
            let mut unknown_key: Option<String> = None;
            loop {
                match field {
                    CompletionRequestField::Model => {
                        write_fresh_field(&mut req.model, map.next_value()?);
                    }
                    CompletionRequestField::Prompt => read_prompt(map, &mut req.prompt)?,
                    $(
                        CompletionRequestField::$variant => {
                            write_fresh_field(&mut req.$field, completion_request_fields!(@read $kind, map)?);
                        }
                    )*
                }
                loop {
                    let Some(next) = map.next_key_seed(CompletionRequestKeySeed(&mut unknown_key))? else {
                        return Ok(seen);
                    };
                    match next {
                        Some(known) => {
                            let bit = 1u64 << (known as u8);
                            if seen & bit != 0 {
                                return Err(de::Error::duplicate_field(known.name()));
                            }
                            seen |= bit;
                            field = known;
                            break;
                        }
                        None => insert_unknown_completion_field(&mut req.other, &mut unknown_key, map)?,
                    }
                }
            }
        }

        // Compile-time exhaustiveness guard for field additions, renames, or removals.
        const _: fn(&CompletionRequest) = |req| {
            let CompletionRequest { model: _, prompt: _, $( $field: _, )* other: _ } = req;
        };
    };
}

completion_request_fields! {
    MaxTokens => max_tokens : plain, Temperature => temperature : plain, BestOf => best_of : plain, Echo => echo : null_false,
    FrequencyPenalty => frequency_penalty : plain, LogitBias => logit_bias : plain, Logprobs => logprobs : plain, N => n : plain,
    PresencePenalty => presence_penalty : plain, Seed => seed : plain, Stop => stop : plain, Stream => stream : null_false,
    StreamOptions => stream_options : plain, Suffix => suffix : plain, TopP => top_p : plain, User => user : plain,
    TopK => top_k : plain, MinP => min_p : plain, MinTokens => min_tokens : plain, RepetitionPenalty => repetition_penalty : plain,
    Regex => regex : plain, Ebnf => ebnf : plain, JsonSchema => json_schema : plain, StopTokenIds => stop_token_ids : plain,
    NoStopTrim => no_stop_trim : null_false, IgnoreEos => ignore_eos : null_false, SkipSpecialTokens => skip_special_tokens : null_true, LoraPath => lora_path : plain,
    SessionParams => session_params : plain, ReturnHiddenStates => return_hidden_states : null_false, SamplingSeed => sampling_seed : plain, Rid => rid : plain,
}

#[inline(never)]
fn lookup_optional_or_unknown_completion_key(
    slot: &mut Option<String>,
    key: &str,
) -> Option<CompletionRequestField> {
    if let Some(field) = CompletionRequestField::optional_from_str(key) {
        return Some(field);
    }
    *slot = Some(key.to_owned());
    None
}

#[cold]
#[inline(never)]
fn lookup_optional_or_store_owned_completion_key(
    slot: &mut Option<String>,
    key: String,
) -> Option<CompletionRequestField> {
    if let Some(field) = CompletionRequestField::optional_from_str(&key) {
        return Some(field);
    }
    *slot = Some(key);
    None
}

struct FastCompletionKeySeed<'a>(&'a mut Option<String>);

impl<'de> de::DeserializeSeed<'de> for FastCompletionKeySeed<'_> {
    type Value = Option<CompletionRequestField>;

    #[inline(always)]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_str(self)
    }
}

impl<'de> Visitor<'de> for FastCompletionKeySeed<'_> {
    type Value = Option<CompletionRequestField>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("field identifier")
    }

    #[inline(always)]
    fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
        match value {
            "model" => Ok(Some(CompletionRequestField::Model)),
            "prompt" => Ok(Some(CompletionRequestField::Prompt)),
            "max_tokens" => Ok(Some(CompletionRequestField::MaxTokens)),
            "temperature" => Ok(Some(CompletionRequestField::Temperature)),
            _ => Ok(lookup_optional_or_unknown_completion_key(self.0, value)),
        }
    }

    #[inline(always)]
    fn visit_borrowed_str<E: de::Error>(self, value: &'de str) -> Result<Self::Value, E> {
        self.visit_str(value)
    }

    fn visit_string<E: de::Error>(self, value: String) -> Result<Self::Value, E> {
        match value.as_str() {
            "model" => Ok(Some(CompletionRequestField::Model)),
            "prompt" => Ok(Some(CompletionRequestField::Prompt)),
            "max_tokens" => Ok(Some(CompletionRequestField::MaxTokens)),
            "temperature" => Ok(Some(CompletionRequestField::Temperature)),
            _ => Ok(lookup_optional_or_store_owned_completion_key(self.0, value)),
        }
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

struct CompletionRequestKeySeed<'a>(&'a mut Option<String>);

impl<'de> de::DeserializeSeed<'de> for CompletionRequestKeySeed<'_> {
    type Value = Option<CompletionRequestField>;
    #[inline]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_str(self)
    }
}

impl<'de> Visitor<'de> for CompletionRequestKeySeed<'_> {
    type Value = Option<CompletionRequestField>;
    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("field identifier")
    }
    #[inline]
    fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
        if let Some(field) = CompletionRequestField::from_str(value) {
            return Ok(Some(field));
        }
        *self.0 = Some(value.to_owned());
        Ok(None)
    }
    #[inline]
    fn visit_borrowed_str<E: de::Error>(self, value: &'de str) -> Result<Self::Value, E> {
        self.visit_str(value)
    }
    fn visit_string<E: de::Error>(self, value: String) -> Result<Self::Value, E> {
        if let Some(field) = CompletionRequestField::from_str(&value) {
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
fn insert_unknown_completion_field<'de, A: de::MapAccess<'de>>(
    other: &mut Map<String, Value>,
    unknown_key: &mut Option<String>,
    map: &mut A,
) -> Result<(), A::Error> {
    let key = unknown_key.take().unwrap_or_default();
    other.insert(key, map.next_value()?);
    Ok(())
}

#[cold]
#[inline(never)]
fn missing_required_completion_field<E: de::Error>(seen: u64) -> E {
    if seen & (1u64 << (CompletionRequestField::Model as u8)) == 0 {
        de::Error::missing_field("model")
    } else {
        de::Error::missing_field("prompt")
    }
}

struct CompletionHot {
    model: String,
    prompt: CompletionPrompt,
    max_tokens: Option<u32>,
    temperature: Option<f32>,
}

struct CompletionPartial {
    model: Option<String>,
    prompt: Option<CompletionPrompt>,
    max_tokens: Option<u32>,
    temperature: Option<f32>,
}

#[cold]
#[inline(never)]
fn empty_completion_request_fallback() -> CompletionRequest {
    completion_request_with(
        String::new(),
        CompletionPrompt::Text(String::new()),
        None,
        None,
    )
}

#[inline(never)]
fn finish_completion_in_slot<'de, A: de::MapAccess<'de>>(
    full: &mut Option<CompletionRequest>,
    first: Option<CompletionRequestField>,
    unknown_key: &mut Option<String>,
    map: &mut A,
    mut seen: u64,
    partial: CompletionPartial,
) -> Result<(), A::Error> {
    const REQUIRED_MASK: u64 = (1u64 << (CompletionRequestField::Model as u8))
        | (1u64 << (CompletionRequestField::Prompt as u8));

    *full = Some(completion_request_with(
        partial.model.unwrap_or_default(),
        partial
            .prompt
            .unwrap_or_else(|| CompletionPrompt::Text(String::new())),
        partial.max_tokens,
        partial.temperature,
    ));
    let Some(req) = full.as_mut() else {
        return Ok(());
    };
    if let Some(optional) = first {
        seen = finish_completion_optional(optional, map, req, seen)?;
    } else {
        let key = unknown_key.take().unwrap_or_default();
        req.other.insert(key, map.next_value()?);
        while let Some(field) = map.next_key_seed(CompletionRequestKeySeed(unknown_key))? {
            let Some(known) = field else {
                let key = unknown_key.take().unwrap_or_default();
                req.other.insert(key, map.next_value()?);
                continue;
            };
            let bit = 1u64 << (known as u8);
            if seen & bit != 0 {
                return Err(de::Error::duplicate_field(known.name()));
            }
            seen |= bit;
            seen = finish_completion_optional(known, map, req, seen)?;
            break;
        }
    }
    if seen & REQUIRED_MASK != REQUIRED_MASK {
        return Err(missing_required_completion_field(seen));
    }
    Ok(())
}

/// In-place `Visitor` for [`CompletionRequest`]: keeps hot 4-field
/// requests on four stack locals so `Deserialize::deserialize` writes wire
/// defaults directly into the return slot with zero struct copies, while
/// optional/unknown requests populate `full` in place with `Value = ()`.
struct CompletionRequestSeed<'a> {
    hot: &'a mut Option<CompletionHot>,
    full: &'a mut Option<CompletionRequest>,
}

impl<'de> Visitor<'de> for CompletionRequestSeed<'_> {
    type Value = ();

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("struct CompletionRequest")
    }

    #[inline(never)]
    fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        let mut seen: u64 = 0;
        let mut model: Option<String> = None;
        let mut prompt: Option<CompletionPrompt> = None;
        let mut max_tokens: Option<u32> = None;
        let mut temperature: Option<f32> = None;
        let mut unknown_key: Option<String> = None;

        while let Some(field) = map.next_key_seed(FastCompletionKeySeed(&mut unknown_key))? {
            let Some(known) = field else {
                return finish_completion_in_slot(
                    self.full,
                    None,
                    &mut unknown_key,
                    &mut map,
                    seen,
                    CompletionPartial {
                        model,
                        prompt,
                        max_tokens,
                        temperature,
                    },
                );
            };
            let bit = 1u64 << (known as u8);
            if seen & bit != 0 {
                return Err(de::Error::duplicate_field(known.name()));
            }
            seen |= bit;
            match known {
                CompletionRequestField::Model => model = Some(map.next_value()?),
                CompletionRequestField::Prompt => prompt = Some(map.next_value()?),
                CompletionRequestField::MaxTokens => {
                    max_tokens = map.next_value_seed(OptSeed::<0, u32>(PhantomData))?;
                }
                CompletionRequestField::Temperature => {
                    temperature = map.next_value_seed(OptSeed::<1, f32>(PhantomData))?;
                }
                optional => {
                    return finish_completion_in_slot(
                        self.full,
                        Some(optional),
                        &mut unknown_key,
                        &mut map,
                        seen,
                        CompletionPartial {
                            model,
                            prompt,
                            max_tokens,
                            temperature,
                        },
                    );
                }
            }
        }
        let Some(model) = model else {
            return Err(missing_required_completion_field(0));
        };
        let Some(prompt) = prompt else {
            return Err(missing_required_completion_field(
                1u64 << (CompletionRequestField::Model as u8),
            ));
        };
        *self.hot = Some(CompletionHot {
            model,
            prompt,
            max_tokens,
            temperature,
        });
        Ok(())
    }
}

impl<'de> Deserialize<'de> for CompletionRequest {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut hot: Option<CompletionHot> = None;
        let mut full: Option<CompletionRequest> = None;
        deserializer.deserialize_map(CompletionRequestSeed {
            hot: &mut hot,
            full: &mut full,
        })?;
        if let Some(h) = hot {
            Ok(completion_request_with(
                h.model,
                h.prompt,
                h.max_tokens,
                h.temperature,
            ))
        } else if let Some(req) = full {
            Ok(req)
        } else {
            Ok(empty_completion_request_fallback())
        }
    }
}

#[cfg(feature = "axum")]
pub(crate) use fast_json::typed_poll_completion;

#[cfg(feature = "axum")]
mod fast_json {
    use std::task::Poll;

    use super::{CompletionRequestField as F, *};
    use crate::{
        rerank::fast_json::{read_str, read_str_body},
        validated::{check, poll_stock_ready, ValidatedJson},
    };

    pub(crate) type CompletionSlot =
        Poll<Result<ValidatedJson<CompletionRequest>, axum::response::Response>>;
    const M_BIT: u64 = 1 << F::Model as u8;
    const P_BIT: u64 = 1 << F::Prompt as u8;
    const REQ: u64 = M_BIT | P_BIT;

    #[inline(always)]
    fn mark(seen: &mut u64, f: F) -> Option<()> {
        let bit = 1 << f as u8;
        ((*seen & bit) == 0).then_some(())?;
        *seen |= bit;
        Some(())
    }

    #[inline(always)]
    fn skip_ws(s: &str) -> &str {
        if s.as_bytes().first().is_some_and(|&c| c <= b' ') {
            skip_ws_slow(s)
        } else {
            s
        }
    }

    #[cold]
    #[inline(never)]
    fn skip_ws_slow(s: &str) -> &str {
        s.trim_start_matches([' ', '\t', '\n', '\r'])
    }

    #[inline(always)]
    fn scan_quoted(input: &str) -> Option<(&str, &str)> {
        read_str_body(input.strip_prefix('"')?)
    }

    #[inline(always)]
    fn unescape_key<'a, 'b>(input: &'a str, buf: &'b mut [u8; 32]) -> Option<(&'b str, &'a str)> {
        let rest = input.strip_prefix('"')?;
        let (b, mut seg, mut i, mut n, mut enc) =
            (rest.as_bytes(), 0usize, 0usize, 0usize, [0u8; 4]);
        let mut push = |t: &str| {
            buf.get_mut(n..n + t.len())?.copy_from_slice(t.as_bytes());
            n += t.len();
            Some(())
        };
        while i < b.len() {
            match b[i] {
                b'"' => {
                    push(rest.get(seg..i)?)?;
                    return Some((std::str::from_utf8(buf.get(..n)?).ok()?, rest.get(i + 1..)?));
                }
                0..0x20 => return None,
                b'\\' => {
                    push(rest.get(seg..i)?)?;
                    let ch = match *b.get(i + 1)? {
                        b'u' => {
                            let h = rest
                                .get(i + 2..i + 6)
                                .filter(|x| x.bytes().all(|c| c.is_ascii_hexdigit()))?;
                            i += 4;
                            char::from_u32(u32::from(u16::from_str_radix(h, 16).ok()?))?
                        }
                        c => b"\"\\/\x08\x0c\n\r\t"[b"\"\\/bfnrt".iter().position(|&x| x == c)?]
                            .into(),
                    };
                    i += 2;
                    push(ch.encode_utf8(&mut enc))?;
                    seg = i;
                }
                _ => i += 1,
            }
        }
        None
    }

    #[inline(never)]
    fn read_s(input: &str) -> Option<(String, &str)> {
        let mut o = String::new();
        read_str(input, &mut o).map(|r| (o, r))
    }

    #[inline(always)]
    fn read_opt_num(text: &str, frac_ok: bool) -> Option<(Option<(u64, u8)>, &str)> {
        let (bytes, first) = (text.as_bytes(), *text.as_bytes().first()?);
        if first == b'n' {
            return Some((None, text.strip_prefix("null")?));
        }
        let d = first.checked_sub(b'0')?;
        (d < 10 && (d != 0 || !bytes.get(1).is_some_and(u8::is_ascii_digit))).then_some(())?;
        let (mut m, mut digs, mut frac, mut dot, mut i) = (u64::from(d), 1u8, 0u8, false, 1);
        while let Some(&b) = bytes.get(i) {
            match b {
                b'0'..=b'9' => {
                    (!(frac_ok && (digs == 9 || (dot && frac == 7)))).then_some(())?;
                    m = m.checked_mul(10)?.checked_add(u64::from(b - b'0'))?;
                    digs = digs.saturating_add(1);
                    frac += u8::from(dot);
                }
                b'.' if frac_ok && !dot => dot = true,
                b'.' | b'e' | b'E' => return None,
                _ => break,
            }
            i += 1;
        }
        (!dot || frac != 0).then_some((Some((m, frac)), text.get(i..)?))
    }

    #[inline(always)]
    fn read_opt_int<N: TryFrom<u64>>(text: &str) -> Option<(Option<N>, &str)> {
        let (v, r) = read_opt_num(text, false)?;
        Some((v.map(|(m, _)| N::try_from(m)).transpose().ok()?, r))
    }

    #[inline(always)]
    fn read_opt_f32(text: &str) -> Option<(Option<f32>, &str)> {
        const P10: [f64; 8] = [1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7];
        let Some((v, r)) = read_opt_num(text, true) else {
            return resume_value(text);
        };
        // Equals serde_json in both builds: the gateway's `float_roundtrip` rounds once to f32,
        // and this f64 -> f32 double rounding differs only on an f32 midpoint, which needs
        // 10^frac >= 2^29; the `frac == 7` cap above is what holds that, not f64 exactness.
        Some((v.map(|(m, k)| (m as f64 / P10[k as usize]) as f32), r))
    }

    #[inline(always)]
    fn read_opt_bool(s: &str) -> Option<(Option<bool>, &str)> {
        match s.as_bytes() {
            [b't', b'r', b'u', b'e', ..] => Some((Some(true), s.get(4..)?)),
            [b'f', b'a', b'l', b's', b'e', ..] => Some((Some(false), s.get(5..)?)),
            [b'n', b'u', b'l', b'l', ..] => Some((None, s.get(4..)?)),
            _ => None,
        }
    }

    #[inline(never)]
    pub(super) fn read_bool_field<'a>(s: &'a str, slot: &mut bool, def: bool) -> Option<&'a str> {
        let (val, rest) = read_opt_bool(s)?;
        *slot = val.unwrap_or(def);
        Some(rest)
    }

    #[inline(always)]
    fn obj<'a, G: FnMut(String, &'a str, u8) -> Option<&'a str>>(
        s: &'a str,
        d: u8,
        mut g: G,
    ) -> Option<&'a str> {
        let (d, mut r) = (d.checked_sub(1)?, skip_ws(s.strip_prefix('{')?));
        if let Some(a) = r.strip_prefix('}') {
            return Some(a);
        }
        loop {
            let (k, a) = read_s(r).filter(|(k, _)| !k.starts_with("$serde_json::"))?;
            r = g(k, skip_ws(skip_ws(a).strip_prefix(':')?), d)?;
            if !next_item(&mut r)? {
                return Some(r);
            }
        }
    }

    #[inline(never)]
    fn parse_value(s: &str, rem: u8) -> Option<(Value, &str)> {
        match *s.as_bytes().first()? {
            b'"' => read_s(s).map(|(v, r)| (Value::String(v), r)),
            b't' => s.strip_prefix("true").map(|r| (Value::Bool(true), r)),
            b'f' => s.strip_prefix("false").map(|r| (Value::Bool(false), r)),
            b'n' => s.strip_prefix("null").map(|r| (Value::Null, r)),
            b'0'..=b'9' => match read_opt_num(s, false) {
                Some((Some((m, _)), r)) => Some((Value::Number(m.into()), r)),
                _ => resume_value(s),
            },
            b'[' => {
                let (d, mut r, mut v) = (rem.checked_sub(1)?, skip_ws(s.get(1..)?), Vec::new());
                if let Some(a) = r.strip_prefix(']') {
                    return Some((Value::Array(v), a));
                }
                loop {
                    let (x, a) = parse_value(r, d)?;
                    v.push(x);
                    let t = skip_ws(a);
                    let Some(n) = t.strip_prefix(',') else {
                        return Some((Value::Array(v), t.strip_prefix(']')?));
                    };
                    r = skip_ws(n);
                }
            }
            b'{' => {
                let mut m = Map::new();
                obj(s, rem, |k, rest, d| {
                    let (x, a) = parse_value(rest, d)?;
                    m.insert(k, x);
                    Some(a)
                })
                .map(|r| (Value::Object(m), r))
            }
            _ => resume_value(s),
        }
    }

    #[inline(never)]
    fn read_stream_options(text: &str) -> Option<(Option<StreamOptions>, &str)> {
        if let Some(r) = text.strip_prefix("null") {
            return Some((None, r));
        }
        let (mut opt, mut seen) = (StreamOptions::default(), 0u8);
        obj(text, 126, |k, rest, d| {
            let (bit, slot) = match k.as_str() {
                "include_usage" => (1u8, &mut opt.include_usage),
                "continuous_usage_stats" => (2, &mut opt.continuous_usage_stats),
                "include_obfuscation" => (4, &mut opt.include_obfuscation),
                _ => {
                    let (v, a) = parse_value(rest, d)?;
                    opt.other.insert(k, v);
                    return Some(a);
                }
            };
            (seen & bit == 0).then_some(())?;
            seen |= bit;
            let (v, a) = read_opt_bool(rest)?;
            *slot = v;
            Some(a)
        })
        .map(|r| (Some(opt), r))
    }

    #[inline(never)]
    fn read_session_params(text: &str) -> Option<(Option<HashMap<String, Value>>, &str)> {
        if let Some(r) = text.strip_prefix("null") {
            return Some((None, r));
        }
        let mut m = HashMap::new();
        obj(text, 126, |k, rest, d| {
            let (v, a) = parse_value(rest, d)?;
            m.insert(k, v);
            Some(a)
        })
        .map(|r| (Some(m), r))
    }

    #[inline(always)]
    pub(super) fn read_plain_field<'a, T: Deserialize<'a> + 'static>(
        text: &'a str,
        slot: &mut T,
    ) -> Option<&'a str> {
        let any: &mut dyn std::any::Any = slot;
        macro_rules! dispatch {
            ($($t:ty => $e:expr;)*) => {
                $(if let Some(s) = any.downcast_mut::<$t>() { let (v, r) = $e; write_fresh_field(s, v); return Some(r); })*
            };
        }
        dispatch! {
            Option<u32> => read_opt_int(text)?;
            Option<u64> => read_opt_int(text)?;
            Option<f32> => read_opt_f32(text)?;
            Option<i32> => if text.starts_with('-') { resume_value(text)? } else { read_opt_int(text)? };
            Option<i64> => if text.starts_with('-') { resume_value(text)? } else { read_opt_int(text)? };
            String => read_s(text)?;
            CompletionPrompt => if text.starts_with('"') { let (v, r) = read_s(text)?; (CompletionPrompt::Text(v), r) } else { resume_value(text)? };
            Option<String> => text.strip_prefix("null").map_or_else(|| read_s(text).map(|(v, r)| (Some(v), r)), |r| Some((None, r)))?;
            Option<StreamOptions> => read_stream_options(text)?;
            Option<HashMap<String, Value>> => read_session_params(text)?;
            T => resume_value(text)?;
        }
        None
    }

    #[inline(never)]
    pub(super) fn resume_value<'de, T: Deserialize<'de>>(text: &'de str) -> Option<(T, &'de str)> {
        let mut stream = serde_json::Deserializer::from_str(text).into_iter::<T>();
        let val = stream.next()?.ok()?;
        Some((val, text.get(stream.byte_offset()..)?))
    }

    #[inline(always)]
    fn next_item(s: &mut &str) -> Option<bool> {
        let t = skip_ws(s);
        if let Some(a) = t.strip_prefix(',') {
            *s = skip_ws(a);
            return Some(true);
        }
        *s = t.strip_prefix('}')?;
        Some(false)
    }

    #[inline(always)]
    fn finish_cold(mut s: &str, req: &mut CompletionRequest, mut seen: u64) -> Option<()> {
        let mut key_buf = [0u8; 32];
        loop {
            let owned;
            let (key, after_key) = if let Some(pair) = scan_quoted(s) {
                pair
            } else if let Some(pair) = unescape_key(s, &mut key_buf) {
                pair
            } else {
                owned = read_s(s)?;
                (owned.0.as_str(), owned.1)
            };
            let rest = skip_ws(skip_ws(after_key).strip_prefix(':')?);
            s = if let Some(field) = F::from_str(key) {
                mark(&mut seen, field)?;
                fast_read_optional(field, rest, req)?
            } else {
                let (val, after) = parse_value(rest, 126)?;
                req.other.insert(key.to_owned(), val);
                after
            };
            if !next_item(&mut s)? {
                break;
            }
        }
        (skip_ws(s).is_empty() && (seen & REQ) == REQ).then_some(())
    }

    #[inline(always)]
    fn skip_ws_b(b: &[u8]) -> &[u8] {
        if b.first().is_some_and(|&c| c <= b' ') {
            skip_ws_b_slow(b)
        } else {
            b
        }
    }

    #[inline(always)]
    fn is_end(&c: &u8) -> bool {
        c == b',' || c == b'}' || c <= b' '
    }

    #[cold]
    #[inline(never)]
    fn skip_ws_b_slow(b: &[u8]) -> &[u8] {
        &b[b.iter()
            .position(|&c| !matches!(c, b' ' | b'\t' | b'\n' | b'\r'))
            .unwrap_or(b.len())..]
    }

    #[inline(always)]
    fn simd_stop16(chunk: &[u8; 16]) -> u16 {
        let mut m = 0u16;
        for (i, &c) in chunk.iter().enumerate() {
            m |= u16::from((c == b'"') | (c == b'\\') | ((c as i8) < 0x20)) << i;
        }
        m
    }

    #[cold]
    #[inline(never)]
    fn scan_str_utf8(b: &[u8]) -> Result<usize, bool> {
        if !(0xC2..=0xF4).contains(b.first().unwrap_or(&0)) {
            return Err(false);
        }
        match std::str::from_utf8(&b[..b.len().min(4)]) {
            Ok(_) => {}
            Err(e) if e.valid_up_to() > 0 && e.error_len().is_none() => {}
            Err(_) => return Err(false),
        }
        let mut off = 0;
        for chunk in b.as_chunks::<16>().0 {
            let mut m = 0u16;
            for (i, &c) in chunk.iter().enumerate() {
                m |= u16::from((c == b'"') | (c == b'\\') | (c < 0x20)) << i;
            }
            if m != 0 {
                let i = m.trailing_zeros() as usize & 15;
                let c = chunk[i];
                return (c == b'"').then_some(off + i).ok_or(c == b'\\');
            }
            off += 16;
        }
        if let Some(i) = b[off..]
            .iter()
            .position(|&c| c == b'"' || c == b'\\' || c < 0x20)
        {
            let c = b[off + i];
            return (c == b'"').then_some(off + i).ok_or(c == b'\\');
        }
        Err(false)
    }

    #[inline(never)]
    fn scan_str_long(b: &[u8]) -> Result<usize, bool> {
        let mut off = 0;
        for chunk in b.as_chunks::<16>().0 {
            let m = simd_stop16(chunk);
            if m != 0 {
                let i = m.trailing_zeros() as usize & 15;
                let c = chunk[i];
                if c == b'"' {
                    return Ok(off + i);
                }
                if c >= 0x80 {
                    return scan_str_utf8(&b[off + i..]).map(|k| off + i + k);
                }
                return Err(c == b'\\');
            }
            off += 16;
        }
        if let Some(i) = b[off..]
            .iter()
            .position(|&c| c == b'"' || c == b'\\' || (c as i8) < 0x20)
        {
            let c = b[off + i];
            if c == b'"' {
                return Ok(off + i);
            }
            if c >= 0x80 {
                return scan_str_utf8(&b[off + i..]).map(|k| off + i + k);
            }
            return Err(c == b'\\');
        }
        Err(false)
    }

    type QStr<'a> = Option<Result<(&'a [u8], &'a [u8]), bool>>;

    /// Scans a plain JSON string (after `:`) via 16-byte SIMD mask (2 inline
    /// chunks, tail in [`scan_str_long`], non-ASCII in [`scan_str_utf8`]).
    #[inline(always)]
    fn scan_qstr(a: &[u8]) -> QStr<'_> {
        let b = if let Some(b) = a.strip_prefix(b"\"") {
            b
        } else if a.first().is_some_and(|&c| c <= b' ') {
            skip_ws_b_slow(a).strip_prefix(b"\"")?
        } else {
            return None;
        };
        let mut off = 0;
        while off < 32 {
            let Some((chunk, _)) = b[off..].split_first_chunk::<16>() else {
                break;
            };
            let m = simd_stop16(chunk);
            if m != 0 {
                let i = m.trailing_zeros() as usize & 15;
                let (c, j) = (chunk[i], off + i);
                if c == b'"' {
                    return Some(Ok((&b[..j], &b[j + 1..])));
                }
                if c >= 0x80 {
                    if !(0xC2..=0xF4).contains(&c) {
                        return Some(Err(false));
                    }
                    break;
                }
                return Some(Err(c == b'\\'));
            }
            off += 16;
        }
        Some(scan_str_long(&b[off..]).map(|k| (&b[..off + k], &b[off + k + 1..])))
    }

    #[cold]
    #[inline(never)]
    fn read_f32_slow(b: &[u8]) -> Option<(Option<f32>, &[u8])> {
        const P10: [f64; 8] = [1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7];
        let d0 = b.first()?.wrapping_sub(b'0');
        if d0 < 10 && b.get(1) == Some(&b'.') {
            let (mut m, mut k, mut i) = (u64::from(d0), 0usize, 2usize);
            while k < 7 && b.get(i).is_some_and(u8::is_ascii_digit) {
                (m, k, i) = (m * 10 + u64::from(b[i] - b'0'), k + 1, i + 1);
            }
            if k != 0 && b.get(i).is_some_and(is_end) {
                return Some((Some((m as f64 / P10[k]) as f32), &b[i..]));
            }
        }
        if let Some(r) = b.strip_prefix(b"null") {
            return Some((None, r));
        }
        let lim = b.len().min(32);
        let end = b[..lim].iter().position(is_end).unwrap_or(lim);
        let (v, rem) = resume_value::<Option<f32>>(std::str::from_utf8(b.get(..end)?).ok()?)?;
        rem.is_empty().then_some((v, b.get(end..)?))
    }

    #[derive(Default)]
    struct HotScan {
        spans: [(usize, usize); 2],
        nums: (Option<u32>, Option<f32>),
        cold_off: usize,
        seen: u64,
    }

    #[cold]
    #[inline(never)]
    fn poll_cold_or_stock<G: FnOnce(axum::body::Bytes) -> CompletionSlot>(
        bytes: axum::body::Bytes,
        o: &HotScan,
        fallback: G,
    ) -> CompletionSlot {
        if let Ok(text) = std::str::from_utf8(&bytes) {
            let take = |k, (a, b): (usize, usize)| {
                (if o.seen & k != 0 { &text[a..b] } else { "" }).to_owned()
            };
            let mut slot = Poll::Ready(Ok(ValidatedJson(completion_request_with(
                take(M_BIT, o.spans[0]),
                CompletionPrompt::Text(take(P_BIT, o.spans[1])),
                o.nums.0,
                o.nums.1,
            ))));
            if let Poll::Ready(Ok(ValidatedJson(req))) = &mut slot {
                if o.cold_off == usize::MAX
                    || text
                        .get(o.cold_off..)
                        .is_some_and(|s| finish_cold(s, req, o.seen).is_some())
                {
                    drop(bytes);
                    if let Err(err) = check(req) {
                        slot = Poll::Ready(Err(err));
                    }
                    return slot;
                }
            }
        }
        fallback(bytes)
    }

    /// Direct JSON hot scanner for [`CompletionRequest`]: parses the four hot
    /// fields into `out`, returning `Some(true)` on a complete hot body,
    /// `Some(false)` to resume in [`poll_cold_or_stock`], or `None` to fall
    /// back to `serde_json`.
    #[inline(never)]
    fn scan_hot(bytes: &[u8], out: &mut HotScan) -> Option<bool> {
        const MAX_BIT: u64 = 1 << F::MaxTokens as u8;
        const TEMP_BIT: u64 = 1 << F::Temperature as u8;
        let base = bytes.as_ptr() as usize;
        let span = |v: &[u8]| {
            let o = v.as_ptr() as usize - base;
            (o, o + v.len())
        };
        let bail = |out: &mut HotScan, s: &[u8], seen| {
            (out.cold_off, out.seen) = (s.as_ptr() as usize - base, seen);
            Some(false)
        };
        let mut s = skip_ws_b(if let Some(a) = bytes.strip_prefix(b"{") {
            a
        } else {
            skip_ws_b_slow(bytes).strip_prefix(b"{")?
        });
        let mut seen = 0u64;
        loop {
            match *s.get(2)? {
                b'o' if s.starts_with(b"\"model\":") => {
                    (seen & M_BIT == 0).then_some(())?;
                    match scan_qstr(&s[8..]) {
                        Some(Ok((v, a))) => (seen, out.spans[0], s) = (seen | M_BIT, span(v), a),
                        None | Some(Err(true)) => return bail(out, s, seen),
                        Some(Err(false)) => return None,
                    }
                }
                b'r' if s.starts_with(b"\"prompt\":") => {
                    (seen & P_BIT == 0).then_some(())?;
                    match scan_qstr(&s[9..]) {
                        Some(Ok((v, a))) => (seen, out.spans[1], s) = (seen | P_BIT, span(v), a),
                        None | Some(Err(true)) => return bail(out, s, seen),
                        Some(Err(false)) => return None,
                    }
                }
                b'a' if s.starts_with(b"\"max_tokens\":") => {
                    (seen & MAX_BIT == 0).then_some(())?;
                    seen |= MAX_BIT;
                    let b = skip_ws_b(&s[13..]);
                    let d0 = b.first()?.wrapping_sub(b'0');
                    if d0 < 10 {
                        let (mut n, mut i) = (u64::from(d0), 1usize);
                        if d0 != 0 {
                            while i < 10 && b.get(i).is_some_and(u8::is_ascii_digit) {
                                (n, i) = (n * 10 + u64::from(b[i] - b'0'), i + 1);
                            }
                        }
                        b.get(i).is_some_and(is_end).then_some(())?;
                        (out.nums.0, s) = (Some(u32::try_from(n).ok()?), &b[i..]);
                    } else {
                        (out.nums.0, s) = (None, b.strip_prefix(b"null")?);
                    }
                }
                b'e' if s.starts_with(b"\"temperature\":") => {
                    (seen & TEMP_BIT == 0).then_some(())?;
                    seen |= TEMP_BIT;
                    let b = skip_ws_b(&s[14..]);
                    let d0 = b.first()?.wrapping_sub(b'0');
                    if d0 < 10 && b.get(1).is_some_and(is_end) {
                        (out.nums.1, s) = (Some(f32::from(d0)), &b[1..]);
                    } else {
                        (out.nums.1, s) = read_f32_slow(b)?;
                    }
                }
                _ => return bail(out, s, seen),
            }
            if let Some(a) = s.strip_prefix(b",") {
                s = skip_ws_b(a);
            } else if let Some(a) = s.strip_prefix(b"}") {
                s = a;
                break;
            } else if let Some(a) = skip_ws_b_slow(s).strip_prefix(b",") {
                s = skip_ws_b(a);
            } else {
                s = skip_ws_b_slow(s).strip_prefix(b"}")?;
                break;
            }
        }
        (out.cold_off, out.seen) = (usize::MAX, seen);
        ((s.is_empty() || skip_ws_b_slow(s).is_empty()) && (seen & REQ) == REQ).then_some(true)
    }

    /// Direct `Poll::Ready` fill path for [`CompletionRequest`], writing the
    /// hot 4-field request directly into the caller's return slot and outlining
    /// cold optional/fallback paths so `poll` holds no full
    /// [`CompletionRequest`] stack slot.
    #[inline(always)]
    pub(crate) fn typed_poll_completion(bytes: axum::body::Bytes) -> CompletionSlot {
        let mut out = HotScan::default();
        if let Some(is_hot) = scan_hot(&bytes, &mut out) {
            let ([ms, ps], (max, temp)) = (out.spans, out.nums);
            if !is_hot || temp.is_some_and(|v| !(0.0..=2.0).contains(&v)) {
                return poll_cold_or_stock(bytes, &out, poll_stock_ready);
            }
            if let (Ok(m), Ok(p)) = (
                std::str::from_utf8(&bytes[ms.0..ms.1]),
                std::str::from_utf8(&bytes[ps.0..ps.1]),
            ) {
                let (m, p) = (m.to_owned(), CompletionPrompt::Text(p.to_owned()));
                drop(bytes);
                #[cfg(debug_assertions)]
                {
                    let req = completion_request_with(m, p, max, temp);
                    debug_assert!(req.validate().is_ok());
                    return Poll::Ready(Ok(ValidatedJson(req)));
                }
                #[cfg(not(debug_assertions))]
                return Poll::Ready(Ok(ValidatedJson(completion_request_with(m, p, max, temp))));
            }
        }
        poll_stock_ready(bytes)
    }
}

#[cold]
#[inline(never)]
fn push_range_error<T: Serialize + Copy>(
    e: &mut Option<ValidationErrors>,
    field: &'static str,
    val: T,
    min: T,
    max: T,
) {
    let mut err = validator::ValidationError::new("range");
    err.add_param(Cow::Borrowed("min"), &min);
    err.add_param(Cow::Borrowed("max"), &max);
    err.add_param(Cow::Borrowed("value"), &val);
    e.get_or_insert_with(ValidationErrors::new).add(field, err);
}

#[cold]
#[inline(never)]
fn push_custom_error<T: Serialize + ?Sized>(
    e: &mut Option<ValidationErrors>,
    field: &'static str,
    val: &T,
    mut err: validator::ValidationError,
) {
    err.add_param(Cow::Borrowed("value"), &val);
    e.get_or_insert_with(ValidationErrors::new).add(field, err);
}

#[cold]
#[inline(never)]
fn schema_error(err: validator::ValidationError) -> ValidationErrors {
    let mut errors = ValidationErrors::new();
    errors.add("__all__", err);
    errors
}

struct LazyErrors(Option<ValidationErrors>);

impl LazyErrors {
    #[inline(always)]
    fn r<T: PartialOrd + Serialize + Copy>(
        &mut self,
        f: &'static str,
        val: Option<T>,
        min: T,
        max: T,
    ) {
        if let Some(v) = val {
            if v < min || v > max {
                push_range_error(&mut self.0, f, v, min, max);
            }
        }
    }

    #[inline(always)]
    fn c<T: Serialize + ?Sized>(
        &mut self,
        f: &'static str,
        val: Option<&T>,
        check: impl FnOnce(&T) -> Result<(), validator::ValidationError>,
    ) {
        if let Some(v) = val {
            if let Err(err) = check(v) {
                push_custom_error(&mut self.0, f, v, err);
            }
        }
    }
}

#[inline(never)]
fn is_valid_logit_bias(bias: &HashMap<String, f32>) -> bool {
    const SMALL_BIAS_KEYS: usize = 16;
    if bias.len() <= SMALL_BIAS_KEYS {
        let mut seen = [0i32; SMALL_BIAS_KEYS];
        for (len, (key, &val)) in bias.iter().enumerate() {
            let Some(id) = key.parse::<i32>().ok().filter(|&id| id >= 0) else {
                return false;
            };
            if val > 100.0 || val < -100.0 || seen[..len].contains(&id) {
                return false;
            }
            seen[len] = id;
        }
        return true;
    }
    let mut seen = std::collections::HashSet::with_capacity(bias.len());
    for (key, &val) in bias {
        let Some(id) = key.parse::<i32>().ok().filter(|&id| id >= 0) else {
            return false;
        };
        if val > 100.0 || val < -100.0 || !seen.insert(id) {
            return false;
        }
    }
    true
}

#[inline(never)]
fn is_valid_stop(stop: &StringOrArray) -> bool {
    match stop {
        StringOrArray::String(s) => !s.is_empty() && s.len() <= MAX_STOP_SEQUENCE_BYTES,
        StringOrArray::Array(arr) => {
            arr.len() <= 4
                && arr
                    .iter()
                    .all(|s| !s.is_empty() && s.len() <= MAX_STOP_SEQUENCE_BYTES)
        }
    }
}

#[inline(always)]
fn completion_request_is_valid(req: &CompletionRequest) -> bool {
    if !matches!(req.prompt, CompletionPrompt::Text(_)) && !is_valid_prompt_batch(&req.prompt) {
        return false;
    }
    if let Some(best_of) = req.best_of {
        if best_of > 20
            || req.n.is_some_and(|n| best_of < n)
            || (req.stream && best_of > req.choices())
        {
            return false;
        }
    }
    if let Some(v) = req.frequency_penalty {
        if v < -2.0 || v > 2.0 {
            return false;
        }
    }
    if let Some(bias) = &req.logit_bias {
        if !is_valid_logit_bias(bias) {
            return false;
        }
    }
    if let Some(v) = req.logprobs {
        if v > 20 {
            return false;
        }
    }
    if let Some(v) = req.n {
        if v == 0 || v > 128 {
            return false;
        }
    }
    if let Some(v) = req.presence_penalty {
        if v < -2.0 || v > 2.0 {
            return false;
        }
    }
    if let Some(stop) = &req.stop {
        if !is_valid_stop(stop) {
            return false;
        }
    }
    if let Some(v) = req.temperature {
        if v < 0.0 || v > 2.0 {
            return false;
        }
    }
    if let Some(v) = req.top_p {
        if !(v > 0.0 && v <= 1.0) {
            return false;
        }
    }
    if let Some(v) = req.top_k {
        if v != -1 && v < 1 {
            return false;
        }
    }
    if let Some(v) = req.min_p {
        if v < 0.0 || v > 1.0 {
            return false;
        }
    }
    if let Some(v) = req.repetition_penalty {
        if v < 0.0 || v > 2.0 {
            return false;
        }
    }
    if req.stream_options.is_some() && !req.stream {
        return false;
    }
    if let Some(min) = req.min_tokens {
        if req.max_tokens.is_some_and(|max| min > max) {
            return false;
        }
    }
    let constraint_count =
        req.regex.is_some() as u8 + req.ebnf.is_some() as u8 + req.json_schema.is_some() as u8;
    constraint_count <= 1
}

#[cold]
#[inline(never)]
fn collect_completion_errors(req: &CompletionRequest) -> ValidationErrors {
    let mut e = LazyErrors(None);
    e.c("prompt", Some(&req.prompt), validate_completion_prompt);
    e.r("best_of", req.best_of, 0, 20);
    e.r("frequency_penalty", req.frequency_penalty, -2.0, 2.0);
    e.c("logit_bias", req.logit_bias.as_ref(), validate_logit_bias);
    e.r("logprobs", req.logprobs, 0, 20);
    e.r("n", req.n, 1, 128);
    e.r("presence_penalty", req.presence_penalty, -2.0, 2.0);
    e.c("stop", req.stop.as_ref(), validate_stop);
    e.r("temperature", req.temperature, 0.0, 2.0);
    e.c("top_p", req.top_p.as_ref(), |&v| validate_top_p_value(v));
    e.c("top_k", req.top_k.as_ref(), |&v| validate_top_k_value(v));
    e.r("min_p", req.min_p, 0.0, 1.0);
    e.r("repetition_penalty", req.repetition_penalty, 0.0, 2.0);
    if let Some(errors) = e.0 {
        return errors;
    }
    match validate_completion_cross_parameters(req) {
        Err(err) => schema_error(err),
        Ok(()) => ValidationErrors::new(),
    }
}

impl Validate for CompletionRequest {
    #[inline]
    fn validate(&self) -> Result<(), ValidationErrors> {
        if completion_request_is_valid(self) {
            return Ok(());
        }
        Err(collect_completion_errors(self))
    }
}

impl<'v_a> ValidateArgs<'v_a> for CompletionRequest {
    type Args = ();
    #[inline]
    fn validate_with_args(&self, (): Self::Args) -> Result<(), ValidationErrors> {
        <Self as Validate>::validate(self)
    }
}

#[inline(never)]
fn is_valid_prompt_batch(prompt: &CompletionPrompt) -> bool {
    if prompt.len() > MAX_BATCH_PROMPTS {
        return false;
    }
    match prompt {
        CompletionPrompt::Text(_) => true,
        CompletionPrompt::Texts(texts) => !texts.is_empty(),
        CompletionPrompt::TokenIds(ids) => !ids.is_empty(),
        CompletionPrompt::TokenIdBatches(batches) => {
            !batches.is_empty() && !batches.iter().any(Vec::is_empty)
        }
    }
}

#[inline]
fn validate_completion_prompt(prompt: &CompletionPrompt) -> Result<(), validator::ValidationError> {
    if matches!(prompt, CompletionPrompt::Text(_)) {
        return Ok(());
    }
    validate_completion_prompt_batch(prompt)
}

#[cold]
#[inline(never)]
fn validate_completion_prompt_batch(
    prompt: &CompletionPrompt,
) -> Result<(), validator::ValidationError> {
    validate_batch_len("prompt", prompt.len())?;
    let message = match prompt {
        CompletionPrompt::Text(_) => None,
        CompletionPrompt::Texts(texts) => {
            texts.is_empty().then_some("prompt array cannot be empty")
        }
        CompletionPrompt::TokenIds(ids) => ids.is_empty().then_some("prompt array cannot be empty"),
        CompletionPrompt::TokenIdBatches(batches) => {
            if batches.is_empty() {
                Some("prompt array cannot be empty")
            } else if batches.iter().any(Vec::is_empty) {
                Some("a token id prompt cannot be empty")
            } else {
                None
            }
        }
    };
    match message {
        Some(message) => Err(invalid("prompt_empty", message)),
        None => Ok(()),
    }
}

#[cold]
#[inline(never)]
fn validate_completion_cross_parameters(
    req: &CompletionRequest,
) -> Result<(), validator::ValidationError> {
    if req.stream_options.is_some() && !req.stream {
        return Err(invalid(
            "stream_options_requires_stream",
            "The 'stream_options' parameter is only allowed when 'stream' is enabled",
        ));
    }

    if let (Some(min), Some(max)) = (req.min_tokens, req.max_tokens) {
        if min > max {
            return Err(invalid(
                "min_tokens_exceeds_max",
                "min_tokens cannot exceed max_tokens",
            ));
        }
    }

    let constraint_count =
        req.regex.is_some() as u8 + req.ebnf.is_some() as u8 + req.json_schema.is_some() as u8;
    if constraint_count > 1 {
        return Err(invalid(
            "multiple_constraints",
            "only one structured output constraint (regex, ebnf, or json_schema) can be active at a time",
        ));
    }

    // The public API gives `n` and `best_of` the same default, so equality
    // is the plain request and only a `best_of` under `n` is refused.
    if let (Some(best_of), Some(n)) = (req.best_of, req.n) {
        if best_of < n {
            return Err(invalid(
                "best_of_less_than_n",
                "best_of must be greater than or equal to n",
            ));
        }
    }

    if req.stream && req.best_of.is_some_and(|best_of| best_of > req.choices()) {
        return Err(invalid(
            "best_of_not_supported_with_stream",
            "best_of greater than n is not supported when stream is enabled",
        ));
    }

    Ok(())
}

impl CompletionRequest {
    /// The choices per prompt the request asks for: `n`, one when absent or zero.
    pub fn choices(&self) -> u32 {
        self.n.filter(|&n| n > 0).unwrap_or(1)
    }
}

impl GenerationRequest for CompletionRequest {
    fn second_send(&self) -> SecondSend {
        let inner = self.stream_options.as_ref().map(|own| &own.other);
        crate::second_send::judged(self, &[Some(&self.other), inner])
    }

    fn rid(&self) -> Option<&str> {
        self.rid.as_deref()
    }

    fn hides_first_token(&self) -> bool {
        self.echo
    }

    fn max_output_tokens(&self) -> Option<u32> {
        self.max_tokens
    }

    fn is_stream(&self) -> bool {
        self.stream
    }

    fn cache_partition(&self) -> CachePartition<'_> {
        CachePartition {
            // Engine extensions carried in the passthrough map, not typed
            // fields: the engines' `cache_salt`, one engine's `extra_key`.
            cache_salt: self.other.get("cache_salt").and_then(Value::as_str),
            extra_key: self.other.get("extra_key").and_then(Value::as_str),
            lora_path: self.lora_path.as_deref(),
        }
    }

    fn get_model(&self) -> Option<&str> {
        Some(&self.model)
    }

    fn extract_text_for_routing(&self) -> String {
        match &self.prompt {
            CompletionPrompt::Text(s) => s.clone(),
            CompletionPrompt::Texts(v) => v.join(" "),
            // A prompt of ids routes on their decimal rendering, as `/generate`'s does.
            CompletionPrompt::TokenIds(ids) => join_ids(ids),
            CompletionPrompt::TokenIdBatches(batches) => join_ids(batches.iter().flatten()),
        }
    }
}

/// The `prompt` of a completion request, in the four shapes of the public
/// API: one text, a batch of texts, one prompt of token ids, or a batch of
/// token-id prompts. A prompt of ids bypasses the gateway's tokenizer and
/// reaches the engine as sent.
#[derive(Debug, Clone, PartialEq, Serialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum CompletionPrompt {
    Text(String),
    Texts(Vec<String>),
    TokenIds(Vec<u32>),
    TokenIdBatches(Vec<Vec<u32>>),
}

impl CompletionPrompt {
    /// The number of prompts: a batch counts its members, the others are one.
    pub fn len(&self) -> usize {
        match self {
            Self::Text(_) | Self::TokenIds(_) => 1,
            Self::Texts(texts) => texts.len(),
            Self::TokenIdBatches(batches) => batches.len(),
        }
    }

    /// Whether the prompt is an empty batch (validation refuses it).
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[inline]
fn prompt_capacity<T>(size_hint: Option<usize>, extra: usize) -> usize {
    const MAX_PREALLOC_BYTES: usize = 4096;
    const {
        assert!(size_of::<T>() > 0 && size_of::<T>() <= MAX_PREALLOC_BYTES);
    }
    let max_elems = 1usize << (MAX_PREALLOC_BYTES / size_of::<T>()).ilog2();
    size_hint.map_or(extra, |hint| hint.saturating_add(extra).min(max_elems))
}

#[cold]
#[inline(never)]
fn invalid_token_id_unsigned<E: de::Error>(v: u64) -> E {
    E::invalid_value(de::Unexpected::Unsigned(v), &"a token id")
}

#[cold]
#[inline(never)]
fn invalid_token_id_signed<E: de::Error>(v: i64) -> E {
    E::invalid_value(de::Unexpected::Signed(v), &"a token id")
}

fn read_token_id_vec<'de, A: SeqAccess<'de>>(mut seq: A) -> Result<Vec<u32>, A::Error> {
    let mut ids = Vec::with_capacity(prompt_capacity::<u32>(seq.size_hint(), 0));
    while let Some(id) = seq.next_element()? {
        ids.push(id);
    }
    Ok(ids)
}

struct TokenIdVecSeed;

impl<'de> de::DeserializeSeed<'de> for TokenIdVecSeed {
    type Value = Vec<u32>;

    #[inline]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        struct TokenIdVecVisitor;

        impl<'de> Visitor<'de> for TokenIdVecVisitor {
            type Value = Vec<u32>;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a sequence")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
                read_token_id_vec(seq)
            }
        }

        deserializer.deserialize_seq(TokenIdVecVisitor)
    }
}

/// Shape probe for the first element of an array `prompt`: it alone picks
/// the variant, so the rest parses in place (as `InputIds` does) and a mixed
/// array is refused with the element that breaks it.
enum FirstPromptItem {
    Text(String),
    Id(u32),
    Ids(Vec<u32>),
}

impl<'de> Deserialize<'de> for FirstPromptItem {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct FirstPromptItemVisitor;

        impl<'de> Visitor<'de> for FirstPromptItemVisitor {
            type Value = FirstPromptItem;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a string, a token id or an array of token ids")
            }

            #[inline]
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(FirstPromptItem::Text(v.to_owned()))
            }

            #[inline]
            fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
                Ok(FirstPromptItem::Text(v.to_owned()))
            }

            #[inline]
            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(FirstPromptItem::Text(v))
            }

            #[inline]
            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
                u32::try_from(v)
                    .map(FirstPromptItem::Id)
                    .map_err(|_| invalid_token_id_unsigned(v))
            }

            #[inline]
            fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
                u32::try_from(v)
                    .map(FirstPromptItem::Id)
                    .map_err(|_| invalid_token_id_signed(v))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
                read_token_id_vec(seq).map(FirstPromptItem::Ids)
            }
        }

        deserializer.deserialize_any(FirstPromptItemVisitor)
    }
}

#[inline(never)]
fn read_completion_prompt_seq<'de, A: SeqAccess<'de>>(
    mut seq: A,
) -> Result<CompletionPrompt, A::Error> {
    // An empty array parses; validation refuses it by name.
    let Some(first) = seq.next_element::<FirstPromptItem>()? else {
        return Ok(CompletionPrompt::Texts(Vec::new()));
    };
    let hint = seq.size_hint();
    match first {
        FirstPromptItem::Text(text) => {
            let mut texts = Vec::with_capacity(prompt_capacity::<String>(hint, 1));
            texts.push(text);
            while let Some(text) = seq.next_element()? {
                texts.push(text);
            }
            Ok(CompletionPrompt::Texts(texts))
        }
        FirstPromptItem::Id(id) => {
            let mut ids = Vec::with_capacity(prompt_capacity::<u32>(hint, 1));
            ids.push(id);
            while let Some(id) = seq.next_element()? {
                ids.push(id);
            }
            Ok(CompletionPrompt::TokenIds(ids))
        }
        FirstPromptItem::Ids(head) => {
            let mut batches = Vec::with_capacity(prompt_capacity::<Vec<u32>>(hint, 1));
            batches.push(head);
            while let Some(ids) = seq.next_element_seed(TokenIdVecSeed)? {
                batches.push(ids);
            }
            Ok(CompletionPrompt::TokenIdBatches(batches))
        }
    }
}

impl<'de> Deserialize<'de> for CompletionPrompt {
    #[inline]
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct CompletionPromptVisitor;

        impl<'de> Visitor<'de> for CompletionPromptVisitor {
            type Value = CompletionPrompt;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str(
                    "a string, an array of strings, an array of token ids or an array of token id arrays",
                )
            }

            #[inline(always)]
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(CompletionPrompt::Text(v.to_owned()))
            }

            #[inline(always)]
            fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
                Ok(CompletionPrompt::Text(v.to_owned()))
            }

            #[inline(always)]
            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(CompletionPrompt::Text(v))
            }

            #[inline]
            fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
                read_completion_prompt_seq(seq)
            }
        }

        deserializer.deserialize_any(CompletionPromptVisitor)
    }
}

/// The complete (non-streamed) answer of the completions route, object
/// `text_completion`: the choices with their texts, and the usage.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
pub struct CompletionResponse {
    pub id: String,
    pub object: String, // "text_completion"
    pub created: u64,
    pub model: String,
    pub choices: Vec<CompletionChoice>,
    pub usage: Option<Usage>,
    pub system_fingerprint: Option<String>,
}

/// One generated alternative of a completion: its text, its index, the log
/// probabilities when requested, the reason generation stopped and the stop
/// condition it matched.
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
pub struct CompletionChoice {
    pub text: String,
    pub index: u32,
    /// Always present (`null` unless log probabilities were requested), as
    /// the OpenAI API sends it.
    pub logprobs: Option<LogProbs>,
    pub finish_reason: Option<String>, // "stop", "length", "content_filter", etc.
    /// Information about which stop condition was matched
    #[serde(skip_serializing_if = "Option::is_none")]
    pub matched_stop: Option<Value>, // Can be string or integer
}

/// One chunk of a streamed completion, object `text_completion`: the choices'
/// text pieces and, on the last chunk when requested, the usage.
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
pub struct CompletionStreamResponse {
    pub id: String,
    pub object: String, // "text_completion"
    pub created: u64,
    pub choices: Vec<CompletionStreamChoice>,
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system_fingerprint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

/// One alternative's part of a streamed completion chunk: the text since the
/// previous chunk, its index, the log probabilities when requested, and the
/// finish reason once it stops.
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
pub struct CompletionStreamChoice {
    pub text: String,
    pub index: u32,
    /// Always present (`null` unless log probabilities were requested), as
    /// the OpenAI API sends it.
    pub logprobs: Option<LogProbs>,
    pub finish_reason: Option<String>,
}

// Distinct `const SLOT` wrappers give each hot `SerializeStruct::serialize_field`
// call its own single-caller monomorphization so LLVM inlines field framing and
// folds `State::First`/`State::Rest` away without touching `serde_json`.
struct InlineStr<'a, const SLOT: u8>(&'a str);

impl<const SLOT: u8> Serialize for InlineStr<'_, SLOT> {
    #[inline(always)]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.0)
    }
}

struct InlineU64<const SLOT: u8>(u64);

impl<const SLOT: u8> Serialize for InlineU64<SLOT> {
    #[inline(always)]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_u64(self.0)
    }
}

struct InlineU32<const SLOT: u8>(u32);

impl<const SLOT: u8> Serialize for InlineU32<SLOT> {
    #[inline(always)]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_u32(self.0)
    }
}

struct InlineNone<const SLOT: u8>;

impl<const SLOT: u8> Serialize for InlineNone<SLOT> {
    #[inline(always)]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_none()
    }
}

struct InlineSome<'a, T: Serialize + ?Sized, const SLOT: u8>(&'a T);

impl<T: Serialize + ?Sized, const SLOT: u8> Serialize for InlineSome<'_, T, SLOT> {
    #[inline(always)]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_some(self.0)
    }
}

impl Serialize for CompletionResponse {
    #[inline(always)]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Self {
            id,
            object,
            created,
            model,
            choices,
            usage,
            system_fingerprint,
        } = self;
        let len = 5 + usize::from(usage.is_some()) + usize::from(system_fingerprint.is_some());
        let mut s = serializer.serialize_struct("CompletionResponse", len)?;
        s.serialize_field("id", &InlineStr::<0>(id.as_str()))?;
        s.serialize_field("object", &InlineStr::<1>(object.as_str()))?;
        s.serialize_field("created", &InlineU64::<2>(*created))?;
        s.serialize_field("model", &InlineStr::<3>(model.as_str()))?;
        s.serialize_field("choices", choices.as_slice())?;
        if let Some(usage) = usage {
            s.serialize_field("usage", &SomeUsageSlot::<2>(usage))?;
        } else {
            s.skip_field("usage")?;
        }
        if let Some(fp) = system_fingerprint {
            s.serialize_field("system_fingerprint", &InlineSome::<_, 4>(fp.as_str()))?;
        } else {
            s.skip_field("system_fingerprint")?;
        }
        s.end()
    }
}

impl Serialize for CompletionChoice {
    #[inline]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Self {
            text,
            index,
            logprobs,
            finish_reason,
            matched_stop,
        } = self;
        let len = 4 + usize::from(matched_stop.is_some());
        let mut s = serializer.serialize_struct("CompletionChoice", len)?;
        s.serialize_field("text", &InlineStr::<10>(text.as_str()))?;
        s.serialize_field("index", &InlineU32::<11>(*index))?;
        match logprobs {
            Some(lp) => s.serialize_field("logprobs", &InlineSome::<_, 12>(lp))?,
            None => s.serialize_field("logprobs", &InlineNone::<12>)?,
        }
        match finish_reason {
            Some(reason) => {
                s.serialize_field("finish_reason", &InlineSome::<_, 13>(reason.as_str()))?;
            }
            None => s.serialize_field("finish_reason", &InlineNone::<14>)?,
        }
        if let Some(stop) = matched_stop {
            s.serialize_field("matched_stop", &InlineSome::<_, 15>(stop))?;
        } else {
            s.skip_field("matched_stop")?;
        }
        s.end()
    }
}

impl Serialize for CompletionStreamResponse {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Self {
            id,
            object,
            created,
            choices,
            model,
            system_fingerprint,
            usage,
        } = self;
        let len = 5 + usize::from(system_fingerprint.is_some()) + usize::from(usage.is_some());
        let mut s = serializer.serialize_struct("CompletionStreamResponse", len)?;
        s.serialize_field("id", &InlineStr::<20>(id.as_str()))?;
        s.serialize_field("object", &InlineStr::<21>(object.as_str()))?;
        s.serialize_field("created", &InlineU64::<22>(*created))?;
        s.serialize_field("choices", choices.as_slice())?;
        s.serialize_field("model", &InlineStr::<23>(model.as_str()))?;
        if let Some(fp) = system_fingerprint {
            s.serialize_field("system_fingerprint", &InlineSome::<_, 24>(fp.as_str()))?;
        } else {
            s.skip_field("system_fingerprint")?;
        }
        if let Some(usage) = usage {
            s.serialize_field("usage", &InlineSome::<_, 25>(usage))?;
        } else {
            s.skip_field("usage")?;
        }
        s.end()
    }
}

impl Serialize for CompletionStreamChoice {
    #[inline]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Self {
            text,
            index,
            logprobs,
            finish_reason,
        } = self;
        let mut s = serializer.serialize_struct("CompletionStreamChoice", 4)?;
        s.serialize_field("text", &InlineStr::<30>(text.as_str()))?;
        s.serialize_field("index", &InlineU32::<31>(*index))?;
        match logprobs {
            Some(lp) => s.serialize_field("logprobs", &InlineSome::<_, 32>(lp))?,
            None => s.serialize_field("logprobs", &InlineNone::<32>)?,
        }
        match finish_reason {
            Some(reason) => {
                s.serialize_field("finish_reason", &InlineSome::<_, 33>(reason.as_str()))?;
            }
            None => s.serialize_field("finish_reason", &InlineNone::<34>)?,
        }
        s.end()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(mut extra: Value) -> CompletionRequest {
        let mut value = serde_json::json!({"model": "m", "prompt": "hello"});
        value
            .as_object_mut()
            .expect("object")
            .append(extra.as_object_mut().expect("object"));
        serde_json::from_value(value).expect("request must deserialize")
    }

    fn logprobs_body(logprobs: u32) -> Value {
        serde_json::json!({
            "model": "m",
            "prompt": "hello",
            "echo": true,
            "logprobs": logprobs,
            "max_tokens": 1
        })
    }

    /// `logit_bias` is keyed by token ids and bounded as on the chat route.
    #[test]
    fn logit_bias_is_keyed_by_token_ids_and_bounded() {
        for (bias, code) in [
            (
                serde_json::json!({"not-a-token": 1}),
                "logit_bias_invalid_key",
            ),
            (
                serde_json::json!({"5": 1, "05": 2}),
                "logit_bias_duplicate_key",
            ),
            (serde_json::json!({"1": 101}), "integer_above_max_value"),
            (serde_json::json!({"1": -101}), "integer_below_min_value"),
        ] {
            let request = req(serde_json::json!({"logit_bias": bias}));
            let errors = request.validate().expect_err(&bias.to_string());
            assert_eq!(errors.field_errors()["logit_bias"][0].code, code, "{bias}");
        }
        let good = req(serde_json::json!({"logit_bias": {"50256": -100, "0": 1.5}}));
        assert!(good.validate().is_ok());
    }

    /// `logprobs` takes up to 20 alternatives, the bound of chat's
    /// `top_logprobs`; 21 crosses it.
    #[test]
    fn logprobs_takes_up_to_20_alternatives() {
        for logprobs in [0, 5, 20] {
            let request: CompletionRequest =
                serde_json::from_value(logprobs_body(logprobs)).expect("request");
            assert!(request.validate().is_ok(), "logprobs {logprobs}");
        }
        let request: CompletionRequest =
            serde_json::from_value(logprobs_body(21)).expect("request");
        let errors = request.validate().expect_err("logprobs 21 must be refused");
        let error = &errors.field_errors()["logprobs"][0];
        assert_eq!(error.code, "range");
        assert_eq!(error.params["max"], 20);
        assert_eq!(error.params["value"], 21);
    }

    /// Above 20 the body gets the public API's error for a crossed bound.
    #[cfg(feature = "axum")]
    #[tokio::test]
    async fn logprobs_above_20_is_refused_with_the_public_error() {
        use axum::{
            body::Body,
            extract::{FromRequest, Request},
            http::StatusCode,
        };

        use crate::validated::ValidatedJson;

        let request = Request::builder()
            .method("POST")
            .uri("/v1/completions")
            .header("content-type", "application/json")
            .body(Body::from(logprobs_body(21).to_string()))
            .expect("request");
        let Err(response) = ValidatedJson::<CompletionRequest>::from_request(request, &()).await
        else {
            panic!("logprobs 21 must be refused");
        };
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body");
        let body: Value = serde_json::from_slice(&bytes).expect("JSON body");
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert_eq!(body["error"]["code"], "integer_above_max_value");
        assert_eq!(body["error"]["param"], "logprobs");
    }

    /// A `best_of` equal to `n` asks for no candidate beyond the choices
    /// returned, so the request is the plain one, streamed or not. Without
    /// `n` the cross rule has nothing to compare, so a `best_of` of 0 is
    /// served on a stream as it is off one.
    #[test]
    fn best_of_equal_to_n_is_the_plain_request() {
        for body in [
            serde_json::json!({"n": 1, "best_of": 1}),
            serde_json::json!({"n": 2, "best_of": 2}),
            serde_json::json!({"n": 2, "best_of": 3}),
            serde_json::json!({"best_of": 1, "stream": true}),
            serde_json::json!({"n": 2, "best_of": 2, "stream": true}),
            serde_json::json!({"best_of": 0}),
            serde_json::json!({"best_of": 0, "stream": true}),
        ] {
            assert!(req(body.clone()).validate().is_ok(), "{body}");
        }
        for (body, code) in [
            (
                serde_json::json!({"n": 2, "best_of": 1}),
                "best_of_less_than_n",
            ),
            (
                serde_json::json!({"best_of": 2, "stream": true}),
                "best_of_not_supported_with_stream",
            ),
            (
                serde_json::json!({"n": 2, "best_of": 3, "stream": true}),
                "best_of_not_supported_with_stream",
            ),
        ] {
            let errors = req(body.clone()).validate().expect_err(&body.to_string());
            assert_eq!(errors.field_errors()["__all__"][0].code, code, "{body}");
        }
    }

    /// The public API allows `"echo": null`. It reads as the default and the
    /// request is written back as one without the key is; a wrong type is
    /// still refused.
    #[test]
    fn echo_null_reads_as_an_absent_echo_does() {
        let nulled = req(serde_json::json!({"echo": null}));
        assert!(!nulled.echo);
        nulled.validate().expect("valid");
        assert!(!nulled.other.contains_key("echo"));
        assert_eq!(
            serde_json::to_value(&nulled).expect("serialize"),
            serde_json::to_value(req(serde_json::json!({}))).expect("serialize")
        );
        assert!(req(serde_json::json!({"echo": true})).echo);
        assert!(serde_json::from_value::<CompletionRequest>(
            serde_json::json!({"model": "m", "prompt": "hello", "echo": "yes"})
        )
        .is_err());
    }

    /// A client that writes an unset engine flag as `null` gets the request an
    /// absent key gives, as the chat request does.
    #[test]
    fn engine_flags_read_null_as_their_default() {
        let nulled = req(serde_json::json!({
            "no_stop_trim": null,
            "ignore_eos": null,
            "skip_special_tokens": null,
            "return_hidden_states": null
        }));
        assert!(!nulled.no_stop_trim);
        assert!(!nulled.ignore_eos);
        assert!(nulled.skip_special_tokens);
        assert!(!nulled.return_hidden_states);
        assert_eq!(
            serde_json::to_value(&nulled).expect("serialize"),
            serde_json::to_value(req(serde_json::json!({}))).expect("serialize")
        );
    }

    /// Through the extractor every route uses, a body with `"echo": null` is
    /// served, where it was a 400 `invalid_type`.
    #[cfg(feature = "axum")]
    #[tokio::test]
    async fn an_echo_null_body_passes_the_extractor() {
        use axum::{
            body::Body,
            extract::{FromRequest, Request},
        };

        use crate::validated::ValidatedJson;

        let body = serde_json::json!({"model": "m", "prompt": "hello", "echo": null});
        let request = Request::builder()
            .method("POST")
            .uri("/v1/completions")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .expect("request");
        let Ok(ValidatedJson(request)) =
            ValidatedJson::<CompletionRequest>::from_request(request, &()).await
        else {
            panic!("an echo of null must be accepted");
        };
        assert!(!request.echo);
    }

    #[test]
    fn default_sglang_flags_are_omitted_and_absent_reads_defaults() {
        let value = serde_json::to_value(req(serde_json::json!({}))).expect("serialize");
        for field in [
            "no_stop_trim",
            "ignore_eos",
            "return_hidden_states",
            "skip_special_tokens",
        ] {
            assert!(value.get(field).is_none(), "{field} serialized at default");
        }

        let back: CompletionRequest = serde_json::from_value(value).expect("roundtrip");
        assert!(!back.no_stop_trim);
        assert!(!back.ignore_eos);
        assert!(!back.return_hidden_states);
        assert!(back.skip_special_tokens);
    }

    #[test]
    fn non_default_sglang_flags_round_trip() {
        let value = serde_json::to_value(req(serde_json::json!({
            "no_stop_trim": true,
            "ignore_eos": true,
            "return_hidden_states": true,
            "skip_special_tokens": false
        })))
        .expect("serialize");
        assert_eq!(value["no_stop_trim"], true);
        assert_eq!(value["ignore_eos"], true);
        assert_eq!(value["return_hidden_states"], true);
        assert_eq!(value["skip_special_tokens"], false);

        let back: CompletionRequest = serde_json::from_value(value).expect("roundtrip");
        assert!(back.no_stop_trim);
        assert!(back.ignore_eos);
        assert!(back.return_hidden_states);
        assert!(!back.skip_special_tokens);
    }

    /// A `max_tokens` of zero is the prompt-scoring request (`echo` with
    /// `logprobs`, nothing generated): it validates, and the zero stays a
    /// zero on the request that goes to the wire, so the bound keeps
    /// starting at zero where the chat route's starts at one.
    #[test]
    fn max_tokens_zero_is_the_prompt_scoring_request_and_validates() {
        let scoring = req(serde_json::json!({"echo": true, "logprobs": 1, "max_tokens": 0}));
        assert!(
            scoring.validate().is_ok(),
            "max_tokens 0 with echo and logprobs is a request, not a refused value"
        );
        assert_eq!(scoring.max_tokens, Some(0), "the zero is kept as written");
        assert!(scoring.echo, "echo rides with it");
    }

    fn prompt(value: Value) -> Result<CompletionPrompt, String> {
        serde_json::from_value(value).map_err(|e| e.to_string())
    }

    /// The public API's `prompt` takes token ids as well as text: a prompt of
    /// ids and a batch of them are requests, not parse errors.
    #[test]
    fn a_prompt_of_token_ids_deserializes_in_both_shapes() {
        for value in [
            serde_json::json!([11, 22, 33]),
            serde_json::json!([[11, 22], [33]]),
        ] {
            let body = serde_json::json!({"model": "m", "prompt": value, "max_tokens": 1});
            let request: CompletionRequest = serde_json::from_value(body.clone())
                .unwrap_or_else(|e| panic!("{body} must deserialize: {e}"));
            assert!(request.validate().is_ok(), "{body}");
        }
    }

    #[test]
    fn every_prompt_shape_parses_and_round_trips() {
        for (value, want) in [
            (serde_json::json!("hi"), CompletionPrompt::Text("hi".into())),
            (
                serde_json::json!(["a", "b"]),
                CompletionPrompt::Texts(vec!["a".into(), "b".into()]),
            ),
            (
                serde_json::json!([1, 2, 3]),
                CompletionPrompt::TokenIds(vec![1, 2, 3]),
            ),
            (
                serde_json::json!([[1, 2], [3]]),
                CompletionPrompt::TokenIdBatches(vec![vec![1, 2], vec![3]]),
            ),
        ] {
            let parsed = prompt(value.clone()).expect("prompt must parse");
            assert_eq!(parsed, want);
            assert_eq!(serde_json::to_value(&parsed).expect("serialize"), value);
        }
        assert_eq!(
            prompt(serde_json::json!([[1], [2], [3]])).map(|p| p.len()),
            Ok(3)
        );
        assert_eq!(prompt(serde_json::json!([7, 8])).map(|p| p.len()), Ok(1));
    }

    /// The first element picks the shape; the element that breaks it names
    /// the refusal, and a negative or oversized id is no token id.
    #[test]
    fn a_prompt_of_mixed_or_invalid_shape_is_refused_by_its_element() {
        for (value, want) in [
            (serde_json::json!(["a", 1]), "expected a string"),
            (serde_json::json!([1, "a"]), "expected u32"),
            (serde_json::json!([[1], "a"]), "expected a sequence"),
            (serde_json::json!([[1], 2]), "expected a sequence"),
            (serde_json::json!([-1]), "expected a token id"),
            (serde_json::json!([1, -1]), "expected u32"),
            (serde_json::json!([4294967296u64]), "expected a token id"),
            (serde_json::json!([1.5]), "expected a string, a token id"),
            (serde_json::json!(7), "expected a string, an array"),
        ] {
            let error = prompt(value.clone()).expect_err("prompt must be refused");
            assert!(error.contains(want), "{value}: {error}");
        }
    }

    #[test]
    fn an_empty_prompt_array_is_refused_by_validation() {
        for (value, message) in [
            (serde_json::json!([]), "prompt array cannot be empty"),
            (
                serde_json::json!([[1], []]),
                "a token id prompt cannot be empty",
            ),
            (serde_json::json!([[]]), "a token id prompt cannot be empty"),
        ] {
            let request = req(serde_json::json!({"prompt": value}));
            let error = request
                .validate()
                .expect_err("empty prompt must be refused");
            assert!(error.to_string().contains(message), "{value}: {error}");
        }
        assert!(req(serde_json::json!({"prompt": [1, 2]}))
            .validate()
            .is_ok());
    }

    /// A batch holds at most `MAX_BATCH_PROMPTS` prompts, as texts or as token
    /// id arrays; one prompt of token ids is no batch, whatever its length.
    #[test]
    fn a_batch_of_prompts_is_bounded_in_count() {
        let bound = MAX_BATCH_PROMPTS;
        for prompt in [
            serde_json::json!(vec!["a"; bound]),
            serde_json::json!(vec![vec![1]; bound]),
            serde_json::json!(vec![1; bound + 1]),
        ] {
            assert!(req(serde_json::json!({"prompt": prompt}))
                .validate()
                .is_ok());
        }
        for prompt in [
            serde_json::json!(vec!["a"; bound + 1]),
            serde_json::json!(vec![vec![1]; bound + 1]),
        ] {
            let error = req(serde_json::json!({"prompt": prompt}))
                .validate()
                .expect_err("a batch past the bound must be refused");
            assert!(
                error.to_string().contains(
                    "Invalid 'prompt': array too long. Expected an array with maximum length \
                     2048, but got an array with length 2049 instead."
                ),
                "{error}"
            );
        }
    }

    /// A prompt of ids routes on their decimal rendering, as `/generate`'s
    /// `input_ids` do; a batch of them on every id in order.
    #[test]
    fn a_token_prompt_routes_on_its_ids() {
        assert_eq!(
            req(serde_json::json!({"prompt": [11, 22, 33, 44]})).extract_text_for_routing(),
            "11 22 33 44"
        );
        assert_eq!(
            req(serde_json::json!({"prompt": [[11, 22], [33]]})).extract_text_for_routing(),
            "11 22 33"
        );
    }

    /// `n` is the number of choices per prompt; absent and zero both mean one.
    #[test]
    fn a_completion_request_asks_for_at_least_one_choice() {
        assert_eq!(req(serde_json::json!({})).choices(), 1);
        assert_eq!(req(serde_json::json!({"n": 0})).choices(), 1);
        assert_eq!(req(serde_json::json!({"n": 2})).choices(), 2);
    }

    #[test]
    fn completion_prompt_caps_forged_size_hint_and_grows_by_powers_of_two() {
        use serde::de::value::{Error as ValError, StrDeserializer, U64Deserializer};

        struct ForgedSeq<I> {
            items: I,
        }

        impl<'de, I: Iterator<Item = &'static str>> SeqAccess<'de> for ForgedSeq<I> {
            type Error = ValError;
            fn size_hint(&self) -> Option<usize> {
                Some(usize::MAX)
            }
            fn next_element_seed<T: de::DeserializeSeed<'de>>(
                &mut self,
                seed: T,
            ) -> Result<Option<T::Value>, Self::Error> {
                match self.items.next() {
                    Some(s) => seed.deserialize(StrDeserializer::new(s)).map(Some),
                    None => Ok(None),
                }
            }
        }

        struct ForgedIdSeq<I> {
            items: I,
        }

        impl<'de, I: Iterator<Item = u64>> SeqAccess<'de> for ForgedIdSeq<I> {
            type Error = ValError;
            fn size_hint(&self) -> Option<usize> {
                Some(usize::MAX)
            }
            fn next_element_seed<T: de::DeserializeSeed<'de>>(
                &mut self,
                seed: T,
            ) -> Result<Option<T::Value>, Self::Error> {
                match self.items.next() {
                    Some(v) => seed.deserialize(U64Deserializer::new(v)).map(Some),
                    None => Ok(None),
                }
            }
        }

        struct ForgedBatchSeq {
            remaining: usize,
        }

        struct ForgedInnerSeqDeserializer;

        impl<'de> Deserializer<'de> for ForgedInnerSeqDeserializer {
            type Error = ValError;
            fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
                visitor.visit_seq(ForgedIdSeq {
                    items: [11u64, 22].into_iter(),
                })
            }
            serde::forward_to_deserialize_any! {
                bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
                bytes byte_buf option unit unit_struct newtype_struct seq tuple
                tuple_struct map struct enum identifier ignored_any
            }
        }

        impl<'de> SeqAccess<'de> for ForgedBatchSeq {
            type Error = ValError;
            fn size_hint(&self) -> Option<usize> {
                Some(usize::MAX)
            }
            fn next_element_seed<T: de::DeserializeSeed<'de>>(
                &mut self,
                seed: T,
            ) -> Result<Option<T::Value>, Self::Error> {
                if self.remaining == 0 {
                    return Ok(None);
                }
                self.remaining -= 1;
                seed.deserialize(ForgedInnerSeqDeserializer).map(Some)
            }
        }

        let texts = read_completion_prompt_seq(ForgedSeq {
            items: ["a", "b"].into_iter(),
        })
        .expect("forged texts size_hint must be capped");
        let CompletionPrompt::Texts(v) = texts else {
            panic!("expected Texts");
        };
        assert_eq!(v, vec!["a", "b"]);
        assert_eq!(v.capacity(), 128);
        assert!(v.capacity() * size_of::<String>() <= 4096);

        let ids = read_completion_prompt_seq(ForgedIdSeq {
            items: [1u64, 2, 3].into_iter(),
        })
        .expect("forged token ids size_hint must be capped");
        let CompletionPrompt::TokenIds(v) = ids else {
            panic!("expected TokenIds");
        };
        assert_eq!(v, vec![1, 2, 3]);
        assert_eq!(v.capacity(), 1024);
        assert!(v.capacity() * size_of::<u32>() <= 4096);

        let batches = read_completion_prompt_seq(ForgedBatchSeq { remaining: 2 })
            .expect("forged batches size_hint must be capped");
        let CompletionPrompt::TokenIdBatches(v) = batches else {
            panic!("expected TokenIdBatches");
        };
        assert_eq!(v, vec![vec![11, 22], vec![11, 22]]);
        assert_eq!(v.capacity(), 128);
        assert_eq!(v[0].capacity(), 1024);
        assert_eq!(v[1].capacity(), 1024);

        for len in [1usize, 16, 128, 129, 256] {
            let val = serde_json::json!(vec!["x"; len]);
            let CompletionPrompt::Texts(parsed) = serde_json::from_value(val).unwrap() else {
                panic!("expected Texts");
            };
            let want_cap = if len <= 128 {
                len
            } else {
                len.next_power_of_two()
            };
            assert_eq!(parsed.capacity(), want_cap, "texts len={len}");
        }
    }

    #[test]
    fn completion_validate_preserves_nan_boundaries_and_multi_error_collection() {
        let mut nan_ok = req(serde_json::json!({}));
        nan_ok.temperature = Some(f32::NAN);
        nan_ok.frequency_penalty = Some(f32::NAN);
        nan_ok.presence_penalty = Some(f32::NAN);
        nan_ok.min_p = Some(f32::NAN);
        nan_ok.repetition_penalty = Some(f32::NAN);
        assert!(nan_ok.validate().is_ok());

        let mut nan_top_p = req(serde_json::json!({}));
        nan_top_p.top_p = Some(f32::NAN);
        let errs = nan_top_p.validate().expect_err("NaN top_p must fail");
        assert_eq!(
            errs.field_errors()["top_p"][0].code,
            "decimal_below_min_value"
        );

        let multi = req(serde_json::json!({
            "prompt": [],
            "best_of": 21,
            "frequency_penalty": -2.5,
            "logprobs": 21,
            "n": 0,
            "presence_penalty": 2.5,
            "temperature": 2.5,
            "top_p": 0.0,
            "top_k": 0,
            "min_p": 1.5,
            "repetition_penalty": -0.1
        }));
        let errs = multi.validate().expect_err("multi-error request must fail");
        let fields = errs.field_errors();
        for key in [
            "prompt",
            "best_of",
            "frequency_penalty",
            "logprobs",
            "n",
            "presence_penalty",
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "repetition_penalty",
        ] {
            assert!(fields.contains_key(key), "missing error for {key}");
        }
        assert!(!fields.contains_key("__all__"));

        for (extra, code) in [
            (
                serde_json::json!({"stream_options": {"include_usage": true}}),
                "stream_options_requires_stream",
            ),
            (
                serde_json::json!({"min_tokens": 10, "max_tokens": 5}),
                "min_tokens_exceeds_max",
            ),
            (
                serde_json::json!({"regex": "a", "ebnf": "b"}),
                "multiple_constraints",
            ),
            (
                serde_json::json!({"best_of": 1, "n": 2}),
                "best_of_less_than_n",
            ),
            (
                serde_json::json!({"stream": true, "best_of": 2}),
                "best_of_not_supported_with_stream",
            ),
        ] {
            let errs = req(extra.clone()).validate().expect_err("cross must fail");
            assert_eq!(errs.field_errors()["__all__"][0].code, code, "{extra}");
        }

        let mut bias16: HashMap<String, f32> = (0..16).map(|i| (i.to_string(), 1.0)).collect();
        let mut r16 = req(serde_json::json!({}));
        r16.logit_bias = Some(bias16.clone());
        assert!(r16.validate().is_ok());

        bias16.insert("16".into(), f32::NAN);
        r16.logit_bias = Some(bias16.clone());
        assert!(r16.validate().is_ok());

        bias16.insert("05".into(), 2.0);
        r16.logit_bias = Some(bias16);
        let dup17 = r16.validate().expect_err("duplicate token id at len 18");
        assert_eq!(
            dup17.field_errors()["logit_bias"][0].code,
            "logit_bias_duplicate_key"
        );

        let max_stop = "x".repeat(MAX_STOP_SEQUENCE_BYTES);
        assert!(req(serde_json::json!({"stop": max_stop}))
            .validate()
            .is_ok());
        let long_stop = "x".repeat(MAX_STOP_SEQUENCE_BYTES + 1);
        assert_eq!(
            req(serde_json::json!({"stop": long_stop}))
                .validate()
                .expect_err("oversized stop")
                .field_errors()["stop"][0]
                .code,
            "stop_sequence_too_long"
        );
        assert!(req(serde_json::json!({"stop": ["a", "b", "c", "d"]}))
            .validate()
            .is_ok());
        assert_eq!(
            req(serde_json::json!({"stop": ["a", "b", "c", "d", "e"]}))
                .validate()
                .expect_err("5 stops")
                .field_errors()["stop"][0]
                .code,
            "array_above_max_length"
        );
        assert!(req(serde_json::json!({"stop": ""})).validate().is_err());
    }
}
