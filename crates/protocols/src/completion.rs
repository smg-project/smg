use std::{borrow::Cow, collections::HashMap};

use serde::{
    de::{self, value::SeqAccessDeserializer, SeqAccess, Visitor},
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

macro_rules! completion_request_fields {
    (@read plain, $map:expr) => { $map.next_value() };
    (@read null_false, $map:expr) => { $map.next_value_seed(NullBoolSeed(false)) };
    (@read null_true, $map:expr) => { $map.next_value_seed(NullBoolSeed(true)) };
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
        fn empty_completion_request() -> CompletionRequest {
            CompletionRequest {
                model: String::new(),
                prompt: CompletionPrompt::Text(String::new()),
                $( $field: completion_request_fields!(@init $kind), )*
                other: Map::new(),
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

#[cold]
#[inline(never)]
fn store_unknown_completion_key(slot: &mut Option<String>, key: &str) {
    *slot = Some(key.to_owned());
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
        store_unknown_completion_key(self.0, value);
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

#[inline(always)]
fn read_completion_map<'de, A: de::MapAccess<'de>>(
    map: &mut A,
    req: &mut CompletionRequest,
) -> Result<(), A::Error> {
    let mut seen: u64 = 0;
    let mut unknown_key: Option<String> = None;
    while let Some(field) = map.next_key_seed(CompletionRequestKeySeed(&mut unknown_key))? {
        let Some(known) = field else {
            insert_unknown_completion_field(&mut req.other, &mut unknown_key, map)?;
            continue;
        };
        let bit = 1u64 << (known as u8);
        if seen & bit != 0 {
            return Err(de::Error::duplicate_field(known.name()));
        }
        seen |= bit;
        match known {
            CompletionRequestField::Model => write_fresh_field(&mut req.model, map.next_value()?),
            CompletionRequestField::Prompt => write_fresh_field(&mut req.prompt, map.next_value()?),
            CompletionRequestField::MaxTokens => {
                write_fresh_field(&mut req.max_tokens, map.next_value()?);
            }
            CompletionRequestField::Temperature => {
                write_fresh_field(&mut req.temperature, map.next_value()?);
            }
            optional => {
                seen = finish_completion_optional(optional, map, req, seen)?;
                break;
            }
        }
    }
    if seen & (1u64 << (CompletionRequestField::Model as u8)) == 0 {
        return Err(de::Error::missing_field("model"));
    }
    if seen & (1u64 << (CompletionRequestField::Prompt as u8)) == 0 {
        return Err(de::Error::missing_field("prompt"));
    }
    Ok(())
}

struct CompletionRequestVisitor;

impl<'de> Visitor<'de> for CompletionRequestVisitor {
    type Value = CompletionRequest;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("struct CompletionRequest")
    }

    #[inline(never)]
    fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut out: Result<CompletionRequest, A::Error> = Ok(empty_completion_request());
        if let Ok(req) = &mut out {
            if let Err(err) = read_completion_map(&mut map, req) {
                out = Err(err);
            }
        }
        out
    }
}

impl<'de> Deserialize<'de> for CompletionRequest {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_map(CompletionRequestVisitor)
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

impl Validate for CompletionRequest {
    fn validate(&self) -> Result<(), ValidationErrors> {
        let mut e = LazyErrors(None);
        e.c("prompt", Some(&self.prompt), validate_completion_prompt);
        e.r("best_of", self.best_of, 0, 20);
        e.r("frequency_penalty", self.frequency_penalty, -2.0, 2.0);
        e.c("logit_bias", self.logit_bias.as_ref(), validate_logit_bias);
        e.r("logprobs", self.logprobs, 0, 20);
        e.r("n", self.n, 1, 128);
        e.r("presence_penalty", self.presence_penalty, -2.0, 2.0);
        e.c("stop", self.stop.as_ref(), validate_stop);
        e.r("temperature", self.temperature, 0.0, 2.0);
        e.c("top_p", self.top_p.as_ref(), |&v| validate_top_p_value(v));
        e.c("top_k", self.top_k.as_ref(), |&v| validate_top_k_value(v));
        e.r("min_p", self.min_p, 0.0, 1.0);
        e.r("repetition_penalty", self.repetition_penalty, 0.0, 2.0);
        if let Some(errors) = e.0 {
            return Err(errors);
        }
        validate_completion_cross_parameters(self).map_err(schema_error)
    }
}

impl<'v_a> ValidateArgs<'v_a> for CompletionRequest {
    type Args = ();
    #[inline]
    fn validate_with_args(&self, (): Self::Args) -> Result<(), ValidationErrors> {
        <Self as Validate>::validate(self)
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
    fn rid(&self) -> Option<&str> {
        self.rid.as_deref()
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

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(FirstPromptItem::Text(v.to_owned()))
            }

            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(FirstPromptItem::Text(v))
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
                u32::try_from(v)
                    .map(FirstPromptItem::Id)
                    .map_err(|_| E::invalid_value(de::Unexpected::Unsigned(v), &"a token id"))
            }

            fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
                u32::try_from(v)
                    .map(FirstPromptItem::Id)
                    .map_err(|_| E::invalid_value(de::Unexpected::Signed(v), &"a token id"))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
                Deserialize::deserialize(SeqAccessDeserializer::new(seq)).map(FirstPromptItem::Ids)
            }
        }

        deserializer.deserialize_any(FirstPromptItemVisitor)
    }
}

impl<'de> Deserialize<'de> for CompletionPrompt {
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

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(CompletionPrompt::Text(v.to_owned()))
            }

            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(CompletionPrompt::Text(v))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                // An empty array parses; validation refuses it by name.
                let Some(first) = seq.next_element::<FirstPromptItem>()? else {
                    return Ok(CompletionPrompt::Texts(Vec::new()));
                };
                let capacity = seq.size_hint().unwrap_or(0).saturating_add(1);
                match first {
                    FirstPromptItem::Text(text) => {
                        let mut texts = Vec::with_capacity(capacity);
                        texts.push(text);
                        while let Some(text) = seq.next_element()? {
                            texts.push(text);
                        }
                        Ok(CompletionPrompt::Texts(texts))
                    }
                    FirstPromptItem::Id(id) => {
                        let mut ids = Vec::with_capacity(capacity);
                        ids.push(id);
                        while let Some(id) = seq.next_element()? {
                            ids.push(id);
                        }
                        Ok(CompletionPrompt::TokenIds(ids))
                    }
                    FirstPromptItem::Ids(head) => {
                        let mut batches = Vec::with_capacity(capacity);
                        batches.push(head);
                        while let Some(ids) = seq.next_element()? {
                            batches.push(ids);
                        }
                        Ok(CompletionPrompt::TokenIdBatches(batches))
                    }
                }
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
        if usage.is_some() {
            s.serialize_field("usage", usage)?;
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
        if usage.is_some() {
            s.serialize_field("usage", usage)?;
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
}
