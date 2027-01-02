//! OpenAI Decisions API request and response types for `/v1/decisions`.
//!
//! Questions share the same input and answers retain question order. Native
//! backend extensions are preserved on every request object.
//!
//! Reference: <https://developers.openai.com/api/reference/resources/decisions/methods/create>

use std::fmt;

use serde::{de, ser::SerializeStruct, Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};
use validator::{Validate, ValidationError, ValidationErrors};

use crate::{
    common::{
        insert_other, invalid, read_direct, read_once, req_field, validate_batch_len, DirectSeq,
        FastUnion, GenerationRequest, TaggedFields, MAX_BATCH_PROMPTS,
    },
    kind_read::KEY as Key,
    routing_marker::{
        fnv1a, fold_url, push_marker, FNV_OFFSET, PART_DIGEST_BYTES, PART_MARKERS_A_REQUEST,
        PART_MARKER_WIDTH,
    },
    validated::Normalizable,
};

/// A non-streaming request to classify or score shared text/image evidence.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
pub struct DecisionsRequest {
    pub model: String,
    pub input: DecisionInput,
    pub questions: Vec<DecisionQuestion>,
    pub safety_identifier: Option<String>,
    #[serde(flatten)]
    pub other: Map<String, Value>,
}

impl<'de> Deserialize<'de> for DecisionsRequest {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> de::Visitor<'de> for V {
            type Value = DecisionsRequest;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("struct DecisionsRequest")
            }
            fn visit_map<A: de::MapAccess<'de>>(self, mut m: A) -> Result<Self::Value, A::Error> {
                let (mut model, mut input, mut qs) = (None, None, None);
                let (mut sid, mut other) = (None::<Option<String>>, Map::new());
                while let Some(key) = m.next_key_seed(Key)? {
                    let inp = FastUnion(DecisionInput::Text, DecisionInput::Messages, None);
                    let qs_seed = DirectSeq::<QFields>::default();
                    match key.as_ref() {
                        "model" => read_once(&mut model, "model", &mut m)?,
                        "input" => read_direct(&mut input, "input", &mut m, inp)?,
                        "questions" => read_direct(&mut qs, "questions", &mut m, qs_seed)?,
                        "safety_identifier" => read_once(&mut sid, "safety_identifier", &mut m)?,
                        _ => insert_other(&mut other, key, &mut m)?,
                    }
                }
                Ok(DecisionsRequest {
                    model: req_field(model, "model")?,
                    input: req_field(input, "input")?,
                    questions: req_field(qs, "questions")?,
                    safety_identifier: sid.flatten(),
                    other,
                })
            }
        }
        d.deserialize_map(V)
    }
}

impl Normalizable for DecisionsRequest {}

impl GenerationRequest for DecisionsRequest {
    fn is_stream(&self) -> bool {
        false
    }

    fn get_model(&self) -> Option<&str> {
        Some(&self.model)
    }

    fn extract_text_for_routing(&self) -> String {
        self.input.text()
    }

    fn routing_text(&self) -> String {
        self.input.routing_text()
    }
}

/// Evidence supplied as plain text or user messages.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum DecisionInput {
    Text(String),
    Messages(Vec<DecisionInputMessage>),
}

impl DecisionInput {
    /// Text in evidence order, excluding image data.
    pub fn text(&self) -> String {
        match self {
            Self::Text(text) => text.clone(),
            Self::Messages(messages) => join_messages(messages, false),
        }
    }

    fn routing_text(&self) -> String {
        match self {
            Self::Text(text) => text.clone(),
            Self::Messages(messages) => join_messages(messages, true),
        }
    }
}

enum EvidencePiece<'a> {
    Text(&'a str),
    Image(&'a str),
}

fn for_each_evidence<'a>(
    messages: &'a [DecisionInputMessage],
    mut visit: impl FnMut(EvidencePiece<'a>),
) {
    for message in messages {
        match &message.content {
            DecisionInputContent::Text(content) => visit(EvidencePiece::Text(content)),
            DecisionInputContent::Parts(parts) => {
                for part in parts {
                    match part {
                        DecisionInputPart::InputText { text, .. } => {
                            visit(EvidencePiece::Text(text));
                        }
                        DecisionInputPart::InputImage { image_url, .. } => {
                            visit(EvidencePiece::Image(image_url));
                        }
                    }
                }
            }
        }
    }
}

fn join_messages(messages: &[DecisionInputMessage], mark_images: bool) -> String {
    // Sized before a byte is copied; a lone text piece is its own copy.
    let mut len = 0_usize;
    let mut first = "";
    let mut markers = 0_usize;
    for_each_evidence(messages, |piece| match piece {
        EvidencePiece::Text(content) if !content.is_empty() => {
            if len == 0 {
                first = content;
            }
            len += content.len() + usize::from(len != 0);
        }
        EvidencePiece::Image(_) if mark_images && markers < PART_MARKERS_A_REQUEST => {
            markers += 1;
            len += PART_MARKER_WIDTH + usize::from(len != 0);
        }
        EvidencePiece::Text(_) | EvidencePiece::Image(_) => {}
    });
    if markers == 0 && len == first.len() {
        return first.to_owned();
    }
    let mut buffer = String::with_capacity(len);
    let mut emitted = 0_usize;
    for_each_evidence(messages, |piece| match piece {
        EvidencePiece::Text(content) => append_text(&mut buffer, content),
        EvidencePiece::Image(image_url) if mark_images && emitted < PART_MARKERS_A_REQUEST => {
            emitted += 1;
            push_image_marker(&mut buffer, image_url);
        }
        EvidencePiece::Image(_) => {}
    });
    buffer
}

/// Hashes at most 1,024 sampled bytes of the URL string (omitting known presigned query
/// parameters on HTTP(S) URLs), not the image content.
// Out of line so pure-text requests stay on the `extract_text_for_routing` path.
#[cold]
fn push_image_marker(buffer: &mut String, image_url: &str) {
    let mut budget = PART_DIGEST_BYTES;
    let digest = fold_url(fnv1a(FNV_OFFSET, b"input_image"), image_url, &mut budget);
    push_marker(buffer, digest);
}

fn append_text(buffer: &mut String, text: &str) {
    if !text.is_empty() {
        if !buffer.is_empty() {
            buffer.push(' ');
        }
        buffer.push_str(text);
    }
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DecisionInputMessage {
    pub role: DecisionInputRole,
    #[serde(default, deserialize_with = "deserialize_optional_non_null")]
    #[schemars(with = "DecisionMessageType")]
    pub r#type: Option<DecisionMessageType>,
    pub content: DecisionInputContent,
    #[serde(flatten)]
    pub other: Map<String, Value>,
}

/// Decisions only accepts user messages.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DecisionInputRole {
    User,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DecisionMessageType {
    Message,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum DecisionInputContent {
    Text(String),
    Parts(Vec<DecisionInputPart>),
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DecisionInputPart {
    InputText {
        text: String,
        #[serde(flatten)]
        other: Map<String, Value>,
    },
    InputImage {
        /// Inline base64 image data URL. External URLs and file IDs are unsupported.
        image_url: String,
        detail: Option<DecisionImageDetail>,
        #[serde(flatten)]
        other: Map<String, Value>,
    },
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DecisionImageDetail {
    Low,
    High,
    Auto,
    Original,
}

/// Typed choice values: boolean `true` differs from the string `"true"`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum DecisionValue {
    String(String),
    Boolean(bool),
}

impl Serialize for DecisionValue {
    #[inline]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::String(value) => serializer.serialize_str(value),
            Self::Boolean(value) => serializer.serialize_bool(*value),
        }
    }
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DecisionQuestion {
    Predicate {
        instructions: String,
        #[serde(default, deserialize_with = "deserialize_optional_non_null")]
        #[schemars(with = "String")]
        name: Option<String>,
        #[serde(flatten)]
        other: Map<String, Value>,
    },
    Choice {
        instructions: String,
        #[serde(default, deserialize_with = "deserialize_optional_non_null")]
        #[schemars(with = "String")]
        name: Option<String>,
        choices: Vec<DecisionChoice>,
        #[serde(flatten)]
        other: Map<String, Value>,
    },
    Score {
        instructions: String,
        #[serde(default, deserialize_with = "deserialize_optional_non_null")]
        #[schemars(with = "String")]
        name: Option<String>,
        levels: Vec<DecisionScoreLevel>,
        #[serde(flatten)]
        other: Map<String, Value>,
    },
}

#[derive(Default)]
struct QFields {
    instructions: Option<String>,
    name: Option<String>,
    choices: Option<Vec<DecisionChoice>>,
    levels: Option<Vec<DecisionScoreLevel>>,
    other: Map<String, Value>,
}

impl TaggedFields for QFields {
    type Output = DecisionQuestion;
    const VARIANTS: &'static [&'static str] = &["predicate", "choice", "score"];

    fn should_defer(key: &str, d: bool) -> bool {
        matches!(key, "choices" | "levels") || (d && !matches!(key, "instructions" | "name"))
    }

    fn apply<'de, A: de::MapAccess<'de>>(
        &mut self,
        kind: Option<usize>,
        key: std::borrow::Cow<'de, str>,
        map: &mut A,
    ) -> Result<(), A::Error> {
        match (kind, key.as_ref()) {
            (_, "instructions") => read_once(&mut self.instructions, "instructions", map)?,
            (_, "name") => read_once(&mut self.name, "name", map)?,
            (Some(1), "choices") => read_once(&mut self.choices, "choices", map)?,
            (Some(2), "levels") => read_once(&mut self.levels, "levels", map)?,
            _ => insert_other(&mut self.other, key, map)?,
        }
        Ok(())
    }

    #[inline]
    fn finish<E: de::Error>(self, kind: usize) -> Result<DecisionQuestion, E> {
        use DecisionQuestion::{Choice, Predicate, Score};
        let instructions = req_field(self.instructions, "instructions")?;
        let (name, other) = (self.name, self.other);
        Ok(match kind {
            0 => Predicate {
                instructions,
                name,
                other,
            },
            1 => Choice {
                instructions,
                name,
                choices: req_field(self.choices, "choices")?,
                other,
            },
            _ => Score {
                instructions,
                name,
                levels: req_field(self.levels, "levels")?,
                other,
            },
        })
    }
}

impl DecisionQuestion {
    pub fn name(&self) -> Option<&str> {
        match self {
            Self::Predicate { name, .. } | Self::Choice { name, .. } | Self::Score { name, .. } => {
                name.as_deref()
            }
        }
    }

    pub fn instructions(&self) -> &str {
        match self {
            Self::Predicate { instructions, .. }
            | Self::Choice { instructions, .. }
            | Self::Score { instructions, .. } => instructions,
        }
    }
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DecisionChoice {
    pub value: DecisionValue,
    #[serde(default, deserialize_with = "deserialize_optional_non_null")]
    #[schemars(with = "String")]
    pub description: Option<String>,
    #[serde(flatten)]
    pub other: Map<String, Value>,
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DecisionScoreLevel {
    pub label: String,
    #[serde(default, deserialize_with = "deserialize_optional_non_null")]
    #[schemars(with = "String")]
    pub description: Option<String>,
    #[serde(flatten)]
    pub other: Map<String, Value>,
}

// Optional non-null fields must reject explicit null while accepting omission.
fn deserialize_optional_non_null<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    T::deserialize(deserializer).map(Some)
}

const MAX_MODEL_CHARS: usize = 1_048_576;
const MAX_SAFETY_IDENTIFIER_CHARS: usize = 128;
const MAX_INPUT_TEXT_CHARS: usize = 10_485_760;
const MAX_IMAGE_URL_CHARS: usize = 1_073_741_824;
const MAX_IMAGES_PER_REQUEST: usize = 128;

impl Validate for DecisionsRequest {
    #[inline]
    fn validate(&self) -> Result<(), ValidationErrors> {
        let mut errors = None;
        if !is_length_ok(&self.model, MAX_MODEL_CHARS) {
            record_length_error(&mut errors, "model", MAX_MODEL_CHARS);
        }
        if let Some(identifier) = &self.safety_identifier {
            if !is_length_ok(identifier, MAX_SAFETY_IDENTIFIER_CHARS) {
                record_length_error(
                    &mut errors,
                    "safety_identifier",
                    MAX_SAFETY_IDENTIFIER_CHARS,
                );
            }
        }
        validate_input(&self.input, &mut errors);
        validate_questions(&self.questions, &mut errors);
        match errors {
            None => Ok(()),
            Some(errors) => Err(errors),
        }
    }
}

#[cold]
#[inline(never)]
fn record_error(
    errors: &mut Option<ValidationErrors>,
    field: &'static str,
    error: ValidationError,
) {
    errors
        .get_or_insert_with(ValidationErrors::new)
        .add(field, error);
}

#[cold]
#[inline(never)]
fn record_length_error(errors: &mut Option<ValidationErrors>, field: &'static str, max: usize) {
    record_error(
        errors,
        field,
        invalid("length", format!("must be at most {max} characters")),
    );
}

#[cold]
#[inline(never)]
fn record_batch_len_error(errors: &mut Option<ValidationErrors>, len: usize) {
    if let Err(error) = validate_batch_len("questions", len) {
        record_error(errors, "questions", error);
    }
}

#[cold]
#[inline(never)]
fn is_length_ok_slow(value: &str, max: usize) -> bool {
    value.chars().take(max + 1).count() <= max
}

#[inline(always)]
fn is_length_ok(value: &str, max: usize) -> bool {
    value.len() <= max || is_length_ok_slow(value, max)
}

#[inline]
fn validate_input(input: &DecisionInput, errors: &mut Option<ValidationErrors>) {
    match input {
        DecisionInput::Text(text) => {
            if !is_length_ok(text, MAX_INPUT_TEXT_CHARS) {
                record_length_error(errors, "input", MAX_INPUT_TEXT_CHARS);
            }
        }
        DecisionInput::Messages(messages) => validate_input_messages(messages, errors),
    }
}

#[inline(never)]
fn validate_input_messages(
    messages: &[DecisionInputMessage],
    errors: &mut Option<ValidationErrors>,
) {
    let mut image_count = 0;
    for message in messages {
        if let DecisionInputContent::Text(text) = &message.content {
            if !is_length_ok(text, MAX_INPUT_TEXT_CHARS) {
                record_length_error(errors, "input", MAX_INPUT_TEXT_CHARS);
                return;
            }
        } else if let DecisionInputContent::Parts(parts) = &message.content {
            for part in parts {
                match part {
                    DecisionInputPart::InputText { text, .. } => {
                        if !is_length_ok(text, MAX_INPUT_TEXT_CHARS) {
                            record_length_error(errors, "input", MAX_INPUT_TEXT_CHARS);
                            return;
                        }
                    }
                    DecisionInputPart::InputImage { image_url, .. } => {
                        image_count += 1;
                        if image_count > MAX_IMAGES_PER_REQUEST {
                            record_error(
                                errors,
                                "input",
                                invalid(
                                    "too_many_images",
                                    "at most 128 images are allowed per request",
                                ),
                            );
                            return;
                        }
                        if !is_length_ok(image_url, MAX_IMAGE_URL_CHARS) {
                            record_length_error(errors, "input", MAX_IMAGE_URL_CHARS);
                            return;
                        }
                        let valid = image_url.split_once(',').is_some_and(|(header, data)| {
                            !data.is_empty()
                                && header.strip_prefix("data:image/").is_some_and(|format| {
                                    format
                                        .strip_suffix(";base64")
                                        .is_some_and(|media_type| !media_type.is_empty())
                                })
                        });
                        if !valid {
                            record_error(
                                errors,
                                "input",
                                invalid(
                                    "invalid_image_url",
                                    "images must be inline base64 image data URLs",
                                ),
                            );
                            return;
                        }
                    }
                }
            }
        }
    }
}

/// Each question is scored as a prompt of its own, so the questions of one
/// request are held to the bound of a batch of prompts.
#[inline]
fn validate_questions(questions: &[DecisionQuestion], errors: &mut Option<ValidationErrors>) {
    if questions.len() > MAX_BATCH_PROMPTS {
        record_batch_len_error(errors, questions.len());
        return;
    }
    for question in questions {
        if !is_length_ok(question.instructions(), MAX_MODEL_CHARS)
            || question
                .name()
                .is_some_and(|name| !is_length_ok(name, MAX_MODEL_CHARS))
        {
            record_length_error(errors, "questions", MAX_MODEL_CHARS);
            return;
        }
        match question {
            DecisionQuestion::Predicate { .. } => {}
            DecisionQuestion::Choice { choices, .. } => {
                for choice in choices {
                    if choice
                        .description
                        .as_deref()
                        .is_some_and(|d| !is_length_ok(d, MAX_MODEL_CHARS))
                    {
                        record_length_error(errors, "questions", MAX_MODEL_CHARS);
                        return;
                    }
                }
            }
            DecisionQuestion::Score { levels, .. } => {
                for level in levels {
                    if !is_length_ok(&level.label, MAX_MODEL_CHARS)
                        || level
                            .description
                            .as_deref()
                            .is_some_and(|d| !is_length_ok(d, MAX_MODEL_CHARS))
                    {
                        record_length_error(errors, "questions", MAX_MODEL_CHARS);
                        return;
                    }
                }
            }
        }
    }
}

/// Ordered answers and usage returned by the Decisions endpoint.
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
pub struct DecisionResponse {
    pub model: String,
    pub answers: Vec<DecisionAnswer>,
    pub usage: DecisionUsage,
}

/// An answer's name is always serialized, including `null` for unnamed questions.
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DecisionAnswer {
    Predicate {
        #[serde(deserialize_with = "Option::deserialize")]
        #[schemars(schema_with = "nullable_name_schema")]
        name: Option<String>,
        probability: f64,
    },
    Choice {
        #[serde(deserialize_with = "Option::deserialize")]
        #[schemars(schema_with = "nullable_name_schema")]
        name: Option<String>,
        choice: DecisionValue,
        confidence: f64,
        probabilities: Vec<DecisionChoiceProbability>,
    },
    Score {
        #[serde(deserialize_with = "Option::deserialize")]
        #[schemars(schema_with = "nullable_name_schema")]
        name: Option<String>,
        score: f64,
        confidence: f64,
        probabilities: Vec<DecisionScoreProbability>,
    },
    Refusal {
        #[serde(deserialize_with = "Option::deserialize")]
        #[schemars(schema_with = "nullable_name_schema")]
        name: Option<String>,
    },
}

// A custom field schema retains nullability without treating the field as optional.
fn nullable_name_schema(generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
    generator.subschema_for::<Option<String>>()
}

#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
pub struct DecisionChoiceProbability {
    pub value: DecisionValue,
    pub probability: f64,
}

#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
pub struct DecisionScoreProbability {
    pub value: i64,
    pub label: String,
    pub probability: f64,
}

/// Decisions usage includes cache writes, unlike the Responses usage schema.
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
pub struct DecisionUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub total_tokens: u64,
    pub input_tokens_details: DecisionInputTokensDetails,
    pub output_tokens_details: DecisionOutputTokensDetails,
}

#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
pub struct DecisionInputTokensDetails {
    pub cached_tokens: u64,
    pub cache_write_tokens: u64,
}

#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
pub struct DecisionOutputTokensDetails {
    pub reasoning_tokens: u64,
}

#[repr(transparent)]
struct SerSlot<'a, const SLOT: u8, T: ?Sized>(&'a T);

impl<const SLOT: u8, T: Serialize + ?Sized> Serialize for SerSlot<'_, SLOT, T> {
    #[inline(always)]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.serialize(serializer)
    }
}

impl Serialize for DecisionResponse {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Self {
            model,
            answers,
            usage,
        } = self;
        let mut state = serializer.serialize_struct("DecisionResponse", 3)?;
        state.serialize_field("model", &SerSlot::<0, str>(model.as_str()))?;
        state.serialize_field(
            "answers",
            &SerSlot::<1, [DecisionAnswer]>(answers.as_slice()),
        )?;
        state.serialize_field("usage", &SerSlot::<2, _>(usage))?;
        state.end()
    }
}

impl Serialize for DecisionAnswer {
    #[inline]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Predicate { name, probability } => {
                let mut state = serializer.serialize_struct("DecisionAnswer", 3)?;
                state.serialize_field("type", &SerSlot::<10, str>("predicate"))?;
                state.serialize_field("name", &SerSlot::<11, _>(name))?;
                state.serialize_field("probability", &SerSlot::<12, _>(probability))?;
                state.end()
            }
            Self::Choice {
                name,
                choice,
                confidence,
                probabilities,
            } => {
                let mut state = serializer.serialize_struct("DecisionAnswer", 5)?;
                state.serialize_field("type", &SerSlot::<13, str>("choice"))?;
                state.serialize_field("name", &SerSlot::<14, _>(name))?;
                state.serialize_field("choice", &SerSlot::<15, _>(choice))?;
                state.serialize_field("confidence", &SerSlot::<16, _>(confidence))?;
                state.serialize_field(
                    "probabilities",
                    &SerSlot::<17, [DecisionChoiceProbability]>(probabilities.as_slice()),
                )?;
                state.end()
            }
            Self::Score {
                name,
                score,
                confidence,
                probabilities,
            } => {
                let mut state = serializer.serialize_struct("DecisionAnswer", 5)?;
                state.serialize_field("type", &SerSlot::<18, str>("score"))?;
                state.serialize_field("name", &SerSlot::<19, _>(name))?;
                state.serialize_field("score", &SerSlot::<20, _>(score))?;
                state.serialize_field("confidence", &SerSlot::<21, _>(confidence))?;
                state.serialize_field(
                    "probabilities",
                    &SerSlot::<22, [DecisionScoreProbability]>(probabilities.as_slice()),
                )?;
                state.end()
            }
            Self::Refusal { name } => {
                let mut state = serializer.serialize_struct("DecisionAnswer", 2)?;
                state.serialize_field("type", &SerSlot::<23, str>("refusal"))?;
                state.serialize_field("name", &SerSlot::<24, _>(name))?;
                state.end()
            }
        }
    }
}

impl Serialize for DecisionChoiceProbability {
    #[inline]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Self { value, probability } = self;
        let mut state = serializer.serialize_struct("DecisionChoiceProbability", 2)?;
        state.serialize_field("value", &SerSlot::<30, _>(value))?;
        state.serialize_field("probability", &SerSlot::<31, _>(probability))?;
        state.end()
    }
}

impl Serialize for DecisionScoreProbability {
    #[inline]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Self {
            value,
            label,
            probability,
        } = self;
        let mut state = serializer.serialize_struct("DecisionScoreProbability", 3)?;
        state.serialize_field("value", &SerSlot::<32, _>(value))?;
        state.serialize_field("label", &SerSlot::<33, str>(label.as_str()))?;
        state.serialize_field("probability", &SerSlot::<34, _>(probability))?;
        state.end()
    }
}

impl Serialize for DecisionUsage {
    #[inline]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Self {
            input_tokens,
            output_tokens,
            total_tokens,
            input_tokens_details,
            output_tokens_details,
        } = self;
        let mut state = serializer.serialize_struct("DecisionUsage", 5)?;
        state.serialize_field("input_tokens", &SerSlot::<40, _>(input_tokens))?;
        state.serialize_field("output_tokens", &SerSlot::<41, _>(output_tokens))?;
        state.serialize_field("total_tokens", &SerSlot::<42, _>(total_tokens))?;
        state.serialize_field(
            "input_tokens_details",
            &SerSlot::<43, _>(input_tokens_details),
        )?;
        state.serialize_field(
            "output_tokens_details",
            &SerSlot::<44, _>(output_tokens_details),
        )?;
        state.end()
    }
}

impl Serialize for DecisionInputTokensDetails {
    #[inline]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Self {
            cached_tokens,
            cache_write_tokens,
        } = self;
        let mut state = serializer.serialize_struct("DecisionInputTokensDetails", 2)?;
        state.serialize_field("cached_tokens", &SerSlot::<45, _>(cached_tokens))?;
        state.serialize_field("cache_write_tokens", &SerSlot::<46, _>(cache_write_tokens))?;
        state.end()
    }
}

impl Serialize for DecisionOutputTokensDetails {
    #[inline]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Self { reasoning_tokens } = self;
        let mut state = serializer.serialize_struct("DecisionOutputTokensDetails", 1)?;
        state.serialize_field("reasoning_tokens", &SerSlot::<47, _>(reasoning_tokens))?;
        state.end()
    }
}

#[cfg(feature = "axum")]
pub(crate) mod fast_json {
    use std::{borrow::Cow, task::Poll};

    use axum::response::Response;

    use super::*;
    use crate::{
        common::TaggedValue,
        rerank::fast_json::{read_key_slow, unescape_json_str},
        validated::ValidatedJson,
    };

    pub(crate) type PollSlot<T> = Poll<Result<ValidatedJson<T>, Response>>;

    pub(crate) trait FastJson: Sized + Validate {
        fn wire_default() -> Self;
        fn try_deserialize(text: &str, req: &mut Self) -> Option<bool>;
    }

    #[inline(always)]
    pub(crate) fn try_parse_poll<R: FastJson>(
        text: &str,
        slot: &mut PollSlot<R>,
        skip: &mut bool,
    ) -> bool {
        if matches!(text.as_bytes().first(), Some(&b) if b == b'{' || b <= b' ') {
            *slot = Poll::Ready(Ok(ValidatedJson(R::wire_default())));
            if let Poll::Ready(Ok(ValidatedJson(data))) = slot {
                if let Some(skip_val) = R::try_deserialize(text, data) {
                    *skip = skip_val;
                    return true;
                }
            }
            *slot = Poll::Pending;
        }
        false
    }

    #[inline(always)]
    pub(crate) fn mark(seen: &mut u8, bit: u8) -> Option<()> {
        (*seen & bit == 0).then(|| *seen |= bit)
    }

    fn exceeds_depth(slice: &[u8], limit: usize) -> bool {
        let (mut d, mut s, mut e) = (0usize, false, false);
        slice.iter().filter(|&&b| (b | 0x20) == b'{').count() >= limit
            && slice.iter().any(|&b| {
                match (s, e, b) {
                    (true, true, _) => e = false,
                    (true, false, b'\\') => e = true,
                    (true, false, b'"') => s = false,
                    (false, _, b'"') => s = true,
                    (false, _, b'{' | b'[') if d + 1 >= limit => return true,
                    (false, _, b'{' | b'[') => d += 1,
                    (false, _, b'}' | b']') => d = d.saturating_sub(1),
                    _ => {}
                }
                false
            })
    }

    fn next_special(b: &[u8]) -> Option<usize> {
        b.iter().position(|&c| c == b'"' || c == b'\\' || c < 0x20)
    }

    #[cold]
    #[inline(never)]
    fn ws_slow(s: &str) -> &str {
        s.trim_start_matches([' ', '\t', '\n', '\r'])
    }

    #[cfg(target_endian = "little")]
    #[inline(always)]
    fn swar_mask(w: u64) -> u64 {
        let z = |v: u64| v.wrapping_sub(0x0101_0101_0101_0101) & !v & 0x8080_8080_8080_8080;
        let ctrl = w.wrapping_sub(0x2020_2020_2020_2020) & !w & 0x8080_8080_8080_8080;
        ctrl | z(w ^ 0x2222_2222_2222_2222) | z(w ^ 0x5C5C_5C5C_5C5C_5C5C)
    }

    #[inline(never)]
    fn scan_str_swar(bytes: &[u8]) -> Option<usize> {
        let mut off = 0usize;
        #[cfg(target_endian = "little")]
        for &c in bytes.as_chunks::<8>().0 {
            let m = swar_mask(u64::from_le_bytes(c));
            if m != 0 {
                off += (m.trailing_zeros() >> 3) as usize;
                return (*bytes.get(off)? == b'"').then_some(off);
            }
            off += 8;
        }
        let p = next_special(bytes.get(off..)?)?;
        (*bytes.get(off + p)? == b'"').then_some(off + p)
    }

    #[inline(always)]
    pub(crate) fn scan_plain(rest: &str) -> Option<(&str, &str)> {
        let b = rest.as_bytes();
        let mut off = 0usize;
        #[cfg(target_endian = "little")]
        for &c in b.as_chunks::<8>().0 {
            let m = swar_mask(u64::from_le_bytes(c));
            if m != 0 {
                off += (m.trailing_zeros() >> 3) as usize;
                if *b.get(off)? != b'"' {
                    return None;
                }
                let (v, tail) = rest.split_at_checked(off)?;
                return Some((v, tail.get(1..)?));
            }
            off += 8;
        }
        for &c in b.get(off..)? {
            if c == b'"' {
                let (v, tail) = rest.split_at_checked(off)?;
                return Some((v, tail.get(1..)?));
            }
            if c == b'\\' || c < 0x20 {
                return None;
            }
            off += 1;
        }
        None
    }

    pub(crate) struct Cursor<'a>(pub(crate) &'a str);

    impl<'a> Cursor<'a> {
        #[inline(always)]
        pub(crate) fn ws(&mut self) {
            if self.0.as_bytes().first().is_some_and(|&b| b <= b' ') {
                self.0 = ws_slow(self.0);
            }
        }

        #[inline(always)]
        pub(crate) fn sep(&mut self, b: u8) -> Option<()> {
            self.ws();
            self.0 = self.0.strip_prefix(b as char)?;
            self.ws();
            Some(())
        }

        #[inline(always)]
        pub(crate) fn open(&mut self, open: u8, close: u8) -> Option<bool> {
            self.sep(open)?;
            let r = self.0.strip_prefix(close as char);
            self.0 = r.unwrap_or(self.0);
            Some(r.is_none())
        }

        #[inline(always)]
        pub(crate) fn more(&mut self, close: u8) -> Option<bool> {
            self.ws();
            if let Some(r) = self.0.strip_prefix(',') {
                self.0 = r;
                self.ws();
                return Some(true);
            }
            self.0 = self.0.strip_prefix(close as char)?;
            Some(false)
        }

        #[inline(always)]
        pub(crate) fn str_slice(&mut self) -> Option<&'a str> {
            let rest = self.0.strip_prefix('"')?;
            let b = rest.as_bytes();
            let end = 'end: {
                #[cfg(target_endian = "little")]
                if let Some(&c) = b.first_chunk::<8>() {
                    let m = swar_mask(u64::from_le_bytes(c));
                    if m != 0 {
                        let p = (m.trailing_zeros() >> 3) as usize;
                        break 'end (*b.get(p)? == b'"').then_some(p)?;
                    }
                    break 'end 8 + scan_str_swar(b.get(8..)?)?;
                }
                scan_str_swar(b)?
            };
            let (v, tail) = rest.split_at_checked(end)?;
            self.0 = tail.strip_prefix('"')?;
            Some(v)
        }

        #[inline(always)]
        pub(crate) fn key(&mut self) -> Option<Cow<'a, str>> {
            if let Some(s) = self.str_slice() {
                self.sep(b':')?;
                return Some(Cow::Borrowed(s));
            }
            let (k, tail) = read_key_slow(self.0)?;
            self.0 = tail;
            Some(k)
        }

        #[inline(always)]
        pub(crate) fn str_owned(&mut self) -> Option<String> {
            if let Some(s) = self.str_slice() {
                return Some(s.to_owned());
            }
            let (out, rest) = unescape_json_str(self.0)?;
            self.0 = rest;
            Some(out)
        }

        #[inline(always)]
        pub(crate) fn str_hot(&mut self) -> Option<String> {
            if let Some(rest) = self.0.strip_prefix('"') {
                if let Some((v, tail)) = scan_plain(rest) {
                    self.0 = tail;
                    return Some(v.to_owned());
                }
            }
            let (out, tail) = unescape_json_str(self.0)?;
            self.0 = tail;
            Some(out)
        }

        #[inline(always)]
        pub(crate) fn seen_str(&mut self, seen: &mut u8, bit: u8) -> Option<String> {
            mark(seen, bit)?;
            self.str_owned()
        }

        #[inline(always)]
        pub(crate) fn seen_str_hot(&mut self, seen: &mut u8, bit: u8) -> Option<String> {
            mark(seen, bit)?;
            self.str_hot()
        }

        #[cold]
        #[inline(never)]
        fn colon_slow(&mut self, a: &'a str) -> bool {
            ws_slow(a)
                .strip_prefix(':')
                .map(|r| self.0 = ws_slow(r))
                .is_some()
        }

        #[inline(always)]
        pub(crate) fn field(&mut self, q: &str) -> bool {
            if let Some(a) = self.0.strip_prefix(q) {
                if let Some(r) = a.strip_prefix(':') {
                    self.0 = r;
                    self.ws();
                    return true;
                }
                return self.colon_slow(a);
            }
            false
        }

        #[inline(always)]
        pub(crate) fn lit<R>(&mut self, p: &str, v: R) -> Option<R> {
            self.0 = self.0.strip_prefix(p)?;
            Some(v)
        }

        #[inline(always)]
        pub(crate) fn opt<R>(
            &mut self,
            s: &mut u8,
            b: u8,
            f: impl FnOnce(&mut Self) -> Option<R>,
        ) -> Option<Option<R>> {
            mark(s, b)?;
            self.lit("null", None).or_else(|| f(self).map(Some))
        }

        #[inline(never)]
        pub(crate) fn value(&mut self, rem: usize) -> Option<Value> {
            self.ws();
            match *self.0.as_bytes().first()? {
                b'"' => self.str_owned().map(Value::String),
                b'{' => {
                    let r = rem.checked_sub(1)?;
                    let (mut more, mut n, mut s) = (self.open(b'{', b'}')?, 0, [const { None }; 4]);
                    while more && n < 4 {
                        let k = self.key()?;
                        (n > 0 || !k.starts_with("$serde_json::private::")).then_some(())?;
                        s[n] = Some((k.into_owned(), self.value(r)?));
                        n += 1;
                        more = self.more(b'}')?;
                    }
                    let Some(e0) = s[0].take() else {
                        return Some(Value::Object(Map::new()));
                    };
                    let mut m = if let Some(e3) = s[3].take() {
                        let mut m = Map::with_capacity(if more { 8 } else { 4 });
                        m.extend([e0, s[1].take()?, s[2].take()?, e3]);
                        m
                    } else {
                        crate::strict_value::build_small_map(e0, s[1].take(), s[2].take())
                    };
                    while more {
                        let k = self.key()?;
                        m.insert(k.into_owned(), self.value(r)?);
                        more = self.more(b'}')?;
                    }
                    Some(Value::Object(m))
                }
                b'[' => {
                    let r = rem.checked_sub(1)?;
                    if !self.open(b'[', b']')? {
                        return Some(Value::Array(Vec::new()));
                    }
                    let v0 = self.value(r)?;
                    if !self.more(b']')? {
                        return Some(Value::Array(vec![v0]));
                    }
                    let v1 = self.value(r)?;
                    if !self.more(b']')? {
                        return Some(Value::Array(vec![v0, v1]));
                    }
                    let mut v = Vec::with_capacity(4);
                    v.extend([v0, v1]);
                    loop {
                        v.push(self.value(r)?);
                        if !self.more(b']')? {
                            return Some(Value::Array(v));
                        }
                    }
                }
                b't' => self.lit("true", Value::Bool(true)),
                b'f' => self.lit("false", Value::Bool(false)),
                b'n' => self.lit("null", Value::Null),
                b'0'..=b'9' => {
                    let n = self.0.bytes().take_while(u8::is_ascii_digit).count();
                    let (h, t) = self.0.split_at_checked(n)?;
                    if n > 19 || (n > 1 && h.starts_with('0')) || t.starts_with(['.', 'e', 'E']) {
                        return self.resume::<serde_json::Number>(0).map(Value::Number);
                    }
                    self.0 = t;
                    Some(Value::Number(h.parse::<u64>().ok()?.into()))
                }
                b'-' => self.resume::<serde_json::Number>(0).map(Value::Number),
                _ => None,
            }
        }

        #[inline(never)]
        pub(crate) fn resume<R: Deserialize<'a>>(&mut self, rem: usize) -> Option<R> {
            let mut s = serde_json::Deserializer::from_str(self.0).into_iter::<R>();
            let (val, off) = (s.next()?.ok()?, s.byte_offset());
            let lim = rem + 1;
            let over =
                rem > 0 && off >= lim * 2 && exceeds_depth(self.0.as_bytes().get(..off)?, lim);
            self.0 = (!over).then(|| self.0.get(off..))??;
            Some(val)
        }
        #[cold]
        #[inline(never)]
        pub(crate) fn rtag<F: TaggedFields>(&mut self, start: &'a str) -> Option<F::Output> {
            self.0 = start;
            self.resume::<TaggedValue<F>>(125).map(|v| v.0)
        }
    }

    #[inline(always)]
    fn plain_predicate(cur: &mut Cursor<'_>) -> Option<(String, Option<String>)> {
        if let Some(r) = cur
            .0
            .strip_prefix(r#"{"type":"predicate","#)
            .and_then(|t| t.strip_prefix(r#""instructions":""#))
        {
            if let Some((inst, tail)) = scan_plain(r) {
                if let Some(after) = tail.strip_prefix('}') {
                    cur.0 = after;
                    return Some((inst.to_owned(), None));
                }
                if let Some(nr) = tail.strip_prefix(r#","name":""#) {
                    if let Some((nm, end)) = scan_plain(nr) {
                        if let Some(after) = end.strip_prefix('}') {
                            cur.0 = after;
                            return Some((inst.to_owned(), Some(nm.to_owned())));
                        }
                    }
                }
            }
        }
        let (mut seen, mut instructions, mut name) = (0u8, String::new(), None);
        let mut more = cur.open(b'{', b'}')?;
        while more {
            if cur.field(r#""type""#) {
                mark(&mut seen, 1)?;
                cur.0 = cur.0.strip_prefix(r#""predicate""#)?;
            } else if cur.field(r#""instructions""#) {
                instructions = cur.seen_str_hot(&mut seen, 2)?;
            } else if cur.field(r#""name""#) && cur.0.starts_with('"') {
                name = Some(cur.seen_str(&mut seen, 4)?);
            } else {
                return None;
            }
            more = cur.more(b'}')?;
        }
        ((seen & 3) == 3).then_some((instructions, name))
    }

    #[inline(always)]
    fn read_input(cur: &mut Cursor<'_>, seen: &mut u8, req: &mut DecisionsRequest) -> Option<()> {
        mark(seen, 2)?;
        match &mut req.input {
            DecisionInput::Text(slot) if cur.0.starts_with('"') => *slot = cur.str_hot()?,
            _ if cur.0.starts_with('[') => req.input = DecisionInput::Messages(cur.resume(126)?),
            _ => return None,
        }
        Some(())
    }

    #[inline(always)]
    fn read_qs(cur: &mut Cursor<'_>, seen: &mut u8, req: &mut DecisionsRequest) -> Option<()> {
        use DecisionQuestion::Predicate;
        mark(seen, 4)?;
        let mut qm = cur.open(b'[', b']')?;
        while qm {
            let start = cur.0;
            if let Some((instructions, name)) = plain_predicate(cur) {
                qm = cur.more(b']')?;
                if req.questions.is_empty() {
                    req.questions = if qm {
                        Vec::with_capacity(4)
                    } else {
                        Vec::with_capacity(1)
                    };
                }
                req.questions.push(Predicate {
                    instructions,
                    name,
                    other: Map::new(),
                });
            } else {
                if req.questions.is_empty() {
                    req.questions = Vec::with_capacity(4);
                }
                req.questions.push(cur.rtag::<QFields>(start)?);
                qm = cur.more(b']')?;
            }
        }
        Some(())
    }

    #[cold]
    #[inline(never)]
    fn field_slow(cur: &mut Cursor<'_>, seen: &mut u8, req: &mut DecisionsRequest) -> Option<()> {
        let key = cur.key()?;
        match key.as_ref() {
            "model" => req.model = cur.seen_str(seen, 1)?,
            "input" => read_input(cur, seen, req)?,
            "questions" => read_qs(cur, seen, req)?,
            "safety_identifier" => req.safety_identifier = cur.opt(seen, 8, |c| c.str_owned())?,
            _ => drop(req.other.insert(key.into_owned(), cur.value(126)?)),
        }
        Some(())
    }

    impl FastJson for DecisionsRequest {
        fn wire_default() -> Self {
            Self {
                model: String::new(),
                input: DecisionInput::Text(String::new()),
                questions: Vec::new(),
                safety_identifier: None,
                other: Map::new(),
            }
        }

        #[inline(never)]
        fn try_deserialize(text: &str, req: &mut Self) -> Option<bool> {
            let (mut cur, mut seen) = (Cursor(text), 0u8);
            let mut more = cur.open(b'{', b'}')?.then_some(true)?;
            if let Some(r) = cur.0.strip_prefix(r#""model":"#) {
                cur.0 = r;
                cur.ws();
                req.model = cur.seen_str(&mut seen, 1)?;
                more = cur.more(b'}')?;
                if more {
                    if let Some(r2) = cur.0.strip_prefix(r#""input":"#) {
                        cur.0 = r2;
                        cur.ws();
                        read_input(&mut cur, &mut seen, req)?;
                        more = cur.more(b'}')?;
                    }
                }
            }
            while more {
                if cur.field(r#""model""#) {
                    req.model = cur.seen_str(&mut seen, 1)?;
                } else if cur.field(r#""input""#) {
                    read_input(&mut cur, &mut seen, req)?;
                } else if cur.field(r#""questions""#) {
                    read_qs(&mut cur, &mut seen, req)?;
                } else {
                    field_slow(&mut cur, &mut seen, req)?;
                }
                more = cur.more(b'}')?;
            }
            cur.ws();
            (cur.0.is_empty() && (seen & 7) == 7).then_some(())?;
            let needs_val = text.len() > MAX_MODEL_CHARS
                || matches!(req.input, DecisionInput::Messages(_))
                || req.questions.len() > MAX_BATCH_PROMPTS
                || req
                    .safety_identifier
                    .as_ref()
                    .is_some_and(|s| s.len() > MAX_SAFETY_IDENTIFIER_CHARS);
            debug_assert!(needs_val || req.validate().is_ok());
            Some(!needs_val)
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{json, Value};
    use validator::Validate;

    use super::*;

    fn make(input: Value) -> DecisionsRequest {
        serde_json::from_value(json!({
            "model": "decision-model",
            "input": input,
            "questions": [{"type": "predicate", "instructions": "Is this positive?"}]
        }))
        .unwrap()
    }

    fn image_part(url: &str) -> Value {
        json!({"type": "input_image", "image_url": url})
    }

    #[test]
    fn routing_text_matches_extract_text_for_pure_text_inputs() {
        for input in [
            json!("plain text evidence"),
            json!(""),
            json!([
                {"role": "user", "content": "first"},
                {"role": "user", "content": [
                    {"type": "input_text", "text": ""},
                    {"type": "input_text", "text": "second"},
                    {"type": "input_text", "text": "third"}
                ]}
            ]),
            json!([{"role": "user", "content": [{"type": "input_text", "text": ""}]}]),
        ] {
            let req = make(input);
            assert_eq!(req.routing_text(), req.extract_text_for_routing());
        }
    }

    #[test]
    fn routing_text_marks_input_images_deterministically_while_extract_text_stays_pure() {
        let text = json!({"type": "input_text", "text": "inspect this"});
        let img_a = "data:image/png;base64,AAAA";
        let img_b = "data:image/png;base64,BBBB";
        let img_jpeg = "data:image/jpeg;base64,AAAA";

        // Image-only input: extract_text_for_routing stays empty; routing_text is one 256-char marker.
        let only_a = make(json!([{"role": "user", "content": [image_part(img_a)]}]));
        let only_b = make(json!([{"role": "user", "content": [image_part(img_b)]}]));
        let only_jpeg = make(json!([{"role": "user", "content": [image_part(img_jpeg)]}]));
        assert_eq!(only_a.extract_text_for_routing(), "");
        let key_a = only_a.routing_text();
        let key_b = only_b.routing_text();
        assert_eq!(key_a, only_a.routing_text());
        assert_eq!(key_a.len(), PART_MARKER_WIDTH);
        assert_eq!(key_a.capacity(), key_a.len());
        assert_eq!(key_a, key_a[..16].repeat(16));
        assert_ne!(key_a, key_b);
        assert_ne!(key_a, only_jpeg.routing_text());

        // Text around an image keeps prefix/suffix order and places the marker in slot.
        let wrapped = make(json!([
            {"role": "user", "content": [text, image_part(img_a), text]}
        ]));
        assert_eq!(
            wrapped.extract_text_for_routing(),
            "inspect this inspect this"
        );
        let wrapped_key = wrapped.routing_text();
        assert!(wrapped_key.starts_with("inspect this ") && wrapped_key.ends_with(" inspect this"));
        assert_eq!(wrapped_key.len(), 13 + PART_MARKER_WIDTH + 13);
        assert_eq!(wrapped_key.capacity(), wrapped_key.len());
        assert_eq!(&wrapped_key[13..13 + PART_MARKER_WIDTH], key_a);
    }

    #[test]
    fn routing_text_samples_head_middle_and_tail_of_large_data_urls() {
        let payload_len = 1 << 20;
        let base_payload = "A".repeat(payload_len);
        let make_url = |payload: &str| {
            make(json!([{
                "role": "user",
                "content": [image_part(&format!("data:image/png;base64,{payload}"))]
            }]))
            .routing_text()
        };
        let baseline = make_url(&base_payload);

        // Head byte change (first payload byte, within window 0).
        let mut head = base_payload.clone().into_bytes();
        head[0] = b'B';
        assert_ne!(baseline, make_url(&String::from_utf8(head).unwrap()));

        // Middle sampled region change on a payload larger than PART_DIGEST_BYTES (1024).
        let mid_base = "A".repeat(4096);
        let mut mid = mid_base.clone().into_bytes();
        mid[1792..2304].fill(b'M');
        assert_ne!(
            make_url(&mid_base),
            make_url(&String::from_utf8(mid).unwrap())
        );

        // Tail byte change (very last byte of a 1 MiB payload, within the final window).
        let mut tail = base_payload.into_bytes();
        *tail.last_mut().unwrap() = b'Z';
        assert_ne!(baseline, make_url(&String::from_utf8(tail).unwrap()));
    }

    #[test]
    fn routing_text_enforces_32_marker_cap_with_prefix_stability() {
        let images = |count: usize, changed: Option<usize>| -> Vec<Value> {
            (0..count)
                .map(|i| {
                    let tag = if changed == Some(i) { "alt" } else { "std" };
                    image_part(&format!("data:image/png;base64,img{i:03}{tag}"))
                })
                .collect()
        };

        // 32nd image (index 31) still distinguishes keys; 33rd (index 32) is capped.
        let key_32 = make(json!([{"role": "user", "content": images(32, None)}])).routing_text();
        let key_32_alt =
            make(json!([{"role": "user", "content": images(32, Some(31))}])).routing_text();
        let key_33 = make(json!([{"role": "user", "content": images(33, None)}])).routing_text();
        let key_33_alt =
            make(json!([{"role": "user", "content": images(33, Some(32))}])).routing_text();
        assert_ne!(key_32, key_32_alt);
        assert_eq!(key_32, key_33);
        assert_eq!(key_33, key_33_alt);
        assert_eq!(
            key_32.len(),
            PART_MARKERS_A_REQUEST * PART_MARKER_WIDTH + (PART_MARKERS_A_REQUEST - 1)
        );

        // Appending a later message keeps the 32-image key as a strict prefix.
        let next_msg = make(json!([
            {"role": "user", "content": images(33, None)},
            {"role": "user", "content": [
                {"type": "input_text", "text": "follow up"},
                image_part("data:image/png;base64,extra")
            ]}
        ]));
        let next_key = next_msg.routing_text();
        assert!(next_key.starts_with(&key_33));
        assert!(next_key.ends_with(" follow up"));
        assert_eq!(next_key.len(), key_33.len() + 1 + "follow up".len());

        // Maximum validated 128-image request stays capped at 32 markers.
        let max_req = make(json!([{"role": "user", "content": images(128, None)}]));
        max_req.validate().unwrap();
        assert_eq!(max_req.routing_text(), key_32);
    }

    #[test]
    fn routing_text_ignores_presigned_signatures_on_input_image_urls() {
        let key_of = |url: &str| {
            make(json!([{"role": "user", "content": [image_part(url)]}])).routing_text()
        };

        for (signed_a, signed_b, unsigned) in [
            (
                "https://b.s3.amazonaws.com/a.jpg?X-Amz-Expires=3600&X-Amz-Signature=aaa",
                "https://b.s3.amazonaws.com/a.jpg?X-Amz-Expires=600&X-Amz-Signature=bbb",
                "https://b.s3.amazonaws.com/a.jpg",
            ),
            (
                "https://storage.googleapis.com/b/a.jpg?X-Goog-Expires=3600&X-Goog-Signature=111",
                "https://storage.googleapis.com/b/a.jpg?GoogleAccessId=svc&Expires=1700&Signature=222",
                "https://storage.googleapis.com/b/a.jpg",
            ),
            (
                "https://acct.blob.core.windows.net/c/a.jpg?sp=r&st=2026-01-01&se=2026-01-02&sig=aaa",
                "https://acct.blob.core.windows.net/c/a.jpg?sp=r&st=2026-01-03&se=2026-01-04&sig=bbb",
                "https://acct.blob.core.windows.net/c/a.jpg",
            ),
        ] {
            let expected = key_of(unsigned);
            assert_eq!(key_of(signed_a), expected);
            assert_eq!(key_of(signed_b), expected);
        }

        assert_ne!(
            key_of("https://cdn.example.com/a.jpg?id=1"),
            key_of("https://cdn.example.com/a.jpg?id=2")
        );
        assert_ne!(
            key_of("https://b.s3.amazonaws.com/a.jpg?versionId=1&X-Amz-Signature=aaa"),
            key_of("https://b.s3.amazonaws.com/a.jpg?versionId=2&X-Amz-Signature=aaa")
        );
        assert_ne!(
            key_of("data:image/png;base64,AAA?X-Amz-Signature=1"),
            key_of("data:image/png;base64,AAA?X-Amz-Signature=2")
        );
    }
}
