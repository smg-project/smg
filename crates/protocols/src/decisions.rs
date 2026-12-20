//! OpenAI Decisions API request and response types for `/v1/decisions`.
//!
//! Questions share the same input and answers retain question order. Native
//! backend extensions are preserved on every request object.
//!
//! Reference: <https://developers.openai.com/api/reference/resources/decisions/methods/create>

use std::fmt;

use serde::{de, Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};
use validator::{Validate, ValidationError, ValidationErrors};

use crate::{
    common::{
        insert_other, invalid, read_direct, read_once, req_field, validate_batch_len, DirectSeq,
        FastUnion, GenerationRequest, TaggedFields,
    },
    kind_read::Key,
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
            Self::Messages(messages) => {
                // Sized before a byte is copied; a text that stands alone is its own copy.
                let mut len = 0_usize;
                let mut first = "";
                for_each_text(messages, |content| {
                    if !content.is_empty() {
                        if len == 0 {
                            first = content;
                        }
                        len += content.len() + usize::from(len != 0);
                    }
                });
                if len == first.len() {
                    first.to_owned()
                } else {
                    let mut text = String::with_capacity(len);
                    for_each_text(messages, |content| append_text(&mut text, content));
                    text
                }
            }
        }
    }
}

fn for_each_text<'a>(messages: &'a [DecisionInputMessage], mut visit: impl FnMut(&'a str)) {
    for message in messages {
        match &message.content {
            DecisionInputContent::Text(content) => visit(content),
            DecisionInputContent::Parts(parts) => {
                for part in parts {
                    if let DecisionInputPart::InputText { text: content, .. } = part {
                        visit(content);
                    }
                }
            }
        }
    }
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
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum DecisionValue {
    String(String),
    Boolean(bool),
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

impl Validate for DecisionsRequest {
    fn validate(&self) -> Result<(), ValidationErrors> {
        let mut errors = ValidationErrors::new();
        if let Err(error) = check_length(&self.model, 1_048_576) {
            errors.add("model", error);
        }
        if let Some(identifier) = &self.safety_identifier {
            if let Err(error) = check_length(identifier, 128) {
                errors.add("safety_identifier", error);
            }
        }
        if let Err(error) = validate_input(&self.input) {
            errors.add("input", error);
        }
        if let Err(error) = validate_questions(&self.questions) {
            errors.add("questions", error);
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }
}

fn check_length(value: &str, max: usize) -> Result<(), ValidationError> {
    if value.len() > max && value.chars().take(max + 1).count() > max {
        return Err(invalid(
            "length",
            format!("must be at most {max} characters"),
        ));
    }
    Ok(())
}

fn validate_input(input: &DecisionInput) -> Result<(), ValidationError> {
    let messages = match input {
        DecisionInput::Text(text) => return check_length(text, 10_485_760),
        DecisionInput::Messages(messages) => messages,
    };
    let mut image_count = 0;
    for message in messages {
        if let DecisionInputContent::Text(text) = &message.content {
            check_length(text, 10_485_760)?;
        } else if let DecisionInputContent::Parts(parts) = &message.content {
            for part in parts {
                match part {
                    DecisionInputPart::InputText { text, .. } => {
                        check_length(text, 10_485_760)?;
                    }
                    DecisionInputPart::InputImage { image_url, .. } => {
                        image_count += 1;
                        if image_count > 128 {
                            return Err(invalid(
                                "too_many_images",
                                "at most 128 images are allowed per request",
                            ));
                        }
                        check_length(image_url, 1_073_741_824)?;
                        let valid = image_url.split_once(',').is_some_and(|(header, data)| {
                            !data.is_empty()
                                && header.strip_prefix("data:image/").is_some_and(|format| {
                                    format
                                        .strip_suffix(";base64")
                                        .is_some_and(|media_type| !media_type.is_empty())
                                })
                        });
                        if !valid {
                            return Err(invalid(
                                "invalid_image_url",
                                "images must be inline base64 image data URLs",
                            ));
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Each question is scored as a prompt of its own, so the questions of one
/// request are held to the bound of a batch of prompts.
fn validate_questions(questions: &[DecisionQuestion]) -> Result<(), ValidationError> {
    validate_batch_len("questions", questions.len())?;
    for question in questions {
        check_length(question.instructions(), 1_048_576)?;
        if let Some(name) = question.name() {
            check_length(name, 1_048_576)?;
        }
        match question {
            DecisionQuestion::Predicate { .. } => {}
            DecisionQuestion::Choice { choices, .. } => {
                for choice in choices {
                    if let Some(description) = &choice.description {
                        check_length(description, 1_048_576)?;
                    }
                }
            }
            DecisionQuestion::Score { levels, .. } => {
                for level in levels {
                    check_length(&level.label, 1_048_576)?;
                    if let Some(description) = &level.description {
                        check_length(description, 1_048_576)?;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Ordered answers and usage returned by the Decisions endpoint.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DecisionResponse {
    pub model: String,
    pub answers: Vec<DecisionAnswer>,
    pub usage: DecisionUsage,
}

/// An answer's name is always serialized, including `null` for unnamed questions.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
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

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DecisionChoiceProbability {
    pub value: DecisionValue,
    pub probability: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DecisionScoreProbability {
    pub value: i64,
    pub label: String,
    pub probability: f64,
}

/// Decisions usage includes cache writes, unlike the Responses usage schema.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DecisionUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub total_tokens: u64,
    pub input_tokens_details: DecisionInputTokensDetails,
    pub output_tokens_details: DecisionOutputTokensDetails,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DecisionInputTokensDetails {
    pub cached_tokens: u64,
    pub cache_write_tokens: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DecisionOutputTokensDetails {
    pub reasoning_tokens: u64,
}
