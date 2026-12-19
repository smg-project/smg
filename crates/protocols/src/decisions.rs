//! OpenAI Decisions API request and response types for `/v1/decisions`.
//!
//! Questions share the same input and answers retain question order. Native
//! backend extensions are preserved on every request object.
//!
//! Reference: <https://developers.openai.com/api/reference/resources/decisions/methods/create>

use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};
use validator::{Validate, ValidationError, ValidationErrors};

use crate::{
    common::{invalid, validate_batch_len, GenerationRequest},
    routing_marker::{
        fnv1a, fold_sampled, push_marker, FNV_OFFSET, PART_DIGEST_BYTES, PART_MARKERS_A_REQUEST,
        PART_MARKER_WIDTH,
    },
    validated::Normalizable,
};

/// A non-streaming request to classify or score shared text/image evidence.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DecisionsRequest {
    pub model: String,
    pub input: DecisionInput,
    pub questions: Vec<DecisionQuestion>,
    pub safety_identifier: Option<String>,
    #[serde(flatten)]
    pub other: Map<String, Value>,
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

// Out of line so pure-text requests stay on the `extract_text_for_routing` path.
#[cold]
fn push_image_marker(buffer: &mut String, image_url: &str) {
    let mut budget = PART_DIGEST_BYTES;
    let digest = fold_sampled(fnv1a(FNV_OFFSET, b"input_image"), image_url, &mut budget);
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
}
