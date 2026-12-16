//! What DeepSeek's API does to a chat request before its encoder.
//!
//! DeepSeek's official API reshapes a Chat Completions request before the V4
//! and V4.1 encoders render it, and its `prompt_tokens` count the reshaped
//! conversation (each rule below was measured against them; deepseek-recipe's
//! request adapter states the same rules): a `developer` message is a system
//! message, an empty system message is dropped, and the request's
//! `response_format` is written into the prompt. Under V4 the system messages
//! also move ahead of the conversation, joined by a blank line, and the user
//! turns that end up adjacent merge with a blank line.
//!
//! The reshaping applies to a conversation the API accepts
//! ([`is_api_shaped`]; under V4.1 read with a system, developer or tool
//! message's text parts as its text, [`v41_text_parts_as_text`]). Any other
//! conversation is no request DeepSeek's API
//! takes: it reaches the encoder as written, with the request's tools
//! attached as the engines' tokenizer wrappers attach them ([`attach_tools`])
//! and its response format left to the decoding constraint.
//!
//! Each function reads the conversation and copies it only where the API
//! changes it, so a request that needs no change is handed on as it came.

use std::borrow::Cow;

use serde_json::{json, Value};

use crate::{chat_template::ChatTemplateParams, json_dumps};

/// The system prompt DeepSeek's V4 encoding writes for a `json_object`
/// response format (deepseek-recipe's).
const V4_JSON_OBJECT_PROMPT: &str = "You are a helpful assistant designed to output JSON.\n## Response Format:\n\nReply with JSON object ONLY.";

/// The block DeepSeek's API writes ahead of a `json_schema` format's schema.
const SCHEMA_PROMPT: &str =
    "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n";

/// A chat message's role as DeepSeek's API reads it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ApiRole {
    System,
    /// Read as a system message (the API counts one as a system message's
    /// prompt tokens).
    Developer,
    User,
    Assistant,
    Tool,
    /// A role the API does not take.
    Other,
}

impl ApiRole {
    fn of(message: &Value) -> Self {
        match message.get("role").and_then(Value::as_str) {
            Some("system") => Self::System,
            Some("developer") => Self::Developer,
            Some("user") => Self::User,
            Some("assistant") => Self::Assistant,
            Some("tool") => Self::Tool,
            _ => Self::Other,
        }
    }

    fn is_system(self) -> bool {
        matches!(self, Self::System | Self::Developer)
    }

    /// Whether a message of this role may carry `key`, by the API's Chat
    /// Completions reference.
    fn takes(self, key: &str) -> bool {
        matches!(key, "role" | "content")
            || match self {
                Self::System | Self::Developer | Self::User => key == "name",
                Self::Assistant => {
                    matches!(key, "reasoning_content" | "tool_calls" | "name" | "prefix")
                }
                Self::Tool => key == "tool_call_id",
                Self::Other => false,
            }
    }
}

/// Whether every message is one DeepSeek's Chat Completions API accepts, by
/// its reference: a system or developer message holds a string `content` and
/// a `name`; a user message a `content` that is a string or a list of content
/// parts, and a `name`; an assistant message a `content`, its
/// `reasoning_content`, its `tool_calls`, a `name` and the `prefix` flag; a
/// tool message a string `content` and its `tool_call_id`. A key the API does
/// not take counts only when it holds a value (`null` holds none). The
/// gateway writes a message of a typed request with these keys alone.
pub(crate) fn is_api_shaped(messages: &[Value]) -> bool {
    messages.iter().all(|message| {
        let Some(object) = message.as_object() else {
            return false;
        };
        let role = ApiRole::of(message);
        let content = object.get("content");
        let content_taken = match role {
            ApiRole::System | ApiRole::Developer | ApiRole::Tool => {
                content.is_some_and(Value::is_string)
            }
            ApiRole::User => matches!(content, Some(Value::String(_) | Value::Array(_))),
            ApiRole::Assistant => true,
            ApiRole::Other => false,
        };
        content_taken
            && object
                .iter()
                .all(|(key, value)| value.is_null() || role.takes(key))
    })
}

/// The conversation the V4 encoder renders for a request: as DeepSeek's API
/// hands it there ([`normalize_v4`]) where the API accepts it, with the
/// request's tools on its first system message ([`attach_tools`]) and its
/// response format as a system message after the leading ones; as written
/// otherwise, with the tools attached alone.
pub(crate) fn v4_conversation<'a>(
    messages: &'a [Value],
    params: &ChatTemplateParams,
) -> Cow<'a, [Value]> {
    let api_shaped = is_api_shaped(messages);
    let mut conversation = match api_shaped.then(|| normalize_v4(messages)).flatten() {
        Some(normalized) => Cow::Owned(normalized),
        None => Cow::Borrowed(messages),
    };
    if let Some(tools) = params.tools.filter(|tools| !tools.is_empty()) {
        attach_tools(conversation.to_mut(), tools);
    }
    if let Some(format) = api_shaped.then(|| response_format(params)).flatten() {
        push_v4_response_format(conversation.to_mut(), &format);
    }
    conversation
}

/// The conversation the V4.1 encoder renders for a request, and the response
/// format its first system message carries: as DeepSeek's API hands them
/// there ([`normalize_v41`]) where the API accepts the conversation, read
/// with its text parts as text ([`v41_text_parts_as_text`]), the format on
/// an empty system message put ahead of it when none leads it; as written
/// otherwise, with no format. The encoder renders the request's tools on
/// that first system message itself.
pub(crate) fn v41_conversation(
    messages: &[Value],
    params: &ChatTemplateParams,
) -> (Vec<Value>, Option<Value>) {
    let as_text = v41_text_parts_as_text(messages);
    let read = as_text.as_deref().unwrap_or(messages);
    if !is_api_shaped(read) {
        return (messages.to_vec(), None);
    }
    let mut conversation = normalize_v41(read)
        .or(as_text)
        .unwrap_or_else(|| messages.to_vec());
    let format = response_format(params).map(|format| match format {
        ResponseFormat::JsonObject => json!({ "type": "json_object" }),
        ResponseFormat::JsonSchema(schema) => schema.clone(),
    });
    if format.is_some()
        && conversation
            .first()
            .is_none_or(|message| ApiRole::of(message) != ApiRole::System)
    {
        conversation.insert(0, empty_system());
    }
    (conversation, format)
}

/// `messages` with the content of each system, developer and tool message
/// that is a list of text parts alone written as the text the V4.1 encoder
/// reads it as (its `flatten_content_parts`: the parts' texts joined by a
/// blank line), or `None` where no message holds such a list. The gateway
/// hands this encoder content parts as a list (its content format is
/// OpenAI's), where V4's string format joins them into a text first, so a
/// tool result an agent writes as text parts reads as the string the API
/// takes, and renders the same bytes. A list that holds any other part (an
/// image) stays as it is.
fn v41_text_parts_as_text(messages: &[Value]) -> Option<Vec<Value>> {
    let text_of = |message: &Value| -> Option<String> {
        if !matches!(
            ApiRole::of(message),
            ApiRole::System | ApiRole::Developer | ApiRole::Tool
        ) {
            return None;
        }
        let texts = message
            .get("content")?
            .as_array()?
            .iter()
            .map(|part| {
                matches!(
                    part.get("type").and_then(Value::as_str),
                    Some("text" | "input_text" | "output_text")
                )
                .then(|| part.get("text").and_then(Value::as_str).unwrap_or(""))
            })
            .collect::<Option<Vec<&str>>>()?;
        Some(texts.join("\n\n"))
    };
    let first = messages
        .iter()
        .position(|message| text_of(message).is_some())?;
    let mut read = messages.to_vec();
    for message in &mut read[first..] {
        if let Some(text) = text_of(message) {
            if let Some(object) = message.as_object_mut() {
                object.insert("content".into(), Value::String(text));
            }
        }
    }
    Some(read)
}

/// Attaches `tools` to the first message of `messages` where it is a system
/// message, else to an empty system message put ahead of the conversation, in
/// place of any tools that message declares: where DeepSeek's API puts the
/// request's tools, and the step the engines' tokenizer wrappers take for
/// V3.2 and V4.
pub(crate) fn attach_tools(messages: &mut Vec<Value>, tools: &[Value]) {
    if messages
        .first()
        .is_none_or(|message| message.get("role").and_then(Value::as_str) != Some("system"))
    {
        messages.insert(0, empty_system());
    }
    if let Some(object) = messages[0].as_object_mut() {
        object.insert("tools".into(), Value::Array(tools.to_vec()));
    }
}

/// A V4 conversation the API accepts as DeepSeek's API hands it to the
/// encoder, or `None` where that changes nothing (one role lookup a message
/// tells): the system and developer messages move ahead of the others, an
/// empty one dropped, joined by a blank line into one system message (this
/// encoder joins system messages with nothing); user turns that end up
/// adjacent merge, joined by a blank line (an empty one adding nothing, and
/// no line after an empty one), where both hold text. A system message that
/// stood between two assistant turns leaves an empty one in its place, so
/// the later turn keeps the assistant header the API writes before it (this
/// encoder writes it after a system message an assistant turn follows); a
/// conversation the moves leave on the assistant's turn ends on an empty
/// system message ([`reopen_after_the_assistant`]); one of empty system
/// messages alone keeps one ([`only_empty_systems`]).
fn normalize_v4(messages: &[Value]) -> Option<Vec<Value>> {
    let mut changes = false;
    let mut seen_other = false;
    let mut systems = 0_usize;
    let mut previous_is_user = false;
    for message in messages {
        let role = ApiRole::of(message);
        if role.is_system() {
            systems += 1;
            changes |=
                role == ApiRole::Developer || seen_other || systems > 1 || text(message).is_empty();
        } else {
            seen_other = true;
            let is_user = role == ApiRole::User;
            changes |= is_user && previous_is_user;
            previous_is_user = is_user;
        }
    }
    if !changes {
        return None;
    }
    if only_empty_systems(messages) {
        return one_empty_system(messages);
    }
    let mut system_text: Vec<&str> = Vec::new();
    let mut rest: Vec<Value> = Vec::with_capacity(messages.len());
    let mut between_assistant_turns = false;
    for message in messages {
        let role = ApiRole::of(message);
        if role.is_system() {
            between_assistant_turns |= ends_on_assistant(&rest);
            let text = text(message);
            if !text.is_empty() {
                system_text.push(text);
            }
            continue;
        }
        if std::mem::take(&mut between_assistant_turns) && role == ApiRole::Assistant {
            rest.push(empty_system());
        }
        if role != ApiRole::User || !merge_user_turn(rest.last_mut(), message) {
            rest.push(message.clone());
        }
    }
    let mut normalized = Vec::with_capacity(1 + rest.len());
    if !system_text.is_empty() {
        normalized.push(json!({ "role": "system", "content": system_text.join("\n\n") }));
    }
    normalized.extend(rest);
    reopen_after_the_assistant(messages, &mut normalized);
    Some(normalized)
}

/// A V4.1 conversation the API accepts as DeepSeek's API hands it to the
/// encoder, or `None` where that changes nothing: a `developer` message is a
/// system message, and an empty system message is dropped where it stands,
/// save one between two assistant turns, which stays so that the later turn
/// keeps its header; a conversation the drop leaves on the assistant's turn
/// ends on an empty system message ([`reopen_after_the_assistant`]); one of
/// empty system messages alone keeps one ([`only_empty_systems`]).
fn normalize_v41(messages: &[Value]) -> Option<Vec<Value>> {
    let changes = messages.iter().any(|message| match ApiRole::of(message) {
        ApiRole::Developer => true,
        ApiRole::System => text(message).is_empty(),
        _ => false,
    });
    if !changes {
        return None;
    }
    if only_empty_systems(messages) {
        return one_empty_system(messages);
    }
    let mut normalized: Vec<Value> = Vec::with_capacity(messages.len());
    let mut between_assistant_turns = false;
    for message in messages {
        let role = ApiRole::of(message);
        if role.is_system() && text(message).is_empty() {
            between_assistant_turns |= ends_on_assistant(&normalized);
            continue;
        }
        if std::mem::take(&mut between_assistant_turns) && role == ApiRole::Assistant {
            normalized.push(empty_system());
        }
        normalized.push(as_system(message, role));
    }
    reopen_after_the_assistant(messages, &mut normalized);
    Some(normalized)
}

/// Whether every message is an empty system or developer message. DeepSeek's
/// API drops them all and opens the assistant's turn after the empty
/// conversation; the encoders open it after a trailing system message (V4.1
/// after one that is not the conversation's first), so one empty system
/// message stands for them ([`one_empty_system`]).
fn only_empty_systems(messages: &[Value]) -> bool {
    messages
        .iter()
        .all(|message| ApiRole::of(message).is_system() && text(message).is_empty())
}

/// Where the request ends on a system message after the assistant's turn and
/// the normalization left that turn final (the message dropped, or under V4
/// moved ahead), an empty system message ends the conversation again. The
/// encoders open the generation turn after a trailing system message and none
/// after a trailing assistant one (they close it, or continue it when the
/// request asks), so the prompt would otherwise end on the closed assistant
/// turn with no turn opened; DeepSeek's API opens one there.
fn reopen_after_the_assistant(messages: &[Value], normalized: &mut Vec<Value>) {
    let ends_on_system = messages
        .last()
        .is_some_and(|message| ApiRole::of(message).is_system());
    if ends_on_system && ends_on_assistant(normalized) {
        normalized.push(empty_system());
    }
}

/// Merges a user turn into `previous` where both are user turns that hold
/// text, joined by a blank line; `false` where it does not merge.
fn merge_user_turn(previous: Option<&mut Value>, message: &Value) -> bool {
    let (Some(previous), Some(Value::String(text))) = (previous, message.get("content")) else {
        return false;
    };
    if ApiRole::of(previous) != ApiRole::User {
        return false;
    }
    let Some(Value::String(previous_text)) = previous.get_mut("content") else {
        return false;
    };
    if !text.is_empty() {
        if !previous_text.is_empty() {
            previous_text.push_str("\n\n");
        }
        previous_text.push_str(text);
    }
    true
}

fn ends_on_assistant(messages: &[Value]) -> bool {
    messages
        .last()
        .is_some_and(|message| ApiRole::of(message) == ApiRole::Assistant)
}

/// A system or developer message's text (every such message the API accepts
/// holds a string).
fn text(message: &Value) -> &str {
    message.get("content").and_then(Value::as_str).unwrap_or("")
}

/// `message`, a `developer` one written as the system message the API reads
/// it as.
fn as_system(message: &Value, role: ApiRole) -> Value {
    let mut message = message.clone();
    if role == ApiRole::Developer {
        if let Some(object) = message.as_object_mut() {
            object.insert("role".into(), "system".into());
        }
    }
    message
}

/// The one empty system message a conversation of empty system messages
/// renders as, or `None` where it is that message already. One, not one for
/// each: V4's encoder looks back over the conversation from every message,
/// so each kept message would cost a walk of them all, and the render is the
/// same (V4 writes the effort prefix and the generation header, as the API
/// does; V4.1 writes no header after a lone system message, as it never
/// does).
fn one_empty_system(messages: &[Value]) -> Option<Vec<Value>> {
    match messages {
        [message] if *message == empty_system() => None,
        _ => Some(vec![empty_system()]),
    }
}

fn empty_system() -> Value {
    json!({ "role": "system", "content": "" })
}

/// A `response_format` DeepSeek's API writes into the prompt.
enum ResponseFormat<'a> {
    JsonObject,
    /// A `json_schema` format's schema.
    JsonSchema(&'a Value),
}

/// The request's `response_format` (projected into `template_kwargs`) as
/// DeepSeek's API writes it into the prompt: `json_object`, or a
/// `json_schema` format's schema; `None` for text and for what the API does
/// not write (a regex, the gateway's structural tag), which the decoding
/// constraint enforces alone.
fn response_format<'a>(params: &ChatTemplateParams<'a>) -> Option<ResponseFormat<'a>> {
    let format = params.template_kwargs?.get("response_format")?;
    match format.get("type")?.as_str()? {
        "json_object" => Some(ResponseFormat::JsonObject),
        "json_schema" => format
            .get("json_schema")
            .and_then(|json_schema| json_schema.get("schema"))
            .map(ResponseFormat::JsonSchema),
        _ => None,
    }
}

/// Puts the V4 text of `format` after the leading system messages, as a
/// system message of its own after an empty one where none leads: V4's JSON
/// system prompt for `json_object`, the schema block for `json_schema`.
/// deepseek-recipe joins each system message after the first with a blank
/// line, an empty first one included; this encoder joins them with nothing,
/// so the message carries the join itself.
fn push_v4_response_format(messages: &mut Vec<Value>, format: &ResponseFormat<'_>) {
    let text = match format {
        ResponseFormat::JsonObject => format!("\n\n{V4_JSON_OBJECT_PROMPT}"),
        ResponseFormat::JsonSchema(schema) => {
            format!("\n\n{SCHEMA_PROMPT}{}", json_dumps::to_string(schema))
        }
    };
    let mut index = messages
        .iter()
        .position(|message| message.get("role").and_then(Value::as_str) != Some("system"))
        .unwrap_or(messages.len());
    if index == 0 {
        messages.insert(0, empty_system());
        index = 1;
    }
    messages.insert(index, json!({ "role": "system", "content": text }));
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use serde_json::{json, Value};

    use super::*;
    use crate::encoders::{
        deepseek_v32::ThinkingMode, deepseek_v4, deepseek_v41, ends_with_generation_header, marks,
    };

    fn system(text: &str) -> Value {
        json!({ "role": "system", "content": text })
    }

    fn developer(text: &str) -> Value {
        json!({ "role": "developer", "content": text })
    }

    fn user(text: &str) -> Value {
        json!({ "role": "user", "content": text })
    }

    fn assistant(text: &str) -> Value {
        json!({ "role": "assistant", "content": text })
    }

    fn tool(name: &str) -> Value {
        json!({"type": "function", "function": {"name": name, "description": "d", "parameters": {}}})
    }

    fn with_format(format: Value) -> HashMap<String, Value> {
        HashMap::from([("response_format".to_string(), format)])
    }

    fn params<'a>(
        tools: Option<&'a [Value]>,
        kwargs: Option<&'a HashMap<String, Value>>,
    ) -> ChatTemplateParams<'a> {
        ChatTemplateParams {
            tools,
            template_kwargs: kwargs,
            ..Default::default()
        }
    }

    /// [`v4_conversation`], owned.
    fn v4(messages: &[Value], params: &ChatTemplateParams) -> Vec<Value> {
        v4_conversation(messages, params).into_owned()
    }

    /// The V4 encoder's render of `messages` as reshaped, with no effort
    /// prefix.
    fn v4_render(messages: &[Value], thinking_mode: ThinkingMode) -> String {
        let conversation = v4(messages, &params(None, None));
        deepseek_v4::encode_messages(
            &conversation,
            thinking_mode,
            &deepseek_v4::EncodeParams::default(),
        )
        .unwrap()
    }

    /// The V4.1 encoder's render of `messages` as reshaped, in chat mode.
    fn v41_render(messages: &[Value], kwargs: Option<&HashMap<String, Value>>) -> String {
        let (conversation, format) = v41_conversation(messages, &params(None, kwargs));
        let marked = deepseek_v41::render_messages(
            conversation,
            None,
            format.as_ref(),
            ThinkingMode::Chat,
            &deepseek_v41::EncodeParams::default(),
        )
        .unwrap();
        marks::strip(&marked).into_owned()
    }

    /// The messages the gateway writes from a typed request are API-shaped:
    /// the keys DeepSeek's reference names, and a key it does not name only
    /// with no value. A key with a value it does not name, a system,
    /// developer or tool message whose content is no string, or a role it
    /// does not take make the conversation one it does not accept.
    #[test]
    fn a_conversation_is_api_shaped_where_every_message_is_one_the_api_takes() {
        let typed = [
            json!({"role": "system", "content": "S", "name": "ops"}),
            json!({"role": "developer", "content": "D"}),
            json!({"role": "user", "content": "hi", "name": "u"}),
            json!({"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "image"}]}),
            json!({"role": "assistant", "content": "", "reasoning_content": "r",
                   "tool_calls": [{"id": "c", "type": "function",
                                   "function": {"name": "f", "arguments": {}}}]}),
            json!({"role": "tool", "content": "42", "tool_call_id": "c"}),
            json!({"role": "assistant", "content": null, "prefix": true}),
            json!({"role": "user", "content": "q", "task": null, "tools": null}),
        ];
        assert!(is_api_shaped(&typed));
        for message in [
            json!({"role": "user", "content": "q", "task": "query"}),
            json!({"role": "system", "content": "S", "tools": [tool("ping")]}),
            json!({"role": "system", "content": "S", "response_format": {"type": "object"}}),
            json!({"role": "system", "content_blocks": [{"type": "text", "text": "S"}]}),
            json!({"role": "developer", "content": [{"type": "text", "text": "Be brief"}]}),
            json!({"role": "system", "content": null}),
            json!({"role": "tool", "content": [{"type": "image"}], "tool_call_id": "c"}),
            json!({"role": "user", "content": null}),
            json!({"role": "function", "content": "42", "name": "f"}),
            json!("hi"),
        ] {
            let mut messages = typed.to_vec();
            messages.push(message.clone());
            assert!(!is_api_shaped(&messages), "{message}");
        }
    }

    /// Under V4 the system and developer messages move ahead of the
    /// conversation, an empty one dropped, joined by a blank line, and the
    /// user turns that end up adjacent merge with a blank line (an empty one
    /// adding nothing, and no line after an empty one), as DeepSeek's API
    /// counts them. A conversation that needs none of it is borrowed.
    #[test]
    fn v4_moves_the_system_messages_ahead_and_merges_the_user_turns() {
        let none = params(None, None);
        let conversation = v4(
            &[
                system("Alpha."),
                user("ab"),
                system(""),
                developer("Beta."),
                user("cd"),
            ],
            &none,
        );
        assert_eq!(conversation, [system("Alpha.\n\nBeta."), user("ab\n\ncd")]);
        let conversation = v4(&[user(""), user("ab"), user(""), system("")], &none);
        assert_eq!(conversation, [user("ab")]);
        assert!(v4_render(
            &[system("A."), developer("B."), user("hi")],
            ThinkingMode::Chat
        )
        .ends_with("A.\n\nB.<｜User｜>hi<｜Assistant｜></think>"));

        let untouched = [system("S"), user("q"), assistant("a"), user("q2")];
        assert!(matches!(
            v4_conversation(&untouched, &none),
            Cow::Borrowed(_)
        ));
        assert!(normalize_v4(&untouched).is_none());
    }

    /// Under V4.1 a developer message is a system message where it stands,
    /// and an empty system message is dropped.
    #[test]
    fn v41_reads_a_developer_message_as_a_system_one_and_drops_an_empty_one() {
        let none = params(None, None);
        let (conversation, format) = v41_conversation(
            &[developer("Be terse."), system("Answer in French.")],
            &none,
        );
        assert_eq!(
            conversation,
            [system("Be terse."), system("Answer in French.")]
        );
        assert!(format.is_none());
        let (conversation, _) = v41_conversation(
            &[user("hi"), assistant("Hello!"), system(""), user("bye")],
            &none,
        );
        assert_eq!(conversation, [user("hi"), assistant("Hello!"), user("bye")]);
        assert!(normalize_v41(&[system("S"), user("q")]).is_none());
    }

    /// The request's tools ride on the first system message under V4, the
    /// one the move joins the system messages into, or on an empty one put
    /// ahead of the conversation where none leads it.
    #[test]
    fn v4_puts_the_request_tools_on_the_first_system_message() {
        let tools = [tool("ping")];
        let with_tools = params(Some(&tools), None);
        let conversation = v4(&[user("hi"), system("S")], &with_tools);
        assert_eq!(
            conversation,
            [
                json!({"role": "system", "content": "S", "tools": tools}),
                user("hi")
            ]
        );
        let conversation = v4(&[user("hi")], &with_tools);
        assert_eq!(
            conversation,
            [
                json!({"role": "system", "content": "", "tools": tools}),
                user("hi")
            ]
        );
    }

    /// The request's `response_format` is prompt text, as DeepSeek's API
    /// writes it: under V4 the JSON system prompt for `json_object` and the
    /// schema block for `json_schema` (an empty schema included), each a
    /// system message after the leading ones, joined to them by a blank
    /// line; under V4.1 the format rides on the first system message, one put
    /// ahead of the conversation where none leads it, for the encoder's
    /// `## Response Format:` block. A `text` format writes nothing.
    #[test]
    fn the_response_format_is_written_as_the_api_writes_it() {
        let schema = json!({"type": "object", "properties": {"a": {"type": "integer"}}});
        let json_object = with_format(json!({"type": "json_object"}));
        let json_schema = with_format(json!({"type": "json_schema",
                                             "json_schema": {"name": "r", "schema": schema}}));
        let empty_schema = with_format(json!({"type": "json_schema",
                                              "json_schema": {"name": "r", "schema": {}}}));
        let text = with_format(json!({"type": "text"}));
        let block = |schema: &str| {
            format!(
                "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema \
                 to reply:\n{schema}"
            )
        };
        let terse = [system("Be terse."), user("json please")];
        let bare = [user("json please")];

        let conversation = v4(&terse, &params(None, Some(&json_object)));
        assert_eq!(
            conversation,
            [
                system("Be terse."),
                system(&format!("\n\n{V4_JSON_OBJECT_PROMPT}")),
                user("json please")
            ]
        );
        let conversation = v4(&bare, &params(None, Some(&json_schema)));
        assert_eq!(
            conversation,
            [
                system(""),
                system(&block(
                    r#"{"type": "object", "properties": {"a": {"type": "integer"}}}"#
                )),
                user("json please")
            ]
        );
        let conversation = v4(&bare, &params(None, Some(&empty_schema)));
        assert_eq!(conversation[1], system(&block("{}")));
        assert!(matches!(
            v4_conversation(&terse, &params(None, Some(&text))),
            Cow::Borrowed(_)
        ));

        let (conversation, format) = v41_conversation(&bare, &params(None, Some(&json_object)));
        assert_eq!(conversation, [system(""), user("json please")]);
        assert_eq!(format, Some(json!({"type": "json_object"})));
        let (conversation, format) = v41_conversation(&terse, &params(None, Some(&json_schema)));
        assert_eq!(conversation, terse);
        assert_eq!(format.as_ref(), Some(&schema));
        assert!(v41_render(&terse, Some(&json_schema)).contains(&format!(
            "Be terse.{}<｜User｜>",
            block(r#"{"type": "object", "properties": {"a": {"type": "integer"}}}"#)
        )));
        assert_eq!(v41_conversation(&terse, &params(None, Some(&text))).1, None);
    }

    /// A system message after the final assistant turn re-opens a turn: the
    /// move (V4) or the drop (V4.1) would leave the assistant's turn final,
    /// closed with no turn opened, where DeepSeek's API opens one.
    #[test]
    fn a_trailing_system_message_after_the_assistant_reopens_a_turn() {
        let none = params(None, None);
        let reopened = [user("q"), assistant("Sure,"), system("")];
        assert_eq!(v4(&reopened, &none), reopened);
        assert_eq!(
            v4(&[user("q"), assistant("Sure,"), system("Be brief.")], &none),
            [
                system("Be brief."),
                user("q"),
                assistant("Sure,"),
                system("")
            ]
        );
        assert_eq!(v41_conversation(&reopened, &none).0, reopened);
    }

    /// A system message between two assistant turns leaves the later one its
    /// header, as deepseek-recipe renders the conversation (both thinking
    /// modes): under V4 the move leaves an empty system message in its
    /// place, which the encoder renders as that header, and under V4.1 an
    /// empty one stays rather than leave the two turns adjacent, which the
    /// encoder renders with no header between them. Before, V4's move left
    /// the turns adjacent and the later one lost its header.
    #[test]
    fn a_system_message_between_two_assistant_turns_leaves_the_later_one_its_header() {
        let none = params(None, None);
        let between = [
            user("Q"),
            assistant("A"),
            system("S"),
            assistant("B"),
            user("Q2"),
        ];
        assert_eq!(
            v4(&between, &none),
            [
                system("S"),
                user("Q"),
                assistant("A"),
                system(""),
                assistant("B"),
                user("Q2")
            ]
        );
        // deepseek-recipe's renders, from the leading system text on.
        for (mode, recipe) in [
            (
                ThinkingMode::Thinking,
                "S<｜User｜>Q<｜Assistant｜></think>A<｜end▁of▁sentence｜><｜Assistant｜></think>\
                 B<｜end▁of▁sentence｜><｜User｜>Q2<｜Assistant｜><think>",
            ),
            (
                ThinkingMode::Chat,
                "S<｜User｜>Q<｜Assistant｜></think>A<｜end▁of▁sentence｜><｜Assistant｜></think>\
                 B<｜end▁of▁sentence｜><｜User｜>Q2<｜Assistant｜></think>",
            ),
        ] {
            let render = v4_render(&between, mode);
            assert_eq!(
                render,
                format!("<｜begin▁of▁sentence｜>{recipe}"),
                "{mode:?}"
            );
        }
        let empty_between = [
            user("Q"),
            assistant("A"),
            system(""),
            assistant("B"),
            user("Q2"),
        ];
        assert_eq!(v4(&empty_between, &none), empty_between);
        assert_eq!(v41_conversation(&empty_between, &none).0, empty_between);
    }

    /// A conversation of empty system messages alone keeps one, as
    /// DeepSeek's API, which drops them, still opens the assistant's turn
    /// after the empty conversation: deepseek-recipe renders the generation
    /// header alone (after V4's effort prefix), as V4 renders a trailing
    /// empty system message, in both thinking modes. V4.1 renders one or
    /// several the same, a lone system message with no header after it (its
    /// encoder writes none there). Before, the drop emptied the conversation
    /// and the prompt was the BOS token alone; then each message was kept.
    #[test]
    fn a_conversation_of_empty_system_messages_keeps_one() {
        let none = params(None, None);
        let v41_marked = |messages: &[Value]| {
            let (conversation, _) = v41_conversation(messages, &none);
            deepseek_v41::render_messages(
                conversation,
                None,
                None,
                ThinkingMode::Thinking,
                &deepseek_v41::EncodeParams::default(),
            )
            .unwrap()
        };
        let lone = v41_marked(&[system("")]);
        assert_eq!(
            marks::strip(&lone),
            "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the \
             value, the more thorough the reasoning)\n\n"
        );
        assert!(!ends_with_generation_header(&lone));
        for messages in [
            vec![system("")],
            vec![system(""), system("")],
            vec![developer(""), system(""), developer("")],
        ] {
            assert_eq!(v4(&messages, &none), [system("")]);
            assert_eq!(v41_conversation(&messages, &none).0, [system("")]);
            for (mode, header) in [
                (ThinkingMode::Thinking, "<｜Assistant｜><think>"),
                (ThinkingMode::Chat, "<｜Assistant｜></think>"),
            ] {
                let render = v4_render(&messages, mode);
                assert_eq!(
                    render,
                    format!("<｜begin▁of▁sentence｜>{header}"),
                    "{messages:?}"
                );
            }
            assert_eq!(v41_marked(&messages), lone, "{messages:?}");
        }
        assert!(normalize_v4(&[system("")]).is_none());
        assert!(normalize_v41(&[system("")]).is_none());
    }

    /// Under V4.1 a system, developer or tool message whose content is a list
    /// of text parts alone reads as its text, the parts joined by a blank line
    /// as the encoder joins them: the gateway hands this encoder content parts
    /// as a list (V4's as a joined text), so a tool result an agent writes as
    /// text parts is reshaped as its all-string twin is and renders the same
    /// bytes, the developer message as a system message and the response
    /// format's block on it. A list that holds an image part is no text: the
    /// conversation stays as written. Before, a text-part tool result left
    /// the whole conversation as written.
    #[test]
    fn v41_reads_a_list_of_text_parts_as_its_text() {
        let json_object = with_format(json!({"type": "json_object"}));
        let conversation = |result: Value| {
            vec![
                developer("Be terse."),
                user("Weather in Paris?"),
                json!({"role": "assistant", "content": "", "tool_calls": [{
                    "id": "c1", "type": "function",
                    "function": {"name": "lookup_weather", "arguments": "{\"city\": \"Paris\"}"}
                }]}),
                json!({"role": "tool", "tool_call_id": "c1", "content": result}),
            ]
        };
        let parts = conversation(json!([
            {"type": "text", "text": "22"},
            {"type": "output_text", "text": "sunny"}
        ]));
        let twin = conversation(json!("22\n\nsunny"));
        assert!(!is_api_shaped(&parts) && is_api_shaped(&twin));
        let rendered = v41_render(&parts, Some(&json_object));
        assert_eq!(rendered, v41_render(&twin, Some(&json_object)));
        assert!(
            rendered.contains("<｜System｜>Be terse.\n\n## Response Format:")
                && !rendered.contains("<｜User｜>Be terse.")
                && rendered.contains("<tool_result>22\n\nsunny</tool_result>"),
            "{rendered}"
        );
        let (read, _) = v41_conversation(&parts, &params(None, None));
        assert_eq!(read, v41_conversation(&twin, &params(None, None)).0);

        let image = conversation(json!([{"type": "text", "text": "22"}, {"type": "image"}]));
        assert_eq!(
            v41_conversation(&image, &params(None, Some(&json_object))),
            (image.clone(), None)
        );
        assert!(v41_text_parts_as_text(&twin).is_none());
    }

    /// A conversation DeepSeek's API does not accept reaches the encoder as
    /// written, whatever the API would change in its API-shaped twin: no
    /// move, merge or drop, no developer-to-system rewrite and no response
    /// format; under V4 the request's tools are attached as the engine's
    /// wrapper attaches them. Each holds one message the API does not take.
    #[test]
    fn a_conversation_the_api_does_not_accept_is_left_as_written() {
        let tools = [tool("ping")];
        let json_object = with_format(json!({"type": "json_object"}));
        for odd in [
            json!({"role": "system", "content": "A.", "task": "query"}),
            json!({"role": "system", "content": "A.", "tools": [tool("own")]}),
            json!({"role": "developer", "content": [{"type": "text", "text": "Be brief"}, {"type": "image"}]}),
            json!({"role": "user", "content": "q", "content_blocks": [{"type": "text", "text": "x"}]}),
        ] {
            let messages = [
                user("hi"),
                odd.clone(),
                developer("B."),
                user("there"),
                system(""),
            ];
            assert!(matches!(
                v4_conversation(&messages, &params(None, Some(&json_object))),
                Cow::Borrowed(_)
            ));
            let mut attached = messages.to_vec();
            attach_tools(&mut attached, &tools);
            assert_eq!(
                v4(&messages, &params(Some(&tools), Some(&json_object))),
                attached,
                "{odd}"
            );
            assert_eq!(
                v41_conversation(&messages, &params(Some(&tools), Some(&json_object))),
                (messages.to_vec(), None),
                "{odd}"
            );
        }
        // A developer message of text parts, as a raw caller writes it, is no
        // string under V4 (the gateway joins the parts for this encoder);
        // V4.1 reads such parts as their text
        // (`v41_reads_a_list_of_text_parts_as_its_text`).
        let parts = [
            json!({"role": "developer", "content": [{"type": "text", "text": "Be brief"}]}),
            user("hi"),
        ];
        assert!(matches!(
            v4_conversation(&parts, &params(None, Some(&json_object))),
            Cow::Borrowed(_)
        ));
    }
}
