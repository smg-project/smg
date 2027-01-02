use std::{borrow::Cow, collections::HashMap, fmt, sync::Arc};

use serde::{
    de,
    ser::{SerializeSeq, SerializeStruct},
    Deserialize, Deserializer, Serialize, Serializer,
};
use serde_json::{Map, Value};
use validator::{Validate, ValidateArgs, ValidateRange, ValidationErrors};

use super::{
    common::{
        default_true, deserialize_null_as_empty_vec, deserialize_null_as_false,
        deserialize_null_as_true, empty_tool_name, invalid, invalid_at, is_false, is_true,
        json_type_name, on_field, push_custom_error, push_range_error, schema_validation_error,
        validate_json_schema_shape, validate_logit_bias, validate_stop_limit, CachePartition,
        ChatLogProbs, ContentPart, Function, FunctionCall, FunctionCallResponse, FunctionChoice,
        GenerationRequest, ResponseFormat, StreamOptions, StringOrArray, Tool, ToolCall,
        ToolCallDelta, ToolChoice, ToolChoiceValue, ToolReference, Usage,
    },
    sampling_params::{validate_top_k_value, validate_top_p_value},
};
use crate::{
    builders::{ChatCompletionResponseBuilder, ChatCompletionStreamResponseBuilder},
    ext::kimi::{DeclaredTools, KimiAssistantExt, KimiDeveloperExt, KimiSystemExt, KimiUserExt},
    profile::ProviderProfile,
    routing_marker::{
        fnv1a, fold_members, fold_sampled, fold_url, push_marker, FNV_OFFSET, PART_DIGEST_BYTES,
        PART_MARKERS_A_REQUEST,
    },
    strict_value::StrictValue,
    validated::Normalizable,
};

/// One message of a chat conversation, tagged by its `role` (system, user,
/// assistant, tool, function, developer or root), carrying the content and
/// fields that role has.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "role")]
pub enum ChatMessage {
    #[serde(rename = "system")]
    System {
        /// Defaults to empty text: K3 tools-only system messages omit content entirely
        #[serde(default)]
        content: MessageContent,
        name: Option<String>,
        #[serde(flatten)]
        ext: KimiSystemExt,
    },
    #[serde(rename = "user")]
    User {
        content: MessageContent,
        name: Option<String>,
        #[serde(flatten)]
        #[schemars(skip)]
        ext: KimiUserExt,
    },
    /// An earlier model turn, replayed by the client. The refusal, the audio
    /// reference and the deprecated function call are carried as the client
    /// sent them, for an upstream that reads them; the gRPC chat template
    /// never sees them, as the engines' own chat utils leave them out.
    ///
    /// The variant is the largest of the enum, so its room is every turn's:
    /// the deprecated function call and the provider extension ride behind a
    /// pointer each, which keeps a turn under 192 bytes (a history of four
    /// turns in the allocator's 768-byte class, of eight in the 1,536 one).
    #[serde(rename = "assistant")]
    Assistant {
        content: Option<MessageContent>,
        refusal: Option<String>,
        name: Option<String>,
        audio: Option<ChatAssistantAudio>,
        tool_calls: Option<Vec<ToolCall>>,
        function_call: Option<Box<FunctionCallResponse>>,
        /// Reasoning content for O1-style models (an engine extension), read
        /// from `reasoning_content` or `reasoning`; see [`AssistantReasoning`].
        #[serde(flatten)]
        reasoning: AssistantReasoning,
        #[serde(flatten)]
        #[schemars(skip)]
        ext: KimiAssistantExt,
    },
    #[serde(rename = "tool")]
    Tool {
        content: MessageContent,
        tool_call_id: String,
    },
    /// The deprecated function result: its content is a string or null, as
    /// the public API has it, and the key is required there, so a `null`
    /// stays on the wire when the request is written back for an upstream.
    #[serde(rename = "function")]
    Function {
        #[serialize_always]
        content: Option<String>,
        name: String,
    },
    #[serde(rename = "developer")]
    Developer {
        content: MessageContent,
        name: Option<String>,
        #[serde(flatten)]
        ext: KimiDeveloperExt,
    },
    /// MiniMax extension: top-priority instruction message, above system.
    /// Hoisted to the front for dispatch (several merge into one), where the
    /// chat template reads it; a template without a root branch gets it as
    /// the leading system message. Rejected by other profiles.
    ///
    /// The vendor's chat templates read a date and a location off this
    /// message beside its content and print one line for each behind the
    /// text of the slot it fills. Both are plain fields with a default, not
    /// a flattened struct: a variant with a flattened field is no longer
    /// read from the array form of a message, which this one is. A date or
    /// a location that is no string is dropped, as a key the message does
    /// not know is: the request is not refused for it.
    #[serde(rename = "root")]
    Root {
        content: MessageContent,
        name: Option<String>,
        /// The text behind `Current date: ` in the rendered prompt.
        #[serde(default, deserialize_with = "crate::chat::deserialize_text_or_none")]
        current_date: Option<String>,
        /// The text behind `Current location: ` in the rendered prompt.
        #[serde(default, deserialize_with = "crate::chat::deserialize_text_or_none")]
        current_location: Option<String>,
    },
}

/// The audio answer of an earlier assistant turn, referred to by its id: the
/// history carries the reference, not the audio.
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
pub struct ChatAssistantAudio {
    pub id: String,
}

/// The reasoning text of an assistant message on input. It is read from
/// `reasoning_content` (the key this crate writes) or from `reasoning` (the key
/// of vLLM and OpenRouter). Agent clients send some messages with both keys.
/// One key, or both keys with the same text, gives that text. Both keys with
/// different text are refused as a value (`invalid_value`): the gateway cannot
/// know which text the model produced. An empty text does not count and cannot
/// disagree. A serde alias between the two keys refused a message with both as
/// a duplicate field (#5092).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, schemars::JsonSchema)]
pub struct AssistantReasoning {
    /// Reasoning content for O1-style models (an engine extension). The
    /// `reasoning` key is accepted on input too.
    #[serde(rename = "reasoning_content", skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}

#[cold]
#[inline(never)]
fn reasoning_disagree_error<E: de::Error>() -> E {
    // Opens with serde's words, so the public code is `invalid_value`.
    de::Error::custom(
        "invalid value: `reasoning_content` and `reasoning` disagree; \
         send one of them, or the same text in both",
    )
}

impl AssistantReasoning {
    #[inline]
    fn from_pair<E: de::Error>(
        reasoning_content: Option<String>,
        reasoning: Option<String>,
    ) -> Result<Self, E> {
        let text = match (reasoning_content, reasoning) {
            (Some(content), Some(alias))
                if !content.is_empty() && !alias.is_empty() && content != alias =>
            {
                return Err(reasoning_disagree_error());
            }
            (Some(content), Some(alias)) => Some(if content.is_empty() { alias } else { content }),
            (Some(text), None) | (None, Some(text)) => Some(text),
            (None, None) => None,
        };
        Ok(AssistantReasoning { text })
    }
}

// Direct `ByKind` readers for `ChatMessage`: one shared `User`/`System` reader
// with outlined rare fields and non-inlined cold variants keeps `push_of_kind`
// compact while preserving exact derived `Deserialize` parity.
pub(crate) enum ChatMessageKind {
    System,
    User,
    Assistant,
    Tool,
    Function,
    Developer,
    Root,
}

impl<'de> Deserialize<'de> for ChatMessageKind {
    #[inline(always)]
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct KindVisitor;

        impl de::Visitor<'_> for KindVisitor {
            type Value = ChatMessageKind;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("variant identifier")
            }

            #[inline(always)]
            fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
                match value {
                    "user" => Ok(ChatMessageKind::User),
                    "system" => Ok(ChatMessageKind::System),
                    "assistant" => Ok(ChatMessageKind::Assistant),
                    "tool" => Ok(ChatMessageKind::Tool),
                    other => parse_cold_chat_role(other),
                }
            }
        }

        deserializer.deserialize_identifier(KindVisitor)
    }
}

#[cold]
#[inline(never)]
fn parse_cold_chat_role<E: de::Error>(value: &str) -> Result<ChatMessageKind, E> {
    const VARIANTS: &[&str] = &[
        "system",
        "user",
        "assistant",
        "tool",
        "function",
        "developer",
        "root",
    ];
    match value {
        "developer" => Ok(ChatMessageKind::Developer),
        "function" => Ok(ChatMessageKind::Function),
        "root" => Ok(ChatMessageKind::Root),
        _ => Err(de::Error::unknown_variant(value, VARIANTS)),
    }
}

enum OtherChatRole {
    Assistant,
    Tool,
    Function,
    Developer,
    Root,
}

#[inline(never)]
fn push_other_chat_message<'de, D: Deserializer<'de>, S: crate::kind_read::Sink<ChatMessage>>(
    role: OtherChatRole,
    rest: D,
    out: &mut S,
    fit: bool,
) -> Result<(), D::Error> {
    use crate::kind_read::MapOnly;

    match role {
        OtherChatRole::Assistant => push_assistant_message(MapOnly(rest), out, fit),
        OtherChatRole::Tool => push_tool_message(rest, out, fit),
        OtherChatRole::Function => push_function_message(rest, out, fit),
        OtherChatRole::Developer => push_developer_message(MapOnly(rest), out, fit),
        OtherChatRole::Root => push_root_message(rest, out, fit),
    }
}

impl crate::kind_read::ByKind for ChatMessage {
    const KEY: &'static str = "role";
    const EXPECTING: &'static str = "internally tagged enum ChatMessage";
    type Kind = ChatMessageKind;

    #[inline]
    fn push_of_kind<'de, D: Deserializer<'de>, S: crate::kind_read::Sink<Self>>(
        kind: ChatMessageKind,
        rest: D,
        out: &mut S,
        fit: bool,
    ) -> Result<(), D::Error> {
        use crate::kind_read::MapOnly;

        match kind {
            ChatMessageKind::User => push_user_or_system_message(MapOnly(rest), true, out, fit),
            ChatMessageKind::System => push_user_or_system_message(MapOnly(rest), false, out, fit),
            ChatMessageKind::Assistant => {
                push_other_chat_message(OtherChatRole::Assistant, rest, out, fit)
            }
            ChatMessageKind::Tool => push_other_chat_message(OtherChatRole::Tool, rest, out, fit),
            ChatMessageKind::Function => {
                push_other_chat_message(OtherChatRole::Function, rest, out, fit)
            }
            ChatMessageKind::Developer => {
                push_other_chat_message(OtherChatRole::Developer, rest, out, fit)
            }
            ChatMessageKind::Root => push_other_chat_message(OtherChatRole::Root, rest, out, fit),
        }
    }
}

const _: fn(&ChatMessage) = |msg| match msg {
    ChatMessage::System {
        content: _,
        name: _,
        ext: KimiSystemExt { tools: _ },
    }
    | ChatMessage::User {
        content: _,
        name: _,
        ext: KimiUserExt { tools: _ },
    }
    | ChatMessage::Assistant {
        content: _,
        refusal: _,
        name: _,
        audio: _,
        tool_calls: _,
        function_call: _,
        reasoning: AssistantReasoning { text: _ },
        ext: KimiAssistantExt { tools: _ },
    }
    | ChatMessage::Tool {
        content: _,
        tool_call_id: _,
    }
    | ChatMessage::Function {
        content: _,
        name: _,
    }
    | ChatMessage::Developer {
        content: _,
        name: _,
        ext: KimiDeveloperExt { tools: _ },
    }
    | ChatMessage::Root {
        content: _,
        name: _,
        current_date: _,
        current_location: _,
    } => {}
};

enum ContentNameToolsField {
    Content,
    Name,
    Tools,
    Other,
}

// Parameterized by `A` so `kind_read::hand_key` and `Rest::next_key_seed` each
// get a single-caller monomorphization per deserializer and inline cleanly.
struct UserSystemKeySeed<A>(std::marker::PhantomData<fn() -> A>);

impl<'de, A> de::DeserializeSeed<'de> for UserSystemKeySeed<A> {
    type Value = ContentNameToolsField;

    #[inline(always)]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_identifier(self)
    }
}

impl<'de, A> de::Visitor<'de> for UserSystemKeySeed<A> {
    type Value = ContentNameToolsField;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("field identifier")
    }

    #[inline(always)]
    fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
        Ok(match value {
            "content" => ContentNameToolsField::Content,
            "name" => ContentNameToolsField::Name,
            "tools" => ContentNameToolsField::Tools,
            _ => ContentNameToolsField::Other,
        })
    }
}

enum ColdMessageTools {
    None,
    User(Option<Value>),
    System(Option<DeclaredTools>),
}

#[cold]
#[inline(never)]
fn read_cold_user_or_system_tools<'de, A: de::MapAccess<'de>>(
    map: &mut A,
    seen: &mut u8,
    is_user: bool,
    tools: &mut ColdMessageTools,
) -> Result<(), A::Error> {
    if *seen & 2 != 0 {
        return Err(de::Error::duplicate_field("tools"));
    }
    *seen |= 2;
    *tools = if is_user {
        ColdMessageTools::User(map.next_value()?)
    } else {
        ColdMessageTools::System(map.next_value()?)
    };
    Ok(())
}

#[cold]
#[inline(never)]
fn skip_unknown_message_field<'de, A: de::MapAccess<'de>>(map: &mut A) -> Result<(), A::Error> {
    map.next_value::<de::IgnoredAny>()?;
    Ok(())
}

#[cold]
#[inline(never)]
fn push_message_with_cold_tools<S: crate::kind_read::Sink<ChatMessage>>(
    content: MessageContent,
    name: Option<String>,
    tools: ColdMessageTools,
    out: &mut S,
    fit: bool,
) {
    let out = out.ensure_vec(fit);
    match tools {
        ColdMessageTools::User(tools) => crate::kind_read::Sink::push(
            out,
            ChatMessage::User {
                content,
                name,
                ext: KimiUserExt { tools },
            },
            false,
        ),
        ColdMessageTools::System(tools) => crate::kind_read::Sink::push(
            out,
            ChatMessage::System {
                content,
                name,
                ext: KimiSystemExt { tools },
            },
            false,
        ),
        ColdMessageTools::None => crate::kind_read::Sink::push(
            out,
            ChatMessage::System {
                content,
                name,
                ext: KimiSystemExt { tools: None },
            },
            false,
        ),
    }
}

#[inline(never)]
fn push_user_or_system_message<
    'de,
    D: Deserializer<'de>,
    S: crate::kind_read::Sink<ChatMessage>,
>(
    rest: D,
    is_user: bool,
    out: &mut S,
    fit: bool,
) -> Result<(), D::Error> {
    struct UserSystemVisitor<'a, S> {
        is_user: bool,
        out: &'a mut S,
        fit: bool,
    }

    impl<'de, S: crate::kind_read::Sink<ChatMessage>> de::Visitor<'de> for UserSystemVisitor<'_, S> {
        type Value = ();

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str(if self.is_user {
                "a user chat message"
            } else {
                "a system chat message"
            })
        }

        #[inline(always)]
        fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            let is_user = self.is_user;
            let mut seen: u8 = 0;
            let mut content: Option<MessageContent> = None;
            let mut name: Option<String> = None;
            let mut tools = ColdMessageTools::None;

            while let Some(key) =
                map.next_key_seed(UserSystemKeySeed::<A>(std::marker::PhantomData))?
            {
                match key {
                    ContentNameToolsField::Content => {
                        if content.is_some() {
                            return Err(de::Error::duplicate_field("content"));
                        }
                        content = Some(map.next_value()?);
                    }
                    ContentNameToolsField::Name => {
                        if seen & 1 != 0 {
                            return Err(de::Error::duplicate_field("name"));
                        }
                        seen |= 1;
                        name = map.next_value()?;
                    }
                    ContentNameToolsField::Tools => {
                        read_cold_user_or_system_tools(&mut map, &mut seen, is_user, &mut tools)?;
                    }
                    ContentNameToolsField::Other => {
                        skip_unknown_message_field(&mut map)?;
                    }
                }
            }

            let content = if is_user {
                content.ok_or_else(|| de::Error::missing_field("content"))?
            } else {
                content.unwrap_or_default()
            };
            if !matches!(tools, ColdMessageTools::None) {
                push_message_with_cold_tools(content, name, tools, self.out, self.fit);
                return Ok(());
            }
            let out = self.out.ensure_vec(self.fit);
            if is_user {
                crate::kind_read::Sink::push(
                    out,
                    ChatMessage::User {
                        content,
                        name,
                        ext: KimiUserExt { tools: None },
                    },
                    false,
                );
            } else {
                crate::kind_read::Sink::push(
                    out,
                    ChatMessage::System {
                        content,
                        name,
                        ext: KimiSystemExt { tools: None },
                    },
                    false,
                );
            }
            Ok(())
        }
    }

    rest.deserialize_map(UserSystemVisitor { is_user, out, fit })
}

#[cold]
#[inline(never)]
fn dup_message_field<E: de::Error>(name: &'static str) -> E {
    de::Error::duplicate_field(name)
}

#[cold]
#[inline(never)]
fn missing_message_field<E: de::Error>(name: &'static str) -> E {
    de::Error::missing_field(name)
}

enum AssistantField {
    Content,
    ToolCalls,
    Refusal,
    Name,
    Audio,
    FunctionCall,
    ReasoningContent,
    Reasoning,
    Tools,
    Other,
}

struct AssistantKeySeed<A>(std::marker::PhantomData<fn() -> A>);

impl<'de, A> de::DeserializeSeed<'de> for AssistantKeySeed<A> {
    type Value = AssistantField;

    #[inline(always)]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_identifier(self)
    }
}

impl<'de, A> de::Visitor<'de> for AssistantKeySeed<A> {
    type Value = AssistantField;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("field identifier")
    }

    #[inline(always)]
    fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
        Ok(match value {
            "content" => AssistantField::Content,
            "tool_calls" => AssistantField::ToolCalls,
            "refusal" => AssistantField::Refusal,
            "name" => AssistantField::Name,
            "audio" => AssistantField::Audio,
            "function_call" => AssistantField::FunctionCall,
            "reasoning_content" => AssistantField::ReasoningContent,
            "reasoning" => AssistantField::Reasoning,
            "tools" => AssistantField::Tools,
            _ => AssistantField::Other,
        })
    }
}

#[cold]
#[inline(never)]
fn read_rare_assistant_field<'de, A: de::MapAccess<'de>>(
    map: &mut A,
    field: AssistantField,
    seen: u16,
    audio: &mut Option<ChatAssistantAudio>,
    function_call: &mut Option<Box<FunctionCallResponse>>,
    tools: &mut Option<Box<Value>>,
) -> Result<u16, A::Error> {
    let (bit, label) = match field {
        AssistantField::Audio => (1 << 4, "audio"),
        AssistantField::FunctionCall => (1 << 5, "function_call"),
        AssistantField::Tools => (1 << 8, "tools"),
        _ => {
            skip_unknown_message_field(map)?;
            return Ok(seen);
        }
    };
    if seen & bit != 0 {
        return Err(dup_message_field(label));
    }
    match field {
        AssistantField::Audio => crate::embedding::write_fresh_field(audio, map.next_value()?),
        AssistantField::FunctionCall => {
            crate::embedding::write_fresh_field(function_call, map.next_value()?);
        }
        AssistantField::Tools => crate::embedding::write_fresh_field(tools, map.next_value()?),
        _ => {}
    }
    Ok(seen | bit)
}

#[inline(never)]
fn push_assistant_message<'de, D: Deserializer<'de>, S: crate::kind_read::Sink<ChatMessage>>(
    rest: D,
    out: &mut S,
    fit: bool,
) -> Result<(), D::Error> {
    struct FittedToolCalls(Option<Vec<ToolCall>>);

    impl<'de> Deserialize<'de> for FittedToolCalls {
        #[inline]
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            crate::kind_read::fitted(deserializer).map(Self)
        }
    }

    struct AssistantVisitor<'a, S> {
        out: &'a mut S,
        fit: bool,
    }

    impl<'de, S: crate::kind_read::Sink<ChatMessage>> de::Visitor<'de> for AssistantVisitor<'_, S> {
        type Value = ();

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("an assistant chat message")
        }

        #[inline(always)]
        fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            let mut seen: u16 = 0;
            let mut content: Option<MessageContent> = None;
            let mut tool_calls: Option<Vec<ToolCall>> = None;
            let mut refusal: Option<String> = None;
            let mut name: Option<String> = None;
            let mut audio: Option<ChatAssistantAudio> = None;
            let mut function_call: Option<Box<FunctionCallResponse>> = None;
            let mut reasoning_content: Option<String> = None;
            let mut reasoning: Option<String> = None;
            let mut tools: Option<Box<Value>> = None;

            while let Some(key) =
                map.next_key_seed(AssistantKeySeed::<A>(std::marker::PhantomData))?
            {
                match key {
                    AssistantField::Content => {
                        if seen & 1 != 0 {
                            return Err(dup_message_field("content"));
                        }
                        seen |= 1;
                        crate::embedding::write_fresh_field(&mut content, map.next_value()?);
                    }
                    AssistantField::ToolCalls => {
                        if seen & 2 != 0 {
                            return Err(dup_message_field("tool_calls"));
                        }
                        seen |= 2;
                        crate::embedding::write_fresh_field(
                            &mut tool_calls,
                            map.next_value::<FittedToolCalls>()?.0,
                        );
                    }
                    AssistantField::Refusal
                    | AssistantField::Name
                    | AssistantField::ReasoningContent
                    | AssistantField::Reasoning => {
                        let (bit, label, slot) = match key {
                            AssistantField::Refusal => (1 << 2, "refusal", &mut refusal),
                            AssistantField::Name => (1 << 3, "name", &mut name),
                            AssistantField::ReasoningContent => {
                                (1 << 6, "reasoning_content", &mut reasoning_content)
                            }
                            _ => (1 << 7, "reasoning", &mut reasoning),
                        };
                        if seen & bit != 0 {
                            return Err(dup_message_field(label));
                        }
                        seen |= bit;
                        crate::embedding::write_fresh_field(slot, map.next_value()?);
                    }
                    other => {
                        seen = read_rare_assistant_field(
                            &mut map,
                            other,
                            seen,
                            &mut audio,
                            &mut function_call,
                            &mut tools,
                        )?;
                    }
                }
            }

            let reasoning = if seen & ((1 << 6) | (1 << 7)) != 0 {
                AssistantReasoning::from_pair(reasoning_content, reasoning)?
            } else {
                AssistantReasoning { text: None }
            };
            let out = self.out.ensure_vec(self.fit);
            crate::kind_read::Sink::push(
                out,
                ChatMessage::Assistant {
                    content,
                    refusal,
                    name,
                    audio,
                    tool_calls,
                    function_call,
                    reasoning,
                    ext: KimiAssistantExt { tools },
                },
                false,
            );
            Ok(())
        }
    }

    rest.deserialize_map(AssistantVisitor { out, fit })
}

enum ToolField {
    Content,
    ToolCallId,
    Other,
}

struct ToolKeySeed<A>(std::marker::PhantomData<fn() -> A>);

impl<'de, A> de::DeserializeSeed<'de> for ToolKeySeed<A> {
    type Value = ToolField;

    #[inline(always)]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_identifier(self)
    }
}

impl<'de, A> de::Visitor<'de> for ToolKeySeed<A> {
    type Value = ToolField;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("field identifier")
    }

    #[inline(always)]
    fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
        Ok(match value {
            "content" => ToolField::Content,
            "tool_call_id" => ToolField::ToolCallId,
            _ => ToolField::Other,
        })
    }
}

#[inline(never)]
fn push_tool_message<'de, D: Deserializer<'de>, S: crate::kind_read::Sink<ChatMessage>>(
    rest: D,
    out: &mut S,
    fit: bool,
) -> Result<(), D::Error> {
    struct ToolVisitor<'a, S> {
        out: &'a mut S,
        fit: bool,
    }

    impl<'de, S: crate::kind_read::Sink<ChatMessage>> de::Visitor<'de> for ToolVisitor<'_, S> {
        type Value = ();

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a tool chat message")
        }

        #[inline(always)]
        fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            let mut content: Option<MessageContent> = None;
            let mut tool_call_id: Option<String> = None;

            while let Some(key) = map.next_key_seed(ToolKeySeed::<A>(std::marker::PhantomData))? {
                match key {
                    ToolField::Content => {
                        if content.is_some() {
                            return Err(dup_message_field("content"));
                        }
                        crate::embedding::write_fresh_field(&mut content, Some(map.next_value()?));
                    }
                    ToolField::ToolCallId => {
                        if tool_call_id.is_some() {
                            return Err(dup_message_field("tool_call_id"));
                        }
                        crate::embedding::write_fresh_field(
                            &mut tool_call_id,
                            Some(map.next_value()?),
                        );
                    }
                    ToolField::Other => skip_unknown_message_field(&mut map)?,
                }
            }

            let content = content.ok_or_else(|| missing_message_field("content"))?;
            let tool_call_id = tool_call_id.ok_or_else(|| missing_message_field("tool_call_id"))?;
            let out = self.out.ensure_vec(self.fit);
            crate::kind_read::Sink::push(
                out,
                ChatMessage::Tool {
                    content,
                    tool_call_id,
                },
                false,
            );
            Ok(())
        }
        #[cold]
        fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let content = seq
                .next_element()?
                .ok_or_else(|| de::Error::invalid_length(0, &self))?;
            let tool_call_id = seq
                .next_element()?
                .ok_or_else(|| de::Error::invalid_length(1, &self))?;
            let out = self.out.ensure_vec(self.fit);
            crate::kind_read::Sink::push(
                out,
                ChatMessage::Tool {
                    content,
                    tool_call_id,
                },
                false,
            );
            Ok(())
        }
    }

    rest.deserialize_struct(
        "Tool",
        &["content", "tool_call_id"],
        ToolVisitor { out, fit },
    )
}

#[cold]
#[inline(never)]
fn push_function_message<'de, D: Deserializer<'de>, S: crate::kind_read::Sink<ChatMessage>>(
    rest: D,
    out: &mut S,
    fit: bool,
) -> Result<(), D::Error> {
    #[derive(Deserialize)]
    struct FunctionFields {
        content: Option<String>,
        name: String,
    }
    let fields = FunctionFields::deserialize(rest)?;
    let out = out.ensure_vec(fit);
    crate::kind_read::Sink::push(
        out,
        ChatMessage::Function {
            content: fields.content,
            name: fields.name,
        },
        false,
    );
    Ok(())
}

#[cold]
#[inline(never)]
fn push_developer_message<'de, D: Deserializer<'de>, S: crate::kind_read::Sink<ChatMessage>>(
    rest: D,
    out: &mut S,
    fit: bool,
) -> Result<(), D::Error> {
    #[derive(Deserialize)]
    struct DeveloperFields {
        content: MessageContent,
        name: Option<String>,
        tools: Option<DeclaredTools>,
    }
    let fields = DeveloperFields::deserialize(rest)?;
    let out = out.ensure_vec(fit);
    crate::kind_read::Sink::push(
        out,
        ChatMessage::Developer {
            content: fields.content,
            name: fields.name,
            ext: KimiDeveloperExt {
                tools: fields.tools,
            },
        },
        false,
    );
    Ok(())
}

#[cold]
#[inline(never)]
fn push_root_message<'de, D: Deserializer<'de>, S: crate::kind_read::Sink<ChatMessage>>(
    rest: D,
    out: &mut S,
    fit: bool,
) -> Result<(), D::Error> {
    #[derive(Deserialize)]
    struct RootFields {
        content: MessageContent,
        name: Option<String>,
        #[serde(default, deserialize_with = "crate::chat::deserialize_text_or_none")]
        current_date: Option<String>,
        #[serde(default, deserialize_with = "crate::chat::deserialize_text_or_none")]
        current_location: Option<String>,
    }
    let fields = RootFields::deserialize(rest)?;
    let out = out.ensure_vec(fit);
    crate::kind_read::Sink::push(
        out,
        ChatMessage::Root {
            content: fields.content,
            name: fields.name,
            current_date: fields.current_date,
            current_location: fields.current_location,
        },
        false,
    );
    Ok(())
}

/// Reads each key by its own name, with no alias between them.
/// `deserialize_struct` names the two keys. Under `#[serde(flatten)]` serde then
/// gives this reader only those keys; the provider extension keeps its own.
/// Mirror any key or serde change in `push_assistant_message`.
impl<'de> Deserialize<'de> for AssistantReasoning {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        const FIELDS: &[&str] = &["reasoning_content", "reasoning"];

        #[derive(Deserialize)]
        #[serde(field_identifier, rename_all = "snake_case")]
        enum Field {
            ReasoningContent,
            Reasoning,
            #[serde(other)]
            Other,
        }

        struct ReasoningVisitor;

        impl<'de> de::Visitor<'de> for ReasoningVisitor {
            type Value = AssistantReasoning;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("an assistant message's reasoning")
            }

            fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut reasoning_content: Option<Option<String>> = None;
                let mut reasoning: Option<Option<String>> = None;
                while let Some(key) = map.next_key()? {
                    match key {
                        Field::ReasoningContent => {
                            if reasoning_content.is_some() {
                                return Err(de::Error::duplicate_field("reasoning_content"));
                            }
                            reasoning_content = Some(map.next_value()?);
                        }
                        Field::Reasoning => {
                            if reasoning.is_some() {
                                return Err(de::Error::duplicate_field("reasoning"));
                            }
                            reasoning = Some(map.next_value()?);
                        }
                        Field::Other => {
                            map.next_value::<de::IgnoredAny>()?;
                        }
                    }
                }
                AssistantReasoning::from_pair(reasoning_content.flatten(), reasoning.flatten())
            }
        }

        deserializer.deserialize_struct("AssistantReasoning", FIELDS, ReasoningVisitor)
    }
}

/// A message's content as the wire carries it: one text string, or a list of
/// typed parts (text, image, audio, video, refusal).
#[derive(Debug, Clone, Serialize, PartialEq, schemars::JsonSchema)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

#[cold]
#[inline(never)]
fn duplicate_field_reason_at<E: de::Error>(index: usize, error: E) -> E {
    let reason = error.to_string();
    if reason.starts_with("duplicate field `") {
        de::Error::custom(format!("{reason}, in `content[{index}]`"))
    } else {
        error
    }
}

#[cold]
#[inline(never)]
fn part_error_at<E: de::Error>(index: usize, error: &serde_json::Error) -> E {
    de::Error::custom(part_reason_at(index, error))
}

#[cold]
#[inline(never)]
fn non_object_part<E: de::Error>(index: usize, value: Value) -> Result<ContentPart, E> {
    serde_json::from_value(value).map_err(|error| part_error_at(index, &error))
}

/// A string is the text, a list is the parts. A part's refusal is kept as
/// the refusal, under the part's place in the list (`content[1]`): a derived
/// untagged read would replace it with its own generic words, and serde's
/// path stops at the message a tagged enum buffers. Each part is buffered by
/// the strict value reader: the plain one keeps the last of a repeated key,
/// and the typed read after it would never see the repeat.
impl<'de> Deserialize<'de> for MessageContent {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ContentVisitor;

        impl<'de> de::Visitor<'de> for ContentVisitor {
            type Value = MessageContent;

            fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
                formatter.write_str("a string or a list of content parts")
            }

            #[inline(always)]
            fn visit_borrowed_str<E: de::Error>(self, text: &'de str) -> Result<Self::Value, E> {
                Ok(MessageContent::Text(text.to_owned()))
            }

            #[inline(always)]
            fn visit_str<E: de::Error>(self, text: &str) -> Result<Self::Value, E> {
                Ok(MessageContent::Text(text.to_owned()))
            }

            #[inline(always)]
            fn visit_string<E: de::Error>(self, text: String) -> Result<Self::Value, E> {
                Ok(MessageContent::Text(text))
            }

            fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut parts = Vec::new();
                loop {
                    let next = seq
                        .next_element_seed(StrictValue)
                        .map_err(|error| duplicate_field_reason_at(parts.len(), error))?;
                    let Some(value) = next else { break };
                    let part = match value {
                        Value::Object(fields) => ContentPart::from_fields(fields)
                            .map_err(|error| part_error_at(parts.len(), &error))?,
                        other => non_object_part(parts.len(), other)?,
                    };
                    parts.push(part);
                }
                Ok(MessageContent::Parts(parts))
            }
        }

        deserializer.deserialize_any(ContentVisitor)
    }
}

/// A part's refusal under its place in the list, in serde's own path form,
/// so the reason keeps its opening words (the public code reads them) and
/// the field its path: `missing field `image_url.url`` at the second part is
/// `missing field `content[1].image_url.url``, `..., in `image_url`` is
/// `..., in `content[1].image_url``, a reason naming no body ends
/// `, in `content[1]``.
#[cold]
#[inline(never)]
fn part_reason_at(index: usize, error: &serde_json::Error) -> String {
    let reason = error.to_string();
    if let Some(field) = reason.strip_prefix("missing field `") {
        return format!("missing field `content[{index}].{field}");
    }
    // The suffix a known part appends ends in a backtick; serde's own tail (`expected ...`) never
    // does, so a value the client sent that happens to hold ", in `" cannot move the split.
    match reason
        .rsplit_once(", in `")
        .filter(|(_, body)| body.ends_with('`'))
    {
        Some((head, body)) => format!("{head}, in `content[{index}].{body}"),
        None => format!("{reason}, in `content[{index}]`"),
    }
}

impl Default for MessageContent {
    fn default() -> Self {
        MessageContent::Text(String::new())
    }
}

impl MessageContent {
    /// Returns the text content, cloning only when necessary.
    /// For simple text, returns a clone of the string.
    /// For parts, concatenates text parts with spaces.
    pub fn to_simple_string(&self) -> String {
        match self {
            MessageContent::Text(text) => text.clone(),
            MessageContent::Parts(parts) => {
                let mut result = String::new();
                let mut first = true;
                for text in parts.iter().filter_map(ContentPart::text) {
                    if !first {
                        result.push(' ');
                    }
                    result.push_str(text);
                    first = false;
                }
                result
            }
        }
    }

    /// Appends text content directly to a buffer, avoiding intermediate allocations.
    /// Returns true if any content was appended.
    #[inline]
    pub fn append_text_to(&self, buffer: &mut String) -> bool {
        match self {
            MessageContent::Text(text) => {
                if text.is_empty() {
                    false
                } else {
                    buffer.push_str(text);
                    true
                }
            }
            MessageContent::Parts(parts) => {
                let mut appended = false;
                for text in parts.iter().filter_map(ContentPart::text) {
                    if !text.is_empty() {
                        if appended {
                            buffer.push(' ');
                        }
                        buffer.push_str(text);
                        appended = true;
                    }
                }
                appended
            }
        }
    }

    /// Returns true if this content contains any non-empty text.
    #[inline]
    pub fn has_text(&self) -> bool {
        match self {
            MessageContent::Text(text) => !text.is_empty(),
            MessageContent::Parts(parts) => parts
                .iter()
                .filter_map(ContentPart::text)
                .any(|text| !text.is_empty()),
        }
    }
}

/// A request to the chat completions route: the conversation so far, the model,
/// and the sampling, tool, response-format and streaming parameters, validated
/// together before dispatch.
#[serde_with::skip_serializing_none]
// `Deserialize` is hand-written in `chat_request_optional_fields!` and ignores
// field-level `#[serde(...)]` deserialize rules (kept out of `///` for OpenAPI).
#[derive(Debug, Clone, Serialize, Default, schemars::JsonSchema)]
pub struct ChatCompletionRequest {
    /// A list of messages comprising the conversation so far
    #[serde(deserialize_with = "crate::kind_read::list")]
    pub messages: Vec<ChatMessage>,

    /// ID of the model to use
    pub model: String,

    /// Number between -2.0 and 2.0. Positive values penalize new tokens based on their existing frequency in the text so far
    #[schemars(range(min = -2.0, max = 2.0))]
    pub frequency_penalty: Option<f32>,

    /// Deprecated: Replaced by tool_choice
    #[deprecated(note = "Use tool_choice instead")]
    pub function_call: Option<FunctionCall>,

    /// Deprecated: Replaced by tools
    #[deprecated(note = "Use tools instead")]
    pub functions: Option<Vec<Function>>,

    /// Modify the likelihood of specified tokens appearing in the completion:
    /// token id to a bias in -100..=100, applied by the engine's sampler
    #[serde(serialize_with = "crate::common::serialize_with_sorted_keys")]
    pub logit_bias: Option<HashMap<String, f32>>,

    /// Whether to return log probabilities of the output tokens
    #[serde(default, deserialize_with = "deserialize_null_as_false")]
    pub logprobs: bool,

    /// Deprecated: Replaced by max_completion_tokens
    #[deprecated(note = "Use max_completion_tokens instead")]
    #[schemars(range(min = 1))]
    pub max_tokens: Option<u32>,

    /// An upper bound for the number of tokens that can be generated for a completion
    #[schemars(range(min = 1))]
    pub max_completion_tokens: Option<u32>,

    /// Developer-defined tags and values used for filtering completions in the dashboard
    #[serde(serialize_with = "crate::common::serialize_with_sorted_keys")]
    pub metadata: Option<HashMap<String, String>>,

    /// Output types that you would like the model to generate for this request
    pub modalities: Option<Vec<String>>,

    /// Whether to return audio output.
    pub return_audio: Option<bool>,

    /// How many chat completion choices to generate for each input message (1 to 128)
    #[schemars(range(min = 1, max = 128))]
    pub n: Option<u32>,

    /// Whether to enable parallel function calling during tool use
    pub parallel_tool_calls: Option<bool>,

    /// Number between -2.0 and 2.0. Positive values penalize new tokens based on whether they appear in the text so far
    #[schemars(range(min = -2.0, max = 2.0))]
    pub presence_penalty: Option<f32>,

    /// Cache key for prompts (beta feature)
    pub prompt_cache_key: Option<String>,

    /// Effort level for reasoning models.
    ///
    /// OpenAI-compatible callers normally send a named string, while some
    /// model integrations accept a numeric value. Keep the public Rust shape
    /// as a string for compatibility, but accept either JSON representation at
    /// the HTTP boundary; model-specific normalization happens in the gateway.
    #[serde(default, deserialize_with = "deserialize_reasoning_effort")]
    pub reasoning_effort: Option<String>,

    /// Vendor thinking control (Kimi `type`/`keep`/`effort`, MiniMax `type`)
    pub thinking: Option<ThinkingParam>,

    /// An object specifying the format that the model must output
    pub response_format: Option<ResponseFormat>,

    /// Safety identifier for content moderation
    pub safety_identifier: Option<String>,

    /// Deprecated: This feature is in Legacy mode
    #[deprecated(note = "This feature is in Legacy mode")]
    pub seed: Option<i64>,

    /// The service tier to use for this request
    pub service_tier: Option<String>,

    /// Sequences where the API will stop generating further tokens (up to 4; up to 16 for DeepSeek models)
    pub stop: Option<StringOrArray>,

    /// If set, partial message deltas will be sent
    #[serde(default, deserialize_with = "deserialize_null_as_false")]
    pub stream: bool,

    /// Options for streaming response
    pub stream_options: Option<StreamOptions>,

    /// What sampling temperature to use, between 0 and 2
    #[schemars(range(min = 0.0, max = 2.0))]
    pub temperature: Option<f32>,

    /// Controls which (if any) tool is called by the model
    pub tool_choice: Option<ToolChoice>,

    /// A list of tools the model may call
    pub tools: Option<Arc<[Tool]>>,

    /// An integer between 0 and 20 specifying the number of most likely tokens to return
    #[schemars(range(min = 0, max = 20))]
    pub top_logprobs: Option<u32>,

    /// An alternative to sampling with temperature
    pub top_p: Option<f32>,

    /// How verbose the answer should be: `low`, `medium` or `high`
    pub verbosity: Option<String>,

    /// Top-k sampling parameter (-1 to disable)
    pub top_k: Option<i32>,

    /// Min-p nucleus sampling parameter
    #[schemars(range(min = 0.0, max = 1.0))]
    pub min_p: Option<f32>,

    /// Minimum number of tokens to generate
    pub min_tokens: Option<u32>,

    /// Repetition penalty for reducing repetitive text
    #[schemars(range(min = 0.0, max = 2.0))]
    pub repetition_penalty: Option<f32>,

    /// Regex constraint for output generation
    pub regex: Option<String>,

    /// EBNF grammar constraint for structured output
    pub ebnf: Option<String>,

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

    /// Continue generating from final assistant message
    #[serde(
        default,
        deserialize_with = "deserialize_null_as_false",
        skip_serializing_if = "is_false"
    )]
    pub continue_final_message: bool,

    /// Whether the prompt ends with the assistant's generation header, the
    /// template's `add_generation_prompt`: absent is `true`, what the engines
    /// apply without the field; `false` leaves the conversation closed for
    /// the model to continue on its own. Serialized only when set. Set to
    /// `true` beside `continue_final_message` it is refused, as the engine
    /// that has the field refuses the pair.
    pub add_generation_prompt: Option<bool>,

    /// Skip special tokens during detokenization. Serialized only when
    /// `false`, like `separate_reasoning`: `true` is what the engine applies
    /// without the field.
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

    /// Separate reasoning content from final answer (O1-style models)
    #[serde(
        default = "default_true",
        deserialize_with = "deserialize_null_as_true",
        skip_serializing_if = "is_true"
    )]
    pub separate_reasoning: bool,

    /// Stream reasoning tokens during generation
    #[serde(
        default = "default_true",
        deserialize_with = "deserialize_null_as_true",
        skip_serializing_if = "is_true"
    )]
    pub stream_reasoning: bool,

    /// Chat template kwargs
    #[serde(serialize_with = "crate::common::serialize_with_sorted_keys")]
    pub chat_template_kwargs: Option<HashMap<String, Value>>,

    /// Return model hidden states
    #[serde(
        default,
        deserialize_with = "deserialize_null_as_false",
        skip_serializing_if = "is_false"
    )]
    pub return_hidden_states: bool,

    /// Return the prompt as rendered for the model. With `true` the answer
    /// carries `prompt_text` ([`ChatCompletionResponse::prompt_text`]; on a
    /// stream, [`ChatCompletionStreamResponse::prompt_text`]) where the path
    /// that serves the request returns it (that field says which): the chat
    /// template's output for this request, with the special tokens and the
    /// generation prefix the template wrote. Encoding that string anew need
    /// not give the token ids the model received: where the text of a
    /// message is encoded as plain text in the prompt, text that spells a
    /// special token becomes that token when the whole string is encoded
    /// again.
    /// This type serializes the key only when `true`; a path that forwards
    /// the client's own bytes forwards the key as the client wrote it.
    #[serde(
        default,
        deserialize_with = "deserialize_null_as_false",
        skip_serializing_if = "is_false"
    )]
    pub return_prompt_text: bool,

    /// Random seed for sampling for deterministic outputs
    pub sampling_seed: Option<u64>,

    /// Request ID forwarded to the backend for log correlation (an engine extension)
    pub rid: Option<String>,

    /// Original values replaced by a provider at ingress. Never read from or written to JSON.
    #[serde(skip)]
    #[schemars(skip)]
    pub profile_rewrites: Option<crate::profile::ChatProfileRewrites>,

    /// Additional fields not explicitly defined above (e.g. engine-specific parameters)
    #[serde(flatten)]
    pub other: Map<String, Value>,
}

struct ChatMessageListSeed;

impl<'de> de::DeserializeSeed<'de> for ChatMessageListSeed {
    type Value = Vec<ChatMessage>;

    #[inline]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        crate::kind_read::list(deserializer)
    }
}

#[cfg(feature = "axum")]
struct ChatPollMessageListSeed;

#[cfg(feature = "axum")]
impl<'de> de::DeserializeSeed<'de> for ChatPollMessageListSeed {
    type Value = Vec<ChatMessage>;

    #[inline(always)]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        crate::kind_read::list(deserializer)
    }
}

struct NullAsFalseSeed;

impl<'de> de::DeserializeSeed<'de> for NullAsFalseSeed {
    type Value = bool;

    #[inline]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserialize_null_as_false(deserializer)
    }
}

struct NullAsTrueSeed;

impl<'de> de::DeserializeSeed<'de> for NullAsTrueSeed {
    type Value = bool;

    #[inline]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserialize_null_as_true(deserializer)
    }
}

struct ReasoningEffortSeed;

impl<'de> de::DeserializeSeed<'de> for ReasoningEffortSeed {
    type Value = Option<String>;

    #[inline]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserialize_reasoning_effort(deserializer)
    }
}

struct OptionalArcToolsSeed;

impl<'de> de::DeserializeSeed<'de> for OptionalArcToolsSeed {
    type Value = Option<Arc<[Tool]>>;

    #[inline]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        crate::common::deserialize_optional_arc_slice(deserializer)
    }
}

/// Overwrites a default-initialized field that the seen-field bitmask proves
/// has not been written yet, skipping a dead drop check without `unsafe`.
/// Callers must only target heap-free default slots; `mem::forget` skips drops.
#[inline(always)]
fn write_fresh_field<T>(slot: &mut T, value: T) {
    std::mem::forget(std::mem::replace(slot, value));
}

macro_rules! chat_request_field_value {
    (plain, $map:expr) => {
        $map.next_value()
    };
    (null_false, $map:expr) => {
        $map.next_value_seed(NullAsFalseSeed)
    };
    (null_true, $map:expr) => {
        $map.next_value_seed(NullAsTrueSeed)
    };
    (reasoning_effort, $map:expr) => {
        $map.next_value_seed(ReasoningEffortSeed)
    };
    (optional_arc_tools, $map:expr) => {
        $map.next_value_seed(OptionalArcToolsSeed)
    };
}

macro_rules! chat_request_optional_fields {
    (
        $( $variant:ident => $field:ident : $kind:ident ),* $(,)?
    ) => {
        #[derive(Clone, Copy)]
        #[repr(u8)]
        enum ChatRequestField {
            Messages = 0,
            Model = 1,
            $( $variant, )*
        }

        impl ChatRequestField {
            const COUNT: usize = 2 + [$( stringify!($field) ),*].len();

            #[inline(always)]
            const fn bit(self) -> u64 {
                1u64 << (self as u8)
            }

            #[cold]
            const fn name(self) -> &'static str {
                match self {
                    Self::Messages => "messages",
                    Self::Model => "model",
                    $( Self::$variant => stringify!($field), )*
                }
            }

            #[inline]
            fn from_str(key: &str) -> Option<Self> {
                match key {
                    "messages" => Some(Self::Messages),
                    "model" => Some(Self::Model),
                    $( stringify!($field) => Some(Self::$variant), )*
                    _ => None,
                }
            }

            #[inline]
            fn from_optional_str(key: &str) -> Option<Self> {
                match key {
                    $( stringify!($field) => Some(Self::$variant), )*
                    _ => None,
                }
            }
        }

        const _: () = assert!(ChatRequestField::COUNT <= u64::BITS as usize);

        #[cold]
        #[inline(never)]
        fn read_chat_messages_after_optional<'de, A: de::MapAccess<'de>>(
            map: &mut A,
            messages: &mut Vec<ChatMessage>,
        ) -> Result<(), A::Error> {
            write_fresh_field(messages, map.next_value_seed(ChatMessageListSeed)?);
            Ok(())
        }

        #[expect(
            deprecated,
            reason = "deserializing deprecated wire fields of ChatCompletionRequest"
        )]
        #[inline(never)]
        fn finish_chat_request_with_optional_fields<'de, A: de::MapAccess<'de>>(
            mut field: ChatRequestField,
            map: &mut A,
            req: &mut ChatCompletionRequest,
            mut seen: u64,
        ) -> Result<u64, A::Error> {
            let mut unknown_key: Option<String> = None;
            loop {
                match field {
                    ChatRequestField::Messages => {
                        read_chat_messages_after_optional(map, &mut req.messages)?;
                    }
                    ChatRequestField::Model => {
                        write_fresh_field(&mut req.model, map.next_value()?);
                    }
                    $(
                        ChatRequestField::$variant => {
                            write_fresh_field(
                                &mut req.$field,
                                chat_request_field_value!($kind, map)?,
                            );
                        }
                    )*
                }
                loop {
                    let Some(next) =
                        map.next_key_seed(ChatRequestKeySeed::<false, 0>(&mut unknown_key))?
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
                            insert_unknown_chat_field(&mut req.other, &mut unknown_key, map)?;
                        }
                    }
                }
            }
        }

        // Compile-time exhaustiveness guard for field additions, renames, or removals.
        // It ignores field `#[serde(...)]` rules: mirror `deserialize_with`/`alias`/`rename`
        // here, and non-`Default` defaults in `wire_default_chat_request`.
        #[expect(
            deprecated,
            reason = "exhaustiveness guard covers deprecated wire fields"
        )]
        const _: fn(&ChatCompletionRequest) = |req| {
            let ChatCompletionRequest {
                messages: _,
                model: _,
                $( $field: _, )*
                profile_rewrites: _,
                other: _,
            } = req;
        };
    };
}

chat_request_optional_fields! {
    FrequencyPenalty => frequency_penalty : plain,
    FunctionCall => function_call : plain,
    Functions => functions : plain,
    LogitBias => logit_bias : plain,
    Logprobs => logprobs : null_false,
    MaxTokens => max_tokens : plain,
    MaxCompletionTokens => max_completion_tokens : plain,
    Metadata => metadata : plain,
    Modalities => modalities : plain,
    ReturnAudio => return_audio : plain,
    N => n : plain,
    ParallelToolCalls => parallel_tool_calls : plain,
    PresencePenalty => presence_penalty : plain,
    PromptCacheKey => prompt_cache_key : plain,
    ReasoningEffort => reasoning_effort : reasoning_effort,
    Thinking => thinking : plain,
    ResponseFormat => response_format : plain,
    SafetyIdentifier => safety_identifier : plain,
    Seed => seed : plain,
    ServiceTier => service_tier : plain,
    Stop => stop : plain,
    Stream => stream : null_false,
    StreamOptions => stream_options : plain,
    Temperature => temperature : plain,
    ToolChoice => tool_choice : plain,
    Tools => tools : optional_arc_tools,
    TopLogprobs => top_logprobs : plain,
    TopP => top_p : plain,
    Verbosity => verbosity : plain,
    TopK => top_k : plain,
    MinP => min_p : plain,
    MinTokens => min_tokens : plain,
    RepetitionPenalty => repetition_penalty : plain,
    Regex => regex : plain,
    Ebnf => ebnf : plain,
    StopTokenIds => stop_token_ids : plain,
    NoStopTrim => no_stop_trim : null_false,
    IgnoreEos => ignore_eos : null_false,
    ContinueFinalMessage => continue_final_message : null_false,
    AddGenerationPrompt => add_generation_prompt : plain,
    SkipSpecialTokens => skip_special_tokens : null_true,
    LoraPath => lora_path : plain,
    SessionParams => session_params : plain,
    SeparateReasoning => separate_reasoning : null_true,
    StreamReasoning => stream_reasoning : null_true,
    ChatTemplateKwargs => chat_template_kwargs : plain,
    ReturnHiddenStates => return_hidden_states : null_false,
    ReturnPromptText => return_prompt_text : null_false,
    SamplingSeed => sampling_seed : plain,
    Rid => rid : plain,
}

#[cold]
#[inline(never)]
fn store_unknown_chat_key(slot: &mut Option<String>, key: &str) {
    *slot = Some(key.to_owned());
}

#[inline(never)]
fn lookup_optional_or_unknown_chat_key(
    slot: &mut Option<String>,
    key: &str,
) -> Option<ChatRequestField> {
    if let Some(field) = ChatRequestField::from_optional_str(key) {
        return Some(field);
    }
    store_unknown_chat_key(slot, key);
    None
}

#[cold]
#[inline(never)]
fn lookup_optional_or_store_owned_chat_key(
    slot: &mut Option<String>,
    key: String,
) -> Option<ChatRequestField> {
    if let Some(field) = ChatRequestField::from_str(&key) {
        return Some(field);
    }
    *slot = Some(key);
    None
}

struct ChatRequestKeySeed<'a, const FAST: bool, const TAG: u8 = 0>(&'a mut Option<String>);

impl<'de, const FAST: bool, const TAG: u8> de::DeserializeSeed<'de>
    for ChatRequestKeySeed<'_, FAST, TAG>
{
    type Value = Option<ChatRequestField>;

    #[inline(always)]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_str(self)
    }
}

impl<'de, const FAST: bool, const TAG: u8> de::Visitor<'de> for ChatRequestKeySeed<'_, FAST, TAG> {
    type Value = Option<ChatRequestField>;

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("field identifier")
    }

    #[inline(always)]
    fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
        if FAST {
            match value {
                "messages" => Ok(Some(ChatRequestField::Messages)),
                "model" => Ok(Some(ChatRequestField::Model)),
                _ => Ok(lookup_optional_or_unknown_chat_key(self.0, value)),
            }
        } else if let Some(field) = ChatRequestField::from_str(value) {
            Ok(Some(field))
        } else {
            store_unknown_chat_key(self.0, value);
            Ok(None)
        }
    }

    #[inline(always)]
    fn visit_borrowed_str<E: de::Error>(self, value: &'de str) -> Result<Self::Value, E> {
        self.visit_str(value)
    }

    fn visit_string<E: de::Error>(self, value: String) -> Result<Self::Value, E> {
        if FAST {
            match value.as_str() {
                "messages" => Ok(Some(ChatRequestField::Messages)),
                "model" => Ok(Some(ChatRequestField::Model)),
                _ => Ok(lookup_optional_or_store_owned_chat_key(self.0, value)),
            }
        } else if let Some(field) = ChatRequestField::from_str(&value) {
            Ok(Some(field))
        } else {
            *self.0 = Some(value);
            Ok(None)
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

#[cold]
#[inline(never)]
fn insert_unknown_chat_field<'de, A: de::MapAccess<'de>>(
    other: &mut Map<String, Value>,
    unknown_key: &mut Option<String>,
    map: &mut A,
) -> Result<(), A::Error> {
    let key = unknown_key.take().unwrap_or_default();
    let value = map.next_value()?;
    other.insert(key, value);
    Ok(())
}

#[cold]
#[inline(never)]
fn missing_required_chat_field<E: de::Error>(seen: u64) -> E {
    if seen & ChatRequestField::Messages.bit() == 0 {
        de::Error::missing_field(ChatRequestField::Messages.name())
    } else {
        de::Error::missing_field(ChatRequestField::Model.name())
    }
}

#[expect(
    deprecated,
    reason = "initializing deprecated wire fields of ChatCompletionRequest with wire defaults"
)]
#[inline(always)]
fn wire_default_chat_request_with(
    messages: Vec<ChatMessage>,
    model: String,
    other: Map<String, Value>,
) -> ChatCompletionRequest {
    ChatCompletionRequest {
        messages,
        model,
        frequency_penalty: None,
        function_call: None,
        functions: None,
        logit_bias: None,
        logprobs: false,
        max_tokens: None,
        max_completion_tokens: None,
        metadata: None,
        modalities: None,
        return_audio: None,
        n: None,
        parallel_tool_calls: None,
        presence_penalty: None,
        prompt_cache_key: None,
        reasoning_effort: None,
        thinking: None,
        response_format: None,
        safety_identifier: None,
        seed: None,
        service_tier: None,
        stop: None,
        stream: false,
        stream_options: None,
        temperature: None,
        tool_choice: None,
        tools: None,
        top_logprobs: None,
        top_p: None,
        verbosity: None,
        top_k: None,
        min_p: None,
        min_tokens: None,
        repetition_penalty: None,
        regex: None,
        ebnf: None,
        stop_token_ids: None,
        no_stop_trim: false,
        ignore_eos: false,
        continue_final_message: false,
        add_generation_prompt: None,
        skip_special_tokens: default_true(),
        lora_path: None,
        session_params: None,
        separate_reasoning: default_true(),
        stream_reasoning: default_true(),
        chat_template_kwargs: None,
        return_hidden_states: false,
        return_prompt_text: false,
        sampling_seed: None,
        rid: None,
        profile_rewrites: None,
        other,
    }
}

/// Every slot must stay heap-free: `write_fresh_field` forgets the default it replaces.
#[inline(always)]
fn wire_default_chat_request() -> ChatCompletionRequest {
    // Built before the literal so LLVM does not stage `None` temps across `RandomState::new()`.
    let other = Map::new();
    wire_default_chat_request_with(Vec::new(), String::new(), other)
}

struct ChatCompletionRequestVisitor<'a>(&'a mut ChatCompletionRequest);

impl<'de> de::Visitor<'de> for ChatCompletionRequestVisitor<'_> {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("struct ChatCompletionRequest")
    }

    // Keep the map loop out of `deserialize`'s inlined wrapper so callers stay small.
    #[inline(never)]
    fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        const REQUIRED_MASK: u64 = ChatRequestField::Messages.bit() | ChatRequestField::Model.bit();

        let req = self.0;
        let mut seen: u64 = 0;
        let mut unknown_key: Option<String> = None;
        while let Some(field) =
            map.next_key_seed(ChatRequestKeySeed::<true, 0>(&mut unknown_key))?
        {
            match field {
                Some(known) => {
                    let bit = known.bit();
                    if seen & bit != 0 {
                        return Err(de::Error::duplicate_field(known.name()));
                    }
                    seen |= bit;
                    match known {
                        ChatRequestField::Messages => {
                            write_fresh_field(
                                &mut req.messages,
                                map.next_value_seed(ChatMessageListSeed)?,
                            );
                        }
                        ChatRequestField::Model => {
                            write_fresh_field(&mut req.model, map.next_value()?);
                        }
                        optional => {
                            seen = finish_chat_request_with_optional_fields(
                                optional, &mut map, req, seen,
                            )?;
                            break;
                        }
                    }
                }
                None => {
                    insert_unknown_chat_field(&mut req.other, &mut unknown_key, &mut map)?;
                }
            }
        }
        if seen & REQUIRED_MASK != REQUIRED_MASK {
            return Err(missing_required_chat_field(seen));
        }
        Ok(())
    }
}

impl ChatCompletionRequest {
    #[inline(always)]
    pub(crate) fn deserialize_into<'de, D: Deserializer<'de>>(
        &mut self,
        deserializer: D,
    ) -> Result<(), D::Error> {
        deserializer.deserialize_map(ChatCompletionRequestVisitor(self))
    }
}

#[cfg(feature = "axum")]
type ChatPoll = std::task::Poll<
    Result<crate::validated::ValidatedJson<ChatCompletionRequest>, axum::response::Response>,
>;

#[cfg(feature = "axum")]
#[cold]
#[inline(never)]
fn finish_chat_after_unknown<'de, A: de::MapAccess<'de>>(
    map: &mut A,
    req: &mut ChatCompletionRequest,
    unknown_key: &mut Option<String>,
    seen: u64,
) -> Result<u64, A::Error> {
    insert_unknown_chat_field(&mut req.other, unknown_key, map)?;
    while let Some(next) = map.next_key_seed(ChatRequestKeySeed::<false, 1>(unknown_key))? {
        let Some(known) = next else {
            insert_unknown_chat_field(&mut req.other, unknown_key, map)?;
            continue;
        };
        if seen & known.bit() != 0 {
            return Err(de::Error::duplicate_field(known.name()));
        }
        return finish_chat_request_with_optional_fields(known, map, req, seen | known.bit());
    }
    Ok(seen)
}

#[cfg(feature = "axum")]
enum ChatColdFirst {
    Known(ChatRequestField),
    Unknown,
}

#[cfg(feature = "axum")]
struct ChatPollSlot {
    messages: Vec<ChatMessage>,
    model: String,
    cold: ChatPoll,
}

#[cfg(feature = "axum")]
struct ChatPollVisitor<'a>(&'a mut ChatPollSlot);

#[cfg(feature = "axum")]
impl<'de> de::Visitor<'de> for ChatPollVisitor<'_> {
    type Value = bool;

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("struct ChatCompletionRequest")
    }

    #[inline(never)]
    fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        const MESSAGES_BIT: u64 = ChatRequestField::Messages.bit();
        const MODEL_BIT: u64 = ChatRequestField::Model.bit();
        const REQUIRED_MASK: u64 = MESSAGES_BIT | MODEL_BIT;

        let slot = self.0;
        let mut seen: u64 = 0;
        let mut unknown_key: Option<String> = None;
        let mut cold_first: Option<ChatColdFirst> = None;
        while let Some(field) =
            map.next_key_seed(ChatRequestKeySeed::<true, 1>(&mut unknown_key))?
        {
            match field {
                Some(ChatRequestField::Messages) => {
                    if seen & MESSAGES_BIT != 0 {
                        return Err(de::Error::duplicate_field("messages"));
                    }
                    seen |= MESSAGES_BIT;
                    write_fresh_field(
                        &mut slot.messages,
                        map.next_value_seed(ChatPollMessageListSeed)?,
                    );
                }
                Some(ChatRequestField::Model) => {
                    if seen & MODEL_BIT != 0 {
                        return Err(de::Error::duplicate_field("model"));
                    }
                    seen |= MODEL_BIT;
                    write_fresh_field(&mut slot.model, map.next_value()?);
                }
                Some(optional) => {
                    cold_first = Some(ChatColdFirst::Known(optional));
                    break;
                }
                None => {
                    cold_first = Some(ChatColdFirst::Unknown);
                    break;
                }
            }
        }
        if let Some(first) = cold_first {
            let messages = std::mem::take(&mut slot.messages);
            let model = std::mem::take(&mut slot.model);
            let other = Map::new();
            slot.cold = std::task::Poll::Ready(Ok(crate::validated::ValidatedJson(
                wire_default_chat_request_with(messages, model, other),
            )));
            if let std::task::Poll::Ready(Ok(crate::validated::ValidatedJson(req))) = &mut slot.cold
            {
                seen = match first {
                    ChatColdFirst::Known(optional) => finish_chat_request_with_optional_fields(
                        optional,
                        &mut map,
                        req,
                        seen | optional.bit(),
                    )?,
                    ChatColdFirst::Unknown => {
                        finish_chat_after_unknown(&mut map, req, &mut unknown_key, seen)?
                    }
                };
            }
            if seen & REQUIRED_MASK != REQUIRED_MASK {
                return Err(missing_required_chat_field(seen));
            }
            return Ok(false);
        }
        if seen != REQUIRED_MASK {
            return Err(missing_required_chat_field(seen));
        }
        Ok(true)
    }
}

#[cfg(feature = "axum")]
#[cold]
#[inline(never)]
fn finish_chat_with_provider(
    messages: Vec<ChatMessage>,
    model: String,
    provider: ProviderProfile,
) -> ChatPoll {
    let other = Map::new();
    let mut req = wire_default_chat_request_with(messages, model, other);
    match req.normalize_and_validate_with(provider) {
        Ok(()) => std::task::Poll::Ready(Ok(crate::validated::ValidatedJson(req))),
        Err(err) => std::task::Poll::Ready(Err(crate::validated::validation_rejection(&err))),
    }
}

#[cfg(feature = "axum")]
#[inline(always)]
pub(crate) fn typed_poll_chat<B: Into<bytes::Bytes>>(bytes: B) -> ChatPoll {
    let bytes = bytes.into();
    if let Ok(text) = std::str::from_utf8(&bytes) {
        let mut slot = ChatPollSlot {
            messages: Vec::new(),
            model: String::new(),
            cold: std::task::Poll::Pending,
        };
        if fast_json::has_object_bounds(text) {
            if let Some(hot_kind) = fast_json::parse(text, &mut slot, std::marker::PhantomData::<B>)
            {
                drop(bytes);
                if hot_kind == fast_json::COLD {
                    if let std::task::Poll::Ready(Ok(crate::validated::ValidatedJson(req))) =
                        &mut slot.cold
                    {
                        if let Err(err) = crate::validated::check(req) {
                            slot.cold = std::task::Poll::Ready(Err(err));
                        }
                    }
                    return slot.cold;
                }
                let ChatPollSlot {
                    mut messages,
                    model,
                    ..
                } = slot;
                let provider = ProviderProfile::for_model(&model);
                #[cfg(debug_assertions)]
                debug_assert!(
                    hot_kind < fast_json::HOT_RICH
                        || fast_json::fast_shape_ok(&messages, hot_kind == fast_json::HOT_PLAIN)
                );
                let fast_ok = match provider {
                    ProviderProfile::Generic => {
                        let root = hot_kind < fast_json::HOT_RICH
                            && crate::profile::normalize_generic_chat_and_check_root_parts(
                                &model,
                                &mut messages,
                            );
                        !root && !messages.is_empty()
                    }
                    ProviderProfile::OpenAi if hot_kind == fast_json::HOT_PLAIN => {
                        !messages.is_empty()
                    }
                    ProviderProfile::OpenAi => {
                        if hot_kind < fast_json::HOT_RICH {
                            crate::profile::strip_foreign_chat_extensions_parts(
                                &model,
                                &mut messages,
                                ProviderProfile::OpenAi,
                            );
                        }
                        !messages.is_empty()
                            && !messages.iter().any(|m| {
                                matches!(
                                    m,
                                    ChatMessage::Root { .. }
                                        | ChatMessage::Tool { .. }
                                        | ChatMessage::Assistant {
                                            tool_calls: Some(_),
                                            ..
                                        }
                                )
                            })
                    }
                    _ => false,
                };
                if !fast_ok {
                    return finish_chat_with_provider(messages, model, provider);
                }
                let other = Map::new();
                return std::task::Poll::Ready(Ok(crate::validated::ValidatedJson(
                    wire_default_chat_request_with(messages, model, other),
                )));
            }
        }
    }
    crate::validated::poll_stock_ready(bytes)
}

#[cfg(feature = "axum")]
mod fast_json {
    use std::{cell::Cell, marker::PhantomData as PD, mem::take, task::Poll};

    use super::{ChatCompletionRequest as Req, ChatRequestField as F, *};
    use crate::{kind_read::*, rerank::fast_json as rfj, validated::*};

    pub(super) const COLD: u8 = 0;
    pub(super) const HOT_SERDE: u8 = 1;
    pub(super) const HOT_RICH: u8 = 2;
    pub(super) const HOT_PLAIN: u8 = 3;

    #[cfg(debug_assertions)]
    pub(super) fn fast_shape_ok(messages: &[ChatMessage], plain: bool) -> bool {
        use crate::ext::ProviderExt;
        messages.iter().all(|m| match m {
            ChatMessage::User { ext, .. } => ext.is_empty(),
            ChatMessage::System { ext, .. } => ext.is_empty(),
            ChatMessage::Developer { ext, .. } => ext.is_empty(),
            ChatMessage::Assistant {
                ext, tool_calls, ..
            } => ext.is_empty() && !(plain && tool_calls.is_some()),
            ChatMessage::Tool { .. } => !plain,
            ChatMessage::Root { .. } | ChatMessage::Function { .. } => false,
        })
    }

    thread_local! { static TAIL: Cell<Vec<ChatMessage>> = const { Cell::new(Vec::new()) }; }

    macro_rules! de_wrap {
        ($($n:ident($t:ty, $f:expr);)*) => { $(struct $n($t); impl<'de> Deserialize<'de> for $n { fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> { ($f)(d).map(Self) } })* };
    }
    de_wrap! { ReasoningOpt(Option<String>, deserialize_reasoning_effort); ChatMessages(Vec<ChatMessage>, list); TailMsgs(Vec<ChatMessage>, |d| list_from(d, TAIL.with(Cell::take))); OneMsg(ChatMessage, one); }

    fn mark(seen: &mut u64, field: ChatRequestField) -> Option<()> {
        (*seen & field.bit() == 0).then(|| *seen |= field.bit())
    }

    fn parts(slot: &mut ChatPollSlot) -> (&mut Vec<ChatMessage>, &mut String) {
        match &mut slot.cold {
            Poll::Ready(Ok(ValidatedJson(r))) => (&mut r.messages, &mut r.model),
            _ => (&mut slot.messages, &mut slot.model),
        }
    }

    #[cold]
    fn spill_cold(slot: &mut ChatPollSlot) -> Option<&mut Req> {
        if matches!(slot.cold, Poll::Pending) {
            let (m, s) = (take(&mut slot.messages), take(&mut slot.model));
            let r = wire_default_chat_request_with(m, s, Map::new());
            slot.cold = Poll::Ready(Ok(ValidatedJson(r)));
        }
        match &mut slot.cold {
            Poll::Ready(Ok(ValidatedJson(r))) => Some(r),
            _ => None,
        }
    }

    #[cold]
    fn u_esc(s: &str) -> Option<(char, usize)> {
        let h = |t: &str| u16::from_str_radix(t.get(..4).filter(|p| !p.starts_with('+'))?, 16).ok();
        let u = h(s)?;
        if !(0xD800..=0xDBFF).contains(&u) {
            return Some((char::from_u32(u32::from(u))?, 6));
        }
        let lo = h(s.get(4..)?.strip_prefix("\\u")?)?.checked_sub(0xDC00)?;
        let cp = 0x10000 + ((u32::from(u - 0xD800) << 10) | u32::from(lo));
        (lo <= 0x3FF).then_some((char::from_u32(cp)?, 12))
    }

    type Span<'a> = (&'a str, bool);
    type ImgSpan<'a> = (Span<'a>, Option<Span<'a>>, Option<u32>);
    type Msgs = Vec<ChatMessage>;
    type ContentVal<'a> = Option<Result<Span<'a>, Vec<ContentPart>>>;
    #[inline(always)]
    fn dec((s, e): Span<'_>) -> Option<String> {
        if e {
            return unesc(s);
        }
        Some(s.into())
    }
    fn dec_opt(o: Option<Span<'_>>) -> Option<Option<String>> {
        o.map_or(Some(None), |v| dec(v).map(Some))
    }

    struct StrictPart(ContentPart);
    impl<'de> Deserialize<'de> for StrictPart {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            let Value::Object(m) = de::DeserializeSeed::deserialize(StrictValue, d)? else {
                return Err(de::Error::custom("part"));
            };
            ContentPart::from_fields(m)
                .map(Self)
                .map_err(de::Error::custom)
        }
    }

    struct StrictToolCall(ToolCall);
    impl<'de> Deserialize<'de> for StrictToolCall {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            ToolCall::deserialize(Strict(d)).map(Self)
        }
    }

    #[inline(always)]
    fn strip_plain_content(s: &str) -> Option<(u8, &str)> {
        let a = s.strip_prefix(r#"{"role":""#)?;
        match a.as_bytes().first() {
            Some(b'u') => a.strip_prefix(r#"user","content":""#).map(|b| (0, b)),
            Some(b's') => a.strip_prefix(r#"system","content":""#).map(|b| (1, b)),
            Some(b'a') => a.strip_prefix(r#"assistant","content":""#).map(|b| (2, b)),
            Some(b'd') => a.strip_prefix(r#"developer","content":""#).map(|b| (3, b)),
            _ => None,
        }
    }

    #[cold]
    #[inline(never)]
    fn push_plain_cold(msgs: &mut Msgs, role: u8, content: MessageContent) -> Option<()> {
        push_msg(msgs, role, Some(content), None, None, None)
    }

    macro_rules! msg_ctors {
        ($($idx:literal => $v:ident;)*) => { #[inline(always)] fn push_msg(msgs: &mut Vec<ChatMessage>, role: u8, c: Option<MessageContent>, name: Option<String>, text: Option<String>, tool_calls: Option<Vec<ToolCall>>) -> Option<()> { if msgs.capacity() == 0 { write_fresh_field(msgs, Vec::with_capacity(4)); } let (refusal, audio, function_call, ext) = Default::default(); Some(msgs.push(match role { $($idx => ChatMessage::$v { content: c?, name, ext: Default::default() },)* 4 => ChatMessage::Tool { content: c?, tool_call_id: name? }, _ => ChatMessage::Assistant { content: c, refusal, name, audio, tool_calls, function_call, reasoning: AssistantReasoning { text }, ext } })) } };
    }
    msg_ctors! { 0 => User; 1 => System; 3 => Developer; }

    #[inline(never)]
    fn unesc(mut rest: &str) -> Option<String> {
        let mut out = String::with_capacity(rest.len());
        let ok = |&&x: &&u8| x != b'\\' && x >= 0x20;
        while !rest.is_empty() {
            let rb = rest.as_bytes();
            let k = swar_skip::<true>(rb);
            let k = k + rb.get(k..)?.iter().take_while(ok).count();
            out.push_str(rest.get(..k)?);
            let Some(&c) = rb.get(k) else { break };
            let &e = (c == b'\\').then(|| rb.get(k + 1))??;
            let (ch, adv) = if e == b'u' {
                u_esc(rest.get(k + 2..)?)?
            } else {
                let i = b"n\"\\tr/bf".iter().position(|&x| x == e)?;
                (*b"\n\"\\\t\r/\x08\x0c".get(i)? as char, 2)
            };
            out.push(ch);
            rest = rest.get(k + adv..)?;
        }
        Some(out)
    }

    #[inline(always)]
    fn swar_skip<const CTRL: bool>(bytes: &[u8]) -> usize {
        for (idx, c) in bytes.as_chunks::<16>().0.iter().enumerate() {
            let mut m = 0u16;
            for (i, &b) in c.iter().enumerate() {
                m |= u16::from((CTRL && b < 0x20) || b == b'"' || b == b'\\') << i;
            }
            if m != 0 {
                return idx * 16 + m.trailing_zeros() as usize;
            }
        }
        bytes.len() & !15
    }

    #[cold]
    #[inline(never)]
    fn read_plain_str_long(rest: &str, off: usize) -> Option<(&str, &str)> {
        let end = off + rfj::scan_plain_long(rest.as_bytes().get(off..)?);
        let (v, a) = rest.split_at_checked(end)?;
        a.strip_prefix('"').map(|r| (v, r))
    }

    #[inline(always)]
    fn read_plain_str(rest: &str) -> Option<(&str, &str)> {
        let bytes = rest.as_bytes();
        if bytes.len() < 16 {
            return rfj::read_str_body(rest);
        }
        let off = swar_skip::<true>(bytes.get(..64).unwrap_or(bytes));
        if off == 64 {
            return read_plain_str_long(rest, 64);
        }
        for (i, &b) in bytes.get(off..)?.iter().enumerate() {
            if b == b'"' {
                let (v, a) = rest.split_at_checked(off + i)?;
                return a.strip_prefix('"').map(|r| (v, r));
            }
            if b == b'\\' || b < 0x20 {
                return None;
            }
        }
        None
    }

    struct Cursor<'a, B>(&'a str, usize, bool, PD<B>);

    impl<'a, B> Cursor<'a, B> {
        fn skip_ws(&mut self) {
            if self.0.as_bytes().first().is_some_and(|&b| b <= b' ') {
                self.skip_ws_slow();
            }
        }

        #[cold]
        fn skip_ws_slow(&mut self) {
            while let Some(r) = self.0.strip_prefix(' ') {
                self.0 = r;
            }
            if self.0.as_bytes().first().is_none_or(|&b| b >= b' ') {
                return;
            }
            let (s, p) = (self.0, |b: &u8| b" \n\r\t".contains(b));
            self.0 = s.get(s.bytes().take_while(p).count()..).unwrap_or("");
        }

        fn sep(&mut self, byte: u8) -> Option<()> {
            self.skip_ws();
            self.0 = self.0.strip_prefix(byte as char)?;
            self.skip_ws();
            Some(())
        }

        #[inline(always)]
        fn next_or_end(&mut self, close: u8) -> Option<bool> {
            self.skip_ws();
            if let Some(r) = self.0.strip_prefix(',') {
                return Some((self.0 = r, self.skip_ws(), true).2);
            }
            Some((self.0 = self.0.strip_prefix(close as char)?, false).1)
        }

        #[inline(always)]
        fn read_str_body(&mut self, rest: &'a str) -> Option<&'a str> {
            for (i, &b) in rest.as_bytes().iter().take(4).enumerate() {
                if b == b'"' {
                    return Some((self.0 = rest.get(i + 1..)?, rest.get(..i)?).1);
                }
                (b != b'\\' && b >= 0x20).then_some(())?;
            }
            let (v, a) = read_plain_str(rest)?;
            Some((self.0 = a, v).1)
        }

        #[inline(never)]
        fn scan_escaped(&mut self, inner: &'a str) -> Option<Span<'a>> {
            let (bytes, mut i) = (inner.as_bytes(), 0);
            while i < bytes.len() {
                i += swar_skip::<false>(bytes.get(i..)?);
                while let Some(&b) = bytes.get(i) {
                    if b == b'"' {
                        return Some((self.0 = inner.get(i + 1..)?, (inner.get(..i)?, true)).1);
                    }
                    i += 1 + usize::from(b == b'\\');
                    if b == b'\\' {
                        break;
                    }
                }
            }
            None
        }

        #[inline(always)]
        fn scan_str(&mut self, body: &'a str) -> Option<Span<'a>> {
            let inner = body.strip_prefix('"')?;
            self.read_str_body(inner)
                .map(|s| (s, false))
                .or_else(|| self.scan_escaped(inner))
        }

        #[inline(always)]
        fn read_key(&mut self) -> Option<&'a str> {
            let r = self.0.strip_prefix('"')?;
            for (i, &b) in r.as_bytes().iter().take(20).enumerate() {
                if b == b'"' {
                    return (self.0 = r.get(i + 1..)?, self.sep(b':')?, r.get(..i)).2;
                }
                (b != b'\\' && b >= 0x20).then_some(())?;
            }
            None
        }

        #[inline(always)]
        fn opt_str(&mut self) -> Option<Option<Span<'a>>> {
            match self.0.strip_prefix("null") {
                Some(r) => Some((self.0 = r, None).1),
                None => self.scan_str(self.0).map(Some),
            }
        }

        fn read_image_url(&mut self, res: &mut bool) -> Option<ImgSpan<'a>> {
            self.sep(b'{')?;
            let (mut url, mut detail, mut max_px, mut more) = (None, None, None, true);
            while more {
                let k = self.read_key().or_else(|| (*res = true, None).1)?;
                match k {
                    "url" if url.is_none() => url = Some(self.scan_str(self.0)?),
                    "detail" if detail.is_none() => detail = Some(self.opt_str()?),
                    "max_long_side_pixel" if max_px.is_none() => {
                        max_px = Some(if let Some(r) = self.0.strip_prefix("null") {
                            (self.0 = r, None).1
                        } else {
                            let s = self.0;
                            let n = s.bytes().take_while(u8::is_ascii_digit).count();
                            let d = s.get(..n).filter(|x| n == 1 || !x.starts_with('0'))?;
                            (self.0 = s.get(n..)?, Some(d.parse().ok()?)).1
                        });
                    }
                    "url" | "detail" | "max_long_side_pixel" => return None,
                    _ => return (*res = true, None).1,
                }
                more = self.next_or_end(b'}')?;
            }
            Some((url?, detail.flatten(), max_px.flatten()))
        }

        fn arr<T>(&mut self, read: fn(&mut Self) -> Option<T>) -> Option<Vec<T>> {
            self.sep(b'[')?;
            if let Some(r) = self.0.strip_prefix(']') {
                return Some((self.0 = r, Vec::new()).1);
            }
            let first = read(self)?;
            if !self.next_or_end(b']')? {
                return Some(vec![first]);
            }
            let (mut buf, mut len, mut out) = ([const { None }; 8], 1, Vec::new());
            buf[0] = Some(first);
            let drain = |o: &mut Vec<T>, b: &mut [Option<T>], n, cap| {
                if o.is_empty() {
                    o.reserve_exact(cap);
                    o.extend(b.iter_mut().take(n).filter_map(Option::take));
                }
            };
            while {
                let item = read(self)?;
                if out.is_empty() && len < 8 {
                    (buf[len], len) = (Some(item), len + 1);
                } else {
                    drain(&mut out, &mut buf, len, 16);
                    out.push(item);
                }
                self.next_or_end(b']')?
            } {}
            drain(&mut out, &mut buf, len, len);
            out.shrink_to_fit();
            Some(out)
        }

        fn part(&mut self) -> Option<ContentPart> {
            let (start, mut res) = (self.0, false);
            let fast = (|| {
                self.sep(b'{')?;
                let (mut kind, mut text, mut img, mut more) = (0u8, None, None, true);
                while more {
                    match self.read_key().or_else(|| (res = true, None).1)? {
                        "type" if kind == 0 => {
                            let b = self.0.strip_prefix('"')?;
                            let t = self.read_str_body(b).or_else(|| (res = true, None).1)?;
                            let p = ["text", "image_url"].iter().position(|&x| x == t);
                            kind = p.or_else(|| (res = true, None).1)? as u8 + 1;
                        }
                        "text" if text.is_none() => text = Some(self.scan_str(self.0)?),
                        "image_url" if img.is_none() => img = Some(self.read_image_url(&mut res)?),
                        "type" | "text" | "image_url" => return None,
                        _ => return (res = true, None).1,
                    }
                    more = self.next_or_end(b'}')?;
                }
                match (kind, text, img) {
                    (1, Some(t), None) => Some(ContentPart::Text { text: dec(t)? }),
                    (2, None, Some((u, d, max_long_side_pixel))) => {
                        let image_url = crate::common::ImageUrl {
                            url: Arc::new(dec(u)?),
                            detail: dec_opt(d)?,
                            max_long_side_pixel,
                        };
                        Some(ContentPart::ImageUrl { image_url })
                    }
                    _ => None,
                }
            })();
            if fast.is_some() || !res {
                return fast;
            }
            self.0 = start;
            self.resume::<124, StrictPart>().map(|p| p.0)
        }

        #[inline(always)]
        fn key(&mut self, s: u8, k: &str) -> Option<()> {
            (self.sep(s).is_some() && self.read_key() == Some(k)).then_some(())
        }

        fn tool_call(&mut self) -> Option<ToolCall> {
            let start = self.0;
            let span = if let Some(x) = start.strip_prefix(r#"{"id":""#) {
                let fp = r#","type":"function","function":{"name":""#;
                self.read_str_body(x).and_then(|id| {
                    let n = self.read_str_body(self.0.strip_prefix(fp)?)?;
                    let a = self.scan_str(self.0.strip_prefix(r#","arguments":"#)?)?;
                    self.0 = self.0.strip_prefix("}}")?;
                    Some(((id, false), ("function", false), (n, false), Some(a)))
                })
            } else {
                self.key(b'{', "id").and_then(|()| {
                    let id = self.scan_str(self.0)?;
                    let ty = (self.key(b',', "type")?, self.scan_str(self.0)?).1;
                    self.key(b',', "function")?;
                    let n = (self.key(b'{', "name")?, self.scan_str(self.0)?).1;
                    let a = (self.key(b',', "arguments")?, self.opt_str()?).1;
                    (self.sep(b'}')?, self.sep(b'}')?, Some((id, ty, n, a))).2
                })
            };
            let Some((id, ty, n, a)) = span else {
                self.0 = start;
                return self.resume::<124, StrictToolCall>().map(|t| t.0);
            };
            let (id, tool_type, name, arguments) = (dec(id)?, dec(ty)?, dec(n)?, dec_opt(a)?);
            let function = FunctionCallResponse { name, arguments };
            Some(ToolCall {
                id,
                tool_type,
                function,
            })
        }

        #[inline(never)]
        fn try_rich(&mut self, elem: &'a str, sc: Option<&'a str>, msgs: &mut Msgs) -> Option<()> {
            let (mut role, mut content, mut more, mut seen) = (u8::MAX, None, true, 0u8);
            let (mut name, mut tid, mut tc, mut rc, mut ra) = (None, None, None, None, None);
            if let Some((r, b)) = strip_plain_content(elem) {
                let s = sc.map_or_else(|| self.scan_escaped(b), |s| Some((s, false)))?;
                (role, content, more) = (r, Some(Some(Ok(s))), self.next_or_end(b'}')?);
            } else if let Some(x) = elem.strip_prefix(r#"{"role":"tool","tool_call_id":""#) {
                if let Some((id, c, a)) = self.read_str_body(x).and_then(|id| {
                    let c = self.scan_str(self.0.strip_prefix(r#","content":"#)?)?;
                    Some((id, c, self.0.strip_prefix('}')?))
                }) {
                    self.0 = a;
                    let c = Some(MessageContent::Text(dec(c)?));
                    return push_msg(msgs, 4, c, Some(id.into()), None, None);
                }
            } else if let Some(x) =
                elem.strip_prefix(r#"{"role":"assistant","content":null,"tool_calls":"#)
            {
                self.0 = x;
                if let Some(calls) = self.arr(Self::tool_call) {
                    (role, content, seen, tc) = (2, Some(None), 4, Some(calls));
                    more = self.next_or_end(b'}')?;
                }
            }
            if role == u8::MAX {
                self.0 = elem;
                self.sep(b'{')?;
            }
            const ROLES: [&str; 5] = ["user", "system", "assistant", "developer", "tool"];
            while more {
                match self.read_key()? {
                    "role" if role == u8::MAX => {
                        let k = self.read_str_body(self.0.strip_prefix('"')?)?;
                        role = ROLES.iter().position(|&r| r == k)? as u8;
                    }
                    "content" if content.is_none() => {
                        content = Some(match self.0.strip_prefix("null") {
                            Some(r) => (self.0 = r, None).1,
                            None if self.0.starts_with('[') => Some(Err(self.arr(Self::part)?)),
                            None => Some(Ok(self.scan_str(self.0)?)),
                        });
                    }
                    "name" if seen & 1 == 0 => (seen |= 1, name = self.opt_str()?).1,
                    "tool_call_id" if tid.is_none() => tid = Some(self.scan_str(self.0)?),
                    "tool_calls" if seen & 4 == 0 => {
                        seen |= 4;
                        tc = match self.0.strip_prefix("null") {
                            Some(r) => (self.0 = r, None).1,
                            None => Some(self.arr(Self::tool_call)?),
                        };
                    }
                    "reasoning_content" if seen & 8 == 0 => (seen |= 8, rc = self.opt_str()?).1,
                    "reasoning" if seen & 16 == 0 => (seen |= 16, ra = self.opt_str()?).1,
                    _ => return None,
                }
                more = self.next_or_end(b'}')?;
            }
            let dec_c = |c: ContentVal<'a>| match c? {
                Ok(s) => Some(MessageContent::Text(dec(s)?)),
                Err(p) => Some(MessageContent::Parts(p)),
            };
            let ok = tid.is_some() == (role == 4) && (seen == 0 || (role != 4 && seen == 1));
            match role {
                0 | 1 | 3 | 4 if ok => {
                    let c = match (role, content) {
                        (1, None) => MessageContent::Text(String::new()),
                        (_, Some(c)) => dec_c(c)?,
                        _ => return None,
                    };
                    let n = dec_opt(if role == 4 { tid } else { name })?;
                    push_msg(msgs, role, Some(c), n, None, None)
                }
                2 if tid.is_none() => {
                    let c = content
                        .flatten()
                        .map_or(Some(None), |v| dec_c(Some(v)).map(Some))?;
                    let text = match (dec_opt(rc)?, dec_opt(ra)?) {
                        (Some(c), Some(a)) if c.is_empty() => Some(a),
                        (Some(c), Some(a)) if a.is_empty() || c == a => Some(c),
                        (Some(_), Some(_)) => return None,
                        (a, b) => a.or(b),
                    };
                    push_msg(msgs, 2, c, dec_opt(name)?, text, tc)
                }
                _ => None,
            }
        }

        #[cold]
        #[inline(never)]
        fn finish_messages_cold(
            &mut self,
            elem: &'a str,
            start: &'a str,
            msgs: &mut Msgs,
            used_one: &mut bool,
        ) -> Option<bool> {
            let big = elem.len() >= 512 && start.len() / 3 < elem.len();
            if msgs.is_empty() || *used_one || big {
                self.0 = start;
                let r = if msgs.is_empty() {
                    self.resume::<127, ChatMessages>()?.0
                } else {
                    TAIL.with(|c| c.set(take(msgs)));
                    let t = self.resume::<127, TailMsgs>();
                    (t, TAIL.with(|c| drop(c.take()))).0?.0
                };
                *msgs = r;
                return Some(false);
            }
            (*used_one, self.0) = (true, elem);
            msgs.push(self.resume::<126, OneMsg>()?.0);
            Some(true)
        }

        #[inline(always)]
        fn ws_str(&mut self, s: &'a str) -> &'a str {
            if s.as_bytes().first().is_some_and(|&b| b <= b' ') {
                self.0 = s;
                self.skip_ws_slow();
                return self.0;
            }
            s
        }

        #[inline(always)]
        fn read_messages_body(
            &mut self,
            s: &'a str,
            start: &'a str,
            msgs: &mut Msgs,
            msg_kind: &mut u8,
        ) -> Option<&'a str> {
            let (mut s, mut used_one) = (self.ws_str(s), false);
            if let Some(r) = s.strip_prefix(']') {
                return Some(r);
            }
            loop {
                let (elem, mut scanned) = (s, None);
                if let Some((role, b)) = strip_plain_content(elem) {
                    if let Some((val, after_q)) = read_plain_str(b) {
                        if let Some(after) = after_q.strip_prefix('}') {
                            if role <= 1 {
                                if msgs.capacity() == 0 {
                                    write_fresh_field(msgs, Vec::with_capacity(4));
                                } else if msgs.len() == msgs.capacity() {
                                    msgs.reserve(1);
                                }
                                let content = MessageContent::Text(val.to_owned());
                                if msgs.len() < msgs.capacity() {
                                    let name = None;
                                    msgs.push(if role == 0 {
                                        ChatMessage::User {
                                            content,
                                            name,
                                            ext: Default::default(),
                                        }
                                    } else {
                                        ChatMessage::System {
                                            content,
                                            name,
                                            ext: Default::default(),
                                        }
                                    });
                                } else {
                                    push_plain_cold(msgs, role, content)?;
                                }
                            } else {
                                push_plain_cold(msgs, role, MessageContent::Text(val.to_owned()))?;
                            }
                            if let Some(r) = after.strip_prefix(',') {
                                s = self.ws_str(r);
                                continue;
                            }
                            if let Some(r) = after.strip_prefix(']') {
                                return Some(r);
                            }
                            self.0 = after;
                            if !self.next_or_end(b']')? {
                                return Some(self.0);
                            }
                            s = self.0;
                            continue;
                        }
                        (self.0, scanned) = (after_q, Some(val));
                    }
                }
                if scanned.is_none() {
                    self.0 = elem;
                }
                if self.try_rich(elem, scanned, msgs).is_some() {
                    *msg_kind = (*msg_kind).min(HOT_RICH);
                } else {
                    *msg_kind = HOT_SERDE;
                    if !self.finish_messages_cold(elem, start, msgs, &mut used_one)? {
                        return Some(self.0);
                    }
                }
                if !self.next_or_end(b']')? {
                    return Some(self.0);
                }
                s = self.0;
            }
        }

        #[inline(never)]
        fn resume<const D: usize, R: Deserialize<'a>>(&mut self) -> Option<R> {
            let (s, _g) = (self.0, (D > 0).then(enter_direct::<Req>));
            let mut st = serde_json::Deserializer::from_str(s).into_iter::<R>();
            let (val, n) = (st.next()?.ok()?, st.byte_offset());
            (D == 0 || n < D * 2 || !exceeds_depth(s.as_bytes().get(..n)?, D)).then_some(())?;
            Some((self.0 = s.get(n..)?, val).1)
        }

        #[expect(deprecated, reason = "deprecated ChatCompletionRequest wire fields")]
        #[inline(never)]
        fn read_opt(
            &mut self,
            key: Cow<'a, str>,
            s: &mut ChatPollSlot,
            seen: &mut u64,
        ) -> Option<()> {
            let l = self.0.len();
            self.2 = key != "tools"
                && l >= 2048
                && (self.1 - l) * 4 < l
                && self.0.starts_with(['[', '{']);
            let req = (!self.2).then(|| spill_cold(s))??;
            let Some(field) = F::from_str(&key) else {
                req.other.insert(key.into_owned(), self.resume::<127, _>()?);
                return Some(());
            };
            mark(seen, field)?;
            macro_rules! opt_fields {
                (b: [$($b:ident => $fb:ident : $d:expr),*], u: [$($u:ident => $fu:ident),*], s: [$($s:ident => $fs:ident),*]) => { match field {
                    F::Tools => { let (v, r) = crate::common::parse_arc_tools_str(self.0)?; write_fresh_field(&mut req.tools, (self.0 = r, v).1); }
                    F::ReasoningEffort => write_fresh_field(&mut req.reasoning_effort, self.resume::<0, ReasoningOpt>()?.0),
                    F::ToolChoice => write_fresh_field(&mut req.tool_choice, match [("\"auto\"", ToolChoiceValue::Auto), ("\"none\"", ToolChoiceValue::None), ("\"required\"", ToolChoiceValue::Required)].into_iter().find_map(|(k, v)| self.0.strip_prefix(k).map(|r| (self.0 = r, Some(ToolChoice::Value(v))).1)) { Some(v) => v, None => self.resume::<127, _>()? }),
                    $(F::$b => req.$fb = [("true", true), ("false", false), ("null", $d)].into_iter().find_map(|(k, v)| self.0.strip_prefix(k).map(|r| (self.0 = r, v).1))?,)*
                    $(F::$u => write_fresh_field(&mut req.$fu, self.resume::<0, _>()?),)*
                    $(F::$s => write_fresh_field(&mut req.$fs, self.resume::<127, _>()?),)*
                    _ => return None,
                } };
            }
            opt_fields! { b: [Stream => stream: false, Logprobs => logprobs: false, NoStopTrim => no_stop_trim: false, IgnoreEos => ignore_eos: false, ContinueFinalMessage => continue_final_message: false, ReturnHiddenStates => return_hidden_states: false, ReturnPromptText => return_prompt_text: false, SkipSpecialTokens => skip_special_tokens: true, SeparateReasoning => separate_reasoning: true, StreamReasoning => stream_reasoning: true], u: [ParallelToolCalls => parallel_tool_calls, AddGenerationPrompt => add_generation_prompt, ReturnAudio => return_audio, MaxTokens => max_tokens, MaxCompletionTokens => max_completion_tokens, N => n, TopLogprobs => top_logprobs, MinTokens => min_tokens, Temperature => temperature, TopP => top_p, PresencePenalty => presence_penalty, FrequencyPenalty => frequency_penalty, MinP => min_p, RepetitionPenalty => repetition_penalty, Seed => seed, TopK => top_k, SamplingSeed => sampling_seed, PromptCacheKey => prompt_cache_key, SafetyIdentifier => safety_identifier, ServiceTier => service_tier, Verbosity => verbosity, LoraPath => lora_path, Rid => rid, Regex => regex, Ebnf => ebnf], s: [ChatTemplateKwargs => chat_template_kwargs, SessionParams => session_params, Stop => stop, StreamOptions => stream_options, ResponseFormat => response_format, Thinking => thinking, Metadata => metadata, Modalities => modalities, LogitBias => logit_bias, StopTokenIds => stop_token_ids, Functions => functions, FunctionCall => function_call] }
            Some(())
        }
    }

    #[inline(never)]
    fn exceeds_depth(slice: &[u8], limit: usize) -> bool {
        let opens = |s: &[u8]| s.iter().map(|&b| u8::from((b | 0x20) == b'{')).sum::<u8>() as usize;
        let (c, r) = slice.as_chunks::<224>();
        let n: usize = c.iter().map(|x| opens(x)).sum();
        if n + r.len() < limit || n + opens(r) < limit {
            return false;
        }
        let (mut i, mut d, mut q) = (0, 0, false);
        while let (true, Some(&b)) = (d < limit, slice.get(i)) {
            if q {
                i += swar_skip::<false>(slice.get(i..).unwrap_or(&[]));
                let Some(&b) = slice.get(i) else { return false };
                (i, q) = (i + 1 + usize::from(b == b'\\'), b != b'"');
            } else {
                let k = b | 0x20;
                let d2 = d.saturating_sub(usize::from(k == b'}')) + usize::from(k == b'{');
                (q, d, i) = (b == b'"', d2, i + 1);
            }
        }
        d >= limit
    }

    #[inline(always)]
    pub(super) fn has_object_bounds(t: &str) -> bool {
        let b = t.as_bytes();
        let ok = |s: &[u8]| s.first() == Some(&b'{') && s.last() == Some(&b'}');
        ok(b) || ok(b.trim_ascii())
    }

    #[inline(never)]
    fn parse_rest<'a, B>(
        cur: &mut Cursor<'a, B>,
        slot: &mut ChatPollSlot,
        mut seen: u64,
        mut model_slice: Option<&'a str>,
        mut msg_kind: u8,
        mut more: bool,
    ) -> Option<u8> {
        while more {
            if let Some(a) = cur.0.strip_prefix(r#""tools":"#) {
                cur.0 = cur.ws_str(a);
                let req = spill_cold(slot)?;
                mark(&mut seen, F::Tools)?;
                let (v, r) = crate::common::parse_arc_tools_str(cur.0)?;
                write_fresh_field(&mut req.tools, (cur.0 = r, v).1);
            } else {
                let key = if let Some(a) = cur.0.strip_prefix(r#""model":"#) {
                    (cur.0 = cur.ws_str(a), Cow::Borrowed("model")).1
                } else if let Some(a) = cur.0.strip_prefix(r#""messages":"#) {
                    (cur.0 = cur.ws_str(a), Cow::Borrowed("messages")).1
                } else {
                    let b = cur.0.strip_prefix('"')?;
                    let k = cur.read_str_body(b).map(Cow::Borrowed);
                    let k = k.or_else(|| cur.resume::<0, String>().map(Cow::Owned))?;
                    (cur.sep(b':')?, k).1
                };
                match &*key {
                    "model" => match (mark(&mut seen, F::Model)?, cur.scan_str(cur.0)?) {
                        ((), (s, false)) => model_slice = Some(s),
                        ((), (s, true)) => write_fresh_field(parts(slot).1, unesc(s)?),
                    },
                    "messages" => {
                        mark(&mut seen, F::Messages)?;
                        let start = cur.0;
                        cur.sep(b'[')?;
                        cur.0 =
                            cur.read_messages_body(cur.0, start, parts(slot).0, &mut msg_kind)?;
                    }
                    _ => cur.read_opt(key, slot, &mut seen)?,
                }
            }
            more = cur.next_or_end(b'}')?;
        }
        cur.skip_ws();
        let req_mask = F::Messages.bit() | F::Model.bit();
        (cur.0.is_empty() && (seen & req_mask) == req_mask).then_some(())?;
        if let Some(m) = model_slice {
            write_fresh_field(parts(slot).1, m.to_owned());
        }
        Some(if matches!(slot.cold, Poll::Pending) {
            msg_kind
        } else {
            COLD
        })
    }

    #[inline(never)]
    fn parse_inner<B>(cur: &mut Cursor<'_, B>, slot: &mut ChatPollSlot) -> Option<u8> {
        let head = cur.ws_str(cur.0);
        if let Some(a) = head.strip_prefix(r#"{"model":""#) {
            if let Some((v, after_m)) = read_plain_str(a) {
                if let Some(m_body) = after_m.strip_prefix(r#","messages":["#) {
                    let mut msg_kind = HOT_PLAIN;
                    let start = after_m.get(12..)?;
                    let s =
                        cur.read_messages_body(m_body, start, &mut slot.messages, &mut msg_kind)?;
                    if s == "}" {
                        write_fresh_field(&mut slot.model, v.to_owned());
                        return Some(msg_kind);
                    }
                    cur.0 = s;
                    let more = cur.next_or_end(b'}')?;
                    let seen = F::Model.bit() | F::Messages.bit();
                    return parse_rest(cur, slot, seen, Some(v), msg_kind, more);
                }
                cur.0 = after_m;
                let more = cur.next_or_end(b'}')?;
                return parse_rest(cur, slot, F::Model.bit(), Some(v), HOT_PLAIN, more);
            } else if let Some((s, _)) = cur.scan_escaped(a) {
                write_fresh_field(&mut slot.model, unesc(s)?);
                let more = cur.next_or_end(b'}')?;
                return parse_rest(cur, slot, F::Model.bit(), None, HOT_PLAIN, more);
            }
        }
        cur.0 = head;
        cur.sep(b'{')?;
        parse_rest(cur, slot, 0, None, HOT_PLAIN, true)
    }

    #[inline(always)]
    pub(super) fn parse<B>(t: &str, slot: &mut ChatPollSlot, tag: PD<B>) -> Option<u8> {
        if t.len() < 32_768 {
            let mut cur = Cursor(t, t.len(), false, tag);
            if let Some(hot_kind) = parse_inner(&mut cur, slot) {
                return Some(hot_kind);
            }
            cur.2.then_some(())?;
            (slot.messages, slot.model, slot.cold) = (Vec::new(), String::new(), Poll::Pending);
        }
        let (mut de, _g) = (serde_json::Deserializer::from_str(t), enter_direct::<Req>());
        let r = de.deserialize_map(ChatPollVisitor(slot)).ok();
        r.filter(|_| de.end().is_ok())
            .map(|is_hot| if is_hot { HOT_SERDE } else { COLD })
    }

    #[cfg(test)]
    pub(super) fn parse_inner_direct(t: &str) -> Option<(ChatCompletionRequest, bool)> {
        let mut cur = Cursor(t, t.len(), false, PD::<()>);
        let mut slot = ChatPollSlot {
            messages: Vec::new(),
            model: String::new(),
            cold: Poll::Pending,
        };
        let hot_kind = parse_inner(&mut cur, &mut slot)?;
        let req = if hot_kind == COLD {
            match slot.cold {
                Poll::Ready(Ok(ValidatedJson(req))) => req,
                _ => return None,
            }
        } else {
            let mut req = wire_default_chat_request();
            (req.messages, req.model) = (slot.messages, slot.model);
            req
        };
        Some((req, cur.2))
    }
}

/// Hand-written `Deserialize` for [`ChatCompletionRequest`]: initializes one
/// request with its wire defaults in place, tracks seen known fields in a `u64`
/// bitmask, and inserts unknown keys directly into `other` without
/// `#[serde(flatten)]`'s intermediate `Content` buffer or 52 per-field `Option` locals.
impl<'de> Deserialize<'de> for ChatCompletionRequest {
    #[inline(always)]
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut out: Result<Self, D::Error> = Ok(wire_default_chat_request());
        if let Ok(req) = &mut out {
            if let Err(err) = req.deserialize_into(deserializer) {
                out = Err(err);
            }
        }
        out
    }
}

/// `thinking.type`: the request's thinking toggle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingType {
    Enabled,
    Disabled,
    Adaptive,
}

/// The `thinking` object shared by the Kimi, MiniMax and z.ai chat APIs.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize, Serialize, schemars::JsonSchema)]
pub struct ThinkingParam {
    #[serde(rename = "type")]
    pub r#type: Option<ThinkingType>,
    /// Kimi `keep` mode; accepted and ignored by the renderers.
    pub keep: Option<String>,
    /// Vendor effort level; more specific than the top-level `reasoning_effort`.
    pub effort: Option<String>,
    /// z.ai `clear_thinking`: whether the history's reasoning is dropped from
    /// the rendered prompt (`true`, the vendor default) or kept (`false`).
    pub clear_thinking: Option<bool>,
}

impl ThinkingParam {
    /// `enabled` → on, `disabled` → off, `adaptive` or omitted → no preference.
    pub fn toggle(&self) -> Option<bool> {
        match self.r#type {
            Some(ThinkingType::Enabled) => Some(true),
            Some(ThinkingType::Disabled) => Some(false),
            Some(ThinkingType::Adaptive) | None => None,
        }
    }
}

impl ChatCompletionRequest {
    /// The cap the client put on the completion: `max_completion_tokens`,
    /// else the deprecated `max_tokens`; when the client wrote both, the
    /// current name wins, as the serving engines resolve the pair. The
    /// request keeps whichever fields the client wrote, so a proxied body
    /// reaches its upstream unchanged; everything that needs the number
    /// reads it here.
    pub fn output_token_cap(&self) -> Option<u32> {
        #[expect(deprecated, reason = "the one place the deprecated field is read")]
        let max_tokens = self.max_tokens;
        self.max_completion_tokens.or(max_tokens)
    }

    /// The thinking preference stated by `thinking.type`, if any.
    pub fn thinking_toggle(&self) -> Option<bool> {
        self.thinking.as_ref().and_then(ThinkingParam::toggle)
    }

    /// The thinking preference the prompt is rendered with: the typed
    /// `thinking.type` toggle, else the provider profile's reading of the
    /// effective `reasoning_effort`
    /// ([`ProviderProfile::thinking_from_reasoning_effort`]). An explicit
    /// toggle wins over the profile's reading of any effort, as it does in
    /// the engine's own server, which keeps a `chat_template_kwargs` toggle
    /// over the one it would derive from `reasoning_effort`; a renderer with
    /// a native template effort still ranks that effort above the toggle
    /// when it reads the prompt (the gateway's parser precedence).
    pub fn template_thinking(&self) -> Option<bool> {
        self.template_thinking_for(ProviderProfile::for_model(&self.model))
    }

    /// [`Self::template_thinking`] with the model's provider profile the caller
    /// derived already (the gateway's preparation derives it once per request).
    pub fn template_thinking_for(&self, provider: ProviderProfile) -> Option<bool> {
        self.thinking_toggle()
            .or_else(|| provider.thinking_from_reasoning_effort(self.effective_reasoning_effort()))
    }

    /// The `reasoning_effort` the prompt is rendered with: the effective
    /// effort as the model's provider profile hands it to the template
    /// ([`ProviderProfile::template_reasoning_effort`]), given the thinking
    /// preference the prompt renders with ([`Self::template_thinking_for`]).
    /// The gateway's kwargs merge adds the template's own switch sent in
    /// `chat_template_kwargs` where the template reads that key
    /// ([`ProviderProfile::thinking_from_template_kwargs`] under the detected
    /// thinking key, which this crate cannot know).
    pub fn template_reasoning_effort_for(&self, provider: ProviderProfile) -> Option<&str> {
        provider.template_reasoning_effort(
            self.effective_reasoning_effort(),
            self.template_thinking_for(provider),
        )
    }

    /// Whether `continue_final_message` applies: it is set and the request
    /// ends with an assistant message.
    pub fn continues_final_assistant(&self) -> bool {
        self.continue_final_message
            && matches!(self.messages.last(), Some(ChatMessage::Assistant { .. }))
    }

    /// Whether the prompt ends with the assistant's generation header: the
    /// request's `add_generation_prompt`, `true` when absent.
    pub fn adds_generation_prompt(&self) -> bool {
        self.add_generation_prompt.unwrap_or(true)
    }

    /// Whether `parallel_tool_calls: false` asks for one tool call at most.
    pub fn disables_parallel_tool_calls(&self) -> bool {
        self.parallel_tool_calls == Some(false)
    }

    /// The choices the request asks for: `n`, one when absent or zero.
    pub fn choices(&self) -> u32 {
        self.n.filter(|&n| n > 0).unwrap_or(1)
    }

    /// The tool calls the history already holds, across the assistant
    /// messages: the index the next call continues from.
    pub fn history_tool_calls_count(&self) -> usize {
        self.messages
            .iter()
            .filter_map(|message| match message {
                ChatMessage::Assistant { tool_calls, .. } => {
                    tool_calls.as_ref().map(|calls| calls.len())
                }
                _ => None,
            })
            .sum()
    }

    /// `thinking.effort` when present, else the top-level `reasoning_effort`.
    pub fn effective_reasoning_effort(&self) -> Option<&str> {
        self.thinking
            .as_ref()
            .and_then(|thinking| thinking.effort.as_deref())
            .or(self.reasoning_effort.as_deref())
    }
}

/// Map an OpenAI `reasoning_effort` to a thinking on/off preference.
///
/// This is the protocol-level interpretation of "does the caller want
/// reasoning?" — independent of any model/template. `reasoning_effort` is a
/// *level* (`"low"`/`"medium"`/`"high"`) plus the vendor-extension `"none"`.
///
/// Both `"none"` and `"minimal"` map to thinking OFF (`Some(false)`).
/// `"minimal"` is treated as an off-signal deliberately: templates that expose
/// only a boolean thinking toggle (GLM/Qwen3) cannot do "a little" reasoning,
/// so the lowest OpenAI level is the closest available "do not reason".
/// Level values return `None` — no opinion, defer to the template default or an
/// explicit thinking kwarg.
/// The default reading; a provider profile may read the field by its own
/// contract ([`ProviderProfile::thinking_from_reasoning_effort`]).
pub fn thinking_from_reasoning_effort(reasoning_effort: Option<&str>) -> Option<bool> {
    match reasoning_effort {
        Some("none") | Some("minimal") => Some(false),
        _ => None,
    }
}

pub(crate) fn deserialize_reasoning_effort<'de, D>(
    deserializer: D,
) -> Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    let value = Option::<Value>::deserialize(deserializer)?;
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) => Ok(Some(value)),
        Some(Value::Number(value)) => Ok(Some(value.to_string())),
        Some(_) => Err(de::Error::custom(
            "reasoning_effort must be a string, number, or null",
        )),
    }
}

/// The date or the location of a root message: the string where the key
/// holds one, nothing for any other value, so a key of another shape is
/// dropped as it was before the message read the two keys.
fn deserialize_text_or_none<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(match Value::deserialize(deserializer)? {
        Value::String(text) => Some(text),
        _ => None,
    })
}

#[cold]
#[inline(never)]
fn empty_messages_error() -> validator::ValidationError {
    invalid(
        "empty_array",
        "Invalid 'messages': empty array. Expected an array with minimum length 1, but got an empty array instead.".to_string(),
    )
}

#[inline]
fn validate_messages(messages: &[ChatMessage]) -> Result<(), validator::ValidationError> {
    if messages.is_empty() {
        return Err(empty_messages_error());
    }

    Ok(())
}

fn validate_verbosity(verbosity: &str) -> Result<(), validator::ValidationError> {
    match verbosity {
        "low" | "medium" | "high" => Ok(()),
        other => Err(invalid(
            "unsupported_value",
            format!(
                "Invalid value: '{other}' for parameter 'verbosity'; supported values are 'low', \
                 'medium' and 'high'"
            ),
        )),
    }
}

#[cold]
#[inline(never)]
fn empty_tool_name_at(index: usize) -> validator::ValidationError {
    let field = format!("tools[{index}].function.name");
    on_field(empty_tool_name(&field), field)
}

#[cold]
#[inline(never)]
fn non_object_tool_parameters_at(index: usize, schema: &Value) -> validator::ValidationError {
    invalid_at(
        format!("tools[{index}].function.parameters"),
        "invalid_type",
        format!(
            "Invalid 'tools[{index}].function.parameters': expected an object, but got {} \
             instead",
            json_type_name(schema)
        ),
    )
}

/// Schema-level validation for cross-field dependencies. Each rule names the
/// field it is about (`invalid_at`), which the error envelope reports as
/// `param`; the provider profiles' rules keep their own form.
#[inline]
fn validate_chat_cross_parameters(
    req: &ChatCompletionRequest,
    provider: ProviderProfile,
) -> Result<(), validator::ValidationError> {
    if req.top_logprobs.is_some() && !req.logprobs {
        return Err(invalid_at(
            "top_logprobs",
            "top_logprobs_requires_logprobs",
            "top_logprobs is only allowed when logprobs is enabled",
        ));
    }

    if req.stream_options.is_some() && !req.stream {
        return Err(invalid_at(
            "stream_options",
            "stream_options_requires_stream",
            "The 'stream_options' parameter is only allowed when 'stream' is enabled",
        ));
    }

    if let (Some(min), Some(max)) = (req.min_tokens, req.output_token_cap()) {
        if min > max {
            return Err(invalid_at(
                "min_tokens",
                "min_tokens_exceeds_max",
                "min_tokens cannot exceed max_tokens/max_completion_tokens",
            ));
        }
    }

    let has_format_constraint = matches!(
        req.response_format,
        Some(
            ResponseFormat::JsonObject
                | ResponseFormat::JsonSchema { .. }
                | ResponseFormat::StructuralTag { .. }
        )
    );

    if has_format_constraint && req.regex.is_some() {
        return Err(invalid_at(
            "regex",
            "regex_conflicts_with_json",
            "cannot use regex constraint with a JSON or structural_tag response format",
        ));
    }

    if has_format_constraint && req.ebnf.is_some() {
        return Err(invalid_at(
            "ebnf",
            "ebnf_conflicts_with_json",
            "cannot use EBNF constraint with a JSON or structural_tag response format",
        ));
    }

    // Only `regex` beside `ebnf` reaches this rule (a format beside either
    // was refused above); the second constraint is the one named.
    if req.regex.is_some() && req.ebnf.is_some() {
        return Err(invalid_at(
            "ebnf",
            "multiple_constraints",
            "only one structured output constraint (regex, ebnf, or json_schema) can be active at a time",
        ));
    }

    if let Some(ResponseFormat::JsonSchema { json_schema }) = &req.response_format {
        validate_json_schema_shape(&json_schema.name, &json_schema.schema)
            .map_err(|error| on_field(error, "response_format"))?;
    }

    // Ahead of the `tool_choice` check, so an unnamed tool is refused whatever `tool_choice` says.
    if let Some(tools) = req.tools.as_deref() {
        for (index, tool) in tools.iter().enumerate() {
            if tool.function.name.is_empty() {
                return Err(empty_tool_name_at(index));
            }
        }
    }

    if let Some(tool_choice) = &req.tool_choice {
        validate_tool_choice(req, provider, tool_choice)?;
    }

    if let Some(tools) = req.tools.as_deref() {
        for (index, tool) in tools.iter().enumerate() {
            let Some(schema) = &tool.function.parameters else {
                continue;
            };
            if !schema.is_object() {
                return Err(non_object_tool_parameters_at(index, schema));
            }
        }
    }

    // Setting both is refused, as the engine that has the field refuses it;
    // `continue_final_message` alone continues.
    if req.continue_final_message && req.add_generation_prompt == Some(true) {
        return Err(invalid_at(
            "add_generation_prompt",
            "add_generation_prompt_conflicts_with_continue_final_message",
            "Cannot set both `continue_final_message` and `add_generation_prompt` to True.",
        ));
    }

    // Both token limits at once are judged here: `output_token_cap` reads `max_completion_tokens`
    // first, as the serving engines do; only OpenAI's own contract refuses the pair.
    provider.validate_chat(req)?;

    Ok(())
}

/// The longest allowed-tools list [`validate_tool_choice`] checks by a search
/// for each entry. Up to this length the search is the cheaper check; a longer
/// list is walked once.
const SEARCHED_ALLOWED_ENTRIES: usize = 36;

/// A `tool_choice` against the tools the model will see: the request's tools
/// plus the dynamic tools its system and developer messages declare under
/// `provider`, the request's profile the caller derived. Only `none` and
/// `auto` are allowed without tools; a named function must be declared; an
/// allowed-tools choice names a mode and function tools only, each declared.
#[inline]
pub(crate) fn validate_tool_choice(
    req: &ChatCompletionRequest,
    provider: ProviderProfile,
    tool_choice: &ToolChoice,
) -> Result<(), validator::ValidationError> {
    if matches!(
        tool_choice,
        ToolChoice::Value(ToolChoiceValue::None | ToolChoiceValue::Auto)
    ) {
        return Ok(());
    }
    validate_non_trivial_tool_choice(req, provider, tool_choice)
}

#[inline(never)]
fn validate_non_trivial_tool_choice(
    req: &ChatCompletionRequest,
    provider: ProviderProfile,
    tool_choice: &ToolChoice,
) -> Result<(), validator::ValidationError> {
    // Lazy on purpose: most tool traffic only needs the emptiness check.
    let effective_tools = || req.effective_tools_for(provider);
    let has_tools =
        req.tools.as_deref().is_some_and(|t| !t.is_empty()) || effective_tools().next().is_some();
    if !has_tools {
        return Err(invalid_at(
            "tool_choice",
            "tool_choice_requires_tools",
            "Invalid value for 'tool_choice': 'tool_choice' is only allowed when 'tools' are specified.",
        ));
    }
    let function_names = || {
        effective_tools()
            .filter(|tool| tool.tool_type == "function")
            .map(|tool| {
                #[cfg(test)]
                crate::responses::count_declared_name_read();
                tool.function.name.as_str()
            })
    };
    let declared = |name: &str| {
        effective_tools().any(|tool| {
            #[cfg(test)]
            if tool.tool_type == "function" {
                crate::responses::count_declared_name_read();
            }
            tool.tool_type == "function" && tool.function.name == name
        })
    };
    let not_declared = |name: &str| {
        invalid_at(
            "tool_choice.allowed_tools.tools",
            "tool_choice_tool_not_found",
            format!("Invalid value for 'tool_choice.allowed_tools.tools': tool '{name}' not found in 'tools'."),
        )
    };
    let no_function = |tool_ref: &ToolReference| {
        invalid_at(
            "tool_choice.allowed_tools.tools",
            "tool_choice_invalid_tool_type",
            format!(
                "Invalid value for 'tool_choice.allowed_tools.tools': Chat Completion API only supports function tools, got '{}'.",
                tool_ref.identifier()
            ),
        )
    };
    match tool_choice {
        ToolChoice::Function { function, .. } if !declared(&function.name) => Err(invalid_at(
            "tool_choice",
            "tool_choice_function_not_found",
            format!(
                "Invalid value for 'tool_choice': function '{}' not found in 'tools'.",
                function.name
            ),
        )),
        ToolChoice::AllowedTools { mode, .. } if mode != "auto" && mode != "required" => {
            Err(invalid_at(
                "tool_choice.allowed_tools.mode",
                "tool_choice_invalid_mode",
                format!(
                    "Invalid value for 'tool_choice.allowed_tools.mode': must be 'auto' or 'required', got '{mode}'."
                ),
            ))
        }
        // Entries are refused in the order a search for each refuses them: only entries ahead of
        // the first non-function tool can be refused as undeclared.
        ToolChoice::AllowedTools { tools, .. } if tools.len() > SEARCHED_ALLOWED_ENTRIES => {
            let ahead = tools
                .iter()
                .take_while(|tool_ref| matches!(tool_ref, ToolReference::Function { .. }))
                .count();
            let (functions, rest) = tools.split_at(ahead);
            match (crate::responses::first_undeclared_function(functions, function_names()), rest.first()) {
                (Some(name), _) => Err(not_declared(name)),
                (None, Some(tool_ref)) => Err(no_function(tool_ref)),
                (None, None) => Ok(()),
            }
        }
        ToolChoice::AllowedTools { tools, .. } => tools.iter().try_for_each(|tool_ref| match tool_ref {
            ToolReference::Function { name } if !declared(name) => Err(not_declared(name)),
            ToolReference::Function { .. } => Ok(()),
            _ => Err(no_function(tool_ref)),
        }),
        ToolChoice::Function { .. } | ToolChoice::Value(_) => Ok(()),
    }
}

impl ChatCompletionRequest {
    /// Tools declared on messages rather than at the request level, as the
    /// request's provider profile defines them (Kimi K3 dynamic tools on
    /// system and developer messages; see [`ProviderProfile::dynamic_tools`]).
    pub fn dynamic_tools(&self) -> impl Iterator<Item = &Tool> {
        self.dynamic_tools_for(ProviderProfile::for_model(&self.model))
    }

    /// [`Self::dynamic_tools`] under `provider`, the model's profile the
    /// caller derived already (the gateway's preparation derives it once per
    /// request, and the stages after it read that one).
    pub fn dynamic_tools_for(&self, provider: ProviderProfile) -> impl Iterator<Item = &Tool> {
        provider.dynamic_tools(self)
    }

    /// Whether the request offers the model any tool: a request-level `tools`
    /// field, an empty list included (the normalizer answers an empty list
    /// with `tool_choice: none`, which switches the calls off), or a tool a
    /// message declares. Every gate on the serving path that asks "does this
    /// request have tools" (whether the response is scanned for calls, whether
    /// the engine keeps the special tokens the call markers are made of,
    /// whether a prompt opens its tool channel) reads this one answer: a gate
    /// that read `tools` alone took a request whose tools are all declared on
    /// messages for a request without tools, and its calls came back as text.
    /// Whether a call can be forced is a question for the narrowed set,
    /// [`Self::callable_tools`].
    pub fn declares_tools(&self) -> bool {
        self.tools.is_some() || self.dynamic_tools().next().is_some()
    }

    /// [`Self::declares_tools`] under `provider`, the model's profile the
    /// caller derived already.
    pub fn declares_tools_for(&self, provider: ProviderProfile) -> bool {
        self.tools.is_some() || self.dynamic_tools_for(provider).next().is_some()
    }

    /// Every tool the model will see: the request-level `tools` followed by
    /// the dynamic tools. Anything that resolves a tool name in the response,
    /// tool-call parsing first of all, must work from this set rather than
    /// from `tools` alone, or a call to a dynamic tool comes back as text.
    pub fn effective_tools(&self) -> impl Iterator<Item = &Tool> {
        self.effective_tools_for(ProviderProfile::for_model(&self.model))
    }

    /// [`Self::effective_tools`] under `provider`, the model's profile the
    /// caller derived already.
    pub fn effective_tools_for(&self, provider: ProviderProfile) -> impl Iterator<Item = &Tool> {
        self.tools
            .as_deref()
            .into_iter()
            .flatten()
            .chain(self.dynamic_tools_for(provider))
    }

    /// [`Self::effective_tools`] as one list: the request's own `tools`,
    /// borrowed as they are, when no message declares a tool; a list that
    /// chains both otherwise. The serving path reads the set several times per
    /// request (the constraint, the response spec, the table that reads the
    /// calls), so where nothing narrows it, nothing copies it.
    pub fn effective_tool_list(&self) -> Cow<'_, [Tool]> {
        self.effective_tool_list_for(ProviderProfile::for_model(&self.model))
    }

    /// [`Self::effective_tool_list`] under `provider`, the model's profile
    /// the caller derived already.
    pub fn effective_tool_list_for(&self, provider: ProviderProfile) -> Cow<'_, [Tool]> {
        let mut dynamic = self.dynamic_tools_for(provider).peekable();
        if dynamic.peek().is_none() {
            return Cow::Borrowed(self.tools.as_deref().unwrap_or(&[]));
        }
        Cow::Owned(
            self.tools
                .as_deref()
                .into_iter()
                .flatten()
                .chain(dynamic)
                .cloned()
                .collect(),
        )
    }

    /// [`Self::effective_tool_list`] for a holder that outlives the request's
    /// borrow (the response spec, and through it every reader of the
    /// response): the request's own `tools`, the one list the parser made,
    /// shared, when no message declares a tool; a list that chains both
    /// otherwise; an empty list when the request declares none.
    pub fn shared_tool_list(&self) -> Arc<[Tool]> {
        self.shared_tool_list_for(ProviderProfile::for_model(&self.model))
    }

    /// [`Self::shared_tool_list`] under `provider`, the model's profile the
    /// caller derived already.
    pub fn shared_tool_list_for(&self, provider: ProviderProfile) -> Arc<[Tool]> {
        let mut dynamic = self.dynamic_tools_for(provider).peekable();
        match (&self.tools, dynamic.peek()) {
            (Some(tools), None) => Arc::clone(tools),
            (None, None) => Arc::default(),
            (_, Some(_)) => self
                .tools
                .as_deref()
                .into_iter()
                .flatten()
                .chain(dynamic)
                .cloned()
                .collect(),
        }
    }

    /// The tools a `tool_choice` may force: [`Self::effective_tool_list`]
    /// narrowed by the choice (see [`ToolChoice::narrow_tools`]). A
    /// `tool_choice` grammar must be built from this set; built from `tools`
    /// alone, a forced call could only ever land on a request-level tool. The
    /// list is borrowed from the request where the choice narrows nothing.
    pub fn callable_tools(&self) -> Cow<'_, [Tool]> {
        self.callable_tools_for(ProviderProfile::for_model(&self.model))
    }

    /// [`Self::callable_tools`] under `provider`, the model's profile the
    /// caller derived already.
    pub fn callable_tools_for(&self, provider: ProviderProfile) -> Cow<'_, [Tool]> {
        let tools = self.effective_tool_list_for(provider);
        match self
            .tool_choice
            .as_ref()
            .and_then(|choice| choice.narrow_tools(&tools))
        {
            Some(narrowed) => Cow::Owned(narrowed),
            None => tools,
        }
    }
}

#[inline]
fn check_range<T: ValidateRange<T> + Copy + Serialize>(
    errors: &mut Option<ValidationErrors>,
    field: &'static str,
    value: Option<T>,
    min: Option<T>,
    max: Option<T>,
) {
    if let Some(val) = value {
        if !val.validate_range(min, max, None, None) {
            push_range_error(errors, field, val, min, max);
        }
    }
}

#[inline]
fn check_custom<T: Serialize + ?Sized>(
    errors: &mut Option<ValidationErrors>,
    field: &'static str,
    value: &T,
    check: fn(&T) -> Result<(), validator::ValidationError>,
) {
    if let Err(err) = check(value) {
        push_custom_error(errors, field, value, err);
    }
}

#[inline]
fn check_custom_copy<T: Copy + Serialize>(
    errors: &mut Option<ValidationErrors>,
    field: &'static str,
    value: Option<T>,
    check: fn(T) -> Result<(), validator::ValidationError>,
) {
    if let Some(val) = value {
        if let Err(err) = check(val) {
            push_custom_error(errors, field, &val, err);
        }
    }
}

#[inline(never)]
fn is_valid_chat_logit_bias(bias: &HashMap<String, f32>) -> bool {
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
fn is_valid_chat_stop(stop: &StringOrArray, limit: usize) -> bool {
    match stop {
        StringOrArray::String(s) => {
            !s.is_empty() && s.len() <= crate::common::MAX_STOP_SEQUENCE_BYTES
        }
        StringOrArray::Array(arr) => {
            arr.len() <= limit
                && arr
                    .iter()
                    .all(|s| !s.is_empty() && s.len() <= crate::common::MAX_STOP_SEQUENCE_BYTES)
        }
    }
}

#[inline(never)]
fn is_valid_json_schema_format(fmt: &ResponseFormat) -> bool {
    match fmt {
        ResponseFormat::JsonSchema { json_schema } => {
            validate_json_schema_shape(&json_schema.name, &json_schema.schema).is_ok()
        }
        _ => true,
    }
}

#[inline(never)]
fn is_valid_non_trivial_tool_choice(
    req: &ChatCompletionRequest,
    provider: ProviderProfile,
    tool_choice: &ToolChoice,
) -> bool {
    validate_non_trivial_tool_choice(req, provider, tool_choice).is_ok()
}

#[inline]
pub(crate) fn is_valid_temperature(value: f32) -> bool {
    value.validate_range(Some(0.0), Some(2.0), None, None)
}

#[inline]
fn is_valid_chat_fields(req: &ChatCompletionRequest, provider: ProviderProfile) -> bool {
    if req.messages.is_empty() {
        return false;
    }
    if let Some(v) = req.frequency_penalty {
        if !v.validate_range(Some(-2.0), Some(2.0), None, None) {
            return false;
        }
    }
    if let Some(bias) = &req.logit_bias {
        if !is_valid_chat_logit_bias(bias) {
            return false;
        }
    }
    #[expect(deprecated, reason = "validating the deprecated max_tokens field")]
    if let Some(v) = req.max_tokens {
        if v < 1 {
            return false;
        }
    }
    if let Some(v) = req.max_completion_tokens {
        if v < 1 {
            return false;
        }
    }
    if let Some(v) = req.n {
        if !(1..=128).contains(&v) {
            return false;
        }
    }
    if let Some(v) = req.presence_penalty {
        if !v.validate_range(Some(-2.0), Some(2.0), None, None) {
            return false;
        }
    }
    if let Some(stop) = &req.stop {
        if !is_valid_chat_stop(stop, provider.chat_stop_limit_for_ingress(&req.model)) {
            return false;
        }
    }
    if let Some(v) = req.temperature {
        if !is_valid_temperature(v) {
            return false;
        }
    }
    if let Some(v) = req.top_logprobs {
        if v > 20 || !req.logprobs {
            return false;
        }
    }
    if let Some(v) = req.top_p {
        if v > 1.0 || v <= 0.0 || v.is_nan() {
            return false;
        }
    }
    if let Some(v) = &req.verbosity {
        if !matches!(v.as_str(), "low" | "medium" | "high") {
            return false;
        }
    }
    if let Some(v) = req.top_k {
        if v != -1 && v < 1 {
            return false;
        }
    }
    if let Some(v) = req.min_p {
        if !v.validate_range(Some(0.0), Some(1.0), None, None) {
            return false;
        }
    }
    if let Some(v) = req.repetition_penalty {
        if !v.validate_range(Some(0.0), Some(2.0), None, None) {
            return false;
        }
    }
    true
}

#[inline]
fn is_valid_chat_cross_parameters(
    req: &ChatCompletionRequest,
    provider: ProviderProfile,
    generic_has_root: Option<bool>,
) -> bool {
    if req.stream_options.is_some() && !req.stream {
        return false;
    }
    if let (Some(min), Some(max)) = (req.min_tokens, req.output_token_cap()) {
        if min > max {
            return false;
        }
    }
    if let Some(fmt) = &req.response_format {
        let has_format_constraint = matches!(
            fmt,
            ResponseFormat::JsonObject
                | ResponseFormat::JsonSchema { .. }
                | ResponseFormat::StructuralTag { .. }
        );
        if has_format_constraint && (req.regex.is_some() || req.ebnf.is_some()) {
            return false;
        }
        if !is_valid_json_schema_format(fmt) {
            return false;
        }
    }
    if req.regex.is_some() && req.ebnf.is_some() {
        return false;
    }
    if let Some(tools) = req.tools.as_deref() {
        for tool in tools {
            if tool.function.name.is_empty()
                || tool
                    .function
                    .parameters
                    .as_ref()
                    .is_some_and(|schema| !schema.is_object())
            {
                return false;
            }
        }
    }
    if let Some(tool_choice) = &req.tool_choice {
        if !matches!(
            tool_choice,
            ToolChoice::Value(ToolChoiceValue::None | ToolChoiceValue::Auto)
        ) && !is_valid_non_trivial_tool_choice(req, provider, tool_choice)
        {
            return false;
        }
    }
    if req.continue_final_message && req.add_generation_prompt == Some(true) {
        return false;
    }
    match generic_has_root {
        Some(has_root) => !has_root,
        None if provider == ProviderProfile::Generic => !req
            .messages
            .iter()
            .any(|m| matches!(m, ChatMessage::Root { .. })),
        None => provider.is_valid_non_generic_chat(req),
    }
}

impl ChatCompletionRequest {
    #[cold]
    #[inline(never)]
    fn collect_validation_errors(&self, provider: ProviderProfile) -> Result<(), ValidationErrors> {
        let mut errors = None;
        self.validate_fields(&mut errors, provider);
        if let Some(errors) = errors {
            return Err(errors);
        }
        validate_chat_cross_parameters(self, provider).map_err(schema_validation_error)
    }

    #[inline(never)]
    fn fill_default_tool_choice(&mut self, tools_empty: bool) {
        let choice_value = if tools_empty {
            ToolChoiceValue::None
        } else {
            ToolChoiceValue::Auto
        };
        self.tool_choice = Some(ToolChoice::Value(choice_value));
    }

    #[cold]
    #[inline(never)]
    #[expect(
        deprecated,
        reason = "the migration of deprecated functions and function_call fields"
    )]
    fn migrate_deprecated_fields(&mut self) {
        if self.functions.is_some() && self.tools.is_none() {
            self.migrate_deprecated_functions();
        }
        if self.function_call.is_some() && self.tool_choice.is_none() {
            self.migrate_deprecated_function_call();
        }
    }

    #[inline]
    fn validate_fields(&self, e: &mut Option<ValidationErrors>, provider: ProviderProfile) {
        check_custom(e, "messages", self.messages.as_slice(), validate_messages);
        check_range(
            e,
            "frequency_penalty",
            self.frequency_penalty,
            Some(-2.0),
            Some(2.0),
        );
        if let Some(bias) = &self.logit_bias {
            check_custom(e, "logit_bias", bias, validate_logit_bias);
        }
        #[expect(deprecated, reason = "validating the deprecated max_tokens field")]
        check_range(e, "max_tokens", self.max_tokens, Some(1), None);
        check_range(
            e,
            "max_completion_tokens",
            self.max_completion_tokens,
            Some(1),
            None,
        );
        check_range(e, "n", self.n, Some(1), Some(128));
        check_range(
            e,
            "presence_penalty",
            self.presence_penalty,
            Some(-2.0),
            Some(2.0),
        );
        if let Some(stop) = &self.stop {
            if let Err(err) =
                validate_stop_limit(stop, provider.chat_stop_limit_for_ingress(&self.model))
            {
                push_custom_error(e, "stop", stop, err);
            }
        }
        check_range(e, "temperature", self.temperature, Some(0.0), Some(2.0));
        check_range(e, "top_logprobs", self.top_logprobs, Some(0), Some(20));
        check_custom_copy(e, "top_p", self.top_p, validate_top_p_value);
        if let Some(v) = &self.verbosity {
            check_custom(e, "verbosity", v.as_str(), validate_verbosity);
        }
        check_custom_copy(e, "top_k", self.top_k, validate_top_k_value);
        check_range(e, "min_p", self.min_p, Some(0.0), Some(1.0));
        check_range(e, "min_tokens", self.min_tokens, Some(0), None);
        check_range(
            e,
            "repetition_penalty",
            self.repetition_penalty,
            Some(0.0),
            Some(2.0),
        );
    }

    #[inline]
    fn validate_with(
        &self,
        provider: impl FnOnce() -> ProviderProfile,
    ) -> Result<(), ValidationErrors> {
        let provider = provider();
        if is_valid_chat_fields(self, provider)
            && is_valid_chat_cross_parameters(self, provider, None)
        {
            return Ok(());
        }
        self.collect_validation_errors(provider)
    }

    /// Normalize and validate using one [`ProviderProfile::for_model`] lookup:
    /// no normalization step below mutates `self.model`.
    #[cfg(feature = "axum")]
    #[inline]
    pub(crate) fn normalize_and_validate(&mut self) -> Result<(), ValidationErrors> {
        let provider = ProviderProfile::for_model(&self.model);
        self.normalize_and_validate_with(provider)
    }

    // Keep in sync with `typed_poll_chat`, which mirrors this method's two-field Generic/OpenAi subset.
    #[cfg(feature = "axum")]
    #[inline]
    fn normalize_and_validate_with(
        &mut self,
        provider: ProviderProfile,
    ) -> Result<(), ValidationErrors> {
        #[expect(
            deprecated,
            reason = "checking deprecated functions and function_call fields"
        )]
        if self.functions.is_some() || self.function_call.is_some() {
            self.migrate_deprecated_fields();
        }
        let generic_has_root = if provider == ProviderProfile::Generic {
            Some(crate::profile::normalize_generic_chat_and_check_root(self))
        } else {
            provider.normalize_non_generic_chat(self);
            None
        };
        if let Some(tools) = &self.tools {
            if self.tool_choice.is_none() {
                self.fill_default_tool_choice(tools.is_empty());
            }
        }
        if is_valid_chat_fields(self, provider)
            && is_valid_chat_cross_parameters(self, provider, generic_has_root)
        {
            return Ok(());
        }
        self.collect_validation_errors(provider)
    }
}
impl Normalizable for ChatCompletionRequest {
    /// Normalize the request:
    /// 1. Migrate the deprecated `functions` to `tools` and `function_call` to
    ///    `tool_choice`, clear the deprecated field and log a warning. A
    ///    deprecated field sent beside its replacement is left as sent
    /// 2. Apply the provider profile's rewrites
    ///    ([`ProviderProfile::normalize_chat`]). The profile sees the
    ///    migrated fields, so its rules read the tools and the tool choice
    ///    from `tools` and `tool_choice` only
    /// 3. Fill OpenAI's default `tool_choice` where the profile leaves none
    ///    and the request has `tools`: `auto`, or `none` for an empty list
    ///
    /// The deprecated `max_tokens` is not migrated: a proxied request reaches
    /// its upstream with the cap under the name the client wrote, and the
    /// router reads the number through [`Self::output_token_cap`].
    fn normalize(&mut self) {
        self.normalize_with_profile(ProviderProfile::for_model(&self.model));
    }
}

impl ChatCompletionRequest {
    /// Shared normalization body using a pre-resolved [`ProviderProfile`].
    #[inline]
    fn normalize_with_profile(&mut self, provider: ProviderProfile) {
        #[expect(
            deprecated,
            reason = "checking deprecated functions and function_call fields"
        )]
        if self.functions.is_some() || self.function_call.is_some() {
            self.migrate_deprecated_fields();
        }

        provider.normalize_chat(self);

        if let Some(tools) = &self.tools {
            if self.tool_choice.is_none() {
                self.fill_default_tool_choice(tools.is_empty());
            }
        }
    }

    #[cold]
    #[inline(never)]
    #[expect(
        deprecated,
        reason = "the migration of the deprecated functions to tools"
    )]
    fn migrate_deprecated_functions(&mut self) {
        tracing::warn!("functions is deprecated, use tools instead");
        self.tools = self.functions.as_ref().map(|functions| {
            functions
                .iter()
                .map(|func| Tool {
                    tool_type: "function".to_string(),
                    function: func.clone(),
                })
                .collect()
        });
        self.functions = None;
    }

    #[cold]
    #[inline(never)]
    #[expect(
        deprecated,
        reason = "the migration of the deprecated function_call to tool_choice"
    )]
    fn migrate_deprecated_function_call(&mut self) {
        tracing::warn!("function_call is deprecated, use tool_choice instead");
        self.tool_choice = self.function_call.as_ref().map(|fc| match fc {
            FunctionCall::None => ToolChoice::Value(ToolChoiceValue::None),
            FunctionCall::Auto => ToolChoice::Value(ToolChoiceValue::Auto),
            FunctionCall::Function { name } => ToolChoice::Function {
                tool_type: "function".to_string(),
                function: FunctionChoice { name: name.clone() },
            },
        });
        self.function_call = None;
    }
}

impl Validate for ChatCompletionRequest {
    fn validate(&self) -> Result<(), ValidationErrors> {
        self.validate_with(|| ProviderProfile::for_model(&self.model))
    }
}

impl<'v_a> ValidateArgs<'v_a> for ChatCompletionRequest {
    type Args = ();

    fn validate_with_args(&self, (): Self::Args) -> Result<(), ValidationErrors> {
        self.validate()
    }
}

impl GenerationRequest for ChatCompletionRequest {
    fn second_send(&self) -> crate::common::SecondSend {
        crate::second_send::judged(self)
    }

    fn rid(&self) -> Option<&str> {
        self.rid.as_deref()
    }

    fn hides_first_token(&self) -> bool {
        !self.stream_reasoning || self.other.get("include_reasoning") == Some(&Value::Bool(false))
    }

    fn max_output_tokens(&self) -> Option<u32> {
        self.output_token_cap()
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
        self.joined_text(|_, _| {})
    }

    fn routing_text(&self) -> String {
        let mut markers = 0;
        self.joined_text(|buffer, part| {
            if markers < PART_MARKERS_A_REQUEST {
                markers += 1;
                push_part_marker(buffer, part);
            }
        })
    }
}

impl ChatCompletionRequest {
    /// The request's text in message and part order, each piece that is not
    /// empty joined to the text before it by one space; `other` is handed
    /// each part that is no text, at its place.
    fn joined_text(&self, mut other: impl FnMut(&mut String, &ContentPart)) -> String {
        fn join(buffer: &mut String, text: &str) {
            if !text.is_empty() {
                if !buffer.is_empty() {
                    buffer.push(' ');
                }
                buffer.push_str(text);
            }
        }
        let mut buffer = String::new();
        let mut join_content = |buffer: &mut String, content: &MessageContent| match content {
            MessageContent::Text(text) => join(buffer, text),
            MessageContent::Parts(parts) => {
                for part in parts {
                    match part.text() {
                        Some(text) => join(buffer, text),
                        None => other(buffer, part),
                    }
                }
            }
        };
        for msg in &self.messages {
            match msg {
                ChatMessage::System { content, .. }
                | ChatMessage::User { content, .. }
                | ChatMessage::Tool { content, .. }
                | ChatMessage::Developer { content, .. }
                | ChatMessage::Root { content, .. } => join_content(&mut buffer, content),
                ChatMessage::Assistant {
                    content, reasoning, ..
                } => {
                    if let Some(content) = content {
                        join_content(&mut buffer, content);
                    }
                    if let Some(text) = &reasoning.text {
                        join(&mut buffer, text);
                    }
                }
                ChatMessage::Function { content, .. } => {
                    if let Some(content) = content {
                        join(&mut buffer, content);
                    }
                }
            }
        }
        buffer
    }
}

/// Joins the marker of a part that is no text to the routing text. Out of
/// line: a request of text alone never comes here, and its walk stays the
/// walk of `extract_text_for_routing`.
#[cold]
fn push_part_marker(buffer: &mut String, part: &ContentPart) {
    push_marker(buffer, part_digest(part));
}

/// The digest of a part that is no text, for its marker in the routing text:
/// the part's kind and what it names (omitting known presigned query parameters
/// on HTTP(S) URLs, or the inline data; the members of an unknown part), reading
/// [`PART_DIGEST_BYTES`] at most. It reads the reference, never the media.
fn part_digest(part: &ContentPart) -> u64 {
    let mut budget = PART_DIGEST_BYTES;
    let (kind, reference, fold): (_, _, fn(u64, &str, &mut usize) -> u64) = match part {
        ContentPart::ImageUrl { image_url } => ("image_url", image_url.url.as_str(), fold_url),
        ContentPart::AudioUrl { audio_url } => ("audio_url", audio_url.url.as_str(), fold_url),
        ContentPart::InputAudio { input_audio } => {
            ("input_audio", input_audio.data.as_str(), fold_sampled)
        }
        ContentPart::VideoUrl { video_url } => ("video_url", video_url.url.as_str(), fold_url),
        ContentPart::Text { text } | ContentPart::Refusal { refusal: text } => {
            ("text", text.as_str(), fold_sampled)
        }
        ContentPart::Unknown(fields) => return fold_members(FNV_OFFSET, fields, &mut budget),
    };
    fold(fnv1a(FNV_OFFSET, kind.as_bytes()), reference, &mut budget)
}

/// The complete (non-streamed) answer of the chat completions route, object
/// `chat.completion`: the choices with their messages, and the usage.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String, // "chat.completion"
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: Option<Usage>,
    pub system_fingerprint: Option<String>,
    /// The service tier the completion ran under. Always present, as the
    /// OpenAI API sends it; the gateway has one tier, `default`.
    #[serde(default = "default_service_tier")]
    pub service_tier: String,
    /// The prompt as rendered for the model, on the answer of a request that
    /// set `return_prompt_text`: the chat template's output, with the
    /// special tokens and the generation prefix the template wrote. The
    /// gateway's gRPC path returns it for a request that sends the worker no
    /// media; where media
    /// travels to the worker with the prompt, the answer carries none. The
    /// rule follows what
    /// was sent: an image that a text-only model's template turned into a
    /// note in the prompt sent no media, and the answer carries the prompt,
    /// note included. Absent otherwise.
    pub prompt_text: Option<String>,
}

/// The one service tier the gateway serves.
pub const DEFAULT_SERVICE_TIER: &str = "default";

fn default_service_tier() -> String {
    DEFAULT_SERVICE_TIER.to_string()
}

impl ChatCompletionResponse {
    /// Create a new builder for ChatCompletionResponse
    pub fn builder(
        id: impl Into<String>,
        model: impl Into<String>,
    ) -> ChatCompletionResponseBuilder {
        ChatCompletionResponseBuilder::new(id, model)
    }
}

/// Response message structure for ChatCompletionResponse (different from request ChatMessage)
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
pub struct ChatCompletionMessage {
    pub role: String, // Always "assistant" for responses
    /// Always present, `null` on a tool-call turn (as the OpenAI API sends it).
    pub content: Option<String>,
    /// Always present, as the OpenAI API sends it; the gateway produces no
    /// refusals, so it is `null`.
    #[serde(default)]
    pub refusal: Option<String>,
    /// Always present, as the OpenAI API sends it; the gateway attaches no
    /// annotations of its own, so the list is empty unless an upstream sent
    /// some. An upstream's missing key or `null` reads as the empty list.
    #[serde(default, deserialize_with = "deserialize_null_as_empty_vec")]
    pub annotations: Vec<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    pub reasoning_content: Option<String>,
}

/// One generated alternative of a chat completion: its index, the assistant
/// message, the log probabilities (`null` unless requested) and the reason
/// generation stopped.
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
pub struct ChatChoice {
    pub index: u32,
    pub message: ChatCompletionMessage,
    /// Always present (`null` unless log probabilities were requested), as
    /// the OpenAI API sends it.
    pub logprobs: Option<ChatLogProbs>,
    pub finish_reason: Option<String>, // "stop", "length", "tool_calls", "content_filter", "function_call"
    /// Information about which stop condition was matched
    #[serde(skip_serializing_if = "Option::is_none")]
    pub matched_stop: Option<Value>, // Can be string or integer
    /// Hidden states from the model (an engine extension)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hidden_states: Option<Vec<f32>>,
}

/// One chunk of a streamed chat completion, object `chat.completion.chunk`: the
/// choices' deltas and, when requested, the usage (on the last chunk, or the
/// running usage on every chunk with `continuous_usage_stats`).
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
pub struct ChatCompletionStreamResponse {
    pub id: String,
    pub object: String, // "chat.completion.chunk"
    pub created: u64,
    pub model: String,
    pub system_fingerprint: Option<String>,
    /// The prompt as rendered for the model
    /// ([`ChatCompletionResponse::prompt_text`]). The gateway's gRPC path
    /// writes it on the first chunk that opens a choice and on no other, so
    /// a stream of several choices carries it once.
    pub prompt_text: Option<String>,
    pub choices: Vec<ChatStreamChoice>,
    pub usage: Option<Usage>,
}

impl ChatCompletionStreamResponse {
    /// Create a new builder for ChatCompletionStreamResponse
    pub fn builder(
        id: impl Into<String>,
        model: impl Into<String>,
    ) -> ChatCompletionStreamResponseBuilder {
        ChatCompletionStreamResponseBuilder::new(id, model)
    }
}

/// Delta structure for streaming chat completion responses
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
pub struct ChatMessageDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallDelta>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
}

/// One alternative's part of a streamed chunk: its index, the delta since the
/// previous chunk, the log probabilities when requested, and the finish reason
/// once it stops.
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
pub struct ChatStreamChoice {
    pub index: u32,
    pub delta: ChatMessageDelta,
    pub logprobs: Option<ChatLogProbs>,
    pub finish_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub matched_stop: Option<Value>,
}

// Distinct `SLOT` constants give each `SerializeStruct::serialize_field` call a single
// monomorphization so field framing stays inline without escaping `&mut SerializeStruct`.
#[repr(transparent)]
struct SerSlot<'a, const SLOT: u8, T: ?Sized>(&'a T);

impl<const SLOT: u8, T: Serialize + ?Sized> Serialize for SerSlot<'_, SLOT, T> {
    #[inline(always)]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.serialize(serializer)
    }
}

#[repr(transparent)]
struct StrSlot<'a, const SLOT: u8>(&'a String);

impl<const SLOT: u8> Serialize for StrSlot<'_, SLOT> {
    #[inline(always)]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.0.as_str())
    }
}

#[repr(transparent)]
struct SomeSlot<'a, const SLOT: u8, T: ?Sized>(&'a T);

impl<const SLOT: u8, T: Serialize + ?Sized> Serialize for SomeSlot<'_, SLOT, T> {
    #[inline(always)]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_some(self.0)
    }
}

#[repr(transparent)]
struct SomeStrSlot<'a, const SLOT: u8>(&'a String);

impl<const SLOT: u8> Serialize for SomeStrSlot<'_, SLOT> {
    #[inline(always)]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_some(self.0.as_str())
    }
}

#[repr(transparent)]
struct OptStrSlot<'a, const SLOT: u8>(&'a Option<String>);

impl<const SLOT: u8> Serialize for OptStrSlot<'_, SLOT> {
    #[inline(always)]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self.0.as_deref() {
            Some(v) => serializer.serialize_some(v),
            None => serializer.serialize_none(),
        }
    }
}

#[repr(transparent)]
struct OptSlot<'a, const SLOT: u8, T>(&'a Option<T>);

impl<const SLOT: u8, T: Serialize> Serialize for OptSlot<'_, SLOT, T> {
    #[inline(always)]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self.0.as_ref() {
            Some(v) => serializer.serialize_some(v),
            None => serializer.serialize_none(),
        }
    }
}

#[repr(transparent)]
struct SliceSlot<'a, const SLOT: u8, T>(&'a Vec<T>);

impl<const SLOT: u8, T: Serialize> Serialize for SliceSlot<'_, SLOT, T> {
    #[inline(always)]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.as_slice().serialize(serializer)
    }
}

#[repr(transparent)]
struct SomeSliceSlot<'a, const SLOT: u8, T>(&'a Vec<T>);

impl<const SLOT: u8, T: Serialize> Serialize for SomeSliceSlot<'_, SLOT, T> {
    #[inline(always)]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_some(self.0.as_slice())
    }
}

#[inline(never)]
fn ser_value_slice<S: Serializer>(values: &[Value], serializer: S) -> Result<S::Ok, S::Error> {
    values.serialize(serializer)
}

#[repr(transparent)]
struct EmptyOrValueSliceSlot<'a, const SLOT: u8>(&'a Vec<Value>);

impl<const SLOT: u8> Serialize for EmptyOrValueSliceSlot<'_, SLOT> {
    #[inline(always)]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let values = self.0.as_slice();
        if values.is_empty() {
            serializer.serialize_seq(Some(0))?.end()
        } else {
            ser_value_slice(values, serializer)
        }
    }
}

// Distinct slots across `ChatLogProbs`, `ChatLogProbsContent`, and `TopLogProb` keep every
// `serialize_field` inline so `&mut Serializer` never escapes, preserving `nocapture` on
// `to_writer::<ChatCompletionResponse>` and `to_writer::<ChatCompletionStreamResponse>`.
#[repr(transparent)]
struct TopLogProbSlot<'a>(&'a crate::common::TopLogProb);

impl Serialize for TopLogProbSlot<'_> {
    #[inline(always)]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let crate::common::TopLogProb {
            token,
            logprob,
            bytes,
        } = self.0;
        let mut s = serializer.serialize_struct("TopLogProb", 3)?;
        s.serialize_field("token", &StrSlot::<66>(token))?;
        s.serialize_field("logprob", &SerSlot::<67, _>(logprob))?;
        s.serialize_field("bytes", &OptSlot::<68, _>(bytes))?;
        s.end()
    }
}

#[repr(transparent)]
struct TopLogProbSliceSlot<'a>(&'a Vec<crate::common::TopLogProb>);

impl Serialize for TopLogProbSliceSlot<'_> {
    #[inline(always)]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let items = self.0.as_slice();
        let mut seq = serializer.serialize_seq(Some(items.len()))?;
        for item in items {
            seq.serialize_element(&TopLogProbSlot(item))?;
        }
        seq.end()
    }
}

#[repr(transparent)]
struct ChatLogProbsContentSlot<'a>(&'a crate::common::ChatLogProbsContent);

impl Serialize for ChatLogProbsContentSlot<'_> {
    #[inline(always)]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let crate::common::ChatLogProbsContent {
            token,
            logprob,
            bytes,
            top_logprobs,
        } = self.0;
        let mut s = serializer.serialize_struct("ChatLogProbsContent", 4)?;
        s.serialize_field("token", &StrSlot::<62>(token))?;
        s.serialize_field("logprob", &SerSlot::<63, _>(logprob))?;
        s.serialize_field("bytes", &OptSlot::<64, _>(bytes))?;
        s.serialize_field(
            "top_logprobs",
            &SerSlot::<65, _>(&TopLogProbSliceSlot(top_logprobs)),
        )?;
        s.end()
    }
}

#[repr(transparent)]
struct OptLogProbsContentSliceSlot<'a, const SLOT: u8>(
    &'a Option<Vec<crate::common::ChatLogProbsContent>>,
);

impl<const SLOT: u8> Serialize for OptLogProbsContentSliceSlot<'_, SLOT> {
    #[inline(always)]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        struct Slice<'a>(&'a [crate::common::ChatLogProbsContent]);
        impl Serialize for Slice<'_> {
            #[inline(always)]
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                let mut seq = serializer.serialize_seq(Some(self.0.len()))?;
                for item in self.0 {
                    seq.serialize_element(&ChatLogProbsContentSlot(item))?;
                }
                seq.end()
            }
        }
        match self.0.as_deref() {
            Some(items) => serializer.serialize_some(&Slice(items)),
            None => serializer.serialize_none(),
        }
    }
}

#[repr(transparent)]
struct ChatLogProbsSlot<'a>(&'a ChatLogProbs);

impl Serialize for ChatLogProbsSlot<'_> {
    #[inline(never)]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self.0 {
            ChatLogProbs::Detailed { content, refusal } => {
                let mut s = serializer.serialize_struct("ChatLogProbs", 2)?;
                s.serialize_field("content", &OptLogProbsContentSliceSlot::<60>(content))?;
                s.serialize_field("refusal", &OptLogProbsContentSliceSlot::<61>(refusal))?;
                s.end()
            }
            ChatLogProbs::Raw(value) => value.serialize(serializer),
        }
    }
}

#[repr(transparent)]
struct OptLogProbsSlot<'a, const SLOT: u8>(&'a Option<ChatLogProbs>);

impl<const SLOT: u8> Serialize for OptLogProbsSlot<'_, SLOT> {
    #[inline(always)]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self.0.as_ref() {
            Some(lp) => serializer.serialize_some(&ChatLogProbsSlot(lp)),
            None => serializer.serialize_none(),
        }
    }
}

trait ChatExtraLen {
    fn extra_len(&self) -> usize;
}

impl ChatExtraLen for ChatCompletionResponse {
    #[inline(always)]
    fn extra_len(&self) -> usize {
        usize::from(self.usage.is_some())
            + usize::from(self.system_fingerprint.is_some())
            + usize::from(self.prompt_text.is_some())
    }
}

impl ChatExtraLen for ChatCompletionMessage {
    #[inline(always)]
    fn extra_len(&self) -> usize {
        usize::from(self.tool_calls.is_some())
    }
}

impl ChatExtraLen for ChatChoice {
    #[inline(always)]
    fn extra_len(&self) -> usize {
        usize::from(self.matched_stop.is_some()) + usize::from(self.hidden_states.is_some())
    }
}

impl ChatExtraLen for ChatCompletionStreamResponse {
    #[inline(always)]
    fn extra_len(&self) -> usize {
        usize::from(self.system_fingerprint.is_some())
            + usize::from(self.prompt_text.is_some())
            + usize::from(self.usage.is_some())
    }
}

impl ChatExtraLen for ChatMessageDelta {
    #[inline(always)]
    fn extra_len(&self) -> usize {
        usize::from(self.role.is_some())
            + usize::from(self.tool_calls.is_some())
            + usize::from(self.reasoning_content.is_some())
    }
}

impl ChatExtraLen for ChatStreamChoice {
    #[inline(always)]
    fn extra_len(&self) -> usize {
        usize::from(self.matched_stop.is_some())
    }
}

#[inline(never)]
fn deferred_extra_len<S, T: ChatExtraLen>(value: &T, _: std::marker::PhantomData<S>) -> usize {
    value.extra_len()
}

impl Serialize for ChatCompletionResponse {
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
            service_tier,
            prompt_text,
        } = self;
        let len = 6 + deferred_extra_len(self, std::marker::PhantomData::<S>);
        let mut s = serializer.serialize_struct("ChatCompletionResponse", len)?;
        s.serialize_field("id", &StrSlot::<0>(id))?;
        s.serialize_field("object", &StrSlot::<1>(object))?;
        s.serialize_field("created", &SerSlot::<2, _>(created))?;
        s.serialize_field("model", &StrSlot::<3>(model))?;
        s.serialize_field("choices", &SliceSlot::<4, ChatChoice>(choices))?;
        if let Some(usage) = usage {
            s.serialize_field("usage", &crate::common::SomeUsageSlot::<1>(usage))?;
        } else {
            s.skip_field("usage")?;
        }
        if let Some(fp) = system_fingerprint {
            s.serialize_field("system_fingerprint", &SomeStrSlot::<6>(fp))?;
        } else {
            s.skip_field("system_fingerprint")?;
        }
        s.serialize_field("service_tier", &StrSlot::<7>(service_tier))?;
        if let Some(prompt_text) = prompt_text {
            s.serialize_field("prompt_text", &SomeStrSlot::<8>(prompt_text))?;
        } else {
            s.skip_field("prompt_text")?;
        }
        s.end()
    }
}

impl Serialize for ChatCompletionMessage {
    #[inline(always)]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Self {
            role,
            content,
            refusal,
            annotations,
            tool_calls,
            reasoning_content,
        } = self;
        let len = 5 + deferred_extra_len(self, std::marker::PhantomData::<S>);
        let mut s = serializer.serialize_struct("ChatCompletionMessage", len)?;
        s.serialize_field("role", &StrSlot::<10>(role))?;
        s.serialize_field("content", &OptStrSlot::<11>(content))?;
        s.serialize_field("refusal", &OptStrSlot::<12>(refusal))?;
        s.serialize_field("annotations", &EmptyOrValueSliceSlot::<13>(annotations))?;
        if let Some(tool_calls) = tool_calls {
            s.serialize_field("tool_calls", &SomeSliceSlot::<14, ToolCall>(tool_calls))?;
        } else {
            s.skip_field("tool_calls")?;
        }
        s.serialize_field("reasoning_content", &OptStrSlot::<15>(reasoning_content))?;
        s.end()
    }
}

impl Serialize for ChatChoice {
    #[inline(always)]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Self {
            index,
            message,
            logprobs,
            finish_reason,
            matched_stop,
            hidden_states,
        } = self;
        let len = 4 + deferred_extra_len(self, std::marker::PhantomData::<S>);
        let mut s = serializer.serialize_struct("ChatChoice", len)?;
        s.serialize_field("index", &SerSlot::<20, _>(index))?;
        s.serialize_field("message", &SerSlot::<21, _>(message))?;
        s.serialize_field("logprobs", &OptLogProbsSlot::<22>(logprobs))?;
        s.serialize_field("finish_reason", &OptStrSlot::<23>(finish_reason))?;
        if let Some(matched_stop) = matched_stop {
            s.serialize_field("matched_stop", &SomeSlot::<24, _>(matched_stop))?;
        } else {
            s.skip_field("matched_stop")?;
        }
        if let Some(hidden_states) = hidden_states {
            s.serialize_field("hidden_states", &SomeSlot::<25, _>(hidden_states))?;
        } else {
            s.skip_field("hidden_states")?;
        }
        s.end()
    }
}

impl Serialize for ChatCompletionStreamResponse {
    #[inline]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Self {
            id,
            object,
            created,
            model,
            system_fingerprint,
            prompt_text,
            choices,
            usage,
        } = self;
        let len = 5 + deferred_extra_len(self, std::marker::PhantomData::<S>);
        let mut s = serializer.serialize_struct("ChatCompletionStreamResponse", len)?;
        s.serialize_field("id", &StrSlot::<30>(id))?;
        s.serialize_field("object", &StrSlot::<31>(object))?;
        s.serialize_field("created", &SerSlot::<32, _>(created))?;
        s.serialize_field("model", &StrSlot::<33>(model))?;
        if let Some(fp) = system_fingerprint {
            s.serialize_field("system_fingerprint", &SomeStrSlot::<34>(fp))?;
        } else {
            s.skip_field("system_fingerprint")?;
        }
        if let Some(prompt_text) = prompt_text {
            s.serialize_field("prompt_text", &SomeStrSlot::<35>(prompt_text))?;
        } else {
            s.skip_field("prompt_text")?;
        }
        s.serialize_field("choices", &SliceSlot::<36, ChatStreamChoice>(choices))?;
        if let Some(usage) = usage {
            s.serialize_field("usage", &SomeSlot::<37, _>(usage))?;
        } else {
            s.skip_field("usage")?;
        }
        s.end()
    }
}

impl Serialize for ChatMessageDelta {
    #[inline(always)]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Self {
            role,
            content,
            tool_calls,
            reasoning_content,
        } = self;
        if let Some(content) = content {
            let len = 1 + deferred_extra_len(self, std::marker::PhantomData::<S>);
            let mut s = serializer.serialize_struct("ChatMessageDelta", len)?;
            if let Some(role) = role {
                s.serialize_field("role", &SomeStrSlot::<40>(role))?;
            } else {
                s.skip_field("role")?;
            }
            s.serialize_field("content", &SomeStrSlot::<41>(content))?;
            if let Some(tool_calls) = tool_calls {
                s.serialize_field(
                    "tool_calls",
                    &SomeSliceSlot::<42, ToolCallDelta>(tool_calls),
                )?;
            } else {
                s.skip_field("tool_calls")?;
            }
            if let Some(reasoning_content) = reasoning_content {
                s.serialize_field("reasoning_content", &SomeStrSlot::<43>(reasoning_content))?;
            } else {
                s.skip_field("reasoning_content")?;
            }
            return s.end();
        }
        let len = deferred_extra_len(self, std::marker::PhantomData::<S>);
        let mut s = serializer.serialize_struct("ChatMessageDelta", len)?;
        if let Some(role) = role {
            s.serialize_field("role", &SomeStrSlot::<44>(role))?;
        } else {
            s.skip_field("role")?;
        }
        s.skip_field("content")?;
        if let Some(tool_calls) = tool_calls {
            s.serialize_field(
                "tool_calls",
                &SomeSliceSlot::<45, ToolCallDelta>(tool_calls),
            )?;
        } else {
            s.skip_field("tool_calls")?;
        }
        if let Some(reasoning_content) = reasoning_content {
            s.serialize_field("reasoning_content", &SomeStrSlot::<46>(reasoning_content))?;
        } else {
            s.skip_field("reasoning_content")?;
        }
        s.end()
    }
}

impl Serialize for ChatStreamChoice {
    #[inline(always)]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Self {
            index,
            delta,
            logprobs,
            finish_reason,
            matched_stop,
        } = self;
        let len = 4 + deferred_extra_len(self, std::marker::PhantomData::<S>);
        let mut s = serializer.serialize_struct("ChatStreamChoice", len)?;
        s.serialize_field("index", &SerSlot::<50, _>(index))?;
        s.serialize_field("delta", &SerSlot::<51, _>(delta))?;
        s.serialize_field("logprobs", &OptLogProbsSlot::<52>(logprobs))?;
        s.serialize_field("finish_reason", &OptStrSlot::<53>(finish_reason))?;
        if let Some(matched_stop) = matched_stop {
            s.serialize_field("matched_stop", &SomeSlot::<54, _>(matched_stop))?;
        } else {
            s.skip_field("matched_stop")?;
        }
        s.end()
    }
}

/// [`ChatMessageDelta`] over text it may borrow: the same fields, attributes
/// and bytes on the wire, for a stream that writes each delta once and need
/// not copy its text out of the buffer the delta was read into.
#[derive(Debug, Clone, Serialize)]
pub struct ChatMessageDeltaRef<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<Cow<'a, str>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<Cow<'a, str>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallDelta>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<Cow<'a, str>>,
}

/// [`ChatStreamChoice`] with a [`ChatMessageDeltaRef`]: the same bytes on the
/// wire as the owned choice.
#[derive(Debug, Clone, Serialize)]
pub struct ChatStreamChoiceRef<'a> {
    pub index: u32,
    pub delta: ChatMessageDeltaRef<'a>,
    pub logprobs: Option<ChatLogProbs>,
    pub finish_reason: Option<Cow<'a, str>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub matched_stop: Option<Value>,
}

impl<'a> From<ChatStreamChoice> for ChatStreamChoiceRef<'a> {
    /// The owned choice's text as its own (an owned [`Cow`] each). The owned
    /// types are taken apart field by field with no rest pattern, so a field
    /// added to either of them is a compile error here until the borrowed
    /// type carries it too.
    fn from(choice: ChatStreamChoice) -> Self {
        let ChatStreamChoice {
            index,
            delta,
            logprobs,
            finish_reason,
            matched_stop,
        } = choice;
        let ChatMessageDelta {
            role,
            content,
            tool_calls,
            reasoning_content,
        } = delta;
        ChatStreamChoiceRef {
            index,
            delta: ChatMessageDeltaRef {
                role: role.map(Cow::Owned),
                content: content.map(Cow::Owned),
                tool_calls,
                reasoning_content: reasoning_content.map(Cow::Owned),
            },
            logprobs,
            finish_reason: finish_reason.map(Cow::Owned),
            matched_stop,
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{json, Value};

    use super::{
        thinking_from_reasoning_effort, ChatCompletionRequest, ChatMessage, ChatMessageDelta,
        ChatMessageDeltaRef, ChatStreamChoice, ChatStreamChoiceRef, GenerationRequest,
        MessageContent, ThinkingParam, ThinkingType,
    };
    use crate::{
        common::{ContentPart, FunctionCallDelta, FunctionCallResponse, ToolCall, ToolCallDelta},
        profile::ProviderProfile,
    };

    /// The borrowed stream choice serializes to the bytes of the owned one, shape for shape:
    /// text deltas, a reasoning delta, a tool call's start and arguments, the finishing choice,
    /// a role, a matched stop.
    #[test]
    fn borrowed_stream_choice_serializes_as_the_owned_one() {
        let delta = |role: Option<&str>,
                     content: Option<&str>,
                     reasoning: Option<&str>,
                     tool_calls: Option<Vec<ToolCallDelta>>| ChatMessageDelta {
            role: role.map(str::to_string),
            content: content.map(str::to_string),
            tool_calls,
            reasoning_content: reasoning.map(str::to_string),
        };
        let call = |id: Option<&str>, name: Option<&str>, arguments: Option<&str>| {
            vec![ToolCallDelta {
                index: 1,
                id: id.map(str::to_string),
                tool_type: id.map(|_| "function".to_string()),
                function: Some(FunctionCallDelta {
                    name: name.map(str::to_string),
                    arguments: arguments.map(str::to_string),
                }),
            }]
        };
        let shapes = [
            (
                delta(None, Some("Hello, \"world\" \u{1f600}"), None, None),
                None,
                None,
            ),
            (delta(None, None, Some("let me think"), None), None, None),
            (
                delta(
                    None,
                    None,
                    None,
                    Some(call(Some("call_1"), Some("lookup"), None)),
                ),
                None,
                None,
            ),
            (
                delta(None, None, None, Some(call(None, None, Some("{\"q\":")))),
                None,
                None,
            ),
            (delta(None, None, None, None), Some("tool_calls"), None),
            (delta(Some("assistant"), Some(""), None, None), None, None),
            (
                delta(None, Some("done"), None, None),
                Some("stop"),
                Some(json!("</s>")),
            ),
        ];
        for (delta, finish_reason, matched_stop) in shapes {
            let owned = ChatStreamChoice {
                index: 3,
                delta,
                logprobs: None,
                finish_reason: finish_reason.map(str::to_string),
                matched_stop,
            };
            let expected = serde_json::to_string(&owned).unwrap();
            let borrowed = ChatStreamChoiceRef {
                index: owned.index,
                delta: ChatMessageDeltaRef {
                    role: owned.delta.role.as_deref().map(Into::into),
                    content: owned.delta.content.as_deref().map(Into::into),
                    tool_calls: owned.delta.tool_calls.clone(),
                    reasoning_content: owned.delta.reasoning_content.as_deref().map(Into::into),
                },
                logprobs: None,
                finish_reason: owned.finish_reason.as_deref().map(Into::into),
                matched_stop: owned.matched_stop.clone(),
            };
            assert_eq!(serde_json::to_string(&borrowed).unwrap(), expected);
            let from_owned: ChatStreamChoiceRef<'static> = owned.into();
            assert_eq!(serde_json::to_string(&from_owned).unwrap(), expected);
        }
    }

    /// `parallel_tool_calls: false` asks for one call; `true` and absent do not.
    #[test]
    fn a_chat_request_says_whether_it_disables_parallel_tool_calls() {
        let request = |body: Value| -> ChatCompletionRequest {
            serde_json::from_value(body).expect("a chat request")
        };
        let base = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
        assert!(!request(base.clone()).disables_parallel_tool_calls());
        let mut on = base.clone();
        on["parallel_tool_calls"] = json!(true);
        assert!(!request(on).disables_parallel_tool_calls());
        let mut off = base;
        off["parallel_tool_calls"] = json!(false);
        assert!(request(off).disables_parallel_tool_calls());
    }

    fn request_with_output_fields(fields: &[(&str, Value)]) -> ChatCompletionRequest {
        let mut value = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}]
        });
        let object = value.as_object_mut().expect("request must be an object");
        for (name, field_value) in fields {
            object.insert((*name).to_string(), field_value.clone());
        }
        serde_json::from_value(value).expect("request must deserialize")
    }

    /// `add_generation_prompt`: absent is none and reads as `true`, so a
    /// request without the field serializes without it; `false` round-trips
    /// as sent; null is absent.
    #[test]
    fn add_generation_prompt_is_read_only_when_sent_and_defaults_to_true() {
        let absent = request_with_output_fields(&[]);
        assert_eq!(absent.add_generation_prompt, None);
        assert!(absent.adds_generation_prompt());
        let value = serde_json::to_value(&absent).expect("serialize");
        assert!(value.get("add_generation_prompt").is_none());

        let off = request_with_output_fields(&[("add_generation_prompt", json!(false))]);
        assert_eq!(off.add_generation_prompt, Some(false));
        assert!(!off.adds_generation_prompt());
        let value = serde_json::to_value(&off).expect("serialize");
        assert_eq!(value["add_generation_prompt"], false);
        let back: ChatCompletionRequest = serde_json::from_value(value).expect("roundtrip");
        assert_eq!(back.add_generation_prompt, Some(false));

        let nulled = request_with_output_fields(&[("add_generation_prompt", Value::Null)]);
        assert_eq!(nulled.add_generation_prompt, None);
    }

    /// The generation header and a continued final message exclude each
    /// other: both set is refused with the engine's wording;
    /// `continue_final_message` alone, or beside `add_generation_prompt:
    /// false`, passes, as does `false` alone.
    #[test]
    fn add_generation_prompt_true_is_refused_beside_continue_final_message() {
        use validator::Validate;
        let both = request_with_output_fields(&[
            ("continue_final_message", json!(true)),
            ("add_generation_prompt", json!(true)),
        ]);
        let error = both
            .validate()
            .expect_err("the pair is refused")
            .to_string();
        assert!(
            error.contains(
                "Cannot set both `continue_final_message` and `add_generation_prompt` to True."
            ),
            "{error}"
        );
        for passing in [
            vec![("continue_final_message", json!(true))],
            vec![
                ("continue_final_message", json!(true)),
                ("add_generation_prompt", json!(false)),
            ],
            vec![("add_generation_prompt", json!(false))],
        ] {
            assert!(request_with_output_fields(&passing).validate().is_ok());
        }
    }

    #[test]
    fn default_sglang_flags_are_omitted_and_absent_reads_defaults() {
        let request = request_with_output_fields(&[]);
        let value = serde_json::to_value(&request).expect("serialize");
        for field in [
            "no_stop_trim",
            "ignore_eos",
            "continue_final_message",
            "return_hidden_states",
            "skip_special_tokens",
            "separate_reasoning",
            "stream_reasoning",
        ] {
            assert!(value.get(field).is_none(), "{field} serialized at default");
        }

        let back: ChatCompletionRequest = serde_json::from_value(value).expect("roundtrip");
        assert!(!back.no_stop_trim);
        assert!(!back.ignore_eos);
        assert!(!back.continue_final_message);
        assert!(!back.return_hidden_states);
        assert!(back.skip_special_tokens);
        assert!(back.separate_reasoning);
        assert!(back.stream_reasoning);
    }

    #[test]
    fn non_default_sglang_flags_round_trip() {
        let request = request_with_output_fields(&[
            ("no_stop_trim", json!(true)),
            ("ignore_eos", json!(true)),
            ("continue_final_message", json!(true)),
            ("return_hidden_states", json!(true)),
            ("skip_special_tokens", json!(false)),
            ("separate_reasoning", json!(false)),
            ("stream_reasoning", json!(false)),
        ]);
        let value = serde_json::to_value(&request).expect("serialize");
        assert_eq!(value["no_stop_trim"], true);
        assert_eq!(value["ignore_eos"], true);
        assert_eq!(value["continue_final_message"], true);
        assert_eq!(value["return_hidden_states"], true);
        assert_eq!(value["skip_special_tokens"], false);
        assert_eq!(value["separate_reasoning"], false);
        assert_eq!(value["stream_reasoning"], false);

        let back: ChatCompletionRequest = serde_json::from_value(value).expect("roundtrip");
        assert!(back.no_stop_trim);
        assert!(back.ignore_eos);
        assert!(back.continue_final_message);
        assert!(back.return_hidden_states);
        assert!(!back.skip_special_tokens);
        assert!(!back.separate_reasoning);
        assert!(!back.stream_reasoning);
    }

    /// `none` switches thinking off under every profile (under MiniMax the
    /// contract's reading: the request answers as `thinking.type: disabled`
    /// does); `minimal` does under the OpenAI reading and is MiniMax's lowest
    /// level, thinking on; a level leaves the template's default. An explicit
    /// `thinking.type` wins over any effort under every profile, as an
    /// explicit toggle wins over the effort in the engine's own server.
    #[test]
    fn none_switches_thinking_off_under_every_profile_and_minimal_is_minimax_low() {
        let request = |model: &str, fields: Value| -> ChatCompletionRequest {
            let mut value = json!({"model": model, "messages": []});
            value
                .as_object_mut()
                .unwrap()
                .extend(fields.as_object().cloned().unwrap_or_default());
            serde_json::from_value(value).unwrap()
        };
        for model in [
            "MiniMax-M3",
            "self-hosted-model",
            "kimi-k3",
            "deepseek-v4.1",
        ] {
            assert_eq!(
                request(model, json!({"reasoning_effort": "minimal"})).template_thinking(),
                if model == "MiniMax-M3" {
                    None
                } else {
                    Some(false)
                },
                "{model} minimal"
            );
            assert_eq!(
                request(model, json!({"reasoning_effort": "none"})).template_thinking(),
                Some(false),
                "{model} none: thinking off"
            );
            assert_eq!(
                request(
                    model,
                    json!({"reasoning_effort": "none", "thinking": {"type": "enabled"}})
                )
                .template_thinking(),
                Some(true),
                "{model} none: thinking.enabled wins"
            );
            for effort in ["low", "high", "max"] {
                assert_eq!(
                    request(model, json!({"reasoning_effort": effort})).template_thinking(),
                    None,
                    "{model} {effort}: the template's default"
                );
                assert_eq!(
                    request(
                        model,
                        json!({"reasoning_effort": effort, "thinking": {"type": "disabled"}})
                    )
                    .template_thinking(),
                    Some(false),
                    "{model} {effort}: thinking.disabled wins"
                );
            }
            assert_eq!(
                request(model, json!({"thinking": {"type": "disabled"}})).template_thinking(),
                Some(false),
                "{model}: thinking.disabled alone switches thinking off"
            );
        }
    }

    /// The effort the template renders is the profile's second reading of
    /// the field: the value as sent under the default profile; under MiniMax
    /// a level the contract names only (`minimal` as `low`), and none while
    /// thinking is off (the typed toggle or the effort; the template's own
    /// switch sent as a kwarg is the gateway's to apply, see
    /// [`thinking_from_template_kwargs_reads_the_minimax_switch`]).
    #[test]
    fn template_reasoning_effort_follows_the_profile() {
        let request = |fields: Value| -> ChatCompletionRequest {
            let mut value = json!({"model": "m", "messages": []});
            value
                .as_object_mut()
                .unwrap()
                .extend(fields.as_object().cloned().unwrap_or_default());
            serde_json::from_value(value).unwrap()
        };
        for (fields, minimax, generic) in [
            (
                json!({"reasoning_effort": "high"}),
                Some("high"),
                Some("high"),
            ),
            (
                json!({"reasoning_effort": "xhigh"}),
                Some("xhigh"),
                Some("xhigh"),
            ),
            (
                json!({"thinking": {"type": "enabled", "effort": "low"}, "reasoning_effort": "max"}),
                Some("low"),
                Some("low"),
            ),
            (json!({"reasoning_effort": "none"}), None, Some("none")),
            (
                json!({"reasoning_effort": "minimal"}),
                Some("low"),
                Some("minimal"),
            ),
            (
                json!({"reasoning_effort": "ultra_super_max_xyz"}),
                None,
                Some("ultra_super_max_xyz"),
            ),
            (
                json!({"reasoning_effort": "high", "thinking": {"type": "disabled"}}),
                None,
                Some("high"),
            ),
            (
                json!({"reasoning_effort": "none", "thinking": {"type": "enabled"}}),
                None,
                Some("none"),
            ),
            (
                json!({"reasoning_effort": "high", "chat_template_kwargs": {"thinking_mode": "disabled"}}),
                Some("high"),
                Some("high"),
            ),
            (json!({}), None, None),
        ] {
            assert_eq!(
                request(fields.clone()).template_reasoning_effort_for(ProviderProfile::Minimax),
                minimax,
                "MiniMax {fields}"
            );
            assert_eq!(
                request(fields.clone()).template_reasoning_effort_for(ProviderProfile::Generic),
                generic,
                "generic {fields}"
            );
        }
    }

    /// The template's own `thinking_mode` switch sent as a kwarg, read by the
    /// profile that knows its templates' key; the gateway applies it where the
    /// template reads that key.
    #[test]
    fn thinking_from_template_kwargs_reads_the_minimax_switch() {
        let kwargs = |mode: &str| {
            std::collections::HashMap::from([("thinking_mode".to_string(), json!(mode))])
        };
        let minimax = ProviderProfile::Minimax;
        assert_eq!(
            minimax.thinking_from_template_kwargs(Some(&kwargs("enabled"))),
            Some(true)
        );
        assert_eq!(
            minimax.thinking_from_template_kwargs(Some(&kwargs("disabled"))),
            Some(false)
        );
        assert_eq!(
            minimax.thinking_from_template_kwargs(Some(&kwargs("adaptive"))),
            None
        );
        assert_eq!(minimax.thinking_from_template_kwargs(None), None);
        assert_eq!(
            ProviderProfile::Generic.thinking_from_template_kwargs(Some(&kwargs("disabled"))),
            None
        );
    }

    #[test]
    fn thinking_from_reasoning_effort_maps_disable_values() {
        assert_eq!(thinking_from_reasoning_effort(Some("none")), Some(false));
        assert_eq!(thinking_from_reasoning_effort(Some("minimal")), Some(false));
        assert_eq!(thinking_from_reasoning_effort(Some("low")), None);
        assert_eq!(thinking_from_reasoning_effort(Some("medium")), None);
        assert_eq!(thinking_from_reasoning_effort(Some("high")), None);
        assert_eq!(thinking_from_reasoning_effort(None), None);
        assert_eq!(thinking_from_reasoning_effort(Some("bogus")), None);
    }

    #[test]
    fn reasoning_effort_accepts_scalar_json_and_rejects_other_types() {
        for (value, expected) in [
            (json!("high"), Some("high")),
            (json!(0.2), Some("0.2")),
            (json!(0.99), Some("0.99")),
            (Value::Null, None),
        ] {
            let request = request_with_output_fields(&[("reasoning_effort", value)]);
            assert_eq!(request.reasoning_effort.as_deref(), expected);
        }

        for value in [json!(true), json!([]), json!({"level": "high"})] {
            let mut request = json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hello"}],
            });
            request["reasoning_effort"] = value;
            let error = serde_json::from_value::<ChatCompletionRequest>(request).unwrap_err();
            assert!(error
                .to_string()
                .contains("reasoning_effort must be a string, number, or null"));
        }
    }

    #[test]
    fn return_audio_preserves_explicit_values() {
        for fields in [vec![], vec![("return_audio", Value::Null)]] {
            let request = request_with_output_fields(&fields);
            assert_eq!(request.return_audio, None);
            assert!(!request.other.contains_key("return_audio"));
            let serialized = serde_json::to_value(request).expect("request must serialize");
            assert!(serialized.get("return_audio").is_none());
        }

        for value in [false, true] {
            let request = request_with_output_fields(&[("return_audio", json!(value))]);
            assert_eq!(request.return_audio, Some(value));
            assert!(!request.other.contains_key("return_audio"));
            let serialized = serde_json::to_value(request).expect("request must serialize");
            assert_eq!(serialized.get("return_audio"), Some(&Value::Bool(value)));
        }
    }

    #[test]
    fn thinking_param_is_typed_not_other() {
        let request = request_with_output_fields(&[(
            "thinking",
            json!({"type": "disabled", "keep": "all", "effort": "high"}),
        )]);
        assert_eq!(
            request.thinking,
            Some(ThinkingParam {
                r#type: Some(ThinkingType::Disabled),
                keep: Some("all".to_string()),
                effort: Some("high".to_string()),
                clear_thinking: None,
            })
        );
        assert!(!request.other.contains_key("thinking"));
        let serialized = serde_json::to_value(request).expect("request must serialize");
        assert_eq!(
            serialized["thinking"],
            json!({"type": "disabled", "keep": "all", "effort": "high"})
        );

        let request = request_with_output_fields(&[("thinking", json!({"type": "adaptive"}))]);
        assert_eq!(
            request.thinking.as_ref().and_then(|t| t.r#type),
            Some(ThinkingType::Adaptive)
        );
        let serialized = serde_json::to_value(request).expect("request must serialize");
        assert_eq!(serialized["thinking"], json!({"type": "adaptive"}));

        let request = request_with_output_fields(&[("thinking", json!({"keep": "all"}))]);
        let thinking = request.thinking.as_ref().expect("thinking must be typed");
        assert_eq!(thinking.r#type, None);
        assert_eq!(thinking.keep.as_deref(), Some("all"));

        for fields in [vec![], vec![("thinking", Value::Null)]] {
            let request = request_with_output_fields(&fields);
            assert_eq!(request.thinking, None);
            assert!(!request.other.contains_key("thinking"));
            let serialized = serde_json::to_value(request).expect("request must serialize");
            assert!(serialized.get("thinking").is_none());
        }
    }

    #[test]
    fn thinking_toggle_and_effective_effort() {
        for (thinking, expected) in [
            (json!({"type": "enabled"}), Some(true)),
            (json!({"type": "disabled"}), Some(false)),
            (json!({"type": "adaptive"}), None),
            (json!({"keep": "all"}), None),
        ] {
            let request = request_with_output_fields(&[("thinking", thinking.clone())]);
            assert_eq!(request.thinking_toggle(), expected, "{thinking}");
        }
        assert_eq!(request_with_output_fields(&[]).thinking_toggle(), None);

        let request = request_with_output_fields(&[
            ("thinking", json!({"type": "enabled", "effort": "low"})),
            ("reasoning_effort", json!("max")),
        ]);
        assert_eq!(request.effective_reasoning_effort(), Some("low"));
        let request = request_with_output_fields(&[
            ("thinking", json!({"type": "enabled"})),
            ("reasoning_effort", json!("max")),
        ]);
        assert_eq!(request.effective_reasoning_effort(), Some("max"));
        assert_eq!(
            request_with_output_fields(&[]).effective_reasoning_effort(),
            None
        );

        for thinking in [json!({"type": "bogus"}), json!("enabled"), json!(true)] {
            let mut request = json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hello"}],
            });
            request["thinking"] = thinking.clone();
            assert!(
                serde_json::from_value::<ChatCompletionRequest>(request).is_err(),
                "{thinking} must be rejected"
            );
        }
    }

    #[test]
    fn chat_request_accepts_function_tool_without_parameters() {
        let value = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
            "tools": [
                {"type": "function", "function": {"name": "web_search", "description": ""}}
            ],
        });
        let request: ChatCompletionRequest =
            serde_json::from_value(value).expect("request must deserialize");
        let tools = request.tools.expect("tools must be present");
        assert_eq!(tools[0].function.parameters_schema(), &json!({}));
    }

    #[test]
    fn cache_partition_reads_passthrough_salt_and_typed_lora() {
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "cache_salt": "tenant-a",
            "extra_key": "k",
            "lora_path": "adapter"
        }))
        .unwrap();
        let partition = request.cache_partition();
        assert_eq!(partition.cache_salt, Some("tenant-a"));
        assert_eq!(partition.extra_key, Some("k"));
        assert_eq!(partition.lora_path, Some("adapter"));

        let bare: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        assert!(bare.cache_partition().is_empty());
    }

    #[test]
    fn extension_bools_accept_explicit_null_as_their_default() {
        let base = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
        });
        let mut all_null = base.clone();
        for field in [
            "no_stop_trim",
            "ignore_eos",
            "continue_final_message",
            "skip_special_tokens",
            "separate_reasoning",
            "stream_reasoning",
            "return_hidden_states",
        ] {
            all_null[field] = Value::Null;
        }

        let nulled: ChatCompletionRequest =
            serde_json::from_value(all_null).expect("null means the field's default");
        let absent: ChatCompletionRequest = serde_json::from_value(base).unwrap();
        assert_eq!(nulled.no_stop_trim, absent.no_stop_trim);
        assert_eq!(nulled.ignore_eos, absent.ignore_eos);
        assert_eq!(nulled.continue_final_message, absent.continue_final_message);
        assert_eq!(nulled.skip_special_tokens, absent.skip_special_tokens);
        assert_eq!(nulled.separate_reasoning, absent.separate_reasoning);
        assert_eq!(nulled.stream_reasoning, absent.stream_reasoning);
        assert_eq!(nulled.return_hidden_states, absent.return_hidden_states);
        assert!(!nulled.no_stop_trim);
        assert!(!nulled.ignore_eos);
        assert!(!nulled.continue_final_message);
        assert!(!nulled.return_hidden_states);
        assert!(nulled.skip_special_tokens);
        assert!(nulled.separate_reasoning);
        assert!(nulled.stream_reasoning);
    }

    #[test]
    fn extension_bools_keep_explicit_values() {
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
            "no_stop_trim": true,
            "ignore_eos": true,
            "continue_final_message": true,
            "skip_special_tokens": false,
            "separate_reasoning": false,
            "stream_reasoning": false,
            "return_hidden_states": true,
        }))
        .unwrap();
        assert!(request.no_stop_trim);
        assert!(request.ignore_eos);
        assert!(request.continue_final_message);
        assert!(!request.skip_special_tokens);
        assert!(!request.separate_reasoning);
        assert!(!request.stream_reasoning);
        assert!(request.return_hidden_states);
    }

    #[test]
    fn tool_call_message_serializes_content_as_null() {
        let message = super::ChatCompletionMessage {
            role: "assistant".to_string(),
            content: None,
            refusal: None,
            annotations: Vec::new(),
            tool_calls: Some(vec![ToolCall {
                id: "call_1".to_string(),
                tool_type: "function".to_string(),
                function: FunctionCallResponse {
                    name: "get_weather".to_string(),
                    arguments: Some("{}".to_string()),
                },
            }]),
            reasoning_content: None,
        };
        let value = serde_json::to_value(&message).expect("serialize");
        assert_eq!(value.get("content"), Some(&Value::Null), "{value}");
        assert_eq!(value["tool_calls"][0]["function"]["name"], "get_weather");
    }

    #[test]
    fn completion_message_carries_the_always_present_annotations() {
        let message: super::ChatCompletionMessage = serde_json::from_value(json!({
            "role": "assistant", "content": "Hello!", "refusal": null, "reasoning_content": null
        }))
        .expect("parse");
        let value = serde_json::to_value(&message).expect("serialize");
        assert_eq!(value["annotations"], json!([]), "{value}");
    }

    #[test]
    fn an_upstreams_null_annotations_read_as_the_empty_list_and_a_list_is_kept() {
        let message: super::ChatCompletionMessage = serde_json::from_value(json!({
            "role": "assistant", "content": "Hello!", "refusal": null,
            "annotations": null, "reasoning_content": null
        }))
        .expect("a null annotations list parses");
        let value = serde_json::to_value(&message).expect("serialize");
        assert_eq!(value["annotations"], json!([]), "{value}");
        let sent =
            json!([{"type": "url_citation", "url_citation": {"url": "https://example.com"}}]);
        let message: super::ChatCompletionMessage = serde_json::from_value(json!({
            "role": "assistant", "content": "Hello!", "refusal": null,
            "annotations": sent, "reasoning_content": null
        }))
        .expect("parse");
        let value = serde_json::to_value(&message).expect("serialize");
        assert_eq!(value["annotations"], sent, "{value}");
    }

    /// `n` is the number of choices; absent and zero both mean one.
    #[test]
    fn a_chat_request_asks_for_at_least_one_choice() {
        let request = |body: Value| -> ChatCompletionRequest {
            serde_json::from_value(body).expect("a chat request")
        };
        let base = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
        assert_eq!(request(base.clone()).choices(), 1);
        let mut zero = base.clone();
        zero["n"] = json!(0);
        assert_eq!(request(zero).choices(), 1);
        let mut three = base;
        three["n"] = json!(3);
        assert_eq!(request(three).choices(), 3);
    }

    /// The history's tool calls are the assistant messages' `tool_calls`,
    /// summed in order; user, system and tool messages do not count.
    #[test]
    fn the_history_counts_the_assistant_tool_calls() {
        let request = |messages: Value| -> ChatCompletionRequest {
            serde_json::from_value(json!({"model": "m", "messages": messages}))
                .expect("a chat request")
        };
        assert_eq!(
            request(json!([{"role": "user", "content": "hi"}])).history_tool_calls_count(),
            0
        );
        let call = |id: &str| json!({"id": id, "type": "function", "function": {"name": "calc", "arguments": "{}"}});
        let history = json!([
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": null, "tool_calls": [call("c1"), call("c2")]},
            {"role": "tool", "tool_call_id": "c1", "content": "2"},
            {"role": "assistant", "content": "done"},
            {"role": "assistant", "content": null, "tool_calls": [call("c3")]}
        ]);
        assert_eq!(request(history).history_tool_calls_count(), 3);
    }

    /// The deprecated function call and the provider extension of an
    /// assistant turn ride behind a pointer each. The variant is the enum's
    /// largest, so its room is every chat message's: 176 bytes on 64-bit
    /// targets before the refusal, the audio reference and the function call
    /// were kept, 272 with the two inline, and the history of four turns the
    /// reader grows a vector to had left the allocator's 768-byte class for
    /// the 1,280 one (eight turns the 1,536 for the 2,560) on every chat
    /// request. Under 192 bytes a turn, both histories are back in their
    /// class. A field that grows the turn past it needs its own read.
    #[test]
    fn an_assistant_turns_function_call_and_provider_extension_ride_behind_a_pointer_each() {
        let message: ChatMessage =
            serde_json::from_value(json!({"role": "assistant", "content": "Hello."}))
                .expect("a plain assistant turn");
        let ChatMessage::Assistant {
            function_call, ext, ..
        } = &message
        else {
            panic!("not an assistant turn");
        };
        assert_eq!(size_of_val(function_call), size_of::<usize>());
        assert_eq!(size_of_val(&ext.tools), size_of::<usize>());
        assert!(
            size_of::<ChatMessage>() <= 192,
            "a chat message is {} bytes",
            size_of::<ChatMessage>()
        );
    }

    /// The routing text of a chat request carries, at the place of each part
    /// that is no text, a marker of 256 characters made from the part's
    /// digest, 32 markers a request at most. The pairs below are parts the
    /// digest tells apart within the bytes it reads; a part whose members
    /// come in another order keeps its marker.
    #[test]
    fn the_routing_text_carries_a_marker_of_each_part_that_is_no_text() {
        let routed = |parts: Value| -> String {
            let chat: ChatCompletionRequest = serde_json::from_value(json!({
                "model": "m", "messages": [{"role": "user", "content": parts}]
            }))
            .unwrap();
            chat.routing_text()
        };
        let text = json!({"type": "text", "text": "what does it show"});
        let image = |url: &str| json!({"type": "image_url", "image_url": {"url": url}});
        let around = |part: Value| json!([text, part, text]);

        let first = routed(around(image("https://example.com/a.png")));
        assert!(first.starts_with("what does it show ") && first.ends_with(" what does it show"));
        // The marker is the digest's 16 digits sixteen times: 256 characters.
        assert_eq!(first.len(), 18 + 256 + 18);
        assert_eq!(first[18..274], first[18..34].repeat(16));

        let inline = |last: char| {
            image(&format!(
                "data:image/png;base64,{}{last}",
                "A".repeat(1 << 20)
            ))
        };
        assert_ne!(routed(around(inline('B'))), routed(around(inline('C'))));

        for (one, two) in [
            (
                json!({"type": "audio_url", "audio_url": {"url": "https://example.com/a.wav"}}),
                json!({"type": "audio_url", "audio_url": {"url": "https://example.com/b.wav"}}),
            ),
            (
                json!({"type": "input_audio", "input_audio": {"data": "QUJD", "format": "wav"}}),
                json!({"type": "input_audio", "input_audio": {"data": "QUJE", "format": "wav"}}),
            ),
            (
                json!({"type": "video_url", "video_url": {"url": "https://example.com/a.mp4"}}),
                json!({"type": "video_url", "video_url": {"url": "https://example.com/b.mp4"}}),
            ),
            (
                json!({"type": "file", "file": {"file_id": "file-1", "filename": "a.pdf"}}),
                json!({"type": "file", "file": {"file_id": "file-2", "filename": "a.pdf"}}),
            ),
            (
                json!({"type": "file", "file": {"file_id": 0}}),
                json!({"type": "file", "file": {"file_id": ""}}),
            ),
            (
                json!({"type": "file", "file": {"pages": [[1, 2], [3]]}}),
                json!({"type": "file", "file": {"pages": [[1], [2, 3]]}}),
            ),
            (
                json!({"type": "file", "file": {"file_id": 9_007_199_254_740_993_u64}}),
                json!({"type": "file", "file": {"file_id": 9_007_199_254_740_992_u64}}),
            ),
            (
                json!({"type": "file", "a": null, "b": null}),
                json!({"type": "file", "a": false, "b": false}),
            ),
            (
                json!({"type": "file", "file": {
                    "file_data": "A".repeat(64),
                    "a": null, "b": null, "c": null, "d": null, "e": null, "f": null, "g": null
                }}),
                json!({"type": "file", "file": {
                    "file_data": format!("B{}", "A".repeat(63)),
                    "a": null, "b": null, "c": null, "d": null, "e": null, "f": null, "g": null
                }}),
            ),
            (
                json!({"type": "file", "file": {"pages": ["x".repeat(479)]}}),
                json!({"type": "file", "file": {"pages": ["x".repeat(479), null]}}),
            ),
        ] {
            let (one, two) = (routed(around(one)), routed(around(two)));
            assert_eq!(one[..18], two[..18]);
            assert_ne!(one[18..34], two[18..34], "{one} / {two}");
        }

        assert_eq!(
            routed(around(
                json!({"type": "file", "file": {"file_id": "file-1", "filename": "a.pdf"}})
            )),
            routed(around(
                json!({"file": {"filename": "a.pdf", "file_id": "file-1"}, "type": "file"})
            )),
        );
        let (data, other) = ("QUJD".repeat(1024), "QUJE".repeat(1024));
        assert_eq!(
            routed(around(
                json!({"type": "file", "file": {"file_data": data, "filename": "a.pdf"}})
            )),
            routed(around(
                json!({"file": {"filename": "a.pdf", "file_data": data}, "type": "file"})
            )),
        );
        assert_ne!(
            routed(around(
                json!({"type": "file", "file": {"file_data": data, "filename": "a.pdf"}})
            )),
            routed(around(
                json!({"type": "file", "file": {"file_data": other, "filename": "a.pdf"}})
            )),
        );

        // One request carries 32 markers at most: the 32nd image still parts two keys, the 33rd no
        // longer does.
        let images = |changed: usize| -> Vec<Value> {
            (0..40)
                .map(|at| image(&format!("https://example.com/{at}-{}.png", at == changed)))
                .collect()
        };
        assert_ne!(routed(json!(images(31))), routed(json!(images(40))));
        assert_eq!(routed(json!(images(32))), routed(json!(images(40))));
        let mut longer = images(40);
        longer.extend([text.clone(), image("https://example.com/next.png")]);
        assert!(routed(json!(longer)).starts_with(&routed(json!(images(40)))));
    }

    /// The text for routing of a mixed request, piece by piece: an empty
    /// text part joins nothing, a part that is no text gives nothing between
    /// two texts, an assistant's reasoning follows its content and a function
    /// message gives its content. The routing text is another text exactly
    /// where a part of the request is no text.
    #[test]
    fn the_text_for_routing_joins_the_texts_of_a_mixed_request() {
        let chat = |messages: Value| -> ChatCompletionRequest {
            serde_json::from_value(json!({"model": "m", "messages": messages})).unwrap()
        };
        let image = json!({"type": "image_url", "image_url": {"url": "https://example.com/a.png"}});
        let history = |part: Value| {
            chat(json!([
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": [
                    {"type": "text", "text": ""},
                    {"type": "text", "text": "what does"},
                    part,
                    {"type": "text", "text": "it show"},
                ]},
                {"role": "assistant", "content": "a cat", "reasoning_content": "four legs"},
                {"role": "function", "name": "lookup", "content": "tabby"},
            ]))
        };
        let mixed = history(image.clone());
        assert_eq!(
            mixed.extract_text_for_routing(),
            "be brief what does it show a cat four legs tabby"
        );
        let refused = history(json!({"type": "refusal", "refusal": "no"}));
        assert_eq!(
            refused.extract_text_for_routing(),
            "be brief what does no it show a cat four legs tabby"
        );
        let replayed = chat(json!([
            {"role": "user", "content": "what does it show"},
            {"role": "assistant", "content": [{"type": "text", "text": "a cat"}, image]},
        ]));
        assert_eq!(
            replayed.extract_text_for_routing(),
            "what does it show a cat"
        );

        for (request, marked) in [(mixed, true), (refused, false), (replayed, true)] {
            assert_eq!(
                request.routing_text() != request.extract_text_for_routing(),
                marked
            );
        }
    }

    #[test]
    fn routing_text_ignores_presigned_url_signatures_and_keeps_distinct_query_params() {
        let routed_part = |part: Value| -> String {
            let chat: ChatCompletionRequest = serde_json::from_value(json!({
                "model": "m",
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "describe"},
                    part,
                ]}]
            }))
            .unwrap();
            chat.routing_text()
        };
        let image = |url: &str| json!({"type": "image_url", "image_url": {"url": url}});
        let audio = |url: &str| json!({"type": "audio_url", "audio_url": {"url": url}});
        let video = |url: &str| json!({"type": "video_url", "video_url": {"url": url}});

        let s3_base = "https://bucket.s3.us-east-1.amazonaws.com/chat/0/photo.jpg";
        let big_token = "T".repeat(1500);
        let s3_v4_a = format!(
            "{s3_base}?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=AKIA%2F20260101%2Fus-east-1%2Fs3%2Faws4_request&X-Amz-Date=20260101T000000Z&X-Amz-Expires=3600&X-Amz-SignedHeaders=host&X-Amz-Signature=aaa111&X-Amz-Security-Token={big_token}A"
        );
        let s3_v4_b = format!(
            "{s3_base}?x-amz-algorithm=AWS4-HMAC-SHA256&x-amz-date=20260101T000500Z&x-amz-expires=900&x-amz-signature=bbb222&x-amz-security-token={big_token}B"
        );
        let s3_v2_a = format!(
            "{s3_base}?AWSAccessKeyId=AKIA1&Expires=1700000000&Signature=sigA&x-amz-security-token=tok1"
        );
        let s3_v2_b = format!(
            "{s3_base}?AWSAccessKeyId=AKIA2&Expires=1700003600&Signature=sigB&x-amz-security-token=tok2"
        );
        let s3_unsigned = routed_part(image(s3_base));
        assert_eq!(routed_part(image(&s3_v4_a)), s3_unsigned);
        assert_eq!(routed_part(image(&s3_v4_b)), s3_unsigned);
        assert_eq!(routed_part(image(&s3_v2_a)), s3_unsigned);
        assert_eq!(routed_part(image(&s3_v2_b)), s3_unsigned);

        let minio_base = "http://minio.local:9000/b/clip.mp4";
        assert_eq!(
            routed_part(video(&format!(
                "{minio_base}?X-Amz-Expires=60&X-Amz-Signature=aaa"
            ))),
            routed_part(video(&format!(
                "{minio_base}?X-Amz-Expires=120&X-Amz-Signature=bbb"
            )))
        );
        assert_eq!(
            routed_part(audio(
                "https://b.s3.amazonaws.com/a.wav?X-Amz-Expires=60&X-Amz-Signature=aaa"
            )),
            routed_part(audio(
                "https://b.s3.amazonaws.com/a.wav?X-Amz-Expires=120&X-Amz-Signature=bbb"
            ))
        );

        let gcs_base = "https://storage.googleapis.com/my-bucket/chat/photo.png";
        let gcs_v4_a = format!(
            "{gcs_base}?X-Goog-Algorithm=GOOG4-RSA-SHA256&X-Goog-Credential=svc&X-Goog-Date=20260101T000000Z&X-Goog-Expires=3600&X-Goog-SignedHeaders=host&X-Goog-Signature=1111"
        );
        let gcs_v4_b = format!(
            "{gcs_base}?X-Goog-Algorithm=GOOG4-RSA-SHA256&X-Goog-Date=20260101T000500Z&X-Goog-Expires=600&X-Goog-Signature=2222"
        );
        let gcs_v2_a = format!(
            "{gcs_base}?GoogleAccessId=svc@proj.iam.gserviceaccount.com&Expires=1700000000&Signature=aaa%3D"
        );
        let gcs_v2_b = format!(
            "{gcs_base}?GoogleAccessId=svc@proj.iam.gserviceaccount.com&Expires=1700003600&Signature=bbb%3D"
        );
        let gcs_unsigned = routed_part(image(gcs_base));
        assert_eq!(routed_part(image(&gcs_v4_a)), gcs_unsigned);
        assert_eq!(routed_part(image(&gcs_v4_b)), gcs_unsigned);
        assert_eq!(routed_part(image(&gcs_v2_a)), gcs_unsigned);
        assert_eq!(routed_part(image(&gcs_v2_b)), gcs_unsigned);

        let az_base = "https://acct.blob.core.windows.net/c/photo.jpg";
        let az_a = format!(
            "{az_base}?sv=2022-11-02&sr=b&sp=r&st=2026-01-01T00:00:00Z&se=2026-01-01T01:00:00Z&spr=https&sig=aaa%3D"
        );
        let az_b = format!(
            "{az_base}?sv=2022-11-02&sp=r&st=2026-01-01T00:05:00Z&se=2026-01-01T02:00:00Z&sig=bbb%3D"
        );
        let az_delegation = format!(
            "{az_base}?skoid=1&sktid=2&skt=2026-01-01&ske=2026-01-02&sks=b&skv=2022-11-02&sv=2022-11-02&sr=b&sp=r&se=2026-01-01T03:00:00Z&sig=ccc%3D"
        );
        let az_unsigned = routed_part(image(az_base));
        assert_eq!(routed_part(image(&az_a)), az_unsigned);
        assert_eq!(routed_part(image(&az_b)), az_unsigned);
        assert_eq!(routed_part(image(&az_delegation)), az_unsigned);

        let cf_base = "https://d111111abcdef8.cloudfront.net/img.png";
        let cf_a = format!("{cf_base}?Expires=1700000000&Signature=sigA&Key-Pair-Id=K1");
        let cf_b = format!("{cf_base}?Policy=polB&Signature=sigB&Key-Pair-Id=K2");
        assert_eq!(routed_part(image(&cf_a)), routed_part(image(cf_base)));
        assert_eq!(routed_part(image(&cf_b)), routed_part(image(cf_base)));

        // Non-signature query parameters stay part of the digest regardless of parameter order.
        assert_eq!(
            routed_part(image(&format!(
                "{s3_base}?versionId=v1&X-Amz-Expires=3600&X-Amz-Signature=aaa"
            ))),
            routed_part(image(&format!(
                "{s3_base}?X-Amz-Signature=bbb&versionId=v1&X-Amz-Expires=900"
            )))
        );
        assert_eq!(
            routed_part(image(&format!(
                "{s3_base}?versionId=v1&X-Amz-Signature=aaa"
            ))),
            routed_part(image(&format!("{s3_base}?versionId=v1")))
        );
        for (left, right) in [
            (
                "https://cdn.example.com/img?id=1",
                "https://cdn.example.com/img?id=2",
            ),
            (
                "https://bucket.s3.amazonaws.com/p.jpg?versionId=v1&X-Amz-Signature=aaa",
                "https://bucket.s3.amazonaws.com/p.jpg?versionId=v2&X-Amz-Signature=aaa",
            ),
            (
                "https://storage.googleapis.com/b/p.jpg?generation=1&X-Goog-Signature=aaa",
                "https://storage.googleapis.com/b/p.jpg?generation=2&X-Goog-Signature=aaa",
            ),
            (
                "https://acct.blob.core.windows.net/c/p.jpg?snapshot=t1&sv=2022-11-02&sp=r&se=2026&sig=a",
                "https://acct.blob.core.windows.net/c/p.jpg?snapshot=t2&sv=2022-11-02&sp=r&se=2026&sig=a",
            ),
            (
                "https://cdn.example.com/img.png?sp=thumb",
                "https://cdn.example.com/img.png?sp=full",
            ),
            (
                "https://cdn.example.com/img.png?sig&sp=thumb",
                "https://cdn.example.com/img.png?sig&sp=full",
            ),
            (
                "https://cdn.example.com/img.png?sig=&sp=thumb",
                "https://cdn.example.com/img.png?sig=&sp=full",
            ),
            (
                "https://cdn.example.com/img.png?se=1",
                "https://cdn.example.com/img.png?se=2",
            ),
            (
                "https://cdn.example.com/img.png?sig=1",
                "https://cdn.example.com/img.png?sig=2",
            ),
            (
                "https://cdn.example.com/img.png?Expires=1",
                "https://cdn.example.com/img.png?Expires=2",
            ),
            (
                "https://cdn.example.com/img.png?Signature=1",
                "https://cdn.example.com/img.png?Signature=2",
            ),
            (
                "https://bucket.s3.amazonaws.com/chat/1/photo.jpg?X-Amz-Signature=aaa",
                "https://bucket.s3.amazonaws.com/chat/2/photo.jpg?X-Amz-Signature=aaa",
            ),
            (
                "https://cdn.example.com/p.jpg#frag?X-Amz-Signature=aaa",
                "https://cdn.example.com/p.jpg#frag?X-Amz-Signature=bbb",
            ),
            (
                "https://cdn.example.com/p.jpg?X-Amz-Signature=aaa#p1",
                "https://cdn.example.com/p.jpg?X-Amz-Signature=aaa#p2",
            ),
            (
                "data:image/png;base64,AAA?X-Amz-Signature=1",
                "data:image/png;base64,AAA?X-Amz-Signature=2",
            ),
        ] {
            assert_ne!(
                routed_part(image(left)),
                routed_part(image(right)),
                "{left} must not collide with {right}"
            );
        }

        // Fragment after query stays intact when signature parameters are stripped.
        assert_eq!(
            routed_part(image(
                "https://cdn.example.com/p.jpg?X-Amz-Signature=aaa#p1"
            )),
            routed_part(image(
                "https://cdn.example.com/p.jpg?X-Amz-Signature=bbb#p1"
            ))
        );

        let turn1: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [
                {"role": "system", "content": "be concise"},
                {"role": "user", "content": [image(&s3_v4_a), {"type": "text", "text": "what is this"}]}
            ]
        }))
        .unwrap();
        let turn2: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [
                {"role": "system", "content": "be concise"},
                {"role": "user", "content": [image(&s3_v4_b), {"type": "text", "text": "what is this"}]},
                {"role": "assistant", "content": "a street photo"},
                {"role": "user", "content": "what color is the car"}
            ]
        }))
        .unwrap();
        assert!(turn2.routing_text().starts_with(&turn1.routing_text()));
        if let ChatMessage::User {
            content: MessageContent::Parts(parts),
            ..
        } = &turn1.messages[1]
        {
            assert!(matches!(
                &parts[0],
                ContentPart::ImageUrl { image_url } if image_url.url.as_str() == s3_v4_a
            ));
        } else {
            panic!("expected user parts");
        }
    }

    #[test]
    fn routing_text_does_not_strip_non_azure_sig_companions() {
        let key_of = |url: &str| -> String {
            let chat: ChatCompletionRequest = serde_json::from_value(json!({
                "model": "m",
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": url}},
                ]}]
            }))
            .unwrap();
            chat.routing_text()
        };

        for (left, right) in [
            (
                "https://cdn.example.com/img.png?sig=a&sp=thumb",
                "https://cdn.example.com/img.png?sig=a&sp=full",
            ),
            (
                "https://media.example.com/clip.mp4?st=0&se=30&sig=abc",
                "https://media.example.com/clip.mp4?st=30&se=60&sig=abc",
            ),
            (
                "https://img.example.com/render?id=7&ss=small&sig=k1",
                "https://img.example.com/render?id=7&ss=large&sig=k1",
            ),
            (
                "https://cdn.example.com/img.png?sv=1&sp=thumb&sig=a",
                "https://cdn.example.com/img.png?sv=1&sp=full&sig=a",
            ),
            (
                "https://cdn.example.com/img.png?sv=2022-11-02&sig=a",
                "https://cdn.example.com/img.png?sv=2022-11-02&sig=b",
            ),
        ] {
            assert_ne!(
                key_of(left),
                key_of(right),
                "{left} must not collide with {right}"
            );
        }
    }

    #[test]
    fn routing_text_strips_azure_user_delegation_scid() {
        let key_of = |url: &str| -> String {
            let chat: ChatCompletionRequest = serde_json::from_value(json!({
                "model": "m",
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": url}},
                ]}]
            }))
            .unwrap();
            chat.routing_text()
        };
        let base = "https://acct.blob.core.windows.net/c/photo.jpg";
        let sas_a = format!(
            "{base}?sv=2022-11-02&sr=b&sp=r&se=2026-01-01T03:00:00Z&skoid=1&sktid=2&skt=2026-01-01&ske=2026-01-02&sks=b&skv=2022-11-02&scid=corr-a&sig=aaa%3D"
        );
        let sas_b = format!(
            "{base}?sv=2022-11-02&sr=b&sp=r&se=2026-01-01T04:00:00Z&skoid=1&sktid=2&skt=2026-01-01&ske=2026-01-02&sks=b&skv=2022-11-02&scid=corr-b&sig=bbb%3D"
        );
        assert_eq!(key_of(&sas_a), key_of(base));
        assert_eq!(key_of(&sas_b), key_of(base));
    }

    #[test]
    fn routing_text_keeps_non_signing_v4_prefixed_params() {
        let key_of = |url: &str| -> String {
            let chat: ChatCompletionRequest = serde_json::from_value(json!({
                "model": "m",
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": url}},
                ]}]
            }))
            .unwrap();
            chat.routing_text()
        };

        for (left, right) in [
            (
                "https://bucket.s3.amazonaws.com/p.jpg?x-amz-meta-variant=preview&X-Amz-Signature=aaa",
                "https://bucket.s3.amazonaws.com/p.jpg?x-amz-meta-variant=full&X-Amz-Signature=aaa",
            ),
            (
                "https://storage.googleapis.com/b/p.jpg?x-goog-meta-variant=preview&X-Goog-Signature=aaa",
                "https://storage.googleapis.com/b/p.jpg?x-goog-meta-variant=full&X-Goog-Signature=aaa",
            ),
        ] {
            assert_ne!(
                key_of(left),
                key_of(right),
                "{left} must not collide with {right}"
            );
        }

        assert_eq!(
            key_of("https://bucket.s3.amazonaws.com/p.jpg?x-amz-meta-variant=preview&X-Amz-Expires=3600&X-Amz-Signature=aaa"),
            key_of("https://bucket.s3.amazonaws.com/p.jpg?x-amz-meta-variant=preview")
        );
        assert_eq!(
            key_of("https://storage.googleapis.com/b/p.jpg?x-goog-meta-variant=preview&X-Goog-Expires=3600&X-Goog-Signature=aaa"),
            key_of("https://storage.googleapis.com/b/p.jpg?x-goog-meta-variant=preview")
        );
    }

    #[test]
    fn routing_text_strips_s3_express_session_token() {
        let key_of = |url: &str| -> String {
            let chat: ChatCompletionRequest = serde_json::from_value(json!({
                "model": "m",
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": url}},
                ]}]
            }))
            .unwrap();
            chat.routing_text()
        };
        let base = "https://bkt--use1-az4--x-s3.s3express-use1-az4.us-east-1.amazonaws.com/a.jpg";
        let signed_a = format!(
            "{base}?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Date=20260101T000000Z&X-Amz-S3session-Token=sessA&X-Amz-Signature=aaa"
        );
        let signed_b = format!(
            "{base}?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Date=20260101T000500Z&x-amz-s3session-token=sessB&X-Amz-Signature=bbb"
        );
        let unsigned = key_of(base);
        assert_eq!(key_of(&signed_a), unsigned);
        assert_eq!(key_of(&signed_b), unsigned);
        assert_ne!(
            key_of(&format!("{base}?X-Amz-S3session-Token=sessA")),
            key_of(&format!("{base}?X-Amz-S3session-Token=sessB"))
        );
    }
}

#[cfg(test)]
mod request_contract_tests {
    use serde_json::{json, Value};
    use validator::Validate;

    use super::{ChatCompletionRequest, ChatMessage};

    fn request(extra: Value) -> ChatCompletionRequest {
        let mut value = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Say hi in one word."}],
            "max_completion_tokens": 64
        });
        value
            .as_object_mut()
            .expect("object")
            .extend(extra.as_object().expect("object").clone());
        serde_json::from_value(value).expect("request deserializes")
    }

    /// The validation error codes and messages, joined, or `None` when valid.
    fn rejection(req: &ChatCompletionRequest) -> Option<String> {
        req.validate().err().map(|errors| {
            errors
                .field_errors()
                .values()
                .flat_map(|errors| errors.iter())
                .map(|error| {
                    format!(
                        "{}: {}",
                        error.code,
                        error.message.as_deref().unwrap_or_default()
                    )
                })
                .collect::<Vec<_>>()
                .join(" | ")
        })
    }

    #[test]
    fn verbosity_is_the_public_enum() {
        for level in ["low", "medium", "high"] {
            let req = request(json!({"verbosity": level}));
            assert_eq!(req.verbosity.as_deref(), Some(level));
            assert_eq!(rejection(&req), None, "{level}");
        }
        let bogus = request(json!({"verbosity": "extreme"}));
        assert!(rejection(&bogus).is_some_and(|e| e.contains("unsupported_value")));
        assert!(serde_json::from_value::<ChatCompletionRequest>(json!({
            "model": "m", "messages": [{"role": "user", "content": "hi"}], "verbosity": 3
        }))
        .is_err());
    }

    /// The deprecated function message's content is required and nullable
    /// on the public API: a `null` reads as none and writes back as `null`,
    /// not as an absent key, so a request forwarded to an upstream keeps the
    /// client's shape.
    #[test]
    fn a_function_message_without_content_keeps_the_null_on_the_wire() {
        let message: ChatMessage =
            serde_json::from_value(json!({"role": "function", "name": "f", "content": null}))
                .expect("a function message");
        assert!(matches!(&message, ChatMessage::Function { content: None, name } if name == "f"));
        assert_eq!(
            serde_json::to_value(&message).expect("json"),
            json!({"role": "function", "name": "f", "content": null})
        );
        let with_text: ChatMessage =
            serde_json::from_value(json!({"role": "function", "name": "f", "content": "result"}))
                .expect("a function message");
        assert_eq!(
            serde_json::to_value(&with_text).expect("json"),
            json!({"role": "function", "name": "f", "content": "result"})
        );
    }

    /// `n` takes the public API's 1 to 128; 0 and 129 cross the bound and
    /// the refusal names the field.
    #[test]
    fn n_takes_the_public_apis_bound() {
        for n in [1, 10, 11, 128] {
            assert_eq!(rejection(&request(json!({"n": n}))), None, "n {n}");
        }
        for (n, bound) in [(0, "min"), (129, "max")] {
            let errors = request(json!({"n": n}))
                .validate()
                .expect_err(&format!("n {n}"));
            let error = &errors.field_errors()["n"][0];
            assert_eq!(error.code, "range", "n {n}");
            assert_eq!(error.params[bound], if n == 0 { 1 } else { 128 }, "n {n}");
        }
    }

    #[test]
    fn function_parameters_must_be_an_object() {
        let bad = request(
            json!({"tools": [{"type": "function", "function": {"name": "f", "parameters": "oops"}}]}),
        );
        let error = rejection(&bad).expect("rejected");
        assert!(
            error.contains("invalid_type") && error.contains("tools[0].function.parameters"),
            "{error}"
        );
        assert!(
            error.contains("expected an object, but got a string instead"),
            "{error}"
        );
        let empty = request(json!({"tools": [{"type": "function", "function": {"name": "f"}}]}));
        assert_eq!(rejection(&empty), None);
    }

    /// A function declared with an empty name is refused with its place in
    /// `tools`: the model can be made to call it, and no client can dispatch
    /// a call that names nothing. The first such tool is the one named, under
    /// every `tool_choice`: a choice that names the empty function, and the
    /// choices their own rule refuses (a function not declared, a mode not
    /// known), which the name's rule stands ahead of.
    #[test]
    fn a_function_has_a_name() {
        use crate::common::FIELD_PARAM;

        let parameters = json!({"type": "object", "properties": {}});
        let tool = |name: &str| json!({"type": "function", "function": {"name": name, "parameters": parameters}});
        for (tools, at) in [
            (json!([tool("")]), 0),
            (json!([tool("f"), tool(""), tool("")]), 1),
        ] {
            for choice in [
                json!("auto"),
                json!("required"),
                json!("none"),
                json!({"type": "function", "function": {"name": ""}}),
                json!({"type": "function", "function": {"name": "not declared"}}),
                json!({"type": "allowed_tools", "mode": "sometimes",
                       "tools": [{"type": "function", "name": "f"}]}),
            ] {
                let unnamed = request(json!({"tools": tools, "tool_choice": choice}));
                let errors = unnamed.validate().expect_err("an empty name");
                let error = &errors.field_errors()["__all__"][0];
                assert_eq!(error.code, "empty_string", "{choice}");
                let field = format!("tools[{at}].function.name");
                assert_eq!(error.params[FIELD_PARAM], field.as_str(), "{choice}");
                assert_eq!(
                    error.message.as_deref(),
                    Some(
                        format!(
                            "Invalid '{field}': empty string. Expected a string with minimum \
                             length 1, but got an empty string instead."
                        )
                        .as_str()
                    ),
                    "{choice}"
                );
            }
        }
        let named = request(json!({"tools": [tool("f")], "tool_choice": "required"}));
        assert_eq!(rejection(&named), None);
    }

    /// `logit_bias` is keyed by token ids, no two of them spelling one id,
    /// and its biases stay within the public API's -100..=100; a refusal
    /// names the field. A single key with a leading zero names its id.
    #[test]
    fn logit_bias_is_keyed_by_token_ids_and_bounded() {
        for (bias, code) in [
            (json!({"not-a-token": 1}), "logit_bias_invalid_key"),
            (json!({"-5": 1}), "logit_bias_invalid_key"),
            (json!({"99999999999": 1}), "logit_bias_invalid_key"),
            (json!({"5": 1, "05": 2}), "logit_bias_duplicate_key"),
            (json!({"1": 1000}), "integer_above_max_value"),
            (json!({"1": 100.5}), "integer_above_max_value"),
            (json!({"1": -101}), "integer_below_min_value"),
        ] {
            let bad = request(json!({"logit_bias": bias}));
            let errors = bad.validate().expect_err(&bias.to_string());
            let error = &errors.field_errors()["logit_bias"][0];
            assert_eq!(error.code, code, "{bias}");
        }
        let colliding = request(json!({"logit_bias": {"5": 1, "05": 2}}));
        let errors = colliding.validate().expect_err("colliding keys");
        let message = errors.field_errors()["logit_bias"][0]
            .message
            .as_deref()
            .unwrap_or_default();
        assert!(
            message.contains("'05' and '5' both name token 5"),
            "{message}"
        );
        let good = request(json!({"logit_bias": {"50256": -100, "0": 1.5, "7": 100, "08": 0}}));
        assert_eq!(rejection(&good), None);
    }

    /// Both token limits at once are accepted outside OpenAI's own contract
    /// (a self-hosted model, a vendor profile), whatever the two values, and
    /// `max_completion_tokens` is the cap; the deprecated name alone still
    /// carries it.
    #[test]
    fn both_token_limits_are_accepted_and_max_completion_tokens_wins() {
        for model in ["test-model", "MiniMax-M2", "deepseek-v4-pro"] {
            for (legacy, current) in [(32, 64), (64, 32), (64, 64)] {
                let both = request(
                    json!({"model": model, "max_tokens": legacy, "max_completion_tokens": current}),
                );
                assert_eq!(rejection(&both), None, "{model}: {legacy} and {current}");
                assert_eq!(both.output_token_cap(), Some(current), "{model}");
            }
        }
        let legacy = request(json!({"max_tokens": 32, "max_completion_tokens": null}));
        assert_eq!(rejection(&legacy), None);
        assert_eq!(legacy.output_token_cap(), Some(32));
    }
}

#[cfg(test)]
mod tool_choice_tests {
    use serde_json::{json, Value};

    use super::{validate_tool_choice, ChatCompletionRequest, ProviderProfile};

    fn request(tools: Value, tool_choice: Value) -> ChatCompletionRequest {
        serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": tools,
            "tool_choice": tool_choice,
        }))
        .expect("a chat request")
    }

    /// The code the choice is refused with, or `None` when it passes.
    fn verdict(tools: Value, tool_choice: Value) -> Option<String> {
        let req = request(tools, tool_choice);
        let choice = req.tool_choice.as_ref().expect("a tool choice");
        validate_tool_choice(&req, ProviderProfile::for_model(&req.model), choice)
            .err()
            .map(|e| e.code.into_owned())
    }

    fn weather_tool() -> Value {
        json!([{
            "type": "function",
            "function": {"name": "get_weather", "parameters": {"type": "object"}},
        }])
    }

    #[test]
    fn without_tools_only_none_and_auto_pass() {
        assert_eq!(verdict(json!([]), json!("none")), None);
        assert_eq!(verdict(json!([]), json!("auto")), None);
        assert_eq!(
            verdict(json!([]), json!("required")),
            Some("tool_choice_requires_tools".to_string())
        );
        assert_eq!(
            verdict(
                json!([]),
                json!({"type": "function", "function": {"name": "get_weather"}})
            ),
            Some("tool_choice_requires_tools".to_string())
        );
    }

    #[test]
    fn each_kind_of_choice_is_judged_against_the_declared_tools() {
        let cases = [
            (json!("required"), None),
            (
                json!({"type": "function", "function": {"name": "get_weather"}}),
                None,
            ),
            (
                json!({"type": "function", "function": {"name": "get_time"}}),
                Some("tool_choice_function_not_found"),
            ),
            (
                json!({"type": "allowed_tools", "mode": "auto",
                       "tools": [{"type": "function", "name": "get_weather"}]}),
                None,
            ),
            (
                json!({"type": "allowed_tools", "allowed_tools": {"mode": "required",
                       "tools": [{"type": "function", "function": {"name": "get_weather"}}]}}),
                None,
            ),
            (
                json!({"type": "allowed_tools", "allowed_tools": {"mode": "auto",
                       "tools": [{"type": "function", "function": {"name": "get_time"}}]}}),
                Some("tool_choice_tool_not_found"),
            ),
            (
                json!({"type": "allowed_tools", "mode": "sometimes",
                       "tools": [{"type": "function", "name": "get_weather"}]}),
                Some("tool_choice_invalid_mode"),
            ),
            (
                json!({"type": "allowed_tools", "mode": "required",
                       "tools": [{"type": "function", "name": "get_time"}]}),
                Some("tool_choice_tool_not_found"),
            ),
            (
                json!({"type": "allowed_tools", "mode": "required",
                       "tools": [{"type": "mcp", "server_label": "docs"}]}),
                Some("tool_choice_invalid_tool_type"),
            ),
        ];
        for (tool_choice, code) in cases {
            assert_eq!(
                verdict(weather_tool(), tool_choice.clone()),
                code.map(str::to_string),
                "{tool_choice}"
            );
        }
    }

    fn functions(count: usize) -> Value {
        (0..count)
            .map(|at| json!({"type": "function", "function": {"name": format!("f{at}"), "parameters": {"type": "object"}}}))
            .collect()
    }

    /// The code an allowed list of 40 entries over 40 declared functions is
    /// refused with: its entry at `missing` names no declared function and its
    /// entry at `other` is no function tool (40 leaves either out).
    fn long_list_verdict(missing: usize, other: usize) -> Option<String> {
        let tools: Vec<Value> = (0..40)
            .map(|at| match at {
                _ if at == other => json!({"type": "mcp", "server_label": "docs"}),
                _ if at == missing => json!({"type": "function", "name": "absent"}),
                _ => json!({"type": "function", "name": format!("f{at}")}),
            })
            .collect();
        verdict(
            functions(40),
            json!({"type": "allowed_tools", "mode": "auto", "tools": tools}),
        )
    }

    /// The declared names one check reads for an allowed list of `entries`
    /// entries over as many declared functions.
    fn names_read_for_a_list_of(entries: usize) -> u64 {
        let listed: Vec<Value> = (0..entries)
            .map(|at| json!({"type": "function", "name": format!("f{at}")}))
            .collect();
        let req = request(
            functions(entries),
            json!({"type": "allowed_tools", "mode": "auto", "tools": listed}),
        );
        let choice = req.tool_choice.as_ref().expect("a tool choice");
        let before = crate::responses::declared_names_read();
        assert!(validate_tool_choice(&req, ProviderProfile::for_model(&req.model), choice).is_ok());
        crate::responses::declared_names_read() - before
    }

    #[test]
    fn a_long_allowed_list_reads_each_declared_tool_once() {
        let read = names_read_for_a_list_of(64);
        assert_eq!(
            read, 64,
            "{read} declared tools read for a list of 64 entries over 64 tools"
        );
    }

    #[test]
    fn a_list_of_thirty_six_entries_is_searched_and_one_of_thirty_seven_is_walked() {
        // A search reads the declared names up to the one it looks for: 1 to 36.
        assert_eq!(names_read_for_a_list_of(36), 666);
        let read = names_read_for_a_list_of(37);
        assert_eq!(
            read, 37,
            "{read} declared tools read for a list of 37 entries over 37 tools"
        );
    }

    #[test]
    fn a_long_allowed_list_names_its_first_entry_of_another_type() {
        let tools: Vec<Value> = (0..40)
            .map(|at| match at {
                5 => json!({"type": "mcp", "server_label": "docs"}),
                12 => json!({"type": "mcp", "server_label": "wiki"}),
                _ => json!({"type": "function", "name": format!("f{at}")}),
            })
            .collect();
        let req = request(
            functions(40),
            json!({"type": "allowed_tools", "mode": "auto", "tools": tools}),
        );
        let choice = req.tool_choice.as_ref().expect("a tool choice");
        let refused = validate_tool_choice(&req, ProviderProfile::for_model(&req.model), choice)
            .expect_err("an entry that is no function tool");
        let message = refused.message.as_deref().unwrap_or_default();
        assert!(message.contains("got 'mcp:docs'"), "{message}");
    }

    #[test]
    fn a_long_allowed_list_refuses_the_entry_a_search_refuses_first() {
        assert_eq!(long_list_verdict(40, 40), None);
        assert_eq!(
            long_list_verdict(7, 40).as_deref(),
            Some("tool_choice_tool_not_found")
        );
        assert_eq!(
            long_list_verdict(3, 10).as_deref(),
            Some("tool_choice_tool_not_found")
        );
        assert_eq!(
            long_list_verdict(10, 3).as_deref(),
            Some("tool_choice_invalid_tool_type")
        );
        assert_eq!(
            long_list_verdict(40, 19).as_deref(),
            Some("tool_choice_invalid_tool_type")
        );
    }
}

#[cfg(test)]
mod content_tests {
    use serde_json::json;

    use super::{ChatCompletionRequest, ChatMessage, MessageContent};

    fn content_of(message: ChatMessage) -> MessageContent {
        match message {
            ChatMessage::User { content, .. } => content,
            other => panic!("not a user message: {other:?}"),
        }
    }

    /// A string is the text, a list is the parts, an unknown part is kept.
    #[test]
    fn message_content_reads_text_and_parts() {
        let text = serde_json::from_value::<ChatMessage>(json!({"role": "user", "content": "hi"}))
            .unwrap();
        assert_eq!(content_of(text), MessageContent::Text("hi".to_string()));

        let parts = serde_json::from_value::<ChatMessage>(json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "hi"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                {"type": "vendor_media", "payload": {"items": [1]}}
            ]
        }))
        .unwrap();
        let MessageContent::Parts(parts) = content_of(parts) else {
            panic!("not parts");
        };
        assert_eq!(parts.len(), 3);
        assert_eq!(parts[0].text(), Some("hi"));
    }

    /// A part's refusal reaches the message's error as the part's own
    /// reason, under the part's place, never as the generic words of an
    /// untagged read; a content that is neither a string nor a list names
    /// both forms.
    #[test]
    fn message_content_keeps_a_parts_refusal_under_its_place() {
        for (content, reason) in [
            (
                json!([{"type": "text", "text": "hi"}, {"type": "refusal", "refusal": null}]),
                "invalid type: null, expected a string, in `content[1].refusal`",
            ),
            (
                json!([{"type": "image_url", "image_url": {"detail": "high"}}]),
                "missing field `content[0].image_url.url`",
            ),
            (
                json!([{"type": "text", "text": "hi"}, {"type": "image_url"}]),
                "missing field `content[1].image_url`",
            ),
            (
                json!([{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA==", "max_long_side_pixel": -1}}]),
                "invalid value: integer `-1`, expected u32, in `content[0].image_url`",
            ),
            (
                json!([5]),
                "invalid type: integer `5`, expected a map, in `content[0]`",
            ),
            (
                json!(["see, in `x"]),
                "invalid type: string \"see, in `x\", expected a map, in `content[0]`",
            ),
            (
                json!(5),
                "invalid type: integer `5`, expected a string or a list of content parts",
            ),
        ] {
            let error =
                serde_json::from_value::<ChatMessage>(json!({"role": "user", "content": content}))
                    .unwrap_err();
            assert_eq!(error.to_string(), reason, "{content}");
        }
    }

    /// A key repeated inside a content part is refused with serde's words
    /// under the part's place, at any depth of the part and for any kind,
    /// where a plain value read keeps the last value. A key that holds the
    /// place's own separator does not move the place.
    #[test]
    fn a_content_part_with_a_repeated_key_is_refused() {
        for (message, reason) in [
            (
                r#"{"role":"user","content":[{"type":"text","text":"a","text":"b"}]}"#,
                "duplicate field `text`, in `content[0]`",
            ),
            (
                r#"{"role":"user","content":[{"type":"image_url","type":"text","text":"a"}]}"#,
                "duplicate field `type`, in `content[0]`",
            ),
            (
                r#"{"role":"user","content":[{"type":"text","text":"a"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AA==","url":"data:image/png;base64,AB=="}}]}"#,
                "duplicate field `url`, in `content[1]`",
            ),
            (
                r#"{"role":"system","content":[{"type":"text","text":"a","text":"b"}]}"#,
                "duplicate field `text`, in `content[0]`",
            ),
            (
                r#"{"role":"tool","tool_call_id":"call_1","content":[{"type":"text","text":"a","text":"b"}]}"#,
                "duplicate field `text`, in `content[0]`",
            ),
            (
                r#"{"role":"user","content":[{"type":"vendor_media","payload":{"a":1,"a":2}}]}"#,
                "duplicate field `a`, in `content[0]`",
            ),
            (
                r#"{"role":"user","content":[{"type":"text","text":"a","x, in `y":1,"x, in `y":2}]}"#,
                "duplicate field `x, in `y`, in `content[0]`",
            ),
        ] {
            let error = serde_json::from_str::<ChatMessage>(message).unwrap_err();
            assert_eq!(error.to_string(), reason, "{message}");
        }
    }

    /// A twelve-turn conversation (part turns with an image, text turns, a
    /// tool call and its result in parts), read two hundred times: the
    /// content readers' cost on a representative request, for the
    /// measurement of a change to them. Nothing is asserted beyond the read.
    #[test]
    #[ignore = "a read-cost measurement for perf stat, not a check"]
    fn a_conversation_with_parts_reads_two_hundred_times() {
        let text = "the previous turn's text, long enough to carry some weight ".repeat(4);
        let mut messages = Vec::new();
        for _ in 0..5 {
            messages.push(json!({"role": "user", "content": [
                {"type": "text", "text": text},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==", "detail": "low"}},
            ]}));
            messages.push(json!({"role": "assistant", "content": text}));
        }
        messages.push(json!({"role": "assistant", "content": null, "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{\"q\":\"x\"}"}},
        ]}));
        messages.push(
            json!({"role": "tool", "tool_call_id": "call_1", "content": [
                {"type": "text", "text": text},
            ]}),
        );
        let body = json!({"model": "m", "messages": messages, "max_tokens": 8}).to_string();
        for _ in 0..200 {
            let request: ChatCompletionRequest =
                serde_json::from_str(&body).expect("the body reads");
            assert_eq!(request.messages.len(), 12);
        }
    }

    #[test]
    fn assistant_and_tool_message_direct_push_matches_derived_and_value_parity() {
        let wrap = |msg: &str| format!(r#"{{"model":"m","messages":[{msg}]}}"#);

        let accepted: &[&str] = &[
            r#"{"role":"assistant"}"#,
            r#"{"role":"assistant","content":null}"#,
            r#"{"role":"assistant","content":"Hello!"}"#,
            r#"{"role":"assistant","content":[{"type":"text","text":"part text"}]}"#,
            r#"{"role":"assistant","content":null,"tool_calls":null}"#,
            r#"{"role":"assistant","content":null,"tool_calls":[]}"#,
            r#"{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]}"#,
            r#"{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"f1","arguments":"{}"}},{"id":"c2","type":"function","function":{"name":"f2","arguments":"{}"}},{"id":"c3","type":"function","function":{"name":"f3","arguments":"{}"}}]}"#,
            r#"{"role":"assistant","content":"ok","refusal":"nope","name":"bot","audio":{"id":"a1"},"function_call":{"name":"fn1","arguments":"{}"},"reasoning_content":"step 1","reasoning":null,"tools":[{"type":"function"}]}"#,
            r#"{"role":"assistant","content":null,"refusal":null,"name":null,"audio":null,"function_call":null,"reasoning_content":null,"reasoning":"think 2","tools":null}"#,
            r#"{"role":"assistant","content":"ok","tools":{"$serde_json::private::RawValue":"[1,2,3]"}}"#,
            r#"{"role":"assistant","content":"ok","tools":{"$serde_json::private::Number":"42"}}"#,
            r#"{"role":"assistant","content":"ok","unknown_a":1,"unknown_b":{"nested":[true,null]}}"#,
            r#"{"role":"assistant","extra":{"k":1,"k":2}}"#,
            r#"{"content":"late","name":"bot","role":"assistant","reasoning":"r"}"#,
            r#"{"a":1,"b":2,"c":3,"d":4,"content":"spilled","role":"assistant"}"#,
            r#"{"role":"tool","tool_call_id":"c1","content":"{\"temp_c\":18,\"condition\":\"sunny\"}"}"#,
            r#"{"role":"tool","content":"plain","tool_call_id":"c2"}"#,
            r#"{"role":"tool","tool_call_id":"c3","content":[{"type":"text","text":"part tool"}]}"#,
            r#"{"role":"tool","tool_call_id":"c4","content":"ok","extra":{"k":1,"k":2}}"#,
            r#"{"tool_call_id":"c5","content":"late tool","role":"tool"}"#,
            r#"{"x":1,"y":2,"z":3,"w":4,"tool_call_id":"c6","content":"spilled tool","role":"tool"}"#,
            r#"["tool","ok","c1"]"#,
        ];

        for &msg in accepted {
            let direct = {
                #[cfg(feature = "axum")]
                let _guard = crate::kind_read::enter_direct::<ChatCompletionRequest>();
                serde_json::from_str::<ChatCompletionRequest>(&wrap(msg))
            }
            .unwrap_or_else(|e| panic!("direct failed {msg}: {e}"));
            let derived_req: ChatCompletionRequest = serde_json::from_str(&wrap(msg))
                .unwrap_or_else(|e| panic!("derived req failed {msg}: {e}"));
            let derived: ChatMessage =
                serde_json::from_str(msg).unwrap_or_else(|e| panic!("derived failed {msg}: {e}"));
            let val: serde_json::Value = serde_json::from_str(msg).expect("valid json");
            let from_val: ChatMessage = serde_json::from_value(val)
                .unwrap_or_else(|e| panic!("from_value failed {msg}: {e}"));
            assert_eq!(
                format!("{:?}", direct.messages[0]),
                format!("{:?}", derived_req.messages[0]),
                "direct vs derived_req on {msg}"
            );
            assert_eq!(
                format!("{:?}", direct.messages[0]),
                format!("{derived:?}"),
                "direct vs derived on {msg}"
            );
            assert_eq!(
                format!("{:?}", direct.messages[0]),
                format!("{from_val:?}"),
                "direct vs value on {msg}"
            );
            assert_eq!(
                serde_json::to_string(&direct.messages[0]).expect("ser direct"),
                serde_json::to_string(&derived).expect("ser derived"),
                "wire mismatch on {msg}"
            );
            if let ChatMessage::Assistant {
                tool_calls: Some(calls),
                ..
            } = &direct.messages[0]
            {
                assert_eq!(
                    calls.capacity(),
                    calls.len(),
                    "tool_calls not fitted on {msg}"
                );
                #[cfg(feature = "axum")]
                if let std::task::Poll::Ready(Ok(crate::validated::ValidatedJson(req))) =
                    super::typed_poll_chat(wrap(msg).into_bytes())
                {
                    if let ChatMessage::Assistant {
                        tool_calls: Some(fast_calls),
                        ..
                    } = &req.messages[0]
                    {
                        assert_eq!(
                            fast_calls.capacity(),
                            fast_calls.len(),
                            "ValidatedJson tool_calls not fitted on {msg}"
                        );
                    }
                }
            }
        }

        let refused: &[(&str, &str)] = &[
            (
                r#"{"role":"assistant","role":"assistant"}"#,
                "duplicate field `role`",
            ),
            (
                r#"{"role":"assistant","content":null,"content":null}"#,
                "duplicate field `content`",
            ),
            (
                r#"{"role":"assistant","content":null,"content":"x"}"#,
                "duplicate field `content`",
            ),
            (
                r#"{"role":"assistant","tool_calls":null,"tool_calls":null}"#,
                "duplicate field `tool_calls`",
            ),
            (
                r#"{"role":"assistant","refusal":null,"refusal":"a"}"#,
                "duplicate field `refusal`",
            ),
            (
                r#"{"role":"assistant","name":null,"name":"b"}"#,
                "duplicate field `name`",
            ),
            (
                r#"{"role":"assistant","audio":null,"audio":{"id":"a"}}"#,
                "duplicate field `audio`",
            ),
            (
                r#"{"role":"assistant","function_call":null,"function_call":null}"#,
                "duplicate field `function_call`",
            ),
            (
                r#"{"role":"assistant","reasoning_content":"a","reasoning_content":"b"}"#,
                "duplicate field `reasoning_content`",
            ),
            (
                r#"{"role":"assistant","reasoning":"a","reasoning":"b"}"#,
                "duplicate field `reasoning`",
            ),
            (
                r#"{"role":"assistant","tools":null,"tools":null}"#,
                "duplicate field `tools`",
            ),
            (
                r#"{"role":"assistant","reasoning_content":"a","reasoning":"b"}"#,
                "reasoning",
            ),
            (
                r#"{"role":"assistant","content":123}"#,
                "a string or a list of content parts",
            ),
            (r#"{"role":"assistant","tool_calls":"bad"}"#, "a sequence"),
            (r#"["assistant","hi"]"#, ""),
            (
                r#"{"role":"tool","tool_call_id":"c1"}"#,
                "missing field `content`",
            ),
            (
                r#"{"role":"tool","content":"ok"}"#,
                "missing field `tool_call_id`",
            ),
            (r#"{"role":"tool"}"#, "missing field `content`"),
            (
                r#"{"role":"tool","role":"tool","content":"ok","tool_call_id":"c1"}"#,
                "duplicate field `role`",
            ),
            (
                r#"{"role":"tool","content":"a","content":"b","tool_call_id":"c1"}"#,
                "duplicate field `content`",
            ),
            (
                r#"{"role":"tool","content":"a","tool_call_id":"c1","tool_call_id":"c2"}"#,
                "duplicate field `tool_call_id`",
            ),
            (
                r#"{"role":"tool","content":null,"tool_call_id":"c1"}"#,
                "a string or a list of content parts",
            ),
            (
                r#"{"role":"tool","content":"ok","tool_call_id":null}"#,
                "a string",
            ),
            (r#"["tool","ok"]"#, ""),
            (r#"["tool","ok","c1","extra"]"#, ""),
        ];

        for &(msg, needle) in refused {
            let err = {
                #[cfg(feature = "axum")]
                let _guard = crate::kind_read::enter_direct::<ChatCompletionRequest>();
                serde_json::from_str::<ChatCompletionRequest>(&wrap(msg))
            }
            .expect_err(&format!("direct expected error for {msg}"));
            let derived_err = serde_json::from_str::<ChatCompletionRequest>(&wrap(msg))
                .expect_err(&format!("derived expected error for {msg}"));
            if !needle.is_empty() {
                assert!(
                    err.to_string().contains(needle),
                    "expected `{needle}` in `{err}` (derived: `{derived_err}`) for {msg}"
                );
            }
        }
    }

    #[cfg(feature = "axum")]
    #[tokio::test]
    async fn chat_fast_json_structured_parts_tool_calls_and_parity() {
        use axum::{
            body::{Body, Bytes},
            extract::{FromRequest, Request},
            http::header::CONTENT_TYPE,
        };

        use crate::{common::ContentPart, validated::ValidatedJson};

        async fn extract(body: &[u8]) -> Result<ChatCompletionRequest, (u16, Vec<u8>)> {
            let req = Request::builder()
                .method("POST")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(Bytes::copy_from_slice(body)))
                .expect("request");
            match ValidatedJson::<ChatCompletionRequest>::from_request(req, &()).await {
                Ok(ValidatedJson(v)) => Ok(v),
                Err(r) => {
                    let s = r.status().as_u16();
                    let b = axum::body::to_bytes(r.into_body(), usize::MAX)
                        .await
                        .unwrap_or_default()
                        .to_vec();
                    Err((s, b))
                }
            }
        }

        async fn extract_stock(body: &[u8]) -> Result<ChatCompletionRequest, (u16, Vec<u8>)> {
            let req = Request::builder()
                .method("POST")
                .header(CONTENT_TYPE, "application/vnd.api+json")
                .body(Body::from(Bytes::copy_from_slice(body)))
                .expect("request");
            match ValidatedJson::<ChatCompletionRequest>::from_request(req, &()).await {
                Ok(ValidatedJson(v)) => Ok(v),
                Err(r) => {
                    let s = r.status().as_u16();
                    let b = axum::body::to_bytes(r.into_body(), usize::MAX)
                        .await
                        .unwrap_or_default()
                        .to_vec();
                    Err((s, b))
                }
            }
        }

        let many_parts = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":[{}]}}],"max_tokens":8}}"#,
            (0..10)
                .map(|i| format!(
                    r#"{{"type":"image_url","image_url":{{"detail":"low","url":"https://e/{i}.png"}}}}"#
                ))
                .collect::<Vec<_>>()
                .join(",")
        );
        let parallel_tc = r#"{"model":"m","messages":[{"role":"assistant","tool_calls":[{"function":{"arguments":"{\"a\":1}","name":"f1"},"type":"function","id":"c1"},{"id":"c2","type":"function","function":{"name":"f2","arguments":null}},{"id":"c3","type":"custom","function":{"name":"f3"}}]}]}"#;
        let many_tc = format!(
            r#"{{"model":"m","messages":[{{"role":"assistant","content":null,"tool_calls":[{}]}}]}}"#,
            (0..10)
                .map(|i| format!(
                    r#"{{"id":"c{i}","type":"function","function":{{"name":"f{i}","arguments":"{{\"i\":{i}}}"}}}}"#
                ))
                .collect::<Vec<_>>()
                .join(",")
        );
        let depth_127 = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":[{{"type":"text","text":"a"}}]}}],"ext":{}{}}}"#,
            "[".repeat(126),
            "]".repeat(126)
        );
        let depth_128 = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":[{{"type":"text","text":"a"}}]}}],"ext":{}{}}}"#,
            "[".repeat(127),
            "]".repeat(127)
        );
        let depth_129 = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":[{{"type":"text","text":"a"}}]}}],"ext":{}{}}}"#,
            "[".repeat(128),
            "]".repeat(128)
        );
        // Nests inside a resumed tool call (object `arguments`): depth 127 is read, 128 refused.
        let tc_depth = |k: usize| {
            format!(
                r#"{{"model":"m","messages":[{{"role":"assistant","content":null,"tool_calls":[{{"id":"c","type":"function","function":{{"name":"f","arguments":{{"a":{}{}}}}}}}]}}]}}"#,
                "[".repeat(k),
                "]".repeat(k)
            )
        };
        let (tc_127, tc_128) = (tc_depth(120), tc_depth(121));

        let cases: &[&[u8]] = &[
            // Pretty JSON with whitespace, reversed keys, multi-part text+image, tool_calls, tool.
            b"{\n  \"model\" : \"m\" ,\n  \"messages\" : [\n    {\n      \"content\" : [\n        { \"text\" : \"hi\\nline\" , \"type\" : \"text\" } ,\n        { \"type\" : \"image_url\" , \"image_url\" : { \"detail\" : null , \"url\" : \"https://e/a.jpg\" } }\n      ] ,\n      \"role\" : \"user\"\n    } ,\n    {\n      \"role\" : \"assistant\" ,\n      \"content\" : null ,\n      \"reasoning_content\" : \"\" ,\n      \"reasoning\" : \"step1\" ,\n      \"tool_calls\" : [ { \"id\" : \"c1\" , \"type\" : \"function\" , \"function\" : { \"name\" : \"fn\" , \"arguments\" : \"{\\\"k\\\":1}\" } } ]\n    } ,\n    { \"content\" : [ { \"type\" : \"text\" , \"text\" : \"ok\" } ] , \"tool_call_id\" : \"c\\u0031\" , \"role\" : \"tool\" }\n  ]\n}",
            parallel_tc.as_bytes(),
            many_parts.as_bytes(),
            many_tc.as_bytes(),
            // Empty parts, empty/null tool_calls, System omitted content, Developer parts, name null.
            br#"{"model":"m","messages":[{"role":"system"},{"role":"developer","content":[],"name":null},{"role":"assistant","tool_calls":[]},{"role":"assistant","tool_calls":null,"content":"ok"}]}"#,
            // Object-form arguments, unsupported audio_url / unknown part / empty part / max_long_side_pixel (valid, null, 0, leading-zero, overflow) after direct prefix.
            br#"{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"a"},{"type":"image_url","image_url":{"url":"https://e/a.jpg","max_long_side_pixel":2016}},{"type":"image_url","image_url":{"url":"https://e/z.jpg","max_long_side_pixel":0}},{"type":"image_url","image_url":{"url":"https://e/n.jpg","max_long_side_pixel":null}}]},{"role":"assistant","content":"plain content with trailing","reasoning_content":"step","tool_calls":[{"id":"c0","type":"function","function":{"name":"f0","arguments":"{\"a\":1}"}},{"id":"c1","type":"function","function":{"name":"f","arguments":{"x":1}}}]},{"role":"user","content":[{"type":"text","text":"b"},{"type":"audio_url","audio_url":{"url":"https://e/a.wav"}},{"type":"custom_part","foo":1},{}]},{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://e/b.jpg","max_long_side_pixel":512}}]}]}"#,
            br#"{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://e/a.jpg","max_long_side_pixel":01}}]}]}"#,
            br#"{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://e/a.jpg","max_long_side_pixel":4294967296}}]}]}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"escaped\ncontent with trailing","name":"alice"}]}"#,
            // Escaped keys inside part / tool_call / message -> seamless fallback parity.
            br#"{"model":"m","messages":[{"role":"user","content":[{"t\u0079pe":"text","text":"ok"}]}]}"#,
            br#"{"model":"m","messages":[{"role":"assistant","tool_calls":[{"\u0069d":"c1","type":"function","function":{"name":"f"}}]}]}"#,
            br#"{"model":"m","messages":[{"r\u006fle":"user","content":"ok"}]}"#,
            // Sentinels ($serde_json::private::RawValue / Number) inside part & tool_call & ext.
            br#"{"model":"m","messages":[{"role":"user","content":[{"$serde_json::private::RawValue":"1"}]}]}"#,
            br#"{"model":"m","messages":[{"role":"assistant","tool_calls":[{"$serde_json::private::RawValue":"1"}]}]}"#,
            br#"{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"ok"}]}],"ext":{"$serde_json::private::RawValue":"123"}}"#,
            br#"{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"ok"}]}],"ext":{"$serde_json::private::Number":"123"}}"#,
            // Depth 127, 128, 129 (top-level `ext` and resumed tool-call object `arguments`).
            depth_127.as_bytes(),
            depth_128.as_bytes(),
            depth_129.as_bytes(),
            tc_127.as_bytes(),
            tc_128.as_bytes(),
            // Refusals: duplicates at every nesting level, invalid escapes, lone surrogate in ignored tool_call field, control bytes, missing fields, null system content.
            br#"{"model":"m","messages":[{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}","bad":"\uD800"}}]}]}"#,
            br#"{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"a","text":"b"}]}]}"#,
            br#"{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"a","url":"b"}}]}]}"#,
            br#"{"model":"m","messages":[{"role":"assistant","tool_calls":[{"id":"c1","id":"c2","type":"function","function":{"name":"f"}}]}]}"#,
            br#"{"model":"m","messages":[{"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","name":"g"}}]}]}"#,
            br#"{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"detail":"low"}}]}]}"#,
            br#"{"model":"m","messages":[{"role":"system","content":null}]}"#,
            br#"{"model":"m","messages":[{"role":"assistant","reasoning_content":"a","reasoning":"b"}]}"#,
            br#"{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"\u+041"}]}]}"#,
            br#"{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"\u-041"}]}]}"#,
            br#"{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"\uD800\u0041"}]}]}"#,
            br#"{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"\uDC00"}]}]}"#,
            "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"\\\u{00e9}\"}]}]}".as_bytes(),
            "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"\\\u{1f680}\"}]}]}".as_bytes(),
            b"{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"raw\x01ctrl\"}]}]}",
        ];

        for body in cases {
            let direct = extract(body).await;
            let stock = extract_stock(body).await;
            match (direct, stock) {
                (Ok(d), Ok(s)) => {
                    assert_eq!(
                        serde_json::to_value(&d).expect("ser direct"),
                        serde_json::to_value(&s).expect("ser stock"),
                        "accepted mismatch for {}",
                        String::from_utf8_lossy(body)
                    );
                }
                (Err((ds, db)), Err((ss, sb))) => {
                    assert_eq!(
                        ds,
                        ss,
                        "status mismatch for {}",
                        String::from_utf8_lossy(body)
                    );
                    assert_eq!(
                        db,
                        sb,
                        "error body mismatch for {}",
                        String::from_utf8_lossy(body)
                    );
                }
                (d, s) => panic!(
                    "outcome mismatch (direct={}, stock={}) for {}",
                    d.is_ok(),
                    s.is_ok(),
                    String::from_utf8_lossy(body)
                ),
            }
        }

        // Exact-fit capacity check for 3 parallel tool calls and spilled 10-call array, typed AudioUrl/Unknown classification, and strict 400 checks.
        let mixed_parts = extract(cases[5]).await.expect("mixed parts accepted");
        if let ChatMessage::User {
            content: MessageContent::Parts(parts),
            ..
        } = &mixed_parts.messages[2]
        {
            assert!(matches!(
                parts.as_slice(),
                [
                    ContentPart::Text { .. },
                    ContentPart::AudioUrl { .. },
                    ContentPart::Unknown(_),
                    ContentPart::Unknown(_),
                ]
            ));
        } else {
            panic!("expected user parts with AudioUrl and Unknown variants");
        }
        assert!(extract(tc_127.as_bytes()).await.is_ok());
        assert_eq!(extract(tc_128.as_bytes()).await.unwrap_err().0, 400);
        let strict_surrogate = br#"{"model":"m","messages":[{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}","bad":"\uD800"}}]}]}"#;
        let (status, _) = extract(strict_surrogate)
            .await
            .expect_err("lone surrogate in ignored tool_call field must return 400");
        assert_eq!(status, 400);
        let parsed = extract(parallel_tc.as_bytes())
            .await
            .expect("parallel tool calls accepted");
        if let ChatMessage::Assistant {
            tool_calls: Some(calls),
            ..
        } = &parsed.messages[0]
        {
            assert_eq!(calls.len(), 3);
            assert_eq!(calls.capacity(), calls.len());
        } else {
            panic!("expected assistant tool_calls");
        }
        let parsed_many_tc = extract(many_tc.as_bytes())
            .await
            .expect("ten tool calls accepted");
        if let ChatMessage::Assistant {
            tool_calls: Some(calls),
            ..
        } = &parsed_many_tc.messages[0]
        {
            assert_eq!(calls.len(), 10);
            assert_eq!(calls.capacity(), calls.len());
        } else {
            panic!("expected ten assistant tool_calls");
        }

        // Pending multi-frame structured body + >= 32 KiB `fast_json::parse` bypass parity.
        struct PendingChunks(std::collections::VecDeque<Option<Bytes>>);
        impl http_body::Body for PendingChunks {
            type Data = Bytes;
            type Error = std::convert::Infallible;
            fn poll_frame(
                mut self: std::pin::Pin<&mut Self>,
                cx: &mut std::task::Context<'_>,
            ) -> std::task::Poll<Option<Result<http_body::Frame<Self::Data>, Self::Error>>>
            {
                match self.0.pop_front() {
                    Some(None) => {
                        cx.waker().wake_by_ref();
                        std::task::Poll::Pending
                    }
                    Some(Some(b)) => std::task::Poll::Ready(Some(Ok(http_body::Frame::data(b)))),
                    None => std::task::Poll::Ready(None),
                }
            }
        }
        let split = parallel_tc.len() / 2;
        let frames = std::collections::VecDeque::from([
            Some(Bytes::copy_from_slice(&parallel_tc.as_bytes()[..split])),
            None,
            Some(Bytes::copy_from_slice(&parallel_tc.as_bytes()[split..])),
        ]);
        let req = Request::builder()
            .method("POST")
            .header(CONTENT_TYPE, "application/json")
            .body(Body::new(PendingChunks(frames)))
            .expect("request");
        let pending_direct = ValidatedJson::<ChatCompletionRequest>::from_request(req, &())
            .await
            .expect("pending structured accepted")
            .0;
        assert_eq!(
            serde_json::to_value(&pending_direct).expect("ser pending"),
            serde_json::to_value(&parsed).expect("ser single"),
        );

        let large_bypass = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":[{{"type":"image_url","image_url":{{"url":"data:image/jpeg;base64,{}","detail":"auto"}}}}]}}]}}"#,
            "A".repeat(132_000)
        );
        let ld = extract(large_bypass.as_bytes())
            .await
            .expect("bypass direct");
        let ls = extract_stock(large_bypass.as_bytes())
            .await
            .expect("bypass stock");
        assert_eq!(
            serde_json::to_value(&ld).expect("ser bypass direct"),
            serde_json::to_value(&ls).expect("ser bypass stock"),
        );
    }

    #[cfg(feature = "axum")]
    #[test]
    fn fast_json_parse_inner_handles_large_tools_and_non_leading_sentinel_directly() {
        use super::fast_json;
        use crate::validated::Normalizable;
        let ten_tools = {
            let items = (0..10)
                .map(|i| {
                    format!(
                        r#"{{"type":"function","function":{{"name":"t{i}","description":"d{i}","parameters":{{"type":"object","properties":{{"a":{{"type":"integer","minimum":0,"maximum":10}},"b":{{"type":"number","default":-0.5}},"c":{{"type":"boolean"}},"d":{{"type":"string","enum":["x","y","z","w"]}}}},"required":["a","b"]}},"strict":true}}}}"#
                    )
                })
                .collect::<Vec<_>>()
                .join(",");
            format!(
                r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"tools":[{items}]}}"#
            )
        };
        let non_leading_sentinel_over_248 = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"tools":[{{"type":"function","function":{{"name":"s8","parameters":{{"pad":"{}","a":1,"b":2,"c":3,"$serde_json::private::RawValue":"[]"}}}}}}]}}"#,
            "x".repeat(260)
        );
        for body in [&ten_tools, &non_leading_sentinel_over_248] {
            let (mut direct, spilled) = fast_json::parse_inner_direct(body)
                .unwrap_or_else(|| panic!("parse_inner bailed before visitor fallback: {body}"));
            assert!(!spilled, "parse_inner unexpectedly set spill flag");
            direct.normalize();
            let mut stock: ChatCompletionRequest =
                serde_json::from_str(body).expect("stock deserialize");
            stock.normalize();
            assert_eq!(
                serde_json::to_string(&direct).ok(),
                serde_json::to_string(&stock).ok()
            );
        }
    }

    #[cfg(feature = "axum")]
    #[tokio::test]
    async fn chat_fast_json_swar_boundaries_profiles_and_direct_push_parity() {
        use axum::{
            body::{Body, Bytes},
            extract::{FromRequest, Request},
            http::header::CONTENT_TYPE,
        };

        use super::{fast_json, ChatPollSlot};
        use crate::{profile::ProviderProfile, validated::ValidatedJson};

        async fn run(ct: &'static str, body: &[u8]) -> Result<Vec<u8>, (u16, Vec<u8>)> {
            let req = Request::builder()
                .method("POST")
                .header(CONTENT_TYPE, ct)
                .body(Body::from(Bytes::copy_from_slice(body)))
                .expect("request");
            match ValidatedJson::<ChatCompletionRequest>::from_request(req, &()).await {
                Ok(ValidatedJson(v)) => Ok(serde_json::to_vec(&v).expect("serialize")),
                Err(r) => {
                    let s = r.status().as_u16();
                    let b = axum::body::to_bytes(r.into_body(), usize::MAX)
                        .await
                        .unwrap_or_default()
                        .to_vec();
                    Err((s, b))
                }
            }
        }

        assert_eq!(ProviderProfile::for_model("m"), ProviderProfile::Generic);
        assert_eq!(
            ProviderProfile::for_model("gpt-4o"),
            ProviderProfile::OpenAi
        );
        assert_eq!(ProviderProfile::for_model("kimi-k2"), ProviderProfile::Kimi);
        assert_eq!(
            ProviderProfile::for_model("MiniMax-M2"),
            ProviderProfile::Minimax
        );
        assert_eq!(
            ProviderProfile::for_model("deepseek-v4-flash"),
            ProviderProfile::DeepSeek
        );
        assert_eq!(ProviderProfile::for_model("glm-5"), ProviderProfile::Zai);

        // (label, body, expected fast_json::parse kind when asserting fast-path entry)
        let mut cases: Vec<(String, Vec<u8>, Option<u8>)> = vec![
            (
                "generic_plain_2".into(),
                br#"{"model":"m","messages":[{"role":"system","content":"You are helpful."},{"role":"user","content":"Hello!"}]}"#.to_vec(),
                Some(fast_json::HOT_PLAIN),
            ),
            (
                "openai_plain_2".into(),
                br#"{"model":"gpt-4o","messages":[{"role":"system","content":"sys"},{"role":"user","content":"hi"}]}"#.to_vec(),
                Some(fast_json::HOT_PLAIN),
            ),
            (
                "openai_rich_tool_no_calls".into(),
                br#"{"model":"gpt-4o","messages":[{"role":"tool","tool_call_id":"c1","content":"ok"}]}"#.to_vec(),
                Some(fast_json::HOT_RICH),
            ),
            (
                "openai_rich_tool_calls".into(),
                br#"{"model":"gpt-4o","messages":[{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]}]}"#.to_vec(),
                Some(fast_json::HOT_RICH),
            ),
            (
                "generic_empty_messages".into(),
                br#"{"model":"m","messages":[]}"#.to_vec(),
                Some(fast_json::HOT_PLAIN),
            ),
            (
                "openai_empty_messages".into(),
                br#"{"model":"gpt-4o","messages":[]}"#.to_vec(),
                Some(fast_json::HOT_PLAIN),
            ),
            (
                "generic_root_message_refused".into(),
                br#"{"model":"m","messages":[{"role":"root","content":"r"}]}"#.to_vec(),
                Some(fast_json::HOT_SERDE),
            ),
            (
                "generic_foreign_ext_stripped".into(),
                br#"{"model":"m","messages":[{"role":"system","content":"s","tools":[{"type":"function","function":{"name":"f"}}]}]}"#.to_vec(),
                Some(fast_json::HOT_SERDE),
            ),
            (
                "openai_foreign_ext_stripped".into(),
                br#"{"model":"gpt-4o","messages":[{"role":"user","content":"u","tools":[]}]}"#.to_vec(),
                Some(fast_json::HOT_SERDE),
            ),
            (
                "kimi_vendor_plain".into(),
                br#"{"model":"kimi-k2","messages":[{"role":"user","content":"hi"}]}"#.to_vec(),
                Some(fast_json::HOT_PLAIN),
            ),
            (
                "minimax_vendor_root".into(),
                br#"{"model":"MiniMax-M2","messages":[{"role":"root","content":"r"},{"role":"user","content":"u"}]}"#.to_vec(),
                Some(fast_json::HOT_SERDE),
            ),
            (
                "deepseek_vendor_plain".into(),
                br#"{"model":"deepseek-v4-flash","messages":[{"role":"user","content":"hi"}]}"#.to_vec(),
                Some(fast_json::HOT_PLAIN),
            ),
            (
                "zai_vendor_plain".into(),
                br#"{"model":"glm-5","messages":[{"role":"user","content":"hi"}]}"#.to_vec(),
                Some(fast_json::HOT_PLAIN),
            ),
            (
                "plain_assistant_developer".into(),
                br#"{"model":"m","messages":[{"role":"developer","content":"d"},{"role":"assistant","content":"a"}]}"#.to_vec(),
                Some(fast_json::HOT_PLAIN),
            ),
            (
                "reversed_keys_compact".into(),
                br#"{"messages":[{"role":"user","content":"hi"}],"model":"m"}"#.to_vec(),
                Some(fast_json::HOT_PLAIN),
            ),
            (
                "pretty_whitespace_bounds".into(),
                b" \n { \"model\" : \"m\" , \"messages\" : [ { \"role\" : \"user\" , \"content\" : \"hi\" } ] } \t ".to_vec(),
                None,
            ),
            (
                "ws_after_plain_push".into(),
                b"{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"a\"} ,{\"role\":\"user\",\"content\":\"b\"}\n]}".to_vec(),
                Some(fast_json::HOT_PLAIN),
            ),
            (
                "dup_model_after_messages".into(),
                br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"model":"m2"}"#.to_vec(),
                None,
            ),
            (
                "dup_messages_after_messages".into(),
                br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"messages":[]}"#.to_vec(),
                None,
            ),
            (
                "trailing_garbage_after_close".into(),
                br#"{"model":"m","messages":[{"role":"user","content":"hi"}]}x"#.to_vec(),
                None,
            ),
            (
                "trailing_ws_after_close".into(),
                b"{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}  \n".to_vec(),
                Some(fast_json::HOT_PLAIN),
            ),
            (
                "escaped_model_plain_messages".into(),
                br#"{"model":"m\u0031","messages":[{"role":"user","content":"hi"}]}"#.to_vec(),
                Some(fast_json::HOT_PLAIN),
            ),
            (
                "plain_5_messages_grows_vec".into(),
                br#"{"model":"m","messages":[{"role":"system","content":"s"},{"role":"user","content":"1"},{"role":"user","content":"2"},{"role":"user","content":"3"},{"role":"user","content":"4"}]}"#.to_vec(),
                Some(fast_json::HOT_PLAIN),
            ),
            (
                "dup_tools_refused".into(),
                br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[],"tools":[]}"#.to_vec(),
                None,
            ),
            (
                "gpt4o_over_32k_lone_tool".into(),
                format!(
                    r#"{{"model":"gpt-4o","messages":[{{"role":"tool","tool_call_id":"c1","content":"{}"}}]}}"#,
                    "x".repeat(33_000)
                )
                .into_bytes(),
                Some(fast_json::HOT_SERDE),
            ),
        ];

        // Multi-byte UTF-8 emojis straddling 8/16/32/48/64/128-byte boundaries.
        for pad in [
            0usize, 1, 6, 7, 13, 14, 15, 16, 30, 31, 32, 46, 47, 48, 62, 63, 64, 127,
        ] {
            let s = format!("{}🚀é你好", "a".repeat(pad));
            cases.push((
                format!("utf8_straddle@{pad}"),
                format!(r#"{{"model":"m","messages":[{{"role":"user","content":"{s}"}}]}}"#)
                    .into_bytes(),
                Some(fast_json::HOT_PLAIN),
            ));
        }

        // Unescaped control bytes at short, chunk-boundary, and >64 B offsets.
        for off in [0usize, 7, 8, 15, 16, 31, 32, 63, 64, 65] {
            let mut b = br#"{"model":"m","messages":[{"role":"user","content":""#.to_vec();
            b.resize(b.len() + off, b'a');
            b.push(0x01);
            b.extend_from_slice(br#"z"}]}"#);
            cases.push((format!("ctrl_byte@{off}"), b, None));
        }

        // 200-turn alternating user/assistant history verifying direct push, Vec growth, and parity.
        let turns: String = (0..200)
            .map(|i| {
                let role = if i % 2 == 0 { "user" } else { "assistant" };
                format!(r#"{{"role":"{role}","content":"turn-{i}"}}"#)
            })
            .collect::<Vec<_>>()
            .join(",");
        cases.push((
            "plain_200_turns".into(),
            format!(r#"{{"model":"m","messages":[{turns}]}}"#).into_bytes(),
            Some(fast_json::HOT_PLAIN),
        ));
        cases.push((
            "model_256b_then_temp".into(),
            format!(
                r#"{{"model":"{}","temperature":0.7,"messages":[{{"role":"user","content":"hi"}}]}}"#,
                "m".repeat(256)
            )
            .into_bytes(),
            Some(fast_json::COLD),
        ));
        cases.push((
            "model_2kb_then_stream".into(),
            format!(
                r#"{{"model":"{}","stream":true,"messages":[{{"role":"user","content":"hi"}}]}}"#,
                "m".repeat(2048)
            )
            .into_bytes(),
            Some(fast_json::COLD),
        ));

        for (label, body, want_kind) in &cases {
            if let Some(expected) = *want_kind {
                let text = std::str::from_utf8(body).expect("utf8");
                let mut slot = ChatPollSlot {
                    messages: Vec::new(),
                    model: String::new(),
                    cold: std::task::Poll::Pending,
                };
                let got = fast_json::parse(text, &mut slot, std::marker::PhantomData::<()>);
                assert_eq!(got, Some(expected), "fast_json kind mismatch on {label}");
            }
            let direct = run("application/json", body).await;
            let stock = run("application/vnd.api+json", body).await;
            assert_eq!(direct, stock, "parity mismatch on {label}");
        }
    }
}
