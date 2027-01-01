//! Anthropic Messages API protocol definitions
//!
//! This module provides Rust types for the Anthropic Messages API.
//! See: <https://docs.anthropic.com/en/api/messages>

use std::{
    collections::{HashMap, HashSet},
    fmt,
    marker::PhantomData,
    sync::Arc,
};

use serde::{
    de::{self, value::SeqAccessDeserializer, SeqAccess, Visitor},
    ser::{SerializeMap, SerializeSeq, SerializeStruct},
    Deserialize, Deserializer, Serialize,
};
use serde_json::{Map, Value};
use validator::Validate;

/// The request rules that read the betas of the request beside its body
/// ([`MessagesBetas`]), applied by the gateway's Messages handler.
pub use crate::messages_validation::validate_with_betas;
use crate::{
    chat::deserialize_reasoning_effort,
    common::{self, invalid, CachePartition, GenerationRequest},
    model_card::ModelCard,
    profile::ProviderProfile,
    routing_marker::{
        fnv1a, fold_capped, fold_sampled, fold_value, push_marker, FNV_OFFSET, PART_DIGEST_BYTES,
        PART_MARKERS_A_REQUEST,
    },
    validated::Normalizable,
};

/// Request to create a message using the Anthropic Messages API.
///
/// This is the main request type for `/v1/messages` endpoint.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
pub struct CreateMessageRequest {
    /// The model that will complete your prompt.
    #[schemars(length(min = 1))]
    pub model: String,

    /// Input messages for the conversation.
    #[schemars(length(min = 1))]
    pub messages: Vec<InputMessage>,

    /// The maximum number of tokens to generate before stopping. `0` is
    /// accepted as the public API accepts it: the answer is an empty message
    /// that reports the prompt's token count and generates nothing.
    pub max_tokens: u32,

    /// An object describing metadata about the request.
    pub metadata: Option<Metadata>,

    /// Service tier for the request (auto or standard_only).
    pub service_tier: Option<ServiceTier>,

    /// Custom text sequences that will cause the model to stop generating.
    pub stop_sequences: Option<Vec<String>>,

    /// Whether to incrementally stream the response using server-sent events.
    pub stream: Option<bool>,

    /// System prompt for providing context and instructions.
    pub system: Option<SystemContent>,

    /// Amount of randomness injected into the response (0.0 to 1.0).
    pub temperature: Option<f64>,

    /// Configuration for extended thinking.
    pub thinking: Option<ThinkingConfig>,

    /// How the model should use the provided tools.
    pub tool_choice: Option<ToolChoice>,

    /// Definitions of tools that the model may use.
    pub tools: Option<Vec<Tool>>,

    /// Only sample from the top K options for each subsequent token.
    pub top_k: Option<u32>,

    /// Use nucleus sampling.
    pub top_p: Option<f64>,

    /// The container for code execution to reuse (beta): its id, or its
    /// configuration.
    pub container: Option<MessagesContainer>,

    /// MCP servers to be utilized in this request (beta).
    pub mcp_servers: Option<Vec<McpServerConfig>>,

    /// The message thread this request opens or continues (beta): a
    /// `create` request is a whole conversation whose answer the gateway
    /// keeps under the answer's `id`; a `continue` request names that id as
    /// `previous_message_id` and carries the messages since the answer,
    /// without `system` or `tools` (the thread keeps the create request's).
    pub thread: Option<MessageThread>,

    /// Request ID forwarded to the backend for log correlation (an engine extension)
    pub rid: Option<String>,

    /// The effort the response renders with, the format its text must fit,
    /// and the config's other keys. Boxed, as is `output_format`: few
    /// requests send either, and the request every call carries (the
    /// gateway shares it behind an `Arc`) pays a pointer for each instead of
    /// the config's and the format's own room.
    pub output_config: Option<Box<OutputConfig>>,

    /// The format the answer's text must fit, under the field's earlier
    /// top-level name; `output_config.format` is the current one and wins
    /// when both are sent ([`Self::output_schema`]).
    pub output_format: Option<Box<OutputFormat>>,

    /// Additional fields not explicitly defined above (e.g. beta features like
    /// `context_management`), preserved across JSON serialization.
    #[serde(flatten)]
    pub other: Map<String, Value>,
}

/// Overwrites a heap-free default slot (`String::new()`, `Vec::new()`, or
/// `None`) that the seen-field bitmask proves has not been written yet,
/// skipping a dead drop check without `unsafe`.
#[inline(always)]
fn write_fresh_field<T>(slot: &mut T, value: T) {
    std::mem::forget(std::mem::replace(slot, value));
}

macro_rules! create_message_optional_fields {
    (
        $( $variant:ident => $field:ident ),* $(,)?
    ) => {
        #[derive(Clone, Copy)]
        #[repr(u8)]
        enum CreateMessageField {
            Model = 0,
            Messages = 1,
            MaxTokens = 2,
            $( $variant, )*
        }

        impl CreateMessageField {
            const COUNT: usize = 3 + [$( stringify!($field) ),*].len();

            #[inline(always)]
            const fn bit(self) -> u32 {
                1u32 << (self as u8)
            }

            #[cold]
            const fn name(self) -> &'static str {
                match self {
                    Self::Model => "model",
                    Self::Messages => "messages",
                    Self::MaxTokens => "max_tokens",
                    $( Self::$variant => stringify!($field), )*
                }
            }

            #[inline]
            fn from_str(key: &str) -> Option<Self> {
                match key {
                    "model" => Some(Self::Model),
                    "messages" => Some(Self::Messages),
                    "max_tokens" => Some(Self::MaxTokens),
                    $( stringify!($field) => Some(Self::$variant), )*
                    _ => None,
                }
            }

            #[inline(never)]
            fn from_str_optional(key: &str) -> Option<Self> {
                match key {
                    $( stringify!($field) => Some(Self::$variant), )*
                    _ => None,
                }
            }
        }

        const _: () = assert!(CreateMessageField::COUNT <= u32::BITS as usize);

        #[inline(always)]
        fn mark_seen<E: de::Error>(seen: &mut u32, field: CreateMessageField) -> Result<(), E> {
            let bit = field.bit();
            if *seen & bit != 0 {
                return Err(de::Error::duplicate_field(field.name()));
            }
            *seen |= bit;
            Ok(())
        }

        #[cold]
        #[inline(never)]
        fn missing_required_messages_field<E: de::Error>(seen: u32) -> E {
            if seen & CreateMessageField::Model.bit() == 0 {
                de::Error::missing_field("model")
            } else if seen & CreateMessageField::Messages.bit() == 0 {
                de::Error::missing_field("messages")
            } else {
                de::Error::missing_field("max_tokens")
            }
        }

        #[inline(never)]
        fn finish_create_message_request_with_optional_fields<'de, A: de::MapAccess<'de>>(
            req: &mut CreateMessageRequest,
            mut seen: u32,
            mut field: CreateMessageField,
            mut map: A,
        ) -> Result<u32, A::Error> {
            seen |= field.bit();
            let mut unknown_key: Option<String> = None;

            loop {
                match field {
                    CreateMessageField::Model => {
                        write_fresh_field(&mut req.model, map.next_value()?);
                    }
                    CreateMessageField::Messages => {
                        write_fresh_field(&mut req.messages, map.next_value()?);
                    }
                    CreateMessageField::MaxTokens => {
                        req.max_tokens = map.next_value_seed(InlineU32Seed::<1>)?;
                    }
                    $(
                        CreateMessageField::$variant => {
                            write_fresh_field(&mut req.$field, map.next_value()?);
                        }
                    )*
                }
                loop {
                    let Some(next) = map.next_key_seed(OptionalKeySeed(&mut unknown_key))? else {
                        return Ok(seen);
                    };
                    match next {
                        Some(known) => {
                            mark_seen(&mut seen, known)?;
                            field = known;
                            break;
                        }
                        None => {
                            insert_unknown_messages_field(
                                &mut req.other,
                                &mut unknown_key,
                                &mut map,
                            )?;
                        }
                    }
                }
            }
        }

        // Compile-time exhaustiveness guard: adding or renaming a field on
        // `CreateMessageRequest` fails to compile until this table matches.
        const _: fn(&CreateMessageRequest) = |req| {
            let CreateMessageRequest {
                model: _,
                messages: _,
                max_tokens: _,
                $( $field: _, )*
                other: _,
            } = req;
        };

        impl CreateMessageRequest {
            #[inline(always)]
            pub(crate) fn wire_default() -> Self {
                Self { model: String::new(), messages: Vec::new(), max_tokens: 0, $( $field: None, )* other: Map::new() }
            }

            #[cfg(feature = "axum")]
            #[inline(never)]
            fn read_fast_optional<'de>(
                &mut self,
                field: CreateMessageField,
                read: &mut fast_json::Cursor<'de>,
            ) -> Option<()> {
                if matches!(field, CreateMessageField::Stream) {
                    return read.opt_bool().map(|v| self.stream = v);
                }
                if matches!(field, CreateMessageField::System) {
                    if let Some(s) = read.0.strip_prefix('"').and_then(|b| read.read_str_body(b)) {
                        self.system = Some(SystemContent::String(s.to_owned()));
                        return Some(());
                    }
                }
                match field {
                    $( CreateMessageField::$variant => write_fresh_field(&mut self.$field, read.resume(fast_json::ROOT_VALUE_DEPTH, fast_json::stream_one)?), )*
                    _ => return None,
                }
                Some(())
            }
        }

        /// Hand-written `Deserialize` for [`CreateMessageRequest`]: initializes
        /// a heap-free request in a local slot, fills fields in place via a
        /// `Visitor<Value = ()>` with a `u32` bitmask, and inserts unknown
        /// keys directly into `other` without flattening.
        impl<'de> Deserialize<'de> for CreateMessageRequest {
            #[inline(always)]
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                struct CreateMessageRequestVisitor<'a>(&'a mut CreateMessageRequest, &'a mut bool);

                impl<'de> Visitor<'de> for CreateMessageRequestVisitor<'_> {
                    type Value = ();

                    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
                        formatter.write_str("struct CreateMessageRequest")
                    }

                    // Kept out of line so serde_json's `deserialize_map` does
                    // not duplicate the visitor inside `validated::typed`.
                    #[inline(never)]
                    fn visit_map<A: de::MapAccess<'de>>(
                        self,
                        mut map: A,
                    ) -> Result<(), A::Error> {
                        const REQUIRED_MASK: u32 = CreateMessageField::Model.bit()
                            | CreateMessageField::Messages.bit()
                            | CreateMessageField::MaxTokens.bit();

                        let req = self.0;
                        let has_extra = self.1;
                        let mut seen: u32 = 0;
                        let mut unknown_key: Option<String> = None;

                        while let Some(field) =
                            map.next_key_seed(RequiredKeySeed(&mut unknown_key))?
                        {
                            match field {
                                Some(CreateMessageField::Model) => {
                                    mark_seen(&mut seen, CreateMessageField::Model)?;
                                    write_fresh_field(&mut req.model, map.next_value()?);
                                }
                                Some(CreateMessageField::Messages) => {
                                    mark_seen(&mut seen, CreateMessageField::Messages)?;
                                    write_fresh_field(&mut req.messages, map.next_value()?);
                                }
                                Some(CreateMessageField::MaxTokens) => {
                                    mark_seen(&mut seen, CreateMessageField::MaxTokens)?;
                                    req.max_tokens = map.next_value_seed(InlineU32Seed::<0>)?;
                                }
                                Some(optional) => {
                                    *has_extra = true;
                                    seen = finish_create_message_request_with_optional_fields(
                                        req, seen, optional, map,
                                    )?;
                                    break;
                                }
                                None => {
                                    *has_extra = true;
                                    insert_unknown_messages_field(
                                        &mut req.other,
                                        &mut unknown_key,
                                        &mut map,
                                    )?;
                                }
                            }
                        }

                        if seen & REQUIRED_MASK != REQUIRED_MASK {
                            return Err(missing_required_messages_field(seen));
                        }
                        Ok(())
                    }
                }

                let mut req = Self::wire_default();
                let mut has_extra = false;
                if let Err(err) =
                    deserializer.deserialize_map(CreateMessageRequestVisitor(&mut req, &mut has_extra))
                {
                    // Skip dropping untouched heap-free default slots when only required fields ran.
                    if !has_extra {
                        drop(std::mem::take(&mut req.model));
                        drop(std::mem::take(&mut req.messages));
                        std::mem::forget(req);
                    }
                    return Err(err);
                }
                Ok(req)
            }
        }
    };
}

create_message_optional_fields! {
    Metadata => metadata,
    ServiceTier => service_tier,
    StopSequences => stop_sequences,
    Stream => stream,
    System => system,
    Temperature => temperature,
    Thinking => thinking,
    ToolChoice => tool_choice,
    Tools => tools,
    TopK => top_k,
    TopP => top_p,
    Container => container,
    McpServers => mcp_servers,
    Thread => thread,
    Rid => rid,
    OutputConfig => output_config,
    OutputFormat => output_format,
}

#[cfg(feature = "axum")]
pub(crate) mod fast_json {
    use super::*;
    use crate::{
        decisions::fast_json::{mark, Cursor as DecCursor},
        kind_read::Strict,
        rerank::fast_json::unescape_json_str,
    };

    // `serde_json` caps nesting at 128 levels; subtract open containers around resumed values.
    pub(super) const ROOT_VALUE_DEPTH: usize = 127;
    const ARRAY_ELEM_DEPTH: usize = 126;
    const BLOCK_ELEM_DEPTH: usize = 124;
    pub(super) const MAX_RESUME_BYTES: usize = 2048;

    const COLD: u8 = 1;
    const GIVE_UP: u8 = 2;
    const NO_DEFER: u8 = 3;
    const DEFERRED: u8 = 4;

    #[derive(PartialEq, Eq)]
    enum DepthScan {
        Ok,
        TooDeep,
        TooBig,
    }

    macro_rules! de_wrap {
        ($($n:ident($t:ty, $f:expr);)*) => {$(
            struct $n($t); impl<'de> Deserialize<'de> for $n { fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> { $f(d).map(Self) } }
        )*};
    }
    de_wrap! {
        InputVal(Value, |d| de::DeserializeSeed::deserialize(InputValueSeed, d));
        OneBlock(InputContentBlock, crate::kind_read::one);
        StrictCc(Option<CacheControl>, |d| de::DeserializeSeed::deserialize(Strict(PhantomData), d));
    }

    #[inline(always)]
    fn swar_zero(v: u64) -> u64 {
        v.wrapping_sub(0x0101_0101_0101_0101) & !v & 0x8080_8080_8080_8080
    }

    #[inline(always)]
    pub(super) fn stream_one<'de, T: Deserialize<'de>>(slice: &'de str) -> Option<(T, usize)> {
        let mut stream = serde_json::Deserializer::from_str(slice).into_iter::<T>();
        Some((stream.next()?.ok()?, stream.byte_offset()))
    }

    #[inline(always)]
    fn push_input_message(m: &mut Vec<InputMessage>, msg: InputMessage) {
        if m.capacity() == 0 {
            write_fresh_field(m, Vec::with_capacity(4));
        }
        m.push(msg);
    }

    pub(super) struct Cursor<'a>(pub(super) &'a str, usize, u8);

    impl<'a> Cursor<'a> {
        #[inline(always)]
        fn skip_ws(&mut self) {
            if self.0.as_bytes().first().is_some_and(|&b| b <= b' ') {
                self.0 = self.0.trim_start_matches([' ', '\t', '\n', '\r']);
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
        pub(super) fn read_str_body(&mut self, rest: &'a str) -> Option<&'a str> {
            for (i, &b) in rest.as_bytes().iter().take(16).enumerate() {
                if b == b'"' {
                    let (s, tail) = rest.split_at(i);
                    self.0 = tail.strip_prefix('"')?;
                    return Some(s);
                }
                if b == b'\\' || b < 0x20 {
                    return None;
                }
            }
            (rest.len() > 16).then(|| self.read_str_long(rest, 16))?
        }

        #[inline(never)]
        fn read_str_long(&mut self, rest: &'a str, mut off: usize) -> Option<&'a str> {
            let bytes = rest.as_bytes();
            #[cfg(target_endian = "little")]
            for &c in bytes.get(off..)?.as_chunks::<8>().0 {
                let w = u64::from_le_bytes(c);
                let ctrl = w.wrapping_sub(0x2020_2020_2020_2020) & !w & 0x8080_8080_8080_8080;
                let m = ctrl
                    | swar_zero(w ^ 0x2222_2222_2222_2222)
                    | swar_zero(w ^ 0x5C5C_5C5C_5C5C_5C5C);
                if m != 0 {
                    off += (m.trailing_zeros() >> 3) as usize;
                    break;
                }
                off += 8;
            }
            for &b in bytes.get(off..)? {
                if b == b'"' {
                    let (s, tail) = rest.split_at(off);
                    self.0 = tail.strip_prefix('"')?;
                    return Some(s);
                }
                if b == b'\\' || b < 0x20 {
                    return None;
                }
                off += 1;
            }
            None
        }

        #[inline(always)]
        fn read_u32(&mut self) -> Option<u32> {
            let bytes = self.0.as_bytes();
            let &first = bytes.first().filter(|b| b.is_ascii_digit())?;
            let (mut val, mut i) = (u64::from(first - b'0'), 1usize);
            while first != b'0' && bytes.get(i).is_some_and(u8::is_ascii_digit) {
                val = val * 10 + u64::from(bytes[i] - b'0');
                i += (val <= u64::from(u32::MAX)).then_some(1)?;
            }
            (!bytes
                .get(i)
                .is_some_and(|&b| b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E')))
            .then_some(())?;
            self.0 = self.0.get(i..)?;
            u32::try_from(val).ok()
        }

        fn read_str_owned(&mut self) -> Option<String> {
            if let Some(s) = self.read_str_body(self.0.strip_prefix('"')?) {
                return Some(s.to_owned());
            }
            let (v, rest) = unescape_json_str(self.0)?;
            self.0 = rest;
            Some(v)
        }

        fn str_field(&mut self, seen: &mut u8, bit: u8, dst: &mut Option<String>) -> Option<()> {
            mark(seen, bit)
                .map(|()| *dst = self.read_str_owned())
                .filter(|()| dst.is_some())
        }

        fn lit<R>(&mut self, p: &str, v: R) -> Option<R> {
            self.0 = self.0.strip_prefix(p)?;
            Some(v)
        }

        fn read_obj(&mut self, mut f: impl FnMut(&mut Self, &'a str) -> Option<()>) -> Option<()> {
            loop {
                let rest = self.0.strip_prefix('"')?;
                let k = self.read_str_body(rest).or_else(|| self.cold())?;
                self.sep(b':')?;
                f(self, k)?;
                if !self.next_or_end(b'}')? {
                    return Some(());
                }
            }
        }

        fn read_seq<T>(&mut self, mut one: impl FnMut(&mut Self) -> Option<T>) -> Option<Vec<T>> {
            self.sep(b'[')?;
            if self.lit("]", ()).is_some() {
                return Some(Vec::new());
            }
            let a = one(self)?;
            if !self.next_or_end(b']')? {
                return Some(vec![a]);
            }
            let b = one(self)?;
            if !self.next_or_end(b']')? {
                return Some(vec![a, b]);
            }
            let mut v = Vec::with_capacity(4);
            v.extend([a, b]);
            loop {
                v.push(one(self)?);
                if !self.next_or_end(b']')? {
                    return Some(v);
                }
            }
        }

        fn cold<T>(&mut self) -> Option<T> {
            self.2 = COLD;
            None
        }

        fn opt_cc(&mut self, s: &mut u8, b: u8, d: usize) -> Option<Option<CacheControl>> {
            mark(s, b)?;
            self.lit(
                r#"{"type":"ephemeral"}"#,
                Some(CacheControl::Ephemeral { ttl: None }),
            )
            .or_else(|| self.lit("null", None))
            .or_else(|| {
                self.2 = NO_DEFER;
                self.resume(d, stream_one::<StrictCc>).map(|v| v.0)
            })
        }

        fn read_text(&mut self, mut text: Option<String>, d: usize) -> Option<TextBlock> {
            let (mut s, mut cache_control) = (u8::from(text.is_some()), None);
            self.read_obj(|c, k| match k {
                "text" => c.str_field(&mut s, 1, &mut text),
                "cache_control" => c.opt_cc(&mut s, 2, d).map(|v| cache_control = v),
                "citations" => {
                    mark(&mut s, 4).and_then(|()| c.lit("null", ()).or_else(|| c.cold()))
                }
                "type" => None,
                _ => c.cold(),
            })?;
            Some(TextBlock {
                text: text?,
                cache_control,
                citations: None,
            })
        }

        #[inline(always)]
        fn compact_text(&mut self, d: usize) -> Option<TextBlock> {
            self.0 = self.0.strip_prefix(r#"{"type":"text","text":"#)?;
            self.skip_ws();
            let text = self.read_str_owned()?;
            if self.lit("}", ()).is_none() && self.next_or_end(b'}')? {
                return self.read_text(Some(text), d);
            }
            Some(TextBlock {
                text,
                cache_control: None,
                citations: None,
            })
        }

        fn read_block_fast(&mut self) -> Option<InputContentBlock> {
            const CC: usize = BLOCK_ELEM_DEPTH - 1;
            use InputContentBlock as B;
            if self.0.starts_with(r#"{"type":"text","text":"#) {
                return self.compact_text(CC).map(B::Text);
            }
            let tag = self
                .0
                .strip_prefix(r#"{"type":""#)
                .and_then(|a| self.read_str_body(a))
                .filter(|t| matches!(*t, "text" | "tool_use" | "tool_result" | "thinking"))
                .or_else(|| self.cold())?;
            self.next_or_end(b'}')?.then_some(())?;
            match tag {
                "text" => self.read_text(None, CC).map(B::Text),
                "tool_use" => {
                    let (mut s, mut id, mut name, mut input, mut cc) = (0, None, None, None, None);
                    self.read_obj(|c, k| match k {
                        "id" => c.str_field(&mut s, 1, &mut id),
                        "name" => c.str_field(&mut s, 2, &mut name),
                        "input" => mark(&mut s, 4).and_then(|()| {
                            let mut d = DecCursor(c.0);
                            let ok = !matches!(c.0.as_bytes().get(..3), Some(b"{\"$" | b"{\"\\"));
                            input = ok.then(|| d.value(CC - 1).inspect(|_| c.0 = d.0)).flatten();
                            if input.is_none() {
                                c.2 = NO_DEFER;
                                input = Some(c.resume(CC, stream_one::<InputVal>)?.0);
                            }
                            Some(())
                        }),
                        "cache_control" => c.opt_cc(&mut s, 8, CC).map(|v| cc = v),
                        "type" => None,
                        _ => c.cold(),
                    })?;
                    Some(B::ToolUse(ToolUseBlock {
                        id: id?,
                        name: name?,
                        input: input?,
                        cache_control: cc,
                        caller: None,
                        toolset_name: None,
                    }))
                }
                "tool_result" => {
                    let (mut s, mut uid, mut body, mut e, mut cc) = (0, None, None, None, None);
                    use ToolResultContent as Tc;
                    use ToolResultContentBlock::Text as Tb;
                    self.read_obj(|c, k| match k {
                        "tool_use_id" => c.str_field(&mut s, 1, &mut uid),
                        "content" => mark(&mut s, 2).and_then(|()| {
                            body = match *c.0.as_bytes().first()? {
                                b'"' => Some(Tc::String(c.read_str_owned()?)),
                                b'n' => c.lit("null", None)?,
                                b'[' => {
                                    let p = c.0;
                                    let v = c.read_seq(|x| x.compact_text(CC - 2).map(Tb));
                                    Some(Tc::Blocks(v.or_else(|| {
                                        c.0 = p;
                                        c.cold()
                                    })?))
                                }
                                _ => return None,
                            };
                            Some(())
                        }),
                        "is_error" => mark(&mut s, 4).and_then(|()| c.opt_bool().map(|v| e = v)),
                        "cache_control" => c.opt_cc(&mut s, 8, CC).map(|v| cc = v),
                        "type" => None,
                        _ => c.cold(),
                    })?;
                    Some(B::ToolResult(ToolResultBlock {
                        tool_use_id: uid?,
                        content: body,
                        is_error: e,
                        cache_control: cc,
                        status: None,
                        toolset_name: None,
                    }))
                }
                "thinking" => {
                    let (mut s, mut thinking, mut sig) = (0, None, None);
                    self.read_obj(|c, k| match k {
                        "thinking" => c.str_field(&mut s, 1, &mut thinking),
                        "signature" => mark(&mut s, 2)
                            .and_then(|()| {
                                c.lit("null", String::new()).or_else(|| c.read_str_owned())
                            })
                            .map(|v| sig = Some(v)),
                        "type" => None,
                        _ => c.cold(),
                    })?;
                    Some(B::Thinking(ThinkingBlock {
                        thinking: thinking?,
                        signature: sig.unwrap_or_default(),
                    }))
                }
                _ => None,
            }
        }

        #[inline(never)]
        fn finish_blocks_msg(&mut self, role: Role, m: &mut Vec<InputMessage>) -> Option<()> {
            let first_msg = m.is_empty();
            let blocks = self.read_seq(|cur| {
                let start = cur.0;
                cur.2 = 0;
                cur.read_block_fast().or_else(|| {
                    (cur.2 == COLD).then_some(())?;
                    if first_msg && start.len() > MAX_RESUME_BYTES && start.len() >= cur.1 {
                        cur.2 = DEFERRED;
                        return None;
                    }
                    (cur.2, cur.0) = (NO_DEFER, start);
                    cur.resume(BLOCK_ELEM_DEPTH, stream_one::<OneBlock>)
                        .map(|o| o.0)
                })
            });
            let Some(blocks) = blocks.filter(|_| self.sep(b'}').is_some()) else {
                if self.2 != DEFERRED {
                    self.2 = GIVE_UP;
                }
                return None;
            };
            if m.capacity() == 0 {
                let c = 4 << (usize::from(self.0.len() >= 256) + usize::from(self.0.len() >= 4096));
                let cap = if self.0.starts_with(']') { 1 } else { c };
                write_fresh_field(m, Vec::with_capacity(cap));
            }
            let content = InputContent::Blocks(blocks);
            push_input_message(
                m,
                InputMessage {
                    role,
                    content,
                    output_config: None,
                    clear_at: None,
                },
            );
            Some(())
        }

        #[inline(always)]
        fn try_plain_input_message(&mut self, messages: &mut Vec<InputMessage>) -> Option<()> {
            let after = self.0.strip_prefix(r#"{"role":""#)?;
            let (role, rest) = match *after.as_bytes().first()? {
                b'u' => (Role::User, after.strip_prefix("user")?),
                b'a' => (Role::Assistant, after.strip_prefix("assistant")?),
                b's' => (Role::System, after.strip_prefix("system")?),
                _ => return None,
            };
            let quoted = rest.strip_prefix(r#"","content":"#)?;
            let Some(body) = quoted.strip_prefix('"') else {
                self.0 = quoted;
                return quoted
                    .starts_with('[')
                    .then(|| self.finish_blocks_msg(role, messages))?;
            };
            let s = if let Some(s) = self.read_str_body(body) {
                s.to_owned()
            } else {
                let (v, r) = unescape_json_str(quoted)?;
                self.0 = r;
                v
            };
            self.skip_ws();
            self.0 = self.0.strip_prefix('}')?;
            let content = InputContent::String(s);
            push_input_message(
                messages,
                InputMessage {
                    role,
                    content,
                    output_config: None,
                    clear_at: None,
                },
            );
            Some(())
        }

        #[inline(never)]
        pub(super) fn resume<R>(
            &mut self,
            limit: usize,
            read: impl FnOnce(&'a str) -> Option<(R, usize)>,
        ) -> Option<R> {
            let defer = std::mem::take(&mut self.2) != NO_DEFER;
            let (start, bytes) = (self.0, self.0.as_bytes());
            let big = bytes.len() > MAX_RESUME_BYTES;
            let obj = matches!(bytes.first(), Some(b'[' | b'{'));
            if defer && big && bytes.len() >= self.1 {
                let scan = if obj && limit == ROOT_VALUE_DEPTH {
                    exceeds_depth(bytes, limit, true)
                } else {
                    DepthScan::TooBig
                };
                if scan == DepthScan::TooBig {
                    self.2 = DEFERRED;
                }
                (scan == DepthScan::Ok).then_some(())?;
            } else if obj && big && exceeds_depth(bytes, limit, false) != DepthScan::Ok {
                return None;
            }
            let _guard = crate::kind_read::enter_direct::<CreateMessageRequest>();
            let (val, offset) = read(start)?;
            let slice = bytes.get(..offset)?;
            (!(obj && !big && offset >= limit * 2)
                || exceeds_depth(slice, limit, false) == DepthScan::Ok)
                .then_some(())?;
            self.0 = start.get(offset..)?;
            Some(val)
        }

        pub(super) fn opt_bool(&mut self) -> Option<Option<bool>> {
            let (n, val) = match self.0.as_bytes() {
                [b't', b'r', b'u', b'e', ..] => (4, Some(true)),
                [b'f', b'a', b'l', b's', b'e', ..] => (5, Some(false)),
                [b'n', b'u', b'l', b'l', ..] => (4, None),
                _ => return None,
            };
            self.0 = self.0.get(n..)?;
            Some(val)
        }
    }

    #[inline(never)]
    fn exceeds_depth(slice: &[u8], limit: usize, bound: bool) -> DepthScan {
        let opens = |s: &[u8]| s.iter().map(|&b| u8::from((b | 0x20) == b'{')).sum::<u8>() as usize;
        let ok = |m: u8, &b: &u8| m.max((b | 0x20).wrapping_sub(0x2B));
        let q = |s: &[u8]| s.iter().fold(0u8, ok) <= 0x4F;
        let (chunks, rem) = slice.as_chunks::<224>();
        if !bound
            && slice.len() <= MAX_RESUME_BYTES
            && chunks.iter().map(|c| opens(c)).sum::<usize>() + opens(rem) < limit
        {
            return DepthScan::Ok;
        }
        let end = [slice.len(), MAX_RESUME_BYTES + 1][usize::from(bound)].min(slice.len());
        let (mut depth, mut i) = (0usize, 0usize);
        while let Some(&b) = slice.get(i) {
            if bound && i > MAX_RESUME_BYTES {
                return DepthScan::TooBig;
            }
            i += 1;
            match b {
                b'"' => loop {
                    let s = slice.get(i..end).unwrap_or(&[]);
                    if s.len() >= 512 && q(&s[..16]) {
                        let c = s.as_chunks::<512>().0;
                        i += c.iter().take_while(|b| q(*b)).count() * 512;
                    }
                    #[cfg(target_endian = "little")]
                    for &c in slice.get(i..end).unwrap_or(&[]).as_chunks::<8>().0 {
                        let w = u64::from_le_bytes(c);
                        let m = swar_zero(w ^ 0x2222_2222_2222_2222)
                            | swar_zero(w ^ 0x5C5C_5C5C_5C5C_5C5C);
                        if m != 0 {
                            i += (m.trailing_zeros() >> 3) as usize;
                            break;
                        }
                        i += 8;
                    }
                    if bound && i > MAX_RESUME_BYTES {
                        return DepthScan::TooBig;
                    }
                    let Some(&c) = slice.get(i) else {
                        return DepthScan::Ok;
                    };
                    i += 1 + usize::from(c == b'\\');
                    if c == b'"' {
                        break;
                    }
                },
                b'{' | b'[' if depth + 1 >= limit => return DepthScan::TooDeep,
                b'{' | b'[' => depth += 1,
                b'}' | b']' if depth <= 1 => return DepthScan::Ok,
                b'}' | b']' => depth -= 1,
                _ => {}
            }
        }
        DepthScan::Ok
    }

    #[inline(never)]
    pub(crate) fn try_deserialize(text: &str, req: &mut CreateMessageRequest) -> Option<bool> {
        use std::borrow::Cow;
        const REQUIRED: u32 = CreateMessageField::Model.bit()
            | CreateMessageField::Messages.bit()
            | CreateMessageField::MaxTokens.bit();

        let (mut cur, mut seen, mut model_slice) = (Cursor(text, text.len() / 2, 0), 0u32, None);
        let mark = |seen: &mut u32, f: CreateMessageField| {
            (*seen & f.bit() == 0).then(|| *seen |= f.bit())
        };
        let parsed = (|| -> Option<()> {
            cur.sep(b'{')?;
            loop {
                let key = if let Some(a) = cur.0.strip_prefix(r#""model":"#) {
                    cur.0 = a;
                    Cow::Borrowed("model")
                } else if let Some(a) = cur.0.strip_prefix(r#""max_tokens":"#) {
                    cur.0 = a;
                    Cow::Borrowed("max_tokens")
                } else if let Some(a) = cur.0.strip_prefix(r#""messages":"#) {
                    cur.0 = a;
                    Cow::Borrowed("messages")
                } else {
                    let ks = cur.0;
                    let k = match cur.read_str_body(ks.strip_prefix('"')?) {
                        Some(s) => Cow::Borrowed(s),
                        None => Cow::Owned(cur.resume(ROOT_VALUE_DEPTH, stream_one)?),
                    };
                    cur.sep(b':')?;
                    k
                };
                cur.skip_ws();
                match key.as_ref() {
                    "model" => {
                        mark(&mut seen, CreateMessageField::Model)?;
                        if let Some(s) = cur.0.strip_prefix('"').and_then(|b| cur.read_str_body(b))
                        {
                            model_slice = Some(s);
                        } else {
                            let m = cur.resume(ROOT_VALUE_DEPTH, stream_one)?;
                            write_fresh_field(&mut req.model, m);
                        }
                    }
                    "max_tokens" => {
                        mark(&mut seen, CreateMessageField::MaxTokens)?;
                        req.max_tokens = cur.read_u32()?;
                    }
                    "messages" => {
                        mark(&mut seen, CreateMessageField::Messages)?;
                        let list_start = cur.0;
                        cur.sep(b'[')?;
                        if let Some(rest) = cur.0.strip_prefix(']') {
                            cur.0 = rest;
                        } else {
                            loop {
                                let elem = cur.0;
                                if cur.try_plain_input_message(&mut req.messages).is_none() {
                                    if matches!(cur.2, GIVE_UP | DEFERRED) {
                                        return None;
                                    }
                                    if req.messages.is_empty() {
                                        cur.0 = list_start;
                                        let msgs = cur.resume(ROOT_VALUE_DEPTH, stream_one)?;
                                        write_fresh_field(&mut req.messages, msgs);
                                        break;
                                    }
                                    cur.0 = elem;
                                    let msg = cur.resume(ARRAY_ELEM_DEPTH, stream_one)?;
                                    push_input_message(&mut req.messages, msg);
                                }
                                if !cur.next_or_end(b']')? {
                                    break;
                                }
                            }
                        }
                    }
                    other => {
                        if let Some(f) = CreateMessageField::from_str_optional(other) {
                            mark(&mut seen, f)?;
                            req.read_fast_optional(f, &mut cur)?;
                        } else {
                            let v = cur.resume(ROOT_VALUE_DEPTH, stream_one)?;
                            req.other.insert(key.into_owned(), v);
                        }
                    }
                }
                if !cur.next_or_end(b'}')? {
                    break;
                }
            }
            cur.skip_ws();
            (cur.0.is_empty() && (seen & REQUIRED) == REQUIRED).then_some(())?;
            if let Some(m) = model_slice {
                write_fresh_field(&mut req.model, m.to_owned());
            }
            Some(())
        })();
        parsed
            .map(|()| true)
            .or_else(|| (cur.2 == DEFERRED).then_some(false))
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn cursor_resume_rejects_oversized_over_depth_before_calling_reader() {
            let tail = format!(
                "{}\"{}\"{}}}",
                "[".repeat(ROOT_VALUE_DEPTH),
                "x".repeat(MAX_RESUME_BYTES + 256),
                "]".repeat(ROOT_VALUE_DEPTH),
            );
            assert!(tail.len() > MAX_RESUME_BYTES);
            for (state, half) in [(0, tail.len() + 1), (NO_DEFER, tail.len() / 2)] {
                let mut cur = Cursor(&tail, half, state);
                let res: Option<()> = cur.resume(ROOT_VALUE_DEPTH, |_| {
                    panic!("reader must not run when oversized container exceeds depth");
                });
                assert!(res.is_none());
                assert_ne!(cur.2, DEFERRED);
            }
        }

        #[test]
        fn bounded_depth_probe_stops_inside_large_quoted_string() {
            let big_img = format!(
                r#"{{"type":"image","source":{{"type":"base64","media_type":"image/png","data":"{}"}}}}"#,
                "A".repeat(MAX_RESUME_BYTES * 8),
            );
            assert!(exceeds_depth(big_img.as_bytes(), BLOCK_ELEM_DEPTH, true) == DepthScan::TooBig);
            assert!(exceeds_depth(big_img.as_bytes(), BLOCK_ELEM_DEPTH, false) == DepthScan::Ok);
        }
    }
}

struct InlineU32Seed<const SLOT: u8>;

impl<'de, const SLOT: u8> de::DeserializeSeed<'de> for InlineU32Seed<SLOT> {
    type Value = u32;

    #[inline(always)]
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<u32, D::Error> {
        d.deserialize_u32(self)
    }
}

impl<const SLOT: u8> Visitor<'_> for InlineU32Seed<SLOT> {
    type Value = u32;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("u32")
    }

    #[inline(always)]
    fn visit_u32<E: de::Error>(self, v: u32) -> Result<u32, E> {
        Ok(v)
    }

    #[inline(always)]
    fn visit_u64<E: de::Error>(self, v: u64) -> Result<u32, E> {
        u32::try_from(v).map_err(|_| de::Error::invalid_value(de::Unexpected::Unsigned(v), &self))
    }

    #[inline]
    fn visit_i64<E: de::Error>(self, v: i64) -> Result<u32, E> {
        u32::try_from(v).map_err(|_| de::Error::invalid_value(de::Unexpected::Signed(v), &self))
    }
}

#[cold]
#[inline(never)]
fn store_unknown_messages_key(slot: &mut Option<String>, key: &str) {
    *slot = Some(key.to_owned());
}

#[inline(never)]
fn lookup_optional_or_store_unknown(
    slot: &mut Option<String>,
    key: &str,
) -> Option<CreateMessageField> {
    if let Some(field) = CreateMessageField::from_str_optional(key) {
        return Some(field);
    }
    *slot = Some(key.to_owned());
    None
}

struct RequiredKeySeed<'a>(&'a mut Option<String>);

impl<'de> de::DeserializeSeed<'de> for RequiredKeySeed<'_> {
    type Value = Option<CreateMessageField>;

    #[inline(always)]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_str(self)
    }
}

impl<'de> Visitor<'de> for RequiredKeySeed<'_> {
    type Value = Option<CreateMessageField>;

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("field identifier")
    }

    #[inline(always)]
    fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
        match value {
            "model" => Ok(Some(CreateMessageField::Model)),
            "messages" => Ok(Some(CreateMessageField::Messages)),
            "max_tokens" => Ok(Some(CreateMessageField::MaxTokens)),
            other => Ok(lookup_optional_or_store_unknown(self.0, other)),
        }
    }

    #[inline(always)]
    fn visit_borrowed_str<E: de::Error>(self, value: &'de str) -> Result<Self::Value, E> {
        self.visit_str(value)
    }

    fn visit_string<E: de::Error>(self, value: String) -> Result<Self::Value, E> {
        if let Some(field) = CreateMessageField::from_str(&value) {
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

struct OptionalKeySeed<'a>(&'a mut Option<String>);

impl<'de> de::DeserializeSeed<'de> for OptionalKeySeed<'_> {
    type Value = Option<CreateMessageField>;

    #[inline(always)]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_str(self)
    }
}

impl<'de> Visitor<'de> for OptionalKeySeed<'_> {
    type Value = Option<CreateMessageField>;

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("field identifier")
    }

    #[inline(always)]
    fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
        if let Some(field) = CreateMessageField::from_str(value) {
            return Ok(Some(field));
        }
        store_unknown_messages_key(self.0, value);
        Ok(None)
    }

    #[inline(always)]
    fn visit_borrowed_str<E: de::Error>(self, value: &'de str) -> Result<Self::Value, E> {
        self.visit_str(value)
    }

    fn visit_string<E: de::Error>(self, value: String) -> Result<Self::Value, E> {
        if let Some(field) = CreateMessageField::from_str(&value) {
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
fn insert_unknown_messages_field<'de, A: de::MapAccess<'de>>(
    other: &mut Map<String, Value>,
    unknown_key: &mut Option<String>,
    map: &mut A,
) -> Result<(), A::Error> {
    let key = unknown_key.take().unwrap_or_default();
    let value = map.next_value()?;
    other.insert(key, value);
    Ok(())
}

impl Normalizable for CreateMessageRequest {
    // Use default no-op implementation
}

common::impl_lazy_validate! {
    CreateMessageRequest,
    schema = validate_message_request,
    fields = [
        (non_empty model, "model", "model field is required and cannot be empty"),
        (non_empty messages, "messages", "messages array is required and cannot be empty"),
    ]
}

/// The `thread` of a Messages request: the first turn of a thread, or the
/// next turn of the one whose last answer is `previous_message_id`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum MessageThread {
    Create,
    Continue { previous_message_id: String },
}

/// The betas a Messages request names in its `anthropic-beta` header, read
/// once per request. The public API names a beta in its dated form,
/// `name-YYYY-MM-DD`; the header may repeat, and each value may list several
/// betas, comma separated. The set keeps the two betas the request rules
/// ([`validate_with_betas`]) read, as flags filled in one pass over the
/// values (no allocation per request); the request's raw headers reach the
/// backend unchanged, dates and all, and another name is asked of the raw
/// values through [`MessagesBetas::values_name`]. A token without the dated
/// suffix names no beta, and a longer name that begins with a known one is
/// another beta, not that one.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MessagesBetas {
    /// `interleaved-thinking` is named.
    interleaved_thinking: bool,
    /// `message-threads` is named.
    message_threads: bool,
}

impl MessagesBetas {
    /// The beta under which `thinking.budget_tokens` may reach `max_tokens`.
    pub const INTERLEAVED_THINKING: &'static str = "interleaved-thinking";
    /// The beta a `thread` field needs.
    pub const MESSAGE_THREADS: &'static str = "message-threads";

    /// The set named by the header's values, each a comma-separated list.
    pub fn from_header_values<'a>(values: impl IntoIterator<Item = &'a str>) -> Self {
        let mut betas = Self::default();
        for name in dated_beta_names(values) {
            match name {
                Self::INTERLEAVED_THINKING => betas.interleaved_thinking = true,
                Self::MESSAGE_THREADS => betas.message_threads = true,
                _ => {}
            }
        }
        betas
    }

    /// Whether the header's values name `name` in its dated form: the
    /// reading for a name the set does not keep.
    pub fn values_name<'a>(values: impl IntoIterator<Item = &'a str>, name: &str) -> bool {
        dated_beta_names(values).any(|named| named == name)
    }

    /// Whether the interleaved-thinking beta is named.
    pub fn interleaved_thinking(self) -> bool {
        self.interleaved_thinking
    }

    /// Whether the message-threads beta is named.
    pub fn message_threads(self) -> bool {
        self.message_threads
    }
}

/// `-YYYY-MM-DD`, the suffix a public beta's name ends with.
const DATED_SUFFIX_LEN: usize = 11;

/// The names of the dated betas in `values`, in their order.
fn dated_beta_names<'a>(
    values: impl IntoIterator<Item = &'a str>,
) -> impl Iterator<Item = &'a str> {
    values
        .into_iter()
        .flat_map(|value| value.split(','))
        .filter_map(|token| dated_beta_name(token.trim()))
}

/// `token` as `name-YYYY-MM-DD`: its name, or `None` when the token does not
/// end with the dated suffix (the shape alone, not the calendar).
fn dated_beta_name(token: &str) -> Option<&str> {
    let bytes = token.as_bytes();
    let at = bytes.len().checked_sub(DATED_SUFFIX_LEN)?;
    let dated = bytes[at..].iter().enumerate().all(|(i, b)| {
        if i == 0 || i == 5 || i == 8 {
            *b == b'-'
        } else {
            b.is_ascii_digit()
        }
    });
    (dated && at > 0 && token.is_char_boundary(at)).then(|| &token[..at])
}

/// `output_config`: `effort` is read as a Chat `reasoning_effort` is (a
/// string, or a number as its text; another type is refused); `format` is
/// the JSON schema the answer's text must fit; the other keys (beta fields)
/// ride through.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct OutputConfig {
    #[serde(default, deserialize_with = "deserialize_reasoning_effort")]
    #[schemars(extend("type" = ["string", "number", "null"]))]
    pub effort: Option<String>,
    pub format: Option<OutputFormat>,
    #[serde(flatten)]
    pub other: Map<String, Value>,
}

/// The format a Messages answer's text must fit: a JSON schema, the one
/// `type` the public API names (`output_config.format`). Another `type` is
/// refused as an unknown variant; that the schema is an object is checked
/// with the request's other rules (the crate's `messages_validation`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum OutputFormat {
    /// `{"type": "json_schema", "schema": {...}}`.
    JsonSchema {
        /// The JSON schema of the format.
        schema: Value,
    },
}

impl OutputFormat {
    /// The JSON schema the format names.
    pub fn schema(&self) -> &Value {
        match self {
            Self::JsonSchema { schema } => schema,
        }
    }
}

/// The thinking preference a prompt is rendered with: the `thinking` block,
/// else the provider profile's reading of the effort (see
/// [`crate::chat::ChatCompletionRequest::template_thinking`]).
fn template_thinking_for(
    provider: ProviderProfile,
    thinking: Option<bool>,
    effort: Option<&str>,
) -> Option<bool> {
    thinking.or_else(|| provider.thinking_from_reasoning_effort(effort))
}

impl CreateMessageRequest {
    /// Check if the request is for streaming
    pub fn is_stream(&self) -> bool {
        self.stream.unwrap_or(false)
    }

    /// The public API's request rules this request breaks, as the extractor
    /// states them, or `None`: the field rules and the crate's own
    /// (`messages_validation`), applied again to a conversation the gateway
    /// rebuilt from a message thread's stored turns.
    pub fn contract_violation(&self) -> Option<String> {
        Validate::validate(self)
            .err()
            .map(|errors| errors.to_string())
    }

    /// Get the model name
    pub fn get_model(&self) -> &str {
        &self.model
    }

    /// Check if the request contains any `mcp_toolset` tool entries.
    pub fn has_mcp_toolset(&self) -> bool {
        self.tools
            .as_ref()
            .is_some_and(|tools| tools.iter().any(|t| matches!(t, Tool::McpToolset(_))))
    }

    /// Return MCP server configs if present and non-empty.
    pub fn mcp_server_configs(&self) -> Option<&[McpServerConfig]> {
        self.mcp_servers
            .as_deref()
            .filter(|servers| !servers.is_empty())
    }

    /// Whether the request's final message is an assistant prefill the
    /// response continues (see [`continues_final_assistant`]).
    pub fn continues_final_assistant(&self) -> bool {
        continues_final_assistant(&self.messages)
    }

    /// `output_config.effort`, the request's `reasoning_effort`
    /// ([`Self::template_reasoning_effort_for`] is the one the template renders).
    pub fn reasoning_effort(&self) -> Option<&str> {
        self.output_config.as_ref()?.effort.as_deref()
    }

    /// The `reasoning_effort` the prompt is rendered with: the effort as the
    /// model's provider profile hands it to the template
    /// ([`ProviderProfile::template_reasoning_effort`]), given the thinking
    /// preference the prompt renders with ([`Self::template_thinking_for`]).
    pub fn template_reasoning_effort_for(&self, provider: ProviderProfile) -> Option<&str> {
        provider.template_reasoning_effort(
            self.reasoning_effort(),
            self.template_thinking_for(provider),
        )
    }

    /// The thinking preference the `thinking` block states, none without one.
    pub fn thinking_toggle(&self) -> Option<bool> {
        self.thinking.as_ref().map(ThinkingConfig::enabled)
    }

    /// The `thinking.display` the `thinking` block states, none without one;
    /// [`ThinkingDisplay::returns_text`] says what it decides.
    pub fn thinking_display(&self) -> Option<ThinkingDisplay> {
        self.thinking.as_ref().and_then(ThinkingConfig::display)
    }

    /// The thinking preference the prompt is rendered with.
    pub fn template_thinking(&self) -> Option<bool> {
        self.template_thinking_for(ProviderProfile::for_model(&self.model))
    }

    /// [`Self::template_thinking`] with the model's provider profile the caller
    /// derived already (the gateway's preparation derives it once per request).
    pub fn template_thinking_for(&self, provider: ProviderProfile) -> Option<bool> {
        template_thinking_for(provider, self.thinking_toggle(), self.reasoning_effort())
    }

    /// The JSON schema the answer's text must fit: `output_config.format`'s,
    /// else the one under the field's earlier top-level name, `output_format`;
    /// none when neither is sent (or either is `null`).
    pub fn output_schema(&self) -> Option<&Value> {
        self.output_config
            .as_ref()
            .and_then(|config| config.format.as_ref())
            .or(self.output_format.as_deref())
            .map(OutputFormat::schema)
    }

    /// Whether the request's `tool_choice` turns parallel tool use off.
    pub fn disables_parallel_tool_use(&self) -> bool {
        self.tool_choice
            .as_ref()
            .is_some_and(ToolChoice::disables_parallel_tool_use)
    }

    /// The request's custom tools as chat tools, the shape the templates and
    /// the parsers read (see [`chat_tools`]).
    pub fn chat_tools(&self) -> Vec<common::Tool> {
        self.tools.as_deref().map(chat_tools).unwrap_or_default()
    }

    /// The tool calls the history already holds, across the assistant
    /// messages: the index the next call continues from.
    pub fn history_tool_calls_count(&self) -> usize {
        self.messages
            .iter()
            .filter(|message| message.role == Role::Assistant)
            .flat_map(|message| match &message.content {
                InputContent::Blocks(blocks) => blocks.as_slice(),
                InputContent::String(_) => &[],
            })
            .filter(|block| matches!(block, InputContentBlock::ToolUse(_)))
            .count()
    }
}

impl GenerationRequest for CreateMessageRequest {
    fn second_send(&self) -> common::SecondSend {
        crate::second_send::judged(self)
    }

    fn cache_partition(&self) -> CachePartition<'_> {
        CachePartition {
            cache_salt: self.other.get("cache_salt").and_then(Value::as_str),
            extra_key: self.other.get("extra_key").and_then(Value::as_str),
            lora_path: self.other.get("lora_path").and_then(Value::as_str),
        }
    }

    fn rid(&self) -> Option<&str> {
        self.rid.as_deref()
    }

    fn max_output_tokens(&self) -> Option<u32> {
        Some(self.max_tokens)
    }

    fn is_stream(&self) -> bool {
        self.stream.unwrap_or(false)
    }

    fn get_model(&self) -> Option<&str> {
        Some(&self.model)
    }

    fn extract_text_for_routing(&self) -> String {
        joined_text(self.system.as_ref(), &self.messages, |_, _| {})
    }

    fn routing_text(&self) -> String {
        marked_routing_text(self.system.as_ref(), &self.messages)
    }
}

/// Non-text media or file block in a Messages request that receives a marker
/// in [`GenerationRequest::routing_text`].
enum MarkedBlock<'a> {
    Image(&'a ImageBlock),
    Document(&'a DocumentBlock),
    ContainerUpload(&'a ContainerUploadParam),
    WebFetchDocument(&'a Value),
}

/// Walks the system prompt and messages in order, joining non-empty text pieces
/// with one space and handing each media or file block to `other` at its place.
fn joined_text(
    system: Option<&SystemContent>,
    messages: &[InputMessage],
    mut other: impl FnMut(&mut String, MarkedBlock<'_>),
) -> String {
    fn join(buffer: &mut String, text: &str) {
        if !text.is_empty() {
            if !buffer.is_empty() {
                buffer.push(' ');
            }
            buffer.push_str(text);
        }
    }

    let mut buffer = String::new();

    if let Some(system) = system {
        match system {
            SystemContent::String(s) => join(&mut buffer, s),
            SystemContent::Blocks(blocks) => {
                for block in blocks {
                    let SystemContentBlock::Text(text_block) = block;
                    join(&mut buffer, &text_block.text);
                }
            }
        }
    }

    for msg in messages {
        match &msg.content {
            InputContent::String(s) => join(&mut buffer, s),
            InputContent::Blocks(blocks) => {
                for block in blocks {
                    match block {
                        InputContentBlock::Text(text_block) => {
                            join(&mut buffer, &text_block.text);
                        }
                        InputContentBlock::Image(image) => {
                            other(&mut buffer, MarkedBlock::Image(image));
                        }
                        InputContentBlock::Document(doc) => {
                            other(&mut buffer, MarkedBlock::Document(doc));
                        }
                        InputContentBlock::ContainerUpload(upload) => {
                            other(&mut buffer, MarkedBlock::ContainerUpload(upload));
                        }
                        InputContentBlock::ToolResult(ToolResultBlock { content, .. })
                        | InputContentBlock::McpToolResult(McpToolResultBlock {
                            content, ..
                        }) => {
                            if let Some(ToolResultContent::Blocks(nested)) = content {
                                for item in nested {
                                    match item {
                                        ToolResultContentBlock::Image(image) => {
                                            other(&mut buffer, MarkedBlock::Image(image));
                                        }
                                        ToolResultContentBlock::Document(doc) => {
                                            other(&mut buffer, MarkedBlock::Document(doc));
                                        }
                                        ToolResultContentBlock::Text(_)
                                        | ToolResultContentBlock::SearchResult(_)
                                        | ToolResultContentBlock::ToolReference(_)
                                        | ToolResultContentBlock::BrowserState(_) => {}
                                    }
                                }
                            }
                        }
                        InputContentBlock::WebFetchToolResult(result) => {
                            if let Some(doc) = result.content.get("content").filter(|v| {
                                v.get("type").and_then(Value::as_str) == Some("document")
                            }) {
                                other(&mut buffer, MarkedBlock::WebFetchDocument(doc));
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    buffer
}

fn marked_routing_text(system: Option<&SystemContent>, messages: &[InputMessage]) -> String {
    let mut markers = 0;
    joined_text(system, messages, |buffer, block| {
        if markers < PART_MARKERS_A_REQUEST {
            markers += 1;
            push_block_marker(buffer, block);
        }
    })
}

#[cold]
fn push_block_marker(buffer: &mut String, block: MarkedBlock<'_>) {
    let mut budget = PART_DIGEST_BYTES;
    let digest = match block {
        MarkedBlock::Image(image) => fold_image_block(FNV_OFFSET, image, &mut budget),
        MarkedBlock::Document(doc) => fold_document_block(FNV_OFFSET, doc, &mut budget),
        MarkedBlock::ContainerUpload(upload) => {
            fold_container_upload(FNV_OFFSET, upload, &mut budget)
        }
        MarkedBlock::WebFetchDocument(doc) => {
            fold_value(fnv1a(FNV_OFFSET, b"web_fetch_doc"), doc, &mut budget)
        }
    };
    push_marker(buffer, digest);
}

fn fold_image_block(state: u64, image: &ImageBlock, budget: &mut usize) -> u64 {
    match &image.source {
        ImageSource::Base64 { media_type, data } => {
            let state = fnv1a(state, b"image_base64");
            let cap = (*budget / 8).min(64);
            let state = fold_capped(state, media_type, budget, cap);
            fold_sampled(state, data, budget)
        }
        ImageSource::Url { url } => fold_sampled(fnv1a(state, b"image_url"), url, budget),
        ImageSource::File { file_id } => fold_sampled(fnv1a(state, b"image_file"), file_id, budget),
    }
}

fn fold_container_upload(state: u64, upload: &ContainerUploadParam, budget: &mut usize) -> u64 {
    fold_sampled(fnv1a(state, b"container_upload"), &upload.file_id, budget)
}

fn fold_document_block(state: u64, doc: &DocumentBlock, budget: &mut usize) -> u64 {
    let mut state = fnv1a(state, b"document");
    let meta_cap = (*budget / 8).min(64);
    if let Some(title) = &doc.title {
        state = fold_capped(fnv1a(state, b"title"), title, budget, meta_cap);
    }
    if let Some(context) = &doc.context {
        state = fold_capped(fnv1a(state, b"context"), context, budget, meta_cap);
    }
    match &doc.source {
        DocumentSource::Base64 { media_type, data } => {
            let state = fnv1a(state, b"doc_base64");
            let cap = (*budget / 8).min(64);
            let state = fold_capped(state, media_type, budget, cap);
            fold_sampled(state, data, budget)
        }
        DocumentSource::Text { data, .. } => fold_sampled(fnv1a(state, b"doc_text"), data, budget),
        DocumentSource::Url { url } => fold_sampled(fnv1a(state, b"doc_url"), url, budget),
        DocumentSource::File { file_id } => {
            fold_sampled(fnv1a(state, b"doc_file"), file_id, budget)
        }
        DocumentSource::Content { content } => {
            let state = fnv1a(state, b"doc_content");
            match content {
                DocumentContent::String(text) => fold_sampled(fnv1a(state, &[0]), text, budget),
                DocumentContent::Blocks(blocks) => {
                    // Reserve at least 16 bytes per sampled block (8 for node/recursion overhead, 8
                    // for payload) so high block counts never starve block content to zero bytes.
                    const MIN_BLOCK_BUDGET: usize = 16;
                    let length = u64::try_from(blocks.len()).unwrap_or(u64::MAX);
                    let mut state = fnv1a(fnv1a(state, &[1]), &length.to_le_bytes());
                    let max_slots = *budget / MIN_BLOCK_BUDGET;
                    if blocks.is_empty() || max_slots == 0 {
                        return state;
                    }
                    let count = blocks.len().min(max_slots);
                    let share = *budget / count;
                    let mut left = *budget - share * count;
                    let (last, steps) = (blocks.len() - 1, count.max(2) - 1);
                    for slot in 0..count {
                        let idx = if count == blocks.len() {
                            slot
                        } else {
                            last / steps * slot + last % steps * slot / steps
                        };
                        let Some(block) = blocks.get(idx) else {
                            continue;
                        };
                        let mut own = share - 8;
                        state = match block {
                            InputContentBlock::Text(text) => {
                                fold_sampled(fnv1a(state, &[0]), &text.text, &mut own)
                            }
                            InputContentBlock::Image(image) => {
                                fold_image_block(fnv1a(state, &[1]), image, &mut own)
                            }
                            InputContentBlock::Document(nested) => {
                                fold_document_block(fnv1a(state, &[2]), nested, &mut own)
                            }
                            InputContentBlock::ContainerUpload(upload) => {
                                fold_container_upload(fnv1a(state, &[3]), upload, &mut own)
                            }
                            _ => fnv1a(state, &[4]),
                        };
                        left += own;
                    }
                    *budget = left;
                    state
                }
            }
        }
    }
}

impl Tool {
    fn matches_tool_choice_name(&self, name: &str) -> bool {
        match self {
            Self::Custom(tool) => tool.name == name,
            Self::ToolSearch(tool) => tool.name == name,
            Self::Bash(tool) => tool.name == name,
            Self::TextEditor(tool) => tool.name == name,
            Self::WebSearch(tool) => tool.name == name,
            // The provider resolves toolset member names from its own catalog.
            Self::BuiltinToolset(_) => true,
            Self::McpToolset(toolset) => {
                let default_enabled = toolset
                    .default_config
                    .as_ref()
                    .and_then(|config| config.enabled)
                    .unwrap_or(true);

                toolset
                    .configs
                    .as_ref()
                    .and_then(|configs| configs.get(name))
                    .and_then(|config| config.enabled)
                    .unwrap_or(default_enabled)
            }
        }
    }
}
/// Resolve tool changes for this turn without rewriting the provider's replay history.
/// Return None when the original tools can be used unchanged.
pub fn resolve_inline_tools(
    messages: &[InputMessage],
    tools: &[Tool],
) -> Result<Option<Vec<Tool>>, validator::ValidationError> {
    use crate::messages_validation::{tool_name, validate_single_tool};

    #[derive(Hash, PartialEq, Eq)]
    enum Key {
        Named(String),
        Server(String),
        Builtin(usize),
    }
    fn key(tool: &Tool, index: usize) -> Key {
        match tool {
            Tool::McpToolset(set) => Key::Server(set.mcp_server_name.clone()),
            _ => tool_name(tool).map_or(Key::Builtin(index), |name| Key::Named(name.to_owned())),
        }
    }

    // Retain inactive definitions for later references and preserve prompt order.
    let mut catalog: Option<indexmap::IndexMap<Key, (Tool, bool)>> = None;
    let mut changed = false;
    // A past temporary definition can satisfy references within its own turn.
    // Only its name is needed, never its schema or caller permissions.
    let mut temporary = HashSet::new();
    let last_user = messages.iter().rposition(|m| m.role == Role::User);
    for (index, message) in messages.iter().enumerate() {
        if message.role == Role::User {
            temporary.clear();
        }
        let InputContent::Blocks(blocks) = &message.content else {
            continue;
        };
        let expired = message.expired(index, last_user);
        for (position, block) in blocks.iter().enumerate() {
            let (change, enabled) = match block {
                InputContentBlock::ToolAddition(change) => (change, true),
                InputContentBlock::ToolRemoval(change) => (change, false),
                _ => continue,
            };
            let malformed = || {
                invalid(
                    "invalid_tool_change",
                    format!("messages.{index}.content.{position}: invalid or undeclared tool"),
                )
            };
            let tool = change.get("tool").ok_or_else(malformed)?;
            let field = |key: &str| {
                tool.get(key)
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(malformed)
            };
            let (id, definition, member) = match field("type")? {
                "tool_definition" if enabled => {
                    let definition =
                        Tool::deserialize(tool.get("definition").ok_or_else(malformed)?)
                            .map_err(|_| malformed())?;
                    validate_single_tool(
                        format_args!("messages.{index}.content.{position}.tool.definition"),
                        &definition,
                    )?;
                    if matches!(&definition, Tool::McpToolset(set) if set.toolset_type != "mcp_toolset")
                    {
                        return Err(malformed());
                    }
                    let id = key(
                        &definition,
                        catalog
                            .as_ref()
                            .map_or(tools.len(), indexmap::IndexMap::len),
                    );
                    if matches!(&id, Key::Named(name) | Key::Server(name) if name.is_empty()) {
                        return Err(malformed());
                    }
                    if expired {
                        temporary.insert(id);
                        continue;
                    }
                    (id, Some(definition), None)
                }
                "tool_reference" => (Key::Named(field("name")?.to_owned()), None, None),
                "mcp_toolset_reference" => {
                    (Key::Server(field("server_name")?.to_owned()), None, None)
                }
                "mcp_tool_reference" => (
                    Key::Server(field("server_name")?.to_owned()),
                    None,
                    Some(field("name")?),
                ),
                _ => return Err(malformed()),
            };
            let entries = catalog.get_or_insert_with(|| {
                tools
                    .iter()
                    .enumerate()
                    .map(|(i, tool)| (key(tool, i), (tool.clone(), true)))
                    .collect()
            });
            if let Some(definition) = definition {
                entries.insert(id, (definition, true));
                changed = true;
                continue;
            }
            let (target, active) = match entries.get_mut(&id) {
                Some(entry) => entry,
                None if temporary.contains(&id) => continue,
                None => return Err(malformed()),
            };
            if expired {
                continue;
            }
            changed = true;
            if let (Some(name), Tool::McpToolset(set)) = (member, target) {
                set.configs
                    .get_or_insert_with(HashMap::new)
                    .entry(name.to_owned())
                    .or_default()
                    .enabled = Some(enabled);
            } else {
                *active = enabled;
            }
        }
    }
    Ok(catalog.filter(|_| changed).map(|entries| {
        entries
            .into_values()
            .filter_map(|(tool, enabled)| enabled.then_some(tool))
            .collect()
    }))
}

/// Validate cross-field constraints for Messages API requests.
fn validate_message_request(req: &CreateMessageRequest) -> Result<(), validator::ValidationError> {
    crate::messages_validation::validate(req)?;

    if req.has_mcp_toolset() && req.mcp_server_configs().is_none() {
        return Err(invalid(
            "mcp_servers_required",
            "mcp_servers is required when mcp_toolset tools are present",
        ));
    }

    let Some(tool_choice) = &req.tool_choice else {
        return Ok(());
    };

    // A continue request of a message thread sends no tools: the thread keeps the create request's,
    // and the choice is judged against them on the conversation the gateway rebuilds.
    if matches!(req.thread, Some(MessageThread::Continue { .. })) {
        return Ok(());
    }

    validate_tool_choice(
        &req.messages,
        req.tools.as_deref().unwrap_or_default(),
        tool_choice,
    )
}

fn validate_tool_choice(
    messages: &[InputMessage],
    original: &[Tool],
    tool_choice: &ToolChoice,
) -> Result<(), validator::ValidationError> {
    let resolved = resolve_inline_tools(messages, original)?;
    let tools = resolved.as_deref().unwrap_or(original);
    let requires_tools = !matches!(tool_choice, ToolChoice::None);

    if requires_tools && tools.is_empty() {
        return Err(invalid(
            "tool_choice_requires_tools",
            "Invalid value for 'tool_choice': 'tool_choice' is only allowed when 'tools' are specified.",
        ));
    }

    if let ToolChoice::Tool { name, .. } = tool_choice {
        if !tools.iter().any(|tool| tool.matches_tool_choice_name(name)) {
            return Err(invalid(
                "tool_choice_tool_not_found",
                format!("Invalid value for 'tool_choice': tool '{name}' not found in 'tools'."),
            ));
        }
    }

    Ok(())
}

/// Request metadata
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Metadata {
    /// An external identifier for the user who is associated with the request.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user_id: Option<String>,
}

/// Service tier options
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ServiceTier {
    Auto,
    StandardOnly,
}

/// System content can be a string or an array of text blocks
#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum SystemContent {
    String(String),
    Blocks(Vec<SystemContentBlock>),
}

impl<'de> Deserialize<'de> for SystemContent {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Ok(
            match string_or_blocks(deserializer, "a string or an array of text blocks")? {
                StringOrBlocks::String(text) => Self::String(text),
                StringOrBlocks::Blocks(blocks) => Self::Blocks(blocks),
            },
        )
    }
}

/// A content field as the public API shapes it: a string, or an array of
/// blocks of one kind. Read by hand instead of as an untagged enum, so that
/// a block that cannot be read is refused with the block's own error (its
/// position in the array, the unknown `type` and the accepted ones, the
/// missing field), where an untagged enum reports "data did not match any
/// variant" and names nothing.
enum StringOrBlocks<B> {
    String(String),
    Blocks(Vec<B>),
}

/// Reads [`StringOrBlocks`]; `expecting` names the shape in a refusal of
/// any other JSON type.
fn string_or_blocks<'de, D, B>(
    deserializer: D,
    expecting: &'static str,
) -> Result<StringOrBlocks<B>, D::Error>
where
    D: Deserializer<'de>,
    B: Deserialize<'de>,
{
    struct StringOrBlocksVisitor<B>(&'static str, PhantomData<B>);

    impl<'de, B: Deserialize<'de>> Visitor<'de> for StringOrBlocksVisitor<B> {
        type Value = StringOrBlocks<B>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(self.0)
        }

        fn visit_str<E: de::Error>(self, text: &str) -> Result<Self::Value, E> {
            Ok(StringOrBlocks::String(text.to_owned()))
        }

        fn visit_string<E: de::Error>(self, text: String) -> Result<Self::Value, E> {
            Ok(StringOrBlocks::String(text))
        }

        fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
            crate::kind_read::fitted_vec(SeqAccessDeserializer::new(seq))
                .map(StringOrBlocks::Blocks)
        }
    }

    deserializer.deserialize_any(StringOrBlocksVisitor(expecting, PhantomData))
}

/// System content block — wraps TextBlock with the required `type` discriminator
/// so it round-trips correctly through serialization.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SystemContentBlock {
    Text(TextBlock),
}

/// How long an inline system message remains active.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ClearAt {
    Never,
    NextUserMessage,
}

/// A single input message in a conversation.
#[derive(Debug, Clone, schemars::JsonSchema)]
#[schemars(deny_unknown_fields, transform = input_message_schema)]
pub struct InputMessage {
    pub role: Role,
    pub content: InputContent,
    pub output_config: Option<Box<OutputConfig>>,
    pub clear_at: Option<ClearAt>,
}

fn input_message_schema(schema: &mut schemars::Schema) {
    schema.insert("required".into(), serde_json::json!(["role"]));
    schema.insert(
        "oneOf".into(),
        serde_json::json!([
            {"properties":{"role":{"const":"system"}}, "anyOf":[
                {"required":["content"]},
                {"required":["output_config"], "properties":{"output_config":{
                    "type":"object","required":["effort"],"properties":{"effort":{"type":["string","number"]}}
                }}}
            ]},
            {"properties":{"role":{"enum":["user","assistant"]}}, "required":["content"],
             "not":{"anyOf":[{"required":["clear_at"]},{"required":["output_config"]}]}}
        ]),
    );
}

impl InputMessage {
    pub fn expired(&self, index: usize, last_user: Option<usize>) -> bool {
        matches!(self.clear_at, Some(ClearAt::NextUserMessage))
            && last_user.is_some_and(|last| last > index)
    }
}

impl Serialize for InputMessage {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let effort_only = self
            .output_config
            .as_ref()
            .is_some_and(|cfg| cfg.effort.is_some())
            && matches!(&self.content, InputContent::Blocks(blocks) if blocks.is_empty());
        let mut message = serializer.serialize_map(None)?;
        message.serialize_entry("role", &self.role)?;
        if !effort_only {
            message.serialize_entry("content", &self.content)?;
        }
        if let Some(config) = &self.output_config {
            message.serialize_entry("output_config", config)?;
        }
        if let Some(clear_at) = self.clear_at {
            message.serialize_entry("clear_at", &clear_at)?;
        }
        message.end()
    }
}

impl<'de> Deserialize<'de> for InputMessage {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        // Omitted content is allowed for an effort-only turn. Explicit null
        // still goes through the normal content type check.
        fn present_content<'de, D: Deserializer<'de>>(
            d: D,
        ) -> Result<Option<InputContent>, D::Error> {
            InputContent::deserialize(d).map(Some)
        }

        #[derive(Deserialize)]
        #[serde(deny_unknown_fields, rename = "InputMessage")]
        struct WireMessage {
            role: Role,
            #[serde(default, deserialize_with = "present_content")]
            content: Option<InputContent>,
            output_config: Option<Box<OutputConfig>>,
            clear_at: Option<ClearAt>,
        }

        let WireMessage {
            role,
            content,
            output_config,
            clear_at,
        } = WireMessage::deserialize(deserializer)?;
        if role != Role::System && (output_config.is_some() || clear_at.is_some()) {
            return Err(de::Error::custom(
                "output_config and clear_at require a system message",
            ));
        }
        // An effort-only system turn is equivalent to an empty block list.
        let content = match content {
            Some(content) => content,
            None if output_config.as_ref().is_some_and(|c| c.effort.is_some()) => {
                InputContent::Blocks(Vec::new())
            }
            None => return Err(de::Error::missing_field("content")),
        };
        Ok(Self {
            role,
            content,
            output_config,
            clear_at,
        })
    }
}

/// Role of a message sender
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    User,
    Assistant,
    /// `system` role inside `messages[]`.
    ///
    /// The Anthropic Messages API carries the system prompt in the top-level
    /// `system` field, but some clients (e.g. Claude Code) additionally send a
    /// `system`-role message *in the array* — often mid-conversation. Accepting
    /// it (instead of 400ing) lets those requests through; the message is
    /// forwarded to the chat template **in place**, so backends that render
    /// `system` inline (e.g. GLM-4.5+/5.x) keep its position, while backends
    /// that only read a leading system (e.g. MiniMax-M2) handle it per their
    /// own template. See <https://github.com/smg-project/smg/issues/1795>. A
    /// renderer whose reference writes no turn for a system message past the
    /// leading run (`RendererCapabilities::leading_system_only`) gets such a
    /// message as a user turn at its position instead, set off from the text
    /// before it rather than glued to it; the leading run is the system
    /// prompt and stays.
    System,
}

/// Input content can be a string or an array of content blocks
#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum InputContent {
    String(String),
    Blocks(Vec<InputContentBlock>),
}

macro_rules! direct_de {
    (@run $d:expr, $v:expr,) => { $d.deserialize_any($v) };
    (@run $d:expr, $v:expr, $tag:literal) => { $d.deserialize_newtype_struct($tag, $v) };
    (@hold $m:expr, $slot:expr) => {{ let v = if $slot.is_some() { $m.next_value::<de::IgnoredAny>()?; None } else { Some($m.next_value_seed(crate::kind_read::Hold)?) }; $slot = Some(v); }};
    (@req_str $slot:expr, $field:literal) => { match $slot { Some(Some(crate::kind_read::Held::Str(s))) => Ok(s.into_owned()), Some(None) => Err(de::Error::duplicate_field($field)), Some(Some(_)) => Err(de::Error::custom("expected a string")), None => Err(de::Error::missing_field($field)) } };
    (@unit_enum $ty:ty, $h:expr) => { match $h { crate::kind_read::Held::Str(s) => <$ty>::deserialize(de::value::StrDeserializer::new(&s)), crate::kind_read::Held::Map(m) if m.len() == 1 && matches!(m[0].1, crate::kind_read::Held::Null) => <$ty>::deserialize(de::value::StrDeserializer::new(&m[0].0)), _ => Err(de::Error::custom("expected unit enum")) } };
    (@sb_fn $fn:ident, $list:ident) => { fn $fn<'de, D: Deserializer<'de>, B: crate::kind_read::ByKind + Deserialize<'de>>(d: D, e: &'static str) -> Result<StringOrBlocks<B>, D::Error> { struct V<B>(&'static str, PhantomData<B>); impl<'de, B: crate::kind_read::ByKind + Deserialize<'de>> Visitor<'de> for V<B> { type Value = StringOrBlocks<B>; fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result { f.write_str(self.0) } fn visit_str<E: de::Error>(self, s: &str) -> Result<Self::Value, E> { Ok(StringOrBlocks::String(s.to_owned())) } fn visit_string<E: de::Error>(self, s: String) -> Result<Self::Value, E> { Ok(StringOrBlocks::String(s)) } fn visit_seq<A: SeqAccess<'de>>(self, s: A) -> Result<Self::Value, A::Error> { crate::kind_read::$list(SeqAccessDeserializer::new(s)).map(StringOrBlocks::Blocks) } } d.deserialize_any(V(e, PhantomData)) } };
    ($($tag:literal,)? $ty:ident, $name:literal, $expect:literal, $(#[$sa:meta])* $kind:ident { $($body:tt)* }, { $($methods:tt)* }) => {
        impl<'de> Deserialize<'de> for $ty { fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            #[derive(Deserialize)] #[serde(remote = $name)] $(#[$sa])* $kind Derive { $($body)* }
            if !crate::kind_read::is_direct() { return Derive::deserialize(d); }
            struct V; impl<'de> Visitor<'de> for V { type Value = $ty; fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result { f.write_str($expect) } $( fn visit_newtype_struct<D2: Deserializer<'de>>(self, d2: D2) -> Result<Self::Value, D2::Error> { let _ = $tag; d2.deserialize_any(self) } )? $($methods)* }
            direct_de!(@run d, V, $($tag)?)
        } }
    };
}

direct_de!(@sb_fn string_or_kind_nested, list_nested);

#[inline(always)]
fn read_field<'de, T: Deserialize<'de>, A: de::MapAccess<'de>>(
    slot: &mut Option<T>,
    map: &mut A,
    name: &'static str,
) -> Result<(), A::Error> {
    if slot.is_some() {
        return Err(block_dup(name));
    }
    *slot = Some(map.next_value()?);
    Ok(())
}

#[cold]
#[inline(never)]
fn read_strict_seed<'de, S: de::DeserializeSeed<'de>, A: de::MapAccess<'de>>(
    slot: &mut Option<S::Value>,
    map: &mut A,
    seed: S,
    name: &'static str,
) -> Result<(), A::Error> {
    if slot.is_some() {
        return Err(block_dup(name));
    }
    *slot = Some(map.next_value_seed(crate::kind_read::Strict(seed))?);
    Ok(())
}

#[cold]
#[inline(never)]
fn read_checked_ignored<'de, A: de::MapAccess<'de>>(map: &mut A) -> Result<(), A::Error> {
    map.next_value_seed(crate::kind_read::Checked)
}

#[cold]
#[inline(never)]
fn finish_sentinel_input_map<'de, A: de::MapAccess<'de>>(
    first: String,
    map: A,
) -> Result<Value, A::Error> {
    struct ReplayFirst<A>(Option<String>, A);
    impl<'de, A: de::MapAccess<'de>> de::MapAccess<'de> for ReplayFirst<A> {
        type Error = A::Error;
        fn next_key_seed<K: de::DeserializeSeed<'de>>(
            &mut self,
            seed: K,
        ) -> Result<Option<K::Value>, Self::Error> {
            if let Some(k) = self.0.take() {
                seed.deserialize(de::value::StringDeserializer::new(k))
                    .map(Some)
            } else {
                self.1.next_key_seed(seed)
            }
        }
        fn next_value_seed<V: de::DeserializeSeed<'de>>(
            &mut self,
            seed: V,
        ) -> Result<V::Value, Self::Error> {
            self.1.next_value_seed(seed)
        }
    }
    Value::deserialize(de::value::MapAccessDeserializer::new(ReplayFirst(
        Some(first),
        map,
    )))
}

#[cold]
#[inline(never)]
fn finish_large_input_map<'de, A: de::MapAccess<'de>>(
    map: &mut A,
    staged: [(String, Value); 3],
    k3: String,
) -> Result<Value, A::Error> {
    let v3 = map.next_value_seed(InputValueSeed)?;
    let next = map.next_key::<String>()?;
    let mut fields = Map::with_capacity(if next.is_some() { 8 } else { 4 });
    for (k, v) in staged {
        fields.insert(k, v);
    }
    fields.insert(k3, v3);
    let mut key = match next {
        Some(k) => k,
        None => return Ok(Value::Object(fields)),
    };
    loop {
        let value = map.next_value_seed(InputValueSeed)?;
        fields.insert(key, value);
        match map.next_key::<String>()? {
            Some(k) => key = k,
            None => return Ok(Value::Object(fields)),
        }
    }
}

#[cold]
#[inline(never)]
fn finish_input_seq<'de, A: SeqAccess<'de>>(
    seq: &mut A,
    v0: Value,
    v1: Value,
    v2: Value,
) -> Result<Value, A::Error> {
    let mut values = Vec::with_capacity(4);
    values.extend([v0, v1, v2]);
    while let Some(v) = seq.next_element_seed(InputValueSeed)? {
        values.push(v);
    }
    Ok(Value::Array(values))
}

struct InputValueSeed;
impl<'de> de::DeserializeSeed<'de> for InputValueSeed {
    type Value = Value;
    #[inline(always)]
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Value, D::Error> {
        d.deserialize_any(self)
    }
}
impl<'de> Visitor<'de> for InputValueSeed {
    type Value = Value;
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("any valid JSON value")
    }
    #[inline(always)]
    fn visit_bool<E>(self, v: bool) -> Result<Value, E> {
        Ok(Value::Bool(v))
    }
    #[inline(always)]
    fn visit_i64<E>(self, v: i64) -> Result<Value, E> {
        Ok(Value::Number(v.into()))
    }
    #[inline(always)]
    fn visit_u64<E>(self, v: u64) -> Result<Value, E> {
        Ok(Value::Number(v.into()))
    }
    #[inline(always)]
    fn visit_f64<E>(self, v: f64) -> Result<Value, E> {
        Ok(serde_json::Number::from_f64(v).map_or(Value::Null, Value::Number))
    }
    #[inline(always)]
    fn visit_str<E>(self, v: &str) -> Result<Value, E> {
        Ok(Value::String(v.to_owned()))
    }
    #[inline(always)]
    fn visit_borrowed_str<E>(self, v: &'de str) -> Result<Value, E> {
        Ok(Value::String(v.to_owned()))
    }
    #[inline(always)]
    fn visit_string<E>(self, v: String) -> Result<Value, E> {
        Ok(Value::String(v))
    }
    #[inline(always)]
    fn visit_none<E>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }
    #[inline(always)]
    fn visit_some<D: Deserializer<'de>>(self, d: D) -> Result<Value, D::Error> {
        d.deserialize_any(self)
    }
    #[inline(always)]
    fn visit_unit<E>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }
    #[cold]
    #[inline(never)]
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
        let Some(v0) = seq.next_element_seed(InputValueSeed)? else {
            return Ok(Value::Array(Vec::new()));
        };
        let Some(v1) = seq.next_element_seed(InputValueSeed)? else {
            return Ok(Value::Array(vec![v0]));
        };
        let Some(v2) = seq.next_element_seed(InputValueSeed)? else {
            return Ok(Value::Array(vec![v0, v1]));
        };
        finish_input_seq(&mut seq, v0, v1, v2)
    }
    #[inline]
    fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<Value, A::Error> {
        let Some(k0) = map.next_key::<String>()? else {
            return Ok(Value::Object(Map::new()));
        };
        if k0.as_bytes().first() == Some(&b'$') {
            return finish_sentinel_input_map(k0, map);
        }
        let v0 = map.next_value_seed(InputValueSeed)?;
        let Some(k1) = map.next_key::<String>()? else {
            let mut m = Map::with_capacity(1);
            m.insert(k0, v0);
            return Ok(Value::Object(m));
        };
        let v1 = map.next_value_seed(InputValueSeed)?;
        let Some(k2) = map.next_key::<String>()? else {
            let mut m = Map::with_capacity(2);
            m.insert(k0, v0);
            m.insert(k1, v1);
            return Ok(Value::Object(m));
        };
        let v2 = map.next_value_seed(InputValueSeed)?;
        if let Some(k3) = map.next_key::<String>()? {
            return finish_large_input_map(&mut map, [(k0, v0), (k1, v1), (k2, v2)], k3);
        }
        let mut m = Map::with_capacity(3);
        m.insert(k0, v0);
        m.insert(k1, v1);
        m.insert(k2, v2);
        Ok(Value::Object(m))
    }
}

struct OptToolResultContentSeed;
impl<'de> de::DeserializeSeed<'de> for OptToolResultContentSeed {
    type Value = Option<ToolResultContent>;
    #[inline(always)]
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_any(self)
    }
}
impl<'de> Visitor<'de> for OptToolResultContentSeed {
    type Value = Option<ToolResultContent>;
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a string or an array of tool result content blocks")
    }
    #[inline(always)]
    fn visit_str<E: de::Error>(self, s: &str) -> Result<Self::Value, E> {
        Ok(Some(ToolResultContent::String(s.to_owned())))
    }
    #[inline(always)]
    fn visit_borrowed_str<E: de::Error>(self, s: &'de str) -> Result<Self::Value, E> {
        Ok(Some(ToolResultContent::String(s.to_owned())))
    }
    #[inline(always)]
    fn visit_string<E: de::Error>(self, s: String) -> Result<Self::Value, E> {
        Ok(Some(ToolResultContent::String(s)))
    }
    #[inline(always)]
    fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }
    #[inline(always)]
    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }
    #[cold]
    #[inline(never)]
    fn visit_some<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_any(self)
    }
    #[cold]
    #[inline(never)]
    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
        crate::kind_read::list_nested(crate::kind_read::Strict(SeqAccessDeserializer::new(seq)))
            .map(|blocks| Some(ToolResultContent::Blocks(blocks)))
    }
}

type InputBlocks = Vec<InputContentBlock>;
type BlockKind = <InputContentBlock as crate::kind_read::ByKind>::Kind;
type CowStr<'de> = std::borrow::Cow<'de, str>;

#[inline(never)]
fn alloc_blocks(out: &mut InputBlocks) {
    std::mem::forget(std::mem::replace(out, Vec::with_capacity(4)));
}

#[inline(always)]
fn ensure_blocks_cap(out: &mut InputBlocks) {
    if out.capacity() == 0 {
        alloc_blocks(out);
    }
}

#[inline(never)]
fn push_tool_use_val(out: &mut InputBlocks, block: ToolUseBlock) {
    ensure_blocks_cap(out);
    out.push(InputContentBlock::ToolUse(block));
}

#[inline(never)]
fn push_tool_result_val(out: &mut InputBlocks, block: ToolResultBlock) {
    ensure_blocks_cap(out);
    out.push(InputContentBlock::ToolResult(block));
}

#[cold]
#[inline(never)]
fn push_cold_block<'de, A: de::MapAccess<'de>>(
    out: &mut InputBlocks,
    tag: &str,
    map: A,
) -> Result<(), A::Error> {
    let kind: BlockKind = Deserialize::deserialize(de::value::StrDeserializer::new(tag))?;
    ensure_blocks_cap(out);
    crate::kind_read::push_fast_rest::<InputContentBlock, _, _>(kind, map, out)
}

#[derive(Clone, Copy)]
enum HotBlockTag {
    Text,
    ToolUse,
    ToolResult,
    Other,
}

#[inline(always)]
fn match_hot_tag(v: &str) -> HotBlockTag {
    match v {
        "text" => HotBlockTag::Text,
        "tool_use" => HotBlockTag::ToolUse,
        "tool_result" => HotBlockTag::ToolResult,
        _ => HotBlockTag::Other,
    }
}

struct BlockTagSeed<'a, 'de>(&'a mut Option<CowStr<'de>>);
impl<'de> de::DeserializeSeed<'de> for BlockTagSeed<'_, 'de> {
    type Value = HotBlockTag;
    #[inline(always)]
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<HotBlockTag, D::Error> {
        d.deserialize_str(self)
    }
}
impl<'de> Visitor<'de> for BlockTagSeed<'_, 'de> {
    type Value = HotBlockTag;
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a string key")
    }
    #[inline(always)]
    fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<HotBlockTag, E> {
        let t = match_hot_tag(v);
        if matches!(t, HotBlockTag::Other) {
            *self.0 = Some(CowStr::Borrowed(v));
        }
        Ok(t)
    }
    #[cold]
    #[inline(never)]
    fn visit_str<E: de::Error>(self, v: &str) -> Result<HotBlockTag, E> {
        let t = match_hot_tag(v);
        if matches!(t, HotBlockTag::Other) {
            *self.0 = Some(CowStr::Owned(v.to_owned()));
        }
        Ok(t)
    }
    #[cold]
    #[inline(never)]
    fn visit_string<E: de::Error>(self, v: String) -> Result<HotBlockTag, E> {
        let t = match_hot_tag(&v);
        if matches!(t, HotBlockTag::Other) {
            *self.0 = Some(CowStr::Owned(v));
        }
        Ok(t)
    }
}

struct TaggedKey<S>(S);
impl<'de, S: Visitor<'de>> de::DeserializeSeed<'de> for TaggedKey<S> {
    type Value = S::Value;
    #[inline(always)]
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<S::Value, D::Error> {
        d.deserialize_identifier(self)
    }
}
impl<'de, S: Visitor<'de>> Visitor<'de> for TaggedKey<S> {
    type Value = S::Value;
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        self.0.expecting(f)
    }
    #[inline(always)]
    fn visit_str<E: de::Error>(self, v: &str) -> Result<S::Value, E> {
        if v == "type" {
            return Err(block_dup("type"));
        }
        self.0.visit_str(v)
    }
    #[inline(always)]
    fn visit_bytes<E: de::Error>(self, v: &[u8]) -> Result<S::Value, E> {
        if v == b"type" {
            return Err(block_dup("type"));
        }
        self.0.visit_bytes(v)
    }
}

struct PushInputBlock<'a, 'de>(
    &'a mut InputBlocks,
    &'a mut Option<crate::kind_read::Before<'de>>,
);
impl<'de> de::DeserializeSeed<'de> for PushInputBlock<'_, 'de> {
    type Value = ();
    #[inline(always)]
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
        d.deserialize_any(self)
    }
}
impl<'de> Visitor<'de> for PushInputBlock<'_, 'de> {
    type Value = ();
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("internally tagged enum InputContentBlock")
    }
    #[cold]
    #[inline(never)]
    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<(), A::Error> {
        crate::kind_read::push_seq_item::<InputContentBlock, _, _>(seq, self.0)
    }
    #[inline]
    fn visit_map<A: de::MapAccess<'de>>(self, mut m: A) -> Result<(), A::Error> {
        use crate::kind_read::{Fitted, KEY};
        let Some(first) = m.next_key_seed(KEY)? else {
            return Err(block_missing("type"));
        };
        if first != "type" {
            return crate::kind_read::push_late_tag::<InputContentBlock, _, _>(
                first, self.1, self.0, m,
            );
        }
        let mut cold_tag = None;
        match m.next_value_seed(BlockTagSeed(&mut cold_tag))? {
            HotBlockTag::Text => {
                use TextField as Tf;
                let (mut t, mut cc, mut cit) = (None, None, None);
                while let Some(f) = m.next_key_seed(TaggedKey(TextKeySeed))? {
                    match f {
                        Tf::Text => read_field(&mut t, &mut m, "text")?,
                        Tf::CacheControl => {
                            read_strict_seed(&mut cc, &mut m, PhantomData, "cache_control")?;
                        }
                        Tf::Citations => {
                            read_strict_seed(&mut cit, &mut m, Fitted(PhantomData), "citations")?;
                        }
                        Tf::Ignore => read_checked_ignored(&mut m)?,
                    }
                }
                let text = t.ok_or_else(|| block_missing("text"))?;
                ensure_blocks_cap(self.0);
                self.0.push(InputContentBlock::Text(TextBlock {
                    text,
                    cache_control: cc.flatten(),
                    citations: cit.flatten(),
                }));
            }
            HotBlockTag::ToolUse => {
                use ToolUseField as Tu;
                let (mut id, mut name, mut input, mut cc, mut caller, mut toolset_name) =
                    (None, None, None, None, None, None);
                while let Some(f) = m.next_key_seed(TaggedKey(ToolUseKeySeed))? {
                    match f {
                        Tu::Id => read_field(&mut id, &mut m, "id")?,
                        Tu::Name => read_field(&mut name, &mut m, "name")?,
                        Tu::Input => {
                            if input.is_some() {
                                return Err(block_dup("input"));
                            }
                            input = Some(m.next_value_seed(InputValueSeed)?);
                        }
                        Tu::CacheControl => {
                            read_strict_seed(&mut cc, &mut m, PhantomData, "cache_control")?;
                        }
                        Tu::Caller => read_field(&mut caller, &mut m, "caller")?,
                        Tu::ToolsetName => {
                            read_field(&mut toolset_name, &mut m, "toolset_name")?;
                        }
                        Tu::Ignore => read_checked_ignored(&mut m)?,
                    }
                }
                push_tool_use_val(
                    self.0,
                    ToolUseBlock {
                        id: id.ok_or_else(|| block_missing("id"))?,
                        name: name.ok_or_else(|| block_missing("name"))?,
                        input: input.ok_or_else(|| block_missing("input"))?,
                        cache_control: cc.flatten(),
                        caller: caller.flatten(),
                        toolset_name: toolset_name.flatten(),
                    },
                );
            }
            HotBlockTag::ToolResult => {
                use ToolResultField as Tr;
                let (mut uid, mut c, mut err, mut cc, mut status, mut toolset_name) =
                    (None, None, None, None, None, None);
                while let Some(f) = m.next_key_seed(TaggedKey(ToolResultKeySeed))? {
                    match f {
                        Tr::ToolUseId => read_field(&mut uid, &mut m, "tool_use_id")?,
                        Tr::Content => {
                            if c.is_some() {
                                return Err(block_dup("content"));
                            }
                            c = Some(m.next_value_seed(OptToolResultContentSeed)?);
                        }
                        Tr::IsError => read_field(&mut err, &mut m, "is_error")?,
                        Tr::CacheControl => {
                            read_strict_seed(&mut cc, &mut m, PhantomData, "cache_control")?;
                        }
                        Tr::Status => read_field(&mut status, &mut m, "status")?,
                        Tr::ToolsetName => {
                            read_field(&mut toolset_name, &mut m, "toolset_name")?;
                        }
                        Tr::Ignore => read_checked_ignored(&mut m)?,
                    }
                }
                push_tool_result_val(
                    self.0,
                    ToolResultBlock {
                        tool_use_id: uid.ok_or_else(|| block_missing("tool_use_id"))?,
                        content: c.flatten(),
                        is_error: err.flatten(),
                        cache_control: cc.flatten(),
                        status: status.flatten(),
                        toolset_name: toolset_name.flatten(),
                    },
                );
            }
            HotBlockTag::Other => {
                let other = cold_tag.unwrap_or(CowStr::Borrowed(""));
                return push_cold_block(self.0, &other, m);
            }
        }
        Ok(())
    }
}

#[inline(never)]
fn read_direct_input_blocks<'de, A: SeqAccess<'de>>(mut seq: A) -> Result<InputBlocks, A::Error> {
    let cap = crate::kind_read::cautious_capacity::<InputContentBlock>(seq.size_hint());
    let mut b = Vec::with_capacity(cap);
    let mut before: Option<crate::kind_read::Before<'de>> = None;
    while seq
        .next_element_seed(PushInputBlock(&mut b, &mut before))?
        .is_some()
    {}
    Ok(b)
}

impl<'de> Deserialize<'de> for InputContent {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = InputContent;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a string or an array of content blocks")
            }
            fn visit_str<E: de::Error>(self, s: &str) -> Result<Self::Value, E> {
                Ok(InputContent::String(s.to_owned()))
            }
            fn visit_string<E: de::Error>(self, s: String) -> Result<Self::Value, E> {
                Ok(InputContent::String(s))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                if crate::kind_read::is_direct() {
                    return read_direct_input_blocks(seq).map(InputContent::Blocks);
                }
                struct PushDerived<'a>(&'a mut InputBlocks);
                impl<'de> de::DeserializeSeed<'de> for PushDerived<'_> {
                    type Value = ();
                    #[inline(always)]
                    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
                        self.0.push(InputContentBlock::deserialize(d)?);
                        Ok(())
                    }
                }
                let cap = crate::kind_read::cautious_capacity::<InputContentBlock>(seq.size_hint());
                let mut b = Vec::with_capacity(cap);
                while seq.next_element_seed(PushDerived(&mut b))?.is_some() {}
                Ok(InputContent::Blocks(b))
            }
        }
        deserializer.deserialize_any(V)
    }
}

crate::kind_read::by_kind! {
/// Input content block types
#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum InputContentBlock {
    /// Text content
    Text(TextBlock),
    /// Image content
    Image(ImageBlock),
    /// Document content
    Document(DocumentBlock),
    /// Tool use block (for assistant messages)
    ToolUse(ToolUseBlock),
    /// Tool result block (for user messages)
    ToolResult(ToolResultBlock),
    /// Thinking block
    Thinking(ThinkingBlock),
    /// Redacted thinking block
    RedactedThinking(RedactedThinkingBlock),
    /// Server tool use block
    ServerToolUse(ServerToolUseBlock),
    /// Search result block
    SearchResult(SearchResultBlock),
    /// Web search tool result block
    WebSearchToolResult(WebSearchToolResultBlock),
    /// Tool search tool result block
    ToolSearchToolResult(ToolSearchToolResultBlock),
    /// Tool reference block
    ToolReference(ToolReferenceBlock),
    /// MCP tool use block (an assistant message of the MCP beta, replayed
    /// or read back from a stored turn)
    McpToolUse(McpToolUseBlock),
    /// MCP tool result block (the same message, beside its use)
    McpToolResult(McpToolResultBlock),
    /// Web fetch tool result block (a server tool's result, replayed)
    WebFetchToolResult(ServerToolResultBlock),
    /// Code execution tool result block (a server tool's result, replayed)
    CodeExecutionToolResult(ServerToolResultBlock),
    /// Bash code execution tool result block (a server tool's result, replayed)
    BashCodeExecutionToolResult(ServerToolResultBlock),
    /// Text editor code execution tool result block (a server tool's result,
    /// replayed)
    TextEditorCodeExecutionToolResult(ServerToolResultBlock),
    /// Container upload block: a file the request hands the code execution
    /// container
    ContainerUpload(ContainerUploadParam),
    /// Provider-owned replay blocks preserved verbatim
    Compaction(Map<String, Value>),
    Fallback(Map<String, Value>),
    AdvisorToolResult(ServerToolResultBlock),
    McpToolListing(Map<String, Value>),
    ToolAddition(Map<String, Value>),
    ToolRemoval(Map<String, Value>),
}
}

/// The result of a server tool the public API ran (web fetch, code execution,
/// bash, the text editor), replayed in an assistant turn. Its `content` is
/// kept as written, for the upstream that ran the tool to read.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ServerToolResultBlock {
    pub tool_use_id: String,
    pub content: Value,
    pub cache_control: Option<CacheControl>,
    /// Who issued the call, when the public API reports it (a web fetch
    /// result's `caller`).
    pub caller: Option<ToolUseCaller>,
}

/// A file the request hands the code execution container
/// (`container_upload`).
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ContainerUploadParam {
    pub file_id: String,
    pub cache_control: Option<CacheControl>,
}

/// Whether `messages` end with an assistant message that has text and no
/// tool call: a prefill the response continues rather than a closed turn.
/// A tool call ends the turn; continuing after the text would drop it, as
/// transformers' `continue_final_message` cuts the prompt there.
pub fn continues_final_assistant(messages: &[InputMessage]) -> bool {
    messages.last().is_some_and(|message| {
        message.role == Role::Assistant
            && match &message.content {
                InputContent::String(_) => true,
                InputContent::Blocks(blocks) => {
                    blocks
                        .iter()
                        .any(|block| matches!(block, InputContentBlock::Text(_)))
                        && !blocks
                            .iter()
                            .any(|block| matches!(block, InputContentBlock::ToolUse(_)))
                }
            }
    })
}

/// Text content block
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
pub struct TextBlock {
    /// The text content
    pub text: String,

    /// Cache control for this block
    pub cache_control: Option<CacheControl>,

    /// Citations for this text block
    pub citations: Option<Vec<Citation>>,
}

const _: fn(&TextBlock) = |b| {
    let TextBlock {
        text,
        cache_control: _,
        citations: _,
    } = b;
    let _: &String = text;
};

macro_rules! block_key_seed {
    ($seed:ident -> $en:ident { $($idx:literal : $pat:literal => $var:ident),+ $(,)? }) => {
        enum $en { $($var,)+ Ignore }
        struct $seed;
        impl<'de> de::DeserializeSeed<'de> for $seed {
            type Value = $en;
            #[inline(always)]
            fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<$en, D::Error> {
                deserializer.deserialize_identifier(self)
            }
        }
        impl Visitor<'_> for $seed {
            type Value = $en;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("field identifier")
            }
            #[inline(always)]
            fn visit_u64<E: de::Error>(self, v: u64) -> Result<$en, E> {
                Ok(match v {
                    $($idx => $en::$var,)+
                    _ => $en::Ignore,
                })
            }
            #[inline(always)]
            fn visit_str<E: de::Error>(self, v: &str) -> Result<$en, E> {
                Ok(match v {
                    $($pat => $en::$var,)+
                    _ => $en::Ignore,
                })
            }
            #[inline(always)]
            fn visit_bytes<E: de::Error>(self, v: &[u8]) -> Result<$en, E> {
                Ok(match v {
                    $(b if b == $pat.as_bytes() => $en::$var,)+
                    _ => $en::Ignore,
                })
            }
        }
    };
}

#[cold]
#[inline(never)]
fn block_dup<E: de::Error>(field: &'static str) -> E {
    de::Error::duplicate_field(field)
}

#[cold]
#[inline(never)]
fn block_missing<E: de::Error>(field: &'static str) -> E {
    de::Error::missing_field(field)
}

block_key_seed!(TextKeySeed -> TextField {
    0: "text" => Text,
    1: "cache_control" => CacheControl,
    2: "citations" => Citations,
});

impl<'de> Deserialize<'de> for TextBlock {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        const FIELDS: &[&str] = &["text", "cache_control", "citations"];
        struct TextBlockVisitor;

        impl<'de> Visitor<'de> for TextBlockVisitor {
            type Value = TextBlock;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("struct TextBlock")
            }

            #[inline(never)]
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<TextBlock, A::Error> {
                let text = seq.next_element()?.ok_or_else(|| {
                    de::Error::invalid_length(0, &"struct TextBlock with 3 elements")
                })?;
                let cache_control = seq.next_element()?.ok_or_else(|| {
                    de::Error::invalid_length(1, &"struct TextBlock with 3 elements")
                })?;
                let citations = seq.next_element()?.ok_or_else(|| {
                    de::Error::invalid_length(2, &"struct TextBlock with 3 elements")
                })?;
                Ok(TextBlock {
                    text,
                    cache_control,
                    citations,
                })
            }

            fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<TextBlock, A::Error> {
                let mut seen = 0u8;
                let mut text = None;
                let mut cache_control = None;
                let mut citations = None;

                while let Some(field) = map.next_key_seed(TextKeySeed)? {
                    match field {
                        TextField::Text => {
                            if text.is_some() {
                                return Err(block_dup("text"));
                            }
                            text = Some(map.next_value()?);
                        }
                        TextField::CacheControl => {
                            if seen & 1 != 0 {
                                return Err(block_dup("cache_control"));
                            }
                            seen |= 1;
                            cache_control = map.next_value()?;
                        }
                        TextField::Citations => {
                            if seen & 2 != 0 {
                                return Err(block_dup("citations"));
                            }
                            seen |= 2;
                            citations =
                                map.next_value_seed(crate::kind_read::Fitted(PhantomData))?;
                        }
                        TextField::Ignore => {
                            map.next_value::<de::IgnoredAny>()?;
                        }
                    }
                }

                Ok(TextBlock {
                    text: text.ok_or_else(|| block_missing("text"))?,
                    cache_control,
                    citations,
                })
            }
        }

        deserializer.deserialize_struct("TextBlock", FIELDS, TextBlockVisitor)
    }
}

/// Image content block
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ImageBlock {
    /// The image source
    pub source: ImageSource,

    /// Cache control for this block
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControl>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub transformations: Option<Box<Value>>,
}

/// Image source (base64, URL, or a file uploaded through the public API's
/// Files API, by its id)
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ImageSource {
    /// Base64 text with its media type; the text is shared with the readers
    /// that decode it, never re-encoded into a data URL.
    Base64 {
        media_type: String,
        #[serde(deserialize_with = "crate::common::deserialize_arc_string")]
        data: Arc<String>,
    },
    /// A URL or `data:` URL, shared with its readers.
    Url {
        #[serde(deserialize_with = "crate::common::deserialize_arc_string")]
        url: Arc<String>,
    },
    /// A file uploaded through the public API's Files API, by its id.
    File { file_id: String },
}

/// Document content block
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DocumentBlock {
    /// The document source
    pub source: DocumentSource,

    /// Cache control for this block
    pub cache_control: Option<CacheControl>,

    /// Optional title for the document
    pub title: Option<String>,

    /// Optional context for the document
    pub context: Option<String>,

    /// Citations configuration
    pub citations: Option<CitationsConfig>,
}

macro_rules! none_seed {
    ($name:ident -> $ty:ty, $unit:expr, { $($arms:tt)* }) => {
        struct $name;
        impl<'de> de::DeserializeSeed<'de> for $name { type Value = Option<$ty>; fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> { d.deserialize_any(self) } }
        impl<'de> Visitor<'de> for $name {
            type Value = Option<$ty>; fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result { f.write_str("a value") }
            fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> { Ok(None) } fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> { Ok(None) } fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> { Ok(None) } fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> { Ok(None) } fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> { Ok(None) } fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> { Ok($unit) }
            $($arms)*
        }
    };
}

/// Document source (base64, text, URL, content blocks, or a file uploaded
/// through the public API's Files API, by its id)
#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DocumentSource {
    Base64 {
        media_type: String,
        data: String,
    },
    Text {
        data: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        media_type: Option<String>,
    },
    Url {
        url: String,
    },
    Content {
        content: DocumentContent,
    },
    File {
        file_id: String,
    },
}

direct_de!(
    "type", DocumentSource, "DocumentSource", "internally tagged enum DocumentSource",
    #[serde(tag = "type", rename_all = "snake_case")] enum { Base64 { media_type: String, data: String }, Text { data: String, #[serde(default)] media_type: Option<String> }, Url { url: String }, Content { content: DocumentContent }, File { file_id: String }, },
    {
        fn visit_seq<A: SeqAccess<'de>>(self, mut s: A) -> Result<Self::Value, A::Error> {
            use DocumentSource as S; #[derive(Deserialize)] #[serde(variant_identifier, rename_all = "snake_case")] enum K { Base64, Text, Url, Content, File }
            let out = match s.next_element::<K>()?.ok_or_else(|| de::Error::missing_field("type"))? { K::Base64 => S::Base64 { media_type: s.next_element()?.ok_or_else(|| de::Error::invalid_length(0, &self))?, data: s.next_element()?.ok_or_else(|| de::Error::invalid_length(1, &self))? }, K::Text => S::Text { data: s.next_element()?.ok_or_else(|| de::Error::invalid_length(0, &self))?, media_type: s.next_element()?.unwrap_or(None) }, K::Url => S::Url { url: s.next_element()?.ok_or_else(|| de::Error::invalid_length(0, &self))? }, K::Content => S::Content { content: s.next_element()?.ok_or_else(|| de::Error::invalid_length(0, &self))? }, K::File => S::File { file_id: s.next_element()?.ok_or_else(|| de::Error::invalid_length(0, &self))? } };
            if s.next_element_seed(crate::kind_read::Checked)?.is_some() { return Err(de::Error::custom("unexpected extra")); } Ok(out)
        }
        fn visit_map<A: de::MapAccess<'de>>(self, mut m: A) -> Result<Self::Value, A::Error> {
            use crate::kind_read::Held; use DocumentSource as S; #[derive(Clone, Copy, PartialEq, Eq, Deserialize)] #[serde(variant_identifier, rename_all = "snake_case")] enum K { Base64, Text, Url, Content, File }
            let (mut k, mut mt, mut d, mut u, mut c, mut ch, mut f) = (None, None, None, None, None, None, None);
            while let Some(key) = m.next_key_seed(crate::kind_read::KEY)? { match key.as_ref() { "type" if k.is_none() => k = Some(m.next_value::<K>()?), "type" => return Err(de::Error::duplicate_field("type")), "media_type" if matches!(k, None | Some(K::Base64 | K::Text)) => direct_de!(@hold m, mt), "data" if matches!(k, None | Some(K::Base64 | K::Text)) => direct_de!(@hold m, d), "url" if matches!(k, None | Some(K::Url)) => direct_de!(@hold m, u), "file_id" if matches!(k, None | Some(K::File)) => direct_de!(@hold m, f), "content" if k == Some(K::Content) => { if c.is_some() || ch.is_some() { return Err(de::Error::duplicate_field("content")); } c = Some(m.next_value::<DocumentContent>()?); } "content" if k.is_none() => direct_de!(@hold m, ch), _ => { m.next_value::<de::IgnoredAny>()?; } } }
            Ok(match k.ok_or_else(|| de::Error::missing_field("type"))? { K::Base64 => S::Base64 { media_type: direct_de!(@req_str mt, "media_type")?, data: direct_de!(@req_str d, "data")? }, K::Text => S::Text { data: direct_de!(@req_str d, "data")?, media_type: match mt { None | Some(Some(Held::Null)) => None, Some(Some(Held::Str(v))) => Some(v.into_owned()), Some(None) => return Err(de::Error::duplicate_field("media_type")), Some(Some(_)) => return Err(de::Error::custom("expected string for media_type")) } }, K::Url => S::Url { url: direct_de!(@req_str u, "url")? }, K::File => S::File { file_id: direct_de!(@req_str f, "file_id")? }, K::Content => S::Content { content: match (c, ch) { (Some(v), None) => v, (None, Some(Some(Held::Str(s)))) => DocumentContent::String(s.into_owned()), (None, Some(Some(Held::Seq(v)))) => DocumentContent::Blocks(crate::kind_read::list_nested(de::IntoDeserializer::into_deserializer(Held::Seq(v)))?), (None, Some(None)) => return Err(de::Error::duplicate_field("content")), (None, Some(Some(_))) => return Err(de::Error::custom("expected string or block list")), _ => return Err(de::Error::missing_field("content")) } } })
        }
    }
);

/// A content source's content, as the public API takes it: a string, or an
/// array of content blocks
#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum DocumentContent {
    String(String),
    Blocks(Vec<InputContentBlock>),
}

impl<'de> Deserialize<'de> for DocumentContent {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Ok(
            match string_or_kind_nested(deserializer, "a string or an array of content blocks")? {
                StringOrBlocks::String(text) => Self::String(text),
                StringOrBlocks::Blocks(blocks) => Self::Blocks(blocks),
            },
        )
    }
}

/// Tool use block (in assistant messages)
#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
pub struct ToolUseBlock {
    /// Unique identifier for this tool use
    pub id: String,

    /// Name of the tool being used
    pub name: String,

    /// Input arguments for the tool
    pub input: Value,

    /// Cache control for this block
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControl>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub caller: Option<Box<ToolUseCaller>>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub toolset_name: Option<String>,
}

const _: fn(&ToolUseBlock) = |b| {
    let ToolUseBlock {
        id,
        name,
        input,
        cache_control: _,
        caller: _,
        toolset_name: _,
    } = b;
    let _: (&String, &String, &Value) = (id, name, input);
};

block_key_seed!(ToolUseKeySeed -> ToolUseField {
    0: "id" => Id,
    1: "name" => Name,
    2: "input" => Input,
    3: "cache_control" => CacheControl,
    4: "caller" => Caller,
    5: "toolset_name" => ToolsetName,
});

impl<'de> Deserialize<'de> for ToolUseBlock {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        const FIELDS: &[&str] = &[
            "id",
            "name",
            "input",
            "cache_control",
            "caller",
            "toolset_name",
        ];
        struct ToolUseBlockVisitor;

        impl<'de> Visitor<'de> for ToolUseBlockVisitor {
            type Value = ToolUseBlock;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("struct ToolUseBlock")
            }

            #[inline(never)]
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<ToolUseBlock, A::Error> {
                let id = seq.next_element()?.ok_or_else(|| {
                    de::Error::invalid_length(0, &"struct ToolUseBlock with 6 elements")
                })?;
                let name = seq.next_element()?.ok_or_else(|| {
                    de::Error::invalid_length(1, &"struct ToolUseBlock with 6 elements")
                })?;
                let input = seq.next_element()?.ok_or_else(|| {
                    de::Error::invalid_length(2, &"struct ToolUseBlock with 6 elements")
                })?;
                let cache_control = seq.next_element()?.ok_or_else(|| {
                    de::Error::invalid_length(3, &"struct ToolUseBlock with 6 elements")
                })?;
                let caller = seq.next_element()?.unwrap_or(None);
                let toolset_name = seq.next_element()?.unwrap_or(None);
                Ok(ToolUseBlock {
                    id,
                    name,
                    input,
                    cache_control,
                    caller,
                    toolset_name,
                })
            }

            fn visit_map<A: de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<ToolUseBlock, A::Error> {
                let mut seen = 0u8;
                let mut id = None;
                let mut name = None;
                let mut input = None;
                let mut cache_control = None;
                let mut caller = None;
                let mut toolset_name = None;

                while let Some(field) = map.next_key_seed(ToolUseKeySeed)? {
                    match field {
                        ToolUseField::Id => {
                            if id.is_some() {
                                return Err(block_dup("id"));
                            }
                            id = Some(map.next_value()?);
                        }
                        ToolUseField::Name => {
                            if name.is_some() {
                                return Err(block_dup("name"));
                            }
                            name = Some(map.next_value()?);
                        }
                        ToolUseField::Input => {
                            if input.is_some() {
                                return Err(block_dup("input"));
                            }
                            input = Some(map.next_value()?);
                        }
                        ToolUseField::CacheControl => {
                            if seen & 1 != 0 {
                                return Err(block_dup("cache_control"));
                            }
                            seen |= 1;
                            cache_control = map.next_value()?;
                        }
                        ToolUseField::Caller => {
                            if seen & 2 != 0 {
                                return Err(block_dup("caller"));
                            }
                            seen |= 2;
                            caller = map.next_value()?;
                        }
                        ToolUseField::ToolsetName => {
                            if seen & 4 != 0 {
                                return Err(block_dup("toolset_name"));
                            }
                            seen |= 4;
                            toolset_name = map.next_value()?;
                        }
                        ToolUseField::Ignore => {
                            map.next_value::<de::IgnoredAny>()?;
                        }
                    }
                }

                Ok(ToolUseBlock {
                    id: id.ok_or_else(|| block_missing("id"))?,
                    name: name.ok_or_else(|| block_missing("name"))?,
                    input: input.ok_or_else(|| block_missing("input"))?,
                    cache_control,
                    caller,
                    toolset_name,
                })
            }
        }

        deserializer.deserialize_struct("ToolUseBlock", FIELDS, ToolUseBlockVisitor)
    }
}

/// A running call can produce further results in later user turns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ToolResultStatus {
    Running,
    Completed,
    Failed,
}

/// Tool result block (in user messages)
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
pub struct ToolResultBlock {
    /// The ID of the tool use this is a result for
    pub tool_use_id: String,

    /// The result content (string or blocks)
    pub content: Option<ToolResultContent>,

    /// Whether this result indicates an error
    pub is_error: Option<bool>,

    /// Cache control for this block
    pub cache_control: Option<CacheControl>,

    pub status: Option<ToolResultStatus>,

    pub toolset_name: Option<String>,
}

const _: fn(&ToolResultBlock) = |b| {
    let ToolResultBlock {
        tool_use_id,
        content: _,
        is_error,
        cache_control: _,
        status: _,
        toolset_name: _,
    } = b;
    let _: (&String, &Option<bool>) = (tool_use_id, is_error);
};

block_key_seed!(ToolResultKeySeed -> ToolResultField {
    0: "tool_use_id" => ToolUseId,
    1: "content" => Content,
    2: "is_error" => IsError,
    3: "cache_control" => CacheControl,
    4: "status" => Status,
    5: "toolset_name" => ToolsetName,
});

impl<'de> Deserialize<'de> for ToolResultBlock {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        const FIELDS: &[&str] = &[
            "tool_use_id",
            "content",
            "is_error",
            "cache_control",
            "status",
            "toolset_name",
        ];
        struct ToolResultBlockVisitor;

        impl<'de> Visitor<'de> for ToolResultBlockVisitor {
            type Value = ToolResultBlock;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("struct ToolResultBlock")
            }

            #[inline(never)]
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<ToolResultBlock, A::Error> {
                let tool_use_id = seq.next_element()?.ok_or_else(|| {
                    de::Error::invalid_length(0, &"struct ToolResultBlock with 6 elements")
                })?;
                let content = seq.next_element()?.ok_or_else(|| {
                    de::Error::invalid_length(1, &"struct ToolResultBlock with 6 elements")
                })?;
                let is_error = seq.next_element()?.ok_or_else(|| {
                    de::Error::invalid_length(2, &"struct ToolResultBlock with 6 elements")
                })?;
                let cache_control = seq.next_element()?.ok_or_else(|| {
                    de::Error::invalid_length(3, &"struct ToolResultBlock with 6 elements")
                })?;
                let status = seq.next_element()?.unwrap_or(None);
                let toolset_name = seq.next_element()?.unwrap_or(None);
                Ok(ToolResultBlock {
                    tool_use_id,
                    content,
                    is_error,
                    cache_control,
                    status,
                    toolset_name,
                })
            }

            fn visit_map<A: de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<ToolResultBlock, A::Error> {
                let mut seen = 0u8;
                let mut tool_use_id = None;
                let mut content = None;
                let mut is_error = None;
                let mut cache_control = None;
                let mut status = None;
                let mut toolset_name = None;

                while let Some(field) = map.next_key_seed(ToolResultKeySeed)? {
                    match field {
                        ToolResultField::ToolUseId => {
                            if tool_use_id.is_some() {
                                return Err(block_dup("tool_use_id"));
                            }
                            tool_use_id = Some(map.next_value()?);
                        }
                        ToolResultField::Content => {
                            if seen & 1 != 0 {
                                return Err(block_dup("content"));
                            }
                            seen |= 1;
                            content = map.next_value()?;
                        }
                        ToolResultField::IsError => {
                            if seen & 2 != 0 {
                                return Err(block_dup("is_error"));
                            }
                            seen |= 2;
                            is_error = map.next_value()?;
                        }
                        ToolResultField::CacheControl => {
                            if seen & 4 != 0 {
                                return Err(block_dup("cache_control"));
                            }
                            seen |= 4;
                            cache_control = map.next_value()?;
                        }
                        ToolResultField::Status => {
                            if seen & 8 != 0 {
                                return Err(block_dup("status"));
                            }
                            seen |= 8;
                            status = map.next_value()?;
                        }
                        ToolResultField::ToolsetName => {
                            if seen & 16 != 0 {
                                return Err(block_dup("toolset_name"));
                            }
                            seen |= 16;
                            toolset_name = map.next_value()?;
                        }
                        ToolResultField::Ignore => {
                            map.next_value::<de::IgnoredAny>()?;
                        }
                    }
                }

                Ok(ToolResultBlock {
                    tool_use_id: tool_use_id.ok_or_else(|| block_missing("tool_use_id"))?,
                    content,
                    is_error,
                    cache_control,
                    status,
                    toolset_name,
                })
            }
        }

        deserializer.deserialize_struct("ToolResultBlock", FIELDS, ToolResultBlockVisitor)
    }
}

/// Tool result content (string or blocks)
#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum ToolResultContent {
    String(String),
    Blocks(Vec<ToolResultContentBlock>),
}

impl<'de> Deserialize<'de> for ToolResultContent {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Ok(
            match string_or_kind_nested(
                deserializer,
                "a string or an array of tool result content blocks",
            )? {
                StringOrBlocks::String(text) => Self::String(text),
                StringOrBlocks::Blocks(blocks) => Self::Blocks(blocks),
            },
        )
    }
}

crate::kind_read::by_kind! {
/// Content blocks allowed in tool results
#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ToolResultContentBlock {
    Text(TextBlock),
    Image(ImageBlock),
    Document(DocumentBlock),
    SearchResult(SearchResultBlock),
    /// A tool loaded by tool search (Claude Code's ToolSearch over deferred tools)
    ToolReference(ToolResultReferenceBlock),
    BrowserState(Map<String, Value>),
}
}

/// `tool_reference` inside a tool result: names a tool the search loaded
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ToolResultReferenceBlock {
    pub tool_name: String,
    pub cache_control: Option<CacheControl>,
}

/// Thinking block
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ThinkingBlock {
    /// The thinking content
    pub thinking: String,

    /// Signature for the thinking block; history echoed without one (the
    /// Anthropic Python SDK sends `null` or drops the field) reads as empty
    #[serde(default, deserialize_with = "null_as_empty")]
    pub signature: String,
}

fn null_as_empty<'de, D: Deserializer<'de>>(d: D) -> Result<String, D::Error> {
    Ok(Option::<String>::deserialize(d)?.unwrap_or_default())
}

/// Redacted thinking block
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct RedactedThinkingBlock {
    /// The encrypted/redacted data
    pub data: String,
}

/// Server tool use block
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ServerToolUseBlock {
    /// Unique identifier for this tool use
    pub id: String,

    /// Name of the server tool
    pub name: String,

    /// Input arguments for the tool
    pub input: Value,

    /// Cache control for this block
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControl>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub caller: Option<Box<ToolUseCaller>>,
}

/// A text item of a search result's content. The public API requires its
/// `type`, so it is written with it; an item read without one, as this build
/// wrote them before, reads as text.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SearchResultTextBlock {
    /// Block type (always "text")
    #[serde(rename = "type", default)]
    pub block_type: SearchResultTextType,

    #[serde(flatten)]
    pub text: TextBlock,
}

/// The `type` of a search result's text item: the public API defines only
/// `text`, so any other value fails to read.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum SearchResultTextType {
    #[default]
    Text,
}

/// Search result block
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SearchResultBlock {
    /// Source URL or identifier
    pub source: String,

    /// Title of the search result
    pub title: String,

    /// Content of the search result
    #[serde(deserialize_with = "crate::kind_read::fitted_vec")]
    pub content: Vec<SearchResultTextBlock>,

    /// Cache control for this block
    pub cache_control: Option<CacheControl>,

    /// Citations configuration
    pub citations: Option<CitationsConfig>,
}

/// Web search tool result block
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct WebSearchToolResultBlock {
    /// The tool use ID this result is for
    pub tool_use_id: String,

    /// The search results or error
    pub content: WebSearchToolResultContent,

    /// Cache control for this block
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControl>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub caller: Option<Box<ToolUseCaller>>,
}

/// Web search tool result content
#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum WebSearchToolResultContent {
    Results(Vec<WebSearchResultBlock>),
    Error(WebSearchToolResultError),
}

direct_de!(
    WebSearchToolResultContent, "WebSearchToolResultContent", "a list of web search results or a web search tool result error",
    #[serde(untagged)] enum { Results(Vec<WebSearchResultBlock>), Error(WebSearchToolResultError), },
    {
        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            enum First { B(WebSearchResultBlock), S(String) } struct Fv;
            impl<'de> de::DeserializeSeed<'de> for Fv { type Value = First; fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<First, D::Error> { d.deserialize_any(self) } }
            impl<'de> Visitor<'de> for Fv { type Value = First; fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result { f.write_str("result block or error type") } fn visit_str<E: de::Error>(self, s: &str) -> Result<First, E> { Ok(First::S(s.to_owned())) } fn visit_map<A: de::MapAccess<'de>>(self, m: A) -> Result<First, A::Error> { WebSearchResultBlock::deserialize(de::value::MapAccessDeserializer::new(m)).map(First::B) } fn visit_seq<A: SeqAccess<'de>>(self, s: A) -> Result<First, A::Error> { WebSearchResultBlock::deserialize(SeqAccessDeserializer::new(s)).map(First::B) } }
            match seq.next_element_seed(Fv)? { None => Ok(WebSearchToolResultContent::Results(Vec::new())), Some(First::S(error_type)) => { let h = seq.next_element_seed(crate::kind_read::Hold)?.ok_or_else(|| de::Error::invalid_length(1, &self))?; let error_code = direct_de!(@unit_enum WebSearchToolResultErrorCode, h)?; if seq.next_element_seed(crate::kind_read::Checked)?.is_some() { return Err(de::Error::invalid_length(3, &self)); } Ok(WebSearchToolResultContent::Error(WebSearchToolResultError { error_type, error_code })) } Some(First::B(b)) => { let mut items = Vec::with_capacity(seq.size_hint().map_or(1, |n| n.saturating_add(1).min(1024 * 1024 / size_of::<WebSearchResultBlock>().max(1)))); items.push(b); while let Some(item) = seq.next_element()? { items.push(item); } items.shrink_to_fit(); Ok(WebSearchToolResultContent::Results(items)) } }
        }
        fn visit_map<A: de::MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> { fn code<'de, D: Deserializer<'de>>(d: D) -> Result<WebSearchToolResultErrorCode, D::Error> { let h = de::DeserializeSeed::deserialize(crate::kind_read::Hold, d)?; direct_de!(@unit_enum WebSearchToolResultErrorCode, h) } #[derive(Deserialize)] struct ErrFields { #[serde(rename = "type")] error_type: String, #[serde(deserialize_with = "code")] error_code: WebSearchToolResultErrorCode } ErrFields::deserialize(de::value::MapAccessDeserializer::new(map)).map(|e| WebSearchToolResultContent::Error(WebSearchToolResultError { error_type: e.error_type, error_code: e.error_code })) }
    }
);

/// Web search result block
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct WebSearchResultBlock {
    /// Block type (always "web_search_result"). The public API writes it on
    /// every result and requires it on a replayed one, so a result read
    /// without it is written with it.
    #[serde(rename = "type", default = "WebSearchResultBlock::default_type")]
    pub block_type: String,

    /// Title of the search result
    pub title: String,

    /// URL of the search result
    pub url: String,

    /// Encrypted content
    pub encrypted_content: String,

    /// Page age, null when the search does not know it, as the public API
    /// writes it
    #[serde(default)]
    pub page_age: Option<String>,
}

impl WebSearchResultBlock {
    fn default_type() -> String {
        "web_search_result".to_string()
    }
}

/// Web search tool result error
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct WebSearchToolResultError {
    #[serde(rename = "type")]
    pub error_type: String,
    pub error_code: WebSearchToolResultErrorCode,
}

/// Web search tool result error codes
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WebSearchToolResultErrorCode {
    InvalidToolInput,
    Unavailable,
    MaxUsesExceeded,
    TooManyRequests,
    QueryTooLong,
    RequestTooLarge,
}

/// Cache control configuration
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CacheControl {
    Ephemeral {
        #[serde(skip_serializing_if = "Option::is_none")]
        ttl: Option<CacheTtl>,
    },
}

/// Lifetimes supported by ephemeral prompt caching.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, schemars::JsonSchema)]
pub enum CacheTtl {
    #[serde(rename = "5m")]
    FiveMinutes,
    #[serde(rename = "1h")]
    OneHour,
}

/// Citations configuration
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CitationsConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
}

/// Citation types
// `Serialize` is hand-written below (kept out of `///` for OpenAPI schema).
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
#[expect(
    clippy::enum_variant_names,
    reason = "variant names match the OpenAI API citation type discriminators (char_location, page_location, etc.)"
)]
pub enum Citation {
    CharLocation(CharLocationCitation),
    PageLocation(PageLocationCitation),
    ContentBlockLocation(ContentBlockLocationCitation),
    WebSearchResultLocation(WebSearchResultLocationCitation),
    SearchResultLocation(SearchResultLocationCitation),
}

/// Character location citation
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CharLocationCitation {
    pub cited_text: String,
    pub document_index: u32,
    pub document_title: Option<String>,
    pub start_char_index: u32,
    pub end_char_index: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file_id: Option<String>,
}

/// Page location citation
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PageLocationCitation {
    pub cited_text: String,
    pub document_index: u32,
    pub document_title: Option<String>,
    pub start_page_number: u32,
    pub end_page_number: u32,
}

/// Content block location citation
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ContentBlockLocationCitation {
    pub cited_text: String,
    pub document_index: u32,
    pub document_title: Option<String>,
    pub start_block_index: u32,
    pub end_block_index: u32,
}

/// Web search result location citation
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct WebSearchResultLocationCitation {
    pub cited_text: String,
    pub url: String,
    pub title: Option<String>,
    pub encrypted_index: String,
}

/// Search result location citation
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SearchResultLocationCitation {
    pub cited_text: String,
    pub search_result_index: u32,
    pub source: String,
    pub title: Option<String>,
    pub start_block_index: u32,
    pub end_block_index: u32,
}

/// Tool definition
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
#[expect(
    clippy::enum_variant_names,
    reason = "ToolSearch matches Anthropic API naming"
)]
#[schemars(rename = "MessagesTool")]
pub enum Tool {
    /// MCP toolset definition
    McpToolset(McpToolset),
    /// Custom tool definition (must come before ToolSearch: CustomTool requires
    /// `input_schema` which acts as a discriminator — ToolSearchTool JSON lacks
    /// it and falls through, while CustomTool JSON with "type" would incorrectly
    /// match ToolSearchTool's less-restrictive shape if tried first)
    Custom(CustomTool),
    /// Tool search tool, and every other Anthropic-defined tool: a tool with a
    /// `type` and a `name` and no `input_schema` that reads as one reads here,
    /// its configuration kept in [`ToolSearchTool::extra`].
    ToolSearch(ToolSearchTool),
    /// Anthropic toolsets have a type and optional configuration, with no name.
    BuiltinToolset(BuiltinToolset),
    /// Bash tool (computer use)
    Bash(BashTool),
    /// Text editor tool (computer use)
    TextEditor(TextEditorTool),
    /// Web search tool
    WebSearch(WebSearchTool),
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type")]
pub enum BuiltinToolset {
    #[serde(rename = "browser_toolset_20260801")]
    Browser(Map<String, Value>),
    #[serde(rename = "computer_toolset_20260801")]
    Computer(Map<String, Value>),
}

/// Custom tool definition
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CustomTool {
    /// Name of the tool
    pub name: String,

    /// Optional type (defaults to "custom")
    #[serde(rename = "type")]
    pub tool_type: Option<String>,

    /// Description of what this tool does
    pub description: Option<String>,

    /// JSON schema for the tool's input
    pub input_schema: InputSchema,

    /// Whether to defer loading this tool
    pub defer_loading: Option<bool>,

    /// Cache control for this tool
    pub cache_control: Option<CacheControl>,

    /// The public API's further tool fields (`strict`, `input_examples`, ...),
    /// forwarded as written; validation refuses any other field.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

// The maps keep the client's key order: the schema is rendered into the prompt, so a reordered
// schema changes the prompt and its prefix-cache key.
/// JSON Schema for tool input
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct InputSchema {
    #[serde(rename = "type")]
    pub schema_type: String,

    pub properties: Option<Map<String, Value>>,

    pub required: Option<Vec<String>>,

    /// Additional properties can be stored here
    #[serde(flatten)]
    pub additional: Map<String, Value>,
}

impl From<InputSchema> for Value {
    /// The schema as the JSON object a chat tool's `parameters` holds: the
    /// properties and the additional fields move in, the `type` and the
    /// `required` names are written as the strings they are.
    fn from(schema: InputSchema) -> Self {
        let mut object = Map::new();
        object.insert("type".to_string(), Value::String(schema.schema_type));
        if let Some(properties) = schema.properties {
            object.insert("properties".to_string(), Value::Object(properties));
        }
        if let Some(required) = schema.required {
            object.insert(
                "required".to_string(),
                Value::Array(required.into_iter().map(Value::String).collect()),
            );
        }
        object.extend(schema.additional);
        Value::Object(object)
    }
}

impl From<&InputSchema> for Value {
    /// The same object from a borrowed schema: its fields are copied once, as
    /// a caller that keeps its schema must.
    fn from(schema: &InputSchema) -> Self {
        Self::from(schema.clone())
    }
}

impl From<CustomTool> for common::Tool {
    /// The chat tool a custom tool reads as: a function with the input
    /// schema as its parameters; the name, the description and the schema
    /// move in.
    fn from(tool: CustomTool) -> Self {
        Self {
            tool_type: "function".to_string(),
            function: common::Function {
                name: tool.name,
                description: tool.description,
                parameters: Some(Value::from(tool.input_schema)),
                strict: None,
                extra: Default::default(),
            },
        }
    }
}

impl From<&CustomTool> for common::Tool {
    /// The same tool from a borrowed custom tool: the name, the description
    /// and the schema are copied once; the fields a chat tool does not carry
    /// (`extra`, `cache_control`, ...) are not.
    fn from(tool: &CustomTool) -> Self {
        Self::from(CustomTool {
            name: tool.name.clone(),
            tool_type: None,
            description: tool.description.clone(),
            input_schema: tool.input_schema.clone(),
            defer_loading: None,
            cache_control: None,
            extra: Map::new(),
        })
    }
}

/// The custom tools among `tools` as chat tools, in order; the other kinds
/// render and parse through their own paths.
pub fn chat_tools(tools: &[Tool]) -> Vec<common::Tool> {
    tools
        .iter()
        .filter_map(|tool| match tool {
            Tool::Custom(custom) => Some(common::Tool::from(custom)),
            _ => None,
        })
        .collect()
}

/// The custom tools among the owned `tools` as chat tools, in order: their
/// names, descriptions and schemas move into the chat tools instead of being
/// copied; the other kinds are dropped here, as [`chat_tools`] leaves them out.
pub fn into_chat_tools(tools: Vec<Tool>) -> Vec<common::Tool> {
    tools
        .into_iter()
        .filter_map(|tool| match tool {
            Tool::Custom(custom) => Some(common::Tool::from(custom)),
            _ => None,
        })
        .collect()
}

/// Bash tool for computer use
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct BashTool {
    #[serde(rename = "type")]
    pub tool_type: String, // "bash_20250124"

    pub name: String, // "bash"

    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControl>,
}

/// Text editor tool for computer use
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TextEditorTool {
    #[serde(rename = "type")]
    pub tool_type: String, // "text_editor_20250124", etc.

    pub name: String, // "str_replace_editor"

    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControl>,
}

/// Web search tool
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct WebSearchTool {
    #[serde(rename = "type")]
    pub tool_type: String, // "web_search_20250305"

    pub name: String, // "web_search"

    pub allowed_domains: Option<Vec<String>>,

    pub blocked_domains: Option<Vec<String>>,

    pub max_uses: Option<u32>,

    pub user_location: Option<UserLocation>,

    pub cache_control: Option<CacheControl>,
}

/// User location for web search
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct UserLocation {
    #[serde(rename = "type")]
    pub location_type: String, // "approximate"

    pub city: Option<String>,

    pub region: Option<String>,

    pub country: Option<String>,

    pub timezone: Option<String>,
}

/// How the model should use the provided tools
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
#[schemars(rename = "MessagesToolChoice")]
pub enum ToolChoice {
    /// The model will automatically decide whether to use tools
    Auto {
        disable_parallel_tool_use: Option<bool>,
    },
    /// The model will use any available tools
    Any {
        disable_parallel_tool_use: Option<bool>,
    },
    /// The model will use the specified tool
    Tool {
        name: String,
        disable_parallel_tool_use: Option<bool>,
    },
    /// The model will not use tools
    None,
}

impl ToolChoice {
    /// Whether the choice turns parallel tool use off (`disable_parallel_tool_use: true`).
    pub fn disables_parallel_tool_use(&self) -> bool {
        matches!(
            self,
            Self::Auto {
                disable_parallel_tool_use: Some(true)
            } | Self::Any {
                disable_parallel_tool_use: Some(true)
            } | Self::Tool {
                disable_parallel_tool_use: Some(true),
                ..
            }
        )
    }
}

impl From<&ToolChoice> for common::ToolChoice {
    /// The chat tool choice a Messages choice reads as: `auto`, `required` for
    /// `any`, the named function, `none`.
    fn from(choice: &ToolChoice) -> Self {
        match choice {
            ToolChoice::Auto { .. } => Self::Value(common::ToolChoiceValue::Auto),
            ToolChoice::Any { .. } => Self::Value(common::ToolChoiceValue::Required),
            ToolChoice::Tool { name, .. } => Self::Function {
                tool_type: "function".to_string(),
                function: common::FunctionChoice { name: name.clone() },
            },
            ToolChoice::None => Self::Value(common::ToolChoiceValue::None),
        }
    }
}

/// Configuration for extended thinking
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ThinkingConfig {
    /// Enable extended thinking
    Enabled {
        /// Optional budget in tokens for thinking (minimum 1024 when provided)
        budget_tokens: Option<u32>,
        /// How thinking content is returned in the response.
        display: Option<ThinkingDisplay>,
        block_binding: Option<Box<Value>>,
    },
    /// Disable extended thinking
    Disabled,
    /// Let the model decide when and how much to think. Required on Opus 4.7.
    Adaptive {
        /// How thinking content is returned in the response.
        /// Defaults vary by model (Opus 4.7 / Mythos default to `Omitted`; others to `Summarized`).
        display: Option<ThinkingDisplay>,
        block_binding: Option<Box<Value>>,
    },
    /// No thinking up front; the model may think between its tool calls.
    /// The public API takes `type` alone here: the `/v1/messages` request
    /// validation (`messages_validation`) refuses any other field, which is
    /// why the variant keeps what else was sent instead of letting the
    /// reader drop it (`count_tokens` runs no thinking validation, this rule
    /// and the budget floor alike, and counts the request as read). Where
    /// the gateway renders the prompt (the gRPC path) the shape reads as
    /// thinking off; the HTTP relay hands it to the engine's own
    /// `/v1/messages` as written, for the engine's reading.
    BetweenTools {
        /// Every field beside `type`, for the validation to refuse.
        #[serde(flatten, default, skip_serializing_if = "Map::is_empty")]
        other: Map<String, Value>,
    },
}

impl ThinkingConfig {
    /// `enabled` and `adaptive` ask for thinking, `disabled` and
    /// `between_tools` (no thinking up front) turn it off.
    pub fn enabled(&self) -> bool {
        matches!(self, Self::Enabled { .. } | Self::Adaptive { .. })
    }

    /// The `display` the block states, under `enabled` and `adaptive` alike;
    /// `disabled` and `between_tools` state none.
    pub fn display(&self) -> Option<ThinkingDisplay> {
        match self {
            Self::Enabled { display, .. } | Self::Adaptive { display, .. } => *display,
            Self::Disabled | Self::BetweenTools { .. } => None,
        }
    }
}

/// How thinking content is returned in API responses: the documented set,
/// `summarized`, `omitted`, `titles` and `updates` (the beta value that returns the
/// model's progress notes between tool calls). What each value returns from
/// the gateway is [`ThinkingDisplay::returns_text`]'s to say.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ThinkingDisplay {
    /// Thinking blocks carry readable reasoning text: a summary where the
    /// provider writes one, the reasoning itself here
    Summarized,
    /// Thinking blocks return an empty text; the block and its signature
    /// still arrive
    Omitted,
    /// As `omitted`, with the model's progress notes between tool calls as
    /// short thinking blocks (beta `thinking-display-updates-2026-08-18`);
    /// the reasoning as it arrives here
    Updates,
    /// Backends without title generation must withhold the reasoning text.
    Titles,
}

impl ThinkingDisplay {
    /// The documented values by wire name, in the order a refusal lists them.
    const VALUES: [(&'static str, Self); 4] = [
        ("summarized", Self::Summarized),
        ("omitted", Self::Omitted),
        ("updates", Self::Updates),
        ("titles", Self::Titles),
    ];

    /// The set as a refusal lists it.
    const EXPECTED: &'static str = "one of `summarized`, `omitted`, `updates`, `titles`";

    /// Engines return raw reasoning for `summarized` and `updates`. They generate
    /// no titles, so `titles` and `omitted` keep the signature and usage but hide the text.
    pub fn returns_text(self) -> bool {
        !matches!(self, Self::Omitted | Self::Titles)
    }
}

/// A `display` outside the documented set is refused with the field's name:
/// serde's words for the derived enum would read `thinking: unknown
/// variant`, the same as for a `thinking.type` outside its own set. The
/// refusal still opens with serde's words, so the public `code` follows
/// them (`invalid_value`, `invalid_type`).
impl<'de> Deserialize<'de> for ThinkingDisplay {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct DisplayVisitor;

        impl Visitor<'_> for DisplayVisitor {
            type Value = ThinkingDisplay;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(ThinkingDisplay::EXPECTED)
            }

            fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
                ThinkingDisplay::VALUES
                    .iter()
                    .find(|(name, _)| *name == value)
                    .map(|(_, display)| *display)
                    .ok_or_else(|| {
                        E::custom(format!(
                            "unknown variant `{value}` for `thinking.display`, expected {}",
                            ThinkingDisplay::EXPECTED
                        ))
                    })
            }
        }

        deserializer.deserialize_str(DisplayVisitor)
    }
}

// Distinct const slots give each hot field a single monomorphized
// `SerializeStruct::serialize_field` site so LLVM inlines the field write and
// folds `State::First`/`State::Rest` away without changing serialized output.
#[repr(transparent)]
struct SerSlot<const SLOT: u8, T, const B: u8 = 0>(T);

impl<const SLOT: u8, T: Serialize, const B: u8> Serialize for SerSlot<SLOT, T, B> {
    #[inline(always)]
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.serialize(serializer)
    }
}

#[repr(transparent)]
struct SerSome<const SLOT: u8, T, const B: u8 = 0>(T);

impl<const SLOT: u8, T: Serialize, const B: u8> Serialize for SerSome<SLOT, T, B> {
    #[inline(always)]
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_some(&self.0)
    }
}

macro_rules! ser_obj {
    ($ser:expr, $name:literal; $($k:literal => $v:expr),+ $(,)?) => {{
        let mut s = $ser.serialize_struct($name, 0usize $(+ { let _ = $k; 1 })+)?;
        $(s.serialize_field($k, $v)?;)+
        s.end()
    }};
}

#[repr(transparent)]
struct SerContentSlice<'a, const B: u8 = 1>(&'a [ContentBlock]);

impl<const B: u8> Serialize for SerContentSlice<'_, B> {
    #[inline(always)]
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(self.0.len()))?;
        for block in self.0 {
            seq.serialize_element(&SerFullBlock::<B>(block))?;
        }
        seq.end()
    }
}

macro_rules! ser_ref {
    ($name:ident < $t:ty > |$v:ident, $s:ident| $body:expr) => {
        #[repr(transparent)]
        struct $name<'a>(&'a $t);
        impl Serialize for $name<'_> {
            #[inline(always)]
            fn serialize<S: serde::Serializer>(&self, $s: S) -> Result<S::Ok, S::Error> {
                let $v = self.0;
                $body
            }
        }
    };
}

#[inline(always)]
fn is_fast_block(b: &ContentBlock) -> bool {
    matches!(
        b,
        ContentBlock::Text {
            citations: None,
            ..
        } | ContentBlock::Thinking { .. }
            | ContentBlock::ToolUse {
                caller: ToolUseCaller::Direct,
                ..
            }
    )
}

struct SerDirectCaller<const B: u8 = 0>;
impl<const B: u8> Serialize for SerDirectCaller<B> {
    #[inline(always)]
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        ser_obj!(s, "ToolUseCaller"; "type" => &SerSlot::<50, _, B>("direct"))
    }
}

#[repr(transparent)]
struct SerFastBlock<'a, const B: u8 = 0>(&'a ContentBlock);
impl<const B: u8> Serialize for SerFastBlock<'_, B> {
    #[inline(always)]
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use ContentBlock as Cb;
        match self.0 {
            Cb::Text { text, .. } => {
                let mut st = s.serialize_struct("ContentBlock", 2)?;
                st.serialize_field("type", &SerSlot::<51, _, B>("text"))?;
                st.serialize_field("text", &SerSlot::<52, _, B>(text.as_str()))?;
                st.skip_field("citations")?;
                st.end()
            }
            Cb::Thinking {
                thinking,
                signature,
            } => {
                ser_obj!(s, "ContentBlock"; "type" => &SerSlot::<53, _, B>("thinking"), "thinking" => &SerSlot::<54, _, B>(thinking.as_str()), "signature" => &SerSlot::<55, _, B>(signature.as_str()))
            }
            Cb::ToolUse {
                id, name, input, ..
            } => {
                ser_obj!(s, "ContentBlock"; "type" => &SerSlot::<56, _, B>("tool_use"), "id" => &SerSlot::<57, _, B>(id.as_str()), "name" => &SerSlot::<58, _, B>(name.as_str()), "input" => &SerSlot::<59, _, B>(input), "caller" => &SerSlot::<60, _, B>(SerDirectCaller::<B>))
            }
            _ => s.serialize_unit(),
        }
    }
}

#[repr(transparent)]
struct SerFullBlock<'a, const B: u8 = 1>(&'a ContentBlock);
impl<const B: u8> Serialize for SerFullBlock<'_, B> {
    #[inline(always)]
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use ContentBlock as Cb;
        match self.0 {
            b if is_fast_block(b) => SerFastBlock::<B>(b).serialize(s),
            Cb::Text {
                text,
                citations: Some(c),
            } => {
                ser_obj!(s, "ContentBlock"; "type" => &SerSlot::<8, _, B>("text"), "text" => &SerSlot::<9, _, B>(text.as_str()), "citations" => &SerSome::<39, _, B>(c.as_slice()))
            }
            Cb::ToolUse {
                id,
                name,
                input,
                caller,
            } => {
                ser_obj!(s, "ContentBlock"; "type" => &SerSlot::<13, _, B>("tool_use"), "id" => &SerSlot::<14, _, B>(id.as_str()), "name" => &SerSlot::<15, _, B>(name.as_str()), "input" => &SerSlot::<31, _, B>(input), "caller" => &SerSlot::<32, _, B>(caller))
            }
            b => serialize_cold_content_block(b, s),
        }
    }
}

ser_ref!(SerFastContentSlice<[ContentBlock]> |slice, s| {
    let mut seq = s.serialize_seq(Some(slice.len()))?;
    for block in slice {
        seq.serialize_element(&SerFastBlock::<0>(block))?;
    }
    seq.end()
});

#[repr(transparent)]
struct SerUsage<'a, const B: u8>(&'a Usage);
impl<const B: u8> Serialize for SerUsage<'_, B> {
    #[inline(always)]
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.0.serialize_with::<B, _>(s)
    }
}

ser_ref!(SerFullMessage<Message> |m, s| m.serialize_fields::<2, _, _, _>(SerContentSlice::<3>(&m.content), &m.usage, s));

macro_rules! ser_cit {
    ($s:expr, $ty:ident ($c:ident) { $($f:ident),+ } => $name:literal; $($k:literal => $v:expr),+ $(; opt $ok:literal => $ov:expr, $slot:literal)?) => {{
        let $ty { $($f: _),+ } = $c;
        let len = 0usize $(+ { let _ = $k; 1 })+ $(+ usize::from($ov.is_some()))?;
        let mut st = $s.serialize_struct($name, len)?;
        $(st.serialize_field($k, $v)?;)+
        $(if let Some(v) = $ov { st.serialize_field($ok, &SerSome::<$slot, _>(v))?; } else { st.skip_field($ok)?; })?
        st.end()
    }};
}

impl Serialize for Citation {
    #[inline]
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::CharLocation(c) => {
                ser_cit!(s, CharLocationCitation(c) { cited_text, document_index, document_title, start_char_index, end_char_index, file_id } => "CharLocationCitation"; "type" => &SerSlot::<84, _>("char_location"), "cited_text" => &SerSlot::<85, _>(c.cited_text.as_str()), "document_index" => &SerSlot::<86, _>(c.document_index), "document_title" => &SerSlot::<87, _>(c.document_title.as_deref()), "start_char_index" => &SerSlot::<88, _>(c.start_char_index), "end_char_index" => &SerSlot::<89, _>(c.end_char_index); opt "file_id" => c.file_id.as_deref(), 90)
            }
            Self::PageLocation(c) => {
                ser_cit!(s, PageLocationCitation(c) { cited_text, document_index, document_title, start_page_number, end_page_number } => "PageLocationCitation"; "type" => &SerSlot::<110, _>("page_location"), "cited_text" => &SerSlot::<111, _>(c.cited_text.as_str()), "document_index" => &SerSlot::<112, _>(c.document_index), "document_title" => &SerSlot::<113, _>(c.document_title.as_deref()), "start_page_number" => &SerSlot::<114, _>(c.start_page_number), "end_page_number" => &SerSlot::<115, _>(c.end_page_number))
            }
            Self::ContentBlockLocation(c) => {
                ser_cit!(s, ContentBlockLocationCitation(c) { cited_text, document_index, document_title, start_block_index, end_block_index } => "ContentBlockLocationCitation"; "type" => &SerSlot::<116, _>("content_block_location"), "cited_text" => &SerSlot::<117, _>(c.cited_text.as_str()), "document_index" => &SerSlot::<118, _>(c.document_index), "document_title" => &SerSlot::<119, _>(c.document_title.as_deref()), "start_block_index" => &SerSlot::<120, _>(c.start_block_index), "end_block_index" => &SerSlot::<121, _>(c.end_block_index))
            }
            Self::WebSearchResultLocation(c) => {
                ser_cit!(s, WebSearchResultLocationCitation(c) { cited_text, url, title, encrypted_index } => "WebSearchResultLocationCitation"; "type" => &SerSlot::<122, _>("web_search_result_location"), "cited_text" => &SerSlot::<123, _>(c.cited_text.as_str()), "url" => &SerSlot::<124, _>(c.url.as_str()), "title" => &SerSlot::<125, _>(c.title.as_deref()), "encrypted_index" => &SerSlot::<126, _>(c.encrypted_index.as_str()))
            }
            Self::SearchResultLocation(c) => {
                ser_cit!(s, SearchResultLocationCitation(c) { cited_text, search_result_index, source, title, start_block_index, end_block_index } => "SearchResultLocationCitation"; "type" => &SerSlot::<127, _>("search_result_location"), "cited_text" => &SerSlot::<128, _>(c.cited_text.as_str()), "search_result_index" => &SerSlot::<129, _>(c.search_result_index), "source" => &SerSlot::<130, _>(c.source.as_str()), "title" => &SerSlot::<131, _>(c.title.as_deref()), "start_block_index" => &SerSlot::<132, _>(c.start_block_index), "end_block_index" => &SerSlot::<133, _>(c.end_block_index))
            }
        }
    }
}

/// Response message from the API
// `Serialize` is hand-written below (kept out of `///` for OpenAPI schema).
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
pub struct Message {
    /// Unique object identifier
    pub id: String,

    /// Object type (always "message")
    #[serde(rename = "type")]
    pub message_type: String,

    /// Conversational role (always "assistant")
    pub role: String,

    /// Content generated by the model
    pub content: Vec<ContentBlock>,

    /// The model that generated the message
    pub model: String,

    /// The reason the model stopped generating
    pub stop_reason: Option<StopReason>,

    /// Which custom stop sequence was generated (if any)
    pub stop_sequence: Option<String>,

    /// Details of the stop when the stop reason carries any; null otherwise
    /// (the public API always writes the key).
    pub stop_details: Option<Value>,

    /// Billing and rate-limit usage
    pub usage: Usage,

    /// The code-execution container of the turn when one ran; null otherwise
    /// (the public API always writes the key).
    pub container: Option<Value>,
}

impl Message {
    #[inline(always)]
    fn serialize_fields<const B: u8, C: Serialize, U: Serialize, S: serde::Serializer>(
        &self,
        c: C,
        u: U,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        let Self {
            id,
            message_type,
            role,
            content: _,
            model,
            stop_reason,
            stop_sequence,
            stop_details,
            usage: _,
            container,
        } = self;
        ser_obj!(s, "Message";
            "id" => &SerSlot::<0, _, B>(id.as_str()),
            "type" => &SerSlot::<1, _, B>(message_type.as_str()),
            "role" => &SerSlot::<2, _, B>(role.as_str()),
            "content" => &c,
            "model" => &SerSlot::<3, _, B>(model.as_str()),
            "stop_reason" => &SerSlot::<4, _, B>(stop_reason.as_ref()),
            "stop_sequence" => &SerSlot::<5, _, B>(stop_sequence.as_deref()),
            "stop_details" => &SerSlot::<6, _, B>(stop_details.as_ref()),
            "usage" => &SerSlot::<34, _, B>(u),
            "container" => &SerSlot::<7, _, B>(container.as_ref()),
        )
    }
}

#[inline(never)]
fn serialize_message_full<S: serde::Serializer>(msg: &Message, s: S) -> Result<S::Ok, S::Error> {
    msg.serialize_fields::<1, _, _, _>(SerContentSlice::<1>(&msg.content), &msg.usage, s)
}

impl Serialize for Message {
    #[inline(always)]
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        if self.content.iter().all(is_fast_block) {
            let (c, u) = (
                SerFastContentSlice(&self.content),
                SerUsage::<0>(&self.usage),
            );
            self.serialize_fields::<0, _, _, _>(c, u, s)
        } else {
            serialize_message_full(self, s)
        }
    }
}

/// Output content block types
// `Serialize` is hand-written below (kept out of `///` for OpenAPI schema).
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentBlock {
    /// Text content
    Text {
        text: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        citations: Option<Vec<Citation>>,
    },
    /// Tool use by the model
    ToolUse {
        id: String,
        name: String,
        input: Value,
        /// Who issued the call, as the public API reports it on every
        /// `tool_use` block (the model itself for a call the gateway builds).
        #[serde(default)]
        caller: ToolUseCaller,
    },
    /// Thinking content
    Thinking { thinking: String, signature: String },
    /// Redacted thinking content
    RedactedThinking { data: String },
    /// Server tool use
    ServerToolUse {
        id: String,
        name: String,
        input: Value,
    },
    /// Web search tool result
    WebSearchToolResult {
        tool_use_id: String,
        content: WebSearchToolResultContent,
    },
    /// Tool search tool result
    ToolSearchToolResult {
        tool_use_id: String,
        content: ToolSearchToolResultContent,
    },
    /// Tool reference (returned by tool search)
    ToolReference {
        tool_name: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        description: Option<String>,
    },
    /// MCP tool use (beta) - model requesting tool execution via MCP
    McpToolUse {
        id: String,
        name: String,
        server_name: String,
        input: Value,
    },
    /// MCP tool result (beta) - result from MCP tool execution
    McpToolResult {
        tool_use_id: String,
        content: Option<ToolResultContent>,
        is_error: Option<bool>,
    },
    /// A block this build does not read, kept as the upstream sent it: an
    /// upstream answer must parse whatever block the public API adds (a web
    /// fetch or code execution result, a container upload, ...), and leave
    /// with the same object. Only a JSON object reads here, as a content block
    /// is always one.
    #[serde(untagged, deserialize_with = "deserialize_block_object")]
    Other(Value),
}

#[inline(never)]
fn serialize_cold_content_block<S: serde::Serializer>(
    block: &ContentBlock,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    match block {
        ContentBlock::RedactedThinking { data } => {
            ser_obj!(serializer, "ContentBlock"; "type" => &SerSlot::<91, _>("redacted_thinking"), "data" => &SerSlot::<92, _>(data.as_str()))
        }
        ContentBlock::ServerToolUse { id, name, input } => {
            ser_obj!(serializer, "ContentBlock"; "type" => "server_tool_use", "id" => id, "name" => name, "input" => input)
        }
        ContentBlock::WebSearchToolResult {
            tool_use_id,
            content,
        } => {
            ser_obj!(serializer, "ContentBlock"; "type" => "web_search_tool_result", "tool_use_id" => tool_use_id, "content" => content)
        }
        ContentBlock::ToolSearchToolResult {
            tool_use_id,
            content,
        } => {
            ser_obj!(serializer, "ContentBlock"; "type" => "tool_search_tool_result", "tool_use_id" => tool_use_id, "content" => content)
        }
        ContentBlock::ToolReference {
            tool_name,
            description,
        } => {
            let mut s = serializer
                .serialize_struct("ContentBlock", 2 + usize::from(description.is_some()))?;
            s.serialize_field("type", "tool_reference")?;
            s.serialize_field("tool_name", tool_name)?;
            if description.is_some() {
                s.serialize_field("description", description)?;
            } else {
                s.skip_field("description")?;
            }
            s.end()
        }
        ContentBlock::McpToolUse {
            id,
            name,
            server_name,
            input,
        } => {
            ser_obj!(serializer, "ContentBlock"; "type" => "mcp_tool_use", "id" => id, "name" => name, "server_name" => server_name, "input" => input)
        }
        ContentBlock::McpToolResult {
            tool_use_id,
            content,
            is_error,
        } => {
            ser_obj!(serializer, "ContentBlock"; "type" => "mcp_tool_result", "tool_use_id" => tool_use_id, "content" => content, "is_error" => is_error)
        }
        ContentBlock::Other(value) => value.serialize(serializer),
        ContentBlock::Text { .. }
        | ContentBlock::ToolUse { .. }
        | ContentBlock::Thinking { .. } => block.serialize(serializer),
    }
}

impl Serialize for ContentBlock {
    #[inline(never)]
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Text { text, citations } => {
                let mut s = serializer
                    .serialize_struct("ContentBlock", 2 + usize::from(citations.is_some()))?;
                s.serialize_field("type", &SerSlot::<8, _>("text"))?;
                s.serialize_field("text", &SerSlot::<9, _>(text.as_str()))?;
                if citations.is_some() {
                    s.serialize_field("citations", citations)?;
                } else {
                    s.skip_field("citations")?;
                }
                s.end()
            }
            Self::Thinking {
                thinking,
                signature,
            } => {
                ser_obj!(serializer, "ContentBlock"; "type" => &SerSlot::<10, _>("thinking"), "thinking" => &SerSlot::<11, _>(thinking.as_str()), "signature" => &SerSlot::<12, _>(signature.as_str()))
            }
            Self::ToolUse {
                id,
                name,
                input,
                caller,
            } => {
                ser_obj!(serializer, "ContentBlock"; "type" => &SerSlot::<13, _>("tool_use"), "id" => &SerSlot::<14, _>(id.as_str()), "name" => &SerSlot::<15, _>(name.as_str()), "input" => input, "caller" => &SerSlot::<32, _>(caller))
            }
            _ => serialize_cold_content_block(self, serializer),
        }
    }
}

/// A content block of a kind this build does not read: any JSON object, and
/// nothing else.
fn deserialize_block_object<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Value, D::Error> {
    let block = Value::deserialize(deserializer)?;
    if block.is_object() {
        Ok(block)
    } else {
        Err(de::Error::custom("a content block is a JSON object"))
    }
}

/// The caller of a `tool_use` block, as the public API reports it: the model
/// itself (`{"type": "direct"}`) or a server tool that issued the call.
// `Serialize` is hand-written below (kept out of `///` for OpenAPI schema).
#[derive(Debug, Clone, Default, PartialEq, Eq, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ToolUseCaller {
    /// The model issued the call.
    #[default]
    Direct,
    /// A code-execution server tool issued the call.
    #[serde(rename = "code_execution_20250825")]
    CodeExecution20250825 { tool_id: String },
    /// A caller kind this build does not know, kept as the upstream sent it:
    /// a `tool_use` block of an upstream answer must parse whatever caller the
    /// public API adds later, and leave with the same object.
    #[serde(untagged)]
    Other(Value),
}

direct_de!(
    ToolUseCaller, "ToolUseCaller", "a tool use caller",
    #[serde(tag = "type", rename_all = "snake_case")] enum { Direct, #[serde(rename = "code_execution_20250825")] CodeExecution20250825 { tool_id: String }, #[serde(untagged)] Other(Value), }, {
        fn visit_bool<E: de::Error>(self, v: bool) -> Result<Self::Value, E> { Ok(ToolUseCaller::Other(v.into())) } fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> { Ok(ToolUseCaller::Other(v.into())) } fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> { Ok(ToolUseCaller::Other(v.into())) } fn visit_f64<E: de::Error>(self, v: f64) -> Result<Self::Value, E> { Ok(ToolUseCaller::Other(serde_json::Number::from_f64(v).map_or(Value::Null, Value::Number))) } fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> { Ok(ToolUseCaller::Other(Value::String(v.to_owned()))) } fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> { Ok(ToolUseCaller::Other(Value::Null)) }
        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let Some(v0) = seq.next_element::<Value>()? else { return Ok(ToolUseCaller::Other(Value::Array(Vec::new()))); }; let v1 = seq.next_element::<Value>()?; if v1.is_none() && (v0.as_str() == Some("direct") || v0.as_u64() == Some(0)) { return Ok(ToolUseCaller::Direct); } let mut vals = Vec::with_capacity(seq.size_hint().unwrap_or(0).saturating_add(1 + usize::from(v1.is_some())).min(64)); vals.push(v0); if let Some(v1) = v1 { vals.push(v1); while let Some(v) = seq.next_element::<Value>()? { vals.push(v); } }
            if vals.len() == 2 && (vals[0].as_str() == Some("code_execution_20250825") || vals[0].as_u64() == Some(1)) { if let Some(Value::String(tool_id)) = vals.get_mut(1) { return Ok(ToolUseCaller::CodeExecution20250825 { tool_id: std::mem::take(tool_id) }); } } Ok(ToolUseCaller::Other(Value::Array(vals)))
        }
        fn visit_map<A: de::MapAccess<'de>>(self, mut m: A) -> Result<Self::Value, A::Error> {
            use de::IntoDeserializer; use crate::kind_read::{Held, Hold, KEY}; let (mut inline, mut spill, mut n, mut kind, mut dup_type, mut id_idx, mut dup_id) = ([None, None, None], Vec::new(), 0usize, None::<u8>, false, None::<usize>, false); while let Some(k) = m.next_key_seed(KEY)? { let v = m.next_value_seed(Hold)?; match k.as_ref() { "type" if kind.is_some() => dup_type = true, "type" => kind = Some(match &v { Held::U64(0) => 0, Held::U64(1) => 1, Held::Str(s) if s == "direct" => 0, Held::Str(s) if s == "code_execution_20250825" => 1, _ => 2 }), "tool_id" if id_idx.is_some() => dup_id = true, "tool_id" => id_idx = Some(n), _ => {} } if n < inline.len() { inline[n] = Some((k, v)); } else { if n == inline.len() { spill.extend(inline.iter_mut().filter_map(Option::take)); } spill.push((k, v)); } n += 1; } if !dup_type && kind == Some(0) { return Ok(ToolUseCaller::Direct); }
            if !dup_type && kind == Some(1) && !dup_id { if let Some(Held::Str(s)) = id_idx.and_then(|i| if n > inline.len() { spill.get_mut(i) } else { inline[i].as_mut() }).map(|(_, v)| v) { return Ok(ToolUseCaller::CodeExecution20250825 { tool_id: std::mem::take(s).into_owned() }); } } let mut out = Map::new(); for (k, v) in inline.into_iter().flatten().chain(spill) { out.insert(k.into_owned(), Value::deserialize(v.into_deserializer())?); } Ok(ToolUseCaller::Other(Value::Object(out)))
        }
    }
);

#[cold]
#[inline(never)]
fn serialize_cold_tool_use_caller<S: serde::Serializer>(
    caller: &ToolUseCaller,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    match caller {
        ToolUseCaller::CodeExecution20250825 { tool_id } => {
            ser_obj!(serializer, "ToolUseCaller"; "type" => "code_execution_20250825", "tool_id" => tool_id)
        }
        ToolUseCaller::Other(value) => value.serialize(serializer),
        ToolUseCaller::Direct => caller.serialize(serializer),
    }
}

impl Serialize for ToolUseCaller {
    #[inline(always)]
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Direct => {
                ser_obj!(serializer, "ToolUseCaller"; "type" => &SerSlot::<16, _>("direct"))
            }
            _ => serialize_cold_tool_use_caller(self, serializer),
        }
    }
}

/// Stop reasons
// `Serialize` is hand-written below (kept out of `///` for OpenAPI schema).
#[derive(Debug, Clone, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    /// The model reached a natural stopping point
    EndTurn,
    /// We exceeded the requested max_tokens
    MaxTokens,
    /// One of the custom stop_sequences was generated
    StopSequence,
    /// The model invoked one or more tools
    ToolUse,
    /// We paused a long-running turn
    PauseTurn,
    /// Streaming classifiers intervened
    Refusal,
    /// The response filled the model's context window before it reached
    /// `max_tokens`: the client treats it as truncated and does not retry
    /// with a larger budget
    ModelContextWindowExceeded,
}

impl Serialize for StopReason {
    #[inline(always)]
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let (idx, variant) = match self {
            Self::EndTurn => (0, "end_turn"),
            Self::MaxTokens => (1, "max_tokens"),
            Self::StopSequence => (2, "stop_sequence"),
            Self::ToolUse => (3, "tool_use"),
            Self::PauseTurn => (4, "pause_turn"),
            Self::Refusal => (5, "refusal"),
            Self::ModelContextWindowExceeded => (6, "model_context_window_exceeded"),
        };
        serializer.serialize_unit_variant("StopReason", idx, variant)
    }
}

/// Billing and rate-limit usage.
///
/// The public API writes the cache counters, the cache-creation breakdown,
/// the service tier and the inference geography on every message (zero,
/// "standard" and "not_available" when nothing else applies), so those keys
/// are always serialized; `output_tokens_details` comes with thinking and
/// `server_tool_use` with a server tool, as the public API sends them.
#[serde_with::skip_serializing_none]
// `Serialize` is hand-written below (kept out of `///` for OpenAPI schema).
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
#[schemars(rename = "MessagesUsage")]
pub struct Usage {
    /// The number of input tokens used
    pub input_tokens: u32,

    /// The number of output tokens used
    pub output_tokens: u32,

    /// The number of input tokens used to create the cache entry
    #[serialize_always]
    pub cache_creation_input_tokens: Option<u32>,

    /// The number of input tokens read from the cache
    #[serialize_always]
    pub cache_read_input_tokens: Option<u32>,

    /// Breakdown of cached tokens by TTL
    #[serialize_always]
    pub cache_creation: Option<CacheCreation>,

    /// Server tool usage information
    pub server_tool_use: Option<ServerToolUsage>,

    /// Service tier used for the request
    #[serialize_always]
    pub service_tier: Option<String>,

    /// Where the request was served (`not_available` when the deployment
    /// does not say)
    #[serialize_always]
    pub inference_geo: Option<String>,

    /// Breakdown of the output tokens, present when thinking ran
    pub output_tokens_details: Option<OutputTokensDetails>,
}

#[repr(transparent)]
struct SerCacheCreation<'a, const B: u8>(&'a CacheCreation);

impl<const B: u8> Serialize for SerCacheCreation<'_, B> {
    #[inline(always)]
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let CacheCreation {
            ephemeral_5m_input_tokens,
            ephemeral_1h_input_tokens,
        } = self.0;
        ser_obj!(serializer, "CacheCreation";
            "ephemeral_5m_input_tokens" => &SerSlot::<21, _, B>(*ephemeral_5m_input_tokens),
            "ephemeral_1h_input_tokens" => &SerSlot::<22, _, B>(*ephemeral_1h_input_tokens),
        )
    }
}

#[repr(transparent)]
struct SerServerToolUsage<'a, const B: u8>(&'a ServerToolUsage);

impl<const B: u8> Serialize for SerServerToolUsage<'_, B> {
    #[inline(always)]
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        ser_obj!(s, "ServerToolUsage"; "web_search_requests" => &SerSlot::<38, _, B>(self.0.web_search_requests))
    }
}

#[repr(transparent)]
struct SerOutputTokensDetails<'a, const B: u8>(&'a OutputTokensDetails);

impl<const B: u8> Serialize for SerOutputTokensDetails<'_, B> {
    #[inline(always)]
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let OutputTokensDetails { thinking_tokens } = self.0;
        ser_obj!(serializer, "OutputTokensDetails"; "thinking_tokens" => &SerSlot::<25, _, B>(*thinking_tokens))
    }
}

impl Usage {
    #[inline(always)]
    fn serialize_with<const B: u8, S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let Self {
            input_tokens,
            output_tokens,
            cache_creation_input_tokens,
            cache_read_input_tokens,
            cache_creation,
            server_tool_use,
            service_tier,
            inference_geo,
            output_tokens_details,
        } = self;
        let len = 7
            + usize::from(server_tool_use.is_some())
            + usize::from(output_tokens_details.is_some());
        let mut s = serializer.serialize_struct("Usage", len)?;
        s.serialize_field("input_tokens", &SerSlot::<17, _, B>(*input_tokens))?;
        s.serialize_field("output_tokens", &SerSlot::<18, _, B>(*output_tokens))?;
        s.serialize_field(
            "cache_creation_input_tokens",
            &SerSlot::<19, _, B>(*cache_creation_input_tokens),
        )?;
        s.serialize_field(
            "cache_read_input_tokens",
            &SerSlot::<20, _, B>(*cache_read_input_tokens),
        )?;
        s.serialize_field(
            "cache_creation",
            &SerSlot::<35, _, B>(cache_creation.as_ref().map(SerCacheCreation::<B>)),
        )?;
        if let Some(stu) = server_tool_use {
            let v = SerSome::<36, _, B>(SerServerToolUsage::<B>(stu));
            s.serialize_field("server_tool_use", &v)?;
        } else {
            s.skip_field("server_tool_use")?;
        }
        let tier = service_tier.as_deref();
        s.serialize_field("service_tier", &SerSlot::<23, _, B>(tier))?;
        let geo = inference_geo.as_deref();
        s.serialize_field("inference_geo", &SerSlot::<24, _, B>(geo))?;
        if let Some(details) = output_tokens_details {
            s.serialize_field(
                "output_tokens_details",
                &SerSome::<37, _, B>(SerOutputTokensDetails::<B>(details)),
            )?;
        } else {
            s.skip_field("output_tokens_details")?;
        }
        s.end()
    }
}

impl Serialize for Usage {
    #[inline(never)]
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.serialize_with::<1, _>(serializer)
    }
}

/// Cache creation breakdown by cache lifetime
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CacheCreation {
    /// Input tokens written to the five-minute cache
    #[serde(default)]
    pub ephemeral_5m_input_tokens: u32,

    /// Input tokens written to the one-hour cache
    #[serde(default)]
    pub ephemeral_1h_input_tokens: u32,
}

/// Breakdown of the output tokens
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct OutputTokensDetails {
    /// Output tokens spent on thinking
    pub thinking_tokens: u32,
}

impl Usage {
    /// The usage of a message served from a deployment of this gateway:
    /// the counts, the cache counters at zero until
    /// [`Self::with_cache_read_input_tokens`] writes the engine's prefix-cache
    /// hit, the standard tier, no geography.
    pub fn from_counts(input_tokens: u32, output_tokens: u32) -> Self {
        Self {
            input_tokens,
            output_tokens,
            cache_creation_input_tokens: Some(0),
            cache_read_input_tokens: Some(0),
            cache_creation: Some(CacheCreation::default()),
            server_tool_use: None,
            service_tier: Some(SERVICE_TIER_STANDARD.to_owned()),
            inference_geo: Some(INFERENCE_GEO_NOT_AVAILABLE.to_owned()),
            output_tokens_details: None,
        }
    }

    /// Report the thinking tokens of a turn that ran with thinking.
    pub fn with_thinking_tokens(mut self, thinking_tokens: u32) -> Self {
        self.output_tokens_details = Some(OutputTokensDetails { thinking_tokens });
        self
    }

    /// Report the prompt tokens the engine served from its prefix cache as
    /// `cache_read_input_tokens`, zero included: the key is always written and
    /// the count says how much of the prompt was read from the cache.
    /// `input_tokens` stays what [`Self::from_counts`] was given: on this wire
    /// it is the input outside the cache and the prompt is the two counts
    /// together, so a caller holding an engine's whole-prompt count passes the
    /// prompt less the hit. `cache_creation_input_tokens` and its breakdown
    /// stay zero: a deployment of this gateway writes no breakpoint-driven
    /// cache entries of its own, so it measures no cache creation.
    pub fn with_cache_read_input_tokens(mut self, cache_read_input_tokens: u32) -> Self {
        self.cache_read_input_tokens = Some(cache_read_input_tokens);
        self
    }
}

/// The service tier of a message nobody prioritized or batched.
pub const SERVICE_TIER_STANDARD: &str = "standard";

/// The inference geography of a deployment that reports none.
pub const INFERENCE_GEO_NOT_AVAILABLE: &str = "not_available";

/// Server tool usage information
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ServerToolUsage {
    pub web_search_requests: u32,
}

/// Server-sent event wrapper
// `Serialize` is hand-written below (kept out of `///` for OpenAPI schema).
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum MessageStreamEvent {
    /// Start of a new message
    MessageStart { message: Message },
    /// Update to a message
    MessageDelta {
        delta: MessageDelta,
        usage: MessageDeltaUsage,
    },
    /// End of a message
    MessageStop,
    /// Start of a content block
    ContentBlockStart {
        index: u32,
        content_block: ContentBlock,
    },
    /// Update to a content block
    ContentBlockDelta {
        index: u32,
        delta: ContentBlockDelta,
    },
    /// End of a content block
    ContentBlockStop { index: u32 },
    /// Ping event (for keep-alive)
    Ping,
    /// Error event
    Error { error: ErrorResponse },
}

struct SerDeltaStr<'a, const A: u8, const B: u8>(&'static str, &'static str, &'a str);
impl<const A: u8, const B: u8> Serialize for SerDeltaStr<'_, A, B> {
    #[inline(always)]
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let mut st = s.serialize_struct("ContentBlockDelta", 2)?;
        st.serialize_field("type", &SerSlot::<A, _>(self.0))?;
        st.serialize_field(self.1, &SerSlot::<B, _>(self.2))?;
        st.end()
    }
}

ser_ref!(SerMessageDelta<MessageDelta> |d, s| {
    ser_obj!(s, "MessageDelta"; "stop_reason" => &SerSlot::<93, _>(d.stop_reason.as_ref()), "stop_sequence" => &SerSlot::<94, _>(d.stop_sequence.as_deref()), "stop_details" => &SerSlot::<95, _>(d.stop_details.as_ref()), "container" => &SerSlot::<96, _>(d.container.as_ref()))
});
ser_ref!(SerCitationsDelta<Citation> |c, s| {
    ser_obj!(s, "ContentBlockDelta"; "type" => &SerSlot::<82, _>("citations_delta"), "citation" => &SerSlot::<83, _>(c))
});
ser_ref!(SerErrorDetails<ErrorDetails> |d, s| ser_cit!(s, ErrorDetails(d) { error_code, unsupported } => "ErrorDetails"; "error_code" => &SerSlot::<134, _>(d.error_code.as_str()); opt "unsupported" => d.unsupported.as_deref(), 135));
ser_ref!(SerDetailedError<ErrorResponse> |e, s| ser_cit!(s, ErrorResponse(e) { error_type, message, details } => "ErrorResponse"; "type" => &SerSlot::<136, _>(e.error_type.as_str()), "message" => &SerSlot::<137, _>(e.message.as_str()); opt "details" => e.details.as_ref().map(SerErrorDetails), 138));

#[inline(never)]
fn serialize_complex_stream_event<S: serde::Serializer>(
    event: &MessageStreamEvent,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    match event {
        MessageStreamEvent::MessageStart { message } => {
            ser_obj!(serializer, "MessageStreamEvent"; "type" => &SerSlot::<61, _>("message_start"), "message" => &SerSlot::<62, _>(SerFullMessage(message)))
        }
        MessageStreamEvent::MessageDelta { delta, usage } => {
            ser_obj!(serializer, "MessageStreamEvent"; "type" => &SerSlot::<63, _>("message_delta"), "delta" => &SerSlot::<64, _>(SerMessageDelta(delta)), "usage" => &SerSlot::<65, _>(usage))
        }
        MessageStreamEvent::ContentBlockStart {
            index,
            content_block,
        } => {
            ser_obj!(serializer, "MessageStreamEvent"; "type" => &SerSlot::<67, _>("content_block_start"), "index" => &SerSlot::<68, _>(*index), "content_block" => &SerSlot::<69, _>(SerFullBlock::<2>(content_block)))
        }
        MessageStreamEvent::ContentBlockDelta {
            index,
            delta: ContentBlockDelta::CitationsDelta { citation },
        } => {
            ser_obj!(serializer, "MessageStreamEvent"; "type" => &SerSlot::<70, _>("content_block_delta"), "index" => &SerSlot::<71, _>(*index), "delta" => &SerSlot::<72, _>(SerCitationsDelta(citation)))
        }
        _ => serializer.serialize_unit(),
    }
}

impl Serialize for MessageStreamEvent {
    #[inline(always)]
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use ContentBlockDelta as D;
        match self {
            Self::ContentBlockDelta {
                index,
                delta: D::TextDelta { text },
            } => {
                ser_obj!(serializer, "MessageStreamEvent"; "type" => &SerSlot::<26, _>("content_block_delta"), "index" => &SerSlot::<27, _>(*index), "delta" => &SerSlot::<33, _>(SerDeltaStr::<43, 44>("text_delta", "text", text)))
            }
            Self::ContentBlockDelta {
                index,
                delta: D::InputJsonDelta { partial_json },
            } => {
                ser_obj!(serializer, "MessageStreamEvent"; "type" => &SerSlot::<40, _>("content_block_delta"), "index" => &SerSlot::<41, _>(*index), "delta" => &SerSlot::<42, _>(SerDeltaStr::<45, 46>("input_json_delta", "partial_json", partial_json)))
            }
            Self::ContentBlockDelta {
                index,
                delta: D::ThinkingDelta { thinking },
            } => {
                ser_obj!(serializer, "MessageStreamEvent"; "type" => &SerSlot::<79, _>("content_block_delta"), "index" => &SerSlot::<80, _>(*index), "delta" => &SerSlot::<81, _>(SerDeltaStr::<97, 98>("thinking_delta", "thinking", thinking)))
            }
            Self::ContentBlockDelta {
                index,
                delta: D::SignatureDelta { signature },
            } => {
                ser_obj!(serializer, "MessageStreamEvent"; "type" => &SerSlot::<99, _>("content_block_delta"), "index" => &SerSlot::<100, _>(*index), "delta" => &SerSlot::<101, _>(SerDeltaStr::<102, 103>("signature_delta", "signature", signature)))
            }
            Self::MessageStop => {
                ser_obj!(serializer, "MessageStreamEvent"; "type" => &SerSlot::<66, _>("message_stop"))
            }
            Self::ContentBlockStop { index } => {
                ser_obj!(serializer, "MessageStreamEvent"; "type" => &SerSlot::<73, _>("content_block_stop"), "index" => &SerSlot::<74, _>(*index))
            }
            Self::Ping => {
                ser_obj!(serializer, "MessageStreamEvent"; "type" => &SerSlot::<75, _>("ping"))
            }
            Self::Error { error } => {
                ser_obj!(serializer, "MessageStreamEvent"; "type" => &SerSlot::<47, _>("error"), "error" => &SerSlot::<48, _>(SerDetailedError(error)))
            }
            _ => serialize_complex_stream_event(self, serializer),
        }
    }
}

impl MessageStreamEvent {
    /// The events that close a streamed `thinking` block at `index` as the
    /// public API closes one: a `signature_delta` just before the
    /// `content_block_stop`, preceded by one empty `thinking_delta` when the
    /// block's text was withheld (`thinking.display: omitted`). The gateway
    /// has no signature to give, so the delta carries the empty string the
    /// whole answer reports too.
    pub fn thinking_block_close(index: u32, text_withheld: bool) -> impl Iterator<Item = Self> {
        text_withheld
            .then(|| Self::ContentBlockDelta {
                index,
                delta: ContentBlockDelta::ThinkingDelta {
                    thinking: String::new(),
                },
            })
            .into_iter()
            .chain([
                Self::ContentBlockDelta {
                    index,
                    delta: ContentBlockDelta::SignatureDelta {
                        signature: String::new(),
                    },
                },
                Self::ContentBlockStop { index },
            ])
    }
}

/// Message delta for streaming updates: the public API writes all four
/// keys on the final `message_delta`, null where nothing applies.
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct MessageDelta {
    pub stop_reason: Option<StopReason>,

    pub stop_sequence: Option<String>,

    #[serde(default)]
    pub stop_details: Option<Value>,

    #[serde(default)]
    pub container: Option<Value>,
}

/// Usage delta for streaming updates. The token counts are always written
/// (`input_tokens` null until the engine's count is known), `output_tokens_details`
/// comes with thinking and `server_tool_use` with a server tool.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct MessageDeltaUsage {
    pub output_tokens: u32,

    #[serialize_always]
    pub input_tokens: Option<u32>,

    #[serialize_always]
    pub cache_creation_input_tokens: Option<u32>,

    #[serialize_always]
    pub cache_read_input_tokens: Option<u32>,

    pub server_tool_use: Option<ServerToolUsage>,

    pub output_tokens_details: Option<OutputTokensDetails>,
}

/// Content block delta for streaming updates
// `Serialize` is hand-written below (kept out of `///` for OpenAPI schema).
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
#[expect(
    clippy::enum_variant_names,
    reason = "variant names match the OpenAI/Anthropic streaming delta type discriminators (text_delta, input_json_delta, etc.)"
)]
pub enum ContentBlockDelta {
    /// Text delta
    TextDelta { text: String },
    /// JSON input delta (for tool use)
    InputJsonDelta { partial_json: String },
    /// Thinking delta
    ThinkingDelta { thinking: String },
    /// Signature delta
    SignatureDelta { signature: String },
    /// Citations delta
    CitationsDelta { citation: Citation },
}

#[cold]
#[inline(never)]
fn serialize_cold_content_block_delta<S: serde::Serializer>(
    delta: &ContentBlockDelta,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    match delta {
        ContentBlockDelta::ThinkingDelta { thinking } => {
            ser_obj!(serializer, "ContentBlockDelta"; "type" => "thinking_delta", "thinking" => thinking)
        }
        ContentBlockDelta::SignatureDelta { signature } => {
            ser_obj!(serializer, "ContentBlockDelta"; "type" => "signature_delta", "signature" => signature)
        }
        ContentBlockDelta::CitationsDelta { citation } => {
            ser_obj!(serializer, "ContentBlockDelta"; "type" => "citations_delta", "citation" => citation)
        }
        ContentBlockDelta::TextDelta { .. } | ContentBlockDelta::InputJsonDelta { .. } => {
            delta.serialize(serializer)
        }
    }
}

impl Serialize for ContentBlockDelta {
    #[inline(always)]
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::TextDelta { text } => {
                ser_obj!(serializer, "ContentBlockDelta"; "type" => &SerSlot::<28, _>("text_delta"), "text" => &SerSlot::<29, _>(text.as_str()))
            }
            Self::InputJsonDelta { partial_json } => {
                ser_obj!(serializer, "ContentBlockDelta"; "type" => &SerSlot::<30, _>("input_json_delta"), "partial_json" => &SerSlot::<31, _>(partial_json.as_str()))
            }
            _ => serialize_cold_content_block_delta(self, serializer),
        }
    }
}

/// Error response
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[schemars(rename = "MessagesErrorResponse")]
pub struct ErrorResponse {
    #[serde(rename = "type")]
    pub error_type: String,

    pub message: String,

    /// The code a client switches on before it retries, with what the
    /// refusal names; the message-thread errors carry one, the others none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub details: Option<ErrorDetails>,
}

impl ErrorResponse {
    /// An error of `error_type` with `message` and no `details`.
    pub fn new(error_type: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            error_type: error_type.into(),
            message: message.into(),
            details: None,
        }
    }
}

/// The `error.details` of a Messages error: `error_code`, which a client
/// reads before it retries (a continue refused as `thread_not_found` is
/// replayed as a new create request, a `thread_fingerprint_mismatch` is
/// not), and under `unsupported` the request features a refusal names.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[schemars(rename = "MessagesErrorDetails")]
pub struct ErrorDetails {
    pub error_code: String,
    pub unsupported: Option<Vec<String>>,
}

/// The body of an error on the Messages API:
/// `{"type": "error", "error": {"type", "message"}, "request_id": "..."}`.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[schemars(rename = "MessagesErrorEnvelope")]
pub struct ErrorEnvelope {
    /// Always `"error"`.
    #[serde(rename = "type")]
    pub envelope_type: String,

    pub error: ErrorResponse,

    /// The id of the request the error answers (also the `x-request-id` header).
    pub request_id: String,
}

impl ErrorEnvelope {
    /// Wraps an error with the id of the request it answers.
    pub fn new(error: ErrorResponse, request_id: impl Into<String>) -> Self {
        Self {
            envelope_type: "error".to_string(),
            error,
            request_id: request_id.into(),
        }
    }
}

/// API error types
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
#[expect(
    clippy::enum_variant_names,
    reason = "variant names match the OpenAI API error type discriminators (invalid_request_error, authentication_error, etc.)"
)]
pub enum ApiError {
    InvalidRequestError { message: String },
    AuthenticationError { message: String },
    BillingError { message: String },
    PermissionError { message: String },
    NotFoundError { message: String },
    RateLimitError { message: String },
    TimeoutError { message: String },
    ApiError { message: String },
    OverloadedError { message: String },
}

/// Request to count tokens in a message
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize, Validate, schemars::JsonSchema)]
#[validate(schema(function = "validate_count_message_tokens_request"))]
pub struct CountMessageTokensRequest {
    /// The model to use for token counting
    #[validate(length(min = 1, message = "model field is required and cannot be empty"))]
    pub model: String,

    /// Input messages
    #[validate(length(min = 1, message = "at least one message is required"))]
    pub messages: Vec<InputMessage>,

    /// System prompt
    pub system: Option<SystemContent>,

    /// Thinking configuration
    pub thinking: Option<ThinkingConfig>,

    /// Tool choice
    pub tool_choice: Option<ToolChoice>,

    /// Tool definitions
    pub tools: Option<Vec<Tool>>,

    /// The effort the prompt is rendered with, and the config's other keys
    /// (boxed as [`CreateMessageRequest::output_config`] is).
    pub output_config: Option<Box<OutputConfig>>,

    /// The thread of a Messages request, which a count takes none of: the
    /// count reads the whole conversation, with its `system` and `tools`.
    pub thread: Option<Value>,

    /// Additional backend-specific token counting options.
    #[serde(flatten)]
    pub other: Map<String, Value>,
}

impl Normalizable for CountMessageTokensRequest {
    // Use default no-op implementation
}

/// A count reads the whole conversation: `thread` is refused, as the public
/// API refuses it, and the client counts what a create request would send.
fn validate_count_message_tokens_request(
    req: &CountMessageTokensRequest,
) -> Result<(), validator::ValidationError> {
    if req.thread.is_some() {
        return Err(invalid(
            "thread_not_counted",
            "thread: count_tokens takes no thread; count the whole conversation, with its system and tools",
        ));
    }
    if let Some(choice) = &req.tool_choice {
        validate_tool_choice(
            &req.messages,
            req.tools.as_deref().unwrap_or_default(),
            choice,
        )?;
    }
    Ok(())
}

impl CountMessageTokensRequest {
    /// The request's custom tools as chat tools, as [`CreateMessageRequest::chat_tools`].
    pub fn chat_tools(&self) -> Vec<common::Tool> {
        self.tools.as_deref().map(chat_tools).unwrap_or_default()
    }

    /// Whether the request's final message is an assistant prefill the
    /// response continues (see [`continues_final_assistant`]).
    pub fn continues_final_assistant(&self) -> bool {
        continues_final_assistant(&self.messages)
    }

    /// `output_config.effort`, the request's `reasoning_effort`
    /// ([`Self::template_reasoning_effort_for`] is the one the template renders).
    pub fn reasoning_effort(&self) -> Option<&str> {
        self.output_config.as_ref()?.effort.as_deref()
    }

    /// The `reasoning_effort` the prompt is rendered with: the effort as the
    /// model's provider profile hands it to the template
    /// ([`ProviderProfile::template_reasoning_effort`]), given the thinking
    /// preference the prompt renders with ([`Self::template_thinking_for`]).
    pub fn template_reasoning_effort_for(&self, provider: ProviderProfile) -> Option<&str> {
        provider.template_reasoning_effort(
            self.reasoning_effort(),
            self.template_thinking_for(provider),
        )
    }

    /// The thinking preference the prompt is rendered with.
    pub fn template_thinking(&self) -> Option<bool> {
        self.template_thinking_for(ProviderProfile::for_model(&self.model))
    }

    /// [`Self::template_thinking`] with the model's provider profile the caller
    /// derived already.
    pub fn template_thinking_for(&self, provider: ProviderProfile) -> Option<bool> {
        let thinking = self.thinking.as_ref().map(ThinkingConfig::enabled);
        template_thinking_for(provider, thinking, self.reasoning_effort())
    }
}

impl GenerationRequest for CountMessageTokensRequest {
    fn is_stream(&self) -> bool {
        false
    }

    fn get_model(&self) -> Option<&str> {
        Some(&self.model)
    }

    fn extract_text_for_routing(&self) -> String {
        joined_text(self.system.as_ref(), &self.messages, |_, _| {})
    }

    fn routing_text(&self) -> String {
        marked_routing_text(self.system.as_ref(), &self.messages)
    }
}

/// Response from token counting
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CountMessageTokensResponse {
    pub input_tokens: u32,
}

/// A model entry of the Anthropic-shaped inventory, the public API's
/// `ModelInfo`: every field of the contract, the ones a served model has no
/// value for as `null` (the vendor's catalogue fields `capabilities`, `line`,
/// `deprecated_at`, `retires_at`).
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ModelInfo {
    /// Object type (always "model")
    #[serde(rename = "type")]
    pub model_type: String,

    /// Model ID
    pub id: String,

    /// Display name
    pub display_name: String,

    /// When the model was created
    pub created_at: String,

    /// The model's lifecycle stage, `active`, `deprecated` or `retired`: the
    /// retirement signal the contract tells clients to read. Every model the
    /// gateway serves itself is `active`; an upstream's entry keeps the stage
    /// the upstream says.
    #[serde(default = "ModelInfo::active")]
    pub lifecycle: String,

    /// The capability map of the vendor's catalogue; none is known here.
    #[serde(default)]
    pub capabilities: Option<Value>,

    /// The model line of the vendor's catalogue; none is known here.
    #[serde(default)]
    pub line: Option<String>,

    /// The largest `max_tokens` the model takes: its context length, when the
    /// card carries one (the gateway caps the output by nothing else).
    #[serde(default)]
    pub max_tokens: Option<u32>,

    /// The model's context window in tokens, when the card carries one.
    #[serde(default)]
    pub max_input_tokens: Option<u32>,

    /// When the model was deprecated; `null` while it is `active`.
    #[serde(default)]
    pub deprecated_at: Option<String>,

    /// When the model is scheduled to retire; `null` while it is `active`.
    #[serde(default)]
    pub retires_at: Option<String>,
}

impl ModelInfo {
    /// The entry a self-hosted model card makes in the Anthropic-shaped
    /// inventory. The display name falls back to the id; a card carries no
    /// creation time, so `created_at` is the epoch, the counterpart of the
    /// OpenAI-shaped list's `created: 0`; the token limits are the card's
    /// context length.
    pub fn from_model_card(card: &ModelCard) -> Self {
        Self {
            model_type: "model".to_owned(),
            id: card.id.clone(),
            display_name: card.display_name.clone().unwrap_or_else(|| card.id.clone()),
            created_at: UNKNOWN_CREATED_AT.to_owned(),
            lifecycle: Self::active(),
            capabilities: None,
            line: None,
            max_tokens: card.context_length,
            max_input_tokens: card.context_length,
            deprecated_at: None,
            retires_at: None,
        }
    }

    /// The lifecycle stage of every served model.
    fn active() -> String {
        "active".to_owned()
    }
}

/// `created_at` of a model whose creation time nobody recorded.
const UNKNOWN_CREATED_AT: &str = "1970-01-01T00:00:00Z";

/// The query of `GET /v1/models` in the Anthropic shape: `limit` (1 to 1000,
/// 20 by default), one of the cursors `after_id` and `before_id` (the id of
/// an entry; the page is the one after or before it), and the `lifecycle`
/// to keep (`active`, `deprecated` or `retired`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ListModelsQuery {
    pub limit: Option<u32>,
    pub after_id: Option<String>,
    pub before_id: Option<String>,
    pub lifecycle: Option<String>,
}

impl ListModelsQuery {
    /// The page size when the query names none.
    pub const DEFAULT_LIMIT: u32 = 20;
    /// The largest page the public API serves.
    pub const MAX_LIMIT: u32 = 1000;

    /// The query of a request's URI (`None` or empty: the defaults); a value
    /// the contract does not take is the refusal's message, naming the
    /// parameter. Parameters the contract does not name are ignored.
    pub fn parse(query: Option<&str>) -> Result<Self, String> {
        let mut parsed = Self::default();
        for (key, value) in url::form_urlencoded::parse(query.unwrap_or("").as_bytes()) {
            match &*key {
                "limit" => {
                    let limit = value
                        .parse::<u32>()
                        .ok()
                        .filter(|limit| (1..=Self::MAX_LIMIT).contains(limit))
                        .ok_or_else(|| {
                            format!(
                                "limit: Input should be an integer from 1 to {}, got {value:?}",
                                Self::MAX_LIMIT
                            )
                        })?;
                    parsed.limit = Some(limit);
                }
                "after_id" => parsed.after_id = Some(value.into_owned()),
                "before_id" => parsed.before_id = Some(value.into_owned()),
                "lifecycle" => {
                    if !["active", "deprecated", "retired"].contains(&&*value) {
                        return Err(format!(
                            "lifecycle: Input should be 'active', 'deprecated' or 'retired', got {value:?}"
                        ));
                    }
                    parsed.lifecycle = Some(value.into_owned());
                }
                _ => {}
            }
        }
        if parsed.after_id.is_some() && parsed.before_id.is_some() {
            return Err("after_id and before_id: only one cursor can be given".to_owned());
        }
        Ok(parsed)
    }

    /// The page size asked for, or the default.
    pub fn limit(&self) -> usize {
        self.limit.unwrap_or(Self::DEFAULT_LIMIT) as usize
    }

    /// Whether the query narrows the list, by a cursor or a lifecycle: then
    /// an empty page is the list's answer (nothing past the cursor, nothing
    /// in that stage), where an empty page of the plain list, under any
    /// `limit`, is an empty inventory.
    pub fn narrows(&self) -> bool {
        self.after_id.is_some() || self.before_id.is_some() || self.lifecycle.is_some()
    }

    /// The query as a URI carries it, the parameters the contract names and
    /// the request gave alone (empty for the defaults): what an upstream
    /// answering a caller's own credential is asked for.
    pub fn to_query_string(&self) -> String {
        let mut query = url::form_urlencoded::Serializer::new(String::new());
        if let Some(limit) = self.limit {
            query.append_pair("limit", &limit.to_string());
        }
        for (name, value) in [
            ("after_id", &self.after_id),
            ("before_id", &self.before_id),
            ("lifecycle", &self.lifecycle),
        ] {
            if let Some(value) = value {
                query.append_pair(name, value);
            }
        }
        query.finish()
    }

    fn is_active(&self) -> bool {
        self.lifecycle
            .as_deref()
            .is_none_or(|stage| stage == "active")
    }
}

/// List of models response
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ListModelsResponse {
    pub data: Vec<ModelInfo>,
    pub has_more: bool,
    pub first_id: Option<String>,
    pub last_id: Option<String>,
}

impl ListModelsResponse {
    /// The page `query` asks of the inventory, deduplicated by model id (the
    /// first card of an id wins) in the order given: [`Self::page_of`] over
    /// the entries of `cards`.
    pub fn from_model_cards(
        cards: impl IntoIterator<Item = ModelCard>,
        query: &ListModelsQuery,
    ) -> Result<Self, String> {
        if !query.is_active() {
            return Self::page_of_with(&[], query, |_| None);
        }
        let cursor = query.after_id.as_deref().or(query.before_id.as_deref());
        let mut cursor_pos = None;
        let mut seen = HashSet::new();
        let mut entries = Vec::new();
        for card in cards {
            if seen.insert(card.id.clone()) {
                if cursor == Some(card.id.as_str()) {
                    cursor_pos = Some(entries.len());
                }
                entries.push(ModelInfo::from_model_card(&card));
            }
        }
        Self::page_of_with(&entries, query, |_| cursor_pos)
    }

    /// Pages deduplicated `entries` by `query` (`limit`, `after_id`, `before_id`, `lifecycle`).
    /// Served models are `active`, so other lifecycles yield an empty page; an unknown cursor
    /// returns the refusal message. Only the requested slice is copied.
    pub fn page_of(entries: &[ModelInfo], query: &ListModelsQuery) -> Result<Self, String> {
        Self::page_of_with(entries, query, |id| {
            entries.iter().position(|entry| entry.id == id)
        })
    }

    /// Like [`Self::page_of`], resolving a cursor id to its row index through `position_of`.
    /// Returns an unknown-cursor error when `position_of` misses or points past or away from `id`.
    pub fn page_of_with(
        entries: &[ModelInfo],
        query: &ListModelsQuery,
        position_of: impl FnOnce(&str) -> Option<usize>,
    ) -> Result<Self, String> {
        let entries = if query.is_active() { entries } else { &[] };
        let position = |field: &str, id: &str| {
            (!entries.is_empty())
                .then_some(id)
                .and_then(position_of)
                .filter(|&index| entries.get(index).is_some_and(|entry| entry.id == id))
                .ok_or_else(|| format!("{field}: no model {id:?} in the list"))
        };
        let limit = query.limit();
        let (start, end, has_more) = match (&query.after_id, &query.before_id) {
            (Some(after), _) => {
                let start = position("after_id", after)? + 1;
                let end = entries.len().min(start.saturating_add(limit));
                (start, end, end < entries.len())
            }
            (None, Some(before)) => {
                let end = position("before_id", before)?;
                let start = end.saturating_sub(limit);
                (start, end, start > 0)
            }
            (None, None) => {
                let end = entries.len().min(limit);
                (0, end, end < entries.len())
            }
        };
        let data = entries[start..end].to_vec();
        Ok(Self {
            first_id: data.first().map(|m| m.id.clone()),
            last_id: data.last().map(|m| m.id.clone()),
            has_more,
            data,
        })
    }
}

/// The request's container (beta), in either form the public API takes: the
/// id of a container to reuse, or its configuration. It is read by hand, as
/// [`SystemContent`] is, so a malformed container is refused with the error
/// of the form it took, not an untagged enum's "did not match any variant".
#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum MessagesContainer {
    Id(String),
    Config(Box<ContainerConfig>),
}

impl<'de> Deserialize<'de> for MessagesContainer {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ContainerVisitor;

        impl<'de> Visitor<'de> for ContainerVisitor {
            type Value = MessagesContainer;

            fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
                formatter.write_str("a container id or a container configuration")
            }

            fn visit_str<E: de::Error>(self, id: &str) -> Result<Self::Value, E> {
                Ok(MessagesContainer::Id(id.to_owned()))
            }

            fn visit_string<E: de::Error>(self, id: String) -> Result<Self::Value, E> {
                Ok(MessagesContainer::Id(id))
            }

            fn visit_map<A: de::MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
                ContainerConfig::deserialize(de::value::MapAccessDeserializer::new(map))
                    .map(Box::new)
                    .map(MessagesContainer::Config)
            }
        }

        deserializer.deserialize_any(ContainerVisitor)
    }
}

/// Container configuration for code execution (beta)
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ContainerConfig {
    /// Container ID for reuse across requests
    pub id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub skills: Option<Vec<Value>>,
}

/// MCP server configuration (beta)
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct McpServerConfig {
    /// Server type (always "url")
    #[serde(rename = "type", default = "McpServerConfig::default_type")]
    pub server_type: String,

    /// Name of the MCP server
    pub name: String,

    /// MCP server URL
    pub url: String,

    /// Authorization token (if required)
    pub authorization_token: Option<String>,

    /// Tool configuration for this server
    pub tool_configuration: Option<McpToolConfiguration>,
}

impl McpServerConfig {
    fn default_type() -> String {
        "url".to_string()
    }
}

/// MCP tool configuration
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct McpToolConfiguration {
    /// Whether to allow all tools
    pub enabled: Option<bool>,

    /// Allowed tool names
    pub allowed_tools: Option<Vec<String>>,
}

/// MCP tool use block (beta) - for assistant messages
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct McpToolUseBlock {
    /// Unique identifier for this tool use
    pub id: String,

    /// Name of the tool being used
    pub name: String,

    /// Name of the MCP server
    pub server_name: String,

    /// Input arguments for the tool
    pub input: Value,

    /// Cache control for this block
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControl>,
}

/// MCP tool result block (beta) - for user messages
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct McpToolResultBlock {
    /// The ID of the tool use this is a result for
    pub tool_use_id: String,

    /// The result content
    pub content: Option<ToolResultContent>,

    /// Whether this result indicates an error
    pub is_error: Option<bool>,

    /// Cache control for this block
    pub cache_control: Option<CacheControl>,
}

/// MCP toolset definition (beta)
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct McpToolset {
    #[serde(rename = "type")]
    pub toolset_type: String, // "mcp_toolset"

    /// Name of the MCP server to configure tools for
    pub mcp_server_name: String,

    /// Default configuration applied to all tools from this server
    pub default_config: Option<McpToolDefaultConfig>,

    /// Configuration overrides for specific tools
    #[serde(serialize_with = "crate::common::serialize_with_sorted_keys")]
    pub configs: Option<HashMap<String, McpToolConfig>>,

    /// Cache control for this toolset
    pub cache_control: Option<CacheControl>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<Value>>,
}

/// Default configuration for MCP tools
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct McpToolDefaultConfig {
    /// Whether tools are enabled
    pub enabled: Option<bool>,

    /// Whether to defer loading
    pub defer_loading: Option<bool>,
}

/// Per-tool MCP configuration
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct McpToolConfig {
    /// Whether this tool is enabled
    pub enabled: Option<bool>,

    /// Whether to defer loading
    pub defer_loading: Option<bool>,
}

/// Code execution tool (beta)
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CodeExecutionTool {
    #[serde(rename = "type")]
    pub tool_type: String, // "code_execution_20250522" or "code_execution_20250825"

    pub name: String, // "code_execution"

    /// Allowed callers for this tool
    pub allowed_callers: Option<Vec<String>>,

    /// Whether to defer loading
    pub defer_loading: Option<bool>,

    /// Whether to use strict mode
    pub strict: Option<bool>,

    /// Cache control for this tool
    pub cache_control: Option<CacheControl>,
}

/// Code execution result block (beta)
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CodeExecutionResultBlock {
    /// Stdout output
    pub stdout: String,

    /// Stderr output
    pub stderr: String,

    /// Return code
    pub return_code: i32,

    /// Output files
    pub content: Vec<CodeExecutionOutputBlock>,
}

/// Code execution output file reference
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CodeExecutionOutputBlock {
    #[serde(rename = "type")]
    pub block_type: String, // "code_execution_output"

    /// File ID
    pub file_id: String,
}

/// Code execution tool result block (beta)
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CodeExecutionToolResultBlock {
    /// The ID of the tool use this is a result for
    pub tool_use_id: String,

    /// The result content (success or error)
    pub content: CodeExecutionToolResultContent,

    /// Cache control for this block
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControl>,
}

/// Code execution tool result content
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum CodeExecutionToolResultContent {
    Success(CodeExecutionResultBlock),
    Error(CodeExecutionToolResultError),
}

/// Code execution tool result error
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CodeExecutionToolResultError {
    #[serde(rename = "type")]
    pub error_type: String, // "code_execution_tool_result_error"

    pub error_code: CodeExecutionToolResultErrorCode,
}

/// Code execution error codes
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CodeExecutionToolResultErrorCode {
    Unavailable,
    CodeExecutionExceededTimeout,
    ContainerExpired,
    InvalidToolInput,
}

/// Bash code execution result block (beta)
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct BashCodeExecutionResultBlock {
    /// Stdout output
    pub stdout: String,

    /// Stderr output
    pub stderr: String,

    /// Return code
    pub return_code: i32,

    /// Output files
    pub content: Vec<BashCodeExecutionOutputBlock>,
}

/// Bash code execution output file reference
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct BashCodeExecutionOutputBlock {
    #[serde(rename = "type")]
    pub block_type: String, // "bash_code_execution_output"

    /// File ID
    pub file_id: String,
}

/// Bash code execution tool result block (beta)
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct BashCodeExecutionToolResultBlock {
    /// The ID of the tool use this is a result for
    pub tool_use_id: String,

    /// The result content (success or error)
    pub content: BashCodeExecutionToolResultContent,

    /// Cache control for this block
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControl>,
}

/// Bash code execution tool result content
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum BashCodeExecutionToolResultContent {
    Success(BashCodeExecutionResultBlock),
    Error(BashCodeExecutionToolResultError),
}

/// Bash code execution tool result error
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct BashCodeExecutionToolResultError {
    #[serde(rename = "type")]
    pub error_type: String, // "bash_code_execution_tool_result_error"

    pub error_code: BashCodeExecutionToolResultErrorCode,
}

/// Bash code execution error codes
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BashCodeExecutionToolResultErrorCode {
    Unavailable,
    CodeExecutionExceededTimeout,
    ContainerExpired,
    InvalidToolInput,
}

/// Text editor code execution tool result block (beta)
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TextEditorCodeExecutionToolResultBlock {
    /// The ID of the tool use this is a result for
    pub tool_use_id: String,

    /// The result content
    pub content: TextEditorCodeExecutionToolResultContent,

    /// Cache control for this block
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControl>,
}

/// Text editor code execution result content
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum TextEditorCodeExecutionToolResultContent {
    CreateResult(TextEditorCodeExecutionCreateResultBlock),
    StrReplaceResult(TextEditorCodeExecutionStrReplaceResultBlock),
    ViewResult(TextEditorCodeExecutionViewResultBlock),
    Error(TextEditorCodeExecutionToolResultError),
}

/// Text editor create result block
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TextEditorCodeExecutionCreateResultBlock {
    #[serde(rename = "type")]
    pub block_type: String, // "text_editor_code_execution_create_result"
}

/// Text editor str_replace result block
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TextEditorCodeExecutionStrReplaceResultBlock {
    #[serde(rename = "type")]
    pub block_type: String, // "text_editor_code_execution_str_replace_result"

    /// Snippet of content around the replacement
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snippet: Option<String>,
}

/// Text editor view result block
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TextEditorCodeExecutionViewResultBlock {
    #[serde(rename = "type")]
    pub block_type: String, // "text_editor_code_execution_view_result"

    /// Content of the viewed file
    pub content: String,
}

/// Text editor code execution tool result error
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TextEditorCodeExecutionToolResultError {
    #[serde(rename = "type")]
    pub error_type: String,

    pub error_code: TextEditorCodeExecutionToolResultErrorCode,
}

/// Text editor code execution error codes
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TextEditorCodeExecutionToolResultErrorCode {
    Unavailable,
    InvalidToolInput,
    FileNotFound,
    ContainerExpired,
}

/// Web fetch tool (beta)
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct WebFetchTool {
    #[serde(rename = "type")]
    pub tool_type: String, // "web_fetch_20250305" or similar

    pub name: String, // "web_fetch"

    /// Allowed callers for this tool
    pub allowed_callers: Option<Vec<String>>,

    /// Maximum number of uses
    pub max_uses: Option<u32>,

    /// Cache control for this tool
    pub cache_control: Option<CacheControl>,
}

/// Web fetch result block (beta)
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct WebFetchResultBlock {
    #[serde(rename = "type")]
    pub block_type: String, // "web_fetch_result"

    /// The URL that was fetched
    pub url: String,

    /// The document content
    pub content: DocumentBlock,

    /// When the content was retrieved
    #[serde(skip_serializing_if = "Option::is_none")]
    pub retrieved_at: Option<String>,
}

/// Web fetch tool result block (beta)
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct WebFetchToolResultBlock {
    /// The ID of the tool use this is a result for
    pub tool_use_id: String,

    /// The result content (success or error)
    pub content: WebFetchToolResultContent,

    /// Cache control for this block
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControl>,
}

/// Web fetch tool result content
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum WebFetchToolResultContent {
    Success(WebFetchResultBlock),
    Error(WebFetchToolResultError),
}

/// Web fetch tool result error
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct WebFetchToolResultError {
    #[serde(rename = "type")]
    pub error_type: String, // "web_fetch_tool_result_error"

    pub error_code: WebFetchToolResultErrorCode,
}

/// Web fetch error codes
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WebFetchToolResultErrorCode {
    InvalidToolInput,
    Unavailable,
    MaxUsesExceeded,
    TooManyRequests,
    UrlNotAllowed,
    FetchFailed,
    ContentTooLarge,
}

/// Tool search tool (beta). The untagged [`Tool`] reads every
/// Anthropic-defined tool (web search, web fetch, computer use, bash, the text
/// editor, ...) as this one, so the keys those tools take beyond `type` and
/// `name` ride in [`Self::extra`].
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ToolSearchTool {
    #[serde(rename = "type")]
    pub tool_type: String, // "tool_search_tool_regex" or "tool_search_tool_bm25"

    pub name: String,

    /// Allowed callers for this tool
    pub allowed_callers: Option<Vec<String>>,

    /// Cache control for this tool
    pub cache_control: Option<CacheControl>,

    /// The tool's other keys (a web search tool's domain filters and use cap,
    /// a computer tool's display size, `defer_loading`, `strict`, ...),
    /// forwarded as written.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Tool reference block (beta) - returned by tool search
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ToolReferenceBlock {
    #[serde(rename = "type")]
    pub block_type: String, // "tool_reference"

    /// Tool name
    pub tool_name: String,

    /// Tool description
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,

    /// Cache control for this reference, which a replayed tool search result
    /// may set, as a tool result's reference does
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControl>,
}

/// Tool search result content — wraps tool references returned by tool search
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ToolSearchResultContent {
    #[serde(rename = "type")]
    pub block_type: String, // "tool_search_tool_search_result"

    /// Tool references found by the search
    pub tool_references: Vec<ToolReferenceBlock>,
}

/// A tool search's result: the tool references it found, or the error it
/// ended with, as the web search's result is
#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum ToolSearchToolResultContent {
    Results(ToolSearchResultContent),
    Error(ToolSearchToolResultError),
}

direct_de!(
    ToolSearchToolResultContent, "ToolSearchToolResultContent", "a tool search result or error",
    #[serde(untagged)] enum { Results(ToolSearchResultContent), Error(ToolSearchToolResultError), }, {
        fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> { Derive::deserialize(SeqAccessDeserializer::new(seq)) }
        fn visit_map<A: de::MapAccess<'de>>(self, mut m: A) -> Result<Self::Value, A::Error> {
            use crate::kind_read::{Checked, Held, Hold, KEY as Key}; use ToolSearchToolResultContent as C;
            none_seed!(OptCc -> Option<CacheControl>, Some(None), { fn visit_seq<A: SeqAccess<'de>>(self, mut s: A) -> Result<Self::Value, A::Error> { let ok = match s.next_element_seed(Hold)? { Some(Held::U64(0)) => true, Some(Held::Str(st)) => st == "ephemeral", _ => false }; let extra = s.next_element_seed(Checked)?.is_some(); if extra { while s.next_element_seed(Checked)?.is_some() {} } Ok((ok && !extra).then_some(Some(CacheControl::Ephemeral { ttl: None }))) } fn visit_map<A: de::MapAccess<'de>>(self, mut m: A) -> Result<Self::Value, A::Error> { let (mut ok, mut seen, mut seen_ttl, mut ttl) = (true, false, false, None); while let Some(k) = m.next_key_seed(Key)? { if k == "type" { if seen { m.next_value::<de::IgnoredAny>()?; ok = false; } else { seen = true; let v = m.next_value_seed(Hold)?; ok &= matches!(&v, Held::U64(0)) || matches!(&v, Held::Str(st) if st == "ephemeral"); } } else if k == "ttl" { if seen_ttl { m.next_value::<de::IgnoredAny>()?; ok = false; } else { seen_ttl = true; match m.next_value_seed(Hold)? { Held::Null => ttl = None, Held::Str(st) if st == "5m" => ttl = Some(CacheTtl::FiveMinutes), Held::Str(st) if st == "1h" => ttl = Some(CacheTtl::OneHour), _ => ok = false } } } else { m.next_value::<de::IgnoredAny>()?; } } Ok((ok && seen).then_some(Some(CacheControl::Ephemeral { ttl }))) } });
            none_seed!(OptRef -> ToolReferenceBlock, None, { fn visit_seq<A: SeqAccess<'de>>(self, mut s: A) -> Result<Self::Value, A::Error> { let drain = |s: &mut A| -> Result<Option<ToolReferenceBlock>, A::Error> { while s.next_element_seed(Checked)?.is_some() {} Ok(None) }; let (Some(Held::Str(bt)), Some(Held::Str(tn))) = (s.next_element_seed(Hold)?, s.next_element_seed(Hold)?) else { return drain(&mut s); }; let description = match s.next_element_seed(Hold)? { Some(Held::Null) => None, Some(Held::Str(v)) => Some(v.into_owned()), _ => return drain(&mut s) }; let Some(Some(cache_control)) = s.next_element_seed(OptCc)? else { return drain(&mut s); }; if s.next_element_seed(Checked)?.is_some() { return drain(&mut s); } Ok(Some(ToolReferenceBlock { block_type: bt.into_owned(), tool_name: tn.into_owned(), description, cache_control })) } fn visit_map<A: de::MapAccess<'de>>(self, mut m: A) -> Result<Self::Value, A::Error> { let (mut bt, mut tn, mut desc, mut cc) = (None, None, None, None); while let Some(k) = m.next_key_seed(Key)? { match k.as_ref() { "type" => direct_de!(@hold m, bt), "tool_name" => direct_de!(@hold m, tn), "description" => direct_de!(@hold m, desc), "cache_control" => if cc.is_some() { m.next_value::<de::IgnoredAny>()?; cc = Some(None); } else { cc = Some(m.next_value_seed(OptCc)?); }, _ => { m.next_value::<de::IgnoredAny>()?; } } } let (Some(Some(Held::Str(bt))), Some(Some(Held::Str(tn)))) = (bt, tn) else { return Ok(None); }; let description = match desc { None | Some(Some(Held::Null)) => None, Some(Some(Held::Str(v))) => Some(v.into_owned()), _ => return Ok(None) }; let cache_control = match cc { None => None, Some(Some(v)) => v, Some(None) => return Ok(None) }; Ok(Some(ToolReferenceBlock { block_type: bt.into_owned(), tool_name: tn.into_owned(), description, cache_control })) } });
            none_seed!(MaybeRefs -> Vec<ToolReferenceBlock>, None, { fn visit_map<A: de::MapAccess<'de>>(self, m: A) -> Result<Self::Value, A::Error> { Checked.visit_map(m).map(|()| None) } fn visit_seq<A: SeqAccess<'de>>(self, mut s: A) -> Result<Self::Value, A::Error> { let mut items = Vec::with_capacity(s.size_hint().unwrap_or(0).min(1024 * 1024 / size_of::<ToolReferenceBlock>().max(1))); while let Some(item) = s.next_element_seed(OptRef)? { let Some(b) = item else { while s.next_element_seed(Checked)?.is_some() {} return Ok(None); }; if items.is_empty() { items.reserve_exact(1); } items.push(b); } items.shrink_to_fit(); Ok(Some(items)) } });
            let (mut kind, mut refs, mut code, mut msg) = (None, None::<Option<Vec<ToolReferenceBlock>>>, None, None); while let Some(k) = m.next_key_seed(Key)? { match k.as_ref() { "type" if kind.is_none() => kind = Some(m.next_value()?), "type" => return Err(de::Error::duplicate_field("type")), "tool_references" => if refs.is_some() { m.next_value::<de::IgnoredAny>()?; refs = Some(None); } else { refs = Some(m.next_value_seed(MaybeRefs)?); }, "error_code" => direct_de!(@hold m, code), "error_message" => direct_de!(@hold m, msg), _ => { m.next_value::<de::IgnoredAny>()?; } } }
            let kind = kind.ok_or_else(|| de::Error::missing_field("type"))?;
            if let Some(Some(tool_references)) = refs { Ok(C::Results(ToolSearchResultContent { block_type: kind, tool_references })) } else if let Some(Some(h)) = code { let error_code = direct_de!(@unit_enum ToolSearchToolResultErrorCode, h)?; let error_message = match msg { None | Some(Some(Held::Null)) => None, Some(Some(Held::Str(s))) => Some(s.into_owned()), _ => return Err(de::Error::custom("invalid error_message")) }; Ok(C::Error(ToolSearchToolResultError { error_type: kind, error_code, error_message })) } else { Err(de::Error::custom("unmatched ToolSearchToolResultContent")) }
        }
    }
);

/// Tool search tool result error
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ToolSearchToolResultError {
    #[serde(rename = "type")]
    pub error_type: String, // "tool_search_tool_result_error"
    pub error_code: ToolSearchToolResultErrorCode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_message: Option<String>,
}

/// Tool search tool result error codes
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ToolSearchToolResultErrorCode {
    InvalidToolInput,
    Unavailable,
    TooManyRequests,
    ExecutionTimeExceeded,
}

/// Tool search tool result block (beta)
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ToolSearchToolResultBlock {
    /// The ID of the tool use this is a result for
    pub tool_use_id: String,

    /// The search results or error
    pub content: ToolSearchToolResultContent,

    /// Cache control for this block
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControl>,
}

/// Container upload block (beta)
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ContainerUploadBlock {
    #[serde(rename = "type")]
    pub block_type: String, // "container_upload"

    /// File ID
    pub file_id: String,

    /// File name
    pub file_name: String,

    /// File path in container
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file_path: Option<String>,
}

/// Memory tool (beta)
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct MemoryTool {
    #[serde(rename = "type")]
    pub tool_type: String, // "memory_20250818"

    pub name: String, // "memory"

    /// Allowed callers for this tool
    pub allowed_callers: Option<Vec<String>>,

    /// Whether to defer loading
    pub defer_loading: Option<bool>,

    /// Whether to use strict mode
    pub strict: Option<bool>,

    /// Input examples
    pub input_examples: Option<Vec<Value>>,

    /// Cache control for this tool
    pub cache_control: Option<CacheControl>,
}

/// Computer use tool (beta)
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ComputerUseTool {
    #[serde(rename = "type")]
    pub tool_type: String, // "computer_20241022" or "computer_20250124"

    pub name: String, // "computer"

    /// Display width
    pub display_width_px: u32,

    /// Display height
    pub display_height_px: u32,

    /// Display number (optional)
    pub display_number: Option<u32>,

    /// Allowed callers for this tool
    pub allowed_callers: Option<Vec<String>>,

    /// Cache control for this tool
    pub cache_control: Option<CacheControl>,
}

/// Beta input content block types (extends InputContentBlock)
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum BetaInputContentBlock {
    Text(TextBlock),
    Image(ImageBlock),
    Document(DocumentBlock),
    ToolUse(ToolUseBlock),
    ToolResult(ToolResultBlock),
    Thinking(ThinkingBlock),
    RedactedThinking(RedactedThinkingBlock),
    ServerToolUse(ServerToolUseBlock),
    SearchResult(SearchResultBlock),
    WebSearchToolResult(WebSearchToolResultBlock),

    McpToolUse(McpToolUseBlock),
    McpToolResult(McpToolResultBlock),

    CodeExecutionToolResult(CodeExecutionToolResultBlock),
    BashCodeExecutionToolResult(BashCodeExecutionToolResultBlock),
    TextEditorCodeExecutionToolResult(TextEditorCodeExecutionToolResultBlock),

    WebFetchToolResult(WebFetchToolResultBlock),

    ToolSearchToolResult(ToolSearchToolResultBlock),
    ToolReference(ToolReferenceBlock),

    ContainerUpload(ContainerUploadBlock),
}

/// Beta output content block types (extends ContentBlock)
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum BetaContentBlock {
    Text {
        text: String,
        citations: Option<Vec<Citation>>,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
    Thinking {
        thinking: String,
        signature: String,
    },
    RedactedThinking {
        data: String,
    },
    ServerToolUse {
        id: String,
        name: String,
        input: Value,
    },
    WebSearchToolResult {
        tool_use_id: String,
        content: WebSearchToolResultContent,
    },

    McpToolUse {
        id: String,
        name: String,
        server_name: String,
        input: Value,
    },
    McpToolResult {
        tool_use_id: String,
        content: Option<ToolResultContent>,
        is_error: Option<bool>,
    },

    CodeExecutionToolResult {
        tool_use_id: String,
        content: CodeExecutionToolResultContent,
    },
    BashCodeExecutionToolResult {
        tool_use_id: String,
        content: BashCodeExecutionToolResultContent,
    },
    TextEditorCodeExecutionToolResult {
        tool_use_id: String,
        content: TextEditorCodeExecutionToolResultContent,
    },

    WebFetchToolResult {
        tool_use_id: String,
        content: WebFetchToolResultContent,
    },

    ToolSearchToolResult {
        tool_use_id: String,
        content: ToolSearchToolResultContent,
    },
    ToolReference {
        tool_name: String,
        description: Option<String>,
    },

    ContainerUpload {
        file_id: String,
        file_name: String,
        file_path: Option<String>,
    },
}

/// Beta tool definition (extends Tool)
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum BetaTool {
    Custom(CustomTool),
    Bash(BashTool),
    TextEditor(TextEditorTool),
    WebSearch(WebSearchTool),

    CodeExecution(CodeExecutionTool),
    McpToolset(McpToolset),
    WebFetch(WebFetchTool),
    ToolSearch(ToolSearchTool),
    Memory(MemoryTool),
    ComputerUse(ComputerUseTool),
}

/// Server tool names for beta features
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BetaServerToolName {
    WebSearch,
    WebFetch,
    CodeExecution,
    BashCodeExecution,
    TextEditorCodeExecution,
    ToolSearchToolRegex,
    ToolSearchToolBm25,
}

/// Server tool caller types (beta)
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ServerToolCaller {
    /// Direct caller (the model itself)
    Direct,
    /// Code execution caller
    #[serde(rename = "code_execution_20250825")]
    CodeExecution20250825,
}

#[cfg(test)]
mod tests {
    use serde_json::{self, json};

    use super::*;

    /// The usage of a message served here writes both cache counters as
    /// integers: zero from the counts alone, the engine's prefix-cache hit
    /// once it is reported beside the input outside the cache (a 945-token
    /// prompt with 896 read from the cache), while the creation counter and
    /// its breakdown stay zero either way.
    #[test]
    fn the_cache_read_counter_is_the_engines_hit_and_the_creation_counter_stays_zero() {
        let plain = serde_json::to_value(Usage::from_counts(945, 12)).unwrap();
        assert_eq!(plain["input_tokens"], 945);
        assert_eq!(plain["cache_read_input_tokens"], 0);
        assert_eq!(plain["cache_creation_input_tokens"], 0);

        let hit =
            serde_json::to_value(Usage::from_counts(49, 12).with_cache_read_input_tokens(896))
                .unwrap();
        assert_eq!(hit["input_tokens"], 49);
        assert_eq!(hit["cache_read_input_tokens"], 896);
        assert_eq!(hit["cache_creation_input_tokens"], 0);
        assert_eq!(
            hit["cache_creation"],
            json!({"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0})
        );

        let miss =
            serde_json::to_value(Usage::from_counts(945, 12).with_cache_read_input_tokens(0))
                .unwrap();
        assert_eq!(
            miss["cache_read_input_tokens"], 0,
            "a miss is an integer zero, never null"
        );
    }

    /// An assistant message carrying an MCP exchange, as the Messages API
    /// answers one under the MCP beta, is read as input: a stored MCP turn
    /// continues and a client's replay of it is accepted.
    #[test]
    fn an_mcp_exchange_is_read_as_input() {
        let message: InputMessage = serde_json::from_value(json!({
            "role": "assistant",
            "content": [
                {"type": "mcp_tool_use", "id": "mcptoolu_1", "name": "lookup", "server_name": "s", "input": {"q": "x"}},
                {"type": "mcp_tool_result", "tool_use_id": "mcptoolu_1", "content": [{"type": "text", "text": "42"}]},
                {"type": "text", "text": "it is 42"}
            ]
        }))
        .expect("an MCP exchange is input");
        let InputContent::Blocks(blocks) = &message.content else {
            panic!("blocks");
        };
        assert!(matches!(
            &blocks[..],
            [
                InputContentBlock::McpToolUse(mcp_use),
                InputContentBlock::McpToolResult(result),
                InputContentBlock::Text(_)
            ] if mcp_use.server_name == "s" && result.tool_use_id == "mcptoolu_1"
        ));
        let written = serde_json::to_value(&message).expect("serializes");
        assert_eq!(written["content"][0]["type"], "mcp_tool_use");
        assert_eq!(written["content"][1]["type"], "mcp_tool_result");
    }

    /// A conversation replaying the public API's server tool results (web
    /// fetch, code execution, bash, the text editor) and a container upload
    /// reads them as input and writes them back as sent, on a create and on a
    /// token count alike.
    #[test]
    fn a_replayed_server_tool_result_or_container_upload_is_accepted() {
        let assistant = json!({"role": "assistant", "content": [
            {"type": "web_fetch_tool_result", "tool_use_id": "srvtoolu_1", "caller": {"type": "direct"},
             "content": {"type": "web_fetch_result", "url": "https://example.com",
                         "content": {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "page"}}}},
            {"type": "code_execution_tool_result", "tool_use_id": "srvtoolu_2",
             "content": {"type": "code_execution_result", "stdout": "4\n", "stderr": "", "return_code": 0, "content": []}},
            {"type": "bash_code_execution_tool_result", "tool_use_id": "srvtoolu_3", "cache_control": {"type": "ephemeral"},
             "content": {"type": "bash_code_execution_result", "stdout": "ok", "stderr": "", "return_code": 0, "content": []}},
            {"type": "text_editor_code_execution_tool_result", "tool_use_id": "srvtoolu_4",
             "content": {"type": "text_editor_code_execution_view_result", "file_type": "text", "content": "x = 1",
                         "num_lines": 1, "start_line": 1, "total_lines": 1}}
        ]});
        let user = json!({"role": "user", "content": [
            {"type": "container_upload", "file_id": "file_1"},
            {"type": "text", "text": "run it"}
        ]});
        for message in [&assistant, &user] {
            let parsed: InputMessage = serde_json::from_value(message.clone())
                .unwrap_or_else(|e| panic!("{message}: {e}"));
            assert_eq!(&serde_json::to_value(&parsed).unwrap(), message);
        }
        let count: CountMessageTokensRequest = serde_json::from_value(json!({
            "model": "m", "messages": [user.clone(), assistant.clone()]
        }))
        .expect("a token count with the blocks reads");
        assert_eq!(count.messages.len(), 2);
    }

    /// A content field that is neither a string nor an array of blocks, or
    /// holds a block that cannot be read, is refused with the block's own
    /// reason: the unknown `type` with the accepted ones, the missing field,
    /// the wrong JSON type; never "data did not match any variant".
    #[test]
    fn an_unreadable_content_block_is_refused_by_its_own_reason() {
        let refusal = |message: Value| {
            serde_json::from_value::<InputMessage>(message)
                .expect_err("refused")
                .to_string()
        };
        let unknown_block = refusal(json!({
            "role": "user",
            "content": [{"type": "a_block_kind_of_no_api", "file_id": "file_1"}]
        }));
        assert!(
            unknown_block.starts_with(
                "unknown variant `a_block_kind_of_no_api`, expected one of `text`, `image`, `document`, `tool_use`, `tool_result`, `thinking`"
            ),
            "{unknown_block}"
        );
        assert!(
            unknown_block.contains("`tool_reference`"),
            "{unknown_block}"
        );
        let unknown_source = refusal(json!({
            "role": "user",
            "content": [{"type": "image", "source": {"type": "a_source_of_no_api"}}]
        }));
        assert!(
            unknown_source.starts_with(
                "unknown variant `a_source_of_no_api`, expected one of `base64`, `url`, `file`"
            ),
            "{unknown_source}"
        );
        let missing_field = refusal(json!({
            "role": "user",
            "content": [{"type": "tool_result", "content": "ok"}]
        }));
        assert!(
            missing_field.starts_with("missing field `tool_use_id`"),
            "{missing_field}"
        );
        let untyped = refusal(json!({"role": "user", "content": [{"text": "hi"}]}));
        assert!(untyped.starts_with("missing field `type`"), "{untyped}");
        let null = refusal(json!({"role": "user", "content": null}));
        assert!(
            null.starts_with("invalid type: null, expected a string or an array of content blocks"),
            "{null}"
        );
        let number = refusal(json!({"role": "user", "content": 5}));
        assert!(
            number.starts_with(
                "invalid type: integer `5`, expected a string or an array of content blocks"
            ),
            "{number}"
        );

        let system = serde_json::from_value::<SystemContent>(json!([{"type": "image"}]))
            .expect_err("refused")
            .to_string();
        assert!(
            system.starts_with("unknown variant `image`, expected `text`"),
            "{system}"
        );
        let system = serde_json::from_value::<SystemContent>(json!({}))
            .expect_err("refused")
            .to_string();
        assert!(
            system.starts_with("invalid type: map, expected a string or an array of text blocks"),
            "{system}"
        );
        let result = serde_json::from_value::<ToolResultContent>(
            json!([{"type": "thinking", "thinking": "x"}]),
        )
        .expect_err("refused")
        .to_string();
        assert!(
            result.starts_with(
                "unknown variant `thinking`, expected one of `text`, `image`, `document`, `search_result`, `tool_reference`"
            ),
            "{result}"
        );

        for content in [json!("hi"), json!([{"type": "text", "text": "hi"}])] {
            let message: InputMessage =
                serde_json::from_value(json!({"role": "user", "content": content}))
                    .expect("accepted");
            assert_eq!(serde_json::to_value(&message.content).unwrap(), content);
        }
        let system: SystemContent = serde_json::from_value(json!("be brief")).expect("accepted");
        assert!(matches!(system, SystemContent::String(ref s) if s == "be brief"));
        let result: ToolResultContent =
            serde_json::from_value(json!([{"type": "text", "text": "ok"}])).expect("accepted");
        assert!(matches!(result, ToolResultContent::Blocks(ref b) if b.len() == 1));
    }

    /// History echoed by Claude Code (a ToolSearch result) and by the Anthropic
    /// Python SDK (thinking without a signature, or with a null one) parses, and
    /// is forwarded with the reference intact and an empty signature.
    #[test]
    fn echoed_tool_reference_and_unsigned_thinking_are_accepted() {
        let request: CreateMessageRequest = serde_json::from_value(json!({
            "model": "m", "max_tokens": 8,
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "t"},
                    {"type": "thinking", "thinking": "u", "signature": null},
                    {"type": "tool_use", "id": "t1", "name": "ToolSearch", "input": {}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1",
                    "content": [{"type": "tool_reference", "tool_name": "WebSearch"}]}]}]
        }))
        .expect("a Messages request");
        let forwarded = serde_json::to_value(&request).unwrap();
        assert_eq!(forwarded["messages"][1]["content"][0]["signature"], "");
        assert_eq!(forwarded["messages"][1]["content"][1]["signature"], "");
        assert_eq!(
            forwarded["messages"][2]["content"][0]["content"][0],
            json!({"type": "tool_reference", "tool_name": "WebSearch"})
        );
    }

    /// A trailing assistant message is continued when it has text and no
    /// tool call: as a string, as text blocks, with thinking before the
    /// text. A tool call closes the turn, and so does a trailing user turn.
    #[test]
    fn a_trailing_assistant_message_with_text_and_no_tool_call_is_continued() {
        let request = |last: Value| -> CreateMessageRequest {
            serde_json::from_value(json!({
                "model": "m",
                "max_tokens": 8,
                "messages": [{"role": "user", "content": "Hello"}, last]
            }))
            .expect("a Messages request")
        };
        let text = json!({"type": "text", "text": "Sure"});
        let thinking = json!({"type": "thinking", "thinking": "hm", "signature": "s"});
        let tool_use = json!({"type": "tool_use", "id": "t1", "name": "lookup", "input": {}});
        assert!(
            request(json!({"role": "assistant", "content": "Sure"})).continues_final_assistant()
        );
        assert!(
            request(json!({"role": "assistant", "content": [text]})).continues_final_assistant()
        );
        assert!(
            request(json!({"role": "assistant", "content": [thinking, text]}))
                .continues_final_assistant()
        );
        assert!(
            !request(json!({"role": "assistant", "content": [text, tool_use]}))
                .continues_final_assistant()
        );
        assert!(
            !request(json!({"role": "assistant", "content": [tool_use]}))
                .continues_final_assistant()
        );
        assert!(
            !request(json!({"role": "user", "content": "Hello again"})).continues_final_assistant()
        );

        let count: CountMessageTokensRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "assistant", "content": "Sure"}]
        }))
        .expect("a count_tokens request");
        assert!(count.continues_final_assistant());
    }

    /// The effort the template renders is the profile's reading of
    /// `output_config.effort`, with the `thinking` block's toggle: as sent
    /// under the default profile; under MiniMax a level the contract names
    /// only (`minimal` as `low`), and none while thinking is off. The
    /// count_tokens request reads the same.
    #[test]
    fn template_reasoning_effort_follows_the_profile() {
        let body = |output_config: Value, thinking: Value| {
            json!({
                "model": "m", "max_tokens": 8, "output_config": output_config, "thinking": thinking,
                "messages": [{"role": "user", "content": "Hello"}]
            })
        };
        for (output_config, thinking, minimax, generic) in [
            (
                json!({"effort": "high"}),
                Value::Null,
                Some("high"),
                Some("high"),
            ),
            (
                json!({"effort": "max"}),
                json!({"type": "enabled", "budget_tokens": 1024}),
                Some("max"),
                Some("max"),
            ),
            (json!({"effort": "none"}), Value::Null, None, Some("none")),
            (
                json!({"effort": "minimal"}),
                Value::Null,
                Some("low"),
                Some("minimal"),
            ),
            (json!({"effort": "64"}), Value::Null, None, Some("64")),
            (
                json!({"effort": "high"}),
                json!({"type": "disabled"}),
                None,
                Some("high"),
            ),
            (
                json!({"effort": "none"}),
                json!({"type": "enabled", "budget_tokens": 1024}),
                None,
                Some("none"),
            ),
            (json!({}), Value::Null, None, None),
        ] {
            let request: CreateMessageRequest =
                serde_json::from_value(body(output_config.clone(), thinking.clone()))
                    .expect("a Messages request");
            assert_eq!(
                request.template_reasoning_effort_for(ProviderProfile::Minimax),
                minimax,
                "MiniMax {output_config} {thinking}"
            );
            assert_eq!(
                request.template_reasoning_effort_for(ProviderProfile::Generic),
                generic,
                "generic {output_config} {thinking}"
            );
            let count: CountMessageTokensRequest = serde_json::from_value(json!({
                "model": "m", "messages": [], "output_config": output_config, "thinking": thinking
            }))
            .expect("a count_tokens request");
            assert_eq!(
                count.template_reasoning_effort_for(ProviderProfile::Minimax),
                minimax
            );
            assert_eq!(
                count.template_reasoning_effort_for(ProviderProfile::Generic),
                generic
            );
        }
    }

    /// `output_config.effort` reads as a Chat `reasoning_effort`: a string
    /// as given, a number as its text, null or absent as none; another type
    /// does not parse. The config's other keys stay with it, and a request
    /// serializes back with the config it came with.
    #[test]
    fn output_config_effort_reads_as_a_reasoning_effort() {
        let body = |output_config: Value| {
            json!({
                "model": "m", "max_tokens": 8, "output_config": output_config,
                "messages": [{"role": "user", "content": "Hello"}]
            })
        };
        for (output_config, effort) in [
            (json!({"effort": "high"}), Some("high")),
            (json!({"effort": 64}), Some("64")),
            (json!({"effort": null}), None),
            (json!({}), None),
            (Value::Null, None),
        ] {
            let request: CreateMessageRequest =
                serde_json::from_value(body(output_config.clone())).expect("a Messages request");
            assert_eq!(request.reasoning_effort(), effort, "{output_config}");
            let count: CountMessageTokensRequest = serde_json::from_value(
                json!({"model": "m", "messages": [], "output_config": output_config}),
            )
            .expect("a count_tokens request");
            assert_eq!(count.reasoning_effort(), effort);
        }
        assert!(
            serde_json::from_value::<CreateMessageRequest>(body(json!({"effort": ["low"]})))
                .is_err()
        );

        let with_format = body(json!({
            "effort": "low", "format": {"type": "json_schema", "schema": {"type": "object"}},
            "beta_key": true
        }));
        let request: CreateMessageRequest =
            serde_json::from_value(with_format.clone()).expect("a Messages request");
        assert_eq!(
            request
                .output_config
                .as_ref()
                .and_then(|config| config.format.as_ref()),
            Some(&OutputFormat::JsonSchema {
                schema: json!({"type": "object"})
            })
        );
        let back = serde_json::to_value(&request).expect("serializes");
        assert_eq!(back["output_config"], with_format["output_config"]);
    }

    /// The output config and the format under its earlier name ride behind
    /// a pointer each: the request every Messages call carries is 464 bytes
    /// on 64-bit targets (688 with the two inline, 544 before they were
    /// typed), and with the `Arc` header the gateway adds it fits the
    /// allocator's 512-byte class (it had moved up to the 768 one). A field
    /// that grows it past the class needs its own read of the Messages route.
    #[test]
    fn the_output_config_and_the_output_format_ride_behind_a_pointer_each() {
        let request: CreateMessageRequest =
            serde_json::from_value(json!({"model": "m", "max_tokens": 8, "messages": []}))
                .expect("the smallest valid request");
        assert_eq!(size_of_val(&request.output_config), size_of::<usize>());
        assert_eq!(size_of_val(&request.output_format), size_of::<usize>());
        let arc_header = 2 * size_of::<usize>();
        assert!(
            size_of::<CreateMessageRequest>() + arc_header <= 512,
            "the request is {} bytes",
            size_of::<CreateMessageRequest>()
        );
    }

    /// The answer's schema comes from `output_config.format`, else from the
    /// field's earlier top-level name, `output_format`; `null` under either,
    /// an `output_config` without `format`, and no field at all name none.
    /// The format's one `type` is `json_schema`, with its `schema`.
    #[test]
    fn the_output_schema_comes_from_output_config_format_else_output_format() {
        let request = |extra: Value| -> Result<CreateMessageRequest, serde_json::Error> {
            let mut body = json!({"model": "m", "max_tokens": 8, "messages": []});
            body.as_object_mut()
                .expect("an object")
                .extend(extra.as_object().expect("an object").clone());
            serde_json::from_value(body)
        };
        let schema = json!({"type": "object", "properties": {"a": {"type": "string"}}});
        let format = json!({"type": "json_schema", "schema": schema});
        let other = json!({"type": "json_schema", "schema": {"type": "object"}});
        assert_eq!(
            request(json!({"output_config": {"format": format}}))
                .expect("parses")
                .output_schema(),
            Some(&schema)
        );
        assert_eq!(
            request(json!({"output_format": format}))
                .expect("parses")
                .output_schema(),
            Some(&schema)
        );
        assert_eq!(
            request(json!({"output_config": {"format": format}, "output_format": other}))
                .expect("parses")
                .output_schema(),
            Some(&schema),
            "the current field wins"
        );
        for extra in [
            json!({}),
            json!({"output_format": null}),
            json!({"output_config": {"format": null}}),
            json!({"output_config": {"effort": "high"}}),
        ] {
            assert_eq!(
                request(extra.clone()).expect("parses").output_schema(),
                None,
                "{extra}"
            );
        }
        for (extra, refused_for) in [
            (
                json!({"output_config": {"format": {"type": "xml", "schema": {}}}}),
                "unknown variant `xml`",
            ),
            (
                json!({"output_format": {"type": "json_schema"}}),
                "missing field `schema`",
            ),
        ] {
            let error = request(extra.clone()).expect_err("refused").to_string();
            assert!(error.contains(refused_for), "{extra}: {error}");
        }
    }

    #[test]
    fn tool_use_block_carries_the_caller_the_public_api_reports() {
        let block: ContentBlock = serde_json::from_value(json!({
            "type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"q": "x"}
        }))
        .expect("a block without a caller still parses");
        let value = serde_json::to_value(&block).expect("serialize");
        assert_eq!(value["caller"], json!({"type": "direct"}), "{value}");
        assert_eq!(value["input"], json!({"q": "x"}));

        let block: ContentBlock = serde_json::from_value(json!({
            "type": "tool_use", "id": "toolu_2", "name": "lookup", "input": {},
            "caller": {"type": "code_execution_20250825", "tool_id": "srvtoolu_1"}
        }))
        .expect("parse");
        assert!(matches!(
            &block,
            ContentBlock::ToolUse { caller: ToolUseCaller::CodeExecution20250825 { tool_id }, .. }
                if tool_id == "srvtoolu_1"
        ));
        let value = serde_json::to_value(&block).expect("serialize");
        assert_eq!(value["caller"]["type"], "code_execution_20250825");
    }

    /// A caller kind this build does not know (one the public API adds later)
    /// must not fail the parse of an upstream answer: it is kept as sent.
    #[test]
    fn an_unknown_caller_kind_of_an_upstream_block_is_kept_as_sent() {
        let caller =
            json!({"type": "some_future_tool_20270101", "tool_id": "srvtoolu_9", "extra": 1});
        let block: ContentBlock = serde_json::from_value(json!({
            "type": "tool_use", "id": "toolu_3", "name": "lookup", "input": {}, "caller": caller
        }))
        .expect("an unknown caller kind still parses");
        assert!(matches!(
            &block,
            ContentBlock::ToolUse {
                caller: ToolUseCaller::Other(_),
                ..
            }
        ));
        let value = serde_json::to_value(&block).expect("serialize");
        assert_eq!(value["caller"], caller, "{value}");
    }

    #[test]
    fn test_system_blocks_preserve_type_field() {
        let input = json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 100,
            "system": [
                {"type": "text", "text": "system prompt", "cache_control": {"type": "ephemeral"}}
            ]
        });

        let req: CreateMessageRequest = serde_json::from_value(input).expect("should deserialize");
        let reserialized = serde_json::to_value(&req).expect("should serialize");

        let system_blocks = reserialized.get("system").unwrap().as_array().unwrap();
        let first_block = &system_blocks[0];
        assert_eq!(
            first_block.get("type").and_then(|v| v.as_str()),
            Some("text"),
            "system block must retain 'type' field after round-trip: got {first_block:?}",
        );
    }

    #[test]
    fn test_message_content_blocks_preserve_type_field() {
        let input = json!({
            "model": "test",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "hello", "cache_control": {"type": "ephemeral"}}
                ]
            }],
            "max_tokens": 100
        });

        let req: CreateMessageRequest = serde_json::from_value(input).expect("should deserialize");
        let reserialized = serde_json::to_value(&req).expect("should serialize");

        let msg = &reserialized["messages"][0];
        let content_blocks = msg["content"].as_array().unwrap();
        let first_block = &content_blocks[0];
        assert_eq!(
            first_block.get("type").and_then(|v| v.as_str()),
            Some("text"),
            "content block must retain 'type' field: got {first_block:?}",
        );
    }

    #[test]
    fn test_unknown_fields_preserved_via_flatten() {
        let input = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 100,
            "thinking": {"type": "adaptive"},
            "context_management": {"edits": [{"type": "clear_thinking", "keep": "all"}]},
            "output_config": {"effort": "high"},
            "stream": true
        });

        let req: CreateMessageRequest =
            serde_json::from_value(input.clone()).expect("should deserialize");
        assert!(matches!(
            req.thinking,
            Some(ThinkingConfig::Adaptive { .. })
        ));

        let reserialized = serde_json::to_value(&req).expect("should serialize");
        assert_eq!(
            reserialized.get("context_management"),
            input.get("context_management"),
            "context_management must survive round-trip"
        );
        assert_eq!(
            reserialized.get("output_config"),
            input.get("output_config"),
            "output_config must survive round-trip"
        );
    }

    fn base_request() -> CreateMessageRequest {
        CreateMessageRequest {
            output_config: None,
            output_format: None,
            model: "claude-test".to_string(),
            messages: vec![InputMessage {
                output_config: None,
                clear_at: None,
                role: Role::User,
                content: InputContent::String("hello".to_string()),
            }],
            max_tokens: 16,
            metadata: None,
            service_tier: None,
            stop_sequences: None,
            stream: None,
            system: None,
            temperature: None,
            thinking: None,
            tool_choice: None,
            tools: None,
            top_k: None,
            top_p: None,
            container: None,
            mcp_servers: None,
            thread: None,
            rid: None,
            other: Map::new(),
        }
    }

    fn custom_tool(name: &str) -> Tool {
        Tool::Custom(CustomTool {
            name: name.to_string(),
            tool_type: None,
            description: Some("test tool".to_string()),
            input_schema: InputSchema {
                schema_type: "object".to_string(),
                properties: None,
                required: None,
                additional: Map::new(),
            },
            defer_loading: None,
            cache_control: None,
            extra: Map::new(),
        })
    }

    fn mcp_toolset(configs: Option<HashMap<String, McpToolConfig>>) -> Tool {
        Tool::McpToolset(McpToolset {
            tools: None,
            toolset_type: "mcp_toolset".to_string(),
            mcp_server_name: "brave".to_string(),
            default_config: None,
            configs,
            cache_control: None,
        })
    }

    fn mcp_server_config() -> McpServerConfig {
        McpServerConfig {
            server_type: "url".to_string(),
            name: "brave".to_string(),
            url: "https://example.com/mcp".to_string(),
            authorization_token: None,
            tool_configuration: None,
        }
    }
    #[test]
    fn test_tool_mcp_toolset_defer_loading_deserialization() {
        let json = r#"{
            "type": "mcp_toolset",
            "mcp_server_name": "brave",
            "default_config": {"defer_loading": true}
        }"#;

        let tool: Tool = serde_json::from_str(json).expect("Failed to deserialize McpToolset Tool");
        match tool {
            Tool::McpToolset(ts) => {
                assert_eq!(ts.mcp_server_name, "brave");
                let default_config = ts.default_config.expect("default_config should be Some");
                assert_eq!(default_config.defer_loading, Some(true));
            }
            other => panic!(
                "Expected McpToolset, got {:?}",
                std::mem::discriminant(&other)
            ),
        }
    }

    /// An Anthropic-defined tool reads as `ToolSearch` and is written back as
    /// the client sent it, its configuration included: a web search tool's
    /// domain filters, use cap and location, a web fetch tool's, a computer
    /// tool's display size, a text editor's `max_characters`, and a bash
    /// tool's `defer_loading`, `strict` and `input_examples`.
    #[test]
    fn an_anthropic_defined_tool_keeps_its_configuration() {
        for tool in [
            json!({
                "type": "web_search_20250305", "name": "web_search",
                "allowed_domains": ["example.com"], "max_uses": 3,
                "user_location": {"type": "approximate", "city": "Paris", "country": "FR"}
            }),
            json!({
                "type": "web_fetch_20250910", "name": "web_fetch",
                "blocked_domains": ["example.org"], "max_uses": 2,
                "max_content_tokens": 1000, "citations": {"enabled": true}
            }),
            json!({
                "type": "computer_20250124", "name": "computer",
                "display_width_px": 1024, "display_height_px": 768, "display_number": 1
            }),
            json!({
                "type": "text_editor_20250728", "name": "str_replace_based_edit_tool",
                "max_characters": 10000
            }),
            json!({
                "type": "bash_20250124", "name": "bash", "defer_loading": true,
                "strict": true, "input_examples": [{"command": "ls"}]
            }),
        ] {
            let parsed: Tool =
                serde_json::from_value(tool.clone()).unwrap_or_else(|e| panic!("{tool}: {e}"));
            assert!(matches!(parsed, Tool::ToolSearch(_)), "{tool}");
            assert_eq!(serde_json::to_value(&parsed).unwrap(), tool);
        }
    }

    #[test]
    fn test_tool_search_tool_deserialization() {
        let json = r#"{
            "type": "tool_search_tool_regex_20251119",
            "name": "tool_search_tool_regex"
        }"#;

        let tool: Tool = serde_json::from_str(json).expect("Failed to deserialize ToolSearch Tool");
        match tool {
            Tool::ToolSearch(ts) => {
                assert_eq!(ts.name, "tool_search_tool_regex");
                assert_eq!(ts.tool_type, "tool_search_tool_regex_20251119");
            }
            other => panic!(
                "Expected ToolSearch, got {:?}",
                std::mem::discriminant(&other)
            ),
        }
    }

    /// The blocks of the public API's answers this build does not read: the
    /// web fetch, code execution, bash and text editor results and a
    /// container upload, in the SDK's shapes.
    fn blocks_this_build_does_not_read() -> Vec<Value> {
        vec![
            json!({
                "type": "web_fetch_tool_result", "tool_use_id": "srvtoolu_1",
                "content": {
                    "type": "web_fetch_result", "url": "https://example.com",
                    "retrieved_at": "2026-11-13T00:00:00Z",
                    "content": {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "page"}}
                }
            }),
            json!({
                "type": "code_execution_tool_result", "tool_use_id": "srvtoolu_2",
                "content": {"type": "code_execution_result", "stdout": "4\n", "stderr": "", "return_code": 0, "content": []}
            }),
            json!({
                "type": "bash_code_execution_tool_result", "tool_use_id": "srvtoolu_3",
                "content": {"type": "bash_code_execution_result", "stdout": "ok", "stderr": "", "return_code": 0, "content": []}
            }),
            json!({
                "type": "text_editor_code_execution_tool_result", "tool_use_id": "srvtoolu_4",
                "content": {"type": "text_editor_code_execution_view_result", "file_type": "text", "content": "x = 1", "num_lines": 1, "start_line": 1, "total_lines": 1}
            }),
            json!({"type": "container_upload", "file_id": "file_1"}),
        ]
    }

    /// An answer with a block this build does not read parses, the block kept
    /// as `ContentBlock::Other` and written back as the upstream sent it,
    /// beside the blocks it reads; a streamed block reads the same way.
    #[test]
    fn an_answer_keeps_a_block_this_build_does_not_read() {
        for block in blocks_this_build_does_not_read() {
            let answer = json!({
                "id": "msg_1", "type": "message", "role": "assistant", "model": "m",
                "content": [{"type": "text", "text": "before"}, block.clone()],
                "stop_reason": "end_turn", "stop_sequence": null, "stop_details": null,
                "usage": {"input_tokens": 1, "output_tokens": 1}, "container": null
            });
            let message: Message =
                serde_json::from_value(answer.clone()).unwrap_or_else(|e| panic!("{block}: {e}"));
            assert!(matches!(message.content[0], ContentBlock::Text { .. }));
            assert!(matches!(&message.content[1], ContentBlock::Other(kept) if *kept == block));
            assert_eq!(serde_json::to_value(&message).unwrap()["content"][1], block);

            let start =
                json!({"type": "content_block_start", "index": 1, "content_block": block.clone()});
            let event: MessageStreamEvent =
                serde_json::from_value(start.clone()).unwrap_or_else(|e| panic!("{block}: {e}"));
            assert_eq!(serde_json::to_value(&event).unwrap(), start);
        }
        for not_a_block in [json!("text"), json!(1), json!(null), json!([])] {
            assert!(
                serde_json::from_value::<ContentBlock>(not_a_block.clone()).is_err(),
                "{not_a_block}"
            );
        }
    }

    #[test]
    fn test_content_block_tool_search_tool_result_deserialization() {
        let json = r#"{
            "type": "tool_search_tool_result",
            "tool_use_id": "srvtoolu_015dw5iXvktXLmqwpyzo4Dp2",
            "content": {
                "type": "tool_search_tool_search_result",
                "tool_references": [
                    {"type": "tool_reference", "tool_name": "get_weather"}
                ]
            }
        }"#;

        let block: ContentBlock = serde_json::from_str(json)
            .expect("Failed to deserialize tool_search_tool_result ContentBlock");
        match block {
            ContentBlock::ToolSearchToolResult {
                tool_use_id,
                content,
            } => {
                assert_eq!(tool_use_id, "srvtoolu_015dw5iXvktXLmqwpyzo4Dp2");
                let ToolSearchToolResultContent::Results(content) = content else {
                    panic!("Expected the search's results");
                };
                assert_eq!(content.tool_references.len(), 1);
                assert_eq!(content.tool_references[0].tool_name, "get_weather");
            }
            _ => panic!("Expected ToolSearchToolResult variant"),
        }
    }

    /// An image or a document whose source is a file uploaded through the
    /// public API's Files API reads, and is written back as sent.
    #[test]
    fn an_image_or_document_with_a_file_source_is_accepted() {
        let content = json!([
            {"type": "image", "source": {"type": "file", "file_id": "file_011CNha8iCJcU1wXNR6q4V8w"}},
            {"type": "document", "source": {"type": "file", "file_id": "file_011CPMxVD3fHLUhvTqtsQA5w"}},
            {"type": "text", "text": "Compare the chart with the report."}
        ]);
        let request: CreateMessageRequest = serde_json::from_value(json!({
            "model": "m",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": content}]
        }))
        .unwrap();
        let written = serde_json::to_value(&request).unwrap();
        assert_eq!(written["messages"][0]["content"], content);
    }

    /// A search result's text items are written with their `type`, which the
    /// public API requires of them, whether the block stands in a message or
    /// in a tool result; an item read without one is written with it.
    #[test]
    fn a_search_results_text_items_keep_their_type() {
        let search_result = json!({
            "type": "search_result",
            "source": "https://docs.example.com/install",
            "title": "Install",
            "content": [{"type": "text", "text": "Run the installer."}]
        });
        let request: CreateMessageRequest = serde_json::from_value(json!({
            "model": "m",
            "max_tokens": 16,
            "messages": [
                {"role": "user", "content": [search_result.clone()]},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "toolu_1", "name": "search", "input": {}}
                ]},
                {"role": "user", "content": [{
                    "type": "tool_result",
                    "tool_use_id": "toolu_1",
                    "content": [search_result.clone()]
                }]}
            ]
        }))
        .unwrap();
        let written = serde_json::to_value(&request).unwrap();
        assert_eq!(written["messages"][0]["content"][0], search_result);
        assert_eq!(
            written["messages"][2]["content"][0]["content"][0],
            search_result
        );

        let untyped: InputContentBlock = serde_json::from_value(json!({
            "type": "search_result",
            "source": "https://docs.example.com/install",
            "title": "Install",
            "content": [{"text": "Run the installer."}]
        }))
        .unwrap();
        assert_eq!(serde_json::to_value(&untyped).unwrap(), search_result);

        let other = serde_json::from_value::<InputContentBlock>(json!({
            "type": "search_result",
            "source": "https://docs.example.com/install",
            "title": "Install",
            "content": [{"type": "image", "text": "Run the installer."}]
        }));
        assert!(other.is_err(), "an item of a type the API does not define");
    }

    /// A web search's results and errors read and write as the public API
    /// writes them: each result with its `type` and its null `page_age`, and
    /// the `request_too_large` error. A result read without its `type` is
    /// written with it, which the public API requires of a replayed one.
    #[test]
    fn a_web_search_result_reads_and_writes_as_the_public_api_writes_it() {
        let results = json!({
            "type": "web_search_tool_result",
            "tool_use_id": "srvtoolu_1",
            "content": [{
                "type": "web_search_result",
                "title": "Claude Shannon",
                "url": "https://en.wikipedia.org/wiki/Claude_Shannon",
                "encrypted_content": "EqgfCioIARgBIiQ3",
                "page_age": null
            }]
        });
        let block: ContentBlock = serde_json::from_value(results.clone()).unwrap();
        assert_eq!(serde_json::to_value(&block).unwrap(), results);

        let error = json!({
            "type": "web_search_tool_result",
            "tool_use_id": "srvtoolu_2",
            "content": {"type": "web_search_tool_result_error", "error_code": "request_too_large"}
        });
        let block: ContentBlock = serde_json::from_value(error.clone()).unwrap();
        assert_eq!(serde_json::to_value(&block).unwrap(), error);

        let request: CreateMessageRequest = serde_json::from_value(json!({
            "model": "m",
            "max_tokens": 16,
            "messages": [
                {"role": "user", "content": "Who was Claude Shannon?"},
                {"role": "assistant", "content": [{
                    "type": "web_search_tool_result",
                    "tool_use_id": "srvtoolu_1",
                    "content": [{
                        "title": "Claude Shannon",
                        "url": "https://en.wikipedia.org/wiki/Claude_Shannon",
                        "encrypted_content": "EqgfCioIARgBIiQ3"
                    }]
                }]}
            ]
        }))
        .unwrap();
        let written = serde_json::to_value(&request).unwrap();
        assert_eq!(
            written["messages"][1]["content"][0]["content"],
            results["content"]
        );
    }

    /// A tool search that ended with an error reads and writes as the public
    /// API writes it, in an answer and replayed in a request.
    #[test]
    fn a_tool_search_error_reads_and_writes_as_the_public_api_writes_it() {
        let error = json!({
            "type": "tool_search_tool_result",
            "tool_use_id": "srvtoolu_1",
            "content": {
                "type": "tool_search_tool_result_error",
                "error_code": "execution_time_exceeded",
                "error_message": "The tool search took too long."
            }
        });
        let block: ContentBlock = serde_json::from_value(error.clone()).unwrap();
        let ContentBlock::ToolSearchToolResult {
            content: ToolSearchToolResultContent::Error(ref reason),
            ..
        } = block
        else {
            panic!("Expected the search's error, got {block:?}");
        };
        assert!(matches!(
            reason.error_code,
            ToolSearchToolResultErrorCode::ExecutionTimeExceeded
        ));
        assert_eq!(serde_json::to_value(&block).unwrap(), error);

        let replayed: InputContentBlock = serde_json::from_value(error.clone()).unwrap();
        assert_eq!(serde_json::to_value(&replayed).unwrap(), error);
    }

    /// A tool reference in a replayed tool search result keeps its cache
    /// breakpoint, as the public API takes it.
    #[test]
    fn a_replayed_tool_reference_keeps_its_cache_breakpoint() {
        let references = json!({
            "type": "tool_search_tool_result",
            "tool_use_id": "srvtoolu_1",
            "content": {
                "type": "tool_search_tool_search_result",
                "tool_references": [{
                    "type": "tool_reference",
                    "tool_name": "get_weather",
                    "cache_control": {"type": "ephemeral"}
                }]
            }
        });
        let replayed: InputContentBlock = serde_json::from_value(references.clone()).unwrap();
        assert_eq!(serde_json::to_value(&replayed).unwrap(), references);
    }

    /// A document's content source and the request's container take the
    /// string form the public API allows beside their other form, and each
    /// form is written back as sent.
    #[test]
    fn a_content_source_and_a_container_take_their_string_forms() {
        for content in [
            json!("The document's text."),
            json!([{"type": "text", "text": "The document's text."}]),
        ] {
            let request: CreateMessageRequest = serde_json::from_value(json!({
                "model": "m",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": [{
                    "type": "document",
                    "source": {"type": "content", "content": content}
                }]}]
            }))
            .unwrap();
            let written = serde_json::to_value(&request).unwrap();
            assert_eq!(
                written["messages"][0]["content"][0]["source"]["content"],
                content
            );
        }

        for container in [json!("container_011CZ"), json!({"id": "container_011CZ"})] {
            let request: CreateMessageRequest = serde_json::from_value(json!({
                "model": "m",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "Run the script again."}],
                "container": container
            }))
            .unwrap();
            let written = serde_json::to_value(&request).unwrap();
            assert_eq!(written["container"], container);
        }

        for (container, expected) in [
            (
                json!(5),
                "invalid type: integer `5`, expected a container id",
            ),
            (
                json!({"id": 5}),
                "invalid type: integer `5`, expected a string",
            ),
        ] {
            let refused = serde_json::from_value::<CreateMessageRequest>(json!({
                "model": "m",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "Run the script again."}],
                "container": container
            }))
            .expect_err("a malformed container")
            .to_string();
            assert!(refused.contains(expected), "{refused}");
        }
    }

    #[test]
    fn test_content_block_server_tool_use_deserialization() {
        let json = r#"{
            "type": "server_tool_use",
            "id": "srvtoolu_015dw5iXvktXLmqwpyzo4Dp2",
            "name": "tool_search_tool_regex",
            "input": {"query": "weather"}
        }"#;

        let block: ContentBlock =
            serde_json::from_str(json).expect("Failed to deserialize server_tool_use ContentBlock");
        match block {
            ContentBlock::ServerToolUse { id, name, input: _ } => {
                assert_eq!(id, "srvtoolu_015dw5iXvktXLmqwpyzo4Dp2");
                assert_eq!(name, "tool_search_tool_regex");
            }
            _ => panic!("Expected ServerToolUse variant"),
        }
    }

    #[test]
    fn test_content_block_tool_reference_deserialization() {
        let json = r#"{
            "type": "tool_reference",
            "tool_name": "get_weather",
            "description": "Get the weather for a location"
        }"#;

        let block: ContentBlock =
            serde_json::from_str(json).expect("Failed to deserialize tool_reference ContentBlock");
        match block {
            ContentBlock::ToolReference {
                tool_name,
                description,
            } => {
                assert_eq!(tool_name, "get_weather");
                assert_eq!(description.unwrap(), "Get the weather for a location");
            }
            _ => panic!("Expected ToolReference variant"),
        }
    }

    #[test]
    fn test_tool_choice_auto_requires_tools() {
        let mut request = base_request();
        request.tool_choice = Some(ToolChoice::Auto {
            disable_parallel_tool_use: None,
        });

        assert!(request.validate().is_err());
    }

    #[test]
    fn test_tool_choice_any_requires_tools() {
        let mut request = base_request();
        request.tool_choice = Some(ToolChoice::Any {
            disable_parallel_tool_use: None,
        });

        assert!(request.validate().is_err());
    }

    #[test]
    fn test_tool_choice_auto_with_tools_is_valid() {
        let mut request = base_request();
        request.tool_choice = Some(ToolChoice::Auto {
            disable_parallel_tool_use: None,
        });
        request.tools = Some(vec![custom_tool("get_weather")]);

        assert!(request.validate().is_ok());
    }

    #[test]
    fn test_tool_choice_any_with_tools_is_valid() {
        let mut request = base_request();
        request.tool_choice = Some(ToolChoice::Any {
            disable_parallel_tool_use: None,
        });
        request.tools = Some(vec![custom_tool("get_weather")]);

        assert!(request.validate().is_ok());
    }

    #[test]
    fn test_tool_choice_specific_tool_requires_tools() {
        let mut request = base_request();
        request.tool_choice = Some(ToolChoice::Tool {
            name: "get_weather".to_string(),
            disable_parallel_tool_use: None,
        });

        assert!(request.validate().is_err());
    }

    #[test]
    fn test_tool_choice_specific_tool_must_exist() {
        let mut request = base_request();
        request.tool_choice = Some(ToolChoice::Tool {
            name: "get_weather".to_string(),
            disable_parallel_tool_use: None,
        });
        request.tools = Some(vec![custom_tool("search_web")]);

        assert!(request.validate().is_err());
    }

    #[test]
    fn test_tool_choice_none_without_tools_is_valid() {
        let mut request = base_request();
        request.tool_choice = Some(ToolChoice::None);

        assert!(request.validate().is_ok());
    }

    #[test]
    fn test_tool_choice_specific_tool_is_valid_when_declared() {
        let mut request = base_request();
        request.tool_choice = Some(ToolChoice::Tool {
            name: "get_weather".to_string(),
            disable_parallel_tool_use: None,
        });
        request.tools = Some(vec![custom_tool("get_weather")]);

        assert!(request.validate().is_ok());
    }

    #[test]
    fn test_tool_choice_specific_tool_is_valid_with_mcp_toolset() {
        let mut request = base_request();
        request.tool_choice = Some(ToolChoice::Tool {
            name: "get_weather".to_string(),
            disable_parallel_tool_use: None,
        });
        request.tools = Some(vec![mcp_toolset(None)]);
        request.mcp_servers = Some(vec![mcp_server_config()]);

        assert!(request.validate().is_ok());
    }

    #[test]
    fn test_tool_choice_specific_tool_uses_mcp_toolset_default_when_override_missing() {
        let mut request = base_request();
        request.tool_choice = Some(ToolChoice::Tool {
            name: "get_weather".to_string(),
            disable_parallel_tool_use: None,
        });
        request.tools = Some(vec![mcp_toolset(Some(HashMap::from([(
            "search_web".to_string(),
            McpToolConfig {
                enabled: Some(false),
                defer_loading: None,
            },
        )])))]);
        request.mcp_servers = Some(vec![mcp_server_config()]);

        assert!(request.validate().is_ok());
    }

    #[test]
    fn test_tool_choice_specific_tool_must_be_enabled_in_mcp_toolset_configs() {
        let mut request = base_request();
        request.tool_choice = Some(ToolChoice::Tool {
            name: "get_weather".to_string(),
            disable_parallel_tool_use: None,
        });
        request.tools = Some(vec![mcp_toolset(Some(HashMap::from([(
            "get_weather".to_string(),
            McpToolConfig {
                enabled: Some(false),
                defer_loading: None,
            },
        )])))]);
        request.mcp_servers = Some(vec![mcp_server_config()]);

        assert!(request.validate().is_err());
    }

    #[test]
    fn test_thinking_config_adaptive_minimal() {
        let cfg: ThinkingConfig = serde_json::from_str(r#"{"type":"adaptive"}"#).unwrap();
        match cfg {
            ThinkingConfig::Adaptive { display, .. } => assert_eq!(display, None),
            other => panic!("expected Adaptive, got {other:?}"),
        }
    }

    #[test]
    fn test_thinking_config_adaptive_with_display() {
        let cfg: ThinkingConfig =
            serde_json::from_str(r#"{"type":"adaptive","display":"omitted"}"#).unwrap();
        match cfg {
            ThinkingConfig::Adaptive { display, .. } => {
                assert_eq!(display, Some(ThinkingDisplay::Omitted));
            }
            other => panic!("expected Adaptive, got {other:?}"),
        }

        let cfg: ThinkingConfig =
            serde_json::from_str(r#"{"type":"adaptive","display":"summarized"}"#).unwrap();
        match cfg {
            ThinkingConfig::Adaptive { display, .. } => {
                assert_eq!(display, Some(ThinkingDisplay::Summarized));
            }
            other => panic!("expected Adaptive, got {other:?}"),
        }
    }

    #[test]
    fn test_thinking_config_adaptive_round_trip_omits_null_display() {
        let cfg = ThinkingConfig::Adaptive {
            display: None,
            block_binding: None,
        };
        let json = serde_json::to_string(&cfg).unwrap();
        assert_eq!(json, r#"{"type":"adaptive"}"#);
    }

    #[test]
    fn test_thinking_config_existing_variants_still_work() {
        let cfg: ThinkingConfig =
            serde_json::from_str(r#"{"type":"enabled","budget_tokens":1024}"#).unwrap();
        assert!(matches!(
            cfg,
            ThinkingConfig::Enabled {
                budget_tokens: Some(1024),
                display: None,
                ..
            }
        ));

        let cfg: ThinkingConfig = serde_json::from_str(r#"{"type":"disabled"}"#).unwrap();
        assert!(matches!(cfg, ThinkingConfig::Disabled));
    }

    #[test]
    fn test_thinking_config_enabled_with_display() {
        let cfg: ThinkingConfig = serde_json::from_str(
            r#"{"type":"enabled","budget_tokens":2048,"display":"summarized"}"#,
        )
        .unwrap();
        match cfg {
            ThinkingConfig::Enabled {
                budget_tokens,
                display,
                ..
            } => {
                assert_eq!(budget_tokens, Some(2048));
                assert_eq!(display, Some(ThinkingDisplay::Summarized));
            }
            other => panic!("expected Enabled, got {other:?}"),
        }
    }

    #[test]
    fn test_thinking_config_enabled_round_trip_omits_null_display() {
        let cfg = ThinkingConfig::Enabled {
            budget_tokens: Some(1024),
            display: None,
            block_binding: None,
        };
        let json = serde_json::to_string(&cfg).unwrap();
        assert_eq!(json, r#"{"type":"enabled","budget_tokens":1024}"#);
    }

    /// `display` takes every documented value under `adaptive` and
    /// `enabled` alike, and each comes back out as it went in.
    #[test]
    fn thinking_display_takes_every_documented_value() {
        for (name, display) in ThinkingDisplay::VALUES {
            for input in [
                json!({"type": "adaptive", "display": name}),
                json!({"type": "enabled", "budget_tokens": 1024, "display": name}),
            ] {
                let cfg: ThinkingConfig = serde_json::from_value(input.clone()).expect(name);
                let parsed = match &cfg {
                    ThinkingConfig::Adaptive { display, .. }
                    | ThinkingConfig::Enabled { display, .. } => *display,
                    ThinkingConfig::Disabled | ThinkingConfig::BetweenTools { .. } => None,
                };
                assert_eq!(parsed, Some(display), "{input}");
                assert_eq!(serde_json::to_value(&cfg).unwrap(), input);
            }
        }
        assert_eq!(
            ThinkingDisplay::EXPECTED,
            format!(
                "one of {}",
                ThinkingDisplay::VALUES
                    .iter()
                    .map(|(name, _)| format!("`{name}`"))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        );
    }

    /// A `display` outside the set is refused with the field's name and the
    /// set, a wrong type the same way; `null` is no display. The words open
    /// with serde's own, so the public `code` follows them.
    #[test]
    fn thinking_display_outside_the_documented_set_is_refused_by_name() {
        let refusal = |input: Value| -> String {
            serde_json::from_value::<ThinkingConfig>(input.clone())
                .expect_err(&input.to_string())
                .to_string()
        };
        assert_eq!(
            refusal(json!({"type": "adaptive", "display": "full"})),
            "unknown variant `full` for `thinking.display`, expected one of `summarized`, `omitted`, `updates`, `titles`"
        );
        assert_eq!(
            refusal(json!({"type": "enabled", "budget_tokens": 1024, "display": "Updates"})),
            "unknown variant `Updates` for `thinking.display`, expected one of `summarized`, `omitted`, `updates`, `titles`"
        );
        assert_eq!(
            refusal(json!({"type": "adaptive", "display": 1})),
            "invalid type: integer `1`, expected one of `summarized`, `omitted`, `updates`, `titles`"
        );
        let cfg: ThinkingConfig =
            serde_json::from_value(json!({"type": "adaptive", "display": null})).unwrap();
        assert!(matches!(
            cfg,
            ThinkingConfig::Adaptive { display: None, .. }
        ));
    }

    /// `omitted` is the one value that returns the thinking blocks without
    /// their text; the request states the display under `adaptive` and
    /// `enabled` alike, and none under `disabled` or without `thinking`.
    #[test]
    fn thinking_display_decides_whether_the_thinking_text_is_returned() {
        assert!(ThinkingDisplay::Summarized.returns_text());
        assert!(ThinkingDisplay::Updates.returns_text());
        assert!(!ThinkingDisplay::Omitted.returns_text());
        assert!(!ThinkingDisplay::Titles.returns_text());
        let display = |thinking: Value| -> Option<ThinkingDisplay> {
            let request: CreateMessageRequest = serde_json::from_value(json!({
                "model": "m", "max_tokens": 16, "messages": [], "thinking": thinking
            }))
            .expect("the request deserializes");
            request.thinking_display()
        };
        assert_eq!(
            display(json!({"type": "adaptive", "display": "omitted"})),
            Some(ThinkingDisplay::Omitted)
        );
        assert_eq!(
            display(json!({"type": "enabled", "budget_tokens": 1024, "display": "updates"})),
            Some(ThinkingDisplay::Updates)
        );
        assert_eq!(
            display(json!({"type": "enabled", "budget_tokens": 1024, "display": "summarized"})),
            Some(ThinkingDisplay::Summarized)
        );
        assert_eq!(display(json!({"type": "adaptive"})), None);
        assert_eq!(display(json!({"type": "disabled"})), None);
        assert_eq!(display(json!({"type": "between_tools"})), None);
        assert_eq!(display(Value::Null), None);
    }

    /// `between_tools` is the public API's fourth thinking shape: no thinking
    /// up front, so the request's toggle reads off as under `disabled`, no
    /// display; it writes back as `type` alone, and what else was sent with
    /// it is kept for the validation to refuse.
    #[test]
    fn between_tools_is_thinking_off_up_front() {
        let cfg: ThinkingConfig = serde_json::from_value(json!({"type": "between_tools"})).unwrap();
        assert!(matches!(cfg, ThinkingConfig::BetweenTools { ref other } if other.is_empty()));
        assert!(!cfg.enabled());
        assert_eq!(cfg.display(), None);
        assert_eq!(
            serde_json::to_value(&cfg).unwrap(),
            json!({"type": "between_tools"})
        );
        let request: CreateMessageRequest = serde_json::from_value(json!({
            "model": "m", "max_tokens": 16, "messages": [], "thinking": {"type": "between_tools"}
        }))
        .unwrap();
        assert_eq!(request.thinking_toggle(), Some(false));
        let cfg: ThinkingConfig =
            serde_json::from_value(json!({"type": "between_tools", "display": "omitted"})).unwrap();
        assert!(
            matches!(cfg, ThinkingConfig::BetweenTools { ref other } if other.contains_key("display"))
        );
    }

    /// The first request of a coding agent: an adaptive thinking with
    /// `display` `updates`, the effort under `output_config`, a context
    /// management edit and a safeguards list (beta fields that ride in
    /// `other`), a JSON string as `metadata.user_id`, a system-role entry in
    /// `messages`, cache-controlled system blocks and custom tools. Nothing
    /// in it is refused.
    #[test]
    fn a_coding_agents_first_request_deserializes_whole() {
        let request: CreateMessageRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "List the files."}]},
                {"role": "system", "content": [{"type": "text", "text": "Workspace notes."}]}
            ],
            "system": [
                {"type": "text", "text": "You are a coding agent."},
                {"type": "text", "text": "Tool rules.", "cache_control": {"type": "ephemeral"}}
            ],
            "tools": [{
                "name": "Bash",
                "description": "Runs a command.",
                "input_schema": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"]
                }
            }],
            "metadata": {"user_id": "{\"device_id\":\"d\",\"session_id\":\"s\"}"},
            "max_tokens": 32000,
            "thinking": {"type": "adaptive", "display": "updates"},
            "context_management": {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]},
            "safeguards": [{"type": "dangerous_tool_use", "classifier_context": {"v": 1}}],
            "output_config": {"effort": "high"},
            "stream": true
        }))
        .expect("the request deserializes");
        assert!(matches!(
            request.thinking,
            Some(ThinkingConfig::Adaptive {
                display: Some(ThinkingDisplay::Updates),
                ..
            })
        ));
        assert_eq!(request.reasoning_effort(), Some("high"));
        assert!(request.other.contains_key("context_management"));
        assert!(request.other.contains_key("safeguards"));
        request.validate().expect("the request validates");
    }

    #[test]
    fn test_full_message_with_tool_search_flow_deserialization() {
        let json = r#"{
            "id": "msg_01TEST",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-5-20250929",
            "content": [
                {
                    "type": "server_tool_use",
                    "id": "srvtoolu_015dw5iXvktXLmqwpyzo4Dp2",
                    "name": "tool_search_tool_regex",
                    "input": {"query": "weather"}
                },
                {
                    "type": "tool_search_tool_result",
                    "tool_use_id": "srvtoolu_015dw5iXvktXLmqwpyzo4Dp2",
                    "content": {
                        "type": "tool_search_tool_search_result",
                        "tool_references": [
                            {"type": "tool_reference", "tool_name": "get_weather"}
                        ]
                    }
                },
                {
                    "type": "tool_use",
                    "id": "toolu_01ABC",
                    "name": "get_weather",
                    "input": {"location": "San Francisco"}
                }
            ],
            "stop_reason": "tool_use",
            "stop_sequence": null,
            "usage": {
                "input_tokens": 100,
                "output_tokens": 50
            }
        }"#;

        let msg: Message = serde_json::from_str(json)
            .expect("Failed to deserialize Message with tool search flow");
        assert_eq!(msg.content.len(), 3);
        assert!(matches!(msg.content[0], ContentBlock::ServerToolUse { .. }));
        assert!(matches!(
            msg.content[1],
            ContentBlock::ToolSearchToolResult { .. }
        ));
        assert!(matches!(msg.content[2], ContentBlock::ToolUse { .. }));
    }

    #[test]
    fn test_system_role_in_messages_is_accepted_and_preserved() {
        let body = json!({
            "model": "m",
            "max_tokens": 16,
            "system": "main prompt",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "system", "content": "mid-conversation system"}
            ]
        });
        let req: CreateMessageRequest = serde_json::from_value(body).unwrap();
        assert_eq!(req.messages.len(), 2);
        assert_eq!(req.messages[0].role, Role::User);
        assert_eq!(req.messages[1].role, Role::System); // preserved in place
    }

    #[test]
    fn tool_input_schema_keeps_the_clients_key_order() {
        // More keys than a hash map would keep in order by chance.
        let names = [
            "zeta", "alpha", "mu", "beta", "omega", "delta", "kappa", "gamma",
        ];
        let properties: Map<String, Value> = names
            .iter()
            .map(|name| (name.to_string(), json!({"type": "string"})))
            .collect();
        let schema = json!({
            "type": "object",
            "properties": properties,
            "required": ["mu", "alpha"],
            "title": "Lookup",
            "additionalProperties": false,
            "$defs": {}
        });
        let body = json!({
            "model": "m",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"name": "lookup", "input_schema": schema}]
        });
        let req: CreateMessageRequest = serde_json::from_value(body).unwrap();
        let Some(Tool::Custom(tool)) = req.tools.as_ref().and_then(|tools| tools.first()) else {
            panic!("expected a custom tool");
        };
        let keys: Vec<&str> = tool
            .input_schema
            .properties
            .as_ref()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(keys, names);
        assert_eq!(
            serde_json::to_string(&tool.input_schema).unwrap(),
            serde_json::to_string(&schema).unwrap()
        );
    }

    #[test]
    fn cache_partition_reads_passthrough_fields() {
        use crate::common::GenerationRequest;

        let request: CreateMessageRequest = serde_json::from_value(serde_json::json!({
            "model": "m",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}],
            "cache_salt": "tenant-a"
        }))
        .unwrap();
        let partition = request.cache_partition();
        assert_eq!(partition.cache_salt, Some("tenant-a"));
        assert!(partition.extra_key.is_none());
        assert!(partition.lora_path.is_none());
    }

    #[test]
    fn max_tokens_zero_validates_as_the_public_api_accepts_it() {
        let zero: CreateMessageRequest = serde_json::from_value(json!({
            "model": "m",
            "max_tokens": 0,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        assert!(zero.validate().is_ok());
    }

    #[test]
    fn count_tokens_request_is_validated_like_a_message_request() {
        let empty: CountMessageTokensRequest =
            serde_json::from_value(json!({"model": "m", "messages": []})).unwrap();
        let err = empty.validate().unwrap_err().to_string();
        assert!(err.contains("at least one message"), "{err}");

        let ok: CountMessageTokensRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        assert!(ok.validate().is_ok());
    }

    #[test]
    fn anthropic_model_list_is_built_from_model_cards() {
        let mut named = ModelCard::new("m1");
        named.display_name = Some("Model One".to_owned());
        let list = ListModelsResponse::from_model_cards(
            vec![named, ModelCard::new("m2"), ModelCard::new("m1")],
            &ListModelsQuery::default(),
        )
        .expect("a page");
        let v = serde_json::to_value(&list).unwrap();
        assert_eq!(v["has_more"], false);
        assert_eq!(v["first_id"], "m1");
        assert_eq!(v["last_id"], "m2");
        assert_eq!(
            v["data"].as_array().unwrap().len(),
            2,
            "duplicates collapse"
        );
        assert_eq!(
            v["data"][0],
            json!({
                "type": "model",
                "id": "m1",
                "display_name": "Model One",
                "created_at": "1970-01-01T00:00:00Z",
                "lifecycle": "active",
                "capabilities": null,
                "line": null,
                "max_tokens": null,
                "max_input_tokens": null,
                "deprecated_at": null,
                "retires_at": null
            })
        );
        assert_eq!(
            v["data"][1]["display_name"], "m2",
            "the id stands in for a missing name"
        );
    }

    /// `disable_parallel_tool_use: true` turns parallel use off under
    /// `auto`, `any` and a named tool; unset, `false`, `none` and no
    /// `tool_choice` leave it on.
    #[test]
    fn a_tool_choice_says_whether_it_disables_parallel_tool_use() {
        let request = |tool_choice: Value| -> CreateMessageRequest {
            let mut body = json!({"model": "m", "max_tokens": 8, "messages": []});
            if !tool_choice.is_null() {
                body["tool_choice"] = tool_choice;
            }
            serde_json::from_value(body).expect("a Messages request")
        };
        for choice in [
            json!({"type": "auto", "disable_parallel_tool_use": true}),
            json!({"type": "any", "disable_parallel_tool_use": true}),
            json!({"type": "tool", "name": "lookup", "disable_parallel_tool_use": true}),
        ] {
            assert!(
                request(choice.clone()).disables_parallel_tool_use(),
                "{choice}"
            );
        }
        for choice in [
            json!({"type": "any"}),
            json!({"type": "any", "disable_parallel_tool_use": false}),
            json!({"type": "none"}),
            Value::Null,
        ] {
            assert!(
                !request(choice.clone()).disables_parallel_tool_use(),
                "{choice}"
            );
        }
    }

    /// A Messages tool choice reads as the chat choice the templates and
    /// parsers know: `auto`, `required` for `any`, the named function, `none`.
    #[test]
    fn a_tool_choice_reads_as_a_chat_tool_choice() {
        let choice = |body: Value| -> common::ToolChoice {
            let choice: ToolChoice = serde_json::from_value(body).expect("a tool choice");
            common::ToolChoice::from(&choice)
        };
        assert!(matches!(
            choice(json!({"type": "auto"})),
            common::ToolChoice::Value(common::ToolChoiceValue::Auto)
        ));
        assert!(matches!(
            choice(json!({"type": "any"})),
            common::ToolChoice::Value(common::ToolChoiceValue::Required)
        ));
        assert!(matches!(
            choice(json!({"type": "none"})),
            common::ToolChoice::Value(common::ToolChoiceValue::None)
        ));
        match choice(json!({"type": "tool", "name": "calc"})) {
            common::ToolChoice::Function {
                tool_type,
                function,
            } => {
                assert_eq!(tool_type, "function");
                assert_eq!(function.name, "calc");
            }
            other => panic!("a named tool reads as a function choice, not {other:?}"),
        }
    }

    /// A custom tool reads as a function tool whose parameters are the input
    /// schema, keys in the order the client wrote them; the other tool kinds
    /// are left out of the chat tools.
    #[test]
    fn custom_tools_read_as_chat_tools_in_order() {
        let request: CreateMessageRequest = serde_json::from_value(json!({
            "model": "m", "max_tokens": 8, "messages": [],
            "tools": [
                {"name": "weather", "description": "Get weather", "input_schema": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                    "additionalProperties": false
                }},
                {"type": "web_search_20250305", "name": "web_search"},
                {"name": "calc", "input_schema": {"type": "object"}}
            ]
        }))
        .expect("a Messages request");
        let tools = request.chat_tools();
        let names: Vec<&str> = tools
            .iter()
            .map(|tool| tool.function.name.as_str())
            .collect();
        assert_eq!(names, ["weather", "calc"]);
        let weather = &tools[0];
        assert_eq!(weather.tool_type, "function");
        assert_eq!(weather.function.description.as_deref(), Some("Get weather"));
        let keys: Vec<&str> = weather.function.parameters_schema()["properties"]
            .as_object()
            .expect("properties")
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(keys, ["city"]);
        let keys: Vec<&str> = weather
            .function
            .parameters_schema()
            .as_object()
            .expect("an object schema")
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(
            keys,
            ["type", "properties", "required", "additionalProperties"]
        );
        assert_eq!(
            tools[1].function.parameters_schema(),
            &json!({"type": "object"})
        );
        let none: CreateMessageRequest =
            serde_json::from_value(json!({"model": "m", "max_tokens": 8, "messages": []}))
                .expect("a Messages request");
        assert!(none.chat_tools().is_empty());
    }

    /// The history's tool calls are the `tool_use` blocks of the assistant
    /// turns; user turns and text blocks do not count.
    #[test]
    fn the_history_counts_the_assistant_tool_uses() {
        let request = |messages: Value| -> CreateMessageRequest {
            serde_json::from_value(json!({"model": "m", "max_tokens": 8, "messages": messages}))
                .expect("a Messages request")
        };
        assert_eq!(
            request(json!([{"role": "user", "content": "Hello"}])).history_tool_calls_count(),
            0
        );
        let history = json!([
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": [
                {"type": "text", "text": "Let me check."},
                {"type": "tool_use", "id": "tu_1", "name": "calc", "input": {"x": 1}},
                {"type": "tool_use", "id": "tu_2", "name": "search", "input": {"q": "t"}}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "tu_1", "content": "2"}
            ]},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "tu_3", "name": "calc", "input": {}}
            ]}
        ]);
        assert_eq!(request(history).history_tool_calls_count(), 3);
    }

    /// The query an upstream is asked for is the request's, the contract's
    /// parameters alone, in the URI's form; the defaults ask for nothing.
    #[test]
    fn the_model_list_query_is_rewritten_for_an_upstream_as_the_contract_names_it() {
        let query = ListModelsQuery::parse(Some("foo=bar&limit=5&after_id=a%20b&lifecycle=active"))
            .expect("parses");
        assert_eq!(
            query.to_query_string(),
            "limit=5&after_id=a+b&lifecycle=active"
        );
        assert!(query.narrows());
        assert_eq!(ListModelsQuery::default().to_query_string(), "");
        assert!(!ListModelsQuery::default().narrows());
        assert!(!ListModelsQuery::parse(Some("limit=5"))
            .expect("parses")
            .narrows());
        assert_eq!(
            ListModelsQuery::parse(Some("before_id=m1"))
                .expect("parses")
                .to_query_string(),
            "before_id=m1"
        );
    }

    /// The Messages-shaped list pages over the deduplicated inventory as its
    /// query asks: `limit` entries from the start, after a cursor or just
    /// before one, `has_more` for the rest; every served model is `active`,
    /// so another lifecycle keeps nothing. A limit outside 1 to 1000, both
    /// cursors, an unknown lifecycle or a cursor naming no entry are refused
    /// naming the parameter. The entry carries every field of the contract,
    /// the card's context length as both token limits.
    #[test]
    fn the_model_list_pages_as_its_query_asks() {
        let cards = || {
            ["a", "b", "c", "d", "b"].into_iter().map(|id| {
                let mut card = ModelCard::new(id);
                card.context_length = Some(8192);
                card
            })
        };
        let ids = |list: &ListModelsResponse| {
            list.data
                .iter()
                .map(|entry| entry.id.clone())
                .collect::<Vec<_>>()
        };
        let page = |query: &str| {
            ListModelsResponse::from_model_cards(
                cards(),
                &ListModelsQuery::parse(Some(query)).expect("a query the contract takes"),
            )
            .expect("a page")
        };

        let whole = page("");
        assert_eq!(ids(&whole), ["a", "b", "c", "d"]);
        assert!(!whole.has_more);
        assert_eq!(
            (whole.first_id.as_deref(), whole.last_id.as_deref()),
            (Some("a"), Some("d"))
        );
        assert_eq!(
            serde_json::to_value(&whole.data[0]).expect("serializes"),
            json!({
                "type": "model", "id": "a", "display_name": "a",
                "created_at": "1970-01-01T00:00:00Z", "lifecycle": "active",
                "capabilities": null, "line": null,
                "max_tokens": 8192, "max_input_tokens": 8192,
                "deprecated_at": null, "retires_at": null
            })
        );

        let first = page("limit=2");
        assert_eq!(ids(&first), ["a", "b"]);
        assert!(first.has_more);
        let next = page("after_id=b&limit=2");
        assert_eq!(ids(&next), ["c", "d"]);
        assert!(!next.has_more);
        let back = page("before_id=d&limit=2");
        assert_eq!(ids(&back), ["b", "c"]);
        assert!(back.has_more);
        let start = page("before_id=b&limit=5");
        assert_eq!(ids(&start), ["a"]);
        assert!(!start.has_more);
        let none = page("lifecycle=retired");
        assert!(none.data.is_empty() && !none.has_more && none.first_id.is_none());
        assert_eq!(
            ListModelsQuery::parse(Some("foo=bar&limit=1000"))
                .expect("parses")
                .limit(),
            1000
        );

        for query in [
            "limit=0",
            "limit=1001",
            "limit=x",
            "lifecycle=bogus",
            "after_id=a&before_id=b",
        ] {
            assert!(ListModelsQuery::parse(Some(query)).is_err(), "{query}");
        }
        let unknown = ListModelsQuery::parse(Some("after_id=nope")).expect("parses");
        assert_eq!(
            ListModelsResponse::from_model_cards(cards(), &unknown)
                .expect_err("no such entry")
                .as_str(),
            "after_id: no model \"nope\" in the list"
        );
    }

    #[test]
    fn page_of_with_resolves_cursors_through_index_without_scanning() {
        let make = |ids: &[String]| -> (Vec<ModelInfo>, HashMap<String, usize>) {
            let entries: Vec<ModelInfo> = ids
                .iter()
                .map(|id| ModelInfo::from_model_card(&ModelCard::new(id)))
                .collect();
            let index: HashMap<String, usize> = entries
                .iter()
                .enumerate()
                .map(|(row, entry)| (entry.id.clone(), row))
                .collect();
            (entries, index)
        };
        let ids_of = |res: Result<ListModelsResponse, String>| {
            res.map(|page| {
                (
                    page.data.into_iter().map(|m| m.id).collect::<Vec<_>>(),
                    page.has_more,
                    page.first_id,
                    page.last_id,
                )
            })
        };

        let listed: Vec<String> = ["m-a", "m-b", "m-c", "alias-a", "alias-z"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let (entries, index) = make(&listed);
        let queries = [
            ("", 0usize),
            ("limit=2", 0),
            ("limit=5", 0),
            ("after_id=m-a&limit=2", 1),
            ("after_id=m-c&limit=2", 1),
            ("after_id=alias-a&limit=2", 1),
            ("after_id=alias-z&limit=2", 1),
            ("before_id=m-a&limit=2", 1),
            ("before_id=alias-a&limit=2", 1),
            ("before_id=alias-z&limit=2", 1),
            ("before_id=alias-z&limit=10", 1),
            ("after_id=missing&limit=1", 1),
            ("before_id=missing&limit=1", 1),
            ("lifecycle=retired", 0),
            ("lifecycle=retired&after_id=m-a", 0),
            ("lifecycle=deprecated&before_id=alias-a", 0),
        ];
        for (raw, expected_probes) in queries {
            let query = ListModelsQuery::parse(Some(raw)).expect("valid query");
            let mut probes = 0usize;
            let indexed = ListModelsResponse::page_of_with(&entries, &query, |id| {
                probes += 1;
                index.get(id).copied()
            });
            assert_eq!(probes, expected_probes, "query={raw}");
            assert_eq!(
                ids_of(indexed),
                ids_of(ListModelsResponse::page_of(&entries, &query)),
                "query={raw}"
            );
        }

        let both = ListModelsQuery {
            limit: Some(2),
            after_id: Some("m-b".to_owned()),
            before_id: Some("alias-z".to_owned()),
            lifecycle: None,
        };
        let mut probes = 0usize;
        let indexed = ListModelsResponse::page_of_with(&entries, &both, |id| {
            probes += 1;
            index.get(id).copied()
        });
        assert_eq!(probes, 1);
        assert_eq!(
            ids_of(indexed),
            ids_of(ListModelsResponse::page_of(&entries, &both))
        );

        let after_mb = ListModelsQuery::parse(Some("after_id=m-b&limit=1")).expect("parses");
        let empty_probes = &mut 0usize;
        assert_eq!(
            ListModelsResponse::page_of_with(&[], &after_mb, |_| {
                *empty_probes += 1;
                Some(0)
            })
            .expect_err("empty list rejects cursor"),
            "after_id: no model \"m-b\" in the list"
        );
        assert_eq!(*empty_probes, 0);

        for bad_pos in [None, Some(0), Some(entries.len() + 3)] {
            assert_eq!(
                ListModelsResponse::page_of_with(&entries, &after_mb, |_| bad_pos)
                    .expect_err("unindexed or mismatched row must fail"),
                "after_id: no model \"m-b\" in the list"
            );
        }

        let large: Vec<String> = (0..2048).map(|i| format!("model-{i:04}")).collect();
        let (large_entries, large_index) = make(&large);
        for raw in [
            "after_id=missing&limit=1",
            "before_id=missing&limit=1",
            "after_id=model-2046&limit=2",
            "before_id=model-2047&limit=2",
        ] {
            let query = ListModelsQuery::parse(Some(raw)).expect("parses");
            let mut map_probes = 0usize;
            let by_map = ListModelsResponse::page_of_with(&large_entries, &query, |id| {
                map_probes += 1;
                large_index.get(id).copied()
            });
            assert_eq!(map_probes, 1, "query={raw}");
            let by_bsearch = ListModelsResponse::page_of_with(&large_entries, &query, |id| {
                large_entries
                    .binary_search_by(|entry| entry.id.as_str().cmp(id))
                    .ok()
            });
            assert_eq!(
                ids_of(by_map),
                ids_of(by_bsearch),
                "map and binary search match for {raw}"
            );
        }
    }

    #[test]
    fn from_model_cards_deduplicates_unsorted_cards_and_honors_cursors() {
        let cards = || {
            vec![
                ModelCard::new("m-b").with_display_name("First B"),
                ModelCard::new("m-a").with_display_name("Only A"),
                ModelCard::new("m-b").with_display_name("Second B"),
                ModelCard::new("alias-a").with_display_name("Alias A"),
            ]
        };
        let after_b = ListModelsQuery::parse(Some("after_id=m-b&limit=2")).expect("parses");
        let page = ListModelsResponse::from_model_cards(cards(), &after_b).expect("page");
        let ids: Vec<&str> = page.data.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(ids, ["m-a", "alias-a"]);
        assert!(!page.has_more);
        assert_eq!(page.first_id.as_deref(), Some("m-a"));
        assert_eq!(page.last_id.as_deref(), Some("alias-a"));

        let before_b = ListModelsQuery::parse(Some("before_id=m-b&limit=2")).expect("parses");
        let empty = ListModelsResponse::from_model_cards(cards(), &before_b).expect("empty");
        assert!(empty.data.is_empty());
        assert!(!empty.has_more);
        assert!(empty.first_id.is_none() && empty.last_id.is_none());

        let before_alias =
            ListModelsQuery::parse(Some("before_id=alias-a&limit=2")).expect("parses");
        let shifted = ListModelsResponse::from_model_cards(cards(), &before_alias).expect("page");
        let shifted_ids: Vec<&str> = shifted.data.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(shifted_ids, ["m-b", "m-a"]);
        assert!(!shifted.has_more);
        assert_eq!(shifted.first_id.as_deref(), Some("m-b"));
        assert_eq!(shifted.last_id.as_deref(), Some("m-a"));

        let retired = ListModelsQuery::parse(Some("lifecycle=retired")).expect("parses");
        let none = ListModelsResponse::from_model_cards(cards(), &retired).expect("empty");
        assert!(none.data.is_empty() && !none.has_more);

        let retired_cursor =
            ListModelsQuery::parse(Some("lifecycle=retired&after_id=m-b")).expect("parses");
        assert_eq!(
            ListModelsResponse::from_model_cards(cards(), &retired_cursor)
                .expect_err("retired rejects cursor"),
            "after_id: no model \"m-b\" in the list"
        );
    }

    /// The owned conversion and the borrowed one read the same chat tools: the
    /// custom tools in order, each a function whose parameters are the input
    /// schema with the client's keys in their order, the other kinds left out.
    #[test]
    fn into_chat_tools_moves_what_chat_tools_copies() {
        let tools: Vec<Tool> = serde_json::from_value(json!([
            {"name": "weather", "description": "Get weather", "input_schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "unit": {"type": "string"}},
                "required": ["city"],
                "additionalProperties": false
            }},
            {"type": "web_search_20250305", "name": "web_search"},
            {"name": "calc", "input_schema": {"type": "object"}}
        ]))
        .expect("the tools deserialize");
        let borrowed = serde_json::to_value(chat_tools(&tools)).unwrap();
        let owned = serde_json::to_value(into_chat_tools(tools)).unwrap();
        assert_eq!(owned, borrowed);
        assert_eq!(
            owned.as_array().map(Vec::len),
            Some(2),
            "the server tool is left out"
        );
        let keys: Vec<&str> = owned[0]["function"]["parameters"]["properties"]
            .as_object()
            .expect("properties")
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(keys, ["city", "unit"], "the client's key order is kept");
        assert_eq!(
            owned[0]["function"]["parameters"]["additionalProperties"],
            json!(false)
        );
    }

    #[test]
    fn routing_text_marks_media_and_files_while_extract_text_stays_pure() {
        let make = |content: Value| -> CreateMessageRequest {
            serde_json::from_value(json!({
                "model": "claude-sonnet-4-5-20250929",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": content}]
            }))
            .unwrap()
        };
        let text = json!({"type": "text", "text": "describe this"});
        let image_url = |url: &str| json!({"type": "image", "source": {"type": "url", "url": url}});
        let image_b64 = |media_type: &str, data: &str| json!({"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}});
        let image_file =
            |id: &str| json!({"type": "image", "source": {"type": "file", "file_id": id}});
        let doc_b64 = |data: &str| json!({"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": data}});
        let doc_text =
            |data: &str| json!({"type": "document", "source": {"type": "text", "data": data}});
        let doc_url =
            |url: &str| json!({"type": "document", "source": {"type": "url", "url": url}});
        let doc_file =
            |id: &str| json!({"type": "document", "source": {"type": "file", "file_id": id}});
        let upload = |id: &str| json!({"type": "container_upload", "file_id": id});

        let plain = make(json!([text, text]));
        assert_eq!(
            plain.extract_text_for_routing(),
            "describe this describe this"
        );
        assert_eq!(plain.routing_text(), plain.extract_text_for_routing());

        let img_a = make(json!([image_url("https://example.com/a.png")]));
        let img_b = make(json!([image_url("https://example.com/b.png")]));
        assert_eq!(img_a.extract_text_for_routing(), "");
        let key_a = img_a.routing_text();
        let key_b = img_b.routing_text();
        assert_eq!(key_a.len(), 256);
        assert_eq!(key_a, key_a[..16].repeat(16));
        assert_ne!(key_a, key_b);

        let wrapped = make(json!([text, image_url("https://example.com/a.png"), text]));
        assert_eq!(
            wrapped.extract_text_for_routing(),
            "describe this describe this"
        );
        let wrapped_key = wrapped.routing_text();
        assert!(
            wrapped_key.starts_with("describe this ") && wrapped_key.ends_with(" describe this")
        );
        assert_eq!(wrapped_key.len(), 14 + 256 + 14);

        let big_a = format!("{}B", "A".repeat(1 << 20));
        let big_b = format!("{}C", "A".repeat(1 << 20));
        assert_ne!(
            make(json!([image_b64("image/png", &big_a)])).routing_text(),
            make(json!([image_b64("image/png", &big_b)])).routing_text()
        );
        let long_mime = "image/".to_string() + &"x".repeat(2000);
        assert_ne!(
            make(json!([image_b64(&long_mime, &big_a)])).routing_text(),
            make(json!([image_b64(&long_mime, &big_b)])).routing_text()
        );
        assert_ne!(
            make(json!([image_b64("image/png", "AAAA")])).routing_text(),
            make(json!([image_b64("image/jpeg", "AAAA")])).routing_text()
        );

        let img_f1 = make(json!([image_file("file_1")])).routing_text();
        let img_f2 = make(json!([image_file("file_2")])).routing_text();
        let doc_f1 = make(json!([doc_file("file_1")])).routing_text();
        let up_f1 = make(json!([upload("file_1")])).routing_text();
        let up_f2 = make(json!([upload("file_2")])).routing_text();
        assert_ne!(img_f1, img_f2);
        assert_ne!(up_f1, up_f2);
        assert_ne!(img_f1, doc_f1);
        assert_ne!(img_f1, up_f1);
        assert_ne!(doc_f1, up_f1);

        assert_ne!(
            make(json!([doc_b64("JVBERi0xLjQKAAAA")])).routing_text(),
            make(json!([doc_b64("JVBERi0xLjQKBBBB")])).routing_text()
        );
        assert_ne!(
            make(json!([doc_text("alpha")])).routing_text(),
            make(json!([doc_text("beta")])).routing_text()
        );
        assert_ne!(
            make(json!([doc_url("https://example.com/1.pdf")])).routing_text(),
            make(json!([doc_url("https://example.com/2.pdf")])).routing_text()
        );
        assert_ne!(
            make(json!([{
                "type": "document",
                "title": "a",
                "source": {"type": "text", "data": "same"}
            }]))
            .routing_text(),
            make(json!([{
                "type": "document",
                "context": "a",
                "source": {"type": "text", "data": "same"}
            }]))
            .routing_text()
        );
        assert_ne!(
            make(json!([{
                "type": "document",
                "source": {"type": "content", "content": [text, image_url("https://example.com/1.png")]}
            }]))
            .routing_text(),
            make(json!([{
                "type": "document",
                "source": {"type": "content", "content": [text, image_url("https://example.com/2.png")]}
            }]))
            .routing_text()
        );

        let shared_preamble = json!({"type": "text", "text": "P".repeat(1200)});
        assert_ne!(
            make(json!([{
                "type": "document",
                "source": {"type": "content", "content": [
                    shared_preamble,
                    {"type": "text", "text": "body-alpha"}
                ]}
            }]))
            .routing_text(),
            make(json!([{
                "type": "document",
                "source": {"type": "content", "content": [
                    shared_preamble,
                    {"type": "text", "text": "body-beta"}
                ]}
            }]))
            .routing_text()
        );
        let shared_mid = json!({"type": "text", "text": "M".repeat(256)});
        assert_ne!(
            make(json!([{
                "type": "document",
                "source": {"type": "content", "content": [
                    shared_preamble,
                    shared_mid,
                    image_url("https://example.com/page3-a.png")
                ]}
            }]))
            .routing_text(),
            make(json!([{
                "type": "document",
                "source": {"type": "content", "content": [
                    shared_preamble,
                    shared_mid,
                    image_url("https://example.com/page3-b.png")
                ]}
            }]))
            .routing_text()
        );

        // High block counts (113, 114, 128, 129) keep non-zero payload budget on sampled blocks.
        for n in [113usize, 114, 128, 129] {
            let make_chunks = |first: &str, last_chunk: &str| -> Value {
                let blocks: Vec<Value> = (0..n)
                    .map(|i| {
                        let body = if i == 0 {
                            first
                        } else if i + 1 == n {
                            last_chunk
                        } else {
                            "x"
                        };
                        json!({"type": "text", "text": body})
                    })
                    .collect();
                json!([{"type": "document", "source": {"type": "content", "content": blocks}}])
            };
            assert_ne!(
                make(make_chunks("A", "z")).routing_text(),
                make(make_chunks("B", "z")).routing_text(),
                "first-block difference must diverge at {n} blocks"
            );
            assert_ne!(
                make(make_chunks("a", "X")).routing_text(),
                make(make_chunks("a", "Y")).routing_text(),
                "last-block difference must diverge at {n} blocks"
            );
        }

        let mcp_img = |url: &str| {
            make(json!([
                text,
                {
                    "type": "mcp_tool_result",
                    "tool_use_id": "mcptoolu_1",
                    "content": [
                        {"type": "text", "text": "mcp caption"},
                        image_url(url)
                    ]
                }
            ]))
        };
        assert_eq!(
            mcp_img("https://example.com/1.png").extract_text_for_routing(),
            "describe this"
        );
        assert_ne!(
            mcp_img("https://example.com/1.png").routing_text(),
            mcp_img("https://example.com/2.png").routing_text()
        );

        let web_fetch = |body: &str| {
            make(json!([
                text,
                {
                    "type": "web_fetch_tool_result",
                    "tool_use_id": "srvtoolu_1",
                    "content": {
                        "type": "web_fetch_result",
                        "url": "https://example.com/page",
                        "content": {
                            "type": "document",
                            "source": {"type": "text", "media_type": "text/plain", "data": body}
                        }
                    }
                }
            ]))
        };
        assert_eq!(
            web_fetch("alpha").extract_text_for_routing(),
            "describe this"
        );
        assert_ne!(
            web_fetch("alpha").routing_text(),
            web_fetch("beta").routing_text()
        );

        let mut nested = DocumentBlock {
            source: DocumentSource::Text {
                media_type: None,
                data: "leaf".to_string(),
            },
            cache_control: None,
            title: None,
            context: None,
            citations: None,
        };
        for _ in 0..200 {
            nested = DocumentBlock {
                source: DocumentSource::Content {
                    content: DocumentContent::Blocks(vec![InputContentBlock::Document(nested)]),
                },
                cache_control: None,
                title: None,
                context: None,
                citations: None,
            };
        }
        let mut deep_req = make(json!([text]));
        deep_req.messages = vec![InputMessage {
            output_config: None,
            clear_at: None,
            role: Role::User,
            content: InputContent::Blocks(vec![InputContentBlock::Document(nested)]),
        }];
        assert_eq!(deep_req.routing_text().len(), 256);

        let tool_block = |item: Value| {
            make(json!([
                text,
                {
                    "type": "tool_result",
                    "tool_use_id": "t1",
                    "content": [
                        {"type": "text", "text": "tool caption"},
                        item
                    ]
                }
            ]))
        };
        assert_eq!(
            tool_block(image_url("https://example.com/1.png")).extract_text_for_routing(),
            "describe this"
        );
        assert_ne!(
            tool_block(image_url("https://example.com/1.png")).routing_text(),
            tool_block(image_url("https://example.com/2.png")).routing_text()
        );
        assert_ne!(
            tool_block(doc_text("doc-a")).routing_text(),
            tool_block(doc_text("doc-b")).routing_text()
        );

        let count_req: CountMessageTokensRequest = serde_json::from_value(json!({
            "model": "claude-sonnet-4-5-20250929",
            "messages": [{"role": "user", "content": [image_url("https://example.com/a.png")]}]
        }))
        .unwrap();
        assert_eq!(count_req.extract_text_for_routing(), "");
        assert_eq!(count_req.routing_text(), key_a);

        // 32-marker cap: the 32nd image still parts two keys, the 33rd does not.
        let forty = |changed: usize| -> Vec<Value> {
            (0..40)
                .map(|i| image_url(&format!("https://example.com/cap-{i}-{}.png", i == changed)))
                .collect()
        };
        assert_ne!(
            make(json!(forty(31))).routing_text(),
            make(json!(forty(40))).routing_text()
        );
        assert_eq!(
            make(json!(forty(32))).routing_text(),
            make(json!(forty(40))).routing_text()
        );
        let mut next_turn = forty(40);
        next_turn.extend([text, image_url("https://example.com/turn2.png")]);
        assert!(make(json!(next_turn))
            .routing_text()
            .starts_with(&make(json!(forty(40))).routing_text()));
    }

    #[test]
    fn content_blocks_direct_deserialize_covers_maps_seqs_duplicates_and_nesting() {
        let tb: TextBlock = serde_json::from_str(
            r#"{"\u0074ext":"hi","cache_control":{"type":"ephemeral"},"zz":1,"citations":[{"type":"char_location","cited_text":"c","document_index":0,"document_title":null,"start_char_index":0,"end_char_index":1}]}"#,
        )
        .unwrap();
        assert_eq!(tb.text, "hi");
        assert!(tb.cache_control.is_some());
        assert_eq!(tb.citations.as_ref().map(Vec::len), Some(1));
        let tb_seq: TextBlock = serde_json::from_str(r#"["seq",null,null]"#).unwrap();
        assert_eq!(tb_seq.text, "seq");
        assert!(tb_seq.cache_control.is_none() && tb_seq.citations.is_none());
        let sr: SearchResultTextBlock =
            serde_json::from_str(r#"{"type":"text","text":"flat"}"#).unwrap();
        assert_eq!(sr.text.text, "flat");
        for (bad, needle) in [
            ("{}", "missing field `text`"),
            (r#"{"text":"a","text":"b"}"#, "duplicate field `text`"),
            (
                r#"{"text":"a","cache_control":null,"cache_control":null}"#,
                "duplicate field `cache_control`",
            ),
            (
                r#"{"text":"a","citations":null,"citations":null}"#,
                "duplicate field `citations`",
            ),
            (r#"["only"]"#, "struct TextBlock with 3 elements"),
        ] {
            let err = serde_json::from_str::<TextBlock>(bad).unwrap_err();
            assert!(err.to_string().contains(needle), "{bad}: {err}");
        }

        let tu: ToolUseBlock = serde_json::from_str(
            r#"{"cache_control":{"type":"ephemeral"},"input":{"k":1},"name":"fn","\u0069d":"tu_1","zz":[1]}"#,
        )
        .unwrap();
        assert_eq!(tu.id, "tu_1");
        assert_eq!(tu.name, "fn");
        assert_eq!(tu.input, json!({"k": 1}));
        assert!(tu.cache_control.is_some());
        let tu_seq: ToolUseBlock =
            serde_json::from_str(r#"["tu_2","fn",null,null,null,null]"#).unwrap();
        assert_eq!(tu_seq.id, "tu_2");
        assert_eq!(tu_seq.input, Value::Null);
        for (bad, needle) in [
            (r#"{"id":"a","name":"b"}"#, "missing field `input`"),
            (
                r#"{"id":"a","id":"b","name":"n","input":{}}"#,
                "duplicate field `id`",
            ),
            (
                r#"{"id":"a","name":"n","input":{},"cache_control":null,"cache_control":null}"#,
                "duplicate field `cache_control`",
            ),
            (r#"["a","b",{}]"#, "struct ToolUseBlock with 6 elements"),
        ] {
            let err = serde_json::from_str::<ToolUseBlock>(bad).unwrap_err();
            assert!(err.to_string().contains(needle), "{bad}: {err}");
        }

        let tr: ToolResultBlock = serde_json::from_str(
            r#"{"\u0074ool_use_id":"tu_1","content":[{"type":"text","text":"nested"}],"is_error":true,"cache_control":{"type":"ephemeral"},"zz":0}"#,
        )
        .unwrap();
        assert_eq!(tr.tool_use_id, "tu_1");
        assert_eq!(tr.is_error, Some(true));
        assert!(matches!(tr.content, Some(ToolResultContent::Blocks(ref b)) if b.len() == 1));
        let tr_seq: ToolResultBlock =
            serde_json::from_str(r#"["tu_2","ok",false,null,null,null]"#).unwrap();
        assert_eq!(tr_seq.tool_use_id, "tu_2");
        assert!(matches!(tr_seq.content, Some(ToolResultContent::String(ref s)) if s == "ok"));
        for (bad, needle) in [
            ("{}", "missing field `tool_use_id`"),
            (
                r#"{"tool_use_id":"a","tool_use_id":"b"}"#,
                "duplicate field `tool_use_id`",
            ),
            (
                r#"{"tool_use_id":"a","content":null,"content":null}"#,
                "duplicate field `content`",
            ),
            (
                r#"{"tool_use_id":"a","is_error":null,"is_error":null}"#,
                "duplicate field `is_error`",
            ),
            (
                r#"["a","ok",false]"#,
                "struct ToolResultBlock with 6 elements",
            ),
        ] {
            let err = serde_json::from_str::<ToolResultBlock>(bad).unwrap_err();
            assert!(err.to_string().contains(needle), "{bad}: {err}");
        }

        for bad in [
            r#"{"type":"text","text":"hi","zz":"\udc00"}"#,
            r#"{"type":"tool_use","id":"a","name":"n","input":{},"zz":"\udc00"}"#,
            r#"{"type":"tool_result","tool_use_id":"a","zz":"\udc00"}"#,
        ] {
            let err = serde_json::from_str::<InputContentBlock>(bad).unwrap_err();
            assert!(err.is_syntax(), "{bad}: {err}");
        }
    }

    #[cfg(feature = "axum")]
    #[test]
    fn direct_input_blocks_matches_derived_wire_and_error_parity() {
        let wrap = |content: &str| {
            format!(
                r#"{{"model":"m","max_tokens":64,"messages":[{{"role":"user","content":{content}}}]}}"#
            )
        };
        let depth_input = |depth: usize| {
            let (open, close) = ("[".repeat(depth), "]".repeat(depth));
            wrap(&format!(
                r#"[{{"type":"tool_use","id":"t1","name":"f","input":{open}{close}}}]"#
            ))
        };
        let valid_cases = [
            wrap(r#""plain string""#),
            wrap(r#""escaped\n\"str\" \u0041""#),
            wrap("[]"),
            wrap(r#"[{"type":"text","text":"one"}]"#),
            wrap(
                r#"[{"type":"text","text":"cc","cache_control":{"type":"ephemeral"},"citations":[],"extra":1}]"#,
            ),
            wrap(r#"[{"\u0074ype":"\u0074ext","text":"esc tag"}]"#),
            wrap(r#"[{"type":"\u0074hinking","thinking":"esc cold","signature":"s"}]"#),
            wrap(r#"[{"text":"late tag","type":"text"}]"#),
            wrap(r#"[{"type":"tool_use","id":"t0","name":"f","input":{}}]"#),
            wrap(r#"[{"type":"tool_use","id":"t1","name":"f","input":{"a":1}}]"#),
            wrap(r#"[{"type":"tool_use","id":"t2","name":"f","input":{"a":"x","b":true}}]"#),
            wrap(r#"[{"type":"tool_use","id":"t3","name":"f","input":{"a":1,"b":-2,"c":3.5}}]"#),
            wrap(
                r#"[{"type":"tool_use","id":"t4","name":"f","input":{"k0":0,"k1":1,"k2":2,"k3":null}}]"#,
            ),
            wrap(
                r#"[{"type":"tool_use","id":"t5","name":"f","input":{"k0":0,"k1":1,"k2":2,"k3":3,"k4":4,"k5":[0,1,2,3,4]}}]"#,
            ),
            wrap(r#"[{"type":"tool_use","id":"td","name":"f","input":{"a":1,"b":2,"a":3}}]"#),
            wrap(
                r#"[{"type":"tool_use","id":"td5","name":"f","input":{"k0":0,"k1":1,"k2":2,"k3":3,"k1":99,"k4":4}}]"#,
            ),
            wrap(
                r#"[{"type":"tool_use","id":"te","name":"f","input":{"esc\u005fk":"v\n1","arr0":[],"arr1":[1],"arr2":[1,2]}}]"#,
            ),
            wrap(
                r#"[{"type":"tool_use","id":"tn","name":"f","input":null,"cache_control":null,"extra":[1,true]}]"#,
            ),
            wrap(r#"[{"type":"tool_result","tool_use_id":"t1"}]"#),
            wrap(
                r#"[{"type":"tool_result","tool_use_id":"t1","content":null,"is_error":null,"cache_control":null}]"#,
            ),
            wrap(
                r#"[{"type":"tool_result","tool_use_id":"t1","content":"18 C and sunny","is_error":false}]"#,
            ),
            wrap(
                r#"[{"type":"tool_result","tool_use_id":"t1","content":"line1\nline2","is_error":true}]"#,
            ),
            wrap(
                r#"[{"type":"tool_result","tool_use_id":"t1","content":[{"type":"text","text":"nested","extra":1}]}]"#,
            ),
            wrap(
                r#"[{"type":"text","text":"1"},{"type":"thinking","thinking":"hmm","signature":"s"},{"type":"tool_use","id":"u","name":"g","input":{"x":1}},{"type":"tool_result","tool_use_id":"u","content":"ok"},{"type":"redacted_thinking","data":"d"}]"#,
            ),
            depth_input(122),
        ];
        for body in &valid_cases {
            let derived: CreateMessageRequest =
                serde_json::from_str(body).expect("derived must accept");
            let guard = crate::kind_read::enter_direct::<CreateMessageRequest>();
            let direct: CreateMessageRequest =
                serde_json::from_str(body).expect("direct must accept");
            drop(guard);
            assert_eq!(
                serde_json::to_string(&direct).expect("serialize direct"),
                serde_json::to_string(&derived).expect("serialize derived"),
                "wire mismatch for {body}"
            );
        }

        let invalid_cases = [
            wrap("[{}]"),
            wrap(r#"[{"type":123}]"#),
            wrap(r#"[{"type":"unknown","text":"x"}]"#),
            wrap(r#"[{"type":"text"}]"#),
            wrap(r#"[{"type":"text","text":"a","text":"b"}]"#),
            wrap(r#"[{"type":"text","text":"a","type":"text"}]"#),
            wrap(r#"[{"type":"text","text":"a","cache_control":null,"cache_control":null}]"#),
            wrap(r#"[{"type":"text","text":"a","citations":null,"citations":null}]"#),
            wrap(r#"[{"type":"text","text":"a","extra":"\udc00"}]"#),
            wrap(r#"[{"type":"tool_use","id":"a","name":"f"}]"#),
            wrap(r#"[{"type":"tool_use","id":"a","name":"f","input":{},"input":{}}]"#),
            wrap(
                r#"[{"type":"tool_use","id":"a","name":"f","input":{},"cache_control":null,"cache_control":null}]"#,
            ),
            wrap(r#"[{"type":"tool_result"}]"#),
            wrap(r#"[{"type":"tool_result","tool_use_id":"a","content":123}]"#),
            wrap(r#"[{"type":"tool_result","tool_use_id":"a","content":{}}]"#),
            wrap(r#"[{"type":"tool_result","tool_use_id":"a","content":null,"content":"x"}]"#),
            wrap(r#"[{"type":"tool_result","tool_use_id":"a","is_error":null,"is_error":true}]"#),
            wrap(
                r#"[{"type":"tool_result","tool_use_id":"a","content":[{"type":"text","text":"ok","extra":"\udc00"}]}]"#,
            ),
            depth_input(126),
        ];
        for body in &invalid_cases {
            let derived = serde_json::from_str::<CreateMessageRequest>(body);
            let guard = crate::kind_read::enter_direct::<CreateMessageRequest>();
            let direct = serde_json::from_str::<CreateMessageRequest>(body);
            drop(guard);
            assert!(derived.is_err(), "derived should reject {body}");
            assert!(direct.is_err(), "direct should reject {body}");
        }

        for input in [
            r#"{"$serde_json::private::RawValue":"[]"}"#,
            r#"{"$serde_json::private::RawValue":"not_json"}"#,
            r#"{"$serde_json::private::RawValue":123}"#,
            r#"{"$serde_json::private::RawValue":"[1,2]","extra":3}"#,
            r#"{"a":{"$serde_json::private::RawValue":"[1,2]"}}"#,
            r#"{"a":1,"$serde_json::private::RawValue":"[]"}"#,
            r#"{"$serde_json::private::Number":"123"}"#,
        ] {
            let body = format!(
                r#"{{"model":"m","max_tokens":64,"messages":[{{"role":"assistant","content":[{{"type":"tool_use","id":"t1","name":"f","input":{input}}}]}},{{"role":"user","content":[{{"type":"tool_result","tool_use_id":"t1","content":"ok"}}]}}]}}"#
            );
            let derived = serde_json::from_str::<CreateMessageRequest>(&body);
            let guard = crate::kind_read::enter_direct::<CreateMessageRequest>();
            let direct = serde_json::from_str::<CreateMessageRequest>(&body);
            drop(guard);
            match (direct, derived) {
                (Ok(a), Ok(b)) => {
                    assert_eq!(
                        serde_json::to_string(&a).expect("serialize direct"),
                        serde_json::to_string(&b).expect("serialize derived"),
                        "sentinel wire mismatch for {input}"
                    );
                }
                (Err(_), Err(_)) => {}
                (a, b) => panic!(
                    "sentinel outcome mismatch ({} vs {}) for {input}",
                    a.is_ok(),
                    b.is_ok()
                ),
            }
        }
    }
}
