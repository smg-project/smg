//! The chat renderers with an encoder of their own, what each answers for
//! the template questions the gateway asks around a render, and the segment
//! form of a prompt such a renderer hands its backend: control tokens the
//! renderer wrote, and plain text in which the same spellings stay text.

use std::{borrow::Cow, collections::HashMap, fmt, ops::Deref};

use serde_json::Value;

use crate::{
    chat_template::{
        ChatTemplateContentFormat, ChatTemplateState, ThinkingKeyName, ThinkingToggle,
    },
    traits::{
        MediaHandling, RendererCapabilities, ToolCallArgumentsPolicies, ToolCallArgumentsPolicy,
        ToolTurn,
    },
};

mod deepseek_common;
#[cfg(test)]
pub(crate) use deepseek_common::SMALL_OBJECT_MAX;
pub(crate) use deepseek_common::{
    field, has_tools, render_request_tools_schemas, render_request_v4_tool_lines,
    InvalidToolMessagesDisplay,
};
pub mod deepseek_v32;
pub mod deepseek_v4;
pub mod deepseek_v41;
pub mod glm53;
pub mod inkling2;
pub mod kimi_k25_tools;
pub mod kimi_k3_xtml;
pub(crate) mod marks;
pub mod mistral_v15;

/// Owned or `'static` text payload of a [`PromptSegment`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SegmentText(Cow<'static, str>);

impl SegmentText {
    #[inline]
    pub(crate) fn as_str(&self) -> &str {
        &self.0
    }

    #[cfg(test)]
    pub(crate) fn is_borrowed(&self) -> bool {
        matches!(self.0, Cow::Borrowed(_))
    }
}

impl Deref for SegmentText {
    type Target = str;

    #[inline]
    fn deref(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for SegmentText {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(&self.0)
    }
}

impl PartialEq<&str> for SegmentText {
    #[inline]
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

impl From<String> for SegmentText {
    #[inline]
    fn from(s: String) -> Self {
        Self(Cow::Owned(s))
    }
}

#[cfg(test)]
#[path = "../../tests/common/deepseek_tool_lines.rs"]
mod deepseek_tool_lines;
#[cfg(test)]
pub(crate) use deepseek_tool_lines::with_the_apis_tool_lines;

/// Sealed static Kimi K3 message-open tags paired with their piecewise seam tables.
/// Each entry validates its seam offsets against its text at compile time.
pub(crate) mod k3_tags {
    /// Static XTML tag text paired with its `STATIC_SEAM_TABLES` index (`0` = unsplit).
    #[derive(Clone, Copy)]
    pub(crate) struct StaticTag {
        text: &'static str,
        seams: u8,
    }

    impl StaticTag {
        /// Builds a pieced static tag after verifying at compile time that `seams`
        /// indexes `expected` in `STATIC_SEAM_TABLES` and that every offset is
        /// strictly increasing, inside `text`, and on a UTF-8 character boundary.
        const fn pieced(text: &'static str, seams: u8, expected: &'static [u8]) -> Self {
            assert!(seams >= 1 && (seams as usize) <= STATIC_SEAM_TABLES.len());
            let (row, bytes) = (STATIC_SEAM_TABLES[(seams - 1) as usize], text.as_bytes());
            assert!(!expected.is_empty() && row.len() == expected.len());
            let (mut prev, mut i) = (0usize, 0usize);
            while i < expected.len() {
                let end = expected[i] as usize;
                assert!(row[i] == expected[i] && end > prev && end < bytes.len());
                assert!((bytes[end] & 0xC0) != 0x80);
                prev = end;
                i += 1;
            }
            Self { text, seams }
        }

        /// Builds an unsplit static tag (`seams == 0`), refusing text with `' '` or `'='`.
        const fn unsplit(text: &'static str) -> Self {
            let (bytes, mut i) = (text.as_bytes(), 0);
            while i < bytes.len() {
                assert!(bytes[i] != b' ' && bytes[i] != b'=');
                i += 1;
            }
            Self { text, seams: 0 }
        }

        #[inline(always)]
        pub(super) const fn parts(self) -> (&'static str, u8) {
            (self.text, self.seams)
        }
    }

    macro_rules! k3_message_tags {
        ($( $name:ident = ($id:literal, $text:literal, $seams:expr) ),* $(,)?) => {
            pub(super) const STATIC_SEAM_TABLES: &[&[u8]] = &[ $( $seams ),* ];
            $( pub(crate) const $name: StaticTag = StaticTag::pieced($text, $id, $seams); )*
        };
    }

    k3_message_tags! {
        ROLE_USER_PLAIN = (1, "message role=\"user\"", &[7, 12, 14, 18]),
        ROLE_SYSTEM_PLAIN = (2, "message role=\"system\"", &[7, 12, 14, 20]),
        ROLE_ASSISTANT_PLAIN = (3, "message role=\"assistant\"", &[7, 12, 14, 23]),
        ROLE_USER_NAME = (4, "message role=\"user\" name=\"", &[7, 12, 14, 18, 19, 24]),
        ROLE_SYSTEM_NAME = (5, "message role=\"system\" name=\"", &[7, 12, 14, 20, 21, 26]),
        ROLE_ASSISTANT_NAME = (6, "message role=\"assistant\" name=\"", &[7, 12, 14, 23, 24, 29]),
        SYS_TOOL_DECLARE = (7, "message role=\"system\" type=\"tool-declare\"", &[7, 12, 14, 20, 21, 26, 28, 40]),
        SYS_THINKING_EFFORT = (8, "message role=\"system\" type=\"thinking-effort\"", &[7, 12, 14, 20, 21, 26, 28, 43]),
        SYS_TOOL_CHOICE = (9, "message role=\"system\" type=\"tool-choice\"", &[7, 12, 14, 20, 21, 26, 28, 39]),
        SYS_RESPONSE_FORMAT = (10, "message role=\"system\" type=\"response-format\"", &[7, 12, 14, 20, 21, 26, 28, 43]),
    }

    pub(crate) const QUOTE: StaticTag = StaticTag::unsplit("\"");
}

/// One piece of a rendered prompt, tagged with how special-token strings in
/// it must be encoded (the Kimi reference's `EncodeSegment { text,
/// allow_special }`; the DeepSeek reference's special ranges). Each backend
/// encodes a list of these: the tiktoken backend for the K3 renderer, the
/// Hugging Face backend for the DeepSeek renderers (see `marks`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PromptSegment {
    pub(crate) text: SegmentText,
    /// `true`: special-token strings map to their control ids (structural
    /// markers emitted by the renderer). `false`: ordinary BPE, so a literal
    /// marker string inside message text stays text.
    pub(crate) allow_special: bool,
    /// `0` when encoded whole; `1..` indexes [`k3_tags::STATIC_SEAM_TABLES`] so
    /// coalesced static tags encode piece by piece under any pretokenize pattern.
    seams: u8,
}

const _: () = assert!(size_of::<PromptSegment>() == 32);

impl PromptSegment {
    pub(crate) fn control(text: impl Into<String>) -> Self {
        Self {
            text: SegmentText(Cow::Owned(text.into())),
            allow_special: true,
            seams: 0,
        }
    }

    pub(crate) fn text(text: impl Into<String>) -> Self {
        Self {
            text: SegmentText(Cow::Owned(text.into())),
            allow_special: false,
            seams: 0,
        }
    }

    #[inline]
    pub(crate) fn static_control(text: &'static str) -> Self {
        Self {
            text: SegmentText(Cow::Borrowed(text)),
            allow_special: true,
            seams: 0,
        }
    }

    #[inline]
    pub(crate) fn static_text(text: &'static str) -> Self {
        Self {
            text: SegmentText(Cow::Borrowed(text)),
            allow_special: false,
            seams: 0,
        }
    }

    #[inline(always)]
    pub(crate) const fn from_static_tag(tag: k3_tags::StaticTag) -> Self {
        let (text, seams) = tag.parts();
        Self {
            text: SegmentText(Cow::Borrowed(text)),
            allow_special: false,
            seams,
        }
    }

    #[inline(always)]
    pub(crate) fn has_seams(&self) -> bool {
        self.seams != 0
    }

    #[inline]
    pub(crate) fn seam_offsets(&self) -> &'static [u8] {
        match self.seams {
            0 => &[],
            i => k3_tags::STATIC_SEAM_TABLES[usize::from(i) - 1],
        }
    }

    #[inline]
    pub(crate) fn cow_text(text: Cow<'static, str>) -> Self {
        Self {
            text: SegmentText(text),
            allow_special: false,
            seams: 0,
        }
    }
}

/// The flat prompt string: segment texts concatenated in order.
pub(crate) fn join_segments(segments: &[PromptSegment]) -> String {
    let total: usize = segments.iter().map(|s| s.text.len()).sum();
    let mut out = String::with_capacity(total);
    for segment in segments {
        out.push_str(segment.text.as_str());
    }
    out
}

/// Python's truthiness of a JSON value, the test the reference encoders and
/// the Jinja templates put on an optional field (`if response_format:`):
/// `null`, `false`, zero and an empty string, array or object are all
/// nothing.
pub(crate) fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(value) => *value,
        Value::Number(value) => value.as_f64() != Some(0.0),
        Value::String(value) => !value.is_empty(),
        Value::Array(value) => !value.is_empty(),
        Value::Object(value) => !value.is_empty(),
    }
}

/// A renderer's own rule for the thinking mode a request renders with, from
/// the template kwargs and the request's `thinking` field.
pub(crate) type ThinkingModeRule = fn(Option<&HashMap<String, Value>>, Option<bool>) -> bool;

/// What a renderer with its own encoder answers for the questions the
/// gateway asks a tokenizer around a render (the `Tokenizer` trait's
/// `chat_template_content_format`, `thinking_toggle`, `thinking_key_name`,
/// the `reasoning_effort` words, `think_in_prefill`, `renderer_capabilities`,
/// `native_thinking_mode`): one table per renderer, kept beside it. The Jinja
/// renderer answers them from the template instead
/// ([`crate::chat_template::ChatTemplateState`]), so a wrapper reads the
/// table when a native renderer applies and asks the template otherwise.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RendererProfile {
    /// The renderer's own content format; `None` for a renderer with no
    /// opinion on content parts, which reports the template's (usually
    /// absent, so the default).
    pub(crate) content_format: Option<ChatTemplateContentFormat>,
    /// The thinking switch and its default. The Jinja processor knows
    /// nothing of a native renderer, so the renderer states it.
    pub(crate) thinking_toggle: ThinkingToggle,
    /// The kwarg the switch reads; `None` for a renderer without a thinking
    /// switch.
    pub(crate) thinking_key_name: Option<ThinkingKeyName>,
    /// `chat_template_kwargs.reasoning_effort` values that switch thinking
    /// on, so the gateway's parser is armed from the kwarg as the prompt is;
    /// empty when the renderer takes only the protocol's own words.
    pub(crate) native_effort_values: &'static [&'static str],
    /// The values that switch it off; empty when the renderer switches off
    /// on the protocol's `none` / `minimal` and declares no words of its own.
    pub(crate) native_effort_off_values: &'static [&'static str],
    /// The prompt ends inside an open think block when thinking is on, so a
    /// completion starts mid-reasoning and the parser must be told. Every
    /// native renderer reports a thinking switch, so the switchless-template
    /// question `prefill_opens_think_block` mirrors this.
    pub(crate) think_in_prefill: bool,
    /// The behaviours the gateway mirrors when it prepares the request.
    pub(crate) capabilities: RendererCapabilities,
    /// The renderer's own rule for the thinking mode a request renders with,
    /// when the parser must be armed from the same answer; `None` leaves the
    /// mode to the gateway's reading of the kwargs.
    pub(crate) thinking_mode: Option<ThinkingModeRule>,
}

impl RendererProfile {
    /// The behaviours no native renderer has unless its table says so.
    pub(crate) const NO_CAPABILITIES: RendererCapabilities = RendererCapabilities {
        media_handling: MediaHandling::Preprocess,
        enable_thinking_alias: false,
        thinking_mode_words: false,
        native_assistant_continuation: false,
        raw_tool_call_arguments: false,
        tool_call_arguments_policies: ToolCallArgumentsPolicies::uniform(
            ToolCallArgumentsPolicy::StrictJson,
        ),
        leading_system_only: false,
        json_requires_separate_reasoning: false,
        json_requires_empty_assistant_prefix: false,
    };

    /// The behaviours of a renderer without a profile: the Jinja template,
    /// which continues a trailing assistant message the way transformers'
    /// `continue_final_message` does.
    pub(crate) const TEMPLATE_CAPABILITIES: RendererCapabilities = RendererCapabilities {
        native_assistant_continuation: true,
        ..Self::NO_CAPABILITIES
    };
}

/// What a tokenizer answers to the template questions the gateway asks: a
/// renderer with an encoder of its own answers from its profile, the Jinja
/// template answers otherwise. The two tokenizers hold the same pair and read
/// it through this one view, so the rule is written once.
pub(crate) struct TemplateAnswers<'a> {
    pub(crate) profile: Option<&'a RendererProfile>,
    pub(crate) template: &'a ChatTemplateState,
}

impl TemplateAnswers<'_> {
    pub(crate) fn content_format(&self) -> ChatTemplateContentFormat {
        self.profile
            .and_then(|profile| profile.content_format)
            .unwrap_or_else(|| self.template.content_format())
    }

    /// The content format of the template a request renders through, by
    /// whether it declares tools; a profile's own format wins.
    pub(crate) fn content_format_for_tools(&self, has_tools: bool) -> ChatTemplateContentFormat {
        self.profile
            .and_then(|profile| profile.content_format)
            .unwrap_or_else(|| self.template.content_format_for_tools(has_tools))
    }

    pub(crate) fn thinking_toggle(&self) -> ThinkingToggle {
        self.profile.map_or_else(
            || self.template.thinking_toggle(),
            |profile| profile.thinking_toggle,
        )
    }

    pub(crate) fn thinking_key_name(&self) -> Option<ThinkingKeyName> {
        if let Some(renderer) = self.template.python_chat_renderer() {
            return renderer.thinking_key();
        }
        self.profile.map_or_else(
            || self.template.thinking_key_name(),
            |profile| profile.thinking_key_name,
        )
    }

    pub(crate) fn native_reasoning_effort_values(&self) -> &'static [&'static str] {
        self.profile.map_or_else(
            || self.template.native_reasoning_effort_values(),
            |profile| profile.native_effort_values,
        )
    }

    pub(crate) fn native_reasoning_effort_off_values(&self) -> &'static [&'static str] {
        self.profile.map_or_else(
            || self.template.native_reasoning_effort_off_values(),
            |profile| profile.native_effort_off_values,
        )
    }

    pub(crate) fn think_in_prefill(&self) -> bool {
        self.profile.map_or_else(
            || self.template.think_in_prefill(),
            |profile| profile.think_in_prefill,
        )
    }

    /// Every native renderer reports a thinking switch, so its profile's
    /// `think_in_prefill` answers the switchless-template question too.
    pub(crate) fn prefill_opens_think_block(&self) -> bool {
        self.profile.map_or_else(
            || self.template.prefill_opens_think_block(),
            |profile| profile.think_in_prefill,
        )
    }

    /// The profile's capabilities, or the Jinja template's: it continues a
    /// trailing assistant message the way the reference's
    /// `continue_final_message` does, takes a history call's arguments as the
    /// text the request sent when it writes them that way, reads
    /// `enable_thinking` as the alias of its `thinking` switch and a
    /// `thinking_mode` of `"thinking"` or `"chat"` ahead of it where its
    /// renders do, and handles media as `media_handling` says (resolved by
    /// the tokenizer that owns the template).
    pub(crate) fn renderer_capabilities(
        &self,
        media_handling: MediaHandling,
        tool_call_arguments_policies: ToolCallArgumentsPolicies,
    ) -> RendererCapabilities {
        if let Some(renderer) = self.template.python_chat_renderer() {
            return RendererCapabilities {
                media_handling: MediaHandling::TextOnly,
                native_assistant_continuation: renderer.declares("continue_final_message"),
                ..RendererCapabilities::default()
            };
        }
        self.profile.map_or_else(
            || RendererCapabilities {
                media_handling,
                raw_tool_call_arguments: self.template.raw_tool_call_arguments(),
                tool_call_arguments_policies,
                enable_thinking_alias: self.template.takes_enable_thinking_alias(),
                thinking_mode_words: self.template.takes_thinking_mode_words(),
                ..RendererProfile::TEMPLATE_CAPABILITIES
            },
            |profile| profile.capabilities,
        )
    }

    /// The thinking mode the profile's own rule renders for the kwargs and
    /// the request-level toggle; `None` without a profile or a rule.
    pub(crate) fn native_thinking_mode(
        &self,
        template_kwargs: Option<&HashMap<String, Value>>,
        thinking: Option<bool>,
    ) -> Option<bool> {
        self.profile
            .and_then(|profile| profile.thinking_mode)
            .map(|resolve| resolve(template_kwargs, thinking))
    }

    /// Whether the renderer reads the kwarg `name`: a profile's encoder reads
    /// the kwargs itself (its tool choice, response format and effort come
    /// from them), so every name is read under a profile; the Jinja template
    /// answers for itself otherwise.
    pub(crate) fn template_reads(&self, name: &str) -> bool {
        if let Some(renderer) = self.template.python_chat_renderer() {
            return renderer.declares(name);
        }
        self.profile.is_some() || self.template.reads(name)
    }
}

/// Whether a marked render of the V4 family ends in the generation header its
/// encoder writes at the final transition: the assistant token and the think
/// token that opens or closes the reasoning, with the action task's token
/// after them for an action task. Read from the render, so it follows the
/// encoder's own preprocessing (merged tool turns, dropped messages), and
/// request text cannot forge a mark.
pub(crate) fn ends_with_generation_header(marked: &str) -> bool {
    let tail = deepseek_common::task_sp_token("action")
        .and_then(|action| marked.strip_suffix(action))
        .unwrap_or(marked);
    let header = |think: &str| {
        tail.strip_suffix(think)
            .is_some_and(|rest| rest.ends_with(deepseek_common::ASSISTANT))
    };
    header(deepseek_common::THINKING_START) || header(deepseek_common::THINKING_END)
}

/// Span counterpart of [`ends_with_generation_header`]: checks that the last
/// contiguous control spans at `text.len()` are `ASSISTANT` + think opener/closer
/// (optionally followed by the `"action"` task token).
pub(crate) fn ends_with_generation_header_spans(
    text: &str,
    controls: &[std::ops::Range<usize>],
) -> bool {
    let Some(last) = controls.last().filter(|span| span.end == text.len()) else {
        return false;
    };
    let action = deepseek_common::task_sp_token("action").map(marks::unmark);
    let (rest_end, rest) = if action.is_some_and(|a| &text[last.clone()] == a) {
        (last.start, &controls[..controls.len() - 1])
    } else {
        (text.len(), controls)
    };
    let [.., prev, think] = rest else {
        return false;
    };
    think.end == rest_end
        && prev.end == think.start
        && &text[prev.clone()] == deepseek_common::ASSISTANT_SP_TOKEN
        && matches!(
            &text[think.clone()],
            deepseek_common::THINKING_START_TOKEN | deepseek_common::THINKING_END_TOKEN
        )
}

/// Where the DeepSeek V4 and V4.1 renderers write the tool results of a
/// request: [`crate::traits::Tokenizer::rendered_tool_result_order`] for
/// both. The runs are those of `deepseek_common::merge_tool_messages` and the
/// ranks those of `deepseek_common::sort_tool_results_by_call_order`, ids
/// compared without marks as the renderers read them: a change to either
/// changes this.
pub(crate) fn tool_results_in_call_order(turns: &[ToolTurn<'_>]) -> Option<Vec<usize>> {
    let mut order: Vec<usize> = (0..turns.len()).collect();
    let mut calls: HashMap<Cow<'_, str>, usize> = HashMap::new();
    let mut run: Vec<(usize, usize)> = Vec::new();
    let mut moved = false;
    for (place, turn) in turns.iter().chain([&ToolTurn::Other]).enumerate() {
        match turn {
            ToolTurn::User => continue,
            ToolTurn::Result(id) => {
                run.push((calls.get(&*marks::strip(id)).copied().unwrap_or(0), place));
                continue;
            }
            ToolTurn::Calls(_) | ToolTurn::Other => {}
        }
        if run.len() > 1 && !calls.is_empty() {
            let slots: Vec<usize> = run.iter().map(|&(_, place)| place).collect();
            run.sort_by_key(|&(rank, _)| rank);
            for (slot, &(_, place)) in slots.into_iter().zip(&run) {
                moved |= slot != place;
                order[slot] = place;
            }
        }
        run.clear();
        if let ToolTurn::Calls(ids) = turn {
            calls.clear();
            calls.extend(
                ids.iter()
                    .enumerate()
                    .map(|(rank, &id)| (marks::strip(id), rank)),
            );
        }
    }
    moved.then_some(order)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ends_with_generation_header_spans_requires_contiguous_trailing_controls() {
        let a = deepseek_common::ASSISTANT_SP_TOKEN;
        let t = deepseek_common::THINKING_START_TOKEN;
        let e = deepseek_common::THINKING_END_TOKEN;
        let act = marks::unmark(deepseek_common::task_sp_token("action").expect("action"));

        let valid = format!("{a}{t}");
        assert!(ends_with_generation_header_spans(
            &valid,
            &[0..a.len(), a.len()..valid.len()]
        ));
        let valid_end = format!("{a}{e}");
        assert!(ends_with_generation_header_spans(
            &valid_end,
            &[0..a.len(), a.len()..valid_end.len()]
        ));
        let valid_act = format!("{a}{t}{act}");
        assert!(ends_with_generation_header_spans(
            &valid_act,
            &[
                0..a.len(),
                a.len()..a.len() + t.len(),
                a.len() + t.len()..valid_act.len()
            ]
        ));

        let gap_think = format!("{a}x{t}");
        assert!(!ends_with_generation_header_spans(
            &gap_think,
            &[0..a.len(), a.len() + 1..gap_think.len()]
        ));
        let gap_act = format!("{a}{t}x{act}");
        assert!(!ends_with_generation_header_spans(
            &gap_act,
            &[
                0..a.len(),
                a.len()..a.len() + t.len(),
                a.len() + t.len() + 1..gap_act.len()
            ]
        ));
        let trailing_text = format!("{a}{t}x");
        assert!(!ends_with_generation_header_spans(
            &trailing_text,
            &[0..a.len(), a.len()..a.len() + t.len()]
        ));
        assert!(!ends_with_generation_header_spans(&valid, &[]));
    }

    #[test]
    fn seam_offsets_panics_on_out_of_range_index() {
        let broken = PromptSegment {
            text: SegmentText(Cow::Borrowed("broken")),
            allow_special: false,
            seams: (k3_tags::STATIC_SEAM_TABLES.len() + 1) as u8,
        };
        assert!(broken.has_seams());
        let err = std::panic::catch_unwind(|| broken.seam_offsets())
            .expect_err("out-of-range seam index must panic in seam_offsets");
        let msg = err
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| err.downcast_ref::<&str>().copied())
            .unwrap_or("");
        assert!(
            msg.contains("index out of bounds"),
            "unexpected panic payload: {msg:?}"
        );
    }
}
