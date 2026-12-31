//! The chat renderers with an encoder of their own, what each answers for
//! the template questions the gateway asks around a render, and the segment
//! form of a prompt such a renderer hands its backend: control tokens the
//! renderer wrote, and plain text in which the same spellings stay text.

use std::{borrow::Cow, collections::HashMap};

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
    field, has_tools, render_request_tools_schemas, InvalidToolMessagesDisplay,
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
mod segment;
pub(crate) use segment::{join_segments, PromptSegment};

/// Number of coalesced Kimi K3 static tags carrying piecewise seam tables (`1..=47`).
pub(crate) const SEAM_TAG_COUNT: usize = 47;
/// Total sealed Kimi K3 static tags and control tokens cached per tokenizer (`1..=54`).
pub(crate) const STATIC_TAG_COUNT: usize = 54;

/// Sealed static Kimi K3 tags and control tokens paired with their 1-based tag IDs
/// (`1..=SEAM_TAG_COUNT` pieced; `48..=STATIC_TAG_COUNT` unsplit). Constructors are
/// private so no caller can forge a tag ID with non-canonical text.
pub(crate) mod k3_tags {
    use super::{kimi_k3_xtml as k3, SEAM_TAG_COUNT, STATIC_TAG_COUNT};

    /// Sealed static tag text paired with its 1-based tag ID (`CTRL == allow_special`).
    #[derive(Clone, Copy)]
    pub(crate) struct SealedTag<const CTRL: bool>(&'static str, u8);
    pub(crate) type StaticTag = SealedTag<false>;
    pub(crate) type StaticControlTag = SealedTag<true>;

    const fn check_piece(bytes: &[u8], start: usize, end: usize, ctrl: bool) {
        const OPEN: &[u8] = k3::OPEN_TOKEN.as_bytes();
        const CLOSE: &[u8] = k3::CLOSE_TOKEN.as_bytes();
        const SEP: &[u8] = k3::SEP_TOKEN.as_bytes();
        const EOM: &[u8] = k3::END_OF_MSG_TOKEN.as_bytes();
        let piece = bytes.split_at(end).0.split_at(start).1;
        if matches!(piece, OPEN | CLOSE | SEP | EOM) {
            assert!(ctrl, "control marker inside non-control static tag");
            return;
        }
        let mut i = 0;
        while i < piece.len() {
            assert!(piece[i] != b'<' && piece[i] != b'>', "unisolated marker");
            i += 1;
        }
    }

    impl<const CTRL: bool> SealedTag<CTRL> {
        /// Builds a pieced static tag after verifying at compile time that `tag_id`
        /// indexes `expected` in `STATIC_SEAM_TABLES`, every offset is strictly
        /// increasing on a UTF-8 boundary, and every control marker is isolated.
        const fn pieced(text: &'static str, tag_id: u8, expected: &'static [u8]) -> Self {
            assert!(tag_id >= 1 && (tag_id as usize) <= SEAM_TAG_COUNT);
            let (row, bytes) = (STATIC_SEAM_TABLES[(tag_id - 1) as usize], text.as_bytes());
            assert!(!expected.is_empty() && row.len() == expected.len());
            let (mut prev, mut i) = (0usize, 0usize);
            while i < expected.len() {
                let end = expected[i] as usize;
                assert!(row[i] == expected[i] && end > prev && end < bytes.len());
                assert!((bytes[end] & 0xC0) != 0x80);
                check_piece(bytes, prev, end, CTRL);
                prev = end;
                i += 1;
            }
            check_piece(bytes, prev, bytes.len(), CTRL);
            Self(text, tag_id)
        }

        const fn unsplit(text: &'static str, tag_id: u8) -> Self {
            assert!(!text.is_empty());
            assert!((tag_id as usize) > SEAM_TAG_COUNT && (tag_id as usize) <= STATIC_TAG_COUNT);
            if CTRL {
                return Self(text, tag_id);
            }
            let (bytes, mut i) = (text.as_bytes(), 0);
            while i < bytes.len() {
                assert!(bytes[i] != b' ' && bytes[i] != b'=');
                i += 1;
            }
            Self(text, tag_id)
        }

        #[inline(always)]
        pub(super) const fn parts(self) -> (&'static str, u8) {
            (self.0, self.1)
        }
    }

    macro_rules! k3_message_tags {
        ($( $name:ident $(: $ty:ident)? = ($id:literal, $text:literal, $seams:expr) ),* $(,)?) => {
            pub(super) const STATIC_SEAM_TABLES: &[&[u8]] = &[ $( $seams ),* ];
            $( k3_message_tags!(@def $name $(: $ty)? = ($id, $text, $seams)); )*
            const PIECED_IDS: &[u8] = &[ $( $id ),* ];
            #[cfg(test)]
            pub(super) fn pieced_tag_segments() -> Vec<super::PromptSegment> {
                vec![ $( super::PromptSegment::from_static_tag($name) ),* ]
            }
        };
        (@def $name:ident : ctrl = ($id:literal, $text:literal, $seams:expr)) => {
            pub(crate) const $name: StaticControlTag = StaticControlTag::pieced($text, $id, $seams);
        };
        (@def $name:ident = ($id:literal, $text:literal, $seams:expr)) => {
            pub(crate) const $name: StaticTag = StaticTag::pieced($text, $id, $seams);
        };
    }

    macro_rules! k3_unsplit_tags {
        ($( $name:ident: $ty:ident = ($id:literal, $text:expr) ),* $(,)?) => {
            $( pub(crate) const $name: $ty = $ty::unsplit($text, $id); )*
            const UNSPLIT_IDS: &[u8] = &[ $( $id ),* ];
            #[cfg(test)]
            pub(super) fn unsplit_tag_segments() -> Vec<super::PromptSegment> {
                vec![ $( super::PromptSegment::from_static_tag($name) ),* ]
            }
        };
    }

    k3_message_tags! {
        ROLE_USER_PLAIN: ctrl = (
            1, "<|open|>message role=\"user\"<|sep|>", &[8, 15, 20, 22, 26, 27]
        ),
        ROLE_SYSTEM_PLAIN: ctrl = (
            2, "<|open|>message role=\"system\"<|sep|>", &[8, 15, 20, 22, 28, 29]
        ),
        ROLE_ASSISTANT_PLAIN: ctrl = (
            3, "<|open|>message role=\"assistant\"<|sep|>", &[8, 15, 20, 22, 31, 32]
        ),
        ROLE_USER_NAME = (4, "message role=\"user\" name=\"", &[7, 12, 14, 18, 19, 24]),
        ROLE_SYSTEM_NAME = (5, "message role=\"system\" name=\"", &[7, 12, 14, 20, 21, 26]),
        ROLE_ASSISTANT_NAME = (6, "message role=\"assistant\" name=\"", &[7, 12, 14, 23, 24, 29]),
        SYS_TOOL_DECLARE: ctrl = (
            7, "<|open|>message role=\"system\" type=\"tool-declare\"<|sep|>",
            &[8, 15, 20, 22, 28, 29, 34, 36, 48, 49]
        ),
        SYS_THINKING_EFFORT: ctrl = (
            8, "<|open|>message role=\"system\" type=\"thinking-effort\"<|sep|>",
            &[8, 15, 20, 22, 28, 29, 34, 36, 51, 52]
        ),
        SYS_TOOL_CHOICE: ctrl = (
            9, "<|open|>message role=\"system\" type=\"tool-choice\"<|sep|>",
            &[8, 15, 20, 22, 28, 29, 34, 36, 47, 48]
        ),
        SYS_RESPONSE_FORMAT: ctrl = (
            10, "<|open|>message role=\"system\" type=\"response-format\"<|sep|>",
            &[8, 15, 20, 22, 28, 29, 34, 36, 51, 52]
        ),
        TYPE_BOOLEAN = (11, "\" type=\"boolean\"", &[1, 6, 8, 15]),
        TYPE_NULL = (12, "\" type=\"null\"", &[1, 6, 8, 12]),
        TYPE_NUMBER = (13, "\" type=\"number\"", &[1, 6, 8, 14]),
        TYPE_STRING = (14, "\" type=\"string\"", &[1, 6, 8, 14]),
        TYPE_OBJECT = (15, "\" type=\"object\"", &[1, 6, 8, 14]),
        TYPE_ARRAY = (16, "\" type=\"array\"", &[1, 6, 8, 13]),
        INDEX_1 = (17, "\" index=\"1\"", &[1, 7, 9, 10]),
        INDEX_2 = (18, "\" index=\"2\"", &[1, 7, 9, 10]),
        INDEX_3 = (19, "\" index=\"3\"", &[1, 7, 9, 10]),
        INDEX_4 = (20, "\" index=\"4\"", &[1, 7, 9, 10]),
        INDEX_5 = (21, "\" index=\"5\"", &[1, 7, 9, 10]),
        INDEX_6 = (22, "\" index=\"6\"", &[1, 7, 9, 10]),
        INDEX_7 = (23, "\" index=\"7\"", &[1, 7, 9, 10]),
        INDEX_8 = (24, "\" index=\"8\"", &[1, 7, 9, 10]),
        INDEX_9 = (25, "\" index=\"9\"", &[1, 7, 9, 10]),
        INDEX_10 = (26, "\" index=\"10\"", &[1, 7, 9, 11]),
        INDEX_11 = (27, "\" index=\"11\"", &[1, 7, 9, 11]),
        INDEX_12 = (28, "\" index=\"12\"", &[1, 7, 9, 11]),
        INDEX_13 = (29, "\" index=\"13\"", &[1, 7, 9, 11]),
        INDEX_14 = (30, "\" index=\"14\"", &[1, 7, 9, 11]),
        INDEX_15 = (31, "\" index=\"15\"", &[1, 7, 9, 11]),
        INDEX_16 = (32, "\" index=\"16\"", &[1, 7, 9, 11]),
        INDEX_MID_TAG = (33, "\" index=\"", &[1, 7]),
        TOOL_OPEN_HEAD = (34, "message role=\"tool\" tool=\"", &[7, 12, 14, 18, 19, 24]),
        CALL_OPEN_HEAD = (35, "call tool=\"", &[4, 9]),
        ARG_OPEN_HEAD = (36, "argument key=\"", &[8, 12]),
        JSON_OBJECT_TAG: ctrl = (
            37, "<|open|>json type=\"object\"<|sep|>", &[8, 12, 17, 19, 25, 26]
        ),
        OPEN_THINK: ctrl = (38, "<|open|>think<|sep|>", &[8, 13]),
        OPEN_RESPONSE: ctrl = (39, "<|open|>response<|sep|>", &[8, 16]),
        OPEN_TOOLS: ctrl = (40, "<|open|>tools<|sep|>", &[8, 13]),
        CLOSE_THINK: ctrl = (41, "<|close|>think<|sep|>", &[9, 14]),
        CLOSE_RESPONSE: ctrl = (42, "<|close|>response<|sep|>", &[9, 17]),
        CLOSE_TOOLS: ctrl = (43, "<|close|>tools<|sep|>", &[9, 14]),
        CLOSE_JSON: ctrl = (44, "<|close|>json<|sep|>", &[9, 13]),
        CLOSE_CALL: ctrl = (45, "<|close|>call<|sep|>", &[9, 13]),
        CLOSE_ARGUMENT: ctrl = (46, "<|close|>argument<|sep|>", &[9, 17]),
        CLOSE_MESSAGE_EOM: ctrl = (47, "<|close|>message<|sep|><|end_of_msg|>", &[9, 16, 23]),
    }

    pub(super) const STATIC_INDEX_TAILS: [StaticTag; 16] = [
        INDEX_1, INDEX_2, INDEX_3, INDEX_4, INDEX_5, INDEX_6, INDEX_7, INDEX_8, INDEX_9, INDEX_10,
        INDEX_11, INDEX_12, INDEX_13, INDEX_14, INDEX_15, INDEX_16,
    ];

    k3_unsplit_tags! {
        QUOTE: StaticTag = (48, "\""),
        TRUE_VAL: StaticTag = (49, "true"),
        FALSE_VAL: StaticTag = (50, "false"),
        NULL_VAL: StaticTag = (51, "null"),
        OPEN: StaticControlTag = (52, k3::OPEN_TOKEN),
        SEP: StaticControlTag = (53, k3::SEP_TOKEN),
        MEDIA_ANCHOR: StaticControlTag = (54, k3::MEDIA_ANCHOR),
    }

    const _: () = {
        assert!(STATIC_TAG_COUNT < u8::MAX as usize);
        assert!(PIECED_IDS.len() == SEAM_TAG_COUNT);
        assert!(UNSPLIT_IDS.len() == STATIC_TAG_COUNT - SEAM_TAG_COUNT);
        let mut i = 0;
        while i < SEAM_TAG_COUNT {
            assert!(PIECED_IDS[i] as usize == i + 1);
            i += 1;
        }
        while i < STATIC_TAG_COUNT {
            assert!(UNSPLIT_IDS[i - SEAM_TAG_COUNT] as usize == i + 1);
            i += 1;
        }
        let mut k = 0;
        while k < STATIC_INDEX_TAILS.len() {
            assert!(STATIC_INDEX_TAILS[k].1 as usize == 17 + k);
            k += 1;
        }
    };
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

    pub(crate) fn one_call_a_message(&self, tools: Option<usize>) -> bool {
        self.profile.is_none()
            && self.template.python_chat_renderer().is_none()
            && self.template.one_call_a_message(tools)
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
pub(crate) mod tests {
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

    pub(crate) fn all_static_tag_segments() -> [PromptSegment; STATIC_TAG_COUNT] {
        let mut out = Vec::with_capacity(STATIC_TAG_COUNT);
        out.extend(k3_tags::pieced_tag_segments());
        out.extend(k3_tags::unsplit_tag_segments());
        out.try_into().unwrap()
    }
}
