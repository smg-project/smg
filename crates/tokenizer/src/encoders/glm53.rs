//! GLM-5.3 / GLM-5.3-Flash native chat rendering, adapted from vLLM PR #62424.
//! Tool-result matching is linear in the result block instead of repeated
//! Jinja macro scans. Tokenization and multimodal preprocessing stay shared.

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::{
    borrow::Cow,
    cell::{Cell, OnceCell},
    collections::{HashMap, HashSet},
    fmt::Write as _,
    sync::LazyLock,
};

use anyhow::{bail, Result};
use serde_json::Value;

use super::truthy;
use crate::{
    chat_template::{self, ChatTemplateParams},
    encoders::marks,
    json_dumps,
    native::AddedTokens,
};

/// The current official templates identify the supported renderer revision.
/// Other templates retain MiniJinja; checkpoint metadata alone cannot identify 5.3.
const TEXT_TEMPLATE: &str = include_str!("../../tests/fixtures/glm53/chat_template.jinja");
pub(crate) const FLASH_TEMPLATE: &str =
    include_str!("../../tests/fixtures/glm53/chat_template_flash.jinja");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Template {
    Text,
    Flash,
}

impl Template {
    pub(crate) fn detect(source: &str) -> Option<Self> {
        // Every loader hands the template over as written: the .jinja file,
        // tokenizer_config.json and set_chat_template alike. One trailing
        // newline of a source never reaches the prompt (minijinja drops it, as
        // Jinja2 does), so a copy with or without it takes the native path alike.
        fn body(text: &str) -> &str {
            text.strip_suffix('\n').unwrap_or(text)
        }
        let matches = |known: &str| body(source) == body(known);
        if matches(TEXT_TEMPLATE) {
            Some(Self::Text)
        } else if matches(FLASH_TEMPLATE) {
            Some(Self::Flash)
        } else {
            None
        }
    }
}

// GLM's markup, each tag spelled once: the tool instruction text and the
// rendered history are built from these, and the cross-crate marker pin
// reads this one place.
const BOS: &str = "[gMASK]<sop>";
const SYSTEM: &str = "<|system|>";
pub(crate) const ASSISTANT: &str = "<|assistant|>";
const OBSERVATION: &str = "<|observation|>";
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const TOOLS_OPEN: &str = "<tools>";
const TOOLS_CLOSE: &str = "</tools>";
const TOOL_CALL_OPEN: &str = "<tool_call>";
const TOOL_CALL_CLOSE: &str = "</tool_call>";
const ARG_KEY_OPEN: &str = "<arg_key>";
const ARG_KEY_CLOSE: &str = "</arg_key>";
const ARG_VALUE_OPEN: &str = "<arg_value>";
const ARG_VALUE_CLOSE: &str = "</arg_value>";
const TOOL_RESPONSE_OPEN: &str = "<tool_response>";
const TOOL_RESPONSE_CLOSE: &str = "</tool_response>";

/// Individual control spellings emitted by the official GLM Flash renderer.
pub(crate) const FLASH_CONTROL_SPELLINGS: &[&str] = &[
    "[gMASK]",
    "<sop>",
    SYSTEM,
    "<|user|>",
    ASSISTANT,
    OBSERVATION,
    THINK_OPEN,
    THINK_CLOSE,
    TOOLS_OPEN,
    TOOLS_CLOSE,
    TOOL_CALL_OPEN,
    TOOL_CALL_CLOSE,
    ARG_KEY_OPEN,
    ARG_KEY_CLOSE,
    ARG_VALUE_OPEN,
    ARG_VALUE_CLOSE,
    TOOL_RESPONSE_OPEN,
    TOOL_RESPONSE_CLOSE,
    "<|begin_of_image|>",
    "<|image|>",
    "<|end_of_image|>",
    "<|begin_of_video|>",
    "<|video|>",
    "<|end_of_video|>",
    "<|begin_of_audio|>",
    "<|end_of_audio|>",
];

/// Hide literal GLM terminals from the text parser, stopping at the last
/// structural assistant header. A single control can cover several tags.
pub(crate) fn replay_turn(
    text: &str,
    controls: &[std::ops::Range<usize>],
    is_added: impl Fn(&str) -> bool,
) -> Option<Box<str>> {
    let mut spans = controls.iter().rev().peekable();
    let mut start = 0;
    let mut literals = Vec::new();
    for (at, _) in text.rmatch_indices('<') {
        let Some(tag) = [
            ASSISTANT,
            THINK_OPEN,
            THINK_CLOSE,
            TOOL_CALL_OPEN,
            TOOL_CALL_CLOSE,
        ]
        .into_iter()
        .find(|tag| text[at..].starts_with(tag)) else {
            continue;
        };
        // Adjacent controls can split a tag. Walk back over its covered suffix.
        let mut end = at + tag.len();
        while let Some(span) = spans.next_if(|span| span.start > at) {
            if span.start < end && span.end >= end {
                end = span.start;
            }
        }
        if spans.peek().is_some_and(|span| span.end >= end) || !is_added(tag) {
            if tag == ASSISTANT {
                start = at;
                break;
            }
        } else {
            literals.push(at);
        }
    }
    if literals.is_empty() {
        return None;
    }
    let mut replay = text[start..].to_owned();
    for at in literals {
        replay.replace_range(at - start..at - start + 1, " ");
    }
    Some(replay.into_boxed_str())
}

/// The tool instruction text around the tool definitions, built once from the
/// tags at first use.
static TOOLS_PREFIX: LazyLock<String> = LazyLock::new(|| {
    format!(
        "{SYSTEM}\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within {TOOLS_OPEN}{TOOLS_CLOSE} XML tags:\n{TOOLS_OPEN}\n"
    )
});
static TOOLS_SUFFIX: LazyLock<String> = LazyLock::new(|| {
    format!(
        "{TOOLS_CLOSE}\n\nFor each function call, output the function name and arguments within the following XML format:\n{TOOL_CALL_OPEN}{{function-name}}{ARG_KEY_OPEN}{{arg-key-1}}{ARG_KEY_CLOSE}{ARG_VALUE_OPEN}{{arg-value-1}}{ARG_VALUE_CLOSE}{ARG_KEY_OPEN}{{arg-key-2}}{ARG_KEY_CLOSE}{ARG_VALUE_OPEN}{{arg-value-2}}{ARG_VALUE_CLOSE}...{TOOL_CALL_CLOSE}"
    )
});

// Keep the same literal boundaries as the Flash template so a vocabulary
// entry spanning adjacent tags wins the same longest match on both paths.
static REFERENCE_OPEN: LazyLock<String> =
    LazyLock::new(|| format!("{TOOL_RESPONSE_OPEN}{TOOLS_OPEN}\n"));
static REFERENCE_CLOSE: LazyLock<String> =
    LazyLock::new(|| format!("{TOOLS_CLOSE}{TOOL_RESPONSE_CLOSE}"));
static ARG_SEPARATOR: LazyLock<String> =
    LazyLock::new(|| format!("{ARG_KEY_CLOSE}{ARG_VALUE_OPEN}"));
static EMPTY_THOUGHT: LazyLock<String> = LazyLock::new(|| format!("{THINK_OPEN}{THINK_CLOSE}"));

fn text(value: &Value) -> String {
    match value {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::String(value) => value.clone(),
        Value::Number(value) if !value.is_f64() => value.to_string(),
        // A float spells as Python's `str`, a list or a map as Python's repr,
        // as the template writes them.
        _ => chat_template::python_repr(value),
    }
}

#[derive(Default)]
struct RenderContext<'a> {
    media_enabled: bool,
    controls: Option<&'a AddedTokens>,
}

impl RenderContext<'_> {
    /// Only strings written by the template go through this method.
    fn literal(&self, out: &mut String, text: &str) {
        match self.controls {
            Some(controls) => marks::write_controls(out, text, controls),
            None => out.push_str(text),
        }
    }
}

fn visible_text(value: &Value, context: &RenderContext<'_>) -> String {
    match value {
        Value::Null => String::new(),
        Value::String(value) => value.clone(),
        Value::Array(parts) => {
            let mut out = String::new();
            for part in parts {
                if let Some(part) = part.as_str() {
                    out.push_str(part);
                    continue;
                }
                match part["type"].as_str().unwrap_or_default() {
                    "text" => out.push_str(&part.get("text").map(text).unwrap_or_default()),
                    kind @ ("image" | "image_url" | "video" | "video_url" | "audio"
                    | "audio_url" | "input_audio") => {
                        let kind = kind.replace("_url", "").replace("input_", "");
                        if context.media_enabled {
                            let markers = match kind.as_str() {
                                "image" => "<|begin_of_image|><|image|><|end_of_image|>",
                                "video" => "<|begin_of_video|><|video|><|end_of_video|>",
                                _ => "<|begin_of_audio|><|end_of_audio|>",
                            };
                            context.literal(&mut out, markers);
                        } else {
                            let _ = write!(out, "<reminder>You are unable to process this {kind} because you don't have multi-modal input ability. Try different methods.</reminder>");
                        }
                    }
                    _ => {}
                }
            }
            out
        }
        _ => text(value),
    }
}

/// Mark only the punctuation emitted by the template's tool_to_json macro.
fn write_tool_definition(
    out: &mut String,
    tool: &Value,
    context: &RenderContext<'_>,
) -> Result<()> {
    let Some(fields) = tool.as_object() else {
        bail!("Each tool must be a JSON object");
    };
    context.literal(out, "{");
    let start = out.len();
    for (key, value) in fields {
        if key == "strict" || key == "defer_loading" {
            continue;
        }
        if out.len() > start {
            context.literal(out, ", ");
        }
        context.literal(out, "\"");
        out.push_str(key);
        context.literal(out, "\": ");
        out.push_str(&json_dumps::to_string(value));
    }
    context.literal(out, "}");
    context.literal(out, "\n");
    Ok(())
}

fn unwrap_tool(tool: &Value) -> &Value {
    tool.get("function").unwrap_or(tool)
}

fn tool_references(value: &Value) -> bool {
    value
        .as_array()
        .and_then(|parts| parts.first())
        .is_some_and(|part| part["type"] == "tool_reference")
}

/// How many tool references of one render scan the declared tools. Later
/// references ask a record of the tools by name, so a render with few
/// references gathers nothing.
const SCANNED_REFERENCES: usize = 8;

/// The declared tools of one render, shared by every tool reference in it.
struct DeclaredTools<'a> {
    declared: &'a [Value],
    /// The references of this render that scanned `declared`.
    scanned: Cell<usize>,
    /// The tools of each name in declaration order, read from `declared` once.
    by_name: OnceCell<HashMap<Option<&'a Value>, Vec<&'a Value>>>,
}

impl<'a> DeclaredTools<'a> {
    fn new(declared: &'a [Value]) -> Self {
        Self {
            declared,
            scanned: Cell::new(0),
            by_name: OnceCell::new(),
        }
    }

    /// Writes the definition of every tool declared under `name`, in
    /// declaration order. An absent name finds the tools that declare none.
    fn write_named(
        &self,
        name: Option<&Value>,
        out: &mut String,
        context: &RenderContext<'_>,
    ) -> Result<()> {
        let mut write = |tool: &Value| write_tool_definition(out, tool, context);
        if self.scanned.get() < SCANNED_REFERENCES {
            self.scanned.set(self.scanned.get() + 1);
            for tool in self.declared.iter().map(unwrap_tool) {
                #[cfg(test)]
                count_tool_read();
                if tool.get("name") == name {
                    write(tool)?;
                }
            }
            return Ok(());
        }
        let by_name = self.by_name.get_or_init(|| {
            let mut by_name: HashMap<_, Vec<_>> = HashMap::with_capacity(self.declared.len());
            for tool in self.declared.iter().map(unwrap_tool) {
                #[cfg(test)]
                count_tool_read();
                by_name.entry(tool.get("name")).or_default().push(tool);
            }
            by_name
        });
        by_name
            .get(&name)
            .into_iter()
            .flatten()
            .try_for_each(|tool| write(tool))
    }
}

#[cfg(test)]
thread_local! {
    /// The declared tools this thread read in search of a referenced name:
    /// the work a unit test counts, with the harness running each test on a
    /// thread of its own.
    static TOOLS_READ: Cell<usize> = const { Cell::new(0) };
}

/// Counts one declared tool read in search of a referenced name.
#[cfg(test)]
fn count_tool_read() {
    TOOLS_READ.with(|count| count.set(count.get() + 1));
}

fn reference_response(
    refs: &Value,
    tools: &DeclaredTools<'_>,
    context: &RenderContext<'_>,
) -> Result<String> {
    if tools.declared.is_empty() {
        bail!("Rendering a tool_reference requires tools");
    }
    let mut out = String::new();
    context.literal(&mut out, &REFERENCE_OPEN);
    for reference in refs.as_array().into_iter().flatten() {
        tools.write_named(reference.get("name"), &mut out, context)?;
    }
    context.literal(&mut out, &REFERENCE_CLOSE);
    Ok(out)
}

fn response(
    value: &Value,
    tools: &DeclaredTools<'_>,
    context: &RenderContext<'_>,
) -> Result<String> {
    if tool_references(value) {
        reference_response(value, tools, context)
    } else {
        let mut out = String::new();
        context.literal(&mut out, TOOL_RESPONSE_OPEN);
        out.push_str(&visible_text(value, context));
        context.literal(&mut out, TOOL_RESPONSE_CLOSE);
        Ok(out)
    }
}

fn bundled_outputs(value: &Value) -> Result<bool> {
    if !truthy(value) || value.is_string() {
        return Ok(false);
    }
    let Some(parts) = value.as_array() else {
        bail!("A tool message content must be a string or a list");
    };
    Ok(parts
        .first()
        .is_some_and(|part| part.get("output").is_some()))
}

fn tool_response(
    message: &Value,
    tools: &DeclaredTools<'_>,
    context: &RenderContext<'_>,
) -> Result<String> {
    let value = &message["content"];
    if tool_references(value) {
        return reference_response(value, tools, context);
    }
    if bundled_outputs(value)? {
        let mut out = String::new();
        for part in value.as_array().into_iter().flatten() {
            out.push_str(&response(&part["output"], tools, context)?);
        }
        Ok(out)
    } else {
        response(value, tools, context)
    }
}

fn id(value: &Value) -> String {
    ["tool_call_id", "id"]
        .into_iter()
        .filter_map(|key| value.get(key))
        .find(|value| truthy(value))
        .map(text)
        .unwrap_or_default()
}

fn ordered_tool_block(
    block: &[Value],
    assistant: Option<&Value>,
    tools: &DeclaredTools<'_>,
    context: &RenderContext<'_>,
) -> Result<String> {
    let calls = assistant
        .filter(|message| message["role"] == "assistant")
        .and_then(|message| message["tool_calls"].as_array())
        .filter(|calls| !calls.is_empty());
    if let Some(calls) = calls {
        let mut can_sort = true;
        let mut responses = HashMap::new();
        for message in block {
            if bundled_outputs(&message["content"])? {
                for entry in message["content"].as_array().into_iter().flatten() {
                    let key = id(entry);
                    if key.is_empty() || responses.insert(key, &entry["output"]).is_some() {
                        can_sort = false;
                    }
                }
            } else {
                let key = id(message);
                if key.is_empty() || responses.insert(key, &message["content"]).is_some() {
                    can_sort = false;
                }
            }
        }
        let call_ids: Vec<_> = calls.iter().map(id).collect();
        let mut seen = HashSet::new();
        for key in &call_ids {
            if key.is_empty() || !seen.insert(key) {
                can_sort = false;
            }
        }
        if can_sort && responses.keys().all(|key| seen.contains(key)) {
            return call_ids
                .iter()
                .filter_map(|key| responses.get(key))
                .map(|value| response(value, tools, context))
                .collect();
        }
    }
    let mut out = String::new();
    for message in block {
        out.push_str(&tool_response(message, tools, context)?);
    }
    Ok(out)
}

fn tool_call(out: &mut String, call: &Value, context: &RenderContext<'_>) -> Result<()> {
    let call = call
        .get("function")
        .filter(|value| truthy(value))
        .unwrap_or(call);
    let Some(name) = call["name"].as_str() else {
        bail!("Each tool_call needs a string name");
    };
    let arguments = &call["arguments"];
    let Some(arguments) = arguments.as_object() else {
        bail!("tool_call arguments must be a JSON object");
    };
    context.literal(out, TOOL_CALL_OPEN);
    out.push_str(name);
    for (key, value) in arguments {
        context.literal(out, ARG_KEY_OPEN);
        out.push_str(key);
        context.literal(out, &ARG_SEPARATOR);
        if let Some(value) = value.as_str() {
            out.push_str(value);
        } else {
            out.push_str(&json_dumps::to_string(value));
        }
        context.literal(out, ARG_VALUE_CLOSE);
    }
    context.literal(out, TOOL_CALL_CLOSE);
    Ok(())
}

/// The role rewrites [`render`] runs before it writes the prompt, for the
/// order the prompt holds the request messages in (see
/// [`chat_template::rendered_message_order`]).
pub(crate) const SYSTEM_REWRITES: chat_template::SystemRewrites = chat_template::SystemRewrites {
    root: true,
    developer: true,
};

/// Render through the same role normalization and continuation contract as
/// the HF path, while interpreting no Jinja on the request path.
pub(crate) fn render(
    messages: &[Value],
    params: ChatTemplateParams,
    template: Template,
) -> Result<(String, bool)> {
    render_with_controls(messages, params, template, None, false)
}

/// Splits legacy assistant `content` containing `</think>` into explicit
/// `reasoning_content` and `content` before marked GLM Flash rendering.
/// Returns `force_fallback = true` when a lossy continued final message
/// should skip the tentative cut and append its unsplit text after the header.
pub(crate) fn prepare_marked_messages<'a>(
    messages: Cow<'a, [Value]>,
    continue_final_message: bool,
    controls: Option<&AddedTokens>,
) -> (Cow<'a, [Value]>, bool) {
    let mut out = messages;
    let mut force_fallback = false;
    let final_idx = continue_final_message
        .then(|| {
            let roles: Vec<&str> = out
                .iter()
                .map(|msg| msg.get("role").and_then(Value::as_str).unwrap_or_default())
                .collect();
            chat_template::rendered_message_order(&roles, SYSTEM_REWRITES, true)
                .and_then(|order| order.last().copied())
                .or_else(|| out.len().checked_sub(1))
        })
        .flatten();
    for idx in 0..out.len() {
        let require_lossless = final_idx == Some(idx);
        let update = {
            let msg = &out[idx];
            if msg.get("role").and_then(Value::as_str) != Some("assistant")
                || msg
                    .get("reasoning_content")
                    .and_then(Value::as_str)
                    .is_some()
            {
                None
            } else if let Some(text) = msg.get("content").and_then(legacy_text_with_think_close) {
                if !require_lossless || is_lossless_legacy_split(&text) {
                    split_legacy_reasoning(&text, controls)
                        .map(|(reasoning, answer)| (Some(reasoning), answer))
                } else {
                    force_fallback = true;
                    msg.get("content")
                        .and_then(Value::as_array)
                        .map(|_| (None, text.into_owned()))
                }
            } else {
                None
            }
        };
        let Some((reasoning, answer)) = update else {
            continue;
        };
        if let Some(obj) = out.to_mut()[idx].as_object_mut() {
            if let Some(reasoning) = reasoning {
                obj.insert("reasoning_content".into(), Value::String(reasoning));
            }
            obj.insert("content".into(), Value::String(answer));
        }
    }
    (out, force_fallback)
}

fn legacy_text_with_think_close(content: &Value) -> Option<Cow<'_, str>> {
    match content {
        Value::String(text) => marks::strip(text)
            .contains(THINK_CLOSE)
            .then_some(Cow::Borrowed(text.as_str())),
        Value::Array(parts) => {
            let mut joined = String::new();
            for part in parts {
                if let Some(text) = part.as_str() {
                    joined.push_str(text);
                } else if part.get("type").and_then(Value::as_str) == Some("text") {
                    joined.push_str(part.get("text").and_then(Value::as_str)?);
                } else {
                    return None;
                }
            }
            marks::strip(&joined)
                .contains(THINK_CLOSE)
                .then_some(Cow::Owned(joined))
        }
        _ => None,
    }
}

fn is_lossless_legacy_split(text: &str) -> bool {
    let visible = marks::strip(text);
    let Some(first_close) = visible.find(THINK_CLOSE) else {
        return false;
    };
    let Some(last_close) = visible.rfind(THINK_CLOSE) else {
        return false;
    };
    first_close == last_close
        && visible[..first_close]
            .rfind(THINK_OPEN)
            .is_none_or(|open| visible[..open].chars().all(chat_template::python_isspace))
}

fn legacy_think_ranges(visible: &str) -> Option<(std::ops::Range<usize>, std::ops::Range<usize>)> {
    let first_close = visible.find(THINK_CLOSE)?;
    let last_close = visible.rfind(THINK_CLOSE)?;
    let reasoning_start = visible[..first_close]
        .rfind(THINK_OPEN)
        .map_or(0, |open| open + THINK_OPEN.len());
    Some((
        reasoning_start..first_close,
        last_close + THINK_CLOSE.len()..visible.len(),
    ))
}

fn split_legacy_reasoning(text: &str, controls: Option<&AddedTokens>) -> Option<(String, String)> {
    if !marks::has_marks(text) {
        let (reasoning, answer) = legacy_think_ranges(text)?;
        return Some((text[reasoning].to_owned(), text[answer].to_owned()));
    }
    let (visible, trusted_spans) = marks::flatten(text).ok()?;
    let (reasoning, answer) = legacy_think_ranges(&visible)?;
    Some((
        reconstruct_marked_slice(&visible, reasoning, &trusted_spans, controls),
        reconstruct_marked_slice(&visible, answer, &trusted_spans, controls),
    ))
}

fn reconstruct_marked_slice(
    visible: &str,
    range: std::ops::Range<usize>,
    trusted_spans: &[std::ops::Range<usize>],
    controls: Option<&AddedTokens>,
) -> String {
    let mut out = String::with_capacity(range.len());
    let mut cursor = range.start;
    for span in trusted_spans {
        if span.end <= range.start {
            continue;
        }
        if span.start >= range.end {
            break;
        }
        let overlap_start = span.start.max(range.start);
        let overlap_end = span.end.min(range.end);
        if cursor < overlap_start {
            out.push_str(&visible[cursor..overlap_start]);
        }
        if span.start >= range.start && span.end <= range.end {
            out.push(marks::START);
            out.push_str(&visible[span.start..span.end]);
            out.push(marks::END);
        } else if let Some(controls) = controls {
            marks::write_controls(&mut out, &visible[overlap_start..overlap_end], controls);
        } else {
            out.push_str(&visible[overlap_start..overlap_end]);
        }
        cursor = overlap_end;
    }
    if cursor < range.end {
        out.push_str(&visible[cursor..range.end]);
    }
    out
}

/// Renders through the native GLM-5.3 path, bracketing template-emitted controls when given.
/// With `controls: Some(_)`, callers run [`prepare_marked_messages`] first because any legacy
/// `</think>` left in marked content is split raw as the Jinja template splits it.
pub(crate) fn render_with_controls(
    messages: &[Value],
    params: ChatTemplateParams,
    template: Template,
    controls: Option<&AddedTokens>,
    force_continuation_fallback: bool,
) -> Result<(String, bool)> {
    let wrapped = chat_template::string_content_as_text_parts(messages);
    let messages = wrapped.as_deref().unwrap_or(messages);
    let root = chat_template::root_messages_as_system(messages);
    let messages = root.as_deref().unwrap_or(messages);
    let developer = chat_template::developer_messages_as_system(messages);
    let messages = developer.as_deref().unwrap_or(messages);
    let render = |messages: &[Value], params: ChatTemplateParams| {
        render_inner(
            messages,
            params.tools.unwrap_or_default(),
            &params,
            &RenderContext {
                media_enabled: template == Template::Flash,
                controls,
            },
        )
    };
    if params.continue_final_message {
        chat_template::continue_final_message(
            messages,
            params,
            controls.is_some(),
            force_continuation_fallback,
            render,
        )
    } else {
        render(messages, params).map(|text| (text, false))
    }
}

fn render_inner(
    messages: &[Value],
    tools: &[Value],
    params: &ChatTemplateParams,
    context: &RenderContext<'_>,
) -> Result<String> {
    let kwargs = params.template_kwargs;
    let effort = match kwargs
        .and_then(|k| k.get("reasoning_effort"))
        .and_then(Value::as_str)
    {
        Some("low") => "Low",
        Some("high") => "High",
        _ => "Max",
    };
    let clear_thinking = kwargs
        .and_then(|k| k.get("clear_thinking"))
        .is_some_and(truthy);
    let mut out = String::new();
    context.literal(&mut out, BOS);
    context.literal(&mut out, "<|system|>Reasoning Effort: ");
    out.push_str(effort);
    if !tools.is_empty() {
        context.literal(&mut out, &TOOLS_PREFIX);
        for tool in tools.iter().map(unwrap_tool) {
            if !truthy(&tool["defer_loading"]) {
                write_tool_definition(&mut out, tool, context)?;
            }
        }
        context.literal(&mut out, &TOOLS_SUFFIX);
    }
    let declared = DeclaredTools::new(tools);
    let last_user = messages
        .iter()
        .rposition(|message| message["role"] == "user");
    let mut index = 0;
    while index < messages.len() {
        let message = &messages[index];
        match message["role"].as_str().unwrap_or_default() {
            "user" | "system" => {
                let role = if message["role"] == "user" {
                    "<|user|>"
                } else {
                    SYSTEM
                };
                context.literal(&mut out, role);
                out.push_str(&visible_text(&message["content"], context));
            }
            "assistant" => {
                context.literal(&mut out, ASSISTANT);
                let mut content = visible_text(&message["content"], context);
                let mut reasoning = message["reasoning_content"].as_str().map(str::to_owned);
                if reasoning.is_none() && content.contains(THINK_CLOSE) {
                    reasoning = Some(
                        content
                            .split(THINK_CLOSE)
                            .next()
                            .unwrap_or_default()
                            .rsplit(THINK_OPEN)
                            .next()
                            .unwrap_or_default()
                            .to_owned(),
                    );
                    content = content
                        .rsplit(THINK_CLOSE)
                        .next()
                        .unwrap_or_default()
                        .to_owned();
                }
                if let Some(reasoning) = reasoning
                    .filter(|_| !clear_thinking || last_user.is_none_or(|last| index > last))
                {
                    context.literal(&mut out, THINK_OPEN);
                    out.push_str(&reasoning);
                    context.literal(&mut out, THINK_CLOSE);
                } else {
                    context.literal(&mut out, &EMPTY_THOUGHT);
                }
                // Match MiniJinja pycompat's str.strip (Rust whitespace); the
                // shared continuation cut separately follows Python whitespace.
                out.push_str(content.trim());
                for call in message["tool_calls"].as_array().into_iter().flatten() {
                    tool_call(&mut out, call, context)?;
                }
            }
            "tool" => {
                let start = index;
                while index + 1 < messages.len() && messages[index + 1]["role"] == "tool" {
                    index += 1;
                }
                context.literal(&mut out, OBSERVATION);
                out.push_str(&ordered_tool_block(
                    &messages[start..=index],
                    start.checked_sub(1).map(|i| &messages[i]),
                    &declared,
                    context,
                )?);
            }
            _ => {}
        }
        index += 1;
    }
    if params.add_generation_prompt {
        context.literal(&mut out, ASSISTANT);
        context.literal(&mut out, THINK_OPEN);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use serde::Deserialize;
    use serde_json::{json, Value};

    use super::*;
    use crate::chat_template::ChatTemplateState;

    #[derive(Deserialize)]
    struct Case {
        name: String,
        messages: Vec<Value>,
        tools: Vec<Value>,
        add_generation_prompt: bool,
        #[serde(default)]
        continue_final_message: bool,
        kwargs: HashMap<String, Value>,
    }

    #[derive(Deserialize)]
    struct Cases {
        cases: Vec<Case>,
    }

    /// The rewrites this renderer names are those the template road runs for
    /// its two templates, so both roads answer one order of the messages.
    #[test]
    fn the_rewrites_named_are_those_of_the_templates() {
        use crate::chat_template::{ChatTemplateContentFormat, ChatTemplateState};
        for template in [TEXT_TEMPLATE, FLASH_TEMPLATE] {
            let state = ChatTemplateState::new(Some(template.to_string())).unwrap();
            let media_in_text = state.content_format() == ChatTemplateContentFormat::String;
            for roles in [
                ["developer", "user", "system"],
                ["root", "user", "system"],
                ["user", "developer", "root"],
            ] {
                let named =
                    chat_template::rendered_message_order(&roles, SYSTEM_REWRITES, media_in_text);
                assert!(named.is_some(), "{roles:?}");
                assert_eq!(
                    state.rendered_message_order(&roles, false),
                    named,
                    "{roles:?}"
                );
            }
        }
    }

    /// The PR's corpus covers sorting failures, missing outputs, deferred tool
    /// references, embedded reasoning, Unicode and continuation. The existing SMG
    /// MiniJinja path is the oracle, including its role and continuation rules.
    #[test]
    fn native_matches_minijinja_corpus_for_supported_templates() {
        let cases: Cases = serde_json::from_str(include_str!(
            "../../tests/fixtures/glm53/render_fixtures.json"
        ))
        .unwrap();
        let stripped_text = TEXT_TEMPLATE.strip_suffix('\n').unwrap();
        for (source, template) in [
            (TEXT_TEMPLATE, Template::Text),
            (FLASH_TEMPLATE, Template::Flash),
            (stripped_text, Template::Text),
        ] {
            assert_eq!(Template::detect(source), Some(template));
            let jinja = ChatTemplateState::new(Some(source.into())).unwrap();
            for case in &cases.cases {
                let mut messages = case.messages.clone();
                // SMG's request preparation parses OpenAI string arguments before
                // handing them to either renderer. Invalid arguments still reject.
                for message in &mut messages {
                    if let Some(calls) = message["tool_calls"].as_array_mut() {
                        for call in calls {
                            let function = call.get_mut("function").unwrap();
                            if let Some(raw) = function["arguments"].as_str() {
                                if let Ok(parsed) = serde_json::from_str::<Value>(raw) {
                                    function["arguments"] = parsed;
                                }
                            }
                        }
                    }
                }
                let params = || ChatTemplateParams {
                    add_generation_prompt: case.add_generation_prompt,
                    continue_final_message: case.continue_final_message,
                    tools: Some(&case.tools),
                    template_kwargs: Some(&case.kwargs),
                    ..Default::default()
                };
                let expected = jinja.apply_with_continuation(&messages, params());
                let actual = render(&messages, params(), template);
                match (actual, expected) {
                    (Ok(actual), Ok(expected)) => {
                        assert_eq!(actual, expected, "{} ({template:?})", case.name);
                    }
                    (Err(_), Err(_)) => {}
                    (actual, expected) => panic!(
                        "{} ({template:?}): native={actual:?}, jinja={expected:?}",
                        case.name
                    ),
                }
            }
        }
    }

    #[test]
    fn flash_media_and_reordered_results_match_minijinja() {
        let jinja = ChatTemplateState::new(Some(FLASH_TEMPLATE.into())).unwrap();
        for kind in [
            "image",
            "image_url",
            "video",
            "video_url",
            "audio",
            "audio_url",
            "input_audio",
        ] {
            let messages = vec![
                json!({"role": "user", "content": [{"type": "text", "text": "before"}, {"type": kind}, {"type": "text", "text": "after"}]}),
                json!({"role": "assistant", "tool_calls": [
                    {"id": "a", "function": {"name": "lookup", "arguments": {}}},
                    {"id": "b", "function": {"name": "lookup", "arguments": {}}}
                ]}),
                json!({"role": "tool", "tool_call_id": "b", "content": [{"type": "text", "text": "B"}, {"type": kind}]}),
                json!({"role": "tool", "tool_call_id": "a", "content": [{"type": "text", "text": "A"}, {"type": kind}]}),
            ];
            let params = || ChatTemplateParams {
                add_generation_prompt: true,
                ..Default::default()
            };
            let expected = jinja.apply_with_continuation(&messages, params()).unwrap();
            assert_eq!(
                render(&messages, params(), Template::Flash).unwrap(),
                expected,
                "{kind}"
            );
            assert!(
                expected.0.find("<tool_response>A").unwrap()
                    < expected.0.find("<tool_response>B").unwrap()
            );
        }
    }

    #[test]
    fn scalar_and_structured_text_parts_match_minijinja() {
        for source in [TEXT_TEMPLATE, FLASH_TEMPLATE] {
            let template = Template::detect(source).unwrap();
            let jinja = ChatTemplateState::new(Some(source.into())).unwrap();
            for value in [
                json!(1.0),
                json!(1e20),
                json!(false),
                json!({"a": [true, null, "中文"]}),
                json!(null),
            ] {
                for role in ["user", "assistant"] {
                    for content in [value.clone(), json!([{"type": "text", "text": value}])] {
                        let messages = [json!({"role": role, "content": content})];
                        let params = || ChatTemplateParams {
                            add_generation_prompt: true,
                            ..Default::default()
                        };
                        assert_eq!(
                            render(&messages, params(), template).unwrap(),
                            jinja.apply_with_continuation(&messages, params()).unwrap(),
                            "{messages:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn continuation_markers_roles_and_conflicting_flags_match_minijinja() {
        let jinja = ChatTemplateState::new(Some(TEXT_TEMPLATE.into())).unwrap();
        for messages in [
            vec![
                json!({"role": "root", "content": "root"}),
                json!({"role": "system", "content": "system"}),
                json!({"role": "developer", "content": "developer"}),
                json!({"role": "assistant", "content": "partial"}),
            ],
            vec![
                json!({"role": "user", "content": "CONTINUE_FINAL_MESSAGE_TAG___"}),
                json!({"role": "assistant", "content": "CONTINUE_FINAL_MESSAGE_TAG answer"}),
            ],
            vec![
                json!({"role": "assistant", "content": [{"type": "text", "text": "first"}, {"type": "text", "text": " second \n"}]}),
            ],
            vec![json!({"role": "developer", "content": "partial"})],
            vec![],
        ] {
            for add_generation_prompt in [false, true] {
                let params = || ChatTemplateParams {
                    add_generation_prompt,
                    continue_final_message: true,
                    ..Default::default()
                };
                match (
                    render(&messages, params(), Template::Text),
                    jinja.apply_with_continuation(&messages, params()),
                ) {
                    (Ok(actual), Ok(expected)) => assert_eq!(actual, expected, "{messages:?}"),
                    (Err(_), Err(_)) => {}
                    (actual, expected) => panic!("native={actual:?}, jinja={expected:?}"),
                }
            }
        }
    }

    /// A tool schema and a history call's non-string arguments render with
    /// Python's `json.dumps` spacing, `", "` between items and `": "` after a
    /// key, as the engine's template writes them. The corpus test above reads
    /// the template as its oracle, and the template shares the formatter, so
    /// the spelling is pinned here in bytes.
    #[test]
    fn tool_schemas_and_call_arguments_render_with_pythons_json_spacing() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Current weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
                    },
                    "required": ["city"]
                }
            }
        })];
        let messages = vec![
            json!({"role": "user", "content": "Weather?"}),
            json!({"role": "assistant", "tool_calls": [{
                "id": "a",
                "function": {
                    "name": "get_weather",
                    "arguments": {"city": "Paris", "window": {"days": 2, "hours": [6, 18]}}
                }
            }]}),
            json!({"role": "tool", "tool_call_id": "a", "content": "Sunny"}),
        ];
        let params = || ChatTemplateParams {
            add_generation_prompt: true,
            tools: Some(&tools),
            ..Default::default()
        };
        for template in [Template::Text, Template::Flash] {
            let out = render(&messages, params(), template).unwrap();
            assert!(
                out.0.contains(r#""enum": ["celsius", "fahrenheit"]"#)
                    && out.0.contains(r#"{"days": 2, "hours": [6, 18]}"#),
                "{template:?}: {}",
                out.0
            );
        }
    }

    /// The declared tools a render of `messages` reads in search of the
    /// names its tool references hold, and the rendered text.
    fn tools_read_by(messages: &[Value], tools: &[Value], template: Template) -> (usize, String) {
        let params = ChatTemplateParams {
            add_generation_prompt: true,
            tools: Some(tools),
            ..Default::default()
        };
        let before = TOOLS_READ.with(Cell::get);
        let (text, _) = render(messages, params, template).unwrap();
        (TOOLS_READ.with(Cell::get) - before, text)
    }

    /// `count` tools that load on reference, named `tool_0` onward.
    fn deferred_tools(count: usize) -> Vec<Value> {
        (0..count)
            .map(|at| {
                json!({"type": "function", "function": {
                    "name": format!("tool_{at}"),
                    "parameters": {"type": "object"},
                    "defer_loading": true
                }})
            })
            .collect()
    }

    /// One tool message that holds `count` references to `name`.
    fn references_to(name: &str, count: usize) -> Value {
        let references: Vec<Value> = (0..count)
            .map(|_| json!({"type": "tool_reference", "name": name}))
            .collect();
        json!({"role": "tool", "content": references})
    }

    /// The tool references of one render read the declared tools a fixed
    /// number of times over, however many references its tool messages hold.
    #[test]
    fn tool_references_read_the_declared_tools_a_fixed_number_of_times_over() {
        let mut rows = Vec::new();
        for size in [1024, 4096, 16384] {
            let tools = deferred_tools(size);
            let last = format!("tool_{}", size - 1);
            let messages = [
                json!({"role": "user", "content": "Load the tool."}),
                references_to(&last, size / 2),
                references_to(&last, size / 2),
            ];
            let (read, text) = tools_read_by(&messages, &tools, Template::Text);
            assert_eq!(text.matches(&format!("\"{last}\"")).count(), size);
            rows.push((size, read));
        }
        assert!(
            rows.iter()
                .all(|&(size, read)| read == (SCANNED_REFERENCES + 1) * size),
            "(references over as many tools, declared tools read): {rows:?}"
        );
    }

    /// The first references of a render scan the declared tools, the later
    /// ones ask the record: exact counts on both sides, and none for a render
    /// without a reference.
    #[test]
    fn the_scanned_tool_references_end_at_their_count() {
        let tools = deferred_tools(100);
        for (references, read) in [(0, 0), (1, 100), (8, 800), (9, 900), (10, 900), (64, 900)] {
            // Half of the references in one tool message, the rest one a message.
            let mut messages = vec![json!({"role": "user", "content": "Load the tool."})];
            if references > 1 {
                messages.push(references_to("tool_99", references / 2));
            }
            messages.extend((references / 2..references).map(|_| references_to("tool_99", 1)));
            for template in [Template::Text, Template::Flash] {
                let (counted, text) = tools_read_by(&messages, &tools, template);
                assert_eq!(counted, read, "{references} references ({template:?})");
                assert_eq!(text.matches("\"tool_99\"").count(), references);
            }
        }
    }

    /// References to a name declared twice, to a name no tool declares, to no
    /// name and to a name that is no string render as the templates render
    /// them, scanned and asked of the record alike, also in bundled outputs.
    #[test]
    fn tool_references_of_every_name_match_minijinja() {
        let tools = vec![
            json!({"type": "function", "function": {
                "name": "search", "description": "first", "defer_loading": true
            }}),
            json!({"type": "function", "function": {
                "name": "fetch", "parameters": {"type": "object"}
            }}),
            json!({"type": "function", "function": {
                "name": "search", "description": "second"
            }}),
            json!({"type": "function", "function": {"description": "nameless"}}),
            json!({"name": 7, "description": "bare and numbered", "defer_loading": true}),
        ];
        let every_name = json!([
            {"type": "tool_reference", "name": "search"},
            {"type": "tool_reference", "name": "absent"},
            {"type": "tool_reference", "name": "fetch"},
            {"type": "tool_reference"},
            {"type": "tool_reference", "name": 7},
            {"type": "tool_reference", "name": "search"},
        ]);
        // The first message and two references of the second are scanned;
        // the third message and the bundled output ask the record.
        let messages = vec![
            json!({"role": "user", "content": "Load them."}),
            json!({"role": "tool", "content": every_name}),
            json!({"role": "tool", "content": every_name}),
            json!({"role": "tool", "content": every_name}),
            json!({"role": "tool", "content": [{"output": every_name}, {"output": "plain"}]}),
        ];
        for (source, template) in [
            (TEXT_TEMPLATE, Template::Text),
            (FLASH_TEMPLATE, Template::Flash),
        ] {
            let jinja = ChatTemplateState::new(Some(source.into())).unwrap();
            let params = || ChatTemplateParams {
                add_generation_prompt: true,
                tools: Some(&tools),
                ..Default::default()
            };
            let expected = jinja.apply_with_continuation(&messages, params()).unwrap();
            let actual = render(&messages, params(), template).unwrap();
            assert_eq!(actual, expected, "{template:?}");
            let blocks: Vec<&str> = actual.0.split(TOOL_RESPONSE_OPEN).collect();
            assert_eq!(blocks.len(), 6, "{template:?}: {}", actual.0);
            assert_eq!(blocks[1], blocks[3], "{template:?}: scanned and asked");
            assert_eq!(blocks[1].matches(r#""description": "first""#).count(), 2);
            assert_eq!(blocks[1].matches("nameless").count(), 1);
            assert_eq!(blocks[1].matches("bare and numbered").count(), 1);
        }
    }
}
