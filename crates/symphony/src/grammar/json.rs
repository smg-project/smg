use std::sync::Arc;

use openai_protocol::common::Tool;
use serde_json::Value;

use super::{calls, CallMarkers, Count, Grammar, Tag, WayIn};
use crate::{
    format::{Emits, Format, Whitespace},
    shape::Layout,
};

pub(super) fn arguments(tool: &Tool) -> Grammar {
    arguments_without(tool, &[])
}

pub(super) fn arguments_without(tool: &Tool, excludes: &[String]) -> Grammar {
    Grammar::JsonSchema {
        schema: Arc::new(tool.function.parameters_schema().clone()),
        style: None,
        excludes: excludes.to_vec(),
        whitespace: Whitespace::Free,
    }
}

pub(super) fn calls(
    markers: &CallMarkers<'_>,
    layout: Option<&Layout>,
    tools: &[&Tool],
    count: Count<'_>,
) -> Grammar {
    let tags = tools
        .iter()
        .map(|tool| {
            let name = Value::String(tool.function.name.clone()).to_string();
            // A header writes its own quotes around the name: it takes the string's text.
            let text = name
                .strip_prefix('"')
                .and_then(|text| text.strip_suffix('"'))
                .unwrap_or(&name);
            let (begin, end) = match layout.and_then(|layout| layout.json_call(text)) {
                Some((header, trailer)) => (
                    format!("{}{header}", markers.call_open),
                    format!("{trailer}{}", markers.call_close),
                ),
                None => (
                    format!("{}\n{{\"name\": {name}, \"arguments\": ", markers.call_open),
                    format!("}}\n{}", markers.call_close),
                ),
            };
            Tag::new(begin, arguments(tool), end)
        })
        .collect();
    count.triggered(vec![markers.call_open.to_string()], tags)
}

/// Wider than the parser under the marker's trigger: a marker outside a message's header is
/// writable and satisfies `at_least_one`, yet yields no call (between messages, malformed bytes).
/// With `named`, the tool's name stands before the marker, as the template writes a call.
pub(super) fn named_tags(
    format: &Format,
    marker: &str,
    tools: &[&Tool],
    named: bool,
) -> Option<Vec<Tag>> {
    let (_, close, _) = format
        .transitions()
        .find(|&(source, _, target)| source == 0 && format.emits(target) == Emits::Wrapper)?;
    let close = format.terminal_text(close);
    let tags = tools
        .iter()
        .map(|tool| {
            let name = &tool.function.name;
            let head = if named { name.as_str() } else { "" };
            let quoted = Value::String(name.clone());
            Tag::new(
                format!("{head}{marker}{{\"name\":{quoted},\"args\":"),
                arguments(tool),
                format!("}}{close}"),
            )
        })
        .collect();
    Some(tags)
}

pub(super) struct NamedArguments<'a> {
    pub(super) marker: &'a str,
    pub(super) between_calls: &'a str,
}

/// Without call markers, the opener is the terminal of the row from the turn's own state into the
/// arguments state; `None` for a table without one.
pub(super) fn named_arguments_calls(
    format: &Format,
    syntax: NamedArguments<'_>,
    markers: Option<&CallMarkers<'_>>,
    ways_in: &[WayIn<'_>],
    tools: &[&Tool],
    count: Count<'_>,
) -> Option<Grammar> {
    let marker = syntax.marker;
    if let Some(markers) = markers {
        let calls = tools
            .iter()
            .map(|tool| {
                (
                    format!("{}{}{marker}", markers.call_open, tool.function.name),
                    arguments(tool),
                    markers.call_close.to_string(),
                )
            })
            .collect();
        return Some(calls::in_block(
            markers,
            ways_in,
            calls,
            count,
            |one_call| count.calls_between(one_call, syntax.between_calls),
        ));
    }
    let (_, open, _) = format
        .transitions()
        .find(|&(source, _, target)| source == 0 && format.emits(target) == Emits::Arguments)?;
    let open = format.terminal_text(open);
    let tags = tools
        .iter()
        .map(|tool| {
            Tag::new(
                format!("{open}{}{marker}", tool.function.name),
                arguments(tool),
                "",
            )
        })
        .collect();
    Some(count.triggered(vec![open.to_string()], tags))
}

fn list(tools: &[&Tool], count: Count<'_>) -> Grammar {
    let mut list = list_open(tools, count);
    list.push(Grammar::ConstString(count.end("]")));
    Grammar::Sequence(list)
}

/// The list without its close: `[` and the calls, as [`list`] writes them; the caller writes the
/// `]`, in the list or as the end of the tag the list fills ([`list_tag`]).
fn list_open(tools: &[&Tool], count: Count<'_>) -> Vec<Grammar> {
    let one_call = Grammar::Or(
        tools
            .iter()
            .map(|tool| {
                let name = Value::String(tool.function.name.clone());
                Grammar::Sequence(vec![
                    Grammar::ConstString(format!("{{\"name\": {name}, \"arguments\": ")),
                    arguments(tool),
                    Grammar::ConstString("}".to_string()),
                ])
            })
            .collect(),
    );
    let mut list = vec![Grammar::ConstString("[".to_string()), one_call.clone()];
    if !count.one {
        list.push(Grammar::Star(Box::new(Grammar::Sequence(vec![
            Grammar::ConstString(", ".to_string()),
            one_call,
        ]))));
    }
    list
}

/// The prose is the assembler's rule exactly: its first byte that is not whitespace is not `[`.
pub(super) fn list_calls(tools: &[&Tool], count: Count<'_>) -> Grammar {
    let list = list(tools, count);
    if count.at_least_one {
        list
    } else {
        Grammar::Or(vec![
            Grammar::Sequence(vec![
                Grammar::Regex(r"\s*[^\s\[]".to_string()),
                Grammar::AnyText {
                    excludes: Vec::new(),
                },
            ]),
            list,
        ])
    }
}

/// The engines' structural-tag parsers refuse a tag whose content may grow without bound behind an
/// empty end ([`Grammar::check`]).
pub(super) fn list_tag(markers: &CallMarkers<'_>, tools: &[&Tool], count: Count<'_>) -> Grammar {
    // The tag's end carries the end of the turn, so the list inside it writes none.
    let inside = Count { last: "", ..count };
    let (content, close) = if markers.call_close.is_empty() {
        (Grammar::Sequence(list_open(tools, inside)), "]")
    } else {
        (list(tools, inside), markers.call_close)
    };
    count.triggered(
        vec![markers.call_open.to_string()],
        vec![Tag::new(markers.call_open, content, close)],
    )
}
