//! Every table that reads tool calls writes a structural tag for a forced or required call in
//! every configuration a request and an engine present: `tool_choice` naming a function or
//! `required`, parallel calls on or off, the prompt's thought closed or left open, the engine's
//! grammar started where it does not say, after its reasoning parser, at the first token, or on
//! an engine of either kind (the engines a request may run on name different starts). A
//! table that writes none leaves the request to the gateway's older path, a JSON-schema
//! constraint whose output the table never reads, so the forced call comes back as raw text. The
//! gaps known today are listed with their cause and checked both ways: a listed gap that closes
//! fails the test until its entry goes, so the list stays what is true. Every tag written passes
//! the rule the engines' structural-tag parsers hold it to (`Grammar::check`), as does every tag a
//! table writes for `tool_choice: auto` and every answer grammar, so a tag the engines would refuse
//! fails here and not at the first request.

use std::sync::Arc;

use openai_protocol::common::{Function, Tool};
use serde_json::json;
use symphony::{
    formats::Table,
    grammar::{GrammarStart, Options},
    CallSyntax,
};

/// Where a table writes no tag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Gap {
    /// With the prompt's thought open and the grammar started at the first token.
    OpenThoughtAtFirstToken,
}

/// The tables that write no forced tag today, each with its cause; an entry goes with the change
/// that makes its table write the tag.
const KNOWN_GAPS: &[(Table, Gap, &str)] = &[
    (
        Table::Inkling,
        Gap::OpenThoughtAtFirstToken,
        "the thought is a message of its own, and the tag finds no close of it to write before the call",
    ),
    (
        Table::Inkling2,
        Gap::OpenThoughtAtFirstToken,
        "Inkling's rows: the thought is a message of its own, and the tag finds no close of it to write before the call",
    ),
];

fn tool(name: &str, parameters: serde_json::Value) -> Tool {
    Tool {
        tool_type: "function".to_string(),
        function: Function {
            name: name.to_string(),
            description: None,
            parameters: Some(parameters),
            strict: None,
            extra: Default::default(),
        },
    }
}

/// Two tools: one with parameters, one with none.
fn tools() -> Vec<Tool> {
    vec![
        tool(
            "get_weather",
            json!({
                "type": "object",
                "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                "required": ["city"],
            }),
        ),
        tool("ping", json!({"type": "object", "properties": {}})),
    ]
}

/// Every configuration: the request's ask, the tools the gateway passes for it (a named function
/// narrows the list to that one tool, `ToolChoice::narrow_tools`: the one with parameters or the
/// one without; `required` passes both), and where the prompt and the engine leave the model.
/// The forced asks owe a tag (`at_least_one`); `auto` is listed for the rule alone, since a table
/// may write no tag for it.
fn configurations() -> Vec<(String, Options, std::ops::Range<usize>)> {
    let mut all = Vec::new();
    for (ask, at_least_one, one_call, passed) in [
        ("a named function with parameters", true, true, 0..1),
        ("a named function without parameters", true, true, 1..2),
        ("required", true, false, 0..2),
        ("required with parallel calls off", true, true, 0..2),
        ("auto", false, false, 0..2),
        ("auto with parallel calls off", false, true, 0..2),
    ] {
        for (thought, reasoning_open) in [("thought closed", false), ("thought open", true)] {
            for start in [
                GrammarStart::Unknown,
                GrammarStart::AfterReasoning,
                GrammarStart::FirstToken,
                GrammarStart::Either,
            ] {
                all.push((
                    format!("{ask}, {thought}, start {start:?}"),
                    Options {
                        at_least_one,
                        reasoning_open,
                        thought_closed: false,
                        one_call,
                        start,
                    },
                    passed.clone(),
                ));
            }
        }
    }
    all
}

fn gap_of(table: Table) -> Option<Gap> {
    KNOWN_GAPS
        .iter()
        .find(|(known, ..)| *known == table)
        .map(|(_, gap, _)| *gap)
}

#[test]
fn every_table_that_reads_calls_writes_a_forced_tag_in_every_configuration() {
    let tools = tools();
    let mut checked = 0;
    for table in Table::ALL {
        let format = table.format();
        let Some(syntax) = format.call_syntax() else {
            continue;
        };
        assert!(
            !matches!(syntax, CallSyntax::ForcedArguments | CallSyntax::ForcedList),
            "{}: the forced table is not a registry table",
            table.name()
        );
        let gap = gap_of(table);
        for (configuration, options, passed) in configurations() {
            let expected = match gap {
                Some(Gap::OpenThoughtAtFirstToken) => {
                    options.reasoning_open && options.start == GrammarStart::FirstToken
                }
                None => false,
            };
            let tag = format.grammar_for(&tools[passed], options);
            if !options.at_least_one {
                // `auto`: a table may write no tag; one it writes passes the engines' rule.
                if let Some(tag) = tag {
                    tag.check().unwrap_or_else(|why| {
                        panic!(
                            "{} ({configuration}): the engines refuse the tag: {why}",
                            table.name()
                        )
                    });
                }
                continue;
            }
            if expected {
                assert!(
                    tag.is_none(),
                    "{} ({configuration}): the table writes a tag here now; remove its entry from \
                     KNOWN_GAPS",
                    table.name()
                );
            } else {
                let tag = tag.unwrap_or_else(|| {
                    panic!(
                        "{} ({configuration}): no structural tag, so a forced call on this table \
                         goes to the older path",
                        table.name()
                    )
                });
                tag.check().unwrap_or_else(|why| {
                    panic!(
                        "{} ({configuration}): the engines refuse the tag: {why}",
                        table.name()
                    )
                });
            }
            checked += 1;
        }
    }
    assert!(checked > 0, "no table reads calls");
}

/// Every text a tag in `node` begins with or is triggered by, at any depth.
fn ways_in(node: &serde_json::Value) -> Vec<&str> {
    let mut texts = Vec::new();
    let mut nodes = vec![node];
    while let Some(node) = nodes.pop() {
        match node {
            serde_json::Value::Object(fields) => {
                for (key, value) in fields {
                    match (key.as_str(), value) {
                        ("begin", serde_json::Value::String(begin)) => texts.push(begin.as_str()),
                        ("triggers", serde_json::Value::Array(triggers)) => {
                            texts.extend(triggers.iter().filter_map(|trigger| trigger.as_str()));
                        }
                        _ => nodes.push(value),
                    }
                }
            }
            serde_json::Value::Array(items) => nodes.extend(items),
            _ => {}
        }
    }
    texts
}

/// Behind a close of the thought the model writes, a call the request owes follows at once.
/// Where no start is named, the free text that leads the tag cannot write a close of the thought
/// (the closes the first-token tag ends its thought with): the close follows the text, once or
/// not at all, and the text behind the close and the calls follow that, no way into the calls
/// writing a close again.
#[test]
fn an_owed_call_follows_the_close_of_the_thought_at_once() {
    let tools = tools();
    let mut led = 0;
    for table in Table::ALL {
        let format = table.format();
        if format.call_syntax().is_none() {
            continue;
        }
        for (configuration, options, passed) in configurations() {
            if !options.at_least_one
                || !options.reasoning_open
                || !matches!(options.start, GrammarStart::Unknown | GrammarStart::Either)
            {
                continue;
            }
            let payload = |start| {
                format
                    .grammar_for(&tools[passed.clone()], Options { start, ..options })
                    .map(|tag| tag.payload())
            };
            let Some(tag) = payload(options.start) else {
                continue;
            };
            let elements = &tag["format"]["elements"];
            if elements[0]["type"] != "any_text" {
                // A tag that takes no prefix: its ways in close the thought themselves.
                continue;
            }
            let first = payload(GrammarStart::FirstToken).expect("a first-token tag");
            let closes = match &first["format"]["elements"][0]["end"] {
                serde_json::Value::Array(closes) => closes.clone(),
                close => vec![close.clone()],
            };
            let what = format!("{} ({configuration}): {tag}", table.name());
            let excludes = elements[0]["excludes"]
                .as_array()
                .expect("the excluded texts");
            assert_eq!(elements[1]["type"], "optional", "{what}");
            let written = elements[1]["content"].to_string();
            for close in &closes {
                assert!(close.is_string(), "{what}");
                assert!(excludes.contains(close), "the text writes no close: {what}");
                assert!(
                    written.contains(&close.to_string()),
                    "the close follows: {what}"
                );
            }
            // The close stands once: no way into the calls behind it writes one again.
            let calls = elements
                .as_array()
                .and_then(|elements| elements.last())
                .expect("the calls");
            for way_in in ways_in(calls) {
                for close in closes.iter().filter_map(|close| close.as_str()) {
                    assert!(
                        !way_in.starts_with(close),
                        "a way into the calls writes the close {close:?} again: {what}"
                    );
                }
            }
            led += 1;
        }
    }
    assert!(
        led > 0,
        "the sweep meets tables whose tag takes the free text before it"
    );
}

#[test]
fn every_answer_grammar_a_table_writes_passes_the_engines_rule() {
    // An answer held to a JSON schema (`response_format`), with the prompt's thought closed or
    // open and the engine's grammar started where it does not say, after its reasoning parser or
    // at the first token: a table may write none; one it writes passes the engines' rule.
    let schema = Arc::new(json!({
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
    }));
    let mut checked = 0;
    for table in Table::ALL {
        let format = table.format();
        for reasoning_open in [false, true] {
            for start in [
                GrammarStart::Unknown,
                GrammarStart::AfterReasoning,
                GrammarStart::FirstToken,
            ] {
                if let Some(grammar) = format.answer_grammar_for(&schema, reasoning_open, start) {
                    grammar.check().unwrap_or_else(|why| {
                        panic!(
                            "{} (thought open {reasoning_open}, start {start:?}): the engines \
                             refuse the answer grammar: {why}",
                            table.name()
                        )
                    });
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 0, "no table writes an answer grammar");
}

#[test]
fn auto_tool_choice_triggers_exclude_region_closing_markers_across_all_tables() {
    fn collect_triggered_tags<'a>(
        node: &'a serde_json::Value,
        out: &mut Vec<&'a serde_json::Map<String, serde_json::Value>>,
    ) {
        match node {
            serde_json::Value::Object(map) => {
                if map.get("type").and_then(|v| v.as_str()) == Some("triggered_tags") {
                    out.push(map);
                }
                for value in map.values() {
                    collect_triggered_tags(value, out);
                }
            }
            serde_json::Value::Array(items) => {
                for item in items {
                    collect_triggered_tags(item, out);
                }
            }
            _ => {}
        }
    }

    let tools = tools();
    let mut checked = 0usize;
    for table in Table::ALL {
        let format = table.format();
        if format.call_syntax().is_none() {
            continue;
        }
        for (configuration, options, passed) in configurations() {
            if options.at_least_one {
                continue;
            }
            let Some(grammar) = format.grammar_for(&tools[passed], options) else {
                continue;
            };
            let payload = grammar.payload();
            let mut nodes = Vec::new();
            collect_triggered_tags(&payload["format"], &mut nodes);
            for node in nodes {
                assert_eq!(
                    node.get("at_least_one").and_then(|v| v.as_bool()),
                    Some(false),
                    "{} ({configuration}): auto grammar emitted forced triggered_tags: {payload}",
                    table.name()
                );
                let triggers = node
                    .get("triggers")
                    .and_then(|v| v.as_array())
                    .expect("triggered_tags.triggers array");
                let trigger_strs: Vec<&str> = triggers
                    .iter()
                    .map(|v| v.as_str().expect("string trigger"))
                    .collect();
                match table.name() {
                    "kimi_k3" => {
                        assert_eq!(
                            trigger_strs,
                            ["<|open|>tools<|sep|>"],
                            "{}: {payload}",
                            table.name()
                        );
                    }
                    "deepseek_v3" | "deepseek_v3.1" => {
                        assert_eq!(
                            trigger_strs,
                            ["<｜tool▁calls▁begin｜>"],
                            "{}: {payload}",
                            table.name()
                        );
                    }
                    "kimi_k2" | "kimi" => {
                        assert_eq!(
                            trigger_strs,
                            ["<|tool_calls_section_begin|>"],
                            "{}: {payload}",
                            table.name()
                        );
                    }
                    // Registry tables in `Table::ALL` all use explicit call/block openers rather
                    // than closing markers (`</...>`, `<|close|>...`, `◁/...▷`, `<|end|>`,
                    // `[/...]`) or whitespace-only framing rows as triggers.
                    _ => {
                        for trigger in trigger_strs {
                            assert!(
                                !trigger.trim().is_empty()
                                    && !trigger.starts_with("</")
                                    && !trigger.starts_with("<|close|>")
                                    && !matches!(trigger, "◁/think▷" | "<|end|>" | "[/THINK]"),
                                "{} ({configuration}): auto triggered_tags kept unexpected trigger {trigger:?}: {payload}",
                                table.name()
                            );
                        }
                    }
                }
                checked += 1;
            }
        }
    }
    assert!(checked > 0, "expected auto triggered_tags nodes");
}

#[test]
fn every_known_gap_names_a_table_that_reads_calls_once() {
    for (at, (table, _, why)) in KNOWN_GAPS.iter().enumerate() {
        assert!(
            table.format().call_syntax().is_some(),
            "{}: a table without calls has no tag to miss",
            table.name()
        );
        assert!(
            !KNOWN_GAPS[..at].iter().any(|(other, ..)| other == table),
            "{} is listed twice",
            table.name()
        );
        assert!(!why.is_empty(), "{}: a gap says why", table.name());
    }
}
