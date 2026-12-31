//! The grammar without `optional`, `plus`, `star` or an unlimited element before a sequence's end
//! (xgrammar added `optional`, `plus` and `star` in 0.1.33 and allowed an unlimited element before
//! a sequence's end in 0.1.34).

use super::{Bound, Grammar, Tag};

impl Grammar {
    /// The grammar without `optional`, `plus`, `star` or words after an unlimited element, which
    /// xgrammar before 0.1.34 refuses.
    #[must_use]
    pub fn in_older_vocabulary(self) -> Grammar {
        older(self, &[], true)
    }
}

fn older(grammar: Grammar, ends: &[String], tail: bool) -> Grammar {
    match grammar {
        // The older matcher cannot build a text whose excludes start with its tag's end; last
        // before that end, they are redundant.
        Grammar::AnyText { excludes } if tail && !ends.is_empty() => Grammar::AnyText {
            excludes: excludes
                .into_iter()
                .filter(|exclude| {
                    !ends
                        .iter()
                        .any(|end| !end.is_empty() && exclude.starts_with(end.as_str()))
                })
                .collect(),
        },
        Grammar::Tag(tag) => Grammar::Tag(in_tag(tag)),
        Grammar::TriggeredTags {
            triggers,
            excludes,
            tags,
            at_least_one,
            stop_after_first,
        } => Grammar::TriggeredTags {
            triggers,
            excludes,
            tags: tags.into_iter().map(in_tag).collect(),
            at_least_one,
            stop_after_first,
        },
        Grammar::TagsWithSeparator {
            tags,
            separator,
            at_least_one,
            stop_after_first,
        } => Grammar::TagsWithSeparator {
            tags: tags.into_iter().map(in_tag).collect(),
            separator,
            at_least_one,
            stop_after_first,
        },
        Grammar::Optional(content) => optional(older(*content, ends, false)),
        Grammar::Star(content) => list(older(*content, ends, false), String::new(), false, ends),
        Grammar::Plus(content) => list(older(*content, ends, false), String::new(), true, ends),
        Grammar::Or(elements) => Grammar::Or(
            elements
                .into_iter()
                .map(|element| older(element, ends, tail))
                .collect(),
        ),
        Grammar::Sequence(elements) => sequence(elements, ends, tail),
        leaf @ (Grammar::ConstString(_)
        | Grammar::AnyText { .. }
        | Grammar::Regex(_)
        | Grammar::JsonSchema { .. }
        | Grammar::Ebnf(_)
        | Grammar::Token(_)) => leaf,
    }
}

fn in_tag(tag: Tag) -> Tag {
    let ends = match &tag.end {
        Bound::Text(text) => vec![text.clone()],
        Bound::Texts(texts) => texts.clone(),
    };
    Tag {
        content: Box::new(older(*tag.content, &ends, true)),
        ..tag
    }
}

fn optional(content: Grammar) -> Grammar {
    match content {
        Grammar::TagsWithSeparator {
            tags,
            separator,
            at_least_one: true,
            stop_after_first: false,
        } => Grammar::TagsWithSeparator {
            tags,
            separator,
            at_least_one: false,
            stop_after_first: false,
        },
        content => Grammar::Or(vec![content, Grammar::ConstString(String::new())]),
    }
}

/// An item that is not a tag goes under an empty tag, which becomes the nearest tag of the item's
/// texts, whose stop strings the engines read from it, so the enclosing `ends` go into those
/// texts' excludes.
fn list(item: Grammar, separator: String, at_least_one: bool, ends: &[String]) -> Grammar {
    let tags = tags_of(&item).unwrap_or_else(|| {
        vec![Tag::bounded(
            "",
            with_ends(item, ends),
            Bound::Text(String::new()),
        )]
    });
    Grammar::TagsWithSeparator {
        tags,
        separator,
        at_least_one,
        stop_after_first: false,
    }
}

fn with_ends(grammar: Grammar, ends: &[String]) -> Grammar {
    match grammar {
        Grammar::AnyText { mut excludes } => {
            for end in ends.iter().filter(|end| !end.is_empty()) {
                if !excludes.contains(end) {
                    excludes.push(end.clone());
                }
            }
            Grammar::AnyText { excludes }
        }
        Grammar::Sequence(elements) => Grammar::Sequence(
            elements
                .into_iter()
                .map(|element| with_ends(element, ends))
                .collect(),
        ),
        Grammar::Or(elements) => Grammar::Or(
            elements
                .into_iter()
                .map(|element| with_ends(element, ends))
                .collect(),
        ),
        other => other,
    }
}

fn tags_of(grammar: &Grammar) -> Option<Vec<Tag>> {
    match grammar {
        Grammar::Tag(tag) => Some(vec![tag.clone()]),
        Grammar::Or(elements) => elements
            .iter()
            .map(|element| match element {
                Grammar::Tag(tag) => Some(tag.clone()),
                _ => None,
            })
            .collect(),
        _ => None,
    }
}

/// An unlimited element that does not end the sequence, which the older analyzer refuses, goes
/// under a tag whose end is the text after it, where that text is all constant. Words that may
/// follow such an element have no spelling there and are left out.
fn sequence(elements: Vec<Grammar>, ends: &[String], tail: bool) -> Grammar {
    let elements = without_words_after_unlimited(elements);
    let last = elements.len().saturating_sub(1);
    let mut out: Vec<Grammar> = Vec::with_capacity(elements.len());
    let mut elements = elements.into_iter().peekable();
    let mut at = 0;
    while let Some(element) = elements.next() {
        let repeat = match elements.peek() {
            Some(Grammar::Star(content)) if **content == element => Some(String::new()),
            Some(Grammar::Star(content)) => match content.as_ref() {
                Grammar::Sequence(pair) => match pair.as_slice() {
                    [Grammar::ConstString(separator), item] if *item == element => {
                        Some(separator.clone())
                    }
                    _ => None,
                },
                _ => None,
            },
            _ => None,
        };
        if let Some(separator) = repeat {
            elements.next();
            out.push(list(older(element, ends, false), separator, true, ends));
            at += 2;
            continue;
        }
        out.push(older(element, ends, tail && at == last));
        at += 1;
    }
    if let Some(at) = out[..out.len().saturating_sub(1)]
        .iter()
        .position(unlimited)
    {
        if let Some(end) = constant_text(&out[at + 1..]) {
            let before = constant_text(&out[..at]);
            let content = out.remove(at);
            let tag = |begin: String| Grammar::Tag(Tag::bounded(begin, content, Bound::Text(end)));
            return match before {
                Some(begin) if at > 0 => tag(begin),
                _ => {
                    out.truncate(at);
                    out.push(tag(String::new()));
                    one_or_all(out)
                }
            };
        }
    }
    one_or_all(out)
}

fn without_words_after_unlimited(elements: Vec<Grammar>) -> Vec<Grammar> {
    let mut kept: Vec<Grammar> = Vec::with_capacity(elements.len());
    for element in elements {
        let words = matches!(&element, Grammar::Optional(content) if matches!(**content, Grammar::AnyText { .. }));
        if !(words && kept.last().is_some_and(unlimited)) {
            kept.push(element);
        }
    }
    kept
}

fn one_or_all(mut elements: Vec<Grammar>) -> Grammar {
    match elements.len() {
        1 => elements.pop().unwrap_or(Grammar::Sequence(Vec::new())),
        _ => Grammar::Sequence(elements),
    }
}

fn constant_text(elements: &[Grammar]) -> Option<String> {
    let mut text = String::new();
    for element in elements {
        match element {
            Grammar::ConstString(value) => text.push_str(value),
            Grammar::Sequence(inner) => text.push_str(&constant_text(inner)?),
            _ => return None,
        }
    }
    Some(text)
}

/// Whether the older analyzer counts `grammar` as unlimited.
fn unlimited(grammar: &Grammar) -> bool {
    match grammar {
        Grammar::AnyText { excludes } => excludes.is_empty(),
        Grammar::TriggeredTags { .. } | Grammar::TagsWithSeparator { .. } => true,
        Grammar::Star(_) | Grammar::Plus(_) => true,
        Grammar::Optional(content) => unlimited(content),
        Grammar::Sequence(elements) => elements.last().is_some_and(unlimited),
        Grammar::Or(elements) => elements.iter().any(unlimited),
        Grammar::ConstString(_)
        | Grammar::Regex(_)
        | Grammar::JsonSchema { .. }
        | Grammar::Ebnf(_)
        | Grammar::Token(_)
        | Grammar::Tag(_) => false,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use openai_protocol::common::{Function, Tool};
    use serde_json::{json, Value};

    use super::{
        super::{GrammarStart, Options, OutputChoice, Turn},
        *,
    };
    use crate::formats::Table;

    fn tool(name: &str, parameters: Value) -> Tool {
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

    fn text(value: &str) -> Grammar {
        Grammar::ConstString(value.to_string())
    }

    fn free(excludes: &[&str]) -> Grammar {
        Grammar::AnyText {
            excludes: excludes.iter().map(|s| s.to_string()).collect(),
        }
    }

    fn tag(begin: &str, content: Grammar, end: &str) -> Tag {
        Tag::new(begin, content, end)
    }

    fn types(value: &Value, out: &mut Vec<String>) {
        match value {
            Value::Object(map) => {
                if let Some(Value::String(t)) = map.get("type") {
                    out.push(t.clone());
                }
                map.values().for_each(|v| types(v, out));
            }
            Value::Array(items) => items.iter().for_each(|v| types(v, out)),
            _ => {}
        }
    }

    fn every_registry_grammar() -> Vec<(String, Grammar)> {
        let tools = tools();
        let schema =
            Arc::new(json!({"type": "object", "properties": {"answer": {"type": "string"}}}));
        let mut all = Vec::new();
        for table in Table::ALL {
            let format = table.format();
            for (at_least_one, one_call) in
                [(true, true), (true, false), (false, false), (false, true)]
            {
                for reasoning_open in [false, true] {
                    for start in [
                        GrammarStart::Unknown,
                        GrammarStart::AfterReasoning,
                        GrammarStart::FirstToken,
                        GrammarStart::Either,
                    ] {
                        let options = Options {
                            at_least_one,
                            reasoning_open,
                            thought_closed: false,
                            one_call,
                            start,
                        };
                        for passed in [&tools[..1], &tools[1..], &tools[..]] {
                            if let Some(grammar) = format.grammar_for(passed, options) {
                                all.push((format!("{} {options:?}", table.name()), grammar));
                            }
                        }
                        if let Some(grammar) =
                            format.answer_grammar_for(&schema, reasoning_open, start)
                        {
                            all.push((
                                format!("{} answer {reasoning_open} {start:?}", table.name()),
                                grammar,
                            ));
                        }
                    }
                }
            }
            for choice in [
                OutputChoice::One,
                OutputChoice::Required,
                OutputChoice::Auto,
            ] {
                for parallel in [true, false] {
                    let turn = Turn {
                        prompt: "",
                        continued: false,
                        declared: &tools,
                        callable: &tools,
                        choice,
                        parallel,
                        answer: None,
                    };
                    if let Ok(Some(grammar)) = format.turn_grammar(&turn) {
                        all.push((
                            format!("{} turn {choice:?} {parallel}", table.name()),
                            grammar,
                        ));
                    }
                }
            }
        }
        all
    }

    #[test]
    fn every_registry_grammar_in_the_older_vocabulary_has_none_of_the_newer_nodes_and_passes_the_rule(
    ) {
        let all = every_registry_grammar();
        assert!(all.len() > 1000, "{} grammars", all.len());
        let mut rewritten = 0;
        for (name, grammar) in all {
            let older = grammar.clone().in_older_vocabulary();
            let mut found = Vec::new();
            types(&older.to_json(), &mut found);
            let newer: Vec<&String> = found
                .iter()
                .filter(|t| matches!(t.as_str(), "optional" | "plus" | "star"))
                .collect();
            assert!(newer.is_empty(), "{name}: {newer:?} left in {older:?}");
            older.check().unwrap_or_else(|why| {
                panic!("{name}: the engines refuse the older spelling: {why}")
            });
            assert_eq!(older.clone().in_older_vocabulary(), older, "{name}");
            let mut before = Vec::new();
            types(&grammar.to_json(), &mut before);
            if before
                .iter()
                .any(|t| matches!(t.as_str(), "optional" | "plus" | "star"))
            {
                rewritten += 1;
            } else {
                assert_eq!(
                    found, before,
                    "{name}: a grammar without the nodes keeps its nodes"
                );
            }
        }
        assert!(
            rewritten > 100,
            "{rewritten} grammars carried the newer nodes"
        );
    }

    #[test]
    fn an_optional_limited_content_is_a_choice_with_the_empty_text() {
        let grammar = Grammar::Sequence(vec![
            text("a"),
            Grammar::Optional(Box::new(text("b"))),
            text("c"),
        ]);
        assert_eq!(
            grammar.in_older_vocabulary(),
            Grammar::Sequence(vec![
                text("a"),
                Grammar::Or(vec![text("b"), text("")]),
                text("c"),
            ])
        );
    }

    #[test]
    fn a_repeated_tag_is_a_list_of_that_tag() {
        let item = tag("<p>", free(&["</p>", "<p>"]), "</p>");
        let grammar = Grammar::Tag(tag(
            "<call>",
            Grammar::Star(Box::new(Grammar::Tag(item))),
            "</call>",
        ));
        assert_eq!(
            grammar.in_older_vocabulary(),
            Grammar::Tag(tag(
                "<call>",
                Grammar::TagsWithSeparator {
                    tags: vec![tag("<p>", free(&["<p>"]), "</p>")],
                    separator: String::new(),
                    at_least_one: false,
                    stop_after_first: false,
                },
                "</call>",
            ))
        );
    }

    #[test]
    fn one_or_more_of_a_choice_of_tags_is_a_list_of_those_tags() {
        let a = tag("<a>", text("1"), "</a>");
        let b = tag("<b>", text("2"), "</b>");
        let grammar = Grammar::Plus(Box::new(Grammar::Or(vec![
            Grammar::Tag(a.clone()),
            Grammar::Tag(b.clone()),
        ])));
        assert_eq!(
            grammar.in_older_vocabulary(),
            Grammar::TagsWithSeparator {
                tags: vec![a, b],
                separator: String::new(),
                at_least_one: true,
                stop_after_first: false,
            }
        );
    }

    #[test]
    fn a_separated_list_between_brackets_is_a_tag_around_one_list() {
        let item = Grammar::Sequence(vec![text("{"), text("}")]);
        let grammar = Grammar::Sequence(vec![
            text("["),
            item.clone(),
            Grammar::Star(Box::new(Grammar::Sequence(vec![text(", "), item.clone()]))),
            text("]"),
        ]);
        assert_eq!(
            grammar.in_older_vocabulary(),
            Grammar::Tag(tag(
                "[",
                Grammar::TagsWithSeparator {
                    tags: vec![tag("", item, "")],
                    separator: ", ".to_string(),
                    at_least_one: true,
                    stop_after_first: false,
                },
                "]",
            ))
        );
    }

    #[test]
    fn an_optional_separated_list_is_the_list_that_may_be_empty() {
        let item = Grammar::Sequence(vec![text("k:"), text("v")]);
        let grammar = Grammar::Tag(tag(
            "{",
            Grammar::Optional(Box::new(Grammar::Sequence(vec![
                item.clone(),
                Grammar::Star(Box::new(Grammar::Sequence(vec![text(","), item.clone()]))),
            ]))),
            "}",
        ));
        assert_eq!(
            grammar.in_older_vocabulary(),
            Grammar::Tag(tag(
                "{",
                Grammar::TagsWithSeparator {
                    tags: vec![tag("", item, "")],
                    separator: ",".to_string(),
                    at_least_one: false,
                    stop_after_first: false,
                },
                "}",
            ))
        );
    }

    #[test]
    fn a_list_not_last_in_its_sequence_takes_the_text_after_it_as_a_tag_end() {
        let item = Grammar::Tag(tag("<i>", text("1"), "</i>"));
        let grammar = Grammar::Sequence(vec![
            Grammar::Regex("[a-z]+".to_string()),
            Grammar::Plus(Box::new(item.clone())),
            text("</list>"),
            text("\n"),
        ]);
        let Grammar::Tag(i) = item else {
            panic!("a tag")
        };
        assert_eq!(
            grammar.in_older_vocabulary(),
            Grammar::Sequence(vec![
                Grammar::Regex("[a-z]+".to_string()),
                Grammar::Tag(tag(
                    "",
                    Grammar::TagsWithSeparator {
                        tags: vec![i],
                        separator: String::new(),
                        at_least_one: true,
                        stop_after_first: false,
                    },
                    "</list>\n",
                )),
            ])
        );
    }

    #[test]
    fn words_after_a_list_are_left_out_and_the_list_ends_its_sequence() {
        let list = Grammar::Plus(Box::new(Grammar::Tag(tag("<i>", text("1"), "</i>"))));
        let words = Grammar::Optional(Box::new(free(&["<i>"])));
        for (with_words, without) in [
            (vec![list.clone(), words.clone()], vec![list.clone()]),
            (
                vec![list.clone(), words.clone(), text("</turn>")],
                vec![list.clone(), text("</turn>")],
            ),
        ] {
            assert_eq!(
                Grammar::Sequence(with_words).in_older_vocabulary(),
                Grammar::Sequence(without).in_older_vocabulary()
            );
        }
        assert_eq!(
            Grammar::Sequence(vec![text("a"), words.clone()]).in_older_vocabulary(),
            Grammar::Sequence(vec![text("a"), Grammar::Or(vec![free(&["<i>"]), text("")])]),
            "words after a limited element stay"
        );
        assert_eq!(
            Grammar::Sequence(vec![list.clone(), Grammar::Optional(Box::new(text("!")))])
                .in_older_vocabulary(),
            Grammar::Sequence(vec![
                list.clone().in_older_vocabulary(),
                Grammar::Or(vec![text("!"), text("")]),
            ]),
            "an optional that is not free text stays after a list"
        );
        assert_eq!(
            Grammar::Sequence(vec![list.clone(), text("a"), words]).in_older_vocabulary(),
            Grammar::Sequence(vec![
                list.in_older_vocabulary(),
                text("a"),
                Grammar::Or(vec![free(&["<i>"]), text("")]),
            ]),
            "words after a limited element stay even with an earlier list"
        );
    }

    #[test]
    fn a_wrapped_item_carries_the_enclosing_end_into_its_texts() {
        let item = Grammar::Sequence(vec![
            text("<k>"),
            free(&["</k>"]),
            text("</k>"),
            Grammar::Tag(tag("<v>", free(&["</v>"]), "</v>")),
        ]);
        let grammar = Grammar::Tag(tag("<call>", Grammar::Star(Box::new(item)), "</call>"));
        let Grammar::Tag(older) = grammar.in_older_vocabulary() else {
            panic!("a tag")
        };
        let Grammar::TagsWithSeparator { tags, .. } = *older.content else {
            panic!("a list")
        };
        assert_eq!(
            *tags[0].content,
            Grammar::Sequence(vec![
                text("<k>"),
                free(&["</k>", "</call>"]),
                text("</k>"),
                Grammar::Tag(tag("<v>", free(&[]), "</v>")),
            ])
        );
    }

    #[test]
    fn a_text_last_before_its_tag_end_drops_the_excludes_the_end_makes_redundant() {
        let thought = Grammar::Tag(tag(
            "<think>",
            free(&["<think>", "</think>", "</think>more", "<tool>"]),
            "</think>",
        ));
        assert_eq!(
            thought.in_older_vocabulary(),
            Grammar::Tag(tag("<think>", free(&["<think>", "<tool>"]), "</think>"))
        );
        let value = Grammar::Tag(tag(
            "<p>",
            Grammar::Sequence(vec![free(&["</p>", "<p>"]), text(")")]),
            "</p>",
        ));
        assert_eq!(value.clone().in_older_vocabulary(), value);
        let prefix = Grammar::Tag(tag("<p>", free(&["</p"]), "</p>\n"));
        assert_eq!(prefix.clone().in_older_vocabulary(), prefix);
    }

    #[test]
    fn tokens_triggers_and_leaves_are_left_as_derived() {
        let grammar = Grammar::TriggeredTags {
            triggers: vec!["<t>".to_string()],
            excludes: vec!["<x>".to_string()],
            tags: vec![tag(
                "<t>",
                Grammar::Sequence(vec![
                    Grammar::Token("<|x|>".to_string()),
                    Grammar::JsonSchema {
                        schema: Arc::new(json!({"type": "object"})),
                        style: None,
                        excludes: vec!["</t>".to_string()],
                        whitespace: crate::Whitespace::Free,
                    },
                    Grammar::Ebnf("root ::= \"a\"".to_string()),
                ]),
                "</t>",
            )],
            at_least_one: true,
            stop_after_first: true,
        };
        assert_eq!(grammar.clone().in_older_vocabulary(), grammar);
    }
}
