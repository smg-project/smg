//! Sarashina: the calls of a turn are one Python list of dict literals,
//! `[{'name': 'NAME', 'arguments': {…}}, …]`, or the output is content. The model writes its
//! call marker, `<|tool_calls|>`, before the list; the decoder usually leaves the token out, so
//! the list alone is the common form. The table has one state, an arguments state the output
//! starts in, and the dicts' assembler (`pythonic::dicts`) decides at the first byte that is
//! not whitespace and reads the marker wherever the prose writes it.

use crate::format::{CallSyntax, Emits, Format};

/// The Sarashina table.
pub fn sarashina() -> Format {
    Format::new("sarashina")
        .state("calls", Emits::Arguments)
        .calls(CallSyntax::PythonDicts(Some("<|tool_calls|>")))
}

#[cfg(test)]
mod tests {
    use serde_json::{json, Value};

    use super::*;
    use crate::{
        engine::Engine,
        event::{Event, Events, MalformedReason},
        input::{EngineFinish, Input},
        json::PartialJson,
        parser::Parser,
        Declared,
    };

    /// What the output leaves as, fed in `pieces`: the text a chat surface shows (content and
    /// malformed text) and the calls, the name and the arguments' text of each, their indexes
    /// counted from zero with no gap.
    fn written(pieces: &[&str]) -> (String, Vec<(String, String)>) {
        let mut parser = Engine::new(sarashina(), Declared::default());
        let mut out = Events::new();
        parser
            .feed(
                Input::Prompt {
                    token_ids: &[],
                    text: "",
                },
                &mut out,
            )
            .expect("prompt");
        for piece in pieces {
            parser
                .feed(
                    Input::Delta {
                        token_ids: &[],
                        text: piece,
                        spans: &[],
                    },
                    &mut out,
                )
                .expect("delta");
        }
        parser
            .feed(
                Input::End {
                    finish: EngineFinish::Stop,
                },
                &mut out,
            )
            .expect("end");
        let mut text = String::new();
        let mut calls: Vec<(String, String)> = Vec::new();
        for event in out.into_owned().drain() {
            match event {
                Event::Content(shown) | Event::Malformed { text: shown, .. } => {
                    text.push_str(&shown.text);
                }
                Event::ToolCallStart { index, name, .. } => {
                    assert_eq!(index as usize, calls.len(), "{pieces:?}");
                    calls.push((name, String::new()));
                }
                Event::ToolCallArguments { json, .. } => {
                    calls.last_mut().expect("a call").1.push_str(&json);
                }
                _ => {}
            }
        }
        (text, calls)
    }

    /// [`written`], the calls as `[name, arguments]` each, the arguments read as JSON.
    fn read(pieces: &[&str]) -> (String, Value) {
        let (text, calls) = written(pieces);
        let calls = calls
            .into_iter()
            .map(|(name, arguments)| {
                let arguments: Value = serde_json::from_str(&arguments).expect("JSON arguments");
                json!([name, arguments])
            })
            .collect();
        (text, calls)
    }

    /// Every row reads as it says in the pieces given, as one piece and by the character.
    fn reads(rows: &[(&str, &[&str], &str, Value)]) {
        for (row, pieces, text, calls) in rows {
            let whole = pieces.concat();
            let by_the_character: Vec<String> = whole.chars().map(String::from).collect();
            let by_the_character: Vec<&str> = by_the_character.iter().map(String::as_str).collect();
            for cut in [pieces, &[whole.as_str()][..], &by_the_character[..]] {
                assert_eq!(read(cut), ((*text).to_string(), calls.clone()), "{row}");
            }
        }
    }

    /// The fourteen cases of the gateway's older `sarashina` parser, one row each in its order
    /// (its marker test is the two rows after the list that is no call). One row shows other
    /// text than that parser did: of a list the output's end cut, the `[` is the template's
    /// wrapping.
    #[test]
    fn the_older_parsers_cases_read_the_same() {
        reads(&[
            (
                "the marker",
                &["<|tool_calls|>[{'name': 'get_weather', 'arguments': {'city': 'Tokyo'}}]"],
                "",
                json!([["get_weather", {"city": "Tokyo"}]]),
            ),
            (
                "the list alone",
                &["[{'name': 'get_weather', 'arguments': {'city': 'Tokyo'}}]"],
                "",
                json!([["get_weather", {"city": "Tokyo"}]]),
            ),
            (
                "text before the marker",
                &["Let me check.<|tool_calls|>[{'name': 'ping', 'arguments': {}}]"],
                "Let me check.",
                json!([["ping", {}]]),
            ),
            (
                "several calls",
                &["[{'name': 'search', 'arguments': {'q': 'rust'}}, \
                   {'name': 'get_weather', 'arguments': {'city': 'Paris'}}]"],
                "",
                json!([["search", {"q": "rust"}], ["get_weather", {"city": "Paris"}]]),
            ),
            (
                "nested arguments",
                &["[{'name': 'process', 'arguments': {'config': {'nested': {'values': [1, 2, 3]}}}}]"],
                "",
                json!([["process", {"config": {"nested": {"values": [1, 2, 3]}}}]]),
            ),
            (
                "the words of Python",
                &["[{'name': 'flags', 'arguments': {'a': True, 'b': False, 'c': None}}]"],
                "",
                json!([["flags", {"a": true, "b": false, "c": null}]]),
            ),
            (
                "an apostrophe in a value",
                &["[{'name': 'say', 'arguments': {'text': 'it\\'s [done]'}}]"],
                "",
                json!([["say", {"text": "it's [done]"}]]),
            ),
            (
                "plain text",
                &["The weather in Tokyo is sunny."],
                "The weather in Tokyo is sunny.",
                json!([]),
            ),
            (
                "a list that is no call",
                &["[1, 2, 3]"],
                "[1, 2, 3]",
                json!([]),
            ),
            (
                "the marker before a list of no call",
                &["<|tool_calls|>[]"],
                "[]",
                json!([]),
            ),
            (
                "the marker of another family",
                &["[TOOL_CALLS]"],
                "[TOOL_CALLS]",
                json!([]),
            ),
            (
                "the list in pieces",
                &[
                    "[{'name': 'get_",
                    "weather', 'arguments': {'city': 'To",
                    "kyo'}}]",
                ],
                "",
                json!([["get_weather", {"city": "Tokyo"}]]),
            ),
            (
                "the marker in pieces",
                &[
                    "Sure.",
                    "<|tool_ca",
                    "lls|>[{'name': 'ping', 'arg",
                    "uments': {}}]",
                ],
                "Sure.",
                json!([["ping", {}]]),
            ),
            (
                "whitespace between the bracket and the dict, in pieces",
                &["[ ", "  {'name': 'ping', 'arguments': {}}]"],
                "",
                json!([["ping", {}]]),
            ),
            (
                "a list the end cut behind the marker",
                &["before <|tool_calls|>[{'name': 'x'"],
                "before {'name': 'x'",
                json!([]),
            ),
        ]);
    }

    /// The arguments leave as the dict wrote them, cut from the literal as JSON: a JSON value
    /// written again rounds an integer past 64 bits.
    #[test]
    fn an_integer_past_64_bits_leaves_with_every_digit() {
        let (text, calls) =
            written(&["[{'name': 'ping', 'arguments': {'n': 18446744073709551617}}]"]);
        assert_eq!(text, "");
        assert!(
            matches!(&calls[..], [(name, arguments)]
                if name == "ping" && arguments.contains("18446744073709551617")),
            "{calls:?}"
        );
    }

    /// The arguments nest as deep as the crate's JSON reader lets a call's arguments nest, their
    /// own object the first container, as on every other table: the dict around them takes none
    /// of those levels. One container deeper, the dict is no call and leaves as text.
    #[test]
    fn the_arguments_nest_to_the_json_readers_bound_counted_from_their_own_object() {
        let deepest = PartialJson::DEFAULT_MAX_DEPTH;
        let dict = |lists: usize| {
            format!(
                "{{'name': 'ping', 'arguments': {{'n': {}{}}}}}",
                "[".repeat(lists),
                "]".repeat(lists)
            )
        };
        let nested = |lists: usize| (1..lists).fold(json!([]), |inner, _| json!([inner]));
        let (at, past) = (dict(deepest - 1), dict(deepest));
        reads(&[
            (
                "the arguments object and the lists inside it fill the bound",
                &[at.as_str()],
                "",
                json!([["ping", {"n": nested(deepest - 1)}]]),
            ),
            (
                "one list more and the dict is no call",
                &[past.as_str()],
                past.as_str(),
                json!([]),
            ),
        ]);
    }

    /// A dict that is no call says why by its reason, and leaves whole as one malformed text
    /// either way. One that names its call and whose arguments nest past the bound was refused
    /// for its arguments, the reason every table gives arguments that did not parse; a dict with
    /// no name is a call without a name, its arguments as deep or not, and so is a dict that is
    /// no literal.
    #[test]
    fn a_dict_that_is_no_call_says_why_by_its_reason() {
        let lists = PartialJson::DEFAULT_MAX_DEPTH;
        let deep = format!("{}{}", "[".repeat(lists), "]".repeat(lists));
        let rows = [
            (
                format!("{{'name': 'ping', 'arguments': {{'n': {deep}}}}}"),
                MalformedReason::InvalidArguments,
            ),
            (
                format!("{{'arguments': {{'n': {deep}}}}}"),
                MalformedReason::CallWithoutName,
            ),
            (
                "{'arguments': {'n': 1}}".to_string(),
                MalformedReason::CallWithoutName,
            ),
            (
                "{'name': 'ping', 'arguments': {'n': ping}}".to_string(),
                MalformedReason::CallWithoutName,
            ),
        ];
        let read: Vec<_> = rows
            .iter()
            .map(|(dict, _)| {
                let mut parser = Engine::new(sarashina(), Declared::default());
                let mut out = Events::new();
                let inputs = [
                    Input::Prompt {
                        token_ids: &[],
                        text: "",
                    },
                    Input::Delta {
                        token_ids: &[],
                        text: dict,
                        spans: &[],
                    },
                    Input::End {
                        finish: EngineFinish::Stop,
                    },
                ];
                for input in inputs {
                    parser.feed(input, &mut out).expect("input");
                }
                out.into_owned()
                    .drain()
                    .into_iter()
                    .filter_map(|event| match event {
                        Event::Malformed { text, why } => Some((text.text.to_string(), why)),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        let expected: Vec<_> = rows
            .iter()
            .map(|(dict, why)| vec![(dict.clone(), *why)])
            .collect();
        assert_eq!(read, expected);
    }

    /// What the reader decides beyond those cases, one row each.
    #[test]
    fn a_dict_alone_text_around_the_calls_and_a_dict_of_no_call_read_as_the_reader_says() {
        reads(&[
            (
                "a dict alone is one call",
                &["{'name': 'ping', 'arguments': {'n': 1}}"],
                "",
                json!([["ping", {"n": 1}]]),
            ),
            (
                "a call with no arguments has the empty object",
                &["[{'name': 'ping'}]"],
                "",
                json!([["ping", {}]]),
            ),
            (
                "the members are named as a JSON call names them, the first of each",
                &["[{'tool_name': 'ping', 'parameters': {'n': 1}}, \
                   {'name': 'pong', 'args': {'n': 2}, 'arguments': {'n': 3}}]"],
                "",
                json!([["ping", {"n": 1}], ["pong", {"n": 2}]]),
            ),
            (
                "of a member written twice the first is read",
                &["[{'name': 'ping', 'name': 'pong', 'arguments': {'n': 1}, 'arguments': {'n': 2}}]"],
                "",
                json!([["ping", {"n": 1}]]),
            ),
            (
                "JSON in a dict reads whole, a nested value and a bracket inside a string",
                &[r#"[{'name': 'ping', 'arguments': {"at": {"city": "Par}is"}, "tags": ["a)", "{"], "on": true, "no": null}}]"#],
                "",
                json!([["ping", {"at": {"city": "Par}is"}, "tags": ["a)", "{"], "on": true, "no": null}]]),
            ),
            (
                "a dict that names no call is text and spends no index",
                &["[{'name': 'a', 'arguments': {}}, {'title': 'x'}, {'name': 'b', 'arguments': {}}]"],
                "{'title': 'x'}",
                json!([["a", {}], ["b", {}]]),
            ),
            (
                "text after the list is the prose of the model",
                &["[{'name': 'a', 'arguments': {}}] and so on"],
                " and so on",
                json!([["a", {}]]),
            ),
            (
                "whitespace after the list is wrapping",
                &["[{'name': 'a', 'arguments': {}}]\n"],
                "",
                json!([["a", {}]]),
            ),
            (
                "text where a dict should stand ends the calls",
                &["[{'name': 'a', 'arguments': {}}, oops {'name': 'b'}]"],
                ", oops {'name': 'b'}]",
                json!([["a", {}]]),
            ),
            (
                "a list the end cut after a dict says what it held",
                &["[{'name': 'a', 'arguments': {}},"],
                ",",
                json!([["a", {}]]),
            ),
            (
                "whitespace alone before the marker is wrapping",
                &["\n<|tool_calls|>[{'name': 'a', 'arguments': {}}]"],
                "",
                json!([["a", {}]]),
            ),
            (
                "the marker is read once",
                &["<|tool_calls|>no <|tool_calls|>[{'name': 'a', 'arguments': {}}]"],
                "no <|tool_calls|>[{'name': 'a', 'arguments': {}}]",
                json!([]),
            ),
            (
                "a list inside prose is content",
                &["See [{'name': 'a', 'arguments': {}}]"],
                "See [{'name': 'a', 'arguments': {}}]",
                json!([]),
            ),
            (
                "a marker the end cut is content",
                &["Hello <|tool_ca"],
                "Hello <|tool_ca",
                json!([]),
            ),
            (
                "a string holds brackets and the other quote",
                &["[{'name': 'say', 'arguments': {'text': \"}] it's\"}}]"],
                "",
                json!([["say", {"text": "}] it's"}]]),
            ),
        ]);
    }

    /// A value the grammar writes as JSON is read as JSON has it. In a double-quoted string that
    /// is a JSON string, a character past the basic plane written as two escapes is that one
    /// character and an escaped slash is the slash: in arguments written whole as JSON and in
    /// one value among Python's. A single-quoted string is Python's own, where the two escapes
    /// are the one character too and an escaped slash keeps its backslash, as it does in a
    /// double-quoted string that is no JSON string (it holds an escape Python alone has).
    #[test]
    fn a_json_written_value_is_read_as_json_has_it() {
        let b = '\\';
        let pair = format!("{b}ud83d{b}ude00");
        let one = char::from_u32(0x1f600).expect("a character").to_string();
        for (row, arguments, key, value) in [
            (
                "a pair in arguments written whole as JSON",
                format!(r#"{{"s":"{pair}"}}"#),
                "s",
                one.clone(),
            ),
            (
                "an escaped slash in one value among those of Python",
                format!(r#"{{'n': 1, 'q': "a{b}/b"}}"#),
                "q",
                "a/b".to_string(),
            ),
            (
                "a pair in single quotes",
                format!("{{'s': '{pair}'}}"),
                "s",
                one.clone(),
            ),
            (
                "an escaped slash in single quotes",
                format!("{{'q': 'a{b}/b'}}"),
                "q",
                format!("a{b}/b"),
            ),
            (
                "an escaped slash beside an escape Python alone has",
                format!(r#"{{'q': "{b}x41{b}/"}}"#),
                "q",
                format!("A{b}/"),
            ),
        ] {
            let call = format!("[{{'name': 'now', 'arguments': {arguments}}}]");
            let (text, calls) = written(&[call.as_str()]);
            assert_eq!(text, "", "{row}");
            assert!(
                matches!(&calls[..], [(name, json)] if name == "now"
                    && serde_json::from_str::<Value>(json)
                        .is_ok_and(|read| read[key] == value.as_str())),
                "{row}: {calls:?}"
            );
        }
        // The JSON string leaves in the bytes it came in: the pair is still two escapes.
        let call = format!(r#"[{{'name': 'now', 'arguments': {{"s":"{pair}"}}}}]"#);
        let (_, calls) = written(&[call.as_str()]);
        assert!(
            matches!(&calls[..], [(_, json)] if json.contains(&pair)),
            "{calls:?}"
        );
    }
}
