use serde_json::{json, Map, Value};

use super::*;
use crate::shape::{intern, Pattern};

const OPENER: &str = "<|head|>assistant";
const THINK: &str = "<|via|>notes<|body|>";
const REPLY: &str = "<|via|>reply<|body|>";
const HEADER: &str = "<|via|>tool<|body|>";

/// A neutral table with addressed calls and distinct thought, answer and argument states.
fn table(next_key_closes: bool) -> Format {
    table_stopping_at(next_key_closes, &["<|done|>", "<eos>"])
}

/// [`table`] with `stops` the tokens the engine stops on.
fn table_stopping_at(next_key_closes: bool, stops: &[&str]) -> Format {
    let thought_closes = [
        "<|stop|><|head|>assistant",
        "<|halt|><|head|>assistant",
        OPENER,
    ];
    let mut format = Format::new("neutral")
        .terminal(THINK, THINK)
        .terminal("<|stop|><|head|>assistant", "<|stop|><|head|>assistant")
        .terminal("<|halt|><|head|>assistant", "<|halt|><|head|>assistant")
        .terminal(OPENER, OPENER)
        .terminal(REPLY, REPLY)
        .terminal("<|done|>", "<|done|>")
        .terminal("<|stop|>", "<|stop|>")
        .terminal("<eos>", "<eos>")
        .terminal(" to=", " to=")
        .state("outside", Emits::Content)
        .state("thinking", Emits::Reasoning)
        .state("content", Emits::Content)
        .state("tool_calls", Emits::Arguments)
        .transition("outside", THINK, "thinking");
    for close in thought_closes {
        format = format.transition("thinking", close, "outside");
    }
    format
        .transition("outside", REPLY, "content")
        .transition("content", "<|done|>", "outside")
        .transition("content", "<|stop|>", "outside")
        .transition("content", "<eos>", "outside")
        .transition("outside", " to=", "tool_calls")
        .transition("tool_calls", "<|stop|><|head|>assistant", "outside")
        .transition("tool_calls", "<eos>", "outside")
        .transition("content", "<|stop|><|head|>assistant", "outside")
        .calls(CallSyntax::Shaped(intern(shape(next_key_closes))))
        .closes_at_stop("tool_calls")
        .framing("outside")
        .turn_anchor(OPENER)
        .stop_tokens(stops.iter().copied())
}

fn lit(text: &str) -> Atom {
    Atom::Lit(text.into())
}

/// An addressed call with raw tagged parameters.
fn shape(next_key_closes: bool) -> CallShape {
    let run = |class: Class, min: u16, greedy: bool, slot: Slot| Atom::Run {
        class,
        min,
        max: None,
        greedy,
        capture: Some(slot),
    };
    let name = Class::new([('\t', '\r'), (' ', ' '), ('<', '<')], true);
    let mut ends = vec![End {
        consume: Pattern([lit("\n</arg>")].into()),
        ahead: Pattern::default(),
    }];
    if next_key_closes {
        ends.push(End {
            consume: Pattern([lit("\n")].into()),
            ahead: Pattern([lit("<arg name=\"")].into()),
        });
    }
    CallShape {
        header: Pattern([run(name, 1, true, Slot::Name), lit(HEADER)].into()),
        name: NameSource::Header,
        arguments: Arguments::Params {
            tag: Pattern(
                [
                    lit("<arg name=\""),
                    run(Class::new([('"', '"')], true), 1, true, Slot::Key),
                    lit("\">\n"),
                    run(Class::any(), 0, false, Slot::Value),
                ]
                .into(),
            ),
            ends: ends.into(),
            values: ValueParser::Text { strip: false },
        },
        trailer: Pattern::default(),
        word: Class::new([('0', '9'), ('A', 'Z'), ('_', '_'), ('a', 'z')], false),
        hold_cap: 8192,
    }
}

fn spelling() -> OutputSpelling {
    table(true).output_spelling().unwrap()
}

fn tool(name: &str, parameters: Value) -> Tool {
    serde_json::from_value(json!({"type": "function", "function": {
        "name": name, "parameters": parameters
    }}))
    .unwrap()
}

fn weather() -> Tool {
    tool(
        "get_weather",
        json!({"type": "object", "properties": {
            "city": {"type": "string"},
            "days": {"type": "integer"},
            "unit": {"type": "string", "enum": ["c", "f"]}
        }, "required": ["city"]}),
    )
}

fn output<'a>(
    position: OutputPosition,
    tools: &'a [Tool],
    choice: OutputChoice,
    answer: Option<OutputAnswer<'a>>,
) -> Output<'a> {
    Output {
        position,
        declared: tools,
        callable: tools,
        choice,
        parallel: true,
        answer,
    }
}

fn json_of(grammar: Option<Grammar>) -> Value {
    grammar.expect("a grammar").to_json()
}

#[test]
fn the_rows_give_every_text_of_the_output() {
    let spelling = spelling();
    let thought = spelling.thought.as_ref().unwrap();
    assert_eq!(thought.open, THINK);
    assert_eq!(
        thought.ends,
        [
            "<|stop|><|head|>assistant",
            "<|halt|><|head|>assistant",
            OPENER
        ]
    );
    assert_eq!(thought.first, "[^<]");
    let answer = spelling.answer.as_ref().unwrap();
    assert_eq!(answer.open, REPLY);
    assert_eq!(answer.closes, ["<|done|>", "<|stop|>"]);
    assert_eq!(answer.end.as_deref(), Some("<|done|>"));
    assert_eq!(spelling.call_lead, " to=");
    assert_eq!(spelling.separator, "<|stop|><|head|>assistant");
    assert_eq!(spelling.call_end, "<eos>");
    assert_eq!(spelling.call_terminators, ["<|stop|>", "<eos>"]);
    assert_eq!(spelling.stops, ["<|done|>", "<eos>"]);
}

#[test]
fn a_table_whose_calls_are_not_addressed_has_no_output_spelling() {
    assert!(crate::formats::qwen3(CallSyntax::Json)
        .output_spelling()
        .is_err());
    assert_eq!(
        table_stopping_at(true, &["<|done|>"])
            .output_spelling()
            .unwrap_err(),
        "no row out of a call is on a stop token"
    );
    let mut stripped = shape(true);
    if let Arguments::Params { values, .. } = &mut stripped.arguments {
        *values = ValueParser::Text { strip: true };
    }
    let mut trailed = shape(true);
    trailed.trailer = Pattern([lit("</call>")].into());
    for other in [stripped, trailed] {
        let format = table(true).calls(CallSyntax::Shaped(intern(other)));
        assert!(format.output_spelling().is_err());
    }
}

#[test]
fn tools_the_call_cannot_carry_are_refused() {
    let spelling = spelling();
    assert!(spelling.check_tools(&[weather()]).is_ok());
    for (name, parameters) in [
        ("two words", json!({"type": "object"})),
        ("a<b", json!({"type": "object"})),
        ("x</arg>", json!({"type": "object"})),
        ("f", json!({"type": "string"})),
        ("f", json!({"type": "object", "required": ["missing"]})),
        ("f", json!({"type": "object", "properties": {"a\"b": {}}})),
        (
            "f",
            json!({"type": "object", "properties": {"e": {"enum": []}}}),
        ),
        (
            "f",
            json!({"type": "object", "properties": {"e": {"enum": ["x<eos>"]}}}),
        ),
    ] {
        assert!(
            spelling
                .check_tools(&[tool(name, parameters.clone())])
                .is_err(),
            "{name} {parameters}"
        );
    }
    let wide: Map<String, Value> = (0..=OutputSpelling::MAX_TOOL_PARAMETERS)
        .map(|i| (format!("p{i}"), json!({"type": "string"})))
        .collect();
    let wide = tool("wide", json!({"type": "object", "properties": wide}));
    assert!(OutputSpelling::check_parameter_counts(&[weather()]).is_ok());
    assert!(OutputSpelling::check_parameter_counts(&[wide]).is_err());
}

#[test]
fn names_a_call_cannot_carry_are_refused_for_any_tool() {
    let spelling = spelling();
    let unsupported = json!({"properties": {"mode": {"enum": []}}, "required": ["other"]});
    assert!(spelling.check_names(&[tool("f", unsupported)]).is_ok());
    let object = json!({"type": "object", "properties": {"city": {"type": "string"}}});
    let error = spelling
        .check_names(&[tool("has space", object)])
        .unwrap_err();
    assert!(error.contains("cannot be read back"), "{error}");
    let parameters = json!({"type": "object", "properties": {"say \"hi\"": {}}});
    let error = spelling.check_names(&[tool("f", parameters)]).unwrap_err();
    assert!(error.contains("parameter name"), "{error}");
}

#[test]
fn the_prompt_says_where_the_output_starts() {
    let format = table(true);
    let at = |prompt: &str, continued: bool| format.output_position(prompt, continued);
    let user = "<|head|>user<|body|>hi<|stop|>";
    let closed = format!("{user}{OPENER}{THINK}Plan.<|stop|><|head|>assistant");
    let cases = [
        (format!("{user}{OPENER}"), false, OutputPosition::Start),
        (
            format!("{user}{OPENER}{THINK}Let me"),
            true,
            OutputPosition::InThought,
        ),
        (closed, true, OutputPosition::AfterThought),
        (
            format!("{user}{OPENER}{REPLY}The answer"),
            true,
            OutputPosition::InAnswer,
        ),
        (
            format!("{user}{OPENER} to=f{HEADER}"),
            true,
            OutputPosition::InCall,
        ),
        (
            format!("{user}{OPENER}Hello"),
            true,
            OutputPosition::Elsewhere,
        ),
    ];
    for (prompt, continued, expected) in cases {
        assert_eq!(at(&prompt, continued), expected, "{prompt}");
    }
}

#[test]
fn an_output_grammar_without_tools_is_the_thought_then_an_answer() {
    let spelling = spelling();
    let at = |position, choice, answer| spelling.grammar(&output(position, &[], choice, answer));
    let grammar = json_of(at(OutputPosition::Start, OutputChoice::Auto, None));
    assert_eq!(grammar["elements"][0]["begin"], THINK);
    assert_eq!(
        grammar["elements"][0]["content"]["elements"][0]["pattern"],
        "[^<]"
    );
    assert_eq!(grammar["elements"][1]["elements"][0]["value"], REPLY);
    assert_eq!(
        grammar["elements"][1]["elements"][1]["excludes"],
        json!(["<|done|>", "<|stop|>"])
    );
    assert_eq!(grammar["elements"][1]["elements"][2]["type"], "optional");

    let inside = json_of(at(OutputPosition::InThought, OutputChoice::Auto, None));
    assert_eq!(inside["elements"][0]["begin"], "");
    assert_eq!(inside["elements"][0]["content"]["type"], "any_text");
    let after = json_of(at(OutputPosition::AfterThought, OutputChoice::Auto, None));
    assert_eq!(after, grammar["elements"][1]);

    let rest = json_of(at(OutputPosition::InAnswer, OutputChoice::Required, None));
    assert_eq!(
        rest["elements"][0]["excludes"],
        json!(["<|done|>", "<|stop|>"])
    );
    let schema = json!({"type": "object"});
    assert!(at(
        OutputPosition::InAnswer,
        OutputChoice::Auto,
        Some(OutputAnswer::Json(&schema))
    )
    .is_none());
    assert!(at(OutputPosition::Elsewhere, OutputChoice::Auto, None).is_none());
    assert!(at(OutputPosition::Start, OutputChoice::Required, None).is_none());
}

#[test]
fn an_answer_format_is_the_answers_body() {
    let spelling = spelling();
    let schema = json!({"type": "object", "properties": {"a": {"type": "string"}}});
    let body = |answer: OutputAnswer<'_>| {
        json_of(spelling.grammar(&output(
            OutputPosition::Start,
            &[],
            OutputChoice::Auto,
            Some(answer),
        )))["elements"][1]["elements"][1]
            .clone()
    };
    // A JSON answer is the schema's JSON alone.
    assert_eq!(
        body(OutputAnswer::Json(&schema)),
        json!({"type": "json_schema", "json_schema": schema})
    );
    assert_eq!(
        body(OutputAnswer::Regex("(yes|no)")),
        json!({"type": "regex", "pattern": "(yes|no)"})
    );
    assert_eq!(
        body(OutputAnswer::Ebnf("root ::= \"y\"")),
        json!({"type": "grammar", "grammar": "root ::= \"y\""})
    );
    assert!(OutputAnswer::Ebnf("root ::= x").composes());
    assert!(!OutputAnswer::Ebnf("start: \"y\"").composes());
}

#[test]
fn the_choice_shapes_the_output() {
    let spelling = spelling();
    let tools = [weather(), tool("get_time", json!({"type": "object"}))];
    let output = |choice: OutputChoice, parallel: bool| {
        let mut asked = output(OutputPosition::Start, &tools, choice, None);
        asked.parallel = parallel;
        json_of(spelling.grammar(&asked))["elements"][1].clone()
    };
    let auto = output(OutputChoice::Auto, true);
    assert_eq!(auto["type"], "or");
    let calls = &auto["elements"][0]["elements"];
    assert_eq!(calls[0]["elements"].as_array().unwrap().len(), 3);
    assert_eq!(
        calls[0]["elements"][0]["elements"][0]["value"],
        format!(" to=get_weather{HEADER}")
    );
    assert_eq!(calls[1]["type"], "star");
    let end = json!({"type": "optional", "content": {"type": "const_string", "value": "<eos>"}});
    assert_eq!(calls[2], end);
    assert_eq!(auto["elements"][1]["elements"][0]["value"], REPLY);
    let required = output(OutputChoice::Required, true);
    assert_eq!(required["type"], "sequence");
    assert_eq!(
        required["elements"][0]["elements"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    for single in [
        output(OutputChoice::One, true),
        output(OutputChoice::Required, false),
    ] {
        let elements = single["elements"].as_array().unwrap();
        assert_eq!(elements.len(), 2);
        assert_eq!(elements[1], end);
    }
}

#[test]
fn inside_a_call_its_rest_is_free_and_later_calls_are_held() {
    let spelling = spelling();
    let tools = [weather(), tool("get_time", json!({"type": "object"}))];
    let rest = |choice: OutputChoice, parallel: bool| {
        let mut asked = output(OutputPosition::InCall, &tools, choice, None);
        asked.parallel = parallel;
        json_of(spelling.grammar(&asked))
    };
    let free = json!({"type": "any_text", "excludes": ["<|stop|><|head|>assistant"]});
    let end = json!({"type": "optional", "content": {"type": "const_string", "value": "<eos>"}});
    let auto = rest(OutputChoice::Auto, true);
    let elements = auto["elements"].as_array().unwrap();
    assert_eq!(elements.len(), 3);
    assert_eq!(elements[0], free);
    assert_eq!(elements[1]["type"], "star");
    assert_eq!(elements[2], end);
    for single in [
        rest(OutputChoice::One, true),
        rest(OutputChoice::Required, false),
    ] {
        assert_eq!(single, json!({"type": "sequence", "elements": [free, end]}));
    }
    assert_eq!(
        json_of(spelling.grammar(&output(
            OutputPosition::InCall,
            &[],
            OutputChoice::Auto,
            None
        ))),
        json!({"type": "sequence", "elements": [free, end]})
    );
}

#[test]
fn auto_calls_include_one_undeclared_name_grammar() {
    let tools = [weather(), tool("get_time", json!({"type": "object"}))];
    let grammar = json_of(spelling().grammar(&output(
        OutputPosition::Start,
        &tools,
        OutputChoice::Auto,
        None,
    )));
    let calls = &grammar["elements"][1]["elements"][0]["elements"][0]["elements"];
    assert_eq!(calls.as_array().unwrap().len(), tools.len() + 1);
    assert_eq!(
        calls[tools.len()]["elements"][0]["elements"][1]["type"],
        "grammar"
    );
}

/// A declared name of 100,000 characters spells its grammar of other names on a thread of
/// 256 KiB: writing the rules and dropping the trie take the same stack for a name of any length.
#[test]
fn a_long_name_spells_its_other_names_on_a_small_stack() {
    const LENGTH: usize = 100_000;
    let name = "a".repeat(LENGTH);
    let text = std::thread::Builder::new()
        .stack_size(256 << 10)
        .spawn(move || other_names(&[name.as_str()], ">"))
        .unwrap()
        .join()
        .unwrap();
    // `root`, `t`, and one rule a node of the trie: its root and one a character.
    assert_eq!(text.lines().count(), LENGTH + 3);
}

/// Names given out of order, one a prefix of the others, one twice and one with a character the
/// class escapes, spell the rules of their sorted trie: a node, then the nodes under it, child by
/// child.
#[test]
fn names_out_of_order_spell_the_rules_of_their_sorted_trie() {
    assert_eq!(
        other_names(&["ab", "a-c", "a", "ab"], ">"),
        [
            "root ::= n0",
            r#"t ::= [^\f\n\r\t\v\u0020\u00a0<]* ">""#,
            r#"n0 ::= [^\f\n\r\t\v\u0020\u00a0<a] t | "a" n1"#,
            r#"n1 ::= [^\f\n\r\t\v\u0020\u00a0<\U0000002db] t | "-" n2 | "b" n4"#,
            r#"n2 ::= [^\f\n\r\t\v\u0020\u00a0<c] t | "c" n3 | ">""#,
            r"n3 ::= [^\f\n\r\t\v\u0020\u00a0<] t",
            r"n4 ::= [^\f\n\r\t\v\u0020\u00a0<] t",
        ]
        .join("\n")
    );
}

fn begins(grammar: &Value, out: &mut Vec<String>) {
    match grammar {
        Value::Object(map) => {
            if map.get("type") == Some(&json!("tag")) {
                out.push(map["begin"].as_str().unwrap().to_string());
            }
            for value in map.values() {
                begins(value, out);
            }
        }
        Value::Array(values) => values.iter().for_each(|value| begins(value, out)),
        _ => {}
    }
}

#[test]
fn arguments_take_the_schemas_order_or_the_names() {
    let spelling = spelling();
    let schema = json!({"type": "object", "properties": {
        "zeta": {"type": "string"}, "alpha": {"type": "integer"}
    }, "required": ["zeta"]});
    let arguments = spelling.arguments(&schema).to_json();
    let lists = arguments["elements"][2]["elements"].as_array().unwrap();
    assert_eq!(lists.len(), 2);
    let mut first = Vec::new();
    begins(&lists[0], &mut first);
    let mut second = Vec::new();
    begins(&lists[1], &mut second);
    assert_eq!(first[0], "zeta\">\n");
    assert_eq!(second[0], "alpha\">\n");
}

#[test]
fn a_value_is_raw_text_a_constant_or_json() {
    let spelling = spelling();
    let schema = json!({"type": "object", "properties": {
        "s": {"type": "string"},
        "n": {"type": "integer"},
        "e": {"enum": ["ok", "bad<|stop|>x", 3]},
        "p": {"type": "string", "pattern": "^[A-Z]{3}$"},
        "q": {"type": "string", "pattern": "^(?!x).+$"},
        "t": {"type": "tuple"}
    }, "required": ["s", "n", "e", "p", "q", "t"]});
    let closed = spelling.parameters(&schema, Syntax::Closed);
    let value = |key: &str| {
        let parameter = closed
            .declared
            .iter()
            .find(|parameter| parameter.key == key)
            .unwrap();
        parameter.grammar.to_json()["elements"][1]["content"].clone()
    };
    let raw = json!(["<|stop|>", "<eos>", "</arg>"]);
    assert_eq!(value("s"), json!({"type": "any_text", "excludes": raw}));
    assert_eq!(
        value("n"),
        json!({"type": "json_schema", "json_schema": {"type": "integer"},
               "excludes": ["<|stop|>", "<eos>"]})
    );
    let e = value("e");
    assert_eq!(
        e["elements"][0],
        json!({"type": "const_string", "value": "ok"})
    );
    assert_eq!(e["elements"][1]["json_schema"], json!({"const": 3}));
    assert_eq!(
        value("p"),
        json!({"type": "regex", "pattern": "^[A-Z]{3}$"})
    );
    assert_eq!(value("q"), json!({"type": "any_text", "excludes": raw}));
    assert_eq!(value("t")["elements"].as_array().unwrap().len(), 6);
    let joined = spelling.raw_excludes(Syntax::Joined);
    assert_eq!(joined[3], "\n<arg name=\"");
}

#[test]
fn a_raw_value_keeps_out_only_the_calls_own_words() {
    let spelling = table(true)
        .marker_tokens([
            "<arg name=\"",
            "<|head|>",
            "<|via|>",
            "<|body|>",
            "<|done|>",
            "</arg>",
        ])
        .output_spelling()
        .unwrap();
    let schema = json!({"type": "object", "properties": {
        "s": {"type": "string"},
        "e": {"enum": ["ok", "a<|via|>b"]}
    }, "required": ["s", "e"]});
    let joined = ["<|stop|>", "<eos>", "</arg>", "\n<arg name=\""];
    for syntax in [Syntax::Joined, Syntax::Last] {
        assert_eq!(spelling.raw_excludes(syntax), joined, "{syntax:?}");
    }
    assert_eq!(spelling.raw_excludes(Syntax::Closed), joined[..3]);
    let parameters = spelling.parameters(&schema, Syntax::Closed);
    let e = parameters.declared[1].grammar.to_json()["elements"][1]["content"].clone();
    assert_eq!(
        e["elements"][1],
        json!({"type": "const_string", "value": "a<|via|>b"})
    );
}

#[test]
fn a_json_value_takes_its_keys_in_the_schemas_order() {
    let spelling = spelling();
    let schema = json!({"type": "object", "properties": {
        "when": {"type": "object", "properties": {
            "start": {"type": "string"}, "end": {"type": "string"}
        }}
    }});
    let closed = spelling.parameters(&schema, Syntax::Closed);
    let when = closed.declared[0].grammar.to_json()["elements"][1]["content"].clone();
    assert_eq!(when["type"], "json_schema", "one form");
    let keys: Vec<&String> = when["json_schema"]["properties"]
        .as_object()
        .unwrap()
        .keys()
        .collect();
    assert_eq!(keys, ["start", "end"]);
}

/// A required list that names one parameter many times is read once: whether each declared
/// parameter is required costs one comparison with the one name, in the grammar and in the
/// strict check, and every answer is that of the list naming it once.
#[test]
fn a_repeated_required_name_is_compared_once_a_parameter() {
    let spelling = spelling();
    let schema = |required: Vec<&str>| {
        json!({"type": "object", "properties": {
            "a": {"type": "integer"}, "b": {"type": "integer"}, "c": {"type": "integer"}
        }, "required": required})
    };
    let (once, repeated) = (schema(vec!["a"]), schema(vec!["a"; 64]));
    let comparisons = || REQUIRED_COMPARED.with(|compared| compared.replace(0));

    comparisons();
    let parameters = spelling.parameters(&repeated, Syntax::Closed);
    assert_eq!(comparisons(), 3, "one comparison a declared parameter");
    let required: Vec<(&str, bool)> = parameters
        .declared
        .iter()
        .map(|parameter| (parameter.key.as_str(), parameter.required))
        .collect();
    assert_eq!(required, [("a", true), ("b", false), ("c", false)]);

    let strict = |parameters: &Value| -> Tool {
        serde_json::from_value(json!({"type": "function", "function": {
            "name": "f", "strict": true, "parameters": parameters
        }}))
        .unwrap()
    };
    let unenforced = |tool: Tool| {
        let tools = [tool];
        spelling.unenforced(&output(
            OutputPosition::Start,
            &tools,
            OutputChoice::Auto,
            None,
        ))
    };
    comparisons();
    assert_eq!(unenforced(strict(&repeated)), None);
    assert_eq!(comparisons(), 3, "one comparison a declared parameter");

    let grammar = |parameters: &Value| {
        let tools = [tool("f", parameters.clone())];
        json_of(spelling.grammar(&output(
            OutputPosition::Start,
            &tools,
            OutputChoice::Required,
            None,
        )))
    };
    assert_eq!(grammar(&repeated), grammar(&once));
    assert_eq!(spelling.arguments(&repeated), spelling.arguments(&once));
}

#[test]
fn free_keys_and_closed_values_where_the_next_key_closes_none() {
    let closed_table = table(false).output_spelling().unwrap();
    let arguments = closed_table.arguments(&json!({})).to_json();
    assert_eq!(arguments["elements"][0]["type"], "star");
    let free = &arguments["elements"][0]["content"]["elements"][1];
    assert_eq!(free["elements"][0]["value"], "<arg name=\"");
    assert_eq!(
        free["elements"][1],
        json!({"type": "regex", "pattern": FREE_KEY})
    );
    assert_eq!(free["elements"][4]["value"], "\n</arg>");
    let lenient = spelling().arguments(&json!({})).to_json();
    assert_eq!(lenient["type"], "optional");
    let list = &lenient["content"]["elements"][2]["elements"];
    assert_eq!(list[0]["type"], "star");
    assert_eq!(list[0]["content"]["elements"][4]["type"], "or");
}

#[test]
fn the_length_is_the_written_tags_without_building_it() {
    let tools = [
        weather(),
        tool(
            "plan",
            json!({"type": "object", "properties": {
                "place": {"$ref": "#/$defs/Spot"},
                "level": {"enum": [1, "two"]}
            }, "required": ["place"], "additionalProperties": {"type": "number"},
            "$defs": {"Spot": {"type": "object", "properties": {"lon": {"type": "number"}}}}}),
        ),
    ];
    let schema = json!({"type": "object", "properties": {"z": {"type": "integer"}}});
    let cases = [
        output(OutputPosition::Start, &tools, OutputChoice::Auto, None),
        output(OutputPosition::InCall, &tools, OutputChoice::Required, None),
        output(
            OutputPosition::Start,
            &[],
            OutputChoice::Auto,
            Some(OutputAnswer::Json(&schema)),
        ),
    ];
    for next_key_closes in [true, false] {
        // The table as it is, and bounding the answer's whitespace: the bound's key is counted.
        for bound in [None, Some(12)] {
            let mut table = table(next_key_closes);
            if let Some(run) = bound {
                table = table.bounds_answer_whitespace(run);
            }
            let spelling = table.output_spelling().unwrap();
            for asked in &cases {
                let grammar = spelling.grammar(asked).unwrap();
                let text = grammar.payload_text();
                assert_eq!(spelling.payload_len(asked), Some(text.len()), "{asked:?}");
                assert_eq!(text, grammar.payload().to_string());
                assert_eq!(
                    text.contains("\"max_whitespace_cnt\":12"),
                    bound.is_some() && asked.answer.is_some(),
                    "{asked:?}: {text}"
                );
            }
        }
    }
}

fn documents(grammar: &Value, out: &mut Vec<Value>) {
    match grammar {
        Value::Object(map) => {
            if map.get("type") == Some(&json!("json_schema")) {
                out.push(map["json_schema"].clone());
                return;
            }
            map.values().for_each(|value| documents(value, out));
        }
        Value::Array(values) => values.iter().for_each(|value| documents(value, out)),
        _ => {}
    }
}

#[test]
fn a_json_value_carries_only_the_definitions_it_reaches() {
    let schema = json!({"type": "object", "properties": {
        "via": {"type": "object", "properties": {"x": {"$ref": "#/$defs/A"}}}
    }, "required": ["via"],
    "$defs": {
        "A": {"type": "object", "properties": {"b": {"$ref": "#/$defs/B"}}},
        "B": {"type": "string"},
        "Unused": {"type": "boolean"}
    }});
    let parameters = spelling().parameters(&schema, Syntax::Closed);
    let mut found = Vec::new();
    documents(&parameters.declared[0].grammar.to_json(), &mut found);
    assert_eq!(
        found[0]["$defs"],
        json!({
            "A": {"type": "object", "properties": {"b": {"$ref": "#/$defs/B"}}},
            "B": {"type": "string"}
        })
    );
}

#[test]
fn annotations_are_left_out_of_json_values() {
    let spelling = spelling();
    let schema = json!({"type": "object", "properties": {
        "spec": {"type": "object", "title": "Spec", "description": "what to do",
                 "examples": [{"description": "kept"}],
                 "properties": {
                     "description": {"type": "string", "description": "a property named so"},
                     "n": {"type": "integer", "examples": [1], "minimum": 0}
                 },
                 "default": {"n": 1}}
    }, "required": ["spec"]});
    let closed = spelling.parameters(&schema, Syntax::Closed);
    let mut found = Vec::new();
    documents(&closed.declared[0].grammar.to_json(), &mut found);
    assert_eq!(
        found,
        [json!({"type": "object", "properties": {
            "description": {"type": "string"},
            "n": {"type": "integer", "minimum": 0}
        }, "default": {"n": 1}})]
    );
}

#[test]
fn a_strict_tool_whose_schema_the_calls_hold_loosely_is_told() {
    let spelling = spelling();
    let strict = |parameters: Value| -> Tool {
        serde_json::from_value(json!({"type": "function", "function": {
            "name": "f", "strict": true, "parameters": parameters
        }}))
        .unwrap()
    };
    let unenforced = |tool: &Tool, position: OutputPosition, choice: OutputChoice| {
        let tools = std::slice::from_ref(tool);
        spelling.unenforced(&output(position, tools, choice, None))
    };
    let at_start = |tool: &Tool| unenforced(tool, OutputPosition::Start, OutputChoice::Auto);
    let object = |properties: Value| json!({"type": "object", "properties": properties});
    for (parameters, why) in [
        (
            object(json!({"n": {"type": "object", "properties": {
                "q": {"type": "string", "pattern": "\\p{L}"}
            }}})),
            "a pattern xgrammar",
        ),
        (
            object(json!({"t": {"type": "tuple"}})),
            "parameter 't': a type name",
        ),
        (
            object(json!({"a": {"allOf": [{"type": "string"}, {"maxLength": 3}]}})),
            "an allOf",
        ),
        (
            object(json!({"r": {"$ref": "#/$defs/Missing"}})),
            "a $ref that does not resolve",
        ),
        (
            object(json!({"m": {"minimum": 3}})),
            "keywords without a type",
        ),
        (
            object(json!({"d": {"type": "string", "format": "date"}})),
            "the format of parameter 'd'",
        ),
        (
            object(json!({"d": {"type": ["string", "null"], "maxLength": 9}})),
            "the maxLength",
        ),
        (
            json!({"type": "object", "properties": {}, "required": ["x"]}),
            "required parameter 'x'",
        ),
        (
            json!({"type": "object", "properties": {"e": {"enum": []}}, "required": ["e"]}),
            "required parameter 'e', which no value",
        ),
        (
            json!({"type": "object", "properties": {"e": {"const": "a</arg>"}}, "required": ["e"]}),
            "required parameter 'e', which no value",
        ),
        (json!({"type": "string"}), "not an object"),
        (
            json!({"anyOf": [{"type": "object"}, {"type": "object"}]}),
            "its parameters' anyOf",
        ),
        (
            json!({"type": "object", "additionalProperties": {"type": "tuple"}}),
            "a free parameter",
        ),
    ] {
        let tool = strict(parameters.clone());
        let told = at_start(&tool).unwrap_or_else(|| panic!("{parameters}"));
        assert!(told.starts_with("tool 'f' is strict"), "{told}");
        assert!(told.contains(why), "{parameters}: {told}");
    }
    let held = strict(json!({"type": "object", "properties": {
        "s": {"type": "string"}, "p": {"type": "string", "pattern": "^[a-z]+$"},
        "e": {"enum": ["a", "b"]}, "u": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
        "j": {"type": "array", "items": {"type": "string"}}, "free": {}
    }, "required": ["s", "e"], "additionalProperties": false}));
    assert_eq!(at_start(&held), None);
    assert_eq!(at_start(&strict(json!({}))), None);
    let loose = strict(object(json!({"t": {"type": "tuple"}})));
    let mut lax = loose.clone();
    lax.function.strict = None;
    assert_eq!(at_start(&lax), None);
    for position in [OutputPosition::InAnswer, OutputPosition::Elsewhere] {
        assert_eq!(unenforced(&loose, position, OutputChoice::Auto), None);
    }
    assert_eq!(
        unenforced(&loose, OutputPosition::InCall, OutputChoice::One),
        None
    );
    assert!(unenforced(&loose, OutputPosition::InCall, OutputChoice::Auto).is_some());
    assert!(unenforced(&loose, OutputPosition::InThought, OutputChoice::Required).is_some());
}

/// What a request asks of [`Format::turn_grammar`]: `tools` declared and callable under `choice`,
/// with `answer`, the prompt ending at `prompt`.
fn turn<'a>(
    tools: &'a [Tool],
    choice: OutputChoice,
    answer: Option<OutputAnswer<'a>>,
    prompt: &'a str,
) -> Turn<'a> {
    Turn {
        prompt,
        continued: false,
        declared: tools,
        callable: tools,
        choice,
        parallel: true,
        answer,
    }
}

#[test]
fn the_turns_grammar_is_the_spellings_where_the_prompt_leaves_the_model() {
    let format = table(true);
    let tools = [weather()];
    let start = format!("user{OPENER}");
    let built = |choice, answer| {
        json_of(spelling().grammar(&output(OutputPosition::Start, &tools, choice, answer)))
    };
    let auto = format.turn_grammar(&turn(&tools, OutputChoice::Auto, None, &start));
    assert_eq!(json_of(auto.unwrap()), built(OutputChoice::Auto, None));
    // A forced call writes no answer: it leaves the answer's format out, Lark's included.
    let lark = OutputAnswer::Ebnf("start: \"y\"");
    let forced = format.turn_grammar(&turn(&tools, OutputChoice::Required, Some(lark), &start));
    assert_eq!(
        json_of(forced.unwrap()),
        built(OutputChoice::Required, None)
    );
    // An answer in Lark's syntax is refused; one in xgrammar's is held.
    let why = format
        .turn_grammar(&turn(&[], OutputChoice::Auto, Some(lark), &start))
        .unwrap_err();
    assert!(why.contains("Lark"), "{why}");
    let xgrammar = OutputAnswer::Ebnf("root ::= \"y\"");
    let held = format.turn_grammar(&turn(&[], OutputChoice::Auto, Some(xgrammar), &start));
    assert!(held.unwrap().is_some());
    // Inside an answer a forced call starts no grammar, and the table's tags decide.
    let answering = format!("user{OPENER}{REPLY}The answer");
    let inside = format.turn_grammar(&turn(&tools, OutputChoice::Required, None, &answering));
    assert_eq!(inside, Ok(None));
    // A table whose calls spell no turn has no grammar for one.
    let unaddressed = crate::formats::qwen3(CallSyntax::Json);
    let none = unaddressed.turn_grammar(&turn(&tools, OutputChoice::Auto, None, &start));
    assert_eq!(none, Ok(None));
}

/// What the turn's grammar cannot hold refuses the request only where that grammar is built:
/// where none starts, or one would be over its limits, the table's tags decide and the request's
/// own grammar goes to the engine as it came.
#[test]
fn the_turns_grammar_refuses_only_what_it_would_hold() {
    let format = table(true);
    let lark = OutputAnswer::Ebnf("start: \"y\"");
    let regex = OutputAnswer::Regex("y+");
    let strict = |mut tool: Tool| {
        tool.function.strict = Some(true);
        tool
    };
    let weather = [strict(weather())];
    let mut properties = Map::new();
    properties.insert("t".to_string(), json!({"type": "tuple"}));
    for i in 0..OutputSpelling::MAX_TOOL_PARAMETERS {
        properties.insert(format!("p{i}"), json!({"type": "string"}));
    }
    let crowded = [strict(tool(
        "f",
        json!({"type": "object", "properties": properties}),
    ))];
    let start = format!("user{OPENER}");
    let elsewhere = format!("user{OPENER}Hello");
    let at = |tools: &[Tool], answer, prompt: &str| {
        format.turn_grammar(&Turn {
            continued: prompt == elsewhere,
            ..turn(tools, OutputChoice::Auto, answer, prompt)
        })
    };
    // Where the grammar starts, each is refused.
    assert!(at(&[], Some(lark), &start).is_err());
    assert!(at(&weather, Some(regex), &start).is_err());
    // Past text no field holds, no grammar starts.
    assert_eq!(at(&[], Some(lark), &elsewhere), Ok(None));
    assert_eq!(at(&weather, Some(regex), &elsewhere), Ok(None));
    // A strict tool the calls would hold loosely, over the parameter limit: no grammar is built.
    assert_eq!(at(&crowded, None, &start), Ok(None));
}

/// A tool of `parameters` required parameters, each an object whose member refers to the first of
/// `entries` definitions, each referring to the next.
fn chained(parameters: usize, entries: usize) -> Tool {
    let defs: Map<String, Value> = (0..entries)
        .map(|k| {
            let entry = if k + 1 < entries {
                json!({"$ref": format!("#/$defs/d{}", k + 1)})
            } else {
                json!({"type": "integer"})
            };
            (format!("d{k}"), entry)
        })
        .collect();
    let properties: Map<String, Value> = (0..parameters)
        .map(|p| {
            let member = json!({"$ref": "#/$defs/d0"});
            (
                format!("p{p}"),
                json!({"type": "object", "properties": {"x": member}}),
            )
        })
        .collect();
    let required: Vec<&String> = properties.keys().collect();
    tool(
        "chained",
        json!({"type": "object", "properties": properties, "required": required, "$defs": defs}),
    )
}

#[test]
fn a_long_chain_of_definitions_is_measured_and_built_in_one_walk() {
    // Each definition is found by its name, so the chain costs its length, not its square: the
    // grammar carries every definition, its length is still the written tag's, and twice the
    // chain reads about twice the names, not four times as many.
    let names_read = |entries: usize| {
        let tools = [chained(1, entries)];
        let asked = output(OutputPosition::Start, &tools, OutputChoice::Required, None);
        let before = build::names_read();
        for next_key_closes in [true, false] {
            let spelling = table(next_key_closes).output_spelling().unwrap();
            let text = spelling.grammar(&asked).unwrap().payload_text();
            assert_eq!(spelling.payload_len(&asked), Some(text.len()));
            assert!(text.contains(&format!("d{}", entries - 1)));
        }
        build::names_read() - before
    };
    let (half, whole) = (names_read(15_000), names_read(30_000));
    assert!(
        whole < 3 * half,
        "names read: {half} for 15,000 definitions, {whole} for 30,000"
    );
}

#[test]
fn values_past_the_size_bound_are_not_measured() {
    // A thousand values each carry the same long chain: the turn's measure stops reading values
    // once those it read pass the bound, so it reads no whole length, and the turn is refused as
    // before. Each value is past a tenth of the bound, so ten at most are measured.
    let format = table(true);
    let tools = [chained(1000, 20_000)];
    let start = format!("user{OPENER}");
    let forced = turn(&tools, OutputChoice::Required, None, &start);
    let before = build::values_measured();
    assert_eq!(format.turn_grammar(&forced), Ok(None));
    let measured = build::values_measured() - before;
    assert!(
        measured <= 10,
        "values measured: {measured}, of 1,000 values"
    );
}

#[test]
fn strict_turn_grammar_handles_empty_and_named_property_patterns() {
    let format = table(true);
    let start = format!("user{OPENER}");
    let run = |schema: Value, strict: bool| {
        let mut t = tool("f", schema);
        t.function.strict = Some(strict);
        let tools = [t];
        format.turn_grammar(&turn(&tools, OutputChoice::Auto, None, &start))
    };

    // Empty patterns constrain nothing: strict tools are not refused, top-level plain string
    // parameters emit `any_text` rather than `const_string: ""`, and nested JSON schemas omit
    // `"pattern":""`.
    let plain_empty = json!({"type": "object", "properties": {"v": {"type": "string", "pattern": ""}}, "required": ["v"]});
    let plain_text = run(plain_empty.clone(), true)
        .expect("strict plain empty pattern")
        .expect("grammar")
        .payload_text();
    assert!(
        plain_text.contains(r#"{"type":"tag","begin":"v\">\n","content":{"type":"any_text""#),
        "expected any_text content for plain empty pattern parameter v: {plain_text}"
    );
    for schema in [
        plain_empty,
        json!({"type": "object", "properties": {"v": {"type": "string", "const": "ok", "pattern": ""}}, "required": ["v"]}),
        json!({"type": "object", "properties": {"v": {"type": "string", "enum": ["a", "b"], "pattern": ""}}, "required": ["v"]}),
        json!({"type": "object", "properties": {"o": {"type": "object", "properties": {"v": {"type": "string", "pattern": ""}}, "required": ["v"]}}, "required": ["o"]}),
    ] {
        let grammar = run(schema.clone(), true)
            .unwrap_or_else(|why| panic!("strict empty pattern refused for {schema}: {why}"))
            .expect("grammar");
        let text = grammar.payload_text();
        assert!(
            !text.contains(r#""type":"regex","pattern":"""#),
            "empty regex leaf emitted for {schema}: {text}"
        );
        assert!(
            !text.contains(r#""pattern":"""#),
            "empty pattern kept in emitted JSON schema for {schema}: {text}"
        );
    }

    // Grouped anchored alternatives at whole-string boundaries remain enforceable on strict tools
    // and emit a `regex` leaf carrying the exact pattern under test.
    for pattern in [r"(?:^red$|^blue$)", r"(^\d{5}$)|(^\d{5}-\d{4}$)"] {
        let schema = json!({"type": "object", "properties": {"v": {"type": "string", "pattern": pattern}}, "required": ["v"]});
        let grammar = run(schema, true)
            .unwrap_or_else(|why| panic!("strict grouped anchor refused for {pattern:?}: {why}"))
            .expect("grammar");
        let text = grammar.payload_text();
        let expected_leaf = format!(
            r#"{{"type":"regex","pattern":{}}}"#,
            serde_json::to_string(pattern).unwrap()
        );
        assert!(
            text.contains(&expected_leaf),
            "expected regex leaf {expected_leaf} for {pattern:?}: {text}"
        );
    }

    // Unreferenced definitions (including escaped `$defs` keys, sub-definition pointers, shadowed
    // local `$defs`, and `$ref` strings inside literal `const` values), non-string schemas (both
    // top-level and nested, including `anyOf` of non-strings, `$ref` to integer, root-level
    // `pattern`, and object keywords on integers), inactive keywords (`then` without `if`,
    // unreferenced `contentSchema`), and unreferenced extension metadata do not cause a strict
    // tool to be refused.
    for schema in [
        json!({"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"], "$defs": {"default": {"type": "string", "pattern": "(?=x)x"}}}),
        json!({"type": "object", "properties": {"o": {"type": "object", "properties": {"a": {"$ref": "#/$defs/Ok"}}}}, "required": ["o"], "$defs": {"Ok": {"type": "string", "pattern": "^[a-z]+$"}, "default": {"type": "string", "pattern": "(?=x)x"}}}),
        json!({"type": "object", "properties": {"o": {"type": "object", "properties": {"a": {"$ref": "#/$defs/A~1B"}}}}, "required": ["o"], "$defs": {"A/B": {"type": "string"}, "default": {"type": "string", "pattern": "(?=x)x"}}}),
        json!({"type": "object", "properties": {"o": {"type": "object", "properties": {"a": {"$ref": "#/$defs/D/properties/Good"}}}}, "required": ["o"], "$defs": {"D": {"type": "object", "properties": {"Good": {"type": "string"}, "Bad": {"type": "string", "pattern": "(?=x)x"}}}}}),
        json!({"type": "object", "properties": {"o": {"type": "object", "properties": {"a": {"$ref": "#/$defs/A"}}, "$defs": {"A": {"type": "string"}}}}, "required": ["o"], "$defs": {"A": {"$ref": "#/definitions/B"}}, "definitions": {"B": {"type": "string", "pattern": "(?=x)x"}}}),
        json!({"type": "object", "properties": {"o": {"type": "object", "properties": {"c": {"const": {"$ref": "#/$defs/Unused"}}}}}, "required": ["o"], "$defs": {"Unused": {"type": "string", "pattern": "(?=x)x"}}}),
        json!({"properties": {"n": {"type": "integer"}}, "required": ["n"], "pattern": "a^b"}),
        json!({"type": "object", "x-ui": {"pattern": "*.csv"}, "properties": {"n": {"type": "integer"}}, "required": ["n"]}),
        json!({"type": "object", "properties": {"o": {"type": "object", "x-ui": {"pattern": "*.csv"}, "properties": {"n": {"type": "integer"}}}}, "required": ["o"]}),
        json!({"type": "object", "properties": {"n": {"type": "integer", "pattern": "a^b"}}, "required": ["n"]}),
        json!({"type": "object", "properties": {"n": {"$ref": "#/$defs/Int", "pattern": "a^b"}}, "required": ["n"], "$defs": {"Int": {"type": "integer"}}}),
        json!({"type": "object", "properties": {"n": {"type": "integer", "properties": {"v": {"type": "string", "pattern": "a^b"}}}}, "required": ["n"]}),
        json!({"type": "object", "properties": {"c": {"const": 42, "pattern": "a^b"}}, "required": ["c"]}),
        json!({"type": "object", "properties": {"e": {"enum": [1, 2], "pattern": "a^b"}}, "required": ["e"]}),
        json!({"type": "object", "properties": {"u": {"anyOf": [{"type": "integer"}, {"type": "null"}], "pattern": "a^b"}}, "required": ["u"]}),
        json!({"type": "object", "properties": {"o": {"type": "object", "properties": {"n": {"type": "integer", "pattern": "a^b"}}}}, "required": ["o"]}),
        json!({"type": "object", "properties": {"o": {"type": "object", "properties": {"u": {"anyOf": [{"type": "integer"}, {"type": "null"}], "pattern": "a^b"}}}}, "required": ["o"]}),
        json!({"type": "object", "properties": {"s": {"type": "string", "then": {"pattern": "a^b"}}}, "required": ["s"]}),
        json!({"type": "object", "properties": {"s": {"type": "string", "contentSchema": {"type": "string", "pattern": "a^b"}}}, "required": ["s"]}),
        json!({"type": "object", "properties": {"o": {"type": "object", "pattern": "a^b", "anyOf": [{"properties": {"x": {"type": "integer"}}}]}}, "required": ["o"]}),
        json!({"type": "object", "properties": {"a": {"type": "array", "pattern": "a^b", "anyOf": [{"items": {"type": "integer"}}]}}, "required": ["a"]}),
    ] {
        assert!(
            run(schema.clone(), true)
                .unwrap_or_else(|why| panic!("strict schema falsely refused for {schema}: {why}"))
                .is_some(),
            "expected strict grammar for {schema}"
        );
    }

    // A declared `const` value carrying `"pattern":""` or an uncompilable pattern is never mutated
    // when another property references it via `$ref`; instead the `$ref` is redirected to a
    // cleaned copy so `other` does not inherit the empty or uncompilable pattern.
    let const_ref = json!({
        "type": "object",
        "properties": {
            "o": {
                "type": "object",
                "properties": {
                    "raw": {"const": {"type": "string", "pattern": ""}},
                    "other": {"$ref": "#/properties/raw/const"},
                }
            }
        },
        "required": ["o"],
    });
    let const_ref_text = run(const_ref, true)
        .expect("strict const ref")
        .expect("grammar")
        .payload_text();
    assert!(
        const_ref_text.contains(r#""const":{"pattern":"","type":"string"}"#)
            || const_ref_text.contains(r#""const":{"type":"string","pattern":""}"#),
        "declared const value was mutated during cleanup: {const_ref_text}"
    );
    assert!(
        !const_ref_text.contains(r##""$ref":"#/properties/raw/const""##),
        "ref to const with empty pattern was not redirected to a cleaned copy: {const_ref_text}"
    );
    assert!(
        const_ref_text.contains(r#""__symphony_cleaned_ref_0":{"type":"string"}"#),
        "expected cleaned copy without empty pattern: {const_ref_text}"
    );

    let const_ref_lookahead = json!({
        "type": "object",
        "properties": {
            "o": {
                "type": "object",
                "properties": {
                    "raw": {"const": {"type": "string", "pattern": "(?=x)x"}},
                    "other": {"$ref": "#/properties/raw/const"},
                }
            }
        },
        "required": ["o"],
    });
    assert!(
        run(const_ref_lookahead.clone(), true)
            .unwrap_err()
            .contains("a pattern xgrammar"),
        "expected strict refusal when ref targets const holding lookahead"
    );
    let non_strict_const_ref = run(const_ref_lookahead, false)
        .expect("non-strict const ref")
        .expect("grammar")
        .payload_text();
    assert!(
        non_strict_const_ref.contains(r#""const":{"pattern":"(?=x)x","type":"string"}"#)
            || non_strict_const_ref.contains(r#""const":{"type":"string","pattern":"(?=x)x"}"#),
        "declared const literal was mutated on non-strict path: {non_strict_const_ref}"
    );
    assert!(
        !non_strict_const_ref.contains(r##""$ref":"#/properties/raw/const""##),
        "non-strict ref to const with lookahead was not redirected: {non_strict_const_ref}"
    );
    assert!(
        non_strict_const_ref.contains(r#""__symphony_cleaned_ref_0":{"type":"string"}"#),
        "expected cleaned copy without lookahead: {non_strict_const_ref}"
    );

    // Percent-encoded URI fragment `#/$defs/%41` designates `A` (RFC 6901 §6) consistently in both
    // `Root::target` and `has_uncompiled_pattern`, so the integer parameter is accepted and emits
    // the integer schema rather than resolving to the unrelated `"%41"` definition.
    let percent_ref_ok = json!({
        "type": "object",
        "properties": {"v": {"$ref": "#/$defs/%41"}},
        "required": ["v"],
        "$defs": {
            "A": {"type": "integer"},
            "%41": {"type": "string", "pattern": "(?=x)x"},
        }
    });
    let percent_ref_text = run(percent_ref_ok, true)
        .expect("strict percent-decoded ref to integer")
        .expect("grammar")
        .payload_text();
    assert!(
        percent_ref_text.contains(r#""type":"integer""#),
        "expected integer schema for #/$defs/%41: {percent_ref_text}"
    );
    assert!(
        !percent_ref_text.contains("(?=x)x"),
        "unrelated %41 definition leaked into #/$defs/%41 grammar: {percent_ref_text}"
    );

    // Carried `$defs.D` with `$ref: "#/properties/raw/const"` resolves against the assembled
    // parameter document root rather than against `D` in isolation, so cleaning never leaves a
    // dangling `#/__symphony_cleaned_ref_0` pointer, and `payload_len` matches the emitted text.
    let carried_def_const_ref = json!({
        "type": "object",
        "properties": {
            "o": {
                "type": "object",
                "properties": {
                    "raw": {"const": {"type": "string", "pattern": ""}},
                    "use_d": {"$ref": "#/$defs/D"},
                }
            }
        },
        "required": ["o"],
        "$defs": {
            "D": {
                "type": "object",
                "properties": {
                    "raw": {"const": {"type": "string", "pattern": "(?=x)x"}},
                    "other": {"$ref": "#/properties/raw/const"},
                }
            }
        }
    });
    let carried_tool = tool("f", carried_def_const_ref.clone());
    let carried_asked = output(
        OutputPosition::Start,
        std::slice::from_ref(&carried_tool),
        OutputChoice::Auto,
        None,
    );
    let spelling = format.output_spelling().unwrap();
    let carried_text = spelling
        .grammar(&carried_asked)
        .expect("grammar")
        .payload_text();
    assert_eq!(
        spelling.payload_len(&carried_asked),
        Some(carried_text.len()),
        "payload_len disagreed with redirected assembled document length"
    );
    assert!(
        carried_text.contains(r#""__symphony_cleaned_ref_0":{"type":"string"}"#),
        "expected root-level cleaned copy for carried $defs.D ref: {carried_text}"
    );
    assert!(
        !carried_text.contains(r##""$ref":"#/properties/raw/const""##),
        "carried $defs.D ref to outer raw.const was not redirected: {carried_text}"
    );
    let carried_only_in_def = json!({
        "type": "object",
        "properties": {
            "o": {
                "type": "object",
                "properties": {
                    "use_d": {"$ref": "#/$defs/D"},
                }
            }
        },
        "required": ["o"],
        "$defs": {
            "D": {
                "type": "object",
                "properties": {
                    "raw": {"const": {"type": "string", "pattern": ""}},
                    "other": {"$ref": "#/properties/raw/const"},
                }
            }
        }
    });
    let only_in_def_text = run(carried_only_in_def, false)
        .expect("non-strict carried def without outer target")
        .expect("grammar")
        .payload_text();
    assert!(
        !only_in_def_text.contains("__symphony_cleaned_ref_"),
        "must not create dangling root ref from carried $defs.D own properties: {only_in_def_text}"
    );
    let ref_into_carried_def_const = json!({
        "type": "object",
        "properties": {
            "o": {
                "type": "object",
                "properties": {
                    "properties": {"const": {"type": "string", "pattern": ""}},
                    "from_prop": {"$ref": "#/properties/properties/const"},
                    "from_def": {"$ref": "#/$defs/D/properties/raw/const"},
                }
            }
        },
        "required": ["o"],
        "$defs": {
            "D": {
                "type": "object",
                "properties": {
                    "raw": {"const": {"type": "string", "pattern": ""}},
                }
            }
        }
    });
    let cross_def_text = run(ref_into_carried_def_const, true)
        .expect("strict ref into properties.const and carried $defs.D const")
        .expect("grammar")
        .payload_text();
    assert!(
        !cross_def_text.contains(r##""$ref":"#/properties/properties/const""##),
        "property named `properties` const ref was not redirected: {cross_def_text}"
    );
    assert!(
        !cross_def_text.contains(r##""$ref":"#/$defs/D/properties/raw/const""##),
        "ref into carried $defs.D const was not redirected: {cross_def_text}"
    );
    assert!(
        cross_def_text.contains(r#""__symphony_cleaned_ref_0":{"type":"string"}"#)
            && cross_def_text.contains(r#""__symphony_cleaned_ref_1":{"type":"string"}"#),
        "expected root-level cleaned copies for both refs: {cross_def_text}"
    );

    // Wide numeric union (256+ branches) shared by many fields with inapplicable sibling
    // `pattern`s stays linear via the shared memo, and a 30,000-link flat `$ref` chain does not
    // overflow the stack during strict validation.
    let shared_union_fields: Map<String, Value> = (0..128)
        .map(|i| {
            (
                format!("n{i}"),
                json!({"$ref": "#/$defs/NumUnion", "pattern": "a^b"}),
            )
        })
        .collect();
    let shared_union = json!({
        "type": "object",
        "properties": {
            "o": {"type": "object", "properties": shared_union_fields}
        },
        "required": ["o"],
        "$defs": {
            "NumUnion": {
                "anyOf": (0..256).map(|i| json!({"const": i})).collect::<Vec<_>>()
            }
        }
    });
    assert!(run(shared_union, true)
        .expect("shared 256-branch numeric union should stay linear and pass")
        .is_some());

    let deep_defs: Map<String, Value> = (0..30_000)
        .map(|k| {
            let entry = if k + 1 < 30_000 {
                json!({"$ref": format!("#/$defs/d{}", k + 1)})
            } else {
                json!({"type": "integer"})
            };
            (format!("d{k}"), entry)
        })
        .collect();
    let deep_chain = json!({
        "type": "object",
        "properties": {
            "o": {
                "type": "object",
                "properties": {
                    "x": {"$ref": "#/$defs/d0", "properties": {}, "pattern": "a^b"}
                }
            }
        },
        "required": ["o"],
        "$defs": deep_defs,
    });
    assert!(run(deep_chain, true)
        .expect("30,000-link $ref chain must not overflow the stack")
        .is_some());

    // Wide numeric union (256+ branches) with sibling `pattern` stays enforceable, and a
    // `$dynamicRef` on an object parameter holding its own `$defs` does not check shadowed root
    // `$defs`.
    let wide_union = json!({
        "type": "object",
        "properties": {
            "n": {
                "anyOf": (0..256).map(|i| json!({"const": i})).collect::<Vec<_>>(),
                "pattern": "a^b",
            }
        },
        "required": ["n"],
    });
    assert!(run(wide_union, true)
        .expect("256-branch numeric union should not be refused")
        .is_some());
    let shadowed_dynamic = json!({
        "type": "object",
        "properties": {
            "o": {
                "type": "object",
                "$dynamicRef": "#node",
                "$defs": {"Local": {"type": "string"}},
            }
        },
        "required": ["o"],
        "$defs": {"RootBad": {"type": "string", "pattern": "(?=x)x"}},
    });
    assert!(run(shadowed_dynamic, true)
        .expect("parameter-shadowed $defs with $dynamicRef should not check root $defs")
        .is_some());

    // Shared recursive definitions stay linear during strict validation (no exponential blowup).
    let mut recursive_defs = serde_json::Map::new();
    for i in 0..10 {
        let mut branches: Vec<Value> = (0..10)
            .map(|_| json!({"$ref": format!("#/$defs/D{}", i + 1)}))
            .collect();
        branches.push(json!({"$ref": format!("#/$defs/D{i}")}));
        recursive_defs.insert(format!("D{i}"), json!({"anyOf": branches}));
    }
    recursive_defs.insert("D10".to_string(), json!({"type": "integer"}));
    recursive_defs.insert(
        "Unused".to_string(),
        json!({"type": "string", "pattern": "(?=x)x"}),
    );
    let recursive = json!({
        "type": "object",
        "properties": {"x": {"$ref": "#/$defs/D0"}},
        "required": ["x"],
        "$defs": recursive_defs,
    });
    assert!(
        run(recursive, true)
            .expect("recursive strict schema")
            .is_some(),
        "expected grammar for shared recursive strict schema"
    );

    // Properties named `default`, `const`, `enum`, or `examples`, referenced `$defs.default`
    // entries, `enum`/`const`/`anyOf`/`any` with an uncompilable sibling `pattern`, named groups,
    // interior/quantified anchors, greedy `\x`, numeric/octal/NUL/non-ECMA/surrogate/out-of-range
    // escapes, shorthand-dash class ranges, and non-ASCII escapes must be refused on strict tools
    // while non-strict still builds a grammar.
    for schema in [
        json!({"type": "object", "properties": {"default": {"type": "string", "pattern": "^[a\nb]+$"}}, "required": ["default"]}),
        json!({"type": "object", "properties": {"const": {"type": "string", "pattern": "^(?!x)a$"}}, "required": ["const"]}),
        json!({"type": "object", "properties": {"o": {"type": "object", "properties": {"default": {"type": "string", "pattern": "^(?!x)a$"}}, "required": ["default"]}}, "required": ["o"]}),
        json!({"type": "object", "properties": {"s": {"$ref": "#/$defs/default"}}, "required": ["s"], "$defs": {"default": {"type": "string", "pattern": "(?=x)x"}}}),
        json!({"type": "object", "properties": {"v": {"$ref": "#/$defs/S", "$defs": {"S": {"type": "string"}}}}, "required": ["v"], "$defs": {"S": {"type": "string", "pattern": "(?=x)x"}}}),
        json!({"type": "object", "properties": {"v": {"$ref": "#/$defs/%2541"}}, "required": ["v"], "$defs": {"A": {"type": "integer"}, "%41": {"type": "string", "pattern": "(?=x)x"}}}),
        json!({"type": "object", "properties": {"v": {"$ref": "#/$defs/Mixed", "pattern": "a^b"}}, "required": ["v"], "$defs": {"Mixed": {"type": "integer", "anyOf": [{"type": "integer"}, {"type": "string"}]}}}),
        json!({"type": "object", "properties": {"o": {"type": "object", "properties": {"x": {"$ref": "#/$defs/default"}}}}, "required": ["o"], "$defs": {"default": {"type": "string", "pattern": "(?=x)x"}}}),
        json!({"type": "object", "properties": {"color": {"type": "string", "enum": ["red", "blue"], "pattern": "^(?=red$).*$"}}, "required": ["color"]}),
        json!({"type": "object", "properties": {"color": {"type": "integer", "enum": [1, "blue"], "pattern": "(?=red)red"}}, "required": ["color"]}),
        json!({"type": "object", "properties": {"color": {"type": "string", "enum": ["(", "x"], "pattern": "^[(?]$"}}, "required": ["color"]}),
        json!({"type": "object", "properties": {"color": {"type": "string", "enum": ["red", "blue"], "pattern": "^(?<color>red)$"}}, "required": ["color"]}),
        json!({"type": "object", "properties": {"color": {"anyOf": [{"type": "string"}], "pattern": "^(?<color>red)$"}}, "required": ["color"]}),
        json!({"allOf": [{"type": "object", "properties": {"color": {"type": "string"}}, "required": ["color"]}], "properties": {"color": {"pattern": "^(?=red$).*$"}}}),
        json!({"type": "object", "properties": {"o": {"allOf": [{"type": "object", "properties": {"v": {"type": "string"}}}], "properties": {"v": {"pattern": "(?=x)x"}}}}, "required": ["o"]}),
        json!({"type": "object", "properties": {"o": {"enum": [{"s": "red"}, {"s": "blue"}], "properties": {"s": {"pattern": "^(?=red$).*$"}}}}, "required": ["o"]}),
        json!({"type": "object", "properties": {"v": {"oneOf": [{"$ref": "#/$defs/S"}, {"allOf": [{"$ref": "#/$defs/S"}], "pattern": "^(?=red$).*$"}]}}, "required": ["v"], "$defs": {"S": {"type": "string"}}}),
        json!({"type": "object", "properties": {"o": {"type": "object", "properties": {"x": {"$ref": "#/$defs/Message/contentSchema"}}}}, "required": ["o"], "$defs": {"Message": {"type": "string", "contentSchema": {"type": "string", "pattern": "(?=x)x"}}}}),
        json!({"type": "object", "properties": {"o": {"type": "object", "properties": {"x": {"$ref": "#/$defs/Message/x-shared"}}}}, "required": ["o"], "$defs": {"Message": {"type": "object", "x-shared": {"type": "string", "pattern": "(?=x)x"}}}}),
        json!({"type": "object", "properties": {"o": {"type": "object", "properties": {"v": {"$ref": "#/x-shared"}}, "x-shared": {"type": "string", "pattern": "(?=x)x"}}}, "required": ["o"]}),
        json!({"type": "object", "properties": {"o": {"type": "object", "properties": {"v": {"$ref": "#/x%2Dshared"}}, "x-shared": {"type": "string", "pattern": "(?=x)x"}}}, "required": ["o"]}),
        json!({"type": "object", "properties": {"o": {"type": "object", "properties": {"a": {"$ref": "#/$defs/D"}}, "x-shared": {"type": "string", "pattern": "(?=x)x"}}}, "required": ["o"], "x-shared": {"type": "string"}, "$defs": {"D": {"type": "object", "properties": {"b": {"$ref": "#/x-shared"}}}}}),
        json!({"type": "object", "properties": {"v": {"anyOf": [{}], "pattern": "^(?=red$).*$"}}, "required": ["v"]}),
        json!({"type": "object", "properties": {"v": {"type": "any", "pattern": "^(?=red$).*$"}}, "required": ["v"]}),
        json!({"type": "object", "properties": {"o": {"type": "object", "properties": {"v": {"anyOf": [{"type": "string"}, {"type": "array"}], "items": {"type": "integer"}, "pattern": "a^b"}}}}, "required": ["o"]}),
        json!({"type": "object", "properties": {"color": {"type": "string", "const": "blue", "pattern": "^(?=red$).*$"}}, "required": ["color"]}),
        json!({"type": "object", "properties": {"color": {"$ref": "#/$defs/Color"}}, "required": ["color"], "$defs": {"Color": {"type": "string", "enum": ["red", "blue"], "pattern": "^(?=red$).*$"}}}),
        json!({"type": "object", "properties": {"v": {"type": "string", "pattern": r"^(?:root$|user)[0-9]*$"}}, "required": ["v"]}),
        json!({"type": "object", "properties": {"v": {"type": "string", "pattern": r"(?:^a)+"}}, "required": ["v"]}),
        json!({"type": "object", "properties": {"v": {"type": "string", "pattern": r"(?:a$|b)c"}}, "required": ["v"]}),
        json!({"type": "object", "properties": {"v": {"type": "string", "pattern": r"^\x41B$"}}, "required": ["v"]}),
        json!({"type": "object", "properties": {"v": {"type": "string", "pattern": r"^[\123]$"}}, "required": ["v"]}),
        json!({"type": "object", "properties": {"v": {"type": "string", "pattern": r"^[\w-z]$"}}, "required": ["v"]}),
        json!({"type": "object", "properties": {"v": {"type": "string", "pattern": r"^[0-\w]$"}}, "required": ["v"]}),
        json!({"type": "object", "properties": {"v": {"type": "string", "pattern": r"^\uD83D\uDE00$"}}, "required": ["v"]}),
        json!({"type": "object", "properties": {"v": {"type": "string", "pattern": r"^\u{110000}$"}}, "required": ["v"]}),
        json!({"type": "object", "properties": {"v": {"type": "string", "pattern": r"[a-\Ş]"}}, "required": ["v"]}),
        json!({"type": "object", "properties": {"v": {"type": "string", "pattern": r"^\e$"}}, "required": ["v"]}),
        json!({"type": "object", "properties": {"v": {"type": "string", "pattern": r"a\0b"}}, "required": ["v"]}),
    ] {
        let err = run(schema.clone(), true).unwrap_err();
        assert!(
            err.contains("a pattern xgrammar"),
            "unexpected strict refusal for {schema}: {err}"
        );
        let non_strict = run(schema.clone(), false)
            .unwrap()
            .unwrap_or_else(|| panic!("expected non-strict grammar for {schema}"));
        let non_strict_text = non_strict.payload_text();
        fn collect_patterns(value: &Value, out: &mut Vec<String>) {
            match value {
                Value::Object(map) => {
                    for (key, member) in map {
                        match (key.as_str(), member) {
                            ("pattern", Value::String(pattern)) => out.push(pattern.clone()),
                            _ => collect_patterns(member, out),
                        }
                    }
                }
                Value::Array(items) => items.iter().for_each(|item| collect_patterns(item, out)),
                _ => {}
            }
        }
        let mut fixture_patterns = Vec::new();
        collect_patterns(&schema, &mut fixture_patterns);
        assert!(
            !fixture_patterns.is_empty(),
            "fixture has no pattern: {schema}"
        );
        for pattern in &fixture_patterns {
            let encoded = serde_json::to_string(pattern).unwrap();
            assert!(
                !non_strict_text.contains(&encoded),
                "uncompilable pattern {pattern:?} survived non-strict emission for {schema}: {non_strict_text}"
            );
        }
    }
}
