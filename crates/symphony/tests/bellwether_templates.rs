//! Tables spelled from public response templates, each case replayed against the message Hugging
//! Face's parser gives for the same output.

#[expect(
    dead_code,
    reason = "the integration tests share these helpers, and this one replays after a prompt only"
)]
mod common;

use std::{fs, path::Path, sync::Arc};

use common::{bytes_of, chunkings, replay_after};
use openai_protocol::common::{Function, Tool};
use serde_json::{json, Value};
use symphony::{
    adapt,
    grammar::{GrammarStart, Options},
    shape::{
        self, Arguments, Atom, CallLayout, CallShape, Class, Dialect, End, Layout, Message,
        NameSource, Nested, Pattern, Segment, Slot, Spellings, ValueParser, Words, Written,
    },
    Bound, CallSyntax, Declared, Emits, Engine, EngineFinish, Format, Grammar, Parser, Tag,
};

struct Case {
    prompt: &'static str,
    output: &'static str,
    finish: EngineFinish,
    reasoning: Option<&'static str>,
    content: Option<&'static str>,
    calls: &'static [(&'static str, &'static str)],
}

/// None, with the reason printed, when the patterns tree is missing; the tables built with these
/// classes are then skipped and their tests pass.
fn classes() -> Option<(Class, Class)> {
    let patterns = common::patterns()?;
    Some((python_word(&patterns), python_space(&patterns)))
}

#[expect(
    clippy::panic,
    clippy::expect_used,
    reason = "a fixture that cannot be read ends the test with its path"
)]
fn python_word(patterns: &Path) -> Class {
    let path = patterns.join("classes.json");
    let text = fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let tables: Value = serde_json::from_str(&text).expect("classes.json");
    let ranges = tables["word"]
        .as_array()
        .expect("the word table")
        .iter()
        .map(|range| {
            let mut chars = range.as_str().expect("a range").chars();
            match (chars.next(), chars.next(), chars.next()) {
                (Some(first), Some(last), None) => (first, last),
                _ => panic!("a range is two characters: {range}"),
            }
        });
    Class::new(ranges, false)
}

/// `<|call|>` closes a call and is a stop token, so the stream's stop closes it; the stop tokens
/// are those of `openai/gpt-oss-20b`'s `generation_config.json`.
fn gpt_oss(word: &Class) -> Format {
    let shape = shape::intern(CallShape {
        header: Pattern(
            [
                Atom::Run {
                    class: word.clone(),
                    min: 1,
                    max: None,
                    greedy: true,
                    capture: Some(Slot::Name),
                },
                Atom::Run {
                    class: Class::any(),
                    min: 0,
                    max: None,
                    greedy: false,
                    capture: None,
                },
                Atom::Lit("<|message|>".into()),
            ]
            .into(),
        ),
        name: NameSource::Header,
        arguments: Arguments::Json(Dialect::default()),
        trailer: Pattern::default(),
        word: word.clone(),
        hold_cap: 8192,
    });
    Format::new("gpt-oss test template")
        .terminal("analysis", "<|channel|>analysis<|message|>")
        .terminal("final", "<|channel|>final<|message|>")
        .terminal("end", "<|end|>")
        .terminal("call_open", "<|channel|>commentary to=functions.")
        .terminal("call_close", "<|call|>")
        .state("outside", Emits::Content)
        .state("reasoning", Emits::Reasoning)
        .state("content", Emits::Content)
        .state("call", Emits::Arguments)
        .transition("outside", "analysis", "reasoning")
        .transition("outside", "final", "content")
        .transition("reasoning", "end", "outside")
        .transition("content", "end", "outside")
        .transition("outside", "call_open", "call")
        .transition("call", "call_close", "outside")
        .calls(CallSyntax::Shaped(shape))
        .framing("outside")
        .closes_at_stop("call")
        .turn_anchor("<|start|>assistant")
        .trims("reasoning")
        .trims("content")
        .stop_tokens(["<|return|>", "<|endoftext|>", "<|call|>"])
}

/// The stop tokens are those of `google/gemma-4-31B-it`; `<turn|>` and `<eos>` are no terminals
/// here, and a stream that does not stop on `<|tool_response>` carries it, so a row back into the
/// content drops the marker.
fn gemma4() -> Format {
    Format::new("gemma 4 template")
        .terminal("think_open", "<|channel>thought\n")
        .terminal("think_close", "<channel|>")
        .terminal("call_open", "<|tool_call>")
        .terminal("call_close", "<tool_call|>")
        .terminal("response_open", "<|tool_response>")
        .state("content", Emits::Content)
        .state("reasoning", Emits::Reasoning)
        .state("call", Emits::Arguments)
        .transition("content", "think_open", "reasoning")
        .transition("reasoning", "think_close", "content")
        .transition("content", "call_open", "call")
        .transition("call", "call_close", "content")
        .transition("content", "response_open", "content")
        .calls(CallSyntax::Gemma(symphony::gemma::Spelling::GEMMA4))
        .turn_anchor("<|turn>model\n")
        .turn_anchor("<tool_response|>")
        .trims("content")
        .trims("reasoning")
        .stop_tokens(["<eos>", "<turn|>", "<|tool_response>"])
}

fn ernie() -> Format {
    Format::new("ernie test template")
        .terminal("think_open", "<think>")
        .terminal("think_close", "</think>")
        .terminal("answer_open", "<response>\n")
        .terminal("answer_close", "</response>")
        .terminal("call_open", "<tool_call>")
        .terminal("call_close", "</tool_call>")
        .state("outside", Emits::Content)
        .state("reasoning", Emits::Reasoning)
        .state("content", Emits::Content)
        .state("call", Emits::Arguments)
        .transition("outside", "think_open", "reasoning")
        .transition("reasoning", "think_close", "outside")
        .transition("outside", "answer_open", "content")
        .transition("content", "answer_close", "outside")
        .transition("outside", "call_open", "call")
        .transition("call", "call_close", "outside")
        .calls(CallSyntax::Json)
        .framing("outside")
        .turn_anchor("Assistant:")
        .starts_in("reasoning")
        .trims("reasoning")
        .trims("content")
        .stop_tokens(["</s>"])
}

/// `<|end_message|>` ends a message inside the turn; the stop token
/// `<|content_model_end_sampling|>` ends the turn and is not a terminal here.
fn inkling() -> Format {
    Format::new("inkling test template")
        .terminal("thought", "<|content_thinking|>")
        .terminal("answer", "<|content_text|>")
        .terminal("call", "<|content_invoke_tool_json|>")
        .terminal("end", "<|end_message|>")
        .state("outside", Emits::Content)
        .state("reasoning", Emits::Reasoning)
        .state("content", Emits::Content)
        .state("calls", Emits::Arguments)
        .transition("outside", "thought", "reasoning")
        .transition("outside", "answer", "content")
        .transition("outside", "call", "calls")
        .transition("reasoning", "end", "outside")
        .transition("content", "end", "outside")
        .transition("calls", "end", "outside")
        .calls(CallSyntax::Json)
        .framing("outside")
        .turn_anchor("<|message_model|>")
        .stop_tokens(["<|content_model_end_sampling|>"])
}

fn run(class: Class, min: u16, greedy: bool, capture: Option<Slot>) -> Atom {
    Atom::Run {
        class,
        min,
        max: None,
        greedy,
        capture,
    }
}

fn none_of(chars: &str) -> Class {
    Class::new(chars.chars().map(|c| (c, c)), true)
}

#[expect(
    clippy::panic,
    clippy::expect_used,
    reason = "a fixture that cannot be read ends the test with its path"
)]
fn python_space(patterns: &Path) -> Class {
    let path = patterns.join("classes.json");
    let text = fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let tables: Value = serde_json::from_str(&text).expect("classes.json");
    let ranges = tables["space"]
        .as_array()
        .expect("the space table")
        .iter()
        .map(|range| {
            let mut chars = range.as_str().expect("a range").chars();
            match (chars.next(), chars.next(), chars.next()) {
                (Some(first), Some(last), None) => (first, last),
                _ => panic!("a range is two characters: {range}"),
            }
        });
    Class::new(ranges, false)
}

fn muse(word: &Class) -> Format {
    let any = Class::any();
    let shape = shape::intern(CallShape {
        header: Pattern(
            [
                Atom::Boundary,
                run(none_of(">"), 0, false, None),
                Atom::Boundary,
                Atom::Lit("name=\"".into()),
                run(none_of("\""), 1, true, Some(Slot::Name)),
                Atom::Lit("\">".into()),
            ]
            .into(),
        ),
        name: NameSource::Header,
        arguments: Arguments::Params {
            tag: Pattern(
                [
                    Atom::Lit("<atem:parameter".into()),
                    Atom::Boundary,
                    run(none_of(">"), 0, false, None),
                    Atom::Boundary,
                    Atom::Lit("name=\"".into()),
                    run(none_of("\""), 1, true, Some(Slot::Key)),
                    Atom::Lit("\"".into()),
                    run(none_of(">"), 0, false, None),
                    Atom::Lit(">".into()),
                    run(any, 0, false, Some(Slot::Value)),
                ]
                .into(),
            ),
            ends: [End {
                consume: Pattern([Atom::Lit("</atem:parameter>".into())].into()),
                ahead: Pattern::default(),
            }]
            .into(),
            values: ValueParser::Json {
                dialect: Dialect::default(),
                allow_non_json: true,
                strip: true,
            },
        },
        trailer: Pattern::default(),
        word: word.clone(),
        hold_cap: 8192,
    });
    Format::new("muse glimmer template")
        .terminal("thought", "to=self<|message|>")
        .terminal("answer", "to=user<|message|>")
        .terminal("eot", "<|eot|>")
        .terminal("eom", "<|eom|>")
        .terminal("call_open", "<atem:invoke")
        .terminal("call_close", "</atem:invoke>")
        .state("outside", Emits::Content)
        .state("reasoning", Emits::Reasoning)
        .state("content", Emits::Content)
        .state("call", Emits::Arguments)
        .transition("outside", "thought", "reasoning")
        .transition("outside", "answer", "content")
        .transition("reasoning", "eom", "outside")
        .transition("content", "eot", "outside")
        .transition("content", "eom", "outside")
        .transition("outside", "call_open", "call")
        .transition("call", "call_close", "outside")
        .calls(CallSyntax::Shaped(shape))
        .framing("outside")
        .turn_anchor("<|start|>assistant")
        .trims("reasoning")
        .trims("content")
        .stop_tokens(["<|end_of_text|>", "<|eot|>"])
}

fn serve_qwen3_5(word: &Class, space: &Class) -> Format {
    let name = none_of(">\n");
    let shape = shape::intern(CallShape {
        header: Pattern(
            [
                run(space.clone(), 0, true, None),
                Atom::Lit("<function=".into()),
                run(name.clone(), 1, true, Some(Slot::Name)),
                Atom::Lit(">".into()),
            ]
            .into(),
        ),
        name: NameSource::Header,
        arguments: Arguments::Params {
            tag: Pattern(
                [
                    Atom::Lit("<parameter=".into()),
                    run(name, 1, true, Some(Slot::Key)),
                    Atom::Lit(">".into()),
                    run(space.clone(), 0, true, None),
                    run(Class::any(), 0, false, Some(Slot::Value)),
                ]
                .into(),
            ),
            ends: [End {
                consume: Pattern(
                    [
                        run(space.clone(), 0, true, None),
                        Atom::Lit("</parameter>".into()),
                    ]
                    .into(),
                ),
                ahead: Pattern::default(),
            }]
            .into(),
            values: ValueParser::Raw,
        },
        trailer: Pattern(
            [
                Atom::Lit("</function>".into()),
                run(space.clone(), 0, true, None),
            ]
            .into(),
        ),
        word: word.clone(),
        hold_cap: 8192,
    });
    Format::new("qwen 3.5 serve template")
        .terminal("think_open", "<think>")
        .terminal("think_close", "</think>")
        .terminal("call_open", "<tool_call>")
        .terminal("call_close", "</tool_call>")
        .state("content", Emits::Content)
        .state("reasoning", Emits::Reasoning)
        .state("call", Emits::Arguments)
        .transition("content", "think_open", "reasoning")
        .transition("reasoning", "think_close", "content")
        .transition("content", "call_open", "call")
        .transition("call", "call_close", "content")
        .calls(CallSyntax::Shaped(shape))
        .turn_anchor("<|im_start|>assistant\n")
        .trims("content")
        .trims("reasoning")
        .stop_tokens(["<|im_end|>", "<|endoftext|>"])
}

fn weather() -> Declared {
    Declared::of(&[Tool {
        tool_type: "function".to_string(),
        function: Function {
            name: "get_weather".to_string(),
            description: None,
            parameters: Some(json!({"type": "object", "properties": {
                "city": {"type": "string"},
                "days": {"type": "integer"},
            }})),
            strict: None,
            extra: Default::default(),
        },
    }])
}

/// The stop decoder hides `<|return|>`, which transformers' parser would keep in the first two
/// answers; calls end at `<|call|>`, which the stream's stop stands for.
const GPT_OSS: &[Case] = &[
    Case {
        prompt: "<|start|>user<|message|>Weather in Paris?<|end|><|start|>assistant",
        output: "<|channel|>analysis<|message|>Need the weather.<|end|><|start|>assistant\
                 <|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>\
                 {\"city\": \"Paris\"}",
        finish: EngineFinish::Stop,
        reasoning: Some("Need the weather."),
        content: None,
        calls: &[("get_weather", "{\"city\": \"Paris\"}")],
    },
    Case {
        prompt: "<|start|>assistant",
        output: "<|channel|>commentary to=functions.get_weather<|message|>{\"city\": \"Paris\", \
                 \"days\": 3}",
        finish: EngineFinish::Stop,
        reasoning: None,
        content: None,
        calls: &[("get_weather", "{\"city\": \"Paris\", \"days\": 3}")],
    },
    Case {
        prompt: "<|start|>assistant",
        output: "<|channel|>commentary to=functions.get_weather json<|message|>{}",
        finish: EngineFinish::Stop,
        reasoning: None,
        content: None,
        calls: &[("get_weather", "{}")],
    },
    Case {
        prompt: "<|start|>assistant",
        output: "<|channel|>final<|message|>Checking.<|end|><|start|>assistant<|channel|>\
                 commentary to=functions.lookup <|constrain|>json<|message|> {\"q\": [1, 2.5, \
                 null]} ",
        finish: EngineFinish::Stop,
        reasoning: None,
        content: Some("Checking."),
        calls: &[("lookup", "{\"q\": [1, 2.5, null]}")],
    },
    Case {
        prompt: "<|start|>assistant",
        output: "<|channel|>commentary to=functions.<|channel|>final<|message|>Hi",
        finish: EngineFinish::Stop,
        reasoning: None,
        content: Some("Hi"),
        calls: &[],
    },
    Case {
        prompt: "<|start|>user<|message|>Weather?<|end|><|start|>assistant",
        output: "<|channel|>analysis<|message|>User asks for the weather.<|end|><|start|>\
                 assistant<|channel|>final<|message|>It is sunny.",
        finish: EngineFinish::Stop,
        reasoning: Some("User asks for the weather."),
        content: Some("It is sunny."),
        calls: &[],
    },
    Case {
        prompt: "<|start|>assistant",
        output: "<|channel|>analysis<|message|>\n  Plan.  \n<|end|><|start|>assistant<|channel|>\
                 final<|message|> Hi! \n",
        finish: EngineFinish::Stop,
        reasoning: Some("Plan."),
        content: Some("Hi!"),
        calls: &[],
    },
    Case {
        prompt: "<|start|>assistant",
        output: "Stray text<|channel|>final<|message|>Hi<|end|>more stray",
        finish: EngineFinish::Stop,
        reasoning: None,
        content: Some("Hi"),
        calls: &[],
    },
    Case {
        prompt: "<|start|>assistant",
        output: "<|channel|>analysis<|message|>Plan.<|end|><|start|>assistant<|chan",
        finish: EngineFinish::Length,
        reasoning: Some("Plan."),
        content: None,
        calls: &[],
    },
    Case {
        prompt: "hello ",
        output: "<|channel|>final<|message|>Hi",
        finish: EngineFinish::Stop,
        reasoning: None,
        content: Some("Hi"),
        calls: &[],
    },
    Case {
        prompt: "<|start|>assistant<|channel|>final<|message|>  ",
        output: " more.",
        finish: EngineFinish::Stop,
        reasoning: None,
        content: Some("more."),
        calls: &[],
    },
];

const GEMMA4: &[Case] = &[
    Case {
        prompt: "<|turn>user\nWeather?<turn|>\n<|turn>model\n",
        output: "<|channel>thought\nThe user wants the weather.\n<channel|><|tool_call>\
                 call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>",
        finish: EngineFinish::Stop,
        reasoning: Some("The user wants the weather."),
        content: None,
        calls: &[("get_weather", "{\"city\":\"Paris\"}")],
    },
    Case {
        prompt: "<|turn>model\n",
        output: "\n\nIt is sunny.\n\n",
        finish: EngineFinish::Stop,
        reasoning: None,
        content: Some("It is sunny."),
        calls: &[],
    },
    Case {
        prompt: "<|turn>model\n<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>\
                 <|tool_response>response:get_weather{temp:20}<tool_response|>",
        output: "It is 20 degrees.",
        finish: EngineFinish::Stop,
        reasoning: None,
        content: Some("It is 20 degrees."),
        calls: &[],
    },
    Case {
        prompt: "<|turn>model\n<|tool_call>call:f{}<tool_call|><|tool_response>\
                 response:f{}<tool_response|>Done.<turn|>\n<|turn>user\nThanks<turn|>\n<|turn>\
                 model\n",
        output: "Hello.",
        finish: EngineFinish::Stop,
        reasoning: None,
        content: Some("Hello."),
        calls: &[],
    },
    Case {
        prompt: "<|turn>model\n",
        output: "Let me check.\n<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>,\
                 days:3}<tool_call|>",
        finish: EngineFinish::Stop,
        reasoning: None,
        content: Some("Let me check."),
        calls: &[("get_weather", "{\"city\":\"Paris\",\"days\":3}")],
    },
    Case {
        prompt: "<|turn>model\n",
        output: "<|channel>thought\nPlan <|tool_call>call:f{}<tool_call|> more<channel|>Done",
        finish: EngineFinish::Stop,
        reasoning: Some("Plan <|tool_call>call:f{}<tool_call|> more"),
        content: Some("Done"),
        calls: &[],
    },
    Case {
        prompt: "<|turn>model\n<|tool_call>call:f{}<tool_call|><|tool_response>\
                 response:f{}<tool_response|><|channel>thought\n",
        output: "Plan.\n<channel|>Answer.",
        finish: EngineFinish::Stop,
        reasoning: Some("Plan."),
        content: Some("Answer."),
        calls: &[],
    },
    Case {
        prompt: "<|turn>model\n",
        output: "\u{a0}\u{1c}Hi\u{2003}there\u{2003}\u{1f}",
        finish: EngineFinish::Stop,
        reasoning: None,
        content: Some("Hi\u{2003}there"),
        calls: &[],
    },
];

const ERNIE: &[Case] = &[
    Case {
        prompt: "User: Weather?\nAssistant:",
        output: "The user is asking about the weather in Paris today. Let me check the available \
                 tools.\n</think>\n\n<tool_call>\n{\"name\": \"get_current_temperature\", \
                 \"arguments\": {\"location\": \"Paris\"}}\n</tool_call>\n",
        finish: EngineFinish::Stop,
        reasoning: Some(
            "The user is asking about the weather in Paris today. Let me check the \
             available tools.",
        ),
        content: None,
        calls: &[("get_current_temperature", "{\"location\":\"Paris\"}")],
    },
    Case {
        prompt: "User: Hi! How are you?\nAssistant:",
        output:
            "The user just greeted me.\n\nFirst, I'll say hello back.\n</think>\n\n<response>\n\
             Hello! I'm doing well, thank you for asking.\n</response>\n",
        finish: EngineFinish::Stop,
        reasoning: Some("The user just greeted me.\n\nFirst, I'll say hello back."),
        content: Some("Hello! I'm doing well, thank you for asking."),
        calls: &[],
    },
    Case {
        prompt: "Assistant:",
        output: "<think>some deliberation here</think>\n\n<tool_call>\n{\"name\": \
                 \"get_current_temperature\", \"arguments\": {\"location\": \"Paris\"}}\n\
                 </tool_call>\n",
        finish: EngineFinish::Stop,
        reasoning: Some("<think>some deliberation here"),
        content: None,
        calls: &[("get_current_temperature", "{\"location\":\"Paris\"}")],
    },
    Case {
        prompt: "Assistant:",
        output: "<response>\nHello!\n</response>",
        finish: EngineFinish::Stop,
        reasoning: None,
        content: Some("Hello!"),
        calls: &[],
    },
    Case {
        prompt: "Assistant:",
        output: "</think>\n<response>\nHi\n</response>",
        finish: EngineFinish::Stop,
        reasoning: None,
        content: Some("Hi"),
        calls: &[],
    },
    Case {
        prompt: "Assistant: ",
        output: "<response>\nHi\n</response>",
        finish: EngineFinish::Stop,
        reasoning: Some("<response>\nHi\n</response>"),
        content: None,
        calls: &[],
    },
    Case {
        prompt: "Assistant:",
        output: "<response>\nHi\n</response><think>More.</think>",
        finish: EngineFinish::Stop,
        reasoning: Some("More."),
        content: Some("Hi"),
        calls: &[],
    },
];

const INKLING: &[Case] = &[
    Case {
        prompt: "<|message_system|><|content_text|>Be brief.<|end_message|><|message_model|>",
        output: "<|content_thinking|>Consider the weather.<|end_message|><|message_model|>\
                 <|content_thinking|> Tokyo, probably.<|end_message|><|message_model|>\
                 <|content_text|>Checking the weather now.<|end_message|><|message_model|>\
                 get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\
                 \"args\":{\"city\":\"Tokyo\",\"units\":\"C\"}}<|end_message|>",
        finish: EngineFinish::Stop,
        reasoning: Some("Consider the weather. Tokyo, probably."),
        content: Some("Checking the weather now."),
        calls: &[("get_weather", "{\"city\":\"Tokyo\",\"units\":\"C\"}")],
    },
    Case {
        prompt: "<|message_model|>",
        output: "<|content_text|> A <|end_message|><|message_model|><|content_text|> B \
                 <|end_message|>",
        finish: EngineFinish::Stop,
        reasoning: None,
        content: Some(" A  B "),
        calls: &[],
    },
    Case {
        prompt: "<|message_model|>",
        output: "<|content_thinking|>one <|end_message|><|message_model|><|content_thinking|>\
                 two<|end_message|><|message_model|><|content_text|>\nHi\n<|end_message|>",
        finish: EngineFinish::Stop,
        reasoning: Some("one two"),
        content: Some("\nHi\n"),
        calls: &[],
    },
    Case {
        prompt: "<|message_model|>",
        output: "stray <|message_model|>author<|content_text|>Hi<|end_message|> tail",
        finish: EngineFinish::Stop,
        reasoning: None,
        content: Some("Hi"),
        calls: &[],
    },
];

const MUSE: &[Case] = &[
    Case {
        prompt: "<|start|>user<|message|>Weather?<|eot|><|start|>assistant",
        output: "to=self<|message|>Plan.<|eom|><|start|>assistant<atem:invoke \
                 name=\"get_weather\"><atem:parameter name=\"city\">Paris</atem:parameter>\
                 <atem:parameter name=\"days\">3</atem:parameter></atem:invoke>",
        finish: EngineFinish::Stop,
        reasoning: Some("Plan."),
        content: None,
        calls: &[("get_weather", "{\"city\": \"Paris\", \"days\": 3}")],
    },
    Case {
        prompt: "<|start|>assistant",
        output: "<atem:invoke id=\"1\" name=\"lookup\"><atem:parameter type=\"string\" \
                 name=\"q\">x y</atem:parameter> <atem:parameter name=\"ids\">[1, 2]\
                 </atem:parameter></atem:invoke>",
        finish: EngineFinish::Stop,
        reasoning: None,
        content: None,
        calls: &[("lookup", "{\"q\": \"x y\", \"ids\": [1, 2]}")],
    },
    Case {
        prompt: "<|start|>assistant",
        output: "<atem:invoke id=\"1\">text</atem:invoke> to=user<|message|>Hi<|eot|>",
        finish: EngineFinish::Stop,
        reasoning: None,
        content: Some("Hi"),
        calls: &[],
    },
    Case {
        prompt: "<|start|>assistant",
        output: "<atem:invoke name=\"f\"><atem:parameter name=\"o\">{\"a\": true}\
                 </atem:parameter><atem:parameter name=\"p\">plain words</atem:parameter>\
                 </atem:invoke><atem:invoke name=\"g\"></atem:invoke>",
        finish: EngineFinish::Stop,
        reasoning: None,
        content: None,
        calls: &[
            ("f", "{\"o\": {\"a\": true}, \"p\": \"plain words\"}"),
            ("g", "{}"),
        ],
    },
    Case {
        prompt: "<|start|>assistant",
        output: "<atem:invoke name=\"f\"><atem:parameters name=\"x\">1</atem:parameter>\
                 <atem:parameter name=\"y\">2</atem:parameter></atem:invoke>",
        finish: EngineFinish::Stop,
        reasoning: None,
        content: None,
        calls: &[("f", "{\"y\": 2}")],
    },
    Case {
        prompt: "<|start|>user<|message|>Weather?<|eot|><|start|>assistant",
        output: "to=self<|message|>Plan the answer.<|eom|><|start|>assistant to=user<|message|>It \
                 is sunny.",
        finish: EngineFinish::Stop,
        reasoning: Some("Plan the answer."),
        content: Some("It is sunny."),
        calls: &[],
    },
    Case {
        prompt: "<|start|>assistant",
        output: " junk to=user<|message|>\nHi\n",
        finish: EngineFinish::Stop,
        reasoning: None,
        content: Some("Hi"),
        calls: &[],
    },
    Case {
        prompt: "<|start|>assistant",
        output: " to=self<|message|> think <|eom|>",
        finish: EngineFinish::Stop,
        reasoning: Some("think"),
        content: None,
        calls: &[],
    },
];

const SERVE_QWEN3_5: &[Case] = &[
    Case {
        prompt: "<|im_start|>user\nWeather?<|im_end|>\n<|im_start|>assistant\n",
        output: "<think>\nThe user wants the weather.\n</think>\n\nLet me check.\n<tool_call>\n\
                 <function=get_weather>\n<parameter=city>\nParis\n</parameter>\n\
                 <parameter=days>\n3\n</parameter>\n</function>\n</tool_call>",
        finish: EngineFinish::Stop,
        reasoning: Some("The user wants the weather."),
        content: Some("Let me check."),
        calls: &[("get_weather", "{\"city\": \"Paris\", \"days\": 3}")],
    },
    Case {
        prompt: "<|im_start|>assistant\n",
        output: "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n\
                 </function>\n</tool_call>\n<tool_call>\n<function=get_weather>\n\
                 <parameter=city>\nRome\n</parameter>\n</function>\n</tool_call>",
        finish: EngineFinish::Stop,
        reasoning: None,
        content: None,
        calls: &[
            ("get_weather", "{\"city\": \"Paris\"}"),
            ("get_weather", "{\"city\": \"Rome\"}"),
        ],
    },
    Case {
        prompt: "<|im_start|>assistant\n",
        output: "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n\
                 </tool_call>\nMore text</function></tool_call>",
        finish: EngineFinish::Stop,
        reasoning: None,
        content: None,
        calls: &[("get_weather", "{\"city\": \"Paris\"}")],
    },
    Case {
        prompt: "<|im_start|>assistant\n",
        output: "<tool_call>\nnot a function</tool_call>Hi",
        finish: EngineFinish::Stop,
        reasoning: None,
        content: Some("<tool_call>\nnot a function</tool_call>Hi"),
        calls: &[],
    },
    Case {
        prompt: "<|im_start|>assistant\n",
        output: "<tool_call>\n<function=get_weather>\nnoise <parameter=city>  Paris  </parameter> \
                 junk <parameter=days>4</parameter></function>\n</tool_call>",
        finish: EngineFinish::Stop,
        reasoning: None,
        content: None,
        calls: &[("get_weather", "{\"city\": \"Paris\", \"days\": 4}")],
    },
    Case {
        prompt: "<|im_start|>assistant\n",
        output: "<tool_call>\n<function=get weather>\n<parameter=city>\nParis\n</parameter>\n\
                 </function>\n</tool_call>",
        finish: EngineFinish::Stop,
        reasoning: None,
        content: None,
        calls: &[("get weather", "{\"city\": \"Paris\"}")],
    },
    Case {
        prompt: "<|im_start|>assistant\n",
        output: "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n\
                 <parameter=city>\nRome\n</parameter>\n</function>\n</tool_call>",
        finish: EngineFinish::Stop,
        reasoning: None,
        content: None,
        calls: &[("get_weather", "{\"city\": \"Rome\"}")],
    },
    Case {
        prompt: "<|im_start|>assistant\n",
        output: "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</function>\n\
                 </tool_call>",
        finish: EngineFinish::Stop,
        reasoning: None,
        content: None,
        calls: &[("get_weather", "{}")],
    },
    Case {
        prompt: "<|im_start|>assistant\n<think>\n",
        output: "plan\n</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=days>\n\
                 </parameter>\n<parameter=city>\nNew\nYork\n</parameter>\n</function>\n\
                 </tool_call>",
        finish: EngineFinish::Stop,
        reasoning: Some("plan"),
        content: None,
        calls: &[("get_weather", "{\"days\": \"\", \"city\": \"New\\nYork\"}")],
    },
];

fn check(name: &str, format: &Format, case: &Case) {
    check_declared(name, format, case, &Declared::default());
}

#[expect(
    clippy::panic,
    clippy::expect_used,
    reason = "a check that fails fails the test that runs it"
)]
fn check_declared(name: &str, format: &Format, case: &Case, declared: &Declared) {
    for (plan, cuts) in chunkings(case.output, usize::MAX) {
        let mut parser = Engine::new(format.clone(), declared.clone());
        let events = replay_after(
            &mut parser as &mut dyn Parser,
            case.prompt,
            case.output,
            &cuts,
            &case.finish,
            false,
        )
        .unwrap_or_else(|e| panic!("{name}: {:?}: {e}", case.output));
        let place = || format!("{name}: {:?} after {:?}, {plan}", case.output, case.prompt);
        let conserved: String = events.iter().map(bytes_of).collect();
        assert_eq!(conserved, case.output, "{}", place());
        let message = adapt::chat::message(0, &events).message;
        assert_eq!(
            message.reasoning_content.as_deref(),
            case.reasoning,
            "{}",
            place()
        );
        assert_eq!(message.content.as_deref(), case.content, "{}", place());
        let calls: Vec<(String, Value)> = message
            .tool_calls
            .unwrap_or_default()
            .into_iter()
            .map(|call| {
                let arguments = call.function.arguments.unwrap_or_default();
                let value = serde_json::from_str(&arguments)
                    .unwrap_or_else(|e| panic!("{}: arguments {arguments:?}: {e}", place()));
                (call.function.name, value)
            })
            .collect();
        let expected: Vec<(String, Value)> = case
            .calls
            .iter()
            .map(|(name, arguments)| {
                let value = serde_json::from_str(arguments).expect("recorded arguments");
                (name.to_string(), value)
            })
            .collect();
        assert_eq!(calls, expected, "{}", place());
    }
}

#[test]
fn gpt_oss_test_template_reads_as_hugging_face_reads_it() {
    let Some((word, _)) = classes() else {
        return;
    };
    let format = gpt_oss(&word);
    for case in GPT_OSS {
        check("gpt-oss", &format, case);
    }
}

#[test]
fn gemma4_template_reads_as_hugging_face_reads_it() {
    let format = gemma4();
    for case in GEMMA4 {
        check("gemma 4", &format, case);
    }
}

#[test]
fn ernie_test_template_reads_as_hugging_face_reads_it() {
    let format = ernie();
    for case in ERNIE {
        check("ernie", &format, case);
    }
}

#[test]
fn inkling_test_template_reads_as_hugging_face_reads_it() {
    let format = inkling();
    for case in INKLING {
        check("inkling", &format, case);
    }
}

#[test]
fn muse_glimmer_template_reads_as_hugging_face_reads_it() {
    let Some((word, _)) = classes() else {
        return;
    };
    let format = muse(&word);
    for case in MUSE {
        check("muse", &format, case);
    }
}

#[test]
fn qwen3_5_serve_template_reads_as_hugging_face_reads_it() {
    let Some((word, space)) = classes() else {
        return;
    };
    let (format, declared) = (serve_qwen3_5(&word, &space), weather());
    for case in SERVE_QWEN3_5 {
        check_declared("qwen 3.5 serve", &format, case, &declared);
    }
}

#[test]
fn a_field_written_twice_reads_as_both_stays() {
    // Hugging Face's parser keeps the last stay ("there") when the content's own close sits between
    // two stays; a stream has sent the first by then, so the table reads both, trimmed.
    check(
        "gemma 4",
        &gemma4(),
        &Case {
            prompt: "<|turn>model\n",
            output: "Hi <|tool_response> there",
            finish: EngineFinish::Stop,
            reasoning: None,
            content: Some("Hithere"),
            calls: &[],
        },
    );
}

#[test]
fn every_table_here_is_valid_and_names_its_stop_tokens() {
    for (format, stops) in [
        (gemma4(), &["<|tool_response>"][..]),
        (ernie(), &[][..]),
        (inkling(), &[][..]),
    ] {
        assert_eq!(format.validate(), Ok(()), "{}", format.name());
        for stop in stops {
            assert!(format.is_stop_token(stop), "{}: {stop}", format.name());
        }
    }
    assert!(!gemma4().is_stop_token("<turn|>"));
    assert!(!inkling().is_stop_token("<|end_message|>"));
    let Some((word, space)) = classes() else {
        return;
    };
    for (format, stops) in [
        (gpt_oss(&word), &[][..]),
        (muse(&word), &["<|eot|>"][..]),
        (serve_qwen3_5(&word, &space), &[][..]),
    ] {
        assert_eq!(format.validate(), Ok(()), "{}", format.name());
        for stop in stops {
            assert!(format.is_stop_token(stop), "{}: {stop}", format.name());
        }
    }
    assert!(gpt_oss(&word).is_stop_token("<|call|>"));
    assert!(!gpt_oss(&word).is_stop_token("<|return|>"));
    assert!(!muse(&word).is_stop_token("<|eom|>"));
}

fn written(segments: impl IntoIterator<Item = Segment>) -> Written {
    Written(segments.into_iter().collect())
}

fn piece(text: &str) -> Segment {
    Segment::Lit(text.into())
}

fn muse_layout() -> Layout {
    Layout {
        call: CallLayout {
            lead: written([
                piece(" to="),
                Segment::Slot(Slot::Name),
                piece("<|message|><atem:function_calls>\n"),
            ]),
            header: written([piece(" name=\""), Segment::Slot(Slot::Name), piece("\">")]),
            before: "\n".into(),
            parameter: written([
                piece("<atem:parameter name=\""),
                Segment::Slot(Slot::Key),
                piece("\">"),
                Segment::Slot(Slot::Value),
                piece("</atem:parameter>"),
            ]),
            between: "\n".into(),
            after: "\n".into(),
            trailer: "".into(),
            close: Some("</atem:invoke>".into()),
        },
        between_calls: Some("\n</atem:function_calls><|eom|><|start|>assistant".into()),
        after_calls: "\n</atem:function_calls>".into(),
        values: Spellings::default(),
        thought: Some(Message {
            before: " ".into(),
            after: "<|start|>assistant".into(),
            stops: false,
            close: Some("<|eom|>".into()),
        }),
        answer: Some(Message {
            before: " ".into(),
            after: "".into(),
            stops: true,
            close: None,
        }),
    }
}

fn serve_qwen3_5_layout() -> Layout {
    Layout {
        call: CallLayout {
            lead: Written::default(),
            header: written([piece("\n<function="), Segment::Slot(Slot::Name), piece(">")]),
            before: "\n".into(),
            parameter: written([
                piece("<parameter="),
                Segment::Slot(Slot::Key),
                piece(">\n"),
                Segment::Slot(Slot::Value),
                piece("\n</parameter>"),
            ]),
            between: "\n".into(),
            after: "\n".into(),
            trailer: "</function>\n".into(),
            close: Some("</tool_call>".into()),
        },
        between_calls: Some("\n".into()),
        after_calls: "".into(),
        values: Spellings {
            words: Words::Python,
            nested: Nested::Json,
        },
        thought: Some(Message {
            before: "".into(),
            after: "\n\n".into(),
            stops: false,
            close: Some("</think>".into()),
        }),
        answer: Some(Message {
            before: "".into(),
            after: "".into(),
            stops: true,
            close: None,
        }),
    }
}

fn probe_tools() -> Vec<Tool> {
    let tool = |name: &str, parameters: Value| Tool {
        tool_type: "function".to_string(),
        function: Function {
            name: name.to_string(),
            description: None,
            parameters: Some(parameters),
            strict: None,
            extra: Default::default(),
        },
    };
    vec![
        tool(
            "fn_alpha",
            json!({
                "type": "object",
                "properties": {
                    "s": {"type": "string"},
                    "i": {"type": "integer"},
                    "n": {"type": "number"},
                    "b": {"type": "boolean"},
                    "a": {"type": "array", "items": {"type": "integer"}},
                    "o": {"type": "object"},
                    "z": {"type": "string", "nullable": true},
                },
                "required": ["s", "i", "n", "b", "a", "o", "z"],
            }),
        ),
        tool(
            "fn_beta",
            json!({
                "type": "object",
                "properties": {"q": {"type": "string"}},
                "required": ["q"],
            }),
        ),
    ]
}

fn probe_calls(both: bool) -> Value {
    let alpha = json!({"name": "fn_alpha", "arguments": {
        "s": "sigma", "i": 42, "n": 2.5, "b": true, "a": [1, 2], "o": {"m": "mu"}, "z": null,
    }});
    let beta = json!({"name": "fn_beta", "arguments": {"q": "kappa"}});
    if both {
        json!([alpha, beta])
    } else {
        json!([alpha])
    }
}

const MUSE_CALLS: &str = " to=fn_alpha<|message|><atem:function_calls>\n<atem:invoke \
     name=\"fn_alpha\">\n<atem:parameter name=\"s\">sigma</atem:parameter>\n<atem:parameter \
     name=\"i\">42</atem:parameter>\n<atem:parameter name=\"n\">2.5</atem:parameter>\n\
     <atem:parameter name=\"b\">true</atem:parameter>\n<atem:parameter name=\"a\">[1, \
     2]</atem:parameter>\n<atem:parameter name=\"o\">{\"m\": \"mu\"}</atem:parameter>\n\
     <atem:parameter name=\"z\">null</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\
     <|eom|><|start|>assistant to=fn_beta<|message|><atem:function_calls>\n<atem:invoke \
     name=\"fn_beta\">\n<atem:parameter name=\"q\">kappa</atem:parameter>\n</atem:invoke>\n\
     </atem:function_calls>";
const MUSE_ONE_CALL: &str = " to=fn_alpha<|message|><atem:function_calls>\n<atem:invoke \
     name=\"fn_alpha\">\n<atem:parameter name=\"s\">sigma</atem:parameter>\n<atem:parameter \
     name=\"i\">42</atem:parameter>\n<atem:parameter name=\"n\">2.5</atem:parameter>\n\
     <atem:parameter name=\"b\">true</atem:parameter>\n<atem:parameter name=\"a\">[1, \
     2]</atem:parameter>\n<atem:parameter name=\"o\">{\"m\": \"mu\"}</atem:parameter>\n\
     <atem:parameter name=\"z\">null</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
const MUSE_ANSWER: &str = " to=user<|message|>{\"probe\": 1}";
const MUSE_PROMPT: &str = "<|start|>user<|message|>Call the probe tools.<|eot|><|start|>assistant";

const QWEN3_5_CALLS_THINKING: &str = "\n</think>\n\n<tool_call>\n<function=fn_alpha>\n\
     <parameter=s>\nsigma\n</parameter>\n<parameter=i>\n42\n</parameter>\n<parameter=n>\n2.5\n\
     </parameter>\n<parameter=b>\nTrue\n</parameter>\n<parameter=a>\n[1, 2]\n</parameter>\n\
     <parameter=o>\n{\"m\": \"mu\"}\n</parameter>\n<parameter=z>\nNone\n</parameter>\n\
     </function>\n</tool_call>\n<tool_call>\n<function=fn_beta>\n<parameter=q>\nkappa\n\
     </parameter>\n</function>\n</tool_call>";
const QWEN3_5_ANSWER_THINKING: &str = "\n</think>\n\n{\"probe\": 1}";
const QWEN3_5_PROMPT_THINKING: &str =
    "<|im_start|>user\nCall the probe tools.<|im_end|>\n<|im_start|>assistant\n<think>\n";
const QWEN3_5_PROMPT: &str = "<|im_start|>user\nCall the probe tools.<|im_end|>\n\
     <|im_start|>assistant\n<think>\n\n</think>\n\n";

#[expect(
    clippy::expect_used,
    reason = "an output that does not parse fails the test that reads it"
)]
fn read_probe(format: &Format, prompt: &str, output: &str) -> Value {
    let mut parser = Engine::new(format.clone(), Declared::of(&probe_tools()));
    let events = replay_after(
        &mut parser as &mut dyn Parser,
        prompt,
        output,
        &[],
        &EngineFinish::Stop,
        false,
    )
    .expect("a parse");
    let message = adapt::chat::message(0, &events).message;
    let calls: Vec<Value> = message
        .tool_calls
        .unwrap_or_default()
        .into_iter()
        .map(|call| {
            let arguments = call.function.arguments.unwrap_or_default();
            json!({
                "name": call.function.name,
                "arguments": serde_json::from_str::<Value>(&arguments).expect("JSON arguments"),
            })
        })
        .collect();
    json!({
        "reasoning": message.reasoning_content,
        "content": message.content,
        "calls": calls,
    })
}

fn ends(grammar: &Grammar, text: &str, at: usize) -> Vec<usize> {
    let mut found: Vec<usize> = match grammar {
        Grammar::ConstString(literal) | Grammar::Token(literal) => text[at..]
            .starts_with(literal.as_str())
            .then_some(at + literal.len())
            .into_iter()
            .collect(),
        Grammar::AnyText { excludes } => free(text, at, excludes),
        Grammar::JsonSchema { schema, .. } => json_ends(schema, text, at),
        Grammar::Regex(pattern) => regex::Regex::new(&format!(r"\A(?:{pattern})"))
            .ok()
            .and_then(|regex| regex.find(&text[at..]))
            .map(|found| at + found.end())
            .into_iter()
            .collect(),
        Grammar::Ebnf(_) => Vec::new(),
        Grammar::Sequence(parts) => parts.iter().fold(vec![at], |starts, part| {
            starts
                .iter()
                .flat_map(|&start| ends(part, text, start))
                .collect()
        }),
        Grammar::Or(options) => options
            .iter()
            .flat_map(|option| ends(option, text, at))
            .collect(),
        Grammar::Optional(inner) => std::iter::once(at).chain(ends(inner, text, at)).collect(),
        Grammar::Star(inner) => repeated(inner, text, at, 0),
        Grammar::Plus(inner) => repeated(inner, text, at, 1),
        Grammar::Tag(tag) => tag_ends(tag, text, at),
        Grammar::TriggeredTags {
            triggers,
            excludes,
            tags,
            at_least_one,
            stop_after_first,
        } => {
            assert!(excludes.is_empty(), "the walk holds no excluded text out");
            triggered(triggers, tags, *at_least_one, *stop_after_first, text, at)
        }
        Grammar::TagsWithSeparator {
            tags,
            separator,
            at_least_one,
            stop_after_first,
        } => {
            let mut found = if *at_least_one { Vec::new() } else { vec![at] };
            let mut frontier: Vec<usize> = tags
                .iter()
                .flat_map(|tag| tag_ends(tag, text, at))
                .collect();
            while let Some(end) = frontier.pop() {
                if found.contains(&end) {
                    continue;
                }
                found.push(end);
                if *stop_after_first || !text[end..].starts_with(separator.as_str()) {
                    continue;
                }
                let next = end + separator.len();
                frontier.extend(tags.iter().flat_map(|tag| tag_ends(tag, text, next)));
            }
            found
        }
    };
    found.sort_unstable();
    found.dedup();
    found
}

fn free(text: &str, at: usize, excludes: &[String]) -> Vec<usize> {
    let mut found = vec![at];
    for (offset, c) in text[at..].char_indices() {
        let end = at + offset + c.len_utf8();
        if excludes
            .iter()
            .any(|exclude| !exclude.is_empty() && text[at..end].contains(exclude.as_str()))
        {
            break;
        }
        found.push(end);
    }
    found
}

fn json_ends(schema: &Value, text: &str, at: usize) -> Vec<usize> {
    let fits = |value: &Value| match schema.get("type").and_then(Value::as_str) {
        Some("integer") => value.is_i64() || value.is_u64(),
        Some("number") => value.is_number(),
        Some("boolean") => value.is_boolean(),
        Some("string") => value.is_string(),
        Some("array") => value.is_array(),
        Some("object") => value.is_object(),
        Some("null") => value.is_null(),
        _ => true,
    };
    text[at..]
        .char_indices()
        .map(|(offset, c)| at + offset + c.len_utf8())
        .filter(|&end| {
            let candidate = &text[at..end];
            candidate.trim() == candidate
                && serde_json::from_str::<Value>(candidate).is_ok_and(|value| fits(&value))
        })
        .collect()
}

fn repeated(inner: &Grammar, text: &str, at: usize, least: usize) -> Vec<usize> {
    let mut reached: Vec<(usize, usize)> = vec![(at, 0)];
    let mut found = Vec::new();
    while let Some((start, count)) = reached.pop() {
        if count >= least && !found.contains(&start) {
            found.push(start);
        }
        for end in ends(inner, text, start) {
            if end > start && !reached.contains(&(end, count + 1)) && count < 64 {
                reached.push((end, count + 1));
            }
        }
    }
    found
}

fn tag_ends(tag: &Tag, text: &str, at: usize) -> Vec<usize> {
    let begin = Grammar::ConstString(tag.begin.clone());
    let end = match &tag.end {
        Bound::Text(text) => Grammar::ConstString(text.clone()),
        Bound::Texts(texts) => {
            Grammar::Or(texts.iter().cloned().map(Grammar::ConstString).collect())
        }
    };
    ends(
        &Grammar::Sequence(vec![begin, (*tag.content).clone(), end]),
        text,
        at,
    )
}

fn triggered(
    triggers: &[String],
    tags: &[Tag],
    at_least_one: bool,
    stop_after_first: bool,
    text: &str,
    at: usize,
) -> Vec<usize> {
    let tags_from = |start: usize| -> Vec<usize> {
        tags.iter()
            .flat_map(|tag| tag_ends(tag, text, start))
            .collect()
    };
    let mut found: Vec<usize> = Vec::new();
    let mut frontier: Vec<(usize, bool)> = if at_least_one {
        tags_from(at).into_iter().map(|end| (end, true)).collect()
    } else {
        vec![(at, false)]
    };
    let mut seen: Vec<(usize, bool)> = Vec::new();
    while let Some((start, written)) = frontier.pop() {
        if seen.contains(&(start, written)) {
            continue;
        }
        seen.push((start, written));
        if written && stop_after_first {
            found.push(start);
            continue;
        }
        for end in free(text, start, triggers) {
            found.push(end);
            if triggers
                .iter()
                .any(|trigger| text[end..].starts_with(trigger.as_str()))
            {
                frontier.extend(tags_from(end).into_iter().map(|after| (after, true)));
            }
        }
    }
    found
}

fn accepts(grammar: &Grammar, text: &str) -> bool {
    ends(grammar, text, 0).contains(&text.len())
}

#[test]
fn a_required_tag_takes_its_calls_then_words_and_no_call_after_them() {
    const CALL: &str = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
    let tools = [Tool {
        tool_type: "function".to_string(),
        function: Function {
            name: "get_weather".to_string(),
            description: None,
            parameters: Some(json!({
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            })),
            strict: None,
            extra: Default::default(),
        },
    }];
    let format = symphony::formats::Table::Qwen3Tagged.format();
    for start in [
        GrammarStart::Unknown,
        GrammarStart::Either,
        GrammarStart::AfterReasoning,
        GrammarStart::FirstToken,
    ] {
        for (reasoning_open, thought_closed) in [(false, false), (true, false), (false, true)] {
            let before = match (reasoning_open, thought_closed, start) {
                (true, _, GrammarStart::FirstToken) => "\nNo tool fits.\n</think>\n\n",
                (true, ..) | (false, false, GrammarStart::AfterReasoning) => "\n\n",
                _ => "",
            };
            let tag = |one_call| {
                format
                    .grammar_for(
                        &tools,
                        Options {
                            at_least_one: true,
                            reasoning_open,
                            thought_closed,
                            one_call,
                            start,
                        },
                    )
                    .expect("a tag")
            };
            let (required, one) = (tag(false), tag(true));
            let what = format!("{start:?}, thought open {reasoning_open}, closed {thought_closed}");
            assert!(
                accepts(&required, &format!("{before}{CALL}")),
                "{what}: one call"
            );
            assert!(
                accepts(&required, &format!("{before}{CALL}{CALL}")),
                "{what}: two calls"
            );
            assert!(
                accepts(&required, &format!("{before}{CALL}\n{CALL}")),
                "{what}: two calls with the template's spacing"
            );
            assert!(
                accepts(&required, &format!("{before}{CALL}\n")),
                "{what}: the template's spacing before the turn ends"
            );
            assert!(
                accepts(&required, &format!("{before}{CALL}\n\n{CALL}")),
                "{what}: two calls with the two newlines a group's own template writes"
            );
            assert!(
                accepts(&required, &format!("{before}{CALL}\n\n")),
                "{what}: two newlines before the turn ends"
            );
            assert!(
                !accepts(&required, &format!("{before}{CALL}\n\n\n{CALL}")),
                "{what}: three newlines between two calls"
            );
            assert!(
                accepts(&required, &format!("{before}{CALL}\nDone.")),
                "{what}: words after the calls"
            );
            assert!(
                !accepts(&required, &format!("{before}{CALL}\nDone.\n{CALL}")),
                "{what}: a call after words"
            );
            assert!(
                accepts(&one, &format!("{before}{CALL}")),
                "{what}: the one call"
            );
            assert!(
                !accepts(&one, &format!("{before}{CALL}{CALL}")),
                "{what}: a second call"
            );
            if reasoning_open && matches!(start, GrammarStart::Unknown | GrammarStart::Either) {
                let thought = "\nNo tool fits.\n</think>\n\n";
                assert!(
                    accepts(&required, &format!("{thought}{CALL}")),
                    "{what}: a thought, its close, the call"
                );
                assert!(
                    !accepts(&required, &format!("{thought}Prose.\n\n{CALL}")),
                    "{what}: prose between the close and the call"
                );
                assert!(
                    accepts(&required, &format!("Prose.\n\n{CALL}")),
                    "{what}: prose and the call behind a close the engine read"
                );
            }
        }
    }
}

#[test]
fn an_auto_tag_keeps_a_call_inside_its_tag_with_the_thought_open() {
    const CALL: &str = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
    const BAD: &str = "<tool_call>\n<function=get_weather>\n<parameter=bad>1</parameter>\n</function>\n</tool_call>";
    let tools = [Tool {
        tool_type: "function".to_string(),
        function: Function {
            name: "get_weather".to_string(),
            description: None,
            parameters: Some(json!({
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            })),
            strict: None,
            extra: Default::default(),
        },
    }];
    for (name, format) in [
        (
            "qwen3_tagged_direct",
            symphony::formats::Table::Qwen3TaggedDirect.format(),
        ),
        (
            "qwen3_tagged empty after",
            symphony::formats::Table::Qwen3Tagged
                .format()
                .with_thought_after(""),
        ),
    ] {
        for (ro, lead) in [(true, "t</think>"), (false, "")] {
            let auto = format.grammar(&tools, false, ro).expect("a tag");
            assert!(
                !accepts(&auto, &format!("{lead}{BAD}")),
                "{name} ro={ro}: a call past the tag"
            );
            assert!(
                accepts(&auto, &format!("{lead}Sure.{CALL}")),
                "{name} ro={ro}: prose, then a call"
            );
            assert!(
                accepts(&auto, &format!("{lead}Yes.")),
                "{name} ro={ro}: a plain answer"
            );
        }
    }
    let qwen3_one = symphony::formats::Table::Qwen3
        .format()
        .grammar_for(
            &tools,
            Options {
                at_least_one: false,
                reasoning_open: true,
                thought_closed: false,
                one_call: true,
                start: GrammarStart::Unknown,
            },
        )
        .expect("a tag");
    let json_call = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";
    assert!(
        !accepts(&qwen3_one, &format!("Rehearsing {json_call}")),
        "qwen3 one_call: an early call before the separator cannot end the thought"
    );
    assert!(
        accepts(&qwen3_one, &format!("Plan.</think>\n\n{json_call}")),
        "qwen3 one_call: thought, separator, then call"
    );
    assert!(
        accepts(&qwen3_one, "Plan.</think>\n\nDone."),
        "qwen3 one_call: thought, separator, then plain answer"
    );
    let bad_tool =
        "<tool_call>\n{\"name\": \"not_a_tool\", \"arguments\": {\"x\": 1}}\n</tool_call>";
    let bad_args =
        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": \"not_an_object\"}\n</tool_call>";
    let ripple = symphony::formats::Table::Ripple.format();
    for start in [GrammarStart::Unknown, GrammarStart::Either] {
        for one_call in [false, true] {
            let tag = ripple
                .grammar_for(
                    &tools,
                    Options {
                        at_least_one: false,
                        reasoning_open: true,
                        thought_closed: false,
                        one_call,
                        start,
                    },
                )
                .expect("a tag");
            for lead in ["", "plan</think>\n\n"] {
                assert!(
                    !accepts(&tag, &format!("{lead}{bad_tool}")),
                    "ripple {start:?} one={one_call} lead={lead:?}: undeclared tool"
                );
                assert!(
                    !accepts(&tag, &format!("{lead}{bad_args}")),
                    "ripple {start:?} one={one_call} lead={lead:?}: off-schema args"
                );
                assert!(
                    accepts(&tag, &format!("{lead}{json_call}")),
                    "ripple {start:?} one={one_call} lead={lead:?}: valid call"
                );
            }
            assert!(accepts(&tag, "plan</think>\n\nSunny."));
            if one_call {
                assert!(
                    !accepts(&tag, &format!("plan</think>\n\n{json_call}\n{json_call}")),
                    "ripple {start:?} one_call: second call must be refused"
                );
            }
        }
    }
}

const ONE_CALL_OF: &[(&str, &str, &str)] = &[
    (
        "qwen2.5",
        "\n",
        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>",
    ),
    (
        "qwen3_tagged_direct",
        "",
        "<tool_call>\n<function=get_weather>\n<parameter=city>Paris</parameter>\n</function>\n</tool_call>",
    ),
    (
        "qwen3_tagged_direct",
        "",
        "<tool_call><function=get_weather><parameter=city>Paris</parameter></function></tool_call>",
    ),
    (
        "seed_oss",
        "\n",
        "<seed:tool_call>\n<function=get_weather>\n<parameter=city>Paris</parameter>\n</function>\n</seed:tool_call>",
    ),
    (
        "ling",
        "\n",
        "<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n</tool_call>",
    ),
    (
        "iquest",
        "",
        "<iquest_tool_call>get_weather{\"city\": \"Paris\"}</iquest_tool_call>",
    ),
    ("mistral_v13", "", "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}"),
    (
        "minicpm5",
        "\n",
        "<function name=\"get_weather\"><param name=\"city\">Paris</param></function>",
    ),
    (
        "dots3",
        "\n",
        "<dots_function_call>\n<invoke name=\"get_weather\">\n<parameter name=\"city\">\nParis\n</parameter>\n</invoke>\n</dots_function_call>",
    ),
    (
        "gemma4",
        "",
        "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>",
    ),
    (
        "function_gemma",
        "",
        "<start_function_call>call:get_weather{city:<escape>Paris<escape>}<end_function_call>",
    ),
    ("glm", "", "<tool_call>get_weather{\"city\": \"Paris\"}</tool_call>"),
    (
        "glm4",
        "\n",
        "<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n</tool_call>",
    ),
    (
        "longcat",
        "\n",
        "<longcat_tool_call>get_weather\n<longcat_arg_key>city</longcat_arg_key>\n<longcat_arg_value>Paris</longcat_arg_value>\n</longcat_tool_call>",
    ),
];

const ONE_BLOCK_OF: &[(&str, &str, [&str; 3])] = &[
    (
        "deepseek_v3.1",
        "",
        [
            "<｜tool▁calls▁begin｜>",
            "<｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{\"city\": \"Paris\"}<｜tool▁call▁end｜>",
            "<｜tool▁calls▁end｜>",
        ],
    ),
    (
        "deepseek_v3",
        "\n",
        [
            "<｜tool▁calls▁begin｜>",
            "<｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n```json\n{\"city\": \"Paris\"}```<｜tool▁call▁end｜>",
            "<｜tool▁calls▁end｜>",
        ],
    ),
    (
        "hy_v3",
        "\n",
        [
            "<tool_calls>\n",
            "<tool_call>get_weather<tool_sep>\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n</tool_call>",
            "\n</tool_calls>",
        ],
    ),
    (
        "hy4",
        "",
        [
            "<tool_calls:opensource>",
            "<tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Paris</arg_value:opensource></tool_call:opensource>",
            "</tool_calls:opensource>",
        ],
    ),
    (
        "k2_horizon",
        "\n",
        [
            "<ifm|tool_calls>\n",
            "<ifm|tool_call>get_weather\n<ifm|arg_key>city</ifm|arg_key>\n<ifm|arg_value>Paris</ifm|arg_value>\n</ifm|tool_call>",
            "\n</ifm|tool_calls>",
        ],
    ),
];

#[test]
fn a_required_tag_of_a_table_that_says_its_text_between_calls_takes_words_after_closed_calls_only_and_no_call_after_them(
) {
    let tools: [Tool; 1] = [serde_json::from_value(json!({
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }))
    .expect("a tool")];
    let mut wrong = Vec::new();
    let rows = ONE_CALL_OF
        .iter()
        .map(|&(name, between, call)| (name, between, ["", call, ""]))
        .chain(ONE_BLOCK_OF.iter().copied());
    for (name, between, [open, call, close]) in rows {
        let format = symphony::formats::Table::ALL
            .iter()
            .find(|table| table.name() == name)
            .unwrap_or_else(|| panic!("{name}: not a table of the registry"))
            .format();
        let says = format
            .layout()
            .and_then(|layout| layout.between_calls.as_deref());
        if says != Some(between) {
            wrong.push(format!(
                "{name}: its layout says {says:?} between two calls, the list {between:?}"
            ));
        }
        let required = format
            .grammar_for(
                &tools,
                Options {
                    at_least_one: true,
                    ..Options::default()
                },
            )
            .unwrap_or_else(|| panic!("{name}: no tag"));
        let one_call_per_block = open.is_empty();
        let takes_words = one_call_per_block && name != "mistral_v13";
        let apart = if one_call_per_block { between } else { "" };
        let one = format!("{open}{call}{close}");
        let closed_first = !one_call_per_block
            && format
                .grammar_for(
                    &tools,
                    Options {
                        at_least_one: true,
                        one_call: true,
                        ..Options::default()
                    },
                )
                .is_some_and(|one_call| accepts(&one_call, &format!("</think>{one}")));
        for (text, taken, what) in [
            (one.clone(), true, "one call"),
            (
                format!("{open}{call}{between}{call}{close}"),
                true,
                "two calls",
            ),
            (format!("{one}{apart}{one}"), true, "two tags"),
            (
                format!("{one}{apart}Done."),
                takes_words,
                "words after the calls",
            ),
            (
                format!("{one}{apart}Done.{one}"),
                false,
                "a call after words",
            ),
            (
                format!("</think>{one}{one}"),
                closed_first,
                "the thought's close, then two blocks",
            ),
            (
                format!("{one}</think>{one}"),
                false,
                "the thought's close behind a call",
            ),
        ] {
            if accepts(&required, &text) != taken {
                let read = if taken { "refused" } else { "taken" };
                wrong.push(format!("{name}: {what}: {read}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn qwen3_tagged_direct_takes_literal_function_close_inside_parameter_values() {
    let tools: [Tool; 2] = [
        serde_json::from_value(json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "meta": {"type": "object"},
                    },
                    "required": ["city"],
                },
            },
        }))
        .expect("a tool"),
        serde_json::from_value(json!({
            "type": "function",
            "function": {"name": "ping", "parameters": {"type": "object"}},
        }))
        .expect("a tool"),
    ];
    let format = symphony::formats::Table::Qwen3TaggedDirect.format();
    let current = format
        .grammar_for(
            &tools,
            Options {
                at_least_one: true,
                reasoning_open: false,
                thought_closed: false,
                one_call: false,
                start: GrammarStart::FirstToken,
            },
        )
        .expect("a tag");
    let older = current.clone().in_older_vocabulary();
    for call in [
        "<tool_call><function=ping><parameter=patch>x</function>y</parameter></function></tool_call>",
        "<tool_call>\n<function=ping>\n<parameter=patch>x</function>y</parameter>\n</function>\n</tool_call>",
        "<tool_call><function=get_weather><parameter=city>x</function>y</parameter></function></tool_call>",
        "<tool_call>\n<function=get_weather>\n<parameter=city>x</function>y</parameter>\n</function>\n</tool_call>",
        r#"<tool_call><function=get_weather><parameter=city>x</function>y</parameter><parameter=meta>{"note":"x</function>y"}</parameter></function></tool_call>"#,
        "<tool_call>\n<function=get_weather>\n<parameter=city>x</function>y</parameter>\n<parameter=meta>\n{\"note\":\"x</function>y\"}\n</parameter>\n</function>\n</tool_call>",
    ] {
        assert!(accepts(&current, call), "current refused {call}");
        assert!(accepts(&older, call), "older refused {call}");
    }
}

#[test]
fn a_required_tag_of_a_one_block_table_ends_after_one_block_and_auto_stays_open() {
    const JSON_CALL: &str = r#"{"name": "get_weather", "arguments": {"city": "Paris"}}"#;
    const PY_CALL: &str = r#"get_weather(city="Paris")"#;
    const PY_CALL_SINGLE: &str = "get_weather(city='Paris')";
    const TABLES: &[(&str, &str, [&str; 3])] = &[
        (
            "command",
            ", ",
            ["<|START_ACTION|>[", JSON_CALL, "]<|END_ACTION|>"],
        ),
        (
            "llama_nemotron",
            ", ",
            ["<TOOLCALL>[", JSON_CALL, "]</TOOLCALL>"],
        ),
        ("mistral", ", ", ["[TOOL_CALLS][", JSON_CALL, "]"]),
        (
            "minimax_m3",
            "",
            [
                "<tool_call>\n",
                "]<]minimax[>[<invoke name=\"get_weather\">]<]minimax[>[<city>Paris]<]minimax[>[</city>]<]minimax[>[</invoke>\n",
                "]<]minimax[>[</tool_call>",
            ],
        ),
        (
            "lfm2.5",
            ", ",
            ["<|tool_call_start|>[", PY_CALL, "]<|tool_call_end|>"],
        ),
        (
            "lfm2.5_quoted",
            ", ",
            ["<|tool_call_start|>[", PY_CALL, "]<|tool_call_end|>"],
        ),
        (
            "lfm2.5_single_quoted",
            ", ",
            ["<|tool_call_start|>[", PY_CALL_SINGLE, "]<|tool_call_end|>"],
        ),
        ("olmo3", "\n", ["<function_calls>", PY_CALL, "</function_calls>"]),
    ];
    let tools: [Tool; 1] = [serde_json::from_value(json!({
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }))
    .expect("a tool")];
    let mut wrong = Vec::new();
    for &(name, between, [open, call, close]) in TABLES {
        let format = symphony::formats::Table::ALL
            .iter()
            .find(|table| table.name() == name)
            .unwrap_or_else(|| panic!("{name}: not a table of the registry"))
            .format();
        let one = format!("{open}{call}{close}");
        let two_inside = format!("{open}{call}{between}{call}{close}");
        let with_words = format!("{one}Done.");
        let two_blocks = format!("{one}{one}");
        let spaced_blocks = format!("{one}\n{one}");
        let prose = "Done.".to_string();

        let required = format
            .grammar_for(
                &tools,
                Options {
                    at_least_one: true,
                    ..Options::default()
                },
            )
            .unwrap_or_else(|| panic!("{name}: no required tag"));
        for (text, taken, what) in [
            (&one, true, "required: one call"),
            (&two_inside, true, "required: two calls in one block"),
            (&with_words, false, "required: words after the block"),
            (&two_blocks, false, "required: two blocks back to back"),
            (&spaced_blocks, false, "required: two blocks with a newline"),
            (&prose, false, "required: words and no call"),
        ] {
            if accepts(&required, text) != taken {
                let read = if taken { "refused" } else { "taken" };
                wrong.push(format!("{name}: {what}: {read}"));
            }
        }

        let auto = format
            .grammar_for(&tools, Options::default())
            .unwrap_or_else(|| panic!("{name}: no auto tag"));
        for (text, taken, what) in [
            (&with_words, true, "auto: words after the block"),
            (&two_blocks, true, "auto: two blocks"),
            (&prose, true, "auto: words and no call"),
        ] {
            if accepts(&auto, text) != taken {
                let read = if taken { "refused" } else { "taken" };
                wrong.push(format!("{name}: {what}: {read}"));
            }
        }

        let auto_one = format
            .grammar_for(
                &tools,
                Options {
                    one_call: true,
                    ..Options::default()
                },
            )
            .unwrap_or_else(|| panic!("{name}: no auto one-call tag"));
        for (text, taken, what) in [
            (&one, true, "auto one_call: one call"),
            (&two_inside, false, "auto one_call: two calls"),
            (&with_words, false, "auto one_call: words after the block"),
            (&prose, true, "auto one_call: words and no call"),
        ] {
            if accepts(&auto_one, text) != taken {
                let read = if taken { "refused" } else { "taken" };
                wrong.push(format!("{name}: {what}: {read}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn a_first_token_tag_takes_the_thoughts_close_once_before_its_block() {
    let tools: [Tool; 1] = [serde_json::from_value(json!({
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }))
    .expect("a tool")];
    let mut wrong = Vec::new();
    let mut led = Vec::new();
    for &(name, _, [open, call, close]) in ONE_BLOCK_OF {
        let format = symphony::formats::Table::ALL
            .iter()
            .find(|table| table.name() == name)
            .unwrap_or_else(|| panic!("{name}: not a table of the registry"))
            .format();
        let one = format!("{open}{call}{close}");
        for one_call in [false, true] {
            let tag = format
                .grammar_for(
                    &tools,
                    Options {
                        at_least_one: true,
                        one_call,
                        reasoning_open: true,
                        start: GrammarStart::FirstToken,
                        ..Options::default()
                    },
                )
                .unwrap_or_else(|| panic!("{name}: no tag"));
            if !accepts(&tag, &format!("I think.</think>{one}")) {
                continue;
            }
            led.push(name);
            for (text, taken, what) in [
                (format!("</think>{one}"), true, "an empty thought's close"),
                (
                    format!("I think.</think></think>{one}"),
                    false,
                    "the close twice",
                ),
                (
                    format!("</think></think>{one}"),
                    false,
                    "an empty thought's close twice",
                ),
            ] {
                if accepts(&tag, &text) != taken {
                    let read = if taken { "refused" } else { "taken" };
                    wrong.push(format!("{name} (one call: {one_call}): {what}: {read}"));
                }
            }
        }
    }
    let twice = ["deepseek_v3.1", "deepseek_v3", "hy_v3"].map(|name| [name, name]);
    assert_eq!(led, twice.concat(), "the tables whose lead takes </think>");
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn every_layout_here_fits_its_table() {
    let Some((word, space)) = classes() else {
        return;
    };
    let (muse, qwen) = (muse(&word), serve_qwen3_5(&word, &space));
    assert_eq!(muse_layout().check(&muse), Ok(()));
    assert_eq!(serve_qwen3_5_layout().check(&qwen), Ok(()));
    assert_eq!(
        read_probe(&muse, MUSE_PROMPT, MUSE_CALLS),
        json!({"reasoning": null, "content": null, "calls": probe_calls(true)})
    );
    assert_eq!(
        read_probe(&muse, MUSE_PROMPT, MUSE_ONE_CALL),
        json!({"reasoning": null, "content": null, "calls": probe_calls(false)})
    );
    assert_eq!(
        read_probe(&qwen, QWEN3_5_PROMPT_THINKING, QWEN3_5_CALLS_THINKING),
        json!({"reasoning": null, "content": null, "calls": probe_calls(true)})
    );
    let answer = json!({"reasoning": null, "content": "{\"probe\": 1}", "calls": []});
    assert_eq!(read_probe(&muse, MUSE_PROMPT, MUSE_ANSWER), answer);
    assert_eq!(
        read_probe(&qwen, QWEN3_5_PROMPT_THINKING, QWEN3_5_ANSWER_THINKING),
        answer
    );
}

#[expect(
    clippy::expect_used,
    reason = "a table with no tag for a mode fails the test that asks for it"
)]
fn modes(format: &Format, reasoning_open: bool) -> [Grammar; 4] {
    let tools = probe_tools();
    let options = |at_least_one, one_call| Options {
        at_least_one,
        reasoning_open,
        thought_closed: false,
        one_call,
        start: GrammarStart::Unknown,
    };
    let tag = |options| format.grammar_for(&tools, options).expect("a tag");
    let grammars = [
        tag(options(true, false)),
        tag(options(true, true)),
        tag(options(false, true)),
        format
            .answer_grammar(&Arc::new(json!({"type": "object"})), reasoning_open)
            .expect("an answer tag"),
    ];
    for grammar in &grammars {
        grammar.check().expect("a tag the engines take");
    }
    grammars
}

#[test]
fn a_tagged_value_stops_before_the_next_parameters_opening_word() {
    const CLOSED: &str = "<tool_call>\n<function=forecast>\n<parameter=location>\nLondon\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";
    const RUN_ON: &str = "<tool_call>\n<function=forecast>\n<parameter=location>\nLondon\n<parameter=days>\n3\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";
    const MISSPELLED_SIGN: &str = "<tool_call>\n<function=forecast>\n<parameter=location>\nLondon\n<parameter>days>\n3\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";
    const SPLIT_OPENER: &str = "<tool_call>\n<function=forecast>\n<parameter=location>\nLondon <parameters>\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";
    const LESS_THAN: &str = "<tool_call>\n<function=forecast>\n<parameter=location>\nLondon < Paris\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";
    let tools = [Tool {
        tool_type: "function".to_string(),
        function: Function {
            name: "forecast".to_string(),
            description: None,
            parameters: Some(json!({
                "type": "object",
                "properties": {"location": {"type": "string"}, "days": {"type": "integer"}},
                "required": ["location", "days"],
            })),
            strict: None,
            extra: Default::default(),
        },
    }];
    let format = symphony::formats::Table::Qwen3Tagged.format();
    for start in [
        GrammarStart::Unknown,
        GrammarStart::Either,
        GrammarStart::AfterReasoning,
        GrammarStart::FirstToken,
    ] {
        for (reasoning_open, thought_closed) in [(false, false), (true, false), (false, true)] {
            let before = match (reasoning_open, thought_closed, start) {
                (true, _, GrammarStart::FirstToken) => "\nNo tool fits.\n</think>\n\n",
                (true, ..) | (false, false, GrammarStart::AfterReasoning) => "\n\n",
                _ => "",
            };
            for one_call in [true, false] {
                let tag = format
                    .grammar_for(
                        &tools,
                        Options {
                            at_least_one: true,
                            reasoning_open,
                            thought_closed,
                            one_call,
                            start,
                        },
                    )
                    .expect("a tag");
                let what = format!(
                    "{start:?}, thought open {reasoning_open}, closed {thought_closed}, one call \
                     {one_call}"
                );
                assert!(
                    accepts(&tag, &format!("{before}{CLOSED}")),
                    "{what}: every value closed"
                );
                assert!(
                    !accepts(&tag, &format!("{before}{RUN_ON}")),
                    "{what}: a value over the next parameter's tag"
                );
                assert!(
                    !accepts(&tag, &format!("{before}{SPLIT_OPENER}")),
                    "{what}: the opener's word in the plural"
                );
                assert!(
                    !accepts(&tag, &format!("{before}{MISSPELLED_SIGN}")),
                    "{what}: the opener's word with its sign misspelled"
                );
                assert!(
                    accepts(&tag, &format!("{before}{LESS_THAN}")),
                    "{what}: a value that holds a tag's first character"
                );
            }
        }
    }
}

#[test]
fn an_attributed_value_stops_before_the_next_parameters_opening_word() {
    use symphony::formats::Table;

    struct Case {
        table: Table,
        before_value: &'static str,
        after_first_value: &'static str,
        second_param: &'static str,
        after_call: &'static str,
        word: &'static str,
        other_word: Option<&'static str>,
        typed_tail: &'static str,
        next_call: Option<&'static str>,
    }

    let cases = [
        Case {
            table: Table::DeepSeekV3_2,
            before_value: "\n\n<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"forecast\">\n\
                           <｜DSML｜parameter name=\"location\" string=\"true\">",
            after_first_value: "</｜DSML｜parameter>\n",
            second_param:
                "<｜DSML｜parameter name=\"days\" string=\"false\">3</｜DSML｜parameter>\n",
            after_call: "</｜DSML｜invoke>\n</｜DSML｜function_calls>",
            word: "<｜DSML｜parameter",
            other_word: Some("<｜DSML｜ parameter"),
            typed_tail: " string=\"false\">3",
            next_call: Some("<｜DSML｜invoke name=\"forecast\">"),
        },
        Case {
            table: Table::DeepSeekV4,
            before_value: "\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"forecast\">\n\
                           <｜DSML｜parameter name=\"location\" string=\"true\">",
            after_first_value: "</｜DSML｜parameter>\n",
            second_param:
                "<｜DSML｜parameter name=\"days\" string=\"false\">3</｜DSML｜parameter>\n",
            after_call: "</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
            word: "<｜DSML｜parameter",
            other_word: Some("<｜DSML｜ parameter"),
            typed_tail: " string=\"false\">3",
            next_call: Some("<｜DSML｜invoke name=\"forecast\">"),
        },
        Case {
            table: Table::DeepSeekV4_1,
            before_value: "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"forecast\">\n\
                           <｜DSML｜ parameter name=\"location\" string=\"true\">",
            after_first_value: "</｜DSML｜ parameter>\n",
            second_param:
                "<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n",
            after_call: "</｜DSML｜ invoke>\n</｜DSML｜ calls>",
            word: "<｜DSML｜ parameter",
            other_word: Some("<｜DSML｜parameter"),
            typed_tail: " string=\"false\">3",
            next_call: Some("<｜DSML｜ invoke name=\"forecast\">"),
        },
        Case {
            table: Table::MinimaxM2,
            before_value: "\n<minimax:tool_call>\n<invoke name=\"forecast\">\n\
                           <parameter name=\"location\">",
            after_first_value: "</parameter>\n",
            second_param: "<parameter name=\"days\">3</parameter>\n",
            after_call: "</invoke>\n</minimax:tool_call>",
            word: "<parameter",
            other_word: None,
            typed_tail: ">3",
            next_call: None,
        },
        Case {
            table: Table::Dots3,
            before_value: "<dots_function_call>\n<invoke name=\"forecast\">\n\
                           <parameter name=\"location\">\n",
            after_first_value: "\n</parameter>\n",
            second_param: "<parameter name=\"days\">\n3\n</parameter>\n",
            after_call: "</invoke>\n</dots_function_call>",
            word: "<parameter",
            other_word: None,
            typed_tail: ">\n3",
            next_call: None,
        },
        Case {
            table: Table::Steptml,
            before_value: "<｜tool_calls_begin｜>\n<｜tool_call_begin｜>\nfunction<｜tool_sep｜>\
                           <steptml:invoke name=\"forecast\"><steptml:parameter name=\"location\">",
            after_first_value: "</steptml:parameter>",
            second_param: "<steptml:parameter name=\"days\">3</steptml:parameter>",
            after_call: "</steptml:invoke><｜tool_call_end｜><｜tool_calls_end｜>",
            word: "<steptml:parameter",
            other_word: None,
            typed_tail: ">3",
            next_call: None,
        },
        Case {
            table: Table::MiniCpm5,
            before_value: "<function name=\"forecast\"><param name=\"location\">",
            after_first_value: "</param>",
            second_param: "<param name=\"days\">3</param>",
            after_call: "</function>",
            word: "<param",
            other_word: None,
            typed_tail: ">3",
            next_call: None,
        },
    ];

    let mut tools = [Tool {
        tool_type: "function".to_string(),
        function: Function {
            name: "forecast".to_string(),
            description: None,
            parameters: Some(json!({
                "type": "object",
                "properties": {"location": {"type": "string"}, "days": {"type": "integer"}},
                "required": ["location"],
            })),
            strict: None,
            extra: Default::default(),
        },
    }];

    for case in &cases {
        for strict in [false, true] {
            tools[0].function.strict = strict.then_some(true);
            let tag = case
                .table
                .format()
                .grammar(&tools, true, false)
                .expect("a tag");
            let what = format!("{:?}, strict {strict}", case.table);
            let wrap = |value: &str, with_second: bool| {
                let second = if with_second { case.second_param } else { "" };
                format!(
                    "{}{value}{}{second}{}",
                    case.before_value, case.after_first_value, case.after_call
                )
            };
            assert!(
                accepts(&tag, &wrap("London", true)),
                "{what}: every value closed"
            );
            assert!(
                accepts(&tag, &wrap("London", false)),
                "{what}: optional parameter omitted"
            );
            assert!(
                accepts(&tag, &wrap("London < Paris", true)),
                "{what}: a value holding a bare less-than sign"
            );
            assert!(
                !accepts(
                    &tag,
                    &wrap(
                        &format!("London\n{} name=\"days\"{}", case.word, case.typed_tail),
                        false
                    )
                ),
                "{what}: a value running over the next parameter's tag"
            );
            assert!(
                !accepts(
                    &tag,
                    &wrap(
                        &format!("London\n{} name='days'{}", case.word, case.typed_tail),
                        false
                    )
                ),
                "{what}: the opener's word with a single-quoted attribute"
            );
            assert!(
                !accepts(
                    &tag,
                    &wrap(
                        &format!("London\n{} name= \"days\"{}", case.word, case.typed_tail),
                        false
                    )
                ),
                "{what}: the opener's word with a space after ="
            );
            assert!(
                !accepts(
                    &tag,
                    &wrap(
                        &format!("London\n{} name=days\"{}", case.word, case.typed_tail),
                        false
                    )
                ),
                "{what}: the opener's word without an opening quote"
            );
            assert!(
                !accepts(&tag, &wrap(&format!("London {}s>", case.word), true)),
                "{what}: the opener's word in the plural"
            );
            if let Some(other_word) = case.other_word {
                assert!(
                    !accepts(
                        &tag,
                        &wrap(
                            &format!("London\n{other_word} name=\"days\"{}", case.typed_tail),
                            false
                        )
                    ),
                    "{what}: a value running over the other DSML spelling"
                );
            }
            if let Some(next_call) = case.next_call {
                assert!(
                    !accepts(&tag, &wrap(&format!("London\n{next_call}"), false)),
                    "{what}: a value running over the next call's opener"
                );
            }
        }
    }
}

#[test]
fn a_keyed_value_stops_before_the_next_keys_opening_word() {
    use symphony::formats::Table;

    struct Case {
        table: Table,
        before_value: &'static str,
        after_first_value: &'static str,
        second_param: &'static str,
        after_call: &'static str,
        word: &'static str,
        key_rest: &'static str,
    }

    let cases = [
        Case {
            table: Table::Glm4,
            before_value: "<tool_call>forecast\n<arg_key>location</arg_key>\n<arg_value>",
            after_first_value: "</arg_value>\n",
            second_param: "<arg_key>days</arg_key>\n<arg_value>3</arg_value>\n",
            after_call: "</tool_call>",
            word: "<arg_key",
            key_rest: "days</arg_key>\n<arg_value>3",
        },
        Case {
            table: Table::Ling,
            before_value: "<tool_call>forecast\n<arg_key>location</arg_key>\n<arg_value>",
            after_first_value: "</arg_value>",
            second_param: "<arg_key>days</arg_key>\n<arg_value>3</arg_value>",
            after_call: "\n</tool_call>",
            word: "<arg_key",
            key_rest: "days</arg_key>\n<arg_value>3",
        },
        Case {
            table: Table::Hy4,
            before_value: "<tool_calls:opensource><tool_call:opensource>forecast\
                           <arg_key:opensource>location</arg_key:opensource><arg_value:opensource>",
            after_first_value: "</arg_value:opensource>",
            second_param: "<arg_key:opensource>days</arg_key:opensource>\
                           <arg_value:opensource>3</arg_value:opensource>",
            after_call: "</tool_call:opensource></tool_calls:opensource>",
            word: "<arg_key:opensource",
            key_rest: "days</arg_key:opensource><arg_value:opensource>3",
        },
        Case {
            table: Table::HyV3,
            before_value: "<tool_calls>\n<tool_call>forecast<tool_sep>\n\
                           <arg_key>location</arg_key>\n<arg_value>",
            after_first_value: "</arg_value>\n",
            second_param: "<arg_key>days</arg_key>\n<arg_value>3</arg_value>\n",
            after_call: "</tool_call>\n</tool_calls>",
            word: "<arg_key",
            key_rest: "days</arg_key>\n<arg_value>3",
        },
        Case {
            table: Table::K2Horizon,
            before_value: "<ifm|tool_calls>\n<ifm|tool_call>forecast\n\
                           <ifm|arg_key>location</ifm|arg_key>\n<ifm|arg_value>",
            after_first_value: "</ifm|arg_value>\n",
            second_param: "<ifm|arg_key>days</ifm|arg_key>\n<ifm|arg_value>3</ifm|arg_value>\n",
            after_call: "</ifm|tool_call>\n</ifm|tool_calls>",
            word: "<ifm|arg_key",
            key_rest: "days</ifm|arg_key>\n<ifm|arg_value>3",
        },
        Case {
            table: Table::LongCat,
            before_value: "<longcat_tool_call>forecast\n\
                           <longcat_arg_key>location</longcat_arg_key>\n<longcat_arg_value>",
            after_first_value: "</longcat_arg_value>\n",
            second_param: "<longcat_arg_key>days</longcat_arg_key>\n\
                           <longcat_arg_value>3</longcat_arg_value>\n",
            after_call: "</longcat_tool_call>",
            word: "<longcat_arg_key",
            key_rest: "days</longcat_arg_key>\n<longcat_arg_value>3",
        },
    ];

    let mut tools = [Tool {
        tool_type: "function".to_string(),
        function: Function {
            name: "forecast".to_string(),
            description: None,
            parameters: Some(json!({
                "type": "object",
                "properties": {"location": {"type": "string"}, "days": {"type": "integer"}},
                "required": ["location"],
            })),
            strict: None,
            extra: Default::default(),
        },
    }];

    for case in &cases {
        for strict in [false, true] {
            tools[0].function.strict = strict.then_some(true);
            let tag = case
                .table
                .format()
                .grammar(&tools, true, false)
                .expect("a tag");
            let what = format!("{:?}, strict {strict}", case.table);
            let wrap = |value: &str, with_second: bool| {
                let second = if with_second { case.second_param } else { "" };
                format!(
                    "{}{value}{}{second}{}",
                    case.before_value, case.after_first_value, case.after_call
                )
            };
            assert!(
                accepts(&tag, &wrap("London", true)),
                "{what}: every value closed"
            );
            assert!(
                accepts(&tag, &wrap("London", false)),
                "{what}: optional parameter omitted"
            );
            assert!(
                accepts(&tag, &wrap("London < Paris", true)),
                "{what}: a value holding a bare less-than sign"
            );
            assert!(
                !accepts(
                    &tag,
                    &wrap(&format!("London\n{}>{}", case.word, case.key_rest), false)
                ),
                "{what}: a value running over the next key's tag"
            );
            assert!(
                !accepts(
                    &tag,
                    &wrap(&format!("London\n{}={}", case.word, case.key_rest), false)
                ),
                "{what}: the opener's word with its closing bracket misspelled"
            );
            assert!(
                !accepts(&tag, &wrap(&format!("London {}s>", case.word), true)),
                "{what}: the opener's word in the plural"
            );
        }
    }
}

#[test]
fn muse_glimmers_tags_take_what_its_chat_template_writes() {
    let Some((word, _)) = classes() else {
        return;
    };
    let format = muse(&word).with_layout(muse_layout());
    assert!(!format.reasoning_open(MUSE_PROMPT));
    let [required, named, one, answer] = modes(&format, false);
    assert!(accepts(&required, MUSE_CALLS));
    assert!(accepts(&required, MUSE_ONE_CALL));
    assert!(accepts(&named, MUSE_ONE_CALL));
    assert!(!accepts(&named, MUSE_CALLS), "one call");
    assert!(accepts(&one, MUSE_ONE_CALL));
    assert!(
        accepts(&one, MUSE_ANSWER),
        "no call owed: the answer is free text"
    );
    assert!(accepts(&answer, MUSE_ANSWER));
    let payload = named.payload();
    assert_eq!(
        payload["format"]["elements"][0],
        json!({"type": "or", "elements": [
            {"type": "const_string", "value": " to=fn_alpha<|message|><atem:function_calls>\n"},
            {"type": "const_string", "value": " to=fn_beta<|message|><atem:function_calls>\n"},
        ]})
    );
    let call = &payload["format"]["elements"][1];
    assert_eq!(call["triggers"], json!(["<atem:invoke"]));
    assert_eq!(call["tags"][1]["begin"], "<atem:invoke name=\"fn_beta\">\n");
    let payload = required.payload();
    let calls = &payload["format"]["elements"][0];
    assert_eq!(
        calls["separator"],
        "\n</atem:function_calls><|eom|><|start|>assistant"
    );
    assert_eq!(
        calls["tags"][1]["begin"],
        " to=fn_beta<|message|><atem:function_calls>\n<atem:invoke name=\"fn_beta\">\n"
    );
    assert_eq!(
        calls["tags"][1]["end"], "</atem:invoke>",
        "the newline after the last parameter is its own"
    );
    assert_eq!(
        payload["format"]["elements"][1],
        json!({"type": "const_string", "value": "\n</atem:function_calls>"})
    );
    for miss in [
        MUSE_ONE_CALL.replace("fn_alpha", "fn_gamma"),
        MUSE_ONE_CALL.replace("<atem:parameter name=\"s\">sigma</atem:parameter>\n", ""),
        MUSE_ONE_CALL.replace(" to=fn_alpha<|message|><atem:function_calls>\n", ""),
        MUSE_ONE_CALL.replace("</atem:invoke>", ""),
        MUSE_ONE_CALL.replace("name=\"fn_alpha\"", "nom=\"fn_alpha\""),
    ] {
        assert!(!accepts(&required, &miss), "{miss:?}");
        assert!(!accepts(&named, &miss), "{miss:?}");
    }
    assert!(!accepts(&answer, "{\"probe\": 1}"), "without the recipient");
}

#[test]
fn qwen3_5s_tags_take_what_its_chat_template_writes() {
    let Some((word, space)) = classes() else {
        return;
    };
    let format = serve_qwen3_5(&word, &space).with_layout(serve_qwen3_5_layout());
    assert!(format.reasoning_open(QWEN3_5_PROMPT_THINKING));
    assert!(!format.reasoning_open(QWEN3_5_PROMPT));
    let [required, named, one, answer] = modes(&format, true);
    assert_eq!(required.payload()["format"]["type"], "sequence");
    assert!(accepts(&required, QWEN3_5_CALLS_THINKING));
    let one_call = QWEN3_5_CALLS_THINKING
        .split_once("\n<tool_call>\n<function=fn_beta>")
        .map(|(first, _)| first)
        .expect("two calls");
    assert!(accepts(&named, one_call));
    assert!(!accepts(&named, QWEN3_5_CALLS_THINKING), "one call");
    assert!(accepts(&one, one_call));
    assert_eq!(one.payload()["format"]["type"], "triggered_tags");
    assert!(!accepts(&one, QWEN3_5_CALLS_THINKING), "one call");
    assert!(accepts(&answer, "{\"probe\": 1}"));
    assert!(
        !accepts(&answer, QWEN3_5_ANSWER_THINKING),
        "the schema alone"
    );
    let led = format
        .answer_grammar_for(
            &Arc::new(json!({"type": "object"})),
            true,
            GrammarStart::FirstToken,
        )
        .expect("an answer tag");
    led.check().expect("a tag the engines take");
    assert!(accepts(&led, "\n</think>{\"probe\": 1}"));
    assert!(
        !accepts(&led, "{\"probe\": 1}"),
        "the thought's close first"
    );
    let thought = format!("Probe thought.{QWEN3_5_CALLS_THINKING}");
    assert!(accepts(&required, &thought), "the thought before its close");
    let [required, named, _, answer] = modes(&format, false);
    let calls = QWEN3_5_CALLS_THINKING.trim_start_matches("\n</think>\n\n");
    assert!(accepts(&required, calls));
    assert!(accepts(
        &named,
        one_call.trim_start_matches("\n</think>\n\n")
    ));
    assert!(accepts(&answer, "{\"probe\": 1}"));
    assert!(!accepts(&required, QWEN3_5_CALLS_THINKING));
    for miss in [
        calls.replace("fn_beta", "fn_gamma"),
        calls.replace("<parameter=q>\nkappa\n</parameter>\n", ""),
        calls.replace("\n<function=fn_alpha>", "\nfn_alpha"),
        calls.replace("</function>\n</tool_call>", "</tool_call>"),
        calls.replace("True", "true"),
    ] {
        assert!(!accepts(&required, &miss), "{miss:?}");
    }
    for (prompt, output) in [
        (QWEN3_5_PROMPT, calls),
        (QWEN3_5_PROMPT_THINKING, QWEN3_5_CALLS_THINKING),
    ] {
        assert_eq!(
            read_probe(&format, prompt, output),
            json!({"reasoning": null, "content": null, "calls": probe_calls(true)})
        );
    }
    assert_eq!(
        read_probe(&format, QWEN3_5_PROMPT_THINKING, one_call),
        json!({"reasoning": null, "content": null, "calls": probe_calls(false)})
    );
}

#[test]
fn qwen3_5s_tag_is_the_tagged_tables_where_their_layouts_agree() {
    let Some((word, space)) = classes() else {
        return;
    };
    let tools = probe_tools();
    let shaped = serve_qwen3_5(&word, &space)
        .with_layout(serve_qwen3_5_layout())
        .grammar(&tools, true, false)
        .expect("a tag")
        .payload();
    let tagged = symphony::formats::qwen3(CallSyntax::Tagged(
        symphony::tagged::Spelling::Json,
        symphony::tagged::Placement::OwnLine,
    ))
    .grammar(&tools, true, false)
    .expect("a tag")
    .payload();
    let newline = json!({"type": "optional", "content": {"type": "const_string", "value": "\n"}});
    let (shaped, tagged) = (
        &shaped["format"],
        &tagged["format"]["elements"][0]["content"]["elements"],
    );
    assert_eq!(shaped["separator"], "\n");
    assert_eq!(tagged[1], newline);
    assert_eq!(tagged[2], newline);
    let (shaped, tagged) = (&shaped["tags"], &tagged[0]["elements"]);
    for at in 0..2 {
        for field in ["begin", "end"] {
            assert_eq!(shaped[at][field], tagged[at][field], "{field} of tag {at}");
        }
    }
    let parameter = |tag: &Value, at: usize| tag["content"]["elements"][at].clone();
    let alpha = (&shaped[0], &tagged[0]);
    assert_eq!(
        parameter(alpha.0, 0),
        json!({"type": "sequence", "elements": [
            {"type": "const_string", "value": "<parameter=s>\n"},
            {"type": "any_text", "excludes": ["</parameter>", "</tool_call>"]},
            {"type": "const_string", "value": "\n</parameter>\n"},
        ]})
    );
    assert_eq!(
        parameter(alpha.0, 1)["elements"][1],
        parameter(alpha.1, 1)["elements"][4]
    );
    assert_eq!(parameter(alpha.1, 1)["elements"][3], newline);
    assert_eq!(
        parameter(alpha.0, 3)["elements"][1],
        json!({"type": "or", "elements": [
            {"type": "const_string", "value": "True"},
            {"type": "const_string", "value": "False"},
        ]})
    );
    assert_eq!(
        parameter(alpha.1, 3)["elements"][4]["elements"][1],
        json!({"type": "const_string", "value": "True"})
    );
}

const HARMONY_FORCED: &str =
    "<|channel|>commentary to=functions.get_weather<|constrain|>json<|message|>";

const HARMONY_NEXT: &str = "<|start|>assistant";

#[expect(
    clippy::expect_used,
    reason = "a table with no tag for a request fails the test that asks for it"
)]
fn harmony_tag(format: &Format, options: Options) -> Grammar {
    let tool = |name: &str, parameters: Value| Tool {
        tool_type: "function".to_string(),
        function: Function {
            name: name.to_string(),
            description: None,
            parameters: Some(parameters),
            strict: None,
            extra: Default::default(),
        },
    };
    let tools = [
        tool(
            "get_weather",
            json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}),
        ),
        tool(
            "lookup",
            json!({"type": "object", "properties": {"q": {"type": "string"}}}),
        ),
    ];
    format.grammar_for(&tools, options).expect("a tag")
}

#[test]
fn a_forced_call_is_held_to_the_bytes_the_harmony_pipeline_holds_it_to() {
    let format = symphony::formats::gpt_oss();
    let forced = |format: &Format, reasoning_open: bool, one_call: bool| {
        harmony_tag(
            format,
            Options {
                at_least_one: true,
                reasoning_open,
                thought_closed: false,
                one_call,
                start: GrammarStart::Unknown,
            },
        )
    };
    let call = format!("{HARMONY_FORCED}{{\"city\": \"Paris\"}}");
    let behind_the_prompt = forced(&format, false, false);
    assert!(accepts(&behind_the_prompt, &call));
    for miss in [
        format!("{call}<|call|>"),
        format!("{call}{call}"),
        format!("{HARMONY_NEXT}{call}"),
        format!("Sure.{call}"),
        call.replace("get_weather<|constrain|>", "get_weather <|constrain|>"),
        call.replace("get_weather", "get_time"),
        "<|channel|>final<|message|>It is sunny.".to_string(),
    ] {
        assert!(!accepts(&behind_the_prompt, &miss), "{miss:?}");
    }
    assert_eq!(forced(&format, false, true), behind_the_prompt);
    let open = forced(&format, true, false);
    assert!(accepts(
        &open,
        &format!("Thinking.<|end|>{HARMONY_NEXT}{call}")
    ));
    assert!(accepts(&open, &format!("Thinking.{HARMONY_NEXT}{call}")));
    assert!(accepts(&open, &format!("{HARMONY_NEXT}{call}")));
    assert!(!accepts(&open, &call), "no opener");
    assert!(
        !accepts(&open, &format!("Thinking.<|end|>{call}")),
        "no opener behind the close"
    );
    let first = forced(&format.thinks_first(), false, false);
    let thought = format!("<|channel|>analysis<|message|>Thinking.<|end|>{HARMONY_NEXT}");
    assert!(accepts(&first, &format!("{thought}{call}")));
    assert!(!accepts(&first, &call), "the thought comes first");
    assert!(
        !accepts(
            &first,
            &format!("<|channel|>analysis<|message|>Thinking.<|end|>{call}")
        ),
        "no opener behind the thought"
    );
}

#[test]
fn every_call_tag_is_the_same_header_behind_where_the_model_stands() {
    let format = symphony::formats::gpt_oss();
    let call = format!("{HARMONY_FORCED}{{\"city\": \"Paris\"}}");
    let other =
        "<|channel|>commentary to=functions.lookup<|constrain|>json<|message|>{\"q\": \"x\"}";
    let undeclared = call.replace("get_weather", "get_time");
    let answer = "<|channel|>final<|message|>It is sunny.";
    let leads = [
        String::new(),
        HARMONY_NEXT.to_string(),
        format!("Thinking.<|end|>{HARMONY_NEXT}"),
        format!("Thinking.{HARMONY_NEXT}"),
    ];
    for bits in 0..16u8 {
        for start in [
            GrammarStart::Unknown,
            GrammarStart::Either,
            GrammarStart::AfterReasoning,
            GrammarStart::FirstToken,
        ] {
            let options = Options {
                at_least_one: bits & 1 != 0,
                reasoning_open: bits & 2 != 0,
                thought_closed: bits & 4 != 0,
                one_call: bits & 8 != 0,
                start,
            };
            let owed = options.at_least_one;
            let taken = match (options.reasoning_open, start) {
                (true, GrammarStart::FirstToken) => [false, false, true, false],
                (true, GrammarStart::AfterReasoning) => [false, true, false, false],
                (false, GrammarStart::AfterReasoning) if !options.thought_closed => {
                    [false, true, false, false]
                }
                (true, _) if owed => [false, true, true, true],
                _ if owed => [true, false, false, false],
                _ => [true; 4],
            };
            let tag = harmony_tag(&format, options);
            for (lead, taken) in leads.iter().zip(taken) {
                let what = format!("{options:?} behind {lead:?}");
                assert_eq!(accepts(&tag, &format!("{lead}{call}")), taken, "{what}");
                assert_eq!(
                    accepts(&tag, &format!("{lead}{other}")),
                    taken,
                    "the other tool: {what}"
                );
                assert!(
                    !accepts(&tag, &format!("{lead}{undeclared}")),
                    "an undeclared tool: {what}"
                );
                assert!(
                    !accepts(&tag, &format!("{lead}{call}<|call|>")),
                    "text after the arguments: {what}"
                );
                assert_eq!(
                    accepts(&tag, &format!("{lead}{answer}")),
                    taken && !owed,
                    "an answer with no call: {what}"
                );
            }
        }
    }
}

#[test]
fn a_closed_empty_tool_takes_no_arguments_and_an_open_one_stays_free() {
    use symphony::formats::Table as T;
    let mk = |parameters: Option<Value>| {
        [Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "ping".to_string(),
                description: None,
                parameters,
                strict: Some(true),
                extra: Default::default(),
            },
        }]
    };
    let closed = mk(Some(
        json!({"type": "object", "properties": {}, "additionalProperties": false}),
    ));
    let absent_props = mk(Some(
        json!({"type": "object", "additionalProperties": false}),
    ));
    let nullable_root = mk(Some(
        json!({"type": "object", "additionalProperties": false, "nullable": true}),
    ));
    let via_ref = mk(Some(
        json!({"$ref": "#/$defs/E", "$defs": {"E": {"type": "object", "properties": {}, "additionalProperties": false}}}),
    ));
    let locally_closed_ref = mk(Some(json!({
        "$ref": "#/$defs/A",
        "additionalProperties": false,
        "$defs": {"A": {"type": "object", "properties": {"x": {"type": "integer"}}}},
    })));
    let ref_with_props = mk(Some(json!({
        "$ref": "#/$defs/A",
        "$defs": {"A": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"], "additionalProperties": false}},
    })));
    let ref_sibling_empty = mk(Some(json!({
        "$ref": "#/$defs/A",
        "properties": {},
        "$defs": {"A": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"], "additionalProperties": false}},
    })));
    let opens = [
        mk(None),
        mk(Some(json!({}))),
        mk(Some(json!({"type": "object", "properties": {}}))),
    ];
    let opts = Options {
        at_least_one: true,
        one_call: true,
        start: GrammarStart::FirstToken,
        ..Options::default()
    };
    for (table, empty, bogus) in [
        (T::Qwen3Tagged, "<tool_call>\n<function=ping>\n</function>\n</tool_call>", "<tool_call>\n<function=ping>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>"),
        (T::MiniCpm5, "<function name=\"ping\"></function>", "<function name=\"ping\"><param name=\"x\">1</param></function>"),
        (T::Glm4, "<tool_call>ping\n</tool_call>", "<tool_call>ping\n<arg_key>x</arg_key>\n<arg_value>1</arg_value>\n</tool_call>"),
        (T::KimiK3, "<|open|>tools<|sep|><|open|>call tool=\"ping\" index=\"1\"<|sep|><|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|>", "<|open|>tools<|sep|><|open|>call tool=\"ping\" index=\"1\"<|sep|><|open|>argument key=\"x\" type=\"number\"<|sep|>1<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|>"),
        (T::MinimaxM3, "<tool_call>\n]<]minimax[>[<invoke name=\"ping\">]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>", "<tool_call>\n]<]minimax[>[<invoke name=\"ping\">]<]minimax[>[<x>1]<]minimax[>[</x>]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>"),
        (T::Gemma4, "<|tool_call>call:ping{}<tool_call|>", "<|tool_call>call:ping{x:1}<tool_call|>"),
        (T::Olmo3, "<function_calls>ping()</function_calls>", "<function_calls>ping(x=1)</function_calls>"),
        (T::MuseSpark, " to=ping<|message|><atem:function_calls>\n<atem:invoke name=\"ping\">\n</atem:invoke>\n</atem:function_calls>", " to=ping<|message|><atem:function_calls>\n<atem:invoke name=\"ping\">\n<atem:parameter name=\"x\">1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"),
        (T::DeepSeekV4_1, "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"ping\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>", "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"ping\">\n<｜DSML｜ parameter name=\"x\" string=\"false\">1</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"),
    ] {
        let format = table.format();
        for strict_tools in [&closed, &absent_props, &nullable_root, &via_ref] {
            let tag = format.grammar_for(strict_tools, opts).expect("a tag");
            assert!(accepts(&tag, empty), "{} closed empty", table.name());
            assert!(!accepts(&tag, bogus), "{} closed bogus", table.name());
        }
        let local_closed = format.grammar_for(&locally_closed_ref, opts).expect("a tag");
        assert!(accepts(&local_closed, empty), "{} local closed", table.name());
        if !matches!(table, T::MinimaxM3 | T::Gemma4) {
            assert!(!accepts(&local_closed, bogus), "{} local closed bogus", table.name());
        }
        let via_ref_props = format.grammar_for(&ref_with_props, opts).expect("a tag");
        assert!(accepts(&via_ref_props, bogus), "{} ref with props", table.name());
        if matches!(table, T::MinimaxM3 | T::Gemma4) {
            assert!(!accepts(&via_ref_props, empty), "{} ref required", table.name());
        }
        let via_ref_sib = format.grammar_for(&ref_sibling_empty, opts).expect("a tag");
        assert!(accepts(&via_ref_sib, bogus), "{} ref sibling empty", table.name());
        for open_tools in &opens {
            let tag = format.grammar_for(open_tools, opts).expect("a tag");
            assert!(accepts(&tag, empty) && accepts(&tag, bogus), "{} open", table.name());
        }
    }
    let nested = mk(Some(json!({
        "type": "object",
        "properties": {
            "c": {"type": "object", "properties": {}, "additionalProperties": false},
            "a": {"type": "object", "additionalProperties": false},
            "o": {"type": "object", "properties": {"k": {"type": "integer"}}, "additionalProperties": false},
        },
        "required": ["c"],
    })));
    for (table, ok, bad) in [
        (T::Gemma4, "<|tool_call>call:ping{a:{},c:{}}<tool_call|>", "<|tool_call>call:ping{a:{x:1},c:{}}<tool_call|>"),
        (T::MinimaxM3, "<tool_call>\n]<]minimax[>[<invoke name=\"ping\">]<]minimax[>[<c>]<]minimax[>[</c>]<]minimax[>[<a>]<]minimax[>[</a>]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>", "<tool_call>\n]<]minimax[>[<invoke name=\"ping\">]<]minimax[>[<c>ok]<]minimax[>[</c>]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>"),
        (T::SeedOss, "<seed:tool_call>\n<function=ping>\n<parameter=c>{}</parameter>\n<parameter=a>{}</parameter>\n<parameter=o>{'k': 1}</parameter>\n</function>\n</seed:tool_call>", "<seed:tool_call>\n<function=ping>\n<parameter=c>{}</parameter>\n<parameter=a>{\"x\":1}</parameter>\n</function>\n</seed:tool_call>"),
    ] {
        let tag = table.format().grammar_for(&nested, opts).expect("a tag");
        assert!(accepts(&tag, ok) && !accepts(&tag, bad), "{} nested", table.name());
    }
    let pattern_env = mk(Some(json!({
        "type": "object",
        "patternProperties": {"^[A-Z_]+$": {"type": "string"}},
        "additionalProperties": false,
    })));
    for (table, call) in [
        (
            T::Olmo3,
            "<function_calls>ping(PATH=\"/bin\")</function_calls>",
        ),
        (
            T::Glm4,
            "<tool_call>ping\n<arg_key>PATH</arg_key>\n<arg_value>/bin</arg_value>\n</tool_call>",
        ),
    ] {
        let tag = table
            .format()
            .grammar_for(&pattern_env, opts)
            .expect("a tag");
        assert!(accepts(&tag, call), "{} patternProperties", table.name());
    }
    let nullable_nested = mk(Some(json!({
        "type": "object",
        "properties": {
            "c": {"type": "object", "nullable": true, "additionalProperties": false},
            "r": {"$ref": "#/$defs/N"},
        },
        "required": ["c", "r"],
        "$defs": {"N": {"type": "object", "nullable": true, "additionalProperties": false}},
    })));
    let m3 = T::MinimaxM3.format();
    let m3_null = "<tool_call>\n]<]minimax[>[<invoke name=\"ping\">]<]minimax[>[<c>null]<]minimax[>[</c>]<]minimax[>[<r>null]<]minimax[>[</r>]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>";
    let m3_tag = m3.grammar_for(&nullable_nested, opts).expect("a tag");
    assert!(accepts(&m3_tag, m3_null), "minimax_m3 nullable nested");
    let gemma_null = T::Gemma4
        .format()
        .grammar_for(&nullable_nested, opts)
        .expect("a tag");
    assert!(
        accepts(&gemma_null, "<|tool_call>call:ping{c:{},r:{}}<tool_call|>")
            && !accepts(
                &gemma_null,
                "<|tool_call>call:ping{c:{x:1},r:{y:2}}<tool_call|>"
            ),
        "gemma4 nullable nested stays closed"
    );
    let mut parser = Engine::new(m3, Declared::of(&nullable_nested));
    let events = replay_after(
        &mut parser as &mut dyn Parser,
        "",
        m3_null,
        &[],
        &EngineFinish::Stop,
        false,
    )
    .expect("parse");
    let args = adapt::chat::message(0, &events)
        .message
        .tool_calls
        .expect("a tool call")[0]
        .function
        .arguments
        .clone()
        .expect("arguments");
    assert_eq!(
        serde_json::from_str::<Value>(&args).expect("JSON arguments"),
        json!({"c": null, "r": null})
    );
    let dsml = T::DeepSeekV4_1.format();
    let dsml_call = |params: &str| {
        format!("\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"ping\">\n{params}</｜DSML｜ invoke>\n</｜DSML｜ calls>")
    };
    for schema in [
        json!({"type": "object", "patternProperties": {"^x$": {"type": "integer"}}, "additionalProperties": false}),
        json!({"type": "object", "patternProperties": {"^cost\\$": {"type": "integer"}, "^a.*$": {"type": "string"}}, "additionalProperties": false}),
        json!({"type": "object", "patternProperties": {"^(?!y)": false}, "additionalProperties": false}),
    ] {
        let tag = dsml.grammar_for(&mk(Some(schema)), opts).expect("a tag");
        assert!(accepts(&tag, &dsml_call("")) && accepts(&tag, &dsml_call("\n")));
        assert!(!accepts(
            &tag,
            &dsml_call("<｜DSML｜ parameter name=\"y\" string=\"false\">1</｜DSML｜ parameter>\n")
        ));
    }
    let mut non_strict_pat = pattern_env.clone();
    non_strict_pat[0].function.strict = None;
    assert!(accepts(
        &dsml.grammar_for(&non_strict_pat, opts).expect("a tag"),
        &dsml_call("<｜DSML｜ parameter name=\"PATH\" string=\"true\">/bin</｜DSML｜ parameter>\n")
    ));
    let m3_ref_untyped = mk(Some(json!({
        "type": "object",
        "properties": {"c": {"type": "object", "$ref": "#/$defs/E", "additionalProperties": true}},
        "required": ["c"],
        "$defs": {"E": {"additionalProperties": false}},
    })));
    let m3 = T::MinimaxM3.format();
    let m3_braces = "<tool_call>\n]<]minimax[>[<invoke name=\"ping\">]<]minimax[>[<c>{}]<]minimax[>[</c>]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>";
    let m3_empty_el = "<tool_call>\n]<]minimax[>[<invoke name=\"ping\">]<]minimax[>[<c>]<]minimax[>[</c>]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>";
    let m3_ref_tag = m3.grammar_for(&m3_ref_untyped, opts).expect("a tag");
    assert!(accepts(&m3_ref_tag, m3_braces) && !accepts(&m3_ref_tag, m3_empty_el));
    let mut m3_p = Engine::new(m3, Declared::of(&m3_ref_untyped));
    let m3_ev = replay_after(
        &mut m3_p as &mut dyn Parser,
        "",
        m3_braces,
        &[],
        &EngineFinish::Stop,
        false,
    )
    .expect("parse");
    let m3_args = adapt::chat::message(0, &m3_ev)
        .message
        .tool_calls
        .expect("call")[0]
        .function
        .arguments
        .clone()
        .expect("args");
    assert_eq!(
        serde_json::from_str::<Value>(&m3_args).expect("json"),
        json!({"c": {}})
    );
}
