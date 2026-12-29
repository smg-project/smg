//! The contract every Symphony parser keeps, checked for every subject over a corpus of its outputs
//! and every way of chunking them.

use openai_protocol::common::{Function, Tool};
use serde_json::json as value;
use symphony::{
    format::CallId,
    formats::{self, deepseek_v4_1::TAG_TOKENS, Table},
    json::Prefix,
    shape::{
        self, Arguments, Atom, CallShape, Class, Dialect, End, NameSource, Path, Pattern, Slot,
        ValueParser,
    },
    CallSyntax, Declared, DropReason, Emits, Engine, EngineFinish, Event, Events, FinishReason,
    Format, Input, MalformedReason, ParseError, Parser, TokenSpan,
};

use crate::{
    common,
    common::{
        bytes_of, chunkings, delta, prompt,
        quoting::{at_tokens, quoting},
    },
};

struct Subject {
    name: &'static str,
    new: fn() -> Box<dyn Parser>,
    outputs: &'static [&'static str],
    table: Option<Table>,
}

fn qwen3() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::Qwen3.format(), Declared::default()))
}

fn qwen3_tagged() -> Box<dyn Parser> {
    Box::new(Engine::new(
        Table::Qwen3Tagged.format(),
        Declared::of(&[Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "get_weather".to_string(),
                description: None,
                parameters: Some(value!({"type": "object", "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                    "note": {"type": ["string", "null"]},
                }})),
                strict: None,
                extra: Default::default(),
            },
        }]),
    ))
}

fn qwen2_5() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::Qwen2_5.format(), Declared::default()))
}

fn seed_oss() -> Box<dyn Parser> {
    Box::new(Engine::new(
        Table::SeedOss.format(),
        Declared::of(&[Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "get_weather".to_string(),
                description: None,
                parameters: Some(value!({"type": "object", "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                    "note": {"type": ["string", "null"]},
                }})),
                strict: None,
                extra: Default::default(),
            },
        }]),
    ))
}

fn deepseek_v4_1() -> Box<dyn Parser> {
    Box::new(Engine::new(
        Table::DeepSeekV4_1.format(),
        Declared::default(),
    ))
}

fn keyed_tools() -> Declared {
    Declared::of(&[Tool {
        tool_type: "function".to_string(),
        function: Function {
            name: "get_weather".to_string(),
            description: None,
            parameters: Some(value!({"type": "object", "properties": {
                "city": {"type": "string"},
                "days": {"type": "integer"},
                "note": {"type": ["string", "null"]},
            }})),
            strict: None,
            extra: Default::default(),
        },
    }])
}

fn hy4() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::Hy4.format(), keyed_tools()))
}

fn hy_v3() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::HyV3.format(), keyed_tools()))
}

fn zaya() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::Zaya.format(), keyed_tools()))
}

fn longcat() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::LongCat.format(), keyed_tools()))
}

fn ling() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::Ling.format(), keyed_tools()))
}

fn glm() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::Glm.format(), keyed_tools()))
}

fn glm_closed_at_stop() -> Box<dyn Parser> {
    Box::new(Engine::new(
        formats::glm().closes_at_stop("call"),
        keyed_tools(),
    ))
}

fn muse_messages() -> Box<dyn Parser> {
    Box::new(Engine::new(
        Format::new("muse messages")
            .terminal("thought", "to=self<|message|>")
            .terminal("answer", "to=user<|message|>")
            .terminal("eot", "<|eot|>")
            .terminal("eom", "<|eom|>")
            .state("outside", Emits::Content)
            .state("reasoning", Emits::Reasoning)
            .state("content", Emits::Content)
            .transition("outside", "thought", "reasoning")
            .transition("outside", "answer", "content")
            .transition("reasoning", "eom", "outside")
            .transition("content", "eot", "outside")
            .transition("content", "eom", "outside")
            .framing("outside")
            .trims("reasoning")
            .trims("content"),
        Declared::default(),
    ))
}

fn ernie() -> Box<dyn Parser> {
    Box::new(Engine::new(
        Format::new("ernie")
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
            .trims("content"),
        Declared::default(),
    ))
}

fn gemma4_template() -> Box<dyn Parser> {
    Box::new(Engine::new(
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
            .trims("reasoning"),
        Declared::default(),
    ))
}

fn inkling_template() -> Box<dyn Parser> {
    Box::new(Engine::new(
        Format::new("inkling template")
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
            .turn_anchor("<|message_model|>"),
        Declared::default(),
    ))
}

fn iquest() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::IQuest.format(), keyed_tools()))
}

fn olmo3() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::Olmo3.format(), Declared::default()))
}

fn lfm2_5() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::Lfm2_5.format(), Declared::default()))
}

fn lfm2_5_quoted() -> Box<dyn Parser> {
    Box::new(Engine::new(
        Table::Lfm2_5Quoted.format(),
        Declared::default(),
    ))
}

fn lfm2_5_single_quoted() -> Box<dyn Parser> {
    Box::new(Engine::new(
        Table::Lfm2_5SingleQuoted.format(),
        Declared::default(),
    ))
}

fn llama4() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::Llama4.format(), recorded_tools()))
}

fn xlam() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::Xlam.format(), Declared::default()))
}

fn minimax_m3() -> Box<dyn Parser> {
    Box::new(Engine::new(
        Table::MinimaxM3.format(),
        Declared::of(&[Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "get_weather".to_string(),
                description: None,
                parameters: Some(value!({"type": "object", "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "opts": {"type": "object", "properties": {"unit": {"type": "string"}}},
                }})),
                strict: None,
                extra: Default::default(),
            },
        }]),
    ))
}

fn kimi_k3() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::KimiK3.format(), Declared::default()))
}

fn muse_spark() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::MuseSpark.format(), Declared::default()))
}

fn kimi_k2() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::KimiK2.format(), Declared::default()))
}

fn kimi() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::Kimi.format(), Declared::default()))
}

fn mistral() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::Mistral.format(), Declared::default()))
}

fn mistral_v13() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::MistralV13.format(), Declared::default()))
}

fn llama_nemotron() -> Box<dyn Parser> {
    Box::new(Engine::new(
        Table::LlamaNemotron.format(),
        Declared::default(),
    ))
}

fn command() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::Command.format(), Declared::default()))
}

fn function_gemma() -> Box<dyn Parser> {
    Box::new(Engine::new(
        Table::FunctionGemma.format(),
        Declared::default(),
    ))
}

fn ergo() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::Ergo.format(), Declared::default()))
}

fn ripple() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::Ripple.format(), Declared::default()))
}

fn beam() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::Beam.format(), keyed_tools()))
}

fn forced() -> Box<dyn Parser> {
    Box::new(Engine::new(
        formats::forced(),
        Declared::default().forcing("get_weather"),
    ))
}

fn plain() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::Plain.format(), Declared::default()))
}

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

fn recorded_tools() -> Declared {
    Declared::of(&[
        tool(
            "get_weather",
            value!({"type": "object", "properties": {
                "city": {"type": "string"},
                "unit": {"type": "string"},
            }}),
        ),
        tool(
            "get_stock_price",
            value!({"type": "object", "properties": {"ticker": {"type": "string"}}}),
        ),
        tool(
            "save_note",
            value!({"type": "object", "properties": {
                "title": {"type": "string"},
                "body": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "meta": {"type": "object"},
            }}),
        ),
    ])
}

fn qwen3_tagged_direct() -> Box<dyn Parser> {
    Box::new(Engine::new(
        Table::Qwen3TaggedDirect.format(),
        recorded_tools(),
    ))
}

fn deepseek_v4() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::DeepSeekV4.format(), Declared::default()))
}

fn deepseek_v3_2() -> Box<dyn Parser> {
    Box::new(Engine::new(
        Table::DeepSeekV3_2.format(),
        Declared::default(),
    ))
}

fn deepseek_v3_1() -> Box<dyn Parser> {
    Box::new(Engine::new(
        Table::DeepSeekV3_1.format(),
        Declared::default(),
    ))
}

fn deepseek_v3() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::DeepSeekV3.format(), Declared::default()))
}

fn json() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::Json.format(), Declared::default()))
}

fn minimax_m2() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::MinimaxM2.format(), recorded_tools()))
}

fn step5() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::Step5.format(), recorded_tools()))
}

fn steptml() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::Steptml.format(), recorded_tools()))
}

fn minicpm5() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::MiniCpm5.format(), recorded_tools()))
}

fn dots3() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::Dots3.format(), recorded_tools()))
}

fn glm4() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::Glm4.format(), recorded_tools()))
}

fn k2_horizon() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::K2Horizon.format(), recorded_tools()))
}

fn gemma4() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::Gemma4.format(), Declared::default()))
}

fn inkling() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::Inkling.format(), Declared::default()))
}

fn inkling2() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::Inkling2.format(), Declared::default()))
}

fn inkling_without_calls() -> Box<dyn Parser> {
    Box::new(Engine::new(
        Table::Inkling.format().without_calls(),
        Declared::default(),
    ))
}

fn inkling_json_answer() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::Inkling.format(), Declared::default()).reads_json_answer())
}

fn word() -> Class {
    Class::new([('0', '9'), ('A', 'Z'), ('_', '_'), ('a', 'z')], false)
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

fn qwen3_shaped() -> Box<dyn Parser> {
    let shape = shape::intern(CallShape {
        header: Pattern::default(),
        name: NameSource::Body,
        arguments: Arguments::Envelope {
            dialect: Dialect::default(),
            name: Path::new(["name"]),
            arguments: Path::new(["arguments"]),
        },
        trailer: Pattern::default(),
        word: word(),
        hold_cap: 8192,
    });
    Box::new(Engine::new(
        formats::qwen3(CallSyntax::Shaped(shape)),
        Declared::default(),
    ))
}

fn gpt_oss_template() -> Box<dyn Parser> {
    let shape = shape::intern(CallShape {
        header: Pattern(
            [
                run(word(), 1, true, Some(Slot::Name)),
                run(Class::any(), 0, false, None),
                Atom::Lit("<|message|>".into()),
            ]
            .into(),
        ),
        name: NameSource::Header,
        arguments: Arguments::Json(Dialect::default()),
        trailer: Pattern::default(),
        word: word(),
        hold_cap: 8192,
    });
    Box::new(Engine::new(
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
            .stop_tokens(["<|return|>", "<|endoftext|>", "<|call|>"]),
        Declared::default(),
    ))
}

fn gpt_oss_table() -> Box<dyn Parser> {
    Box::new(Engine::new(Table::GptOss.format(), Declared::default()))
}

fn space() -> Class {
    Class::new([('\t', '\r'), (' ', ' ')], false)
}

fn none_of(chars: &str) -> Class {
    Class::new(chars.chars().map(|c| (c, c)), true)
}

fn ends_at(consume: impl IntoIterator<Item = Atom>, ahead: impl IntoIterator<Item = Atom>) -> End {
    End {
        consume: Pattern(consume.into_iter().collect()),
        ahead: Pattern(ahead.into_iter().collect()),
    }
}

fn qwen3_5_serve_shaped() -> Box<dyn Parser> {
    Box::new(Engine::new(qwen3_5_serve_table(), keyed_tools()))
}

fn qwen3_5_serve_closed_at_stop() -> Box<dyn Parser> {
    Box::new(Engine::new(
        qwen3_5_serve_table().closes_at_stop("call"),
        keyed_tools(),
    ))
}

fn qwen3_5_serve_table() -> Format {
    let name = none_of(">\n");
    let shape = shape::intern(CallShape {
        header: Pattern(
            [
                run(space(), 0, true, None),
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
                    run(space(), 0, true, None),
                    run(Class::any(), 0, false, Some(Slot::Value)),
                ]
                .into(),
            ),
            ends: [ends_at(
                [
                    run(space(), 0, true, None),
                    Atom::Lit("</parameter>".into()),
                ],
                [],
            )]
            .into(),
            values: ValueParser::Raw,
        },
        trailer: Pattern([Atom::Lit("</function>".into()), run(space(), 0, true, None)].into()),
        word: word(),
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
}

fn muse_shaped() -> Box<dyn Parser> {
    let skip = || run(none_of(">"), 0, false, None);
    let shape = shape::intern(CallShape {
        header: Pattern(
            [
                Atom::Boundary,
                skip(),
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
                    skip(),
                    Atom::Boundary,
                    Atom::Lit("name=\"".into()),
                    run(none_of("\""), 1, true, Some(Slot::Key)),
                    Atom::Lit("\"".into()),
                    skip(),
                    Atom::Lit(">".into()),
                    run(Class::any(), 0, false, Some(Slot::Value)),
                ]
                .into(),
            ),
            ends: [ends_at([Atom::Lit("</atem:parameter>".into())], [])].into(),
            values: ValueParser::Json {
                dialect: Dialect::default(),
                allow_non_json: true,
                strip: true,
            },
        },
        trailer: Pattern::default(),
        word: word(),
        hold_cap: 8192,
    });
    Box::new(Engine::new(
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
            .trims("content"),
        Declared::default(),
    ))
}

fn params_tags() -> Box<dyn Parser> {
    let shape = shape::intern(CallShape {
        header: Pattern::default(),
        name: NameSource::Literal("f".into()),
        arguments: Arguments::Params {
            tag: Pattern(
                [
                    Atom::Lit("<k=".into()),
                    run(word(), 1, true, Some(Slot::Key)),
                    Atom::Lit(">".into()),
                    run(Class::any(), 0, false, Some(Slot::Value)),
                ]
                .into(),
            ),
            ends: [
                ends_at([Atom::Lit("</k>".into())], []),
                ends_at([], [Atom::Lit("<k=".into())]),
            ]
            .into(),
            values: ValueParser::Raw,
        },
        trailer: Pattern::default(),
        word: word(),
        hold_cap: 8192,
    });
    Box::new(Engine::new(
        Format::new("parameters on abstract tags")
            .terminal("call_open", "<c>")
            .terminal("call_close", "</c>")
            .state("content", Emits::Content)
            .state("call", Emits::Arguments)
            .transition("content", "call_open", "call")
            .transition("call", "call_close", "content")
            .calls(CallSyntax::Shaped(shape))
            .closes_at_stop("call"),
        Declared::default(),
    ))
}

fn shaped_tags() -> Box<dyn Parser> {
    let shape = shape::intern(CallShape {
        header: Pattern(
            [
                Atom::Lit("<n=".into()),
                run(word(), 1, true, Some(Slot::Name)),
                Atom::Lit(">".into()),
            ]
            .into(),
        ),
        name: NameSource::Header,
        arguments: Arguments::Json(Dialect::default()),
        trailer: Pattern(
            [
                Atom::Lit("</f>".into()),
                run(Class::new([('\t', '\r'), (' ', ' ')], false), 0, true, None),
            ]
            .into(),
        ),
        word: word(),
        hold_cap: 8192,
    });
    Box::new(Engine::new(
        Format::new("shaped tags")
            .terminal("think_open", "<t>")
            .terminal("think_close", "</t>")
            .terminal("call_open", "<c>")
            .terminal("call_close", "</c>")
            .state("content", Emits::Content)
            .state("reasoning", Emits::Reasoning)
            .state("call", Emits::Arguments)
            .transition("content", "think_open", "reasoning")
            .transition("reasoning", "think_close", "content")
            .transition("content", "call_open", "call")
            .transition("reasoning", "call_open", "call")
            .transition("call", "call_close", "content")
            .calls(CallSyntax::Shaped(shape))
            .closes_at_stop("call"),
        Declared::default(),
    ))
}

const FORMATS: &[Subject] = &[
    Subject {
        name: "sarashina",
        new: || Box::new(Engine::new(Table::Sarashina.format(), Declared::default())),
        outputs: &[
            "hello",
            "[]",
            "[{'name': 'get_weather', 'arguments': {'city': 'Paris'}}]",
        ],
        table: Some(Table::Sarashina),
    },
    Subject {
        name: "ripple",
        new: ripple,
        outputs: RIPPLE_OUTPUTS,
        table: Some(Table::Ripple),
    },
    Subject {
        name: "step5",
        new: step5,
        outputs: STEP5_OUTPUTS,
        table: Some(Table::Step5),
    },
    Subject {
        name: "qwen3",
        new: qwen3,
        outputs: QWEN3_OUTPUTS,
        table: Some(Table::Qwen3),
    },
    Subject {
        name: "qwen3 tagged",
        new: qwen3_tagged,
        outputs: QWEN3_TAGGED_OUTPUTS,
        table: Some(Table::Qwen3Tagged),
    },
    Subject {
        name: "zaya",
        new: zaya,
        outputs: ZAYA_OUTPUTS,
        table: Some(Table::Zaya),
    },
    Subject {
        name: "qwen2.5",
        new: qwen2_5,
        outputs: QWEN3_OUTPUTS,
        table: Some(Table::Qwen2_5),
    },
    Subject {
        name: "deepseek v4.1",
        new: deepseek_v4_1,
        outputs: DSML_OUTPUTS,
        table: Some(Table::DeepSeekV4_1),
    },
    Subject {
        name: "seed-oss",
        new: seed_oss,
        outputs: SEED_OUTPUTS,
        table: Some(Table::SeedOss),
    },
    Subject {
        name: "hy4",
        new: hy4,
        outputs: HY4_OUTPUTS,
        table: Some(Table::Hy4),
    },
    Subject {
        name: "hy_v3",
        new: hy_v3,
        outputs: HY_V3_OUTPUTS,
        table: Some(Table::HyV3),
    },
    Subject {
        name: "longcat",
        new: longcat,
        outputs: LONGCAT_OUTPUTS,
        table: Some(Table::LongCat),
    },
    Subject {
        name: "ling",
        new: ling,
        outputs: LING_OUTPUTS,
        table: Some(Table::Ling),
    },
    Subject {
        name: "glm",
        new: glm,
        outputs: GLM_OUTPUTS,
        table: Some(Table::Glm),
    },
    Subject {
        name: "glm, closed at stop",
        new: glm_closed_at_stop,
        outputs: GLM_STOPPED_OUTPUTS,
        table: None,
    },
    Subject {
        name: "muse messages, framed",
        new: muse_messages,
        outputs: MUSE_OUTPUTS,
        table: None,
    },
    Subject {
        name: "ernie, started in the thought",
        new: ernie,
        outputs: ERNIE_OUTPUTS,
        table: None,
    },
    Subject {
        name: "gemma 4 template, trimmed",
        new: gemma4_template,
        outputs: GEMMA4_TEMPLATE_OUTPUTS,
        table: None,
    },
    Subject {
        name: "inkling template, framed",
        new: inkling_template,
        outputs: INKLING_TEMPLATE_OUTPUTS,
        table: None,
    },
    Subject {
        name: "iquest",
        new: iquest,
        outputs: IQUEST_OUTPUTS,
        table: Some(Table::IQuest),
    },
    Subject {
        name: "olmo3",
        new: olmo3,
        outputs: OLMO3_OUTPUTS,
        table: Some(Table::Olmo3),
    },
    Subject {
        name: "lfm2.5",
        new: lfm2_5,
        outputs: LFM_OUTPUTS,
        table: Some(Table::Lfm2_5),
    },
    Subject {
        name: "lfm2.5_quoted",
        new: lfm2_5_quoted,
        outputs: LFM_OUTPUTS,
        table: Some(Table::Lfm2_5Quoted),
    },
    Subject {
        name: "lfm2.5_single_quoted",
        new: lfm2_5_single_quoted,
        outputs: LFM_OUTPUTS,
        table: Some(Table::Lfm2_5SingleQuoted),
    },
    Subject {
        name: "llama4",
        new: llama4,
        outputs: LLAMA4_OUTPUTS,
        table: Some(Table::Llama4),
    },
    Subject {
        name: "xlam",
        new: xlam,
        outputs: XLAM_OUTPUTS,
        table: Some(Table::Xlam),
    },
    Subject {
        name: "minimax m3",
        new: minimax_m3,
        outputs: M3_OUTPUTS,
        table: Some(Table::MinimaxM3),
    },
    Subject {
        name: "kimi k3",
        new: kimi_k3,
        outputs: KIMI_K3_OUTPUTS,
        table: Some(Table::KimiK3),
    },
    Subject {
        name: "muse spark",
        new: muse_spark,
        outputs: MUSE_SPARK_OUTPUTS,
        table: Some(Table::MuseSpark),
    },
    Subject {
        name: "kimi k2",
        new: kimi_k2,
        outputs: KIMI_K2_OUTPUTS,
        table: Some(Table::KimiK2),
    },
    Subject {
        name: "kimi",
        new: kimi,
        outputs: KIMI_OUTPUTS,
        table: Some(Table::Kimi),
    },
    Subject {
        name: "plain",
        new: plain,
        outputs: PLAIN_OUTPUTS,
        table: Some(Table::Plain),
    },
    Subject {
        name: "qwen3 tagged, the value between the tags",
        new: qwen3_tagged_direct,
        outputs: QWEN3_TAGGED_DIRECT_OUTPUTS,
        table: Some(Table::Qwen3TaggedDirect),
    },
    Subject {
        name: "deepseek v4",
        new: deepseek_v4,
        outputs: DEEPSEEK_V4_OUTPUTS,
        table: Some(Table::DeepSeekV4),
    },
    Subject {
        name: "deepseek v3.2",
        new: deepseek_v3_2,
        outputs: DEEPSEEK_V3_2_OUTPUTS,
        table: Some(Table::DeepSeekV3_2),
    },
    Subject {
        name: "deepseek v3.1",
        new: deepseek_v3_1,
        outputs: DEEPSEEK_V3_1_OUTPUTS,
        table: Some(Table::DeepSeekV3_1),
    },
    Subject {
        name: "deepseek v3",
        new: deepseek_v3,
        outputs: DEEPSEEK_V3_OUTPUTS,
        table: Some(Table::DeepSeekV3),
    },
    Subject {
        name: "json",
        new: json,
        outputs: JSON_OUTPUTS,
        table: Some(Table::Json),
    },
    Subject {
        name: "minimax m2",
        new: minimax_m2,
        outputs: MINIMAX_M2_OUTPUTS,
        table: Some(Table::MinimaxM2),
    },
    Subject {
        name: "steptml",
        new: steptml,
        outputs: STEPTML_OUTPUTS,
        table: Some(Table::Steptml),
    },
    Subject {
        name: "minicpm5",
        new: minicpm5,
        outputs: MINICPM5_OUTPUTS,
        table: Some(Table::MiniCpm5),
    },
    Subject {
        name: "dots3",
        new: dots3,
        outputs: DOTS3_OUTPUTS,
        table: Some(Table::Dots3),
    },
    Subject {
        name: "glm4",
        new: glm4,
        outputs: GLM4_OUTPUTS,
        table: Some(Table::Glm4),
    },
    Subject {
        name: "k2 horizon",
        new: k2_horizon,
        outputs: K2_HORIZON_OUTPUTS,
        table: Some(Table::K2Horizon),
    },
    Subject {
        name: "gemma 4",
        new: gemma4,
        outputs: GEMMA4_OUTPUTS,
        table: Some(Table::Gemma4),
    },
    Subject {
        name: "inkling",
        new: inkling,
        outputs: INKLING_OUTPUTS,
        table: Some(Table::Inkling),
    },
    Subject {
        name: "inkling2",
        new: inkling2,
        outputs: INKLING_OUTPUTS,
        table: Some(Table::Inkling2),
    },
    Subject {
        name: "inkling, no tools",
        new: inkling_without_calls,
        outputs: INKLING_NO_TOOLS_OUTPUTS,
        table: None,
    },
    Subject {
        name: "inkling, json answer",
        new: inkling_json_answer,
        outputs: INKLING_JSON_ANSWER_OUTPUTS,
        table: None,
    },
    Subject {
        name: "mistral",
        new: mistral,
        outputs: MISTRAL_LIST_OUTPUTS,
        table: Some(Table::Mistral),
    },
    Subject {
        name: "mistral v13",
        new: mistral_v13,
        outputs: MISTRAL_OUTPUTS,
        table: Some(Table::MistralV13),
    },
    Subject {
        name: "llama nemotron",
        new: llama_nemotron,
        outputs: LLAMA_NEMOTRON_OUTPUTS,
        table: Some(Table::LlamaNemotron),
    },
    Subject {
        name: "command",
        new: command,
        outputs: COMMAND_OUTPUTS,
        table: Some(Table::Command),
    },
    Subject {
        name: "function gemma",
        new: function_gemma,
        outputs: FUNCTION_GEMMA_OUTPUTS,
        table: Some(Table::FunctionGemma),
    },
    Subject {
        name: "ergo",
        new: ergo,
        outputs: ERGO_OUTPUTS,
        table: Some(Table::Ergo),
    },
    Subject {
        name: "beam",
        new: beam,
        outputs: BEAM_OUTPUTS,
        table: Some(Table::Beam),
    },
    Subject {
        name: "qwen3, its calls as a shape",
        new: qwen3_shaped,
        outputs: QWEN3_OUTPUTS,
        table: None,
    },
    Subject {
        name: "gpt-oss test template, its calls as a shape",
        new: gpt_oss_template,
        outputs: GPT_OSS_OUTPUTS,
        table: None,
    },
    Subject {
        name: "gpt_oss",
        new: gpt_oss_table,
        outputs: GPT_OSS_TABLE_OUTPUTS,
        table: Some(Table::GptOss),
    },
    Subject {
        name: "shaped calls on abstract tags",
        new: shaped_tags,
        outputs: SHAPED_TAGS_OUTPUTS,
        table: None,
    },
    Subject {
        name: "qwen 3.5 serve template, its calls as a shape",
        new: qwen3_5_serve_shaped,
        outputs: QWEN3_5_SERVE_OUTPUTS,
        table: None,
    },
    Subject {
        name: "qwen 3.5 serve template, its calls as a shape, closed at stop",
        new: qwen3_5_serve_closed_at_stop,
        outputs: QWEN3_5_SERVE_OUTPUTS,
        table: None,
    },
    Subject {
        name: "muse glimmer template, its calls as a shape",
        new: muse_shaped,
        outputs: MUSE_CALLS_OUTPUTS,
        table: None,
    },
    Subject {
        name: "parameters on abstract tags",
        new: params_tags,
        outputs: PARAMS_TAGS_OUTPUTS,
        table: None,
    },
    Subject {
        name: "forced",
        new: forced,
        outputs: FORCED_OUTPUTS,
        table: None,
    },
];

const QWEN3_5_SERVE_OUTPUTS: &[&str] = &[
    "<think>\nThe user wants the weather.\n</think>\n\nLet me check.\n<tool_call>\n\
     <function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n\
     </parameter>\n</function>\n</tool_call>",
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n\
     </tool_call>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n\
     </function>\n</tool_call>",
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</tool_call>\n\
     More text</function></tool_call>",
    "<tool_call>\nnot a function</tool_call>Hi",
    "<tool_call>\n<function=get_weather>\nnoise <parameter=city>  Paris  </parameter> junk \
     <parameter=days>4</parameter></function>\n</tool_call>",
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</function>\n</tool_call>",
    "<tool_call>\n<function=get_weather>\n<parameter=days>\n</parameter>\n<parameter=city>\n\
     New\nYork\n</parameter>\n</function>\n</tool_call>",
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nPar",
    "<tool_call>\n<function=get_weather>\n<parame",
    "<tool_call>\n<fun",
    "",
];

const MUSE_CALLS_OUTPUTS: &[&str] = &[
    "to=self<|message|>Plan.<|eom|><|start|>assistant<atem:invoke name=\"get_weather\">\
     <atem:parameter name=\"city\">Paris</atem:parameter><atem:parameter name=\"days\">3\
     </atem:parameter></atem:invoke>",
    "<atem:invoke id=\"1\" name=\"lookup\"><atem:parameter type=\"string\" name=\"q\">x y\
     </atem:parameter> <atem:parameter name=\"ids\">[1, 2]</atem:parameter></atem:invoke>",
    "<atem:invoke id=\"1\">text</atem:invoke> to=user<|message|>Hi<|eot|>",
    "<atem:invoke name=\"f\"></atem:invoke><atem:invoke name=\"g\"><atem:parameter \
     name=\"o\">{\"a\": true}</atem:parameter></atem:invoke>",
    "<atem:invoke name=\"f\"><atem:parameters name=\"x\">1</atem:parameter></atem:invoke>",
    "<atem:invoke name=\"f\"><atem:parameter name=\"q\">cut",
    "",
];

const PARAMS_TAGS_OUTPUTS: &[&str] = &[
    "<c><k=a>1<k=b>2</k></c>",
    "Hi <c>junk<k=a>1</k> mid <k=b>x y</k>tail</c> bye",
    "<c><k=a b>1</k><k=c>[1, 2]</k></c>",
    "<c><k=a>1</k><k=a>2</k></c>",
    "<c><k=a>1<k=b>2",
    "<c><k=",
    "<c><k=a>{\"x\": [1, {\"y\": null}]}</k>",
    "",
];

const GPT_OSS_OUTPUTS: &[&str] = &[
    "<|channel|>analysis<|message|>User asks for the weather.<|end|><|start|>assistant\
     <|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>\
     {\"city\": \"Paris\", \"days\": 3}",
    "<|channel|>commentary to=functions.get_weather<|message|>{\"city\": \"Par",
    "<|channel|>commentary to=functions.<|channel|>final<|message|>Hi",
    "<|channel|>commentary to=functions.get_weather json",
    "Hello <|channel|>final<|message|> It is sunny. <|end|> after",
    "<|channel|>commentary to=functions.f<|message|>not json",
    "<|channel|>commentary to=functions.f<|message|>{} trailing",
    "",
    "<|channel|>commentary to=functions.get_weather<|message|>{\"city\": \"Paris\", \"days\": ,}",
];

const GPT_OSS_TABLE_OUTPUTS: &[&str] = &[
    "<|channel|>analysis<|message|>User asks for the weather.<|end|><|start|>assistant\
     <|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>\
     {\"city\": \"Paris\", \"days\": 3}",
    " to=functions.get_weather<|channel|>commentary json<|message|>{\"city\": \"Par",
    "<|channel|>analysis to=functions.get-weather.v2 <|constrain|>json<|message|>{}",
    "<|channel|>commentary<|message|>Looking it up.<|end|><|start|>assistant<|channel|>final\
     <|message|>Done.",
    " to=python<|channel|>analysis<|message|>print(1)<|end|><|start|>assistant<|channel|>final\
     <|message|>Done.",
    "<|channel|>analysis to=browser.search code<|message|>{\"query\": \"x\"}",
    "<|channel|>commentary to=repo_browser.print_tree <|constrain|>json<|message|>{\"path\": \".\"}",
    "<|message|>Plain.<|end|> after",
    "<|channel|>commentary to=functions.<|channel|>final<|message|>Hi",
    "<|channel|>commentary to=functions.get_weather json",
    "<|channel|>commentary to=functions.get_weather json<|message|><|start|>assistant",
    "",
];

const SHAPED_TAGS_OUTPUTS: &[&str] = &[
    "Sure.<c><n=f>{\"a\": 1}</f>\n</c>Done.",
    "Hi <c><x>bye",
    "<t>plan <c>oops</t>ok",
    "<c><c><n=f>{}</f></c>",
    "<c><n=f>{}</c>x</f></c>",
    "<c><n=f>{\"a\": [1, 2",
    "<c><n=f>{\"a\": 1</f>\n</c>Done.",
    "<c><n=f>{}</f>",
    "<c><n=",
    "",
];

const M3_OUTPUTS: &[&str] = &[
    "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"write_file\">]<]minimax[>[\
     <path>App.vue]<]minimax[>[</path>]<]minimax[>[<content><template>\n  <div>{{ msg }}</div>\n\
     </template>\n]<]minimax[>[</content>]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>",
    "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"list_users\">]<]minimax[>[\
     <$filter>startswith(name, 'A')]<]minimax[>[</$filter>]<]minimax[>[<$top>5]<]minimax[>[</$top>\
     ]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>",
    "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"get_weather\">]<]minimax[>[\
     <city>Paris]<]minimax[>[</city>]<]minimax[>[<days>3]<]minimax[>[</days>]<]minimax[>[\
     <tags>]<]minimax[>[<item>a]<]minimax[>[</item>]<]minimax[>[<item>b]<]minimax[>[</item>\
     ]<]minimax[>[</tags>]<]minimax[>[<opts>]<]minimax[>[<unit>C]<]minimax[>[</unit>]<]minimax[>[\
     </opts>]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>",
    "<mm:think>A plan.</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"f\">\
     ]<]minimax[>[<pts>]<]minimax[>[<item>]<]minimax[>[<x>1</x>]<]minimax[>[<y>2.5</y>\
     ]<]minimax[>[</item>]<]minimax[>[</pts>]<]minimax[>[<empty>]<]minimax[>[</empty>\
     ]<]minimax[>[</invoke>\n]<]minimax[>[<invoke name=\"g\">]<]minimax[>[</invoke>\n\
     ]<]minimax[>[</tool_call>",
    "</mm:think><tool_call>\n<invoke name=\"get_weather\"><city>Par",
    "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"get_weather\">]<]minimax[>[\
     <city>Par]<]minimax[>[<days>3]<]minimax[>[</days>]<]minimax[>[<opts>]<]minimax[>[<unit>C\
     ]<]minimax[>[<city>x]<]minimax[>[</opts>]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>",
    "</mm:think><tool_call>\n<invoke name=\"get_weather\"><city>Par</tool_call>",
    "</mm:think><tool_call>\n<invoke name=\"get_weather\"><opts><unit>C</tool_call>",
    "</mm:think><tool_call>\n<invoke name=\"get_weather\"><city>Par</ci</invoke>\n</tool_call>",
    "</mm:think><tool_call>\n<invoke name=\"get_weather\"><opts><unit>C</unit><days>3",
    "</mm:think><tool_call>\n<invoke name=\"f\"><a>x</a><invoke name=\"g\"><b>y</b></invoke>\n\
     </tool_call>",
    "</mm:think><tool_call>\n<invoke name=\"f\"><opts><a>1</a><b>tex</tool_call>Sunny.",
    "<tool_call>\n<invoke name=\"f\"><expr>a < b and c > d</expr>junk<n>1</n><q>a <b> c</q>\
     </x></invoke>\n</tool_call>",
    "<tool_call>\n<invoke name=\"get_weather\"><city> </city><año>2024</año><opts><deep><item>\
     </item><item>x</item></deep></opts><tags><item><item>a</item></item></tags></invoke>\n\
     </tool_call>",
    "<tool_call>\n<invoke name=\"\"><a>1</a></invoke>\n<invoke name=\"g\"></invoke>\n</tool_call>",
    "<tool_call>\n<invoke name=\"f\" x=\"y\"><a>1</a></invoke>\n</tool_call>",
    "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"get_weather\">]<]minimax[>[\
     <city>Paris]<]minimax[>[</city>]<]minimax[>[</invoke>\n]<]minimax[>[</invoke>\n]<]minimax[>[\
     <invoke name=\"get_weather\">]<]minimax[>[<days>3]<]minimax[>[</days>]<]minimax[>[</invoke>\n\
     ]<]minimax[>[</city>]<]minimax[>[</tool_call>",
    "<tool_call>\n<invoke name=\"get_weather\"><city>Paris</city></invoke>\nsee</invoke> there\n\
     </tool_call>",
    "<tool_call>\n<invoke name=\"get_weather\"><city>Paris</city></invoke>\n</ci]<]minimax[>[\
     <invoke name=\"g\"></invoke>\n</tool_call>",
    "<tool_call>\n<invoke name=\"get_weather\"><city>Paris</city></invoke>\n</ci</tool_call>",
    "<tool_call>\n<invoke name=\"get_weather\"><city>Paris</city></invoke>\n</ci",
    "<tool_call>\nprose where an invoke should be\n</tool_call>",
    "</mm:think>Hello, no call.]<]minimax[>[ And a stray separator.",
    "Plain prose with no marker at all.",
    "<mm:think>Only a thought.",
    "",
];

const MUSE_SPARK_OUTPUTS: &[&str] = &[
    " to=self<|message|>The user asks about Paris.<|eom|>\
     <|start|>assistant to=commentary<|message|>Checking.<|eom|>\
     <|start|>assistant to=get_weather<|message|><atem:function_calls>\n\
     <atem:invoke name=\"get_weather\">\n\
     <atem:parameter name=\"city\">Paris</atem:parameter>\n\
     <atem:parameter name=\"days\">3</atem:parameter>\n\
     </atem:invoke>\n</atem:function_calls>",
    " to=self<|message|>Plan.<|eom|><|start|>assistant to=user<|message|>It is sunny.",
    " to=f<|message|><atem:function_calls>\n<atem:invoke name=\"f\">\n\
     <atem:parameter name=\"s\">a \"quoted\" line\nand a \\ backslash</atem:parameter>\n\
     <atem:parameter name=\"n\">1.5</atem:parameter>\n\
     <atem:parameter name=\"b\">true</atem:parameter>\n\
     <atem:parameter name=\"z\">null</atem:parameter>\n\
     <atem:parameter name=\"a\">[1, \"two\"]</atem:parameter>\n\
     <atem:parameter name=\"o\">{\"k\": {\"v\": 1}}</atem:parameter>\n\
     </atem:invoke>\n</atem:function_calls><|eom|>\
     <|start|>assistant to=g<|message|><atem:function_calls>\n<atem:invoke name=\"g\">\n\
     </atem:invoke>\n</atem:function_calls>",
    " to=lookup<|message|><atem:function_calls>\n\
     <atem:invoke id=\"1\" name=\"lookup\">\n\
     <atem:parameter type=\"string\" name=\"q\">x y</atem:parameter>\n\
     </atem:invoke>\n</atem:function_calls>",
    " to=user<|message|>Example: <atem:function_calls>\n<atem:invoke name=\"f\">\n\
     </atem:invoke>\n</atem:function_calls><|eot|>",
    " to=f<|message|><atem:function_calls>\n<atem:invoke name=\"f\">\n\
     <atem:parameter name=\"s\">cut<|eom|><|start|>assistant to=user<|message|>Done",
    " junk to=user<|message|>\nHi\n",
    "<atem:invoke id=\"1\">text</atem:invoke> to=user<|message|>Hi",
    " to=self<|message|>A thought cut<|eom|><|start|>assistant to=us",
    " to=f<|message|><atem:function_calls>\n\
     <atem:invoke name=\"a<atem:invoke\" x<atem:invoke>text</atem:function_calls>",
    "unframed text",
];

const KIMI_OUTPUTS: &[&str] = &[
    "◁think▷The user greets me.◁/think▷Hello!",
    "◁think▷Need the weather.◁/think▷<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"city\": \"Paris\"}<|tool_call_end|><|tool_calls_section_end|>",
    "Hello!",
    "◁think▷The user gre",
    "First. ◁think▷Then a thought.◁/think▷Then the rest.",
    "<think>a plan</think>Sure.",
];

const KIMI_K2_OUTPUTS: &[&str] = &[
    "<think>Need the weather.</think><|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"city\": \"Paris\"}<|tool_call_end|><|tool_calls_section_end|>",
    "<think>I need to use the detailed_weather_forecast function with:\n- location: \"London, United Kingdom\"\n- days: 3\n\nLet me make this function call.</think><|tool_calls_section_begin|><|tool_call_begin|>functions.detailed_weather_forecast:0<|tool_call_argument_begin|>{\"location\": \"London, United Kingdom\", \"days\": 3, \"details\": [\"high_low_temperature\", \"humidity\", \"precipitation\"]}<|tool_call_end|><|tool_calls_section_end|>",
    "<think>The user wants the top 5 popular artworks, sorted by popularity. Let me make this function call.</think><|tool_calls_section_begin|><|tool_call_begin|>functions.metropolitan_museum_get_top_artworks:0<|tool_call_argument_begin|>{\"number\": 5, \"sort_by\": \"popularity\"}<|tool_call_end|><|tool_calls_section_end|>",
    "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"city\": \"Paris\"}<|tool_call_end|><|tool_call_begin|>functions.get_weather:1<|tool_call_argument_begin|>{\"city\": \"Rome\", \"days\": 3}<|tool_call_end|><|tool_calls_section_end|>",
    "Let me check.<|tool_calls_section_begin|><|tool_call_begin|>functions.get_stock_price:0<|tool_call_argument_begin|>{}<|tool_call_end|><|tool_calls_section_end|>",
    "<think>Plan.</think>It is sunny.",
    "Hello!",
    "<|tool_calls_section_begin|><|tool_call_begin|>functions.save_note:0<|tool_call_argument_begin|>{\"body\": \"a <|tool_call_end|> b\"}<|tool_call_end|><|tool_calls_section_end|>",
    "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"city\": \"Par",
    "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>",
    "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|><|tool_call_end|><|tool_calls_section_end|>",
    "<|tool_calls_section_begin|><|tool_call_begin|>get_weather:0<|tool_call_argument_begin|>{\"city\": \"Paris\"}<|tool_call_end|><|tool_calls_section_end|>",
    "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather<|tool_call_argument_begin|>{\"city\": \"Paris\"}<|tool_call_end|><|tool_calls_section_end|>",
    "<|tool_calls_section_begin|><|tool_call_begin|>functions.f:0<|tool_call_argument_begin|>not json<|tool_call_end|><|tool_calls_section_end|>",
    "<|tool_calls_section_begin|><|tool_call_begin|>functions.f:0<|tool_call_argument_begin|>{} trailing<|tool_call_end|><|tool_calls_section_end|>",
    "<|tool_calls_section_begin|>stray<|tool_call_begin|>functions.f:0<|tool_call_argument_begin|>{}<|tool_call_end|><|tool_calls_section_end|>",
    "<|tool_calls_section_begin|><|tool_call_begin|>functions.f:0<|tool_call_argument_begin|>{}<|tool_calls_section_end|>",
    "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"city\": \"Paris\"}<|tool_call_end|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"city\": \"Rome\"}<|tool_call_end|><|tool_calls_section_end|>",
    "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"city\": \"Paris\"}<|tool_call_end|><|tool_call_begin|> functions.get_weather:0 <|tool_call_argument_begin|>{\"city\": \"Rome\"}<|tool_call_end|><|tool_calls_section_end|>",
    "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:1<|tool_call_argument_begin|>{\"city\": \"Paris\"}<|tool_call_end|><|tool_call_begin|>functions.get_weather:10<|tool_call_argument_begin|>{\"city\": \"Rome\"}<|tool_call_end|><|tool_calls_section_end|>",
    "<|tool_calls_section_begin|><|tool_call_begin|>functions.save_note:0<|tool_call_argument_begin|>{\"title\": \"計画 🌍\", \"body\": \"a \\\"q\\\" \\\\ b\\nc\", \"tags\": [\"a\", \"b\"], \"meta\": {\"nested\": {\"deep\": [1, 2.5, true, null]}}}<|tool_call_end|><|tool_calls_section_end|>",
    "<|tool_calls_section_begin|><|tool_call_begin|>functions.save_note:0<|tool_call_argument_begin|>{\"title\": \"Braces\", \"body\": \"a } b { c\"}<|tool_call_end|><|tool_calls_section_end|>",
    "<think>unfinished",
    "",
];

const KIMI_K3_OUTPUTS: &[&str] = &[
    "<|open|>think<|sep|><|close|>think<|sep|>\
     <|open|>response<|sep|><|close|>response<|sep|><|open|>tools<|sep|>\
     <|open|>call tool=\"ChaDri_change_drink\" index=\"1\"<|sep|>\
     <|open|>argument key=\"drink_id\" type=\"string\"<|sep|>latte<|close|>argument<|sep|>\
     <|open|>argument key=\"new_preferences\" type=\"object\"<|sep|>\
     {\"size\": \"large\", \"temperature\": \"hot\"}<|close|>argument<|sep|>\
     <|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|>",
    "<|open|>think<|sep|>Janet sells 9 eggs.\nShe makes $18.<|close|>think<|sep|>\
     <|open|>response<|sep|>18<|close|>response<|sep|><|close|>message<|sep|>",
    "<|open|>think<|sep|>The answer is 42.<|close|>response<|sep|><|close|>message<|sep|>",
    "<|open|>think<|sep|><|close|>think<|sep|>\
     <|open|>response<|sep|><|close|>response<|sep|>\
     <|open|>tools<|sep|><|open|>call tool=\"f\" index=\"1\"<|sep|>\
     <|open|>argument key=\"s\" type=\"string\"<|sep|>a \"quoted\" line\nand a \\ backslash\
     <|close|>argument<|sep|>\
     <|open|>argument key=\"n\" type=\"number\"<|sep|>1.5<|close|>argument<|sep|>\
     <|open|>argument key=\"b\" type=\"boolean\"<|sep|>true<|close|>argument<|sep|>\
     <|open|>argument key=\"z\" type=\"null\"<|sep|>null<|close|>argument<|sep|>\
     <|open|>argument key=\"a\" type=\"array\"<|sep|>[1, \"x\"]<|close|>argument<|sep|>\
     <|open|>argument key=\"o\" type=\"object\"<|sep|>{\"k\": null}<|close|>argument<|sep|>\
     <|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|>",
    "<|open|>think<|sep|><|close|>think<|sep|>\
     <|open|>tools<|sep|><|open|>call tool=\"f\" index=\"1\"<|sep|>\
     <|open|>argument key=\"a\" type=\"boolean\"<|sep|>true<|close|>argument<|sep|>\
     <|close|>call<|sep|><|open|>call tool=\"g\" index=\"2\"<|sep|>\
     <|open|>call tool=\"h\" index=\"3\"<|sep|>\
     <|open|>argument key=\"b\" type=\"string\"<|sep|>x<|close|>tools<|sep|>\
     <|close|>message<|sep|>",
    "<|open|>think<|sep|><|close|>think<|sep|>\
     <|open|>tools<|sep|><|open|>call tool=\"f\"<|sep|>\
     <|open|>argument key=\"a\" type=\"number\"<|sep|>1<|close|>argument<|sep|>\
     <|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|>",
    "<|open|>think<|sep|><|close|>think<|sep|>\
     <|open|>tools<|sep|><|open|>call tool=\"f\" index=\"x\"<|sep|>\
     <|open|>argument key=\"a\" type=\"date\"<|sep|>2026<|close|>argument<|sep|>\
     <|open|>argument key=\"b\" type=\"number\"<|sep|>2<|close|>argument<|sep|>\
     <|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|>",
    "<|open|>think<|sep|><|close|>think<|sep|>\
     <|open|>tools<|sep|><|open|>call tool=\"f\" index=\"1\"<|sep|>\
     <|open|>argument key=\"city\" type=\"string\"<|sep|>Par",
    "<|open|>think<|sep|><|close|>think<|sep|>\
     <|open|>tools<|sep|><|open|>call tool=\"f\" index=\"1\"<|sep|>\
     <|open|>argument key=\"city\" type=\"string\"<|sep|>Par<|close|>call<|sep|><|close|>tools<|sep|>\
     <|close|>message<|sep|>",
    "<|open|>think<|sep|><|close|>think<|sep|>\
     <|open|>tools<|sep|><|open|>call tool=\"f\" index=\"1\"<|sep|>\
     <|open|>argument key=\"n\" type=\"number\"<|sep|>12",
    "<|open|>think<|sep|><|close|>think<|sep|>\
     <|open|>tools<|sep|><|open|>call tool=\"f\" index=\"1\"<|sep|>\
     <|open|>argument key=\"a\" type=\"null\"<|sep|>null<|close|>argument<|sep|>\
     <|close|>message<|sep|>",
    "<|open|>think<|sep|><|close|>think<|sep|>\
     <|open|>response<|sep|>Hi<|open|>tools<|sep|>\
     <|open|>call tool=\"f\" index=\"1\"<|sep|><|close|>call<|sep|><|close|>tools<|sep|>\
     <|close|>message<|sep|>",
    "<|open|>think<|sep|><|close|>think<|sep|>\
     <|open|>tools<|sep|><|open|>call tool=\"<|close|>tools<|sep|>\
     <|close|>message<|sep|>",
    "<|open|>think<|sep|><|close|>think<|sep|>\
     <|open|>tools<|sep|>prose where a call should be<|close|>tools<|sep|>",
    "<|open|>think<|sep|><|close|>think<|sep|>\
     \nHello<|open|>response<|sep|>Hi<|close|>response<|sep|>\
     <|close|>message<|sep|>",
    "<|open|>think<|sep|>A thought cut by the end of the turn.\
     <|close|>message<|sep|>",
    "<|close|>message<|sep|>",
    "<|open|>think<|sep|>A plan.<|open|>response<|sep|>Hi<|close|>response<|sep|>\
     <|close|>message<|sep|>",
    "<|open|>think<|sep|>A plan.<|open|>tools<|sep|><|open|>call tool=\"f\" index=\"1\"<|sep|>\
     <|open|>argument key=\"a\" type=\"string\"<|sep|>x<|close|>argument<|sep|><|close|>call<|sep|>\
     <|close|>tools<|sep|><|close|>message<|sep|>",
    "<|open|>think<|sep|>Only a thought.",
    "Plain prose with no marker at all.",
    "",
    // Nested one container past `PartialJson::DEFAULT_MAX_DEPTH`, the arguments object counted.
    "<|open|>think<|sep|><|close|>think<|sep|>\
     <|open|>response<|sep|><|close|>response<|sep|><|open|>tools<|sep|>\
     <|open|>call tool=\"f\" index=\"1\"<|sep|>\
     <|open|>argument key=\"o\" type=\"object\"<|sep|>[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[1]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]<|close|>argument<|sep|>\
     <|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|>",
    "<|open|>think<|sep|><|close|>think<|sep|>\
     <|open|>response<|sep|><|close|>response<|sep|><|open|>tools<|sep|>\
     <|open|>call tool=\"f\" index=\"1\"<|sep|>\
     <|open|>argument key=\"o\" type=\"object\"<|sep|>[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[",
    "<|open|>think<|sep|><|close|>think<|sep|>\
     <|open|>response<|sep|><|close|>response<|sep|><|open|>tools<|sep|>\
     <|open|>call tool=\"f\" index=\"1\"<|sep|>\
     <|open|>argument key=\"o\" type=\"object\"<|sep|>{\"\\u1\"=",
    "<|open|>think<|sep|><|close|>think<|sep|>\
     <|open|>response<|sep|><|close|>response<|sep|><|open|>tools<|sep|>\
     <|open|>call tool=\"f\" index=\"1\"<|sep|>\
     <|open|>argument key=\"o\" type=\"object\"<|sep|>{\"\\u1\"",
    "<|open|>think<|sep|><|close|>think<|sep|>\
     <|open|>response<|sep|><|close|>response<|sep|><|open|>tools<|sep|>\
     <|open|>call tool=\"f\" index=\"1\"<|sep|>\
     <|open|>argument key=\"o\" type=\"object\"<|sep|>[\"\\u1\"]",
];

const PLAIN_OUTPUTS: &[&str] = &[
    "Janet sells 16 - 3 - 4 = <<16-3-4=9>>9 duck eggs a day.\nShe makes 9 * 2 = $<<9*2=18>>18 \
     every day at the farmer\u{2019}s market.\n#### 18",
    "```diff\ndiff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n```",
    "<think>a plan</think>Sure.<tool_call>{\"name\": \"f\", \"arguments\": {}}</tool_call>",
    "[{\"name\": \"f\", \"arguments\": {\"a\": 1}}]",
    "You're welcome! Let me know if there's anything else. ",
    "\n\nLeading and trailing whitespace stay.\n\n",
    "日本語のテキストと emoji 🙂 and a tab\tand a backslash \\",
    "",
];

const XLAM_OUTPUTS: &[&str] = &[
    "[{\"name\": \"plot_sine_wave\", \"arguments\": {\"start_range\": 0, \"end_range\": 2.0 * Math.PI, \"frequency\": 5}}]",
    "[{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}, \
     {\"name\": \"get_stock_price\", \"arguments\": {}}]",
    "[{\"name\": \"get_weather\", \"argu",
    "[{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}",
    "  [ ]",
    "[{\"name\": \"f\", \"arguments\": {}} junk {\"name\": \"g\", \"arguments\": {}}] after",
    "Hello, [not a list].",
    "",
    "[{\"name\": \"get_weather\"}]",
    "[{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\",}}]",
];

const OLMO3_OUTPUTS: &[&str] = &[
    "<function_calls>get_weather(city=\"Paris\", days=3, prefs={\"size\": \"large\", \"deep\": \
     [1, 2.5, true, null]})\nget_stock_price()</function_calls>",
    "<function_calls>get_weather(city=\"Par",
    "<function_calls>get_weather(city=\"Paris\"",
    "<function_calls>get_weather(",
    "<function_calls>get_weather(city=\"Paris\")\nget_stock_price(",
    "<function_calls>get_weather(</function_calls>",
    "<function_calls>get_weather(city=\"Paris\",</function_calls>",
    "<function_calls>get_weather(city=\"Par</function_calls>\nDone.",
    "<function_calls>get_weather(city=, days=3)\nget_stock_price(q= )</function_calls>",
    "<function_calls>I will call:\nget_weather(city=\"a)b\", n=-1.5e3)</function_calls>\nDone.",
    "<function_calls></function_calls>",
    "Hello!",
];

const LFM_OUTPUTS: &[&str] = &[
    "<|tool_call_start|>[get_weather(city='Paris', note='it\\'s fine'), get_stock_price()]\
     <|tool_call_end|>",
    // Nested one container past `PartialJson::DEFAULT_MAX_DEPTH`, the arguments object counted.
    "<|tool_call_start|>[get_weather(days=[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[1]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]])]<|tool_call_end|>",
    "<|tool_call_start|>[get_weather(days=[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[",
    "<|tool_call_start|>[get_weather(days=[\"\\u1\"]",
    "<|tool_call_start|>[get_weather(city='Par",
    "<|tool_call_start|>[get_weather(",
    "<|tool_call_start|>[get_weather(ci",
    "<|tool_call_start|>[get_weather(city='Paris', ",
    "<|tool_call_start|>[get_weather(city='Paris'), get_stock_price(",
    "<|tool_call_start|>[get_weather(<|tool_call_end|>",
    "<|tool_call_start|>[get_weather(city='Paris'), get_stock_price(<|tool_call_end|>",
    "<|tool_call_start|>[get_weather(ci<|tool_call_end|>",
    "<|tool_call_start|>[get_weather(city='Paris', <|tool_call_end|>",
    "<|tool_call_start|>[get_weather(city='Par<|tool_call_end|>Then text.",
    "<|tool_call_start|>[get_weather(city=), get_stock_price(city='Paris', days= )]\
     <|tool_call_end|>",
    "<think>The user asks.</think><|tool_call_start|>[get_weather(city='計画 🌍 \"q\"')]\
     <|tool_call_end|>",
    "<|tool_call_start|>[]<|tool_call_end|>Nothing to call.",
];

const LLAMA4_OUTPUTS: &[&str] = &[
    "[get_weather(city=\"Paris\", days=\"3\"), get_stock_price()]",
    "Let me check.[get_weather(city=\"Paris\", unit=\"celsius\")]",
    "[save_note(title=\"計画 🌍\", tags=\"['a', 'b']\", meta=\"{'deep': [1, 2.5, True, None]}\")]",
    "<|python_start|>[get_weather(city='Paris', days=3)]<|python_end|>",
    "<|python_start|>print(1)<|python_end|>",
    "See [1] and [a link](https://example.com); the list [a, b] is prose.",
    "[get_weather(city=\"Paris\")]\n\nDone.",
    "[get_weather(\"Paris\", days=3) junk, get_stock_price()] after",
    "Hello!",
    "[get_wea",
    "[get_weather(city=\"Par",
];

const MISTRAL_LIST_OUTPUTS: &[&str] = &[
    "[TOOL_CALLS] [{\"name\": \"plot_sine_wave\", \"arguments\": {\"start_range\": 0, \"end_range\": 2.0 * Math.PI, \"frequency\": 5}, \"id\": \"call00000\"}]",
    "[TOOL_CALLS] [{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}, \"id\": \"call00000\"}]",
    "[TOOL_CALLS][{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": [1, 2.5, true, null]}}, {\"name\": \"get_stock_price\", \"arguments\": {}}]",
    "Let me check.[TOOL_CALLS] [{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}, \"id\": \"call00000\"}]",
    "[TOOL_CALLS] [{\"name\": \"save_note\", \"arguments\": {\"title\": \"計画 🌍\", \"body\": \"a ] b [TOOL_CALLS] c\"}, \"id\": \"call00000\"}]",
    "[TOOL_CALLS] [{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}, \"id\": \"call00000\"}][TOOL_CALLS] [{\"name\": \"get_stock_price\", \"arguments\": {}, \"id\": \"call00001\"}]",
    "[TOOL_CALLS] [{\"name\": \"get_weather\", \"argu",
    "[TOOL_CALLS] not a list",
    "The marker is [TOOL_CALLS]; the list follows it.",
    "Hello!",
];

const MISTRAL_OUTPUTS: &[&str] = &[
    "[TOOL_CALLS]plot_sine_wave[ARGS]{\"start_range\": 0, \"end_range\": 2.0 * Math.PI, \"frequency\": 5}",
    "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\", \"days\": [1, 2.5, true, null]}",
    "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}[TOOL_CALLS]get_stock_price[ARGS]{}",
    "Let me check.[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}",
    "[THINK]The user asks about Paris.[/THINK][TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}",
    "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Par",
    "[TOOL_CALLS]get_wea",
    "[TOOL_CALLS][TOOL_CALLS]get_weather[ARGS]{}",
    "[TOOL_CALLS]get_weather[ARGS]{\"city\": @}",
    "[TOOL_CALLS]get_weather[ARGS]{} trailing",
    "[THINK]Only a thought.[/THINK]",
    "Hello!",
    "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Pa\nris\"}",
    "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\", }",
    "[TOOL_CALLS]get_weather[ARGS]{\"city\": ,}[TOOL_CALLS]get_stock_price[ARGS]{}",
];

const COMMAND_OUTPUTS: &[&str] = &[
    "<|START_THINKING|>The user asks about Paris.<|END_THINKING|><|START_ACTION|>[\n    \
     {\"tool_call_id\": \"0\", \"tool_name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}},\n    \
     {\"tool_call_id\": \"1\", \"tool_name\": \"get_stock_price\", \"parameters\": {}}\n]<|END_ACTION|>",
    "<|START_THINKING|>No tool is needed.<|END_THINKING|><|START_RESPONSE|>Hello!<|END_RESPONSE|>",
    "Hello!",
    "<|START_ACTION|>[\n    {\"tool_call_id\": \"0\", \"tool_name\": \"get_weather\", \"parameters\": {\"city\": \"Par",
    "<|START_ACTION|>not a list<|END_ACTION|>",
];

const LLAMA_NEMOTRON_OUTPUTS: &[&str] = &[
    "<TOOLCALL>[{\"name\": \"plot_sine_wave\", \"arguments\": {\"start_range\": 0, \"end_range\": 2.0 * Math.PI, \"frequency\": 5}}]</TOOLCALL>",
    "<TOOLCALL>[{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": \
     [1, 2.5, true, null]}}]</TOOLCALL>",
    "<TOOLCALL>[{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}, \
     {\"name\": \"get_stock_price\", \"arguments\": {}}]</TOOLCALL>",
    "Let me check.<TOOLCALL>[{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}]\
     </TOOLCALL>",
    "<think>The user asks about Paris.</think><TOOLCALL>[{\"name\": \"get_weather\", \
     \"arguments\": {\"city\": \"Paris\"}}]</TOOLCALL>",
    "<TOOLCALL>[{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Par",
    "<TOOLCALL>[{\"name\": \"get_wea",
    "<TOOLCALL>[]</TOOLCALL>",
    "<TOOLCALL>not a list</TOOLCALL>",
    "<TOOLCALL>[{\"name\": \"get_weather\", \"arguments\": {}} junk]</TOOLCALL> after",
    "<think>Only a thought.</think>",
    "Hello!",
    "<TOOLCALL>[{\"name\": \"get_weather\"}]</TOOLCALL>",
];

const FUNCTION_GEMMA_OUTPUTS: &[&str] = &[
    "<start_function_call>call:get_weather{city:<escape>Paris<escape>,days:[1,2.5,true,None]}\
     <end_function_call>",
    "<start_function_call>call:get_weather{city:<escape>Paris<escape>}<end_function_call>\
     <start_function_call>call:get_stock_price{}<end_function_call>",
    "Let me check.<start_function_call>call:get_weather{city:<escape>Paris<escape>}\
     <end_function_call>",
    "<start_function_call>call:get_weather{city:<escape>Par",
    "<start_function_call>call:f{:1,a:<escape>x<escape>}<end_function_call>",
    "<start_function_call>call:f{a:,b:<escape>x<escape>}<end_function_call>",
    "<start_function_call>call:get_wea",
    "<start_function_call>not a call<end_function_call>",
    "<start_function_call>call:get_weather{} trailing<end_function_call>",
    "<start_function_call>call:f{a:<esc",
    "Hello!",
];

const ERGO_OUTPUTS: &[&str] = &[
    "<ctrl1>Need the weather.<ctrl2><ctrl3>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}<ctrl4>",
    "<ctrl1><ctrl2><ctrl3>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}<ctrl4><ctrl3>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Rome\"}}<ctrl4>",
    "Let me look.<ctrl3>{\"name\": \"get_time\"}<ctrl4>",
    "<ctrl1>The user greets me.<ctrl2>Hello!",
    "Hello!",
    "<ctrl3>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}<ctrl4>Done.",
    "a plan<ctrl2>Sure.",
    "<ctrl3>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Par",
    "<ctrl1>The user gre",
    "",
];

const BEAM_OUTPUTS: &[&str] = &[
    "<|channel|>analysis<|message|>The user asks about Paris.<|end|><|start|>assistant \
     to=get_weather<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name=\"city\">\n\
     Paris\n</rfl:parameter>\n<rfl:parameter name=\"days\">\n3\n</rfl:parameter>",
    "<|channel|>analysis<|message|><|end|><|start|>assistant to=get_weather<|channel|>analysis \
     <|constrain|>xml<|message|><rfl:parameter name=\"city\">\nParis\n</rfl:parameter><|end|>\
     <|start|>assistant to=get_weather<|channel|>analysis <|constrain|>xml<|message|>\
     <rfl:parameter name=\"city\">\nRome\n</rfl:parameter>",
    "<|channel|>analysis<|message|><|end|><|start|>assistant to=get_weather<|channel|>analysis \
     <|constrain|>xml<|message|><rfl:parameter name=\"city\">\nPar",
    "<|channel|>analysis<|message|>The user greets me.<|end|><|start|>assistant<|channel|>final\
     <|message|>Hello!",
    "<|channel|>analysis<|message|><|end|><|start|>assistant to=get_time<|channel|>analysis \
     <|constrain|>xml<|message|>",
    "<|channel|>analysis<|message|>The user gre",
    "",
];

const FORCED_OUTPUTS: &[&str] = &[
    "{\"start_range\": 0, \"end_range\": 2.0 * Math.PI, \"frequency\": 5}",
    "{\"city\": \"Paris\", \"days\": [1, 2.5, true, null]}",
    "  {\"city\": \"Paris\"}\n",
    "{\"city\": \"Par",
    "{\"city\": @}",
    "{\"city\": \"Paris\"} trailing",
    "{}",
    "   ",
    "[1, 2]",
    "{\"city\": \"Pa\nris\"}",
    "{\"city\": \"Paris\", }",
    "{\"city\": \"Paris\", \"days\": ,}",
    "{\"city\": \"Pa\\yris\"}",
];

const SEED_OUTPUTS: &[&str] = &[
    "<seed:think>plan</seed:think>Sure.\n<seed:tool_call>\n<function=get_weather>\n\
     <parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n\
     </seed:tool_call>",
    "<seed:tool_call>\n<function=get_weather>\n<parameter=extra>\n{'size': 'large', 'n': [1, \
     2.5e-07, None, True]}\n</parameter>\n<parameter=note>\nNone\n</parameter>\n</function>\n\
     </seed:tool_call>\n<seed:tool_call>\n<function=other>\n</function>\n</seed:tool_call>",
    "<seed:tool_call>\n<function=get_weather>\n<parameter=city>\nPar",
    "<seed:tool_call>\n<function=get_weather>\n<parameter=city>\nPar\n</seed:tool_call>",
    "<seed:tool_call>\n<function=f<parameter=city>\nx\n</parameter>\n</function>\n\
     </seed:tool_call>",
    "<seed:tool_call>\nprose <parameter=city>\nParis\n</parameter>\n</function>\n</seed:tool_call>",
    "<think>not a thought</think><tool_call>not a call</tool_call><seed:think>a thought",
    "<seed:tool_call>\n<function=get_weather>\n<parameter=city>\n計画 🌍 \"q\" \\ \n</parameter>\n\
     </function>\n</seed:tool_call>",
    // A parallel answer's calls one after another in one region: the tags on one line, and one
    // per line with text between the blocks and a block the region's close cuts.
    "<seed:tool_call><function=get_weather><parameter=city>Paris</parameter><parameter=days>3\
     </parameter></function><function=other><parameter=note>None</parameter></function>\
     </seed:tool_call>",
    "<seed:tool_call>\n<function=get_weather>\n<parameter=city>Paris</parameter>\n</function>\n\
     then\n<function=other>\n</function>\n<function=get_weather>\n<parameter=city>Par\
     </seed:tool_call>",
    "<seed:think>the format with <seed:tool_call>\n<function=get_weather>\n<parameter=city>Paris\
     </parameter>\n</function>\n</seed:tool_call>. Then call it.</seed:think>\n<seed:tool_call>\n\
     <function=get_weather>\n<parameter=city>Paris</parameter>\n<parameter=days>3</parameter>\n\
     </function>\n</seed:tool_call>",
    "<seed:think>the format with <seed:tool_call><seed:tool_call>\n<function=get_weather>\n\
     <parameter=city>Paris</parameter>\n</function>\n</seed:tool_call>",
    "",
];

const HY4_OUTPUTS: &[&str] = &[
    "The user asks.</think:opensource><tool_calls:opensource><tool_call:opensource>get_weather\
     <arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Paris\
     </arg_value:opensource><arg_key:opensource>days</arg_key:opensource>\
     <arg_value:opensource>3</arg_value:opensource>\
     </tool_call:opensource><tool_call:opensource>get_weather</tool_call:opensource>\
     </tool_calls:opensource>",
    "</think:opensource><tool_calls:opensource><tool_call:opensource>get_weather\
     <arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Par",
    "</think:opensource><tool_calls:opensource><tool_call:opensource>get_weather\
     <arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Par</tool_call:opensource>\
     </tool_calls:opensource>",
    "</think:opensource><tool_calls:opensource><tool_call:opensource>get_weather\
     <arg_key:opensource>note</arg_key:opensource><arg_value:opensource>null</arg_value:opensource>\
     <arg_key:opensource>extra</arg_key:opensource><arg_value:opensource>[1, 2]\
     </arg_value:opensource>\
     </tool_call:opensource></tool_calls:opensource>",
    "</think:opensource><tool_calls:opensource>prose<tool_call:opensource></tool_call:opensource>\
     </tool_calls:opensource>",
    "</think:opensource>Hello!",
    "</think:opensource><tool_calls:opensource><tool_call:opensource>get_weather\
     <arg_key:opensource>city</arg_key:opensource><arg_value:opensource>a <</tool_call:opensource>\
     </tool_calls:opensource>",
];

const HY_V3_OUTPUTS: &[&str] = &[
    "The user asks.</think><tool_calls>\n<tool_call>get_weather<tool_sep>\n<arg_key>city</arg_key>\n\
     <arg_value>Paris</arg_value>\n<arg_key>days</arg_key>\n<arg_value>3</arg_value>\n</tool_call>\n\
     <tool_call>get_weather<tool_sep>\n</tool_call>\n</tool_calls>",
    "</think><tool_calls>\n<tool_call>get_weather<tool_sep>\n<arg_key>city</arg_key>\n<arg_value>Par",
    "</think><tool_calls>\n<tool_call>get_weather<tool_sep>\n<arg_key>city</arg_key>\n<arg_value>Par\
     </tool_call>\n</tool_calls>",
    "</think><tool_calls>\n<tool_call>get_weather<tool_sep>\n<arg_key>note</arg_key>\n\
     <arg_value>null</arg_value>\n<arg_key>extra</arg_key>\n<arg_value>[1, 2]</arg_value>\n\
     </tool_call>\n</tool_calls>",
    "</think><tool_calls>\nprose<tool_call>get_weather<tool_sep>\n</tool_call>\n</tool_calls>",
    "</think>Hello!",
    "</think><tool_calls>\n<tool_call>get_weather<tool_sep>\n<arg_key>city</arg_key>\n<arg_value>a <\
     </tool_call>\n</tool_calls>",
    "<tool_calls>\n<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n\
     </tool_call>\n</tool_calls>",
    "<tool_calls>\n<tool_call>get_weather<tool_sep>prose<arg_key>city</arg_key>\n\
     <arg_value>Paris</arg_value>\n</tool_call>\n</tool_calls>",
];

const LING_OUTPUTS: &[&str] = &[
    "</think><tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\
     <arg_key>days</arg_key>\n<arg_value>3</arg_value>\n</tool_call>\n<tool_call>get_weather\n\
     </tool_call>",
    "</think><tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Par",
    "</think><tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Par</tool_call>",
    "</think><tool_call>get_weather\n<arg_key>q</arg_key>\n<arg_value>計画 🌍 \"q\" \\ \n\
     </arg_value>\n</tool_call>",
    "<think>plan</think>Sure.<tool_call>\n</tool_call>",
    "The syntax is:\n\n```\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \
     \"Paris\"}}\n</tool_call>\n```\n\nThat is all.",
];

const GLM_OUTPUTS: &[&str] = &[
    "<think>plan</think>Sure.<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris\
     </arg_value><arg_key>days</arg_key><arg_value>3</arg_value></tool_call><tool_call>get_weather\
     </tool_call>",
    "<think></think><tool_call>get_weather<arg_key>city</arg_key><arg_value>Par",
    "<think></think><tool_call>get_weather<arg_key>city</arg_key><arg_value>Par</tool_call>",
    // Nested one container past `PartialJson::DEFAULT_MAX_DEPTH`, the arguments object counted.
    "<think></think><tool_call>get_weather<arg_key>days</arg_key><arg_value>[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[1]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]</arg_value>\
     </tool_call>",
    "<think></think><tool_call>get_weather<arg_key>days</arg_key><arg_value>[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[",
    "<think></think><tool_call>get_weather<arg_key>days</arg_key><arg_value>[\"\\u1\"]",
    "<think></think><tool_call>get_weather<arg_key>q</arg_key><arg_value>計画 🌍 \"q\" \\ \
     </arg_value></tool_call>",
    "<think></think><tool_call>get_weather<arg_key>days</arg_key><arg_value>three</arg_value>\
     <arg_key>note</arg_key><arg_value></arg_value></tool_call>",
    "<think>Only a thought.",
    "<think></think>Hello!",
    "The syntax is:\n\n```\n<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris\
     </arg_value></tool_call>\n```\n\nThat is all.",
    "",
];

const GLM_STOPPED_OUTPUTS: &[&str] = &[
    "<think>plan</think>Sure.<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris\
     </arg_value><arg_key>days</arg_key><arg_value>3</arg_value></tool_call><tool_call>get_weather\
     </tool_call>",
    "<think></think><tool_call>get_weather<arg_key>city</arg_key><arg_value>Par",
    "<think></think><tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>\
     <arg_key>days</arg_key><arg_value>3",
    "<think></think><tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>",
    "<think></think><tool_call>get_weather<arg_key>ci",
    "<think></think>Hello!",
    "",
];

const MUSE_OUTPUTS: &[&str] = &[
    "to=self<|message|>Plan the answer.<|eom|><|start|>assistant to=user<|message|>It is sunny.",
    " junk to=user<|message|>\nHi\n<|eot|> more junk",
    "to=self<|message|>Only a thought.",
    "to=self<|message|>Plan.<|eom|><|start|>assistant to=us",
    "Text outside every message, <|eom|> and to=user without its marker.",
    "",
];

const ERNIE_OUTPUTS: &[&str] = &[
    "The user is asking about the weather in Paris today.\n</think>\n\n<tool_call>\n\
     {\"name\": \"get_current_temperature\", \"arguments\": {\"location\": \"Paris\"}}\n\
     </tool_call>\n",
    "The user just greeted me.\n\nFirst, I'll say hello back.\n</think>\n\n<response>\n\
     Hello! I'm doing well, thank you for asking.\n</response>\n",
    "<think>some deliberation here</think>\n\n<tool_call>\n{\"name\": \"get_current_temperature\", \
     \"arguments\": {\"location\": \"Paris\"}}\n</tool_call>\n",
    "<response>\nHello!\n</response>",
    "<tool_call>\n{\"name\": \"f\", \"arguments\": {}}\n</tool_call>",
    "</think>\n<response>\nHi\n</response>",
    "A thought cut short",
    "<respo",
    "",
];

const GEMMA4_TEMPLATE_OUTPUTS: &[&str] = &[
    "<|channel>thought\nhi<channel|><|tool_call>call:foo{a:1,b:<|\"|>bar<|\"|>}<tool_call|>",
    "<|channel>thought\n The user wants the weather.\n<channel|>\n<|tool_call>call:get_weather{\
     city:<|\"|>Paris<|\"|>}<tool_call|>\n\nIt is\n\nsunny. \n",
    "Hi <|tool_response> there\n",
    "\u{a0}\u{1c}Hi\u{2003}there\u{2003}\u{1f}",
    "<|channel>thought\nPlan <|tool_call>call:f{}<tool_call|> more<channel|>Done",
    " \n\t ",
    "Sure.\n<|tool_call>call:get_weather{city:<|\"|>Par",
    "Sure.\n<|tool_call>call:get_weather{city:<|\"|>Par<tool_call|>",
    "<|tool_call>call:get_weather{city:,unit:<|\"|>celsius<|\"|>}<tool_call|>\nDone.",
    "",
];

const INKLING_TEMPLATE_OUTPUTS: &[&str] = &[
    "<|content_thinking|>Consider the weather.<|end_message|><|message_model|><|content_thinking|> \
     Tokyo, probably.<|end_message|><|message_model|><|content_text|>Checking now.<|end_message|>\
     <|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":\
     {\"city\":\"Tokyo\"}}<|end_message|><|content_model_end_sampling|>",
    "<|content_text|> A <|end_message|><|message_model|><|content_text|> B <|end_message|>",
    "stray <|message_model|>author<|content_text|>Hi<|end_message|> tail",
    "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":\
     {\"city\":\"To",
    "",
];

const IQUEST_OUTPUTS: &[&str] = &[
    "</think><iquest_tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>\
     <arg_key>days</arg_key><arg_value>3</arg_value></iquest_tool_call><iquest_tool_call>\
     get_weather</iquest_tool_call>",
    "</think><iquest_tool_call>get_weather<arg_key>city</arg_key><arg_value>Par",
    "</think><iquest_tool_call>get_weather<arg_key>city</arg_key><arg_value>Par</iquest_tool_call>",
    "</think><iquest_tool_call><arg_key>city</arg_key><arg_value>Paris</arg_value>\
     <arg_key>days</arg_key><arg_value>3</arg_value></iquest_tool_call>",
];

const DSML_OUTPUTS: &[&str] = &[
    "<｜DSML｜ invoke name=\"add_integers\">\n<｜DSML｜ parameter name=\"a\" string=\"false\">6</｜DSML｜ parameter>\n</｜DSML｜ invoke>",
    "</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter \
     name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"days\" \
     string=\"false\">3</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n<｜DSML｜ invoke \
     name=\"get_stock_price\">\n\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
    "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"a\" string=\"true\">par",
    "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"a\" string=\"true\">par\
     </｜DSML｜ calls>",
    "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"a\" string=\"true\">par\n\
     <｜DSML｜ invoke name=\"g\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
    "Let me call.<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"a\" \
     string=\"true\">x</｜DSML｜ parameter>\n<｜DSML｜ invoke name=\"g\">\n</｜DSML｜ invoke>\n\
     </｜DSML｜ calls>",
    "</think>\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"a\" \
     string=\"true\">x</｜DSML｜ parameter>\n</｜DSML｜ calls>\nThe weather is sunny.",
    "</think>\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f>\n<｜DSML｜ parameter name=\"a\" \
     string=\"true\">x</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"b\" string=\"true\">y\
     </｜DSML｜ parameter>\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"g\">\n</｜DSML｜ invoke>\n\
     </｜DSML｜ calls>",
    "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"x\" kind=\"y\">v\
     </｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"a\" string=\"true\">1</｜DSML｜ parameter>\n\
     </｜DSML｜ invoke>\n</｜DSML｜ calls>",
    "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"o\" string=\"false\">\
     {\"size\": \"large\", \"deep\": [1, 2.5, true, null]}</｜DSML｜ parameter>\n<｜DSML｜ parameter \
     name=\"q\" string=\"true\">計画 🌍 \"q\" \\ </｜DSML｜ parameter>\n</｜DSML｜ invoke>\n\
     </｜DSML｜ calls>",
    "<think>plan</think>Hello, no call.",
    "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"a\" string=\"true\">x\
     </｜DSML｜ par</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"g\">\n<｜DSML｜ invoke name=\"h\">\n\
     </｜DSML｜ calls>",
    "<｜DSML｜ calls>\nprose where an invoke should be\n</｜DSML｜ calls>",
    "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
    "The user wants detailed information about Apple Inc. stock. Let me call the tool.</think>\
     I'll retrieve detailed stock information for Apple Inc.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke \
     name=\"get_stock_info\">\n<｜DSML｜ parameter name=\"company_name\" string=\"true\">Apple Inc.\
     </｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"detail_level\" string=\"true\">detailed\
     </｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
    "</think>I'll fetch both exchange rates for you.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke \
     name=\"get_exchange_rate\">\n<｜DSML｜ parameter name=\"base_currency\" string=\"true\">USD\
     </｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"target_currency\" string=\"true\">AUD\
     </｜DSML｜ parameter>\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"get_exchange_rate\">\n\
     <｜DSML｜ parameter name=\"base_currency\" string=\"true\">USD</｜DSML｜ parameter>\n\
     <｜DSML｜ parameter name=\"target_currency\" string=\"true\">CAD</｜DSML｜ parameter>\n\
     </｜DSML｜ invoke>\n</｜DSML｜ calls>",
    "</think>Step by step.\n\n**Step 1**\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n\
     <｜DSML｜ parameter name=\"mols\" string=\"false\">5</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n\
     </｜DSML｜ calls>",
    "</think>Sure.\n\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n</｜DSML｜ invoke>\n\
     </｜DSML｜ calls>",
    "</think>Sure. \n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n</｜DSML｜ invoke>\n\
     </｜DSML｜ calls>",
    "</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n{\"city\": \"Paris\", \
     \"days\": 3}\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
    "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">{\"a\": \"x </｜DSML｜ parameter> <｜DSML｜\"}\
     </｜DSML｜ invoke>\n</｜DSML｜ calls>",
    "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n{\"a\": \"par",
    "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n{\"a\": 1}\n</｜DSML｜ parame",
    "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">{\"a\": 1}</｜D",
    "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n{\"a\": 1,} more\n</｜DSML｜ invoke>\n\
     </｜DSML｜ calls>",
    "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n{\"a\": 1} more\n</｜DSML｜ invoke>\n\
     </｜DSML｜ calls>",
    "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">{\"a\": \"x </｜DSML｜ invoke> y\", \"b\": 3}\
     </｜DSML｜ invoke>\n</｜DSML｜ calls>",
    "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">{\"a\": \"x <｜DSML｜ invoke name=\"g\">\
     {\"b\": 3}</｜DSML｜ invoke>\n</｜DSML｜ calls>",
    "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">{\"a\": \"x </｜DSML｜ calls> y\"}\
     </｜DSML｜ invoke>\n</｜DSML｜ calls>",
];

const ZAYA_OUTPUTS: &[&str] = &[
    "<think>\nThe user asks about Paris.\n</think>\n\n<zyphra_tool_call>\n<function=get_weather>\n\
     <parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n\
     </zyphra_tool_call>",
    "<zyphra_tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n\
     </zyphra_tool_call>\n<zyphra_tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n\
     </parameter>\n</function>\n</zyphra_tool_call>",
    "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>",
    "<zyphra_tool_call>\n<function=get_weather>\n<parameter=city>\nPar",
    "Hello!",
    "<think>\nThe user greets me.\n</think>\n\nHello!",
    "<think>\nThe user gre",
    "",
];

const STEP5_OUTPUTS: &[&str] = &[
    "<think>\nThe user asks about Paris.\n</think>Let me check.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=unit>\ncelsius\n</parameter>\n</function>\n</tool_call>",
    "<think>\nI ask the tool.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
    "<tool_call>\n<function=get_weather>\n</function>\n</tool_call>",
    "Hello!",
    "<think>\nThe user greets me.\n</think>Hello!",
    "<tool_call>\n<function=get_stock_price>\n<parameter=ticker>\nAAPL\n</parameter>\n</function>\n</tool_call>\nDone.",
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nPar",
    "<think>\nThe user gre",
    "",
];

const QWEN3_TAGGED_OUTPUTS: &[&str] = &[
    "<think>\n\n</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n\
     </parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>",
    "<tool_call>\n<function=get_weather>\n<parameter=note>\nnull\n</parameter>\n<parameter=extra>\n\
     {\"a\": [1, 2]}\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=other>\n\
     </function>\n</tool_call>",
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nTwo\nlines\n</parameter>\n</function>",
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nPar",
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nPar\n</tool_call>",
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nPar</tool_call>Sunny.",
    "<tool_call>\n<function=f<parameter=city>\nx\n</parameter>\n</function>\n</tool_call>",
    "<tool_call>\nprose <parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
    "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>",
    "<think>plan</think><tool_call>\n<function=get_weather>\n<parameter=city>\n計画 🌍 \"q\" \\ \n\
     </parameter>\n</function>\n</tool_call>",
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n\
     <function=other>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>",
    "<think>\nThe format is <tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n\
     </parameter>\n</function>\n</tool_call>. Then call it.\n</think>\n\n<tool_call>\n\
     <function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n\
     </parameter>\n</function>\n</tool_call>",
    "<think>\nThe format is <tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n\
     </parameter>\n</function>\n</tool_call>",
];

const RIPPLE_OUTPUTS: &[&str] = &[
    "<think>\nThe user asks about Paris.\n</think>\nLet me check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>",
    "<think>\nI ask the tool.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>",
    "<think>\none <think>two\n</think>\nthree </think>four",
    "<tool_call>\n{\"name\": \"get_weather\"}\n</tool_call>",
    "Hello!",
    "<think>\nThe user greets me.\n</think>\nHello!",
    "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>\nDone.",
    "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Par",
    "<think>\nThe user gre",
    "",
];

const QWEN3_OUTPUTS: &[&str] = &[
    "<tool_call>\n{\"name\": \"plot_sine_wave\", \"arguments\": {\"start_range\": 0, \"end_range\": 2.0 * Math.PI, \"frequency\": 5}}\n</tool_call>",
    "",
    "Hello!",
    "<think>\n\n</think>\n\nHello!",
    "<tool_call>\n{\"name\": \"get_weather\"}\n</tool_call>\n",
    "<think>\nplan\n</think>\n\nSure.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>",
    "Let me check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>\nAnd again.\n<tool_call>\n{\"name\": \"get_time\", \"arguments\": {\"zone\": \"CET\"}}\n</tool_call>\nDone.",
    "<tool_call>\n{\"name\": \"save_note\", \"arguments\": {\"title\": \"計画 🌍\", \"body\": \"a \\\"q\\\" \\\\ b\\nc\"}}\n</tool_call>",
    "a</think>b</tool_call>c",
    "<think>still thinking",
    "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": [1, 2",
    "<tool_call>junk</tool_call><tool_call>{\"name\": \"f\", \"arguments\": {}}</tool_call>",
    "The syntax is:\n\n```\n<tool_call>\n{\"name\": \"x\", \"arguments\": {}}\n</tool_call>\n```",
    "<tool_call>{\"arguments\": {\"a\": 1}, \"name\": \"f\"}</tool_call>",
    "<tool_x <thinking> </thinking> <</think>> <tool_call",
    "<tool_call>{\"name\": \"f\", \"arguments\": {\"e\": \"\\ud83c\\udf0d\"}}</tool_call>",
    "<tool_call>{\"name\": \"f\", \"arguments\": 12abc}</tool_call>",
    "<think>I could write </think> here but it is text.\n</think>\n\nParis is sunny.",
    "<tool_call>\n{\"name\": \"f\", \"arguments\": {}}\n x\n</tool_call>",
    "<tool_call>{\"name\": \"f\", \"arguments\": {}}x y</tool_call>",
    "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Par\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": 3}}\n</tool_call>",
    "<tool_call>\n{\"name\": \"ch\", \"arguments\":\"dname\n<tool_call>",
    "<tool_call>{\"name\": \"f\", \"arguments\": {\"a\": \"x</tool_call>",
    "<tool_call>{\"name\": \"f\", \"arguments\": {\"a\": [1, 2</tool_call>done",
    "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Pa\nris\", \"days\": 3}}\n</tool_call>",
    "<tool_call>{\"name\": \"f\", \"arguments\": {\"k\u{12}\": \"\\\n\u{1}\",\n\"t\": \"a\tb\"}}</tool_call>",
    "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": ,}}\n</tool_call>",
    "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": 3, }}\n</tool_call>",
    "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\",}}\n</tool_call>",
    "<tool_call>{\"name\": \"f\", \"arguments\": {\"tags\": [,,]}}</tool_call>",
    "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Pa\\yris\"}}</tool_call>",
    "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"\\u12G4\"}}</tool_call>",
    "<tool_call>{\"name\": \"f\", \"arguments\": {\"a\": [1}}</tool_call>",
    "<tool_call>{\"name\": \"f\", \"arguments\": {\"a\":\u{a0}1}}</tool_call>",
    "<tool_call>{\"name\": \"f\", \"arguments\": {\"n\": 1.}}</tool_call>",
    "<tool_call>{\"name\": \"f\", \"arguments\": {\"flag\": nu}}</tool_call>",
    "<tool_call>{\"name\": \"f\", \"arguments\": 1.}</tool_call>",
    "<tool_call>{\"name\": \"f\", \"arguments\": nu}</tool_call>",
    "<think>\nThe format is <tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>. Then call it.\n</think>\n\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": 3}}\n</tool_call>",
    "<think>\nThe format is <tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>",
];

const QWEN3_TAGGED_DIRECT_OUTPUTS: &[&str] = &[
    "<think>The user asks about Paris.</think><tool_call>\n<function=get_weather>\n<parameter=city>Paris</parameter>\n</function>\n</tool_call>",
    "Let me check.<tool_call>\n<function=get_weather>\n<parameter=city>Paris</parameter>\n<parameter=unit>celsius</parameter>\n</function>\n</tool_call>",
    "<tool_call>\n<function=get_weather>\n<parameter=city>Paris</parameter>\n</function>\n</tool_call><tool_call>\n<function=get_stock_price>\n<parameter=ticker>AAPL</parameter>\n</function>\n</tool_call>",
    "<tool_call>\n<function=save_note>\n<parameter=title>Plan</parameter>\n<parameter=body>Line one\nLine two with \"quotes\" and a backslash \\</parameter>\n<parameter=tags>[\"a\", \"b\"]</parameter>\n<parameter=meta>{\"nested\": {\"deep\": [1, 2.5, true, null]}}</parameter>\n</function>\n</tool_call>",
    "<tool_call>\n<function=get_stock_price>\n</function>\n</tool_call>",
    "<think>97 is not divisible by 2, 3, 5 or 7.</think>Yes, 97 is prime.",
    "Hello!",
    "<tool_call>\n<function=get_weather>\n<parameter=city>Par",
    "<tool_call>\n<function=get_weather>\n<parameter=city>Par</tool_call>",
    "<tool_call>\n<function=get_weather>\n<parameter=city>Paris</parameter>\n</function>\n<function=get_stock_price>\n<parameter=ticker>AAPL</parameter>\n</function>\n</tool_call>",
];

const DEEPSEEK_V4_OUTPUTS: &[&str] = &[
    "<｜DSML｜invoke name=\"add_integers\">\n<｜DSML｜parameter name=\"a\" string=\"false\">6</｜DSML｜parameter>\n</｜DSML｜invoke>",
    "\n\n:tool\n<｜DSML｜invoke name=\"add_integers\">\n<｜DSML｜parameter name=\"a\" string=\"false\">6</｜DSML｜parameter>\n</｜DSML｜invoke>\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"add_integers\">\n<｜DSML｜parameter name=\"a\" string=\"false\">6</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
    "<think>The user asks.</think>\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter name=\"location\" string=\"true\">Beijing</｜DSML｜parameter>\n<｜DSML｜parameter name=\"unit\" string=\"true\">celsius</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
    "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"add_integers\">\n<｜DSML｜parameter name=\"a\" string=\"false\">17</｜DSML｜parameter>\n<｜DSML｜parameter name=\"b\" string=\"false\">25</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
    "Sure.\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter name=\"location\" string=\"true\">Paris</｜DSML｜parameter>\n</｜DSML｜invoke>\n<｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter name=\"location\" string=\"true\">Rome</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
    "<think>Say something first.</think>Let me check.\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter name=\"location\" string=\"true\">Paris</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
    "Let me check.\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter name=\"location\" string=\"true\">Paris</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
    "Sure.\n\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"f\">\n\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
    "Sure. \n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"f\">\n\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
    "<think>still thinking",
    "Hello!",
    "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter name=\"location\" string=\"true\">Par",
    "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter name=\"location\" string=\"true\">Par</｜DSML｜tool_calls>",
    "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_weather\">\n{\"location\": \"Paris\"}\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
    "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_weather\">{\"location\": \"Par",
    "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_weather\">{\"location\": \"Paris\"}</｜DSML｜par",
    "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_weather\">{\"location\": \"Paris\"} more</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
    "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_weather\">{\"location\": \"x </｜DSML｜invoke> y\"}</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
];

const DEEPSEEK_V3_2_OUTPUTS: &[&str] = &[
    "<｜DSML｜invoke name=\"add_integers\">\n<｜DSML｜parameter name=\"a\" string=\"false\">6</｜DSML｜parameter>\n</｜DSML｜invoke>",
    "<think>The user asks.</think>\n\n<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter name=\"location\" string=\"true\">Beijing</｜DSML｜parameter>\n<｜DSML｜parameter name=\"unit\" string=\"true\">celsius</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>",
    "<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"add_integers\">\n<｜DSML｜parameter name=\"a\" string=\"false\">17</｜DSML｜parameter>\n<｜DSML｜parameter name=\"b\" string=\"false\">true</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>",
    "Sure.\n\n<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter name=\"location\" string=\"true\">Paris</｜DSML｜parameter>\n</｜DSML｜invoke>\n<｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter name=\"location\" string=\"true\">Rome</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>",
    "<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"noop\">\n\n</｜DSML｜invoke>\n</｜DSML｜function_calls>",
    "<think>Say something first.</think>Let me check.\n\n<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter name=\"location\" string=\"true\">Paris</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>",
    "Let me check.\n\n<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter name=\"location\" string=\"true\">Paris</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>",
    "Sure.\n\n\n<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"f\">\n\n</｜DSML｜invoke>\n</｜DSML｜function_calls>",
    "Sure. \n\n<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"f\">\n\n</｜DSML｜invoke>\n</｜DSML｜function_calls>",
    "<think>still thinking",
    "Hello!",
    "<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter name=\"location\" string=\"true\">Par",
    "<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"get_weather\">\n{\"location\": \"Paris\"}\n</｜DSML｜invoke>\n</｜DSML｜function_calls>",
    "<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"get_weather\">{\"location\": \"Par",
    "<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"get_weather\">{\"location\": \"Paris\"} more</｜DSML｜invoke>\n</｜DSML｜function_calls>",
    "<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"get_weather\">{\"location\": \"x </｜DSML｜invoke> y\"}</｜DSML｜invoke>\n</｜DSML｜function_calls>",
];

const DEEPSEEK_V3_1_OUTPUTS: &[&str] = &[
    "<think>The user asks about Paris.</think><｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{\"city\": \"Paris\"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
    "<think>The user wants a three-day forecast for London. I call the function.</think><｜tool▁calls▁begin｜><｜tool▁call▁begin｜>detailed_weather_forecast<｜tool▁sep｜>{\"location\": \"London\", \"days\": 3, \"details\": [\"high_low_temperature\", \"humidity\", \"precipitation\"]}<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
    "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>metropolitan_museum_get_top_artworks<｜tool▁sep｜>{\"number\": 5, \"sort_by\": \"popularity\"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
    "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{\"city\": \"Paris\"}<｜tool▁call▁end｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{\"city\": \"Rome\"}<｜tool▁call▁end｜><｜tool▁call▁begin｜>get_stock_price<｜tool▁sep｜>{\"ticker\": \"MSFT\"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
    "Let me check.<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{\"city\": \"Paris\", \"unit\": \"celsius\"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
    "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_stock_price<｜tool▁sep｜>{}<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
    "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>save_note<｜tool▁sep｜>{\"title\": \"計画 🌍\", \"body\": \"a \\\"q\\\" \\\\ b\\nc\", \"tags\": [\"a\", \"b\"], \"meta\": {\"nested\": {\"deep\": [1, 2.5, true, null]}}}<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
    "<think>97 is not divisible by 2, 3, 5 or 7.</think>Yes, 97 is prime.",
    "Hello!",
    "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{\"city\": \"Par",
];

const DEEPSEEK_V3_OUTPUTS: &[&str] = &[
    "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n```json\n{\"city\": \"Paris\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
    "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n```json\n{\"city\": \"Paris\"}```<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
    "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n```json\n{\"city\": \"Paris\"}\n```<｜tool▁call▁end｜>\n<｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n```json\n{\"city\": \"Rome\"}\n```<｜tool▁call▁end｜>\n<｜tool▁call▁begin｜>function<｜tool▁sep｜>get_stock_price\n```json\n{\"ticker\": \"MSFT\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
    "Let me check.<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n```json\n{\"city\": \"Paris\", \"unit\": \"celsius\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
    "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_stock_price\n```json\n{}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
    "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>save_note\n```json\n{\"title\": \"計画 🌍\", \"body\": \"a \\\"q\\\" \\\\ b\\nc\", \"tags\": [\"a\", \"b\"], \"meta\": {\"nested\": {\"deep\": [1, 2.5, true, null]}}}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
    "Hello!",
    "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n```json\n{\"city\": \"Par",
];

const JSON_OUTPUTS: &[&str] = &[
    "{\"name\": \"plot_sine_wave\", \"arguments\": {\"start_range\": 0, \"end_range\": 2.0 * Math.PI, \"frequency\": 5}}",
    "{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}",
    "[{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}, {\"name\": \"get_stock_price\", \"arguments\": {\"ticker\": \"AAPL\"}}]",
    "{\"name\": \"save_note\", \"parameters\": {\"title\": \"計画 🌍\", \"body\": \"a \\\"q\\\" \\\\ b\\nc\"}}",
    "Hello!",
    "",
    "{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Par",
    "{\"name\": \"f\", \"arguments\": {}} and then some",
    "{\"name\": \"get_weather\"}",
    "{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\", }}",
    "<|python_tag|>{\"name\": \"get_stock_info\", \"parameters\": {\"company_name\": \"Apple Inc.\", \"detail_level\": \"detailed\", \"market\": \"NASDAQ\"}}",
    "<|python_tag|>{\"name\": \"scientist_info_get_birthdate\", \"parameters\": {\"name\": \"Nikola Tesla\"}}; {\"name\": \"scientist_info_get_famous_discovery\", \"parameters\": {\"name\": \"Nikola Tesla\", \"discovery_order\": \"1\"}}",
    "{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}};{\"name\": \"get_stock_price\", \"parameters\": {\"ticker\": \"AAPL\"}} ;\n {\"name\": \"f\"}",
    "<|python_tag|>I cannot help with that.",
    "\n<|python_tag|>\n{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}; ",
    "<|python_tag|>{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Par",
    "<|python_ta",
    "Sure: <|python_tag|>{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}",
];

const MINIMAX_M2_OUTPUTS: &[&str] = &[
    "<think>\nThe user asks about Paris.\n</think>\n\n\n<minimax:tool_call>\n<invoke name=\"get_weather\">\n<parameter name=\"city\">Paris</parameter>\n</invoke>\n</minimax:tool_call>",
    "<think>\n97 is not divisible by 2, 3, 5 or 7.\n</think>\n\nYes, 97 is prime.",
    "<think>\nplan\n</think>\n\n<minimax:tool_call>\n<invoke name=\"get_weather\">\n<parameter name=\"city\">Paris</parameter>\n<parameter name=\"unit\">celsius</parameter>\n</invoke>\n<invoke name=\"get_stock_price\">\n<parameter name=\"ticker\">AAPL</parameter>\n</invoke>\n</minimax:tool_call>",
    "<think>\nplan\n</think>\n\n<minimax:tool_call>\n<invoke name=\"save_note\">\n<parameter name=\"title\">Plan</parameter>\n<parameter name=\"body\">Line one\nLine two with \"quotes\" and a backslash \\</parameter>\n<parameter name=\"tags\">[\"a\", \"b\"]</parameter>\n<parameter name=\"meta\">{\"nested\": {\"deep\": [1, 2.5, true, null]}}</parameter>\n</invoke>\n</minimax:tool_call>",
    "<think>\n</think>\n<minimax:tool_call>\n<invoke name=\"get_stock_price\">\n</invoke>\n</minimax:tool_call>",
    "<think>\nplan\n</think>\n<minimax:tool_call>\n<invoke name=\"get_weather\">\n<parameter name=\"city\">Par",
    "<think>\nplan\n</think>\n<minimax:tool_call>\n<invoke name=\"get_weather\">\n<parameter name=\"city\">Par</minimax:tool_call>",
];

const STEPTML_OUTPUTS: &[&str] = &[
    "<think>\nThe user asks about Paris.\n</think>\n<｜tool_calls_begin｜>\n<｜tool_call_begin｜>\nfunction<｜tool_sep｜><steptml:invoke name=\"get_weather\"><steptml:parameter name=\"city\">Paris</steptml:parameter><steptml:parameter name=\"unit\">celsius</steptml:parameter></steptml:invoke><｜tool_call_end｜>\n<｜tool_call_begin｜>\nfunction<｜tool_sep｜><steptml:invoke name=\"get_stock_price\"><steptml:parameter name=\"ticker\">AAPL</steptml:parameter></steptml:invoke><｜tool_call_end｜>\n<｜tool_calls_end｜>",
    "<think>\nNo tool is needed.\n</think>\nHello!",
    "<think>\nShort.\n</think>\nLet me check.\n<｜tool_calls_begin｜>\n<｜tool_call_begin｜>function<｜tool_sep｜><steptml:invoke name=\"get_weather\">\n<steptml:parameter name=\"city\">Paris</steptml:parameter>\n</steptml:invoke><｜tool_call_end｜>\n<｜tool_calls_end｜>",
    "<think>\nShort.\n</think>\n<｜tool_calls_begin｜>\n<｜tool_call_begin｜>\nfunction<｜tool_sep｜><steptml:invoke name=\"get_weather\"><steptml:parameter name=\"city\">Par",
];

const MINICPM5_OUTPUTS: &[&str] = &[
    "<think>\nThe user asks about Paris.\n</think>\n\n<function name=\"get_weather\"><param name=\"city\">Paris</param></function>",
    "Let me check.\n<function name=\"get_weather\"><param name=\"city\">Paris</param><param name=\"unit\">celsius</param></function>",
    "<function name=\"get_weather\"><param name=\"city\">Paris</param></function>\n<function name=\"get_stock_price\"><param name=\"ticker\">AAPL</param></function>",
    "<function name=\"save_note\"><param name=\"title\">Plan</param><param name=\"body\"><![CDATA[Line one\nLine two with \"quotes\" and a backslash \\]]></param><param name=\"tags\">['a', 'b']</param><param name=\"meta\">{'nested': {'deep': [1, 2.5, True, None]}}</param></function>",
    "<function name=\"get_stock_price\"></function>",
    "<think>\n97 is not divisible by 2, 3, 5 or 7.\n</think>\n\nYes, 97 is prime.",
    "<function name=\"save_note\"><param name=\"body\"><![CDATA[Line one\nLine two",
    "<function name=\"get_weather\"><param name=\"city\">Par</function>",
    "<think>\nThe user asks about Paris: <function name=\"get_weather\"><param name=\"city\">Paris</param></function>",
];

const DOTS3_OUTPUTS: &[&str] = &[
    "<think>\nThe user asks about Paris.\n</think>\n\n\n<dots_function_call>\n<invoke name=\"get_weather\">\n<parameter name=\"city\">\nParis\n</parameter>\n</invoke>\n</dots_function_call>",
    "Let me check.\n<dots_function_call>\n<invoke name=\"get_weather\">\n<parameter name=\"city\">\nParis\n</parameter>\n<parameter name=\"unit\">\ncelsius\n</parameter>\n</invoke>\n</dots_function_call>",
    "\n<dots_function_call>\n<invoke name=\"get_weather\">\n<parameter name=\"city\">\nParis\n</parameter>\n</invoke>\n</dots_function_call>\n<dots_function_call>\n<invoke name=\"get_stock_price\">\n<parameter name=\"ticker\">\nAAPL\n</parameter>\n</invoke>\n</dots_function_call>",
    "\n<dots_function_call>\n<invoke name=\"save_note\">\n<parameter name=\"title\">\nPlan\n</parameter>\n<parameter name=\"body\">\nLine one\nLine two with \"quotes\" and a backslash \\\n</parameter>\n<parameter name=\"tags\">\n[\"a\", \"b\"]\n</parameter>\n<parameter name=\"meta\">\n{\"nested\": {\"deep\": [1, 2.5, true, null]}}\n</parameter>\n</invoke>\n</dots_function_call>",
    "\n<dots_function_call>\n<invoke name=\"get_stock_price\">\n</invoke>\n</dots_function_call>",
    "<think>\n97 is not divisible by 2, 3, 5 or 7.\n</think>\n\nYes, 97 is prime.",
    "<dots_function_call>\n<invoke name=\"get_weather\">\n<parameter name=\"city\">\nPar",
    "<dots_function_call>\n<invoke name=\"get_weather\">\n<parameter name=\"city\">\nPar\n</dots_function_call>",
    "<think>\nThe user asks about Paris.\n</think>\n\n<dots_function_call>\n<invoke name=\"get_weather\">\n<parameter name=\"city\">\nParis\n</parameter>\n</invoke>\n</dots_function_call>",
    "<think>\nThe user asks about Paris: <dots_function_call>\n<invoke name=\"get_weather\">\n<parameter name=\"city\">\nParis\n</parameter>\n</invoke>\n</dots_function_call>",
];

const LONGCAT_OUTPUTS: &[&str] = &[
    "The user asks.</longcat_think>Let me check.<longcat_tool_call>get_weather\n\
     <longcat_arg_key>city</longcat_arg_key>\n<longcat_arg_value>Paris</longcat_arg_value>\n\
     <longcat_arg_key>days</longcat_arg_key>\n<longcat_arg_value>3</longcat_arg_value>\n\
     </longcat_tool_call>\n",
    "<longcat_tool_call>get_weather\n<longcat_arg_key>city</longcat_arg_key>\n\
     <longcat_arg_value>Paris</longcat_arg_value>\n</longcat_tool_call>\n\
     <longcat_tool_call>get_weather\n<longcat_arg_key>city</longcat_arg_key>\n\
     <longcat_arg_value>Rome</longcat_arg_value>\n</longcat_tool_call>\n",
    "<longcat_tool_call>get_weather\n</longcat_tool_call>\n",
    "Hello!",
    "<longcat_tool_call>get_weather\n<longcat_arg_key>city</longcat_arg_key>\n<longcat_arg_value>Par",
    "<longcat_tool_call>get_weather\n<longcat_arg_key>city</longcat_arg_key>\n<longcat_arg_value>Par\
     </longcat_tool_call>\n",
    "<longcat_tool_call>get_weather\n<longcat_arg_key>note</longcat_arg_key>\n\
     <longcat_arg_value>null</longcat_arg_value>\n<longcat_arg_key>extra</longcat_arg_key>\n\
     <longcat_arg_value>[1, 2]</longcat_arg_value>\n</longcat_tool_call>\n",
    "<longcat_tool_call>get_weather\nprose<longcat_arg_key>city</longcat_arg_key>\n\
     <longcat_arg_value>Paris</longcat_arg_value>\n</longcat_tool_call>\n",
    "The syntax is:\n\n```\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\
     \n</tool_call>\n```\n\nThat is all.",
];

const GLM4_OUTPUTS: &[&str] = &[
    "\n<think>The user asks about Paris.</think>\n<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n</tool_call>",
    "\nLet me check.\n<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n<arg_key>unit</arg_key>\n<arg_value>celsius</arg_value>\n</tool_call>",
    "\n<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n</tool_call>\n<tool_call>get_stock_price\n<arg_key>ticker</arg_key>\n<arg_value>AAPL</arg_value>\n</tool_call>",
    "\n<tool_call>save_note\n<arg_key>title</arg_key>\n<arg_value>Plan</arg_value>\n<arg_key>body</arg_key>\n<arg_value>Line one\nLine two with \"quotes\" and a backslash \\</arg_value>\n<arg_key>tags</arg_key>\n<arg_value>[\"a\", \"b\"]</arg_value>\n<arg_key>meta</arg_key>\n<arg_value>{\"nested\": {\"deep\": [1, 2.5, true, null]}}</arg_value>\n</tool_call>",
    "\n<tool_call>get_stock_price\n</tool_call>",
    "\nHello!",
    "\n<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Par",
    "\n<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Par</tool_call>",
    "\n<think>The format is <tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n</tool_call>. Then call it.</think>\n<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n</tool_call>",
    "\n<think>The format is <tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n</tool_call>",
];

const K2_HORIZON_OUTPUTS: &[&str] = &[
    "<ifm|think>The user asks about Paris.</ifm|think><ifm|tool_calls>\n<ifm|tool_call>get_weather\n<ifm|arg_key>city</ifm|arg_key>\n<ifm|arg_value>Paris</ifm|arg_value>\n</ifm|tool_call>\n</ifm|tool_calls>",
    "<ifm|think>97 is not divisible by 2, 3, 5 or 7.</ifm|think>Yes, 97 is prime.",
    "<ifm|think>plan</ifm|think><ifm|tool_calls>\n<ifm|tool_call>get_weather\n<ifm|arg_key>city</ifm|arg_key>\n<ifm|arg_value>Paris</ifm|arg_value>\n<ifm|arg_key>unit</ifm|arg_key>\n<ifm|arg_value>celsius</ifm|arg_value>\n</ifm|tool_call>\n<ifm|tool_call>get_stock_price\n<ifm|arg_key>ticker</ifm|arg_key>\n<ifm|arg_value>AAPL</ifm|arg_value>\n</ifm|tool_call>\n</ifm|tool_calls>",
    "<ifm|think>plan</ifm|think><ifm|tool_calls>\n<ifm|tool_call>save_note\n<ifm|arg_key>title</ifm|arg_key>\n<ifm|arg_value>Plan</ifm|arg_value>\n<ifm|arg_key>tags</ifm|arg_key>\n<ifm|arg_value>[\"a\", \"b\"]</ifm|arg_value>\n<ifm|arg_key>meta</ifm|arg_key>\n<ifm|arg_value>{\"nested\": {\"deep\": [1, 2.5, true, null]}}</ifm|arg_value>\n</ifm|tool_call>\n</ifm|tool_calls>",
    "<ifm|think>still thinking",
    "<ifm|think>plan</ifm|think><ifm|tool_calls>\n<ifm|tool_call>get_weather\n<ifm|arg_key>city</ifm|arg_key>\n<ifm|arg_value>Par",
    "<ifm|think>plan</ifm|think><ifm|tool_calls>\n<ifm|tool_call>get_weather\n<ifm|arg_key>city</ifm|arg_key>\n<ifm|arg_value>Par</ifm|tool_call>\n</ifm|tool_calls>",
];

const GEMMA4_OUTPUTS: &[&str] = &[
    "<|channel>thought\nThe user asks about Paris.\n<channel|><|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>",
    "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>,unit:<|\"|>celsius<|\"|>}<tool_call|>Let me check.",
    "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|><|tool_call>call:get_stock_price{ticker:<|\"|>AAPL<|\"|>}<tool_call|>",
    "<|tool_call>call:save_note{body:<|\"|>Line one\nLine two with \"quotes\" and a backslash \\<|\"|>,meta:{nested:{deep:[1,2.5,true,null]}},tags:[<|\"|>a<|\"|>,<|\"|>b<|\"|>],title:<|\"|>Plan<|\"|>}<tool_call|>",
    "<|tool_call>call:get_stock_price{}<tool_call|>",
    "<|channel>thought\n97 is not divisible by 2, 3, 5 or 7.\n<channel|>Yes, 97 is prime.",
    "Hello!",
    "<|tool_call>call:get_weather{city:<|\"|>Par",
    "<|tool_call>call:get_weather{city:<|\"|>Par<tool_call|>",
    "<|tool_call>call:f{tags:[<|\"|>a<|\"|>,<|\"|>b<tool_call|>",
    "<|tool_call>call:f{:1,a:2}<tool_call|>",
    "<|tool_call>call:f{a:2,:{x:[<|\"|>y<|\"|>]}}<tool_call|>",
    "<|tool_call>call:f{:<|\"|>te<tool_call|>",
    "<|tool_call>call:get_weather{city:<tool_call|>",
    "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>,days:<tool_call|>",
    "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>,days:",
    "<|tool_call>call:get_weather{tags:[<tool_call|>",
    "<|tool_call>call:get_weather{city:,days:3}<tool_call|>",
    "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>,days: }<tool_call|>",
    "<|tool_call>call:f{a:{x:},b:[1,,2]}<tool_call|>",
    "<|tool_call>call:f{:{:1},a:<|\"|><|\"|>}<tool_call|>",
    "<|tool_call>call:get_weather{days:[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[1]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]}<tool_call|>",
    "<|tool_call>call:get_weather{days:[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[",
];

const INKLING_OUTPUTS: &[&str] = &[
    "<|content_thinking|>The user asks about Paris.<|end_message|><|message_model|><|content_text|><|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|>",
    "<|content_text|>Let me check.<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\",\"unit\":\"celsius\"}}<|end_message|>",
    "<|content_text|><|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|><|message_model|>get_stock_price<|content_invoke_tool_json|>{\"name\":\"get_stock_price\",\"args\":{\"ticker\":\"AAPL\"}}<|end_message|>",
    "<|content_text|><|end_message|><|message_model|>save_note<|content_invoke_tool_json|>{\"name\":\"save_note\",\"args\":{\"body\":\"Line one\\nLine two with \\\"quotes\\\" and a backslash \\\\\",\"meta\":{\"nested\":{\"deep\":[1,2.5,true,null]}},\"tags\":[\"a\",\"b\"],\"title\":\"Plan\"}}<|end_message|>",
    "<|content_text|>Hello!<|end_message|>",
    "<|content_thinking|>97 is not divisible by 2, 3, 5 or 7.<|end_message|><|message_model|><|content_text|>Yes, 97 is prime.<|end_message|>",
    "<|content_text|><|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"ci",
    "<|content_text|><|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\"}<|end_message|>",
];

const INKLING_NO_TOOLS_OUTPUTS: &[&str] = &[
    "<|content_thinking|>We need solve math problem. Shop sells pens at 3 for 2 dollars. So price per pen = 2/3 dollars. 18 pens cost 18 * 2/3 = 12 dollars. Alternatively 18/3=6 groups, each 2 dollars => 12. Answer: 12.<|end_message|><|message_model|><|content_text|>12<|end_message|>",
    "<|content_thinking|>The user wants to rewrite \"The meeting was postponed by the manager\" in the active voice.\n\nOriginal: The meeting was postponed by the manager.\n- Subject: The meeting\n- Verb: was postponed (passive)\n- Agent: by the manager\n\nActive voice: The manager postponed the meeting.\n\nThis is straightforward. I should provide the rewritten sentence clearly.<|end_message|><|message_model|><|content_text|>The manager postponed the meeting.<|end_message|>",
    "<|content_thinking|>The user asks: \"Give the facts about Tokyo.\" The system instruction says: \"Answer with a JSON object with the keys city, country and population.\"\n\nSo I need to provide facts about Tokyo, but specifically format the answer as a JSON object with keys: city, country, population.\n\nI should include the relevant values:\n- city: Tokyo\n- country: Japan\n- population: Approximately 13.9 million (for Tokyo proper) or 37 million (for Greater Tokyo Area). Usually \"Tokyo\" as a city refers to the prefecture/capital, but the city proper is about 14 million. I should provide a clear figure. Let's use ~13.96 million (as of recent estimates) or just \"13.9 million\". To be safe and accurate, I can specify the metropolitan area, but the key is just population. Let's provide \"13.9 million\" for the city proper, or mention both? The instruction is strict: JSON object with those keys. So just those three.\n\nLet's construct:\n{\n  \"city\": \"Tokyo\",\n  \"country\": \"Japan\",\n  \"population\": \"13.9 million\"\n}\n\nThis satisfies. I will not add extra text outside JSON? The instruction says \"Answer with a JSON object...\". Usually that means the response should be just the JSON. I will provide just the JSON.<|end_message|><|message_model|><|content_text|><|content_text|>{\"city\": \"Tokyo\", \"country\": \"Japan\", \"population\": \"13.9 million\"}<|end_message|>",
    "<|content_thinking|>The user asks about Paris.<|end_message|><|message_model|><|content_text|><|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|>",
    "<|content_thinking|>Short.<|end_message|><|message_model|><|content_text|>The answer is cut he",
];

const INKLING_JSON_ANSWER_OUTPUTS: &[&str] = &[
    "<|content_text|>{\"literal\":\"<|content_thinking|>quoted<|end_message|>\"}<|end_message|>",
    "<|content_thinking|>unmatched quote: \"<|end_message|><|message_model|><|content_text|>{\"<|message_model|>\":\"\u{3b1}\\\"<|content_text|>\\\\\u{7d42}\",\"<|end_message|>\":\"<|content_thinking|><|content_model_end_sampling|>\"}<|end_message|><|content_model_end_sampling|>",
    "<|content_text|>[\"<|message_model|>\",\"<|end_message|>\"]<|end_message|>",
    "<|content_text|>\"<|content_thinking|>\"<|end_message|>",
    "<|content_text|>{\"note\":\"get_weather<|content_invoke_tool_json|>{\\\"name\\\":\\\"get_weather\\\",\\\"args\\\":{}}<|end_message|>\"}<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|>",
    "<|content_text|>{\"value\":\"<|content_thinking|>unfinished<|end_mes",
    "<|content_text|>{\"value\":\"escaped quote: \\\"<|end_message|>",
    "<|content_text|>{\"note\":\"<|end_message|>\"}<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>\
     {\"name\":\"get_weather\",\"args\":{\"city\":\"\\\"<|end_message|>\"}}<|end_message|>",
];

fn corpus() -> impl Iterator<Item = (&'static Subject, &'static str)> {
    FORMATS
        .iter()
        .flat_map(|subject| subject.outputs.iter().map(move |text| (subject, *text)))
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Said {
    content: String,
    reasoning: Vec<String>,
    dropped: Vec<(DropReason, String)>,
    malformed: Vec<(MalformedReason, String)>,
    calls: Vec<(u32, String, String)>,
    arguments: Vec<(u32, String)>,
    ended: Vec<u32>,
    finish: Option<(FinishReason, u32, u32)>,
}

impl Said {
    fn of(events: &[Event]) -> Self {
        let mut said = Self::default();
        let mut region_open = false;
        for event in events {
            match event {
                Event::Content(t) => said.content.push_str(&t.text),
                Event::ReasoningStart => {
                    said.reasoning.push(String::new());
                    region_open = true;
                }
                Event::Reasoning(t) => {
                    if !region_open {
                        said.reasoning.push(String::new());
                        region_open = true;
                    }
                    if let Some(region) = said.reasoning.last_mut() {
                        region.push_str(&t.text);
                    }
                }
                Event::ReasoningEnd => region_open = false,
                Event::Dropped { text, why } => joined_by(&mut said.dropped, why, &text.text),
                Event::Malformed { text, why } => joined_by(&mut said.malformed, why, &text.text),
                Event::ToolCallStart {
                    index, id, name, ..
                } => {
                    said.calls
                        .push((*index, common::id_shape(id), name.clone()));
                    said.arguments.push((*index, String::new()));
                }
                Event::ToolCallArguments { index, json, .. } => {
                    if let Some((_, so_far)) = said.arguments.iter_mut().find(|(i, _)| i == index) {
                        so_far.push_str(json);
                    }
                }
                Event::ToolCallEnd { index, .. } => said.ended.push(*index),
                Event::Finish {
                    reason,
                    tool_calls,
                    reasoning_tokens,
                } => said.finish = Some((reason.clone(), *tool_calls, *reasoning_tokens)),
            }
        }
        said
    }
}

fn joined_by<R: Clone + PartialEq>(list: &mut Vec<(R, String)>, why: &R, text: &str) {
    match list.iter_mut().find(|(reason, _)| reason == why) {
        Some((_, joined)) => joined.push_str(text),
        None => list.push((why.clone(), text.to_string())),
    }
}

fn end() -> Input<'static> {
    Input::End {
        finish: EngineFinish::Stop,
    }
}

fn replay(
    subject: &Subject,
    text: &str,
    cuts: &[usize],
    empty_between: bool,
) -> Result<Vec<Event<'static>>, ParseError> {
    common::replay(
        &mut *(subject.new)(),
        text,
        cuts,
        &EngineFinish::Stop,
        empty_between,
    )
}

fn strict_json_prefix(text: &str) -> bool {
    let strict = match serde_json::from_str::<serde_json::Value>(text) {
        Ok(_) => true,
        Err(error) => error.is_eof(),
    };
    strict && Prefix::default().feed(text).is_none()
}

fn closes_an_open_string(so_far: &str, fragment: &str) -> bool {
    let mut inside = false;
    let mut escaped = false;
    for c in so_far.chars() {
        if !inside {
            inside = c == '"';
        } else if escaped {
            escaped = false;
        } else if c == '\\' {
            escaped = true;
        } else if c == '"' {
            inside = false;
        }
    }
    if !inside {
        return false;
    }
    for c in fragment.chars() {
        if escaped {
            escaped = false;
        } else if c == '\\' {
            escaped = true;
        } else if c == '"' {
            return true;
        }
    }
    false
}

fn check_well_formed(subject: &Subject, text: &str, cuts: &[usize], events: &[Event]) {
    let name = subject.name;
    // A pythonic call's end is its own `)`, which every template writes before the region's
    // marker; the other syntaxes' ends may carry no bytes (the region's marker closes them).
    let pythonic = subject
        .table
        .is_some_and(|table| matches!(table.format().call_syntax(), Some(CallSyntax::Pythonic(_))));
    let mut started: Vec<u32> = Vec::new();
    let mut ended: Vec<u32> = Vec::new();
    let mut arguments: Vec<(u32, String)> = Vec::new();
    let mut malformed_inside: Vec<u32> = Vec::new();
    let mut broke: Vec<u32> = Vec::new();
    let mut reasoning_open = false;
    let mut finished = false;
    // After a `Malformed` of no bytes (`OpenAtTheStop`, `OpenAtTheMarker`, `OpenAtASiblingsTag`)
    // the next fragment may close the string with no output byte behind it.
    let mut after_the_stops_word = false;
    for (at, event) in events.iter().enumerate() {
        let place = || format!("{name}: {text:?} cut at {cuts:?}, event {at}: {event:?}");
        assert!(!finished, "{}: after Finish", place());
        let stop_closed = std::mem::take(&mut after_the_stops_word);
        match event {
            Event::ToolCallStart { index, .. } => {
                assert!(!started.contains(index), "{}: a second start", place());
                started.push(*index);
                arguments.push((*index, String::new()));
            }
            Event::ToolCallArguments {
                index,
                json,
                source,
            } => {
                assert!(
                    started.contains(index),
                    "{}: before the call's start",
                    place()
                );
                assert!(!ended.contains(index), "{}: after the call's end", place());
                if let Some((_, so_far)) = arguments.iter_mut().find(|(i, _)| i == index) {
                    assert!(
                        !closes_an_open_string(so_far, json)
                            || !source.text.trim().is_empty()
                            || stop_closed,
                        "{}: the fragment {json:?} closes an open string with no byte of the output behind it, a made-up closing quote",
                        place()
                    );
                    assert!(
                        !(matches!(json.as_ref(), "\"\"" | ", \"\"")
                            && source.text.trim().is_empty()),
                        "{}: the fragment {json:?} writes an empty string with no byte of the output behind it, a made-up value",
                        place()
                    );
                    so_far.push_str(json);
                    if broke.contains(index) {
                        assert_eq!(
                            json,
                            &source.text,
                            "{}: a fragment after the break is not the model's bytes as written",
                            place()
                        );
                    } else {
                        assert!(
                            strict_json_prefix(so_far),
                            "{}: the arguments so far, {so_far:?}, are no prefix of JSON a strict reader accepts",
                            place()
                        );
                    }
                }
            }
            Event::ToolCallEnd { index, source, .. } => {
                assert!(
                    started.contains(index),
                    "{}: before the call's start",
                    place()
                );
                assert!(!ended.contains(index), "{}: a second end", place());
                ended.push(*index);
                if pythonic && source.text.is_empty() {
                    let so_far = arguments
                        .iter()
                        .find(|(i, _)| i == index)
                        .map_or("", |(_, so_far)| so_far.as_str());
                    assert!(
                        malformed_inside.contains(index)
                            && serde_json::from_str::<serde_json::Value>(so_far).is_err(),
                        "{}: a pythonic call ended without its `)` with arguments {so_far:?}: a cut call says so and its object stays open",
                        place()
                    );
                }
                if !malformed_inside.contains(index) {
                    let so_far = arguments
                        .iter()
                        .find(|(i, _)| i == index)
                        .map_or("", |(_, so_far)| so_far.as_str());
                    assert!(
                        serde_json::from_str::<serde_json::Value>(so_far).is_ok(),
                        "{}: the call closed with arguments that are no whole JSON, {so_far:?}, and no Malformed event",
                        place()
                    );
                }
            }
            Event::Malformed { text, why } => {
                let stops_word = matches!(
                    why,
                    MalformedReason::OpenAtTheStop
                        | MalformedReason::OpenAtTheMarker
                        | MalformedReason::OpenAtASiblingsTag
                ) && text.text.is_empty();
                after_the_stops_word = stops_word;
                // A word of a reading that costs the call nothing (a closing tag that names
                // nothing open, ignored): the call stays whole, and its end checks its arguments
                // as for a call no word was said about. No quote with nothing behind it follows.
                let costs_nothing =
                    matches!(why, MalformedReason::StrayClosingTag) && text.text.is_empty();
                for index in &started {
                    if !ended.contains(index)
                        && !malformed_inside.contains(index)
                        && !stops_word
                        && !costs_nothing
                    {
                        malformed_inside.push(*index);
                    }
                    if !ended.contains(index)
                        && *why == MalformedReason::InvalidArguments
                        && text.text.is_empty()
                        && !broke.contains(index)
                    {
                        broke.push(*index);
                    }
                }
            }
            Event::ReasoningStart => {
                assert!(!reasoning_open, "{}: reasoning already open", place());
                reasoning_open = true;
            }
            Event::Reasoning(_) => {
                assert!(reasoning_open, "{}: reasoning outside a region", place());
            }
            Event::ReasoningEnd => {
                assert!(reasoning_open, "{}: no reasoning open", place());
                reasoning_open = false;
            }
            Event::Finish { tool_calls, .. } => {
                assert_eq!(
                    *tool_calls as usize,
                    started.len(),
                    "{}: the finish counts the calls that started",
                    place()
                );
                finished = true;
            }
            Event::Content(_) | Event::Dropped { .. } => {}
        }
    }
    let place = format!("{name}: {text:?} cut at {cuts:?}");
    assert!(finished, "{place}: no Finish");
    assert!(!reasoning_open, "{place}: reasoning left open");
    assert_eq!(started.len(), ended.len(), "{place}: a call without an end");
}

#[test]
fn every_registry_table_has_a_subject() {
    for table in Table::ALL {
        assert!(
            FORMATS.iter().any(|subject| subject.table == Some(table)),
            "{} has no subject in FORMATS",
            table.name()
        );
    }
}

#[test]
fn every_byte_of_every_output_lands_in_exactly_one_event_in_order() {
    for (subject, text) in corpus() {
        for (_, cuts) in chunkings(text, usize::MAX) {
            let events = replay(subject, text, &cuts, false)
                .unwrap_or_else(|e| panic!("{}: {text:?}: {e}", subject.name));
            let conserved: String = events.iter().map(bytes_of).collect();
            assert_eq!(conserved, *text, "{}: cuts {cuts:?}", subject.name);
            assert!(
                matches!(events.last(), Some(Event::Finish { .. })),
                "{}: {text:?}: Finish is last",
                subject.name
            );
        }
    }
}

#[test]
fn what_the_parser_says_does_not_depend_on_the_chunking() {
    for (subject, text) in corpus() {
        let whole = replay(subject, text, &[], false)
            .unwrap_or_else(|e| panic!("{}: {text:?}: {e}", subject.name));
        let expected = Said::of(&whole);
        for (_, cuts) in chunkings(text, usize::MAX) {
            let events = replay(subject, text, &cuts, false)
                .unwrap_or_else(|e| panic!("{}: {text:?}: {e}", subject.name));
            assert_eq!(
                Said::of(&events),
                expected,
                "{}: {text:?} cut at {cuts:?}",
                subject.name
            );
        }
    }
}

fn said_by_token(text: &str, written: impl Fn(usize) -> bool + Copy) -> Result<Said, ParseError> {
    let pieces = at_tokens(TAG_TOKENS, text);
    let (marked, _, quoted) = quoting(TAG_TOKENS, &pieces, written);
    let read = |cuts: &[usize]| {
        let mut engine = Engine::new(Table::DeepSeekV4_1.format(), Declared::default());
        let mut events = common::replay(&mut engine, &marked, cuts, &EngineFinish::Stop, false)?;
        quoted.unmark(&mut events);
        assert_eq!(events.iter().map(bytes_of).collect::<String>(), text);
        Ok(Said::of(&events))
    };
    let whole = read(&[])?;
    for (_, cuts) in chunkings(&marked, 256) {
        assert_eq!(read(&cuts)?, whole, "{text:?} cut at {cuts:?}");
    }
    Ok(whole)
}

#[test]
fn a_tag_deepseek_v4_1_spells_is_text_and_one_it_writes_as_a_token_is_a_tag() {
    for (subject, text) in corpus() {
        if subject.table != Some(Table::DeepSeekV4_1) {
            continue;
        }
        let by_text = Said::of(&replay(subject, text, &[], false).expect("read"));
        let written = said_by_token(text, |_| true).expect("read");
        assert_eq!(written, by_text, "{text:?}");
        let spelled = said_by_token(text, |_| false).expect("read");
        assert!(spelled.calls.is_empty(), "{text:?}: {spelled:?}");
    }
}

#[test]
fn a_tag_deepseek_v4_1_quotes_in_an_argument_is_the_arguments_text() {
    let value = "a</｜DSML｜ parameter>\n</｜DSML｜ invoke>b";
    let call = format!(
        "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"x\" string=\"true\">\
         {value}</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"
    );
    // The fourth and fifth of the call's tags, each a piece between two of other text.
    let said = said_by_token(&call, |at| !matches!(at, 7 | 9)).expect("read");
    let arguments: serde_json::Value = serde_json::from_str(&said.arguments[0].1).expect("JSON");
    assert_eq!(arguments, serde_json::json!({"x": value}));
}

#[test]
fn empty_deltas_between_the_pieces_change_nothing() {
    for (subject, text) in corpus() {
        let whole = replay(subject, text, &[], false)
            .unwrap_or_else(|e| panic!("{}: {text:?}: {e}", subject.name));
        let per_char: Vec<usize> = text.char_indices().map(|(i, _)| i).skip(1).collect();
        for cuts in [Vec::new(), per_char] {
            let events = replay(subject, text, &cuts, true)
                .unwrap_or_else(|e| panic!("{}: {text:?}: {e}", subject.name));
            let conserved: String = events.iter().map(bytes_of).collect();
            assert_eq!(conserved, *text, "{}: cuts {cuts:?}", subject.name);
            assert_eq!(
                Said::of(&events),
                Said::of(&whole),
                "{}: {text:?} cut at {cuts:?}",
                subject.name
            );
        }
    }
}

#[test]
fn the_event_stream_is_well_formed_under_every_chunking() {
    for (subject, text) in corpus() {
        for (_, cuts) in chunkings(text, usize::MAX) {
            let events = replay(subject, text, &cuts, false)
                .unwrap_or_else(|e| panic!("{}: {text:?}: {e}", subject.name));
            check_well_formed(subject, text, &cuts, &events);
        }
    }
}

#[test]
fn calls_are_numbered_from_zero_in_order_with_ids_that_count_from_a_nonce_of_the_engines_own() {
    fn starts(events: &[Event]) -> Vec<(u32, String, String)> {
        events
            .iter()
            .filter_map(|event| match event {
                Event::ToolCallStart {
                    index, id, source, ..
                } => Some((*index, id.clone(), source.text.to_string())),
                _ => None,
            })
            .collect()
    }
    for (subject, text) in corpus() {
        let events = replay(subject, text, &[], false)
            .unwrap_or_else(|e| panic!("{}: {text:?}: {e}", subject.name));
        let calls = starts(&events);
        let from_header = subject
            .table
            .is_some_and(|table| table.format().call_id_source() == CallId::Header);
        if from_header {
            for (position, (index, id, source)) in calls.iter().enumerate() {
                assert_eq!(*index as usize, position, "{}: {text:?}", subject.name);
                let repeated = calls[..position]
                    .iter()
                    .any(|(_, earlier, earlier_source)| {
                        if common::minted_id(earlier).is_some() {
                            return false;
                        }
                        let Some(at) = earlier_source.find(earlier.as_str()) else {
                            return false;
                        };
                        let literal = earlier_source[at + earlier.len()..].trim_start();
                        source
                            .trim_start()
                            .strip_prefix(earlier.as_str())
                            .is_some_and(|rest| rest.trim_start() == literal)
                    });
                if repeated {
                    assert!(
                        common::minted_id(id).is_some(),
                        "{}: {text:?}: a repeated header ({source:?}) gave {id:?}, not a minted id",
                        subject.name
                    );
                } else {
                    assert!(
                        !id.is_empty() && common::minted_id(id).is_none() && source.contains(id),
                        "{}: {text:?}: id {id:?} is not the header's ({source:?})",
                        subject.name
                    );
                }
            }
            let mut distinct: Vec<&String> = calls.iter().map(|(_, id, _)| id).collect();
            distinct.sort();
            distinct.dedup();
            assert_eq!(distinct.len(), calls.len(), "{}: {text:?}", subject.name);
            let shaped = |calls: &[(u32, String, String)]| -> Vec<(u32, String, String)> {
                calls
                    .iter()
                    .map(|(index, id, source)| (*index, common::id_shape(id), source.clone()))
                    .collect()
            };
            let again = replay(subject, text, &[], false)
                .unwrap_or_else(|e| panic!("{}: {text:?}: {e}", subject.name));
            assert_eq!(
                shaped(&calls),
                shaped(&starts(&again)),
                "{}: {text:?}",
                subject.name
            );
            continue;
        }
        let first = calls.first().and_then(|(_, id, _)| common::minted_id(id));
        for (position, (index, id, _)) in calls.iter().enumerate() {
            assert_eq!(*index as usize, position, "{}: {text:?}", subject.name);
            let number = common::minted_id(id).unwrap_or_else(|| {
                panic!(
                    "{}: {text:?}: id {id:?} is not call_ and 24 hex",
                    subject.name
                )
            });
            assert_eq!(
                Some(number),
                first.map(|first| first + position as u128),
                "{}: {text:?}: {id} does not count from the first id",
                subject.name
            );
        }
        let again = replay(subject, text, &[], false)
            .unwrap_or_else(|e| panic!("{}: {text:?}: {e}", subject.name));
        for ((_, id, _), (_, other, _)) in calls.iter().zip(starts(&again)) {
            assert_ne!(id, &other, "{}: {text:?}", subject.name);
        }
    }
}

const CALLS_WITHOUT_ARGUMENTS: &[(&str, &str)] = &[
    ("qwen3", "<tool_call>\n{\"name\": \"get_weather\"}\n</tool_call>\n"),
    ("qwen2.5", "<tool_call>\n{\"name\": \"get_weather\"}\n</tool_call>"),
    ("ripple", "<tool_call>\n{\"name\": \"get_weather\"}\n</tool_call>"),
    (
        "step5",
        "<tool_call>\n<function=get_weather>\n</function>\n</tool_call>",
    ),
    (
        "qwen3 tagged",
        "<tool_call>\n<function=get_weather>\n</function>\n</tool_call>",
    ),
    (
        "qwen3 tagged, the value between the tags",
        "<tool_call>\n<function=get_weather>\n</function>\n</tool_call>",
    ),
    (
        "seed-oss",
        "<seed:tool_call>\n<function=get_weather>\n</function>\n</seed:tool_call>",
    ),
    (
        "deepseek v4.1",
        "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
    ),
    (
        "deepseek v4",
        "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_weather\">\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
    ),
    (
        "hy4",
        "<tool_calls:opensource><tool_call:opensource>get_weather</tool_call:opensource>\
         </tool_calls:opensource>",
    ),
    (
        "hy_v3",
        "<tool_calls>\n<tool_call>get_weather<tool_sep>\n</tool_call>\n</tool_calls>",
    ),
    ("longcat", "<longcat_tool_call>get_weather\n</longcat_tool_call>"),
    ("ling", "<tool_call>get_weather\n</tool_call>"),
    ("glm", "<tool_call>get_weather</tool_call>"),
    ("glm4", "<tool_call>get_weather\n</tool_call>"),
    ("iquest", "<iquest_tool_call>get_weather</iquest_tool_call>"),
    (
        "k2 horizon",
        "<ifm|tool_calls>\n<ifm|tool_call>get_weather\n</ifm|tool_call>\n</ifm|tool_calls>",
    ),
    (
        "minimax m2",
        "<minimax:tool_call>\n<invoke name=\"get_weather\">\n</invoke>\n</minimax:tool_call>",
    ),
    (
        "minimax m3",
        "<tool_call>\n]<]minimax[>[<invoke name=\"get_weather\">]<]minimax[>[</invoke>\n\
         ]<]minimax[>[</tool_call>",
    ),
    ("minicpm5", "<function name=\"get_weather\"></function>"),
    (
        "dots3",
        "<dots_function_call>\n<invoke name=\"get_weather\">\n</invoke>\n</dots_function_call>",
    ),
    (
        "kimi k3",
        "<|open|>think<|sep|><|close|>think<|sep|><|open|>tools<|sep|>\
         <|open|>call tool=\"get_weather\" index=\"1\"<|sep|><|close|>call<|sep|>\
         <|close|>tools<|sep|><|close|>message<|sep|>",
    ),
    ("gemma 4", "<|tool_call>call:get_weather{}<tool_call|>"),
    (
        "function gemma",
        "<start_function_call>call:get_weather{}<end_function_call>",
    ),
    ("ergo", "<ctrl3>{\"name\": \"get_weather\"}<ctrl4>"),
    ("olmo3", "<function_calls>get_weather()</function_calls>"),
    ("lfm2.5", "<|tool_call_start|>[get_weather()]<|tool_call_end|>"),
    ("mistral v13", "[TOOL_CALLS]get_weather[ARGS]{}"),
    ("forced", "{}"),
    ("xlam", "[{\"name\": \"get_weather\"}]"),
    ("llama nemotron", "<TOOLCALL>[{\"name\": \"get_weather\"}]</TOOLCALL>"),
    ("json", "{\"name\": \"get_weather\"}"),
    (
        "inkling",
        "<|content_text|><|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>\
         {\"name\":\"get_weather\"}<|end_message|>",
    ),
];

#[test]
fn a_call_with_nothing_in_it_has_an_empty_object_for_its_arguments_whatever_the_syntax() {
    for (name, text) in CALLS_WITHOUT_ARGUMENTS {
        let subject = FORMATS
            .iter()
            .find(|subject| subject.name == *name)
            .unwrap_or_else(|| panic!("{name}: no such subject"));
        for (plan, cuts) in chunkings(text, usize::MAX) {
            let events = replay(subject, text, &cuts, false)
                .unwrap_or_else(|e| panic!("{name}: {text:?} {plan}: {e}"));
            let said = Said::of(&events);
            assert_eq!(said.calls.len(), 1, "{name}: {text:?} {plan}: {said:?}");
            assert_eq!(
                said.arguments,
                [(0, "{}".to_string())],
                "{name}: {text:?} {plan}: {said:?}"
            );
            assert_eq!(said.ended, [0], "{name}: {text:?} {plan}: {said:?}");
        }
    }
}

fn token_boundaries(text: &str) -> Vec<usize> {
    let chars: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
    let mut boundaries = vec![0];
    let mut at = 0;
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    while at < chars.len() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        at += 1 + (state % 3) as usize;
        if at < chars.len() {
            boundaries.push(chars[at]);
        }
    }
    boundaries.push(text.len());
    boundaries.dedup();
    boundaries
}

fn replay_counted(
    subject: &Subject,
    text: &str,
    cuts: &[usize],
) -> Result<Vec<Event<'static>>, ParseError> {
    let boundaries = token_boundaries(text);
    let mut tokens: Vec<(usize, usize)> = boundaries.windows(2).map(|w| (w[0], w[1])).collect();
    tokens.push((text.len(), text.len()));
    // Each delta's spans are built first: a delta's events borrow it for as long as the buffer
    // they are read into lives, here the whole output.
    let mut deltas: Vec<(usize, usize, Vec<TokenSpan>)> = Vec::new();
    let mut from = 0;
    for &cut in cuts.iter().chain(std::iter::once(&text.len())) {
        if cut > from {
            let spans: Vec<TokenSpan> = tokens
                .iter()
                .filter(|&&(start, end)| {
                    (end > from && start < cut)
                        || (start == end && start == cut && cut == text.len())
                })
                .map(|&(start, end)| TokenSpan {
                    token_id: 0,
                    start: start.max(from) - from,
                    end: end.min(cut) - from,
                    continued: start < from,
                })
                .collect();
            deltas.push((from, cut, spans));
            from = cut;
        }
    }
    let mut parser = (subject.new)();
    let mut out = Events::new();
    parser.feed(prompt(), &mut out)?;
    for (from, cut, spans) in &deltas {
        parser.feed(
            Input::Delta {
                token_ids: &[],
                text: &text[*from..*cut],
                spans,
            },
            &mut out,
        )?;
    }
    if text.is_empty() {
        parser.feed(
            Input::Delta {
                token_ids: &[],
                text: "",
                spans: &[TokenSpan {
                    token_id: 0,
                    start: 0,
                    end: 0,
                    continued: false,
                }],
            },
            &mut out,
        )?;
    }
    parser.feed(
        Input::End {
            finish: EngineFinish::Stop,
        },
        &mut out,
    )?;
    Ok(out.into_owned().drain())
}

fn tokens_of(event: &Event) -> Option<u32> {
    match event {
        Event::Content(t) | Event::Reasoning(t) => t.tokens,
        Event::Dropped { text, .. } | Event::Malformed { text, .. } => text.tokens,
        Event::ToolCallStart { source, .. }
        | Event::ToolCallArguments { source, .. }
        | Event::ToolCallEnd { source, .. } => source.tokens,
        Event::ReasoningStart | Event::ReasoningEnd | Event::Finish { .. } => None,
    }
}

#[test]
fn every_token_is_counted_in_the_event_that_carries_its_first_byte_whatever_the_cuts() {
    for (subject, text) in corpus() {
        let boundaries = token_boundaries(text);
        let mut starts: Vec<usize> = boundaries[..boundaries.len() - 1].to_vec();
        starts.push(text.len());
        for (_, cuts) in chunkings(text, usize::MAX) {
            let events = replay_counted(subject, text, &cuts)
                .unwrap_or_else(|e| panic!("{}: {text:?}: {e}", subject.name));
            let place = || format!("{}: {text:?} cut at {cuts:?}", subject.name);
            let mut at = 0;
            let mut total = 0;
            for event in &events {
                if matches!(
                    event,
                    Event::ReasoningStart | Event::ReasoningEnd | Event::Finish { .. }
                ) {
                    continue;
                }
                let tokens =
                    tokens_of(event).unwrap_or_else(|| panic!("{}: uncounted {event:?}", place()));
                let length = bytes_of(event).len();
                let expected = match event {
                    Event::Dropped {
                        why: DropReason::ControlToken,
                        ..
                    } if length == 0 => starts.iter().filter(|&&start| start >= text.len()).count(),
                    _ => starts
                        .iter()
                        .filter(|&&start| start >= at && start < at + length)
                        .count(),
                };
                assert_eq!(
                    tokens as usize,
                    expected,
                    "{}: {event:?} at byte {at}",
                    place()
                );
                at += length;
                total += tokens as usize;
            }
            assert_eq!(total, starts.len(), "{}: every token counted once", place());
            let reasoning: u32 = events
                .iter()
                .filter_map(|e| match e {
                    Event::Reasoning(t) => t.tokens,
                    _ => None,
                })
                .sum();
            let Some(Event::Finish {
                reasoning_tokens, ..
            }) = events.last()
            else {
                panic!("{}: Finish is last", place());
            };
            assert_eq!(
                *reasoning_tokens,
                reasoning,
                "{}: Finish counts the reasoning tokens",
                place()
            );
        }
    }
}

fn rejected<'d>(parser: &mut dyn Parser, input: Input<'d>, out: &mut Events<'d>, what: &str) {
    let before = out.len();
    assert!(
        matches!(parser.feed(input, out), Err(ParseError::Lifecycle(_))),
        "{what}: a lifecycle error"
    );
    assert_eq!(out.len(), before, "{what}: nothing emitted");
}

#[test]
fn the_lifecycle_is_one_prompt_then_deltas_then_one_end() {
    for subject in FORMATS {
        let mut parser = (subject.new)();
        let mut out = Events::new();
        parser.feed(prompt(), &mut out).expect("a prompt first");
        rejected(&mut *parser, prompt(), &mut out, "a second prompt");
        parser.feed(delta("a"), &mut out).expect("a delta");
        rejected(
            &mut *parser,
            prompt(),
            &mut out,
            "a prompt after output began",
        );
        parser.feed(end(), &mut out).expect("the end");
        rejected(&mut *parser, delta("b"), &mut out, "a delta after the end");
        rejected(&mut *parser, end(), &mut out, "a second end");

        let mut without_prompt = (subject.new)();
        let mut out = Events::new();
        without_prompt
            .feed(delta("a"), &mut out)
            .expect("a delta first is fine: the prompt is optional");
    }
}

#[test]
fn a_character_an_argument_escapes_stays_beside_a_tag_it_quotes() {
    // The escaped character is the one a quoted tag is marked with.
    let call = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n\
                <｜DSML｜ parameter name=\"x\" string=\"false\">['\"a\\uFDD0b', '</think>']\
                </｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    let said = said_by_token(call, |at| at != 7).expect("read");
    let arguments: serde_json::Value = serde_json::from_str(&said.arguments[0].1).expect("JSON");
    let value = serde_json::json!(["\"a\u{FDD0}b", "</think>"]);
    assert_eq!(arguments, serde_json::json!({ "x": value }));
}
