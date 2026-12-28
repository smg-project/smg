//! A bench target of its own: the gated `throughput` rows depend on that binary's set of callers
//! for how the hot path is inlined. Run: `cargo bench -p smg-symphony --bench grammar`.
#![allow(clippy::expect_used)]

use std::hint::black_box;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use openai_protocol::common::{Function, Tool};
use serde_json::json;
use symphony::{
    formats::Table,
    grammar::{GrammarStart, Options},
};

const SUBJECTS: &[(Table, &str)] = &[
    (Table::Qwen3, "<|im_start|>assistant\n"),
    (Table::Qwen3Tagged, "<|im_start|>assistant\n"),
    (Table::Glm, "<|assistant|><think>"),
    (Table::DeepSeekV4_1, "<｜Assistant｜><think>"),
    (
        Table::KimiK3,
        "<|open|>message role=\"assistant\"<|sep|><|open|>think<|sep|>",
    ),
    (Table::MinimaxM3, "]~b]ai\n"),
    (Table::Gemma4, "<|turn>model\n"),
    (Table::Lfm2_5, "<|im_start|>assistant\n"),
    (Table::Json, ""),
];

fn tools() -> Vec<Tool> {
    let tool = |name: &str, parameters: serde_json::Value| Tool {
        tool_type: "function".to_string(),
        function: Function {
            name: name.to_string(),
            description: None,
            parameters: Some(parameters),
            strict: None,
            extra: Default::default(),
        },
        extra: Default::default(),
    };
    vec![
        tool(
            "get_weather",
            json!({"type": "object", "properties": {
                "city": {"type": "string"},
                "days": {"type": "integer"},
            }}),
        ),
        tool(
            "change_drink",
            json!({"type": "object", "properties": {
                "drink_id": {"type": "string"},
                "new_preferences": {"type": "object"},
            }}),
        ),
    ]
}

fn grammar(c: &mut Criterion) {
    let tools = tools();
    let mut group = c.benchmark_group("grammar");
    for (table, prompt) in SUBJECTS {
        let format = table.format();
        let options = Options {
            at_least_one: true,
            reasoning_open: format.reasoning_open(prompt),
            thought_closed: format.thought_closed(prompt),
            one_call: false,
            start: GrammarStart::Unknown,
        };
        group.bench_function(BenchmarkId::new("required", table.name()), |b| {
            b.iter(|| {
                black_box(
                    format
                        .grammar_for(&tools, options)
                        .expect("every subject builds a required call's grammar")
                        .payload_text(),
                )
            });
        });
    }
    group.finish();
}

criterion_group!(benches, grammar);
criterion_main!(benches);
