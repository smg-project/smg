//! Measures what a request's stop strings cost the engine per token: a reply read token by token
//! with no stop string, with two an agent sends, and with one whose beginning the reply's own
//! words spell, so text is held and released. Run: `cargo bench -p smg-symphony --bench stops`.
#![expect(
    clippy::expect_used,
    reason = "a benchmark's setup fails loudly where its fixture is wrong"
)]

use std::hint::black_box;

use criterion::{criterion_group, criterion_main, BatchSize, Criterion, Throughput};
use symphony::{
    formats::Table, Declared, Engine, EngineFinish, Events, Input, Parser, StopStrings, TokenSpan,
};

const PROMPT: &str = "<|im_start|>assistant\n";
const CHARACTERS: usize = 300;
const AGENT_STOPS: &[&str] = &["\n\n", "Observation:"];
const STOPS: [(&str, &[&str]); 3] = [
    ("no_stops", &[]),
    ("stops", AGENT_STOPS),
    ("held_stop", &["the END"]),
];

fn reply(thought: bool) -> String {
    const THOUGHT: &str = "<think>The question asks for a greeting; a short one will do.</think>";
    const SENTENCE: &str = "Hello! The gateway streams each token as the engine produces it. ";
    let thought = if thought { THOUGHT } else { "" };
    thought
        .chars()
        .chain(SENTENCE.chars().cycle())
        .take(CHARACTERS)
        .collect()
}

fn tokens(text: &str) -> Vec<&str> {
    let mut tokens = Vec::new();
    let mut rest = text;
    while let Some(character) = rest.chars().next() {
        let marker = ["<think>", "</think>"]
            .into_iter()
            .find(|marker| rest.starts_with(marker));
        let len = marker.map_or_else(|| character.len_utf8(), str::len);
        tokens.push(&rest[..len]);
        rest = &rest[len..];
    }
    tokens
}

fn bench_stops(c: &mut Criterion) {
    let format = Table::Qwen3.shared();
    let span = |token: &&str| {
        [TokenSpan {
            token_id: 0,
            start: 0,
            end: token.len(),
            continued: false,
        }]
    };
    let mut group = c.benchmark_group("stops");
    for (shape, thought) in [("prose", false), ("thinking", true)] {
        let reply = reply(thought);
        let tokens = tokens(&reply);
        let spans: Vec<[TokenSpan; 1]> = tokens.iter().map(span).collect();
        group.throughput(Throughput::Elements(tokens.len() as u64));
        for (name, stops) in STOPS {
            let stops: Vec<String> = stops.iter().map(|stop| (*stop).to_string()).collect();
            let stops = StopStrings::new(&format, &stops, &[]);
            group.bench_function(format!("{shape}/{name}"), |b| {
                b.iter_batched(
                    || {
                        let engine = Engine::shared(format.clone(), Declared::default());
                        (engine.stopping_at(&stops), Events::with_capacity(8))
                    },
                    |(mut engine, mut out)| {
                        let prompt = Input::Prompt {
                            token_ids: &[],
                            text: PROMPT,
                        };
                        engine.feed(prompt, &mut out).expect("the prompt");
                        for (token, span) in tokens.iter().zip(&spans) {
                            let delta = Input::Delta {
                                token_ids: &[],
                                text: token,
                                spans: span,
                            };
                            engine.feed(delta, &mut out).expect("a delta");
                            for event in out.consume() {
                                black_box(event);
                            }
                        }
                        let end = Input::End {
                            finish: EngineFinish::Stop,
                        };
                        engine.feed(end, &mut out).expect("the end");
                        black_box(out.len())
                    },
                    BatchSize::SmallInput,
                );
            });
        }
    }
    group.finish();
}

criterion_group!(benches, bench_stops);
criterion_main!(benches);
