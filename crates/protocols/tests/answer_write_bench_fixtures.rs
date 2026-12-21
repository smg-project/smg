//! Checks that every `const ...: &str` in `benches/answer_write.rs` is a used
//! `*_FIXTURE` single-line literal containing a valid JSON object, that row
//! names are unique, and that every row deserializes and serializes through its
//! exact `bench_write::<T>` type without falling into untagged `Other` arms.

use std::collections::{BTreeMap, BTreeSet};

use openai_protocol::{
    chat::{ChatCompletionResponse, ChatCompletionStreamResponse},
    classify::ClassifyResponse,
    common::ErrorResponse,
    completion::{CompletionResponse, CompletionStreamResponse},
    decisions::DecisionResponse,
    embedding::EmbeddingResponse,
    generate::{GenerateFinishReason, GenerateResponse},
    interactions::InteractionStreamEvent,
    messages::{ContentBlock, Message, MessageStreamEvent, ToolUseCaller},
    realtime_session::RealtimeSessionCreateResponse,
    rerank::RerankResponse,
    responses::{ResponseOutputItem, ResponsesResponse},
    systemone::SystemOneResponse,
    tokenize::TokenizeResponse,
};
use serde::{de::DeserializeOwned, Serialize};
use serde_json::Value;

const BENCH_SRC: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/benches/answer_write.rs"
));

fn parse_raw_str_literal(literal: &str) -> Option<&str> {
    if let Some(rest) = literal.strip_prefix("r#\"") {
        rest.strip_suffix("\"#")
    } else if let Some(rest) = literal.strip_prefix("r\"") {
        rest.strip_suffix('"')
    } else if let Some(rest) = literal.strip_prefix('"') {
        rest.strip_suffix('"')
    } else {
        None
    }
}

#[test]
fn every_answer_write_fixture_is_valid_json_and_wired_to_a_unique_row() {
    fn check_row<T: DeserializeOwned + Serialize>(row: &str, json: &str) -> (T, Value) {
        let value: T = serde_json::from_str(json)
            .map_err(|err| format!("write/{row} fixture does not deserialize: {err}"))
            .expect("fixture deserializes");
        let mut buf = Vec::with_capacity(4096);
        serde_json::to_writer(&mut buf, &value)
            .map_err(|err| format!("write/{row} fixture does not serialize: {err}"))
            .expect("fixture serializes");
        assert!(!buf.is_empty(), "write/{row} serialized empty output");
        let roundtrip: Value = serde_json::from_slice(&buf)
            .map_err(|err| format!("write/{row} serialized invalid JSON: {err}"))
            .expect("serialized output is valid JSON");
        assert!(
            roundtrip.is_object(),
            "write/{row} must serialize a JSON object"
        );
        (value, roundtrip)
    }
    let code_lines: Vec<&str> = BENCH_SRC
        .lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .collect();

    let mut fixtures = BTreeMap::new();
    let mut iter = code_lines.iter().copied();
    while let Some(line) = iter.next() {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix("const ") else {
            continue;
        };
        let Some((name, after_eq)) = rest.split_once(": &str =") else {
            continue;
        };
        let name = name.trim();
        assert!(
            name.ends_with("_FIXTURE"),
            "benches/answer_write.rs const {name}: &str must end with _FIXTURE"
        );
        let rhs = after_eq.trim();
        let raw = if rhs.is_empty() {
            iter.next().map(str::trim).unwrap_or_default()
        } else {
            rhs
        };
        let literal = raw
            .strip_suffix(';')
            .unwrap_or_else(|| {
                panic!(
                    "benches/answer_write.rs {name} must end its line with ';': a one-line literal"
                )
            })
            .trim();
        let json = parse_raw_str_literal(literal)
            .unwrap_or_else(|| panic!("expected string literal for {name}, got {literal:?}"));
        let parsed: Value = serde_json::from_str(json).unwrap_or_else(|err| {
            panic!("benches/answer_write.rs {name} is not valid JSON: {err}")
        });
        assert!(
            parsed.is_object(),
            "benches/answer_write.rs {name} must serialize a JSON object"
        );
        assert!(
            fixtures.insert(name, json).is_none(),
            "duplicate fixture constant {name} in benches/answer_write.rs"
        );
    }
    assert!(
        !fixtures.is_empty(),
        "no *_FIXTURE constants found in benches/answer_write.rs"
    );

    let code = code_lines.join("\n");
    let mut used = BTreeSet::new();
    let mut rows = BTreeSet::new();
    for chunk in code.split("bench_write::<").skip(1) {
        let (ty_raw, after_open) = chunk
            .split_once('(')
            .expect("malformed bench_write::<...> call in benches/answer_write.rs");
        let ty_trimmed = ty_raw.trim();
        let ty = ty_trimmed.strip_suffix('>').unwrap_or(ty_trimmed);
        let (args, _) = after_open
            .split_once(");")
            .expect("missing ');' after bench_write::<...> call in benches/answer_write.rs");
        let parts: Vec<&str> = args
            .split(',')
            .map(str::trim)
            .filter(|part| !part.is_empty())
            .collect();
        assert_eq!(
            parts.len(),
            3,
            "bench_write call must pass (&mut group, row_name, FIXTURE), got {parts:?}"
        );
        let row = parse_raw_str_literal(parts[1])
            .unwrap_or_else(|| panic!("expected string literal row name, got {:?}", parts[1]));
        assert!(
            rows.insert(row),
            "duplicate row name {row:?} in benches/answer_write.rs"
        );
        let fixture_arg = parts[2];
        let json = fixtures.get(fixture_arg).copied().unwrap_or_else(|| {
            panic!("benches/answer_write.rs bench_write row {row:?} references unknown fixture {fixture_arg}")
        });
        used.insert(fixture_arg);

        match ty {
            "ChatCompletionResponse" => {
                let (_, rt) = check_row::<ChatCompletionResponse>(row, json);
                if row == "chat" {
                    assert_eq!(rt["object"], "chat.completion");
                    assert_eq!(rt["service_tier"], "default");
                    assert_eq!(rt["usage"]["total_tokens"], 27);
                }
            }
            "CompletionResponse" => {
                check_row::<CompletionResponse>(row, json);
            }
            "Message" => {
                let (msg, _) = check_row::<Message>(row, json);
                for block in &msg.content {
                    assert!(
                        !matches!(block, ContentBlock::Other(_)),
                        "write/{row} content block fell into ContentBlock::Other"
                    );
                    if let ContentBlock::ToolUse { caller, .. } = block {
                        assert!(
                            !matches!(caller, ToolUseCaller::Other(_)),
                            "write/{row} tool_use caller fell into ToolUseCaller::Other"
                        );
                    }
                }
            }
            "ResponsesResponse" => {
                let (_, rt) = check_row::<ResponsesResponse>(row, json);
                assert!(rt["reasoning"].is_object());
                assert_eq!(rt["text"]["verbosity"], "medium");
            }
            "EmbeddingResponse" => {
                check_row::<EmbeddingResponse>(row, json);
            }
            "RerankResponse" => {
                let (_, rt) = check_row::<RerankResponse>(row, json);
                assert_eq!(rt["object"], "rerank");
            }
            "GenerateResponse" => {
                let (resp, _) = check_row::<GenerateResponse>(row, json);
                assert!(
                    !matches!(resp.meta_info.finish_reason, GenerateFinishReason::Other(_)),
                    "write/{row} finish_reason fell into GenerateFinishReason::Other"
                );
            }
            "ClassifyResponse" => {
                check_row::<ClassifyResponse>(row, json);
            }
            "TokenizeResponse" => {
                check_row::<TokenizeResponse>(row, json);
            }
            "DecisionResponse" => {
                check_row::<DecisionResponse>(row, json);
            }
            "SystemOneResponse" => {
                check_row::<SystemOneResponse>(row, json);
            }
            "RealtimeSessionCreateResponse" => {
                check_row::<RealtimeSessionCreateResponse>(row, json);
            }
            "ErrorResponse" => {
                check_row::<ErrorResponse>(row, json);
            }
            "ChatCompletionStreamResponse" => {
                check_row::<ChatCompletionStreamResponse>(row, json);
            }
            "CompletionStreamResponse" => {
                check_row::<CompletionStreamResponse>(row, json);
            }
            "MessageStreamEvent" => {
                check_row::<MessageStreamEvent>(row, json);
            }
            "ResponseOutputItem" => {
                check_row::<ResponseOutputItem>(row, json);
            }
            "InteractionStreamEvent" => {
                check_row::<InteractionStreamEvent>(row, json);
            }
            other => panic!("add {other} to answer_write_bench_fixtures type table"),
        }
    }
    assert_eq!(rows.len(), 21);
    for &name in fixtures.keys() {
        assert!(
            used.contains(name),
            "benches/answer_write.rs constant {name} is not passed to any bench_write::<T> call"
        );
    }
}
