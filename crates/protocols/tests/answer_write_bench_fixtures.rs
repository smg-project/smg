//! Checks that every `const ...: &str` in `benches/answer_write.rs` is a used
//! `*_FIXTURE` single-line literal containing a valid JSON object, that row
//! names are unique, and that `CHAT_FIXTURE` round-trips through
//! `ChatCompletionResponse` preserving `object`, `service_tier`, and `total_tokens`.

use std::collections::{BTreeMap, BTreeSet};

use openai_protocol::chat::ChatCompletionResponse;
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
        let (_, after_open) = chunk
            .split_once('(')
            .expect("malformed bench_write::<...> call in benches/answer_write.rs");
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
        assert!(
            fixtures.contains_key(fixture_arg),
            "benches/answer_write.rs bench_write row {row:?} references unknown fixture {fixture_arg}"
        );
        used.insert(fixture_arg);
    }
    for &name in fixtures.keys() {
        assert!(
            used.contains(name),
            "benches/answer_write.rs constant {name} is not passed to any bench_write::<T> call"
        );
    }

    let chat_json = fixtures
        .get("CHAT_FIXTURE")
        .expect("CHAT_FIXTURE must exist for the write/chat row");
    let parsed: ChatCompletionResponse = serde_json::from_str(chat_json)
        .expect("CHAT_FIXTURE deserializes as ChatCompletionResponse");
    let written = serde_json::to_vec(&parsed).expect("ChatCompletionResponse serializes");
    assert!(!written.is_empty());
    let roundtrip: Value =
        serde_json::from_slice(&written).expect("serialized ChatCompletionResponse is valid JSON");
    assert_eq!(roundtrip["object"], "chat.completion");
    assert_eq!(roundtrip["service_tier"], "default");
    assert_eq!(roundtrip["usage"]["total_tokens"], 27);
}
