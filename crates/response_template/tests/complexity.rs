#![expect(clippy::unwrap_used, reason = "a test: a bad template should panic")]

use std::time::{Duration, Instant};

use serde_json::{json, Value};
use smg_response_template::{load_response_template, parse_response};

fn assert_fast(template: &Value, output: &str) {
    let template = load_response_template(template).unwrap();
    let took = (0..3)
        .map(|_| {
            let start = Instant::now();
            parse_response(output, &template, "", &[]).unwrap();
            start.elapsed()
        })
        .min()
        .unwrap();
    assert!(took < Duration::from_secs(5), "took {took:?}");
}

fn serve_qwen3_5() -> Value {
    json!({
        "defaults": {"role": "assistant"},
        "start_anchor": "<|im_start|>assistant\n",
        "fields": {
            "thinking": {"open": "<think>", "close": "</think>"},
            "tool_calls": {
                "open_pattern": r"\s*<tool_call>\s*<function=(?P<name>[^>\n]+)>",
                "close_pattern": r"</function>\s*</tool_call>",
                "repeats": true,
                "content": "xml-inline",
                "content_args": {
                    "tag_pattern": r"<parameter=(?P<key>[^>\n]+)>\s*(?P<value>.*?)\s*</parameter>"
                },
                "transform": {"type": "function", "function": {"name": "{name}", "arguments": "{content}"}}
            },
            "content": {"close_pattern": r"\s*(?:<\|im_end\|>|<\|endoftext\|>)"}
        }
    })
}

#[test]
fn many_regions_are_not_rescanned() {
    let unit = "text <think>plan</think> more text \
                <tool_call><function=f><parameter=a>1</parameter></function></tool_call>\n";
    assert_fast(&serve_qwen3_5(), &unit.repeat(1024));
}

#[test]
fn a_long_whitespace_run_in_one_feed_is_not_rescanned() {
    let output = format!(
        "a{}<tool_call><function=f></function></tool_call>",
        " ".repeat(20_000)
    );
    assert_fast(&serve_qwen3_5(), &output);
}

#[test]
fn optional_groups_do_not_backtrack_exponentially() {
    let template = json!({
        "start_anchor": "<s>",
        "fields": {"x": {"open_pattern": format!("{}!", r"(?:\w|\s)?".repeat(22)), "close": "</x>"}}
    });
    assert_fast(&template, &"a".repeat(24));
}

#[test]
fn a_long_list_of_literal_delimiters_loads_and_searches_fast() {
    let literals: Vec<String> = (0..32_000).map(|k| format!("[{k}]")).collect();
    let template = json!({"start_anchor": "<s>", "fields": {"content": {"close": literals}}});
    let start = Instant::now();
    let loaded = load_response_template(&template).unwrap();
    assert!(
        start.elapsed() < Duration::from_secs(5),
        "load took {:?}",
        start.elapsed()
    );
    let output = format!("{}[31999]", "text ".repeat(4_000));
    let message = parse_response(&output, &loaded, "", &[]).unwrap();
    assert_eq!(message["content"], "text ".repeat(4_000).trim_end());
    assert_fast(&template, &output);
}

#[test]
fn many_delimited_strings_are_restored_in_one_pass() {
    let template = json!({"start_anchor": "<s>", "fields": {
        "tool_calls": {"open": "<call>", "close": "</call>", "content": "json",
                       "content_args": {"unquoted_keys": true, "string_delims": [["<|\"|>", "<|\"|>"]]}},
        "content": {}}});
    let body: Vec<String> = (0..24_000)
        .map(|k| format!("k{k}:<|\"|>v{k}<|\"|>"))
        .collect();
    let output = format!("<call>{{{}}}</call>", body.join(","));
    let loaded = load_response_template(&template).unwrap();
    let message = parse_response(&output, &loaded, "", &[]).unwrap();
    assert_eq!(message["tool_calls"]["k23999"], "v23999");
    assert_fast(&template, &output);
}
