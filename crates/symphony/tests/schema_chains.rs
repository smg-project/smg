//! A tool's schema may chain its definitions; the grammar and argument reading must hold on a
//! thread of Rust's default stack, and each case runs in a child process since a stack overflow
//! aborts the process.
#![expect(clippy::expect_used)]

use std::process::Command;

use openai_protocol::common::{Function, Tool};
use serde_json::{json, Map, Value};
use symphony::{formats::Table, Declared, Engine, Event, Events, Grammar, Input, Parser};

const CHILD: &str = "SYMPHONY_SCHEMA_CHAINS_CHILD";
const ENTRIES: usize = 400;
/// Within the nesting a request body allows, so a request could carry this chain.
const NEST: usize = 120;
const STACK: usize = 2 * 1024 * 1024;

fn chained(entries: usize, wrap: impl Fn(Value) -> Value, last: &Value) -> Tool {
    let mut defs = Map::new();
    for k in 0..entries {
        let mut entry = if k + 1 < entries {
            json!({ "$ref": format!("#/$defs/d{}", k + 1) })
        } else {
            last.clone()
        };
        for _ in 0..NEST {
            entry = wrap(entry);
        }
        defs.insert(format!("d{k}"), entry);
    }
    Tool {
        tool_type: "function".to_string(),
        function: Function {
            name: "f".to_string(),
            description: None,
            parameters: Some(json!({
                "type": "object",
                "properties": {"p": {"$ref": "#/$defs/d0"}},
                "required": ["p"],
                "$defs": defs,
            })),
            strict: None,
            extra: Default::default(),
        },
        extra: Default::default(),
    }
}

fn forced_grammar(entries: usize) -> Option<Grammar> {
    let mut tool = chained(
        entries,
        |entry| json!({ "a": entry }),
        &json!({ "$ref": "#/$defs/missing" }),
    );
    if let Some(parameters) = tool.function.parameters.as_mut() {
        parameters["properties"]["p"]["type"] = json!("integer");
    }
    symphony::formats::minimax_m2().grammar(&[tool], true, false)
}

fn tagged_call(entries: usize) -> String {
    let tool = chained(
        entries,
        |entry| json!({ "anyOf": [entry] }),
        &json!({ "type": "string" }),
    );
    let mut engine = Engine::new(Table::Qwen3Tagged.format(), Declared::of(&[tool]));
    let mut prompt = Events::new();
    let fed = engine.feed(
        Input::Prompt {
            token_ids: &[],
            text: "<|im_start|>assistant\n",
        },
        &mut prompt,
    );
    assert!(fed.is_ok(), "the prompt is taken: {fed:?}");
    let mut out = Events::new();
    let fed = engine.feed(
        Input::Delta {
            token_ids: &[],
            text: "<tool_call>\n<function=f>\n<parameter=p>\n150\n</parameter>\n</function>\n</tool_call>",
            spans: &[],
        },
        &mut out,
    );
    assert!(fed.is_ok(), "the call is taken: {fed:?}");
    out.iter()
        .filter_map(|event| match event {
            Event::ToolCallArguments { json, .. } => Some(json.as_ref()),
            _ => None,
        })
        .collect()
}

fn on_small_stack(work: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(STACK)
        .spawn(work)
        .expect("the thread starts")
        .join()
        .expect("the work returns");
}

fn in_child(case: &str, work: impl FnOnce()) {
    if std::env::var_os(CHILD).is_some() {
        work();
        return;
    }
    let output = Command::new(std::env::current_exe().expect("the path of this binary"))
        .args([case, "--exact", "--test-threads=1"])
        .env(CHILD, case)
        .output()
        .expect("the child runs");
    assert!(
        output.status.success(),
        "{case} failed in its child: {:?}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("1 passed"),
        "{case} did not run in its child"
    );
}

#[test]
fn a_forced_call_to_a_long_chain_of_definitions_holds_on_a_small_stack() {
    in_child(
        "a_forced_call_to_a_long_chain_of_definitions_holds_on_a_small_stack",
        || {
            on_small_stack(|| {
                let long = forced_grammar(ENTRIES);
                assert!(long.is_some(), "a forced call has a grammar");
                assert_eq!(long, forced_grammar(1));
            });
        },
    );
}

#[test]
fn a_tagged_argument_read_against_a_long_chain_of_unions_holds_on_a_small_stack() {
    in_child(
        "a_tagged_argument_read_against_a_long_chain_of_unions_holds_on_a_small_stack",
        || {
            on_small_stack(|| {
                let long = tagged_call(ENTRIES);
                assert!(
                    long.contains("\"150\""),
                    "the argument is read as the string the chain ends in: {long}"
                );
                assert_eq!(long, tagged_call(1));
            });
        },
    );
}
