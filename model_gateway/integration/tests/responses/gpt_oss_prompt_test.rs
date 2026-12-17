//! The model name selects rendering rules even for bindings. Chat and Responses share tool
//! preparation. For gpt-oss, tools presented as functions include namespace members.

use axum::http::StatusCode;
use llm_tokenizer::MockTokenizer;
use openai_protocol::{chat::ChatCompletionRequest, messages::CreateMessageRequest};
use serde_json::{json, Value};
use smg::routers::grpc::utils::{process_chat_messages, process_messages_with_encoding};

use super::gpt_oss_loop_harness::{
    count_messages, serve_chat, serve_messages, serve_request, token_ids, End, Served, Setup, Turn,
    ANSWER,
};

/// Like gpt-oss, join every function description as text. Mark `reasoning_content` separately
/// from `thinking` to show which key reached the template.
const JOINS: &str = "\
{%- for tool in tools %}{{ '// ' + tool.function.description + '\\n' }}{{ 'type ' + tool.function.name + '\\n' }}{% endfor %}\
{%- for message in messages %}{{ '<' + message.role + '>' }}\
{%- if message.thinking %}{%- if '<|channel|>' in message.thinking %}{{ raise_exception('a thought holds a channel tag') }}{% endif %}{{ '[thinking ' + message.thinking + ']' }}{% endif %}\
{%- if message.reasoning_content %}{{ '[reasoning_content ' + message.reasoning_content + ']' }}{% endif %}\
{%- if message.content %}{{ '[content]' }}{% endif %}\
{%- if message.tool_calls %}{% for call in message.tool_calls %}{{ '[call ' + call.function.name + ']' }}{% endfor %}{% endif %}\
{{- '\\n' }}{% endfor %}";

const DUMPS: &str = "\
{%- for tool in tools %}{{ tool.function | tojson }}{{ '\\n' }}{% endfor %}\
{%- for message in messages %}{{ '<' + message.role + '>' }}{{ '\\n' }}{% endfor %}";

const THOUGHT: &str = "<|channel|>analysis<|message|>THOUGHT-ONE<|end|><|start|>assistant";
const CALL: &str = "<|channel|>commentary to=functions.brave_web_search <|constrain|>json<|message|>{\"query\": \"usage\"}<|call|>";

fn turn(text: &str) -> Turn {
    Turn {
        output_ids: token_ids(&[text]).into_iter().next().unwrap_or_default(),
        prompt_tokens: 7,
        end: End::Finish("stop"),
    }
}

/// The prompt the template rendered at `at`, in order; empty where it rendered none there.
fn prompt(served: &Served, at: usize) -> &str {
    served.prompts.get(at).map_or("", String::as_str)
}

/// The gpt-oss template needs the empty default because joining a missing description would fail.
#[tokio::test]
async fn a_tool_declared_with_no_description_renders_with_an_empty_one() {
    let schema = json!({"type": "object", "properties": {"text": {"type": "string"}}});
    let rows: [(&str, Value, &str); 4] = [
        (
            "a function",
            json!({"type": "function", "name": "echo", "parameters": schema.clone()}),
            "// \ntype echo\n",
        ),
        (
            "a custom tool",
            json!({"type": "custom", "name": "exec_command"}),
            "// \ntype exec_command\n",
        ),
        (
            "a described function",
            json!({"type": "function", "name": "say", "description": "Says it.", "parameters": schema}),
            "// Says it.\ntype say\n",
        ),
        (
            "a described custom tool",
            json!({"type": "custom", "name": "patch", "description": "Patches."}),
            "// Patches.\ntype patch\n",
        ),
    ];
    for stream in [false, true] {
        for (name, tool, line) in &rows {
            let tools = [tool.clone()];
            let setup = Setup {
                template: Some(JOINS),
                tools: &tools,
                ..Setup::default()
            };
            let served = serve_request(&[turn(ANSWER)], stream, json!("Hello"), &setup).await;
            assert_eq!(
                served.response["status"], "completed",
                "{name}, stream {stream}"
            );
            let first = prompt(&served, 0);
            assert!(first.contains(line), "{name}, stream {stream}: {first}");
        }
    }
}

#[tokio::test]
async fn the_members_of_a_namespace_with_no_description_render_with_an_empty_one() {
    let tools = [json!({
        "type": "namespace", "name": "shell", "description": "Shell tools.",
        "tools": [
            {"type": "function", "name": "run", "parameters": {"type": "object", "properties": {}}},
            {"type": "custom", "name": "patch"},
        ],
    })];
    let setup = Setup {
        template: Some(JOINS),
        tools: &tools,
        ..Setup::default()
    };
    let served = serve_request(&[turn(ANSWER)], false, json!("Hello"), &setup).await;
    let first = prompt(&served, 0);
    for line in ["// \ntype shell.run\n", "// \ntype shell.patch\n"] {
        assert!(first.contains(line), "{first}");
    }
}

#[tokio::test]
async fn another_models_tool_keeps_no_description() {
    let tools = [json!({"type": "custom", "name": "exec_command"})];
    let setup = Setup {
        model: "another-model",
        template: Some(DUMPS),
        tools: &tools,
    };
    let served = serve_request(&[turn("Plain text.")], false, json!("Hello"), &setup).await;
    let first = prompt(&served, 0);
    let declared = first
        .lines()
        .find(|line| line.contains("exec_command"))
        .unwrap_or_default();
    assert!(!declared.is_empty(), "{first}");
    assert!(
        !declared.contains("\"description\": \"\"") && !declared.contains("\"description\":\"\""),
        "{declared}"
    );
}

/// The gpt-oss loop replays the thought with the call but must keep replay out of stored input.
#[tokio::test]
async fn the_thought_of_a_turn_reaches_the_next_prompt_beside_its_call() {
    let turns = [turn(&format!("{THOUGHT}{CALL}")), turn(ANSWER)];
    for stream in [false, true] {
        let setup = family();
        let served = serve_request(&turns, stream, json!("Hello"), &setup).await;
        assert_eq!(
            (served.generations, served.tool_calls),
            (2, 1),
            "stream {stream}"
        );
        let next = served.prompts.last().map_or("", String::as_str);
        assert!(
            next.contains("<assistant>[thinking THOUGHT-ONE][call ") && next.contains("]\n<tool>"),
            "stream {stream}: {next}"
        );
        assert!(
            !next.contains("[reasoning_content"),
            "stream {stream}: {next}"
        );
        let shown = served.response.to_string().matches("THOUGHT-ONE").count();
        let stored = served.stored.to_string().matches("THOUGHT-ONE").count();
        assert_eq!(stored, shown, "stream {stream}");
        let input = served.stored_input.to_string();
        assert!(
            input.contains("Hello") && !input.contains("THOUGHT-ONE"),
            "stream {stream}: {input}"
        );
    }
}

#[tokio::test]
async fn a_client_sent_thought_reaches_the_prompt_beside_its_call() {
    let input = json!([
        {"type": "message", "role": "user", "content": "Hello"},
        {"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": "CLIENT-THOUGHT"}]},
        {"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "call_1", "output": "found"},
    ]);
    let tools = [json!({
        "type": "function", "name": "lookup", "description": "Looks up.",
        "parameters": {"type": "object", "properties": {}},
    })];
    let setup = Setup {
        template: Some(JOINS),
        tools: &tools,
        ..Setup::default()
    };
    let served = serve_request(&[turn(ANSWER)], false, input, &setup).await;
    let first = prompt(&served, 0);
    assert!(
        first.contains("<assistant>[thinking CLIENT-THOUGHT][call lookup]\n<tool>"),
        "{first}"
    );
    assert!(!first.contains("[reasoning_content"), "{first}");
}

fn history(model: &str, turn: Value, calls: usize) -> Value {
    let ids: Vec<String> = (1..=calls).map(|n| format!("call_{n}")).collect();
    let mut assistant = turn;
    assistant["role"] = json!("assistant");
    assistant["tool_calls"] = ids
        .iter()
        .map(|id| json!({"id": id, "type": "function", "function": {"name": "lookup", "arguments": "{}"}}))
        .collect();
    let mut messages = vec![json!({"role": "user", "content": "Hello"}), assistant];
    messages.extend(
        ids.iter()
            .map(|id| json!({"role": "tool", "tool_call_id": id, "content": "found"})),
    );
    json!({
        "model": model, "messages": messages,
        "tools": [{"type": "function", "function": {
            "name": "lookup", "description": "Looks up.",
            "parameters": {"type": "object", "properties": {}},
        }}],
    })
}

fn family() -> Setup<'static> {
    Setup {
        template: Some(JOINS),
        ..Setup::default()
    }
}

#[tokio::test]
async fn a_function_with_no_description_renders_through_the_chat_route() {
    let setup = family();
    let body = json!({
        "model": setup.model,
        "messages": [{"role": "user", "content": "Hello"}],
        "tools": [{"type": "function", "function": {
            "name": "echo", "parameters": {"type": "object", "properties": {}},
        }}],
    });
    let chat = serve_chat(&[turn(ANSWER)], body, &setup).await;
    assert_eq!(chat.status, StatusCode::OK, "{}", chat.body);
    let first = chat.prompts.first().map_or("", String::as_str);
    assert!(first.contains("// \ntype echo\n"), "{first}");
}

#[tokio::test]
async fn a_client_sent_chat_turn_keeps_its_thought_beside_its_calls() {
    let setup = family();
    let body = history(
        setup.model,
        json!({"reasoning_content": "CLIENT-THOUGHT"}),
        2,
    );
    let chat = serve_chat(&[turn(ANSWER)], body, &setup).await;
    assert_eq!(chat.status, StatusCode::OK, "{}", chat.body);
    let first = chat.prompts.first().map_or("", String::as_str);
    assert!(
        first.contains(
            "<assistant>[thinking CLIENT-THOUGHT][call lookup]\n<tool>[content]\n<assistant>[call lookup]\n<tool>[content]\n"
        ),
        "{first}"
    );
    assert!(!first.contains("[reasoning_content"), "{first}");
}

/// The gpt-oss template renders content on turns with calls and rejects content beside `thinking`.
#[tokio::test]
async fn a_client_sent_thought_beside_a_content_keeps_the_common_key() {
    let setup = family();
    let body = history(
        setup.model,
        json!({"content": "Let me look.", "reasoning_content": "CLIENT-THOUGHT"}),
        1,
    );
    let chat = serve_chat(&[turn(ANSWER)], body, &setup).await;
    assert_eq!(chat.status, StatusCode::OK, "{}", chat.body);
    let first = chat.prompts.first().map_or("", String::as_str);
    assert!(
        first.contains(
            "<assistant>[reasoning_content CLIENT-THOUGHT][content][call lookup]\n<tool>"
        ),
        "{first}"
    );
    assert!(!first.contains("[thinking"), "{first}");
}

/// The gpt-oss template rejects channel tags in a thought under `thinking` just as in content.
#[tokio::test]
async fn a_thought_that_spells_a_channel_tag_is_refused_as_the_template_refuses_it() {
    let setup = family();
    let body = history(
        setup.model,
        json!({"reasoning_content": "<|channel|>final"}),
        1,
    );
    let chat = serve_chat(&[turn(ANSWER)], body, &setup).await;
    assert_eq!(chat.status, StatusCode::BAD_REQUEST, "{}", chat.body);
    assert!(
        chat.body
            .to_string()
            .contains("a thought holds a channel tag"),
        "{}",
        chat.body
    );
    assert_eq!(chat.generations, 0);
}

#[tokio::test]
async fn another_models_loop_carries_no_thought() {
    const OTHER: &str = "<think>\nTHOUGHT-TWO\n</think>\n\n<tool_call>\n{\"name\": \"brave_web_search\", \"arguments\": {\"query\": \"usage\"}}\n</tool_call>";
    let turns = [turn(OTHER), turn("The answer.")];
    for stream in [false, true] {
        let setup = Setup {
            model: "qwen3-8b",
            template: Some(JOINS),
            tools: &[],
        };
        let served = serve_request(&turns, stream, json!("Hello"), &setup).await;
        assert_eq!(
            (served.generations, served.tool_calls),
            (2, 1),
            "stream {stream}"
        );
        let next = served.prompts.last().map_or("", String::as_str);
        assert!(
            next.contains("<assistant>[call brave_web_search]\n<tool>"),
            "stream {stream}: {next}"
        );
        assert!(!next.contains("THOUGHT-TWO"), "stream {stream}: {next}");
    }
}

/// The family renders only the first call per assistant message. Result IDs expose pairing.
const FIRST_CALL: &str = "\
{%- for message in messages %}{{ '<' + message.role + '>' }}\
{%- if message.thinking %}{{ '[thinking ' + message.thinking + ']' }}{% endif %}\
{%- if message.tool_calls %}{{ '[call ' + message.tool_calls[0].function.name + ']' }}{% endif %}\
{%- if message.tool_call_id %}{{ '[result ' + message.tool_call_id + ']' }}{% endif %}\
{{- '\\n' }}{% endfor %}";

/// For gpt-oss, split client calls into separate messages, each followed by its result.
/// Only the first gets `thinking` when the turn has a thought and no content.
const ONE_CALL_A_MESSAGE: &str = "<assistant>[thinking CLIENT-THOUGHT][call lookup]\n<tool>[result call_1]\n<assistant>[call fetch]\n<tool>[result call_2]\n";

fn two_calls(model: &str) -> Value {
    let call = |id: &str, name: &str| json!({"id": id, "type": "function", "function": {"name": name, "arguments": "{}"}});
    let tool = |name: &str| {
        json!({"type": "function", "function": {
            "name": name, "description": "Reads.",
            "parameters": {"type": "object", "properties": {}},
        }})
    };
    json!({
        "model": model,
        "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "reasoning_content": "CLIENT-THOUGHT",
             "tool_calls": [call("call_1", "lookup"), call("call_2", "fetch")]},
            {"role": "tool", "tool_call_id": "call_1", "content": "found"},
            {"role": "tool", "tool_call_id": "call_2", "content": "fetched"},
        ],
        "tools": [tool("lookup"), tool("fetch")],
    })
}

#[tokio::test]
async fn every_call_of_a_client_sent_turn_reaches_the_prompt_before_its_result() {
    let setup = Setup {
        template: Some(FIRST_CALL),
        ..Setup::default()
    };
    let chat = serve_chat(&[turn(ANSWER)], two_calls(setup.model), &setup).await;
    assert_eq!(chat.status, StatusCode::OK, "{}", chat.body);
    let first = chat.prompts.first().map_or("", String::as_str);
    assert!(first.contains(ONE_CALL_A_MESSAGE), "THE PROMPT: {first:?}");
}

#[tokio::test]
async fn every_call_of_a_client_sent_responses_turn_reaches_the_prompt_before_its_output() {
    let input = json!([
        {"type": "message", "role": "user", "content": "Hello"},
        {"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": "CLIENT-THOUGHT"}]},
        {"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": "{}"},
        {"type": "function_call", "call_id": "call_2", "name": "fetch", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "call_1", "output": "found"},
        {"type": "function_call_output", "call_id": "call_2", "output": "fetched"},
    ]);
    let tools = ["lookup", "fetch"].map(|name| {
        json!({
            "type": "function", "name": name, "description": "Reads.",
            "parameters": {"type": "object", "properties": {}},
        })
    });
    for stream in [false, true] {
        let setup = Setup {
            template: Some(FIRST_CALL),
            tools: &tools,
            ..Setup::default()
        };
        let served = serve_request(&[turn(ANSWER)], stream, input.clone(), &setup).await;
        let first = prompt(&served, 0);
        assert!(
            first.contains(ONE_CALL_A_MESSAGE),
            "stream {stream}, THE PROMPT: {first:?}"
        );
    }
}

#[tokio::test]
async fn another_models_turn_keeps_every_call_in_one_message() {
    let setup = Setup {
        model: "qwen3-8b",
        template: Some(JOINS),
        tools: &[],
    };
    let chat = serve_chat(&[turn("The answer.")], two_calls(setup.model), &setup).await;
    assert_eq!(chat.status, StatusCode::OK, "{}", chat.body);
    let first = chat.prompts.first().map_or("", String::as_str);
    assert!(
        first.contains(
            "<assistant>[reasoning_content CLIENT-THOUGHT][call lookup][call fetch]\n<tool>[content]\n<tool>[content]\n"
        ),
        "THE PROMPT: {first:?}"
    );
}

fn two_calls_messages(model: &str) -> Value {
    let call =
        |id: &str, name: &str| json!({"type": "tool_use", "id": id, "name": name, "input": {}});
    let result =
        |id: &str, text: &str| json!({"type": "tool_result", "tool_use_id": id, "content": text});
    let tool = |name: &str| {
        json!({"name": name, "description": "Reads.",
               "input_schema": {"type": "object", "properties": {}}})
    };
    json!({
        "model": model,
        "max_tokens": 64,
        "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "CLIENT-THOUGHT", "signature": ""},
                call("call_1", "lookup"),
                call("call_2", "fetch"),
            ]},
            {"role": "user", "content": [result("call_1", "found"), result("call_2", "fetched")]},
        ],
        "tools": [tool("lookup"), tool("fetch")],
    })
}

#[tokio::test]
async fn every_call_of_a_client_sent_messages_turn_reaches_the_prompt_before_its_result() {
    let setup = Setup {
        template: Some(FIRST_CALL),
        ..Setup::default()
    };
    let body = two_calls_messages(setup.model);
    let served = serve_messages(&[turn(ANSWER)], body, &setup).await;
    assert_eq!(served.status, StatusCode::OK, "{}", served.body);
    let first = served.prompts.first().map_or("", String::as_str);
    assert!(first.contains(ONE_CALL_A_MESSAGE), "{first:?}");
}

#[tokio::test]
async fn a_tool_with_no_description_renders_through_the_messages_route() {
    let setup = family();
    let body = json!({
        "model": setup.model,
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "Hello"}],
        "tools": [{"name": "echo", "input_schema": {"type": "object", "properties": {}}}],
    });
    let served = serve_messages(&[turn(ANSWER)], body, &setup).await;
    assert_eq!(served.status, StatusCode::OK, "{}", served.body);
    let first = served.prompts.first().map_or("", String::as_str);
    assert!(first.contains("// \ntype echo\n"), "{first}");
}

#[tokio::test]
async fn the_count_route_counts_a_tool_with_no_description_as_the_messages_route_renders_it() {
    let setup = family();
    let body = json!({
        "model": setup.model,
        "messages": [{"role": "user", "content": "Hello"}],
        "tools": [{"name": "echo", "input_schema": {"type": "object", "properties": {}}}],
    });
    let counted = count_messages(body, &setup).await;
    assert_eq!(counted.status, StatusCode::OK, "{}", counted.body);
    let first = counted.prompts.first().map_or("", String::as_str);
    assert!(first.contains("// \ntype echo\n"), "{first}");
}

#[tokio::test]
async fn the_count_route_counts_a_turn_of_several_calls_as_the_messages_route_renders_it() {
    let setup = Setup {
        template: Some(FIRST_CALL),
        ..Setup::default()
    };
    let mut body = two_calls_messages(setup.model);
    body.as_object_mut()
        .expect("a Messages body")
        .remove("max_tokens");
    let counted = count_messages(body, &setup).await;
    assert_eq!(counted.status, StatusCode::OK, "{}", counted.body);
    let first = counted.prompts.first().map_or("", String::as_str);
    assert!(first.contains(ONE_CALL_A_MESSAGE), "THE PROMPT: {first:?}");
}

#[tokio::test]
async fn another_models_messages_turn_keeps_every_call_in_one_message() {
    let setup = Setup {
        model: "qwen3-8b",
        template: Some(JOINS),
        tools: &[],
    };
    let body = two_calls_messages(setup.model);
    let served = serve_messages(&[turn("The answer.")], body, &setup).await;
    assert_eq!(served.status, StatusCode::OK, "{}", served.body);
    let first = served.prompts.first().map_or("", String::as_str);
    assert!(
        first.contains(
            "<assistant>[reasoning_content CLIENT-THOUGHT][call lookup][call fetch]\n<tool>[content]\n<tool>[content]\n"
        ),
        "{first:?}"
    );
}

#[test]
fn the_public_render_functions_read_the_table_of_the_models_name() {
    let tokenizer = MockTokenizer::new()
        .with_chat_template(FIRST_CALL)
        .expect("chat template");
    let one_message = "<assistant>[call lookup]\n<tool>[result call_1]\n<tool>[result call_2]\n";
    for (model, expected) in [
        ("openai/gpt-oss-20b", ONE_CALL_A_MESSAGE),
        ("Qwen/Qwen3-8B", one_message),
    ] {
        let chat: ChatCompletionRequest =
            serde_json::from_value(two_calls(model)).expect("chat request");
        let rendered = process_chat_messages(&chat, &tokenizer, None).expect("chat render");
        assert!(
            rendered.text.contains(expected),
            "{model}, CHAT: {:?}",
            rendered.text
        );
        let messages: CreateMessageRequest =
            serde_json::from_value(two_calls_messages(model)).expect("Messages request");
        let tools = messages.chat_tools();
        let (rendered, _) = process_messages_with_encoding(&messages, &tokenizer, Some(&*tools))
            .expect("Messages render");
        assert!(
            rendered.text.contains(expected),
            "{model}, MESSAGES: {:?}",
            rendered.text
        );
    }
}

#[test]
fn the_public_messages_render_hands_a_tool_with_no_description_the_empty_one() {
    let tokenizer = MockTokenizer::new()
        .with_chat_template(JOINS)
        .expect("chat template");
    let messages: CreateMessageRequest = serde_json::from_value(json!({
        "model": "openai/gpt-oss-20b",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "Hello"}],
        "tools": [{"name": "echo", "input_schema": {"type": "object", "properties": {}}}],
    }))
    .expect("Messages request");
    let tools = messages.chat_tools();
    let (rendered, _) = process_messages_with_encoding(&messages, &tokenizer, Some(&*tools))
        .expect("Messages render");
    assert!(
        rendered.text.contains("// \ntype echo\n"),
        "{:?}",
        rendered.text
    );
}

#[test]
fn another_models_whole_prompt_reads_as_before_on_both_routes() {
    let tokenizer = MockTokenizer::new()
        .with_chat_template(FIRST_CALL)
        .expect("chat template");
    let model = "Qwen/Qwen3-8B";
    let chat: ChatCompletionRequest =
        serde_json::from_value(two_calls(model)).expect("chat request");
    let chat = process_chat_messages(&chat, &tokenizer, None).expect("chat render");
    let messages: CreateMessageRequest =
        serde_json::from_value(two_calls_messages(model)).expect("Messages request");
    let tools = messages.chat_tools();
    let (messages, _) = process_messages_with_encoding(&messages, &tokenizer, Some(&*tools))
        .expect("Messages render");
    assert_eq!(
        (chat.text.as_str(), messages.text.as_str()),
        (OTHER_MODEL_PROMPT, OTHER_MODEL_PROMPT)
    );
}

/// Both renderers must preserve this other model's prompt byte for byte.
const OTHER_MODEL_PROMPT: &str =
    "<user>\n<assistant>[call lookup]\n<tool>[result call_1]\n<tool>[result call_2]\n";

/// Only client history supplies multi-call turns here. Generation stops at the first call.
#[tokio::test]
async fn a_loop_turn_ends_at_its_first_call() {
    let both = format!("{THOUGHT}{CALL}<|start|>assistant{CALL}");
    for stream in [false, true] {
        let served = serve_request(
            &[turn(&both), turn(ANSWER)],
            stream,
            json!("Hello"),
            &family(),
        )
        .await;
        assert_eq!(
            (served.generations, served.tool_calls),
            (2, 1),
            "stream {stream}"
        );
        let next = served.prompts.last().map_or("", String::as_str);
        assert!(
            next.contains("<assistant>[thinking THOUGHT-ONE][call brave_web_search]\n<tool>")
                && next.matches("[call ").count() == 1,
            "stream {stream}, THE PROMPT: {next:?}"
        );
    }
}

fn hello(model: &str, ignore_eos: bool) -> Value {
    json!({
        "model": model,
        "messages": [{"role": "user", "content": "Hello"}],
        "ignore_eos": ignore_eos,
    })
}

/// Match the family's table order using the scripted tokenizer's IDs.
fn stops_of_the_format() -> Vec<u32> {
    token_ids(&["<|call|><|return|>"]).concat()
}

/// Use the served tokenizer's format stop IDs so a call ends regardless of checkpoint EOS IDs.
#[tokio::test]
async fn a_request_of_the_family_sends_the_worker_the_stop_ids_of_its_format() {
    let stops = [stops_of_the_format()];
    let setup = Setup::default();
    let chat = serve_chat(&[turn(ANSWER)], hello(setup.model, false), &setup).await;
    assert_eq!(chat.status, StatusCode::OK, "{}", chat.body);
    assert_eq!(chat.stop_token_ids, stops, "the chat route");
    for stream in [false, true] {
        let served = serve_request(&[turn(ANSWER)], stream, json!("Hello"), &setup).await;
        assert_eq!(
            served.stop_token_ids, stops,
            "the Responses route, stream {stream}"
        );
    }
}

/// `ignore_eos` asks the engine to continue past EOS, so omit the format's stop IDs.
#[tokio::test]
async fn a_request_of_the_family_under_ignore_eos_sends_no_stop_id() {
    let setup = Setup::default();
    let chat = serve_chat(&[turn(ANSWER)], hello(setup.model, true), &setup).await;
    assert_eq!(chat.status, StatusCode::OK, "{}", chat.body);
    assert_eq!(chat.stop_token_ids, [Vec::<u32>::new()]);
}

/// Only the gpt-oss table names engine stop tokens.
#[tokio::test]
async fn another_models_request_sends_no_stop_id() {
    let setup = Setup {
        model: "qwen3-8b",
        template: Some(JOINS),
        tools: &[],
    };
    let turns = [turn("The answer.")];
    let chat = serve_chat(&turns, hello(setup.model, false), &setup).await;
    assert_eq!(chat.status, StatusCode::OK, "{}", chat.body);
    assert_eq!(chat.stop_token_ids, [Vec::<u32>::new()]);
    let served = serve_request(&turns, false, json!("Hello"), &setup).await;
    assert_eq!(
        served.stop_token_ids,
        [Vec::<u32>::new()],
        "the Responses route"
    );
}
