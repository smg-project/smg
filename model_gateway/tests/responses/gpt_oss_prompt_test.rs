//! What the chat template of the gpt-oss family is handed through the Responses route and
//! the chat route: a tool the client declared with no description, and the thought of a turn
//! that called a tool.

use axum::http::StatusCode;
use llm_tokenizer::MockTokenizer;
use openai_protocol::{chat::ChatCompletionRequest, messages::CreateMessageRequest};
use serde_json::{json, Value};
use smg::routers::grpc::utils::{process_chat_messages, process_messages_with_encoding};

use super::gpt_oss_loop_harness::{
    count_messages, serve_chat, serve_messages, serve_request, token_ids, End, Served, Setup, Turn,
    ANSWER,
};

/// A template that reads what the family's own reads, in its manner: it joins the description
/// of every declared tool to a text, and takes the thought of an assistant message from the
/// key `thinking`. It marks a thought that stands under the key every template is handed, so a
/// case can tell under which key the thought stood. Under its own key it refuses a thought
/// that spells a channel tag, as the family's does.
const JOINS: &str = "\
{%- for tool in tools %}{{ '// ' + tool.function.description + '\\n' }}{{ 'type ' + tool.function.name + '\\n' }}{% endfor %}\
{%- for message in messages %}{{ '<' + message.role + '>' }}\
{%- if message.thinking %}{%- if '<|channel|>' in message.thinking %}{{ raise_exception('a thought holds a channel tag') }}{% endif %}{{ '[thinking ' + message.thinking + ']' }}{% endif %}\
{%- if message.reasoning_content %}{{ '[reasoning_content ' + message.reasoning_content + ']' }}{% endif %}\
{%- if message.content %}{{ '[content]' }}{% endif %}\
{%- if message.tool_calls %}{% for call in message.tool_calls %}{{ '[call ' + call.function.name + ']' }}{% endfor %}{% endif %}\
{{- '\\n' }}{% endfor %}";

/// A template that writes every declared tool as JSON, as the template of another model does.
const DUMPS: &str = "\
{%- for tool in tools %}{{ tool.function | tojson }}{{ '\\n' }}{% endfor %}\
{%- for message in messages %}{{ '<' + message.role + '>' }}{{ '\\n' }}{% endfor %}";

/// A thought, up to the next message of the turn.
const THOUGHT: &str = "<|channel|>analysis<|message|>THOUGHT-ONE<|end|><|start|>assistant";
/// A call to the mock tool server's search tool, whole.
const CALL: &str = "<|channel|>commentary to=functions.brave_web_search <|constrain|>json<|message|>{\"query\": \"usage\"}<|call|>";

/// A generation that writes `text` and ends by itself.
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

/// A tool declared with no description reaches the family's template with an empty one. The
/// template joins the description of every tool to a text and renders no tool that holds
/// none, so the request would fail where the family's own builder served it. Every kind of
/// tool the route hands the model as a function is read so, and a description the client gave
/// stays as given.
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

/// The members of a namespace are handed the model as functions too.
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

/// Another model's tools reach its template as declared: the family's table alone says its
/// template needs a description, so a template that writes a tool as JSON is handed no
/// description the client did not give.
#[tokio::test]
async fn another_models_tool_keeps_no_description() {
    let tools = [json!({"type": "custom", "name": "exec_command"})];
    let setup = Setup {
        model: "another-model",
        template: Some(DUMPS),
        tools: &tools,
        parser: None,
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

/// The thought of a turn that called a tool reaches the next prompt in the message of its
/// call, under the key the family's template reads, in the plain loop and in the streamed
/// one: the model reads what it thought when it reads the tool's result. The response and the
/// stored object hold that thought alike and the stored input is the request's own: the
/// item that carries it to the next request is not stored. The family's table reads the
/// model whichever parser the request chooses.
#[tokio::test]
async fn the_thought_of_a_turn_reaches_the_next_prompt_beside_its_call() {
    let turns = [turn(&format!("{THOUGHT}{CALL}")), turn(ANSWER)];
    let rows = [
        (None, false),
        (None, true),
        (Some("legacy"), false),
        (Some("symphony"), false),
        (Some("symphony"), true),
    ];
    for (parser, stream) in rows {
        let setup = Setup { parser, ..family() };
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

/// A history the client sends holds the thought of a turn the same way: a reasoning item ahead
/// of a call reaches the family's template in the message of that call, under the key the
/// template reads.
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

/// A chat request of the family whose history holds one assistant turn that called `lookup`
/// `calls` times, and the results of those calls. `turn` holds what else the turn carries: a
/// thought, a content.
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

/// The setup of the family's model under the template that reads as its own does.
fn family() -> Setup<'static> {
    Setup {
        template: Some(JOINS),
        ..Setup::default()
    }
}

/// The chat route hands the family's template a function declared with no description the
/// same way: one road prepares the tools of both routes.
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

/// A history the client sends through the chat route holds the thought of a turn the same
/// way: the thought of an assistant message with calls reaches the family's template under
/// the key the template reads, in the message of the turn's first call; every call of the
/// turn is a message of its own, followed by its result.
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

/// Beside a content the thought of a client-sent turn stays under the key every template is
/// handed: the family's template refuses a content beside its own key, and renders the
/// content of a turn with calls itself.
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

/// A client-sent thought that spells a channel tag meets the refusal of the family's
/// template under the template's key, as a content that spells one does: the route answers
/// the template's words as a bad request and asks the worker for nothing.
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

/// The loop of another model carries its calls alone, as before: the legacy parsers read no
/// table and the model's own table names no key for the thought of a turn with calls. The
/// next prompt holds the call and its result and no thought, whichever parser the request
/// chooses. The streamed loop under the legacy parsers is no row: they read no call from the
/// scripted stream, so that pair holds no next prompt.
#[tokio::test]
async fn another_models_loop_carries_no_thought() {
    const OTHER: &str = "<think>\nTHOUGHT-TWO\n</think>\n\n<tool_call>\n{\"name\": \"brave_web_search\", \"arguments\": {\"query\": \"usage\"}}\n</tool_call>";
    let turns = [turn(OTHER), turn("The answer.")];
    let rows = [
        (None, false),
        (None, true),
        (Some("legacy"), false),
        (Some("symphony"), false),
        (Some("symphony"), true),
    ];
    for (parser, stream) in rows {
        let setup = Setup {
            model: "qwen3-8b",
            template: Some(JOINS),
            tools: &[],
            parser,
        };
        let served = serve_request(&turns, stream, json!("Hello"), &setup).await;
        assert_eq!(
            (served.generations, served.tool_calls),
            (2, 1),
            "{parser:?}, stream {stream}"
        );
        let next = served.prompts.last().map_or("", String::as_str);
        assert!(
            next.contains("<assistant>[call brave_web_search]\n<tool>"),
            "{parser:?}, stream {stream}: {next}"
        );
        assert!(
            !next.contains("THOUGHT-TWO"),
            "{parser:?}, stream {stream}: {next}"
        );
    }
}

/// A template that takes the calls of a message as the family's own does: it writes the first
/// call of an assistant message alone. It writes with a tool result the id of the call it
/// answers, so a case can tell which call a result follows.
const FIRST_CALL: &str = "\
{%- for message in messages %}{{ '<' + message.role + '>' }}\
{%- if message.thinking %}{{ '[thinking ' + message.thinking + ']' }}{% endif %}\
{%- if message.tool_calls %}{{ '[call ' + message.tool_calls[0].function.name + ']' }}{% endif %}\
{%- if message.tool_call_id %}{{ '[result ' + message.tool_call_id + ']' }}{% endif %}\
{{- '\\n' }}{% endfor %}";

/// What the family's template is handed of a turn that holds a thought and two calls, `lookup`
/// then `fetch`, with both results behind them: one message a call, each followed by its own
/// result, the thought in the first.
const ONE_CALL_A_MESSAGE: &str = "<assistant>[thinking CLIENT-THOUGHT][call lookup]\n<tool>[result call_1]\n<assistant>[call fetch]\n<tool>[result call_2]\n";

/// A chat request whose history holds one assistant turn with a thought and two calls,
/// `lookup` then `fetch`, and then both results.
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

/// Every call of a client-sent turn reaches the prompt, each followed by its own result: the
/// family's template writes the first call of a message alone, so the chat route hands it the
/// turn as one message a call, whichever parser the request chooses.
#[tokio::test]
async fn every_call_of_a_client_sent_turn_reaches_the_prompt_before_its_result() {
    for parser in [None, Some("legacy"), Some("symphony")] {
        let setup = Setup {
            template: Some(FIRST_CALL),
            parser,
            ..Setup::default()
        };
        let chat = serve_chat(&[turn(ANSWER)], two_calls(setup.model), &setup).await;
        assert_eq!(chat.status, StatusCode::OK, "{parser:?}: {}", chat.body);
        let first = chat.prompts.first().map_or("", String::as_str);
        assert!(
            first.contains(ONE_CALL_A_MESSAGE),
            "{parser:?}, THE PROMPT: {first:?}"
        );
    }
}

/// The Responses route hands such a turn the same way, plain and streamed: two calls the
/// client sends side by side and then their outputs reach the family's template as one
/// message a call, each followed by its own output.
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

/// A turn of several calls reaches the template of another model as one message, as before:
/// the model's own table does not say its template writes the first call alone, and the
/// legacy parsers read no table. The thought stays under the key every template is handed,
/// whichever parser the request chooses.
#[tokio::test]
async fn another_models_turn_keeps_every_call_in_one_message() {
    for parser in [None, Some("legacy"), Some("symphony")] {
        let setup = Setup {
            model: "qwen3-8b",
            template: Some(JOINS),
            tools: &[],
            parser,
        };
        let chat = serve_chat(&[turn("The answer.")], two_calls(setup.model), &setup).await;
        assert_eq!(chat.status, StatusCode::OK, "{parser:?}: {}", chat.body);
        let first = chat.prompts.first().map_or("", String::as_str);
        assert!(
            first.contains(
                "<assistant>[reasoning_content CLIENT-THOUGHT][call lookup][call fetch]\n<tool>[content]\n<tool>[content]\n"
            ),
            "{parser:?}, THE PROMPT: {first:?}"
        );
    }
}

/// A Messages request whose history holds one assistant turn with a thought and two calls,
/// `lookup` then `fetch`, and then both results in one user turn.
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

/// The Messages route hands such a turn as the chat route does: every call a message of its
/// own, followed by its own result, the thought under the key the family's template reads,
/// whichever parser the request chooses.
#[tokio::test]
async fn every_call_of_a_client_sent_messages_turn_reaches_the_prompt_before_its_result() {
    for parser in [None, Some("legacy"), Some("symphony")] {
        let setup = Setup {
            template: Some(FIRST_CALL),
            parser,
            ..Setup::default()
        };
        let body = two_calls_messages(setup.model);
        let served = serve_messages(&[turn(ANSWER)], body, &setup).await;
        assert_eq!(served.status, StatusCode::OK, "{parser:?}: {}", served.body);
        let first = served.prompts.first().map_or("", String::as_str);
        assert!(
            first.contains(ONE_CALL_A_MESSAGE),
            "{parser:?}, THE PROMPT: {first:?}"
        );
    }
}

/// The Messages route hands the family's template a tool declared with no description with
/// the empty one, as the chat route does.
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

/// The count route of the Messages route counts the prompt that route renders: a tool
/// declared with no description is counted with the empty one.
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

/// The count route of the Messages route counts a client-sent turn of several calls as that
/// route renders it: every call a message of its own, followed by its own result.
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

/// A turn of several calls reaches another model's template through the Messages route as
/// one message, as before, the thought under the key every template is handed, whichever
/// parser the request chooses.
#[tokio::test]
async fn another_models_messages_turn_keeps_every_call_in_one_message() {
    for parser in [None, Some("legacy"), Some("symphony")] {
        let setup = Setup {
            model: "qwen3-8b",
            template: Some(JOINS),
            tools: &[],
            parser,
        };
        let body = two_calls_messages(setup.model);
        let served = serve_messages(&[turn("The answer.")], body, &setup).await;
        assert_eq!(served.status, StatusCode::OK, "{parser:?}: {}", served.body);
        let first = served.prompts.first().map_or("", String::as_str);
        assert!(
            first.contains(
                "<assistant>[reasoning_content CLIENT-THOUGHT][call lookup][call fetch]\n<tool>[content]\n<tool>[content]\n"
            ),
            "{parser:?}, THE PROMPT: {first:?}"
        );
    }
}

/// A caller outside the pipeline (the bindings) renders the same turns through the public
/// render functions of both routes: the table that reads the model's name says how, so the
/// family gets one message a call and the thought under its key, and another model every
/// call in one message, as before.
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

/// A caller outside the pipeline renders a tool declared with no description through the
/// public render function of the Messages route as that route does: the table of the
/// model's name hands the family's template the empty description.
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

/// Another model's whole prompt reads byte for byte as before through the public render
/// functions of both routes: the table of the model's name moves the family alone.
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

/// The prompt of [`another_models_whole_prompt_reads_as_before_on_both_routes`] on both
/// routes, as main renders it.
const OTHER_MODEL_PROMPT: &str =
    "<user>\n<assistant>[call lookup]\n<tool>[result call_1]\n<tool>[result call_2]\n";

/// A turn of the family's loop holds one call: a generation ends at the end of its first call,
/// so a second call written behind it is never read, and the next prompt holds the thought
/// beside that one call and its result. A turn of several calls reaches the template from a
/// history the client sends alone.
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

/// A plain chat request of `model`, under `ignore_eos` where asked.
fn hello(model: &str, ignore_eos: bool) -> Value {
    json!({
        "model": model,
        "messages": [{"role": "user", "content": "Hello"}],
        "ignore_eos": ignore_eos,
    })
}

/// The two stop tokens of the family's format as ids of the scripted vocabulary, in the
/// order its table names them.
fn stops_of_the_format() -> Vec<u32> {
    token_ids(&["<|call|><|return|>"]).concat()
}

/// A request of the family carries the two stop tokens of its format to the worker as stop
/// token ids, resolved by the tokenizer the worker serves, so the engine ends a turn at a
/// call whatever end ids the checkpoint's files list. The chat route and the Responses
/// route, plain and streamed, send the same two under every parser choice: the family's
/// table reads its requests under either.
#[tokio::test]
async fn a_request_of_the_family_sends_the_worker_the_stop_ids_of_its_format() {
    let stops = [stops_of_the_format()];
    for parser in [None, Some("legacy"), Some("symphony")] {
        let setup = Setup {
            parser,
            ..Setup::default()
        };
        let chat = serve_chat(&[turn(ANSWER)], hello(setup.model, false), &setup).await;
        assert_eq!(chat.status, StatusCode::OK, "{parser:?}: {}", chat.body);
        assert_eq!(chat.stop_token_ids, stops, "{parser:?}, the chat route");
        for stream in [false, true] {
            let served = serve_request(&[turn(ANSWER)], stream, json!("Hello"), &setup).await;
            assert_eq!(
                served.stop_token_ids, stops,
                "{parser:?}, the Responses route, stream {stream}"
            );
        }
    }
}

/// A request of the family that sets `ignore_eos` asks the engine to run past its end: it
/// carries no stop token id of the format.
#[tokio::test]
async fn a_request_of_the_family_under_ignore_eos_sends_no_stop_id() {
    let setup = Setup::default();
    let chat = serve_chat(&[turn(ANSWER)], hello(setup.model, true), &setup).await;
    assert_eq!(chat.status, StatusCode::OK, "{}", chat.body);
    assert_eq!(chat.stop_token_ids, [Vec::<u32>::new()]);
}

/// Another model's request carries none on either route: no table but the family's names
/// stop tokens for the engine.
#[tokio::test]
async fn another_models_request_sends_no_stop_id() {
    for parser in [None, Some("legacy"), Some("symphony")] {
        let setup = Setup {
            model: "qwen3-8b",
            template: Some(JOINS),
            tools: &[],
            parser,
        };
        let turns = [turn("The answer.")];
        let chat = serve_chat(&turns, hello(setup.model, false), &setup).await;
        assert_eq!(chat.status, StatusCode::OK, "{parser:?}: {}", chat.body);
        assert_eq!(chat.stop_token_ids, [Vec::<u32>::new()], "{parser:?}");
        let served = serve_request(&turns, false, json!("Hello"), &setup).await;
        assert_eq!(
            served.stop_token_ids,
            [Vec::<u32>::new()],
            "{parser:?}, the Responses route"
        );
    }
}
