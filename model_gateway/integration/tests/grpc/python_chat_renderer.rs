#![expect(
    clippy::expect_used,
    clippy::unwrap_used,
    reason = "a failed test fixture or request must fail the test"
)]

#[cfg(unix)]
use std::os::unix::fs::symlink;
use std::{
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::Duration,
};

use axum::{
    body::{to_bytes, Body},
    http::{header::CONTENT_TYPE, Request, StatusCode},
    Router,
};
use openai_protocol::model_card::ModelCard;
use serde_json::{json, Value};
use smg::config::RouterConfigBuilder;
use smg_grpc_client::tokenspeed_scheduler::tokenspeed_proto::GenerateRequest;
use smg_worker::identity::basic::{RuntimeType, WorkerType};
use tokio::{process::Command, time::timeout};
use tower::ServiceExt as _;
use tracing::instrument::WithSubscriber as _;

use crate::common::{
    create_test_context,
    engine_answers::TokenSpeedAnswers,
    grpc_harness::{grpc_router, grpc_router_config, grpc_worker, serve_engine},
    scripted_worker::ScriptedWorker,
    test_app::create_test_app_with_context,
};

const MODEL: &str = "python-chat-renderer-fixture";
const CHAT: &str = "/v1/chat/completions";
const TOKENIZER: &str = r#"{
    "version":"1.0","truncation":null,"padding":null,"added_tokens":[],
    "normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"decoder":null,
    "post_processor":{"type":"TemplateProcessing",
        "single":[{"SpecialToken":{"id":"<bos>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],
        "pair":[{"Sequence":{"id":"A","type_id":0}},{"Sequence":{"id":"B","type_id":1}}],
        "special_tokens":{"<bos>":{"id":"<bos>","ids":[1],"tokens":["<bos>"]}}},
    "model":{"type":"WordLevel","unk_token":"<unk>","vocab":{
        "<unk>":0,"<bos>":1,"hello":2,"world":3,"Paris":4,"sunny":5,"weather":6,
        "hint":7,"generate":8,"closed":9,"first":10,"reused":11,"checkpoint":12,"explicit":13
    }}
}"#;

fn checkpoint(custom: bool) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("tokenizer.json"), TOKENIZER).unwrap();
    fs::write(dir.path().join("config.json"), r#"{"model_type":"gpt2"}"#).unwrap();
    let mut config = json!({"tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "<unk>"});
    if custom {
        config["tokenizer_class"] = json!("FixtureTokenizer");
        config["auto_map"] =
            json!({"AutoTokenizer": [null, "tokenization_fixture.FixtureTokenizer"]});
        for (name, source) in [
            (
                "tokenization_fixture.py",
                include_str!("fixtures/python_chat/tokenization_fixture.py"),
            ),
            (
                "rendering_fixture.py",
                include_str!("fixtures/python_chat/rendering_fixture.py"),
            ),
        ] {
            fs::write(dir.path().join(name), source).unwrap();
        }
    }
    fs::write(dir.path().join("tokenizer_config.json"), config.to_string()).unwrap();
    dir
}

fn gateway_config(source: Option<&Path>) -> RouterConfigBuilder {
    grpc_router_config()
        .regular_mode(vec![])
        .round_robin_policy()
        .maybe_tool_call_parser(Some("qwen3_tagged"))
        .debug_headers(true)
        .trust_remote_code(source.is_some())
        .maybe_tokenizer_path(source.map(|path| path.to_string_lossy().into_owned()))
}

async fn gateway(source: Option<&Path>) -> (Router, Arc<Mutex<Vec<GenerateRequest>>>) {
    gateway_with_config(gateway_config(source), 0).await
}

async fn gateway_with_config(
    config: RouterConfigBuilder,
    output_tokens: u32,
) -> (Router, Arc<Mutex<Vec<GenerateRequest>>>) {
    let requests = Arc::new(Mutex::new(Vec::new()));
    let backend = ScriptedWorker {
        output_tokens,
        finish_reasons: vec!["stop"],
        generation: Default::default(),
        requests: Arc::clone(&requests),
    };
    let port = serve_engine(backend.into_server()).await;
    let context = create_test_context(config.build_unchecked()).await;
    let worker = grpc_worker(
        port,
        WorkerType::Regular,
        RuntimeType::TokenSpeed,
        ModelCard::new(MODEL),
    )
    .build();
    let router = grpc_router(&context, vec![Arc::new(worker)]).await;
    (
        create_test_app_with_context(Arc::from(router), context),
        requests,
    )
}

async fn call(app: &Router, method: &str, path: &str, body: Value) -> (StatusCode, String) {
    let request = Request::builder()
        .method(method)
        .uri(path)
        .header(CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let response = timeout(Duration::from_secs(30), app.clone().oneshot(request))
        .await
        .unwrap()
        .unwrap();
    let status = response.status();
    assert!(!response.headers().contains_key("x-smg-parser"));
    let body = to_bytes(response.into_body(), 1 << 20).await.unwrap();
    (status, String::from_utf8(body.to_vec()).unwrap())
}

async fn register(app: &Router, source: &Path, template: Option<&Path>) -> Value {
    let (status, body) = call(
        app,
        "POST",
        "/v1/tokenizers",
        json!({"name": MODEL, "source": source, "chat_template_path": template}),
    )
    .await;
    assert_eq!(status, StatusCode::ACCEPTED, "{body}");
    let accepted: Value = serde_json::from_str(&body).unwrap();
    let path = format!("/v1/tokenizers/{}/status", accepted["id"].as_str().unwrap());
    timeout(Duration::from_secs(90), async {
        loop {
            let (status, body) = call(app, "GET", &path, Value::Null).await;
            assert_eq!(status, StatusCode::OK, "{body}");
            let state: Value = serde_json::from_str(&body).unwrap();
            if !matches!(state["status"].as_str(), Some("pending" | "processing")) {
                return state;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("tokenizer registration should finish")
}

fn chat(messages: Value) -> Value {
    json!({"model": MODEL, "messages": messages, "max_tokens": 8, "return_prompt_text": true})
}

fn user_prompt() -> Value {
    chat(json!([{"role":"user", "content":"hello"}]))
}

fn forwarded_ids(requests: &Mutex<Vec<GenerateRequest>>) -> Vec<Vec<u32>> {
    requests
        .lock()
        .unwrap()
        .iter()
        .map(|request| {
            request
                .tokenized
                .as_ref()
                .expect("tokenized prompt")
                .input_ids
                .clone()
        })
        .collect()
}

async fn assert_python_rendering_disabled(source: &Path, authorized_source: Option<&Path>) {
    let (app, requests) = gateway(authorized_source).await;
    let state = register(&app, source, None).await;
    assert_eq!(state["status"], "completed", "{state}");
    let (status, answer) = call(&app, "POST", CHAT, user_prompt()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{answer}");
    assert!(answer.contains("--trust-remote-code"), "{answer}");
    assert!(forwarded_ids(&requests).is_empty());
}

async fn assert_no_chat_template(source: &Path) {
    let (app, requests) = gateway(None).await;
    let state = register(&app, source, None).await;
    assert_eq!(state["status"], "completed", "{state}");
    let (status, answer) = call(&app, "POST", CHAT, user_prompt()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{answer}");
    assert!(
        answer.contains("The model has no chat template"),
        "{answer}"
    );
    assert!(forwarded_ids(&requests).is_empty());
}

#[tokio::test]
async fn registered_python_renderer_requires_trust() {
    let dir = checkpoint(true);
    assert_no_chat_template(dir.path()).await;
}

async fn reference(source: &Path, cases: Value) -> Vec<Vec<u32>> {
    let output = Command::new("python3")
        .args(["-c", r"
import json
import sys
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(sys.argv[1], local_files_only=True, trust_remote_code=True)
ids = []
for messages, kwargs in json.loads(sys.argv[2]):
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, **kwargs)
    ids.append(tokenizer.encode(prompt, add_special_tokens=False))
print(json.dumps(ids))
"])
        .arg(source)
        .arg(cases.to_string())
        .env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .output()
        .await
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

#[tokio::test]
#[ignore = "requires python3 with Transformers installed"]
async fn custom_autotokenizer_renders_chat_requests_and_is_reused() {
    let dir = checkpoint(true);
    // A Hub snapshot's symlink targets live in the blob store, where the
    // module's relative imports do not exist under their source filenames.
    #[cfg(unix)]
    let (_snapshot, source) = {
        let snapshot = tempfile::tempdir().unwrap();
        let blobs = snapshot.path().join("blobs");
        let checkout = snapshot.path().join("checkout");
        fs::create_dir(&blobs).unwrap();
        fs::create_dir(&checkout).unwrap();
        for (index, entry) in fs::read_dir(dir.path()).unwrap().enumerate() {
            let entry = entry.unwrap();
            let blob = blobs.join(index.to_string());
            fs::copy(entry.path(), &blob).unwrap();
            symlink(blob, checkout.join(entry.file_name())).unwrap();
        }
        (snapshot, checkout)
    };
    #[cfg(not(unix))]
    let source = dir.path().to_path_buf();
    let (app, requests) = gateway(Some(&source)).await;
    let state = register(&app, &source, None).await;
    assert_eq!(state["status"], "completed", "{state}");
    let messages = json!([
        {"role":"user","content":[{"type":"text","text":"hello"},{"type":"text","text":"world"}]},
        {"role":"assistant","tool_calls":[{"type":"function","id":"call_1","function":{
            "name":"weather","arguments":"{\"city\":\"Paris\"}"
        }}]},
        {"role":"tool","tool_call_id":"call_1","content":"sunny"}
    ]);
    let tools = json!([{"type":"function","function":{
        "name":"weather","parameters":{"type":"object"}
    }}]);
    let mut normalized = messages.clone();
    normalized[0]["content"] = json!("hello\nworld");
    normalized[1]["content"] = json!("");
    normalized[1]["tool_calls"][0]["function"]["arguments"] = json!({"city":"Paris"});
    let expected = reference(
        dir.path(),
        json!([
            [normalized, {"tools":tools,"marker":"hint","add_generation_prompt":true}],
            [normalized, {"tools":tools,"marker":"hint","add_generation_prompt":false}]
        ]),
    )
    .await;

    let mut request = chat(messages);
    request["tools"] = tools;
    request["tool_choice"] = json!("none");
    request["chat_template_kwargs"] = json!({"marker":"hint","tokenize":true});
    let (status, answer) = call(&app, "POST", CHAT, request.clone()).await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    assert!(answer.contains("first hello"), "{answer}");

    for (marker, code, detail) in [
        ("fail", StatusCode::BAD_REQUEST, "fixture renderer refused"),
        (
            "non-string",
            StatusCode::INTERNAL_SERVER_ERROR,
            "must return str, got list",
        ),
    ] {
        let mut bad = request.clone();
        bad["chat_template_kwargs"]["marker"] = json!(marker);
        let (status, answer) = call(&app, "POST", CHAT, bad).await;
        assert_eq!(status, code, "{answer}");
        assert!(answer.contains(detail), "{answer}");
    }

    let (status, answer) = call(
        &app,
        "POST",
        CHAT,
        chat(json!([{"role":"user","content":[{
            "type":"image_url","image_url":{"url":"https://example.invalid/image.png"}
        }]}])),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{answer}");
    assert!(answer.contains("supports text messages only"), "{answer}");

    request["stream"] = json!(true);
    request["add_generation_prompt"] = json!(false);
    let (status, answer) = call(&app, "POST", CHAT, request).await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    assert!(
        answer.contains("reused hello") && answer.contains("[DONE]"),
        "{answer}"
    );
    assert_eq!(forwarded_ids(&requests), expected);
    // While `app` holds the trusted renderer, an untrusted gateway must not reuse it.
    assert_no_chat_template(&source).await;

    let mut request = chat(json!([
        {"role":"user", "content":"hello"},
        {"role":"assistant", "content":"world"}
    ]));
    request["continue_final_message"] = json!(true);
    let (status, answer) = call(&app, "POST", CHAT, request).await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    assert_eq!(forwarded_ids(&requests).last().unwrap(), &[12, 3]);
}

#[tokio::test]
#[ignore = "requires Transformers and SMG_TEST_PYTHON_CHAT_CHECKPOINT"]
async fn local_checkpoint_matches_direct_python_render() {
    let path = PathBuf::from(
        std::env::var_os("SMG_TEST_PYTHON_CHAT_CHECKPOINT").expect("local checkpoint"),
    );
    assert!(path.is_dir(), "{}", path.display());
    let config = gateway_config(None)
        .trust_remote_code(true)
        .model_path(path.to_string_lossy());
    let (app, requests) = gateway_with_config(config, 0).await;
    let state = register(&app, &path, None).await;
    assert_eq!(state["status"], "completed", "{state}");
    let messages = json!([{"role":"user","content":"Hello, SMG. 你好 e\u{301}!"}]);
    let expected = reference(&path, json!([[messages, {"add_generation_prompt":true}]])).await;
    let (status, answer) = call(&app, "POST", CHAT, chat(messages)).await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    assert_eq!(forwarded_ids(&requests), expected);
}

#[tokio::test]
#[ignore = "requires python3 with Transformers installed"]
async fn inherited_transformers_method_cannot_render_without_a_template() {
    let dir = checkpoint(false);
    let (app, requests) = gateway(Some(dir.path())).await;
    let state = register(&app, dir.path(), None).await;
    assert_eq!(state["status"], "completed", "{state}");
    let (status, answer) = call(&app, "POST", CHAT, user_prompt()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{answer}");
    assert!(
        answer.contains("no custom apply_chat_template override"),
        "{answer}"
    );
    assert!(forwarded_ids(&requests).is_empty());
}

#[tokio::test]
async fn native_v41_still_renders_a_checkpoint_with_python_code() {
    let dir = checkpoint(true);
    fs::write(
        dir.path().join("config.json"),
        r#"{"model_type":"deepseek_v41"}"#,
    )
    .unwrap();
    let (app, requests) = gateway(None).await;
    let state = register(&app, dir.path(), None).await;
    assert_eq!(state["status"], "completed", "{state}");
    let (status, answer) = call(&app, "POST", CHAT, user_prompt()).await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    assert!(answer.contains("<｜begin▁of▁sentence｜>"), "{answer}");
    assert_eq!(forwarded_ids(&requests).len(), 1);
}

#[tokio::test]
async fn jinja_keeps_precedence_and_its_errors() {
    let dir = checkpoint(true);
    fs::write(
        dir.path().join("chat_template.jinja"),
        "checkpoint {{ messages[0].content }}",
    )
    .unwrap();
    let explicit = tempfile::NamedTempFile::new().unwrap();
    fs::write(explicit.path(), "explicit {{ messages[0].content }}").unwrap();
    for (template, expected) in [(None, vec![12, 2]), (Some(explicit.path()), vec![13, 2])] {
        let (app, requests) = gateway(None).await;
        let state = register(&app, dir.path(), template).await;
        assert_eq!(state["status"], "completed", "{state}");
        let (status, answer) = call(&app, "POST", CHAT, user_prompt()).await;
        assert_eq!(status, StatusCode::OK, "{answer}");
        assert_eq!(forwarded_ids(&requests), [expected]);
    }

    let (app, requests) = gateway(Some(dir.path())).await;
    fs::write(
        dir.path().join("chat_template.jinja"),
        "{{ missing_function() }}",
    )
    .unwrap();
    let state = register(&app, dir.path(), None).await;
    assert_eq!(state["status"], "completed", "{state}");
    let (status, answer) = call(&app, "POST", CHAT, user_prompt()).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{answer}");
    assert!(
        answer.contains("chat_template_render_failed") && answer.contains("missing_function"),
        "{answer}"
    );
    assert!(forwarded_ids(&requests).is_empty());

    let (app, _) = gateway(Some(dir.path())).await;
    fs::write(dir.path().join("chat_template.jinja"), "{% if %}").unwrap();
    let state = register(&app, dir.path(), None).await;
    assert_eq!(state["status"], "failed", "{state}");
    assert!(
        state["message"]
            .as_str()
            .unwrap()
            .contains("Failed to add template"),
        "{state}"
    );

    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("tiktoken.model"), "YQ== 0\n").unwrap();
    fs::write(
        dir.path().join("chat_template.json"),
        r#"{"chat_template":[]}"#,
    )
    .unwrap();
    let (app, _) = gateway(None).await;
    let state = register(&app, dir.path(), None).await;
    assert_eq!(state["status"], "completed", "{state}");
}

#[tokio::test]
async fn registered_python_renderer_requires_the_configured_source() {
    let permitted = checkpoint(true);
    let other = checkpoint(true);
    assert_python_rendering_disabled(other.path(), Some(permitted.path())).await;
}

#[tokio::test]
async fn undiscovered_jinja_template_does_not_prevent_registration() {
    for use_named_template in [false, true] {
        let dir = checkpoint(true);
        if use_named_template {
            let config_path = dir.path().join("tokenizer_config.json");
            let mut config: Value =
                serde_json::from_slice(&fs::read(&config_path).unwrap()).unwrap();
            config["chat_template"] = json!([{"name":"rag","template":"{{ messages }}"}]);
            fs::write(config_path, config.to_string()).unwrap();
        } else {
            let additional = dir.path().join("additional_chat_templates");
            fs::create_dir(&additional).unwrap();
            fs::write(additional.join("rag.jinja"), "{{ messages }}").unwrap();
        }

        for source in [None, Some(dir.path())] {
            let (app, requests) = gateway(source).await;
            let state = register(&app, dir.path(), None).await;
            assert_eq!(state["status"], "completed", "{state}");
            let (status, answer) = call(&app, "POST", CHAT, user_prompt()).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{answer}");
            let message = match (source, use_named_template) {
                (None, _) => "The model has no chat template",
                (_, true) => "no supported chat_template entry",
                (_, false) => "Checkpoint chat template has no usable entry",
            };
            assert!(answer.contains(message), "{answer}");
            assert!(forwarded_ids(&requests).is_empty());
        }
    }
}

#[tokio::test]
async fn trusted_checkpoint_warns_when_jinja_cannot_be_selected() {
    let dir = checkpoint(false);
    fs::write(
        dir.path().join("tokenizer_config.json"),
        r#"{"chat_template":[{"name":"rag","template":"{{ messages }}"}]}"#,
    )
    .unwrap();

    let log = tempfile::NamedTempFile::new().unwrap();
    // Keep a second dispatcher registered so another test's thread cannot
    // cache this warning callsite as disabled.
    let _registry = tracing::Dispatch::new(tracing_subscriber::registry());
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_max_level(tracing::Level::WARN)
        .with_writer(log.reopen().unwrap())
        .finish();
    let _tokenizer = llm_tokenizer::factory::create_registered_tokenizer(
        dir.path().to_str().unwrap(),
        None,
        true,
    )
    .with_subscriber(subscriber)
    .await
    .unwrap();

    let logs = fs::read_to_string(log.path()).unwrap();
    assert!(logs.contains("WARN"), "{logs}");
    assert!(
        logs.contains("could not load Python chat renderer"),
        "{logs}"
    );
    assert!(logs.contains("no supported chat_template entry"), "{logs}");
}

#[tokio::test]
#[ignore = "requires python3 with Transformers installed"]
async fn python_chat_budget_recognizes_the_closed_thinking_header() {
    use mock_worker::config::{Config, SchedulerWire};
    use smg_worker::{labels::SUPPORTS_THINKING_TOKEN_BUDGET_LABEL, test_support::labels_of};

    use crate::common::grpc_harness::{grpc_test_context_with_tokenizer, serve_mock_worker_with};

    let model = "Qwen/Qwen3-8B";
    let dir = checkpoint(true);
    let tokenizer = llm_tokenizer::factory::create_registered_tokenizer(
        dir.path().to_str().unwrap(),
        None,
        true,
    )
    .await
    .unwrap();
    assert!(tokenizer.python_chat_renderer().is_some());
    let config = grpc_router_config()
        .regular_mode(vec![])
        .round_robin_policy()
        .build_unchecked();
    let context = grpc_test_context_with_tokenizer(config, model, tokenizer).await;
    let port = serve_mock_worker_with(|port| Config {
        grpc_wire: SchedulerWire::Sglang,
        grpc_base_port: port,
        model_id: model.to_owned(),
        ..Config::default()
    })
    .await;
    let labels = labels_of(&[(SUPPORTS_THINKING_TOKEN_BUDGET_LABEL, "true")]);
    let worker = grpc_worker(
        port,
        WorkerType::Regular,
        RuntimeType::Sglang,
        ModelCard::new(model),
    )
    .discovered_labels(labels.clone())
    .labels(labels)
    .build();
    let router = grpc_router(&context, vec![Arc::new(worker)]).await;
    let app = create_test_app_with_context(Arc::from(router), context);
    let mut request = user_prompt();
    request["model"] = json!(model);
    request["chat_template_kwargs"] = json!({"marker":"closed-thinking","enable_thinking":false});
    request["thinking_token_budget"] = json!(0);
    let (status, body) = call(&app, "POST", CHAT, request).await;
    assert_eq!(status, StatusCode::OK, "{body}");
}

#[tokio::test]
#[ignore = "requires python3 with Transformers installed"]
async fn symphony_reads_reasoning_started_by_python() {
    let dir = checkpoint(true);
    let tokenizer_file = dir.path().join("tokenizer.json");
    let mut tokenizer: Value = serde_json::from_slice(&fs::read(&tokenizer_file).unwrap()).unwrap();
    let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
    // ScriptedWorker's generated token IDs start at 100.
    for id in 14..100 {
        vocab.insert(format!("unused_{id}"), json!(id));
    }
    for (token, id) in [("thought", 100), ("</think>", 101), ("answer", 102)] {
        vocab.insert(token.to_string(), json!(id));
    }
    let _ = vocab.insert("<think>".to_string(), json!(103));
    fs::write(tokenizer_file, tokenizer.to_string()).unwrap();

    let config = gateway_config(Some(dir.path()));
    let (app, requests) = gateway_with_config(config, 3).await;
    let state = register(&app, dir.path(), None).await;
    assert_eq!(state["status"], "completed", "{state}");

    for (continuation, starts_in_reasoning) in [
        (None, true),
        (Some("<think>partial thought"), true),
        (Some("<think>done</think>partial answer"), false),
    ] {
        for stream in [false, true] {
            let mut request = user_prompt();
            request["chat_template_kwargs"] = json!({"marker":"reasoning"});
            if let Some(content) = continuation {
                request["messages"] = json!([
                    {"role":"user", "content":"hello"},
                    {"role":"assistant", "content":content},
                ]);
                request["continue_final_message"] = json!(true);
            }
            request["stream"] = json!(stream);
            let (status, body) = call(&app, "POST", CHAT, request).await;
            assert_eq!(status, StatusCode::OK, "{body}");
            let (mut thought, mut answer) = (String::new(), String::new());
            if stream {
                for data in body.lines().filter_map(|line| line.strip_prefix("data: ")) {
                    if data == "[DONE]" {
                        continue;
                    }
                    let chunk: Value = serde_json::from_str(data).unwrap();
                    let delta = &chunk["choices"][0]["delta"];
                    thought.push_str(delta["reasoning_content"].as_str().unwrap_or_default());
                    answer.push_str(delta["content"].as_str().unwrap_or_default());
                }
            } else {
                let response: Value = serde_json::from_str(&body).unwrap();
                let message = &response["choices"][0]["message"];
                thought.push_str(message["reasoning_content"].as_str().unwrap_or_default());
                answer.push_str(message["content"].as_str().unwrap_or_default());
            }
            if starts_in_reasoning {
                assert_eq!(thought.trim(), "thought", "{body}");
                assert_eq!(answer.trim(), "answer", "{body}");
            } else {
                assert!(thought.is_empty(), "{body}");
                assert!(
                    answer.contains("thought") && answer.contains("answer"),
                    "{body}"
                );
            }
        }
    }
    assert_eq!(forwarded_ids(&requests).len(), 6);
}
