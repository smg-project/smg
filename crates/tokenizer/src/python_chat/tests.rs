#![expect(
    clippy::unwrap_used,
    reason = "a failed renderer fixture must fail the test"
)]

use serde_json::json;

use super::*;

const TIMING: Timing = Timing {
    startup: Duration::from_secs(10),
    request: Duration::from_secs(1),
    restart_backoff: Duration::from_millis(25),
};

// This child uses the production JSON lines protocol and only the Python stdlib.
const CHILD: &str = r#"
import json
import os
import sys
import time

print(json.dumps({"status": "ready", "parameters": ["continue_final_message"]}))
delayed_renders = 0
for line in sys.stdin:
    request = json.loads(line)
    content = request["messages"][0]["content"]
    if content == "exit":
        sys.exit(0)
    if content == "slow":
        time.sleep(10)
    if content == "delayed":
        time.sleep(1.25)
        delayed_renders += 1
    prompt = f"{os.getpid()}:{delayed_renders}:{content}"
    print(json.dumps({"status": "rendered", "prompt": prompt}))
"#;

async fn render(renderer: &PythonChatRenderer, content: &str) -> Result<String> {
    renderer
        .render(
            &[json!({"role":"user", "content":content})],
            ChatTemplateParams::default(),
            None,
        )
        .await
        .map(|output| output.text)
}

#[tokio::test]
async fn a_closed_pipe_or_timeout_restarts_the_child_for_all_holders() {
    let renderer = Arc::new(
        PythonChatRenderer::load_with_script(Path::new("."), CHILD, TIMING)
            .await
            .unwrap(),
    );
    let second_holder = Arc::clone(&renderer);
    let mut before = render(&renderer, "ok").await.unwrap();
    for (input, message) in [("exit", "exited"), ("slow", "timed out")] {
        let error = render(&renderer, input).await.unwrap_err();
        assert!(TemplateFailure::is(&error), "{error:#}");
        assert!(error.to_string().contains(message), "{error:#}");
        assert!(!renderer.is_closed());
        let after = render(&second_holder, "ok").await.unwrap();
        assert_ne!(before, after);
        before = after;
    }
}

#[tokio::test]
async fn waiting_for_queue_capacity_has_a_deadline() {
    let renderer = PythonChatRenderer::load_with_script(Path::new("."), CHILD, TIMING)
        .await
        .unwrap();
    let before = render(&renderer, "ok").await.unwrap();
    let busy_queue = renderer.requests.reserve().await.unwrap();
    let error = render(&renderer, "ok").await.unwrap_err();
    assert!(TemplateFailure::is(&error), "{error:#}");
    assert!(error.to_string().contains("timed out"));
    drop(busy_queue);
    assert_eq!(render(&renderer, "ok").await.unwrap(), before);
}

#[tokio::test]
async fn a_caller_timeout_drains_the_late_reply_without_restarting_the_child() {
    let timing = Timing {
        request: Duration::from_secs(2),
        ..TIMING
    };
    let renderer = PythonChatRenderer::load_with_script(Path::new("."), CHILD, timing)
        .await
        .unwrap();
    let before = render(&renderer, "ok").await.unwrap();

    let busy_queue = renderer.requests.reserve().await.unwrap();
    let caller = render(&renderer, "delayed");
    tokio::pin!(caller);
    // Waiting for capacity uses enough of the caller's budget that the
    // child's otherwise successful render outlasts the HTTP request.
    assert!(timeout(Duration::from_millis(1250), &mut caller)
        .await
        .is_err());
    drop(busy_queue);
    let error = caller.await.unwrap_err();
    assert!(TemplateFailure::is(&error), "{error:#}");
    assert!(error.to_string().contains("timed out waiting for a reply"));

    // Count the completed render so a skipped request or an undrained
    // reply cannot look like a successful next render.
    let pid = before.strip_suffix(":0:ok").unwrap();
    assert_eq!(
        render(&renderer, "ok").await.unwrap(),
        format!("{pid}:1:ok")
    );
}

#[tokio::test]
async fn unsupported_renderer_is_distinct_from_a_startup_failure() {
    for (script, unsupported) in [
        (
            r#"print('{"status":"unsupported","message":"base method"}')"#,
            true,
        ),
        (
            r#"print('{"status":"error","message":"import failed"}')"#,
            false,
        ),
    ] {
        let error = PythonChatRenderer::load_with_script(Path::new("."), script, TIMING)
            .await
            .err()
            .unwrap();
        assert_eq!(error.is::<NoCustomRenderer>(), unsupported, "{error:#}");
    }
}

#[tokio::test]
async fn worker_maps_template_arguments() {
    let output = Command::new("python3")
        .args(["-c", include_str!("kwargs.py")])
        .arg(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/src/python_chat_worker.py"
        ))
        .output()
        .await
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[tokio::test]
async fn python_signature_enables_native_assistant_continuation() {
    use crate::{
        chat_template::ChatTemplateState, encoders::TemplateAnswers, traits::MediaHandling,
    };

    let renderer = PythonChatRenderer::load_with_script(Path::new("."), CHILD, TIMING)
        .await
        .unwrap();
    let template = ChatTemplateState::empty();
    template.set_python_fallback(Ok(renderer));
    let answers = TemplateAnswers {
        template: &template,
        profile: None,
    };
    let capabilities = answers.renderer_capabilities(MediaHandling::Preprocess);
    assert!(capabilities.native_assistant_continuation);
}
