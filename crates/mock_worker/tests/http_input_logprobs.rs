//! Isolated binary so no test in this process ever activates `script::active()` or inserts
//! process-wide keyed answers:
//! - pins that a canned HTTP worker without a role, script, or realistic engine extracts prompt
//!   token IDs, labels, and prompt_tokens when `/generate` sets `return_logprob: true`, while
//!   keeping `prompt_tokens: 1` without `return_logprob`.
//! - pins that canned no-role and prefill workers keep plain batch `input_ids` answers when
//!   `return_logprob: true` is set.

use std::sync::Arc;

use anyhow::Context as _;
use mock_worker::{
    config::{Config, Role},
    http, script, tls,
};
use serde_json::{json, Value};
use tokio::{net::TcpListener, sync::oneshot};

fn sse_chunks(raw: &str) -> anyhow::Result<Vec<Value>> {
    let normalized = raw.replace("\r\n", "\n").replace('\r', "\n");
    let mut events = Vec::new();
    let mut rest = normalized.trim_start_matches('\n');
    while let Some((block, tail)) = rest.split_once("\n\n") {
        let data_lines: Vec<&str> = block
            .lines()
            .filter_map(|line| {
                if line == "data" {
                    Some("")
                } else {
                    line.strip_prefix("data:")
                        .map(|part| part.strip_prefix(' ').unwrap_or(part))
                }
            })
            .collect();
        if !data_lines.is_empty() {
            events.push(data_lines.join("\n"));
        }
        rest = tail.trim_start_matches('\n');
    }
    anyhow::ensure!(
        rest.is_empty(),
        "SSE stream has unterminated final event: {raw}"
    );
    let Some(last) = events.pop() else {
        anyhow::bail!("SSE stream has no events: {raw}");
    };
    anyhow::ensure!(
        last == "[DONE]",
        "SSE stream missing terminal [DONE] event: {raw}"
    );
    let mut out = Vec::with_capacity(events.len());
    for event in events {
        anyhow::ensure!(
            event != "[DONE]",
            "SSE stream has [DONE] before final event: {raw}"
        );
        out.push(serde_json::from_str(&event).context("valid SSE JSON chunk")?);
    }
    Ok(out)
}

#[test]
fn sse_chunks_requires_event_boundaries_and_terminal_done() -> anyhow::Result<()> {
    let err_of = |raw: &str| -> String {
        sse_chunks(raw)
            .err()
            .map_or_else(String::new, |e| e.to_string())
    };

    let good = sse_chunks("data: {\"a\":1}\n\ndata: {\"b\":2}\n\ndata: [DONE]\n\n")?;
    assert_eq!(good, vec![json!({"a": 1}), json!({"b": 2})]);

    let leading_and_between = sse_chunks(
        "\n\n\ndata: {\"a\":1}\n\n\n\n: keepalive\n\nevent: ping\nid: 1\n\n: inline\ndata: {\"b\":2}\n\ndata: [DONE]\n\n",
    )?;
    assert_eq!(leading_and_between, vec![json!({"a": 1}), json!({"b": 2})]);

    for trailing in [
        "data: {}\n\ndata: [DONE]\n\n",
        "data: {}\n\ndata: [DONE]\n\n\n",
        "data: {}\n\ndata: [DONE]\n\n\n\n",
        "data: {}\n\ndata: [DONE]\n\n\n\n\n",
        "data: {}\r\n\r\ndata: [DONE]\r\n\r\n\r\n",
        "data: {}\r\n\r\ndata: [DONE]\r\n\r\n\r\n\r\n\r\n",
    ] {
        assert_eq!(sse_chunks(trailing)?, vec![json!({})], "{trailing:?}");
    }

    let crlf = sse_chunks("data: {\"a\":1}\r\n\r\ndata: [DONE]\r\n\r\n")?;
    assert_eq!(crlf, vec![json!({"a": 1})]);

    let bare_cr = sse_chunks("data: {\"a\":1}\r\rdata: [DONE]\r\r")?;
    assert_eq!(bare_cr, vec![json!({"a": 1})]);

    let no_space = sse_chunks("data:{\"a\":1}\n\ndata:[DONE]\n\n")?;
    assert_eq!(no_space, vec![json!({"a": 1})]);

    let bare_data_tail = sse_chunks("data: {\"a\":1}\ndata\n\ndata: [DONE]\n\n")?;
    assert_eq!(bare_data_tail, vec![json!({"a": 1})]);

    assert!(
        err_of("data\n\ndata: [DONE]\n\n").contains("valid SSE JSON chunk"),
        "bare data line delivers empty event"
    );

    assert!(
        err_of("data: {}\n\ndata: [DONE]").contains("unterminated final event"),
        "missing trailing newlines after [DONE]"
    );
    assert!(
        err_of("data: {}\n\ndata: [DONE]\n").contains("unterminated final event"),
        "only one trailing newline after [DONE]"
    );
    assert!(
        err_of("data: {}\ndata: [DONE]\n\n").contains("missing terminal [DONE] event"),
        "missing blank line before [DONE]"
    );
    assert!(
        err_of("data: {}\r\ndata: [DONE]\r\n\r\n").contains("missing terminal [DONE] event"),
        "single CRLF between data lines stays one event"
    );
    assert!(
        err_of("data: {\"a\":1}\n\n").contains("missing terminal [DONE] event"),
        "missing [DONE]"
    );
    assert!(
        err_of("data: {\"a\":1}\n\ndata: [DONE]\n\ndata: {\"b\":2}\n\n")
            .contains("missing terminal [DONE] event"),
        "frame after [DONE]"
    );
    assert!(
        err_of("data: [DONE]\n\ndata: [DONE]\n\n").contains("[DONE] before final event"),
        "duplicate [DONE]"
    );
    assert!(
        err_of("data: {\"a\":1}\ndata: {\"b\":2}\n\ndata: [DONE]\n\n")
            .contains("valid SSE JSON chunk"),
        "two JSON data lines in one event"
    );
    assert!(err_of("").contains("no events"), "empty body");
    assert!(err_of("\n").contains("no events"), "only line endings");
    Ok(())
}

fn strip_ephemeral(mut frame: Value) -> Value {
    if let Some(meta) = frame.get_mut("meta_info").and_then(Value::as_object_mut) {
        if meta.contains_key("id") {
            meta.insert("id".to_string(), json!("normalized"));
        }
        if meta.contains_key("e2e_latency") {
            meta.insert("e2e_latency".to_string(), json!(0.0));
        }
    }
    frame
}

#[tokio::test]
async fn canned_worker_without_script_or_role_reads_prompt_for_input_logprobs() -> anyhow::Result<()>
{
    assert!(
        !script::active(),
        "this binary must run with script::active() == false"
    );

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .context("bind free port")?;
    let port = listener.local_addr().context("local addr")?.port();
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    #[expect(
        clippy::disallowed_methods,
        reason = "stopped and joined before returning"
    )]
    let server = tokio::spawn(http::serve_with_listener_until(
        Arc::new(Config::default()),
        listener,
        async move {
            let _ = stop_rx.await;
        },
    ));

    tls::install_crypto_provider();
    #[expect(clippy::disallowed_methods, reason = "crypto provider installed above")]
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .context("build client")?;
    let url = format!("http://127.0.0.1:{port}/generate");

    let plain: Value = client
        .post(&url)
        .json(&json!({
            "text": "alpha beta gamma",
            "stream": false,
        }))
        .send()
        .await
        .context("post plain")?
        .error_for_status()
        .context("200 for plain")?
        .json()
        .await
        .context("json plain")?;
    assert_eq!(plain["meta_info"]["prompt_tokens"], 1, "{plain}");
    assert_eq!(
        plain["meta_info"].get("input_token_logprobs"),
        Some(&Value::Null),
        "{plain}"
    );

    let full: Value = client
        .post(&url)
        .json(&json!({
            "text": "alpha beta gamma",
            "return_logprob": true,
            "logprob_start_len": 0,
            "return_text_in_logprobs": true,
            "stream": false,
        }))
        .send()
        .await
        .context("post k=0")?
        .error_for_status()
        .context("200 for k=0")?
        .json()
        .await
        .context("json k=0")?;
    assert_eq!(full["meta_info"]["prompt_tokens"], 3, "{full}");
    assert_eq!(
        full["meta_info"]["input_token_logprobs"],
        json!([
            [null, 28_667, "alpha"],
            [-0.1, 25_511, "beta"],
            [-0.1, 23_034, "gamma"],
        ]),
        "{full}"
    );

    let sliced: Value = client
        .post(&url)
        .json(&json!({
            "text": "alpha beta gamma",
            "return_logprob": true,
            "logprob_start_len": 1,
            "return_text_in_logprobs": true,
            "stream": false,
        }))
        .send()
        .await
        .context("post k=1")?
        .error_for_status()
        .context("200 for k=1")?
        .json()
        .await
        .context("json k=1")?;
    assert_eq!(sliced["meta_info"]["prompt_tokens"], 3, "{sliced}");
    assert_eq!(
        sliced["meta_info"]["input_token_logprobs"],
        json!([[null, 25_511, "beta"], [-0.1, 23_034, "gamma"],]),
        "{sliced}"
    );

    let too_high = client
        .post(&url)
        .json(&json!({
            "text": "alpha beta gamma",
            "return_logprob": true,
            "logprob_start_len": 4,
            "stream": false,
        }))
        .send()
        .await
        .context("post k=4")?;
    assert_eq!(too_high.status(), 400);

    let _ = stop_tx.send(());
    server.await.context("join server")?;
    Ok(())
}

#[tokio::test]
async fn canned_batch_input_ids_with_return_logprob_matches_plain_batch() -> anyhow::Result<()> {
    assert!(
        !script::active(),
        "this binary must run with script::active() == false"
    );

    tls::install_crypto_provider();
    #[expect(clippy::disallowed_methods, reason = "crypto provider installed above")]
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .context("build client")?;

    for (role, tag) in [(None, "none"), (Some(Role::Prefill), "prefill")] {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .context("bind free port")?;
        let port = listener.local_addr().context("local addr")?.port();
        let mut cfg = Config::default();
        if let Some(role) = role {
            cfg.role = Some(role);
        }
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        #[expect(
            clippy::disallowed_methods,
            reason = "stopped and joined before returning"
        )]
        let server = tokio::spawn(http::serve_with_listener_until(
            Arc::new(cfg),
            listener,
            async move {
                let _ = stop_rx.await;
            },
        ));
        let url = format!("http://127.0.0.1:{port}/generate");

        for stream in [false, true] {
            let mut plain = json!({
                "input_ids": [[1, 2], [3, 4]],
                "stream": stream,
            });
            if role.is_some() {
                plain["bootstrap_room"] = json!(81);
            }
            let r_plain = client
                .post(&url)
                .json(&plain)
                .send()
                .await
                .context("post plain batch")?;
            assert_eq!(r_plain.status(), 200, "{tag}/stream={stream}");
            let raw_plain = r_plain.text().await.context("read plain batch")?;

            for start in [0, 9] {
                let mut with_lp = plain.clone();
                with_lp["return_logprob"] = json!(true);
                with_lp["logprob_start_len"] = json!(start);
                let r_lp = client
                    .post(&url)
                    .json(&with_lp)
                    .send()
                    .await
                    .context("post logprob batch")?;
                assert_eq!(r_lp.status(), 200, "{tag}/stream={stream}/start={start}");
                let raw_lp = r_lp.text().await.context("read logprob batch")?;
                if role.is_none() {
                    assert_eq!(
                        raw_lp, raw_plain,
                        "canned none batch must be byte-identical (stream={stream}, start={start})"
                    );
                    if stream {
                        assert_eq!(
                            sse_chunks(&raw_lp)?.len(),
                            1,
                            "canned none batch stream must emit 1 data frame before [DONE]: {raw_lp}"
                        );
                    }
                } else {
                    let norm = |raw: &str| -> anyhow::Result<Vec<Value>> {
                        let frames = if stream {
                            sse_chunks(raw)?
                        } else {
                            vec![serde_json::from_str(raw).context("prefill batch json")?]
                        };
                        Ok(frames.into_iter().map(strip_ephemeral).collect())
                    };
                    let got = norm(&raw_lp)?;
                    let want = norm(&raw_plain)?;
                    if stream {
                        assert_eq!(
                            want.len(),
                            1,
                            "prefill plain batch stream must emit 1 data frame before [DONE]: {raw_plain}"
                        );
                        assert_eq!(
                            got.len(),
                            1,
                            "prefill logprob batch stream must emit 1 data frame before [DONE]: {raw_lp}"
                        );
                    }
                    assert_eq!(
                        got, want,
                        "canned prefill batch must match plain batch (stream={stream}, start={start})"
                    );
                    for frame in &got {
                        assert!(
                            frame["meta_info"].get("input_token_logprobs").is_none(),
                            "{frame}"
                        );
                    }
                }
            }
        }

        let _ = stop_tx.send(());
        server.await.context("join server")?;
    }
    Ok(())
}
