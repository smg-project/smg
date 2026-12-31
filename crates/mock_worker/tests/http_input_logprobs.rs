//! Isolated binary so no test in this process ever activates `script::active()`:
//! pins that a canned HTTP worker without a role, script, or realistic engine still
//! extracts prompt token IDs and labels when `/generate` sets `return_logprob: true`.

use std::sync::Arc;

use anyhow::Context as _;
use mock_worker::{config::Config, http, script, tls};
use serde_json::{json, Value};
use tokio::{net::TcpListener, sync::oneshot};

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
