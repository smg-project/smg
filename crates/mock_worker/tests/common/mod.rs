#![allow(
    dead_code,
    clippy::allow_attributes,
    reason = "each test binary reads the helpers it needs; the others are unused there"
)]

use std::{sync::Arc, time::Duration};

use anyhow::Context as _;
use futures::StreamExt;
use mock_worker::{admin, admin_ops::AdminOps, config::Config, grpc::serve_with_listener, http};
use serde_json::Value;
use smg_grpc_client::{tokenspeed_proto as ts, TokenSpeedSchedulerClient};
use tokio::net::TcpListener;

/// The client takes the process-level TLS crypto provider and panics at build time when there is
/// none, so the crate's installer runs first.
#[expect(
    clippy::disallowed_methods,
    reason = "a test binary's client factory; the process TLS crypto provider is installed first"
)]
pub fn http_client() -> reqwest::Client {
    mock_worker::tls::install_crypto_provider();
    reqwest::Client::new()
}

pub async fn get_json(client: &reqwest::Client, url: &str) -> anyhow::Result<Value> {
    Ok(client
        .get(url)
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?)
}

pub async fn wait_for_status(
    http: &reqwest::Client,
    url: &str,
    ready: impl Fn(&Value) -> bool,
) -> anyhow::Result<Value> {
    tokio::time::timeout(
        Duration::from_secs(5),
        poll_status(|| get_json(http, url), ready),
    )
    .await
    .with_context(|| format!("waiting for the worker at {url}"))?
}

pub async fn poll_status(
    mut read: impl AsyncFnMut() -> anyhow::Result<Value>,
    ready: impl Fn(&Value) -> bool,
) -> anyhow::Result<Value> {
    loop {
        let status = read().await?;
        if ready(&status) {
            return Ok(status);
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

pub fn free_port() -> anyhow::Result<u16> {
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .context("bind a free port")?
        .local_addr()
        .context("listener address")?
        .port();
    Ok(port)
}

/// The registry keeps a name's cumulative counts, so a worker served on a named port would not
/// start from zero.
pub async fn unnamed_listener() -> anyhow::Result<TcpListener> {
    loop {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .context("bind a free port")?;
        let port = listener.local_addr().context("listener address")?.port();
        let named = ["http", "grpc"]
            .iter()
            .any(|wire| AdminOps::find(&format!("{wire}:{port}")).is_some());
        if !named {
            return Ok(listener);
        }
    }
}

pub async fn start(cfg: Config) -> anyhow::Result<TokenSpeedSchedulerClient> {
    Ok(start_grpc(cfg).await?.0)
}

pub async fn start_grpc(cfg: Config) -> anyhow::Result<(TokenSpeedSchedulerClient, String)> {
    let port = grpc_port(cfg).await?;
    let client = TokenSpeedSchedulerClient::connect(&format!("http://127.0.0.1:{port}"))
        .await
        .map_err(anyhow::Error::from_boxed)
        .context("connect to the mock worker")?;
    Ok((client, format!("grpc:{port}")))
}

pub async fn grpc_port(cfg: Config) -> anyhow::Result<u16> {
    let listener = unnamed_listener().await?;
    let port = listener.local_addr().context("listener address")?.port();
    #[expect(
        clippy::disallowed_methods,
        reason = "the server serves until the test process exits"
    )]
    let _server = tokio::spawn(serve_with_listener(Arc::new(cfg), listener));
    Ok(port)
}

pub async fn start_http(cfg: Config) -> anyhow::Result<(String, String)> {
    let listener = unnamed_listener().await?;
    let port = listener.local_addr().context("listener address")?.port();
    #[expect(
        clippy::disallowed_methods,
        reason = "the server serves until the test process exits"
    )]
    let _server = tokio::spawn(http::serve_with_listener(Arc::new(cfg), listener));
    let base = format!("http://127.0.0.1:{port}");
    http_client()
        .get(format!("{base}/health"))
        .send()
        .await
        .context("the worker serves")?;
    Ok((base, format!("http:{port}")))
}

pub async fn start_admin(cfg: Config) -> anyhow::Result<u16> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .context("bind the admin listener")?;
    let port = listener.local_addr().context("listener address")?.port();
    #[expect(
        clippy::disallowed_methods,
        reason = "the admin server serves until the test process exits"
    )]
    let _admin = tokio::spawn(admin::serve_with_listener(Arc::new(cfg), listener));
    Ok(port)
}

pub async fn generate(
    client: &TokenSpeedSchedulerClient,
    req: ts::GenerateRequest,
) -> anyhow::Result<Vec<ts::GenerateResponse>> {
    let mut stream = client.generate(req).await.context("generate")?;
    let mut frames = Vec::new();
    while let Some(frame) = stream.next().await {
        frames.push(*frame.context("a response frame")?);
    }
    stream.mark_completed();
    Ok(frames)
}

pub async fn http_running_settles_to(
    http: &reqwest::Client,
    base: &str,
    running: u64,
) -> anyhow::Result<Value> {
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            let body: Value = http
                .get(format!("{base}/v1/loads"))
                .send()
                .await
                .context("loads")?
                .json()
                .await
                .context("a JSON body")?;
            if body["loads"][0]["num_running_reqs"].as_u64() == Some(running) {
                return anyhow::Ok(body["loads"][0].clone());
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .with_context(|| format!("the running count never read {running}"))?
}

pub fn ipc_endpoints() -> anyhow::Result<(tempfile::TempDir, String, String, String)> {
    let dir = tempfile::tempdir().context("a directory for the ipc endpoints")?;
    let endpoint = |name: &str| format!("ipc://{}", dir.path().join(name).display());
    let (handshake, input, output) = (
        endpoint("hs.sock"),
        endpoint("in.sock"),
        endpoint("out.sock"),
    );
    Ok((dir, handshake, input, output))
}
