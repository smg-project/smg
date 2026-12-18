//! The harness's HTTP client, and the calls it makes to a program's own
//! routes: the mock workers' admin API and the gateway's worker list and
//! metrics page.

use std::time::Duration;

use anyhow::{bail, Context, Result};
use reqwest::{header::CONTENT_TYPE, Client, RequestBuilder};
use rustls::crypto::{ring, CryptoProvider};
use serde_json::Value;

/// How long a call to a program's own route may take. Such a route answers
/// from memory: a longer wait is a program that hangs.
pub const CONTROL_TIMEOUT: Duration = Duration::from_secs(10);

/// The one client of a run. It speaks plain HTTP to loopback, reads no
/// proxy from the environment and follows no redirect, so a cell reaches
/// the programs it started and nothing else, and reads the answer that the
/// program it asked gave.
///
/// It first installs `ring` as the process's rustls crypto provider, unless
/// one is installed. The client speaks no TLS, but built beside a crate
/// that turns on reqwest's `rustls-no-provider` feature its builder takes
/// the process's provider, and panics where there is none.
#[expect(
    clippy::disallowed_methods,
    reason = "the harness's one client factory: it installs the TLS provider first"
)]
pub fn client() -> Result<Client> {
    if CryptoProvider::get_default().is_none() {
        // An error here means another thread installed one in between,
        // which is the outcome wanted.
        let _ = ring::default_provider().install_default();
    }
    Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .http1_only()
        .tcp_nodelay(true)
        .build()
        .context("building the HTTP client")
}

/// A request with a JSON body.
pub fn with_json(request: RequestBuilder, body: &Value) -> RequestBuilder {
    request
        .header(CONTENT_TYPE, "application/json")
        .body(body.to_string())
}

/// `GET url`: the body of a 2xx answer.
pub async fn get_text(client: &Client, url: &str) -> Result<String> {
    answer_text("GET", url, client.get(url)).await
}

/// `GET url`: the body of a 2xx answer, as JSON.
pub async fn get_json(client: &Client, url: &str) -> Result<Value> {
    let text = get_text(client, url).await?;
    serde_json::from_str(&text).with_context(|| format!("GET {url}: the answer is not JSON"))
}

/// `POST url` with a JSON body: the body of a 2xx answer.
pub async fn post_json(client: &Client, url: &str, body: &Value) -> Result<String> {
    answer_text("POST", url, with_json(client.post(url), body)).await
}

/// `DELETE url`: the body of a 2xx answer.
pub async fn delete(client: &Client, url: &str) -> Result<String> {
    answer_text("DELETE", url, client.delete(url)).await
}

/// Sends a call to a program's own route and reads its 2xx answer.
async fn answer_text(method: &str, url: &str, request: RequestBuilder) -> Result<String> {
    let response = request
        .timeout(CONTROL_TIMEOUT)
        .send()
        .await
        .with_context(|| format!("{method} {url}"))?;
    let status = response.status();
    let text = response
        .text()
        .await
        .with_context(|| format!("{method} {url}: reading the answer"))?;
    if !status.is_success() {
        let head: String = text.chars().take(200).collect();
        bail!("{method} {url}: HTTP {status} {head}");
    }
    Ok(text)
}
