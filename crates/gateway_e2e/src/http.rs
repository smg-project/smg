use std::time::Duration;

use anyhow::{bail, Context, Result};
use reqwest::{header::CONTENT_TYPE, Client, RequestBuilder};
use rustls::crypto::{ring, CryptoProvider};
use serde_json::Value;

pub const CONTROL_TIMEOUT: Duration = Duration::from_secs(10);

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

pub fn with_json(request: RequestBuilder, body: &Value) -> RequestBuilder {
    request
        .header(CONTENT_TYPE, "application/json")
        .body(body.to_string())
}

pub async fn get_text(client: &Client, url: &str) -> Result<String> {
    answer_text("GET", url, client.get(url)).await
}

pub async fn get_json(client: &Client, url: &str) -> Result<Value> {
    let text = get_text(client, url).await?;
    serde_json::from_str(&text).with_context(|| format!("GET {url}: the answer is not JSON"))
}

pub async fn post_json(client: &Client, url: &str, body: &Value) -> Result<String> {
    answer_text("POST", url, with_json(client.post(url), body)).await
}

pub async fn post_empty(client: &Client, url: &str) -> Result<String> {
    answer_text("POST", url, client.post(url)).await
}

pub async fn delete(client: &Client, url: &str) -> Result<String> {
    answer_text("DELETE", url, client.delete(url)).await
}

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
