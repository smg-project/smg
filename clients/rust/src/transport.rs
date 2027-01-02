use reqwest::{Client, RequestBuilder, Response};
use serde::Serialize;

use crate::{config::ClientConfig, SmgError};

#[derive(Debug, Clone)]
pub(crate) struct Transport {
    client: Client,
    config: ClientConfig,
}

const RETRYABLE_STATUSES: &[u16] = &[429, 500, 503];
/// Maximum server-advertised `Retry-After` honored before failing fast (matches Python client).
const MAX_RETRY_AFTER: std::time::Duration = std::time::Duration::from_secs(300);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RetryAfter {
    Absent,
    Wait(std::time::Duration),
    TooLong,
}

impl Transport {
    #[expect(
        clippy::disallowed_methods,
        reason = "this crate bundles reqwest's own TLS provider (its `rustls` feature); the lint guards the crates built with `rustls-no-provider`"
    )]
    pub(crate) fn new(config: &ClientConfig) -> Result<Self, SmgError> {
        let mut builder = Client::builder().timeout(config.timeout);

        let mut headers = reqwest::header::HeaderMap::new();
        if let Some(ref key) = config.api_key {
            let val = format!("Bearer {key}");
            headers.insert(
                reqwest::header::AUTHORIZATION,
                reqwest::header::HeaderValue::from_str(&val)
                    .map_err(|e| SmgError::Stream(format!("invalid api key header: {e}")))?,
            );
        }
        builder = builder.default_headers(headers);

        let client = builder
            .build()
            .map_err(|e| SmgError::Stream(format!("failed to build HTTP client: {e}")))?;

        Ok(Self {
            client,
            config: config.clone(),
        })
    }

    fn url(&self, path: &str) -> String {
        let base = self.config.base_url.trim_end_matches('/');
        format!("{base}{path}")
    }

    pub(crate) async fn get(&self, path: &str) -> Result<Response, SmgError> {
        let req = self.client.get(self.url(path));
        self.send_with_retry(req, None::<()>).await
    }

    pub(crate) async fn get_with_query(
        &self,
        path: &str,
        query: &[(&str, String)],
    ) -> Result<Response, SmgError> {
        let req = if query.is_empty() {
            self.client.get(self.url(path))
        } else {
            self.client.get(query_url(&self.url(path), query)?)
        };
        self.send_with_retry(req, None::<()>).await
    }

    pub(crate) async fn post<T: Serialize>(
        &self,
        path: &str,
        body: &T,
    ) -> Result<Response, SmgError> {
        let req = self.client.post(self.url(path));
        self.send_with_retry(req, Some(body)).await
    }

    pub(crate) async fn put<T: Serialize>(
        &self,
        path: &str,
        body: &T,
    ) -> Result<Response, SmgError> {
        let req = self.client.put(self.url(path));
        self.send_with_retry(req, Some(body)).await
    }

    pub(crate) async fn delete(&self, path: &str) -> Result<Response, SmgError> {
        let req = self.client.delete(self.url(path));
        self.send_with_retry(req, None::<()>).await
    }

    /// Streaming requests are not retried because once the server starts generating tokens the
    /// response cannot be replayed.
    pub(crate) async fn post_stream<T: Serialize>(
        &self,
        path: &str,
        body: &T,
    ) -> Result<Response, SmgError> {
        let resp = self.client.post(self.url(path)).json(body).send().await?;
        check_status(resp).await
    }

    async fn send_with_retry<T: Serialize>(
        &self,
        builder: RequestBuilder,
        body: Option<T>,
    ) -> Result<Response, SmgError> {
        let mut last_err = None;

        for attempt in 0..=self.config.max_retries {
            let req = match &body {
                Some(b) => builder
                    .try_clone()
                    .ok_or_else(|| SmgError::Stream("request cannot be cloned".into()))?
                    .json(b),
                None => builder
                    .try_clone()
                    .ok_or_else(|| SmgError::Stream("request cannot be cloned".into()))?,
            };

            match req.send().await {
                Ok(resp) => {
                    let status = resp.status().as_u16();
                    if RETRYABLE_STATUSES.contains(&status) && attempt < self.config.max_retries {
                        let delay = match parse_retry_after(resp.headers()) {
                            RetryAfter::Wait(delay) => delay,
                            RetryAfter::Absent => backoff_delay(attempt),
                            RetryAfter::TooLong => return check_status(resp).await,
                        };

                        let body_text = resp.text().await.unwrap_or_default();
                        last_err = Some(SmgError::from_status(status, &body_text));
                        tokio::time::sleep(delay).await;
                        continue;
                    }
                    return check_status(resp).await;
                }
                Err(e) => {
                    if attempt < self.config.max_retries && is_retryable_error(&e) {
                        last_err = Some(SmgError::Connection(e));
                        tokio::time::sleep(backoff_delay(attempt)).await;
                        continue;
                    }
                    return Err(SmgError::Connection(e));
                }
            }
        }

        Err(last_err.unwrap_or_else(|| SmgError::Stream("max retries exceeded".into())))
    }
}

async fn check_status(resp: Response) -> Result<Response, SmgError> {
    let status = resp.status().as_u16();
    if (200..300).contains(&status) {
        return Ok(resp);
    }
    let body = resp.text().await.unwrap_or_default();
    Err(SmgError::from_status(status, &body))
}

fn parse_retry_after(headers: &reqwest::header::HeaderMap) -> RetryAfter {
    let Some(secs) = headers
        .get("retry-after")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|&v| v.is_finite() && v >= 0.0)
    else {
        return RetryAfter::Absent;
    };
    match std::time::Duration::try_from_secs_f64(secs) {
        Ok(delay) if delay <= MAX_RETRY_AFTER => RetryAfter::Wait(delay),
        _ => RetryAfter::TooLong,
    }
}

fn backoff_delay(attempt: u32) -> std::time::Duration {
    let base_ms = 500u64.saturating_mul(2u64.saturating_pow(attempt));
    let capped_ms = base_ms.min(30_000);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .subsec_nanos() as u64;
    let jitter_ms = nanos % (capped_ms / 2 + 1);
    std::time::Duration::from_millis((capped_ms + jitter_ms).min(30_000))
}

fn is_retryable_error(err: &reqwest::Error) -> bool {
    err.is_connect() || err.is_timeout()
}

fn query_url(url: &str, query: &[(&str, String)]) -> Result<reqwest::Url, SmgError> {
    reqwest::Url::parse_with_params(url, query)
        .map_err(|e| SmgError::Stream(format!("invalid request url: {e}")))
}

#[cfg(test)]
#[path = "../tests/unit/transport/tests.rs"]
mod tests;
