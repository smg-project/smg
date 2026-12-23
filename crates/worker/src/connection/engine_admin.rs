use std::{sync::Arc, time::Duration};

use reqwest::StatusCode;

use super::engine::{AdminAnswer, EngineConnection};
use crate::identity::error::{WorkerError, WorkerResult};

/// Matches the gRPC client's local flush deadline.
pub(crate) const FLUSH_HTTP_TIMEOUT: Duration = Duration::from_secs(45);

/// Stopping a profile can take long while the backend serializes large traces; matches the gRPC
/// client's profile deadline.
pub(crate) const PROFILE_HTTP_TIMEOUT: Duration = Duration::from_secs(630);

pub(crate) fn failed(url: &str, operation: &str, reason: String) -> WorkerError {
    WorkerError::OperationFailed {
        url: url.to_string(),
        operation: operation.to_string(),
        reason,
    }
}

pub(crate) enum AdminHttpPostError {
    RankLocal(WorkerError),
    Terminal(WorkerError),
}

pub(crate) async fn admin_http_post_classified(
    client: &reqwest::Client,
    url: String,
    api_key: Option<&String>,
    body: Option<&serde_json::Value>,
    operation: &str,
    timeout: Duration,
) -> Result<(), AdminHttpPostError> {
    let mut req = client.post(&url).timeout(timeout);
    if let Some(key) = api_key {
        req = req.bearer_auth(key);
    }
    if let Some(body) = body {
        req = req.json(body);
    }
    match req.send().await {
        Ok(resp) if resp.status().is_success() => Ok(()),
        Ok(resp) => {
            let err = failed(&url, operation, format!("HTTP {}", resp.status()));
            if matches!(
                resp.status(),
                StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN
            ) {
                Err(AdminHttpPostError::RankLocal(err))
            } else {
                Err(AdminHttpPostError::Terminal(err))
            }
        }
        Err(e) => {
            let is_builder = e.is_builder();
            let err = failed(&url, operation, e.without_url().to_string());
            if is_builder {
                Err(AdminHttpPostError::RankLocal(err))
            } else {
                Err(AdminHttpPostError::Terminal(err))
            }
        }
    }
}

pub(crate) async fn admin_http_post(
    client: &reqwest::Client,
    url: String,
    api_key: Option<&String>,
    body: Option<serde_json::Value>,
    operation: &str,
    timeout: Duration,
) -> WorkerResult<()> {
    admin_http_post_classified(client, url, api_key, body.as_ref(), operation, timeout)
        .await
        .map_err(|e| match e {
            AdminHttpPostError::RankLocal(err) | AdminHttpPostError::Terminal(err) => err,
        })
}

pub(crate) fn no_backend_client(url: &str, operation: &str) -> WorkerError {
    failed(url, operation, "no backend client available".to_string())
}

fn require_backend_client(
    url: &str,
    operation: &str,
    client: Option<Arc<dyn EngineConnection>>,
) -> WorkerResult<Arc<dyn EngineConnection>> {
    client.ok_or_else(|| no_backend_client(url, operation))
}

fn zmq_admin_unsupported(url: &str, operation: &str) -> WorkerError {
    failed(
        url,
        operation,
        format!("{operation} is not supported over this engine's ZMQ wire"),
    )
}

pub(crate) fn admin_backend_client(
    url: &str,
    operation: &str,
    client: Option<Arc<dyn EngineConnection>>,
) -> WorkerResult<Arc<dyn EngineConnection>> {
    let client = require_backend_client(url, operation, client)?;
    if !client.carries_admin_calls() {
        return Err(zmq_admin_unsupported(url, operation));
    }
    Ok(client)
}

pub(crate) fn admin_grpc_result(
    url: &str,
    operation: &str,
    result: Result<AdminAnswer, tonic::Status>,
) -> WorkerResult<()> {
    match result {
        Ok(AdminAnswer { success: true, .. }) => Ok(()),
        Ok(AdminAnswer { message, .. }) => Err(failed(
            url,
            operation,
            if message.is_empty() {
                "backend reported failure".to_string()
            } else {
                message
            },
        )),
        Err(status) => Err(failed(url, operation, status.to_string())),
    }
}
