//! Structured control plane events for security monitoring and compliance.
//! One switch controls both events on `smg::audit`. `control_plane_audit` records admission
//! or refusal before the handler. For methods other than GET and HEAD, see
//! [`AuditLogger::log_outcome`] for the mutation result.

use axum::response::Response;
use chrono::{DateTime, Utc};
use http::StatusCode;
use serde::Serialize;
use tracing::{info, span, Level};

use crate::config::Role;

/// Limit input characters to guard against log flooding.
const MAX_SANITIZED_LENGTH: usize = 1024;

/// Escape control characters to prevent log injection.
fn sanitize_for_log(input: &str) -> String {
    let mut result = String::with_capacity(input.len().min(MAX_SANITIZED_LENGTH));

    for ch in input.chars().take(MAX_SANITIZED_LENGTH) {
        match ch {
            '\n' => result.push_str("\\n"),
            '\r' => result.push_str("\\r"),
            '\t' => result.push_str("\\t"),
            '\\' => result.push_str("\\\\"),
            c if c.is_control() => {
                result.push_str(&format!("\\x{:02x}", c as u32));
            }
            c => result.push(c),
        }
    }

    if input.len() > MAX_SANITIZED_LENGTH {
        result.push_str("...[TRUNCATED]");
    }

    result
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum AuditOutcome {
    /// Admitted request or successful mutation.
    Success,
    /// Authentication or authorization failure.
    Denied,
    /// Mutation failure. See [`AuditLogger::log_outcome`].
    Failed,
}

impl std::fmt::Display for AuditOutcome {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AuditOutcome::Success => write!(f, "success"),
            AuditOutcome::Denied => write!(f, "denied"),
            AuditOutcome::Failed => write!(f, "failed"),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct AuditEvent {
    pub timestamp: DateTime<Utc>,

    /// Subject ID, API key ID or `unauthenticated`.
    pub principal: String,

    /// `jwt` or `api_key` for a known principal, `none` for an authentication failure.
    pub auth_method: String,

    pub role: Role,

    pub method: String,

    pub path: String,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub resource: Option<String>,

    pub outcome: AuditOutcome,

    /// HTTP status on the mutation outcome only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<u16>,

    /// Request ID for correlation
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,

    /// Additional details or error message
    #[serde(skip_serializing_if = "Option::is_none")]
    pub details: Option<String>,
}

#[derive(Debug, Clone)]
pub struct AuditContext<'a> {
    pub principal: &'a str,
    pub auth_method: &'a str,
    pub role: Role,
    pub method: &'a str,
    pub path: &'a str,
    pub request_id: Option<&'a str>,
}

impl<'a> AuditContext<'a> {
    pub fn new(
        principal: &'a str,
        auth_method: &'a str,
        role: Role,
        method: &'a str,
        path: &'a str,
        request_id: Option<&'a str>,
    ) -> Self {
        Self {
            principal,
            auth_method,
            role,
            method,
            path,
            request_id,
        }
    }
}

/// Use [`AuditResource::name`] to attach a resource ID (e.g. worker ID, tokenizer ID or
/// module UUID) to a mutation response. Otherwise the audit uses the path alone.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuditResource(pub String);

impl AuditResource {
    pub fn name(mut response: Response, resource: impl Into<String>) -> Response {
        response.extensions_mut().insert(Self(resource.into()));
        response
    }
}

impl AuditEvent {
    fn from_context(
        ctx: &AuditContext<'_>,
        outcome: AuditOutcome,
        resource: Option<&str>,
        details: Option<&str>,
    ) -> Self {
        Self {
            timestamp: Utc::now(),
            principal: sanitize_for_log(ctx.principal),
            auth_method: sanitize_for_log(ctx.auth_method),
            role: ctx.role,
            method: sanitize_for_log(ctx.method),
            path: sanitize_for_log(ctx.path),
            resource: resource.map(sanitize_for_log),
            outcome,
            status: None,
            request_id: ctx.request_id.map(sanitize_for_log),
            details: details.map(sanitize_for_log),
        }
    }

    fn unauthenticated(method: &str, path: &str, reason: &str, request_id: Option<&str>) -> Self {
        Self {
            timestamp: Utc::now(),
            principal: "unauthenticated".to_string(),
            auth_method: "none".to_string(),
            role: Role::User,
            method: sanitize_for_log(method),
            path: sanitize_for_log(path),
            resource: None,
            outcome: AuditOutcome::Denied,
            status: None,
            request_id: request_id.map(sanitize_for_log),
            details: Some(sanitize_for_log(reason)),
        }
    }
}

#[derive(Clone, Default)]
pub struct AuditLogger {
    enabled: bool,
}

impl AuditLogger {
    pub fn new(enabled: bool) -> Self {
        Self { enabled }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Emit the admission or refusal event when auditing is enabled.
    pub fn log(&self, event: &AuditEvent) {
        self.emit(event, "control_plane_audit");
    }

    /// If enabled, log the status and any named [`AuditResource`] after the handler replies.
    /// The `control_plane_mutation` outcome is `success` for 2xx and `failed` otherwise.
    pub fn log_outcome(&self, ctx: &AuditContext<'_>, status: StatusCode, resource: Option<&str>) {
        let outcome = if status.is_success() {
            AuditOutcome::Success
        } else {
            AuditOutcome::Failed
        };
        let mut event = AuditEvent::from_context(ctx, outcome, resource, None);
        event.status = Some(status.as_u16());
        self.emit(&event, "control_plane_mutation");
    }

    fn emit(&self, event: &AuditEvent, name: &str) {
        if !self.enabled {
            return;
        }

        let _span = span!(
            Level::INFO,
            "audit",
            principal = %event.principal,
            auth_method = %event.auth_method,
            role = %event.role,
            method = %event.method,
            path = %event.path,
            outcome = %event.outcome,
        )
        .entered();

        // Keep optional values plain and omit absent fields. Using `?` would put Rust
        // debug output like `Some("req-1")` or `None` in the JSON log.
        info!(
            target: "smg::audit",
            timestamp = %event.timestamp.to_rfc3339(),
            principal = %event.principal,
            auth_method = %event.auth_method,
            role = %event.role,
            method = %event.method,
            path = %event.path,
            resource = event.resource.as_deref(),
            outcome = %event.outcome,
            status = event.status,
            request_id = event.request_id.as_deref(),
            details = event.details.as_deref(),
            "{name}"
        );
    }

    pub fn log_success(&self, ctx: &AuditContext<'_>, resource: Option<&str>) {
        self.log(&AuditEvent::from_context(
            ctx,
            AuditOutcome::Success,
            resource,
            None,
        ));
    }

    pub fn log_denied(&self, ctx: &AuditContext<'_>, reason: &str) {
        self.log(&AuditEvent::from_context(
            ctx,
            AuditOutcome::Denied,
            None,
            Some(reason),
        ));
    }

    /// Log an authentication failure (before principal is known).
    pub fn log_auth_failure(
        &self,
        method: &str,
        path: &str,
        reason: &str,
        request_id: Option<&str>,
    ) {
        self.log(&AuditEvent::unauthenticated(
            method, path, reason, request_id,
        ));
    }
}

#[cfg(test)]
#[path = "../tests/unit/audit/tests.rs"]
pub(crate) mod tests;
