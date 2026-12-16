//! Control plane authentication and authorization with JWT/OIDC tokens and API keys.

use std::sync::Arc;

use axum::{
    body::Body,
    extract::{Request, State},
    http::{header, StatusCode},
    middleware::Next,
    response::{IntoResponse, Response},
};
use tracing::{debug, error, info, instrument::WithSubscriber, warn, Dispatch, Instrument};

use crate::{
    audit::{AuditContext, AuditLogger, AuditResource},
    config::{ApiKeySet, ControlPlaneAuthConfig, Role},
    jwt::JwtValidator,
    RequestId,
};

#[derive(Debug, Clone)]
pub struct Principal {
    /// JWT subject (possibly an email, preferred username or `unknown`) or API key ID.
    pub id: String,

    /// Display name if available
    pub name: Option<String>,

    pub auth_method: AuthMethod,

    pub role: Role,
}

#[derive(Debug, Clone)]
pub enum AuthMethod {
    /// JWT/OIDC token from external IDP
    Jwt { issuer: String },
    /// API key for service accounts
    ApiKey { key_id: String },
}

impl std::fmt::Display for AuthMethod {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AuthMethod::Jwt { issuer } => write!(f, "jwt:{issuer}"),
            AuthMethod::ApiKey { key_id } => write!(f, "api_key:{key_id}"),
        }
    }
}

impl AuthMethod {
    /// The method's name in the audit lines and logs: `jwt` or `api_key`.
    fn kind(&self) -> &'static str {
        match self {
            AuthMethod::Jwt { .. } => "jwt",
            AuthMethod::ApiKey { .. } => "api_key",
        }
    }
}

/// Extension trait for extracting Principal from request extensions.
pub trait PrincipalExt {
    fn principal(&self) -> Option<&Principal>;
}

impl<B> PrincipalExt for http::Request<B> {
    fn principal(&self) -> Option<&Principal> {
        self.extensions().get::<Principal>()
    }
}

#[derive(Clone)]
pub struct ControlPlaneAuthState {
    /// Configuration at startup.
    pub config: ControlPlaneAuthConfig,

    /// Starts with the configured keys and follows key file reloads.
    pub keys: ApiKeySet,

    /// [`Self::try_init`] leaves this unset if JWT is unconfigured or fails to initialize.
    pub jwt_validator: Option<Arc<JwtValidator>>,

    pub audit_logger: AuditLogger,

    /// Reads that expose information reserved for admins. See [`Self::with_admin_only_reads`].
    pub admin_only_reads: &'static [&'static str],

    /// Optional hold for each audited mutation. See [`Self::with_mutation_hold`].
    pub mutation_hold: Option<Arc<dyn Fn() -> MutationHold + Send + Sync>>,
}

/// A guard whose drop releases whatever the gateway waits on during shutdown.
pub type MutationHold = Box<dyn std::any::Any + Send>;

impl ControlPlaneAuthState {
    pub fn new(config: ControlPlaneAuthConfig, jwt_validator: Option<Arc<JwtValidator>>) -> Self {
        let audit_logger = AuditLogger::new(config.audit_enabled);
        let keys = ApiKeySet::new(config.api_keys.clone());
        Self {
            config,
            keys,
            jwt_validator,
            audit_logger,
            admin_only_reads: &[],
            mutation_hold: None,
        }
    }

    /// Set the paths where even GET and HEAD require `Admin` when attaching the layer.
    #[must_use]
    pub fn with_admin_only_reads(mut self, paths: &'static [&'static str]) -> Self {
        self.admin_only_reads = paths;
        self
    }

    /// Each admitted, audited mutation keeps the guard from `take` through outcome logging.
    /// Supply a guard on the in-flight count so shutdown waits even if the client disconnects.
    #[must_use]
    pub fn with_mutation_hold(
        mut self,
        take: impl Fn() -> MutationHold + Send + Sync + 'static,
    ) -> Self {
        self.mutation_hold = Some(Arc::new(take));
        self
    }

    fn is_admin_only_read(&self, path: &str) -> bool {
        self.admin_only_reads.contains(&path)
    }

    pub async fn from_config(
        config: ControlPlaneAuthConfig,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let jwt_validator = if let Some(jwt_config) = &config.jwt {
            Some(Arc::new(
                JwtValidator::from_config(jwt_config.clone()).await?,
            ))
        } else {
            None
        };

        Ok(Self::new(config, jwt_validator))
    }

    /// Returns `None` only for absent or disabled authentication. If JWT initialization
    /// fails, authentication stays mandatory and configured control plane API keys still work.
    /// JWT initialization is not retried. Restart after fixing the configuration or
    /// restoring the identity provider.
    pub async fn try_init(config: Option<&ControlPlaneAuthConfig>) -> Option<Self> {
        let config = config.filter(|c| c.is_enabled())?;

        info!("Initializing control plane authentication...");
        match Self::from_config(config.clone()).await {
            Ok(state) => {
                if config.has_jwt() {
                    info!("Control plane JWT/OIDC authentication enabled");
                }
                if config.has_api_keys() {
                    info!(
                        "Control plane API key authentication enabled ({} keys)",
                        config.api_keys.len()
                    );
                }
                if config.audit_enabled {
                    info!("Control plane audit logging enabled");
                }
                Some(state)
            }
            Err(e) => {
                error!(
                    "Failed to initialize JWT authentication: {}. Control-plane authentication remains required; configured control-plane API keys remain available. Restart to retry JWT initialization.",
                    e
                );
                Some(Self::new(config.clone(), None))
            }
        }
    }

    pub fn is_auth_required(&self) -> bool {
        self.config.is_enabled()
    }
}

fn is_read(method: &str) -> bool {
    matches!(method, "GET" | "HEAD")
}

fn role_allows(role: Role, method: &str, admin_only: bool) -> bool {
    role.is_admin() || (is_read(method) && !admin_only)
}

fn log_auth_success(
    principal: &Principal,
    auth_method: &str,
    method: &str,
    path: &str,
    request_id: Option<&str>,
    audit_logger: &AuditLogger,
) {
    debug!(
        "{} authentication successful for {} with role {:?}",
        auth_method, principal.id, principal.role
    );
    let ctx = AuditContext::new(
        &principal.id,
        auth_method,
        principal.role,
        method,
        path,
        request_id,
    );
    audit_logger.log_success(&ctx, None);
}

/// Extract a nonempty token after a case-insensitive `Bearer` scheme (RFC 7235)
/// and one or more spaces in `Authorization`. Otherwise return `None`.
pub fn bearer_token(header_value: &str) -> Option<&str> {
    let (scheme, rest) = header_value.split_once(' ')?;
    if !scheme.eq_ignore_ascii_case("bearer") {
        return None;
    }
    let token = rest.trim_start_matches(' ');
    (!token.is_empty()).then_some(token)
}

/// Keep audit facts available after the request moves into the handler.
struct Attempt {
    method: String,
    path: String,
    admin_only: bool,
    request_id: Option<String>,
}

impl Attempt {
    fn of(request: &Request<Body>, auth_state: &ControlPlaneAuthState) -> Self {
        let path = request.uri().path();
        Self {
            method: request.method().to_string(),
            admin_only: auth_state.is_admin_only_read(path),
            path: path.to_string(),
            request_id: request.extensions().get::<RequestId>().map(|r| r.0.clone()),
        }
    }

    fn refuse_by_role(
        &self,
        principal_id: &str,
        auth_method: &str,
        role: Role,
        audit_logger: &AuditLogger,
    ) -> Option<Response> {
        let (method, path, admin_only) =
            (self.method.as_str(), self.path.as_str(), self.admin_only);
        let request_id = self.request_id.as_deref();
        if role_allows(role, method, admin_only) {
            return None;
        }

        warn!(
            "{} {} has role {:?} but admin is required for {} {}",
            auth_method, principal_id, role, method, path
        );
        let ctx = AuditContext::new(principal_id, auth_method, role, method, path, request_id);
        audit_logger.log_denied(&ctx, "Admin role required for this control plane operation");

        Some(
            (
                StatusCode::FORBIDDEN,
                "Admin role required for this control plane operation",
            )
                .into_response(),
        )
    }

    /// If enabled, log `reason` before returning the control plane challenge and `detail` in a 401.
    fn unauthorized(&self, audit_logger: &AuditLogger, reason: &str, detail: &str) -> Response {
        audit_logger.log_auth_failure(&self.method, &self.path, reason, self.request_id.as_deref());
        (
            StatusCode::UNAUTHORIZED,
            [("WWW-Authenticate", "Bearer realm=\"control-plane\"")],
            detail.to_string(),
        )
            .into_response()
    }

    /// Run each audited mutation and its [`OutcomeRecord`] in one task so a client
    /// disconnect stops only the wait. Return 500 if joining the task fails.
    async fn admit(
        &self,
        audit_logger: &AuditLogger,
        take_hold: Option<&(dyn Fn() -> MutationHold + Send + Sync)>,
        principal: Principal,
        mut request: Request<Body>,
        next: Next,
    ) -> Response {
        let kind = principal.auth_method.kind();
        if let Some(resp) = self.refuse_by_role(&principal.id, kind, principal.role, audit_logger) {
            return resp;
        }
        log_auth_success(
            &principal,
            kind,
            &self.method,
            &self.path,
            self.request_id.as_deref(),
            audit_logger,
        );
        let outcome = (audit_logger.is_enabled() && !is_read(&self.method))
            .then(|| (principal.id.clone(), principal.role));
        request.extensions_mut().insert(principal);
        let Some((principal_id, role)) = outcome else {
            return next.run(request).await;
        };
        let record = OutcomeRecord::new(
            OutcomeFacts {
                principal_id,
                kind,
                role,
                method: self.method.clone(),
                path: self.path.clone(),
                request_id: self.request_id.clone(),
                audit_logger: audit_logger.clone(),
            },
            take_hold.map(|take| take()),
        );
        #[expect(
            clippy::disallowed_methods,
            reason = "the task is the admitted request's own work and ends with the handler's answer; it holds the gateway's in-flight count, so a shutdown drains it before the runtime drops it"
        )]
        let mutation = tokio::spawn(
            async move {
                let response = next.run(request).await;
                let resource = response.extensions().get::<AuditResource>();
                record.answered(response.status(), resource.map(|r| r.0.as_str()));
                response
            }
            .instrument(tracing::Span::current())
            .with_subscriber(tracing::dispatcher::get_default(Dispatch::clone)),
        );
        match mutation.await {
            Ok(response) => response,
            Err(error) => {
                error!(
                    "{} {} ended without an answer: {}",
                    self.method, self.path, error
                );
                StatusCode::INTERNAL_SERVER_ERROR.into_response()
            }
        }
    }
}

struct OutcomeFacts {
    principal_id: String,
    kind: &'static str,
    role: Role,
    method: String,
    path: String,
    request_id: Option<String>,
    audit_logger: AuditLogger,
}

impl OutcomeFacts {
    fn write(&self, status: StatusCode, resource: Option<&str>) {
        let ctx = AuditContext::new(
            &self.principal_id,
            self.kind,
            self.role,
            &self.method,
            &self.path,
            self.request_id.as_deref(),
        );
        self.audit_logger.log_outcome(&ctx, status, resource);
    }
}

/// Record the handler's status and any named resource. Dropping an unwritten record
/// during panic unwinding logs 500 without a resource. If the runtime drops it in
/// flight without a panic, only admission is logged. No 500 went to the client and
/// blocking work may still complete.
struct OutcomeRecord {
    facts: OutcomeFacts,
    written: bool,
    /// Fields drop after `Drop::drop`, so any hold outlives the outcome log even on panic.
    _hold: Option<MutationHold>,
}

impl OutcomeRecord {
    fn new(facts: OutcomeFacts, hold: Option<MutationHold>) -> Self {
        Self {
            facts,
            written: false,
            _hold: hold,
        }
    }

    fn answered(mut self, status: StatusCode, resource: Option<&str>) {
        self.written = true;
        self.facts.write(status, resource);
    }
}

impl Drop for OutcomeRecord {
    fn drop(&mut self) {
        if !self.written && std::thread::panicking() {
            self.facts.write(StatusCode::INTERNAL_SERVER_ERROR, None);
        }
    }
}

/// Without configured authentication, pass requests through unchanged for compatibility.
/// Otherwise require a Bearer token and try JWT validation first when available.
/// If that check fails on a token with three dot-separated parts, return 401 because
/// it is likely a JWT. For other JWT failures or no validator, try configured API keys.
///
/// Authentication failure returns 401. A [`Role`] violation returns 403, including a
/// `User` read restricted by [`ControlPlaneAuthState::with_admin_only_reads`].
/// Handlers receive the authenticated [`Principal`] in request extensions. When enabled,
/// [`AuditLogger`] records admission or denial before the handler and logs mutation
/// responses through [`AuditLogger::log_outcome`].
pub async fn control_plane_auth_middleware(
    State(auth_state): State<ControlPlaneAuthState>,
    request: Request<Body>,
    next: Next,
) -> Response {
    if !auth_state.is_auth_required() {
        return next.run(request).await;
    }

    let attempt = Attempt::of(&request, &auth_state);
    let audit_logger = &auth_state.audit_logger;

    let token = request
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|h| h.to_str().ok())
        .and_then(bearer_token);

    let Some(token) = token else {
        debug!("Missing or invalid Authorization header for control plane API");
        let reason = "Missing or invalid Authorization header";
        return attempt.unauthorized(audit_logger, reason, reason);
    };

    if let Some(jwt_validator) = &auth_state.jwt_validator {
        match jwt_validator.validate(token).await {
            Ok(validated_token) => {
                let principal = Principal {
                    id: validated_token.subject,
                    name: validated_token.name,
                    auth_method: AuthMethod::Jwt {
                        issuer: validated_token.issuer,
                    },
                    role: validated_token.role,
                };
                return attempt
                    .admit(
                        audit_logger,
                        auth_state.mutation_hold.as_deref(),
                        principal,
                        request,
                        next,
                    )
                    .await;
            }
            Err(e) => {
                if token.split('.').count() == 3 {
                    warn!("Invalid JWT provided: {}. Not falling back to API key.", e);
                    let reason = format!("Invalid JWT: {e}");
                    return attempt.unauthorized(audit_logger, &reason, &reason);
                }
                debug!("JWT validation failed: {}, trying API key", e);
            }
        }
    }

    if let Some(api_key_entry) = auth_state.keys.find(token) {
        let principal = Principal {
            id: api_key_entry.id.clone(),
            name: Some(api_key_entry.name.clone()),
            auth_method: AuthMethod::ApiKey {
                key_id: api_key_entry.id.clone(),
            },
            role: api_key_entry.role,
        };
        return attempt
            .admit(
                audit_logger,
                auth_state.mutation_hold.as_deref(),
                principal,
                request,
                next,
            )
            .await;
    }

    debug!("Control plane authentication failed: invalid token");
    attempt.unauthorized(
        audit_logger,
        "Invalid token",
        "Invalid authentication token",
    )
}

#[cfg(test)]
#[path = "../tests/unit/middleware/tests.rs"]
mod tests;
