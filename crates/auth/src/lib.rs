//! Authentication and authorization for control plane APIs: JWT/OIDC, API keys with roles, audit
//! logging and middleware.

mod audit;
mod config;
mod error;
mod jwks;
mod jwt;
mod middleware;

pub use audit::{AuditEvent, AuditLogger, AuditOutcome, AuditResource};
pub use config::{ApiKeyEntry, ApiKeyMatch, ApiKeySet, ControlPlaneAuthConfig, JwtConfig, Role};
pub use error::JwtValidatorError;
pub use jwt::JwtValidator;
pub use middleware::{
    bearer_token, control_plane_auth_middleware, AuthMethod, ControlPlaneAuthState, MutationHold,
    Principal, PrincipalExt,
};

/// Request ID for correlation in audit logs.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct RequestId(pub String);
