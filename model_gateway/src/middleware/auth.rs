//! SHA-256 makes similar bearer tokens yield unrelated lookup keys. That prevents byte-by-byte
//! inference of the raw token from lookup timing even without a constant-time comparison.
//!
//! Behind [`auth_middleware`], a matched gateway key identifies the caller and must never reach
//! an upstream as the caller's credential. HTTP and PD routers and external providers use the
//! caller's header if present, otherwise the upstream's configured key, if any. Public GET
//! proxies for model info, server info and health bypass this middleware. They forward the
//! caller's header and add no credentials of their own.

use std::{
    collections::{HashMap, HashSet},
    fmt::Write as _,
    sync::Arc,
};

use arc_swap::ArcSwap;
use axum::{
    body::Body,
    extract::{Request, State},
    http::{header, HeaderMap, StatusCode},
    middleware::Next,
    response::{IntoResponse, Response},
    Json,
};
use serde_json::json;
use sha2::{Digest, Sha256};
use smg_auth::bearer_token;

use super::logging::AccessLogRecord;
use crate::{
    config::TenantApiKeyEntry,
    tenant::{authenticated_tenant_key_from_sha256, DataPlaneCaller, TenantIdentity, TenantKey},
};

/// Only keys from `tenant_api_keys` carry a configured tenant ID alongside the canonical key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AuthKeyEntry {
    tenant_key: TenantKey,
    named_tenant_id: Option<Arc<str>>,
}

/// Axum clones the shared map handle per request at constant cost. Key file reloads swap
/// in a whole map built the same way as at startup.
#[derive(Clone)]
pub struct AuthConfig {
    keys: Arc<ArcSwap<HashMap<[u8; 32], AuthKeyEntry>>>,
}

impl AuthConfig {
    /// A shared key gives callers one hash-derived identity. See [`Self::with_tenant_keys`].
    pub fn new(api_key: Option<String>) -> Self {
        Self::with_tenant_keys(api_key, &[])
    }

    /// Each tenant key adds an `auth:<tenant_id>` identity alongside the optional shared key.
    pub fn with_tenant_keys(
        api_key: Option<String>,
        tenant_api_keys: &[TenantApiKeyEntry],
    ) -> Self {
        Self {
            keys: Arc::new(ArcSwap::from_pointee(Self::key_map(
                api_key,
                tenant_api_keys,
            ))),
        }
    }

    pub(crate) fn key_map(
        api_key: Option<String>,
        tenant_api_keys: &[TenantApiKeyEntry],
    ) -> HashMap<[u8; 32], AuthKeyEntry> {
        let mut keys = HashMap::with_capacity(tenant_api_keys.len() + 1);

        if let Some(key) = api_key {
            let key_hash = hash_key(&key);
            keys.insert(
                key_hash,
                AuthKeyEntry {
                    tenant_key: authenticated_tenant_key_from_sha256(key_hash),
                    named_tenant_id: None,
                },
            );
        }

        for entry in tenant_api_keys {
            let tenant_id: Arc<str> = entry.tenant_id.as_str().into();
            keys.insert(
                hash_key(&entry.key),
                AuthKeyEntry {
                    tenant_key: TenantIdentity::Authenticated(Arc::clone(&tenant_id)).into_key(),
                    named_tenant_id: Some(tenant_id),
                },
            );
        }

        keys
    }

    /// Returns the old map. Requests that already took it finish under it.
    pub(crate) fn replace(
        &self,
        keys: HashMap<[u8; 32], AuthKeyEntry>,
    ) -> Arc<HashMap<[u8; 32], AuthKeyEntry>> {
        self.keys.swap(Arc::new(keys))
    }

    pub(crate) fn tenant_keys(&self) -> HashSet<TenantKey> {
        let keys = self.keys.load();
        keys.values()
            .map(|entry| entry.tenant_key.clone())
            .collect()
    }

    /// With no keys, [`auth_middleware`] passes every request through.
    pub fn is_enabled(&self) -> bool {
        !self.keys.load().is_empty()
    }

    /// Resolve the bearer against the current key map without consuming it.
    pub(crate) fn require_tenant(&self, headers: &HeaderMap) -> Result<TenantKey, Response> {
        let hash = bearer_hash(headers);
        let keys = self.keys.load();
        hash.as_ref()
            .and_then(|hash| keys.get(hash))
            .map(|entry| entry.tenant_key.clone())
            .ok_or_else(|| unauthorized(hash.is_some()))
    }

    /// Checks both shared and tenant keys. The `/v1/models` BYOK path must never forward either
    /// as a caller's provider credential.
    pub fn contains_token(&self, token: &str) -> bool {
        self.keys.load().contains_key(&hash_key(token))
    }
}

fn bearer_hash(headers: &HeaderMap) -> Option<[u8; 32]> {
    headers
        .get(header::AUTHORIZATION)
        .and_then(|h| h.to_str().ok())
        .and_then(bearer_token)
        .map(hash_key)
}

fn hash_key(key: &str) -> [u8; 32] {
    Sha256::digest(key.as_bytes()).into()
}

/// The access log and config view use the first 16 SHA-256 hex digits to avoid exposing the key.
pub fn key_fingerprint(key: &str) -> String {
    fingerprint_of(&hash_key(key))
}

/// [`key_fingerprint`] of a key already hashed.
pub(crate) fn fingerprint_of(key_hash: &[u8; 32]) -> String {
    let mut id = String::with_capacity(16);
    for byte in &key_hash[..8] {
        // Writing into a String cannot fail.
        let _ = write!(id, "{byte:02x}");
    }
    id
}

/// SDKs may repeat the gateway key in `x-api-key` (Messages) or `x-goog-api-key` (Gemini).
const PROVIDER_KEY_HEADERS: [&str; 2] = ["x-api-key", "x-goog-api-key"];

/// With keys configured, reject missing or unknown bearers. On success, remove `Authorization`
/// and store [`DataPlaneCaller`] in request extensions. Remove a provider header in full if
/// any trimmed text value matches a gateway key. Otherwise the caller's provider key stays.
pub async fn auth_middleware(
    State(auth_config): State<AuthConfig>,
    mut request: Request<Body>,
    next: Next,
) -> Response {
    // Use one map for authentication and header removal. Drop the guard before the inner call.
    // Holding a fast load slot across a stream can force later loads on this thread to use
    // the shared reference count, even for other `ArcSwap` instances.
    let keys = auth_config.keys.load();
    if !keys.is_empty() {
        let token_hash = bearer_hash(request.headers());

        let entry = token_hash.as_ref().and_then(|hash| keys.get(hash));

        let Some(entry) = entry else {
            return unauthorized(token_hash.is_some());
        };

        if let (Some(record), Some(hash)) = (
            request.extensions().get::<AccessLogRecord>(),
            token_hash.as_ref(),
        ) {
            record.key_id(hash);
        }

        let caller = match entry.named_tenant_id.as_ref() {
            Some(tenant_id) => {
                DataPlaneCaller::with_named_tenant(entry.tenant_key.clone(), Arc::clone(tenant_id))
            }
            None => DataPlaneCaller::new(entry.tenant_key.clone()),
        };
        request.extensions_mut().insert(caller);
        request.headers_mut().remove(header::AUTHORIZATION);
        for name in PROVIDER_KEY_HEADERS {
            let is_a_gateway_key = request
                .headers()
                .get_all(name)
                .iter()
                .filter_map(|value| value.to_str().ok())
                .any(|value| keys.contains_key(&hash_key(value.trim())));
            if is_a_gateway_key {
                request.headers_mut().remove(name);
            }
        }
    }
    drop(keys);

    next.run(request).await
}

/// Always return 401 for routes that must stay closed even with no keys configured.
pub async fn deny_all_middleware(request: Request<Body>, _next: Next) -> Response {
    let token_presented = request
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|h| h.to_str().ok())
        .and_then(bearer_token)
        .is_some();
    unauthorized(token_presented)
}

/// Distinguishes a serving-plane 401 from an upstream provider's 401.
#[derive(Clone)]
pub(crate) struct ServingAuthRejected;

/// Send the RFC 6750 challenge, adding `invalid_token` only for a presented, rejected bearer.
/// The OpenAI error body gives SDK clients a message to display.
fn unauthorized(token_presented: bool) -> Response {
    let (challenge, message) = if token_presented {
        (
            "Bearer realm=\"data-plane\", error=\"invalid_token\"",
            "Invalid API key",
        )
    } else {
        (
            "Bearer realm=\"data-plane\"",
            "Missing API key: send it as `Authorization: Bearer <key>`",
        )
    };
    let mut response = (
        StatusCode::UNAUTHORIZED,
        [(header::WWW_AUTHENTICATE, challenge)],
        Json(json!({
            "error": {
                "message": message,
                "type": "invalid_request_error",
                "param": null,
                "code": "invalid_api_key",
            }
        })),
    )
        .into_response();
    response.extensions_mut().insert(ServingAuthRejected);
    response
}

#[cfg(test)]
#[path = "../../tests/unit/middleware/auth/tests.rs"]
mod tests;
