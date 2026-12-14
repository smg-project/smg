//! Canonical tenant identity and per-request metadata for serving paths.

use std::{
    fmt::{self, Write as _},
    net::{IpAddr, Ipv4Addr},
    sync::{Arc, LazyLock},
};

pub const DEFAULT_TENANT_HEADER_NAME: &str = "x-smg-tenant-id";

/// Byte limit for tenant IDs from trusted headers or tenant API keys. With `header:` or `auth:`,
/// each key must fit the 255-byte SQL column on every response and conversation.
pub const MAX_TENANT_ID_LEN: usize = 200;
const HEX_DIGITS: &[u8; 16] = b"0123456789abcdef";

#[derive(Debug, Clone, Hash, Eq, PartialEq)]
pub enum TenantIdentity {
    Authenticated(Arc<str>),
    Header(Arc<str>),
    IpAddress(IpAddr),
    Anonymous,
    Explicit(Arc<str>),
}

impl TenantIdentity {
    /// Serving IDs need one allocation for a prefixed key. Anonymous and explicit keys reuse
    /// shared text.
    #[must_use]
    pub fn into_key(self) -> TenantKey {
        match self {
            Self::Authenticated(id) => prefixed_key("auth:", &id),
            Self::Header(id) => prefixed_key("header:", &id),
            Self::IpAddress(IpAddr::V4(addr)) => ipv4_key(addr),
            Self::IpAddress(addr) => prefixed_key("ip:", &addr),
            Self::Anonymous => ANONYMOUS_TENANT_KEY.clone(),
            Self::Explicit(key) => TenantKey::from(key),
        }
    }
}

static ANONYMOUS_TENANT_KEY: LazyLock<TenantKey> = LazyLock::new(|| TenantKey::new("anonymous"));

/// Serving IDs up to [`MAX_TENANT_ID_LEN`] bytes fit on the stack with their prefix.
/// Longer text that overflows the buffer falls back to a `String`.
fn prefixed_key(prefix: &str, id: &dyn fmt::Display) -> TenantKey {
    let mut text = StackText::<256>::default();
    if write!(text, "{prefix}{id}").is_ok() {
        if let Some(text) = text.as_str() {
            return TenantKey::new(text);
        }
    }
    TenantKey::from(format!("{prefix}{id}"))
}

const IPV4_KEY_LEN: usize = "ip:255.255.255.255".len();

/// Match [`prefixed_key`] for `ip:<a.b.c.d>` without paying formatting costs on the common
/// path for requests with no named tenant.
fn ipv4_key(addr: Ipv4Addr) -> TenantKey {
    let mut text = [0u8; IPV4_KEY_LEN];
    text[..3].copy_from_slice(b"ip:");
    let mut len = 3;
    for (i, octet) in addr.octets().into_iter().enumerate() {
        if i > 0 {
            text[len] = b'.';
            len += 1;
        }
        if octet >= 100 {
            text[len] = b'0' + octet / 100;
            len += 1;
        }
        if octet >= 10 {
            text[len] = b'0' + octet / 10 % 10;
            len += 1;
        }
        text[len] = b'0' + octet % 10;
        len += 1;
    }
    match std::str::from_utf8(&text[..len]) {
        Ok(text) => TenantKey::new(text),
        Err(_) => prefixed_key("ip:", &addr),
    }
}

/// `write_str` copies whole UTF-8 strings and fails on overflow without changing the buffer.
struct StackText<const N: usize> {
    bytes: [u8; N],
    len: usize,
}

impl<const N: usize> Default for StackText<N> {
    fn default() -> Self {
        Self {
            bytes: [0; N],
            len: 0,
        }
    }
}

impl<const N: usize> StackText<N> {
    fn as_str(&self) -> Option<&str> {
        std::str::from_utf8(&self.bytes[..self.len]).ok()
    }
}

impl<const N: usize> fmt::Write for StackText<N> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let end = self
            .len
            .checked_add(s.len())
            .filter(|end| *end <= N)
            .ok_or(fmt::Error)?;
        self.bytes[self.len..end].copy_from_slice(s.as_bytes());
        self.len = end;
        Ok(())
    }
}

pub use smg_external_router::tenant::{storage_tenant, RouteRequestMeta, TenantKey};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DataPlaneCaller {
    tenant_key: TenantKey,
    named_tenant_id: Option<Arc<str>>,
}

impl DataPlaneCaller {
    #[must_use]
    pub fn new(tenant_key: TenantKey) -> Self {
        Self {
            tenant_key,
            named_tenant_id: None,
        }
    }

    #[must_use]
    pub fn with_named_tenant(tenant_key: TenantKey, tenant_id: Arc<str>) -> Self {
        Self {
            tenant_key,
            named_tenant_id: Some(tenant_id),
        }
    }

    #[must_use]
    pub fn tenant_key(&self) -> &TenantKey {
        &self.tenant_key
    }

    #[must_use]
    pub fn named_tenant_id(&self) -> Option<&Arc<str>> {
        self.named_tenant_id.as_ref()
    }
}

/// [`RouteRequestMeta`] carries this configured ID only for callers authenticated through
/// `tenant_api_keys`, keeping tenant metrics bounded. Shared `--api-key`, header, IP and
/// anonymous callers have no such extension.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthenticatedTenantId(Arc<str>);

impl AuthenticatedTenantId {
    #[must_use]
    pub fn new(id: Arc<str>) -> Self {
        Self(id)
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    #[must_use]
    pub fn arc(&self) -> &Arc<str> {
        &self.0
    }
}

#[derive(Debug, Clone, thiserror::Error, PartialEq, Eq)]
pub enum TenantResolutionError {
    #[error("admin routes require an explicit target tenant id")]
    MissingTargetTenant,
}

#[must_use]
pub fn canonical_tenant_key(identity: TenantIdentity) -> TenantKey {
    identity.into_key()
}

/// Whether `key` has a serving request's form (`auth:<id>`, `header:<value>`,
/// `ip:<address>` or `anonymous`). Only admin routes take explicit keys.
/// Callers must check header trust separately.
#[must_use]
pub fn is_canonical_serving_tenant_key(key: &str) -> bool {
    if key == "anonymous" {
        return true;
    }
    let valid_id = |id: &str| !id.is_empty() && id.len() <= MAX_TENANT_ID_LEN && id.trim() == id;
    if let Some(id) = key.strip_prefix("auth:") {
        return valid_id(id);
    }
    if let Some(id) = key.strip_prefix("header:") {
        // Match trimmed `HeaderValue::to_str()` output (HTAB or 0x20..=0x7E).
        return valid_id(id) && id.bytes().all(|b| b == b'\t' || (0x20..=0x7e).contains(&b));
    }
    if let Some(addr) = key.strip_prefix("ip:") {
        // `parse()` also accepts forms `into_key()` never emits, such as expanded IPv6.
        return addr
            .parse::<IpAddr>()
            .is_ok_and(|parsed| parsed.to_string() == addr);
    }
    false
}

/// Serving requests produce `header:` keys only with `tenant_resolution.trust_tenant_header`.
/// At startup, rate limit files and policy `match.tenant` must reject this prefix otherwise.
#[must_use]
pub fn is_header_tenant_key(key: &str) -> bool {
    key.starts_with("header:")
}

#[inline]
#[must_use]
pub fn authenticated_tenant_key_from_sha256(hash: [u8; 32]) -> TenantKey {
    let mut key = String::with_capacity(5 + hash.len() * 2);
    key.push_str("auth:");
    for byte in hash {
        key.push(HEX_DIGITS[(byte >> 4) as usize] as char);
        key.push(HEX_DIGITS[(byte & 0x0f) as usize] as char);
    }
    TenantKey::from(key)
}

pub fn resolve_admin_target_tenant_key(
    tenant_key: &str,
) -> Result<TenantKey, TenantResolutionError> {
    let tenant_key = tenant_key.trim();
    if tenant_key.is_empty() {
        return Err(TenantResolutionError::MissingTargetTenant);
    }

    Ok(canonical_tenant_key(TenantIdentity::Explicit(Arc::from(
        tenant_key,
    ))))
}

pub fn resolve_admin_target_tenant_id(
    tenant_key: &str,
) -> Result<RouteRequestMeta, TenantResolutionError> {
    resolve_admin_target_tenant_key(tenant_key).map(RouteRequestMeta::new)
}

#[cfg(test)]
#[path = "../../tests/unit/tenant/tests.rs"]
mod tests;
