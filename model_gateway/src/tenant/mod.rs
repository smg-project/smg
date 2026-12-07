//! Canonical tenant identity and per-request metadata for serving paths.

use std::{
    fmt::{self, Write as _},
    net::{IpAddr, Ipv4Addr},
    sync::{Arc, LazyLock},
};

pub const DEFAULT_TENANT_HEADER_NAME: &str = "x-smg-tenant-id";

/// The longest tenant id accepted from a trusted header or a tenant API key:
/// the canonical key built from it (`header:<id>`, `auth:<id>`) is stored
/// with every response and conversation, in a 255-byte column on the
/// SQL backends.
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
    /// The canonical key, allocated once: a prefixed form is laid out on the
    /// stack and copied into the key's shared text, the anonymous key is one
    /// kept value, an explicit key shares the text it was given.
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

/// The key of a caller the gateway knows nothing about.
static ANONYMOUS_TENANT_KEY: LazyLock<TenantKey> = LazyLock::new(|| TenantKey::new("anonymous"));

/// `<prefix><id>` as one allocation: formatted onto the stack (a serving-path
/// id is at most [`MAX_TENANT_ID_LEN`] bytes), then copied once into the key;
/// a longer text takes the two-step path through a `String`.
fn prefixed_key(prefix: &str, id: &dyn fmt::Display) -> TenantKey {
    let mut text = StackText::<256>::default();
    if write!(text, "{prefix}{id}").is_ok() {
        if let Some(text) = text.as_str() {
            return TenantKey::new(text);
        }
    }
    TenantKey::from(format!("{prefix}{id}"))
}

/// The longest key of an IPv4 caller: `ip:` and four three-digit octets.
const IPV4_KEY_LEN: usize = "ip:255.255.255.255".len();

/// `ip:<a.b.c.d>`, the text [`prefixed_key`] writes for the address, with
/// the octets laid out as digits by hand: every request that names no tenant
/// takes this key, and the format machinery cost about twice the rest of it.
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

/// A fixed-capacity text buffer on the stack, written through [`fmt::Write`];
/// a write past the capacity fails and leaves the buffer as it was.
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
    /// The text written so far (every write copies whole strings, so the
    /// bytes are always a valid text).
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

/// The configured tenant ID of a caller authenticated with a per-tenant API
/// key (`tenant_api_keys`), carried as a [`RouteRequestMeta`] extension for
/// bounded-cardinality tenant observability. Absent for shared `--api-key`,
/// header, IP, and anonymous callers.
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

/// Whether `key` is a form [`TenantIdentity::into_key`] can actually
/// produce for a *serving-path* request — i.e. one of `auth:<non-empty>`,
/// `header:<non-empty>`, `ip:<valid address>`, or exactly `anonymous`.
///
/// Deliberately excludes [`TenantIdentity::Explicit`]'s raw, unprefixed
/// form: that variant is only ever constructed by
/// [`resolve_admin_target_tenant_key`] for admin routes, never by
/// [`middleware::tenant_resolution`](crate::middleware::tenant_resolution)'s
/// serving-path resolver. Any consumer that only ever looks keys up
/// against serving-path-resolved tenants (e.g. rate-limit policy) can use
/// this to catch a key that can never match a real request instead of
/// silently never applying.
#[must_use]
pub fn is_canonical_serving_tenant_key(key: &str) -> bool {
    if key == "anonymous" {
        return true;
    }
    if let Some(id) = key.strip_prefix("auth:") {
        return !id.is_empty();
    }
    if let Some(id) = key.strip_prefix("header:") {
        // Must match what a real header can decode to: trimmed, and
        // within HeaderValue::to_str()'s alphabet (HTAB or 0x20..=0x7E --
        // verified empirically; non-ASCII always fails to_str()).
        return !id.is_empty()
            && id.trim() == id
            && id.bytes().all(|b| b == b'\t' || (0x20..=0x7e).contains(&b));
    }
    if let Some(addr) = key.strip_prefix("ip:") {
        // Must round-trip: parse() accepts non-canonical forms (e.g.
        // expanded IPv6) that into_key() would never produce.
        return addr
            .parse::<IpAddr>()
            .is_ok_and(|parsed| parsed.to_string() == addr);
    }
    false
}

/// Whether `key` is of the form a request resolves to by the tenant header
/// alone (`header:<id>`). The serving path builds that form only where
/// `tenant_resolution.trust_tenant_header` is set, so a start check that
/// reads keys an operator wrote refuses one of this form while the header
/// is not trusted: the rate limit's file and a policy spec's
/// `match.tenant` ask this one test.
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
