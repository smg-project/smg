use std::{collections::HashMap, sync::Arc};

use arc_swap::ArcSwap;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    Admin,
    /// GET and HEAD only, except for admin-only paths. All mutations require `Admin`.
    /// Tokens without a matching role default to `User`.
    #[default]
    User,
}

impl Role {
    pub fn is_admin(self) -> bool {
        matches!(self, Role::Admin)
    }
}

impl std::fmt::Display for Role {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Role::Admin => write!(f, "admin"),
            Role::User => write!(f, "user"),
        }
    }
}

impl std::str::FromStr for Role {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if s.eq_ignore_ascii_case("admin") {
            Ok(Role::Admin)
        } else if s.eq_ignore_ascii_case("user") {
            Ok(Role::User)
        } else {
            Err(format!("Invalid role: {s}. Valid roles: admin, user"))
        }
    }
}

/// JWT/OIDC configuration for external identity provider integration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JwtConfig {
    /// Use the provider's exact issuer URL, including any trailing slash. Discovery documents
    /// with a different `issuer` and tokens with a different `iss` are rejected.
    pub issuer: String,

    pub audience: String,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub jwks_uri: Option<String>,

    /// Role claim name (default `roles`). If the token omits it and the mapping is nonempty,
    /// fall back to mapped names only in `role`, `roles`, `groups` and `group`.
    #[serde(default = "default_role_claim")]
    pub role_claim: String,

    #[serde(default)]
    pub role_mapping: HashMap<String, Role>,

    /// Clock skew tolerance in seconds (default: 30)
    #[serde(default = "default_leeway_secs")]
    pub leeway_secs: u64,

    /// JWKS cache TTL in seconds (default: 3600 = 1 hour)
    #[serde(default = "default_jwks_cache_ttl_secs")]
    pub jwks_cache_ttl_secs: u64,
}

fn default_role_claim() -> String {
    "roles".to_string()
}

fn default_leeway_secs() -> u64 {
    30
}

fn default_jwks_cache_ttl_secs() -> u64 {
    3600
}

impl JwtConfig {
    pub fn new(issuer: impl Into<String>, audience: impl Into<String>) -> Self {
        Self {
            issuer: issuer.into(),
            audience: audience.into(),
            jwks_uri: None,
            role_claim: default_role_claim(),
            role_mapping: HashMap::new(),
            leeway_secs: default_leeway_secs(),
            jwks_cache_ttl_secs: default_jwks_cache_ttl_secs(),
        }
    }

    pub fn with_jwks_uri(mut self, jwks_uri: impl Into<String>) -> Self {
        self.jwks_uri = Some(jwks_uri.into());
        self
    }

    pub fn with_role_mapping(mut self, idp_role: impl Into<String>, gateway_role: Role) -> Self {
        self.role_mapping.insert(idp_role.into(), gateway_role);
        self
    }
}

fn hash_api_key(key: &str) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(key.as_bytes());
    hasher.finalize().into()
}

/// A service account API key with its id, name and role; it keeps only the SHA-256 hash of the key.
#[derive(Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ApiKeyEntry {
    pub id: String,

    pub name: String,

    #[serde(skip)]
    key_hash: [u8; 32],

    #[serde(default)]
    pub role: Role,
}

impl std::fmt::Debug for ApiKeyEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ApiKeyEntry")
            .field("id", &self.id)
            .field("name", &self.name)
            .field("key_hash", &"[REDACTED]")
            .field("role", &self.role)
            .finish()
    }
}

impl ApiKeyEntry {
    pub fn new(
        id: impl Into<String>,
        name: impl Into<String>,
        key: impl Into<String>,
        role: Role,
    ) -> Self {
        let key_str = key.into();
        Self {
            id: id.into(),
            name: name.into(),
            key_hash: hash_api_key(&key_str),
            role,
        }
    }

    /// Whether `key` is this entry's key, comparing hashes in constant time.
    pub fn verify(&self, key: &str) -> bool {
        let provided_hash = hash_api_key(key);
        self.key_hash.ct_eq(&provided_hash).into()
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ControlPlaneAuthConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub jwt: Option<JwtConfig>,

    /// Service account keys. Text entries use `id:name:role:key` with role `admin` or `user`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub api_keys: Vec<ApiKeyEntry>,

    #[serde(default = "default_audit_enabled")]
    pub audit_enabled: bool,
}

fn default_audit_enabled() -> bool {
    true
}

impl ControlPlaneAuthConfig {
    pub fn is_enabled(&self) -> bool {
        self.jwt.is_some() || !self.api_keys.is_empty()
    }

    pub fn has_jwt(&self) -> bool {
        self.jwt.is_some()
    }

    pub fn has_api_keys(&self) -> bool {
        !self.api_keys.is_empty()
    }

    /// The entry whose key is `key`, or `None`; every entry is checked whatever matches.
    pub fn find_api_key(&self, key: &str) -> Option<&ApiKeyEntry> {
        matching_index(&self.api_keys, key).and_then(|index| self.api_keys.get(index))
    }
}

/// Check every entry so the scan length cannot reveal which key matched.
fn matching_index(entries: &[ApiKeyEntry], key: &str) -> Option<usize> {
    let mut found = None;
    for (index, entry) in entries.iter().enumerate() {
        if entry.verify(key) {
            found = Some(index);
        }
    }
    found
}

/// Clones share reloads, including the middleware's copy. Take one snapshot per request.
#[derive(Clone, Default)]
pub struct ApiKeySet {
    entries: Arc<ArcSwap<Vec<ApiKeyEntry>>>,
}

impl ApiKeySet {
    pub fn new(entries: Vec<ApiKeyEntry>) -> Self {
        Self {
            entries: Arc::new(ArcSwap::from_pointee(entries)),
        }
    }

    /// A snapshot of the entries in force; a later reload does not change it.
    pub fn load(&self) -> Arc<Vec<ApiKeyEntry>> {
        self.entries.load_full()
    }

    pub fn len(&self) -> usize {
        self.entries.load().len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.load().is_empty()
    }

    /// The entry whose key is `key` in the current snapshot, or `None`; a match keeps the snapshot.
    pub fn find(&self, key: &str) -> Option<ApiKeyMatch> {
        let entries = self.entries.load_full();
        let index = matching_index(&entries, key)?;
        Some(ApiKeyMatch { entries, index })
    }

    /// Returns the old set. Requests holding its snapshot finish under it.
    pub fn replace(&self, entries: Vec<ApiKeyEntry>) -> Arc<Vec<ApiKeyEntry>> {
        self.entries.swap(Arc::new(entries))
    }
}

impl std::fmt::Debug for ApiKeySet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.entries.load().iter()).finish()
    }
}

/// A matched [`ApiKeyEntry`], readable through `Deref` across reloads without copying it.
pub struct ApiKeyMatch {
    entries: Arc<Vec<ApiKeyEntry>>,
    index: usize,
}

impl std::ops::Deref for ApiKeyMatch {
    type Target = ApiKeyEntry;

    fn deref(&self) -> &ApiKeyEntry {
        &self.entries[self.index]
    }
}

impl std::fmt::Debug for ApiKeyMatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&**self, f)
    }
}

#[cfg(test)]
#[path = "../tests/unit/config/tests.rs"]
mod tests;
