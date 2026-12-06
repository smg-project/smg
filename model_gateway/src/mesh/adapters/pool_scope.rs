//! `InferencePool` key-scoping helpers for mesh adapters.
//!
//! Two Gateway API `InferencePool`s can serve the same `model_id` (for
//! example a stable and a canary rollout). Prefixing the `td:` tenant-delta
//! stream key with the canonical `{namespace}/{name}` pool key isolates each
//! pool's KV radix-tree sync and eviction without altering unscoped streams.
//!
//! Nothing calls these helpers yet. The wiring change must apply the scoped
//! key everywhere a tree `model_id` is used (the `td:` stream key and the
//! repair protocol's `(model_id, tree_kind)` sessions, requests and pages),
//! otherwise repair traffic can mix pools.

use std::{borrow::Cow, fmt};

use smg_worker::inference_pool::InferencePoolKey;

/// ASCII Unit Separator (`0x1F`) placed between a canonical
/// [`InferencePoolKey`] (`{namespace}/{name}`) and `model_id`.
///
/// Valid Kubernetes RFC 1123 namespaces and subdomains can never contain
/// control characters, and model IDs with control characters are refused at
/// every registration path, so scoped and unscoped keys cannot collide.
pub const POOL_MODEL_SEPARATOR: char = '\x1f';

/// Borrowing view of a `td:` stream model key, optionally scoped to an
/// `InferencePool`.
///
/// Formatting the view writes `{model_id}` when unscoped and
/// `{namespace}/{name}\x1f{model_id}` when scoped, directly into the caller's
/// formatter or buffer. Hot paths can key or hash by the view's parts, or
/// `write!` it into a reused buffer, without allocating a `String` per call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ScopedTreeModelKey<'a> {
    pool: Option<&'a InferencePoolKey>,
    model_id: &'a str,
}

impl<'a> ScopedTreeModelKey<'a> {
    /// View `model_id` scoped to `pool`, or unscoped when `pool` is `None`.
    pub fn new(pool: Option<&'a InferencePoolKey>, model_id: &'a str) -> Self {
        Self { pool, model_id }
    }

    /// The pool this key is scoped to, if any.
    pub fn pool(&self) -> Option<&'a InferencePoolKey> {
        self.pool
    }

    /// The unscoped model ID.
    pub fn model_id(&self) -> &'a str {
        self.model_id
    }

    /// The wire key: borrowed `model_id` when unscoped, and an owned
    /// `{namespace}/{name}\x1f{model_id}` when scoped.
    pub fn to_cow(self) -> Cow<'a, str> {
        match self.pool {
            None => Cow::Borrowed(self.model_id),
            Some(_) => Cow::Owned(self.to_string()),
        }
    }
}

impl fmt::Display for ScopedTreeModelKey<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.pool {
            None => f.write_str(self.model_id),
            Some(pool) => write!(f, "{pool}{POOL_MODEL_SEPARATOR}{}", self.model_id),
        }
    }
}

/// Build the `td:` stream model key for `model_id`, optionally scoped to an
/// `InferencePool`.
///
/// Returns `Cow::Borrowed(model_id)` unchanged when `pool` is `None` so
/// unscoped `td:{model_id}` streams allocate nothing and keep their existing
/// wire format. When `pool` is `Some`, returns
/// `"{namespace}/{name}\x1f{model_id}"`; per-insert callers should prefer
/// [`ScopedTreeModelKey`] to avoid that allocation.
pub fn scoped_tree_model_key<'a>(
    pool: Option<&InferencePoolKey>,
    model_id: &'a str,
) -> Cow<'a, str> {
    match pool {
        None => Cow::Borrowed(model_id),
        Some(pool) => Cow::Owned(ScopedTreeModelKey::new(Some(pool), model_id).to_string()),
    }
}

/// Result of splitting a `td:` stream model key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedTreeModelKey<'a> {
    /// No [`POOL_MODEL_SEPARATOR`]: the whole key is an unscoped `model_id`.
    Unscoped(&'a str),
    /// A valid `{namespace}/{name}` prefix and a non-empty `model_id`.
    Scoped {
        pool: InferencePoolKey,
        model_id: &'a str,
    },
    /// The key carries [`POOL_MODEL_SEPARATOR`] but its pool prefix is not a
    /// valid [`InferencePoolKey`] or its model suffix is empty. Subscribers
    /// should warn and skip it rather than treat it as a model ID.
    Malformed(&'a str),
}

/// Split a `td:` stream model key produced by [`scoped_tree_model_key`] back
/// into its optional [`InferencePoolKey`] and `model_id`.
///
/// A key without [`POOL_MODEL_SEPARATOR`] is [`ParsedTreeModelKey::Unscoped`].
/// A key with the separator is [`ParsedTreeModelKey::Scoped`] only when the
/// prefix is a valid `{namespace}/{name}` and the suffix is non-empty;
/// anything else is [`ParsedTreeModelKey::Malformed`], so a bad prefix is
/// never mistaken for an unscoped `model_id`.
pub fn parse_scoped_tree_model_key(key: &str) -> ParsedTreeModelKey<'_> {
    let Some((pool_part, model_id)) = key.split_once(POOL_MODEL_SEPARATOR) else {
        return ParsedTreeModelKey::Unscoped(key);
    };
    if model_id.is_empty() {
        return ParsedTreeModelKey::Malformed(key);
    }
    match InferencePoolKey::parse(pool_part) {
        Ok(pool) => ParsedTreeModelKey::Scoped { pool, model_id },
        Err(_) => ParsedTreeModelKey::Malformed(key),
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/mesh/adapters/pool_scope/tests.rs"]
mod tests;
