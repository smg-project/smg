//! Pools can share a `model_id`. To isolate tree sync and eviction, use the same scoped key
//! in `td:` streams and in repair sessions, requests and pages for each `tree_kind`.

use std::{borrow::Cow, fmt};

use smg_worker::inference_pool::InferencePoolKey;

/// RFC 1123 pool names and namespaces exclude ASCII Unit Separator. Registration rejects
/// control characters in model IDs, so scoped and unscoped keys for registered IDs cannot collide.
pub const POOL_MODEL_SEPARATOR: char = '\x1f';

/// A borrowed `td:` key. `Display` writes `{namespace}/{name}\x1f{model_id}` for a pool
/// or just `model_id` without one. Hash the view or format into a reused buffer to avoid
/// allocating a string per insert.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ScopedTreeModelKey<'a> {
    pool: Option<&'a InferencePoolKey>,
    model_id: &'a str,
}

impl<'a> ScopedTreeModelKey<'a> {
    pub fn new(pool: Option<&'a InferencePoolKey>, model_id: &'a str) -> Self {
        Self { pool, model_id }
    }

    pub fn pool(&self) -> Option<&'a InferencePoolKey> {
        self.pool
    }

    /// The unscoped model ID.
    pub fn model_id(&self) -> &'a str {
        self.model_id
    }

    /// Borrows the unscoped ID or allocates the scoped wire key.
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

/// Returns the wire key, borrowing `model_id` unchanged for `None`. For per-insert use,
/// prefer [`ScopedTreeModelKey`] to avoid allocating a scoped key.
pub fn scoped_tree_model_key<'a>(
    pool: Option<&InferencePoolKey>,
    model_id: &'a str,
) -> Cow<'a, str> {
    match pool {
        None => Cow::Borrowed(model_id),
        Some(pool) => Cow::Owned(ScopedTreeModelKey::new(Some(pool), model_id).to_string()),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedTreeModelKey<'a> {
    /// No [`POOL_MODEL_SEPARATOR`]: the whole key is an unscoped `model_id`.
    Unscoped(&'a str),
    /// A valid `{namespace}/{name}` prefix and a non-empty `model_id`.
    Scoped {
        pool: InferencePoolKey,
        model_id: &'a str,
    },
    /// With a separator, an invalid pool prefix or empty model suffix makes the key malformed.
    /// Subscribers should warn and skip it.
    Malformed(&'a str),
}

/// Parses the wire format of [`scoped_tree_model_key`]. See [`ParsedTreeModelKey`]
/// for the distinction between unscoped and malformed keys.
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
