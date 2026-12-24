//! Bounded linear lookup helpers for small `serde_json::Map` objects.
//!
//! `preserve_order` backs `serde_json::Map` with `IndexMap`, whose `get` SipHashes
//! every key. Because `Map` holds each key at most once, scanning entries linearly
//! up to a caller-chosen cap matches `Map::get` while skipping hashing on small maps.

use serde_json::{Map, Value};

#[cfg(test)]
thread_local! {
    pub(crate) static LINEAR_LOOKUPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(crate) static HASHED_LOOKUPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Resets the per-thread lookup counters, runs `f`, and returns `(result, linear, hashed)`.
#[cfg(test)]
pub(crate) fn count_lookups<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    LINEAR_LOOKUPS.with(|n| n.set(0));
    HASHED_LOOKUPS.with(|n| n.set(0));
    let out = f();
    (
        out,
        LINEAR_LOOKUPS.with(std::cell::Cell::get),
        HASHED_LOOKUPS.with(std::cell::Cell::get),
    )
}

/// Looks up `key` linearly when `map.len() <= max_linear`, else delegates to `Map::get`.
#[inline(always)]
pub(crate) fn get<'a>(
    map: &'a Map<String, Value>,
    key: &str,
    max_linear: usize,
) -> Option<&'a Value> {
    if map.len() <= max_linear {
        #[cfg(test)]
        LINEAR_LOOKUPS.with(|n| n.set(n.get() + 1));
        for (entry_key, value) in map {
            if entry_key.as_str() == key {
                return Some(value);
            }
        }
        None
    } else {
        #[cfg(test)]
        HASHED_LOOKUPS.with(|n| n.set(n.get() + 1));
        map.get(key)
    }
}

/// Mutable counterpart of [`get`], delegating to `Map::get_mut` above `max_linear`.
#[inline(always)]
pub(crate) fn get_mut<'a>(
    map: &'a mut Map<String, Value>,
    key: &str,
    max_linear: usize,
) -> Option<&'a mut Value> {
    if map.len() <= max_linear {
        #[cfg(test)]
        LINEAR_LOOKUPS.with(|n| n.set(n.get() + 1));
        for (entry_key, value) in map {
            if entry_key.as_str() == key {
                return Some(value);
            }
        }
        None
    } else {
        #[cfg(test)]
        HASHED_LOOKUPS.with(|n| n.set(n.get() + 1));
        map.get_mut(key)
    }
}
