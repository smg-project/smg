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

/// Looks up two distinct keys in one linear scan up to `max_linear`; above it,
/// hashes `k1` and only hashes `k2` when `need_k2(v1)` holds.
#[inline(always)]
pub(crate) fn get_pair<'a>(
    map: &'a Map<String, Value>,
    k1: &str,
    k2: &str,
    max_linear: usize,
    need_k2: impl FnOnce(Option<&'a Value>) -> bool,
) -> (Option<&'a Value>, Option<&'a Value>) {
    if map.len() <= max_linear {
        #[cfg(test)]
        LINEAR_LOOKUPS.with(|n| n.set(n.get() + 1));
        let (mut v1, mut v2) = (None, None);
        for (entry_key, value) in map {
            let key = entry_key.as_str();
            if key == k1 {
                v1 = Some(value);
            } else if key == k2 {
                v2 = Some(value);
            }
        }
        (v1, v2)
    } else {
        #[cfg(test)]
        HASHED_LOOKUPS.with(|n| n.set(n.get() + 1));
        let v1 = map.get(k1);
        let v2 = if need_k2(v1) {
            #[cfg(test)]
            HASHED_LOOKUPS.with(|n| n.set(n.get() + 1));
            map.get(k2)
        } else {
            None
        };
        (v1, v2)
    }
}
