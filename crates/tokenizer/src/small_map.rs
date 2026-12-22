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
/// hashes `k1` and only hashes `k2` when `need_k2(v1)` holds. Both paths return
/// `None` for the second value when `need_k2(v1)` is false.
#[inline(always)]
pub(crate) fn get_pair<'a>(
    map: &'a Map<String, Value>,
    k1: &str,
    k2: &str,
    max_linear: usize,
    need_k2: impl FnOnce(Option<&'a Value>) -> bool,
) -> (Option<&'a Value>, Option<&'a Value>) {
    debug_assert_ne!(k1, k2, "get_pair requires two distinct keys");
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
        (v1, v2.filter(|_| need_k2(v1)))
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

#[cfg(test)]
mod tests {
    use serde_json::{json, Map, Value};

    use super::{get_pair, HASHED_LOOKUPS, LINEAR_LOOKUPS};

    fn take_counts() -> (usize, usize) {
        (
            LINEAR_LOOKUPS.with(|n| n.replace(0)),
            HASHED_LOOKUPS.with(|n| n.replace(0)),
        )
    }

    fn padded_map(entries: &[(&str, Value)], total_len: usize) -> Map<String, Value> {
        let mut map = Map::with_capacity(total_len);
        for (k, v) in entries {
            map.insert((*k).to_string(), v.clone());
        }
        for i in 0..total_len.saturating_sub(entries.len()) {
            map.insert(format!("pad_{i}"), json!(i));
        }
        map
    }

    struct PairCase<'a> {
        label: &'a str,
        entries: &'a [(&'a str, Value)],
        want1: Option<Value>,
        want2: Option<Value>,
    }

    #[test]
    fn get_pair_reads_both_orders_caps_and_lazy_second_hash() {
        const CAP: usize = 6;
        let cases = [
            PairCase {
                label: "k1_then_k2",
                entries: &[("k1", json!("a")), ("k2", json!("b"))],
                want1: Some(json!("a")),
                want2: Some(json!("b")),
            },
            PairCase {
                label: "k2_then_k1",
                entries: &[("k2", json!("b")), ("k1", json!("a"))],
                want1: Some(json!("a")),
                want2: Some(json!("b")),
            },
            PairCase {
                label: "only_k1",
                entries: &[("k1", json!("a"))],
                want1: Some(json!("a")),
                want2: None,
            },
            PairCase {
                label: "only_k2",
                entries: &[("k2", json!("b"))],
                want1: None,
                want2: Some(json!("b")),
            },
            PairCase {
                label: "neither",
                entries: &[],
                want1: None,
                want2: None,
            },
        ];

        for case in &cases {
            let label = case.label;
            let entries = case.entries;
            let want1 = &case.want1;
            let want2 = &case.want2;
            for len in [entries.len(), CAP, CAP + 1] {
                let map = padded_map(entries, len);
                let is_linear = len <= CAP;

                let _ = take_counts();
                let (v1, v2) = get_pair(&map, "k1", "k2", CAP, |_| true);
                let (lin, hash) = take_counts();
                assert_eq!(v1, want1.as_ref(), "{label} len={len} need_k2=true v1");
                assert_eq!(v2, want2.as_ref(), "{label} len={len} need_k2=true v2");
                assert_eq!(
                    (lin, hash),
                    if is_linear { (1, 0) } else { (0, 2) },
                    "{label} len={len} need_k2=true counts"
                );

                // Both paths return None for v2 when need_k2 is false; above CAP, k2 is not hashed.
                let _ = take_counts();
                let (v1, v2) = get_pair(&map, "k1", "k2", CAP, |_| false);
                let (lin, hash) = take_counts();
                assert_eq!(v1, want1.as_ref(), "{label} len={len} need_k2=false v1");
                assert_eq!(v2, None, "{label} len={len} need_k2=false v2");
                assert_eq!(
                    (lin, hash),
                    if is_linear { (1, 0) } else { (0, 1) },
                    "{label} len={len} need_k2=false counts"
                );
            }
        }
    }
}
