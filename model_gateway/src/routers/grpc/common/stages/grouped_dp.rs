use xxhash_rust::xxh3::xxh3_64;

/// Uses xxh3, fixed by its specification, so a key maps to the same rank across restarts, replicas
/// and builds; std's `DefaultHasher` may change between Rust releases.
pub(crate) fn hash_rank(key: &str, size: usize) -> usize {
    (xxh3_64(key.as_bytes()) % size as u64) as usize
}

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/common/stages/grouped_dp/tests.rs"]
mod tests;
