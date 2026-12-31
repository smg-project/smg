/// Sentinel meaning "evict this tenant from ALL nodes" in the tenant-eviction wire format; real
/// prefixes that hash to 0 are remapped to 1.
pub const GLOBAL_EVICTION_HASH: u64 = 0;

/// Compute a compact 8-byte hash of a prefix path.
#[expect(
    clippy::unwrap_used,
    reason = "blake3 always returns 32 bytes; [..8] into [u8; 8] cannot fail"
)]
pub fn hash_node_path(path: &str) -> u64 {
    let hash = blake3::hash(path.as_bytes());
    let h = u64::from_le_bytes(hash.as_bytes()[..8].try_into().unwrap());
    if h == GLOBAL_EVICTION_HASH {
        1
    } else {
        h
    }
}

/// Compute a compact 8-byte hash of a token-id sequence.
#[expect(
    clippy::unwrap_used,
    reason = "blake3 always returns 32 bytes; [..8] into [u8; 8] cannot fail"
)]
pub fn hash_token_path(tokens: &[u32]) -> u64 {
    #[cfg(target_endian = "little")]
    let hash = blake3::hash(bytemuck::cast_slice(tokens));
    #[cfg(target_endian = "big")]
    let hash = {
        let mut hasher = blake3::Hasher::new();
        for t in tokens {
            hasher.update(&t.to_le_bytes());
        }
        hasher.finalize()
    };
    let h = u64::from_le_bytes(hash.as_bytes()[..8].try_into().unwrap());
    if h == GLOBAL_EVICTION_HASH {
        1
    } else {
        h
    }
}

#[cfg(test)]
#[path = "../tests/unit/path_hash/tests.rs"]
mod tests;
