use serde::Serialize;

/// A request that serializes with the bootstrap host, port and room fields added to its own.
#[derive(Serialize)]
pub struct RequestWithBootstrap<'a, T: Serialize> {
    #[serde(flatten)]
    pub original: &'a T,
    pub bootstrap_host: String,
    pub bootstrap_port: Option<u16>,
    pub bootstrap_room: u64,
}

/// Generate a random bootstrap room ID.
pub fn generate_room_id() -> u64 {
    // Generate a value in the range [0, 2^63 - 1] to match Python's random.randint(0, 2**63 - 1)
    rand::random::<u64>() & (i64::MAX as u64)
}

/// SGLang's prefill side, under default `follow_bootstrap_room`, fails a request whose
/// `bootstrap_room % dp_size` is not its rank; caller passes `rank < dp_size`, 1 < `dp_size` <
/// `i64::MAX`.
pub fn generate_room_id_for_rank(rank: usize, dp_size: usize) -> u64 {
    let dp_size = dp_size as u64;
    let base = rand::random_range(0..i64::MAX as u64 - dp_size);
    base - base % dp_size + rank as u64
}

/// PD-specific routing policies.
#[derive(Debug, Clone, PartialEq)]
pub enum PDSelectionPolicy {
    Random,
    PowerOfTwo,
    CacheAware {
        cache_threshold: f32,
        balance_abs_threshold: usize,
        balance_rel_threshold: f32,
    },
    Bucket {
        balance_abs_threshold: usize,
        balance_rel_threshold: f32,
        bucket_adjust_interval_secs: usize,
    },
}
