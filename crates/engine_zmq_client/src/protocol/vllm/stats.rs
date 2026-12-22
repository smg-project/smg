// Ported from the Apache-2.0 reference `vllm-engine-core-client`
// (vllm-project/vllm): protocol/stats.rs.

use serde::{Deserialize, Serialize};

/// Python models this as a plain `@dataclass`, so msgspec serializes it as a map, not the
/// array-like form.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefillStats {
    #[serde(default)]
    pub num_prompt_tokens: u32,
    #[serde(default)]
    pub num_computed_tokens: u32,
    #[serde(default)]
    pub num_cached_tokens: u32,
    #[serde(default)]
    pub num_local_cached_tokens: u32,
    #[serde(default)]
    pub num_external_cached_tokens: u32,
    #[serde(default)]
    pub num_cache_creation_tokens: u32,
}

/// The load fields of Python `SchedulerStats`, SMG's per-rank DP load signal. Nothing reads the
/// engine's other stats, so the decoder skips them and the load rides the batch unboxed; the KV
/// connector's samples and the cache records' hits by source ride boxed beside it
/// (`RequestBatchOutputs::kv_transfer`, `RequestBatchOutputs::cache_hits`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct SchedulerStats {
    pub num_running_reqs: u64,
    pub num_waiting_reqs: u64,
    #[serde(default)]
    pub num_skipped_waiting_reqs: u64,
    /// KV-cache usage. `1.0` means 100% usage.
    pub kv_cache_usage: f64,
}
