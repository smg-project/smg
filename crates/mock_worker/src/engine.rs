//! A lightweight, CPU-only simulation of a continuous-batching LLM engine.
//!
//! The goal is fidelity, not fakery: the mock should exhibit the behaviors that
//! drive SMG's routing decisions so the whole gateway can be exercised without
//! GPUs. Concretely this models
//!
//! - **prefill latency that scales with input length** — time-to-first-token
//!   grows with the (uncached) prompt size, chunked across scheduler steps;
//! - **decode latency that grows with load** — a decode pass costs more as
//!   the decoding requests' KV utilisation rises (with the linear model, as
//!   the batch widens), so a busy replica is slower per token;
//! - **finite KV capacity with admission/queueing** — when KV is full requests
//!   wait, producing the `num_waiting_uncached_tokens` signal `least_load` uses;
//! - **prefix caching** — a request sharing a prefix with cached blocks pays
//!   less prefill, reports `cached_tokens`, and the engine emits the KV-cache
//!   events (`KvBlocksStored` / `KvBlocksRemoved`) that drive `cache_aware`.
//!
//! The engine is an actor: one `tokio` task per virtual worker owns all mutable
//! state and advances it in real wall-clock time, but the per-step work is plain
//! arithmetic. Idle engines block on their request channel, so a fleet of mostly
//! idle workers stays cheap. The scheduling math lives in `SchedulerState::step`,
//! a pure synchronous function returning the work done plus the time it took,
//! which makes it deterministically unit-testable with no real timers.

use std::{
    collections::{hash_map::Entry, BTreeSet, HashMap, VecDeque},
    hash::{BuildHasherDefault, Hasher},
    pin::Pin,
    sync::{
        atomic::{AtomicBool, AtomicU16, AtomicU32, AtomicU64, AtomicUsize, Ordering},
        Arc, Mutex, OnceLock, RwLock,
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use futures::{stream, Stream, StreamExt};
use smg_grpc_client::common_proto as common;
use tokio::sync::{broadcast, mpsc, oneshot, watch, Notify};
use tonic::Status;

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// How a pass's duration follows from the work it contains.
#[derive(Clone, Debug, PartialEq)]
pub enum TimingModel {
    /// Polynomials over the pass: prefill `a + b·T + c·T²` ms with `T` the
    /// uncached tokens it processes, decode `max(1, a + b·u + c·u²)` ms with
    /// `u` the KV utilisation of the decoding requests (their context tokens
    /// over capacity). The defaults are AISimulate's uncalibrated baseline, so
    /// results compare with other simulators built on the same polynomials.
    Polynomial { prefill: [f64; 3], decode: [f64; 3] },
    /// Prefill at a fixed token rate; decode `base + per_req × batch` ms.
    Linear {
        prefill_tps: f64,
        decode_base_ms: f64,
        decode_per_req_ms: f64,
    },
    /// A hardware calibration: a single request's prefill from a measured
    /// point table (piecewise-linear over `(tokens, ms)`, extrapolated with
    /// the last slope); a pass that prefills several requests costs the
    /// pass-total form `intercept + slope × total uncached tokens in the
    /// pass`, never less than the table value of its largest request (the
    /// per-request plateau is the floor). Decode as the polynomial.
    Calibrated {
        table: Vec<(f64, f64)>,
        pass_intercept_ms: f64,
        pass_ms_per_token: f64,
        decode: [f64; 3],
    },
}

impl TimingModel {
    /// AISimulate's prefill polynomial (ms over uncached tokens in the pass).
    pub const POLY_PREFILL: [f64; 3] = [16.501_42, 1.518_344e-2, 4.209_989e-7];
    /// AISimulate's decode polynomial (ms over KV utilisation).
    pub const POLY_DECODE: [f64; 3] = [5.74, 54.01, -25.74];

    pub fn polynomial() -> Self {
        Self::Polynomial {
            prefill: Self::POLY_PREFILL,
            decode: Self::POLY_DECODE,
        }
    }

    pub fn linear() -> Self {
        Self::Linear {
            prefill_tps: 8000.0,
            decode_base_ms: 6.0,
            decode_per_req_ms: 0.35,
        }
    }

    /// A calibration file's model (`Calibration::load`): the point table and
    /// pass-total form when the file has them, else its polynomials.
    pub(crate) fn fitted(c: &Calibration) -> Self {
        match (&c.prefill_table, c.prefill_pass) {
            (Some(table), pass) if table.len() >= 2 => {
                let (pass_intercept_ms, pass_ms_per_token) = pass.unwrap_or_else(|| {
                    // No pass form: the table's last slope, from its first value.
                    let n = table.len();
                    let slope =
                        (table[n - 1].1 - table[n - 2].1) / (table[n - 1].0 - table[n - 2].0);
                    (table[0].1, slope.max(0.0))
                });
                Self::Calibrated {
                    table: table.clone(),
                    pass_intercept_ms,
                    pass_ms_per_token,
                    decode: c.decode,
                }
            }
            _ => Self::Polynomial {
                prefill: c.prefill,
                decode: c.decode,
            },
        }
    }

    /// Piecewise-linear value of a `(tokens, ms)` table at `tokens`: the
    /// first point's value below the table, the last segment's slope (never
    /// negative) above it.
    fn table_ms(table: &[(f64, f64)], tokens: f64) -> f64 {
        let Some(first) = table.first() else {
            return 0.0;
        };
        if tokens <= first.0 || table.len() == 1 {
            return first.1;
        }
        for w in table.windows(2) {
            let ((x0, y0), (x1, y1)) = (w[0], w[1]);
            if tokens <= x1 {
                return y0 + (y1 - y0) * (tokens - x0) / (x1 - x0).max(f64::EPSILON);
            }
        }
        let n = table.len();
        let ((x0, y0), (x1, y1)) = (table[n - 2], table[n - 1]);
        let slope = ((y1 - y0) / (x1 - x0).max(f64::EPSILON)).max(0.0);
        y1 + slope * (tokens - x1)
    }

    /// Prefill time of a pass that computes `total` uncached tokens, the
    /// largest single request's share being `largest`: a lone request costs
    /// its table value; a batched pass costs the pass-total form, never less
    /// than the table value of its largest request.
    fn prefill_pass_ms(&self, total: u32, largest: u32) -> f64 {
        if total == 0 {
            return 0.0;
        }
        match self {
            Self::Calibrated {
                table,
                pass_intercept_ms,
                pass_ms_per_token,
                ..
            } => {
                let largest = largest.min(total).max(1);
                let single = Self::table_ms(table, f64::from(largest));
                if largest >= total {
                    // A lone request costs its table value, whatever the pass form says.
                    return single;
                }
                let batched = pass_intercept_ms + pass_ms_per_token * f64::from(total);
                single.max(batched)
            }
            other => other.prefill_ms(total),
        }
    }

    fn prefill_ms(&self, tokens: u32) -> f64 {
        if tokens == 0 {
            return 0.0;
        }
        match self {
            Self::Polynomial {
                prefill: [a, b, c], ..
            } => {
                let t = f64::from(tokens);
                a + b * t + c * t * t
            }
            Self::Linear { prefill_tps, .. } => f64::from(tokens) / prefill_tps.max(1.0) * 1000.0,
            Self::Calibrated { .. } => self.prefill_pass_ms(tokens, tokens),
        }
    }

    fn decode_ms(&self, batch: usize, active_tokens: u64, capacity_tokens: u64) -> f64 {
        if batch == 0 {
            return 0.0;
        }
        match self {
            Self::Polynomial {
                decode: [a, b, c], ..
            } => {
                let u = (active_tokens as f64 / capacity_tokens.max(1) as f64).min(1.0);
                (a + b * u + c * u * u).max(1.0)
            }
            Self::Linear {
                decode_base_ms,
                decode_per_req_ms,
                ..
            } => decode_base_ms + decode_per_req_ms * batch as f64,
            Self::Calibrated {
                decode: [a, b, c], ..
            } => {
                let u = (active_tokens as f64 / capacity_tokens.max(1) as f64).min(1.0);
                (a + b * u + c * u * u).max(1.0)
            }
        }
    }
}

/// A hardware calibration of the pass model, as the GPU harness writes it:
/// prefill `a + b·T + c·T²` ms over the uncached tokens of a pass, decode
/// `d + e·u + f·u²` ms over KV utilisation, the engine's KV capacity and a
/// fixed per-request overhead. The JSON accepts the harness's own layout
/// (`prefill_fit_ms: {a_ms, b_ms_per_token, c_ms_per_token2}`,
/// `decode_fit_vs_utilisation_ms: {d_ms, e_ms_per_u, f_ms_per_u2}`), or the
/// coefficients as objects (`{"a":..,"b":..,"c":..}` / `{"d":..,"e":..,"f":..}`)
/// or arrays under `prefill_ms`/`prefill` and `decode_ms`/`decode`; capacity
/// as `kv_capacity_tokens` or `kv_capacity_blocks` (with `block_size`); the
/// overhead only as an explicit `request_overhead_ms` (the harness's
/// `fixed_overhead_ms` is the measured one-token TTFT, which the prefill
/// intercept already covers, so it is not added again). Unknown keys are
/// ignored.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Calibration {
    pub prefill: [f64; 3],
    pub decode: [f64; 3],
    /// Measured single-request prefill `(tokens, ms)` points, sorted by tokens
    /// (`prefill_table_ms: [[tokens, ms], ...]`, or the harness's
    /// `prefill_points_ms: {"<tokens>": {"median_ms": ..}}`).
    pub prefill_table: Option<Vec<(f64, f64)>>,
    /// Pass-total form for batched prefills, `(intercept_ms, ms_per_token)`
    /// (`prefill_pass_ms: {"intercept_ms": .., "ms_per_token": ..}`).
    pub prefill_pass: Option<(f64, f64)>,
    pub kv_capacity_tokens: Option<u64>,
    pub block_size: Option<u32>,
    pub request_overhead_ms: f64,
}

impl Calibration {
    pub(crate) fn load(path: &str) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("cannot read calibration {path}: {e}"))?;
        let value: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| format!("calibration {path} is not JSON: {e}"))?;
        Self::from_value(&value).map_err(|e| format!("calibration {path}: {e}"))
    }

    pub(crate) fn from_value(v: &serde_json::Value) -> Result<Self, String> {
        let poly = |keys: [&str; 3], names: [&str; 3]| -> Result<[f64; 3], String> {
            let node = keys
                .iter()
                .find_map(|k| v.get(*k))
                .ok_or_else(|| format!("missing {}", keys[0]))?;
            if let Some(arr) = node.as_array() {
                let got: Vec<f64> = arr.iter().filter_map(serde_json::Value::as_f64).collect();
                return match got.as_slice() {
                    [a, b, c] => Ok([*a, *b, *c]),
                    _ => Err(format!("{} needs three numbers", keys[0])),
                };
            }
            let mut out = [0.0; 3];
            for (slot, name) in out.iter_mut().zip(names) {
                *slot = node
                    .get(name)
                    .and_then(serde_json::Value::as_f64)
                    .ok_or_else(|| format!("{} is missing {name}", keys[0]))?;
            }
            Ok(out)
        };
        let prefill_table = Self::table_of(v);
        let prefill_pass = v
            .get("prefill_pass_ms")
            .or_else(|| v.get("batched_prefill_ms"))
            .and_then(|node| {
                Some((
                    node.get("intercept_ms")?.as_f64()?,
                    node.get("ms_per_token")?.as_f64()?,
                ))
            });
        let prefill = poly(
            ["prefill_fit_ms", "prefill_ms", "prefill"],
            ["a_ms", "b_ms_per_token", "c_ms_per_token2"],
        )
        .or_else(|_| poly(["prefill_ms", "prefill", "prefill_fit_ms"], ["a", "b", "c"]))
        .or_else(|e| {
            // A table alone is a complete prefill model.
            if prefill_table.is_some() {
                Ok([0.0; 3])
            } else {
                Err(e)
            }
        })?;
        let decode_keys = ["decode_fit_vs_utilisation_ms", "decode_ms", "decode"];
        let decode = poly(decode_keys, ["d_ms", "e_ms_per_u", "f_ms_per_u2"])
            .or_else(|_| poly(decode_keys, ["d", "e", "f"]))
            .or_else(|_| poly(decode_keys, ["a", "b", "c"]))?;
        let block_size = v
            .get("block_size")
            .and_then(serde_json::Value::as_u64)
            .map(|b| b as u32);
        let kv_capacity_tokens = v
            .get("kv_capacity_tokens")
            .and_then(serde_json::Value::as_u64)
            .or_else(|| {
                let blocks = v.get("kv_capacity_blocks")?.as_u64()?;
                Some(blocks * u64::from(block_size?))
            });
        let request_overhead_ms = v
            .get("request_overhead_ms")
            .or_else(|| v.get("per_request_overhead_ms"))
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(0.0);
        Ok(Self {
            prefill,
            decode,
            prefill_table,
            prefill_pass,
            kv_capacity_tokens,
            block_size,
            request_overhead_ms,
        })
    }

    /// The prefill point table, from `prefill_table_ms` (`[[tokens, ms], ..]`),
    /// `prefill_points` (`[{tokens, ms | prefill_ms | median_ms}, ..]`) or the
    /// harness's `prefill_points_ms` (`{"<tokens>": {"median_ms": ..}}`).
    fn table_of(v: &serde_json::Value) -> Option<Vec<(f64, f64)>> {
        let mut points: Vec<(f64, f64)> = Vec::new();
        if let Some(rows) = v
            .get("prefill_table_ms")
            .and_then(serde_json::Value::as_array)
        {
            for row in rows {
                if let (Some(t), Some(ms)) = (
                    row.get(0).and_then(serde_json::Value::as_f64),
                    row.get(1).and_then(serde_json::Value::as_f64),
                ) {
                    points.push((t, ms));
                }
            }
        } else if let Some(rows) = v
            .get("prefill_points")
            .and_then(serde_json::Value::as_array)
        {
            for row in rows {
                let ms = ["ms", "prefill_ms", "median_ms"]
                    .iter()
                    .find_map(|k| row.get(*k).and_then(serde_json::Value::as_f64));
                if let (Some(t), Some(ms)) =
                    (row.get("tokens").and_then(serde_json::Value::as_f64), ms)
                {
                    points.push((t, ms));
                }
            }
        } else if let Some(map) = v
            .get("prefill_points_ms")
            .and_then(serde_json::Value::as_object)
        {
            for (tokens, entry) in map {
                let ms = entry
                    .get("median_ms")
                    .and_then(serde_json::Value::as_f64)
                    .or_else(|| entry.as_f64());
                if let (Ok(t), Some(ms)) = (tokens.parse::<f64>(), ms) {
                    points.push((t, ms));
                }
            }
        }
        if points.len() < 2 {
            return None;
        }
        points.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        Some(points)
    }
}

/// Identity used to select synthetic output tokens, independent of scheduling.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OutputSeed {
    /// Preserve the existing request-ID-based output sequence.
    #[default]
    RequestId,
    /// Equal prompt token IDs produce equal outputs across transports and retries
    /// (the ids as the cache keys them: a media item's tokens by the item).
    Prompt,
}

/// Tunable parameters of the simulated engine. The scheduler is vLLM's pass
/// loop (a token budget per pass, running requests first, then FCFS waiting,
/// LIFO preemption when KV runs out) over a block-level KV pool with
/// reference counts and an LRU of idle cached blocks; override via
/// mock-worker flags.
#[derive(Clone, Debug)]
pub struct EngineParams {
    /// Pass duration model.
    pub timing: TimingModel,
    /// Token budget per pass (`max_num_batched_tokens`): each decode token
    /// costs one, prefill chunks take the rest.
    pub max_batched_tokens: u32,
    /// Max sequences in a pass (`max_num_seqs`).
    pub max_running: usize,
    /// KV cache capacity in tokens (`num_blocks × block_size`).
    pub kv_capacity_tokens: u64,
    /// The KV capacity the decode cost was calibrated against, or, for a
    /// worker given a pool of its own (`--worker-kv-tokens`), the fleet's
    /// pool when no calibration set it. When set, a decode step's utilisation
    /// is the decoding context over this reference, not over the configured
    /// pool, so shrinking the pool (`--kv-blocks`) changes how much fits, not
    /// how long a step takes: the engine's step time depends on the tokens it
    /// attends to, not on the pool size.
    pub decode_reference_tokens: Option<u64>,
    /// Cache block (page) size in tokens.
    pub block_size: u32,
    /// Whether prefix caching + KV-event emission are enabled.
    pub prefix_cache: bool,
    /// SGLang-style scheduling: a pass that contains prefill runs prefill only.
    pub prefill_first: bool,
    /// vLLM's `scheduler_reserve_full_isl`: a waiting request is admitted only
    /// when the free and evictable blocks could hold its whole prompt beyond
    /// its cached blocks, and admission stops at the first request that does
    /// not fit; only the pass's chunk is allocated at admission, the next
    /// chunks allocate as they run (the gate is read, not reserved, as in
    /// vLLM's `full_sequence_must_fit`). Off, the gate is skipped (the older,
    /// over-admitting behaviour).
    pub reserve_full_isl: bool,
    /// Identity used for synthetic output. Cancellation IDs and prompt-block cache keys
    /// stay unchanged; decode-block keys follow the generated output.
    pub output_seed: OutputSeed,
    /// Fixed per-request overhead in ms (a calibration's intercept that the
    /// pass polynomials do not explain): every event of a request's stream is
    /// delivered that much later, so TTFT and e2e grow by it and ITL does not.
    pub request_overhead_ms: f64,
    /// Capacity of the live KV-event broadcast channel.
    pub kv_broadcast_capacity: usize,
    /// How many recent KV-event batches to retain for subscriber replay.
    pub kv_replay_capacity: usize,
    /// The token ids every output starts with, before the synthetic ids: a
    /// stream shaped for a gateway that parses the engine's tokens (a channel
    /// header, say). Empty by default.
    pub output_prefix: Vec<u32>,
    /// What the engine sends for each id of its synthetic draw, the draw's
    /// ids in order: the ids the tokenizer the worker serves decodes. `None`
    /// sends the id drawn.
    pub output_table: Option<Arc<[u32]>>,
    /// The data-parallel rank this engine stamps on its KV-event batches
    /// (`KvEventBatch.dp_rank`): 0 for a single-rank engine, the rank's index
    /// for one of a gRPC worker's `--grpc-dp-size` ranks.
    pub dp_rank: i32,
    /// The KV cache groups the engine publishes, exactly one of them its
    /// main-attention group, at any index (one group of full attention by
    /// default). A hybrid engine names more: every group's events carry its
    /// index, kind and window ([`KvCacheGroup`]); the main group's index is
    /// [`KvCacheGroup::main_index`].
    pub kv_cache_groups: Vec<KvCacheGroup>,
    /// Every pass takes this many times the timing model's duration: above
    /// 1 an engine slower than its peers, below 1 a faster one
    /// (`--worker-pass-time-scale`); 1 by default.
    pub pass_time_scale: f64,
    /// Capacity in blocks of the process-wide shared KV tier (a 3FS- or
    /// Mooncake-style store every engine of the process writes its completed
    /// blocks to and restores prefixes from, `--global-l3-blocks`); 0, the
    /// default, turns it off.
    pub global_l3_blocks: u64,
    /// What restoring one token from the shared tier adds to the pass, in ms
    /// (`--global-l3-ms-per-token`): the load stalls the pass, as a
    /// synchronous load would. 0 by default.
    pub global_l3_ms_per_token: f64,
}

/// One KV cache group of a hybrid engine, as vLLM's hybrid KV-cache manager
/// has them: an attention kind (`full_attention`, `mla_attention`,
/// `sliding_window`, `sliding_window_mla`, `mamba`, ...) and, for a window
/// group, its window in tokens.
///
/// Every group shares the block size and the block hashes (vLLM hashes a
/// block without its group; the group is a field of the event). What differs
/// is which blocks a group keeps, and the mock follows vLLM 0.31.0's default
/// retention: the main group keeps every full block; a sliding-window group
/// keeps only the `ceil((window - 1) / block_size)` blocks ending at the
/// prompt's aligned replay boundary (what a later request can resume from);
/// a Mamba group keeps the one state block ending there. vLLM writes a
/// sparse group's store with the step's whole token span and the kept hashes
/// only; so does the mock's vLLM wire (`Published::spans`). The gRPC stream
/// carries every group's events unfiltered, the kept blocks with their own
/// tokens: a servicer's relay forwards every group (a sparse group's store
/// as its hashes), the gateway indexes the main group and keeps the other
/// groups' blocks in a per-worker view that bounds its overlap the way the
/// engine does. The mock's own prefix hit and `cached_tokens` are that
/// engine rule: the fixed point over its groups (`hit_over_groups`).
///
/// The kinds the flag takes are [`KvCacheGroup::KINDS_HELP`]: the dense
/// main-attention kinds and `mamba` take no window, the window kinds need one,
/// and at most one group is a main-attention kind ([`KvCacheGroup::MAIN_KINDS`]),
/// at any index: an engine may publish its main group behind its window groups,
/// and a model without one starts with a window group.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvCacheGroup {
    pub kind: String,
    pub sliding_window: u32,
}

impl KvCacheGroup {
    /// The main-attention kinds, the gateway's list: exactly one group is one
    /// of them, at any index, the dense group every block is stored in (the
    /// pool's default mask of an unrecorded block is that group alone).
    pub const MAIN_KINDS: [&'static str; 3] =
        ["full_attention", "mla_attention", "sink_full_attention"];
    /// The kinds whose stores keep a window tail; a window in tokens is required.
    pub const WINDOW_KINDS: [&'static str; 2] = ["sliding_window", "sliding_window_mla"];
    /// The kinds without a window: the dense main-attention kinds and the Mamba state group.
    pub const UNWINDOWED_KINDS: [&'static str; 4] = [
        "full_attention",
        "mla_attention",
        "sink_full_attention",
        "mamba",
    ];
    /// The accepted specs, as the flag's help and errors list them.
    pub const KINDS_HELP: &'static str = "full_attention, mla_attention, sink_full_attention, \
                                          sliding_window:<tokens>, sliding_window_mla:<tokens>, mamba";

    /// The main-attention group every engine has.
    pub fn full_attention() -> Self {
        Self {
            kind: "full_attention".to_string(),
            sliding_window: 0,
        }
    }

    /// The index of the main-attention group among `groups`: the one group of
    /// a main-attention kind, wherever the engine publishes it (the flag
    /// allows at most one); 0 for a list that names none, which a caller
    /// reads only after `unrecorded_mask` or the kinds said there is one.
    pub fn main_index(groups: &[KvCacheGroup]) -> usize {
        groups
            .iter()
            .position(|group| Self::MAIN_KINDS.contains(&group.kind.as_str()))
            .unwrap_or(0)
    }

    /// Whether this group keeps the block at `index` of a request whose
    /// prompt's aligned replay boundary (the last block boundary at or before
    /// its last prompt token) starts block `boundary_block`: a retained tail
    /// ends at block `boundary_block - 1`.
    fn retains(&self, index: usize, boundary_block: usize, block_size: usize) -> bool {
        match self.kind.as_str() {
            "sliding_window" | "sliding_window_mla" => {
                let window = self.sliding_window.max(1) as usize;
                let need = (window - 1).div_ceil(block_size.max(1)).max(1);
                index < boundary_block && index + need >= boundary_block
            }
            "mamba" => index + 1 == boundary_block,
            _ => true,
        }
    }
}

impl Default for EngineParams {
    fn default() -> Self {
        Self {
            timing: TimingModel::polynomial(),
            max_batched_tokens: 8192,
            max_running: 256,
            kv_capacity_tokens: 524_288,
            decode_reference_tokens: None,
            block_size: 16,
            prefix_cache: true,
            prefill_first: false,
            reserve_full_isl: true,
            output_seed: OutputSeed::default(),
            request_overhead_ms: 0.0,
            kv_broadcast_capacity: 1024,
            kv_replay_capacity: 4096,
            output_prefix: Vec::new(),
            output_table: None,
            dp_rank: 0,
            kv_cache_groups: vec![KvCacheGroup::full_attention()],
            pass_time_scale: 1.0,
            global_l3_blocks: 0,
            global_l3_ms_per_token: 0.0,
        }
    }
}

impl EngineParams {
    /// KV capacity in blocks.
    fn capacity_blocks(&self) -> u64 {
        (self.kv_capacity_tokens / u64::from(self.block_size.max(1))).max(1)
    }
}

// ---------------------------------------------------------------------------
// Public request / event types (transport-agnostic)
// ---------------------------------------------------------------------------

/// A request submitted to the engine. The transport (gRPC/HTTP) renders the
/// resulting [`GenEvent`] stream into the wire format the gateway expects.
pub struct NewRequest {
    pub request_id: String,
    /// The prompt's token ids (gRPC supplies real ids from the gateway's
    /// tokenizer; HTTP supplies synthetic ids derived from the prompt text).
    pub prompt_token_ids: Vec<u32>,
    /// Requested output length. A zero generates nothing (a prefill-only
    /// request); an omitted limit is resolved by the lane before it submits.
    pub max_new: u32,
    /// The choice this request samples, 0 for a single one: admission salts
    /// the output seed with it, so the n choices of one request differ.
    pub choice: u32,
    /// Sink for this request's generation events.
    pub events: mpsc::UnboundedSender<GenEvent>,
}

/// One unit of generation output for a request.
#[derive(Clone, Debug)]
pub enum GenEvent {
    /// A single decoded token. `prompt_tokens` / `cached_tokens` are constant
    /// for the request and repeated for parity with real engines' chunk fields.
    Token {
        token_id: u32,
        prompt_tokens: u32,
        cached_tokens: u32,
    },
    /// Terminal event; the stream ends after this.
    Done {
        finish_reason: &'static str,
        prompt_tokens: u32,
        completion_tokens: u32,
        cached_tokens: u32,
    },
}

/// A point-in-time view of engine load, served via `GetLoads` / `/v1/loads`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LoadSnapshot {
    pub num_running_reqs: i32,
    pub num_waiting_reqs: i32,
    pub num_waiting_uncached_tokens: i32,
    pub num_used_tokens: i32,
    pub max_total_num_tokens: i32,
    pub max_running_requests: i32,
    pub token_usage: f64,
    pub gen_throughput: f64,
    /// Computed prompt tokens per second over the recent prefill passes
    /// (the timing model's prefill cost per pass); `None` before the first
    /// pass that prefilled anything and again once the last one is a minute
    /// old (`PREFILL_RATE_TTL`, applied where the engine's snapshot is read,
    /// so an idle engine expires it too), as the servicers' trackers report
    /// it (they want two samples within the minute, the mock reports from
    /// its first).
    pub prefill_throughput: Option<f64>,
    pub cache_hit_rate: f64,
    /// Cached blocks (referenced or idle) in the KV pool.
    pub num_cached_blocks: i32,
    /// Requests preempted so far (LIFO, on KV exhaustion).
    pub num_preemptions: i64,
    /// KV-event batches produced so far (the current gRPC sequence number).
    pub num_kv_batches: i64,
    /// Context tokens of the requests the rank runs, the prompt plus the
    /// committed output of each as its sequence holds them right now: a
    /// request still waiting holds none, and a prefix two requests share
    /// counts for both. A servicer sends it where its wire's load report
    /// has the figure. `None` on the row of a worker that runs no engine:
    /// it holds requests and counts none of them.
    pub num_resident_tokens: Option<i64>,
}

// ---------------------------------------------------------------------------
// Engine handle
// ---------------------------------------------------------------------------

/// Shared state readable from the transport handlers while the actor runs.
struct EngineShared {
    snapshot: RwLock<PublishedLoad>,
    /// Every published batch, as the publisher task releases it.
    kv_tx: broadcast::Sender<Published>,
    /// Hands batches from the actor to the publisher task with their release time.
    publish_tx: mpsc::UnboundedSender<(Published, Instant)>,
    /// Hands a request's events to the delivery task with their release time
    /// (the per-request overhead); unused when the overhead is zero.
    deliver_tx: mpsc::UnboundedSender<(Instant, mpsc::UnboundedSender<GenEvent>, GenEvent)>,
    kv_replay: Mutex<VecDeque<Arc<common::KvEventBatch>>>,
    prefix_cache: bool,
    block_size: u32,
    /// The engine's KV cache groups, for the prefix hit over the mirror.
    kv_cache_groups: Vec<KvCacheGroup>,
    /// Whether the engine restores from the shared tier.
    global_l3: bool,
    /// Worker name for records and the admin API (`grpc:<port>` / `http:<port>`).
    name: String,
    /// Mirror of the actor's cache block keys with the groups that keep each
    /// (one bit per group index), so sibling engines and the admin API can
    /// read it without entering the actor: the fleet oracle ("which worker
    /// holds the most of this prompt") is a read over these.
    cache_mirror: RwLock<KeyMap<u8>>,
    /// Fault hooks, switched on through the admin API.
    faults: Faults,
    /// Ends every open event stream when its value changes (the cut hook).
    cut_streams: watch::Sender<u64>,
    /// Wakes a paused actor.
    resume: Notify,
    /// Wakes, at the resume, every answer the worker holds outside the actor
    /// while the engine is paused ([`Engine::until_resumed`]).
    resumed: Notify,
    /// The actor's last pass (or the dispatch onto an idle engine), in
    /// milliseconds on `output_clock`, and the requests it holds (running or
    /// queued): what a servicer's own bookkeeping knows about a frozen
    /// engine, read by [`Engine::output_silence`].
    output_clock: Instant,
    last_output_ms: AtomicU64,
    in_flight: AtomicUsize,
}

impl EngineShared {
    /// Stamp a pass (or a dispatch onto an idle engine) now.
    fn note_output(&self) {
        let millis = u64::try_from(self.output_clock.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.last_output_ms.store(millis, Ordering::Relaxed);
    }

    /// Publish the actor's snapshot with the time of its last prefill pass.
    /// While the load-lag hook is set the snapshot also joins the history a
    /// trailing report is read from. A millisecond keeps the last snapshot
    /// published in it, under that snapshot's own instant, so a report
    /// states no count before the engine published it; the oldest entry is
    /// never replaced, and of the entries older than the lag only the
    /// newest stays, the one a report states now.
    fn publish(&self, state: &SchedulerState, snapshot: LoadSnapshot) {
        let published = PublishedLoad {
            snapshot,
            prefill_at: state.prefill_at(),
        };
        *self.snapshot.write().unwrap_or_else(|p| p.into_inner()) = published.clone();
        // Read after the write: a hook set meanwhile starts from this snapshot.
        let lag = Duration::from_millis(self.faults.load_lag_ms.load(Ordering::Relaxed));
        if lag.is_zero() {
            return;
        }
        let now = Instant::now();
        let mut history = self
            .faults
            .load_history
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        while history
            .get(1)
            .is_some_and(|(at, _)| now.saturating_duration_since(*at) >= lag)
        {
            history.pop_front();
        }
        let millis = |at: Instant| at.saturating_duration_since(self.output_clock).as_millis();
        let kept = history.len();
        match history.back_mut() {
            Some(last) if kept > 1 && millis(last.0) == millis(now) => *last = (now, published),
            _ => history.push_back((now, published)),
        }
    }
}

/// The actor's last snapshot and when its last prefill pass ended. The actor
/// publishes a snapshot at the end of a pass and once more when it goes
/// idle, then builds none until its next message; the rate's expiry is
/// applied where the snapshot is read ([`Engine::load`]), so an idle or
/// paused engine stops reporting the rate a minute after that pass, as a
/// servicer's tracker does once its samples expired.
#[derive(Clone)]
struct PublishedLoad {
    snapshot: LoadSnapshot,
    prefill_at: Option<Instant>,
}

impl PublishedLoad {
    fn idle(p: &EngineParams) -> Self {
        Self {
            snapshot: LoadSnapshot::idle(p),
            prefill_at: None,
        }
    }
}

/// Fault hooks the admin API switches on: batches lost on the wire, published
/// twice or in the other order, event streams cut, delayed publishing,
/// delayed admission, a load report that trails the engine or stands
/// still, a frozen engine, a publisher restart, and requests answered with
/// an error status, held back or cut mid-stream.
#[derive(Default)]
struct Faults {
    /// Event batches still to lose on the wire.
    drop_batches: AtomicU32,
    dropped_total: AtomicU64,
    /// Event batches still to publish twice.
    duplicate_batches: AtomicU32,
    duplicated_total: AtomicU64,
    /// Pairs of event batches still to publish in the other order.
    swap_pairs: AtomicU32,
    swapped_total: AtomicU64,
    /// The first batch of a pair under way: it goes out behind the next.
    swap_held: Mutex<Option<(Published, Instant)>>,
    /// Event streams the cut hook ended.
    stream_cuts: AtomicU64,
    /// Publishing delay after a pass ends, in ms.
    delay_ms: AtomicU64,
    /// How long each new request is held before the engine sees it, in ms:
    /// a backlog in transit between the gateway and the engine's queue. The
    /// load record does not count a held request.
    admit_delay_ms: AtomicU64,
    /// At most this many new requests per second enter the engine (0 = no
    /// cap); the rest wait their turn, unseen by the load record: a
    /// throttled input path.
    admit_per_sec: AtomicU64,
    /// The next admission slot under the cap.
    admit_next: tokio::sync::Mutex<Option<Instant>>,
    /// The engine is frozen: no passes until resumed.
    paused: AtomicBool,
    /// The status a load poll is answered with instead of a report (0 =
    /// none): a worker whose load call fails, or is not implemented.
    load_fail_status: AtomicU16,
    /// The engine pushes no load report: a worker whose pushed reports
    /// stop, so that the last one ages. A load poll is no push.
    load_muted: AtomicBool,
    /// Publisher generation; a restart bumps it.
    generation: AtomicU64,
    restarts: AtomicU64,
    /// The request fault, while one is armed.
    fail: Mutex<Option<RequestFault>>,
    /// Requests answered with the fault's status before admission.
    failed_total: AtomicU64,
    /// Streams cut with the fault's status after their first tokens, counted
    /// by the worker paths where they end the stream (`Engine::cut_counter`).
    cut_total: Arc<AtomicU64>,
    /// Requests held back by the fault's stall.
    stalled_total: AtomicU64,
    /// How long the engine holds before the pass that first runs a prompt
    /// longer than any it has run, in ms (0 = none): a kernel built for a
    /// new shape, during which the engine produces nothing while its load
    /// record keeps flowing and its silence grows.
    cold_shape_ms: AtomicU64,
    /// How far a load report trails the engine, in ms (0 = none): a report
    /// states the snapshot that stood this long before it is read, as an
    /// engine whose counters trail its intake reports.
    load_lag_ms: AtomicU64,
    /// The snapshots a trailing report is read from, oldest first, each
    /// with the instant it was published: the report that stood when the
    /// lag was set, then what the engine published since, less the entries
    /// a newer one older than the lag made of no use.
    load_history: Mutex<VecDeque<(Instant, PublishedLoad)>>,
    /// The load-freeze hook is set: every load report states
    /// `load_standing`, whatever the engine holds meanwhile.
    load_frozen: AtomicBool,
    /// The report that stands while the load-freeze hook is set, written
    /// with `load_frozen` under this lock. A report takes the lock only
    /// while the hook is set.
    load_standing: Mutex<Option<LoadSnapshot>>,
}

/// A request fault the admin API arms: what the worker answers instead of
/// serving, for how long, and whether before admission or after some output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RequestFault {
    /// The HTTP status to answer (the gRPC worker maps it to a status code);
    /// 0 serves the request after the stall.
    pub status: u16,
    /// How long the request is held before the answer.
    pub stall: Duration,
    /// Serve this many tokens, then cut the stream with `status`; `None`
    /// answers before admission, so the request never counts as served.
    pub after_tokens: Option<u32>,
    /// End the stream the way an engine that failed the request does: a
    /// `Complete` whose finish reason is `error` after `after_tokens` tokens,
    /// instead of a status.
    pub finish_error: bool,
    /// How long the fault stays armed.
    pub scope: FaultScope,
}

/// How long a request fault stays armed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FaultScope {
    /// Until cleared.
    Open,
    /// The next N requests.
    Requests(u32),
    /// Every request until this instant.
    Until(Instant),
}

/// What the armed request fault does to one request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Injected {
    pub status: u16,
    pub stall: Duration,
    pub after_tokens: Option<u32>,
    pub finish_error: bool,
}

/// The hooks' current state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FaultStatus {
    pub drop_pending: u32,
    pub dropped_total: u64,
    pub duplicate_pending: u32,
    pub duplicated_total: u64,
    pub swap_pending: u32,
    /// A batch waits for its pair: `swap?pairs=0` releases it.
    pub swap_waiting: bool,
    pub swapped_total: u64,
    pub stream_cuts: u64,
    pub delay_ms: u64,
    pub admit_delay_ms: u64,
    pub admit_per_sec: u64,
    pub paused: bool,
    pub load_fail_status: u16,
    pub load_muted: bool,
    pub generation: u64,
    pub restarts: u64,
    /// The armed request fault, if any.
    pub fail: Option<RequestFault>,
    pub failed_total: u64,
    pub cut_total: u64,
    pub stalled_total: u64,
    pub cold_shape_ms: u64,
    pub load_lag_ms: u64,
    pub load_frozen: bool,
}

/// What the engine itself would serve from cache for a prompt right now.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CacheTruth {
    pub cached_tokens: u32,
    pub cached_blocks: u32,
    /// Of `cached_tokens`, those the shared tier would restore.
    pub restored_tokens: u32,
    pub block_size: u32,
}

/// A batch as the publisher releases it to every transport.
#[derive(Clone, Debug)]
pub(crate) struct Published {
    /// Shared with the replay buffer: a transport that needs its own copy
    /// makes it.
    pub batch: Arc<common::KvEventBatch>,
    /// The whole token span of each sparse cache-group store in `batch`, by
    /// event index: what the engine's `cache_full_blocks` writes as a
    /// masked group's `token_ids` (the step's full range) while the store's
    /// hashes name only the blocks the group retains. The vLLM wire writes
    /// it; the gRPC stream, the relay's output, carries the blocks alone.
    pub spans: Vec<(usize, Vec<u32>)>,
    /// Lost on the wire by a drop hook: not delivered live, kept for replay.
    pub dropped: bool,
    /// The publisher generation the batch belongs to.
    pub generation: u64,
    /// Where a sequence hook put the batch among its neighbours.
    pub place: Place,
}

/// Where a duplicate or swap hook put a batch among its neighbours. A batch
/// of the event stream carries the engine's sequence, so the fault shows
/// there by itself. A transport that numbers the batches it is handed reads
/// the place, and gives each batch the sequence of its turn in the engine's
/// order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Place {
    /// In its turn.
    InTurn,
    /// A second copy of the batch released just ahead of it.
    Again,
    /// The second of a swapped pair, released ahead of the first.
    Ahead,
    /// The first of a swapped pair, released behind the second.
    Behind,
}

/// Messages into the engine actor.
enum EngineMsg {
    /// A request, and the ids the cache keys its prompt by where they differ
    /// from the ids as sent ([`Engine::submit_keyed`]).
    Request(NewRequest, Option<Vec<u32>>),
    Abort(String),
    /// Drop every cached block and announce `AllBlocksCleared` (an engine
    /// restart, as far as the gateway's index is concerned).
    Reset,
    /// The publisher restarts: sequence numbers start over, the replay
    /// buffer is emptied, the cache is kept. Acknowledged once applied.
    RestartPublisher(oneshot::Sender<()>),
}

/// One admitted request as seen by the engine: the ground truth for routing
/// accuracy. `oracle_tokens` is the best cached prefix any worker of this
/// process held when the request arrived (the router's ideal choice).
#[derive(Clone, Debug)]
pub(crate) struct RequestRecord {
    pub seq: u64,
    pub request_id: String,
    pub worker: String,
    pub prompt_tokens: u32,
    pub cached_tokens: u32,
    /// Of `cached_tokens`, those restored from the shared tier.
    pub restored_tokens: u32,
    pub oracle_tokens: u32,
    pub queued_ms: f64,
    pub running_at_admit: u32,
    pub waiting_at_admit: u32,
    pub admitted_unix_ms: u64,
}

/// Every engine in this process, for the fleet oracle and the admin API:
/// one shared list, so the arrival of a request takes the pointer and copies
/// no handle. A registration that meets a reader copies the list once.
fn fleet() -> &'static Mutex<Arc<Vec<Engine>>> {
    static FLEET: OnceLock<Mutex<Arc<Vec<Engine>>>> = OnceLock::new();
    FLEET.get_or_init(|| Mutex::new(Arc::new(Vec::new())))
}

/// Recent admitted-request records across the fleet (a ring buffer).
fn records() -> &'static Mutex<(u64, VecDeque<RequestRecord>)> {
    static RECORDS: OnceLock<Mutex<(u64, VecDeque<RequestRecord>)>> = OnceLock::new();
    RECORDS.get_or_init(|| Mutex::new((0, VecDeque::new())))
}

pub(crate) const RECORD_CAPACITY: usize = 500_000;

/// How long the last prefill pass keeps the snapshot's measured input
/// capacity: the servicers' load trackers drop their samples after a minute,
/// and a worker idle that long is priced by the fallback again.
const PREFILL_RATE_TTL: Duration = Duration::from_secs(60);

/// The longest lag the load-lag hook takes, in ms: it bounds the history
/// of snapshots a trailing report is read from.
const MAX_LOAD_LAG_MS: u64 = 60_000;

/// The process-wide shared KV tier (`--global-l3-blocks`): block keys in LRU
/// order. A pass writes the blocks it completed once its time has passed
/// ([`publish_to_global_l3`]), tail-first, so the head of a chain one pass
/// completes outlives its tail, as in the engine's own pool (a chain
/// completed over several passes ages from its first pass's blocks);
/// admission restores the run of blocks that continues a prompt's local
/// prefix hit.
#[derive(Default)]
struct GlobalL3 {
    tick_of: KeyMap<u64>,
    lru: BTreeSet<(u64, u64)>,
    tick: u64,
    /// Tokens restored from the tier, process-wide.
    restored_tokens: u64,
}

impl GlobalL3 {
    fn touch(&mut self, h: u64) {
        if let Some(t) = self.tick_of.get(&h) {
            self.lru.remove(&(*t, h));
        }
        self.tick += 1;
        self.tick_of.insert(h, self.tick);
        self.lru.insert((self.tick, h));
    }

    /// Write `keys` tail-first, then evict the least recently written down to
    /// `capacity`.
    fn insert(&mut self, keys: &[u64], capacity: u64) {
        for &h in keys.iter().rev() {
            self.touch(h);
        }
        while self.tick_of.len() as u64 > capacity {
            let Some(&(t, h)) = self.lru.iter().next() else {
                break;
            };
            self.lru.remove(&(t, h));
            self.tick_of.remove(&h);
        }
    }

    /// Number of consecutive blocks from the start of `keys` the tier holds.
    /// A look leaves the LRU as it is: the blocks a pass restores are written
    /// back when it publishes.
    fn match_prefix(&self, keys: &[u64]) -> usize {
        keys.iter()
            .take_while(|k| self.tick_of.contains_key(k))
            .count()
    }
}

/// The process-wide shared KV tier every engine writes to and restores from.
fn global_l3() -> &'static Mutex<GlobalL3> {
    static L3: OnceLock<Mutex<GlobalL3>> = OnceLock::new();
    L3.get_or_init(|| Mutex::new(GlobalL3::default()))
}

/// Blocks held and tokens restored by the shared tier so far.
pub(crate) fn global_l3_stats() -> (usize, u64) {
    let l3 = global_l3().lock().unwrap_or_else(|p| p.into_inner());
    (l3.tick_of.len(), l3.restored_tokens)
}

/// What a pass leaves in the shared tier once its time has passed (`run`
/// calls this after the pass's sleep, before it publishes the pass's other
/// outputs): the blocks it completed, written, and the tokens it restored,
/// counted. Nothing while the tier is off.
fn publish_to_global_l3(p: &EngineParams, inserted: &[(u64, u8)], restored_tokens: u32) {
    if !(p.prefix_cache && p.global_l3_blocks > 0) {
        return;
    }
    let keys: Vec<u64> = inserted.iter().map(|(key, _)| *key).collect();
    let mut l3 = global_l3().lock().unwrap_or_else(|p| p.into_inner());
    l3.restored_tokens += u64::from(restored_tokens);
    l3.insert(&keys, p.global_l3_blocks);
}

/// Blocks the shared tier would restore for a prompt of `prompt_len` tokens
/// whose first `cached_blocks` of `keys` the engine holds: the run the tier
/// holds next, one fewer when the two cover the prompt whole (its last block
/// is computed, as at admission). 0 while the tier is off.
fn restorable_blocks(
    keys: &[u64],
    cached_blocks: usize,
    prompt_len: u32,
    p: &EngineParams,
) -> usize {
    if !(p.prefix_cache && p.global_l3_blocks > 0) {
        return 0;
    }
    let held = global_l3()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .match_prefix(&keys[cached_blocks..]);
    if held > 0 && (cached_blocks + held) as u32 * p.block_size.max(1) >= prompt_len {
        held - 1
    } else {
        held
    }
}

/// All engines registered in this process, as handles of the caller's own.
pub(crate) fn fleet_engines() -> Vec<Engine> {
    let list = fleet_shared();
    #[cfg(test)]
    FLEET_HANDLES_CLONED.set(FLEET_HANDLES_CLONED.get() + list.len());
    list.to_vec()
}

/// The engines registered in this process as the list stands, with no
/// handle cloned: what the arrival of a request reads.
fn fleet_shared() -> Arc<Vec<Engine>> {
    Arc::clone(&fleet().lock().unwrap_or_else(|p| p.into_inner()))
}

#[cfg(test)]
thread_local! {
    /// The engine handles `fleet_engines` cloned on this thread. A test reads
    /// it to pin that the arrival of a request asks it for none.
    static FLEET_HANDLES_CLONED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Records with `seq > since`, oldest first, at most `limit`.
pub(crate) fn records_since(since: u64, limit: usize) -> Vec<RequestRecord> {
    let guard = records().lock().unwrap_or_else(|p| p.into_inner());
    page_since(&guard.1, since, limit)
}

/// [`records_since`] on `ring`, whose lock is the caller's. The ring is
/// ascending by `seq` (`push_record` numbers a record under that lock and
/// only the front leaves), so a search finds where the page starts: the
/// records ahead of the cursor are not read one by one.
fn page_since(ring: &VecDeque<RequestRecord>, since: u64, limit: usize) -> Vec<RequestRecord> {
    if limit == 0 {
        return Vec::new();
    }
    // A cursor older than the front starts there, as a first page does; any
    // other is found by a search.
    let first = if ring.front().is_some_and(|record| record.seq > since) {
        0
    } else {
        ring.partition_point(|record| {
            #[cfg(test)]
            PAGE_START_READS.set(PAGE_START_READS.get() + 1);
            record.seq <= since
        })
    };
    ring.range(first..).take(limit).cloned().collect()
}

#[cfg(test)]
thread_local! {
    /// The records the search of `page_since` read on this thread. A test
    /// reads it to pin that a page far into the ring is found by a search,
    /// not by a walk of the records ahead of it.
    static PAGE_START_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn push_record(mut record: RequestRecord) {
    let mut guard = records().lock().unwrap_or_else(|p| p.into_inner());
    guard.0 += 1;
    record.seq = guard.0;
    guard.1.push_back(record);
    while guard.1.len() > RECORD_CAPACITY {
        guard.1.pop_front();
    }
}

fn unix_ms(at: SystemTime) -> u64 {
    at.duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Seconds since the Unix epoch, as the engines stamp their event batches.
pub(crate) fn unix_seconds() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// A cloneable handle to one simulated engine.
#[derive(Clone)]
pub struct Engine {
    tx: mpsc::UnboundedSender<EngineMsg>,
    shared: Arc<EngineShared>,
}

/// Concrete KV-event stream type returned to the gRPC `subscribe_kv_events` RPC.
pub type KvEventStream = Pin<Box<dyn Stream<Item = Result<common::KvEventBatch, Status>> + Send>>;

impl Engine {
    /// Spawn the engine actor and return a handle to it.
    ///
    /// The actor task is detached intentionally: when the last [`Engine`] handle
    /// drops, its request channel closes and `run` returns, so there is nothing
    /// to wait on at shutdown.
    pub fn spawn(params: EngineParams) -> Engine {
        Self::spawn_named(params, String::new(), false)
    }

    /// Spawn a named engine; `register` adds it to the process fleet, which
    /// the arrival-time oracle and the admin API read.
    #[expect(
        clippy::disallowed_methods,
        reason = "engine actor self-terminates when its request channel closes"
    )]
    pub fn spawn_named(params: EngineParams, name: String, register: bool) -> Engine {
        let (tx, rx) = mpsc::unbounded_channel();
        let (kv_tx, _) = broadcast::channel(params.kv_broadcast_capacity.max(1));
        let (publish_tx, publish_rx) = mpsc::unbounded_channel();
        let (deliver_tx, deliver_rx) = mpsc::unbounded_channel();
        let shared = Arc::new(EngineShared {
            snapshot: RwLock::new(PublishedLoad::idle(&params)),
            kv_tx: kv_tx.clone(),
            publish_tx,
            deliver_tx,
            kv_replay: Mutex::new(VecDeque::new()),
            prefix_cache: params.prefix_cache,
            block_size: params.block_size,
            kv_cache_groups: params.kv_cache_groups.clone(),
            global_l3: params.prefix_cache && params.global_l3_blocks > 0,
            name,
            cache_mirror: RwLock::new(KeyMap::default()),
            faults: Faults::default(),
            cut_streams: watch::channel(0).0,
            resume: Notify::new(),
            resumed: Notify::new(),
            output_clock: Instant::now(),
            last_output_ms: AtomicU64::new(0),
            in_flight: AtomicUsize::new(0),
        });
        // The publisher task releases batches in order at their release time
        // (the delay hook) and ends with the actor, which owns its sender.
        tokio::spawn(publish(publish_rx, kv_tx));
        tokio::spawn(deliver(deliver_rx));
        tokio::spawn(run(params, rx, shared.clone()));
        let engine = Engine { tx, shared };
        if register {
            let mut list = fleet().lock().unwrap_or_else(|p| p.into_inner());
            Arc::make_mut(&mut list).push(engine.clone());
        }
        engine
    }

    /// Submit a request. Dropped silently if the engine has shut down.
    pub fn submit(&self, req: NewRequest) {
        self.submit_keyed(req, None);
    }

    /// Submit a request whose prompt the cache keys by `key_token_ids`, one
    /// for each id of the prompt, where they are given: the keyed ids of a
    /// transport whose engine keys a media item's tokens by the item and
    /// keeps the ids as sent in its stored-block events.
    pub(crate) fn submit_keyed(&self, req: NewRequest, key_token_ids: Option<Vec<u32>>) {
        let _ = self.tx.send(EngineMsg::Request(req, key_token_ids));
    }

    /// Abort a queued or running request. Unknown or completed IDs are harmless.
    pub(crate) fn abort(&self, request_id: String) {
        let _ = self.tx.send(EngineMsg::Abort(request_id));
    }

    /// Clear the prefix cache and announce it (`AllBlocksCleared`).
    pub fn reset(&self) {
        let _ = self.tx.send(EngineMsg::Reset);
    }

    /// Lose the next `batches` event batches on the wire (they stay in the
    /// replay buffer).
    pub(crate) fn fault_drop(&self, batches: u32) {
        self.shared
            .faults
            .drop_batches
            .store(batches, Ordering::Relaxed);
    }

    /// Publish each of the next `batches` event batches twice (the replay
    /// buffer keeps one).
    pub(crate) fn fault_duplicate(&self, batches: u32) {
        self.shared
            .faults
            .duplicate_batches
            .store(batches, Ordering::Relaxed);
    }

    /// Publish the next `pairs` pairs of event batches in the other order:
    /// the first of a pair waits for the second and goes out behind it.
    /// Zero releases a batch that waits.
    pub(crate) fn fault_swap(&self, pairs: u32) {
        let faults = &self.shared.faults;
        faults.swap_pairs.store(pairs, Ordering::Relaxed);
        if pairs == 0 {
            let mut held = faults.swap_held.lock().unwrap_or_else(|p| p.into_inner());
            // Sent under the lock, so no batch the engine releases passes it.
            if let Some(first) = held.take() {
                let _ = self.shared.publish_tx.send(first);
            }
        }
    }

    /// End every open `SubscribeKvEvents` stream of the engine, the
    /// loads-only kind too, with `UNAVAILABLE`, as a cut connection does. The
    /// engine, its sequence and its replay buffer stay, so a subscriber that
    /// comes back resumes after its cursor. A ZMQ subscriber holds no stream
    /// of its own to end: the hook leaves that wire alone, and `stream_cuts`
    /// counts the streams it ended.
    pub(crate) fn fault_cut_streams(&self) {
        let open = self.shared.cut_streams.receiver_count();
        self.shared
            .faults
            .stream_cuts
            .fetch_add(u64::try_from(open).unwrap_or(u64::MAX), Ordering::Relaxed);
        self.shared.cut_streams.send_modify(|cuts| *cuts += 1);
    }

    /// Publish every batch `ms` milliseconds after its pass ends (0 clears).
    pub(crate) fn fault_delay_ms(&self, ms: u64) {
        self.shared.faults.delay_ms.store(ms, Ordering::Relaxed);
    }

    /// Hold every new request `ms` milliseconds before the engine sees it
    /// (0 clears): the gateway has dispatched it, the load record does not
    /// count it yet.
    pub(crate) fn fault_admit_delay_ms(&self, ms: u64) {
        self.shared
            .faults
            .admit_delay_ms
            .store(ms, Ordering::Relaxed);
    }

    /// Hold the engine `ms` milliseconds before the pass that first runs a
    /// prompt longer than any it has run (0 clears): a kernel built for a
    /// new shape, the engine producing nothing meanwhile while its load
    /// record flows and its silence grows. Paid once per new longest prompt;
    /// the prompts run before the hook was set count as shapes run.
    pub(crate) fn fault_cold_shape_ms(&self, ms: u64) {
        self.shared
            .faults
            .cold_shape_ms
            .store(ms, Ordering::Relaxed);
    }

    /// Have every load report state the counts the engine published `ms`
    /// milliseconds before the report is read (0 clears, a minute at most):
    /// an engine whose counters trail its intake. The requests are served
    /// on time. A lag set on an engine that had none starts from the report
    /// that stands; one set over another keeps the history it has, and a
    /// cleared one gives the history's room back.
    pub(crate) fn fault_load_lag_ms(&self, ms: u64) {
        let faults = &self.shared.faults;
        let ms = ms.min(MAX_LOAD_LAG_MS);
        let mut history = faults
            .load_history
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let was = faults.load_lag_ms.swap(ms, Ordering::Relaxed);
        if ms == 0 {
            *history = VecDeque::new();
        } else if was == 0 {
            let standing = self
                .shared
                .snapshot
                .read()
                .unwrap_or_else(|p| p.into_inner())
                .clone();
            history.clear();
            history.push_back((Instant::now(), standing));
        }
    }

    /// Have every load report state what a report reads now, until the hook
    /// is turned off: an engine that serves its requests while its counters
    /// stand still. Set again while it is set, the report that stands stays.
    pub(crate) fn fault_load_freeze(&self, on: bool) {
        let faults = &self.shared.faults;
        let mut standing = faults
            .load_standing
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if !on {
            *standing = None;
        } else if standing.is_none() {
            *standing = Some(self.load_at(Instant::now()));
        }
        faults.load_frozen.store(on, Ordering::Relaxed);
    }

    /// Let at most `per_sec` new requests per second into the engine (0
    /// clears); the rest wait their turn, unseen by the load record.
    pub(crate) fn fault_admit_per_sec(&self, per_sec: u64) {
        self.shared
            .faults
            .admit_per_sec
            .store(per_sec, Ordering::Relaxed);
    }

    /// The admission gate a new request passes before the engine sees it:
    /// the hold, then the rate cap. Returns at once while neither is set.
    pub(crate) async fn admit(&self) {
        let faults = &self.shared.faults;
        let hold = Duration::from_millis(faults.admit_delay_ms.load(Ordering::Relaxed));
        if !hold.is_zero() {
            tokio::time::sleep(hold).await;
        }
        let per_sec = faults.admit_per_sec.load(Ordering::Relaxed);
        if per_sec == 0 {
            return;
        }
        let slot = {
            let mut next = faults.admit_next.lock().await;
            let now = Instant::now();
            let at = next.map_or(now, |next| next.max(now));
            *next = Some(at + Duration::from_secs_f64(1.0 / per_sec as f64));
            at
        };
        tokio::time::sleep_until(slot.into()).await;
    }

    /// The fault and admission hooks for a side that serves no tokens (a
    /// prefill worker's prompt side, an encode worker's completion), as the
    /// regular path counts them: the stall, a status before admission (a
    /// failure, or a cut when it names a token count), then the admission
    /// delay and rate. `Ok(true)` when the fault asks for a `finish=error`
    /// completion, counted as a cut; `Err` is the status to answer. The
    /// engine runs no prompt here: nothing is admitted, no record is left
    /// (a prefill worker under `--prefill-engine` submits its prompt after
    /// these hooks).
    pub(crate) async fn admit_without_tokens(&self) -> Result<bool, u16> {
        let mut finish_error = false;
        if let Some(fault) = self.inject() {
            if !fault.stall.is_zero() {
                tokio::time::sleep(fault.stall).await;
            }
            if fault.finish_error {
                self.cut_counter().fetch_add(1, Ordering::Relaxed);
                finish_error = true;
            } else if fault.status != 0 {
                if fault.after_tokens.is_some() {
                    self.cut_counter().fetch_add(1, Ordering::Relaxed);
                } else {
                    self.record_failure();
                }
                return Err(fault.status);
            }
        }
        self.admit().await;
        Ok(finish_error)
    }

    /// Restart the publisher: sequence numbers start over, the replay buffer
    /// is emptied, the cache is kept. Returns once the actor has applied it
    /// (after its current pass, at most), so a status read right after sees
    /// the new generation.
    pub(crate) async fn restart_publisher(&self) {
        let (ack, applied) = oneshot::channel();
        if self.tx.send(EngineMsg::RestartPublisher(ack)).is_ok() {
            let _ = tokio::time::timeout(Duration::from_secs(2), applied).await;
        }
    }

    /// Freeze the engine: no passes, no tokens, no events; requests queue.
    pub(crate) fn pause(&self) {
        self.shared.faults.paused.store(true, Ordering::Relaxed);
    }

    /// Run again after a pause.
    pub(crate) fn resume(&self) {
        self.shared.faults.paused.store(false, Ordering::Relaxed);
        self.shared.resume.notify_one();
        self.shared.resumed.notify_waiters();
    }

    /// Returns once the engine is not paused: an answer the worker sends
    /// without the actor (a scripted one) waits here, as a request queued on
    /// the paused engine waits for its passes.
    pub(crate) async fn until_resumed(&self) {
        loop {
            // Taken ahead of the read: a resume between the read and the
            // wait still wakes it.
            let resumed = self.shared.resumed.notified();
            if !self.shared.faults.paused.load(Ordering::Relaxed) {
                return;
            }
            resumed.await;
        }
    }

    /// Answer every load poll of this engine with `status` instead of a
    /// report (0 clears): a worker whose load call fails, or with 501 one
    /// that does not implement it. Its requests are served, and what it
    /// pushes is no poll.
    pub(crate) fn fault_load_fail(&self, status: u16) {
        self.shared
            .faults
            .load_fail_status
            .store(status, Ordering::Relaxed);
    }

    /// The status the load-fail hook answers a load poll with, while set.
    pub(crate) fn load_refused(&self) -> Option<u16> {
        let status = self.shared.faults.load_fail_status.load(Ordering::Relaxed);
        (status != 0).then_some(status)
    }

    /// Push no load report of this engine while `on`: no load record on a
    /// KV-event stream, no scheduler stats on a ZMQ rank's outputs. Its
    /// load polls are answered and its requests are served.
    pub(crate) fn fault_load_mute(&self, on: bool) {
        self.shared.faults.load_muted.store(on, Ordering::Relaxed);
    }

    /// Whether the load-mute hook withholds what this engine pushes.
    pub(crate) fn load_muted(&self) -> bool {
        self.shared.faults.load_muted.load(Ordering::Relaxed)
    }

    /// How long the engine has produced nothing while it holds requests
    /// (running or queued): the time since its last pass, counted from the
    /// dispatch when it was idle before; `None` while nothing is in flight.
    /// What a servicer reads off its own bookkeeping when the engine behind
    /// it freezes, and puts on the load record it pushes.
    pub fn output_silence(&self) -> Option<Duration> {
        if self.shared.in_flight.load(Ordering::Relaxed) == 0 {
            return None;
        }
        let since = Duration::from_millis(self.shared.last_output_ms.load(Ordering::Relaxed));
        Some(self.shared.output_clock.elapsed().saturating_sub(since))
    }

    /// Arm a request fault (`None` clears it).
    pub(crate) fn fault_fail(&self, fault: Option<RequestFault>) {
        *self
            .shared
            .faults
            .fail
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = fault;
    }

    /// What the armed request fault does to the request arriving now; `None`
    /// when no fault applies. A `Requests(n)` scope is spent by one, an
    /// elapsed `Until` disarms the fault. A stall is counted here; a status
    /// answered before admission is counted by the worker path that answers
    /// it ([`Engine::record_failure`], after the stall), a cut where the stream
    /// is actually cut (an output no longer than `after_tokens` is never cut).
    pub(crate) fn inject(&self) -> Option<Injected> {
        let faults = &self.shared.faults;
        let mut armed = faults.fail.lock().unwrap_or_else(|p| p.into_inner());
        let fault = (*armed)?;
        let next_scope = match fault.scope {
            FaultScope::Until(at) if Instant::now() >= at => {
                *armed = None;
                return None;
            }
            FaultScope::Requests(n) => n
                .checked_sub(1)
                .filter(|left| *left > 0)
                .map(FaultScope::Requests),
            scope => Some(scope),
        };
        *armed = next_scope.map(|scope| RequestFault { scope, ..fault });
        drop(armed);
        if !fault.stall.is_zero() {
            faults.stalled_total.fetch_add(1, Ordering::Relaxed);
        }
        Some(Injected {
            status: fault.status,
            stall: fault.stall,
            after_tokens: fault.after_tokens,
            finish_error: fault.finish_error,
        })
    }

    /// The count of streams the request fault actually cut; the worker paths
    /// bump it at the point where they end a stream with the fault's status.
    pub(crate) fn cut_counter(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.shared.faults.cut_total)
    }

    /// One request answered with the fault's status before admission; the
    /// worker paths call it at the point where they return that status.
    pub(crate) fn record_failure(&self) {
        self.shared
            .faults
            .failed_total
            .fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn fault_status(&self) -> FaultStatus {
        let f = &self.shared.faults;
        // A timed fault whose deadline passed without another request reads as
        // disarmed, as the next request would find it.
        let fail = {
            let mut armed = f.fail.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(RequestFault {
                scope: FaultScope::Until(at),
                ..
            }) = *armed
            {
                if Instant::now() >= at {
                    *armed = None;
                }
            }
            *armed
        };
        FaultStatus {
            drop_pending: f.drop_batches.load(Ordering::Relaxed),
            dropped_total: f.dropped_total.load(Ordering::Relaxed),
            duplicate_pending: f.duplicate_batches.load(Ordering::Relaxed),
            duplicated_total: f.duplicated_total.load(Ordering::Relaxed),
            swap_pending: f.swap_pairs.load(Ordering::Relaxed),
            swap_waiting: f
                .swap_held
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .is_some(),
            swapped_total: f.swapped_total.load(Ordering::Relaxed),
            stream_cuts: f.stream_cuts.load(Ordering::Relaxed),
            delay_ms: f.delay_ms.load(Ordering::Relaxed),
            admit_delay_ms: f.admit_delay_ms.load(Ordering::Relaxed),
            admit_per_sec: f.admit_per_sec.load(Ordering::Relaxed),
            paused: f.paused.load(Ordering::Relaxed),
            load_fail_status: f.load_fail_status.load(Ordering::Relaxed),
            load_muted: f.load_muted.load(Ordering::Relaxed),
            generation: f.generation.load(Ordering::Relaxed),
            restarts: f.restarts.load(Ordering::Relaxed),
            fail,
            failed_total: f.failed_total.load(Ordering::Relaxed),
            cut_total: f.cut_total.load(Ordering::Relaxed),
            stalled_total: f.stalled_total.load(Ordering::Relaxed),
            cold_shape_ms: f.cold_shape_ms.load(Ordering::Relaxed),
            load_lag_ms: f.load_lag_ms.load(Ordering::Relaxed),
            load_frozen: f.load_frozen.load(Ordering::Relaxed),
        }
    }

    /// What this engine would serve from cache for `token_ids` right now:
    /// its own prefix match over the mirror and, with the shared tier on, the
    /// run the tier holds after it, last block recomputed, as admission would
    /// compute it.
    pub(crate) fn cached_tokens_for(&self, token_ids: &[u32]) -> CacheTruth {
        let bs = self.shared.block_size.max(1);
        let keys = prompt_blocks(token_ids, bs as usize).0;
        let local = self.match_prefix(&keys);
        let mut matched = local as u32;
        let mut restored = if self.shared.global_l3 {
            let l3 = global_l3().lock().unwrap_or_else(|p| p.into_inner());
            l3.match_prefix(&keys[local..]) as u32
        } else {
            0
        };
        let prompt_len = token_ids.len() as u32;
        if restored > 0 && (matched + restored) * bs >= prompt_len {
            restored -= 1;
        } else if matched > 0 && matched * bs >= prompt_len {
            matched -= 1;
        }
        CacheTruth {
            cached_tokens: (matched + restored) * bs,
            cached_blocks: matched + restored,
            restored_tokens: restored * bs,
            block_size: bs,
        }
    }

    /// Every batch the publisher releases from now on, with its drop mark and
    /// generation (for transports that keep their own replay buffer).
    pub(crate) fn subscribe_published(&self) -> Pin<Box<dyn Stream<Item = Published> + Send>> {
        let live_rx = self.shared.kv_tx.subscribe();
        Box::pin(stream::unfold(live_rx, |mut rx| async move {
            loop {
                match rx.recv().await {
                    Ok(item) => return Some((item, rx)),
                    Err(broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(broadcast::error::RecvError::Closed) => return None,
                }
            }
        }))
    }

    /// This engine's name (`grpc:<port>` / `http:<port>`; empty when unnamed).
    pub(crate) fn name(&self) -> &str {
        &self.shared.name
    }

    /// Blocks from the start of `keys` this engine would serve from cache:
    /// the engine's hit over its KV cache groups ([`hit_over_groups`]).
    fn match_prefix(&self, keys: &[u64]) -> usize {
        let mirror = self
            .shared
            .cache_mirror
            .read()
            .unwrap_or_else(|p| p.into_inner());
        let main = keys.iter().take_while(|k| mirror.contains_key(k)).count();
        let unrecorded = unrecorded_mask(&self.shared.kv_cache_groups);
        hit_over_groups(
            main,
            keys,
            &self.shared.kv_cache_groups,
            self.shared.block_size.max(1) as usize,
            |key| mirror.get(&key).copied().unwrap_or(unrecorded),
        )
    }

    /// A copy of the cached block keys.
    pub fn cache_keys(&self) -> Vec<u64> {
        self.shared
            .cache_mirror
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .keys()
            .copied()
            .collect()
    }

    /// The number of cached blocks, read without copying the keys.
    pub fn cache_len(&self) -> usize {
        self.shared
            .cache_mirror
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .len()
    }

    /// Block keys of a prompt, exactly as the engine computes them.
    pub fn block_keys(prompt_token_ids: &[u32], block_size: usize) -> Vec<u64> {
        prompt_blocks(prompt_token_ids, block_size).0
    }

    /// Current load snapshot. The measured input capacity expires here, at
    /// the read: an idle engine builds no new snapshot, and the one it
    /// published when its last pass ended would carry that pass's rate for
    /// as long as the engine sits idle (a paused one too), where a servicer's
    /// tracker drops its samples after a minute (`PREFILL_RATE_TTL`). Under
    /// the load-freeze hook it is the report that stood when the hook was
    /// set, whole.
    pub fn load(&self) -> LoadSnapshot {
        let faults = &self.shared.faults;
        let standing = if faults.load_frozen.load(Ordering::Relaxed) {
            faults
                .load_standing
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .clone()
        } else {
            None
        };
        standing.unwrap_or_else(|| self.load_at(Instant::now()))
    }

    /// The engine's own counts, whatever the load-lag and load-freeze hooks
    /// have a report state: the ground truth the admin API's fleet states.
    pub(crate) fn load_truth(&self) -> LoadSnapshot {
        self.load_behind(Instant::now(), Duration::ZERO)
    }

    /// [`Self::load`] as read at `now` (a test reads a minute ahead), under
    /// the lag of the load-lag hook.
    fn load_at(&self, now: Instant) -> LoadSnapshot {
        let lag = self.shared.faults.load_lag_ms.load(Ordering::Relaxed);
        self.load_behind(now, Duration::from_millis(lag))
    }

    /// The report that stood `lag` before `now`, or the oldest kept where
    /// the hook was set later than that; with no lag, the engine's own.
    fn load_behind(&self, now: Instant, lag: Duration) -> LoadSnapshot {
        let as_of = now.checked_sub(lag).unwrap_or(now);
        let trailing = if lag.is_zero() {
            None
        } else {
            let history = self
                .shared
                .faults
                .load_history
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let reached = history.partition_point(|(at, _)| *at <= as_of);
            history
                .get(reached.saturating_sub(1))
                .map(|(_, published)| published.clone())
        };
        let published = trailing.unwrap_or_else(|| {
            self.shared
                .snapshot
                .read()
                .unwrap_or_else(|p| p.into_inner())
                .clone()
        });
        let mut snapshot = published.snapshot;
        let expired = published
            .prefill_at
            .is_none_or(|at| as_of.saturating_duration_since(at) > PREFILL_RATE_TTL);
        if expired {
            snapshot.prefill_throughput = None;
        }
        snapshot
    }

    /// Whether this engine emits KV-cache events.
    pub(crate) fn kv_enabled(&self) -> bool {
        self.shared.prefix_cache
    }

    /// Build a KV-event stream: replay buffered batches newer than `start_seq`,
    /// then live events. Subscribing to the live channel *before* snapshotting
    /// the replay buffer guarantees no batch falls between the two (the gateway
    /// dedups any overlap by `sequence_number`).
    pub fn subscribe_kv(&self, start_seq: u64) -> KvEventStream {
        let live_rx = self.shared.kv_tx.subscribe();
        // Handles to the batches past `start_seq` (the buffer runs in sequence
        // order) are taken under its lock; the stream copies a batch only
        // while another holder keeps it.
        let replay: Vec<Arc<common::KvEventBatch>> = {
            let buf = self
                .shared
                .kv_replay
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let first = buf.partition_point(|b| b.sequence_number <= start_seq);
            buf.range(first..).cloned().collect()
        };
        let replay_stream = stream::iter(
            replay
                .into_iter()
                .map(|batch| Ok(Arc::unwrap_or_clone(batch))),
        );
        let live_stream = stream::unfold(live_rx, |mut rx| async move {
            loop {
                match rx.recv().await {
                    // A batch lost on the wire (drop hook) never reaches a live
                    // subscriber; it waits in the replay buffer.
                    Ok(item) if item.dropped => continue,
                    Ok(item) => return Some((Ok(Arc::unwrap_or_clone(item.batch)), rx)),
                    // A lagged slow consumer leaves a gap; the gateway detects it
                    // and reconnects, replaying from the buffer. Skip and continue.
                    Err(broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(broadcast::error::RecvError::Closed) => return None,
                }
            }
        });
        self.until_cut(Box::pin(replay_stream.chain(live_stream)))
    }

    /// `events` until the cut hook fires: the stream then ends with
    /// `UNAVAILABLE`, as a lost connection reads, and nothing follows the
    /// status. Every `SubscribeKvEvents` stream goes through here, so one
    /// hook ends them all.
    pub(crate) fn until_cut(&self, events: KvEventStream) -> KvEventStream {
        let cut = self.shared.cut_streams.subscribe();
        Box::pin(stream::unfold(Some((events, cut)), |open| async move {
            let (mut events, mut cut) = open?;
            tokio::select! {
                biased;
                () = async {
                    // Its engine gone, the hook cuts nothing: the stream
                    // ends as it did.
                    if cut.changed().await.is_err() {
                        std::future::pending::<()>().await;
                    }
                } => Some((
                    Err(Status::unavailable("mock-worker: the event streams were cut")),
                    None,
                )),
                item = events.next() => item.map(|item| (item, Some((events, cut)))),
            }
        }))
    }
}

// ---------------------------------------------------------------------------
// The actor loop
// ---------------------------------------------------------------------------

async fn run(
    params: EngineParams,
    mut rx: mpsc::UnboundedReceiver<EngineMsg>,
    shared: Arc<EngineShared>,
) {
    let mut state = SchedulerState::new();
    loop {
        // When there is nothing to do, publish an idle snapshot and block on the
        // request channel — an idle engine consumes no CPU.
        if state.is_idle() {
            shared.publish(&state, state.snapshot(&params));
            match rx.recv().await {
                Some(msg) => handle_msg(&mut state, &shared, &params, msg),
                None => return, // all handles dropped
            }
        }
        // Drain any other already-queued submissions without blocking.
        while let Ok(msg) = rx.try_recv() {
            handle_msg(&mut state, &shared, &params, msg);
        }
        // A paused engine takes messages (requests queue, scored at arrival)
        // but runs no pass until resumed, and its load report stands as it
        // was: a frozen engine reports nothing, so the servicer relaying it
        // shows the last figures it had, with the engine's silence beside
        // them (`Engine::output_silence`).
        while shared.faults.paused.load(Ordering::Relaxed) {
            tokio::select! {
                () = shared.resume.notified() => {}
                msg = rx.recv() => match msg {
                    Some(msg) => handle_msg(&mut state, &shared, &params, msg),
                    None => return,
                },
            }
        }

        // A prompt longer than any pass has run: an engine building a kernel
        // for the new shape holds its passes first, producing nothing while
        // its load record flows and its silence grows (the cold-shape hook).
        let cold_shape_ms = shared.faults.cold_shape_ms.load(Ordering::Relaxed);
        if let Some(hold) = state.cold_shape_hold(cold_shape_ms) {
            tokio::time::sleep(hold).await;
        }

        let step = state.step(&params);
        if step.duration > Duration::ZERO {
            tokio::time::sleep(step.duration).await;
        }
        // The pass's blocks reach the shared tier before its tokens reach the
        // streams, so nothing a finished stream sets off can miss them.
        publish_to_global_l3(&params, &step.inserted, step.restored_tokens);
        // The step's outputs become observable only after its simulated time,
        // plus the fixed per-request overhead when one is calibrated (every
        // event of a stream shifts by the same amount, so order is kept).
        let mut sends = step.sends;
        if params.request_overhead_ms > 0.0 {
            let at = Instant::now() + Duration::from_secs_f64(params.request_overhead_ms / 1000.0);
            for (tx, ev) in sends.drain(..) {
                let _ = shared.deliver_tx.send((at, tx, ev));
            }
        } else {
            for (tx, ev) in sends.drain(..) {
                let _ = tx.send(ev);
            }
        }
        // The emptied vector goes back for the next pass to fill.
        state.spare_sends = sends;
        if step.cleared || !step.inserted.is_empty() || !step.evicted.is_empty() {
            let mut mirror = shared
                .cache_mirror
                .write()
                .unwrap_or_else(|p| p.into_inner());
            if step.cleared {
                mirror.clear();
            }
            for k in &step.evicted {
                mirror.remove(k);
            }
            mirror.extend(step.inserted.iter().copied());
        }
        let admitted_at = SystemTime::now();
        for admitted in step.admitted {
            push_record(RequestRecord {
                seq: 0,
                request_id: admitted.request_id,
                worker: shared.name.clone(),
                prompt_tokens: admitted.prompt_tokens,
                cached_tokens: admitted.cached_tokens,
                restored_tokens: admitted.restored_tokens,
                oracle_tokens: admitted.oracle_tokens,
                queued_ms: admitted.enqueued_at.elapsed().as_secs_f64() * 1000.0,
                running_at_admit: admitted.running_at_admit,
                waiting_at_admit: admitted.waiting_at_admit,
                admitted_unix_ms: unix_ms(admitted_at),
            });
        }
        if let Some(batch) = step.batch {
            // One batch for the replay buffer and every transport. The buffer
            // lets go of the batch it drops at its bound after the lock, as it
            // may hold the last handle.
            let batch = Arc::new(batch);
            let evicted = {
                let mut buf = shared.kv_replay.lock().unwrap_or_else(|p| p.into_inner());
                buf.push_back(Arc::clone(&batch));
                let mut evicted = None;
                while buf.len() > params.kv_replay_capacity {
                    evicted = buf.pop_front();
                }
                evicted
            };
            drop(evicted);
            let faults = &shared.faults;
            let dropped = faults
                .drop_batches
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1))
                .is_ok();
            if dropped {
                faults.dropped_total.fetch_add(1, Ordering::Relaxed);
            }
            let release_at =
                Instant::now() + Duration::from_millis(faults.delay_ms.load(Ordering::Relaxed));
            let item = Published {
                batch,
                spans: step.spans,
                dropped,
                generation: faults.generation.load(Ordering::Relaxed),
                place: Place::InTurn,
            };
            release(&shared, item, release_at);
        }
        shared.note_output();
        shared.in_flight.store(state.in_flight(), Ordering::Relaxed);
        shared.publish(&state, step.snapshot);
    }
}

/// Hand a batch to the publisher task: twice, or behind the next one, where
/// a hook says so, each marked with its place. A batch a drop hook lost
/// reaches no live subscriber: it goes out once and waits for no pair. It
/// is still the second of a pair whose first waits, so nothing else passes
/// a batch that waits.
fn release(shared: &EngineShared, item: Published, release_at: Instant) {
    let faults = &shared.faults;
    let take = |counter: &AtomicU32| {
        counter
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1))
            .is_ok()
    };
    let send = |item: Published, place: Place, at: Instant| {
        let _ = shared.publish_tx.send((Published { place, ..item }, at));
    };
    let mut held = faults.swap_held.lock().unwrap_or_else(|p| p.into_inner());
    if let Some((first, first_at)) = held.take() {
        // The second of a pair goes out ahead of the first.
        faults.swapped_total.fetch_add(1, Ordering::Relaxed);
        send(item, Place::Ahead, release_at);
        send(first, Place::Behind, release_at.max(first_at));
        return;
    }
    if item.dropped {
        send(item, Place::InTurn, release_at);
        return;
    }
    if take(&faults.swap_pairs) {
        *held = Some((item, release_at));
        return;
    }
    drop(held);
    let again = take(&faults.duplicate_batches).then(|| item.clone());
    send(item, Place::InTurn, release_at);
    if let Some(again) = again {
        faults.duplicated_total.fetch_add(1, Ordering::Relaxed);
        send(again, Place::Again, release_at);
    }
}

/// Release batches to every transport in order, each at its release time.
async fn publish(
    mut rx: mpsc::UnboundedReceiver<(Published, Instant)>,
    kv_tx: broadcast::Sender<Published>,
) {
    while let Some((item, release_at)) = rx.recv().await {
        tokio::time::sleep_until(release_at.into()).await;
        let _ = kv_tx.send(item);
    }
}

/// Deliver request events in order, each at its release time.
async fn deliver(
    mut rx: mpsc::UnboundedReceiver<(Instant, mpsc::UnboundedSender<GenEvent>, GenEvent)>,
) {
    while let Some((at, tx, ev)) = rx.recv().await {
        tokio::time::sleep_until(at.into()).await;
        let _ = tx.send(ev);
    }
}

/// Apply one actor message: enqueue a request (scoring the fleet oracle at
/// arrival, before this engine's own cache changes), abort a request, reset
/// the cache, or restart the publisher.
fn handle_msg(
    state: &mut SchedulerState,
    shared: &Arc<EngineShared>,
    params: &EngineParams,
    msg: EngineMsg,
) {
    match msg {
        EngineMsg::Request(req, key_ids) => {
            // The prompt is hashed once: the oracle reads its keys, the
            // waiting request holds them.
            let ids = key_ids.as_deref().unwrap_or(&req.prompt_token_ids);
            let (keys, rolling_hash) = prompt_blocks(ids, params.block_size as usize);
            let oracle_tokens = if params.prefix_cache {
                let fleet_best = fleet_shared()
                    .iter()
                    .map(|e| e.match_prefix(&keys))
                    .max()
                    .unwrap_or(0);
                let own_best = {
                    let own = shared
                        .cache_mirror
                        .read()
                        .unwrap_or_else(|p| p.into_inner());
                    let main = keys.iter().take_while(|k| own.contains_key(k)).count();
                    let unrecorded = unrecorded_mask(&params.kv_cache_groups);
                    hit_over_groups(
                        main,
                        &keys,
                        &params.kv_cache_groups,
                        params.block_size.max(1) as usize,
                        |key| own.get(&key).copied().unwrap_or(unrecorded),
                    )
                };
                let best_hit = fleet_best.max(own_best);
                // With the shared tier on, a worker would also restore the run
                // the tier holds after its own hit. That run ends at the first
                // block past the hit the tier lacks, which never comes earlier
                // for a longer hit, so the longest hit gives the best.
                let best = if params.global_l3_blocks > 0 {
                    let l3 = global_l3().lock().unwrap_or_else(|p| p.into_inner());
                    best_hit + l3.match_prefix(&keys[best_hit..])
                } else {
                    best_hit
                };
                (best as u32 * params.block_size).min(req.prompt_token_ids.len() as u32)
            } else {
                0
            };
            // The silence a request sees counts from its dispatch: an engine
            // idle until now had nothing to produce.
            if state.is_idle() {
                shared.note_output();
            }
            state.enqueue_with_oracle(req, key_ids, (keys, rolling_hash), params, oracle_tokens);
            shared.in_flight.store(state.in_flight(), Ordering::Relaxed);
        }
        EngineMsg::Abort(request_id) => {
            let aborted = state.abort(&request_id, params);
            if !aborted.is_empty() {
                shared.in_flight.store(state.in_flight(), Ordering::Relaxed);
                shared.publish(state, state.snapshot(params));
            }
            for (tx, event) in aborted {
                if params.request_overhead_ms > 0.0 {
                    // Keep the terminal event behind tokens awaiting delivery.
                    let _ = shared.deliver_tx.send((Instant::now(), tx, event));
                } else {
                    let _ = tx.send(event);
                }
            }
        }
        EngineMsg::Reset => state.reset(),
        EngineMsg::RestartPublisher(ack) => {
            state.restart_publisher();
            shared
                .kv_replay
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .clear();
            // A batch that waits for its pair belongs to the old sequence.
            *shared
                .faults
                .swap_held
                .lock()
                .unwrap_or_else(|p| p.into_inner()) = None;
            shared.faults.generation.fetch_add(1, Ordering::Relaxed);
            shared.faults.restarts.fetch_add(1, Ordering::Relaxed);
            let _ = ack.send(());
        }
    }
}

// ---------------------------------------------------------------------------
// Scheduler state + pass (pure, deterministic, unit-testable)
// ---------------------------------------------------------------------------

/// A request in the running batch (being prefilled or decoded).
struct RunningReq {
    request_id: String,
    events: mpsc::UnboundedSender<GenEvent>,
    /// Tokens to (re)compute: the prompt, extended by the output generated
    /// before a preemption.
    seq_prompt: Vec<u32>,
    /// The ids the cache keys `seq_prompt` by, where they differ from it
    /// ([`Engine::submit_keyed`]), extended as it is by a preemption.
    seq_key: Option<Vec<u32>>,
    /// Content keys of `seq_prompt`'s full blocks.
    seq_keys: Vec<u64>,
    /// Prompt / cached tokens as reported on the stream (constant per request).
    prompt_tokens: u32,
    cached_tokens: u32,
    /// `seq_prompt` tokens computed so far (cached + prefilled); prefill ends
    /// when it reaches the prompt length.
    computed: u32,
    max_new: u32,
    /// Output tokens produced in total, including those folded into
    /// `seq_prompt` by a preemption.
    generated: u32,
    /// Output tokens already folded into `seq_prompt`.
    resumed_output: u32,
    output_ids: Vec<u32>,
    /// Full blocks this request references, in sequence order.
    held: Vec<u64>,
    /// Whether an anonymous (not yet full) block is allocated for the tail.
    partial: bool,
    /// Tokens of the not-yet-full tail block (the next stored event's payload).
    pending: Vec<u32>,
    /// FNV over every token of the sequence so far (the next block's key).
    rolling_hash: u64,
    /// Output identity selected at first admission and preserved over preemption.
    token_seed: u32,
    /// The choice this request samples (0 for a single one), carried over preemption.
    choice: u32,
}

/// The pass that finishes a prefill samples the request's first token,
/// unless the limit is zero: a prefill-only request finishes instead, with
/// no output token and no slot reserved for one. Every arm that finishes a
/// prefill asks this, and so does the admission that reserves for it.
fn samples_first_token(max_new: u32) -> bool {
    max_new > 0
}

impl RunningReq {
    fn prefilling(&self) -> bool {
        (self.computed as usize) < self.seq_prompt.len()
    }

    /// Tokens of the sequence resident in KV right now.
    fn seq_len(&self) -> u32 {
        if self.prefilling() {
            self.computed
        } else {
            self.seq_prompt.len() as u32 + self.generated - self.resumed_output
        }
    }

    fn finished(&self) -> bool {
        !self.prefilling() && self.generated >= self.max_new
    }
}

/// State a preempted request carries back to the queue.
struct Resume {
    generated: u32,
    output_ids: Vec<u32>,
    cached_tokens: u32,
    token_seed: u32,
}

/// A request admitted to the queue but not yet running.
struct WaitingReq {
    req: NewRequest,
    /// The ids the cache keys the prompt by, where they differ from it
    /// ([`Engine::submit_keyed`]).
    key_ids: Option<Vec<u32>>,
    /// Content keys of the prompt's full blocks and the hash of every token.
    keys: Vec<u64>,
    rolling_hash: u64,
    /// Prompt tokens as reported on the stream (the original prompt).
    prompt_tokens: u32,
    /// Prompt tokens at enqueue time neither cached nor restorable from the
    /// shared tier (the queued token-work it adds).
    uncached_tokens: u32,
    /// Best cached prefix any fleet worker held at arrival (ground truth).
    oracle_tokens: u32,
    enqueued_at: Instant,
    /// Set when this is a preempted request coming back for recompute.
    resume: Option<Resume>,
}

/// What a pass reports about a request it admitted for the first time.
struct Admitted {
    request_id: String,
    prompt_tokens: u32,
    cached_tokens: u32,
    restored_tokens: u32,
    oracle_tokens: u32,
    running_at_admit: u32,
    waiting_at_admit: u32,
    enqueued_at: Instant,
}

/// Block-level KV pool: cached blocks keyed by content hash with reference
/// counts, idle (unreferenced) cached blocks in an LRU whose head is evicted
/// first, and anonymous blocks for tails that are not full yet. `allocated`
/// counts every physical block: referenced, idle-cached and anonymous.
#[derive(Default)]
struct BlockPool {
    refs: KeyMap<u32>,
    tick_of: KeyMap<u64>,
    free_lru: BTreeSet<(u64, u64)>,
    tick: u64,
    allocated: u64,
    /// The KV cache groups that stored each cached block, one bit per group
    /// index, so an eviction is published once per group as vLLM does.
    groups: KeyMap<u8>,
}

impl BlockPool {
    fn cached(&self) -> usize {
        self.refs.len()
    }

    /// Blocks running requests hold: every allocated block but the idle
    /// cached ones, so a block several requests reference counts once.
    fn referenced(&self) -> u64 {
        let idle = self.free_lru.len() as u64;
        debug_assert!(
            self.allocated >= idle,
            "idle cached blocks are allocated blocks"
        );
        self.allocated.saturating_sub(idle)
    }

    /// Blocks from the start of `keys` the engine serves from cache: the
    /// main group's leading run of cached blocks, bounded by what the other
    /// groups keep ([`hit_over_groups`]).
    fn match_prefix(&self, keys: &[u64], p: &EngineParams) -> usize {
        let main = keys
            .iter()
            .take_while(|k| self.refs.contains_key(k))
            .count();
        let unrecorded = unrecorded_mask(&p.kv_cache_groups);
        hit_over_groups(
            main,
            keys,
            &p.kv_cache_groups,
            p.block_size.max(1) as usize,
            |key| self.groups.get(&key).copied().unwrap_or(unrecorded),
        )
    }

    /// Reserve `n` anonymous blocks, evicting idle cached blocks (LRU first)
    /// as needed. Reserves nothing and returns false when even that is not
    /// enough.
    fn reserve(&mut self, n: u64, capacity: u64, evicted: &mut Vec<u64>) -> bool {
        if !self.fits(n, capacity) {
            return false;
        }
        while capacity.saturating_sub(self.allocated) < n {
            match self.evict_lru() {
                Some(h) => evicted.push(h),
                None => return false,
            }
        }
        self.allocated += n;
        true
    }

    /// Whether `n` more blocks could be reserved now: never-used capacity
    /// plus the idle cached blocks an eviction may take (what vLLM's
    /// free-block count holds).
    fn fits(&self, n: u64, capacity: u64) -> bool {
        capacity.saturating_sub(self.allocated) + self.free_lru.len() as u64 >= n
    }

    /// Reserve without a capacity check (a prompt larger than all of KV on
    /// an otherwise empty engine must still run).
    fn force_reserve(&mut self, n: u64) {
        self.allocated += n;
    }

    fn release_anonymous(&mut self, n: u64) {
        self.allocated = self.allocated.saturating_sub(n);
    }

    /// Take a reference to cached block `h` (leaving the idle LRU if it was there).
    fn hit(&mut self, h: u64) {
        if let Some(r) = self.refs.get_mut(&h) {
            if *r == 0 {
                if let Some(t) = self.tick_of.remove(&h) {
                    self.free_lru.remove(&(t, h));
                }
            }
            *r += 1;
        }
    }

    /// Turn one of the caller's anonymous blocks into cached block `h`.
    /// Returns true when the hash is new (a stored event is due); when it
    /// already exists the anonymous block is given back and a reference taken.
    fn register(&mut self, h: u64) -> bool {
        match self.refs.entry(h) {
            Entry::Occupied(_) => {
                self.hit(h);
                self.release_anonymous(1);
                false
            }
            Entry::Vacant(slot) => {
                slot.insert(1);
                true
            }
        }
    }

    /// Drop a reference; an unreferenced block becomes idle (evictable).
    fn unref(&mut self, h: u64) {
        if let Some(r) = self.refs.get_mut(&h) {
            *r = r.saturating_sub(1);
            if *r == 0 {
                self.tick += 1;
                self.tick_of.insert(h, self.tick);
                self.free_lru.insert((self.tick, h));
            }
        }
    }

    /// Drop the references a finished (or preempted) request holds, tail
    /// block first, so the head of its prefix carries the newest LRU stamp
    /// and outlives its tail. vLLM's `free()` appends a request's blocks to
    /// the free queue in reverse order for the same reason: a later repeat of
    /// the prefix still finds its first blocks, and the chain behind a lost
    /// head would be unhittable anyway.
    fn unref_request(&mut self, held: &[u64]) {
        for h in held.iter().rev() {
            self.unref(*h);
        }
    }

    /// Evict the least recently idle cached block; returns its hash.
    fn evict_lru(&mut self) -> Option<u64> {
        let &(t, h) = self.free_lru.iter().next()?;
        self.free_lru.remove(&(t, h));
        self.tick_of.remove(&h);
        self.refs.remove(&h);
        self.allocated = self.allocated.saturating_sub(1);
        Some(h)
    }
}

/// The actor-owned scheduler state. `running` stays in admission order, which
/// is what LIFO preemption relies on.
struct SchedulerState {
    running: Vec<RunningReq>,
    waiting: VecDeque<WaitingReq>,
    /// How many entries, running or queued, stand under each request id (the
    /// `n` choices of one request share it), by the hash of the id: an abort
    /// of an id this engine holds nothing of reads neither list. Two ids of
    /// one hash share a count, which costs an abort a longer walk alone.
    held_ids: KeyMap<usize>,
    pool: BlockPool,
    kv_seq: u64,
    kv_event_id: u64,
    gen_tp_ewma: f64,
    /// Computed prompt tokens per second of the recent prefill passes and
    /// when the last of them ran; `None` until a pass prefilled anything.
    prefill_tp: Option<(Instant, f64)>,
    cache_hit_ewma: f64,
    preemptions: u64,
    /// A reset was requested; the next pass clears the cache and says so.
    reset_pending: bool,
    /// The longest prompt any pass has run: the shapes the engine has built
    /// for (the cold-shape hook holds before a longer one).
    longest_run: u32,
    /// The sends vector of the last pass, emptied and handed back by the
    /// engine loop: the next pass fills it, so a pass that sends allocates
    /// no new vector.
    spare_sends: Vec<(mpsc::UnboundedSender<GenEvent>, GenEvent)>,
}

/// The result of one pass.
struct Step {
    duration: Duration,
    sends: Vec<(mpsc::UnboundedSender<GenEvent>, GenEvent)>,
    batch: Option<common::KvEventBatch>,
    /// The whole token span of each sparse cache-group store of `batch`, by
    /// event index (see `Published::spans`).
    spans: Vec<(usize, Vec<u32>)>,
    snapshot: LoadSnapshot,
    /// Cache deltas this pass, for the actor's mirror: the inserted keys with
    /// the groups that keep them.
    inserted: Vec<(u64, u8)>,
    evicted: Vec<u64>,
    cleared: bool,
    admitted: Vec<Admitted>,
    /// Tokens this pass restored from the shared tier.
    restored_tokens: u32,
}

/// A block a request completed this pass: its position in the request's
/// block list, its content key and its tokens.
struct Completed {
    index: usize,
    key: u64,
    tokens: Vec<u32>,
}

/// A contiguous run of blocks a request completed in one pass, with the
/// block before the run's first (the chain parent of its stored event) and
/// each block's index in the request's sequence.
struct CompletedRun {
    parent: Option<u64>,
    blocks: Vec<(usize, common::KvBlock)>,
}

/// Making room for a running request's next tokens preempted the request
/// itself (it is back in the queue; the pass moves on without it).
struct SelfPreempted;

fn blocks_for(tokens: u32, block_size: u32) -> u64 {
    u64::from(tokens.div_ceil(block_size.max(1)))
}

#[cfg(test)]
thread_local! {
    /// The entries `abort` read on this thread to compare their id. A test
    /// reads it to pin where an abort stops reading.
    static ABORT_ENTRIES_READ: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl SchedulerState {
    fn new() -> Self {
        Self {
            running: Vec::new(),
            waiting: VecDeque::new(),
            held_ids: KeyMap::default(),
            pool: BlockPool::default(),
            kv_seq: 0,
            kv_event_id: 0,
            gen_tp_ewma: 0.0,
            prefill_tp: None,
            cache_hit_ewma: 0.0,
            preemptions: 0,
            reset_pending: false,
            longest_run: 0,
            spare_sends: Vec::new(),
        }
    }

    /// The hold before this pass when a queued prompt is longer than any
    /// pass has run and the cold-shape hook is set to `hold_ms`: the new
    /// longest counts as run from here on, so the hold is paid once per new
    /// longest prompt, and the shapes run while the hook was off are run.
    /// A queued prompt whose client has gone is not read: the pass drops it.
    fn cold_shape_hold(&mut self, hold_ms: u64) -> Option<Duration> {
        let longest_queued = self
            .waiting
            .iter()
            .filter(|w| !w.req.events.is_closed())
            .map(|w| w.prompt_tokens)
            .max()
            .unwrap_or(0);
        if longest_queued <= self.longest_run {
            return None;
        }
        self.longest_run = longest_queued;
        (hold_ms > 0).then(|| Duration::from_millis(hold_ms))
    }

    /// Ask the next pass to clear the cache and announce `AllBlocksCleared`.
    fn reset(&mut self) {
        self.reset_pending = true;
    }

    /// The publisher restarted: batch sequence numbers start over.
    fn restart_publisher(&mut self) {
        self.kv_seq = 0;
    }

    fn is_idle(&self) -> bool {
        self.running.is_empty() && self.waiting.is_empty() && !self.reset_pending
    }

    /// Requests the engine holds: running or queued.
    fn in_flight(&self) -> usize {
        self.running.len() + self.waiting.len()
    }

    /// One entry of `request_id` left: it finished or its client went away.
    fn forget(held_ids: &mut KeyMap<usize>, request_id: &str) {
        if let Entry::Occupied(mut held) = held_ids.entry(fnv_hash_str(request_id)) {
            *held.get_mut() -= 1;
            if *held.get() == 0 {
                held.remove();
            }
        }
    }

    /// Remove every running or queued entry carrying `request_id` (the `n`
    /// choices of one request share it), releasing the blocks of the running
    /// ones, and return each entry's event sink with its `abort` completion;
    /// empty when the engine holds none.
    fn abort(
        &mut self,
        request_id: &str,
        p: &EngineParams,
    ) -> Vec<(mpsc::UnboundedSender<GenEvent>, GenEvent)> {
        // An id under whose hash nothing is counted ends here: neither list
        // is read.
        let key = fnv_hash_str(request_id);
        let Some(held) = self.held_ids.remove(&key) else {
            return Vec::new();
        };
        let mut gone = Vec::with_capacity(held);
        let mut index = 0;
        while gone.len() < held && index < self.running.len() {
            #[cfg(test)]
            ABORT_ENTRIES_READ.set(ABORT_ENTRIES_READ.get() + 1);
            if self.running[index].request_id != request_id {
                index += 1;
                continue;
            }
            let r = self.running.remove(index);
            self.release(&r, p);
            gone.push((r.events, r.prompt_tokens, r.generated, r.cached_tokens));
        }
        // Each queued entry is read once; choices that stand side by side
        // leave by one shift of the queue.
        let (mut start, mut at) = (0, 0);
        while gone.len() < held && start < self.waiting.len() {
            let hit = self.waiting.get(at).is_some_and(|w| {
                #[cfg(test)]
                ABORT_ENTRIES_READ.set(ABORT_ENTRIES_READ.get() + 1);
                w.req.request_id == request_id
            });
            if hit {
                at += 1;
                if gone.len() + (at - start) < held {
                    continue;
                }
            }
            if at > start {
                for w in self.waiting.drain(start..at) {
                    let (generated, cached) =
                        w.resume.map_or((0, 0), |r| (r.generated, r.cached_tokens));
                    gone.push((w.req.events, w.prompt_tokens, generated, cached));
                }
            }
            // What stands behind a run was read already: it is not of the id.
            start += 1;
            at = start;
        }
        // Entries of another id of the same hash stay counted.
        if gone.len() < held {
            self.held_ids.insert(key, held - gone.len());
        }
        gone.into_iter()
            .map(
                |(events, prompt_tokens, completion_tokens, cached_tokens)| {
                    (
                        events,
                        GenEvent::Done {
                            finish_reason: "abort",
                            prompt_tokens,
                            completion_tokens,
                            cached_tokens,
                        },
                    )
                },
            )
            .collect()
    }

    /// Queue a request with no oracle information (tests).
    #[cfg(test)]
    fn enqueue(&mut self, req: NewRequest, p: &EngineParams) {
        self.enqueue_hashed(req, p, 0);
    }

    /// Hash the prompt, then queue the request with `oracle_tokens` (tests).
    #[cfg(test)]
    fn enqueue_hashed(&mut self, req: NewRequest, p: &EngineParams, oracle_tokens: u32) {
        let (keys, rolling_hash) = prompt_blocks(&req.prompt_token_ids, p.block_size as usize);
        self.enqueue_with_oracle(req, None, (keys, rolling_hash), p, oracle_tokens);
    }

    /// Queue a request, recording the queued token-work it contributes, together
    /// with the fleet oracle's cached-token count at arrival (what the
    /// best-informed router could have obtained). `blocks` are the block keys
    /// and the rolling hash of the prompt (or of `key_ids` where given), as
    /// [`prompt_blocks`] reads them.
    fn enqueue_with_oracle(
        &mut self,
        req: NewRequest,
        key_ids: Option<Vec<u32>>,
        blocks: (Vec<u64>, u64),
        p: &EngineParams,
        oracle_tokens: u32,
    ) {
        let prompt_tokens = req.prompt_token_ids.len() as u32;
        let (keys, rolling_hash) = blocks;
        let cached_blocks = if p.prefix_cache {
            self.pool.match_prefix(&keys, p)
        } else {
            0
        };
        // What the shared tier would restore is loaded, not computed.
        let restored_blocks = restorable_blocks(&keys, cached_blocks, prompt_tokens, p);
        let cached = ((cached_blocks + restored_blocks) as u32 * p.block_size).min(prompt_tokens);
        *self
            .held_ids
            .entry(fnv_hash_str(&req.request_id))
            .or_default() += 1;
        self.waiting.push_back(WaitingReq {
            req,
            key_ids,
            keys,
            rolling_hash,
            prompt_tokens,
            uncached_tokens: prompt_tokens - cached,
            oracle_tokens,
            enqueued_at: Instant::now(),
            resume: None,
        });
    }

    /// Tokens of KV the running sequences hold (what `token_usage` reports):
    /// the pool's referenced blocks, so a block several of them reference
    /// counts once, as SGLang and vLLM count a shared prefix. Idle cached
    /// blocks are evictable and not counted. The pool models one attention
    /// group and merges any blocks of equal content, which an engine may
    /// keep apart.
    fn active_tokens(&self, p: &EngineParams) -> u64 {
        self.pool.referenced() * u64::from(p.block_size)
    }

    /// The measured input capacity while the last prefill pass is within
    /// [`PREFILL_RATE_TTL`]: `None` before the first and after a minute idle,
    /// as the servicers' trackers report it once their samples expired.
    fn prefill_throughput(&self) -> Option<f64> {
        let (at, rate) = self.prefill_tp?;
        (Instant::now().saturating_duration_since(at) <= PREFILL_RATE_TTL).then_some(rate)
    }

    /// When the last pass that prefilled ended (the published snapshot's stamp).
    fn prefill_at(&self) -> Option<Instant> {
        self.prefill_tp.map(|(at, _)| at)
    }

    fn snapshot(&self, p: &EngineParams) -> LoadSnapshot {
        let used = self.active_tokens(p);
        let waiting_uncached: i64 = self
            .waiting
            .iter()
            .map(|w| i64::from(w.uncached_tokens))
            .sum();
        LoadSnapshot {
            num_running_reqs: self.running.len() as i32,
            num_waiting_reqs: self.waiting.len() as i32,
            num_waiting_uncached_tokens: waiting_uncached.min(i64::from(i32::MAX)) as i32,
            num_used_tokens: used.min(i32::MAX as u64) as i32,
            max_total_num_tokens: p.kv_capacity_tokens.min(i32::MAX as u64) as i32,
            max_running_requests: p.max_running.min(i32::MAX as usize) as i32,
            token_usage: (used as f64 / p.kv_capacity_tokens.max(1) as f64).clamp(0.0, 1.0),
            gen_throughput: self.gen_tp_ewma,
            prefill_throughput: self.prefill_throughput(),
            cache_hit_rate: self.cache_hit_ewma,
            num_cached_blocks: self.pool.cached().min(i32::MAX as usize) as i32,
            num_preemptions: self.preemptions.min(i64::MAX as u64) as i64,
            num_kv_batches: self.kv_seq.min(i64::MAX as u64) as i64,
            num_resident_tokens: Some(self.running.iter().map(|r| i64::from(r.seq_len())).sum()),
        }
    }

    /// Run one pass. Pure: mutates state and returns the work produced plus
    /// how long it took, but performs no I/O. Order within the pass follows
    /// vLLM: running requests first (a prefill chunk or one decode token
    /// each), then FCFS admission from the queue while the token budget and
    /// KV room last. Per request, KV events are the blocks evicted for its
    /// allocation (`Removed`) followed by the blocks it completed (`Stored`,
    /// contiguous, chained to a parent). The caller makes every event of the
    /// pass visible at its end, the blocks it writes to the shared tier
    /// included; admission only reads the tier.
    fn step(&mut self, p: &EngineParams) -> Step {
        let mut kv: Vec<common::KvCacheEvent> = Vec::new();
        let mut spans: Vec<(usize, Vec<u32>)> = Vec::new();
        let mut inserted: Vec<u64> = Vec::new();
        let mut evicted: Vec<u64> = Vec::new();
        let mut sends = std::mem::take(&mut self.spare_sends);
        let mut admitted: Vec<Admitted> = Vec::new();
        let bs = p.block_size.max(1);

        // ---- 0. Reset (an engine restart, from the index's point of view) ----
        let cleared = std::mem::take(&mut self.reset_pending);
        if cleared {
            while !self.running.is_empty() {
                self.preempt_last(p);
            }
            self.pool = BlockPool::default();
            if p.prefix_cache {
                self.kv_event_id += 1;
                kv.push(common::KvCacheEvent {
                    event_id: self.kv_event_id,
                    data: Some(common::kv_cache_event::Data::Cleared(
                        common::KvCacheCleared::default(),
                    )),
                });
            }
        }

        let mut budget = p.max_batched_tokens;
        let mut prefill_tokens = 0u32;
        let mut largest_chunk = 0u32;
        let mut num_decode = 0usize;
        let mut decode_tokens = 0u32;
        let mut decode_ctx = 0u64;
        let mut restored_tokens = 0u32;

        // ---- 1. Running requests: a prefill chunk or one decode token each ----
        let mut i = 0;
        while i < self.running.len() {
            if self.running[i].events.is_closed() || self.running[i].finished() {
                i += 1;
                continue;
            }
            if budget == 0 {
                break;
            }
            if self.running[i].prefilling() {
                let remaining = self.running[i].seq_prompt.len() as u32 - self.running[i].computed;
                let chunk = remaining.min(budget);
                let completes = chunk == remaining;
                // The chunk's blocks, plus the first output token's slot when
                // this chunk finishes the prompt.
                let add =
                    chunk + u32::from(completes && samples_first_token(self.running[i].max_new));
                let mut freed = Vec::new();
                if self.ensure(i, add, p, &mut freed).is_err() {
                    continue;
                }
                evicted.extend(freed.iter().copied());
                self.push_removed(&mut kv, freed, p);
                let stored = self.apply_prefill(i, chunk, p);
                prefill_tokens += chunk;
                largest_chunk = largest_chunk.max(chunk);
                budget -= chunk;
                let mut completed = stored;
                if completes && samples_first_token(self.running[i].max_new) {
                    // The pass that finishes a prefill samples its first token;
                    // that token adds no decode time to the pass.
                    completed.extend(self.emit_token(i, &mut sends, p));
                }
                inserted.extend(completed.iter().map(|c| c.key));
                self.push_stored(&mut kv, &mut spans, i, completed, p);
            } else if !p.prefill_first {
                let mut freed = Vec::new();
                if self.ensure(i, 1, p, &mut freed).is_err() {
                    continue;
                }
                evicted.extend(freed.iter().copied());
                self.push_removed(&mut kv, freed, p);
                decode_ctx += u64::from(self.running[i].seq_len());
                let completed = self.emit_token(i, &mut sends, p);
                num_decode += 1;
                decode_tokens += 1;
                budget -= 1;
                inserted.extend(completed.iter().map(|c| c.key));
                self.push_stored(&mut kv, &mut spans, i, completed, p);
            }
            i += 1;
        }

        // ---- 2. FCFS admission while the budget and KV room last ----
        // A queued request whose client has gone (its receiver dropped, the
        // signal the running loop reads) leaves the queue here, without a
        // prefill: its output would go nowhere, and this pass's load report
        // must not count it. A request preempted above whose client left
        // while it ran goes the same way.
        let held_ids = &mut self.held_ids;
        self.waiting.retain(|w| {
            let stays = !w.req.events.is_closed();
            if !stays {
                Self::forget(held_ids, &w.req.request_id);
            }
            stays
        });
        while budget > 0 && self.running.len() < p.max_running {
            let Some(front) = self.waiting.front() else {
                break;
            };
            let prompt_len = front.req.prompt_token_ids.len() as u32;
            let mut cached_blocks = if p.prefix_cache {
                self.pool.match_prefix(&front.keys, p)
            } else {
                0
            };
            // The shared tier continues the local hit; its blocks are loaded
            // rather than computed, so they take KV room but no token budget.
            let mut restored_blocks = if p.prefix_cache && p.global_l3_blocks > 0 {
                global_l3()
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .match_prefix(&front.keys[cached_blocks..])
            } else {
                0
            };
            // A fully cached prompt still recomputes its last block.
            if restored_blocks > 0 && (cached_blocks + restored_blocks) as u32 * bs >= prompt_len {
                restored_blocks -= 1;
            } else if cached_blocks > 0 && cached_blocks as u32 * bs >= prompt_len {
                cached_blocks -= 1;
            }
            let cached = cached_blocks as u32 * bs;
            let restored = restored_blocks as u32 * bs;
            let remaining = prompt_len - cached;
            let computed_part = (remaining - restored).min(budget);
            let chunk = restored + computed_part;
            let completes = chunk == remaining;
            // The slot of the first output token comes with the chunk that
            // finishes the prompt, for a request that samples one; a zero
            // limit reserves none, so nothing is left behind at its release.
            let first = u32::from(samples_first_token(front.req.max_new));
            let add = chunk + u32::from(completes) * first;
            // This pass's chunk is what gets allocated. Under full-ISL
            // admission the whole prompt (plus the first output token's slot)
            // must also fit in the free and evictable blocks right now: vLLM's
            // `full_sequence_must_fit` is a gate read at admission, not a
            // reservation, so an admitted prompt holds no more than it has
            // computed and the next chunks allocate (evict, preempt) as they run.
            let need = blocks_for(cached + add, bs) - cached_blocks as u64;
            let need_full = blocks_for(cached + remaining + first, bs) - cached_blocks as u64;
            // Reference the cached prefix before making room, so the eviction
            // cannot take the very blocks this request is about to reuse.
            for k in &front.keys[..cached_blocks] {
                self.pool.hit(*k);
            }
            let mut freed = Vec::new();
            let room = (!p.reserve_full_isl || self.pool.fits(need_full, p.capacity_blocks()))
                && self.pool.reserve(need, p.capacity_blocks(), &mut freed);
            if !room {
                if self.running.is_empty() {
                    self.pool.force_reserve(need);
                } else {
                    let Some(front) = self.waiting.front() else {
                        break;
                    };
                    for k in &front.keys[..cached_blocks] {
                        self.pool.unref(*k);
                    }
                    break;
                }
            }
            let running_at_admit = self.running.len() as u32;
            let waiting_at_admit = self.waiting.len() as u32;
            let Some(w) = self.waiting.pop_front() else {
                break;
            };
            let NewRequest {
                request_id,
                prompt_token_ids,
                max_new,
                choice,
                events,
            } = w.req;
            let (reported_cached, generated, resumed_output, output_ids, token_seed) =
                match w.resume {
                    Some(r) => (
                        r.cached_tokens,
                        r.generated,
                        r.generated,
                        r.output_ids,
                        r.token_seed,
                    ),
                    None => {
                        admitted.push(Admitted {
                            request_id: request_id.clone(),
                            prompt_tokens: w.prompt_tokens,
                            cached_tokens: cached + restored,
                            restored_tokens: restored,
                            oracle_tokens: w.oracle_tokens.max(cached + restored),
                            running_at_admit,
                            waiting_at_admit,
                            enqueued_at: w.enqueued_at,
                        });
                        let sample = if w.prompt_tokens > 0 {
                            f64::from(cached + restored) / f64::from(w.prompt_tokens)
                        } else {
                            0.0
                        };
                        self.cache_hit_ewma = ewma(self.cache_hit_ewma, sample, 0.2);
                        let seed = match p.output_seed {
                            OutputSeed::RequestId => fnv_hash_str(&request_id),
                            // Includes every original prompt token, including a partial tail,
                            // and is independent of block size and the transport request ID.
                            OutputSeed::Prompt => w.rolling_hash,
                        };
                        // A second and later choice of one request differs by its
                        // index; the first keeps the seed as it was.
                        let seed = if choice == 0 {
                            seed
                        } else {
                            fnv_step(seed, choice)
                        };
                        (cached + restored, 0, 0, Vec::new(), seed as u32)
                    }
                };
            self.running.push(RunningReq {
                request_id,
                events,
                seq_keys: w.keys,
                seq_prompt: prompt_token_ids,
                seq_key: w.key_ids,
                prompt_tokens: w.prompt_tokens,
                cached_tokens: reported_cached,
                computed: cached,
                max_new,
                generated,
                resumed_output,
                output_ids,
                held: Vec::new(),
                partial: false,
                pending: Vec::new(),
                rolling_hash: w.rolling_hash,
                token_seed,
                choice,
            });
            let idx = self.running.len() - 1;
            self.running[idx].held = self.running[idx].seq_keys[..cached_blocks].to_vec();
            evicted.extend(freed.iter().copied());
            self.push_removed(&mut kv, freed, p);
            let mut completed = self.apply_prefill(idx, chunk, p);
            prefill_tokens += computed_part;
            largest_chunk = largest_chunk.max(computed_part);
            restored_tokens += restored;
            budget -= computed_part;
            if completes && samples_first_token(self.running[idx].max_new) {
                completed.extend(self.emit_token(idx, &mut sends, p));
            }
            inserted.extend(completed.iter().map(|c| c.key));
            self.push_stored(&mut kv, &mut spans, idx, completed, p);
        }

        // ---- 3. Prefill-first engines decode only in passes without prefill ----
        if p.prefill_first && prefill_tokens == 0 {
            let mut i = 0;
            while i < self.running.len() {
                if self.running[i].events.is_closed()
                    || self.running[i].finished()
                    || self.running[i].prefilling()
                    || budget == 0
                {
                    i += 1;
                    continue;
                }
                let mut freed = Vec::new();
                if self.ensure(i, 1, p, &mut freed).is_err() {
                    continue;
                }
                evicted.extend(freed.iter().copied());
                self.push_removed(&mut kv, freed, p);
                decode_ctx += u64::from(self.running[i].seq_len());
                let completed = self.emit_token(i, &mut sends, p);
                num_decode += 1;
                decode_tokens += 1;
                budget -= 1;
                inserted.extend(completed.iter().map(|c| c.key));
                self.push_stored(&mut kv, &mut spans, i, completed, p);
                i += 1;
            }
        }

        // ---- 4. Completion: release references, emit the terminal event ----
        let mut running = std::mem::take(&mut self.running);
        running.retain(|r| {
            if r.finished() || r.events.is_closed() {
                if r.finished() {
                    sends.push((
                        r.events.clone(),
                        GenEvent::Done {
                            finish_reason: "length",
                            prompt_tokens: r.prompt_tokens,
                            completion_tokens: r.generated,
                            cached_tokens: r.cached_tokens,
                        },
                    ));
                }
                self.release(r, p);
                Self::forget(&mut self.held_ids, &r.request_id);
                false
            } else {
                true
            }
        });
        self.running = running;
        debug_assert_eq!(
            self.held_ids.values().sum::<usize>(),
            self.in_flight(),
            "every running or queued entry is counted under its id"
        );

        // ---- 5. Timing + bookkeeping ----
        // A slower or faster engine's scale stretches both parts, so the
        // rates it reports below are its own.
        let prefill_ms =
            p.timing.prefill_pass_ms(prefill_tokens, largest_chunk) * p.pass_time_scale;
        let decode_ms = p.timing.decode_ms(
            num_decode,
            decode_ctx,
            p.decode_reference_tokens.unwrap_or(p.kv_capacity_tokens),
        ) * p.pass_time_scale;
        let restore_ms = f64::from(restored_tokens) * p.global_l3_ms_per_token;
        let mut secs = (prefill_ms + decode_ms + restore_ms) / 1000.0;
        if secs <= 0.0 && !self.is_idle() {
            secs = 0.001; // never busy-spin while work remains
        }
        let duration = Duration::from_secs_f64(secs.max(0.0));
        let throughput_sample = if secs > 0.0 && decode_tokens > 0 {
            f64::from(decode_tokens) / secs
        } else {
            0.0
        };
        self.gen_tp_ewma = ewma(self.gen_tp_ewma, throughput_sample, 0.3);
        // The pass's prefill rate: what it computed over what the timing
        // model charged for it (a pass that prefilled nothing is no sample);
        // an expired rate is gone, as the trackers' samples are, and the new
        // sample starts over. The sample is stamped at the pass's end, when
        // `run` has slept the pass's duration and publishes it: stamped at
        // its start, a pass longer than the ttl would expire as it ended.
        // The previous sample is judged at that same end: a pass that
        // outlasts its remaining ttl publishes its own rate alone, as a read
        // at publication would have found the previous one expired.
        if prefill_tokens > 0 && prefill_ms > 0.0 {
            let sample = f64::from(prefill_tokens) / (prefill_ms / 1000.0);
            let end = Instant::now() + duration;
            let rate = match self.prefill_tp {
                Some((at, prev)) if end.saturating_duration_since(at) <= PREFILL_RATE_TTL => {
                    ewma(prev, sample, 0.3)
                }
                _ => sample,
            };
            self.prefill_tp = Some((end, rate));
        }

        let batch = if kv.is_empty() {
            None
        } else {
            self.kv_seq += 1;
            Some(common::KvEventBatch {
                sequence_number: self.kv_seq,
                // Creation time, as the engines stamp their batches: a batch the
                // delay hook holds back keeps it, so the delay shows up as lag.
                timestamp: unix_seconds(),
                events: kv,
                dp_rank: Some(p.dp_rank),
                snapshot: None,
                load: None,
            })
        };

        let unrecorded = unrecorded_mask(&p.kv_cache_groups);
        let inserted = inserted
            .into_iter()
            .map(|key| {
                (
                    key,
                    self.pool.groups.get(&key).copied().unwrap_or(unrecorded),
                )
            })
            .collect();
        Step {
            duration,
            sends,
            batch,
            spans,
            snapshot: self.snapshot(p),
            inserted,
            evicted,
            cleared,
            admitted,
            restored_tokens,
        }
    }

    /// Make room for `add` more tokens of `running[idx]`, evicting idle cached
    /// blocks first and then preempting the most recently admitted request
    /// (LIFO) until the allocation fits; `Err` when the victim was the request
    /// itself. A lone request that cannot fit even then is over-allocated
    /// rather than deadlocked.
    fn ensure(
        &mut self,
        idx: usize,
        add: u32,
        p: &EngineParams,
        freed: &mut Vec<u64>,
    ) -> Result<(), SelfPreempted> {
        let bs = p.block_size.max(1);
        let before = self.running[idx].seq_len();
        let need = blocks_for(before + add, bs) - blocks_for(before, bs);
        if need == 0 {
            return Ok(());
        }
        loop {
            if self.pool.reserve(need, p.capacity_blocks(), freed) {
                return Ok(());
            }
            if self.running.len() == 1 {
                self.pool.force_reserve(need);
                return Ok(());
            }
            // `running` is in admission order, so the LIFO victim is the last.
            let victim = self.running.len() - 1;
            self.preempt_last(p);
            if victim == idx {
                return Err(SelfPreempted);
            }
        }
    }

    /// Preempt the most recently admitted running request: free its KV and
    /// put it back at the head of the queue to recompute (its output so far
    /// becomes part of the prompt).
    fn preempt_last(&mut self, p: &EngineParams) {
        let Some(r) = self.running.pop() else {
            return;
        };
        self.release(&r, p);
        self.preemptions += 1;
        let output = &r.output_ids[r.resumed_output as usize..];
        let mut seq = r.seq_prompt;
        seq.extend_from_slice(output);
        let seq_key = r.seq_key.map(|mut ids| {
            ids.extend_from_slice(output);
            ids
        });
        let (keys, rolling_hash) = prompt_blocks(
            seq_key.as_deref().unwrap_or(&seq),
            p.block_size.max(1) as usize,
        );
        let len = seq.len() as u32;
        let cached_blocks = if p.prefix_cache {
            self.pool.match_prefix(&keys, p)
        } else {
            0
        };
        let restored_blocks = restorable_blocks(&keys, cached_blocks, len, p);
        let cached = ((cached_blocks + restored_blocks) as u32 * p.block_size).min(len);
        self.waiting.push_front(WaitingReq {
            req: NewRequest {
                request_id: r.request_id,
                prompt_token_ids: seq,
                max_new: r.max_new,
                choice: r.choice,
                events: r.events,
            },
            key_ids: seq_key,
            keys,
            rolling_hash,
            prompt_tokens: r.prompt_tokens,
            uncached_tokens: len - cached,
            oracle_tokens: 0,
            enqueued_at: Instant::now(),
            resume: Some(Resume {
                generated: r.generated,
                output_ids: r.output_ids,
                cached_tokens: r.cached_tokens,
                token_seed: r.token_seed,
            }),
        });
    }

    /// Drop every KV block the request holds. With prefix caching the full
    /// blocks stay cached and become evictable (no events); without it they
    /// were private and simply free.
    fn release(&mut self, r: &RunningReq, p: &EngineParams) {
        if p.prefix_cache {
            self.pool.unref_request(&r.held);
        } else {
            self.pool.release_anonymous(r.held.len() as u64);
        }
        if r.partial {
            self.pool.release_anonymous(1);
        }
    }

    /// Compute `chunk` more prompt tokens of `running[idx]`, registering the
    /// blocks the chunk completes. Returns the newly cached blocks.
    fn apply_prefill(&mut self, idx: usize, chunk: u32, p: &EngineParams) -> Vec<Completed> {
        let bs = p.block_size.max(1) as usize;
        let mut stored = Vec::new();
        let r = &mut self.running[idx];
        let start = r.computed as usize;
        let end = start + chunk as usize;
        r.pending.reserve(bs.saturating_sub(r.pending.len()));
        for pos in start..end {
            r.pending.push(r.seq_prompt[pos]);
            if r.pending.len() == bs {
                let index = r.held.len();
                let key = r.seq_keys[index];
                r.held.push(key);
                if p.prefix_cache && self.pool.register(key) {
                    let tokens = std::mem::take(&mut r.pending);
                    stored.push(Completed { index, key, tokens });
                    if pos + 1 < end {
                        r.pending.reserve(bs);
                    }
                } else {
                    r.pending.clear();
                }
            }
        }
        let r = &mut self.running[idx];
        r.computed = end as u32;
        r.partial = !r.pending.is_empty();
        stored
    }

    /// Generate one token for `running[idx]`, registering a block when the
    /// tail fills. Returns the newly cached blocks.
    fn emit_token(
        &mut self,
        idx: usize,
        sends: &mut Vec<(mpsc::UnboundedSender<GenEvent>, GenEvent)>,
        p: &EngineParams,
    ) -> Vec<Completed> {
        let bs = p.block_size.max(1) as usize;
        let mut stored = Vec::new();
        let r = &mut self.running[idx];
        let token_id = p
            .output_prefix
            .get(r.generated as usize)
            .copied()
            .unwrap_or_else(|| next_token(r, p.output_table.as_deref()));
        r.generated += 1;
        r.output_ids.push(token_id);
        r.rolling_hash = fnv_step(r.rolling_hash, token_id);
        r.pending.reserve(bs.saturating_sub(r.pending.len()));
        r.pending.push(token_id);
        if r.pending.len() == bs {
            let index = r.held.len();
            let key = r.rolling_hash;
            r.held.push(key);
            if p.prefix_cache && self.pool.register(key) {
                let tokens = std::mem::take(&mut r.pending);
                stored.push(Completed { index, key, tokens });
            } else {
                r.pending.clear();
            }
        }
        let r = &mut self.running[idx];
        r.partial = !r.pending.is_empty();
        sends.push((
            r.events.clone(),
            GenEvent::Token {
                token_id,
                prompt_tokens: r.prompt_tokens,
                cached_tokens: r.cached_tokens,
            },
        ));
        stored
    }

    /// `Removed` events for evicted blocks: one per KV cache group that
    /// stored them, in group order, as vLLM publishes an eviction per hash
    /// and group.
    fn push_removed(
        &mut self,
        kv: &mut Vec<common::KvCacheEvent>,
        freed: Vec<u64>,
        p: &EngineParams,
    ) {
        if freed.is_empty() || !p.prefix_cache {
            return;
        }
        let group_count = p.kv_cache_groups.len().clamp(1, 8);
        let unrecorded = unrecorded_mask(&p.kv_cache_groups);
        let mut per_group: Vec<Vec<i64>> = vec![Vec::new(); group_count];
        for key in freed {
            // A block without a recorded mask was stored by the main-attention
            // group alone, which keeps every block, at whatever index the
            // engine publishes it; an engine without one never stored it
            // ([`unrecorded_mask`]).
            let mask = self.pool.groups.remove(&key).unwrap_or(unrecorded);
            for (group, hashes) in per_group.iter_mut().enumerate() {
                if mask & (1u8 << group) != 0 {
                    hashes.push(key as i64);
                }
            }
        }
        for (group, block_hashes) in per_group.into_iter().enumerate() {
            if block_hashes.is_empty() {
                continue;
            }
            self.kv_event_id += 1;
            kv.push(common::KvCacheEvent {
                event_id: self.kv_event_id,
                data: Some(common::kv_cache_event::Data::Removed(
                    common::KvBlocksRemoved {
                        block_hashes,
                        cache_level: None,
                        group_idx: Some(group as u32),
                        ..Default::default()
                    },
                )),
            });
        }
    }

    /// `Stored` events for the blocks `running[idx]` completed this pass: one
    /// per contiguous run and KV cache group, chained to the block before the
    /// run's first; a group other than the main one names only the blocks it
    /// retains ([`KvCacheGroup::retains`]).
    fn push_stored(
        &mut self,
        kv: &mut Vec<common::KvCacheEvent>,
        spans: &mut Vec<(usize, Vec<u32>)>,
        idx: usize,
        completed: Vec<Completed>,
        p: &EngineParams,
    ) {
        if completed.is_empty() || !p.prefix_cache {
            return;
        }
        let block_size = p.block_size.max(1) as usize;
        let request = &self.running[idx];
        let held = &request.held;
        // The prompt's aligned replay boundary, in blocks: the position a
        // later request replaying this prompt resumes at, which is where the
        // sparse groups keep their state.
        let boundary_block = (request.prompt_tokens.max(1) as usize - 1) / block_size;
        let mut runs: Vec<CompletedRun> = Vec::new();
        let mut last_index: Option<usize> = None;
        for c in completed {
            let contiguous = last_index.is_some_and(|prev| prev + 1 == c.index);
            if !contiguous || runs.is_empty() {
                let parent = c.index.checked_sub(1).map(|pos| held[pos]);
                runs.push(CompletedRun {
                    parent,
                    blocks: Vec::new(),
                });
            }
            last_index = Some(c.index);
            if let Some(run) = runs.last_mut() {
                run.blocks.push((
                    c.index,
                    common::KvBlock {
                        block_hash: c.key as i64,
                        token_ids: c.tokens,
                        block_size: p.block_size as i32,
                        lora_id: None,
                        cache_level: None,
                        ..Default::default()
                    },
                ));
            }
        }
        let groups = p.kv_cache_groups.iter().take(8).enumerate();
        for CompletedRun { parent, blocks } in runs {
            for (group_idx, group) in groups.clone() {
                let kept: Vec<common::KvBlock> = blocks
                    .iter()
                    .filter(|(index, _)| group.retains(*index, boundary_block, block_size))
                    .map(|(_, block)| block.clone())
                    .collect();
                if kept.is_empty() {
                    continue;
                }
                for block in &kept {
                    *self.pool.groups.entry(block.block_hash as u64).or_insert(0) |=
                        1u8 << group_idx;
                }
                if kept.len() < blocks.len() {
                    // The engine writes a masked group's store with the
                    // step's whole token range and the retained hashes only.
                    let span = blocks
                        .iter()
                        .flat_map(|(_, block)| block.token_ids.iter().copied())
                        .collect();
                    spans.push((kv.len(), span));
                }
                self.kv_event_id += 1;
                kv.push(common::KvCacheEvent {
                    event_id: self.kv_event_id,
                    data: Some(common::kv_cache_event::Data::Stored(
                        common::KvBlocksStored {
                            blocks: kept,
                            parent_block_hash: parent.map(|k| k as i64),
                            group_idx: Some(group_idx as u32),
                            kv_cache_spec_kind: Some(group.kind.clone()),
                            kv_cache_spec_sliding_window: (group.sliding_window > 0)
                                .then_some(group.sliding_window),
                            ..Default::default()
                        },
                    )),
                });
            }
        }
    }
}

/// The load shape a start names. It is kept so that a start that names one
/// still runs: both values report the same figures. The vLLM servicer
/// reports the engine's `num_running_reqs`, `num_waiting_reqs`,
/// `token_usage`, used-token count and maxima and adds, from its own
/// bookkeeping, the queued token-work, the generation throughput and the
/// cache hit rate. Both shapes therefore report every figure the simulator
/// knows, and the gateway's expected-wait reads the queued token-work and
/// the live throughput on either.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LoadsLike {
    /// Everything the simulator knows (SGLang-style report).
    #[default]
    Mock,
    /// What the vLLM servicer reports: the same figures.
    Vllm,
}

impl std::str::FromStr for LoadsLike {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "mock" => Ok(Self::Mock),
            "vllm" => Ok(Self::Vllm),
            other => Err(format!("--loads-like must be mock|vllm, got {other}")),
        }
    }
}

impl LoadSnapshot {
    /// A canned worker counts the answers it still has open.
    pub(crate) fn canned(running: usize) -> Self {
        Self {
            num_running_reqs: i32::try_from(running).unwrap_or(i32::MAX),
            max_total_num_tokens: 1_000_000,
            ..Self::default()
        }
    }

    /// The snapshot as a backend of kind `like` would report it: whole on
    /// both shapes.
    pub(crate) fn as_reported_by(&self, like: LoadsLike) -> Self {
        match like {
            LoadsLike::Mock | LoadsLike::Vllm => self.clone(),
        }
    }

    fn idle(p: &EngineParams) -> Self {
        Self {
            num_running_reqs: 0,
            num_waiting_reqs: 0,
            num_waiting_uncached_tokens: 0,
            num_used_tokens: 0,
            max_total_num_tokens: p.kv_capacity_tokens.min(i32::MAX as u64) as i32,
            max_running_requests: p.max_running.min(i32::MAX as usize) as i32,
            token_usage: 0.0,
            gen_throughput: 0.0,
            prefill_throughput: None,
            cache_hit_rate: 0.0,
            num_cached_blocks: 0,
            num_preemptions: 0,
            num_kv_batches: 0,
            num_resident_tokens: Some(0),
        }
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn fnv_step(mut h: u64, token: u32) -> u64 {
    for b in token.to_le_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

fn fnv_hash_str(s: &str) -> u64 {
    let mut h = FNV_OFFSET;
    for b in s.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

/// A map keyed by an FNV digest (a block key, the hash of a request id),
/// which is hashed already: [`KeyHasher`] only folds its high half down,
/// since the map takes its bucket from the low bits.
type KeyMap<V> = HashMap<u64, V, BuildHasherDefault<KeyHasher>>;

/// The hasher of [`KeyMap`].
#[derive(Default)]
struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    // Keys are u64 digests and hash via `write_u64`; fold any other input
    // through the FxHash multiply so the hasher stays total.
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self
                .0
                .wrapping_add(u64::from(b))
                .wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }

    fn write_u64(&mut self, key: u64) {
        // FNV-1a's low bits see only the low bits of each byte, and the map
        // takes its bucket from the low bits: fold the mixed high half down.
        self.0 = key ^ (key >> 32);
    }
}

/// The mask of a cached block without a recorded one: the main-attention
/// group alone, at whatever index the engine publishes it, since it stores
/// every block; nothing when the engine has no main group, since a window or
/// state group records what it keeps and a block it did not is not kept by
/// anyone.
fn unrecorded_mask(groups: &[KvCacheGroup]) -> u8 {
    groups
        .iter()
        .position(|group| KvCacheGroup::MAIN_KINDS.contains(&group.kind.as_str()))
        .map_or(0, |index| 1u8 << index)
}

/// The engine's prefix hit over its KV cache groups, vLLM's fixed point over
/// its single-type managers: `main` leading blocks of `keys` are cached in
/// the main group; every other group shrinks the candidate to what it keeps
/// (`mask_of` a key: one bit per group index), and the rule repeats until
/// nothing moves. A sliding-window group needs `ceil((window - 1) /
/// block_size)` contiguous kept blocks ending at the hit, searched from the
/// candidate down, else the leading run of kept blocks from the first; a
/// Mamba group needs the rightmost kept block at or below the candidate. A
/// kind without a rule (the main-attention kinds) leaves the candidate. An
/// engine without a main-attention group (its first group is a window or
/// state group) has no leading run to start from: the candidate is the
/// whole prompt and the groups' rules alone decide, as the engine's own
/// managers do for such a model.
fn hit_over_groups(
    main: usize,
    keys: &[u64],
    groups: &[KvCacheGroup],
    block_size: usize,
    mask_of: impl Fn(u64) -> u8,
) -> usize {
    let no_main_group = !groups
        .iter()
        .any(|group| KvCacheGroup::MAIN_KINDS.contains(&group.kind.as_str()));
    let mut cur = if no_main_group {
        keys.len()
    } else {
        main.min(keys.len())
    };
    if cur == 0 || (!no_main_group && groups.len() <= 1) {
        return cur;
    }
    loop {
        let start = cur;
        for (index, group) in groups.iter().enumerate().take(8) {
            let bit = 1u8 << index;
            let kept = |at: usize| mask_of(keys[at]) & bit != 0;
            let hit = match group.kind.as_str() {
                "sliding_window" | "sliding_window_mla" => {
                    let window = group.sliding_window.max(1) as usize;
                    let need = (window - 1).div_ceil(block_size.max(1)).max(1);
                    let mut run = 0usize;
                    let mut found = None;
                    for at in (0..cur).rev() {
                        if kept(at) {
                            run += 1;
                            if run >= need {
                                found = Some(at + run);
                                break;
                            }
                        } else {
                            run = 0;
                        }
                    }
                    found.unwrap_or(run)
                }
                "mamba" => (0..cur).rev().find(|&at| kept(at)).map_or(0, |at| at + 1),
                _ => cur,
            };
            cur = cur.min(hit);
        }
        if cur == start || cur == 0 {
            return cur;
        }
    }
}

/// Chunk `ids` into `block_size`-token blocks, returning each full block's
/// cumulative-prefix content key and the rolling hash after all tokens. The
/// partial (< block_size) tail is never a block — matching real engines,
/// which only cache full pages.
fn prompt_blocks(ids: &[u32], block_size: usize) -> (Vec<u64>, u64) {
    let hash = |h: u64, tokens: &[u32]| tokens.iter().fold(h, |h, &t| fnv_step(h, t));
    if block_size == 0 {
        return (Vec::new(), hash(FNV_OFFSET, ids));
    }
    let blocks = ids.chunks_exact(block_size);
    let tail = blocks.remainder();
    let mut keys = Vec::with_capacity(ids.len() / block_size);
    let mut h = FNV_OFFSET;
    for block in blocks {
        h = hash(h, block);
        keys.push(h);
    }
    (keys, hash(h, tail))
}

/// The synthetic output ids: the draw takes one of `OUTPUT_ID_COUNT` ids
/// from `OUTPUT_ID_FIRST` on.
const OUTPUT_ID_FIRST: u32 = 100;
const OUTPUT_ID_COUNT: u32 = 30_000;

/// A synthetic output token derived from the configured identity and position.
/// Prompt-seeded requests can intentionally share both prompt and decode blocks.
/// Under `sent` ([`EngineParams::output_table`]) the id drawn gives way to the
/// one the table holds in its place.
fn next_token(r: &RunningReq, sent: Option<&[u32]>) -> u32 {
    let mixed = r
        .token_seed
        .wrapping_add(r.generated)
        .wrapping_mul(2_654_435_761);
    let slot = mixed % OUTPUT_ID_COUNT;
    sent.and_then(|sent| sent.get(slot as usize))
        .copied()
        .unwrap_or(OUTPUT_ID_FIRST + slot)
}

/// The table of [`EngineParams::output_table`] for a vocabulary, where
/// `decodes` says whether a gateway gets text for an id. An id of the draw
/// that decodes stays the id sent, so an output keeps the ids it has without
/// the table wherever they decode; one that does not (an id outside the
/// vocabulary, a special token, an end-of-sequence id) gives way to an id
/// that does. `None` where every id of the draw decodes, and where none does:
/// the engine then sends the id drawn.
pub(crate) fn output_table(decodes: impl Fn(u32) -> bool) -> Option<Arc<[u32]>> {
    let drawn = OUTPUT_ID_FIRST..OUTPUT_ID_FIRST + OUTPUT_ID_COUNT;
    let decoded: Vec<u32> = drawn.clone().filter(|&id| decodes(id)).collect();
    if decoded.is_empty() || decoded.len() == drawn.len() {
        return None;
    }
    let mut spare = decoded.iter().copied().cycle();
    let mut decoded_ids = decoded.iter().copied().peekable();
    Some(
        drawn
            .map(|id| match decoded_ids.next_if_eq(&id) {
                Some(id) => id,
                None => spare.next().unwrap_or(id),
            })
            .collect(),
    )
}

fn ewma(prev: f64, sample: f64, alpha: f64) -> f64 {
    alpha * sample + (1.0 - alpha) * prev
}

// ---------------------------------------------------------------------------
// Tests — drive the pure `step()` directly, no real timers.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// A page of the request records starts at its cursor: a search finds
    /// the first record behind it, however many the ring holds, and the page
    /// is the one a walk from the oldest record gives.
    #[test]
    fn a_page_of_the_records_starts_at_its_cursor_however_many_are_held() {
        let record = |seq: u64| RequestRecord {
            seq,
            request_id: String::new(),
            worker: String::new(),
            prompt_tokens: 1,
            cached_tokens: 0,
            restored_tokens: 0,
            oracle_tokens: 0,
            queued_ms: 0.0,
            running_at_admit: 0,
            waiting_at_admit: 0,
            admitted_unix_ms: 0,
        };
        let mut reads = Vec::new();
        for held in [1_000_u64, 64_000] {
            // The ring as `push_record` leaves it once fifty records left
            // its front: the numbers 51 to `last`.
            let last = held + 50;
            let mut ring = VecDeque::new();
            for seq in 1..=last {
                if seq > held {
                    ring.pop_front();
                }
                ring.push_back(record(seq));
            }
            // The first page of a cursor older than the ring, the last page
            // whole and cut short, the empty page behind the last record,
            // and a page of none.
            for (cursor, limit, searched) in [
                (0, 100, false),
                (last - 100, 100, true),
                (last - 100, 3, true),
                (last, 100, true),
                (last / 2, 0, false),
            ] {
                PAGE_START_READS.set(0);
                let page: Vec<u64> = page_since(&ring, cursor, limit)
                    .iter()
                    .map(|r| r.seq)
                    .collect();
                reads.push((searched, PAGE_START_READS.get()));
                let walked: Vec<u64> = ring
                    .iter()
                    .map(|r| r.seq)
                    .filter(|&seq| seq > cursor)
                    .take(limit)
                    .collect();
                assert_eq!(page, walked, "the page behind {cursor} of {held} records");
            }
        }
        // A cursor older than the ring and a page of none start with no
        // search. A search by halves reads at least one record, and under
        // 24 of a full ring (500,000).
        assert!(
            reads.iter().all(|&(searched, read)| if searched {
                (1..24).contains(&read)
            } else {
                read == 0
            }),
            "the starts of the pages read {reads:?} records"
        );
    }

    /// `page_since` finds the start of a page by a search, so it rests on
    /// what `push_record` leaves: every record of the ring holds a number
    /// above the one ahead of it, whichever worker admitted it, and the
    /// newest holds the count a cursor reads. This holds both against the
    /// writer itself. The ring is one static of the process: the case reads
    /// the whole of it and looks for its own three records by their ids.
    #[test]
    fn the_writer_leaves_the_records_in_the_order_of_their_numbers() {
        // The request id and the worker of each write: two workers, so one
        // count numbers the records of both.
        const WRITES: [(&str, &str); 3] = [
            ("ring-order-0", "ring-order-worker-a"),
            ("ring-order-1", "ring-order-worker-b"),
            ("ring-order-2", "ring-order-worker-a"),
        ];
        let cursor = records().lock().unwrap_or_else(|p| p.into_inner()).0;
        for (request_id, worker) in WRITES {
            push_record(RequestRecord {
                seq: 0,
                request_id: request_id.to_string(),
                worker: worker.to_string(),
                prompt_tokens: 1,
                cached_tokens: 0,
                restored_tokens: 0,
                oracle_tokens: 0,
                queued_ms: 0.0,
                running_at_admit: 0,
                waiting_at_admit: 0,
                admitted_unix_ms: 0,
            });
        }
        // The reads under one lock of the ring; the assertions run behind it.
        let (ascending, newest_holds_count, page) = {
            let guard = records().lock().unwrap_or_else(|p| p.into_inner());
            let ring = &guard.1;
            (
                ring.iter()
                    .zip(ring.iter().skip(1))
                    .all(|(ahead, behind)| ahead.seq < behind.seq),
                ring.back().map(|newest| newest.seq) == Some(guard.0),
                page_since(ring, cursor, usize::MAX),
            )
        };
        assert!(
            ascending,
            "a record of the ring holds a number at or under the one ahead of it"
        );
        // The writer numbers and appends under one lock, so the newest record
        // holds the count a cursor reads, whatever else writes the ring.
        assert!(
            newest_holds_count,
            "the newest record of the ring does not hold the count a cursor reads"
        );
        // The page behind a cursor read ahead of the three holds them in the
        // order they were written.
        let mine: Vec<&str> = page
            .iter()
            .map(|r| r.request_id.as_str())
            .filter(|id| WRITES.iter().any(|(written, _)| written == id))
            .collect();
        assert_eq!(mine, WRITES.map(|(request_id, _)| request_id));
    }

    /// The arrival of a request reads the engines of the process for the
    /// oracle off the shared list and asks `fleet_engines` for no copy of it,
    /// however many are registered.
    #[tokio::test]
    async fn an_arrival_does_not_copy_the_engine_list_however_many_are_registered() {
        let params = EngineParams {
            prefix_cache: true,
            ..EngineParams::default()
        };
        let mut engines = Vec::new();
        let mut cloned = Vec::new();
        for registered in [1_usize, 10, 100] {
            while engines.len() < registered {
                let name = format!("arrival-{}", engines.len());
                engines.push(Engine::spawn_named(params.clone(), name, true));
            }
            let mut state = SchedulerState::new();
            let (request, _events) = req("arrival", vec![7; 64], 1);
            FLEET_HANDLES_CLONED.set(0);
            handle_msg(
                &mut state,
                &engines[0].shared,
                &params,
                EngineMsg::Request(request, None),
            );
            assert_eq!(state.in_flight(), 1, "the arrival is queued");
            cloned.push(FLEET_HANDLES_CLONED.get());
        }
        assert_eq!(
            cloned,
            [0, 0, 0],
            "handles `fleet_engines` copied for one arrival at 1, 10 and 100 engines registered by this case"
        );
    }

    /// Make a request plus a receiver to observe its events.
    fn req(
        id: &str,
        prompt: Vec<u32>,
        max_new: u32,
    ) -> (NewRequest, mpsc::UnboundedReceiver<GenEvent>) {
        let (tx, rx) = mpsc::unbounded_channel();
        (
            NewRequest {
                request_id: id.to_string(),
                prompt_token_ids: prompt,
                max_new,
                choice: 0,
                events: tx,
            },
            rx,
        )
    }

    fn output_for(
        state: &mut SchedulerState,
        params: &EngineParams,
        id: &str,
        prompt: Vec<u32>,
        preempt: bool,
    ) -> (Vec<u32>, u32) {
        let (request, mut rx) = req(id, prompt, 8);
        state.enqueue(request, params);
        let mut tokens = Vec::new();
        let mut preempted = false;
        for _ in 0..100 {
            for (tx, event) in state.step(params).sends {
                tx.send(event).expect("the receiver is alive");
            }
            while let Ok(event) = rx.try_recv() {
                match event {
                    GenEvent::Token { token_id, .. } => tokens.push(token_id),
                    GenEvent::Done {
                        finish_reason,
                        completion_tokens,
                        cached_tokens,
                        ..
                    } => {
                        assert_eq!(finish_reason, "length");
                        assert_eq!(completion_tokens, 8);
                        assert_eq!(tokens.len(), 8, "preemption must not repeat output");
                        assert_eq!(preempted, preempt);
                        return (tokens, cached_tokens);
                    }
                }
            }
            if preempt && !preempted && !tokens.is_empty() {
                state.preempt_last(params);
                preempted = true;
            }
        }
        panic!("request did not finish within the bounded pass count");
    }

    #[test]
    fn prompt_seed_survives_transport_ids_cache_warmth_and_preemption() {
        let params = EngineParams {
            output_seed: OutputSeed::Prompt,
            block_size: 4,
            max_batched_tokens: 5,
            ..Default::default()
        };
        let prompt: Vec<u32> = (1..18).collect();
        let mut state = SchedulerState::new();
        let (cold, cold_cached) = output_for(&mut state, &params, "smg", prompt.clone(), false);
        let (warm, warm_cached) = output_for(&mut state, &params, "dynamo", prompt.clone(), false);
        let (resumed, _) = output_for(&mut state, &params, "retry", prompt.clone(), true);
        assert_eq!(cold_cached, 0);
        assert!(warm_cached > 0);
        assert_eq!(cold, warm);
        assert_eq!(cold, resumed);

        let other_worker = EngineParams {
            block_size: 8,
            prefix_cache: false,
            ..params.clone()
        };
        let (other, _) = output_for(
            &mut SchedulerState::new(),
            &other_worker,
            "another-worker",
            prompt.clone(),
            false,
        );
        assert_eq!(
            cold, other,
            "block size and worker placement do not select output"
        );
        let mut different_tail = prompt;
        different_tail[16] = 99;
        let (different, _) = output_for(&mut state, &params, "smg", different_tail, false);
        assert_ne!(
            cold, different,
            "the partial tail participates in output identity"
        );
    }

    /// A pass longer than the previous sample's remaining ttl publishes its
    /// own rate alone: by its end the previous sample has expired, as a read
    /// at that moment would have found, so nothing stale is averaged in.
    #[test]
    fn a_pass_that_outlasts_the_previous_sample_s_ttl_starts_the_rate_over() {
        let p = EngineParams::default();
        let mut st = SchedulerState::new();
        let (r, _rx) = req("first", vec![7; 256], 4);
        st.enqueue(r, &p);
        st.step(&p);
        let first = st
            .snapshot(&p)
            .prefill_throughput
            .expect("one pass prefilled");
        let mut slow = p.clone();
        slow.timing = TimingModel::Linear {
            prefill_tps: 1.0,
            decode_base_ms: 0.0,
            decode_per_req_ms: 0.0,
        };
        let (r, _rx) = req("slow", vec![9; 128], 4);
        st.enqueue(r, &slow);
        let step = st.step(&slow);
        assert!(
            step.duration > PREFILL_RATE_TTL,
            "the pass outlasts the ttl: {:?}",
            step.duration
        );
        let rate = st
            .snapshot(&slow)
            .prefill_throughput
            .expect("the slow pass prefilled");
        let own = 128.0 / (slow.timing.prefill_pass_ms(128, 128) / 1000.0);
        assert!(
            (rate - own).abs() < 1e-6,
            "{rate} vs the pass's own {own}: the first pass's {first} expired by the end"
        );
    }

    #[test]
    fn the_requests_that_go_on_stay_in_their_vector_in_order() {
        let p = EngineParams::default();
        let mut st = SchedulerState::new();
        let mut events = Vec::new();
        // With two requests behind b, a swap_remove of b would read a, d, c.
        for (id, max_new) in [("a", 8), ("b", 2), ("c", 8), ("d", 8)] {
            let (r, rx) = req(id, vec![7; 8], max_new);
            st.enqueue(r, &p);
            events.push(rx);
        }
        st.step(&p);
        let buffer = st.running.as_ptr();
        st.step(&p);
        assert_eq!(
            st.running.as_ptr(),
            buffer,
            "the requests that go on stay in their vector"
        );
        let ids: Vec<&str> = st.running.iter().map(|r| &*r.request_id).collect();
        assert_eq!(ids, ["a", "c", "d"], "b finished and left, the order held");
    }

    /// The snapshot's prefill rate: none before any pass prefilled, then
    /// the computed tokens over the timing model's cost of the pass (what a
    /// servicer measures of its engine), unmoved by a pass that decodes
    /// alone, gone once the last prefill pass is a minute old, and started
    /// over (not averaged with the stale figure) by the next.
    #[test]
    fn the_snapshot_reports_the_prefill_rate_of_the_passes_it_ran() {
        let p = EngineParams::default();
        let mut st = SchedulerState::new();
        assert_eq!(st.snapshot(&p).prefill_throughput, None, "no pass yet");
        let (r, _rx) = req("prefill", vec![7; 256], 4);
        st.enqueue(r, &p);
        let before = Instant::now();
        let step = st.step(&p);
        assert!(
            st.prefill_at().expect("a stamp") >= before + step.duration,
            "the sample is stamped at the pass's end, not its start"
        );
        let rate = st
            .snapshot(&p)
            .prefill_throughput
            .expect("one pass prefilled");
        let expected = 256.0 / (p.timing.prefill_pass_ms(256, 256) / 1000.0);
        assert!((rate - expected).abs() < 1e-6, "{rate} vs {expected}");
        st.step(&p);
        assert_eq!(
            st.snapshot(&p).prefill_throughput,
            Some(rate),
            "a decode-only pass is no prefill sample"
        );
        let stale = Instant::now()
            .checked_sub(PREFILL_RATE_TTL + Duration::from_secs(1))
            .expect("a clock older than the ttl");
        st.prefill_tp = st.prefill_tp.map(|(_, rate)| (stale, rate));
        assert_eq!(st.snapshot(&p).prefill_throughput, None, "a minute idle");
        let (r, _rx) = req("again", vec![9; 128], 4);
        st.enqueue(r, &p);
        st.step(&p);
        let restarted = st
            .snapshot(&p)
            .prefill_throughput
            .expect("the next pass that prefilled");
        let expected = 128.0 / (p.timing.prefill_pass_ms(128, 128) / 1000.0);
        assert!(
            (restarted - expected).abs() < 1e-6,
            "{restarted} vs {expected}: not averaged with the stale rate"
        );
    }

    /// A pass-time scale stretches every pass, prefill and decode alike, and
    /// the engine reports its own rate: half its peer's prefill rate at twice
    /// its pass time.
    #[test]
    fn a_pass_time_scale_stretches_every_pass_and_the_rate_reported() {
        let peer = EngineParams::default();
        let slow = EngineParams {
            pass_time_scale: 2.0,
            ..peer.clone()
        };
        let run = |p: &EngineParams| {
            let mut st = SchedulerState::new();
            let (r, _rx) = req("scaled", vec![7; 256], 4);
            st.enqueue(r, p);
            let prefill = st.step(p).duration.as_secs_f64();
            let decode = st.step(p).duration.as_secs_f64();
            let rate = st
                .snapshot(p)
                .prefill_throughput
                .expect("the first pass prefilled");
            (prefill, decode, rate)
        };
        let (peer_prefill, peer_decode, peer_rate) = run(&peer);
        let (slow_prefill, slow_decode, slow_rate) = run(&slow);
        assert!(
            (slow_prefill / peer_prefill - 2.0).abs() < 1e-6,
            "{slow_prefill} vs {peer_prefill}"
        );
        assert!(
            (slow_decode / peer_decode - 2.0).abs() < 1e-6,
            "{slow_decode} vs {peer_decode}"
        );
        assert!(
            (slow_rate * 2.0 - peer_rate).abs() < 1e-6,
            "{slow_rate} vs {peer_rate}"
        );
    }

    /// A zero limit is a prefill-only request: the pass that finishes its
    /// prefill finishes the request, with no output token, `length` as the
    /// finish reason and a zero completion count. It is not a request for
    /// the worker's default length; that default belongs to an omitted
    /// limit, which every submitter resolves before the engine sees it.
    #[test]
    fn a_zero_limit_finishes_after_the_prefill_with_no_output_token() {
        let params = EngineParams::default();
        let mut state = SchedulerState::new();
        let (request, mut rx) = req("score", vec![1; 16], 0);
        state.enqueue(request, &params);
        for _ in 0..100 {
            for (tx, event) in state.step(&params).sends {
                tx.send(event).expect("the receiver is alive");
            }
            if let Ok(event) = rx.try_recv() {
                match event {
                    GenEvent::Token { token_id, .. } => {
                        panic!("a zero limit generated token {token_id}")
                    }
                    GenEvent::Done {
                        finish_reason,
                        prompt_tokens,
                        completion_tokens,
                        ..
                    } => {
                        assert_eq!(finish_reason, "length");
                        assert_eq!(prompt_tokens, 16);
                        assert_eq!(completion_tokens, 0);
                        assert!(state.running.is_empty(), "the request is released");
                        return;
                    }
                }
            }
        }
        panic!("the zero-limit request did not finish");
    }

    /// A zero-limit prompt longer than the pass budget finishes its prefill
    /// in a later pass, in the arm that continues a chunked prefill; that arm
    /// samples no first token for it either: no `Token` event, `length`, a
    /// zero completion count, in the pass that finishes the prompt.
    #[test]
    fn a_zero_limit_prompt_longer_than_the_budget_finishes_with_no_output_token() {
        let p = EngineParams {
            max_batched_tokens: 1000,
            prefix_cache: false,
            ..Default::default()
        };
        let mut st = SchedulerState::new();
        let (r, mut rx) = req("long-score", vec![7; 2500], 0);
        st.enqueue(r, &p);
        for pass in 1..100 {
            for (tx, event) in st.step(&p).sends {
                tx.send(event).expect("the receiver is alive");
            }
            if let Ok(event) = rx.try_recv() {
                match event {
                    GenEvent::Token { token_id, .. } => {
                        panic!("a zero limit generated token {token_id} in pass {pass}")
                    }
                    GenEvent::Done {
                        finish_reason,
                        prompt_tokens,
                        completion_tokens,
                        ..
                    } => {
                        assert_eq!(finish_reason, "length");
                        assert_eq!(prompt_tokens, 2500);
                        assert_eq!(completion_tokens, 0);
                        assert_eq!(
                            pass, 3,
                            "2500 tokens at a 1000-token budget finish in the third pass"
                        );
                        return;
                    }
                }
            }
        }
        panic!("the long zero-limit request did not finish");
    }

    /// A zero-limit request reserves no slot for a first output token it
    /// never samples, so after it completes the pool holds nothing of it:
    /// a block-aligned prompt and one with a partial tail, with and without
    /// the prefix cache.
    #[test]
    fn a_zero_limit_request_leaves_the_pool_as_it_found_it() {
        for prefix_cache in [false, true] {
            for prompt_len in [16, 12] {
                let p = EngineParams {
                    block_size: 16,
                    kv_capacity_tokens: 64,
                    prefix_cache,
                    ..EngineParams::default()
                };
                let mut st = SchedulerState::new();
                let (r, mut rx) = req("score", vec![7; prompt_len], 0);
                st.enqueue(r, &p);
                let mut done = false;
                for _ in 0..200 {
                    for (tx, event) in st.step(&p).sends {
                        tx.send(event).expect("the receiver is alive");
                    }
                    match rx.try_recv() {
                        Ok(GenEvent::Token { token_id, .. }) => {
                            panic!("a zero limit generated token {token_id}")
                        }
                        Ok(GenEvent::Done {
                            completion_tokens, ..
                        }) => {
                            assert_eq!(completion_tokens, 0);
                            done = true;
                            break;
                        }
                        Err(_) => {}
                    }
                }
                let case = format!("prefix_cache={prefix_cache} prompt_len={prompt_len}");
                assert!(done, "{case}: the zero-limit request finished");
                assert!(st.is_idle(), "{case}");
                assert_eq!(st.snapshot(&p).num_used_tokens, 0, "{case}");
                assert_eq!(
                    st.pool.allocated,
                    st.pool.free_lru.len() as u64,
                    "{case}: every block of the request is back in the free list"
                );
                assert!(
                    st.pool.fits(p.capacity_blocks(), p.capacity_blocks()),
                    "{case}: the whole capacity is available again"
                );
            }
        }
    }

    /// A second engine restores the prefix the first one computed once the
    /// first engine's pass is published, not before: the restoring pass
    /// computes the tail alone and pays the restore's price, and its
    /// admission reports the restored tokens as cached; with the tier off
    /// nothing is restored.
    #[test]
    fn the_shared_tier_restores_a_prefix_once_the_pass_that_computed_it_is_published() {
        let params = EngineParams {
            block_size: 4,
            global_l3_blocks: 1024,
            global_l3_ms_per_token: 0.01,
            ..Default::default()
        };
        // Tokens no other test uses: the tier is process-wide.
        let prompt: Vec<u32> = (90_001..90_018).collect();
        let admit = |p: &EngineParams, id: &str| {
            let mut st = SchedulerState::new();
            let (r, rx) = req(id, prompt.clone(), 8);
            st.enqueue(r, p);
            let step = st.step(p);
            (st, step, rx)
        };
        let (_first, computing, _rx_first) = admit(&params, "computes");
        let (_early, early, _rx_early) = admit(&params, "before-the-pass-ends");
        assert_eq!(
            early.admitted[0].restored_tokens, 0,
            "the pass is still running"
        );
        publish_to_global_l3(&params, &computing.inserted, computing.restored_tokens);
        let (later, restoring, _rx_later) = admit(&params, "after-the-pass-ends");
        let admitted = &restoring.admitted[0];
        assert_eq!((admitted.cached_tokens, admitted.restored_tokens), (16, 16));
        assert_eq!(restoring.restored_tokens, 16);
        // Four full blocks restored, the one-token tail computed.
        let pass_ms = restoring.duration.as_secs_f64() * 1000.0;
        let expected = params.timing.prefill_pass_ms(1, 1) + 16.0 * params.global_l3_ms_per_token;
        assert!((pass_ms - expected).abs() < 1e-3, "{pass_ms} vs {expected}");
        let keys = Engine::block_keys(&prompt, 4);
        assert_eq!(later.pool.match_prefix(&keys, &params), 4);
        let off = EngineParams {
            global_l3_blocks: 0,
            ..params
        };
        let (_off, without, _rx_off) = admit(&off, "tier-off");
        assert_eq!(without.admitted[0].restored_tokens, 0);
    }

    /// A block-aligned prompt the tier holds whole still computes its last
    /// block, and restored blocks take no token budget: with a budget of 6
    /// tokens a pass restores the four blocks it can and computes 6 tokens
    /// more.
    #[test]
    fn the_tier_leaves_the_last_block_to_compute_and_takes_no_budget() {
        let params = EngineParams {
            block_size: 4,
            global_l3_blocks: 1024,
            ..Default::default()
        };
        // Tokens no other test uses: the tier is process-wide.
        let aligned: Vec<u32> = (91_001..91_017).collect();
        let mut first = SchedulerState::new();
        let (r, _rx_first) = req("aligned", aligned.clone(), 8);
        first.enqueue(r, &params);
        let computing = first.step(&params);
        publish_to_global_l3(&params, &computing.inserted, computing.restored_tokens);
        let mut whole = SchedulerState::new();
        let (r, _rx_whole) = req("aligned-again", aligned.clone(), 8);
        whole.enqueue(r, &params);
        let step = whole.step(&params);
        assert_eq!(
            (
                step.admitted[0].cached_tokens,
                step.admitted[0].restored_tokens
            ),
            (12, 12),
            "the last of the four blocks is computed"
        );
        let tight = EngineParams {
            max_batched_tokens: 6,
            ..params.clone()
        };
        let longer: Vec<u32> = aligned.iter().copied().chain(92_001..92_015).collect();
        let mut chunked = SchedulerState::new();
        let (r, _rx_chunked) = req("longer", longer, 8);
        chunked.enqueue(r, &tight);
        let step = chunked.step(&tight);
        assert_eq!(step.admitted[0].restored_tokens, 16);
        assert_eq!(
            chunked.running[0].computed,
            16 + 6,
            "the restore and a full budget"
        );
        let pass_ms = step.duration.as_secs_f64() * 1000.0;
        let expected = tight.timing.prefill_pass_ms(6, 6);
        assert!((pass_ms - expected).abs() < 1e-3, "{pass_ms} vs {expected}");
    }

    /// A queued request's work leaves out what the shared tier would restore,
    /// last block computed as at admission: a 16-token prompt the tier holds
    /// whole queues 4 tokens of work, and 16 with the tier off.
    #[test]
    fn a_queued_request_counts_no_work_for_what_the_tier_would_restore() {
        let params = EngineParams {
            block_size: 4,
            global_l3_blocks: 1024,
            ..Default::default()
        };
        // Tokens no other test uses: the tier is process-wide.
        let prompt: Vec<u32> = (95_001..95_017).collect();
        let mut source = SchedulerState::new();
        let (r, _rx_source) = req("queued-source", prompt.clone(), 8);
        source.enqueue(r, &params);
        let computing = source.step(&params);
        publish_to_global_l3(&params, &computing.inserted, computing.restored_tokens);
        let queued = |p: &EngineParams| {
            let mut st = SchedulerState::new();
            let (r, _rx) = req("queued", prompt.clone(), 8);
            st.enqueue(r, p);
            st.snapshot(p).num_waiting_uncached_tokens
        };
        assert_eq!(queued(&params), 4, "the last of the four blocks is work");
        let off = EngineParams {
            global_l3_blocks: 0,
            ..params.clone()
        };
        assert_eq!(queued(&off), 16);
    }

    /// A request preempted mid-prefill comes back counting no work for what
    /// the tier holds past its own computed blocks: it computed one block of
    /// a 40-token prompt, the tier holds the nine blocks after it, and the
    /// requeued request queues only the last block.
    #[test]
    fn a_requeued_request_counts_no_work_for_what_the_tier_would_restore() {
        let params = EngineParams {
            block_size: 4,
            global_l3_blocks: 1024,
            max_batched_tokens: 6,
            ..Default::default()
        };
        let prompt: Vec<u32> = (96_001..96_041).collect();
        let mut st = SchedulerState::new();
        let (r, _rx) = req("requeued", prompt.clone(), 8);
        st.enqueue(r, &params);
        st.step(&params);
        assert_eq!(st.running[0].computed, 6, "one block and part of the next");
        // The tier holds only the blocks after the engine's own, so the
        // requeue has to join its local hit and the tier's run.
        let keys = prompt_blocks(&prompt, 4).0;
        global_l3()
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(&keys[1..], params.global_l3_blocks);
        st.preempt_last(&params);
        assert_eq!(
            st.snapshot(&params).num_waiting_uncached_tokens,
            4,
            "one block its own, eight restorable, the last one work"
        );
    }

    /// The tier evicts the least recently written blocks down to its
    /// capacity. It writes a chain tail-first, so a chain's head is the last
    /// of it to go, and a look refreshes nothing.
    #[test]
    fn the_tier_evicts_the_least_recently_written_and_keeps_a_chains_head() {
        let mut tier = GlobalL3::default();
        tier.insert(&[1, 2, 3], 4);
        tier.insert(&[10, 11], 4);
        assert_eq!(
            tier.match_prefix(&[1, 2, 3]),
            2,
            "the chain's tail went first"
        );
        assert_eq!(tier.match_prefix(&[10, 11]), 2);
        tier.insert(&[20], 4);
        assert_eq!(tier.match_prefix(&[1, 2]), 1, "the looks left 2 the oldest");
        assert_eq!(tier.tick_of.len(), 4);
    }

    /// A live engine writes a pass's blocks to the tier when the pass's time
    /// has passed, not when the pass starts: while the half-second pass that
    /// computes a prompt runs, another engine would restore none of it.
    #[tokio::test]
    async fn a_live_pass_writes_the_tier_only_once_its_time_has_passed() {
        let params = EngineParams {
            timing: TimingModel::Polynomial {
                prefill: [500.0, 0.0, 0.0],
                decode: TimingModel::POLY_DECODE,
            },
            global_l3_blocks: 1024,
            ..Default::default()
        };
        // Tokens no other test uses: the tier is process-wide.
        let prompt: Vec<u32> = (94_001..94_065).collect();
        let computing = Engine::spawn(params.clone());
        let restoring = Engine::spawn(params);
        let mut rx = submit(&computing, "tier-pass-end", prompt.clone());
        // The actor takes the request and starts its pass in one poll, so once
        // its in-flight count shows the request the pass is running.
        let mut polls = 0;
        while computing.shared.in_flight.load(Ordering::Relaxed) == 0 {
            polls += 1;
            assert!(polls < 100_000, "the engine never took the request");
            tokio::task::yield_now().await;
        }
        assert_eq!(
            restoring.cached_tokens_for(&prompt).restored_tokens,
            0,
            "the pass is still running"
        );
        while let Some(event) = tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await
            .expect("events")
        {
            if matches!(event, GenEvent::Done { .. }) {
                break;
            }
        }
        assert_eq!(restoring.cached_tokens_for(&prompt).restored_tokens, 48);
        drop((computing, restoring));
    }

    /// With the tier on, the arrival oracle and the truth endpoint count what
    /// a worker would restore: an aligned prompt only the tier holds is
    /// served with its last block computed, under an oracle of the whole
    /// prompt.
    #[tokio::test]
    async fn the_oracle_and_the_truth_count_what_the_tier_would_restore() {
        let params = EngineParams {
            global_l3_blocks: 1024,
            ..Default::default()
        };
        // Tokens no other test uses: the tier is process-wide. The engine
        // that computes the prompt is no member of the fleet, so no worker
        // the oracle reads holds it: only the tier does.
        let prompt: Vec<u32> = (93_001..93_065).collect();
        let computing = Engine::spawn(params.clone());
        let mut rx = submit(&computing, "tier-oracle-computes", prompt.clone());
        while let Some(event) = tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await
            .expect("events")
        {
            if matches!(event, GenEvent::Done { .. }) {
                break;
            }
        }
        let restoring = Engine::spawn(params);
        let deadline = Instant::now() + Duration::from_secs(5);
        let truth = loop {
            let truth = restoring.cached_tokens_for(&prompt);
            if truth.restored_tokens > 0 || Instant::now() > deadline {
                break truth;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        };
        assert_eq!((truth.cached_tokens, truth.restored_tokens), (48, 48));
        let restored_before = global_l3_stats().1;
        let mut rx = submit(&restoring, "tier-oracle-restores", prompt);
        while let Some(event) = tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await
            .expect("events")
        {
            if matches!(event, GenEvent::Done { .. }) {
                break;
            }
        }
        // The record lands after the pass's tokens are sent.
        let deadline = Instant::now() + Duration::from_secs(5);
        let record = loop {
            let found = records_since(0, usize::MAX)
                .into_iter()
                .find(|r| r.request_id == "tier-oracle-restores");
            match found {
                Some(record) => break record,
                None if Instant::now() > deadline => panic!("no record of the restoring request"),
                None => tokio::time::sleep(Duration::from_millis(10)).await,
            }
        };
        assert_eq!((record.cached_tokens, record.restored_tokens), (48, 48));
        assert_eq!(record.oracle_tokens, 64, "the whole prompt is in the tier");
        // Other tests add to the process-wide count too, never take from it.
        assert!(global_l3_stats().1 >= restored_before + 48);
        drop((computing, restoring));
    }

    #[test]
    fn default_output_still_depends_on_transport_id() {
        let params = EngineParams::default();
        let mut state = SchedulerState::new();
        let (first, _) = output_for(&mut state, &params, "first", vec![1; 16], false);
        let (other_id, _) = output_for(&mut state, &params, "second", vec![1; 16], false);
        let (other_prompt, _) = output_for(&mut state, &params, "first", vec![2; 16], false);
        assert_ne!(first, other_id);
        assert_eq!(first, other_prompt);
    }

    #[test]
    fn abort_releases_prefill_and_decode_kv_without_clearing_the_cache() {
        for prefix_cache in [false, true] {
            for prompt_len in [4, 12] {
                let p = EngineParams {
                    block_size: 4,
                    max_batched_tokens: 5,
                    kv_capacity_tokens: 32,
                    prefix_cache,
                    ..EngineParams::default()
                };
                let mut st = SchedulerState::new();
                let (r, _rx) = req("cancelled", vec![7; prompt_len], 100);
                st.enqueue(r, &p);
                st.step(&p);
                assert_eq!(st.pool.allocated, 2, "a full block and a partial tail");
                let cached = st.pool.cached();

                let aborted = st.abort("cancelled", &p);
                assert_eq!(aborted.len(), 1, "the request exists");
                assert!(matches!(
                    aborted[0].1,
                    GenEvent::Done {
                        finish_reason: "abort",
                        ..
                    }
                ));
                assert!(st.is_idle());
                assert_eq!(st.snapshot(&p).num_used_tokens, 0);
                assert_eq!(st.pool.cached(), cached, "cached prefixes remain reusable");
                assert_eq!(st.pool.allocated, st.pool.free_lru.len() as u64);
                assert!(st.pool.fits(p.capacity_blocks(), p.capacity_blocks()));
                assert!(st.abort("cancelled", &p).is_empty());
            }
        }
    }

    #[test]
    fn a_block_two_running_sequences_share_counts_once_in_the_reported_usage() {
        let p = EngineParams {
            block_size: 4,
            kv_capacity_tokens: 64,
            prefix_cache: true,
            ..EngineParams::default()
        };
        let mut st = SchedulerState::new();
        // Two full blocks both prompts start with, then one full block of each one's own.
        let shared: Vec<u32> = (70_001..70_009).collect();
        let prompt = |own: u32| {
            shared
                .iter()
                .copied()
                .chain(own..own + 4)
                .collect::<Vec<u32>>()
        };
        let (a, _a) = req("a", prompt(71_001), 100);
        st.enqueue(a, &p);
        st.step(&p);
        let (b, _b) = req("b", prompt(72_001), 100);
        st.enqueue(b, &p);
        st.step(&p);
        assert_eq!(st.running.len(), 2);
        assert!(st.running.iter().all(|r| !r.prefilling()));

        // Each sequence's blocks past the shared two are its own, a partial tail included.
        let own_blocks: u32 = st.running.iter().map(|r| r.seq_len().div_ceil(4) - 2).sum();
        let lengths: u32 = st.running.iter().map(RunningReq::seq_len).sum();
        let snapshot = st.snapshot(&p);
        let used = u32::try_from(snapshot.num_used_tokens).expect("usage is not negative");
        assert_eq!(used, 4 * (2 + own_blocks), "the shared blocks count once");
        assert!(
            used < lengths,
            "{used} is below the summed lengths {lengths}"
        );
        assert_eq!(snapshot.token_usage, f64::from(used) / 64.0);
    }

    #[test]
    fn abort_preserves_usage_for_a_preempted_request() {
        let p = EngineParams::default();
        let mut st = SchedulerState::new();
        let (r, _rx) = req("preempted", vec![7; 64], 100);
        st.enqueue(r, &p);
        st.step(&p);
        st.preempt_last(&p);
        let aborted = st.abort("preempted", &p);
        assert_eq!(aborted.len(), 1, "the request is queued");
        assert!(matches!(
            aborted[0].1,
            GenEvent::Done {
                finish_reason: "abort",
                prompt_tokens: 64,
                completion_tokens: 1,
                ..
            }
        ));
        assert!(st.is_idle());
        assert_eq!(st.pool.allocated, st.pool.free_lru.len() as u64);
    }

    /// The `n` choices of one request share its id: an abort removes every
    /// entry carrying it, running or queued, each with its own completion,
    /// and leaves another request's entry alone.
    #[test]
    fn abort_removes_every_entry_with_the_request_id() {
        let p = EngineParams {
            block_size: 4,
            max_batched_tokens: 4,
            kv_capacity_tokens: 32,
            ..EngineParams::default()
        };
        let mut st = SchedulerState::new();
        let mut receivers = Vec::new();
        for choice in 0..2 {
            let (mut r, rx) = req("fanned", vec![7; 4], 100);
            r.choice = choice;
            st.enqueue(r, &p);
            receivers.push(rx);
        }
        let (other, _rx) = req("other", vec![9; 4], 100);
        st.enqueue(other, &p);
        st.step(&p);
        assert_eq!(
            (st.running.len(), st.waiting.len()),
            (1, 2),
            "the budget admits one prompt per pass"
        );

        let aborted = st.abort("fanned", &p);
        assert_eq!(aborted.len(), 2, "the running choice and the queued one");
        assert!(aborted.iter().all(|(_, event)| matches!(
            event,
            GenEvent::Done {
                finish_reason: "abort",
                ..
            }
        )));
        assert_eq!(st.in_flight(), 1, "the other request stays");
        assert!(st.abort("fanned", &p).is_empty());
        assert_eq!(st.abort("other", &p).len(), 1);
        assert!(st.is_idle());
        assert_eq!(st.pool.allocated, st.pool.free_lru.len() as u64);
    }

    /// An abort of an id the engine holds nothing of reads no entry, and the
    /// abort of a queued request reads none behind it, however long the queue.
    #[test]
    fn an_abort_reads_no_entry_it_does_not_need() {
        let p = EngineParams::default();
        let mut unknown = Vec::new();
        let mut oldest = Vec::new();
        for queued in [100_usize, 800, 6_400] {
            let mut st = SchedulerState::new();
            let mut receivers = Vec::new();
            for i in 0..queued {
                let (r, rx) = req(&format!("queued-{i}"), vec![7; 4], 1);
                st.enqueue(r, &p);
                receivers.push(rx);
            }
            ABORT_ENTRIES_READ.set(0);
            assert!(st.abort("never-queued", &p).is_empty());
            unknown.push(ABORT_ENTRIES_READ.get());
            ABORT_ENTRIES_READ.set(0);
            assert_eq!(st.abort("queued-0", &p).len(), 1);
            oldest.push(ABORT_ENTRIES_READ.get());
            assert_eq!(st.in_flight(), queued - 1, "the others stay queued");
        }
        assert_eq!(
            (unknown, oldest),
            (vec![0, 0, 0], vec![1, 1, 1]),
            "entries read by an abort of an unknown id and of the oldest queued one at 100, 800 and 6400 queued"
        );
    }

    /// The entries counted by request id are the entries in flight, through
    /// every way an entry comes and goes, and none is left at idle.
    #[test]
    fn the_entries_counted_by_id_are_the_entries_in_flight() {
        let p = EngineParams {
            block_size: 4,
            max_batched_tokens: 4,
            kv_capacity_tokens: 32,
            ..EngineParams::default()
        };
        let counted = |st: &SchedulerState| st.held_ids.values().sum::<usize>();
        let mut st = SchedulerState::new();
        let mut receivers = Vec::new();
        for (id, choices) in [("pair", 2), ("leaver", 1), ("runner", 1)] {
            for choice in 0..choices {
                let (mut r, rx) = req(id, vec![7; 4], 2);
                r.choice = choice;
                st.enqueue(r, &p);
                receivers.push((id, rx));
            }
        }
        assert_eq!((counted(&st), st.held_ids[&fnv_hash_str("pair")]), (4, 2));
        // Admission moves an entry between the lists and a reset moves what
        // runs back into the queue: the count stays.
        st.step(&p);
        st.reset();
        st.step(&p);
        assert_eq!(counted(&st), st.in_flight());
        // A request whose client left goes with the next pass.
        receivers.retain(|(id, _)| *id != "leaver");
        st.step(&p);
        assert!(!st.held_ids.contains_key(&fnv_hash_str("leaver")));
        assert_eq!(counted(&st), st.in_flight());
        // An abort takes the entries of its id alone.
        let aborted = st.abort("pair", &p);
        assert_eq!(
            aborted.len(),
            1,
            "the one choice of the pair still in flight"
        );
        assert!(!st.held_ids.contains_key(&fnv_hash_str("pair")));
        assert_eq!(counted(&st), st.in_flight());
        // What is left runs to its end.
        for _ in 0..64 {
            st.step(&p);
            assert_eq!(counted(&st), st.in_flight());
        }
        assert!(st.is_idle());
        assert!(st.held_ids.is_empty(), "nothing is counted at idle");
    }

    /// Two ids of one hash share a count: the abort of one of them takes its
    /// own entries and leaves the other counted.
    #[test]
    fn an_abort_leaves_another_id_of_its_hash_counted() {
        let p = EngineParams::default();
        let mut st = SchedulerState::new();
        let (r, _rx) = req("held", vec![7; 4], 1);
        st.enqueue(r, &p);
        // As if a second id of the same hash were queued beside it.
        let key = fnv_hash_str("held");
        st.held_ids.insert(key, 2);
        assert_eq!(st.abort("held", &p).len(), 1);
        assert_eq!(
            st.held_ids.get(&key),
            Some(&1),
            "the other id stays counted"
        );
    }

    /// The choices of one id leave the queue wherever they stand: each entry
    /// is read once, none behind the last of the id, and the others keep
    /// their order.
    #[test]
    fn an_abort_reads_each_queued_entry_once_up_to_the_last_of_its_id() {
        let p = EngineParams::default();
        let mut st = SchedulerState::new();
        let mut receivers = Vec::new();
        for id in ["a", "a", "b", "a", "c"] {
            let (r, rx) = req(id, vec![7; 4], 1);
            st.enqueue(r, &p);
            receivers.push(rx);
        }
        ABORT_ENTRIES_READ.set(0);
        assert_eq!(st.abort("a", &p).len(), 3);
        assert_eq!(
            ABORT_ENTRIES_READ.get(),
            4,
            "a, a, b and a: the tail is not read"
        );
        let left: Vec<&str> = st
            .waiting
            .iter()
            .map(|w| w.req.request_id.as_str())
            .collect();
        assert_eq!(left, ["b", "c"], "the others keep their order");
    }

    /// Every output starts with the configured prefix; the synthetic ids
    /// follow it.
    #[test]
    fn the_output_starts_with_the_configured_prefix() {
        let p = EngineParams {
            output_prefix: vec![200_005, 17_196, 200_008],
            ..EngineParams::default()
        };
        let mut st = SchedulerState::new();
        let (r, mut rx) = req("shaped", vec![7; 4], 5);
        st.enqueue(r, &p);
        let mut tokens = Vec::new();
        for _ in 0..100_000 {
            let step = st.step(&p);
            for (tx, ev) in step.sends {
                let _ = tx.send(ev);
            }
            while let Ok(ev) = rx.try_recv() {
                if let GenEvent::Token { token_id, .. } = ev {
                    tokens.push(token_id);
                }
            }
            if tokens.len() == 5 {
                break;
            }
        }
        assert_eq!(&tokens[..3], &[200_005, 17_196, 200_008], "{tokens:?}");
        assert!(
            tokens[3..].iter().all(|id| (100..30_100).contains(id)),
            "the synthetic ids follow the prefix: {tokens:?}"
        );
    }

    /// Under a table the engine sends, for each id it draws, the id the
    /// table holds: an id that decodes stays, one that does not gives way to
    /// one that does. With no table the ids are the ids drawn.
    #[test]
    fn the_output_is_drawn_from_the_ids_that_decode() {
        let output = |p: &EngineParams| {
            let mut st = SchedulerState::new();
            let (r, mut rx) = req("drawn", vec![7; 4], 64);
            st.enqueue(r, p);
            let mut tokens = Vec::new();
            for _ in 0..100_000 {
                let step = st.step(p);
                for (tx, ev) in step.sends {
                    let _ = tx.send(ev);
                }
                while let Ok(ev) = rx.try_recv() {
                    if let GenEvent::Token { token_id, .. } = ev {
                        tokens.push(token_id);
                    }
                }
                if tokens.len() == 64 {
                    break;
                }
            }
            tokens
        };
        let drawn = output(&EngineParams::default());
        assert_eq!(drawn.len(), 64);
        assert!(
            drawn.iter().any(|id| !(100..5_104).contains(id)),
            "the draw leaves a small vocabulary: {drawn:?}"
        );

        // A vocabulary of 5,104 ids whose id 4,000 is a special token.
        let decodes = |id: u32| id < 5_104 && id != 4_000;
        let table = output_table(decodes).expect("a table");
        assert_eq!(table.len(), 30_000);
        assert!(table.iter().all(|&id| decodes(id)));
        for id in (100..5_104).filter(|&id| decodes(id)) {
            assert_eq!(table[id as usize - 100], id, "an id that decodes stays");
        }
        let sent = output(&EngineParams {
            output_table: Some(table),
            ..EngineParams::default()
        });
        assert_eq!(sent.len(), 64);
        assert!(sent.iter().all(|&id| decodes(id)), "{sent:?}");
        for (drawn, sent) in drawn.iter().zip(&sent) {
            assert!(!decodes(*drawn) || drawn == sent, "{drawn} became {sent}");
        }

        assert!(output_table(|_| true).is_none(), "every id decodes");
        assert!(output_table(|_| false).is_none(), "no id decodes");
    }

    /// Run passes until the given request emits its first Token, returning the
    /// accumulated simulated time (TTFT) and pass count.
    fn run_to_first_token(
        st: &mut SchedulerState,
        p: &EngineParams,
        rx: &mut mpsc::UnboundedReceiver<GenEvent>,
    ) -> (Duration, u32) {
        let mut total = Duration::ZERO;
        for n in 1..100_000 {
            let step = st.step(p);
            total += step.duration;
            for (tx, ev) in step.sends {
                let _ = tx.send(ev);
            }
            if let Ok(GenEvent::Token { .. }) = rx.try_recv() {
                return (total, n);
            }
        }
        panic!("no token produced");
    }

    fn stored_events(batch: &common::KvEventBatch) -> Vec<&common::KvBlocksStored> {
        batch
            .events
            .iter()
            .filter_map(|e| match &e.data {
                Some(common::kv_cache_event::Data::Stored(s)) => Some(s),
                _ => None,
            })
            .collect()
    }

    fn has_removed(batch: &common::KvEventBatch) -> bool {
        batch
            .events
            .iter()
            .any(|e| matches!(e.data, Some(common::kv_cache_event::Data::Removed(_))))
    }

    #[test]
    fn reset_clears_cache_and_publishes_cleared() {
        let p = EngineParams::default();
        let mut st = SchedulerState::new();
        let (r, rx) = req("a", vec![3; 64], 2);
        st.enqueue(r, &p);
        let step = st.step(&p);
        assert_eq!(
            step.inserted.len(),
            4,
            "64 tokens store four 16-token blocks"
        );
        assert!(!step.cleared);
        assert_ne!(st.pool.cached(), 0);

        st.reset();
        assert!(!st.is_idle(), "a pending reset keeps the actor stepping");
        let step = st.step(&p);
        assert!(step.cleared, "the reset pass reports the clear");
        assert!(
            step.batch.as_ref().is_some_and(|b| b
                .events
                .iter()
                .any(|e| matches!(e.data, Some(common::kv_cache_event::Data::Cleared(_))))),
            "the reset publishes AllBlocksCleared to subscribers"
        );
        assert!(
            step.batch.as_ref().is_some_and(|b| matches!(
                b.events[0].data,
                Some(common::kv_cache_event::Data::Cleared(_))
            )),
            "the clear precedes the recompute's stored events"
        );
        drop(rx);
    }

    #[test]
    fn admitted_records_carry_cached_and_oracle_tokens() {
        let p = EngineParams::default();
        let mut st = SchedulerState::new();
        let (r1, rx1) = req("first", vec![9; 64], 1);
        st.enqueue_hashed(r1, &p, 48);
        let step = st.step(&p);
        assert_eq!(step.admitted.len(), 1);
        assert_eq!(step.admitted[0].prompt_tokens, 64);
        assert_eq!(
            step.admitted[0].cached_tokens, 0,
            "a cold cache serves nothing"
        );
        assert_eq!(
            step.admitted[0].oracle_tokens, 48,
            "the oracle is what the fleet could have served"
        );

        // The same prompt again: every block is cached, and the last one is
        // recomputed anyway (vLLM's rule), so 48 of 64 tokens are served.
        let (r2, rx2) = req("second", vec![9; 64], 1);
        st.enqueue_hashed(r2, &p, 0);
        let step = st.step(&p);
        let admitted = step
            .admitted
            .iter()
            .find(|a| a.request_id == "second")
            .expect("second request admitted");
        assert_eq!(admitted.cached_tokens, 48);
        assert_eq!(
            admitted.oracle_tokens, 48,
            "the oracle is never below what the worker actually served"
        );
        drop((rx1, rx2));
    }

    #[test]
    fn a_queued_request_whose_client_left_leaves_the_queue_at_the_next_pass_without_a_prefill() {
        let p = EngineParams {
            max_running: 1,
            ..Default::default()
        };
        let mut st = SchedulerState::new();
        let (first, rx_first) = req("first", vec![1; 64], 8);
        st.enqueue(first, &p);
        let second_prompt = vec![2; 64];
        let (second, rx_second) = req("second", second_prompt.clone(), 2);
        st.enqueue(second, &p);
        // One slot: the first request runs, the second waits behind it.
        let step = st.step(&p);
        assert_eq!(step.admitted.len(), 1);
        assert_eq!(step.snapshot.num_waiting_reqs, 1);
        // The waiting request's client goes away while it is queued.
        drop(rx_second);

        // The cold-shape hook reads the queue before the pass: a prompt whose
        // client has gone buys no hold and moves no high-water mark.
        assert_eq!(
            st.cold_shape_hold(10),
            None,
            "a queued request whose client left buys no cold-shape hold"
        );
        assert_eq!(st.longest_run, 0);

        // The next pass drops it while the slot is still taken: the load
        // report no longer counts it, and nothing of it is admitted.
        let step = st.step(&p);
        assert!(
            step.admitted.is_empty(),
            "the pass admitted {:?}",
            step.admitted
                .iter()
                .map(|a| &a.request_id)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            step.snapshot.num_running_reqs, 1,
            "the first request still runs"
        );
        assert_eq!(
            step.snapshot.num_waiting_reqs, 0,
            "a queued request whose client left no longer counts as waiting"
        );
        assert_eq!(st.in_flight(), 1);

        let mut admitted_later = Vec::new();
        for _ in 0..16 {
            let step = st.step(&p);
            admitted_later.extend(step.admitted.into_iter().map(|a| a.request_id));
            if st.is_idle() {
                break;
            }
        }
        assert!(
            st.is_idle(),
            "the engine drains once the first request finishes"
        );
        assert!(
            admitted_later.is_empty(),
            "a queued request whose client left is never admitted: {admitted_later:?}"
        );
        let (keys, _) = prompt_blocks(&second_prompt, p.block_size as usize);
        assert_eq!(
            st.pool.match_prefix(&keys, &p),
            0,
            "nothing of the dropped request's prompt was computed"
        );
        drop(rx_first);
    }

    #[test]
    fn block_keys_are_deterministic_and_prefix_stable() {
        let a = Engine::block_keys(&[1, 2, 3, 4, 5, 6, 7, 8], 4);
        let b = Engine::block_keys(&[1, 2, 3, 4, 9, 9, 9, 9], 4);
        assert_eq!(a.len(), 2);
        assert_eq!(a[0], b[0], "a shared first block hashes the same");
        assert_ne!(a[1], b[1], "a different second block hashes differently");
        assert_eq!(a, Engine::block_keys(&[1, 2, 3, 4, 5, 6, 7, 8], 4));
    }

    #[test]
    fn ttft_scales_with_uncached_prompt_length() {
        let p = EngineParams {
            prefix_cache: false,
            ..Default::default()
        };
        let mut s1 = SchedulerState::new();
        let (r1, mut rx1) = req("a", vec![7; 64], 4);
        s1.enqueue(r1, &p);
        let (short, _) = run_to_first_token(&mut s1, &p, &mut rx1);

        let mut s2 = SchedulerState::new();
        let (r2, mut rx2) = req("b", vec![7; 8192], 4);
        s2.enqueue(r2, &p);
        let (long, _) = run_to_first_token(&mut s2, &p, &mut rx2);

        assert!(
            long > short * 5,
            "TTFT should grow with prompt size: short={short:?} long={long:?}"
        );
    }

    #[test]
    fn pass_time_follows_the_polynomials() {
        let p = EngineParams::default();
        let mut st = SchedulerState::new();
        let (r, rx) = req("a", vec![7; 1024], 4);
        st.enqueue(r, &p);
        // One pass prefills 1024 uncached tokens: 16.50 + 15.55 + 0.44 ms.
        let prefill = st.step(&p).duration.as_secs_f64() * 1000.0;
        assert!((prefill - 32.49).abs() < 0.1, "prefill pass {prefill} ms");
        // A lone decoder at ~0 utilisation: 5.74 ms plus a sliver of 54u.
        let decode = st.step(&p).duration.as_secs_f64() * 1000.0;
        assert!((decode - 5.85).abs() < 0.1, "decode pass {decode} ms");
        drop(rx);
    }

    #[test]
    fn itl_grows_with_batch_size() {
        let p = EngineParams {
            timing: TimingModel::linear(),
            prefix_cache: false,
            ..Default::default()
        };

        let decode_step_duration = |n: usize| -> Duration {
            let mut st = SchedulerState::new();
            // Keep receivers alive: a dropped receiver looks like a disconnected
            // client and the engine would abort the request.
            let mut rxs = Vec::new();
            for i in 0..n {
                let (r, rx) = req(&format!("r{i}"), vec![1, 2, 3, 4], 8);
                st.enqueue(r, &p);
                rxs.push(rx);
            }
            st.step(&p); // admit + prefill + first tokens
            let duration = st.step(&p).duration; // a pure decode pass
            drop(rxs);
            duration
        };

        let one = decode_step_duration(1);
        let many = decode_step_duration(64);
        assert!(
            many > one,
            "decode pass should be slower with a bigger batch: one={one:?} many={many:?}"
        );
    }

    #[test]
    fn a_calibrated_decode_reference_keeps_step_time_when_the_pool_shrinks() {
        // The same 2048-token decoder: against a 4096-token pool the step
        // reads u = 0.5; with the pool cut to 2560 tokens but the decode
        // calibrated at 4096, the step must cost the same as before (the
        // pool changed room, not the engine's speed); without the reference
        // the smaller pool would read u = 0.8 and decode slower.
        let full = EngineParams {
            kv_capacity_tokens: 4096,
            block_size: 16,
            ..Default::default()
        };
        let small_pinned = EngineParams {
            kv_capacity_tokens: 2560,
            decode_reference_tokens: Some(4096),
            ..full.clone()
        };
        let small_unpinned = EngineParams {
            decode_reference_tokens: None,
            ..small_pinned.clone()
        };
        let step_time = |p: &EngineParams| {
            let mut st = SchedulerState::new();
            let (r, _rx) = req("big", vec![1; 2048], 8);
            st.enqueue(r, p);
            st.step(p);
            st.step(p).duration
        };
        assert_eq!(step_time(&full), step_time(&small_pinned));
        assert!(step_time(&small_unpinned) > step_time(&full));
    }

    #[test]
    fn decode_slows_with_kv_utilisation() {
        // Polynomial decode depends on the decoding requests' context over
        // capacity, not on the batch width.
        let p = EngineParams {
            kv_capacity_tokens: 4096,
            block_size: 16,
            ..Default::default()
        };
        let mut st = SchedulerState::new();
        let (r, rx) = req("big", vec![1; 2048], 8);
        st.enqueue(r, &p);
        st.step(&p);
        let busy = st.step(&p).duration;
        let mut st2 = SchedulerState::new();
        let (r2, rx2) = req("small", vec![1; 16], 8);
        st2.enqueue(r2, &p);
        st2.step(&p);
        let light = st2.step(&p).duration;
        assert!(
            busy > light,
            "u=0.5 should decode slower than u~0: {busy:?} vs {light:?}"
        );
        drop((rx, rx2));
    }

    #[test]
    fn shared_prefix_yields_cached_tokens() {
        let p = EngineParams {
            block_size: 4,
            ..Default::default()
        };
        let mut st = SchedulerState::new();

        // First request stores its prompt blocks.
        let prompt: Vec<u32> = (0..16).collect(); // 4 full blocks of 4
        let (r1, mut rx1) = req("first", prompt.clone(), 2);
        st.enqueue(r1, &p);
        for _ in 0..50 {
            let step = st.step(&p);
            for (tx, ev) in step.sends {
                let _ = tx.send(ev);
            }
        }

        // Second request shares the whole prompt: every block is cached, the
        // last one is recomputed anyway, so 12 of 16 tokens come from cache.
        let (r2, mut rx2) = req("second", prompt, 2);
        st.enqueue(r2, &p);
        st.step(&p); // admission computes the cache hit
        let _ = &mut rx1;

        let mut saw_cached = false;
        for _ in 0..50 {
            let step = st.step(&p);
            for (tx, ev) in step.sends {
                let _ = tx.send(ev);
            }
            while let Ok(ev) = rx2.try_recv() {
                if let GenEvent::Token { cached_tokens, .. } = ev {
                    assert_eq!(
                        cached_tokens, 12,
                        "all but the last block served from cache"
                    );
                    saw_cached = true;
                }
            }
        }
        assert!(saw_cached, "second request should report cached tokens");
    }

    #[test]
    fn saturation_produces_queued_token_work() {
        let p = EngineParams {
            max_running: 1,
            prefix_cache: false,
            ..Default::default()
        };
        let mut st = SchedulerState::new();
        let mut rxs = Vec::new(); // keep receivers alive (see itl test)
        for i in 0..3 {
            let (r, rx) = req(&format!("r{i}"), vec![5; 100], 32);
            st.enqueue(r, &p);
            rxs.push(rx);
        }
        let step = st.step(&p); // admit only 1; 2 remain queued
        assert_eq!(step.snapshot.num_running_reqs, 1);
        assert_eq!(step.snapshot.num_waiting_reqs, 2);
        assert_eq!(step.snapshot.num_waiting_uncached_tokens, 200);
        drop(rxs);
    }

    #[test]
    fn token_budget_chunks_prefill_across_passes() {
        let p = EngineParams {
            max_batched_tokens: 1000,
            prefix_cache: false,
            ..Default::default()
        };
        let mut st = SchedulerState::new();
        let (r, mut rx) = req("long", vec![7; 2500], 1);
        st.enqueue(r, &p);
        let (_, passes) = run_to_first_token(&mut st, &p, &mut rx);
        assert_eq!(
            passes, 3,
            "2500 tokens at a 1000-token budget take three passes"
        );
    }

    #[test]
    fn calibration_file_is_read_in_either_spelling() {
        let v: serde_json::Value = serde_json::from_str(
            r#"{"prefill_ms": {"a": 20.0, "b": 0.01, "c": 1e-7}, "decode_ms": {"d": 7.0, "e": 40.0, "f": -10.0},
                "kv_capacity_blocks": 6144, "block_size": 64, "request_overhead_ms": 12.5, "engine": "vllm"}"#,
        )
        .unwrap();
        let c = Calibration::from_value(&v).unwrap();
        assert_eq!(c.prefill, [20.0, 0.01, 1e-7]);
        assert_eq!(c.decode, [7.0, 40.0, -10.0]);
        assert_eq!(c.kv_capacity_tokens, Some(6144 * 64));
        assert_eq!(c.block_size, Some(64));
        assert_eq!(c.request_overhead_ms, 12.5);
        assert_eq!(
            TimingModel::fitted(&c),
            TimingModel::Polynomial {
                prefill: [20.0, 0.01, 1e-7],
                decode: [7.0, 40.0, -10.0]
            }
        );

        let arrays: serde_json::Value = serde_json::from_str(
            r#"{"prefill": [16.5, 0.015, 4e-7], "decode": [5.7, 54.0, -25.7], "kv_capacity_tokens": 393216}"#,
        )
        .unwrap();
        let c = Calibration::from_value(&arrays).unwrap();
        assert_eq!(c.kv_capacity_tokens, Some(393_216));
        assert_eq!(c.block_size, None);
        assert_eq!(c.request_overhead_ms, 0.0);

        let bad: serde_json::Value = serde_json::from_str(r#"{"decode": [1, 2, 3]}"#).unwrap();
        assert!(Calibration::from_value(&bad)
            .unwrap_err()
            .contains("prefill"));
    }

    #[test]
    fn calibrated_prefill_uses_the_table_for_one_request_and_the_pass_form_for_a_batch() {
        let model = TimingModel::Calibrated {
            table: vec![
                (1.0, 24.0),
                (128.0, 37.0),
                (512.0, 82.0),
                (1024.0, 75.0),
                (4096.0, 98.0),
                (8192.0, 106.0),
                (16384.0, 211.0),
            ],
            pass_intercept_ms: 35.0,
            pass_ms_per_token: 0.0095,
            decode: TimingModel::POLY_DECODE,
        };
        let close = |a: f64, b: f64| (a - b).abs() < 0.5;
        // A lone request: its interpolated table value, whatever the pass form says.
        assert!(close(model.prefill_pass_ms(1024, 1024), 75.0));
        assert!(
            close(model.prefill_pass_ms(768, 768), 78.5),
            "{}",
            model.prefill_pass_ms(768, 768)
        );
        assert!(
            close(model.prefill_pass_ms(64, 64), 30.45),
            "{}",
            model.prefill_pass_ms(64, 64)
        );
        // Batched: four 1024-token prompts take the pass form once it exceeds the plateau.
        assert!(close(
            model.prefill_pass_ms(4096, 1024),
            75.0_f64.max(35.0 + 0.0095 * 4096.0)
        ));
        assert!(close(
            model.prefill_pass_ms(16384, 1024),
            35.0 + 0.0095 * 16384.0
        ));
        // One 16k request: its own table point wins over the pass form.
        assert!(close(model.prefill_pass_ms(16384, 16384), 211.0));
        // Beyond the table: the last slope.
        let slope = (211.0 - 106.0) / (16384.0 - 8192.0);
        assert!(close(
            model.prefill_pass_ms(20000, 20000),
            211.0 + slope * (20000.0 - 16384.0)
        ));
        assert!(close(model.prefill_ms(0), 0.0));
    }

    #[test]
    fn calibration_table_and_pass_form_are_read() {
        let v: serde_json::Value = serde_json::from_str(
            r#"{"prefill_points_ms": {"1": {"median_ms": 23.84, "min_ms": 23.27}, "1024": {"median_ms": 74.94}, "128": {"median_ms": 37.33}},
                "prefill_pass_ms": {"intercept_ms": 38.3, "ms_per_token": 0.0102},
                "decode_fit_vs_utilisation_ms": {"d_ms": 3.76, "e_ms_per_u": 15.24, "f_ms_per_u2": -2.87},
                "kv_capacity_tokens": 676128}"#,
        )
        .unwrap();
        let c = Calibration::from_value(&v).unwrap();
        assert_eq!(
            c.prefill_table.as_deref(),
            Some(&[(1.0, 23.84), (128.0, 37.33), (1024.0, 74.94)][..]),
            "sorted by tokens"
        );
        assert_eq!(c.prefill_pass, Some((38.3, 0.0102)));
        assert!(matches!(
            TimingModel::fitted(&c),
            TimingModel::Calibrated { pass_intercept_ms, .. } if (pass_intercept_ms - 38.3).abs() < 1e-9
        ));
        let canonical: serde_json::Value = serde_json::from_str(
            r#"{"prefill_table_ms": [[1, 24], [4096, 98]], "decode_ms": [3.76, 15.24, -2.87]}"#,
        )
        .unwrap();
        let c = Calibration::from_value(&canonical).unwrap();
        assert_eq!(
            c.prefill_table.as_deref(),
            Some(&[(1.0, 24.0), (4096.0, 98.0)][..])
        );
        assert_eq!(
            c.prefill, [0.0; 3],
            "a table alone is a complete prefill model"
        );
        assert!(matches!(
            TimingModel::fitted(&c),
            TimingModel::Calibrated { .. }
        ));
    }

    /// The resident figure counts each running sequence, its prompt plus
    /// its output so far, a prefix two requests share once for each, and
    /// nothing once the requests are done.
    #[test]
    fn resident_tokens_count_each_running_sequence() {
        let p = EngineParams::default();
        let mut st = SchedulerState::new();
        assert_eq!(st.snapshot(&p).num_resident_tokens, Some(0), "an idle rank");
        let (first, mut first_rx) = req("resident-1", vec![7; 48], 6);
        let (second, mut second_rx) = req("resident-2", vec![7; 48], 6);
        st.enqueue(first, &p);
        st.enqueue(second, &p);
        let mut tokens = [0i64; 2];
        let mut done = [false; 2];
        let mut counted = false;
        for _ in 0..400 {
            for (tx, event) in st.step(&p).sends {
                tx.send(event).expect("the receiver is alive");
            }
            for (which, rx) in [&mut first_rx, &mut second_rx].into_iter().enumerate() {
                while let Ok(event) = rx.try_recv() {
                    match event {
                        GenEvent::Token { .. } => tokens[which] += 1,
                        GenEvent::Done { .. } => done[which] = true,
                    }
                }
            }
            if done == [true; 2] {
                break;
            }
            // Both sequences past their prefill and neither done: each
            // holds its whole prompt and what it generated.
            if done == [false; 2] && tokens.iter().all(|sent| *sent > 0) {
                assert_eq!(
                    st.snapshot(&p).num_resident_tokens,
                    Some(2 * 48 + tokens[0] + tokens[1]),
                    "tokens so far: {tokens:?}"
                );
                counted = true;
            }
        }
        assert!(counted, "both requests ran together past their prefill");
        assert_eq!(done, [true; 2], "both requests finished");
        assert_eq!(st.snapshot(&p).num_resident_tokens, Some(0), "nothing runs");
    }

    #[test]
    fn vllm_like_loads_report_what_the_vllm_servicer_reports() {
        let full = LoadSnapshot {
            num_running_reqs: 30,
            num_waiting_reqs: 2,
            num_waiting_uncached_tokens: 20_000,
            num_used_tokens: 400_000,
            max_total_num_tokens: 676_128,
            max_running_requests: 128,
            token_usage: 0.59,
            gen_throughput: 3_000.0,
            prefill_throughput: Some(20_000.0),
            cache_hit_rate: 0.4,
            num_cached_blocks: 42_000,
            num_preemptions: 0,
            num_kv_batches: 10,
            num_resident_tokens: Some(90_000),
        };
        assert_eq!(full.as_reported_by(LoadsLike::Mock), full);
        let v = full.as_reported_by(LoadsLike::Vllm);
        assert_eq!((v.num_running_reqs, v.num_waiting_reqs), (30, 2));
        assert_eq!(
            (v.max_total_num_tokens, v.max_running_requests),
            (676_128, 128)
        );
        assert_eq!(v.token_usage, 0.59);
        assert_eq!(
            (v.num_waiting_uncached_tokens, v.num_used_tokens),
            (20_000, 400_000),
            "the queued token-work and the used-token count"
        );
        assert_eq!((v.gen_throughput, v.cache_hit_rate), (3_000.0, 0.4));
        assert_eq!(
            v.prefill_throughput,
            Some(20_000.0),
            "the measured prefill capacity is reported on every shape"
        );
        assert_eq!("vllm".parse::<LoadsLike>(), Ok(LoadsLike::Vllm));
        assert!("other".parse::<LoadsLike>().is_err());
    }

    #[test]
    fn calibrated_model_reproduces_a_measured_batched_sweep() {
        // A hardware calibration: the table of single-request medians and the
        // pass form fitted to its batched sweep.
        let model = TimingModel::Calibrated {
            table: vec![
                (1.0, 23.84),
                (128.0, 37.33),
                (256.0, 48.16),
                (512.0, 81.72),
                (1024.0, 74.94),
                (2048.0, 76.98),
                (3072.0, 76.44),
                (4096.0, 98.39),
                (6144.0, 103.1),
                (8192.0, 105.73),
                (12288.0, 157.74),
                (16384.0, 211.04),
            ],
            pass_intercept_ms: 36.12,
            pass_ms_per_token: 0.01028,
            decode: [3.7646, 15.2448, -2.8663],
        };
        let within = |value: f64, lo: f64, hi: f64| (lo..=hi).contains(&value);
        // Measured: 4x1024 in 79.6-80.8 ms, 8x1024 in 114.8-121.8 ms, 16x1024 in 200-210 ms.
        assert!(within(model.prefill_pass_ms(4096, 1024), 74.0, 86.0));
        assert!(within(model.prefill_pass_ms(8192, 1024), 110.0, 126.0));
        assert!(within(model.prefill_pass_ms(16384, 1024), 195.0, 215.0));
        // The single-request plateau: 512-3072 tokens cost 75-82 ms alone.
        assert!(within(model.prefill_pass_ms(2048, 2048), 74.0, 82.0));
        // 8x4096 is two passes of 16384 on a 16384-token budget: 409 ms by the
        // pass form against ~335 ms measured; the second pass is cheaper on the
        // hardware than the form says (recorded, not matched).
        assert!(within(
            2.0 * model.prefill_pass_ms(16384, 4096),
            390.0,
            430.0
        ));
    }

    #[test]
    fn calibration_reads_the_gpu_harness_layout() {
        // A calibration file as the GPU harness writes it, abridged.
        let harness: serde_json::Value = serde_json::from_str(
            r#"{"target": "127.0.0.1:20061", "kv_capacity_tokens": 676128,
                "prefill_points_ms": {"1": {"median_ms": 23.84}},
                "prefill_fit_ms": {"a_ms": 35.24, "b_ms_per_token": 0.005654, "c_ms_per_token2": 2.076e-07,
                                   "fixed_overhead_ms": 23.84, "residual_ms": [-22.48]},
                "decode_fit_vs_utilisation_ms": {"d_ms": 3.7645, "e_ms_per_u": 15.2448, "f_ms_per_u2": -2.8663,
                                                 "u": "KV tokens in use / capacity (computed)"},
                "decode_fit_vs_batch_ms": {"d_ms": 3.8, "e_ms_per_seq": 0.028, "f_ms_per_seq2": 1.3e-05}}"#,
        )
        .unwrap();
        let c = Calibration::from_value(&harness).unwrap();
        assert_eq!(c.prefill, [35.24, 0.005654, 2.076e-07]);
        assert_eq!(c.decode, [3.7645, 15.2448, -2.8663]);
        assert_eq!(c.kv_capacity_tokens, Some(676_128));
        assert_eq!(c.block_size, None);
        assert_eq!(
            c.request_overhead_ms, 0.0,
            "the one-token TTFT is in the prefill intercept already"
        );
    }

    #[tokio::test]
    async fn request_overhead_delays_the_stream_without_stretching_it() {
        let quick = Engine::spawn(EngineParams::default());
        let slow = Engine::spawn(EngineParams {
            request_overhead_ms: 300.0,
            ..Default::default()
        });
        async fn first_and_second(engine: &Engine) -> (Duration, Duration) {
            let (r, mut rx) = req("a", vec![1; 32], 3);
            let t0 = Instant::now();
            engine.submit(r);
            let mut times = Vec::new();
            while times.len() < 2 {
                let ev = tokio::time::timeout(Duration::from_secs(5), rx.recv())
                    .await
                    .expect("events")
                    .expect("open");
                if matches!(ev, GenEvent::Token { .. }) {
                    times.push(t0.elapsed());
                }
            }
            (times[0], times[1] - times[0])
        }
        let (ttft_quick, itl_quick) = first_and_second(&quick).await;
        let (ttft_slow, itl_slow) = first_and_second(&slow).await;
        assert!(
            ttft_slow >= ttft_quick + Duration::from_millis(250),
            "the overhead adds to TTFT: {ttft_quick:?} vs {ttft_slow:?}"
        );
        assert!(
            itl_slow < itl_quick + Duration::from_millis(50),
            "and not to the inter-token gap: {itl_quick:?} vs {itl_slow:?}"
        );
    }

    #[test]
    fn batches_are_stamped_with_their_creation_time() {
        let p = EngineParams::default();
        let mut st = SchedulerState::new();
        let (r, _rx) = req("x", vec![1; 32], 1);
        st.enqueue(r, &p);
        let batch = st.step(&p).batch.expect("a batch");
        let age = unix_seconds() - batch.timestamp;
        assert!(
            (0.0..5.0).contains(&age),
            "fresh wall-clock stamp: {age} s old"
        );
    }

    /// The engine's hit over its groups, block 4: cells of the sliding-window
    /// and Mamba rules the gateway's view mirrors, read right to left.
    #[test]
    fn the_hit_is_the_fixed_point_over_the_groups() {
        let groups = vec![
            KvCacheGroup::full_attention(),
            KvCacheGroup {
                kind: "sliding_window".to_string(),
                sliding_window: 8,
            },
            KvCacheGroup {
                kind: "mamba".to_string(),
                sliding_window: 0,
            },
        ];
        let keys: Vec<u64> = (0..10).collect();
        // (window blocks, state blocks, main hit) -> hit
        type Cell<'a> = (&'a [u64], &'a [u64], usize, usize, &'a str);
        let cells: [Cell; 8] = [
            (
                &[8, 9],
                &[9],
                10,
                10,
                "the tail and the state end at the depth",
            ),
            (
                &[8, 9],
                &[9],
                9,
                0,
                "a depth below the tail: no tail at or below it, no state",
            ),
            (
                &[4, 5],
                &[5],
                10,
                6,
                "the rightmost tail below the depth, the state there",
            ),
            (
                &[4, 5],
                &[9],
                10,
                0,
                "the state at 9 is out of reach once the window says 6",
            ),
            (
                &[0, 1, 2],
                &[2],
                10,
                3,
                "a leading run, the state at its end",
            ),
            (&[0], &[0], 10, 1, "one leading block"),
            (&[9], &[9], 10, 0, "one block is no tail and not leading"),
            (&[], &[], 10, 0, "nothing kept by the sparse groups"),
        ];
        for (window, state, main, want, note) in cells {
            let mask = |key: u64| {
                1u8 | u8::from(window.contains(&key)) << 1 | u8::from(state.contains(&key)) << 2
            };
            assert_eq!(
                hit_over_groups(main, &keys, &groups, 4, mask),
                want,
                "{note}"
            );
        }
        let plain = vec![KvCacheGroup::full_attention()];
        assert_eq!(hit_over_groups(7, &keys, &plain, 4, |_| 1), 7);
        assert_eq!(hit_over_groups(12, &keys, &plain, 4, |_| 1), 10);
    }

    /// An engine whose only group is a sliding window (no main-attention
    /// group): the hit is the window rule from the prompt's end, whatever
    /// leading run the caller measured; a window of 13 tokens at block 4
    /// needs three kept blocks ending at the hit, else the leading run of
    /// kept blocks from the first.
    #[test]
    fn a_window_only_engines_hit_is_the_window_rule_from_the_prompts_end() {
        let keys: Vec<u64> = (0..10).collect();
        let window_only = vec![KvCacheGroup {
            kind: "sliding_window".to_string(),
            sliding_window: 13,
        }];
        let cells: &[(&[u64], usize, &str)] = &[
            (&[7, 8, 9], 10, "the tail kept: the whole prompt"),
            (&[6, 7, 8], 9, "a run ending one block early"),
            (&[2, 3, 4], 5, "a run in the middle: up to its end"),
            (&[0, 1, 2], 3, "the leading run"),
            (&[8, 9], 0, "two blocks are no tail"),
            (&[0, 1], 2, "two leading blocks: the leading run"),
            (&[], 0, "nothing kept"),
        ];
        for (kept, want, note) in cells {
            let mask = |key: u64| u8::from(kept.contains(&key));
            for main in [0usize, 3, 10] {
                assert_eq!(
                    hit_over_groups(main, &keys, &window_only, 4, mask),
                    *want,
                    "{note} (main {main})"
                );
            }
        }
    }

    /// Every block of a prompt of one repeated id shares the low bits of its
    /// FNV digest, and a [`KeyMap`] takes its bucket from the low bits.
    #[test]
    fn the_block_keys_of_one_repeated_id_spread_over_the_buckets() {
        let keys = prompt_blocks(&[42; 16 * 1024], 16).0;
        let buckets: BTreeSet<u64> = keys
            .iter()
            .map(|&key| {
                let mut hasher = KeyHasher::default();
                hasher.write_u64(key);
                hasher.finish() & 2047
            })
            .collect();
        assert_eq!(keys.len(), 1024);
        assert!(buckets.len() > 512, "{} of 2048 buckets", buckets.len());
    }

    #[test]
    fn prompt_blocks_key_each_full_block_and_hash_the_partial_tail() {
        let after = |tokens: &[u32]| tokens.iter().fold(FNV_OFFSET, |h, &t| fnv_step(h, t));
        let ids = [7, 8, 9, 10, 11];
        let keys = vec![after(&ids[..2]), after(&ids[..4])];
        assert_eq!(prompt_blocks(&ids, 2), (keys.clone(), after(&ids)));
        assert_eq!(prompt_blocks(&ids[..4], 2), (keys, after(&ids[..4])));
        assert_eq!(prompt_blocks(&ids, 0), (vec![], after(&ids)));
        assert_eq!(prompt_blocks(&[], 4), (vec![], FNV_OFFSET));
        // The keys are sized once, to the full blocks: no growth on the way.
        assert_eq!(prompt_blocks(&ids, 2).0.capacity(), 2);
    }

    #[test]
    fn prompt_blocks_emit_one_chained_stored_event() {
        let p = EngineParams {
            block_size: 4,
            ..Default::default()
        };
        let mut st = SchedulerState::new();
        let (r, _rx) = req("x", (0..8).collect(), 1); // 2 full blocks
        st.enqueue(r, &p);
        let step = st.step(&p);
        let batch = step.batch.expect("stored events expected");
        assert_eq!(batch.sequence_number, 1);
        let stored = stored_events(&batch);
        assert_eq!(stored.len(), 1, "contiguous blocks share one event");
        assert_eq!(stored[0].blocks.len(), 2, "two prompt blocks");
        assert!(
            stored[0].parent_block_hash.is_none(),
            "first block has no parent"
        );
        assert_eq!(stored[0].blocks[0].token_ids, vec![0, 1, 2, 3]);
        assert_eq!(stored[0].blocks[1].token_ids, vec![4, 5, 6, 7]);

        // A longer prompt sharing the prefix stores only its tail, chained to
        // the last cached block.
        let (r2, _rx2) = req("y", (0..12).collect(), 1);
        st.enqueue(r2, &p);
        let step = st.step(&p);
        let batch = step.batch.expect("stored events expected");
        let stored = stored_events(&batch);
        assert_eq!(stored.len(), 1);
        assert_eq!(stored[0].blocks.len(), 1, "only the third block is new");
        let second_key = Engine::block_keys(&(0..8).collect::<Vec<_>>(), 4)[1];
        assert_eq!(stored[0].parent_block_hash, Some(second_key as i64));
    }

    /// A filled block starts the next one empty: a stored block hands its
    /// tokens on and leaves no room behind it (the next token makes the
    /// room), and a block that is not stored is cleared in place, so a long
    /// output keeps one block of room.
    #[test]
    fn a_filled_block_starts_the_next_one_empty() {
        let on = EngineParams {
            block_size: 4,
            output_prefix: vec![50, 51, 52],
            ..Default::default()
        };
        let mut st = SchedulerState::new();
        let (r, _rx) = req("on", (0..6).collect(), 3);
        st.enqueue(r, &on);
        let batch = st.step(&on).batch.expect("the prompt block is stored");
        assert_eq!(
            stored_events(&batch)[0].blocks[0].token_ids,
            vec![0, 1, 2, 3]
        );
        assert_eq!(st.running[0].pending, vec![4, 5, 50]);
        let batch = st
            .step(&on)
            .batch
            .expect("the first output block is stored");
        assert_eq!(
            stored_events(&batch)[0].blocks[0].token_ids,
            vec![4, 5, 50, 51]
        );
        assert_eq!(
            st.running[0].pending.capacity(),
            0,
            "no room behind a stored block"
        );

        let off = EngineParams {
            prefix_cache: false,
            ..on
        };
        let mut st = SchedulerState::new();
        let (r, _rx) = req("off", (0..6).collect(), 9);
        st.enqueue(r, &off);
        for pass in 1..=8 {
            st.step(&off);
            let room = st.running[0].pending.capacity();
            assert!(
                (4..8).contains(&room),
                "pass {pass}: one block of room, not {room}"
            );
        }
    }

    /// A prompt chunk fills its blocks as the output does: behind a stored
    /// block inside the chunk the room of the next block is taken at once,
    /// behind the stored block that ends the chunk none is left, a block that
    /// is not stored is cleared in place, and a chunk that starts on a part
    /// block reserves only the rest of it, so a long prompt keeps one block of
    /// room. Each prompt here is longer than its passes, so no output token
    /// makes the room.
    #[test]
    fn a_prompt_chunk_keeps_one_block_of_room_and_none_behind_its_last_block() {
        let on = EngineParams {
            block_size: 8,
            max_batched_tokens: 10,
            ..Default::default()
        };
        let mut st = SchedulerState::new();
        let (r, _rx) = req("on", (0..30).collect(), 1);
        st.enqueue(r, &on);
        st.step(&on);
        assert_eq!(st.running[0].pending, vec![8, 9]);
        let room = st.running[0].pending.capacity();
        assert!(
            (8..16).contains(&room),
            "one block of room behind a stored block, not {room}"
        );

        let tight = EngineParams {
            max_batched_tokens: 8,
            ..on.clone()
        };
        let mut st = SchedulerState::new();
        let (r, _rx) = req("tight", (0..30).collect(), 1);
        st.enqueue(r, &tight);
        st.step(&tight);
        assert_eq!(
            st.running[0].pending.capacity(),
            0,
            "no room behind the stored block that ends the chunk"
        );

        let off = EngineParams {
            prefix_cache: false,
            ..on
        };
        let mut st = SchedulerState::new();
        let (r, _rx) = req("off", (0..30).collect(), 1);
        st.enqueue(r, &off);
        for pass in 1..=2 {
            st.step(&off);
            let room = st.running[0].pending.capacity();
            assert!(
                (8..16).contains(&room),
                "pass {pass}: one block of room, not {room}"
            );
        }
    }

    /// A hybrid engine's step stores one event per group, each naming the
    /// index the engine declared its group at: the main group sits behind the
    /// window group here, as an engine may publish it, and every store is
    /// read by its kind, never by its position.
    #[test]
    fn a_hybrid_engine_stores_the_window_tail_and_the_state_block_beside_full_attention() {
        let p = EngineParams {
            block_size: 4,
            kv_cache_groups: vec![
                KvCacheGroup {
                    kind: "sliding_window".to_string(),
                    sliding_window: 8,
                },
                KvCacheGroup::full_attention(),
                KvCacheGroup {
                    kind: "mamba".to_string(),
                    sliding_window: 0,
                },
            ],
            ..Default::default()
        };
        assert_eq!(KvCacheGroup::main_index(&p.kv_cache_groups), 1);
        let mut st = SchedulerState::new();
        // 25 prompt tokens: six full blocks; the aligned replay boundary (24)
        // ends block 5.
        let (r, _rx) = req("x", (0..25).collect(), 1);
        st.enqueue(r, &p);
        let step = st.step(&p);
        let batch = step.batch.expect("stored events expected");
        let stored = stored_events(&batch);
        assert_eq!(stored.len(), 3, "one store per group");
        let keys = Engine::block_keys(&(0..24).collect::<Vec<_>>(), 4);
        let by_kind = |kind: &str| {
            stored
                .iter()
                .find(|s| s.kv_cache_spec_kind.as_deref() == Some(kind))
                .unwrap_or_else(|| panic!("a {kind} store"))
        };
        let (window, full, state) = (
            by_kind("sliding_window"),
            by_kind("full_attention"),
            by_kind("mamba"),
        );
        assert_eq!(
            (window.group_idx, full.group_idx, state.group_idx),
            (Some(0), Some(1), Some(2)),
            "each store names the index the engine declared its group at"
        );
        assert_eq!(full.blocks.len(), 6, "full attention keeps every block");
        assert_eq!(window.kv_cache_spec_sliding_window, Some(8));
        assert_eq!(
            window
                .blocks
                .iter()
                .map(|b| b.block_hash)
                .collect::<Vec<_>>(),
            vec![keys[4] as i64, keys[5] as i64],
            "a window of 8 over blocks of 4 keeps the two blocks ending at the boundary"
        );
        assert_eq!(
            window.parent_block_hash, full.parent_block_hash,
            "the step's chain parent, as the engine publishes it"
        );
        assert_eq!(state.kv_cache_spec_sliding_window, None);
        assert_eq!(
            state
                .blocks
                .iter()
                .map(|b| b.block_hash)
                .collect::<Vec<_>>(),
            vec![keys[5] as i64],
            "the state block ending at the boundary"
        );
        assert_eq!(
            step.spans
                .iter()
                .map(|(at, span)| (*at, span.len()))
                .collect::<Vec<_>>(),
            vec![(0, 24), (2, 24)],
            "the two sparse stores carry the step's whole span for the vLLM wire"
        );
        assert_eq!(step.spans[0].1, (0..24).collect::<Vec<u32>>());
    }

    /// A block the pool holds no mask for is evicted from the main-attention
    /// group alone, at the index the engine declared it: behind a window
    /// group here, not group 0.
    #[test]
    fn an_unrecorded_block_is_evicted_from_the_main_group_at_its_declared_index() {
        let p = EngineParams {
            block_size: 4,
            prefix_cache: true,
            kv_cache_groups: vec![
                KvCacheGroup {
                    kind: "sliding_window".to_string(),
                    sliding_window: 8,
                },
                KvCacheGroup::full_attention(),
            ],
            ..Default::default()
        };
        let mut st = SchedulerState::new();
        let mut kv = Vec::new();
        st.push_removed(&mut kv, vec![42], &p);
        let groups: Vec<Option<u32>> = kv
            .iter()
            .filter_map(|e| match &e.data {
                Some(common::kv_cache_event::Data::Removed(r)) => Some(r.group_idx),
                _ => None,
            })
            .collect();
        assert_eq!(groups, [Some(1)], "the main group's eviction alone: {kv:?}");
    }

    #[test]
    fn an_evicted_block_is_removed_from_every_group_that_stored_it() {
        // 8 blocks of 4 tokens; each prompt takes 3 full blocks plus a tail.
        let p = EngineParams {
            block_size: 4,
            kv_capacity_tokens: 32,
            max_running: 64,
            // The main group last, as an engine may publish it: the removals
            // are read by the index the engine declared, never by position.
            kv_cache_groups: vec![
                KvCacheGroup {
                    kind: "mamba".to_string(),
                    sliding_window: 0,
                },
                KvCacheGroup::full_attention(),
            ],
            ..Default::default()
        };
        let main_idx = Some(KvCacheGroup::main_index(&p.kv_cache_groups) as u32);
        assert_eq!(main_idx, Some(1), "the main group is the second one here");
        let mut st = SchedulerState::new();
        let mut rxs = Vec::new();
        let mut removed: Vec<(Option<u32>, Vec<i64>)> = Vec::new();
        for i in 0..6 {
            let base = (i as u32) * 1000;
            let (r, rx) = req(&format!("r{i}"), (base..base + 13).collect(), 1);
            st.enqueue(r, &p);
            rxs.push(rx);
            for _ in 0..4 {
                if let Some(batch) = st.step(&p).batch {
                    for event in &batch.events {
                        if let Some(common::kv_cache_event::Data::Removed(r)) = &event.data {
                            removed.push((r.group_idx, r.block_hashes.clone()));
                        }
                    }
                }
            }
        }
        let main: Vec<i64> = removed
            .iter()
            .filter(|(g, _)| *g == main_idx)
            .flat_map(|(_, h)| h.clone())
            .collect();
        let state: Vec<i64> = removed
            .iter()
            .filter(|(g, _)| *g == Some(0))
            .flat_map(|(_, h)| h.clone())
            .collect();
        assert!(!main.is_empty(), "the main group's evictions: {removed:?}");
        assert!(
            !state.is_empty(),
            "the state group's eviction of its boundary block: {removed:?}"
        );
        assert!(
            state.iter().all(|h| main.contains(h)),
            "a state block is a main block too"
        );
        assert!(
            removed.iter().all(|(g, _)| g.is_some()),
            "every removal names its group"
        );
        drop(rxs);
    }

    #[test]
    fn a_finished_request_frees_its_blocks_tail_first() {
        // Request A held blocks 1-4; request B shared the prefix 1-2 and added 5.
        let mut pool = BlockPool {
            allocated: 5,
            ..Default::default()
        };
        for h in 1..=4u64 {
            assert!(pool.register(h));
        }
        pool.hit(1);
        pool.hit(2);
        assert!(pool.register(5));
        pool.unref_request(&[1, 2, 3, 4]);
        pool.unref_request(&[1, 2, 5]);
        // Tails go first, the shared prefix head last: 4, 3 (A's tail), then
        // 5 (B's tail), then 2, then 1.
        let order: Vec<u64> = std::iter::from_fn(|| pool.evict_lru()).collect();
        assert_eq!(order, vec![4, 3, 5, 2, 1]);
    }

    #[test]
    fn kv_pressure_evicts_lru_and_emits_removed_before_stored() {
        // 16 blocks of 4 tokens; each prompt takes 4 blocks plus a tail slot.
        let p = EngineParams {
            block_size: 4,
            kv_capacity_tokens: 64,
            max_running: 64,
            ..Default::default()
        };
        let mut st = SchedulerState::new();
        let mut rxs = Vec::new();
        for i in 0..8 {
            let base = (i as u32) * 1000;
            let (r, rx) = req(&format!("r{i}"), (base..base + 16).collect(), 1);
            st.enqueue(r, &p);
            rxs.push(rx);
        }
        let mut saw_removed = false;
        for _ in 0..50 {
            let step = st.step(&p);
            if let Some(batch) = step.batch {
                if has_removed(&batch) {
                    saw_removed = true;
                    let first_removed = batch
                        .events
                        .iter()
                        .position(|e| {
                            matches!(e.data, Some(common::kv_cache_event::Data::Removed(_)))
                        })
                        .expect("removed present");
                    let first_stored = batch
                        .events
                        .iter()
                        .position(|e| {
                            matches!(e.data, Some(common::kv_cache_event::Data::Stored(_)))
                        })
                        .expect("a stored event follows the eviction");
                    assert!(
                        first_removed < first_stored,
                        "evictions precede the blocks they made room for"
                    );
                }
            }
        }
        assert!(saw_removed, "KV pressure should emit a removed event");
        assert!(
            st.pool.allocated <= 16,
            "the pool never holds more than its capacity: {}",
            st.pool.allocated
        );
        drop(rxs);
    }

    #[test]
    fn full_isl_reservation_admits_only_prompts_that_fit_and_blocks_head_of_line() {
        // 16 blocks of 4 tokens. Two 40-token prompts need 10 blocks (+1 for the
        // first token) each: the second does not fit beside the first, and a
        // small prompt behind it waits too (head-of-line), as vLLM does.
        let p = EngineParams {
            block_size: 4,
            kv_capacity_tokens: 64,
            max_batched_tokens: 60,
            ..Default::default()
        };
        let mut st = SchedulerState::new();
        let (a, _ra) = req("a", (0..40).collect(), 1);
        let (b, _rb) = req("b", (100..140).collect(), 1);
        let (c, _rc) = req("c", (200..208).collect(), 1);
        st.enqueue(a, &p);
        st.enqueue(b, &p);
        st.enqueue(c, &p);
        let step = st.step(&p);
        assert_eq!(step.admitted.len(), 1, "only the first prompt fits");
        assert_eq!(
            step.snapshot.num_waiting_reqs, 2,
            "the small prompt waits behind the big one"
        );
        assert!(st.pool.allocated <= 16);

        // Without the reservation the old behaviour admits chunks of everything.
        let loose = EngineParams {
            reserve_full_isl: false,
            ..p.clone()
        };
        let mut st = SchedulerState::new();
        let (a, _ra) = req("a", (0..40).collect(), 1);
        let (b, _rb) = req("b", (100..140).collect(), 1);
        st.enqueue(a, &loose);
        st.enqueue(b, &loose);
        let step = st.step(&loose);
        assert_eq!(
            step.admitted.len(),
            2,
            "chunk-only reservation admits both long prompts"
        );
    }

    #[test]
    fn full_isl_admission_gates_on_the_whole_prompt_but_allocates_per_chunk() {
        // A 2500-token prompt against a 1000-token pass budget: the gate reads
        // the whole prompt, the first pass allocates its chunk only, the next
        // chunks allocate as they run, and nothing is held beyond what is
        // computed (plus the first token's slot once the prefill completes).
        let p = EngineParams {
            max_batched_tokens: 1000,
            block_size: 16,
            kv_capacity_tokens: 16 * 400,
            ..Default::default()
        };
        let mut st = SchedulerState::new();
        let (r, mut rx) = req("long", vec![7; 2500], 3);
        st.enqueue(r, &p);
        st.step(&p);
        assert_eq!(
            st.pool.allocated,
            blocks_for(1000, 16),
            "the first pass allocates its chunk, not the whole prompt"
        );
        let (_, passes) = run_to_first_token(&mut st, &p, &mut rx);
        assert_eq!(passes, 2, "two more passes finish the prefill");
        assert_eq!(
            st.pool.allocated,
            blocks_for(2501, 16),
            "after the prefill the prompt and the first token's slot are held"
        );
        for _ in 0..10 {
            st.step(&p);
        }
        assert!(st.is_idle());
        assert_eq!(
            st.pool.allocated as usize,
            st.pool.cached(),
            "once done, only cached blocks remain allocated (no leaked reservation)"
        );
    }

    #[test]
    fn lifo_preemption_recomputes_and_completes() {
        // 16 blocks of 4 tokens. Two requests of 24 prompt tokens generating
        // 40 tokens each need 32 blocks between them: the later one is
        // preempted when the earlier one needs room, recomputes, and both
        // still deliver every token exactly once.
        let p = EngineParams {
            block_size: 4,
            kv_capacity_tokens: 64,
            max_running: 64,
            ..Default::default()
        };
        let mut st = SchedulerState::new();
        let (r1, mut rx1) = req("first", (0..24).collect(), 40);
        let (r2, mut rx2) = req("second", (100..124).collect(), 40);
        st.enqueue(r1, &p);
        st.enqueue(r2, &p);
        for _ in 0..500 {
            let step = st.step(&p);
            for (tx, ev) in step.sends {
                let _ = tx.send(ev);
            }
            if st.is_idle() {
                break;
            }
        }
        assert!(st.is_idle(), "both requests finish");
        assert!(
            st.preemptions >= 1,
            "KV exhaustion preempted the later request"
        );
        for rx in [&mut rx1, &mut rx2] {
            let mut tokens = 0;
            let mut done = None;
            while let Ok(ev) = rx.try_recv() {
                match ev {
                    GenEvent::Token { .. } => tokens += 1,
                    GenEvent::Done {
                        completion_tokens, ..
                    } => done = Some(completion_tokens),
                }
            }
            assert_eq!(tokens, 40, "every token delivered once");
            assert_eq!(done, Some(40));
        }
        assert_eq!(
            st.pool.allocated,
            st.pool.free_lru.len() as u64,
            "all blocks idle"
        );
    }

    /// A live engine for the hook tests, with one request helper.
    fn live() -> Engine {
        Engine::spawn(EngineParams::default())
    }

    fn submit(engine: &Engine, id: &str, prompt: Vec<u32>) -> mpsc::UnboundedReceiver<GenEvent> {
        let (r, rx) = req(id, prompt, 1);
        engine.submit(r);
        rx
    }

    async fn next_batch(
        stream: &mut KvEventStream,
        within: Duration,
    ) -> Option<common::KvEventBatch> {
        tokio::time::timeout(within, stream.next())
            .await
            .ok()
            .flatten()
            .and_then(Result::ok)
    }

    /// The sequence and the place of each of the next `n` batches, as a
    /// transport that numbers the batches itself is handed them.
    async fn next_places(
        published: &mut Pin<Box<dyn Stream<Item = Published> + Send>>,
        n: usize,
    ) -> Vec<(u64, Place)> {
        let mut places = Vec::with_capacity(n);
        for _ in 0..n {
            let item = tokio::time::timeout(Duration::from_secs(5), published.next())
                .await
                .expect("a published batch")
                .expect("the engine lives");
            places.push((item.batch.sequence_number, item.place));
        }
        places
    }

    /// The published rate expires at the read: an idle engine builds no new
    /// snapshot after the one it published when its last pass ended, so the
    /// poll (`Engine::load`, what `GetLoads`, `/v1/loads` and the pushed
    /// record read) applies the ttl itself, as the trackers' expiry would.
    #[tokio::test]
    async fn an_idle_engine_stops_reporting_its_prefill_rate_at_the_read() {
        let engine = live();
        let mut rx = submit(&engine, "one", vec![7; 256]);
        while let Some(event) = tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await
            .expect("events")
        {
            if matches!(event, GenEvent::Done { .. }) {
                break;
            }
        }
        // The pass's snapshot is published after its events are sent.
        let deadline = Instant::now() + Duration::from_secs(5);
        let rate = loop {
            if let Some(rate) = engine.load().prefill_throughput {
                break rate;
            }
            assert!(
                Instant::now() < deadline,
                "the pass's rate was never published"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        };
        assert!(rate > 0.0, "{rate}");
        let within = Instant::now() + PREFILL_RATE_TTL - Duration::from_secs(1);
        assert_eq!(
            engine.load_at(within).prefill_throughput,
            Some(rate),
            "within the minute the published rate stands"
        );
        let later = Instant::now() + PREFILL_RATE_TTL + Duration::from_secs(1);
        assert_eq!(
            engine.load_at(later).prefill_throughput,
            None,
            "a minute idle, with no new snapshot, reads none"
        );
        assert_eq!(engine.load().num_running_reqs, 0, "the engine is idle");
    }

    #[tokio::test]
    async fn drop_hook_loses_live_batches_but_keeps_them_for_replay() {
        let engine = live();
        let mut live_stream = engine.subscribe_kv(0);
        engine.fault_drop(1);
        let mut rx1 = submit(&engine, "a", vec![1; 64]);
        // Let the first request's pass (and its batch) complete before the
        // second arrives, so the two batches are distinct.
        while let Some(event) = tokio::time::timeout(Duration::from_secs(5), rx1.recv())
            .await
            .expect("events")
        {
            if matches!(event, GenEvent::Done { .. }) {
                break;
            }
        }
        let _rx2 = submit(&engine, "b", vec![2; 64]);
        let first_live = next_batch(&mut live_stream, Duration::from_secs(5))
            .await
            .expect("a live batch");
        assert_eq!(
            first_live.sequence_number, 2,
            "the first batch was lost on the wire, the second arrives"
        );
        let mut replay = engine.subscribe_kv(0);
        let replayed = next_batch(&mut replay, Duration::from_secs(1))
            .await
            .expect("replay");
        assert_eq!(
            replayed.sequence_number, 1,
            "the lost batch is still replayable"
        );
        let status = engine.fault_status();
        assert_eq!((status.drop_pending, status.dropped_total), (0, 1));
    }

    /// The replay buffer holds the published batch itself, not a copy.
    #[tokio::test]
    async fn a_published_batch_shares_its_events_with_its_replay_entry() {
        let engine = live();
        let mut published = engine.subscribe_published();
        let _rx = submit(&engine, "a", vec![1; 64]);
        let item = tokio::time::timeout(Duration::from_secs(5), published.next())
            .await
            .expect("a published batch")
            .expect("the stream stays open");
        assert!(!item.batch.events.is_empty(), "the batch stores blocks");
        let replay = engine
            .shared
            .kv_replay
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let entry = replay
            .iter()
            .find(|entry| entry.sequence_number == item.batch.sequence_number)
            .expect("the batch waits in the replay buffer");
        assert_eq!(entry.events.as_ptr(), item.batch.events.as_ptr());
    }

    #[tokio::test]
    async fn duplicate_hook_publishes_a_batch_twice_and_keeps_one_for_replay() {
        let engine = live();
        let mut live_stream = engine.subscribe_kv(0);
        let mut published = engine.subscribe_published();
        engine.fault_duplicate(1);
        let _rx = submit(&engine, "a", vec![1; 64]);
        let first = next_batch(&mut live_stream, Duration::from_secs(5))
            .await
            .expect("a live batch");
        let again = next_batch(&mut live_stream, Duration::from_secs(5))
            .await
            .expect("the same batch a second time");
        assert_eq!((first.sequence_number, again.sequence_number), (1, 1));
        assert_eq!(
            next_places(&mut published, 2).await,
            [(1, Place::InTurn), (1, Place::Again)],
            "the copy is marked for a transport that numbers the batches itself"
        );
        let mut replay = engine.subscribe_kv(0);
        let replayed = next_batch(&mut replay, Duration::from_secs(1))
            .await
            .expect("replay");
        assert_eq!(replayed.sequence_number, 1);
        assert!(
            next_batch(&mut replay, Duration::from_millis(200))
                .await
                .is_none(),
            "the replay buffer keeps the batch once"
        );
        let status = engine.fault_status();
        assert_eq!((status.duplicate_pending, status.duplicated_total), (0, 1));
    }

    #[tokio::test]
    async fn swap_hook_publishes_the_second_batch_of_a_pair_first() {
        let engine = live();
        let mut live_stream = engine.subscribe_kv(0);
        let mut published = engine.subscribe_published();
        engine.fault_swap(1);
        let mut rx1 = submit(&engine, "a", vec![1; 64]);
        while let Some(event) = tokio::time::timeout(Duration::from_secs(5), rx1.recv())
            .await
            .expect("events")
        {
            if matches!(event, GenEvent::Done { .. }) {
                break;
            }
        }
        assert!(
            next_batch(&mut live_stream, Duration::from_millis(200))
                .await
                .is_none(),
            "the first batch of the pair waits for the second"
        );
        assert!(engine.fault_status().swap_waiting, "the state says so");
        let _rx2 = submit(&engine, "b", vec![2; 64]);
        let first = next_batch(&mut live_stream, Duration::from_secs(5))
            .await
            .expect("the second batch, first");
        let second = next_batch(&mut live_stream, Duration::from_secs(5))
            .await
            .expect("the first batch, behind it");
        assert_eq!((first.sequence_number, second.sequence_number), (2, 1));
        assert_eq!(
            next_places(&mut published, 2).await,
            [(2, Place::Ahead), (1, Place::Behind)],
            "the pair is marked for a transport that numbers the batches itself"
        );
        let status = engine.fault_status();
        assert_eq!(
            (
                status.swap_pending,
                status.swap_waiting,
                status.swapped_total
            ),
            (0, false, 1)
        );
    }

    /// A batch a drop hook loses is still the second of the pair it follows:
    /// nothing else passes a batch that waits, so the two marks alone tell
    /// the engine's order.
    #[tokio::test]
    async fn a_lost_batch_still_releases_the_first_of_a_pair() {
        let engine = live();
        let mut live_stream = engine.subscribe_kv(0);
        let mut published = engine.subscribe_published();
        engine.fault_swap(1);
        let _rx1 = submit(&engine, "a", vec![1; 64]);
        // The first batch waits for its pair before the drop is armed.
        let deadline = Instant::now() + Duration::from_secs(5);
        while !engine.fault_status().swap_waiting {
            assert!(Instant::now() < deadline, "the first batch never waited");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        engine.fault_drop(1);
        let _rx2 = submit(&engine, "b", vec![2; 64]);
        let released = next_batch(&mut live_stream, Duration::from_secs(5))
            .await
            .expect("the first batch, released by the lost one");
        assert_eq!(released.sequence_number, 1);
        assert_eq!(
            next_places(&mut published, 2).await,
            [(2, Place::Ahead), (1, Place::Behind)]
        );
    }

    #[tokio::test]
    async fn cut_hook_ends_the_open_streams_and_a_new_one_resumes() {
        use tonic::Code;

        let engine = live();
        let mut live_stream = engine.subscribe_kv(0);
        let _rx1 = submit(&engine, "a", vec![1; 64]);
        let first = next_batch(&mut live_stream, Duration::from_secs(5))
            .await
            .expect("a live batch");
        engine.fault_cut_streams();
        let cut = tokio::time::timeout(Duration::from_secs(5), live_stream.next())
            .await
            .expect("the cut reaches the stream")
            .expect("as an item")
            .expect_err("that is a status");
        assert_eq!(cut.code(), Code::Unavailable);
        assert!(
            live_stream.next().await.is_none(),
            "nothing follows the status"
        );
        // The engine and its sequence stay: a new stream resumes after the cursor.
        let _rx2 = submit(&engine, "b", vec![2; 64]);
        let mut resumed = engine.subscribe_kv(first.sequence_number);
        let next = next_batch(&mut resumed, Duration::from_secs(5))
            .await
            .expect("the next batch");
        assert_eq!(next.sequence_number, 2);
        assert_eq!(engine.fault_status().stream_cuts, 1);
        // With no stream open the hook ends none and counts none.
        drop(resumed);
        engine.fault_cut_streams();
        assert_eq!(engine.fault_status().stream_cuts, 1);
    }

    #[tokio::test]
    async fn fail_hook_answers_the_next_n_requests_then_clears() {
        let engine = live();
        assert_eq!(engine.inject(), None, "nothing armed");
        engine.fault_fail(Some(RequestFault {
            status: 503,
            stall: Duration::ZERO,
            after_tokens: None,
            finish_error: false,
            scope: FaultScope::Requests(2),
        }));
        let injected = Injected {
            status: 503,
            stall: Duration::ZERO,
            after_tokens: None,
            finish_error: false,
        };
        assert_eq!(engine.inject(), Some(injected));
        assert_eq!(
            engine.fault_status().fail.map(|f| f.scope),
            Some(FaultScope::Requests(1)),
            "one request left"
        );
        assert_eq!(engine.inject(), Some(injected));
        assert_eq!(engine.inject(), None, "spent");
        let status = engine.fault_status();
        assert_eq!(status.fail, None, "cleared once spent");
        assert_eq!(
            (status.failed_total, status.cut_total, status.stalled_total),
            (0, 0, 0),
            "a refusal is counted by the path that answers it"
        );
        engine.record_failure();
        engine.record_failure();
        assert_eq!(engine.fault_status().failed_total, 2);
    }

    #[tokio::test]
    async fn fail_hook_timed_scope_elapses_and_cuts_count_apart() {
        let engine = live();
        engine.fault_fail(Some(RequestFault {
            status: 500,
            stall: Duration::from_millis(5),
            after_tokens: Some(3),
            finish_error: false,
            scope: FaultScope::Until(Instant::now() + Duration::from_millis(100)),
        }));
        let injected = engine.inject().expect("armed");
        assert_eq!(
            (injected.status, injected.stall, injected.after_tokens),
            (500, Duration::from_millis(5), Some(3))
        );
        assert!(engine.fault_status().fail.is_some(), "still armed");
        tokio::time::sleep(Duration::from_millis(120)).await;
        assert_eq!(
            engine.fault_status().fail,
            None,
            "an elapsed fault reads as disarmed before the next request"
        );
        assert_eq!(engine.inject(), None, "elapsed");
        let status = engine.fault_status();
        assert_eq!(status.fail, None, "disarmed once elapsed");
        assert_eq!(
            (status.failed_total, status.cut_total, status.stalled_total),
            (0, 0, 1),
            "a cut is counted where the stream is cut, not when it is armed"
        );
        engine.cut_counter().fetch_add(1, Ordering::Relaxed);
        assert_eq!(engine.fault_status().cut_total, 1);
        // Open scope: every request until cleared.
        engine.fault_fail(Some(RequestFault {
            status: 429,
            stall: Duration::ZERO,
            after_tokens: None,
            finish_error: false,
            scope: FaultScope::Open,
        }));
        assert!(engine.inject().is_some());
        assert!(engine.inject().is_some());
        engine.fault_fail(None);
        assert_eq!(engine.inject(), None, "cleared");
        assert_eq!(
            engine.fault_status().failed_total,
            0,
            "inject() counts no refusal of its own"
        );
    }

    #[tokio::test]
    async fn pause_freezes_the_engine_until_resume() {
        let engine = live();
        engine.pause();
        // Forty tokens to make: the request is still in flight when the
        // silence is read after its first token.
        let dispatched = Instant::now();
        let (request, mut rx) = req("a", vec![3; 32], 40);
        engine.submit(request);
        assert!(
            tokio::time::timeout(Duration::from_millis(200), rx.recv())
                .await
                .is_err(),
            "no token while paused"
        );
        assert!(engine.fault_status().paused);
        // The request queued, but a frozen engine reports nothing: its last
        // load report stands, as the servicer relaying it would show, and
        // its silence on the request grows beside it.
        assert_eq!(
            engine.load().num_waiting_reqs,
            0,
            "the report from before the pause stands"
        );
        let silence = engine.output_silence().expect("a request is in flight");
        assert!(
            silence >= Duration::from_millis(150),
            "counted from the dispatch: {silence:?}"
        );
        engine.resume();
        let event = tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await
            .expect("a token after resume")
            .expect("stream open");
        assert!(matches!(event, GenEvent::Token { .. }));
        assert!(!engine.fault_status().paused);
        tokio::task::yield_now().await;
        // A pass after the resume stamped the silence: it reads at least the
        // paused time under the time since the dispatch, however late the
        // test thread reads it.
        let silence = engine
            .output_silence()
            .expect("the request is still in flight");
        assert!(
            silence + Duration::from_millis(150) <= dispatched.elapsed(),
            "a pass ran: {silence:?}"
        );
    }

    /// An engine whose counters trail its intake: under the load-lag hook a
    /// report states the counts of that long ago while the admin API's
    /// truth states the engine's own, a request leaves the report the lag
    /// after it ends, and a cleared hook gives the history's room back.
    #[tokio::test]
    async fn a_load_lag_reports_the_counts_of_that_long_ago() {
        let lag = Duration::from_millis(100);
        let engine = live();
        engine.fault_load_lag_ms(100);
        // A snapshot published in the millisecond the hook was set leaves
        // the report that stood then.
        let mut busy = LoadSnapshot::idle(&EngineParams::default());
        busy.num_running_reqs = 7;
        engine.shared.publish(&SchedulerState::new(), busy);
        assert_eq!(engine.load().num_running_reqs, 0, "the report that stood");
        assert_eq!(engine.load_truth().num_running_reqs, 7, "the engine's own");

        let (request, mut rx) = req("a", vec![3; 32], 40);
        engine.submit(request);
        let mut served = false;
        loop {
            let event = tokio::time::timeout(Duration::from_secs(5), rx.recv())
                .await
                .expect("the request is served under the lag")
                .expect("stream open");
            if !served {
                served = true;
                assert_eq!(
                    engine.load().num_running_reqs,
                    0,
                    "the report from before the request stands"
                );
                assert_eq!(engine.load_truth().num_running_reqs, 1, "the truth");
            }
            if matches!(event, GenEvent::Done { .. }) {
                break;
            }
        }
        // The request ran longer than the lag, so entries aged out meanwhile.
        let ended = Instant::now();
        assert_eq!(engine.load_truth().num_running_reqs, 0, "it ended");
        assert_eq!(
            engine.load_at(ended).num_running_reqs,
            1,
            "the report still counts it"
        );
        assert_eq!(
            engine.load_at(ended + lag).num_running_reqs,
            0,
            "it leaves the report the lag after its end"
        );
        let history = &engine.shared.faults.load_history;
        let kept = history.lock().unwrap_or_else(|p| p.into_inner()).len();
        assert!(kept <= 102, "one snapshot a millisecond of the lag: {kept}");
        engine.fault_load_lag_ms(0);
        assert_eq!(engine.fault_status().load_lag_ms, 0);
        let room = history.lock().unwrap_or_else(|p| p.into_inner()).capacity();
        assert_eq!(room, 0, "a cleared lag gives the history's room back");
    }

    /// An engine that serves while its counters stand still: under the
    /// load-freeze hook every report states the one that stood when the
    /// hook was set while the admin API's truth states the engine's own,
    /// and a report follows the engine again once the hook is turned off.
    #[tokio::test]
    async fn a_load_freeze_holds_the_report_while_the_engine_serves() {
        let engine = live();
        let (request, mut rx) = req("a", vec![3; 32], 40);
        engine.submit(request);
        // The hook is set at the request's first token, and the request
        // ends under it.
        let mut frozen = false;
        loop {
            let event = tokio::time::timeout(Duration::from_secs(5), rx.recv())
                .await
                .expect("the request is served under the freeze")
                .expect("stream open");
            if !frozen {
                frozen = true;
                engine.fault_load_freeze(true);
            }
            if matches!(event, GenEvent::Done { .. }) {
                break;
            }
        }
        // Set again while it is set: the report that stands stays.
        engine.fault_load_freeze(true);
        assert_eq!(
            engine.load().num_running_reqs,
            1,
            "the report from before the request ended stands"
        );
        assert_eq!(engine.load_truth().num_running_reqs, 0, "the truth");
        assert!(engine.fault_status().load_frozen);
        engine.fault_load_freeze(false);
        assert_eq!(engine.load().num_running_reqs, 0, "off: its own count");
        assert!(!engine.fault_status().load_frozen);
    }

    /// A kernel built for a new shape: the engine holds before the pass that
    /// first runs a prompt longer than any it has run, silent on it the
    /// while, and only then; a shape run before the hook was set, or once
    /// since, runs at once.
    #[tokio::test]
    async fn a_cold_shape_hold_delays_the_first_pass_of_a_longer_prompt_once() {
        async fn first_token_after(rx: &mut mpsc::UnboundedReceiver<GenEvent>) -> Duration {
            let started = Instant::now();
            loop {
                let event = tokio::time::timeout(Duration::from_secs(5), rx.recv())
                    .await
                    .expect("an event")
                    .expect("stream open");
                if matches!(event, GenEvent::Token { .. }) {
                    return started.elapsed();
                }
            }
        }
        async fn drain(rx: &mut mpsc::UnboundedReceiver<GenEvent>) {
            while let Some(event) = rx.recv().await {
                if matches!(event, GenEvent::Done { .. }) {
                    break;
                }
            }
        }
        let engine = live();
        // A 16-token prompt runs before the hook is set: a shape run.
        let mut rx = submit(&engine, "short", vec![3; 16]);
        first_token_after(&mut rx).await;
        drain(&mut rx).await;
        // Where no hold may come the hook stands at 4 s, so a first token
        // inside that shows none was paid; the holds themselves take 400 ms.
        engine.fault_cold_shape_ms(4_000);
        assert_eq!(engine.fault_status().cold_shape_ms, 4_000);
        // The same length again: no hold.
        let mut rx = submit(&engine, "short-again", vec![3; 16]);
        assert!(
            first_token_after(&mut rx).await < Duration::from_secs(4),
            "a shape run before the hook was set runs at once"
        );
        drain(&mut rx).await;
        // A longer prompt: the hold, with the engine silent on it meanwhile.
        engine.fault_cold_shape_ms(400);
        let submitted = Instant::now();
        let mut rx = submit(&engine, "long", vec![3; 64]);
        tokio::time::sleep(Duration::from_millis(200)).await;
        let silence = engine.output_silence().expect("a request is in flight");
        assert!(
            silence >= Duration::from_millis(150),
            "silent while it builds: {silence:?}"
        );
        first_token_after(&mut rx).await;
        // Timed from ahead of the submit: the 400 ms hold lies inside however
        // late the test thread reads, and a hold at the 4 s set before does not.
        let waited = submitted.elapsed();
        assert!(
            (Duration::from_millis(400)..Duration::from_secs(4)).contains(&waited),
            "the first token came {waited:?} after the submit"
        );
        drain(&mut rx).await;
        // Once: another 64-token prompt runs at once; a longer one holds again.
        engine.fault_cold_shape_ms(4_000);
        let mut rx = submit(&engine, "long-again", vec![3; 64]);
        assert!(
            first_token_after(&mut rx).await < Duration::from_secs(4),
            "a shape built once is built"
        );
        drain(&mut rx).await;
        engine.fault_cold_shape_ms(400);
        let mut rx = submit(&engine, "longer", vec![3; 96]);
        assert!(
            first_token_after(&mut rx).await >= Duration::from_millis(400),
            "a new longest prompt holds again"
        );
        drain(&mut rx).await;
        engine.fault_cold_shape_ms(0);
        assert_eq!(engine.fault_status().cold_shape_ms, 0);
    }

    #[tokio::test]
    async fn output_silence_is_none_while_idle_and_counts_from_the_dispatch() {
        let engine = live();
        assert_eq!(engine.output_silence(), None, "nothing in flight");
        // Forty tokens to make: the request is still in flight at the read.
        let (request, mut rx) = req("a", vec![3; 32], 40);
        engine.submit(request);
        let first = tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await
            .expect("a token")
            .expect("stream open");
        assert!(matches!(first, GenEvent::Token { .. }));
        tokio::task::yield_now().await;
        assert!(
            engine.output_silence().is_some(),
            "the request is still in flight"
        );
        while let Some(event) = rx.recv().await {
            if matches!(event, GenEvent::Done { .. }) {
                break;
            }
        }
        tokio::task::yield_now().await;
        assert_eq!(engine.output_silence(), None, "nothing in flight again");
    }

    #[tokio::test]
    async fn restart_publisher_starts_the_sequence_over_and_empties_replay() {
        let engine = live();
        let mut live_stream = engine.subscribe_kv(0);
        let _rx1 = submit(&engine, "a", vec![4; 64]);
        let before = next_batch(&mut live_stream, Duration::from_secs(5))
            .await
            .expect("a batch");
        assert_eq!(before.sequence_number, 1);
        engine.restart_publisher().await;
        let _rx2 = submit(&engine, "b", vec![5; 64]);
        let after = next_batch(&mut live_stream, Duration::from_secs(5))
            .await
            .expect("a batch after the restart");
        assert_eq!(after.sequence_number, 1, "sequence numbers start over");
        let status = engine.fault_status();
        assert_eq!((status.generation, status.restarts), (1, 1));
        let mut replay = engine.subscribe_kv(0);
        let replayed = next_batch(&mut replay, Duration::from_secs(1))
            .await
            .expect("replay");
        assert_eq!(
            replayed.sequence_number, 1,
            "only the new generation is replayable"
        );
    }

    #[tokio::test]
    async fn delay_hook_defers_publishing_but_not_tokens() {
        let engine = live();
        let mut live_stream = engine.subscribe_kv(0);
        engine.fault_delay_ms(300);
        let mut rx = submit(&engine, "a", vec![6; 64]);
        let token = tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await
            .expect("a token")
            .expect("stream open");
        assert!(matches!(token, GenEvent::Token { .. }));
        let token_at = Instant::now();
        let batch = next_batch(&mut live_stream, Duration::from_secs(5))
            .await
            .expect("the batch");
        let lag = token_at.elapsed();
        assert!(
            lag >= Duration::from_millis(200),
            "events trail the pass by the delay: {lag:?}"
        );
        let age = unix_seconds() - batch.timestamp;
        assert!(
            (0.2..30.0).contains(&age),
            "the batch keeps its creation time, so the delay is visible as lag: {age} s"
        );
    }

    #[tokio::test]
    async fn admission_hooks_hold_and_pace_requests_before_the_engine_sees_them() {
        use futures::FutureExt;

        let engine = live();
        // Neither hook set: a request is admitted at once, on its first poll.
        assert!(
            engine.admit().now_or_never().is_some(),
            "admitted without a wait"
        );
        // The hold: every admission waits the delay.
        engine.fault_admit_delay_ms(150);
        let t0 = Instant::now();
        engine.admit().await;
        assert!(
            t0.elapsed() >= Duration::from_millis(150),
            "held for the delay: {:?}",
            t0.elapsed()
        );
        engine.fault_admit_delay_ms(0);
        // The cap: admissions are spaced 1/per_sec apart, the first one free.
        engine.fault_admit_per_sec(10);
        let t0 = Instant::now();
        for _ in 0..3 {
            engine.admit().await;
        }
        assert!(
            t0.elapsed() >= Duration::from_millis(200),
            "three admissions at 10/s take two slots: {:?}",
            t0.elapsed()
        );
        let status = engine.fault_status();
        assert_eq!((status.admit_delay_ms, status.admit_per_sec), (0, 10));
        // Cleared: at once again.
        engine.fault_admit_per_sec(0);
        assert!(
            engine.admit().now_or_never().is_some(),
            "admitted without a wait once cleared"
        );
    }

    #[tokio::test]
    async fn cached_tokens_for_reports_the_engine_truth() {
        let engine = live();
        let prompt: Vec<u32> = (0..64).collect();
        assert_eq!(engine.cached_tokens_for(&prompt).cached_tokens, 0);
        let mut rx = submit(&engine, "a", prompt.clone());
        while let Some(event) = tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await
            .expect("events")
        {
            if matches!(event, GenEvent::Done { .. }) {
                break;
            }
        }
        // The mirror is updated at pass end, just before the token is sent.
        let truth = engine.cached_tokens_for(&prompt);
        assert_eq!(truth.block_size, 16);
        assert_eq!(
            (truth.cached_blocks, truth.cached_tokens),
            (3, 48),
            "all four blocks are cached; the last one is recomputed"
        );
        let longer: Vec<u32> = (0..80).collect();
        assert_eq!(engine.cached_tokens_for(&longer).cached_tokens, 64);
    }

    #[test]
    fn prefill_first_pass_holds_decoders() {
        let p = EngineParams {
            prefill_first: true,
            ..Default::default()
        };
        let mut st = SchedulerState::new();
        let (r1, mut rx1) = req("decoder", vec![1; 32], 8);
        st.enqueue(r1, &p);
        st.step(&p); // prefill + first token
        st.step(&p); // a decode pass
        while rx1.try_recv().is_ok() {}
        let (r2, _rx2) = req("arrival", vec![2; 32], 8);
        st.enqueue(r2, &p);
        let step = st.step(&p); // a pass with prefill: prefill only
        for (tx, ev) in step.sends {
            let _ = tx.send(ev);
        }
        assert!(
            rx1.try_recv().is_err(),
            "the decoder gets no token in a prefill pass"
        );
        let step = st.step(&p); // no prefill left: everyone decodes
        for (tx, ev) in step.sends {
            let _ = tx.send(ev);
        }
        assert!(rx1.try_recv().is_ok(), "the decoder resumes afterwards");
    }
}
