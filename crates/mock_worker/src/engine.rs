use std::{
    collections::{hash_map::Entry, BTreeSet, HashMap, HashSet, VecDeque},
    hash::{BuildHasherDefault, Hasher},
    io,
    pin::Pin,
    sync::{
        atomic::{AtomicBool, AtomicU16, AtomicU32, AtomicU64, AtomicUsize, Ordering},
        Arc, Mutex, MutexGuard, OnceLock, RwLock,
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use futures::{stream, Stream, StreamExt};
use smg_grpc_client::common_proto as common;
use tokio::sync::{broadcast, mpsc, oneshot, watch, Notify};
use tonic::Status;

use crate::engine_tiers::{coalesce, BlockCopies, HostTier, TierParams};

type Instant = tokio::time::Instant;

pub(crate) const MAX_TIMING_MS: f64 = 86_400_000.0;
const MAX_TIMING_DURATION: Duration = Duration::from_secs(86_400);

pub(crate) fn check_nonneg_timing_ms(name: &str, value: f64) -> Result<f64, String> {
    if value.is_finite() && (0.0..=MAX_TIMING_MS).contains(&value) {
        Ok(value)
    } else {
        Err(format!(
            "{name} must be a finite number from 0 to {MAX_TIMING_MS}, got {value}"
        ))
    }
}

pub(crate) fn check_signed_timing_ms(name: &str, value: f64) -> Result<f64, String> {
    if value.is_finite() && (-MAX_TIMING_MS..=MAX_TIMING_MS).contains(&value) {
        Ok(value)
    } else {
        Err(format!(
            "{name} must be a finite number from -{MAX_TIMING_MS} to {MAX_TIMING_MS}, got {value}"
        ))
    }
}

fn ms_to_duration(ms: f64) -> Duration {
    if ms.is_nan() || ms <= 0.0 {
        return Duration::ZERO;
    }
    if ms >= MAX_TIMING_MS {
        return MAX_TIMING_DURATION;
    }
    Duration::try_from_secs_f64(ms / 1000.0).unwrap_or(MAX_TIMING_DURATION)
}

#[derive(Clone, Debug, PartialEq)]
pub enum TimingModel {
    /// Prefill `a + b·T + c·T²` ms with `T` the uncached tokens of the pass; decode
    /// `max(1, a + b·u + c·u²)` ms with `u` the KV utilisation of the decoding requests (their
    /// context tokens over capacity).
    Polynomial { prefill: [f64; 3], decode: [f64; 3] },
    Linear {
        prefill_tps: f64,
        decode_base_ms: f64,
        decode_per_req_ms: f64,
    },
    Calibrated {
        table: Vec<(f64, f64)>,
        pass_intercept_ms: f64,
        pass_ms_per_token: f64,
        decode: [f64; 3],
        decode_table: Option<Vec<(f64, f64)>>,
    },
}

impl TimingModel {
    pub const POLY_PREFILL: [f64; 3] = [16.501_42, 1.518_344e-2, 4.209_989e-7];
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

    pub(crate) fn fitted(c: &Calibration) -> Self {
        match (&c.prefill_table, c.prefill_pass) {
            (Some(table), pass) if table.len() >= 2 => {
                let (pass_intercept_ms, pass_ms_per_token) = pass.unwrap_or_else(|| {
                    let n = table.len();
                    let dx = table[n - 1].0 - table[n - 2].0;
                    let slope = if dx > 0.0 {
                        (table[n - 1].1 - table[n - 2].1) / dx
                    } else {
                        0.0
                    };
                    (table[0].1, slope.max(0.0))
                });
                Self::Calibrated {
                    table: table.clone(),
                    pass_intercept_ms,
                    pass_ms_per_token,
                    decode: c.decode,
                    decode_table: c.decode_table.clone(),
                }
            }
            _ => Self::Polynomial {
                prefill: c.prefill,
                decode: c.decode,
            },
        }
    }

    pub(crate) fn reads_utilisation(&self) -> bool {
        match self {
            Self::Polynomial { .. } => true,
            Self::Linear { .. } => false,
            Self::Calibrated { decode_table, .. } => decode_table.is_none(),
        }
    }

    fn table_ms(table: &[(f64, f64)], x: f64) -> f64 {
        let Some(first) = table.first() else {
            return 0.0;
        };
        if x <= first.0 || table.len() == 1 {
            return first.1;
        }
        for w in table.windows(2) {
            let ((x0, y0), (x1, y1)) = (w[0], w[1]);
            if x <= x1 {
                return y0 + (y1 - y0) * (x - x0) / (x1 - x0).max(f64::EPSILON);
            }
        }
        let n = table.len();
        let ((x0, y0), (x1, y1)) = (table[n - 2], table[n - 1]);
        let slope = ((y1 - y0) / (x1 - x0).max(f64::EPSILON)).max(0.0);
        y1 + slope * (x - x1)
    }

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
                decode: [a, b, c],
                decode_table,
                ..
            } => {
                if let Some(table) = decode_table.as_deref() {
                    return Self::table_ms(table, batch as f64).max(0.0);
                }
                let u = (active_tokens as f64 / capacity_tokens.max(1) as f64).min(1.0);
                (a + b * u + c * u * u).max(1.0)
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Calibration {
    pub prefill: [f64; 3],
    pub decode: [f64; 3],
    pub prefill_table: Option<Vec<(f64, f64)>>,
    pub prefill_pass: Option<(f64, f64)>,
    pub decode_table: Option<Vec<(f64, f64)>>,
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
        let poly = |keys: [&'static str; 3],
                    names: [&str; 3]|
         -> Result<(&'static str, [f64; 3]), String> {
            let (key, node) = keys
                .iter()
                .find_map(|&k| v.get(k).map(|node| (k, node)))
                .ok_or_else(|| format!("missing {}", keys[0]))?;
            if let Some(arr) = node.as_array() {
                let got: Vec<f64> = arr.iter().filter_map(serde_json::Value::as_f64).collect();
                return match got.as_slice() {
                    [a, b, c] => Ok((key, [*a, *b, *c])),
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
            Ok((key, out))
        };
        let prefill_table = Self::table_of(v)?;
        let decode_table = Self::decode_table_of(v)?;
        if decode_table.is_some() && prefill_table.is_none() {
            return Err(
                "decode_table_vs_batch_ms requires a prefill point table (prefill_table_ms) \
                 with at least two points"
                    .to_string(),
            );
        }
        let prefill_pass = match v
            .get("prefill_pass_ms")
            .map(|node| ("prefill_pass_ms", node))
            .or_else(|| {
                v.get("batched_prefill_ms")
                    .map(|node| ("batched_prefill_ms", node))
            }) {
            None => None,
            Some((key, node)) => match (
                node.get("intercept_ms").and_then(serde_json::Value::as_f64),
                node.get("ms_per_token").and_then(serde_json::Value::as_f64),
            ) {
                (Some(intercept), Some(per_token)) => Some((
                    check_signed_timing_ms(&format!("{key}.intercept_ms"), intercept)?,
                    check_nonneg_timing_ms(&format!("{key}.ms_per_token"), per_token)?,
                )),
                _ => {
                    return Err(format!("{key} needs numeric intercept_ms and ms_per_token"));
                }
            },
        };
        let (prefill_key, prefill) = poly(
            ["prefill_fit_ms", "prefill_ms", "prefill"],
            ["a_ms", "b_ms_per_token", "c_ms_per_token2"],
        )
        .or_else(|_| poly(["prefill_ms", "prefill", "prefill_fit_ms"], ["a", "b", "c"]))
        .or_else(|e| {
            if prefill_table.is_some() {
                Ok(("prefill", [0.0; 3]))
            } else {
                Err(e)
            }
        })?;
        for c in prefill {
            check_signed_timing_ms(prefill_key, c)?;
        }
        let decode_keys = ["decode_fit_vs_utilisation_ms", "decode_ms", "decode"];
        let (decode_key, decode) = poly(decode_keys, ["d_ms", "e_ms_per_u", "f_ms_per_u2"])
            .or_else(|_| poly(decode_keys, ["d", "e", "f"]))
            .or_else(|_| poly(decode_keys, ["a", "b", "c"]))
            .or_else(|e| {
                let absent = decode_keys.iter().all(|k| v.get(*k).is_none());
                if decode_table.is_some() && absent {
                    Ok(("decode", [0.0; 3]))
                } else {
                    Err(e)
                }
            })?;
        for c in decode {
            check_signed_timing_ms(decode_key, c)?;
        }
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
        let request_overhead_ms = match v
            .get("request_overhead_ms")
            .map(|node| ("request_overhead_ms", node))
            .or_else(|| {
                v.get("per_request_overhead_ms")
                    .map(|node| ("per_request_overhead_ms", node))
            }) {
            None => 0.0,
            Some((key, node)) => {
                let ms = node.as_f64().ok_or_else(|| {
                    format!("{key} must be a finite number from 0 to {MAX_TIMING_MS}, got {node}")
                })?;
                check_nonneg_timing_ms(key, ms)?
            }
        };
        Ok(Self {
            prefill,
            decode,
            prefill_table,
            prefill_pass,
            decode_table,
            kv_capacity_tokens,
            block_size,
            request_overhead_ms,
        })
    }

    fn decode_table_of(v: &serde_json::Value) -> Result<Option<Vec<(f64, f64)>>, String> {
        const KEY: &str = "decode_table_vs_batch_ms";
        let Some(node) = v.get(KEY) else {
            return Ok(None);
        };
        let rows = node
            .as_array()
            .ok_or_else(|| format!("{KEY} must be an array of [batch, ms] pairs"))?;
        let mut points = Vec::with_capacity(rows.len());
        for (i, row) in rows.iter().enumerate() {
            let pair = row
                .as_array()
                .filter(|pair| pair.len() == 2)
                .ok_or_else(|| format!("{KEY}[{i}] must be a two-number [batch, ms] pair"))?;
            let (Some(batch), Some(ms)) = (pair[0].as_f64(), pair[1].as_f64()) else {
                return Err(format!("{KEY}[{i}] must be two finite numbers"));
            };
            if !(batch.is_finite() && batch >= 1.0) {
                return Err(format!("{KEY}[{i}] batch must be >= 1, got {batch}"));
            }
            check_nonneg_timing_ms(&format!("{KEY}[{i}] time"), ms)?;
            points.push((batch, ms + 0.0));
        }
        if points.len() < 2 {
            return Err(format!("{KEY} needs at least two [batch, ms] points"));
        }
        points.sort_by(|a, b| a.0.total_cmp(&b.0));
        if let Some(dup) = points.windows(2).find(|w| w[0].0 == w[1].0) {
            return Err(format!("{KEY} has repeated batch {}", dup[0].0));
        }
        Ok(Some(points))
    }

    fn table_of(v: &serde_json::Value) -> Result<Option<Vec<(f64, f64)>>, String> {
        let mut points: Vec<(f64, f64)> = Vec::new();
        let key;
        if let Some(rows) = v
            .get("prefill_table_ms")
            .and_then(serde_json::Value::as_array)
        {
            key = "prefill_table_ms";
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
            key = "prefill_points";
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
            key = "prefill_points_ms";
            for (tokens, entry) in map {
                let ms = entry
                    .get("median_ms")
                    .and_then(serde_json::Value::as_f64)
                    .or_else(|| entry.as_f64());
                if let (Some(t), Some(ms)) =
                    (tokens.parse::<f64>().ok().filter(|t| t.is_finite()), ms)
                {
                    points.push((t, ms));
                }
            }
        } else {
            return Ok(None);
        }
        for &(_, ms) in &points {
            check_nonneg_timing_ms(key, ms)?;
        }
        if points.len() < 2 {
            return Ok(None);
        }
        points.sort_by(|a, b| a.0.total_cmp(&b.0));
        if let Some(dup) = points.windows(2).find(|w| w[0].0 == w[1].0) {
            return Err(format!("{key} has repeated token count {}", dup[0].0 + 0.0));
        }
        Ok(Some(points))
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OutputSeed {
    #[default]
    RequestId,
    Prompt,
}

#[derive(Clone, Debug)]
pub struct EngineParams {
    pub timing: TimingModel,
    pub max_batched_tokens: u32,
    pub max_running: usize,
    pub kv_capacity_tokens: u64,
    pub decode_reference_tokens: Option<u64>,
    pub block_size: u32,
    pub prefix_hit_step: Option<u32>,
    pub prefix_cache: bool,
    pub prefill_first: bool,
    pub prefill_plan_ahead: bool,
    pub reserve_full_isl: bool,
    pub output_seed: OutputSeed,
    pub request_overhead_ms: f64,
    pub kv_broadcast_capacity: usize,
    pub kv_replay_capacity: usize,
    pub output_prefix: Vec<u32>,
    pub output_table: Option<Arc<[u32]>>,
    pub dp_rank: i32,
    pub kv_cache_groups: Vec<KvCacheGroup>,
    pub pass_time_scale: f64,
    pub global_l3_blocks: u64,
    pub global_l3_ms_per_token: f64,
    pub tiers: TierParams,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvCacheGroup {
    pub kind: String,
    pub sliding_window: u32,
}

impl KvCacheGroup {
    pub const MAIN_KINDS: [&'static str; 3] =
        ["full_attention", "mla_attention", "sink_full_attention"];
    pub const WINDOW_KINDS: [&'static str; 2] = ["sliding_window", "sliding_window_mla"];
    pub const UNWINDOWED_KINDS: [&'static str; 4] = [
        "full_attention",
        "mla_attention",
        "sink_full_attention",
        "mamba",
    ];
    pub const KINDS_HELP: &'static str = "full_attention, mla_attention, sink_full_attention, \
                                          sliding_window:<tokens>, sliding_window_mla:<tokens>, mamba";

    pub fn full_attention() -> Self {
        Self {
            kind: "full_attention".to_string(),
            sliding_window: 0,
        }
    }

    pub fn main_index(groups: &[KvCacheGroup]) -> usize {
        groups.iter().position(Self::is_main).unwrap_or(0)
    }

    fn is_main(&self) -> bool {
        Self::MAIN_KINDS.contains(&self.kind.as_str())
    }

    pub(crate) fn is_single_main(groups: &[Self]) -> bool {
        matches!(
            groups,
            [group] if Self::MAIN_KINDS.contains(&group.kind.as_str())
        )
    }

    pub(crate) fn validate(groups: &[Self]) -> Result<(), String> {
        if !(1..=8).contains(&groups.len()) {
            return Err(format!("takes one to eight groups, got {}", groups.len()));
        }
        let main = groups.iter().try_fold(0usize, |m, g| {
            let k = g.kind.as_str();
            let w = Self::WINDOW_KINDS.contains(&k);
            match (w, Self::UNWINDOWED_KINDS.contains(&k), g.sliding_window > 0) {
                (false, false, _) => Err(format!("unknown cache group kind {k:?}")),
                (w, _, has) if w != has => Err(format!("invalid sliding_window for {k}")),
                _ => Ok(m + usize::from(Self::MAIN_KINDS.contains(&k))),
            }
        })?;
        let first = groups[0].kind.as_str();
        let (m, w) = (Self::MAIN_KINDS.join(", "), Self::WINDOW_KINDS.join(", "));
        match (main, Self::WINDOW_KINDS.contains(&first)) {
            (2.., _) => Err(format!(
                "at most one group is the main-attention group (one of {m}), at any index; got {main}"
            )),
            (0, false) => Err(format!(
                "a model without a main-attention group starts with a window group (one of {w}), not {first}"
            )),
            _ => Ok(()),
        }
    }

    fn window_blocks(&self, block_size: usize) -> usize {
        let window = self.sliding_window.max(1) as usize;
        (window - 1).div_ceil(block_size.max(1))
    }

    fn retains(
        &self,
        index: usize,
        resend_boundary: usize,
        extension_boundary: usize,
        block_size: usize,
    ) -> bool {
        match self.kind.as_str() {
            "sliding_window" | "sliding_window_mla" => {
                let need = self.window_blocks(block_size);
                let in_tail =
                    |boundary: usize| index < boundary && index >= boundary.saturating_sub(need);
                in_tail(resend_boundary) || in_tail(extension_boundary)
            }
            "mamba" => {
                resend_boundary.checked_sub(1) == Some(index)
                    || extension_boundary.checked_sub(1) == Some(index)
            }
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
            prefix_hit_step: None,
            prefix_cache: true,
            prefill_first: false,
            prefill_plan_ahead: false,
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
            tiers: TierParams::default(),
        }
    }
}

impl EngineParams {
    pub(crate) fn capacity_blocks(&self) -> u64 {
        (self.kv_capacity_tokens / u64::from(self.block_size.max(1))).max(1)
    }

    pub(crate) fn reported_kv_pages(&self) -> u64 {
        if self.kv_capacity_tokens > 0 {
            self.capacity_blocks()
        } else {
            0
        }
    }
}

pub struct NewRequest {
    pub request_id: String,
    /// The prompt's token ids (gRPC supplies real ids from the gateway's
    /// tokenizer; HTTP supplies synthetic ids derived from the prompt text).
    pub prompt_token_ids: Vec<u32>,
    pub max_new: u32,
    pub choice: u32,
    pub events: mpsc::UnboundedSender<GenEvent>,
}

/// One multimodal item: its identifier and the placeholder tokens it covers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockMedia {
    pub identifier: String,
    pub offset: usize,
    pub length: usize,
}

/// One LoRA adapter: its name and, when it fits in `i64`, its numeric id.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdapterNamespace {
    pub id: Option<i64>,
    pub name: String,
}

/// What besides the cache salt keeps a request's blocks apart from others of the same tokens.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RequestNamespace {
    /// The adapter's id and name. An empty name counts as no adapter.
    pub lora: Option<AdapterNamespace>,
    /// In offset order, as vLLM sends them.
    pub media: Vec<BlockMedia>,
}

impl RequestNamespace {
    fn adapter(&self) -> Option<&AdapterNamespace> {
        self.lora.as_ref().filter(|lora| !lora.name.is_empty())
    }

    /// The items that overlap the block at `start`, each with its offset from `start`.
    fn media_in(&self, start: usize, block_size: usize) -> impl Iterator<Item = (&str, i64)> {
        let end = start.saturating_add(block_size);
        self.media
            .iter()
            .filter(move |media| {
                media.length > 0
                    && media.offset < end
                    && media.offset.saturating_add(media.length) > start
            })
            .map(move |media| {
                let offset = media.offset as i64 - start as i64;
                (media.identifier.as_str(), offset)
            })
    }
}

/// A rank's load as TokenSpeed states it on each batch. `kv_total_pages == 0` (`Default`)
/// means no load (`load: None`); otherwise `kv_active_pages <= kv_total_pages`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PassLoad {
    pub num_running: u64,
    pub num_waiting: u64,
    pub kv_active_pages: u64,
    pub kv_total_pages: u64,
}

/// All events emitted in one scheduler pass for a pass-batched consumer, in scheduler order,
/// paired with that pass's pre-retirement load.
pub(crate) struct PassBatch {
    pub events: Vec<(u64, GenEvent)>,
    pub pass_load: PassLoad,
}

/// Drop guard keeping a pass-batched request alive on the engine; dropping it marks the
/// request closed so `reap_closed` and `step_pass` release its slot and blocks at once.
pub(crate) struct PassLease(Arc<AtomicBool>);

#[cfg(test)]
impl PassLease {
    pub(crate) fn dummy_for_test() -> Self {
        Self(Arc::new(AtomicBool::new(false)))
    }
}

impl Drop for PassLease {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

/// Rank-wide receiver of per-pass batches; dropping it marks every pass-batched request on
/// this engine closed at once. It ends when the engine's actor does, which drops batches still
/// waiting out `request_overhead_ms`, so hold an `Engine` handle until the last batch is read.
pub(crate) struct PassReceiver {
    rx: mpsc::UnboundedReceiver<PassBatch>,
    closed: Arc<AtomicBool>,
}

impl PassReceiver {
    pub(crate) async fn recv(&mut self) -> Option<PassBatch> {
        self.rx.recv().await
    }
}

impl Drop for PassReceiver {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::Release);
    }
}

#[derive(Clone)]
struct PassSink {
    seq: u64,
    req_closed: Arc<AtomicBool>,
    rx_closed: Arc<AtomicBool>,
}

#[derive(Clone)]
enum EventSink {
    Plain(mpsc::UnboundedSender<GenEvent>),
    Pass(PassSink),
}

enum DeliverItem {
    Plain(mpsc::UnboundedSender<GenEvent>, GenEvent),
    Pass(mpsc::WeakUnboundedSender<PassBatch>, PassBatch),
}

#[cfg(test)]
#[derive(Debug)]
struct SendClosed;

impl EventSink {
    fn is_closed(&self) -> bool {
        match self {
            Self::Plain(tx) => tx.is_closed(),
            Self::Pass(sink) => {
                sink.req_closed.load(Ordering::Acquire) || sink.rx_closed.load(Ordering::Acquire)
            }
        }
    }

    #[cfg(test)]
    fn send(&self, ev: GenEvent) -> Result<(), SendClosed> {
        match self {
            Self::Plain(tx) => tx.send(ev).map_err(|_| SendClosed),
            Self::Pass(_) => Ok(()),
        }
    }
}

struct QueuedRequest {
    request_id: String,
    prompt_token_ids: Vec<u32>,
    max_new: u32,
    choice: u32,
    events: EventSink,
}

impl From<NewRequest> for QueuedRequest {
    fn from(req: NewRequest) -> Self {
        let NewRequest {
            request_id,
            prompt_token_ids,
            max_new,
            choice,
            events,
        } = req;
        Self {
            request_id,
            prompt_token_ids,
            max_new,
            choice,
            events: EventSink::Plain(events),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SchedKind {
    Queued,
    Scheduled,
    Preempted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SchedEvent {
    pub kind: SchedKind,
    pub at: Instant,
}

#[derive(Clone, Debug)]
pub enum GenEvent {
    Token {
        token_id: u32,
        prompt_tokens: u32,
        cached_tokens: u32,
        scheduling: Vec<SchedEvent>,
    },
    Done {
        finish_reason: &'static str,
        prompt_tokens: u32,
        completion_tokens: u32,
        cached_tokens: u32,
        scheduling: Vec<SchedEvent>,
    },
}

impl GenEvent {
    fn shift_scheduling(&mut self, offset: Duration) {
        let (Self::Token { scheduling, .. } | Self::Done { scheduling, .. }) = self;
        for event in scheduling {
            event.at += offset;
        }
    }
}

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
    pub prefill_throughput: Option<f64>,
    pub cache_hit_rate: f64,
    pub num_cached_blocks: i32,
    pub num_preemptions: i64,
    pub num_kv_batches: i64,
    /// `None` on the row of a worker that runs no engine: it holds requests and counts none.
    pub num_resident_tokens: Option<i64>,
}

fn next_incarnation(previous: u64) -> u64 {
    use std::hash::{BuildHasher, RandomState};
    Some(RandomState::new().hash_one(previous))
        .filter(|&id| id != 0 && id != previous)
        .unwrap_or_else(|| previous.wrapping_add(1).max(1))
}

#[cfg(test)]
#[derive(Default)]
struct ReapTest {
    scans: AtomicU64,
    on_send: Mutex<Option<Box<dyn FnOnce() + Send>>>,
    on_scan: Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

#[cfg(test)]
fn run_reap_hook(slot: &Mutex<Option<Box<dyn FnOnce() + Send>>>) {
    if let Some(hook) = slot.lock().unwrap_or_else(|p| p.into_inner()).take() {
        hook();
    }
}

#[cfg(test)]
thread_local! {
    static REAP_IN_SCAN: std::cell::RefCell<Option<Box<dyn FnOnce() + Send>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
struct InScanHook;

#[cfg(test)]
impl InScanHook {
    fn arm(slot: &Mutex<Option<Box<dyn FnOnce() + Send>>>) -> Self {
        let hook = slot.lock().unwrap_or_else(|p| p.into_inner()).take();
        REAP_IN_SCAN.with(|cell| *cell.borrow_mut() = hook);
        Self
    }

    fn fire() {
        if let Some(hook) = REAP_IN_SCAN.with(|cell| cell.borrow_mut().take()) {
            hook();
        }
    }
}

#[cfg(test)]
impl Drop for InScanHook {
    fn drop(&mut self) {
        REAP_IN_SCAN.with(|cell| *cell.borrow_mut() = None);
    }
}

struct EngineShared {
    snapshot: RwLock<PublishedLoad>,
    kv_tx: broadcast::Sender<Published>,
    publish_tx: mpsc::UnboundedSender<(Published, Instant)>,
    deliver_tx: mpsc::UnboundedSender<(Instant, DeliverItem)>,
    kv_replay: Mutex<VecDeque<Arc<common::KvEventBatch>>>,
    kv_incarnation: AtomicU64,
    dp_rank: i32,
    prefix_cache: bool,
    block_size: u32,
    prefix_hit_step: Option<u32>,
    kv_cache_groups: Vec<KvCacheGroup>,
    global_l3: bool,
    name: String,
    oracle_retired: AtomicBool,
    cache_mirror: RwLock<KeyMap<u8>>,
    /// Locked only while `cache_mirror` is, so that a reader of both sees one pass.
    host_mirror: RwLock<KeyMap<u8>>,
    faults: Faults,
    cut_streams: watch::Sender<u64>,
    resume: Notify,
    resumed: Notify,
    output_clock: Instant,
    last_output_ms: AtomicU64,
    in_flight: AtomicUsize,
    reap_pending: AtomicBool,
    #[cfg(test)]
    abort_mirror_wait: AtomicBool,
    #[cfg(test)]
    reap_test: ReapTest,
}

impl EngineShared {
    fn new(
        params: &EngineParams,
        name: String,
        kv_tx: broadcast::Sender<Published>,
        publish_tx: mpsc::UnboundedSender<(Published, Instant)>,
        deliver_tx: mpsc::UnboundedSender<(Instant, DeliverItem)>,
    ) -> Self {
        Self {
            snapshot: RwLock::new(PublishedLoad::idle(params)),
            kv_tx,
            publish_tx,
            deliver_tx,
            kv_replay: Mutex::new(VecDeque::new()),
            kv_incarnation: AtomicU64::new(next_incarnation(0)),
            dp_rank: params.dp_rank,
            prefix_cache: params.prefix_cache,
            block_size: params.block_size,
            prefix_hit_step: params.prefix_hit_step,
            kv_cache_groups: params.kv_cache_groups.clone(),
            global_l3: params.prefix_cache && params.global_l3_blocks > 0,
            name,
            oracle_retired: AtomicBool::new(false),
            cache_mirror: RwLock::new(KeyMap::default()),
            host_mirror: RwLock::new(KeyMap::default()),
            faults: Faults::default(),
            cut_streams: watch::channel(0).0,
            resume: Notify::new(),
            resumed: Notify::new(),
            output_clock: Instant::now(),
            last_output_ms: AtomicU64::new(0),
            in_flight: AtomicUsize::new(0),
            reap_pending: AtomicBool::new(false),
            #[cfg(test)]
            abort_mirror_wait: AtomicBool::new(false),
            #[cfg(test)]
            reap_test: ReapTest::default(),
        }
    }

    fn note_output(&self) {
        let millis = u64::try_from(self.output_clock.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.last_output_ms.store(millis, Ordering::Relaxed);
    }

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
            // Replaced under its own instant, so no report states a count before it was published.
            Some(last) if kept > 1 && millis(last.0) == millis(now) => *last = (now, published),
            _ => history.push_back((now, published)),
        }
    }

    /// The device's match, what Host adds past it, and whether both are aligned to the hit step.
    fn match_tiers(&self, keys: &[u64], prompt_len: Option<u32>) -> (usize, usize, bool) {
        if !self.prefix_cache {
            return (0, 0, true);
        }
        let mirror = self.cache_mirror.read().unwrap_or_else(|p| p.into_inner());
        let host = self.host_mirror.read().unwrap_or_else(|p| p.into_inner());
        let main = keys.iter().take_while(|k| mirror.contains_key(k)).count();
        let unrecorded = unrecorded_mask(&self.kv_cache_groups);
        let (local, aligned) = match_blocks_in_groups(
            main,
            keys,
            prompt_len,
            &self.kv_cache_groups,
            self.block_size,
            self.prefix_hit_step,
            |key| mirror.get(&key).copied().unwrap_or(unrecorded),
        );
        let g = &self.kv_cache_groups[..];
        let spec = (g, self.block_size, self.prefix_hit_step);
        let mask = |k| mirror.get(&k).copied().unwrap_or(0) | host.get(&k).copied().unwrap_or(0);
        let r = past_device(!host.is_empty(), (local, keys, prompt_len), spec, mask);
        (local, r, aligned)
    }
}

fn rw_read<T>(lock: &RwLock<T>) -> std::sync::RwLockReadGuard<'_, T> {
    lock.read().unwrap_or_else(|p| p.into_inner())
}

fn rw_write<T>(lock: &RwLock<T>) -> std::sync::RwLockWriteGuard<'_, T> {
    lock.write().unwrap_or_else(|p| p.into_inner())
}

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

/// What the fault hooks set and count for the KV publisher, behind one lock: a batch's drop is
/// decided once, and a status reads the counters of one moment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Armed {
    pub pending: u32,
    pub taken: u64,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct ControlState {
    /// The generation and the sequence it starts at.
    pub generation: (u64, u64),
    pub cap: Option<usize>,
    pub unreplayable: Armed,
    pub replayable: Armed,
    pub replay: Armed,
    no_pause: bool,
    pub group: u64,
}

pub(crate) fn locked(controls: &Mutex<ControlState>) -> MutexGuard<'_, ControlState> {
    controls.lock().unwrap_or_else(|p| p.into_inner())
}

/// Uses up one armed drop, if one is left.
pub(crate) fn take_armed(a: &mut Armed) -> bool {
    let take = a.pending > 0;
    (a.pending, a.taken) = (a.pending.saturating_sub(1), a.taken + u64::from(take));
    take
}

#[derive(Default)]
struct Faults {
    duplicate_batches: AtomicU32,
    duplicated_total: AtomicU64,
    swap_pairs: AtomicU32,
    swapped_total: AtomicU64,
    swap_held: Mutex<Option<(Published, Instant)>>,
    stream_cuts: AtomicU64,
    delay_ms: AtomicU64,
    admit_delay_ms: AtomicU64,
    admit_per_sec: AtomicU64,
    admit_next: tokio::sync::Mutex<Option<Instant>>,
    paused: AtomicBool,
    load_fail_status: AtomicU16,
    load_muted: AtomicBool,
    controls: Arc<Mutex<ControlState>>,
    restart_notice: AtomicBool,
    fail: Mutex<Option<RequestFault>>,
    failed_total: AtomicU64,
    cut_total: Arc<AtomicU64>,
    stalled_total: AtomicU64,
    cold_shape_ms: AtomicU64,
    load_lag_ms: AtomicU64,
    load_history: Mutex<VecDeque<(Instant, PublishedLoad)>>,
    load_frozen: AtomicBool,
    load_standing: Mutex<Option<LoadSnapshot>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ErrorCause {
    pub code: String,
    pub message: String,
    pub retryable: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestFault {
    /// 0 serves the request after the stall.
    pub status: u16,
    pub stall: Duration,
    pub after_tokens: Option<u32>,
    pub finish_error: bool,
    pub error: Option<ErrorCause>,
    pub scope: FaultScope,
}

/// The fault as an engine arms it, `None` for one that would do nothing.
pub(crate) fn check_fault(mut f: RequestFault) -> Result<Option<RequestFault>, String> {
    check_status(f.status)?;
    f.after_tokens = f.after_tokens.or_else(|| f.finish_error.then_some(0));
    match (f.finish_error, f.status, f.after_tokens, &f.error, f.scope) {
        (false, 0, Some(_), ..) => Err("after_tokens needs a status to cut the stream with".into()),
        (.., Some(e), _) if e.code.is_empty() => Err("error_code must not be empty".into()),
        (false, 0, _, Some(_), _) => Err("error_code needs a status or finish=error".into()),
        (false, 0, None, None, _) if f.stall.is_zero() => Ok(None),
        (.., FaultScope::Requests(0)) => Err("count must be at least 1".into()),
        _ => Ok(Some(f)),
    }
}

fn invalid(why: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, why.into())
}

pub(crate) fn check_status(status: u16) -> Result<(), String> {
    let why = format!("status must be 0 or an error status (400-599), got {status}");
    matches!(status, 0 | 400..=599).then_some(()).ok_or(why)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultScope {
    Open,
    Requests(u32),
    Until(Instant),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Injected {
    pub status: u16,
    pub stall: Duration,
    pub after_tokens: Option<u32>,
    pub finish_error: bool,
    pub error: Option<ErrorCause>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FaultStatus {
    pub drop_pending: u32,
    pub drop_unreplayable_pending: u32,
    pub dropped_total: u64,
    pub dropped_unreplayable_total: u64,
    pub duplicate_pending: u32,
    pub duplicated_total: u64,
    pub swap_pending: u32,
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
    pub replay_page_cap: Option<usize>,
    pub replay_drop_pending: u32,
    pub replay_dropped_total: u64,
    pub fail: Option<RequestFault>,
    pub failed_total: u64,
    pub cut_total: u64,
    pub stalled_total: u64,
    pub cold_shape_ms: u64,
    pub load_lag_ms: u64,
    pub load_frozen: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheTruth {
    pub cached_tokens: u32,
    pub cached_blocks: u32,
    pub restored_tokens: u32,
    pub block_size: u32,
}

#[derive(Clone, Debug)]
pub(crate) struct Published {
    pub batch: Arc<common::KvEventBatch>,
    pub spans: Vec<(usize, Vec<u32>)>,
    pub dropped: bool,
    pub unreplayable: bool,
    pub generation: u64,
    pub place: Place,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Place {
    InTurn,
    Again,
    Ahead,
    Behind,
}

enum EngineMsg {
    Request(
        QueuedRequest,
        Option<Vec<u32>>,
        Option<String>,
        Option<Arc<RequestNamespace>>,
    ),
    Abort(String),
    ReapClosed,
    Reset,
    ResetPrefixCache {
        reset_running_requests: bool,
        ack: oneshot::Sender<bool>,
    },
    RestartPublisher(u64, oneshot::Sender<()>),
    #[cfg(test)]
    StopForTest,
}

#[derive(Clone, Debug)]
pub(crate) struct RequestRecord {
    pub seq: u64,
    pub request_id: String,
    pub worker: String,
    pub prompt_tokens: u32,
    pub cached_tokens: u32,
    pub restored_tokens: u32,
    pub oracle_tokens: u32,
    pub queued_ms: f64,
    pub running_at_admit: u32,
    pub waiting_at_admit: u32,
    pub admitted_unix_ms: u64,
}

fn fleet() -> &'static Mutex<Arc<Vec<Engine>>> {
    static FLEET: OnceLock<Mutex<Arc<Vec<Engine>>>> = OnceLock::new();
    FLEET.get_or_init(|| Mutex::new(Arc::new(Vec::new())))
}

static ORACLE_ONLY: OnceLock<Mutex<Arc<Vec<Engine>>>> = OnceLock::new();

fn oracle_only() -> &'static Mutex<Arc<Vec<Engine>>> {
    ORACLE_ONLY.get_or_init(|| Mutex::new(Arc::new(Vec::new())))
}

fn records() -> &'static Mutex<(u64, VecDeque<RequestRecord>)> {
    static RECORDS: OnceLock<Mutex<(u64, VecDeque<RequestRecord>)>> = OnceLock::new();
    RECORDS.get_or_init(|| Mutex::new((0, VecDeque::new())))
}

pub(crate) const RECORD_CAPACITY: usize = 500_000;

const PREFILL_RATE_TTL: Duration = Duration::from_secs(60);

const MAX_LOAD_LAG_MS: u64 = 60_000;

#[derive(Default)]
struct GlobalL3 {
    tick_of: KeyMap<u64>,
    lru: BTreeSet<(u64, u64)>,
    tick: u64,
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

    fn match_prefix(&self, keys: &[u64]) -> usize {
        keys.iter()
            .take_while(|k| self.tick_of.contains_key(k))
            .count()
    }

    fn write_pass(&mut self, keys: &[u64], restored_tokens: u32, capacity: u64) {
        self.restored_tokens += u64::from(restored_tokens);
        self.insert(keys, capacity);
    }

    fn stats(&self) -> (usize, u64) {
        (self.tick_of.len(), self.restored_tokens)
    }
}

fn global_l3() -> &'static Mutex<GlobalL3> {
    static L3: OnceLock<Mutex<GlobalL3>> = OnceLock::new();
    L3.get_or_init(|| Mutex::new(GlobalL3::default()))
}

pub(crate) fn global_l3_stats() -> (usize, u64) {
    let l3 = global_l3().lock().unwrap_or_else(|p| p.into_inner());
    l3.stats()
}

#[cfg(test)]
fn publish_to_global_l3(p: &EngineParams, inserted: &[(u64, u8)], restored_tokens: u32) {
    publish_to_global_l3_in(p, inserted, restored_tokens, global_l3());
}

fn publish_to_global_l3_in(
    p: &EngineParams,
    inserted: &[(u64, u8)],
    restored_tokens: u32,
    tier: &Mutex<GlobalL3>,
) {
    if !(p.prefix_cache && p.global_l3_blocks > 0) {
        return;
    }
    let keys: Vec<u64> = inserted.iter().map(|(key, _)| *key).collect();
    let mut l3 = tier.lock().unwrap_or_else(|p| p.into_inner());
    l3.write_pass(&keys, restored_tokens, p.global_l3_blocks);
}

fn finish_pass(state: &SchedulerState, step: &mut Step, params: &EngineParams) {
    publish_to_global_l3_in(params, &step.inserted, step.restored_tokens, state.l3);
    step.snapshot.num_waiting_uncached_tokens = state.waiting_uncached_tokens(params);
}

fn apply_mirror(mirror: &mut KeyMap<u8>, cleared: bool, evicted: &[u64], inserted: &[(u64, u8)]) {
    if cleared {
        mirror.clear();
    }
    for k in evicted {
        mirror.remove(k);
    }
    mirror.extend(inserted.iter().copied());
}

fn hit_step_blocks(block_size: u32, prefix_hit_step: Option<u32>) -> usize {
    let bs = block_size.max(1);
    prefix_hit_step.map_or(1, |step| (step / bs).max(1) as usize)
}

fn align_hit_blocks(blocks: usize, block_size: u32, prefix_hit_step: Option<u32>) -> usize {
    let step = hit_step_blocks(block_size, prefix_hit_step);
    (blocks / step) * step
}

/// Splits a prompt's reusable prefix into local and restored blocks: a prompt the match covers
/// recomputes its last block, the rest rounds down to the hit step, and restored blocks start
/// where the local match ends.
fn reuse_blocks(
    local: usize,
    restorable: usize,
    prompt_len: u32,
    block_size: u32,
    prefix_hit_step: Option<u32>,
) -> (usize, usize) {
    let bs = block_size.max(1);
    let total = local + restorable;
    let usable = if total > 0 && (total as u64) * u64::from(bs) >= u64::from(prompt_len) {
        total - 1
    } else {
        total
    };
    let reused = align_hit_blocks(usable, bs, prefix_hit_step);
    let cached = local.min(reused);
    (cached, reused - cached)
}

#[cfg(test)]
thread_local! {
    static L3_PREFIX_SCANS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn l3_match_prefix(keys: &[u64], local: usize, on: bool) -> usize {
    l3_match_prefix_in(keys, local, on, global_l3())
}

fn l3_match_prefix_in(keys: &[u64], local: usize, on: bool, tier: &Mutex<GlobalL3>) -> usize {
    if !on {
        return 0;
    }
    #[cfg(test)]
    L3_PREFIX_SCANS.set(L3_PREFIX_SCANS.get() + 1);
    tier.lock()
        .unwrap_or_else(|p| p.into_inner())
        .match_prefix(&keys[local..])
}

pub fn fleet_engines() -> Vec<Engine> {
    let list = fleet_shared();
    #[cfg(test)]
    FLEET_HANDLES_CLONED.set(FLEET_HANDLES_CLONED.get() + list.len());
    list.to_vec()
}

fn fleet_shared() -> Arc<Vec<Engine>> {
    Arc::clone(&fleet().lock().unwrap_or_else(|p| p.into_inner()))
}

pub(crate) fn oracle_only_engines() -> Vec<Engine> {
    oracle_only_shared().map_or_else(Vec::new, |list| list.to_vec())
}

fn oracle_only_shared() -> Option<Arc<Vec<Engine>>> {
    ORACLE_ONLY
        .get()
        .map(|m| Arc::clone(&m.lock().unwrap_or_else(|p| p.into_inner())))
}

#[cfg(test)]
thread_local! {
    static FLEET_HANDLES_CLONED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(crate) fn records_since(since: u64, limit: usize) -> Vec<RequestRecord> {
    let guard = records().lock().unwrap_or_else(|p| p.into_inner());
    page_since(&guard.1, since, limit)
}

fn page_since(ring: &VecDeque<RequestRecord>, since: u64, limit: usize) -> Vec<RequestRecord> {
    if limit == 0 {
        return Vec::new();
    }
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

pub(crate) fn unix_seconds() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

#[derive(Clone)]
pub struct Engine {
    tx: mpsc::UnboundedSender<EngineMsg>,
    shared: Arc<EngineShared>,
}

/// Retires and resumes an engine on drop so cancelled or detached work drains.
pub(crate) struct Retire(pub(crate) Option<Engine>);

impl Drop for Retire {
    fn drop(&mut self) {
        if let Some(e) = self.0.take() {
            e.retire_from_oracle();
            // Held across the resume, so a `pause` cannot land between the flag and the wake.
            let mut c = locked(e.controls());
            c.no_pause = true;
            e.resume();
        }
    }
}

static NEXT_GROUP: AtomicU64 = AtomicU64::new(1);

pub(crate) fn owner(name: &str) -> &str {
    let ok = |(_, r): &(&str, &str)| !r.is_empty() && r.bytes().all(|b| b.is_ascii_digit());
    name.rsplit_once(":r").filter(ok).map_or(name, |(w, _)| w)
}

pub type KvEventStream = Pin<Box<dyn Stream<Item = Result<common::KvEventBatch, Status>> + Send>>;

impl Engine {
    fn sibling_group(list: &[Self], name: &str) -> Option<u64> {
        let w = owner(name);
        let same = (name != w).then(|| list.iter().rev().filter(|x| owner(x.name()) == w))?;
        let top = locked(same.clone().next()?.controls()).group;
        let mut group = same.take_while(|x| locked(x.controls()).group == top);
        let live = group.clone().any(Self::is_live);
        (live && !group.any(|x| x.name() == name || x.name() == w)).then_some(top)
    }

    pub fn spawn(params: EngineParams) -> Engine {
        Self::spawn_named(params, String::new(), false)
    }

    pub fn spawn_named(params: EngineParams, name: String, register: bool) -> Engine {
        Self::spawn_inner(params, name, register, None)
    }

    #[expect(
        clippy::disallowed_methods,
        reason = "engine actor self-terminates when its request channel closes"
    )]
    fn spawn_inner(
        params: EngineParams,
        name: String,
        register: bool,
        pass_tx: Option<mpsc::UnboundedSender<PassBatch>>,
    ) -> Engine {
        let (tx, rx) = mpsc::unbounded_channel();
        let (kv_tx, _) = broadcast::channel(params.kv_broadcast_capacity.max(1));
        let (publish_tx, publish_rx) = mpsc::unbounded_channel();
        let (deliver_tx, deliver_rx) = mpsc::unbounded_channel();
        let shared = Arc::new(EngineShared::new(
            &params,
            name,
            kv_tx.clone(),
            publish_tx,
            deliver_tx,
        ));
        tokio::spawn(publish(publish_rx, kv_tx, Arc::downgrade(&shared)));
        tokio::spawn(deliver(deliver_rx));
        tokio::spawn(run(params, rx, shared.clone(), pass_tx));
        let engine = Engine { tx, shared };
        if register {
            let mut list = fleet().lock().unwrap_or_else(|p| p.into_inner());
            locked(engine.controls()).group = Self::sibling_group(&list, engine.name())
                .unwrap_or_else(|| NEXT_GROUP.fetch_add(1, Ordering::Relaxed));
            Arc::make_mut(&mut list).push(engine.clone());
        }
        engine
    }

    pub(crate) fn register_group<'a>(engines: impl IntoIterator<Item = &'a Engine>) {
        let mut list = fleet().lock().unwrap_or_else(|p| p.into_inner());
        let g = NEXT_GROUP.fetch_add(1, Ordering::Relaxed);
        for e in engines {
            locked(e.controls()).group = g;
            Arc::make_mut(&mut list).push(e.clone());
        }
    }

    pub(crate) fn spawn_named_for_pass(
        params: EngineParams,
        name: String,
        register: bool,
    ) -> (Engine, PassReceiver) {
        let (pass_tx, pass_rx) = mpsc::unbounded_channel();
        let engine = Self::spawn_inner(params, name, register, Some(pass_tx));
        let receiver = PassReceiver {
            rx: pass_rx,
            closed: Arc::new(AtomicBool::new(false)),
        };
        (engine, receiver)
    }

    #[cfg(test)]
    pub(crate) fn spawn_oracle_only(params: EngineParams, name: String) -> Engine {
        let engine = Self::spawn_named(params, name, false);
        let mut list = oracle_only().lock().unwrap_or_else(|p| p.into_inner());
        Arc::make_mut(&mut list).push(engine.clone());
        engine
    }

    pub(crate) fn spawn_oracle_only_for_pass(
        params: EngineParams,
        name: String,
    ) -> (Engine, PassReceiver) {
        let (engine, receiver) = Self::spawn_named_for_pass(params, name, false);
        let mut list = oracle_only().lock().unwrap_or_else(|p| p.into_inner());
        Arc::make_mut(&mut list).push(engine.clone());
        (engine, receiver)
    }

    pub fn submit(&self, req: NewRequest) {
        self.submit_keyed_salted(req, None, None);
    }

    pub fn submit_salted(&self, req: NewRequest, cache_salt: Option<String>) {
        self.submit_keyed_salted(req, None, cache_salt);
    }

    pub fn submit_partitioned(
        &self,
        req: NewRequest,
        cache_salt: Option<String>,
        namespace: Option<Arc<RequestNamespace>>,
    ) {
        let cache_salt = normalize_salt(cache_salt);
        let _ = self
            .tx
            .send(EngineMsg::Request(req.into(), None, cache_salt, namespace));
    }

    pub(crate) fn submit_keyed(&self, req: NewRequest, key_token_ids: Option<Vec<u32>>) {
        self.submit_keyed_salted(req, key_token_ids, None);
    }

    pub(crate) fn submit_keyed_salted(
        &self,
        req: NewRequest,
        key_token_ids: Option<Vec<u32>>,
        cache_salt: Option<String>,
    ) {
        let _ = self.tx.send(EngineMsg::Request(
            req.into(),
            key_token_ids,
            normalize_salt(cache_salt),
            None,
        ));
    }

    pub(crate) fn submit_for_pass(
        &self,
        request_id: String,
        prompt_token_ids: Vec<u32>,
        max_new: u32,
        seq: u64,
        pass_rx: &PassReceiver,
    ) -> PassLease {
        let req_closed = Arc::new(AtomicBool::new(false));
        let lease = PassLease(Arc::clone(&req_closed));
        let _ = self.tx.send(EngineMsg::Request(
            QueuedRequest {
                request_id,
                prompt_token_ids,
                max_new,
                choice: 0,
                events: EventSink::Pass(PassSink {
                    seq,
                    req_closed,
                    rx_closed: Arc::clone(&pass_rx.closed),
                }),
            },
            None,
            None,
            None,
        ));
        lease
    }

    pub(crate) fn reap_closed(&self) {
        // A pending reap scans queued entries; closed requests arriving behind it are skipped.
        if !self.shared.reap_pending.swap(true, Ordering::AcqRel) {
            #[cfg(test)]
            run_reap_hook(&self.shared.reap_test.on_send);
            let _ = self.tx.send(EngineMsg::ReapClosed);
        }
    }

    #[cfg(test)]
    pub(crate) fn set_on_reap_send(&self, hook: impl FnOnce() + Send + 'static) {
        *self.shared.reap_test.on_send.lock().unwrap() = Some(Box::new(hook));
    }

    pub(crate) fn abort(&self, request_id: String) {
        let _ = self.tx.send(EngineMsg::Abort(request_id));
    }

    pub(crate) fn retire_from_oracle(&self) {
        self.shared.oracle_retired.store(true, Ordering::Release);
        if let Some(list) = ORACLE_ONLY.get() {
            let mut guard = list.lock().unwrap_or_else(|p| p.into_inner());
            if guard.iter().any(|e| Arc::ptr_eq(&e.shared, &self.shared)) {
                Arc::make_mut(&mut guard).retain(|e| !Arc::ptr_eq(&e.shared, &self.shared));
            }
        }
    }

    pub(crate) fn is_live(&self) -> bool {
        !self.shared.oracle_retired.load(Ordering::Acquire) && !self.tx.is_closed()
    }

    pub(crate) fn clock(&self) -> Instant {
        self.shared.output_clock
    }

    #[cfg(test)]
    pub(crate) fn in_flight(&self) -> usize {
        self.shared.in_flight.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn stop_for_test(&self) {
        let _ = self.tx.send(EngineMsg::StopForTest);
    }

    pub fn reset(&self) {
        let _ = self.tx.send(EngineMsg::Reset);
    }

    /// Enqueues synchronously so arrival order against `Add`/`Abort` stays FIFO when awaited elsewhere.
    pub(crate) fn send_reset_prefix_cache(
        &self,
        reset_running_requests: bool,
    ) -> oneshot::Receiver<bool> {
        let (ack, applied) = oneshot::channel();
        let _ = self.tx.send(EngineMsg::ResetPrefixCache {
            reset_running_requests,
            ack,
        });
        applied
    }

    #[cfg(test)]
    pub(crate) async fn reset_prefix_cache(&self, reset_running_requests: bool) -> bool {
        self.send_reset_prefix_cache(reset_running_requests)
            .await
            .unwrap_or(false)
    }

    pub fn fault_drop(&self, batches: u32) {
        locked(&self.shared.faults.controls).replayable.pending = batches;
    }

    /// Omit the next `batches` KV batches from both live streams and replay buffers.
    pub fn fault_drop_unreplayable(&self, batches: u32) {
        locked(&self.shared.faults.controls).unreplayable.pending = batches;
    }

    pub fn fault_duplicate(&self, batches: u32) {
        self.shared
            .faults
            .duplicate_batches
            .store(batches, Ordering::Relaxed);
    }

    pub fn fault_swap(&self, pairs: u32) {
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

    pub fn fault_cut_streams(&self) {
        let open = self.shared.cut_streams.receiver_count();
        self.shared
            .faults
            .stream_cuts
            .fetch_add(u64::try_from(open).unwrap_or(u64::MAX), Ordering::Relaxed);
        self.shared.cut_streams.send_modify(|cuts| *cuts += 1);
    }

    pub fn fault_delay_ms(&self, ms: u64) {
        self.shared.faults.delay_ms.store(ms, Ordering::Relaxed);
    }

    pub fn fault_admit_delay_ms(&self, ms: u64) {
        self.shared
            .faults
            .admit_delay_ms
            .store(ms, Ordering::Relaxed);
    }

    pub fn fault_cold_shape_ms(&self, ms: u64) {
        self.shared
            .faults
            .cold_shape_ms
            .store(ms, Ordering::Relaxed);
    }

    pub fn fault_load_lag_ms(&self, ms: u64) {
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

    pub fn fault_load_freeze(&self, on: bool) {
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

    pub fn fault_admit_per_sec(&self, per_sec: u64) {
        self.shared
            .faults
            .admit_per_sec
            .store(per_sec, Ordering::Relaxed);
    }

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
        tokio::time::sleep_until(slot).await;
    }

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

    /// Restart the KV publisher at `start_seq`, clearing buffered replay batches: ZMQ numbers the
    /// next batch `start_seq`, gRPC `start_seq.max(1)` (its 0 is the restart notice). `u64::MAX` is
    /// ZMQ's `END_SEQ`: it is refused here, and a batch that would reach it is not published.
    /// `Ok` means the engine applied the restart; one that timed out may still apply later. A
    /// stopped engine or ended rank is `BrokenPipe`.
    pub async fn restart_publisher_at(&self, start_seq: u64) -> io::Result<()> {
        if start_seq == u64::MAX {
            return Err(invalid("start_seq u64::MAX is the end-of-replay marker"));
        }
        let (ack, applied) = oneshot::channel();
        // An ended rank keeps its engine, not its publisher. Not sent, `ack` drops and ends the wait.
        if let Some(ack) = self.is_live().then_some(ack) {
            let _ = self.tx.send(EngineMsg::RestartPublisher(start_seq, ack));
        }
        let answer = tokio::time::timeout(Duration::from_secs(2), applied).await?;
        answer.map_err(|_| io::Error::new(io::ErrorKind::BrokenPipe, "the engine has stopped"))
    }

    /// [`Self::restart_publisher_at`] sequence 0.
    pub async fn restart_publisher(&self) -> io::Result<()> {
        self.restart_publisher_at(0).await
    }

    pub fn pause(&self) {
        let c = locked(&self.shared.faults.controls);
        if c.no_pause {
            return;
        }
        self.shared.faults.paused.store(true, Ordering::Relaxed);
    }

    pub fn resume(&self) {
        self.shared.faults.paused.store(false, Ordering::Relaxed);
        self.shared.resume.notify_one();
        self.shared.resumed.notify_waiters();
    }

    /// Cap ZMQ replay responses to `max_batches` per page (`None` or `Some(0)` disables).
    pub fn fault_replay_page_cap(&self, max_batches: Option<usize>) {
        locked(&self.shared.faults.controls).cap = max_batches.filter(|cap| *cap > 0);
    }

    /// Silently drop the next `count` ZMQ replay requests without replying.
    pub fn fault_replay_drop(&self, count: u32) {
        locked(&self.shared.faults.controls).replay.pending = count;
    }

    pub(crate) fn controls(&self) -> &Arc<Mutex<ControlState>> {
        &self.shared.faults.controls
    }

    pub(crate) async fn until_resumed(&self) {
        loop {
            // Taken ahead of the read: a resume between the read and the wait still wakes it.
            let resumed = self.shared.resumed.notified();
            if !self.shared.faults.paused.load(Ordering::Relaxed) {
                return;
            }
            resumed.await;
        }
    }

    /// Answer load polls with `status` (400-599; 0 clears). Any other status is refused and leaves
    /// the armed one.
    pub fn fault_load_fail(&self, status: u16) -> io::Result<()> {
        check_status(status).map_err(invalid)?;
        self.shared
            .faults
            .load_fail_status
            .store(status, Ordering::Relaxed);
        Ok(())
    }

    pub(crate) fn load_refused(&self) -> Option<u16> {
        let status = self.shared.faults.load_fail_status.load(Ordering::Relaxed);
        (status != 0).then_some(status)
    }

    pub fn fault_load_mute(&self, on: bool) {
        self.shared.faults.load_muted.store(on, Ordering::Relaxed);
    }

    pub(crate) fn load_muted(&self) -> bool {
        self.shared.faults.load_muted.load(Ordering::Relaxed)
    }

    pub fn output_silence(&self) -> Option<Duration> {
        if self.shared.in_flight.load(Ordering::Relaxed) == 0 {
            return None;
        }
        let since = Duration::from_millis(self.shared.last_output_ms.load(Ordering::Relaxed));
        Some(self.shared.output_clock.elapsed().saturating_sub(since))
    }

    pub fn fault_fail(&self, fault: Option<RequestFault>) -> io::Result<()> {
        let fault = fault.map_or(Ok(None), |fault| check_fault(fault).map_err(invalid))?;
        *self
            .shared
            .faults
            .fail
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = fault;
        Ok(())
    }

    pub(crate) fn inject(&self) -> Option<Injected> {
        let faults = &self.shared.faults;
        let mut armed = faults.fail.lock().unwrap_or_else(|p| p.into_inner());
        let fault = armed.take()?;
        let next_scope = match fault.scope {
            FaultScope::Until(at) if Instant::now() >= at => return None,
            FaultScope::Requests(n) => n
                .checked_sub(1)
                .filter(|left| *left > 0)
                .map(FaultScope::Requests),
            scope => Some(scope),
        };
        let error = if let Some(scope) = next_scope {
            let error = fault.error.clone();
            *armed = Some(RequestFault { scope, ..fault });
            error
        } else {
            fault.error
        };
        drop(armed);
        if !fault.stall.is_zero() {
            faults.stalled_total.fetch_add(1, Ordering::Relaxed);
        }
        Some(Injected {
            status: fault.status,
            stall: fault.stall,
            after_tokens: fault.after_tokens,
            finish_error: fault.finish_error,
            error,
        })
    }

    pub(crate) fn cut_counter(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.shared.faults.cut_total)
    }

    pub(crate) fn record_failure(&self) {
        self.shared
            .faults
            .failed_total
            .fetch_add(1, Ordering::Relaxed);
    }

    pub fn fault_status(&self) -> FaultStatus {
        let f = &self.shared.faults;
        let fail = {
            let mut armed = f.fail.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(RequestFault {
                scope: FaultScope::Until(at),
                ..
            }) = armed.as_ref()
            {
                if Instant::now() >= *at {
                    *armed = None;
                }
            }
            armed.clone()
        };
        let controls = *locked(&f.controls);
        FaultStatus {
            drop_pending: controls.replayable.pending,
            drop_unreplayable_pending: controls.unreplayable.pending,
            dropped_total: controls.replayable.taken + controls.unreplayable.taken,
            dropped_unreplayable_total: controls.unreplayable.taken,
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
            generation: controls.generation.0,
            restarts: controls.generation.0,
            replay_page_cap: controls.cap,
            replay_drop_pending: controls.replay.pending,
            replay_dropped_total: controls.replay.taken,
            fail,
            failed_total: f.failed_total.load(Ordering::Relaxed),
            cut_total: f.cut_total.load(Ordering::Relaxed),
            stalled_total: f.stalled_total.load(Ordering::Relaxed),
            cold_shape_ms: f.cold_shape_ms.load(Ordering::Relaxed),
            load_lag_ms: f.load_lag_ms.load(Ordering::Relaxed),
            load_frozen: f.load_frozen.load(Ordering::Relaxed),
        }
    }

    pub fn cached_tokens_for(&self, token_ids: &[u32]) -> CacheTruth {
        self.cached_tokens_in(token_ids, None, None)
    }

    pub fn cached_tokens_in(
        &self,
        token_ids: &[u32],
        cache_salt: Option<&str>,
        namespace: Option<&RequestNamespace>,
    ) -> CacheTruth {
        let bs = self.shared.block_size.max(1);
        let keys = namespaced_blocks(token_ids, bs as usize, cache_salt, namespace).0;
        let prompt_len = token_ids.len() as u32;
        let (local, host, aligned) = self.shared.match_tiers(&keys, Some(prompt_len));
        let (matched, restored) = if aligned {
            (local, host)
        } else {
            let restorable = host + l3_match_prefix(&keys, local + host, self.shared.global_l3);
            reuse_blocks(
                local,
                restorable,
                prompt_len,
                bs,
                self.shared.prefix_hit_step,
            )
        };
        let (matched, restored) = (matched as u32, restored as u32);
        CacheTruth {
            cached_tokens: (matched + restored) * bs,
            cached_blocks: matched + restored,
            restored_tokens: restored * bs,
            block_size: bs,
        }
    }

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

    pub fn name(&self) -> &str {
        &self.shared.name
    }

    pub fn cache_keys(&self) -> Vec<u64> {
        self.shared
            .cache_mirror
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .keys()
            .copied()
            .collect()
    }

    pub fn cache_len(&self) -> usize {
        self.shared
            .cache_mirror
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .len()
    }

    /// Every block either tier holds, by its key (an event's `block_hash`).
    pub fn tier_truth(&self) -> std::collections::BTreeMap<u64, BlockCopies> {
        let s = &self.shared;
        let (d, h) = (rw_read(&s.cache_mirror), rw_read(&s.host_mirror));
        let mut out = std::collections::BTreeMap::<u64, BlockCopies>::new();
        d.iter()
            .for_each(|(&k, &g)| out.entry(k).or_default().device = g);
        h.iter()
            .for_each(|(&k, &g)| out.entry(k).or_default().host = g);
        out.retain(|_, c| *c != BlockCopies::default());
        out
    }

    /// How many tiers hold a block for at least one cache group.
    pub fn copy_count(&self, key: u64) -> usize {
        let s = &self.shared;
        let (d, h) = (rw_read(&s.cache_mirror), rw_read(&s.host_mirror));
        let has = |m: &KeyMap<u8>| m.get(&key).is_some_and(|&g| g != 0);
        usize::from(has(&d)) + usize::from(has(&h))
    }

    pub fn block_keys(prompt_token_ids: &[u32], block_size: usize) -> Vec<u64> {
        prompt_blocks(prompt_token_ids, block_size).0
    }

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

    pub fn load_truth(&self) -> LoadSnapshot {
        self.load_behind(Instant::now(), Duration::ZERO)
    }

    fn load_at(&self, now: Instant) -> LoadSnapshot {
        let lag = self.shared.faults.load_lag_ms.load(Ordering::Relaxed);
        self.load_behind(now, Duration::from_millis(lag))
    }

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
        // Expired here at the read too: an idle engine publishes no newer snapshot.
        let expired = published
            .prefill_at
            .is_none_or(|at| as_of.saturating_duration_since(at) > PREFILL_RATE_TTL);
        if expired {
            snapshot.prefill_throughput = None;
        }
        snapshot
    }

    pub(crate) fn kv_enabled(&self) -> bool {
        self.shared.prefix_cache
    }

    pub(crate) fn kv_groups(&self) -> &[KvCacheGroup] {
        &self.shared.kv_cache_groups
    }

    pub(crate) fn block_size(&self) -> u32 {
        self.shared.block_size
    }

    /// Subscribing to the live channel before snapshotting the replay buffer leaves no batch
    /// between the two; the gateway dedups any overlap by `sequence_number`.
    pub fn subscribe_kv(&self, start_seq: u64) -> KvEventStream {
        self.subscribe_kv_checked(start_seq).0
    }

    pub(crate) fn subscribe_kv_checked(&self, start_seq: u64) -> (KvEventStream, u64, bool) {
        let live_rx = self.shared.kv_tx.subscribe();
        let (replay, stored, min_generation, inc, unreplayed) = {
            let buf = self
                .shared
                .kv_replay
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let first = buf.partition_point(|b| b.sequence_number <= start_seq);
            let mut items: Vec<_> = buf.range(first..).cloned().collect();
            let stored = items.len();
            let inc = self.shared.kv_incarnation.load(Ordering::Acquire);
            // Emit seq 0 until a restarted rank buffers a batch so resumes clear stale blocks.
            if self.shared.faults.restart_notice.load(Ordering::Relaxed) {
                items.push(Arc::new(common::KvEventBatch {
                    timestamp: unix_seconds(),
                    dp_rank: Some(self.shared.dp_rank),
                    publisher_incarnation: inc,
                    ..Default::default()
                }));
            }
            let f = &self.shared.faults;
            let generation = locked(&f.controls).generation.0;
            let unreplayed = items.is_empty() && generation > 0;
            (items, stored, generation, inc, unreplayed)
        };
        // A restart notice behind the stored batches is stamped at this call: it is no replay.
        let marked = replay.into_iter().enumerate().map(move |(at, batch)| {
            let mut batch = Arc::unwrap_or_clone(batch);
            batch.replayed = at < stored;
            Ok(batch)
        });
        let replay_stream = stream::iter(marked);
        let live_stream = stream::unfold(live_rx, move |mut rx| async move {
            loop {
                match rx.recv().await {
                    Ok(item) if item.dropped || item.generation < min_generation => continue,
                    Ok(item) => return Some((Ok(Arc::unwrap_or_clone(item.batch)), rx)),
                    Err(broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(broadcast::error::RecvError::Closed) => return None,
                }
            }
        });
        let stream = self.until_cut(Box::pin(replay_stream.chain(live_stream)));
        (stream, inc, unreplayed)
    }

    pub(crate) fn until_cut(&self, events: KvEventStream) -> KvEventStream {
        let cut = self.shared.cut_streams.subscribe();
        Box::pin(stream::unfold(Some((events, cut)), |open| async move {
            let (mut events, mut cut) = open?;
            tokio::select! {
                biased;
                () = async {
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

const MAX_SCHEDULE_LAG: Duration = Duration::from_millis(50);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PassWait {
    SleepUntil(tokio::time::Instant),
    Yield,
}

#[derive(Debug, Default)]
struct PassSchedule {
    deadline: Option<tokio::time::Instant>,
}

impl PassSchedule {
    fn reset(&mut self) {
        self.deadline = None;
    }

    fn arm(&mut self, now: tokio::time::Instant) {
        match self.deadline {
            Some(prev) if now.saturating_duration_since(prev) <= MAX_SCHEDULE_LAG => {}
            _ => self.deadline = Some(now),
        }
    }

    fn next(&mut self, now: tokio::time::Instant, duration: Duration) -> PassWait {
        let base = self.deadline.unwrap_or(now);
        let target = base + duration;
        if now < target {
            self.deadline = Some(target);
            return PassWait::SleepUntil(target);
        }
        let lag = now.saturating_duration_since(target);
        let limit = duration.min(MAX_SCHEDULE_LAG);
        self.deadline = Some(if lag > limit { now } else { target });
        PassWait::Yield
    }
}

async fn run(
    params: EngineParams,
    mut rx: mpsc::UnboundedReceiver<EngineMsg>,
    shared: Arc<EngineShared>,
    pass_tx: Option<mpsc::UnboundedSender<PassBatch>>,
) {
    let mut state = SchedulerState::new();
    let mut schedule = PassSchedule::default();
    loop {
        while let Ok(msg) = rx.try_recv() {
            #[cfg(test)]
            if matches!(msg, EngineMsg::StopForTest) {
                return;
            }
            handle_msg(&mut state, &shared, &params, msg);
        }
        if state.is_idle() {
            shared.publish(&state, state.snapshot(&params));
            schedule.reset();
            let msg = match rx.recv().await {
                Some(msg) => msg,
                None => return, // all handles dropped
            };
            #[cfg(test)]
            if matches!(msg, EngineMsg::StopForTest) {
                return;
            }
            schedule.arm(tokio::time::Instant::now());
            handle_msg(&mut state, &shared, &params, msg);
            continue;
        }
        if shared.faults.paused.load(Ordering::Relaxed) {
            schedule.reset();
            tokio::select! {
                () = shared.resume.notified() => {}
                msg = rx.recv() => match msg {
                    Some(msg) => {
                        #[cfg(test)]
                        if matches!(msg, EngineMsg::StopForTest) {
                            return;
                        }
                        handle_msg(&mut state, &shared, &params, msg);
                    }
                    None => return,
                },
            }
            continue;
        }

        while let Some(hold) =
            state.cold_shape_hold(shared.faults.cold_shape_ms.load(Ordering::Relaxed))
        {
            schedule.reset();
            tokio::time::sleep(hold).await;
        }

        let pass_start = Instant::now();
        schedule.arm(pass_start);
        let mut step = state.step_pass(&params, pass_start);
        if step.duration > Duration::ZERO {
            match schedule.next(tokio::time::Instant::now(), step.duration) {
                PassWait::SleepUntil(at) => tokio::time::sleep_until(at).await,
                // Always yield when behind so a saturated loop never starves the runtime.
                PassWait::Yield => tokio::task::yield_now().await,
            }
        } else {
            if state.is_idle() {
                schedule.reset();
            }
            tokio::task::yield_now().await;
        }
        // Publish every state of the pass (shared tier, cache mirror, records,
        // replay held across load publish) before releasing its KV batch and
        // delivering its events, so no woken or replaying reader sees older state.
        finish_pass(&state, &mut step, &params);
        if step.cleared
            || !step.inserted.is_empty()
            || !step.evicted.is_empty()
            || !step.tiers.trimmed.is_empty()
            || step.tiers.host != Default::default()
        {
            let mut mirror = shared
                .cache_mirror
                .write()
                .unwrap_or_else(|p| p.into_inner());
            apply_mirror(&mut mirror, step.cleared, &step.evicted, &step.inserted);
            mirror.extend(step.tiers.trimmed);
            let (ev, cp) = &step.tiers.host;
            apply_mirror(&mut rw_write(&shared.host_mirror), step.cleared, ev, cp);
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
        let (replay_batch, evicted, replay_guard) =
            stage_kv_batch(&shared, step.batch, params.kv_replay_capacity);
        let c = params.kv_replay_capacity;
        let (t, _ev2, replay_guard) = stage_locked(&shared, step.tiers.trim_batch, c, replay_guard);
        if let Some(sample) = step.prefill_sample {
            let rate = state.record_prefill_sample(Instant::now(), sample);
            step.snapshot.prefill_throughput = Some(rate);
        }
        shared.note_output();
        shared.in_flight.store(state.in_flight(), Ordering::Relaxed);
        shared.publish(&state, step.snapshot);
        drop(replay_guard);
        drop(evicted);
        if let Some(batch) = replay_batch {
            release_kv_batch(&shared, batch, step.spans);
        }
        t.into_iter()
            .for_each(|b| release_kv_batch(&shared, b, Vec::new()));
        let pass_load = step.pass_load;
        let overhead =
            (params.request_overhead_ms > 0.0).then(|| ms_to_duration(params.request_overhead_ms));
        let at = overhead.map(|d| Instant::now() + d);
        let mut pass_events: Vec<(u64, GenEvent)> = Vec::new();
        state.deliver_sends(step.sends, |sink, mut ev| {
            if let Some(d) = overhead {
                ev.shift_scheduling(d);
            }
            match sink {
                EventSink::Plain(tx) => {
                    if let Some(at) = at {
                        let _ = shared.deliver_tx.send((at, DeliverItem::Plain(tx, ev)));
                    } else {
                        let _ = tx.send(ev);
                    }
                }
                EventSink::Pass(pass) => pass_events.push((pass.seq, ev)),
            }
        });
        if !pass_events.is_empty() {
            if let Some(tx) = &pass_tx {
                let batch = PassBatch {
                    events: pass_events,
                    pass_load,
                };
                if let Some(at) = at {
                    let _ = shared
                        .deliver_tx
                        .send((at, DeliverItem::Pass(tx.downgrade(), batch)));
                } else {
                    let _ = tx.send(batch);
                }
            }
        }
    }
}

/// The batch and its drop flags, the batch it pushed out of the replay buffer, and the buffer
/// still locked.
type StagedKvBatch<'a> = (
    Option<(Arc<common::KvEventBatch>, bool, bool)>,
    Option<Arc<common::KvEventBatch>>,
    Option<MutexGuard<'a, VecDeque<Arc<common::KvEventBatch>>>>,
);

fn stage_kv_batch(
    shared: &EngineShared,
    batch: Option<common::KvEventBatch>,
    replay_capacity: usize,
) -> StagedKvBatch<'_> {
    stage_locked(shared, batch, replay_capacity, None)
}

fn stage_locked<'a>(
    shared: &'a EngineShared,
    batch: Option<common::KvEventBatch>,
    replay_capacity: usize,
    guard: Option<MutexGuard<'a, VecDeque<Arc<common::KvEventBatch>>>>,
) -> StagedKvBatch<'a> {
    match batch {
        Some(mut batch) => {
            batch.publisher_incarnation = shared.kv_incarnation.load(Ordering::Acquire);
            let batch = Arc::new(batch);
            let mut buf =
                guard.unwrap_or_else(|| shared.kv_replay.lock().unwrap_or_else(|p| p.into_inner()));
            // Counted under `buf`: whoever has read a replayable drop finds its batch kept.
            let mut c = locked(&shared.faults.controls);
            let unreplayable = take_armed(&mut c.unreplayable);
            let dropped = unreplayable || take_armed(&mut c.replayable);
            // Kept for replay, a batch clears the notice; unbuffered, `publish` clears on send.
            if unreplayable || replay_capacity == 0 {
                return (Some((batch, dropped, unreplayable)), None, Some(buf));
            }
            shared.faults.restart_notice.store(false, Ordering::Relaxed);
            buf.push_back(Arc::clone(&batch));
            let mut evicted = None;
            while buf.len() > replay_capacity {
                evicted = buf.pop_front();
            }
            (Some((batch, dropped, unreplayable)), evicted, Some(buf))
        }
        None => (None, None, guard),
    }
}

fn release_kv_batch(
    shared: &EngineShared,
    (batch, dropped, unreplayable): (Arc<common::KvEventBatch>, bool, bool),
    spans: Vec<(usize, Vec<u32>)>,
) {
    let faults = &shared.faults;
    let release_at =
        Instant::now() + Duration::from_millis(faults.delay_ms.load(Ordering::Relaxed));
    let item = Published {
        batch,
        spans,
        dropped,
        unreplayable,
        generation: locked(&faults.controls).generation.0,
        place: Place::InTurn,
    };
    release(shared, item, release_at);
}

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

async fn publish(
    mut rx: mpsc::UnboundedReceiver<(Published, Instant)>,
    kv_tx: broadcast::Sender<Published>,
    shared: std::sync::Weak<EngineShared>,
) {
    while let Some((item, release_at)) = rx.recv().await {
        tokio::time::sleep_until(release_at).await;
        if let Some(s) = (!item.dropped).then(|| shared.upgrade()).flatten() {
            let controls = locked(&s.faults.controls);
            if item.generation == controls.generation.0 {
                #[cfg(test)]
                tests::wait_publish_clear_hook(&s);
                s.faults.restart_notice.store(false, Ordering::Release);
            }
        }
        let _ = kv_tx.send(item);
    }
}

async fn deliver(mut rx: mpsc::UnboundedReceiver<(Instant, DeliverItem)>) {
    while let Some((at, item)) = rx.recv().await {
        tokio::time::sleep_until(at).await;
        match item {
            DeliverItem::Plain(tx, ev) => {
                let _ = tx.send(ev);
            }
            DeliverItem::Pass(tx, batch) => {
                if let Some(tx) = tx.upgrade() {
                    let _ = tx.send(batch);
                }
            }
        }
    }
}

/// Scores each class of engines alike in block size, hit step and tier from its longest local
/// hit alone: the tier only continues a hit, so a longer hit never ends earlier, and rounding
/// down to the step keeps that order.
fn arrival_oracle_tokens(
    shared: &EngineShared,
    params: &EngineParams,
    ids: &[u32],
    keys: &[u64],
    cache_salt: Option<&str>,
    namespace: Option<&RequestNamespace>,
    prompt_len: u32,
) -> u32 {
    if !params.prefix_cache {
        return 0;
    }
    let own_class = (
        shared.block_size,
        hit_step_blocks(shared.block_size, shared.prefix_hit_step),
        shared.global_l3,
    );
    let mut best_tokens = 0u32;
    let mut own_local: Option<usize> = None;
    let mut other_classes: Vec<((u32, usize, bool), usize)> = Vec::new();
    let fleet = fleet_shared();
    let extra = oracle_only_shared();
    let extra_slice = extra.as_deref().map_or(&[][..], Vec::as_slice);
    for engine in fleet
        .iter()
        .chain(extra_slice.iter())
        .map(|e| e.shared.as_ref())
        .filter(|e| !e.oracle_retired.load(Ordering::Acquire))
        .chain(std::iter::once(shared))
    {
        if !engine.prefix_cache {
            continue;
        }
        let owned;
        let engine_keys = if engine.block_size == params.block_size {
            keys
        } else {
            owned = namespaced_blocks(ids, engine.block_size as usize, cache_salt, namespace).0;
            &owned
        };
        let (device, host, aligned) = engine.match_tiers(engine_keys, None);
        let local = device + host;
        if aligned {
            best_tokens = best_tokens.max((local as u32 * engine.block_size).min(prompt_len));
            continue;
        }
        let class = (
            engine.block_size,
            hit_step_blocks(engine.block_size, engine.prefix_hit_step),
            engine.global_l3,
        );
        if class == own_class {
            own_local = Some(own_local.map_or(local, |prev| prev.max(local)));
        } else if let Some((_, max_local)) = other_classes.iter_mut().find(|(c, _)| *c == class) {
            *max_local = (*max_local).max(local);
        } else {
            other_classes.push((class, local));
        }
    }
    let score_class = |(bs, step, l3_on): (u32, usize, bool), max_local: usize| -> u32 {
        let owned;
        let class_keys = if bs == params.block_size {
            keys
        } else {
            owned = namespaced_blocks(ids, bs as usize, cache_salt, namespace).0;
            &owned
        };
        let total = max_local + l3_match_prefix(class_keys, max_local, l3_on);
        let aligned = (total / step) * step;
        (aligned as u32 * bs).min(prompt_len)
    };
    if let Some(max_local) = own_local {
        best_tokens = best_tokens.max(score_class(own_class, max_local));
    }
    for (class, max_local) in other_classes {
        best_tokens = best_tokens.max(score_class(class, max_local));
    }
    best_tokens
}

fn handle_msg(
    state: &mut SchedulerState,
    shared: &Arc<EngineShared>,
    params: &EngineParams,
    msg: EngineMsg,
) {
    match msg {
        EngineMsg::Request(req, key_ids, cache_salt, namespace) => {
            if req.events.is_closed() {
                return;
            }
            let cache_salt = normalize_salt(cache_salt);
            let ids = key_ids.as_deref().unwrap_or(&req.prompt_token_ids);
            let (keys, rolling_hash) = namespaced_blocks(
                ids,
                params.block_size as usize,
                cache_salt.as_deref(),
                namespace.as_deref(),
            );
            let oracle_tokens = arrival_oracle_tokens(
                shared,
                params,
                ids,
                &keys,
                cache_salt.as_deref(),
                namespace.as_deref(),
                req.prompt_token_ids.len() as u32,
            );
            if state.is_idle() {
                shared.note_output();
            }
            state.enqueue_with_oracle(
                req,
                key_ids,
                (cache_salt, namespace),
                (keys, rolling_hash),
                params,
                oracle_tokens,
            );
            shared.in_flight.store(state.in_flight(), Ordering::Relaxed);
        }
        msg @ (EngineMsg::Abort(_) | EngineMsg::ReapClosed) => {
            let aborted = if let EngineMsg::Abort(request_id) = msg {
                state.abort_request(&request_id, params)
            } else {
                shared.reap_pending.swap(false, Ordering::AcqRel);
                #[cfg(test)]
                let _scan_hook = {
                    shared.reap_test.scans.fetch_add(1, Ordering::Relaxed);
                    InScanHook::arm(&shared.reap_test.on_scan)
                };
                state.reap_closed(params)
            };
            if !aborted.inserted.is_empty() || !aborted.tiers.trimmed.is_empty() {
                #[cfg(test)]
                shared.abort_mirror_wait.store(true, Ordering::Release);
                let mut mirror = shared
                    .cache_mirror
                    .write()
                    .unwrap_or_else(|p| p.into_inner());
                apply_mirror(&mut mirror, false, &[], &aborted.inserted);
                mirror.extend(aborted.tiers.trimmed);
                let (ev, cp) = &aborted.tiers.host;
                apply_mirror(&mut rw_write(&shared.host_mirror), false, ev, cp);
                #[cfg(test)]
                shared.abort_mirror_wait.store(false, Ordering::Release);
            }
            let (replay_batch, evicted, replay_guard) =
                stage_kv_batch(shared, aborted.batch, params.kv_replay_capacity);
            let (b, c) = (aborted.tiers.trim_batch, params.kv_replay_capacity);
            let (t, _ev2, replay_guard) = stage_locked(shared, b, c, replay_guard);
            if aborted.freed > 0 {
                shared.in_flight.store(state.in_flight(), Ordering::Relaxed);
                shared.publish(state, state.snapshot(params));
            }
            drop(replay_guard);
            drop(evicted);
            if let Some(batch) = replay_batch {
                release_kv_batch(shared, batch, Vec::new());
            }
            t.into_iter()
                .for_each(|b| release_kv_batch(shared, b, Vec::new()));
            for (sink, event) in aborted.sends {
                if let EventSink::Plain(tx) = sink {
                    if params.request_overhead_ms > 0.0 {
                        // Keep the terminal event behind tokens awaiting delivery.
                        let _ = shared
                            .deliver_tx
                            .send((Instant::now(), DeliverItem::Plain(tx, event)));
                    } else {
                        let _ = tx.send(event);
                    }
                }
            }
        }
        EngineMsg::Reset => state.reset(),
        EngineMsg::ResetPrefixCache {
            reset_running_requests,
            ack,
        } => {
            let Some(batch) =
                state.reset_prefix_cache(reset_running_requests, params, Instant::now())
            else {
                let _ = ack.send(false);
                return;
            };
            {
                let mut mirror = shared
                    .cache_mirror
                    .write()
                    .unwrap_or_else(|p| p.into_inner());
                apply_mirror(&mut mirror, true, &[], &[]);
                apply_mirror(&mut rw_write(&shared.host_mirror), true, &[], &[]);
            }
            let (replay_batch, evicted, replay_guard) =
                stage_kv_batch(shared, batch, params.kv_replay_capacity);
            shared.in_flight.store(state.in_flight(), Ordering::Relaxed);
            shared.publish(state, state.snapshot(params));
            drop(replay_guard);
            drop(evicted);
            if let Some(batch) = replay_batch {
                release_kv_batch(shared, batch, Vec::new());
            }
            let _ = ack.send(true);
        }
        // The rank ended while the restart was queued: dropping `ack` refuses it.
        EngineMsg::RestartPublisher(..) if shared.oracle_retired.load(Ordering::Acquire) => {}
        EngineMsg::RestartPublisher(start_seq, ack) => {
            state.restart_publisher(start_seq);
            let mut buf = shared.kv_replay.lock().unwrap_or_else(|p| p.into_inner());
            buf.clear();
            // A batch that waits for its pair belongs to the old sequence.
            *shared
                .faults
                .swap_held
                .lock()
                .unwrap_or_else(|p| p.into_inner()) = None;
            let mut controls = locked(&shared.faults.controls);
            controls.generation = (controls.generation.0 + 1, start_seq);
            shared.faults.restart_notice.store(true, Ordering::Relaxed);
            let next = next_incarnation(shared.kv_incarnation.load(Ordering::Relaxed));
            shared.kv_incarnation.store(next, Ordering::Release);
            let _ = ack.send(());
        }
        #[cfg(test)]
        EngineMsg::StopForTest => {}
    }
}

struct RunningReq {
    request_id: String,
    events: EventSink,
    seq_prompt: Vec<u32>,
    seq_key: Option<Vec<u32>>,
    cache_salt: Option<String>,
    namespace: Option<Arc<RequestNamespace>>,
    seq_keys: Vec<u64>,
    prompt_tokens: u32,
    cached_tokens: u32,
    computed: u32,
    max_new: u32,
    generated: u32,
    resumed_output: u32,
    output_ids: Vec<u32>,
    held: Vec<u64>,
    partial: bool,
    pending: Vec<u32>,
    rolling_hash: u64,
    token_seed: u32,
    choice: u32,
    scheduling: Vec<SchedEvent>,
}

fn samples_first_token(generated: u32, max_new: u32) -> bool {
    generated < max_new
}

impl RunningReq {
    fn prefilling(&self) -> bool {
        (self.computed as usize) < self.seq_prompt.len()
    }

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

struct Resume {
    generated: u32,
    output_ids: Vec<u32>,
    cached_tokens: u32,
    token_seed: u32,
}

struct WaitingReq {
    req: QueuedRequest,
    key_ids: Option<Vec<u32>>,
    cache_salt: Option<String>,
    namespace: Option<Arc<RequestNamespace>>,
    keys: Vec<u64>,
    rolling_hash: u64,
    prompt_tokens: u32,
    uncached_tokens: Option<u32>,
    oracle_tokens: u32,
    enqueued_at: Instant,
    arrival_seq: u64,
    resume: Option<Resume>,
    scheduling: Vec<SchedEvent>,
}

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

#[derive(Default)]
#[cfg_attr(test, derive(Clone, Debug, PartialEq))]
struct BlockPool {
    refs: KeyMap<u32>,
    tick_of: KeyMap<u64>,
    free_lru: BTreeSet<(u64, u64)>,
    tick: u64,
    allocated: u64,
    groups: KeyMap<u8>,
}

impl BlockPool {
    fn cached(&self) -> usize {
        self.refs.len()
    }

    fn referenced(&self) -> u64 {
        let idle = self.free_lru.len() as u64;
        debug_assert!(
            self.allocated >= idle,
            "idle cached blocks are allocated blocks"
        );
        self.allocated.saturating_sub(idle)
    }

    #[cfg(test)]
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
            |key| self.groups_of(key, unrecorded),
        )
    }

    fn match_prefix_aligned(
        &self,
        keys: &[u64],
        prompt_len: Option<u32>,
        p: &EngineParams,
    ) -> (usize, bool) {
        let main = keys
            .iter()
            .take_while(|k| self.refs.contains_key(k))
            .count();
        let unrecorded = unrecorded_mask(&p.kv_cache_groups);
        match_blocks_in_groups(
            main,
            keys,
            prompt_len,
            &p.kv_cache_groups,
            p.block_size,
            p.prefix_hit_step,
            |key| self.groups_of(key, unrecorded),
        )
    }

    fn groups_of(&self, key: u64, unrecorded: u8) -> u8 {
        self.groups.get(&key).copied().unwrap_or(unrecorded)
    }

    fn take_groups_of(&mut self, key: u64, unrecorded: u8) -> u8 {
        self.groups.remove(&key).unwrap_or(unrecorded)
    }

    fn mark_stored(&mut self, key: u64, group: usize) {
        *self.groups.entry(key).or_insert(0) |= 1u8 << group;
    }

    fn reserve(&mut self, n: u64, capacity: u64, evicted: &mut Vec<u64>) -> bool {
        if !self.fits(n, capacity) {
            return false;
        }
        self.force_reserve(n, capacity, evicted);
        true
    }

    fn fits(&self, n: u64, capacity: u64) -> bool {
        capacity.saturating_sub(self.referenced()) >= n
    }

    /// Reports what `fits(n, capacity)` would return after `hit` on every key in `prefix`,
    /// without modifying the pool.
    fn fits_with_prefix(&self, n: u64, capacity: u64, prefix: &[u64]) -> bool {
        if n == 0 {
            return true;
        }
        let Some(slack) = capacity.saturating_sub(self.referenced()).checked_sub(n) else {
            return false;
        };
        if (prefix.len() as u64).min(self.free_lru.len() as u64) <= slack {
            return true;
        }
        let mut seen = KeySet::default();
        prefix.iter().all(|k| {
            !self.tick_of.contains_key(k) || !seen.insert(*k) || seen.len() as u64 <= slack
        })
    }

    /// Takes the oldest idle blocks out of group `bit` until it holds `cap`, or none is idle.
    fn trim_group(&mut self, bit: u8, cap: usize) -> Vec<(u64, u8)> {
        let groups = &mut self.groups;
        let held = groups.values().filter(|held| **held & bit != 0).count();
        let trimmed = self.free_lru.iter().filter_map(|&(_, key)| {
            let held = groups.get_mut(&key).filter(|held| **held & bit != 0)?;
            *held &= !bit;
            Some((key, bit))
        });
        trimmed.take(held.saturating_sub(cap)).collect()
    }

    fn force_reserve(&mut self, n: u64, capacity: u64, evicted: &mut Vec<u64>) {
        while capacity.saturating_sub(self.allocated) < n {
            match self.evict_lru() {
                Some(h) => evicted.push(h),
                None => break,
            }
        }
        self.allocated += n;
    }

    fn release_anonymous(&mut self, n: u64) {
        self.allocated = self.allocated.saturating_sub(n);
    }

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

    /// Drop references tail block first, so the head of the prefix carries the newest LRU stamp and
    /// outlives its tail, as vLLM's `free()` does.
    fn unref_request(&mut self, held: &[u64]) {
        for h in held.iter().rev() {
            self.unref(*h);
        }
    }

    fn evict_lru(&mut self) -> Option<u64> {
        let &(t, h) = self.free_lru.iter().next()?;
        self.free_lru.remove(&(t, h));
        self.tick_of.remove(&h);
        self.refs.remove(&h);
        self.allocated = self.allocated.saturating_sub(1);
        Some(h)
    }
}

/// `running` stays in admission order, which is what LIFO preemption relies on; `waiting` stays
/// in arrival order (resumed entries first, at `arrival_seq` 0), which the plan-ahead cutoff's
/// head-of-line stop relies on.
struct SchedulerState {
    running: Vec<RunningReq>,
    waiting: VecDeque<WaitingReq>,
    held_ids: KeyMap<usize>,
    pool: BlockPool,
    host: HostTier,
    mamba_free: KeySet,
    kv_seq: u64,
    next_kv_seq: Option<u64>,
    kv_event_id: u64,
    gen_tp_ewma: f64,
    prefill_tp: Option<(Instant, f64)>,
    cache_hit_ewma: f64,
    preemptions: u64,
    reset_pending: bool,
    longest_run: u32,
    next_arrival_seq: u64,
    planned_cutoff: Option<u64>,
    spare_sends: Vec<(EventSink, GenEvent)>,
    l3: &'static Mutex<GlobalL3>,
}

/// `trimmed` stays out of `inserted` so L3 skips it as new.
#[derive(Default)]
struct TierPass {
    trim_batch: Option<common::KvEventBatch>,
    trimmed: Vec<(u64, u8)>,
    host: (Vec<u64>, Vec<(u64, u8)>),
}

struct Step {
    duration: Duration,
    sends: Vec<(EventSink, GenEvent)>,
    batch: Option<common::KvEventBatch>,
    spans: Vec<(usize, Vec<u32>)>,
    snapshot: LoadSnapshot,
    pass_load: PassLoad,
    inserted: Vec<(u64, u8)>,
    evicted: Vec<u64>,
    tiers: TierPass,
    #[cfg(test)]
    raw_evicted: Vec<u64>,
    cleared: bool,
    admitted: Vec<Admitted>,
    restored_tokens: u32,
    prefill_sample: Option<f64>,
}

struct Completed {
    index: usize,
    key: u64,
    tokens: Vec<u32>,
    fresh: bool,
}

struct CompletedBlock {
    index: usize,
    key: u64,
    fresh: bool,
    block: common::KvBlock,
}

struct AbortOutcome {
    freed: usize,
    sends: Vec<(EventSink, GenEvent)>,
    batch: Option<common::KvEventBatch>,
    inserted: Vec<(u64, u8)>,
    tiers: TierPass,
}

struct KvOut<'a> {
    kv: &'a mut Vec<common::KvCacheEvent>,
    spans: &'a [(usize, Vec<u32>)],
    inserted: &'a mut Vec<u64>,
}

struct SelfPreempted;

fn blocks_for(tokens: u32, block_size: u32) -> u64 {
    u64::from(tokens.div_ceil(block_size.max(1)))
}

#[cfg(test)]
thread_local! {
    static ABORT_ENTRIES_READ: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl SchedulerState {
    fn new() -> Self {
        Self {
            running: Vec::new(),
            waiting: VecDeque::new(),
            held_ids: KeyMap::default(),
            pool: BlockPool::default(),
            host: HostTier::default(),
            mamba_free: KeySet::default(),
            kv_seq: 0,
            next_kv_seq: None,
            kv_event_id: 0,
            gen_tp_ewma: 0.0,
            prefill_tp: None,
            cache_hit_ewma: 0.0,
            preemptions: 0,
            reset_pending: false,
            longest_run: 0,
            next_arrival_seq: 1,
            planned_cutoff: None,
            spare_sends: Vec::new(),
            l3: global_l3(),
        }
    }

    fn effective_cutoff(&self) -> Option<u64> {
        let cutoff = self.planned_cutoff?;
        let has_running = self
            .running
            .iter()
            .any(|r| !r.events.is_closed() && !r.finished());
        let has_planned = self
            .waiting
            .iter()
            .any(|w| !w.req.events.is_closed() && w.arrival_seq < cutoff);
        (has_running || has_planned).then_some(cutoff)
    }

    fn cold_shape_hold(&mut self, hold_ms: u64) -> Option<Duration> {
        let cutoff = self.effective_cutoff();
        let longest_queued = self
            .waiting
            .iter()
            .filter(|w| !w.req.events.is_closed() && cutoff.is_none_or(|c| w.arrival_seq < c))
            .map(|w| w.prompt_tokens)
            .max()
            .unwrap_or(0);
        if longest_queued <= self.longest_run {
            return None;
        }
        self.longest_run = longest_queued;
        (hold_ms > 0).then(|| Duration::from_millis(hold_ms))
    }

    fn reset(&mut self) {
        self.reset_pending = true;
    }

    fn reset_prefix_cache(
        &mut self,
        reset_running_requests: bool,
        p: &EngineParams,
        at: Instant,
    ) -> Option<Option<common::KvEventBatch>> {
        // `pool.referenced()` counts hashed blocks with ref > 0 plus anonymous partial blocks.
        if !reset_running_requests && self.pool.referenced() > 0 {
            return None;
        }
        if reset_running_requests {
            while !self.running.is_empty() {
                self.preempt_last_at(p, at, None);
            }
        }
        self.pool = BlockPool::default();
        self.host = HostTier::default();
        let mut kv = Vec::new();
        if p.prefix_cache {
            self.kv_event_id += 1;
            kv.push(common::KvCacheEvent {
                event_id: self.kv_event_id,
                data: Some(common::kv_cache_event::Data::Cleared(
                    common::KvCacheCleared::default(),
                )),
            });
        }
        Some(self.build_kv_batch(kv, p))
    }

    fn restart_publisher(&mut self, start_seq: u64) {
        self.kv_seq = 0;
        self.next_kv_seq = Some(start_seq.max(1));
    }

    fn is_idle(&self) -> bool {
        self.running.is_empty() && self.waiting.is_empty() && !self.reset_pending
    }

    fn in_flight(&self) -> usize {
        self.running.len() + self.waiting.len()
    }

    fn forget(held_ids: &mut KeyMap<usize>, request_id: &str) {
        if let Entry::Occupied(mut held) = held_ids.entry(fnv_hash_str(request_id)) {
            *held.get_mut() -= 1;
            if *held.get() == 0 {
                held.remove();
            }
        }
    }

    #[cfg(test)]
    fn abort(&mut self, request_id: &str, p: &EngineParams) -> Vec<(EventSink, GenEvent)> {
        let out = self.abort_request(request_id, p);
        assert!(
            out.batch.is_none() && out.inserted.is_empty(),
            "use abort_request when an abort emits a KV batch"
        );
        out.sends
    }

    fn abort_request(&mut self, request_id: &str, p: &EngineParams) -> AbortOutcome {
        let key = fnv_hash_str(request_id);
        let Some(held) = self.held_ids.remove(&key) else {
            return AbortOutcome {
                freed: 0,
                sends: Vec::new(),
                batch: None,
                inserted: Vec::new(),
                tiers: TierPass::default(),
            };
        };
        let mut gone = Vec::with_capacity(held);
        let mut kv = Vec::new();
        let mut inserted = Vec::new();
        let mut index = 0;
        while gone.len() < held && index < self.running.len() {
            #[cfg(test)]
            ABORT_ENTRIES_READ.set(ABORT_ENTRIES_READ.get() + 1);
            if self.running[index].request_id != request_id {
                index += 1;
                continue;
            }
            let r = self.running.remove(index);
            self.cache_mamba_on_free(&r, &mut kv, &mut inserted, p);
            self.release(&r, p);
            gone.push((r.events, r.prompt_tokens, r.generated, r.cached_tokens));
        }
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
            start += 1;
            at = start;
        }
        if gone.len() < held {
            self.held_ids.insert(key, held - gone.len());
        }
        let sends: Vec<_> = gone
            .into_iter()
            .map(
                |(events, prompt_tokens, completion_tokens, cached_tokens)| {
                    (
                        events,
                        GenEvent::Done {
                            finish_reason: "abort",
                            prompt_tokens,
                            completion_tokens,
                            cached_tokens,
                            scheduling: Vec::new(),
                        },
                    )
                },
            )
            .collect();
        let (batch, tiers) = self.finish_batches(kv, &mut [], p);
        let inserted = self.reconcile_inserted(inserted, p);
        AbortOutcome {
            freed: sends.len(),
            sends,
            batch,
            inserted,
            tiers,
        }
    }

    fn reap_closed(&mut self, p: &EngineParams) -> AbortOutcome {
        let (mut freed, mut kv, mut inserted) = (0usize, Vec::new(), Vec::new());
        let mut running = std::mem::take(&mut self.running);
        running.retain(|r| {
            if !r.events.is_closed() {
                return true;
            }
            self.cache_mamba_on_free(r, &mut kv, &mut inserted, p);
            self.release(r, p);
            Self::forget(&mut self.held_ids, &r.request_id);
            freed += 1;
            false
        });
        self.running = running;
        let held_ids = &mut self.held_ids;
        self.waiting.retain(|w| {
            if !w.req.events.is_closed() {
                return true;
            }
            Self::forget(held_ids, &w.req.request_id);
            freed += 1;
            false
        });
        #[cfg(test)]
        InScanHook::fire();
        let (batch, tiers) = self.finish_batches(kv, &mut [], p);
        AbortOutcome {
            freed,
            sends: Vec::new(),
            batch,
            inserted: self.reconcile_inserted(inserted, p),
            tiers,
        }
    }

    #[cfg(test)]
    fn enqueue(&mut self, req: NewRequest, p: &EngineParams) {
        self.enqueue_hashed(req, p, 0);
    }

    #[cfg(test)]
    fn enqueue_hashed(&mut self, req: NewRequest, p: &EngineParams, oracle_tokens: u32) {
        let (keys, rolling_hash) = prompt_blocks(&req.prompt_token_ids, p.block_size as usize);
        let partition = (None, None);
        self.enqueue_with_oracle(
            req.into(),
            None,
            partition,
            (keys, rolling_hash),
            p,
            oracle_tokens,
        );
    }

    #[cfg(test)]
    fn enqueue_salted(
        &mut self,
        req: NewRequest,
        key_ids: Option<Vec<u32>>,
        cache_salt: Option<String>,
        p: &EngineParams,
    ) {
        let cache_salt = normalize_salt(cache_salt);
        let ids = key_ids.as_deref().unwrap_or(&req.prompt_token_ids);
        let blocks = namespaced_blocks(ids, p.block_size as usize, cache_salt.as_deref(), None);
        self.enqueue_with_oracle(req.into(), key_ids, (cache_salt, None), blocks, p, 0);
    }

    fn match_reusable(&self, keys: &[u64], prompt_len: u32, p: &EngineParams) -> [usize; 3] {
        if !p.prefix_cache {
            return [0, 0, 0];
        }
        let (local, aligned) = self.pool.match_prefix_aligned(keys, Some(prompt_len), p);
        let spec = (&p.kv_cache_groups[..], p.block_size, p.prefix_hit_step);
        let mask = |k| self.pool.groups_of(k, 0) | self.host.groups_of(k);
        let on = p.tiers.host_cache_blocks != 0;
        let host = past_device(on, (local, keys, Some(prompt_len)), spec, mask);
        if aligned {
            return [local, host, 0];
        }
        let restorable =
            host + l3_match_prefix_in(keys, local + host, p.global_l3_blocks > 0, self.l3);
        let (cached, restored) = reuse_blocks(
            local,
            restorable,
            prompt_len,
            p.block_size,
            p.prefix_hit_step,
        );
        [cached, restored, restored.saturating_sub(host)]
    }

    fn uncached_tokens(&self, keys: &[u64], len: u32, p: &EngineParams) -> u32 {
        let [cached_blocks, restored_blocks, _] = self.match_reusable(keys, len, p);
        len - ((cached_blocks + restored_blocks) as u32 * p.block_size).min(len)
    }

    fn waiting_uncached_tokens(&self, p: &EngineParams) -> i32 {
        // Every load snapshot counts each requeued request against the current pool and tier;
        // a never-admitted request keeps the count taken at arrival.
        let waiting_uncached: i64 = self
            .waiting
            .iter()
            .map(|w| {
                let n = w.uncached_tokens.unwrap_or_else(|| {
                    self.uncached_tokens(&w.keys, w.req.prompt_token_ids.len() as u32, p)
                });
                i64::from(n)
            })
            .sum();
        waiting_uncached.min(i64::from(i32::MAX)) as i32
    }

    fn enqueue_with_oracle(
        &mut self,
        req: QueuedRequest,
        key_ids: Option<Vec<u32>>,
        (cache_salt, namespace): (Option<String>, Option<Arc<RequestNamespace>>),
        blocks: (Vec<u64>, u64),
        p: &EngineParams,
        oracle_tokens: u32,
    ) {
        let prompt_tokens = req.prompt_token_ids.len() as u32;
        let (keys, rolling_hash) = blocks;
        let uncached_tokens = Some(self.uncached_tokens(&keys, prompt_tokens, p));
        *self
            .held_ids
            .entry(fnv_hash_str(&req.request_id))
            .or_default() += 1;
        let arrival_seq = self.next_arrival_seq;
        self.next_arrival_seq += 1;
        let enqueued_at = Instant::now();
        self.waiting.push_back(WaitingReq {
            req,
            key_ids,
            cache_salt,
            namespace,
            keys,
            rolling_hash,
            prompt_tokens,
            uncached_tokens,
            oracle_tokens,
            enqueued_at,
            arrival_seq,
            resume: None,
            scheduling: vec![SchedEvent {
                kind: SchedKind::Queued,
                at: enqueued_at,
            }],
        });
    }

    fn active_tokens(&self, p: &EngineParams) -> u64 {
        self.pool.referenced() * u64::from(p.block_size)
    }

    fn pass_load(&self, p: &EngineParams) -> PassLoad {
        let kv_total_pages = p.reported_kv_pages();
        if kv_total_pages == 0 {
            return PassLoad::default();
        }
        PassLoad {
            num_running: self.running.len() as u64,
            num_waiting: self.waiting.len() as u64,
            kv_active_pages: self.pool.referenced().min(kv_total_pages),
            kv_total_pages,
        }
    }

    fn prefill_throughput(&self) -> Option<f64> {
        let (at, rate) = self.prefill_tp?;
        (Instant::now().saturating_duration_since(at) <= PREFILL_RATE_TTL).then_some(rate)
    }

    fn prefill_at(&self) -> Option<Instant> {
        self.prefill_tp.map(|(at, _)| at)
    }

    fn snapshot(&self, p: &EngineParams) -> LoadSnapshot {
        self.snapshot_with(p, self.waiting_uncached_tokens(p))
    }

    fn snapshot_with(&self, p: &EngineParams, num_waiting_uncached_tokens: i32) -> LoadSnapshot {
        let used = self.active_tokens(p);
        LoadSnapshot {
            num_running_reqs: self.running.len() as i32,
            num_waiting_reqs: self.waiting.len() as i32,
            num_waiting_uncached_tokens,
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

    /// `end` is the pass's real end: a pass longer than the ttl would otherwise expire as it
    /// ended, and the previous sample is judged at that same end.
    fn record_prefill_sample(&mut self, end: Instant, sample: f64) -> f64 {
        let rate = match self.prefill_tp {
            Some((at, prev)) if end.saturating_duration_since(at) <= PREFILL_RATE_TTL => {
                ewma(prev, sample, 0.3)
            }
            _ => sample,
        };
        self.prefill_tp = Some((end, rate));
        rate
    }

    #[cfg(test)]
    fn step(&mut self, p: &EngineParams) -> Step {
        let mut step = self.step_pass(p, Instant::now());
        step.snapshot.num_waiting_uncached_tokens = self.waiting_uncached_tokens(p);
        if let Some(sample) = step.prefill_sample {
            let rate = self.record_prefill_sample(Instant::now() + step.duration, sample);
            step.snapshot.prefill_throughput = Some(rate);
        }
        step
    }

    fn step_pass(&mut self, p: &EngineParams, at: Instant) -> Step {
        let mut kv: Vec<common::KvCacheEvent> = Vec::new();
        let mut spans: Vec<(usize, Vec<u32>)> = Vec::new();
        let mut inserted: Vec<u64> = Vec::new();
        let mut evicted: Vec<u64> = Vec::new();
        let mut sends = std::mem::take(&mut self.spare_sends);
        let mut admitted: Vec<Admitted> = Vec::new();
        let bs = p.block_size.max(1);

        let admit_cutoff = if p.prefill_first && p.prefill_plan_ahead {
            self.effective_cutoff()
        } else {
            None
        };
        self.planned_cutoff = None;

        let cleared = std::mem::take(&mut self.reset_pending);
        if cleared {
            while !self.running.is_empty() {
                self.preempt_last_at(p, at, None);
            }
            self.pool = BlockPool::default();
            self.host = HostTier::default();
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
        let mut prefill_pass = false;
        let mut largest_chunk = 0u32;
        let mut num_decode = 0usize;
        let mut decode_tokens = 0u32;
        let mut decode_ctx = 0u64;
        let mut restored_tokens = 0u32;
        let mut l3_restored_tokens = 0u32;

        let preemptions_before = self.preemptions;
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
                let sample = completes
                    && samples_first_token(self.running[i].generated, self.running[i].max_new);
                let add = chunk + u32::from(sample);
                let mut out = KvOut {
                    kv: &mut kv,
                    spans: &spans,
                    inserted: &mut inserted,
                };
                if self.ensure(i, add, p, &mut out, &mut evicted, at).is_err() {
                    continue;
                }
                let stored = self.apply_prefill(i, chunk, p);
                prefill_pass = true;
                prefill_tokens += chunk;
                largest_chunk = largest_chunk.max(chunk);
                budget -= chunk;
                if sample {
                    // The pass that finishes a prefill samples its first token;
                    // that token adds no decode time to the pass.
                    self.emit_token(i, &mut sends, p);
                }
                self.push_stored(&mut kv, &mut spans, &mut inserted, i, stored, p);
            } else if !p.prefill_first {
                let mut out = KvOut {
                    kv: &mut kv,
                    spans: &spans,
                    inserted: &mut inserted,
                };
                if self.ensure(i, 1, p, &mut out, &mut evicted, at).is_err() {
                    continue;
                }
                decode_ctx += u64::from(self.running[i].seq_len());
                let completed = self.flush_decode_block(i, p);
                self.emit_token(i, &mut sends, p);
                num_decode += 1;
                decode_tokens += 1;
                budget -= 1;
                self.push_stored(&mut kv, &mut spans, &mut inserted, i, completed, p);
            }
            i += 1;
        }

        let held_ids = &mut self.held_ids;
        self.waiting.retain(|w| {
            let stays = !w.req.events.is_closed();
            if !stays {
                Self::forget(held_ids, &w.req.request_id);
            }
            stays
        });
        // Skip waiting admissions in a pass that preempted a running request,
        // so a self-preempted prefill cannot re-admit itself and starve decoders.
        let preempted = self.preemptions != preemptions_before;
        while !preempted && budget > 0 && self.running.len() < p.max_running {
            let Some(front) = self.waiting.front() else {
                break;
            };
            if admit_cutoff.is_some_and(|cutoff| front.arrival_seq >= cutoff) {
                break;
            }
            let prompt_len = front.req.prompt_token_ids.len() as u32;
            let [cached_blocks, restored_blocks, l3] =
                self.match_reusable(&front.keys, prompt_len, p);
            let cached = cached_blocks as u32 * bs;
            let restored = restored_blocks as u32 * bs;
            let remaining = prompt_len - cached;
            let computed_part = (remaining - restored).min(budget);
            let chunk = restored + computed_part;
            let completes = chunk == remaining;
            let resumed_generated = front.resume.as_ref().map_or(0, |r| r.generated);
            let first = samples_first_token(resumed_generated, front.req.max_new);
            let add = chunk + u32::from(completes && first);
            let need = blocks_for(cached + add, bs) - cached_blocks as u64;
            let need_full =
                blocks_for(cached + remaining + u32::from(first), bs) - cached_blocks as u64;
            let capacity = p.capacity_blocks();
            let prefix = &front.keys[..cached_blocks];
            let gate = if p.reserve_full_isl {
                need_full.max(need)
            } else {
                need
            };
            // Check room before referencing the prefix so a refused request leaves the pool untouched.
            if !self.running.is_empty() && !self.pool.fits_with_prefix(gate, capacity, prefix) {
                break;
            }
            // Reference the cached prefix before making room, so the eviction
            // cannot take the very blocks this request is about to reuse.
            for k in prefix {
                self.pool.hit(*k);
            }
            let reused = &front.keys[..cached_blocks + restored_blocks];
            self.host.touch(reused.iter().rev().copied());
            debug_assert!(
                self.running.is_empty() || self.pool.fits(gate, capacity),
                "pre-hit room check must match post-hit pool state"
            );
            let mut freed = Vec::new();
            self.pool.force_reserve(need, capacity, &mut freed);
            evicted.extend(freed.iter().copied());
            self.push_removed_with_spans(&mut kv, &spans, freed, p);
            let running_at_admit = self.running.len() as u32;
            let waiting_at_admit = self.waiting.len() as u32;
            let Some(w) = self.waiting.pop_front() else {
                break;
            };
            let QueuedRequest {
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
                        let seed = match (p.output_seed, &w.cache_salt, &w.namespace) {
                            (OutputSeed::RequestId, ..) => fnv_hash_str(&request_id),
                            (OutputSeed::Prompt, None, None) => w.rolling_hash,
                            (OutputSeed::Prompt, ..) => {
                                let ids = w.key_ids.as_deref().unwrap_or(&prompt_token_ids);
                                prompt_blocks(ids, 0).1
                            }
                        };
                        let seed = if choice == 0 {
                            seed
                        } else {
                            fnv_step(seed, choice)
                        };
                        (cached + restored, 0, 0, Vec::new(), seed as u32)
                    }
                };
            if p.prefill_first && p.prefill_plan_ahead {
                self.longest_run = self.longest_run.max(w.prompt_tokens);
            }
            let mut scheduling = w.scheduling;
            scheduling.push(SchedEvent {
                kind: SchedKind::Scheduled,
                at,
            });
            self.running.push(RunningReq {
                request_id,
                events,
                seq_keys: w.keys,
                seq_prompt: prompt_token_ids,
                seq_key: w.key_ids,
                cache_salt: w.cache_salt,
                namespace: w.namespace,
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
                scheduling,
            });
            let idx = self.running.len() - 1;
            self.running[idx].held = self.running[idx].seq_keys[..cached_blocks].to_vec();
            let completed = self.apply_prefill(idx, chunk, p);
            prefill_pass = true;
            prefill_tokens += computed_part;
            largest_chunk = largest_chunk.max(computed_part);
            restored_tokens += restored;
            l3_restored_tokens += l3 as u32 * bs;
            budget -= computed_part;
            if completes && first {
                self.emit_token(idx, &mut sends, p);
            }
            self.push_stored(&mut kv, &mut spans, &mut inserted, idx, completed, p);
        }

        if p.prefill_first && !prefill_pass {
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
                let mut out = KvOut {
                    kv: &mut kv,
                    spans: &spans,
                    inserted: &mut inserted,
                };
                if self.ensure(i, 1, p, &mut out, &mut evicted, at).is_err() {
                    continue;
                }
                decode_ctx += u64::from(self.running[i].seq_len());
                let completed = self.flush_decode_block(i, p);
                self.emit_token(i, &mut sends, p);
                num_decode += 1;
                decode_tokens += 1;
                budget -= 1;
                self.push_stored(&mut kv, &mut spans, &mut inserted, i, completed, p);
                i += 1;
            }
        }

        // Capture pre-retirement load after this pass's admissions/preemptions and
        // before finished requests release their active blocks.
        let pass_load = self.pass_load(p);
        let mut running = std::mem::take(&mut self.running);
        running.retain_mut(|r| {
            if r.finished() || r.events.is_closed() {
                if r.finished() {
                    sends.push((
                        r.events.clone(),
                        GenEvent::Done {
                            finish_reason: "length",
                            prompt_tokens: r.prompt_tokens,
                            completion_tokens: r.generated,
                            cached_tokens: r.cached_tokens,
                            scheduling: std::mem::take(&mut r.scheduling),
                        },
                    ));
                }
                self.cache_mamba_on_free(r, &mut kv, &mut inserted, p);
                self.release(r, p);
                Self::forget(&mut self.held_ids, &r.request_id);
                false
            } else {
                true
            }
        });
        self.running = running;
        let prefill_left = self.waiting.iter().any(|w| !w.req.events.is_closed())
            || self.running.iter().any(RunningReq::prefilling);
        if p.prefill_first
            && p.prefill_plan_ahead
            && (prefill_left || (prefill_pass && !self.running.is_empty()))
        {
            self.planned_cutoff = Some(self.next_arrival_seq);
        }
        debug_assert_eq!(
            self.held_ids.values().sum::<usize>(),
            self.in_flight(),
            "every running or queued entry is counted under its id"
        );

        let prefill_ms =
            p.timing.prefill_pass_ms(prefill_tokens, largest_chunk) * p.pass_time_scale;
        let decode_ms = p.timing.decode_ms(
            num_decode,
            decode_ctx,
            p.decode_reference_tokens.unwrap_or(p.kv_capacity_tokens),
        ) * p.pass_time_scale;
        let restore_ms = f64::from(restored_tokens) * p.global_l3_ms_per_token;
        let mut duration = ms_to_duration(prefill_ms + decode_ms + restore_ms);
        if duration.is_zero() && !self.is_idle() {
            duration = Duration::from_millis(1); // never busy-spin while work remains
        }
        let secs = duration.as_secs_f64();
        let throughput_sample = if secs > 0.0 && decode_tokens > 0 {
            f64::from(decode_tokens) / secs
        } else {
            0.0
        };
        self.gen_tp_ewma = ewma(self.gen_tp_ewma, throughput_sample, 0.3);
        let prefill_sample = (prefill_tokens > 0 && prefill_ms > 0.0)
            .then(|| f64::from(prefill_tokens) / (prefill_ms.min(MAX_TIMING_MS) / 1000.0));

        let (batch, tiers) = self.finish_batches(kv, &mut spans, p);
        // Reconcile against the post-pass pool so a key inserted and evicted in
        // one pass never appears in both mirror deltas.
        let inserted = self.reconcile_inserted(inserted, p);
        #[cfg(test)]
        let raw_evicted = evicted.clone();
        evicted.retain(|key| !self.pool.refs.contains_key(key));
        Step {
            duration,
            sends,
            batch,
            spans,
            // `finish_pass` fills in the waiting uncached count after the pass's tier write.
            snapshot: self.snapshot_with(p, 0),
            pass_load,
            inserted,
            evicted,
            tiers,
            #[cfg(test)]
            raw_evicted,
            cleared,
            admitted,
            restored_tokens: l3_restored_tokens,
            prefill_sample,
        }
    }

    fn finish_batches(
        &mut self,
        mut kv: Vec<common::KvCacheEvent>,
        spans: &mut [(usize, Vec<u32>)],
        p: &EngineParams,
    ) -> (Option<common::KvEventBatch>, TierPass) {
        self.mamba_free.clear();
        let g = &p.kv_cache_groups;
        let main = g.iter().position(KvCacheGroup::is_main).map(|i| i as u32);
        coalesce(&mut kv, spans, &mut self.kv_event_id, main);
        let (mut trim, mut trimmed) = (Vec::new(), Vec::new());
        let caps = g.iter().zip(&p.tiers.group_cache_blocks);
        for (i, (g, cap)) in caps.take(8).enumerate() {
            if let Some(cap) = cap.filter(|_| !g.is_main()) {
                let dropped = self.pool.trim_group(1u8 << i, cap);
                self.push_dropped(&mut trim, &[], &dropped, p);
                trimmed.extend(dropped.iter().map(|&(k, _)| (k, self.pool.groups_of(k, 0))));
            }
        }
        coalesce(&mut trim, &mut [], &mut self.kv_event_id, main);
        let (b1, b2) = (self.build_kv_batch(kv, p), self.build_kv_batch(trim, p));
        let (batch, trim_batch) = if b1.is_some() { (b1, b2) } else { (b2, None) };
        let tiers = TierPass {
            trim_batch,
            trimmed,
            host: self.host.take_changes(),
        };
        (batch, tiers)
    }

    fn build_kv_batch(
        &mut self,
        kv: Vec<common::KvCacheEvent>,
        p: &EngineParams,
    ) -> Option<common::KvEventBatch> {
        let next = self.next_kv_seq.unwrap_or(self.kv_seq + 1);
        if kv.is_empty() || next == u64::MAX {
            return None;
        }
        (self.kv_seq, self.next_kv_seq) = (next, None);
        Some(common::KvEventBatch {
            sequence_number: self.kv_seq,
            timestamp: unix_seconds(),
            events: kv,
            dp_rank: Some(p.dp_rank),
            snapshot: None,
            load: None,
            publisher_incarnation: 0,
            replayed: false,
        })
    }

    fn reconcile_inserted(&self, inserted: Vec<u64>, p: &EngineParams) -> Vec<(u64, u8)> {
        let unrecorded = unrecorded_mask(&p.kv_cache_groups);
        let mut seen = KeySet::default();
        inserted
            .into_iter()
            .filter(|key| seen.insert(*key) && self.pool.refs.contains_key(key))
            .map(|key| (key, self.pool.groups_of(key, unrecorded)))
            .collect()
    }

    fn deliver_sends(
        &mut self,
        mut sends: Vec<(EventSink, GenEvent)>,
        mut deliver: impl FnMut(EventSink, GenEvent),
    ) {
        for (tx, ev) in sends.drain(..) {
            deliver(tx, ev);
        }
        self.spare_sends = sends;
    }

    fn ensure(
        &mut self,
        idx: usize,
        add: u32,
        p: &EngineParams,
        out: &mut KvOut<'_>,
        evicted: &mut Vec<u64>,
        at: Instant,
    ) -> Result<(), SelfPreempted> {
        let bs = p.block_size.max(1);
        let before = self.running[idx].seq_len();
        let need = blocks_for(before + add, bs) - blocks_for(before, bs);
        if need == 0 {
            return Ok(());
        }
        let mut freed = Vec::new();
        let outcome = loop {
            if self.pool.reserve(need, p.capacity_blocks(), &mut freed) {
                break Ok(());
            }
            if self.running.len() == 1 {
                self.pool
                    .force_reserve(need, p.capacity_blocks(), &mut freed);
                break Ok(());
            }
            let victim = self.running.len() - 1;
            self.preempt_last_at(p, at, Some(out));
            if victim == idx {
                break Err(SelfPreempted);
            }
        };
        evicted.extend(freed.iter().copied());
        self.push_removed_with_spans(out.kv, out.spans, freed, p);
        outcome
    }

    #[cfg(test)]
    fn preempt_last(&mut self, p: &EngineParams) {
        let (mut kv, mut inserted) = (Vec::new(), Vec::new());
        let mut out = KvOut {
            kv: &mut kv,
            spans: &[],
            inserted: &mut inserted,
        };
        self.preempt_last_at(p, Instant::now(), Some(&mut out));
        assert!(
            kv.is_empty() && inserted.is_empty(),
            "preempt_last dropped a KV event"
        );
    }

    fn preempt_last_at(&mut self, p: &EngineParams, at: Instant, on_free: Option<&mut KvOut<'_>>) {
        let Some(mut r) = self.running.pop() else {
            return;
        };
        debug_assert!(!r.finished(), "a finished request is never preempted");
        if let Some(out) = on_free {
            self.cache_mamba_on_free(&r, out.kv, out.inserted, p);
        }
        self.release(&r, p);
        self.preemptions += 1;
        r.scheduling.push(SchedEvent {
            kind: SchedKind::Preempted,
            at,
        });
        let output = &r.output_ids[r.resumed_output as usize..];
        let mut seq = r.seq_prompt;
        seq.extend_from_slice(output);
        let seq_key = r.seq_key.map(|mut ids| {
            ids.extend_from_slice(output);
            ids
        });
        let (keys, rolling_hash) = namespaced_blocks(
            seq_key.as_deref().unwrap_or(&seq),
            p.block_size.max(1) as usize,
            r.cache_salt.as_deref(),
            r.namespace.as_deref(),
        );
        self.waiting.push_front(WaitingReq {
            req: QueuedRequest {
                request_id: r.request_id,
                prompt_token_ids: seq,
                max_new: r.max_new,
                choice: r.choice,
                events: r.events,
            },
            key_ids: seq_key,
            cache_salt: r.cache_salt,
            namespace: r.namespace,
            keys,
            rolling_hash,
            prompt_tokens: r.prompt_tokens,
            uncached_tokens: None,
            oracle_tokens: 0,
            enqueued_at: at,
            arrival_seq: 0,
            resume: Some(Resume {
                generated: r.generated,
                output_ids: r.output_ids,
                cached_tokens: r.cached_tokens,
                token_seed: r.token_seed,
            }),
            scheduling: r.scheduling,
        });
    }

    fn cache_mamba_on_free(
        &mut self,
        r: &RunningReq,
        kv: &mut Vec<common::KvCacheEvent>,
        inserted: &mut Vec<u64>,
        p: &EngineParams,
    ) {
        if !p.prefix_cache {
            return;
        }
        let bs = p.block_size.max(1) as usize;
        let prompt_full_blocks = r.prompt_tokens as usize / bs;
        let Some(idx) = r.held.len().checked_sub(1) else {
            return;
        };
        if idx < prompt_full_blocks {
            return;
        }
        let key = r.held[idx];
        let unrecorded = unrecorded_mask(&p.kv_cache_groups);
        let mamba_groups: u8 = p
            .kv_cache_groups
            .iter()
            .take(8)
            .enumerate()
            .filter(|(g, group)| {
                group.kind == "mamba" && self.pool.groups_of(key, unrecorded) & (1u8 << g) == 0
            })
            .fold(0u8, |mask, (g, _)| mask | (1u8 << g));
        if mamba_groups == 0 || !self.pool.refs.contains_key(&key) {
            return;
        }
        let token_ids: Vec<u32> = r
            .seq_prompt
            .iter()
            .chain(&r.output_ids[r.resumed_output as usize..])
            .skip(idx * bs)
            .take(bs)
            .copied()
            .collect();
        debug_assert_eq!(token_ids.len(), bs);
        let parent = idx.checked_sub(1).map(|pos| r.held[pos] as i64);
        let namespace = r.namespace.as_deref();
        let adapter = namespace.and_then(RequestNamespace::adapter);
        let salt = r.cache_salt.as_deref().filter(|_| idx == 0);
        let block = common::KvBlock {
            block_hash: key as i64,
            token_ids,
            block_size: p.block_size as i32,
            lora_id: adapter.and_then(|a| a.id),
            cache_level: None,
            extra_keys: extra_keys(namespace, salt, idx * bs, bs),
        };
        for (group_idx, group) in p.kv_cache_groups.iter().take(8).enumerate() {
            if mamba_groups & (1u8 << group_idx) == 0 {
                continue;
            }
            self.pool.mark_stored(key, group_idx);
            self.mamba_free.insert(key);
            inserted.push(key);
            self.kv_event_id += 1;
            kv.push(common::KvCacheEvent {
                event_id: self.kv_event_id,
                data: Some(common::kv_cache_event::Data::Stored(
                    common::KvBlocksStored {
                        blocks: vec![block.clone()],
                        parent_block_hash: parent,
                        group_idx: Some(group_idx as u32),
                        kv_cache_spec_kind: Some(group.kind.clone()),
                        lora_name: adapter.map(|a| a.name.clone()),
                        cache_salt: r.cache_salt.clone(),
                        ..Default::default()
                    },
                )),
            });
        }
        if p.tiers.host_write_through {
            self.copy_host(kv, &[(key, self.pool.groups_of(key, 0))], p);
        }
    }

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

    fn apply_prefill(&mut self, idx: usize, chunk: u32, p: &EngineParams) -> Vec<Completed> {
        let bs = p.block_size.max(1) as usize;
        let has_sparse = has_sparse_group(&p.kv_cache_groups);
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
                if p.prefix_cache {
                    let fresh = self.pool.register(key);
                    if fresh || has_sparse || p.tiers.host_write_through {
                        let tokens = std::mem::take(&mut r.pending);
                        stored.push(Completed {
                            index,
                            key,
                            tokens,
                            fresh,
                        });
                        if pos + 1 < end {
                            r.pending.reserve(bs);
                        }
                    } else {
                        r.pending.clear();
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

    /// Must run after a successful `ensure` and before `emit_token` on the request's next decode pass.
    fn flush_decode_block(&mut self, idx: usize, p: &EngineParams) -> Vec<Completed> {
        let bs = p.block_size.max(1) as usize;
        let r = &mut self.running[idx];
        debug_assert!(r.pending.len() <= bs);
        if r.pending.len() != bs {
            return Vec::new();
        }
        let index = r.held.len();
        let key = r.rolling_hash;
        r.held.push(key);
        let ok = p.prefix_cache.then(|| self.pool.register(key));
        let stored = if let Some(fresh) = ok.filter(|&f| f || p.tiers.host_write_through) {
            let tokens = std::mem::take(&mut r.pending);
            vec![Completed {
                index,
                key,
                tokens,
                fresh,
            }]
        } else {
            r.pending.clear();
            Vec::new()
        };
        self.running[idx].partial = false;
        stored
    }

    fn emit_token(&mut self, idx: usize, sends: &mut Vec<(EventSink, GenEvent)>, p: &EngineParams) {
        let bs = p.block_size.max(1) as usize;
        let r = &mut self.running[idx];
        debug_assert!(r.pending.len() < bs);
        let token_id = p
            .output_prefix
            .get(r.generated as usize)
            .copied()
            .unwrap_or_else(|| next_token(r, p.output_table.as_deref()));
        r.generated += 1;
        r.output_ids.push(token_id);
        if r.pending.is_empty() {
            let start = r.held.len() * bs;
            r.rolling_hash = fold_media(r.rolling_hash, r.namespace.as_deref(), start, bs);
        }
        r.rolling_hash = fnv_step(r.rolling_hash, token_id);
        r.pending.reserve(bs.saturating_sub(r.pending.len()));
        r.pending.push(token_id);
        r.partial = true;
        let scheduling = std::mem::take(&mut r.scheduling);
        sends.push((
            r.events.clone(),
            GenEvent::Token {
                token_id,
                prompt_tokens: r.prompt_tokens,
                cached_tokens: r.cached_tokens,
                scheduling,
            },
        ));
    }

    #[cfg(test)]
    fn push_removed(
        &mut self,
        kv: &mut Vec<common::KvCacheEvent>,
        freed: Vec<u64>,
        p: &EngineParams,
    ) {
        self.push_removed_with_spans(kv, &[], freed, p);
    }

    fn push_removed_with_spans(
        &mut self,
        kv: &mut Vec<common::KvCacheEvent>,
        spans: &[(usize, Vec<u32>)],
        freed: Vec<u64>,
        p: &EngineParams,
    ) {
        if freed.is_empty() || !p.prefix_cache {
            return;
        }
        let unrec = unrecorded_mask(&p.kv_cache_groups);
        let take = |k| (k, self.pool.take_groups_of(k, unrec));
        let dropped: Vec<_> = freed.into_iter().map(take).collect();
        self.push_dropped(kv, spans, &dropped, p);
        dropped.iter().for_each(|&(k, _)| self.host.forget(k));
    }

    fn copy_host(&mut self, kv: &mut Vec<common::KvCacheEvent>, l: &[(u64, u8)], p: &EngineParams) {
        let spec = |g: u32| {
            let g = &p.kv_cache_groups[g as usize];
            let w = (g.sliding_window > 0).then_some(g.sliding_window);
            (g.kind.clone(), w)
        };
        for data in self.host.copy(l, p.tiers.host_cache_blocks, spec) {
            self.kv_event_id += 1;
            let (event_id, data) = (self.kv_event_id, Some(data));
            kv.push(common::KvCacheEvent { event_id, data });
        }
    }

    /// Host copies go first, so a reader never finds an evicted block on no tier.
    fn push_dropped(
        &mut self,
        kv: &mut Vec<common::KvCacheEvent>,
        spans: &[(usize, Vec<u32>)],
        dropped: &[(u64, u8)],
        p: &EngineParams,
    ) {
        let group_count = p.kv_cache_groups.len().clamp(1, 8);
        let mut per_group: Vec<Vec<i64>> = vec![Vec::new(); group_count];
        for &(key, mask) in dropped {
            for (group, hashes) in per_group.iter_mut().enumerate() {
                if mask & (1u8 << group) != 0 {
                    if p.kv_cache_groups
                        .get(group)
                        .is_some_and(|g| g.kind == "mamba")
                        && self.mamba_free.contains(&key)
                        && cancel_pass_mamba_store(kv, spans, &mut self.kv_event_id, group, key)
                    {
                        continue;
                    }
                    hashes.push(key as i64);
                }
            }
        }
        self.copy_host(kv, dropped, p);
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

    fn push_stored(
        &mut self,
        kv: &mut Vec<common::KvCacheEvent>,
        spans: &mut Vec<(usize, Vec<u32>)>,
        inserted: &mut Vec<u64>,
        idx: usize,
        completed: Vec<Completed>,
        p: &EngineParams,
    ) {
        if completed.is_empty() || !p.prefix_cache {
            return;
        }
        inserted.extend(completed.iter().filter(|c| c.fresh).map(|c| c.key));
        let (pool, kv_event_id, running) = (&mut self.pool, &mut self.kv_event_id, &self.running);
        let block_size = p.block_size.max(1) as usize;
        let request = &running[idx];
        let cache_salt = request.cache_salt.clone();
        let namespace = request.namespace.as_deref();
        let adapter = namespace.and_then(RequestNamespace::adapter);
        let held = &request.held;
        let prompt_tokens = request.prompt_tokens as usize;
        let resend_boundary = (prompt_tokens.max(1) - 1) / block_size;
        let prompt_full_blocks = prompt_tokens / block_size;
        let unrecorded = unrecorded_mask(&p.kv_cache_groups);
        let blocks: Vec<CompletedBlock> = completed
            .into_iter()
            .map(|c| {
                let salt = cache_salt.as_deref().filter(|_| c.index == 0);
                let extra_keys = extra_keys(namespace, salt, c.index * block_size, block_size);
                CompletedBlock {
                    index: c.index,
                    key: c.key,
                    fresh: c.fresh,
                    block: common::KvBlock {
                        block_hash: c.key as i64,
                        token_ids: c.tokens,
                        block_size: p.block_size as i32,
                        lora_id: adapter.and_then(|a| a.id),
                        cache_level: None,
                        extra_keys,
                    },
                }
            })
            .collect();
        let prompt_end = blocks.partition_point(|b| b.index < prompt_full_blocks);
        let mut emit = |group_idx: usize,
                        group: &KvCacheGroup,
                        kept: Vec<common::KvBlock>,
                        parent: Option<u64>,
                        span: Option<Vec<u32>>| {
            if let Some(span) = span {
                spans.push((kv.len(), span));
            }
            *kv_event_id += 1;
            kv.push(common::KvCacheEvent {
                event_id: *kv_event_id,
                data: Some(common::kv_cache_event::Data::Stored(
                    common::KvBlocksStored {
                        blocks: kept,
                        parent_block_hash: parent.map(|k| k as i64),
                        group_idx: Some(group_idx as u32),
                        kv_cache_spec_kind: Some(group.kind.clone()),
                        kv_cache_spec_sliding_window: (group.sliding_window > 0)
                            .then_some(group.sliding_window),
                        lora_name: adapter.map(|a| a.name.clone()),
                        cache_salt: cache_salt.clone(),
                        ..Default::default()
                    },
                )),
            });
        };
        let host_on = p.tiers.host_cache_blocks != 0;
        let has_main = p.kv_cache_groups.iter().any(KvCacheGroup::is_main);
        let mut sp = vec![None; usize::from(host_on && !has_main) * blocks.len()];
        for (group_idx, group) in p.kv_cache_groups.iter().take(8).enumerate() {
            if group.is_main() {
                let mut s = 0;
                while s < blocks.len() {
                    if !blocks[s].fresh {
                        s += 1;
                        continue;
                    }
                    let mut e = s + 1;
                    while e < blocks.len()
                        && blocks[e].fresh
                        && blocks[e].index == blocks[e - 1].index + 1
                    {
                        e += 1;
                    }
                    let parent = blocks[s].index.checked_sub(1).map(|pos| held[pos]);
                    let kept = blocks[s..e]
                        .iter()
                        .map(|b| {
                            pool.mark_stored(b.key, group_idx);
                            b.block.clone()
                        })
                        .collect();
                    emit(group_idx, group, kept, parent, None);
                    s = e;
                }
                continue;
            }
            let bit = 1u8 << group_idx;
            let prompt = &blocks[..prompt_end];
            let (mut span_base, mut s) = (0, 0);
            while s < prompt.len() {
                let want = |j: usize| {
                    group.retains(
                        prompt[j].index,
                        resend_boundary,
                        prompt_full_blocks,
                        block_size,
                    ) && pool.groups_of(prompt[j].key, unrecorded) & bit == 0
                };
                if !want(s) {
                    s += 1;
                    continue;
                }
                let mut e = s + 1;
                while e < prompt.len() && want(e) {
                    e += 1;
                }
                let span_start =
                    if s > span_base && pool.groups_of(prompt[s - 1].key, unrecorded) & bit != 0 {
                        s
                    } else {
                        span_base
                    };
                let parent = prompt[span_start].index.checked_sub(1).map(|pos| held[pos]);
                let kept = prompt[s..e]
                    .iter()
                    .map(|b| {
                        pool.mark_stored(b.key, group_idx);
                        if !b.fresh {
                            inserted.push(b.key);
                        }
                        b.block.clone()
                    })
                    .collect();
                let span = (span_start < s).then(|| {
                    prompt[span_start..e]
                        .iter()
                        .flat_map(|b| b.block.token_ids.iter().copied())
                        .collect()
                });
                emit(group_idx, group, kept, parent, span);
                let mut prev = parent;
                for (slot, b) in sp.get_mut(s..e).into_iter().flatten().zip(&prompt[s..e]) {
                    let next = (group_idx == 0 || slot.is_none()).then(|| prev.map(|k| k as i64));
                    (*slot, prev) = (next.or(*slot), Some(b.key));
                }
                span_base = e;
                s = e;
            }
        }
        for (i, b) in blocks.iter().enumerate().filter(|_| host_on) {
            let par = sp.get(i).copied().flatten();
            if b.fresh || par.is_some() {
                let mut s = common::KvBlocksStored::default();
                let par = par.unwrap_or_else(|| b.index.checked_sub(1).map(|p| held[p] as i64));
                (s.blocks, s.parent_block_hash) = (vec![b.block.clone()], par);
                (s.lora_name, s.cache_salt) = (adapter.map(|a| a.name.clone()), cache_salt.clone());
                self.host.remember(b.key, s);
            }
        }
        if p.tiers.host_write_through {
            let lane = |b: &CompletedBlock| (b.key, pool.groups_of(b.key, 0));
            let copied: Vec<_> = blocks.iter().rev().map(lane).collect();
            self.copy_host(kv, &copied, p);
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LoadsLike {
    #[default]
    Mock,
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
    pub(crate) fn canned(running: usize) -> Self {
        Self {
            num_running_reqs: i32::try_from(running).unwrap_or(i32::MAX),
            max_total_num_tokens: 1_000_000,
            ..Self::default()
        }
    }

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

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
const CACHE_SALT_DOMAIN: &[u8] = b"mock_worker.cache_salt.v1\0";
const LORA_DOMAIN: &[u8] = b"mock_worker.lora.v1\0";
const MEDIA_DOMAIN: &[u8] = b"mock_worker.media.v1\0";

fn normalize_salt(salt: Option<String>) -> Option<String> {
    salt.filter(|s| !s.is_empty())
}

fn salt_seed(salt: Option<&str>) -> u64 {
    let Some(salt) = salt.filter(|s| !s.is_empty()) else {
        return FNV_OFFSET;
    };
    fold_text(FNV_OFFSET, CACHE_SALT_DOMAIN, salt)
}

fn namespace_seed(cache_salt: Option<&str>, namespace: Option<&RequestNamespace>) -> u64 {
    let seed = salt_seed(cache_salt);
    let adapter = namespace.and_then(RequestNamespace::adapter);
    adapter.map_or(seed, |a| fold_text(seed, LORA_DOMAIN, &a.name))
}

fn fold_media(
    h: u64,
    namespace: Option<&RequestNamespace>,
    start: usize,
    block_size: usize,
) -> u64 {
    namespace
        .into_iter()
        .flat_map(|namespace| namespace.media_in(start, block_size))
        .fold(h, |h, (identifier, offset)| {
            fold_bytes(
                fold_text(h, MEDIA_DOMAIN, identifier),
                &offset.to_le_bytes(),
            )
        })
}

fn fold_text(h: u64, domain: &[u8], text: &str) -> u64 {
    let len = (text.len() as u64).to_le_bytes();
    [domain, &len, text.as_bytes()]
        .into_iter()
        .fold(h, fold_bytes)
}

fn fold_bytes(h: u64, bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .fold(h, |h, &b| (h ^ u64::from(b)).wrapping_mul(FNV_PRIME))
}

/// A block's keys in the order vLLM hashes them: adapter, media, then the salt.
fn extra_keys(
    namespace: Option<&RequestNamespace>,
    salt: Option<&str>,
    start: usize,
    block_size: usize,
) -> Vec<common::KvBlockExtraKey> {
    use common::kv_block_extra_key::Key;
    let text = |text: &str| Key::Text(text.to_string());
    let adapter = namespace.and_then(RequestNamespace::adapter);
    let media = namespace
        .into_iter()
        .flat_map(|namespace| namespace.media_in(start, block_size))
        .map(|(identifier, offset)| {
            let identifier = identifier.to_string();
            Key::Multimodal(common::KvMultimodalKey { identifier, offset })
        });
    adapter
        .map(|a| text(&a.name))
        .into_iter()
        .chain(media)
        .chain(salt.map(text))
        .map(|key| common::KvBlockExtraKey { key: Some(key) })
        .collect()
}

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

type KeyMap<V> = HashMap<u64, V, BuildHasherDefault<KeyHasher>>;
type KeySet = HashSet<u64, BuildHasherDefault<KeyHasher>>;

#[derive(Default)]
struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }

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

fn unrecorded_mask(groups: &[KvCacheGroup]) -> u8 {
    groups
        .iter()
        .position(|group| KvCacheGroup::MAIN_KINDS.contains(&group.kind.as_str()))
        .map_or(0, |index| 1u8 << index)
}

fn cancel_pass_mamba_store(
    kv: &mut Vec<common::KvCacheEvent>,
    spans: &[(usize, Vec<u32>)],
    kv_event_id: &mut u64,
    group: usize,
    key: u64,
) -> bool {
    let target_group = Some(group as u32);
    let target_hash = key as i64;
    let Some(pos) = kv.iter().rposition(|ev| {
        matches!(
            &ev.data,
            Some(common::kv_cache_event::Data::Stored(s))
                if s.group_idx == target_group
                    && s.medium.is_none()
                    && s.kv_cache_spec_kind.as_deref() == Some("mamba")
                    && s.blocks.len() == 1
                    && s.blocks[0].block_hash == target_hash
        )
    }) else {
        return false;
    };
    // A span at or behind the store cannot exist today: no prefill follows a free-time store in a pass.
    if spans.iter().any(|(at, _)| *at >= pos) {
        return false;
    }
    kv.remove(pos);
    *kv_event_id -= 1;
    kv[pos..].iter_mut().for_each(|ev| ev.event_id -= 1);
    true
}

fn has_sparse_group(groups: &[KvCacheGroup]) -> bool {
    groups.iter().take(8).any(|group| !group.is_main())
}

fn match_blocks_in_groups(
    main: usize,
    keys: &[u64],
    prompt_len: Option<u32>,
    groups: &[KvCacheGroup],
    block_size: u32,
    prefix_hit_step: Option<u32>,
    mask_of: impl Fn(u64) -> u8,
) -> (usize, bool) {
    let bs = block_size.max(1);
    let step = hit_step_blocks(bs, prefix_hit_step);
    if !has_sparse_group(groups) {
        return (main.min(keys.len()), false);
    }
    let keys = match prompt_len {
        Some(0) => &keys[..0],
        Some(len) => &keys[..keys.len().min(((len - 1) / bs) as usize)],
        None => keys,
    };
    (
        hit_over_groups_step(main, keys, groups, bs as usize, step, mask_of),
        true,
    )
}

/// How many blocks a match over every tier (`mask`) adds to the device's own.
fn past_device(
    on: bool,
    (local, keys, len): (usize, &[u64], Option<u32>),
    (g, bs, step): (&[KvCacheGroup], u32, Option<u32>),
    mask: impl Fn(u64) -> u8,
) -> usize {
    let main = on.then(|| keys.iter().take_while(|k| mask(**k) != 0).count());
    let n = main.map_or(0, |m| {
        match_blocks_in_groups(m, keys, len, g, bs, step, mask).0
    });
    n.saturating_sub(local)
}

#[cfg(test)]
fn hit_over_groups(
    main: usize,
    keys: &[u64],
    groups: &[KvCacheGroup],
    block_size: usize,
    mask_of: impl Fn(u64) -> u8,
) -> usize {
    hit_over_groups_step(main, keys, groups, block_size, 1, mask_of)
}

fn hit_over_groups_step(
    main: usize,
    keys: &[u64],
    groups: &[KvCacheGroup],
    block_size: usize,
    step_blocks: usize,
    mask_of: impl Fn(u64) -> u8,
) -> usize {
    let step = step_blocks.max(1);
    let no_main_group = !groups
        .iter()
        .any(|group| KvCacheGroup::MAIN_KINDS.contains(&group.kind.as_str()));
    let mut cur = if no_main_group {
        keys.len()
    } else {
        main.min(keys.len())
    };
    if cur == 0 || (!no_main_group && groups.len() <= 1) {
        return (cur / step) * step;
    }
    cur = (cur / step) * step;
    if cur == 0 {
        return 0;
    }
    loop {
        let start = cur;
        for (index, group) in groups.iter().enumerate().take(8) {
            let bit = 1u8 << index;
            let kept = |at: usize| mask_of(keys[at]) & bit != 0;
            let hit = match group.kind.as_str() {
                "sliding_window" | "sliding_window_mla" => {
                    let need = group.window_blocks(block_size);
                    if need == 0 {
                        0
                    } else {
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
                }
                "mamba" => (0..cur).rev().find(|&at| kept(at)).map_or(0, |at| at + 1),
                _ => cur,
            };
            cur = cur.min(hit);
        }
        cur = (cur / step) * step;
        if cur == start || cur == 0 {
            return cur;
        }
    }
}

fn prompt_blocks(ids: &[u32], block_size: usize) -> (Vec<u64>, u64) {
    namespaced_blocks(ids, block_size, None, None)
}

/// The key of each full block, and the hash after the partial one that output tokens continue.
fn namespaced_blocks(
    ids: &[u32],
    block_size: usize,
    cache_salt: Option<&str>,
    namespace: Option<&RequestNamespace>,
) -> (Vec<u64>, u64) {
    let seed = namespace_seed(cache_salt, namespace);
    let hash = |h: u64, tokens: &[u32]| tokens.iter().fold(h, |h, &t| fnv_step(h, t));
    if block_size == 0 {
        return (Vec::new(), hash(seed, ids));
    }
    let mut keys = Vec::with_capacity(ids.len() / block_size);
    let mut h = seed;
    for (index, block) in ids.chunks(block_size).enumerate() {
        h = hash(
            fold_media(h, namespace, index * block_size, block_size),
            block,
        );
        if block.len() == block_size {
            keys.push(h);
        }
    }
    (keys, h)
}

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

#[cfg(test)]
pub(crate) type StepSpans = Vec<(usize, Vec<u32>)>;

#[cfg(test)]
pub(crate) fn step_batches_for_test(
    p: &EngineParams,
    prompt: Vec<u32>,
    max_new: u32,
    salt: Option<String>,
) -> Vec<(common::KvEventBatch, StepSpans)> {
    let mut st = SchedulerState::new();
    let (tx, _rx) = mpsc::unbounded_channel();
    st.enqueue_salted(
        NewRequest {
            request_id: "test".to_string(),
            prompt_token_ids: prompt,
            max_new,
            choice: 0,
            events: tx,
        },
        None,
        salt,
        p,
    );
    let mut out = Vec::new();
    while !st.is_idle() {
        let step = st.step(p);
        if let Some(batch) = step.batch {
            out.push((batch, step.spans));
        }
    }
    out
}

#[cfg(test)]
pub(crate) type SequenceStep = (u32, Vec<(common::KvEventBatch, StepSpans)>);

#[cfg(test)]
pub(crate) fn step_sequence_for_test(
    p: &EngineParams,
    requests: &[(&str, Vec<u32>, u32)],
) -> Vec<SequenceStep> {
    step_passes_for_test(p, requests)
        .into_iter()
        .map(|(cached, passes)| (cached, passes.into_iter().flatten().collect()))
        .collect()
}

#[cfg(test)]
pub(crate) type PassSequence = (u32, Vec<Option<(common::KvEventBatch, StepSpans)>>);

#[cfg(test)]
pub(crate) fn step_passes_for_test(
    p: &EngineParams,
    requests: &[(&str, Vec<u32>, u32)],
) -> Vec<PassSequence> {
    let mut st = SchedulerState::new();
    let mut out = Vec::new();
    for (id, prompt, max_new) in requests {
        let (tx, _rx) = mpsc::unbounded_channel();
        st.enqueue(
            NewRequest {
                request_id: (*id).to_string(),
                prompt_token_ids: prompt.clone(),
                max_new: *max_new,
                choice: 0,
                events: tx,
            },
            p,
        );
        let mut cached = 0u32;
        let mut passes = Vec::new();
        while !st.is_idle() {
            let step = st.step(p);
            if let Some(admitted) = step.admitted.first() {
                cached = admitted.cached_tokens;
            }
            passes.push(step.batch.map(|batch| (batch, step.spans)));
        }
        out.push((cached, passes));
    }
    out
}

#[cfg(test)]
mod tier_tests;

#[cfg(test)]
mod tier_tests_extra {
    use std::sync::mpsc as sync_mpsc;

    use anyhow::{Context as _, Result};
    use engine_servicer::kv_wire::Normalizer;
    use futures::FutureExt as _;
    use smg_grpc_client::common_proto::KvEventBatch;
    use tokio::{task::yield_now, time::timeout};

    use super::{
        tier_tests::{run, *},
        *,
    };

    async fn park_at_publish(engine: &Engine, trigger: impl FnOnce()) -> Result<i64> {
        let (locked_tx, locked_rx) = oneshot::channel();
        let (release_tx, release_rx) = sync_mpsc::channel();
        let shared = Arc::clone(&engine.shared);
        let holder = std::thread::spawn(move || {
            let snap = rw_read(&shared.snapshot);
            let _ = locked_tx.send(snap.snapshot.num_kv_batches);
            let _ = release_rx.recv();
        });
        let seen = timeout(BOUND, locked_rx).await??;
        trigger();
        let waited = timeout(BOUND, async {
            while engine.shared.kv_replay.try_lock().is_ok() {
                yield_now().await;
            }
        })
        .await;
        let _ = release_tx.send(());
        holder.join().expect("snapshot holder");
        waited?;
        Ok(seen)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn split_batch_staging_holds_replay_lock_across_both_batches_and_publish() -> Result<()> {
        let p = EngineParams::default();
        let (tx, _rx) = mpsc::unbounded_channel();
        let (kv_tx, _) = broadcast::channel(16);
        let (pub_tx, _pub_rx) = mpsc::unbounded_channel();
        let (del_tx, _del_rx) = mpsc::unbounded_channel();
        let engine = Engine {
            tx,
            shared: Arc::new(EngineShared::new(
                &p,
                "stage-lock".into(),
                kv_tx,
                pub_tx,
                del_tx,
            )),
        };
        let (done, reads) = (
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicUsize::new(0)),
        );
        let (e_sub, d_sub, r_sub) = (engine.clone(), Arc::clone(&done), Arc::clone(&reads));
        let reader = std::thread::spawn(move || {
            while !d_sub.load(Ordering::Acquire) || r_sub.load(Ordering::Relaxed) == 0 {
                let (mut stream, _, _) = e_sub.subscribe_kv_checked(0);
                let load = e_sub.load().num_kv_batches as u64;
                let mut max_seq = 0u64;
                while let Some(Some(Ok(b))) = stream.next().now_or_never() {
                    if b.replayed {
                        max_seq = max_seq.max(b.sequence_number);
                    }
                }
                r_sub.fetch_add(1, Ordering::Relaxed);
                if max_seq > load || !max_seq.is_multiple_of(2) {
                    return Some((max_seq, load));
                }
            }
            None
        });
        let dummy = SchedulerState::new();
        for round in 1..=400u64 {
            let (s1, s2) = (round * 2 - 1, round * 2);
            let b = |sequence_number| KvEventBatch {
                sequence_number,
                ..Default::default()
            };
            let (_, e1, g) = stage_kv_batch(&engine.shared, Some(b(s1)), 8);
            let (_, e2, g) = stage_locked(&engine.shared, Some(b(s2)), 8, g);
            engine.shared.publish(
                &dummy,
                LoadSnapshot {
                    num_kv_batches: s2 as i64,
                    ..Default::default()
                },
            );
            drop(g);
            drop((e1, e2));
        }
        done.store(true, Ordering::Release);
        assert_eq!(reader.join().expect("reader"), None);
        assert!(reads.load(Ordering::Relaxed) > 0);

        let pass_eng = Engine::spawn(hybrid(64, capped(1)));
        pass_eng.pause();
        let rx = submit(&pass_eng, &prompt(1, 2), 1, None, None);
        timeout(BOUND, async {
            while pass_eng.in_flight() < 1 {
                yield_now().await;
            }
        })
        .await?;
        let seen = park_at_publish(&pass_eng, || pass_eng.resume()).await?;
        assert_eq!(seen, 0);
        finish(rx).await?;
        assert_eq!(
            (
                pass_eng.load().num_kv_batches,
                batches(&pass_eng, 0).await?.len()
            ),
            (2, 2)
        );

        for do_abort in [true, false] {
            let eng = Engine::spawn(EngineParams {
                timing: slow_timing(),
                ..mamba_cfg(64, cap_host(8, &[None, Some(0)]))
            });
            let mut rx = submit(&eng, &whole(1, 1), 10, None, None);
            wait_tokens(&mut rx, 5).await?;
            eng.pause();
            assert!(!eng.reset_prefix_cache(false).await, "wait until paused");
            let before = last_batch(&eng);
            let seen = park_at_publish(&eng, || {
                if do_abort {
                    eng.abort("1-10".to_string());
                } else {
                    drop(rx);
                    eng.reap_closed();
                }
            })
            .await?;
            assert_eq!(seen, before as i64);
            wait_idle(&eng).await?;
            assert_eq!(
                (
                    eng.load().num_kv_batches,
                    batches(&eng, before).await?.len()
                ),
                ((before + 2) as i64, 2)
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn chunked_window_only_host_write_through_keeps_emitted_parent_for_index() -> Result<()> {
        let p = EngineParams {
            max_batched_tokens: 8,
            kv_cache_groups: vec![window(4)],
            ..params(64, host(2, true))
        };
        let (p_chunk, suffix): (Vec<u32>, Vec<u32>) =
            ((601..=616).collect(), (609..=617).collect());
        let k = keys(&p_chunk);
        let mut st = SchedulerState::new();
        let (r, _rx) = request(&p_chunk, 0);
        st.enqueue(r, &p);
        assert!(st.step(&p).batch.is_none());
        let step2 = st.step(&p);
        let norm = relay_step(&mut Normalizer::new(), &step2)?;
        let hp: Vec<_> = cpu_stored(&norm)
            .into_iter()
            .map(|s| (s.blocks[0].block_hash as u64, s.parent_block_hash))
            .collect();
        assert_eq!(hp, [(k[2], Some(k[1] as i64)), (k[3], Some(k[2] as i64))]);
        let gw = gw_from_step(&step2)?;
        assert_eq!((gw.parentless_stores, gw.blocks.len()), (3, 0));
        assert_eq!(gw.content_hit_tokens(&suffix, BLOCK), 0);

        let eng = Engine::spawn(p.clone());
        run(&eng, &p_chunk).await?;
        assert_eq!(hit(&eng, &suffix), (0, 0));

        let (r2, _rx2) = request(&(601..=609u32).collect::<Vec<_>>(), 1);
        st.enqueue(r2, &p);
        assert_eq!(
            host_parent_of(&st.step(&p).batch.context("k1 root")?, k[1]),
            Some(None)
        );

        let p_win = EngineParams {
            kv_cache_groups: vec![window(8)],
            prefix_hit_step: Some(16),
            ..params(64, host(2, true))
        };
        let (p13, k13) = (prompt(1, 3), keys(&prompt(1, 3)));
        let (mut st2, _) = run_one(&p_win, &p13);
        for ids in [&prompt(101, 3), &p13] {
            let (rq, _rx) = request(ids, 1);
            st2.enqueue(rq, &p_win);
            let b = st2.step(&p_win).batch.context("recompute")?;
            if ids == &p13 {
                assert_eq!(host_parent_of(&b, k13[1]), Some(None));
            }
        }

        let p_mw = EngineParams {
            kv_cache_groups: vec![window(4), window(8)],
            ..params(64, host(4, true))
        };
        let b_mw = run_one(&p_mw, &p13).1.batch.context("mw")?;
        let mw: Vec<_> = cpu_stored(&[b_mw])
            .into_iter()
            .map(|s| {
                (
                    s.group_idx,
                    s.blocks[0].block_hash as u64,
                    s.parent_block_hash,
                )
            })
            .collect();
        assert_eq!(
            mw,
            [
                (Some(1), k13[1], None),
                (Some(0), k13[2], None),
                (Some(1), k13[2], None)
            ]
        );
        Ok(())
    }

    #[tokio::test]
    async fn salted_write_through_preserves_parent_before_child_and_cache_salt() -> Result<()> {
        let salt = Some("tenant-s".to_string());
        let (a, b, c): (Vec<u32>, Vec<u32>, Vec<u32>) =
            ((1..=5).collect(), (1..=13).collect(), (1..=4).collect());
        let ks = namespaced_blocks(&b, BLOCK as usize, salt.as_deref(), None).0;
        for groups in [
            vec![KvCacheGroup::full_attention()],
            vec![KvCacheGroup::full_attention(), window(12)],
        ] {
            let p = EngineParams {
                kv_cache_groups: groups.clone(),
                ..params(64, host(2, true))
            };
            let (_, step) = step_prompts(&p, &[(&a, 1), (&b, 1), (&c, 1)], Some("tenant-s"));
            let raw = step.batch.as_ref().context("salted batch")?;
            let norm = relay_step(&mut Normalizer::new(), &step)?;
            let cpu: Vec<_> = cpu_stored(&norm)
                .into_iter()
                .map(|s| {
                    (
                        s.group_idx,
                        s.blocks[0].block_hash as u64,
                        s.cache_salt.clone(),
                    )
                })
                .collect();
            assert!(
                cpu.iter().any(|&(g, h, _)| g == Some(0) && h == ks[1]),
                "{cpu:?}"
            );
            assert!(
                cpu.iter()
                    .filter(|&&(g, _, _)| g == Some(0))
                    .all(|(_, _, s)| s == &salt),
                "{cpu:?}"
            );
            if groups.len() == 2 {
                let g1: Vec<_> = describe_one(raw)
                    .into_iter()
                    .filter(|(n, _)| n.ends_with("CPU/1"))
                    .collect();
                assert_eq!(g1, [event("+CPU/1", &ks[..1]), event("+CPU/1", &ks[1..2])]);
                let gw = gw_from_step(&step)?;
                assert_eq!(
                    [ks[0], ks[1], ks[2]].map(|k| gw.group_copies(1, k)),
                    [2, 2, 1]
                );
            }
        }
        let d: Vec<u32> = (1..=9).collect();
        let (_, step1) = step_prompts(
            &params(64, host(1, true)),
            &[(&a, 1), (&d, 1)],
            Some("tenant-s"),
        );
        let norm = relay_step(&mut Normalizer::new(), &step1)?;
        let b_ev = cpu_stored(&norm)
            .into_iter()
            .find(|s| s.blocks[0].block_hash == ks[1] as i64);
        assert_eq!(b_ev.map(|s| s.cache_salt.clone()), Some(salt));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc as sync_mpsc;

    use super::*;

    // Held by each test that registers engines with the shared tier: an arrival scans the tier
    // once for each class of them in the fleet.
    static TIER_FLEET: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    type PublishClearHook = Box<dyn FnOnce() + Send>;

    static PUBLISH_CLEAR_HOOKS: OnceLock<Mutex<HashMap<usize, PublishClearHook>>> = OnceLock::new();

    pub(super) fn wait_publish_clear_hook(s: &Arc<EngineShared>) {
        let key = Arc::as_ptr(s) as usize;
        let hook = PUBLISH_CLEAR_HOOKS
            .get()
            .and_then(|map| map.lock().unwrap_or_else(|p| p.into_inner()).remove(&key));
        if let Some(hook) = hook {
            hook();
        }
    }

    struct PublishClearGate {
        key: usize,
        release_tx: sync_mpsc::Sender<()>,
    }

    impl PublishClearGate {
        fn hold(engine: &Engine) -> (Self, oneshot::Receiver<()>) {
            let key = Arc::as_ptr(&engine.shared) as usize;
            let (entered_tx, entered_rx) = oneshot::channel();
            let (release_tx, release_rx) = sync_mpsc::channel();
            PUBLISH_CLEAR_HOOKS
                .get_or_init(|| Mutex::new(HashMap::new()))
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .insert(
                    key,
                    Box::new(move || {
                        let _ = entered_tx.send(());
                        let _ = release_rx.recv();
                    }),
                );
            (Self { key, release_tx }, entered_rx)
        }

        fn release(&self) {
            let _ = self.release_tx.send(());
        }
    }

    impl Drop for PublishClearGate {
        fn drop(&mut self) {
            let _ = self.release_tx.send(());
            if let Some(map) = PUBLISH_CLEAR_HOOKS.get() {
                map.lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .remove(&self.key);
            }
        }
    }

    impl Engine {
        fn kv_incarnation(&self) -> u64 {
            self.shared.kv_incarnation.load(Ordering::Acquire)
        }

        pub(crate) async fn hold_kv_replay(
            &self,
        ) -> (sync_mpsc::Sender<()>, tokio::task::JoinHandle<()>) {
            let shared = Arc::clone(&self.shared);
            let (locked_tx, locked_rx) = oneshot::channel();
            let (release_tx, release_rx) = sync_mpsc::channel();
            let handle = tokio::task::spawn_blocking(move || {
                let _guard = shared.kv_replay.lock().unwrap_or_else(|p| p.into_inner());
                let _ = locked_tx.send(());
                let _ = release_rx.recv();
            });
            locked_rx.await.expect("barrier thread locked kv_replay");
            (release_tx, handle)
        }
    }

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
            let last = held + 50;
            let mut ring = VecDeque::new();
            for seq in 1..=last {
                if seq > held {
                    ring.pop_front();
                }
                ring.push_back(record(seq));
            }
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
        assert!(
            reads.iter().all(|&(searched, read)| if searched {
                (1..24).contains(&read)
            } else {
                read == 0
            }),
            "the starts of the pages read {reads:?} records"
        );
    }

    #[test]
    fn the_writer_leaves_the_records_in_the_order_of_their_numbers() {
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
        assert!(
            newest_holds_count,
            "the newest record of the ring does not hold the count a cursor reads"
        );
        let mine: Vec<&str> = page
            .iter()
            .map(|r| r.request_id.as_str())
            .filter(|id| WRITES.iter().any(|(written, _)| written == id))
            .collect();
        assert_eq!(mine, WRITES.map(|(request_id, _)| request_id));
    }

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
                EngineMsg::Request(request.into(), None, None, None),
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

    #[test]
    fn the_shared_tier_restores_a_prefix_once_the_pass_that_computed_it_is_published() {
        let params = EngineParams {
            block_size: 4,
            global_l3_blocks: 1024,
            global_l3_ms_per_token: 0.01,
            ..Default::default()
        };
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

    #[test]
    fn the_tier_leaves_the_last_block_to_compute_and_takes_no_budget() {
        let params = EngineParams {
            block_size: 4,
            global_l3_blocks: 1024,
            ..Default::default()
        };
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

    #[test]
    fn a_queued_request_counts_no_work_for_what_the_tier_would_restore() {
        let params = EngineParams {
            block_size: 4,
            global_l3_blocks: 1024,
            ..Default::default()
        };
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
        let prompt: Vec<u32> = (94_001..94_065).collect();
        let computing = Engine::spawn(params.clone());
        let restoring = Engine::spawn(params);
        let mut rx = submit(&computing, "tier-pass-end", prompt.clone());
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

    #[tokio::test]
    async fn the_oracle_and_the_truth_count_what_the_tier_would_restore() {
        let params = EngineParams {
            global_l3_blocks: 1024,
            ..Default::default()
        };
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
    fn abort_disconnect_and_clear_never_store_an_unstored_decode_block() {
        let p = EngineParams {
            block_size: 4,
            output_prefix: vec![901, 902, 903, 904],
            ..Default::default()
        };
        let prompt: Vec<u32> = (10..16).collect();
        let full: Vec<u32> = prompt.iter().copied().chain([901, 902]).collect();
        let keys = Engine::block_keys(&full, 4);

        let mut st = SchedulerState::new();
        let (r, _rx) = req("req-abort", prompt.clone(), 4);
        st.enqueue(r, &p);
        assert!(st.step(&p).batch.is_some());
        let fill = st.step(&p);
        assert!(fill.batch.is_none() && fill.inserted.is_empty());
        verify_pool(&st, &p, "abort-before");
        let aborted = st.abort("req-abort", &p);
        assert_eq!(aborted.len(), 1);
        assert!(matches!(
            aborted[0].1,
            GenEvent::Done {
                finish_reason: "abort",
                completion_tokens: 2,
                ..
            }
        ));
        assert!(st.is_idle());
        assert_eq!(st.pool.cached(), 1);
        assert!(!st.pool.refs.contains_key(&keys[1]));
        verify_pool(&st, &p, "abort-after");

        let mut st = SchedulerState::new();
        let (r, rx) = req("req-drop", prompt.clone(), 4);
        st.enqueue(r, &p);
        assert!(st.step(&p).batch.is_some());
        assert!(st.step(&p).batch.is_none());
        drop(rx);
        let after = st.step(&p);
        assert!(after.batch.is_none() && after.inserted.is_empty());
        assert!(st.is_idle());
        assert_eq!(st.pool.cached(), 1);
        assert!(!st.pool.refs.contains_key(&keys[1]));
        verify_pool(&st, &p, "drop-after");

        let mut st = SchedulerState::new();
        let (r, _rx) = req("req-finish-clear", prompt.clone(), 2);
        st.enqueue(r, &p);
        assert!(st.step(&p).batch.is_some());
        let last = st.step(&p);
        assert!(last.batch.is_none() && last.inserted.is_empty());
        assert!(st.is_idle() && !st.pool.refs.contains_key(&keys[1]));
        st.reset();
        let cleared = st.step(&p);
        let evs = &cleared.batch.as_ref().expect("cleared").events;
        assert_eq!(evs.len(), 1);
        assert!(matches!(
            evs[0].data,
            Some(common::kv_cache_event::Data::Cleared(_))
        ));
        assert_eq!(st.pool.cached(), 0);
        verify_pool(&st, &p, "finish-clear");
    }

    #[test]
    fn live_clear_drops_unstored_decode_block_and_recomputes_it_after_cleared() {
        let tight = EngineParams {
            block_size: 4,
            max_batched_tokens: 4,
            output_prefix: vec![901, 902, 903, 904],
            ..Default::default()
        };
        let prompt: Vec<u32> = (10..16).collect();
        let full: Vec<u32> = prompt.iter().copied().chain([901, 902]).collect();
        let keys = Engine::block_keys(&full, 4);

        let mut st = SchedulerState::new();
        let (r, _rx) = req("req-live-clear", prompt.clone(), 4);
        st.enqueue(r, &tight);
        assert!(st.step(&tight).batch.is_some());
        assert!(st.step(&tight).batch.is_none());
        assert!(st.step(&tight).batch.is_none());
        assert_eq!(st.running[0].pending, vec![14, 15, 901, 902]);
        assert!(!st.pool.refs.contains_key(&keys[1]));
        verify_pool(&st, &tight, "live-clear-before");

        st.reset();
        let cleared = st.step(&tight);
        let batch = cleared.batch.as_ref().expect("cleared and chunk 1");
        assert!(matches!(
            batch.events[0].data,
            Some(common::kv_cache_event::Data::Cleared(_))
        ));
        let stores = stored_events(batch);
        assert_eq!(stores.len(), 1);
        assert_eq!(stores[0].blocks[0].block_hash as u64, keys[0]);
        assert!(!st.pool.refs.contains_key(&keys[1]));
        verify_pool(&st, &tight, "live-clear-pass");

        let resumed = st.step(&tight);
        let stores = stored_events(resumed.batch.as_ref().expect("recomputed decode block"));
        assert_eq!(stores.len(), 1);
        assert_eq!(stores[0].parent_block_hash, Some(keys[0] as i64));
        assert_eq!(stores[0].blocks[0].block_hash as u64, keys[1]);
        assert_eq!(stores[0].blocks[0].token_ids, vec![14, 15, 901, 902]);
        verify_pool(&st, &tight, "live-clear-resumed");

        let done = st.step(&tight);
        assert!(done.batch.is_none() && st.is_idle());
        verify_pool(&st, &tight, "live-clear-done");

        let mut st = SchedulerState::new();
        let (r, rx) = req("req-drop-clear", prompt, 4);
        st.enqueue(r, &tight);
        assert!(st.step(&tight).batch.is_some());
        assert!(st.step(&tight).batch.is_none());
        assert!(st.step(&tight).batch.is_none());
        assert_eq!(st.running[0].pending, vec![14, 15, 901, 902]);
        drop(rx);
        st.reset();
        let cleared = st.step(&tight);
        let evs = &cleared.batch.as_ref().expect("cleared only").events;
        assert_eq!(evs.len(), 1);
        assert!(matches!(
            evs[0].data,
            Some(common::kv_cache_event::Data::Cleared(_))
        ));
        assert!(cleared.inserted.is_empty() && !st.pool.refs.contains_key(&keys[1]));
        assert!(st.is_idle());
        verify_pool(&st, &tight, "drop-clear-done");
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
        st.step(&p);
        st.reset();
        st.step(&p);
        assert_eq!(counted(&st), st.in_flight());
        receivers.retain(|(id, _)| *id != "leaver");
        st.step(&p);
        assert!(!st.held_ids.contains_key(&fnv_hash_str("leaver")));
        assert_eq!(counted(&st), st.in_flight());
        let aborted = st.abort("pair", &p);
        assert_eq!(
            aborted.len(),
            1,
            "the one choice of the pair still in flight"
        );
        assert!(!st.held_ids.contains_key(&fnv_hash_str("pair")));
        assert_eq!(counted(&st), st.in_flight());
        for _ in 0..64 {
            st.step(&p);
            assert_eq!(counted(&st), st.in_flight());
        }
        assert!(st.is_idle());
        assert!(st.held_ids.is_empty(), "nothing is counted at idle");
    }

    #[test]
    fn reap_closed_keeps_held_ids_in_sync_and_caches_mamba_on_free() {
        let p = EngineParams {
            block_size: 4,
            max_running: 2,
            kv_capacity_tokens: 64,
            kv_cache_groups: vec![
                KvCacheGroup::full_attention(),
                KvCacheGroup {
                    kind: "mamba".into(),
                    sliding_window: 0,
                },
            ],
            ..EngineParams::default()
        };
        let (mut st, mut rxs) = (SchedulerState::new(), Vec::new());
        for (id, choice) in [("pair", 0), ("solo-r", 0), ("pair", 1), ("solo-w", 0)] {
            let (mut r, rx) = req(id, vec![7; 4], 8);
            r.choice = choice;
            st.enqueue(r, &p);
            rxs.push((id, choice, rx));
        }
        (0..5).for_each(|_| {
            st.step(&p);
        });
        assert_eq!((st.running.len(), st.waiting.len()), (2, 2));
        rxs.retain(|(id, c, _)| (*id, *c) == ("pair", 1));
        let out = st.reap_closed(&p);
        assert!(
            out.freed == 3
                && out.sends.is_empty()
                && out.batch.is_some()
                && !out.inserted.is_empty()
        );
        assert_eq!(st.held_ids.values().sum::<usize>(), st.in_flight());
        assert_eq!(st.held_ids.get(&fnv_hash_str("pair")), Some(&1));
        assert!(
            !st.held_ids.contains_key(&fnv_hash_str("solo-r"))
                && !st.held_ids.contains_key(&fnv_hash_str("solo-w"))
        );
        ABORT_ENTRIES_READ.set(0);
        assert!(st.abort("solo-r", &p).is_empty() && ABORT_ENTRIES_READ.get() == 0);
        assert_eq!(st.abort("pair", &p).len(), 1);
        assert!(st.is_idle() && st.held_ids.is_empty());
        let empty = st.reap_closed(&p);
        assert!(empty.freed == 0 && empty.batch.is_none() && empty.inserted.is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn reap_closed_coalesces_burst_re_scans_mid_scan_drop_and_skips_no_op_publish() {
        let engine = linear_engine(1e9, 10.0);
        let mut rxs: Vec<_> = (0..32)
            .map(|i| submit_with(&engine, &format!("b-{i}"), vec![1; 16], 4096))
            .collect();
        for rx in &mut rxs {
            assert!(matches!(recv_event(rx).await, GenEvent::Token { .. }));
        }
        engine.pause();
        fence(&engine).await;
        assert_eq!(engine.load().num_running_reqs, 32);
        let scans = || engine.shared.reap_test.scans.load(Ordering::Relaxed);
        let s0 = scans();
        for rx in rxs {
            drop(rx);
            engine.reap_closed();
        }
        fence(&engine).await;
        let l = engine.load();
        assert_eq!(
            (
                l.num_running_reqs,
                l.num_waiting_reqs,
                l.num_used_tokens,
                scans() - s0
            ),
            (0, 0, 0, 1)
        );

        engine.resume();
        let (mut rx1, mut rx2) = (
            submit_with(&engine, "m-1", vec![2; 16], 4096),
            submit_with(&engine, "m-2", vec![3; 16], 4096),
        );
        assert!(matches!(recv_event(&mut rx1).await, GenEvent::Token { .. }));
        assert!(matches!(recv_event(&mut rx2).await, GenEvent::Token { .. }));
        assert!(matches!(recv_event(&mut rx1).await, GenEvent::Token { .. }));
        engine.pause();
        fence(&engine).await;
        let saw_clear = Arc::new(AtomicBool::new(false));
        let saw = Arc::clone(&saw_clear);
        let e2 = engine.clone();
        *engine.shared.reap_test.on_scan.lock().unwrap() = Some(Box::new(move || {
            saw.store(
                !e2.shared.reap_pending.load(Ordering::Acquire),
                Ordering::Release,
            );
            drop(rx2);
            e2.reap_closed();
        }));
        drop(rx1);
        engine.reap_closed();
        fence(&engine).await;
        assert!(
            saw_clear.load(Ordering::Acquire),
            "reap_pending must clear before scan"
        );
        assert_eq!((engine.load().num_running_reqs, scans() - s0), (0, 3));

        let before = engine.load();
        assert!(before.gen_throughput > 0.0);
        engine.reap_closed();
        fence(&engine).await;
        assert_same_gen_tp(before.gen_throughput, engine.load().gen_throughput);
        let _open = submit_with(&engine, "open-w", vec![4; 16], 4);
        fence(&engine).await;
        assert_eq!(engine.load().num_waiting_reqs, 0);
        engine.reap_closed();
        fence(&engine).await;
        assert_eq!((engine.load().num_waiting_reqs, engine.in_flight()), (0, 1));
    }

    #[tokio::test(start_paused = true)]
    async fn closed_request_behind_pending_reap_is_skipped_on_arrival() {
        let engine = linear_engine(1e9, 10.0);
        let mut x = submit_with(&engine, "x", vec![1; 16], 4096);
        assert!(matches!(recv_event(&mut x).await, GenEvent::Token { .. }));
        engine.pause();
        fence(&engine).await;
        assert_eq!(engine.load().num_running_reqs, 1);

        drop(x);
        engine.reap_closed();
        let y = submit_with(&engine, "y", vec![2; 16], 4);
        drop(y);
        engine.reap_closed();
        fence(&engine).await;
        let l = engine.load();
        assert_eq!(
            (engine.in_flight(), l.num_running_reqs, l.num_waiting_reqs),
            (0, 0, 0)
        );

        let mut st = SchedulerState::new();
        let p = EngineParams::default();
        let (closed, rx) = req("y", vec![2; 16], 4);
        drop(rx);
        handle_msg(
            &mut st,
            &engine.shared,
            &p,
            EngineMsg::Request(closed.into(), None, None, None),
        );
        assert!(st.in_flight() == 0 && st.waiting.is_empty() && st.held_ids.is_empty());
        assert!(st.abort("y", &p).is_empty());

        let mut z = submit_with(&engine, "z", vec![3; 16], 1);
        engine.abort("y".into());
        fence(&engine).await;
        engine.resume();
        assert_eq!(drain_to_done(&mut z).await, (1, "length"));
    }

    #[tokio::test(start_paused = true)]
    async fn back_to_back_submit_and_drop_pairs_leave_paused_engine_empty() {
        let engine = linear_engine(1e9, 10.0);
        engine.pause();
        fence(&engine).await;

        let a = submit_with(&engine, "a", vec![1; 16], 4);
        drop(a);
        engine.reap_closed();
        let b = submit_with(&engine, "b", vec![2; 16], 4);
        drop(b);
        engine.reap_closed();
        fence(&engine).await;

        let l = engine.load();
        assert_eq!(
            (engine.in_flight(), l.num_running_reqs, l.num_waiting_reqs),
            (0, 0, 0)
        );
        engine.abort("a".into());
        engine.abort("b".into());
        fence(&engine).await;
        assert_eq!(engine.in_flight(), 0);
        assert!(engine.output_silence().is_none());
    }

    #[test]
    fn an_abort_leaves_another_id_of_its_hash_counted() {
        let p = EngineParams::default();
        let mut st = SchedulerState::new();
        let (r, _rx) = req("held", vec![7; 4], 1);
        st.enqueue(r, &p);
        let key = fnv_hash_str("held");
        st.held_ids.insert(key, 2);
        assert_eq!(st.abort("held", &p).len(), 1);
        assert_eq!(
            st.held_ids.get(&key),
            Some(&1),
            "the other id stays counted"
        );
    }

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

    fn reset_params(decode_base_ms: f64) -> EngineParams {
        EngineParams {
            block_size: 16,
            prefix_cache: true,
            timing: TimingModel::Linear {
                prefill_tps: 1e9,
                decode_base_ms,
                decode_per_req_ms: 0.0,
            },
            ..Default::default()
        }
    }

    async fn finish_req(engine: &Engine, id: &str, prompt: &[u32], max_new: u32) -> u32 {
        let (r, mut rx) = req(id, prompt.to_vec(), max_new);
        engine.submit(r);
        while let Some(ev) = rx.recv().await {
            if let GenEvent::Done { cached_tokens, .. } = ev {
                return cached_tokens;
            }
        }
        panic!("{id}: no Done");
    }

    fn is_cleared(ev: &common::KvCacheEvent) -> bool {
        matches!(ev.data, Some(common::kv_cache_event::Data::Cleared(_)))
    }

    #[tokio::test]
    async fn reset_prefix_cache_idle_clears_pool_mirror_and_publishes_cleared() {
        use futures::StreamExt;

        let engine = Engine::spawn(reset_params(1.0));
        let mut published = engine.subscribe_published();
        let prompt: Vec<u32> = (1..=64).collect();
        assert_eq!(finish_req(&engine, "warm", &prompt, 2).await, 0);
        let warm = tokio::time::timeout(Duration::from_secs(5), published.next())
            .await
            .expect("warm batch")
            .expect("open");
        assert!(!is_cleared(&warm.batch.events[0]));
        assert_eq!(engine.cache_keys().len(), 4);
        let gen_tp = engine.load_truth().gen_throughput;
        assert!(gen_tp > 0.0, "warm decode produces nonzero throughput");

        assert!(engine.reset_prefix_cache(false).await);
        assert!(engine.cache_keys().is_empty());
        assert_eq!(engine.load_truth().num_cached_blocks, 0);
        assert_eq!(engine.load_truth().gen_throughput, gen_tp);
        let cleared = tokio::time::timeout(Duration::from_secs(5), published.next())
            .await
            .expect("cleared batch")
            .expect("open");
        assert_eq!(cleared.batch.events.len(), 1);
        assert!(is_cleared(&cleared.batch.events[0]));
        assert_eq!(finish_req(&engine, "cold", &prompt, 1).await, 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn reset_prefix_cache_false_refuses_running_full_and_partial_blocks_untouched() {
        let p = reset_params(0.0);
        let prompt: Vec<u32> = (1..=64).collect();

        let mut st = SchedulerState::new();
        let _ = drain_req(&mut st, &p, "warm", prompt.clone(), 1);
        let (partial_req, _partial_rx) = req("partial", vec![501, 502, 503, 504], 3);
        st.enqueue(partial_req, &p);
        st.step(&p);
        assert_eq!(st.running.len(), 1);
        assert!(st.running[0].held.is_empty() && st.running[0].partial);
        assert!(st.pool.refs.values().all(|&r| r == 0) && st.pool.referenced() == 1);
        let seq_before = st.kv_seq;
        assert!(st.reset_prefix_cache(false, &p, Instant::now()).is_none());
        assert_eq!(
            (st.preemptions, st.pool.cached(), st.kv_seq),
            (0, 4, seq_before)
        );

        let engine = Engine::spawn(p);
        assert_eq!(finish_req(&engine, "warm", &prompt, 1).await, 0);
        let (release_pass, holder) = engine.hold_kv_replay().await;
        let (run_req, mut run_rx) = req("run", (1001..=1032).collect(), 12);
        engine.submit(run_req);
        let deadline = Instant::now() + Duration::from_secs(5);
        while engine.cache_keys().len() != 6 {
            assert!(Instant::now() < deadline, "pass parked at kv_replay");
            tokio::task::yield_now().await;
        }
        engine.pause();
        drop(release_pass);
        tokio::time::timeout(Duration::from_secs(5), holder)
            .await
            .expect("holder exit")
            .expect("holder join");
        let first = tokio::time::timeout(Duration::from_secs(5), run_rx.recv())
            .await
            .expect("first token")
            .expect("open");
        assert!(matches!(first, GenEvent::Token { .. }));
        let snap = |e: &Engine| {
            let s = e.load_truth();
            (
                s.num_running_reqs,
                s.num_cached_blocks,
                s.num_preemptions,
                s.num_kv_batches,
            )
        };
        let (s0, r0, k0) = (
            snap(&engine),
            engine.shared.kv_replay.lock().unwrap().len(),
            engine.cache_keys().len(),
        );
        assert!(!engine.reset_prefix_cache(false).await);
        assert!(!engine.reset_prefix_cache(false).await);
        assert_eq!(snap(&engine), s0);
        assert_eq!((s0.0, s0.2), (1, 0));
        assert_eq!(engine.shared.kv_replay.lock().unwrap().len(), r0);
        assert_eq!(engine.cache_keys().len(), k0);
        assert!(engine
            .shared
            .kv_replay
            .lock()
            .unwrap()
            .iter()
            .flat_map(|b| b.events.iter())
            .all(|e| !is_cleared(e)));
        engine.resume();
        let next = tokio::time::timeout(Duration::from_secs(5), run_rx.recv())
            .await
            .expect("next token")
            .expect("open");
        assert!(matches!(next, GenEvent::Token { scheduling, .. } if scheduling.is_empty()));
        drop(run_rx);
        assert_eq!(finish_req(&engine, "warm-hit", &prompt, 1).await, 48);
    }

    #[test]
    fn reset_prefix_cache_true_preempts_lifo_and_omits_mamba_store() {
        let p = EngineParams {
            block_size: 4,
            prefix_cache: true,
            kv_cache_groups: vec![KvCacheGroup::full_attention(), test_group("mamba", 0)],
            ..Default::default()
        };
        let mut st = SchedulerState::new();
        let (r1, mut rx1) = req("r1", (1..=8).collect(), 8);
        let (r2, mut rx2) = req("r2", (101..=108).collect(), 8);
        st.enqueue(r1, &p);
        st.enqueue(r2, &p);
        for _ in 0..5 {
            st.step(&p);
        }
        assert!(st.running.len() == 2 && st.running.iter().all(|r| r.held.len() >= 3));

        let batch = st
            .reset_prefix_cache(true, &p, Instant::now())
            .expect("forced reset")
            .expect("kv batch");
        assert!(batch.events.len() == 1 && is_cleared(&batch.events[0]));
        assert!(st.running.is_empty() && st.pool.cached() == 0 && st.pool.referenced() == 0);
        assert_eq!(st.preemptions, 2);
        let ids: Vec<_> = st
            .waiting
            .iter()
            .map(|w| w.req.request_id.as_str())
            .collect();
        assert_eq!(ids, ["r1", "r2"]);
        assert!(st.waiting.iter().all(|w| w.uncached_tokens.is_none()));

        while !st.is_idle() {
            for (tx, ev) in st.step(&p).sends {
                let _ = tx.send(ev);
            }
        }
        for (name, rx) in [("r1", &mut rx1), ("r2", &mut rx2)] {
            let mut done = None;
            while let Ok(ev) = rx.try_recv() {
                if let GenEvent::Done {
                    finish_reason,
                    completion_tokens,
                    ..
                } = ev
                {
                    done = Some((finish_reason, completion_tokens));
                }
            }
            assert_eq!(done, Some(("length", 8)), "{name}");
        }

        let stream_for = |use_forced: bool| {
            let mut s = SchedulerState::new();
            let (r, mut rx) = req("same", (1..=8).collect(), 6);
            s.enqueue(r, &p);
            let mut out = Vec::new();
            let mut collect = |step: Step| {
                for (tx, ev) in step.sends {
                    let _ = tx.send(ev);
                }
                while let Ok(ev) = rx.try_recv() {
                    out.push(match ev {
                        GenEvent::Token {
                            token_id,
                            scheduling,
                            ..
                        } => format!(
                            "Token({token_id},{:?})",
                            scheduling.iter().map(|e| e.kind).collect::<Vec<_>>()
                        ),
                        GenEvent::Done {
                            finish_reason,
                            prompt_tokens,
                            completion_tokens,
                            cached_tokens,
                            scheduling,
                        } => format!(
                            "Done({finish_reason},{prompt_tokens},{completion_tokens},{cached_tokens},{:?})",
                            scheduling.iter().map(|e| e.kind).collect::<Vec<_>>()
                        ),
                    });
                }
            };
            for _ in 0..2 {
                collect(s.step(&p));
            }
            if use_forced {
                assert!(s.reset_prefix_cache(true, &p, Instant::now()).is_some());
            } else {
                s.reset();
            }
            while !s.is_idle() {
                collect(s.step(&p));
            }
            out
        };
        assert_eq!(stream_for(true), stream_for(false));
    }

    #[tokio::test]
    async fn reset_prefix_cache_works_while_paused_with_waiter_and_keeps_reset_pending() {
        use futures::StreamExt;

        let engine = Engine::spawn(reset_params(0.0));
        let mut published = engine.subscribe_published();
        let prompt: Vec<u32> = (1..=64).collect();
        assert_eq!(finish_req(&engine, "warm", &prompt, 1).await, 0);
        let _ = tokio::time::timeout(Duration::from_secs(5), published.next())
            .await
            .expect("warm batch");

        engine.pause();
        let (waiter, mut waiter_rx) = req("waiter", prompt, 1);
        engine.submit(waiter);
        let deadline = Instant::now() + Duration::from_secs(5);
        while engine.in_flight() != 1 {
            assert!(Instant::now() < deadline, "waiter enqueued");
            tokio::task::yield_now().await;
        }
        engine.reset();

        assert!(engine.reset_prefix_cache(false).await);
        assert!(engine.cache_keys().is_empty());
        assert_eq!(engine.load_truth().num_waiting_uncached_tokens, 16);
        let first_clear = tokio::time::timeout(Duration::from_secs(5), published.next())
            .await
            .expect("clear while paused")
            .expect("open");
        assert!(is_cleared(&first_clear.batch.events[0]));

        engine.resume();
        let mut waiter_cached = None;
        while let Some(ev) = waiter_rx.recv().await {
            if let GenEvent::Done { cached_tokens, .. } = ev {
                waiter_cached = Some(cached_tokens);
                break;
            }
        }
        assert_eq!(waiter_cached, Some(0));
        let second_clear = tokio::time::timeout(Duration::from_secs(5), published.next())
            .await
            .expect("deferred Engine::reset clear")
            .expect("open");
        assert!(is_cleared(&second_clear.batch.events[0]));
    }

    #[tokio::test]
    async fn spawn_oracle_only_is_listed_until_retire_from_oracle_removes_it() {
        let engine =
            Engine::spawn_oracle_only(EngineParams::default(), "zmq:unit-oracle-prune".to_string());
        assert!(
            oracle_only_engines()
                .iter()
                .any(|e| Arc::ptr_eq(&e.shared, &engine.shared)),
            "live oracle-only engine must appear in oracle_only_engines"
        );
        engine.retire_from_oracle();
        assert!(
            oracle_only_engines()
                .iter()
                .all(|e| !Arc::ptr_eq(&e.shared, &engine.shared)),
            "retire_from_oracle must remove the engine from oracle_only_engines"
        );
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
        let step = st.step(&p);
        assert_eq!(step.admitted.len(), 1);
        assert_eq!(step.snapshot.num_waiting_reqs, 1);
        drop(rx_second);

        assert_eq!(
            st.cold_shape_hold(10),
            None,
            "a queued request whose client left buys no cold-shape hold"
        );
        assert_eq!(st.longest_run, 0);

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
    fn cache_salt_partitions_prefix_cache_and_normalizes_empty_to_unsalted() {
        let p = EngineParams {
            block_size: 4,
            ..Default::default()
        };
        let prompt: Vec<u32> = (0..14).collect();
        let plain_keys = Engine::block_keys(&prompt, 4);
        assert_eq!(salt_seed(None), FNV_OFFSET);
        assert_eq!(salt_seed(Some("")), FNV_OFFSET);
        assert_eq!(
            namespaced_blocks(&prompt, 4, Some(""), None),
            prompt_blocks(&prompt, 4)
        );

        let run =
            |st: &mut SchedulerState, id: &str, key_ids: Option<Vec<u32>>, salt: Option<&str>| {
                let (r, _rx) = req(id, prompt.clone(), 1);
                st.enqueue_salted(r, key_ids, salt.map(str::to_string), &p);
                let step = st.step(&p);
                let cached = step.admitted[0].cached_tokens;
                let stored = step
                    .batch
                    .as_ref()
                    .map(|b| stored_events(b).into_iter().cloned().collect::<Vec<_>>())
                    .unwrap_or_default();
                (cached, stored)
            };

        let mut st = SchedulerState::new();
        let (c, ev) = run(&mut st, "a1", None, Some("tenant-a"));
        assert_eq!(c, 0);
        assert_eq!(ev.len(), 1);
        assert_eq!(ev[0].cache_salt.as_deref(), Some("tenant-a"));
        assert_eq!(
            ev[0].blocks[0].extra_keys,
            vec![common::KvBlockExtraKey {
                key: Some(common::kv_block_extra_key::Key::Text(
                    "tenant-a".to_string()
                )),
            }],
            "sequence block 0 carries the salt as its one text extra key"
        );
        assert!(ev[0].blocks[1..].iter().all(|b| b.extra_keys.is_empty()));
        let a_hashes: Vec<u64> = ev[0].blocks.iter().map(|b| b.block_hash as u64).collect();
        assert_ne!(a_hashes, plain_keys);
        assert_eq!(run(&mut st, "a2", None, Some("tenant-a")).0, 12);
        let (c, ev) = run(&mut st, "b1", None, Some("tenant-b"));
        assert_eq!(c, 0);
        assert_eq!(ev[0].cache_salt.as_deref(), Some("tenant-b"));
        let (c, ev) = run(&mut st, "u1", None, None);
        assert_eq!(c, 0, "unsalted misses salted blocks");
        assert_eq!(ev[0].cache_salt, None);
        assert!(ev[0].blocks.iter().all(|b| b.extra_keys.is_empty()));
        let u_hashes: Vec<u64> = ev[0].blocks.iter().map(|b| b.block_hash as u64).collect();
        assert_eq!(
            u_hashes, plain_keys,
            "unsalted keys match Engine::block_keys"
        );
        assert_eq!(
            run(&mut st, "e1", None, Some("")).0,
            12,
            "empty hits unsalted"
        );
        assert_eq!(run(&mut st, "u2", None, None).0, 12);

        let mut rev = SchedulerState::new();
        let (c, ev) = rev_run(&mut rev, &p, &prompt, "empty-first", Some(""));
        assert_eq!(c, 0);
        assert_eq!(ev[0].cache_salt, None, "empty salt stores no salt");
        let empty_hashes: Vec<u64> = ev[0].blocks.iter().map(|b| b.block_hash as u64).collect();
        assert_eq!(empty_hashes, plain_keys);
        assert_eq!(rev_run(&mut rev, &p, &prompt, "none-after", None).0, 12);
        assert_eq!(
            rev_run(&mut rev, &p, &prompt, "salt-after", Some("tenant-a")).0,
            0,
            "salted misses unsalted blocks"
        );

        let long_salt = "s".repeat(128);
        let non_ascii = "tenant-αβγ-🔑";
        let mm_salt = format!("mm:{}", "ab".repeat(32));
        for (tag, salt) in [
            ("long", long_salt.as_str()),
            ("utf8", non_ascii),
            ("mm", mm_salt.as_str()),
        ] {
            let (c, ev) = run(&mut st, &format!("{tag}-1"), None, Some(salt));
            assert_eq!(c, 0, "{tag} cold");
            assert_eq!(ev[0].cache_salt.as_deref(), Some(salt), "{tag} event salt");
            assert_eq!(
                run(&mut st, &format!("{tag}-2"), None, Some(salt)).0,
                12,
                "{tag} warm"
            );
        }

        let mut key_a = prompt.clone();
        key_a[0] = 900;
        let mut key_b = prompt.clone();
        key_b[0] = 901;
        let (c, ev) = run(&mut st, "mk1", Some(key_a.clone()), Some("m-salt"));
        assert_eq!(c, 0);
        assert_eq!(ev[0].cache_salt.as_deref(), Some("m-salt"));
        assert_eq!(ev[0].blocks[0].token_ids, [0, 1, 2, 3]);
        assert_eq!(
            run(&mut st, "mk2", Some(key_a.clone()), Some("m-salt")).0,
            12
        );
        assert_eq!(run(&mut st, "mk3", Some(key_a), Some("m-other")).0, 0);
        assert_eq!(run(&mut st, "mk4", Some(key_b), Some("m-salt")).0, 0);
        assert_eq!(run(&mut st, "mk5", None, Some("m-salt")).0, 0);
    }

    #[test]
    fn cache_salt_length_prefix_separates_salt_and_token_boundaries() {
        let p1 = EngineParams {
            block_size: 1,
            ..Default::default()
        };
        let mut fwd = SchedulerState::new();
        assert_eq!(
            rev_run(&mut fwd, &p1, &[0x3030_3030, 7], "a-warm", Some("a")).0,
            0
        );
        assert_eq!(
            rev_run(&mut fwd, &p1, &[7, 8], "a0000-probe", Some("a0000")).0,
            0,
            "salt 'a' followed by token 0x30303030 must not collide with salt 'a0000'"
        );

        let mut mirror = SchedulerState::new();
        assert_eq!(
            rev_run(&mut mirror, &p1, &[7, 8], "a0000-warm", Some("a0000")).0,
            0
        );
        assert_eq!(
            rev_run(&mut mirror, &p1, &[0x3030_3030, 7], "a-probe", Some("a")).0,
            0
        );
        assert_eq!(
            rev_run(&mut mirror, &p1, &[7, 8], "a0000-hit", Some("a0000")).0,
            1
        );

        let long_salt = "a".repeat(300);
        let cases: &[(&str, Vec<u32>)] = &[
            ("a", vec![0x3030_3030, 7, 8, 9, 10]),
            ("a0", vec![0x3030_3030, 7, 8, 9, 10]),
            ("a0000", vec![7, 8, 9, 10, 11]),
            ("a\0", vec![0x0000_0000, 7, 8, 9, 10]),
            (long_salt.as_str(), vec![7, 8, 9, 10, 11]),
        ];
        for block_size in [1usize, 4usize] {
            let mut by_salt: Vec<(&str, KeySet)> = Vec::new();
            for (salt, prompt) in cases {
                let keys: KeySet = namespaced_blocks(prompt, block_size, Some(salt), None)
                    .0
                    .into_iter()
                    .collect();
                assert!(!keys.is_empty());
                for (prev_salt, prev_keys) in &by_salt {
                    assert!(
                        keys.is_disjoint(prev_keys),
                        "block_size={block_size}: salts {prev_salt:?} and {salt:?} shared a block key"
                    );
                }
                by_salt.push((salt, keys));
            }
        }
        let bs4_short = namespaced_blocks(
            &[
                0x3030_3030,
                0x3030_3030,
                0x3030_3030,
                0x3030_3030,
                7,
                8,
                9,
                10,
            ],
            4,
            Some("a"),
            None,
        )
        .0;
        let bs4_long = namespaced_blocks(&[7, 8, 9, 10], 4, Some("a0000000000000000"), None).0;
        assert_ne!(
            bs4_short[1], bs4_long[0],
            "block_size=4: 16-byte token block under 'a' must not collide with salt 'a' + 16*'0'"
        );
    }

    fn rev_run(
        st: &mut SchedulerState,
        p: &EngineParams,
        prompt: &[u32],
        id: &str,
        salt: Option<&str>,
    ) -> (u32, Vec<common::KvBlocksStored>) {
        let (r, _rx) = req(id, prompt.to_vec(), 1);
        st.enqueue_salted(r, None, salt.map(str::to_string), p);
        let step = st.step(p);
        let stored = step
            .batch
            .as_ref()
            .map(|b| stored_events(b).into_iter().cloned().collect::<Vec<_>>())
            .unwrap_or_default();
        (step.admitted[0].cached_tokens, stored)
    }

    #[test]
    fn cache_salt_survives_preemption_and_resume_without_hitting_unsalted_blocks() {
        let out_prefix: Vec<u32> = (200..210).collect();
        let p = EngineParams {
            block_size: 4,
            max_batched_tokens: 8,
            output_prefix: out_prefix.clone(),
            ..Default::default()
        };
        let prompt: Vec<u32> = (50..66).collect();
        let mut st = SchedulerState::new();
        let (warm, _warm_rx) = req("plain-warm", prompt.clone(), 1);
        st.enqueue(warm, &p);
        for _ in 0..8 {
            st.step(&p);
            if st.is_idle() {
                break;
            }
        }
        assert!(st.is_idle());

        let (salted, mut rx) = req("salted-pre", prompt.clone(), 10);
        st.enqueue_salted(salted, None, Some("pre-s".into()), &p);
        let first = st.step(&p);
        assert_eq!(first.admitted[0].cached_tokens, 0, "misses plain blocks");
        for _ in 0..4 {
            let step = st.step(&p);
            for (tx, ev) in step.sends {
                let _ = tx.send(ev);
            }
        }
        assert_eq!(st.running[0].generated, 4);
        st.preempt_last(&p);

        let mut seq_after_preempt = prompt.clone();
        seq_after_preempt.extend_from_slice(&out_prefix[..4]);
        let want_keys = namespaced_blocks(&seq_after_preempt, 4, Some("pre-s"), None).0;
        assert_eq!(st.waiting[0].cache_salt.as_deref(), Some("pre-s"));
        assert_eq!(st.waiting[0].keys, want_keys);
        assert_eq!(
            st.snapshot(&p).num_waiting_uncached_tokens,
            4,
            "reuses its own 4 salted blocks, recomputing only the last block"
        );

        let mut resume_stores = Vec::new();
        for _ in 0..32 {
            let step = st.step(&p);
            for (tx, ev) in step.sends {
                let _ = tx.send(ev);
            }
            if let Some(batch) = &step.batch {
                resume_stores.extend(stored_events(batch).into_iter().cloned());
            }
            if st.is_idle() {
                break;
            }
        }
        assert!(st.is_idle());
        assert_eq!(
            resume_stores.len(),
            2,
            "the dropped pre-preempt decode block and post-resume decode block are both stored"
        );
        assert_eq!(resume_stores[0].cache_salt.as_deref(), Some("pre-s"));
        assert_eq!(
            resume_stores[0].parent_block_hash,
            Some(want_keys[3] as i64)
        );
        assert_eq!(resume_stores[0].blocks[0].block_hash, want_keys[4] as i64);
        assert_eq!(resume_stores[1].cache_salt.as_deref(), Some("pre-s"));
        assert_eq!(
            resume_stores[1].parent_block_hash,
            Some(want_keys[4] as i64)
        );
        let mut emitted = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            if let GenEvent::Token { token_id, .. } = ev {
                emitted.push(token_id);
            }
        }
        assert_eq!(emitted, out_prefix);

        let tight = EngineParams {
            block_size: 4,
            kv_capacity_tokens: 16,
            max_batched_tokens: 4,
            ..Default::default()
        };
        let mut st2 = SchedulerState::new();
        let (r_salt, _rx_salt) = req("evict-salt", prompt.clone(), 1);
        st2.enqueue_salted(r_salt, None, Some("pre-evict".into()), &tight);
        st2.step(&tight);
        assert_eq!(st2.running[0].computed, 4);
        st2.preempt_last(&tight);

        let (r_plain, _rx_plain) = req("evict-plain", prompt.clone(), 1);
        st2.enqueue(r_plain, &tight);
        st2.waiting.rotate_left(1);
        for _ in 0..8 {
            st2.step(&tight);
            if st2.running.is_empty() {
                break;
            }
        }
        assert_eq!(st2.waiting.len(), 1);
        assert_eq!(st2.waiting[0].req.request_id, "evict-salt");
        let admit = st2.step(&tight);
        assert_eq!(
            st2.running[0].computed, 4,
            "evicted salted request must not hit unsalted blocks in the pool"
        );
        let stored = stored_events(admit.batch.as_ref().expect("re-stored salted block"));
        assert_eq!(stored[0].cache_salt.as_deref(), Some("pre-evict"));
        assert_eq!(
            stored[0].blocks[0].block_hash as u64,
            namespaced_blocks(&prompt, 4, Some("pre-evict"), None).0[0]
        );
    }

    #[test]
    fn preemption_drops_filled_unstored_decode_block_and_recomputes_it_on_resume() {
        let p = EngineParams {
            block_size: 4,
            output_prefix: vec![401, 402, 403, 404],
            ..Default::default()
        };
        let prompt: Vec<u32> = (31..=36).collect();
        let full: Vec<u32> = prompt.iter().copied().chain([401, 402]).collect();
        let want_keys = namespaced_blocks(&full, 4, Some("s-pre"), None).0;
        let mut st = SchedulerState::new();
        let (r, _rx) = req("pre-unstored", prompt, 4);
        st.enqueue_salted(r, None, Some("s-pre".into()), &p);

        let p1 = st.step(&p);
        assert_eq!(
            stored_events(p1.batch.as_ref().expect("prompt block"))[0].blocks[0].block_hash as u64,
            want_keys[0]
        );
        let p2 = st.step(&p);
        assert!(p2.batch.is_none() && p2.inserted.is_empty());
        assert!(!st.pool.refs.contains_key(&want_keys[1]));
        verify_pool(&st, &p, "before-preempt");

        st.preempt_last(&p);
        assert_eq!(st.pool.cached(), 1);
        assert!(!st.pool.refs.contains_key(&want_keys[1]));
        assert_eq!(st.snapshot(&p).num_waiting_uncached_tokens, 4);
        verify_pool(&st, &p, "after-preempt");

        let p3 = st.step(&p);
        let stores = stored_events(p3.batch.as_ref().expect("resumed block stored"));
        assert_eq!(stores.len(), 1);
        assert_eq!(stores[0].cache_salt.as_deref(), Some("s-pre"));
        assert_eq!(stores[0].parent_block_hash, Some(want_keys[0] as i64));
        assert_eq!(stores[0].blocks.len(), 1);
        assert_eq!(stores[0].blocks[0].block_hash as u64, want_keys[1]);
        assert_eq!(stores[0].blocks[0].token_ids, vec![35, 36, 401, 402]);
        assert!(stores[0].blocks[0].extra_keys.is_empty());
        assert_eq!(p3.inserted, vec![(want_keys[1], 1)]);
        verify_pool(&st, &p, "after-resume");

        let p4 = st.step(&p);
        assert!(p4.batch.is_none() && p4.inserted.is_empty());
        assert!(st.is_idle());
        verify_pool(&st, &p, "done");
    }

    #[test]
    fn empty_salted_prompt_stores_salted_decode_blocks_for_same_salt_continuation() {
        let p = EngineParams {
            block_size: 4,
            ..Default::default()
        };
        let mut st = SchedulerState::new();
        let (r, mut rx) = req("empty-salted", Vec::new(), 9);
        st.enqueue_salted(r, None, Some("empty-s".into()), &p);
        let mut tokens = Vec::new();
        let mut done = None;
        let mut stores = Vec::new();
        for _ in 0..32 {
            let step = st.step(&p);
            for (tx, ev) in step.sends {
                let _ = tx.send(ev);
            }
            if let Some(batch) = &step.batch {
                stores.extend(stored_events(batch).into_iter().cloned());
            }
            while let Ok(ev) = rx.try_recv() {
                match ev {
                    GenEvent::Token { token_id, .. } => tokens.push(token_id),
                    GenEvent::Done {
                        prompt_tokens,
                        completion_tokens,
                        cached_tokens,
                        ..
                    } => done = Some((prompt_tokens, completion_tokens, cached_tokens)),
                }
            }
            if st.is_idle() {
                break;
            }
        }
        assert!(st.is_idle());
        assert_eq!(done, Some((0, 9, 0)));
        assert_eq!(tokens.len(), 9);
        assert_eq!(stores.len(), 2, "two full decode blocks");
        let want_keys = namespaced_blocks(&tokens, 4, Some("empty-s"), None).0;
        assert_ne!(want_keys, Engine::block_keys(&tokens, 4));
        assert_eq!(stores[0].cache_salt.as_deref(), Some("empty-s"));
        assert_eq!(stores[0].parent_block_hash, None);
        assert_eq!(stores[0].blocks[0].block_hash as u64, want_keys[0]);
        assert_eq!(stores[0].blocks[0].token_ids, tokens[..4]);
        assert_eq!(stores[1].cache_salt.as_deref(), Some("empty-s"));
        assert_eq!(stores[1].parent_block_hash, Some(want_keys[0] as i64));
        assert_eq!(stores[1].blocks[0].block_hash as u64, want_keys[1]);
        assert_eq!(stores[1].blocks[0].token_ids, tokens[4..8]);

        assert_eq!(
            rev_run(&mut st, &p, &tokens, "cont-same", Some("empty-s")).0,
            8,
            "same salt hits both decode blocks"
        );
        assert_eq!(
            rev_run(&mut st, &p, &tokens[..8], "cont-exact", Some("empty-s")).0,
            4,
            "exact-block prompt hits one block under the last-block rule"
        );
        assert_eq!(
            rev_run(&mut st, &p, &tokens, "cont-other", Some("other-s")).0,
            0
        );
        assert_eq!(rev_run(&mut st, &p, &tokens, "cont-none", None).0, 0);
    }

    #[test]
    fn output_seed_prompt_and_request_id_are_independent_of_cache_salt() {
        let prompt: Vec<u32> = (1..=20).collect();
        let draw = |seed: OutputSeed,
                    id: &str,
                    key_ids: Option<Vec<u32>>,
                    salt: Option<&str>|
         -> (Vec<u32>, Vec<u64>) {
            let p = EngineParams {
                block_size: 4,
                output_seed: seed,
                ..Default::default()
            };
            let mut st = SchedulerState::new();
            let (r, mut rx) = req(id, prompt.clone(), 8);
            st.enqueue_salted(r, key_ids, salt.map(str::to_string), &p);
            let mut out = Vec::new();
            let mut hashes = Vec::new();
            for _ in 0..32 {
                let step = st.step(&p);
                for (tx, ev) in step.sends {
                    let _ = tx.send(ev);
                }
                if let Some(batch) = &step.batch {
                    for s in stored_events(batch) {
                        hashes.extend(s.blocks.iter().map(|b| b.block_hash as u64));
                    }
                }
                while let Ok(ev) = rx.try_recv() {
                    if let GenEvent::Token { token_id, .. } = ev {
                        out.push(token_id);
                    }
                }
                if st.is_idle() {
                    break;
                }
            }
            (out, hashes)
        };

        let (p_a, h_a) = draw(OutputSeed::Prompt, "r1", None, Some("salt-a"));
        let (p_b, h_b) = draw(OutputSeed::Prompt, "r2", None, Some("salt-b"));
        let (p_none, h_none) = draw(OutputSeed::Prompt, "r3", None, None);
        let (p_empty, h_empty) = draw(OutputSeed::Prompt, "r4", None, Some(""));
        assert_eq!(
            p_a, p_b,
            "equal ids give equal OutputSeed::Prompt output under different salts"
        );
        assert_eq!(
            p_a, p_none,
            "salted OutputSeed::Prompt matches unsalted output"
        );
        assert_eq!(p_none, p_empty);
        for (tag, h) in [
            ("salt-a", &h_a),
            ("salt-b", &h_b),
            ("none", &h_none),
            ("empty", &h_empty),
        ] {
            assert_eq!(h.len(), 6, "{tag}: 5 prompt + 1 decode block");
        }
        assert_ne!(
            h_a[..5],
            h_b[..5],
            "prompt block hashes differ across salts"
        );
        assert_ne!(
            h_a[..5],
            h_none[..5],
            "salted prompt block hashes differ from unsalted"
        );
        assert_ne!(h_a[5], h_b[5], "decode block 5 differs across salts");
        assert_ne!(
            h_a[5], h_none[5],
            "salted decode block 5 differs from unsalted"
        );
        assert_eq!(h_none, h_empty);

        let mut media_keys = prompt.clone();
        media_keys[0] = 900;
        let (pm_a, hm_a) = draw(
            OutputSeed::Prompt,
            "m1",
            Some(media_keys.clone()),
            Some("salt-a"),
        );
        let (pm_b, hm_b) = draw(OutputSeed::Prompt, "m2", Some(media_keys), Some("salt-b"));
        assert_ne!(
            pm_a, p_a,
            "media key_token_ids still change OutputSeed::Prompt output"
        );
        assert_eq!(
            pm_a, pm_b,
            "salt does not alter media OutputSeed::Prompt output"
        );
        assert_eq!((hm_a.len(), hm_b.len()), (6, 6));
        assert_ne!(
            hm_a[..5],
            hm_b[..5],
            "media + distinct salts produce distinct prompt block hashes"
        );
        assert_ne!(
            hm_a[5], hm_b[5],
            "media + distinct salts produce distinct decode block 5 hash"
        );

        let (id_a, _) = draw(OutputSeed::RequestId, "same-id", None, Some("salt-a"));
        let (id_b, _) = draw(OutputSeed::RequestId, "same-id", None, Some("salt-b"));
        let (id_none, _) = draw(OutputSeed::RequestId, "same-id", None, None);
        let (id_empty, _) = draw(OutputSeed::RequestId, "same-id", None, Some(""));
        assert_eq!(id_a, id_b);
        assert_eq!(id_a, id_none);
        assert_eq!(id_a, id_empty);
    }

    #[tokio::test]
    async fn cache_salt_partitions_fleet_l3_and_arrival_oracle_across_block_sizes() {
        async fn run_one(
            engine: &Engine,
            id: &str,
            prompt: Vec<u32>,
            salt: Option<&str>,
        ) -> (u32, RequestRecord) {
            let (tx, mut rx) = mpsc::unbounded_channel();
            engine.submit_salted(
                NewRequest {
                    request_id: id.to_string(),
                    prompt_token_ids: prompt,
                    max_new: 1,
                    choice: 0,
                    events: tx,
                },
                salt.map(str::to_string),
            );
            let mut cached = 0;
            while let Some(ev) = tokio::time::timeout(Duration::from_secs(10), rx.recv())
                .await
                .expect("request completes")
            {
                if let GenEvent::Done { cached_tokens, .. } = ev {
                    cached = cached_tokens;
                    break;
                }
            }
            let rec = records_since(0, usize::MAX)
                .into_iter()
                .find(|r| r.request_id == id)
                .expect("request record");
            (cached, rec)
        }

        let _tier_fleet = TIER_FLEET.lock().await;
        let fast = TimingModel::Linear {
            prefill_tps: 1e9,
            decode_base_ms: 0.0,
            decode_per_req_ms: 0.0,
        };
        let l3_params = EngineParams {
            block_size: 4,
            global_l3_blocks: 1024,
            global_l3_ms_per_token: 0.0,
            timing: fast.clone(),
            ..Default::default()
        };
        let l3_a = Engine::spawn_named(l3_params.clone(), "salt-l3-a".into(), true);
        let l3_b = Engine::spawn_named(l3_params, "salt-l3-b".into(), true);
        let p1: Vec<u32> = (99_100..99_134).collect();
        let (c, _) = run_one(&l3_a, "salt-l3-warm", p1.clone(), Some("l3-s1")).await;
        assert_eq!(c, 0);
        let (c, rec) = run_one(&l3_b, "salt-l3-hit", p1.clone(), Some("l3-s1")).await;
        assert_eq!(
            (c, rec.cached_tokens, rec.restored_tokens, rec.oracle_tokens),
            (32, 32, 32, 32)
        );
        let (c, rec) = run_one(&l3_b, "salt-l3-other", p1.clone(), Some("l3-s2")).await;
        assert_eq!(
            (c, rec.cached_tokens, rec.restored_tokens, rec.oracle_tokens),
            (0, 0, 0, 0)
        );
        let (c, rec) = run_one(&l3_b, "salt-l3-none", p1, None).await;
        assert_eq!(
            (c, rec.cached_tokens, rec.restored_tokens, rec.oracle_tokens),
            (0, 0, 0, 0)
        );

        let peer4 = Engine::spawn_named(
            EngineParams {
                block_size: 4,
                timing: fast.clone(),
                ..Default::default()
            },
            "salt-oracle-bs4".into(),
            true,
        );
        let recv8 = Engine::spawn_named(
            EngineParams {
                block_size: 8,
                timing: fast.clone(),
                ..Default::default()
            },
            "salt-oracle-bs8".into(),
            true,
        );
        let p2: Vec<u32> = (99_200..99_234).collect();
        run_one(&peer4, "salt-bs-warm", p2.clone(), Some("fl-s1")).await;
        let (c, rec) = run_one(&recv8, "salt-bs-hit", p2.clone(), Some("fl-s1")).await;
        assert_eq!(
            (c, rec.oracle_tokens),
            (0, 32),
            "other-block-size peer contributes salted oracle tokens"
        );
        let (c, rec) = run_one(&recv8, "salt-bs-other", p2.clone(), Some("fl-s2")).await;
        assert_eq!((c, rec.oracle_tokens), (0, 0));
        let (c, rec) = run_one(&recv8, "salt-bs-none", p2, None).await;
        assert_eq!((c, rec.oracle_tokens), (0, 0));

        let p3: Vec<u32> = (99_300..99_334).collect();
        run_one(&peer4, "salt-plain-warm", p3.clone(), None).await;
        let (c, rec) = run_one(&recv8, "salt-plain-salted", p3.clone(), Some("fl-s1")).await;
        assert_eq!(
            (c, rec.oracle_tokens),
            (0, 0),
            "salted arrival ignores unsalted other-block-size peer"
        );
        let (c, rec) = run_one(&recv8, "salt-plain-hit", p3, None).await;
        assert_eq!((c, rec.oracle_tokens), (0, 32));

        let recv4 = Engine::spawn_named(
            EngineParams {
                block_size: 4,
                timing: fast.clone(),
                ..Default::default()
            },
            "salt-oracle-recv-bs4".into(),
            false,
        );
        let p5: Vec<u32> = (99_500..99_534).collect();
        run_one(&peer4, "salt-samebs-warm", p5.clone(), Some("fl-same-s1")).await;
        let (c, rec) = run_one(&recv4, "salt-samebs-hit", p5.clone(), Some("fl-same-s1")).await;
        assert_eq!(
            (c, rec.oracle_tokens),
            (0, 32),
            "same-block-size peer contributes salted oracle tokens without L3 masking"
        );
        let (c, rec) = run_one(&recv4, "salt-samebs-other", p5.clone(), Some("fl-same-s2")).await;
        assert_eq!((c, rec.oracle_tokens), (0, 0));
        let (c, rec) = run_one(&recv4, "salt-samebs-none", p5, None).await;
        assert_eq!((c, rec.oracle_tokens), (0, 0));

        let p6: Vec<u32> = (99_600..99_634).collect();
        run_one(&peer4, "salt-samebs-plain-warm", p6.clone(), None).await;
        let (c, rec) = run_one(
            &recv4,
            "salt-samebs-plain-salted",
            p6.clone(),
            Some("fl-same-s1"),
        )
        .await;
        assert_eq!(
            (c, rec.oracle_tokens),
            (0, 0),
            "salted arrival ignores unsalted same-block-size peer"
        );
        let (c, rec) = run_one(&recv4, "salt-samebs-plain-hit", p6, None).await;
        assert_eq!((c, rec.oracle_tokens), (0, 32));

        let l3_peer4 = Engine::spawn_named(
            EngineParams {
                block_size: 4,
                global_l3_blocks: 1024,
                global_l3_ms_per_token: 0.0,
                timing: fast.clone(),
                ..Default::default()
            },
            "salt-oracle-l3-bs4".into(),
            true,
        );
        let l3_recv6 = Engine::spawn_named(
            EngineParams {
                block_size: 6,
                global_l3_blocks: 0,
                timing: fast,
                ..Default::default()
            },
            "salt-oracle-l3-bs6".into(),
            true,
        );
        let p4: Vec<u32> = (99_400..99_434).collect();
        run_one(
            &l3_peer4,
            "salt-l3bs-warm",
            p4[..8].to_vec(),
            Some("fl-l3-s1"),
        )
        .await;
        let salted_p4 = namespaced_blocks(&p4, 4, Some("fl-l3-s1"), None).0;
        {
            let mut l3 = global_l3().lock().unwrap_or_else(|p| p.into_inner());
            for k in &salted_p4[..2] {
                if let Some(t) = l3.tick_of.remove(k) {
                    l3.lru.remove(&(t, *k));
                }
            }
            l3.insert(&salted_p4[2..6], 1024);
            assert_eq!(
                l3.match_prefix(&salted_p4),
                0,
                "tier alone must match no prefix before extending the peer's local hit"
            );
        }
        let (_, rec) = run_one(&l3_recv6, "salt-l3bs-hit", p4.clone(), Some("fl-l3-s1")).await;
        assert_eq!(
            rec.oracle_tokens, 24,
            "other-block-size score_class extends local match with salted L3 blocks"
        );
        let (_, rec) = run_one(&l3_recv6, "salt-l3bs-none", p4, None).await;
        assert_eq!(rec.oracle_tokens, 0);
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
        let prefill = st.step(&p).duration.as_secs_f64() * 1000.0;
        assert!((prefill - 32.49).abs() < 0.1, "prefill pass {prefill} ms");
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

        let prompt: Vec<u32> = (0..16).collect(); // 4 full blocks of 4
        let (r1, mut rx1) = req("first", prompt.clone(), 2);
        st.enqueue(r1, &p);
        for _ in 0..50 {
            let step = st.step(&p);
            for (tx, ev) in step.sends {
                let _ = tx.send(ev);
            }
        }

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

    fn step_params(step: Option<u32>) -> EngineParams {
        EngineParams {
            block_size: 4,
            prefix_hit_step: step,
            ..Default::default()
        }
    }

    fn deliver_step(step: &Step) {
        for (tx, ev) in &step.sends {
            let _ = tx.send(ev.clone());
        }
    }

    fn warm_cache(p: &EngineParams, prompt: Vec<u32>) -> SchedulerState {
        let mut st = SchedulerState::new();
        let (r, _rx) = req("warm", prompt, 1);
        st.enqueue(r, p);
        while !st.is_idle() {
            deliver_step(&st.step(p));
        }
        st
    }

    fn assert_pass_ms(step: &Step, want_ms: f64, label: &str) {
        let got = step.duration.as_secs_f64() * 1000.0;
        assert!((got - want_ms).abs() < 1e-3, "{label}: {got} vs {want_ms}");
    }

    #[test]
    fn prefix_hit_step_rounds_reused_prefix_prefill_and_waiting_work() {
        let base: Vec<u32> = (0..32).collect();
        let p = step_params(Some(16));
        let mut st = warm_cache(&p, base.clone());
        let sub: Vec<u32> = (0..12).chain(1_000..1_008).collect();
        let six: Vec<u32> = (0..24).chain(2_000..2_008).collect();
        for (id, prompt, want_c, want_u) in [("sub", sub, 0, 20), ("six", six.clone(), 16, 16)] {
            let (r, mut rx) = req(id, prompt, 1);
            st.enqueue(r, &p);
            assert_eq!(st.snapshot(&p).num_waiting_uncached_tokens, want_u as i32);
            let s = st.step(&p);
            assert_eq!(s.admitted[0].cached_tokens, want_c, "{id}");
            assert_pass_ms(&s, p.timing.prefill_pass_ms(want_u, want_u), id);
            deliver_step(&s);
            let ev = rx.try_recv().unwrap();
            assert!(matches!(ev, GenEvent::Token { cached_tokens, .. } if cached_tokens == want_c));
        }
        for opt in [None, Some(4)] {
            let pe = step_params(opt);
            let mut ste = warm_cache(&pe, base.clone());
            let (rq, _rx) = req("q", six.clone(), 1);
            ste.enqueue(rq, &pe);
            assert_eq!(ste.snapshot(&pe).num_waiting_uncached_tokens, 8);
            assert_eq!(ste.step(&pe).admitted[0].cached_tokens, 24, "step={opt:?}");
        }
    }

    #[test]
    fn prefix_hit_step_recomputes_tail_without_duplicate_events_or_pool_double_count() {
        let p = step_params(Some(16));
        let (mut st, mut evs, mut mir) = (SchedulerState::new(), BTreeSet::new(), BTreeSet::new());
        let (r1, _rx1) = req("first", (0..32).collect(), 1);
        st.enqueue(r1, &p);
        apply_step_cache(&st.step(&p), &mut evs, &mut mir);
        let second: Vec<u32> = (0..24).chain(3_000..3_008).collect();
        let keys2 = prompt_blocks(&second, 4).0;
        let (r2, _rx2) = req("second", second, 2);
        st.enqueue(r2, &p);
        let s2 = st.step(&p);
        assert_eq!(s2.admitted[0].cached_tokens, 16);
        let stored = stored_events(s2.batch.as_ref().expect("tail stored"));
        assert_eq!(stored.len(), 1);
        let hashes: Vec<u64> = stored[0]
            .blocks
            .iter()
            .map(|b| b.block_hash as u64)
            .collect();
        assert_eq!(hashes, vec![keys2[6], keys2[7]]);
        assert_eq!(stored[0].parent_block_hash, Some(keys2[5] as i64));
        assert!(stored[0].blocks.iter().all(|b| b.block_size == 4));
        assert_eq!(st.running[0].held, keys2);
        assert_eq!((st.pool.refs[&keys2[4]], st.pool.refs[&keys2[5]]), (1, 1));
        apply_step_cache(&s2, &mut evs, &mut mir);
        verify_pool(&st, &p, "running");
        assert_cache_views_match(&st, &evs, &mir, "running");
        apply_step_cache(&st.step(&p), &mut evs, &mut mir);
        assert!(st.is_idle());
        verify_pool(&st, &p, "done");
        assert_cache_views_match(&st, &evs, &mir, "done");
    }

    #[test]
    fn prefix_hit_step_applies_to_combined_local_and_shared_tier_prefix() {
        let mut p = step_params(Some(16));
        (p.global_l3_blocks, p.global_l3_ms_per_token) = (1024, 0.01);
        let local = step_params(Some(16));
        let seed_l3 = |tokens: Vec<u32>| {
            let mut s = SchedulerState::new();
            let (r, _rx) = req("l3", tokens, 1);
            s.enqueue(r, &p);
            let step = s.step(&p);
            publish_to_global_l3(&p, &step.inserted, step.restored_tokens);
        };
        let full: Vec<u32> = (97_001..97_041).collect();
        seed_l3(full[..24].to_vec());
        let mut st = warm_cache(&local, full[..8].to_vec());
        let (r1, _rx1) = req("combine", full.clone(), 1);
        st.enqueue(r1, &p);
        assert_eq!(st.snapshot(&p).num_waiting_uncached_tokens, 24);
        let s1 = st.step(&p);
        let a1 = &s1.admitted[0];
        assert_eq!(
            (a1.cached_tokens, a1.restored_tokens, s1.restored_tokens),
            (16, 8, 8)
        );
        assert_pass_ms(&s1, p.timing.prefill_pass_ms(24, 24) + 0.08, "combine");

        let mut st5 = warm_cache(&local, full[..20].to_vec());
        let (r2, _rx2) = req("no-waste", full, 1);
        st5.enqueue(r2, &p);
        let a2 = &st5.step(&p).admitted[0];
        assert_eq!((a2.cached_tokens, a2.restored_tokens), (16, 0));

        let short: Vec<u32> = (97_101..97_133).collect();
        seed_l3(short[..12].to_vec());
        let mut st0 = SchedulerState::new();
        let (r3, _rx3) = req("sub-l3", short, 1);
        st0.enqueue(r3, &p);
        let a3 = &st0.step(&p).admitted[0];
        assert_eq!((a3.cached_tokens, a3.restored_tokens), (0, 0));
    }

    #[test]
    fn prefix_hit_step_combines_with_the_last_block_rule() {
        let p = step_params(Some(16));
        let base: Vec<u32> = (0..32).collect();
        let mut st = warm_cache(&p, base.clone());
        for (len, want_c, want_u) in [(16, 0, 16), (17, 16, 1), (28, 16, 12), (32, 16, 16)] {
            let (r, _rx) = req("probe", base[..len].to_vec(), 1);
            st.enqueue(r, &p);
            assert_eq!(st.snapshot(&p).num_waiting_uncached_tokens, want_u);
            assert_eq!(st.step(&p).admitted[0].cached_tokens, want_c, "len={len}");
        }
    }

    #[test]
    fn default_mode_waiting_and_requeued_fully_cached_prompts_count_last_block() {
        let p = step_params(None);
        let full: Vec<u32> = (0..16).collect();
        let mut st = warm_cache(&p, full.clone());
        let (r, _rx) = req("queued-full", full, 1);
        st.enqueue(r, &p);
        assert_eq!(
            st.snapshot(&p).num_waiting_uncached_tokens,
            4,
            "fully locally cached waiting prompt still recomputes its last block"
        );
        assert_eq!(st.step(&p).admitted[0].cached_tokens, 12);

        let (rp, _rxp) = req("preempt-full", (1_000..1_015).collect(), 4);
        st.enqueue(rp, &p);
        deliver_step(&st.step(&p));
        st.preempt_last(&p);
        assert_eq!(
            st.snapshot(&p).num_waiting_uncached_tokens,
            4,
            "fully locally cached requeued sequence still recomputes its last block"
        );
        let readmit = st.step(&p);
        assert_pass_ms(&readmit, p.timing.prefill_pass_ms(4, 4), "requeued");
    }

    #[test]
    fn prefix_hit_step_governs_resumed_recompute_while_keeping_reported_cached_tokens() {
        let p = step_params(Some(16));
        let mut st = warm_cache(&p, (0..24).collect());
        let hit: Vec<u32> = (0..24).chain(4_000..4_004).collect();
        for (id, prompt, pre, want_u, want_c) in [
            ("hit", hit, 1, 13, 16),
            ("cold", (5_000..5_024).collect(), 2, 10, 0),
        ] {
            let (r, mut rx) = req(id, prompt, 4);
            st.enqueue(r, &p);
            for _ in 0..pre {
                deliver_step(&st.step(&p));
            }
            st.preempt_last(&p);
            assert_eq!(st.snapshot(&p).num_waiting_uncached_tokens, want_u as i32);
            let readmit = st.step(&p);
            assert!(readmit.admitted.is_empty(), "{id}");
            assert_pass_ms(&readmit, p.timing.prefill_pass_ms(want_u, want_u), id);
            deliver_step(&readmit);
            while !st.is_idle() {
                deliver_step(&st.step(&p));
            }
            let (mut toks, mut done) = (0u32, None);
            while let Ok(ev) = rx.try_recv() {
                match ev {
                    GenEvent::Token { cached_tokens, .. } => {
                        assert_eq!(cached_tokens, want_c, "{id}");
                        toks += 1;
                    }
                    GenEvent::Done {
                        cached_tokens,
                        completion_tokens,
                        ..
                    } => {
                        assert_eq!(completion_tokens, 4, "{id}");
                        done = Some(cached_tokens);
                    }
                }
            }
            assert_eq!((toks, done), (4, Some(want_c)), "{id}");
        }
    }

    #[tokio::test]
    async fn prefix_hit_step_aligns_cache_truth_and_arrival_oracle() {
        let engine = Engine::spawn(step_params(Some(16)));
        let run_one = |id: &'static str, prompt: Vec<u32>| {
            let mut rx = submit(&engine, id, prompt);
            async move {
                while let Some(ev) = tokio::time::timeout(Duration::from_secs(5), rx.recv())
                    .await
                    .unwrap()
                {
                    if matches!(ev, GenEvent::Done { .. }) {
                        break;
                    }
                }
            }
        };
        let base: Vec<u32> = (98_001..98_025).collect();
        run_one("step-oracle-warm", base.clone()).await;
        let six: Vec<u32> = base.iter().copied().chain(98_100..98_104).collect();
        let three: Vec<u32> = base[..12].iter().copied().chain(98_200..98_204).collect();
        for (prompt, want_t, want_b) in [(&six[..], 16, 4), (&base[..16], 0, 0), (&three[..], 0, 0)]
        {
            let t = engine.cached_tokens_for(prompt);
            assert_eq!(
                (t.cached_tokens, t.cached_blocks, t.block_size),
                (want_t, want_b, 4)
            );
        }
        for (id, prompt, want) in [
            ("step-oracle-six", six, 16),
            ("step-oracle-three", three, 0),
        ] {
            run_one(id, prompt).await;
            let rec = records_since(0, usize::MAX)
                .into_iter()
                .find(|r| r.request_id == id)
                .unwrap();
            assert_eq!((rec.cached_tokens, rec.oracle_tokens), (want, want), "{id}");
        }
    }

    #[tokio::test]
    async fn prefix_hit_step_oracle_uses_each_engines_own_step() {
        async fn run_one(engine: &Engine, id: &str, prompt: Vec<u32>) {
            let mut rx = submit(engine, id, prompt);
            while let Some(ev) = tokio::time::timeout(Duration::from_secs(5), rx.recv())
                .await
                .unwrap()
            {
                if matches!(ev, GenEvent::Done { .. }) {
                    break;
                }
            }
        }

        let _tier_fleet = TIER_FLEET.lock().await;
        let warm16 = Engine::spawn_named(step_params(Some(16)), "step-peer-16".into(), true);
        let cold32 = Engine::spawn_named(step_params(Some(32)), "step-recv-32".into(), true);
        let base_mix: Vec<u32> = (98_500..98_524).collect();
        run_one(&warm16, "step-mix-warm", base_mix.clone()).await;
        assert_eq!(warm16.cache_len(), 6);
        let ext_mix: Vec<u32> = base_mix.into_iter().chain(98_580..98_584).collect();
        run_one(&cold32, "step-mix-probe", ext_mix).await;
        let rec = records_since(0, usize::MAX)
            .into_iter()
            .find(|r| r.request_id == "step-mix-probe")
            .unwrap();
        assert_eq!(
            (rec.cached_tokens, rec.oracle_tokens),
            (0, 16),
            "warm 16-step peer contributes 16 oracle tokens at a cold 32-step receiver"
        );

        let peer = Engine::spawn_named(step_params(Some(16)), "step-uni-peer".into(), true);
        let recv = Engine::spawn_named(step_params(Some(16)), "step-uni-recv".into(), true);
        let base_uni: Vec<u32> = (98_600..98_624).collect();
        run_one(&peer, "step-uni-warm", base_uni.clone()).await;
        let six_uni: Vec<u32> = base_uni.iter().copied().chain(98_680..98_684).collect();
        let three_uni: Vec<u32> = base_uni[..12]
            .iter()
            .copied()
            .chain(98_690..98_694)
            .collect();
        for (id, prompt, want_oracle) in [
            ("step-uni-six", six_uni, 16),
            ("step-uni-three", three_uni, 0),
        ] {
            run_one(&recv, id, prompt).await;
            let rec = records_since(0, usize::MAX)
                .into_iter()
                .find(|r| r.request_id == id)
                .unwrap();
            assert_eq!(
                (rec.cached_tokens, rec.oracle_tokens),
                (0, want_oracle),
                "{id}"
            );
        }

        let mut l3_params = step_params(Some(16));
        l3_params.global_l3_blocks = 1024;
        let l3_ids: Vec<u32> = (98_900..98_932).collect();
        let l3_keys = prompt_blocks(&l3_ids, 4).0;
        let mut l3_engines = Vec::new();
        let mut scans = Vec::new();
        for count in [1usize, 8] {
            while l3_engines.len() < count {
                let name = format!("step-l3-oracle-{}", l3_engines.len());
                l3_engines.push(Engine::spawn_named(l3_params.clone(), name, true));
            }
            if count == 1 {
                run_one(&l3_engines[0], "step-l3-warm2", l3_ids[..8].to_vec()).await;
                let mut l3 = global_l3().lock().unwrap_or_else(|p| p.into_inner());
                for k in &l3_keys[..2] {
                    if let Some(t) = l3.tick_of.remove(k) {
                        l3.lru.remove(&(t, *k));
                    }
                }
                l3.insert(&l3_keys[2..4], l3_params.global_l3_blocks);
                assert_eq!(l3.match_prefix(&l3_keys), 0);
            }
            let receiver = &l3_engines[count - 1].shared;
            L3_PREFIX_SCANS.set(0);
            let oracle =
                arrival_oracle_tokens(receiver, &l3_params, &l3_ids, &l3_keys, None, None, 32);
            assert_eq!(
                oracle, 16,
                "warm peer's 2 local blocks extend with L3 blocks 2..4 to 16 oracle tokens"
            );
            scans.push(L3_PREFIX_SCANS.get());
        }
        assert!(
            scans[0] >= 1 && scans[0] == scans[1],
            "L3 scans must not scale with uniform workers: {scans:?}"
        );
    }

    #[test]
    fn prefix_hit_step_requires_hybrid_groups_at_aligned_boundary() {
        let mamba_params = |step| EngineParams {
            kv_cache_groups: vec![
                KvCacheGroup::full_attention(),
                KvCacheGroup {
                    kind: "mamba".into(),
                    sliding_window: 0,
                },
            ],
            ..step_params(step)
        };
        let p = mamba_params(Some(16));
        let mut st = warm_cache(&p, (0..25).collect());
        let ext: Vec<u32> = (0..24).chain(6_000..6_005).collect();
        let (r1, _rx1) = req("no-mamba-at-16", ext.clone(), 4);
        st.enqueue(r1, &p);
        assert_eq!(st.snapshot(&p).num_waiting_uncached_tokens, 29);
        let s1 = st.step(&p);
        assert_eq!(s1.admitted[0].cached_tokens, 0);
        assert_pass_ms(&s1, p.timing.prefill_pass_ms(29, 29), "no-mamba-at-16");
        st.preempt_last(&p);
        assert_eq!(st.snapshot(&p).num_waiting_uncached_tokens, 30);
        deliver_step(&st.step(&p));
        while !st.is_idle() {
            deliver_step(&st.step(&p));
        }

        let mut st_hit = warm_cache(&p, (0..17).collect());
        let (rw25, _rxw25) = req("warm-25", (0..25).collect(), 1);
        st_hit.enqueue(rw25, &p);
        while !st_hit.is_idle() {
            deliver_step(&st_hit.step(&p));
        }
        let (r2, _rx2) = req("mamba-at-16", (0..24).chain(6_100..6_105).collect(), 1);
        st_hit.enqueue(r2, &p);
        assert_eq!(st_hit.snapshot(&p).num_waiting_uncached_tokens, 13);
        let s2 = st_hit.step(&p);
        assert_eq!(s2.admitted[0].cached_tokens, 16);
        assert_pass_ms(&s2, p.timing.prefill_pass_ms(13, 13), "mamba-at-16");

        let p8 = mamba_params(Some(8));
        let mut st8 = warm_cache(&p8, (7_000..7_009).collect());
        let (rw25, _rxw25) = req("warm-25", (7_000..7_025).collect(), 1);
        st8.enqueue(rw25, &p8);
        while !st8.is_idle() {
            deliver_step(&st8.step(&p8));
        }
        let (r8, _rx8) = req("step-down", (7_000..7_020).chain(7_500..7_504).collect(), 1);
        st8.enqueue(r8, &p8);
        assert_eq!(st8.snapshot(&p8).num_waiting_uncached_tokens, 16);
        assert_eq!(st8.step(&p8).admitted[0].cached_tokens, 8);

        let p_none = mamba_params(None);
        let mut st_none = warm_cache(&p_none, (0..25).collect());
        let (rn, _rxn) = req("no-step", ext, 1);
        st_none.enqueue(rn, &p_none);
        assert_eq!(st_none.snapshot(&p_none).num_waiting_uncached_tokens, 5);
        assert_eq!(st_none.step(&p_none).admitted[0].cached_tokens, 24);
    }

    #[tokio::test]
    async fn prefix_hit_step_hybrid_cache_truth_and_oracle_match_admission() {
        let p = EngineParams {
            kv_cache_groups: vec![
                KvCacheGroup::full_attention(),
                KvCacheGroup {
                    kind: "mamba".into(),
                    sliding_window: 0,
                },
            ],
            ..step_params(Some(16))
        };
        let warm_miss = Engine::spawn_named(p.clone(), "hyb-peer-miss".into(), true);
        let warm_hit = Engine::spawn_named(p.clone(), "hyb-peer-hit".into(), true);
        let cold = Engine::spawn(p);
        let run_on = |eng: &Engine, id: &'static str, prompt: Vec<u32>| {
            let mut rx = submit(eng, id, prompt);
            async move {
                while let Some(ev) = tokio::time::timeout(Duration::from_secs(5), rx.recv())
                    .await
                    .unwrap()
                {
                    if matches!(ev, GenEvent::Done { .. }) {
                        break;
                    }
                }
            }
        };
        run_on(&warm_miss, "hyb-warm-25", (98_700..98_725).collect()).await;
        let p1: Vec<u32> = (98_700..98_724).chain(98_780..98_785).collect();
        let t1 = warm_miss.cached_tokens_for(&p1);
        assert_eq!((t1.cached_tokens, t1.cached_blocks), (0, 0));
        run_on(&cold, "hyb-probe-miss", p1).await;
        let r1 = records_since(0, usize::MAX)
            .into_iter()
            .find(|r| r.request_id == "hyb-probe-miss")
            .unwrap();
        assert_eq!((r1.cached_tokens, r1.oracle_tokens), (0, 0));

        run_on(&warm_hit, "hyb-warm-17", (98_800..98_817).collect()).await;
        run_on(&warm_hit, "hyb-warm-25b", (98_800..98_825).collect()).await;
        let p2: Vec<u32> = (98_800..98_824).chain(98_890..98_895).collect();
        let t2 = warm_hit.cached_tokens_for(&p2);
        assert_eq!((t2.cached_tokens, t2.cached_blocks), (16, 4));
        run_on(&cold, "hyb-probe-hit-cold", p2.clone()).await;
        let r2 = records_since(0, usize::MAX)
            .into_iter()
            .find(|r| r.request_id == "hyb-probe-hit-cold")
            .unwrap();
        assert_eq!(
            (r2.cached_tokens, r2.oracle_tokens),
            (0, 16),
            "cold hybrid receiver reads 16 oracle tokens from warm hybrid peer"
        );
        run_on(&warm_hit, "hyb-probe-hit-warm", p2).await;
        let r3 = records_since(0, usize::MAX)
            .into_iter()
            .find(|r| r.request_id == "hyb-probe-hit-warm")
            .unwrap();
        assert_eq!((r3.cached_tokens, r3.oracle_tokens), (16, 16));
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
            decode_table: None,
        };
        let close = |a: f64, b: f64| (a - b).abs() < 0.5;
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
        assert!(close(
            model.prefill_pass_ms(4096, 1024),
            75.0_f64.max(35.0 + 0.0095 * 4096.0)
        ));
        assert!(close(
            model.prefill_pass_ms(16384, 1024),
            35.0 + 0.0095 * 16384.0
        ));
        assert!(close(model.prefill_pass_ms(16384, 16384), 211.0));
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

    #[test]
    fn calibration_prefill_table_rejects_repeated_token_counts() {
        let repeated = [
            (
                r#"{"prefill_table_ms": [[1, 20], [4096, 100], [4096, 104]], "decode_ms": [5, 20, -4]}"#,
                "prefill_table_ms",
                "4096",
            ),
            (
                r#"{"prefill_table_ms": [[4096, 100], [1, 20], [4096, 104]], "decode_ms": [5, 20, -4]}"#,
                "prefill_table_ms",
                "4096",
            ),
            (
                r#"{"prefill_table_ms": [[16, 10], [16, 11]], "decode_ms": [5, 20, -4]}"#,
                "prefill_table_ms",
                "16",
            ),
            (
                r#"{"prefill_points": [{"tokens": 512, "ms": 50}, {"tokens": 1, "ms": 20}, {"tokens": 512, "median_ms": 55}], "decode_ms": [5, 20, -4]}"#,
                "prefill_points",
                "512",
            ),
            (
                r#"{"prefill_points_ms": {"1024": {"median_ms": 70}, "1": 20, "1024.0": {"median_ms": 75}}, "decode_ms": [5, 20, -4]}"#,
                "prefill_points_ms",
                "1024",
            ),
        ];
        for (raw, key, count) in repeated {
            let v: serde_json::Value = serde_json::from_str(raw).unwrap();
            let err = Calibration::from_value(&v).expect_err(raw);
            assert_eq!(
                err,
                format!("{key} has repeated token count {count}"),
                "{raw}"
            );
        }

        let valid = [
            (
                r#"{"prefill_table_ms": [[4096, 100], [1, 20], [512, 50]], "decode_ms": [5, 20, -4]}"#,
                50.0 / 3584.0,
            ),
            (
                r#"{"prefill_table_ms": [[1, 20], [512, 50], [4096, 45]], "decode_ms": [5, 20, -4]}"#,
                0.0,
            ),
            (
                r#"{"prefill_points": [{"tokens": 512, "ms": 50}, {"tokens": 1, "ms": 20}], "decode_ms": [5, 20, -4]}"#,
                30.0 / 511.0,
            ),
            (
                r#"{"prefill_points_ms": {"1024": {"median_ms": 70}, "1": 20}, "decode_ms": [5, 20, -4]}"#,
                50.0 / 1023.0,
            ),
        ];
        for (raw, want_slope) in valid {
            let v: serde_json::Value = serde_json::from_str(raw).unwrap();
            let c = Calibration::from_value(&v).expect(raw);
            let TimingModel::Calibrated {
                pass_intercept_ms,
                pass_ms_per_token,
                ..
            } = TimingModel::fitted(&c)
            else {
                panic!("expected Calibrated for {raw}");
            };
            assert!(
                (pass_intercept_ms - 20.0).abs() < 1e-9
                    && (pass_ms_per_token - want_slope).abs() < 1e-9,
                "got ({pass_intercept_ms}, {pass_ms_per_token}), want (20.0, {want_slope})"
            );
        }

        let non_finite: serde_json::Value = serde_json::from_str(
            r#"{"prefill_points_ms": {"1": 20, "NaN": 30, "inf": 35, "1024": 70}, "decode_ms": [5, 20, -4]}"#,
        )
        .unwrap();
        let filtered = Calibration::from_value(&non_finite).unwrap();
        assert_eq!(
            filtered.prefill_table.as_deref(),
            Some(&[(1.0, 20.0), (1024.0, 70.0)][..])
        );

        let skipped: serde_json::Value = serde_json::from_str(
            r#"{"prefill_table_ms": [[1, 20], ["bad", 30]], "prefill_ms": [20, 0.01, 0], "decode_ms": [5, 20, -4]}"#,
        )
        .unwrap();
        let fallback = Calibration::from_value(&skipped).unwrap();
        assert_eq!(fallback.prefill_table, None);
        assert!(matches!(
            TimingModel::fitted(&fallback),
            TimingModel::Polynomial { .. }
        ));
    }

    #[test]
    fn calibration_decode_table_is_read_sorted_and_validated() {
        let with_table: serde_json::Value = serde_json::from_str(
            r#"{"prefill_table_ms": [[1, 20], [1024, 70]],
                "decode_table_vs_batch_ms": [[128, 14], [1, 6], [32, 10], [8, 7]]}"#,
        )
        .unwrap();
        let c = Calibration::from_value(&with_table).unwrap();
        assert_eq!(
            c.decode_table.as_deref(),
            Some(&[(1.0, 6.0), (8.0, 7.0), (32.0, 10.0), (128.0, 14.0)][..]),
            "sorted by batch"
        );
        assert_eq!(
            c.decode, [0.0; 3],
            "a decode table alone is a complete decode model"
        );
        let fitted = TimingModel::fitted(&c);
        assert!(!fitted.reads_utilisation());
        assert!(matches!(
            fitted,
            TimingModel::Calibrated {
                decode_table: Some(ref rows),
                ..
            } if rows == &[(1.0, 6.0), (8.0, 7.0), (32.0, 10.0), (128.0, 14.0)]
        ));

        let with_both: serde_json::Value = serde_json::from_str(
            r#"{"prefill_table_ms": [[1, 20], [1024, 70]],
                "decode_fit_vs_utilisation_ms": {"d_ms": 5.0, "e_ms_per_u": 20.0, "f_ms_per_u2": -4.0},
                "decode_table_vs_batch_ms": [[1, -0.0], [8, 0.0]]}"#,
        )
        .unwrap();
        let both = Calibration::from_value(&with_both).unwrap();
        assert_eq!(both.decode, [5.0, 20.0, -4.0]);
        let zero_rows = both.decode_table.as_deref().unwrap();
        assert_eq!(zero_rows, &[(1.0, 0.0), (8.0, 0.0)]);
        assert_eq!(zero_rows[0].1.to_bits(), 0.0_f64.to_bits());

        let without_key: serde_json::Value = serde_json::from_str(
            r#"{"prefill_table_ms": [[1, 20], [1024, 70]],
                "prefill_pass_ms": {"intercept_ms": 25.0, "ms_per_token": 0.01},
                "decode_ms": [5.0, 20.0, -4.0]}"#,
        )
        .unwrap();
        let plain = Calibration::from_value(&without_key).unwrap();
        assert_eq!(plain.decode_table, None);
        let plain_model = TimingModel::fitted(&plain);
        assert!(plain_model.reads_utilisation());
        assert_eq!(
            plain_model,
            TimingModel::Calibrated {
                table: vec![(1.0, 20.0), (1024.0, 70.0)],
                pass_intercept_ms: 25.0,
                pass_ms_per_token: 0.01,
                decode: [5.0, 20.0, -4.0],
                decode_table: None,
            }
        );

        let malformed = [
            r#"{"prefill_table_ms": [[1, 20], [1024, 70]], "decode_table_vs_batch_ms": null}"#,
            r#"{"prefill_table_ms": [[1, 20], [1024, 70]], "decode_table_vs_batch_ms": {}}"#,
            r#"{"prefill_table_ms": [[1, 20], [1024, 70]], "decode_table_vs_batch_ms": []}"#,
            r#"{"prefill_table_ms": [[1, 20], [1024, 70]], "decode_table_vs_batch_ms": [[1, 6]]}"#,
            r#"{"prefill_table_ms": [[1, 20], [1024, 70]], "decode_table_vs_batch_ms": [[1, 6], {"batch": 8, "ms": 7}]}"#,
            r#"{"prefill_table_ms": [[1, 20], [1024, 70]], "decode_table_vs_batch_ms": [[1, 6], [8]]}"#,
            r#"{"prefill_table_ms": [[1, 20], [1024, 70]], "decode_table_vs_batch_ms": [[1, 6], [8, 7, 9]]}"#,
            r#"{"prefill_table_ms": [[1, 20], [1024, 70]], "decode_table_vs_batch_ms": [[1, 6], ["8", 7]]}"#,
            r#"{"prefill_table_ms": [[1, 20], [1024, 70]], "decode_table_vs_batch_ms": [[1, 6], [8, null]]}"#,
            r#"{"prefill_table_ms": [[1, 20], [1024, 70]], "decode_table_vs_batch_ms": [[0, 6], [8, 7]]}"#,
            r#"{"prefill_table_ms": [[1, 20], [1024, 70]], "decode_table_vs_batch_ms": [[-2, 6], [8, 7]]}"#,
            r#"{"prefill_table_ms": [[1, 20], [1024, 70]], "decode_table_vs_batch_ms": [[0.5, 6], [8, 7]]}"#,
            r#"{"prefill_table_ms": [[1, 20], [1024, 70]], "decode_table_vs_batch_ms": [[1, -0.5], [8, 7]]}"#,
            r#"{"prefill_table_ms": [[1, 20], [1024, 70]], "decode_table_vs_batch_ms": [[8, 7], [1, 6], [8, 7.5]]}"#,
            r#"{"prefill_ms": [20, 0.01, 0], "decode_table_vs_batch_ms": [[1, 6], [8, 7]]}"#,
            r#"{"prefill_table_ms": [[1, 20]], "prefill_ms": [20, 0, 0], "decode_table_vs_batch_ms": [[1, 6], [8, 7]]}"#,
        ];
        for raw in malformed {
            let v: serde_json::Value = serde_json::from_str(raw).unwrap();
            let err = Calibration::from_value(&v).expect_err(raw);
            assert!(
                err.contains("decode_table_vs_batch_ms"),
                "error should name the key for {raw}: {err}"
            );
        }

        let bad_poly: serde_json::Value = serde_json::from_str(
            r#"{"prefill_table_ms": [[1, 20], [1024, 70]],
                "decode_table_vs_batch_ms": [[1, 6], [8, 7]],
                "decode_ms": [5, 20]}"#,
        )
        .unwrap();
        let err = Calibration::from_value(&bad_poly).expect_err("malformed decode poly fails");
        assert!(err.contains("decode"), "{err}");
    }

    #[test]
    fn calibration_refuses_timing_fields_outside_bounds() {
        let load = |raw: &str| Calibration::from_value(&serde_json::from_str(raw).unwrap());
        for raw in [
            r#"{"prefill":[-86400000,0,86400000],"decode":[-86400000,0,86400000],"request_overhead_ms":0}"#,
            r#"{"prefill":[0,0,0],"decode":[0,0,0],"request_overhead_ms":86400000}"#,
            r#"{"prefill_table_ms":[[1,0],[16,86400000]],"prefill_pass_ms":{"intercept_ms":-86400000,"ms_per_token":86400000},"decode_table_vs_batch_ms":[[1,0],[8,86400000]],"per_request_overhead_ms":86400000}"#,
            r#"{"prefill_points":[{"tokens":1,"ms":0},{"tokens":16,"ms":86400000}],"batched_prefill_ms":{"intercept_ms":86400000,"ms_per_token":0},"decode":[1,0,0]}"#,
            r#"{"prefill_points_ms":{"1":0,"16":{"median_ms":86400000}},"decode":[1,0,0]}"#,
        ] {
            load(raw).unwrap_or_else(|e| panic!("edge {raw} rejected: {e}"));
        }
        let fit = crate::calibrate::fit_calibration(&crate::calibrate::Measurements {
            prefill: vec![(128.0, 20.0), (1024.0, 60.0)],
            batched_prefill: vec![(2048.0, 75.0), (4096.0, 175.0)],
            ..Default::default()
        })
        .expect("fit calibration with convex batched prefill");
        let round_trip =
            Calibration::from_value(&fit.json).expect("loader accepts negative fitted intercept");
        let (intercept, per_token) = round_trip.prefill_pass.expect("fitted pass form loaded");
        assert!(
            (intercept + 25.0).abs() < 1e-9 && (per_token - 100.0 / 2048.0).abs() < 1e-12,
            "got ({intercept}, {per_token})"
        );
        let refuse = |key: &str, reason: &str, raw: &str| {
            let err = load(raw).expect_err(raw);
            assert!(
                err.contains(key) && err.contains(reason),
                "{raw}: want {key:?} and {reason:?}, got {err}"
            );
        };
        let signed = "from -86400000 to 86400000";
        let nonneg = "from 0 to 86400000";
        let pass_need = "needs numeric intercept_ms and ms_per_token";
        let p_ok = r#""prefill":[1,0,0]"#;
        let d_ok = r#""decode":[1,0,0]"#;
        let t_ok = r#""prefill_table_ms":[[1,10],[16,20]]"#;
        refuse(
            "prefill",
            signed,
            &format!(r#"{{"prefill":[86400001,0,0],{d_ok}}}"#),
        );
        refuse(
            "prefill",
            signed,
            &format!(r#"{{"prefill":[0,-86400001,0],{d_ok}}}"#),
        );
        refuse(
            "prefill_ms",
            signed,
            &format!(r#"{{{t_ok},"prefill_ms":[1e30,0,0],{d_ok}}}"#),
        );
        refuse(
            "decode",
            signed,
            &format!(r#"{{{p_ok},"decode":[0,0,86400001]}}"#),
        );
        refuse(
            "decode_fit_vs_utilisation_ms",
            signed,
            &format!(
                r#"{{{p_ok},"decode_fit_vs_utilisation_ms":{{"d_ms":-86400001,"e_ms_per_u":0,"f_ms_per_u2":0}}}}"#
            ),
        );
        refuse(
            "prefill_table_ms",
            nonneg,
            &format!(r#"{{"prefill_table_ms":[[1,-1],[16,20]],{d_ok}}}"#),
        );
        refuse(
            "prefill_table_ms",
            nonneg,
            &format!(r#"{{"prefill_table_ms":[[1,10],[16,86400001]],{d_ok}}}"#),
        );
        refuse(
            "prefill_points",
            nonneg,
            &format!(
                r#"{{"prefill_points":[{{"tokens":1,"ms":86400001}},{{"tokens":16,"ms":20}}],{d_ok}}}"#
            ),
        );
        refuse(
            "prefill_points_ms",
            nonneg,
            &format!(r#"{{"prefill_points_ms":{{"1":-0.5,"16":20}},{d_ok}}}"#),
        );
        refuse(
            "prefill_pass_ms.intercept_ms",
            signed,
            &format!(
                r#"{{{t_ok},"prefill_pass_ms":{{"intercept_ms":-86400001,"ms_per_token":0.01}},{d_ok}}}"#
            ),
        );
        refuse(
            "prefill_pass_ms.ms_per_token",
            nonneg,
            &format!(
                r#"{{{t_ok},"prefill_pass_ms":{{"intercept_ms":10,"ms_per_token":-0.01}},{d_ok}}}"#
            ),
        );
        refuse(
            "prefill_pass_ms.ms_per_token",
            nonneg,
            &format!(
                r#"{{{t_ok},"prefill_pass_ms":{{"intercept_ms":10,"ms_per_token":86400001}},{d_ok}}}"#
            ),
        );
        refuse(
            "batched_prefill_ms.intercept_ms",
            signed,
            &format!(
                r#"{{{t_ok},"batched_prefill_ms":{{"intercept_ms":86400001,"ms_per_token":0.01}},{d_ok}}}"#
            ),
        );
        for key in ["prefill_pass_ms", "batched_prefill_ms"] {
            for malformed in [
                r#"{"intercept_ms":10}"#,
                r#"{"intercept_ms":10,"ms_per_tok":0.01}"#,
                r#"{"intercept_ms":"10","ms_per_token":0.01}"#,
                r#"{"intercept_ms":10,"ms_per_token":"0.01"}"#,
                r#"{"intercept_ms":null,"ms_per_token":0.01}"#,
                r#"{"intercept_ms":86400001,"ms_per_token":null}"#,
            ] {
                refuse(
                    key,
                    pass_need,
                    &format!(r#"{{{t_ok},"{key}":{malformed},{d_ok}}}"#),
                );
            }
        }
        refuse(
            "decode_table_vs_batch_ms",
            nonneg,
            &format!(r#"{{{t_ok},"decode_table_vs_batch_ms":[[1,6],[8,86400001]]}}"#),
        );
        refuse(
            "decode_table_vs_batch_ms",
            nonneg,
            &format!(r#"{{{t_ok},"decode_table_vs_batch_ms":[[1,1e30],[8,7]]}}"#),
        );
        for bad in ["-1", "86400001", "1e30", r#""fast""#, "null"] {
            refuse(
                "request_overhead_ms",
                nonneg,
                &format!(r#"{{{p_ok},{d_ok},"request_overhead_ms":{bad}}}"#),
            );
        }
        refuse(
            "per_request_overhead_ms",
            nonneg,
            &format!(r#"{{{p_ok},{d_ok},"per_request_overhead_ms":"fast"}}"#),
        );
    }

    #[test]
    fn calibrated_decode_table_interpolates_extrapolates_and_ignores_utilisation() {
        let model = TimingModel::Calibrated {
            table: vec![(1.0, 20.0), (1024.0, 70.0)],
            pass_intercept_ms: 20.0,
            pass_ms_per_token: 0.05,
            decode: [5.0, 50.0, -20.0],
            decode_table: Some(vec![(4.0, 6.0), (8.0, 7.0), (32.0, 10.0), (128.0, 14.0)]),
        };
        let close = |got: f64, want: f64| {
            assert!((got - want).abs() < 1e-9, "got {got}, want {want}");
        };
        close(model.decode_ms(0, 2048, 4096), 0.0);
        close(model.decode_ms(1, 16, 4096), 6.0);
        close(model.decode_ms(2, 16, 4096), 6.0);
        close(model.decode_ms(4, 16, 4096), 6.0);
        close(model.decode_ms(6, 16, 4096), 6.5);
        close(model.decode_ms(8, 16, 4096), 7.0);
        close(model.decode_ms(20, 16, 4096), 8.5);
        close(model.decode_ms(32, 16, 4096), 10.0);
        close(model.decode_ms(80, 16, 4096), 12.0);
        close(model.decode_ms(128, 16, 4096), 14.0);
        let extra = 14.0 + (14.0 - 10.0) / (128.0 - 32.0) * (256.0 - 128.0);
        close(model.decode_ms(256, 16, 4096), extra);
        close(
            model.decode_ms(20, 64, 1_000_000),
            model.decode_ms(20, 500_000, 4096),
        );

        let downward = TimingModel::Calibrated {
            table: vec![(1.0, 20.0), (1024.0, 70.0)],
            pass_intercept_ms: 20.0,
            pass_ms_per_token: 0.05,
            decode: [0.0; 3],
            decode_table: Some(vec![(1.0, 10.0), (4.0, 8.0)]),
        };
        close(downward.decode_ms(16, 16, 4096), 8.0);

        let without_table = TimingModel::Calibrated {
            table: vec![(1.0, 20.0), (1024.0, 70.0)],
            pass_intercept_ms: 20.0,
            pass_ms_per_token: 0.05,
            decode: [5.0, 50.0, -20.0],
            decode_table: None,
        };
        close(without_table.decode_ms(1, 0, 4096), 5.0);
        close(without_table.decode_ms(1, 2048, 4096), 25.0);
        close(without_table.decode_ms(64, 2048, 4096), 25.0);
    }

    #[test]
    fn scheduler_decode_pass_uses_calibrated_batch_table_and_pass_time_scale() {
        let raw = r#"{
            "prefill_table_ms": [[1, 20], [1024, 70], [4096, 100]],
            "decode_fit_vs_utilisation_ms": {"d_ms": 5.0, "e_ms_per_u": 50.0, "f_ms_per_u2": -20.0},
            "decode_table_vs_batch_ms": [[1, 6], [8, 7], [32, 10], [128, 14]],
            "kv_capacity_tokens": 65536
        }"#;
        let v: serde_json::Value = serde_json::from_str(raw).unwrap();
        let cal = Calibration::from_value(&v).unwrap();
        let timing = TimingModel::fitted(&cal);

        let base = EngineParams {
            timing,
            kv_capacity_tokens: 65536,
            block_size: 16,
            prefix_cache: false,
            ..Default::default()
        };
        let decode_pass_ms = |p: &EngineParams, k: usize, prompt_len: usize| -> f64 {
            let mut st = SchedulerState::new();
            let mut rxs = Vec::with_capacity(k);
            for i in 0..k {
                let (r, rx) = req(&format!("r{i}"), vec![1; prompt_len], 4);
                st.enqueue(r, p);
                rxs.push(rx);
            }
            st.step(p);
            let ms = st.step(p).duration.as_secs_f64() * 1000.0;
            drop(rxs);
            ms
        };

        let one = decode_pass_ms(&base, 1, 16);
        assert!((one - 6.0).abs() < 1e-6, "k=1: {one}");
        let twenty = decode_pass_ms(&base, 20, 16);
        assert!((twenty - 8.5).abs() < 1e-6, "k=20: {twenty}");

        let long_prompt = EngineParams {
            kv_capacity_tokens: 4096,
            decode_reference_tokens: Some(4096),
            ..base.clone()
        };
        let high_u = decode_pass_ms(&long_prompt, 1, 2048);
        assert!((high_u - 6.0).abs() < 1e-6, "high u k=1: {high_u}");

        let scaled = EngineParams {
            pass_time_scale: 2.0,
            ..base
        };
        let scaled_twenty = decode_pass_ms(&scaled, 20, 16);
        assert!(
            (scaled_twenty - 17.0).abs() < 1e-6,
            "scaled k=20: {scaled_twenty}"
        );
    }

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
            decode_table: None,
        };
        let within = |value: f64, lo: f64, hi: f64| (lo..=hi).contains(&value);
        assert!(within(model.prefill_pass_ms(4096, 1024), 74.0, 86.0));
        assert!(within(model.prefill_pass_ms(8192, 1024), 110.0, 126.0));
        assert!(within(model.prefill_pass_ms(16384, 1024), 195.0, 215.0));
        assert!(within(model.prefill_pass_ms(2048, 2048), 74.0, 82.0));
        assert!(within(
            2.0 * model.prefill_pass_ms(16384, 4096),
            390.0,
            430.0
        ));
    }

    #[test]
    fn calibration_reads_the_gpu_harness_layout() {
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

    #[tokio::test(start_paused = true)]
    async fn request_overhead_delays_the_stream_without_stretching_it() {
        const OVERHEAD: Duration = Duration::from_millis(300);
        let quick = Engine::spawn(EngineParams::default());
        let slow = Engine::spawn(EngineParams {
            request_overhead_ms: OVERHEAD.as_secs_f64() * 1000.0,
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
            ttft_slow.abs_diff(ttft_quick + OVERHEAD) <= Duration::from_millis(1),
            "the overhead adds {OVERHEAD:?} to TTFT: {ttft_quick:?} vs {ttft_slow:?}"
        );
        assert!(
            itl_slow.abs_diff(itl_quick) <= Duration::from_millis(1),
            "and not to the inter-token gap: {itl_quick:?} vs {itl_slow:?}"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn extreme_pass_time_and_overhead_cap_without_panicking_and_nan_does_not_spin() {
        async fn serve_one(engine: &Engine, id: &str, max_new: u32) -> (usize, Duration) {
            let (r, mut rx) = req(id, vec![1; 16], max_new);
            let t0 = Instant::now();
            engine.submit(r);
            let mut tokens = 0usize;
            while let Some(ev) = rx.recv().await {
                match ev {
                    GenEvent::Token { .. } => tokens += 1,
                    GenEvent::Done { .. } => return (tokens, t0.elapsed()),
                }
            }
            panic!("engine closed channel before Done for {id}");
        }

        const CAP: Duration = Duration::from_secs(86_400);
        assert_eq!(MAX_TIMING_DURATION, CAP);
        assert_eq!(
            MAX_TIMING_DURATION,
            Duration::from_secs_f64(MAX_TIMING_MS / 1000.0)
        );

        for bad in [1e30, 1e22, f64::INFINITY] {
            let pass_engine = Engine::spawn(EngineParams {
                timing: TimingModel::Linear {
                    prefill_tps: 1e9,
                    decode_base_ms: bad,
                    decode_per_req_ms: 0.0,
                },
                ..Default::default()
            });
            let (t1, d1) = serve_one(&pass_engine, "pass-1", 2).await;
            assert_eq!(t1, 2);
            assert!(
                d1 >= CAP && d1 <= CAP + Duration::from_secs(1),
                "pass time {bad} capped to 24h: got {d1:?}"
            );
            let (t2, d2) = serve_one(&pass_engine, "pass-2", 2).await;
            assert_eq!(t2, 2);
            assert!(d2 >= CAP, "second request served: {d2:?}");

            let overhead_engine = Engine::spawn(EngineParams {
                timing: TimingModel::Linear {
                    prefill_tps: 1e9,
                    decode_base_ms: 0.0,
                    decode_per_req_ms: 0.0,
                },
                request_overhead_ms: bad,
                ..Default::default()
            });
            let (o1, od1) = serve_one(&overhead_engine, "oh-1", 1).await;
            assert_eq!(o1, 1);
            assert!(
                od1 >= CAP && od1 <= CAP + Duration::from_secs(1),
                "overhead {bad} capped to 24h: got {od1:?}"
            );
            let (o2, od2) = serve_one(&overhead_engine, "oh-2", 1).await;
            assert_eq!(o2, 1);
            assert!(od2 >= CAP, "second request served: {od2:?}");
        }

        for floor_ms in [f64::NAN, -50.0] {
            let floor_engine = Engine::spawn(EngineParams {
                timing: TimingModel::Linear {
                    prefill_tps: 1e9,
                    decode_base_ms: floor_ms,
                    decode_per_req_ms: 0.0,
                },
                request_overhead_ms: floor_ms,
                ..Default::default()
            });
            // 11 tokens = 10 non-idle passes (1 ms floor each) + 1 final idle pass.
            let (tokens, elapsed) = serve_one(&floor_engine, "floor", 11).await;
            assert_eq!(tokens, 11);
            assert!(
                elapsed >= Duration::from_millis(10) && elapsed < Duration::from_secs(1),
                "{floor_ms} pass keeps 1 ms floor and overhead adds no wait: got {elapsed:?}"
            );
        }

        let capped_prefill = Engine::spawn(EngineParams {
            timing: TimingModel::Polynomial {
                prefill: [0.0, 86_400_000.0, 0.0],
                decode: [0.0, 0.0, 0.0],
            },
            prefix_cache: false,
            ..Default::default()
        });
        let (r, mut rx) = req("prefill-cap", vec![1, 2], 1);
        let t0 = Instant::now();
        capped_prefill.submit(r);
        while let Some(ev) = rx.recv().await {
            if matches!(ev, GenEvent::Done { .. }) {
                break;
            }
        }
        let prefill_elapsed = t0.elapsed();
        assert!(
            prefill_elapsed >= CAP && prefill_elapsed <= CAP + Duration::from_secs(1),
            "48 h prefill pass capped to 24 h: got {prefill_elapsed:?}"
        );
        let rate = capped_prefill
            .load_truth()
            .prefill_throughput
            .expect("prefill throughput sample reported");
        assert!(
            (rate - 2.0 / 86_400.0).abs() < 1e-12,
            "capped prefill sample should match scheduled 24 h duration: got {rate}"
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

    #[test]
    fn sparse_lookup_window_of_one_matches_nothing_directly() {
        let keys: Vec<u64> = (0..8).collect();
        for kind in ["sliding_window", "sliding_window_mla"] {
            for (win, direct, s1, s8) in [(1, 0, 0, 0), (2, 8, 7, 6)] {
                for groups in [
                    vec![test_group(kind, win)],
                    vec![KvCacheGroup::full_attention(), test_group(kind, win)],
                ] {
                    let tag = format!("{kind}:{win} g={}", groups.len());
                    assert_eq!(
                        hit_over_groups(8, &keys, &groups, 4, |_| 0b11),
                        direct,
                        "{tag}"
                    );
                    assert_eq!(
                        match_blocks_in_groups(8, &keys, Some(32), &groups, 4, None, |_| 0b11),
                        (s1, true),
                        "{tag} step 1"
                    );
                    assert_eq!(
                        match_blocks_in_groups(8, &keys, Some(32), &groups, 4, Some(8), |_| 0b11),
                        (s8, true),
                        "{tag} step 8"
                    );
                }
            }
        }
    }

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

    #[test]
    fn salted_prompt_blocks_emit_salted_chained_stores_and_removals() {
        let p = EngineParams {
            block_size: 4,
            kv_capacity_tokens: 16,
            ..Default::default()
        };
        let mut st = SchedulerState::new();
        let prompt8: Vec<u32> = (0..8).collect();
        let prompt12: Vec<u32> = (0..12).collect();
        let keys_a = namespaced_blocks(&prompt12, 4, Some("ev-a"), None).0;
        let keys_b = namespaced_blocks(&prompt12, 4, Some("ev-b"), None).0;
        assert_ne!(keys_a, keys_b);
        assert_ne!(keys_a, Engine::block_keys(&prompt12, 4));

        let (r1, _rx1) = req("s1", prompt8, 1);
        st.enqueue_salted(r1, None, Some("ev-a".into()), &p);
        let batch1 = st.step(&p).batch.expect("first salted batch");
        let s1 = stored_events(&batch1);
        assert_eq!(s1.len(), 1);
        assert_eq!(s1[0].cache_salt.as_deref(), Some("ev-a"));
        assert_eq!(s1[0].parent_block_hash, None);
        assert_eq!(
            s1[0]
                .blocks
                .iter()
                .map(|b| b.block_hash as u64)
                .collect::<Vec<_>>(),
            keys_a[..2]
        );
        assert_eq!(
            s1[0].blocks[0].extra_keys,
            vec![common::KvBlockExtraKey {
                key: Some(common::kv_block_extra_key::Key::Text("ev-a".to_string())),
            }]
        );
        assert!(s1[0].blocks[1].extra_keys.is_empty());

        let (r2, _rx2) = req("s2", prompt12.clone(), 1);
        st.enqueue_salted(r2, None, Some("ev-a".into()), &p);
        let batch2 = st.step(&p).batch.expect("second salted batch");
        let s2 = stored_events(&batch2);
        assert_eq!(s2.len(), 1);
        assert_eq!(s2[0].cache_salt.as_deref(), Some("ev-a"));
        assert_eq!(
            s2[0].parent_block_hash,
            Some(keys_a[1] as i64),
            "parent link stays inside one salt"
        );
        assert_eq!(s2[0].blocks[0].block_hash as u64, keys_a[2]);
        assert!(
            s2[0].blocks[0].extra_keys.is_empty(),
            "child store block has no extra_keys"
        );

        let (r3, _rx3) = req("s3", prompt12, 1);
        st.enqueue_salted(r3, None, Some("ev-b".into()), &p);
        let step3 = st.step(&p);
        assert_eq!(step3.admitted[0].cached_tokens, 0);
        let batch3 = step3.batch.expect("third salted batch with evictions");
        let removed: Vec<u64> = batch3
            .events
            .iter()
            .filter_map(|e| match &e.data {
                Some(common::kv_cache_event::Data::Removed(r)) => Some(&r.block_hashes),
                _ => None,
            })
            .flatten()
            .map(|&h| h as u64)
            .collect();
        assert!(!removed.is_empty(), "eviction emitted removals");
        assert!(
            removed.iter().all(|h| keys_a.contains(h)),
            "removals carry the salted ev-a keys: {removed:?}"
        );
        let s3 = stored_events(&batch3);
        assert_eq!(s3.len(), 1);
        assert_eq!(s3[0].cache_salt.as_deref(), Some("ev-b"));
        assert_eq!(s3[0].parent_block_hash, None);
        assert_eq!(
            s3[0]
                .blocks
                .iter()
                .map(|b| b.block_hash as u64)
                .collect::<Vec<_>>(),
            keys_b
        );
    }

    #[test]
    fn concurrent_requests_with_distinct_salts_tag_each_stored_event_with_its_own_salt() {
        let p = EngineParams {
            block_size: 4,
            max_running: 4,
            max_batched_tokens: 64,
            ..Default::default()
        };
        let mut st = SchedulerState::new();
        let prompt_a: Vec<u32> = (1_000..1_009).collect();
        let prompt_b: Vec<u32> = (2_000..2_009).collect();
        let prompt_plain: Vec<u32> = (3_000..3_009).collect();
        let (ra, mut rxa) = req("conc-a", prompt_a.clone(), 4);
        let (rb, mut rxb) = req("conc-b", prompt_b.clone(), 4);
        let (rp, mut rxp) = req("conc-plain", prompt_plain.clone(), 4);
        st.enqueue_salted(ra, None, Some("salt-a".into()), &p);
        st.enqueue_salted(rb, None, Some("salt-b".into()), &p);
        st.enqueue_salted(rp, None, None, &p);

        let mut stores = Vec::new();
        let mut out_a = Vec::new();
        let mut out_b = Vec::new();
        let mut out_plain = Vec::new();
        let mut max_running_seen = 0usize;
        for _ in 0..32 {
            let step = st.step(&p);
            max_running_seen = max_running_seen.max(step.snapshot.num_running_reqs as usize);
            for (tx, ev) in step.sends {
                let _ = tx.send(ev);
            }
            if let Some(batch) = &step.batch {
                stores.extend(stored_events(batch).into_iter().cloned());
            }
            for (rx, out) in [
                (&mut rxa, &mut out_a),
                (&mut rxb, &mut out_b),
                (&mut rxp, &mut out_plain),
            ] {
                while let Ok(ev) = rx.try_recv() {
                    if let GenEvent::Token { token_id, .. } = ev {
                        out.push(token_id);
                    }
                }
            }
            if st.is_idle() {
                break;
            }
        }
        assert!(st.is_idle());
        assert_eq!(max_running_seen, 3, "all three requests ran concurrently");
        assert_eq!(stores.len(), 6, "prompt and decode store per request");

        for (tag, prompt, out, want_salt) in [
            ("a", &prompt_a, &out_a, Some("salt-a")),
            ("b", &prompt_b, &out_b, Some("salt-b")),
            ("plain", &prompt_plain, &out_plain, None),
        ] {
            assert_eq!(out.len(), 4, "{tag}");
            let mut full = prompt.clone();
            full.extend_from_slice(out);
            let want_keys = namespaced_blocks(&full, 4, want_salt, None).0;
            assert_eq!(want_keys.len(), 3, "{tag}");

            let prompt_store = stores
                .iter()
                .find(|s| s.blocks[0].token_ids == full[..4])
                .unwrap_or_else(|| panic!("{tag}: missing prompt store"));
            assert_eq!(
                prompt_store.cache_salt.as_deref(),
                want_salt,
                "{tag} prompt"
            );
            assert_eq!(prompt_store.parent_block_hash, None, "{tag} prompt parent");
            assert_eq!(prompt_store.blocks.len(), 2, "{tag} prompt blocks");
            assert_eq!(prompt_store.blocks[1].token_ids, full[4..8], "{tag}");
            assert_eq!(
                prompt_store
                    .blocks
                    .iter()
                    .map(|b| b.block_hash as u64)
                    .collect::<Vec<_>>(),
                want_keys[..2],
                "{tag} prompt hashes"
            );

            let decode_store = stores
                .iter()
                .find(|s| s.blocks[0].token_ids == full[8..12])
                .unwrap_or_else(|| panic!("{tag}: missing decode store"));
            assert_eq!(
                decode_store.cache_salt.as_deref(),
                want_salt,
                "{tag} decode"
            );
            assert_eq!(
                decode_store.parent_block_hash,
                Some(want_keys[1] as i64),
                "{tag} decode parent"
            );
            assert_eq!(decode_store.blocks.len(), 1, "{tag} decode blocks");
            assert_eq!(
                decode_store.blocks[0].block_hash as u64, want_keys[2],
                "{tag} decode hash"
            );
        }
    }

    #[test]
    fn a_filled_block_starts_the_next_one_empty() {
        let on = EngineParams {
            block_size: 4,
            output_prefix: vec![50, 51, 52, 53],
            ..Default::default()
        };
        let mut st = SchedulerState::new();
        let (r, _rx) = req("on", (0..6).collect(), 4);
        st.enqueue(r, &on);
        let batch = st.step(&on).batch.expect("the prompt block is stored");
        assert_eq!(
            stored_events(&batch)[0].blocks[0].token_ids,
            vec![0, 1, 2, 3]
        );
        assert_eq!(st.running[0].pending, vec![4, 5, 50]);
        assert!(
            st.step(&on).batch.is_none(),
            "filled decode block waits for the next pass"
        );
        assert_eq!(st.running[0].pending, vec![4, 5, 50, 51]);
        let batch = st
            .step(&on)
            .batch
            .expect("the first output block is stored on the next pass");
        assert_eq!(
            stored_events(&batch)[0].blocks[0].token_ids,
            vec![4, 5, 50, 51]
        );
        assert_eq!(st.running[0].pending, vec![52]);
        let room = st.running[0].pending.capacity();
        assert!(
            (4..8).contains(&room),
            "next block keeps one block of room, not {room}"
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

    #[test]
    fn decode_blocks_are_stored_one_pass_later_in_events_and_mirror() {
        let out = vec![201, 202, 203, 204, 205, 206, 207];
        let prompt: Vec<u32> = (10..16).collect();
        let all: Vec<u32> = prompt.iter().copied().chain(out.iter().copied()).collect();
        let keys = Engine::block_keys(&all, 4);
        let p = EngineParams {
            block_size: 4,
            output_prefix: out,
            ..Default::default()
        };
        let mut st = SchedulerState::new();
        let mut mirror: KeyMap<u8> = KeyMap::default();
        let (r, _rx) = req("mid", prompt, 7);
        st.enqueue(r, &p);

        let want_per_pass = [
            Some((keys[0], None, &[10, 11, 12, 13][..])),
            None,
            Some((keys[1], Some(keys[0]), &[14, 15, 201, 202][..])),
            None,
            None,
            None,
            Some((keys[2], Some(keys[1]), &[203, 204, 205, 206][..])),
        ];
        for (idx, want) in want_per_pass.into_iter().enumerate() {
            let pass = idx + 1;
            let step = st.step(&p);
            apply_mirror(&mut mirror, step.cleared, &step.evicted, &step.inserted);
            match want {
                None => {
                    assert!(step.batch.is_none(), "pass {pass}: unexpected batch");
                    assert!(step.inserted.is_empty(), "pass {pass}: unexpected mirror");
                }
                Some((key, parent, tokens)) => {
                    let batch = step.batch.as_ref().expect("expected store batch");
                    let stores = stored_events(batch);
                    assert_eq!(stores.len(), 1, "pass {pass}: store count");
                    assert_eq!(
                        stores[0].parent_block_hash,
                        parent.map(|k| k as i64),
                        "pass {pass}: parent"
                    );
                    assert_eq!(stores[0].blocks.len(), 1, "pass {pass}: block count");
                    assert_eq!(stores[0].blocks[0].block_hash as u64, key, "pass {pass}");
                    assert_eq!(stores[0].blocks[0].token_ids, tokens, "pass {pass}");
                    assert_eq!(step.inserted, vec![(key, 1)], "pass {pass}: mirror delta");
                }
            }
            let want_mirror = if pass >= 7 {
                3
            } else if pass >= 3 {
                2
            } else {
                1
            };
            assert_eq!(mirror.len(), want_mirror, "pass {pass}: mirror size");
            assert_eq!(
                mirror.contains_key(&keys[1]),
                pass >= 3,
                "pass {pass}: k1 in mirror"
            );
            assert_eq!(
                mirror.contains_key(&keys[2]),
                pass >= 7,
                "pass {pass}: k2 in mirror"
            );
            verify_pool(&st, &p, &format!("mid pass={pass}"));
        }
        assert!(st.is_idle());
    }

    #[tokio::test(start_paused = true)]
    async fn engine_cached_tokens_for_gains_decode_blocks_one_pass_later() {
        let out = vec![201, 202, 203, 204, 205, 206, 207];
        let prompt: Vec<u32> = (10..16).collect();
        let probe: Vec<u32> = prompt
            .iter()
            .copied()
            .chain(out.iter().copied())
            .chain([999])
            .collect();
        let keys = Engine::block_keys(&probe, 4);
        let engine = Engine::spawn(EngineParams {
            block_size: 4,
            output_prefix: out.clone(),
            timing: TimingModel::Linear {
                prefill_tps: 100.0,
                decode_base_ms: 100.0,
                decode_per_req_ms: 0.0,
            },
            ..Default::default()
        });
        let (tx, mut rx) = mpsc::unbounded_channel();
        engine.submit(NewRequest {
            request_id: "truth-lag".to_string(),
            prompt_token_ids: prompt,
            max_new: 7,
            choice: 0,
            events: tx,
        });
        let want_cached = [4_u32, 4, 8, 8, 8, 8, 12];
        for (idx, (&want_tok, &want_ct)) in out.iter().zip(&want_cached).enumerate() {
            let ev = tokio::time::timeout(Duration::from_secs(60), rx.recv())
                .await
                .expect("token arrives")
                .expect("open");
            match ev {
                GenEvent::Token { token_id, .. } => assert_eq!(token_id, want_tok),
                other @ GenEvent::Done { .. } => {
                    panic!("pass {}: expected token, got {other:?}", idx + 1)
                }
            }
            let got = engine.cached_tokens_for(&probe);
            assert_eq!(got.cached_tokens, want_ct, "pass {}", idx + 1);
            let live = engine.cache_keys();
            assert_eq!(live.contains(&keys[1]), idx >= 2, "pass {}: k1", idx + 1);
            assert_eq!(live.contains(&keys[2]), idx >= 6, "pass {}: k2", idx + 1);
        }
        let done = tokio::time::timeout(Duration::from_secs(60), rx.recv())
            .await
            .expect("done arrives")
            .expect("open");
        assert!(matches!(
            done,
            GenEvent::Done {
                finish_reason: "length",
                completion_tokens: 7,
                ..
            }
        ));
    }

    #[test]
    fn last_output_token_block_is_never_stored_while_earlier_blocks_remain_cached() {
        let prompt: Vec<u32> = (10..16).collect();
        let out_boundary = vec![301, 302, 303, 304, 305, 306];
        let turn2_boundary: Vec<u32> = prompt
            .iter()
            .copied()
            .chain(out_boundary.iter().copied())
            .chain([401, 402, 403])
            .collect();
        let keys = Engine::block_keys(&turn2_boundary, 4);
        let p = EngineParams {
            block_size: 4,
            output_prefix: out_boundary,
            ..Default::default()
        };
        let mut st = SchedulerState::new();
        let mut mirror: KeyMap<u8> = KeyMap::default();
        let (c1, s1) = drain_req(&mut st, &p, "t1-boundary", prompt.clone(), 6);
        assert_eq!(c1, 0);
        for step in &s1 {
            apply_mirror(&mut mirror, step.cleared, &step.evicted, &step.inserted);
        }
        assert_eq!(
            step_store_summary(&s1),
            vec![
                (Some(0), None, vec![keys[0] as i64]),
                (Some(0), Some(keys[0] as i64), vec![keys[1] as i64]),
            ],
            "last-token block k2 is never stored"
        );
        assert_eq!(st.pool.cached(), 2);
        assert!(!st.pool.refs.contains_key(&keys[2]));
        assert!(!mirror.contains_key(&keys[2]));
        verify_pool(&st, &p, "t1-boundary-done");

        let (c2, s2) = drain_req(&mut st, &p, "t2-boundary", turn2_boundary, 0);
        assert_eq!(c2, 8, "one block fewer than main on a boundary-ending turn");
        assert_eq!(
            step_store_summary(&s2),
            vec![(Some(0), Some(keys[1] as i64), vec![keys[2] as i64])]
        );
        verify_pool(&st, &p, "t2-boundary-done");

        let out_short = vec![501, 502, 503, 504, 505];
        let turn2_short: Vec<u32> = prompt
            .iter()
            .copied()
            .chain(out_short.iter().copied())
            .chain([601, 602])
            .collect();
        let p_short = EngineParams {
            block_size: 4,
            output_prefix: out_short,
            ..Default::default()
        };
        let mut st_short = SchedulerState::new();
        let _ = drain_req(&mut st_short, &p_short, "t1-short", prompt, 5);
        let (c2_short, _) = drain_req(&mut st_short, &p_short, "t2-short", turn2_short, 0);
        assert_eq!(c2_short, 8, "one token short of boundary loses nothing");
        verify_pool(&st_short, &p_short, "t2-short-done");
    }

    #[test]
    fn concurrent_requests_keep_independent_decode_lag_and_miss_unstored_window() {
        let out = vec![601, 602, 603, 604, 605];
        let prompt_a: Vec<u32> = (10..16).collect();
        let prompt_b: Vec<u32> = (20..25).collect();
        let keys_a = Engine::block_keys(
            &prompt_a
                .iter()
                .copied()
                .chain([601, 602])
                .collect::<Vec<_>>(),
            4,
        );
        let keys_b = Engine::block_keys(
            &prompt_b
                .iter()
                .copied()
                .chain([601, 602, 603])
                .collect::<Vec<_>>(),
            4,
        );
        let p = EngineParams {
            block_size: 4,
            output_prefix: out.clone(),
            ..Default::default()
        };
        let mut st = SchedulerState::new();
        let (ra, _rxa) = req("req-a", prompt_a.clone(), 4);
        let (rb, _rxb) = req("req-b", prompt_b, 5);
        st.enqueue(ra, &p);
        st.enqueue(rb, &p);

        let s1 = st.step(&p);
        assert_eq!(
            step_store_summary(&[s1]),
            vec![
                (Some(0), None, vec![keys_a[0] as i64]),
                (Some(0), None, vec![keys_b[0] as i64]),
            ]
        );
        verify_pool(&st, &p, "pair-p1");

        let s2 = st.step(&p);
        assert!(s2.batch.is_none(), "A fills ka1 without storing it yet");
        verify_pool(&st, &p, "pair-p2");

        let s3 = st.step(&p);
        assert_eq!(
            step_store_summary(&[s3]),
            vec![(Some(0), Some(keys_a[0] as i64), vec![keys_a[1] as i64])],
            "pass 3 stores A's ka1 while B fills kb1 unstored"
        );
        verify_pool(&st, &p, "pair-p3");

        let s4 = st.step(&p);
        assert_eq!(
            step_store_summary(&[s4]),
            vec![(Some(0), Some(keys_b[0] as i64), vec![keys_b[1] as i64])],
            "pass 4 stores B's kb1 as A finishes"
        );
        verify_pool(&st, &p, "pair-p4");

        let s5 = st.step(&p);
        assert!(s5.batch.is_none() && st.is_idle());
        verify_pool(&st, &p, "pair-p5");

        let probe_window: Vec<u32> = prompt_a.iter().copied().chain([601, 602, 701]).collect();
        for prefill_first in [false, true] {
            let pw = EngineParams {
                block_size: 4,
                output_prefix: out.clone(),
                prefill_first,
                ..Default::default()
            };
            let mut stw = SchedulerState::new();
            let (ra, _rxa) = req("a", prompt_a.clone(), 4);
            stw.enqueue(ra, &pw);
            let _ = stw.step(&pw);
            if prefill_first {
                let fill = stw.step(&pw);
                assert!(fill.batch.is_none());
            }
            let (rc, _rxc) = req("c-window", probe_window.clone(), 0);
            stw.enqueue(rc, &pw);
            let admit = stw.step(&pw);
            assert_eq!(
                admit.admitted[0].cached_tokens, 4,
                "prefill_first={prefill_first}: arrival in the one-pass window misses ka1"
            );
            verify_pool(&stw, &pw, "window");
        }
    }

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

    fn test_group(kind: &str, sliding_window: u32) -> KvCacheGroup {
        KvCacheGroup {
            kind: kind.to_string(),
            sliding_window,
        }
    }

    fn step_one(p: &EngineParams, prompt: Vec<u32>, max_new: u32) -> Step {
        let mut st = SchedulerState::new();
        let (r, _rx) = req("r", prompt, max_new);
        st.enqueue(r, p);
        st.step(p)
    }

    #[test]
    fn sparse_groups_retain_both_replay_boundaries() {
        let kept = |groups: Vec<KvCacheGroup>, group_idx: u32, p_len: u32, max_new| {
            let p = EngineParams {
                block_size: 4,
                kv_cache_groups: groups,
                ..Default::default()
            };
            let prompt: Vec<u32> = (1..=p_len).collect();
            let keys = Engine::block_keys(&prompt, 4);
            let Some(batch) = step_one(&p, prompt, max_new).batch else {
                return Vec::new();
            };
            let Some(store) = stored_events(&batch)
                .into_iter()
                .find(|s| s.group_idx == Some(group_idx))
            else {
                return Vec::new();
            };
            store
                .blocks
                .iter()
                .map(|b| {
                    keys.iter()
                        .position(|&k| k as i64 == b.block_hash)
                        .expect("prompt block")
                })
                .collect::<Vec<_>>()
        };

        let w4_cases: &[(u32, u32, &[usize])] = &[
            (8, 0, &[0, 1]),
            (12, 0, &[1, 2]),
            (10, 0, &[1]),
            (4, 0, &[0]),
            (3, 0, &[]),
            (3, 1, &[]),
        ];
        let w8_cases: &[(u32, &[usize])] = &[(16, &[1, 2, 3]), (14, &[1, 2]), (8, &[0, 1])];
        for kind in ["sliding_window", "sliding_window_mla"] {
            for &(p_len, max_new, want) in w4_cases {
                assert_eq!(
                    kept(vec![test_group(kind, 4)], 0, p_len, max_new),
                    want,
                    "{kind}:4 P={p_len} max_new={max_new}"
                );
            }
            for &(p_len, want) in w8_cases {
                assert_eq!(
                    kept(vec![test_group(kind, 8)], 0, p_len, 0),
                    want,
                    "{kind}:8 P={p_len}"
                );
            }
        }
        let mamba_cases: &[(u32, u32, &[usize])] = &[
            (8, 0, &[0, 1]),
            (10, 0, &[1]),
            (4, 0, &[0]),
            (3, 0, &[]),
            (3, 1, &[]),
            (12, 0, &[1, 2]),
        ];
        for &(p_len, max_new, want) in mamba_cases {
            let groups = vec![KvCacheGroup::full_attention(), test_group("mamba", 0)];
            assert_eq!(
                kept(groups, 1, p_len, max_new),
                want,
                "mamba P={p_len} max_new={max_new}"
            );
        }
    }

    #[test]
    fn window_only_store_span_ends_at_prompts_last_full_block() {
        let cases: &[(u32, u32, &[usize], Option<usize>)] = &[
            (4, 8, &[0, 1], None),
            (4, 11, &[1], Some(8)),
            (4, 12, &[1, 2], Some(12)),
            (4, 15, &[2], Some(12)),
            (4, 16, &[2, 3], Some(16)),
            (8, 11, &[0, 1], None),
            (8, 15, &[1, 2], Some(12)),
        ];
        for &(window, p_len, want_kept, want_span) in cases {
            let p = EngineParams {
                block_size: 4,
                kv_cache_groups: vec![test_group("sliding_window", window)],
                ..Default::default()
            };
            let prompt: Vec<u32> = (1..=p_len).collect();
            let keys = Engine::block_keys(&prompt, 4);
            let want_hashes: Vec<i64> = want_kept.iter().map(|&i| keys[i] as i64).collect();
            for max_new in [0, 1] {
                let step = step_one(&p, prompt.clone(), max_new);
                let batch = step.batch.expect("window store expected");
                let stores = stored_events(&batch);
                let tag = format!("W={window} P={p_len} max_new={max_new}");
                assert_eq!(
                    (stores.len(), stores[0].parent_block_hash),
                    (1, None),
                    "{tag}"
                );
                let got_hashes: Vec<i64> = stores[0].blocks.iter().map(|b| b.block_hash).collect();
                assert_eq!(got_hashes, want_hashes, "{tag}");
                match want_span {
                    None => assert!(step.spans.is_empty(), "{tag}"),
                    Some(len) => {
                        assert_eq!(step.spans.len(), 1, "{tag}");
                        assert_eq!(
                            (
                                step.spans[0].0,
                                step.spans[0].1.len(),
                                step.spans[0].1.last().copied()
                            ),
                            (0, len, Some((p_len / 4) * 4)),
                            "{tag}"
                        );
                        assert_eq!(
                            step.spans[0].1,
                            (1..=len as u32).collect::<Vec<_>>(),
                            "{tag}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn full_attention_prefill_store_ends_at_prompts_last_full_block() {
        let p = EngineParams {
            block_size: 4,
            ..Default::default()
        };
        for p_len in [8_u32, 11, 12, 15, 16] {
            let prompt: Vec<u32> = (1..=p_len).collect();
            let keys = Engine::block_keys(&prompt, 4);
            for max_new in [0_u32, 1] {
                let step = step_one(&p, prompt.clone(), max_new);
                let batch = step.batch.expect("full_attention store expected");
                let stores = stored_events(&batch);
                let want_blocks = (p_len / 4) as usize;
                assert_eq!(
                    (
                        stores.len(),
                        step.spans.len(),
                        stores[0].parent_block_hash,
                        stores[0].blocks.len()
                    ),
                    (1, 0, None, want_blocks),
                    "P={p_len} max_new={max_new}"
                );
                for (i, &key) in keys.iter().enumerate() {
                    assert_eq!(
                        (
                            stores[0].blocks[i].block_hash,
                            stores[0].blocks[i].token_ids.as_slice()
                        ),
                        (key as i64, &prompt[i * 4..(i + 1) * 4])
                    );
                }
            }
        }
    }

    #[test]
    fn first_output_token_block_is_skipped_for_one_token_and_stored_on_first_decode_pass() {
        let p = EngineParams {
            block_size: 4,
            output_prefix: vec![801, 802],
            ..Default::default()
        };
        let prompt7: Vec<u32> = (11..=17).collect();
        let keys7 =
            Engine::block_keys(&prompt7.iter().copied().chain([801]).collect::<Vec<_>>(), 4);

        let mut st1 = SchedulerState::new();
        let (r1, _rx1) = req("one-tok", prompt7.clone(), 1);
        st1.enqueue(r1, &p);
        let s1 = st1.step(&p);
        assert_eq!(
            step_store_summary(&[s1]),
            vec![(Some(0), None, vec![keys7[0] as i64])]
        );
        assert!(st1.is_idle() && !st1.pool.refs.contains_key(&keys7[1]));
        verify_pool(&st1, &p, "first-tok-1");

        let mut st2 = SchedulerState::new();
        let (r2, _rx2) = req("two-tok", prompt7, 2);
        st2.enqueue(r2, &p);
        let p1 = st2.step(&p);
        assert_eq!(p1.inserted, vec![(keys7[0], 1)]);
        assert_eq!(
            step_store_summary(&[p1]),
            vec![(Some(0), None, vec![keys7[0] as i64])]
        );
        assert!(!st2.pool.refs.contains_key(&keys7[1]));
        verify_pool(&st2, &p, "first-tok-2-p1");

        let p2 = st2.step(&p);
        assert_eq!(p2.inserted, vec![(keys7[1], 1)]);
        let stores = stored_events(
            p2.batch
                .as_ref()
                .expect("decode pass stores first-tok block"),
        );
        assert_eq!(stores.len(), 1);
        assert_eq!(stores[0].parent_block_hash, Some(keys7[0] as i64));
        assert_eq!(stores[0].blocks[0].block_hash as u64, keys7[1]);
        assert_eq!(stores[0].blocks[0].token_ids, vec![15, 16, 17, 801]);
        assert!(st2.is_idle() && st2.pool.refs.contains_key(&keys7[1]));
        verify_pool(&st2, &p, "first-tok-2-p2");

        let prompt3: Vec<u32> = vec![21, 22, 23];
        let key3 = Engine::block_keys(&[21, 22, 23, 801], 4)[0];
        let mut st3 = SchedulerState::new();
        let (r3a, _rx3a) = req("p3-1", prompt3.clone(), 1);
        st3.enqueue(r3a, &p);
        assert!(st3.step(&p).batch.is_none() && st3.pool.cached() == 0);
        verify_pool(&st3, &p, "p3-1");

        let (r3b, _rx3b) = req("p3-2", prompt3, 2);
        st3.enqueue(r3b, &p);
        assert!(st3.step(&p).batch.is_none() && st3.pool.cached() == 0);
        let p3_decode = st3.step(&p);
        assert_eq!(
            step_store_summary(&[p3_decode]),
            vec![(Some(0), None, vec![key3 as i64])]
        );
        assert!(st3.is_idle());
        verify_pool(&st3, &p, "p3-2");
    }

    #[test]
    fn sparse_group_hits_gain_one_block_on_block_aligned_extensions_only() {
        let full = KvCacheGroup::full_attention();
        let configs = [
            ("window4", vec![test_group("sliding_window", 4)]),
            ("window8", vec![test_group("sliding_window", 8)]),
            (
                "hybrid_w4",
                vec![full.clone(), test_group("sliding_window", 4)],
            ),
            (
                "hybrid_w8",
                vec![full.clone(), test_group("sliding_window", 8)],
            ),
            ("hybrid_mamba", vec![full, test_group("mamba", 0)]),
            (
                "window4_mamba",
                vec![test_group("sliding_window", 4), test_group("mamba", 0)],
            ),
        ];
        let cached_after = |groups: &[KvCacheGroup], warm: Vec<u32>, probe: Vec<u32>| -> u32 {
            let p = EngineParams {
                block_size: 4,
                kv_cache_groups: groups.to_vec(),
                ..Default::default()
            };
            let mut st = SchedulerState::new();
            let (rw, _rxw) = req("warm", warm, 0);
            st.enqueue(rw, &p);
            while !st.is_idle() {
                st.step(&p);
            }
            let (rp, _rxp) = req("probe", probe, 1);
            st.enqueue(rp, &p);
            st.step(&p).admitted[0].cached_tokens
        };
        for (name, groups) in &configs {
            for (p_len, want_resend, want_ext) in
                [(8_u32, 4, 8), (12, 8, 12), (16, 12, 16), (10, 8, 8)]
            {
                let warm: Vec<u32> = (1..=p_len).collect();
                let ext: Vec<u32> = (1..=p_len).chain(100..105).collect();
                assert_eq!(
                    cached_after(groups, warm.clone(), warm),
                    want_resend,
                    "{name}: resend P={p_len}"
                );
                assert_eq!(
                    cached_after(groups, (1..=p_len).collect(), ext),
                    want_ext,
                    "{name}: extend P={p_len}"
                );
            }
        }
    }

    fn bs4_groups(groups: Vec<KvCacheGroup>, prefix_hit_step: Option<u32>) -> EngineParams {
        EngineParams {
            block_size: 4,
            prefix_hit_step,
            kv_cache_groups: groups,
            ..Default::default()
        }
    }

    fn hybrid_pair(kind: &str, sliding_window: u32) -> Vec<KvCacheGroup> {
        vec![
            KvCacheGroup::full_attention(),
            test_group(kind, sliding_window),
        ]
    }

    struct SyncProbe {
        p: EngineParams,
        st: SchedulerState,
        eng: Engine,
    }

    impl SyncProbe {
        fn new(p: EngineParams) -> Self {
            let (tx, _rx) = mpsc::unbounded_channel();
            let (kv_tx, _) = broadcast::channel(1);
            let (publish_tx, _publish_rx) = mpsc::unbounded_channel();
            let (deliver_tx, _deliver_rx) = mpsc::unbounded_channel();
            let eng = Engine {
                tx,
                shared: Arc::new(EngineShared::new(
                    &p,
                    String::new(),
                    kv_tx,
                    publish_tx,
                    deliver_tx,
                )),
            };
            Self {
                p,
                st: SchedulerState::new(),
                eng,
            }
        }

        fn run(&mut self, id: &str, prompt: Vec<u32>, max_new: u32) -> (u32, u32, i32, Vec<Step>) {
            let truth = self.eng.cached_tokens_for(&prompt).cached_tokens;
            let (r, _rx) = req(id, prompt, max_new);
            self.st.enqueue(r, &self.p);
            let waiting = self.st.snapshot(&self.p).num_waiting_uncached_tokens;
            let (mut admitted, mut steps) = (None, Vec::new());
            while !self.st.is_idle() {
                let step = self.st.step(&self.p);
                for a in &step.admitted {
                    if a.request_id == id {
                        assert!(
                            admitted.replace(a.cached_tokens).is_none(),
                            "{id}: duplicate admission"
                        );
                    }
                }
                apply_mirror(
                    &mut self.eng.shared.cache_mirror.write().unwrap(),
                    step.cleared,
                    &step.evicted,
                    &step.inserted,
                );
                steps.push(step);
            }
            let admitted = admitted.unwrap_or_else(|| panic!("{id}: missing admission"));
            (truth, admitted, waiting, steps)
        }

        fn check(&mut self, id: &str, prompt: Vec<u32>, max_new: u32, want: u32, ctx: &str) {
            let len = prompt.len() as u32;
            let (truth, admitted, waiting, _) = self.run(id, prompt, max_new);
            assert_eq!(truth, admitted, "{ctx}: cached_tokens_for vs admission");
            assert_eq!(waiting, (len - admitted) as i32, "{ctx}: waiting uncached");
            assert_eq!(admitted, want, "{ctx}: cached_tokens");
        }

        fn after(p: EngineParams, warms: &[u32], probe: Vec<u32>, want: u32, ctx: &str) {
            let mut s = Self::new(p);
            for (i, &len) in warms.iter().enumerate() {
                s.run(&format!("w{i}"), (1..=len).collect(), 0);
            }
            s.check("probe", probe, 1, want, ctx);
        }
    }

    #[test]
    fn sparse_lookup_mamba_block_aligned_prefix_caps_before_match() {
        let p = || bs4_groups(hybrid_pair("mamba", 0), None);
        SyncProbe::after(p(), &[13], (1..=12).collect(), 0, "mamba prefix-12");
        SyncProbe::after(p(), &[13], (1..=13).collect(), 12, "mamba resend-13");
    }

    #[tokio::test(start_paused = true)]
    async fn sparse_lookup_mamba_spawned_engine_agrees_with_admission() {
        let engine = Engine::spawn(bs4_groups(hybrid_pair("mamba", 0), None));
        let mut published = engine.subscribe_published();
        let done_cached = |mut rx: mpsc::UnboundedReceiver<GenEvent>| async move {
            while let Some(ev) = tokio::time::timeout(Duration::from_secs(60), rx.recv())
                .await
                .expect("completes")
            {
                if let GenEvent::Done { cached_tokens, .. } = ev {
                    return cached_tokens;
                }
            }
            panic!("missing Done");
        };
        let (p12, p13): (Vec<u32>, Vec<u32>) = ((1..=12).collect(), (1..=13).collect());
        let _ = done_cached(submit(&engine, "warm-13", p13.clone())).await;
        let _ = tokio::time::timeout(Duration::from_secs(60), published.next())
            .await
            .expect("warm batch");
        assert_eq!(engine.cached_tokens_for(&p12).cached_tokens, 0);
        assert_eq!(engine.cached_tokens_for(&p13).cached_tokens, 12);
        assert_eq!(done_cached(submit(&engine, "prefix-12", p12)).await, 0);
        assert_eq!(done_cached(submit(&engine, "resend-13", p13)).await, 12);
    }

    #[test]
    fn sparse_lookup_sliding_window_block_aligned_prefix_caps_before_match() {
        for kind in ["sliding_window", "sliding_window_mla"] {
            for groups in [vec![test_group(kind, 8)], hybrid_pair(kind, 8)] {
                let p = bs4_groups(groups, None);
                SyncProbe::after(p.clone(), &[17], (1..=16).collect(), 0, kind);
                SyncProbe::after(p, &[17], (1..=17).collect(), 16, kind);
            }
        }
    }

    #[test]
    fn sparse_lookup_sliding_window_falls_back_to_earlier_valid_tail() {
        for (win, a, b, cut, w_cut, w_b) in [(4, 5, 13, 12, 4, 12), (8, 13, 25, 24, 12, 24)] {
            for groups in [
                vec![test_group("sliding_window", win)],
                hybrid_pair("sliding_window", win),
            ] {
                let p = bs4_groups(groups, None);
                SyncProbe::after(p.clone(), &[a, b], (1..=cut).collect(), w_cut, "fallback");
                SyncProbe::after(p, &[a, b], (1..=b).collect(), w_b, "resend");
            }
        }
    }

    #[test]
    fn sparse_lookup_unchanged_for_unaligned_extensions_and_hit_step() {
        let (m, w) = (
            || hybrid_pair("mamba", 0),
            |n| hybrid_pair("sliding_window", n),
        );
        let s = |n: u32| (1..=n).collect::<Vec<_>>();
        let e = |n: u32, k: u32| (1..=n).chain(99..99 + k).collect::<Vec<_>>();
        let ck = |g, st, wm: &[u32], pr, want| {
            SyncProbe::after(bs4_groups(g, st), wm, pr, want, "unchanged");
        };
        ck(m(), None, &[13], s(11), 0);
        ck(m(), None, &[13], e(13, 2), 12);
        ck(m(), None, &[12], s(11), 8);
        ck(m(), None, &[12], e(12, 4), 12);
        ck(w(8), None, &[16], s(15), 12);
        ck(w(8), None, &[16], e(16, 3), 16);
        ck(m(), Some(8), &[13], s(12), 0);
        ck(m(), Some(8), &[13], s(13), 0);
        ck(m(), Some(8), &[17], s(16), 0);
        ck(m(), Some(8), &[17], s(17), 16);
        ck(w(8), Some(8), &[17], s(16), 0);
        ck(w(8), Some(8), &[17], s(17), 16);
        ck(w(4), Some(8), &[9, 17], s(16), 8);
        ck(w(4), Some(8), &[9, 17], s(17), 16);
    }

    #[test]
    fn sparse_lookup_window_of_one_retains_nothing_while_window_of_two_keeps_tail() {
        let (warm, ext): (Vec<u32>, Vec<u32>) = ((1..=12).collect(), (1..=13).collect());
        let keys: Vec<i64> = Engine::block_keys(&warm, 4)
            .into_iter()
            .map(|k| k as i64)
            .collect();
        for kind in ["sliding_window", "sliding_window_mla"] {
            for (win, want) in [(1u32, 0u32), (2, 12)] {
                let mut wo = SyncProbe::new(bs4_groups(vec![test_group(kind, win)], None));
                let (_, _, _, s_wo) = wo.run("warm", warm.clone(), 0);
                wo.check("ext", ext.clone(), 1, want, kind);
                let tail = (win == 2).then(|| (Some(0), None, keys[1..3].to_vec()));
                assert_eq!(
                    step_store_summary(&s_wo),
                    tail.into_iter().collect::<Vec<_>>()
                );

                let mut hyb = SyncProbe::new(bs4_groups(hybrid_pair(kind, win), None));
                let (_, _, _, s_hyb) = hyb.run("warm", warm.clone(), 0);
                hyb.check("ext", ext.clone(), 1, want, kind);
                let mut want_hyb = vec![(Some(0), None, keys.clone())];
                if win == 2 {
                    want_hyb.push((Some(1), None, keys[1..3].to_vec()));
                }
                assert_eq!(step_store_summary(&s_hyb), want_hyb);
            }
        }
    }

    fn drain_req(
        st: &mut SchedulerState,
        p: &EngineParams,
        id: &str,
        prompt: Vec<u32>,
        max_new: u32,
    ) -> (u32, Vec<Step>) {
        let (r, _rx) = req(id, prompt, max_new);
        st.enqueue(r, p);
        let mut cached = 0u32;
        let mut steps = Vec::new();
        while !st.is_idle() {
            let step = st.step(p);
            if let Some(admitted) = step.admitted.first() {
                cached = admitted.cached_tokens;
            }
            steps.push(step);
        }
        (cached, steps)
    }

    fn step_store_summary(steps: &[Step]) -> Vec<(Option<u32>, Option<i64>, Vec<i64>)> {
        steps
            .iter()
            .filter_map(|step| step.batch.as_ref())
            .flat_map(stored_events)
            .map(|s| {
                (
                    s.group_idx,
                    s.parent_block_hash,
                    s.blocks.iter().map(|b| b.block_hash).collect(),
                )
            })
            .collect()
    }

    #[test]
    fn sparse_group_gains_block_completed_during_earlier_decode() {
        let decode_out: Vec<u32> = (201..=209).collect();
        let p1: Vec<u32> = (1..=8).collect();
        let p2: Vec<u32> = (1..=8).chain(decode_out[..4].iter().copied()).collect();
        let p3: Vec<u32> = p2.iter().copied().chain([99]).collect();
        let full: Vec<u32> = (1..=8).chain(decode_out.iter().copied()).collect();
        let keys = Engine::block_keys(&full, 4);
        let configs: [(&str, Vec<KvCacheGroup>, u32, Vec<_>); 2] = [
            (
                "hybrid_w4",
                vec![
                    KvCacheGroup::full_attention(),
                    test_group("sliding_window", 4),
                ],
                5,
                vec![
                    (Some(0), None, vec![keys[0] as i64, keys[1] as i64]),
                    (Some(1), None, vec![keys[0] as i64, keys[1] as i64]),
                    (Some(0), Some(keys[1] as i64), vec![keys[2] as i64]),
                ],
            ),
            (
                "hybrid_mamba",
                vec![KvCacheGroup::full_attention(), test_group("mamba", 0)],
                9,
                vec![
                    (Some(0), None, vec![keys[0] as i64, keys[1] as i64]),
                    (Some(1), None, vec![keys[0] as i64, keys[1] as i64]),
                    (Some(0), Some(keys[1] as i64), vec![keys[2] as i64]),
                    (Some(0), Some(keys[2] as i64), vec![keys[3] as i64]),
                    (Some(1), Some(keys[2] as i64), vec![keys[3] as i64]),
                ],
            ),
        ];
        for (name, groups, r1_new, want_r1) in configs {
            let p = EngineParams {
                block_size: 4,
                kv_cache_groups: groups,
                output_prefix: decode_out.clone(),
                ..Default::default()
            };
            let mut st = SchedulerState::new();
            let (c1, s1) = drain_req(&mut st, &p, "r1", p1.clone(), r1_new);
            assert_eq!(c1, 0, "{name}: r1");
            assert_eq!(
                step_store_summary(&s1),
                want_r1,
                "{name}: r1 leaves b2 main-only"
            );
            let (c1b, s1b) = drain_req(&mut st, &p, "r1b", p1.clone(), r1_new);
            assert_eq!(c1b, 4, "{name}: r1b hits b0 only");
            assert!(
                step_store_summary(&s1b).is_empty(),
                "{name}: re-decoding and recomputing already-held blocks emit no stores"
            );
            let (c2, s2) = drain_req(&mut st, &p, "r2", p2.clone(), 0);
            assert_eq!(c2, 8, "{name}: r2 hits b0..b1 before gain");
            let r2_stores = step_store_summary(&s2);
            let (c3, s3) = drain_req(&mut st, &p, "r3", p3.clone(), 0);
            assert_eq!(
                (r2_stores, c3),
                (
                    vec![(Some(1), Some(keys[1] as i64), vec![keys[2] as i64])],
                    12
                ),
                "{name}: r2 emits sparse store for b2 (no main duplicate) and r3 hits 12"
            );
            assert!(s2.iter().all(|s| s.spans.is_empty()), "{name}: dense gain");
            assert!(
                s2.iter()
                    .flat_map(|s| &s.inserted)
                    .any(|&entry| entry == (keys[2], 0b11)),
                "{name}: mirror delta carries gained bit"
            );
            assert!(step_store_summary(&s3).is_empty(), "{name}: r3 emits none");
        }
    }

    #[test]
    fn hybrid_sparse_and_main_groups_delay_decode_block_and_keep_sparse_events() {
        let out = vec![201, 202, 203, 204, 205, 206];
        let prompt: Vec<u32> = (1..=6).collect();
        let all: Vec<u32> = prompt.iter().copied().chain(out.iter().copied()).collect();
        let keys = Engine::block_keys(&all, 4);
        let configs = [
            (
                "hybrid_w4",
                vec![
                    KvCacheGroup::full_attention(),
                    test_group("sliding_window", 4),
                ],
                false,
            ),
            (
                "hybrid_mamba",
                vec![KvCacheGroup::full_attention(), test_group("mamba", 0)],
                true,
            ),
        ];
        for (name, groups, mamba_on_free) in configs {
            let p = EngineParams {
                block_size: 4,
                kv_cache_groups: groups,
                output_prefix: out.clone(),
                ..Default::default()
            };
            let mut st = SchedulerState::new();
            let (r, _rx) = req("hybrid", prompt.clone(), 6);
            st.enqueue(r, &p);
            let p1 = st.step(&p);
            assert_eq!(
                step_store_summary(&[p1]),
                vec![
                    (Some(0), None, vec![keys[0] as i64]),
                    (Some(1), None, vec![keys[0] as i64]),
                ],
                "{name}: pass 1 prompt stores match main"
            );
            assert!(st.step(&p).batch.is_none(), "{name}: pass 2 delays k1");
            let p3 = st.step(&p);
            assert_eq!(
                step_store_summary(&[p3]),
                vec![(Some(0), Some(keys[0] as i64), vec![keys[1] as i64])],
                "{name}: pass 3 stores k1 in main group only"
            );
            for pass in 4..=5 {
                assert!(
                    st.step(&p).batch.is_none(),
                    "{name}: pass {pass} emits no store"
                );
            }
            let p6 = st.step(&p);
            if mamba_on_free {
                assert_eq!(
                    step_store_summary(&[p6]),
                    vec![(Some(1), Some(keys[0] as i64), vec![keys[1] as i64])],
                    "{name}: pass 6 finish caches latest computed decode block k1"
                );
            } else {
                assert!(
                    p6.batch.is_none(),
                    "{name}: pass 6 emits no store (k2 is last-token)"
                );
            }
            assert!(st.is_idle() && !st.pool.refs.contains_key(&keys[2]));
            verify_pool(&st, &p, name);
        }
    }

    #[test]
    fn mamba_caches_latest_decode_block_on_free_across_three_sequences() {
        let out: Vec<u32> = (201..=209).collect();
        let prompt: Vec<u32> = (1..=8).collect();
        let full: Vec<u32> = prompt.iter().copied().chain(out.iter().copied()).collect();
        let keys = Engine::block_keys(&full, 4);
        let ext1: Vec<u32> = (1..=8).chain(201..=204).chain([99]).collect();
        let ext2_full: Vec<u32> = full.iter().copied().chain([99]).collect();
        let ext2_mid: Vec<u32> = (1..=8).chain(201..=204).chain([88]).collect();
        let ext3: Vec<u32> = (1..=8).chain(201..=205).chain([99]).collect();
        let params = |groups: Vec<KvCacheGroup>| EngineParams {
            block_size: 4,
            kv_cache_groups: groups,
            output_prefix: out.clone(),
            ..Default::default()
        };

        let pm = params(vec![KvCacheGroup::full_attention(), test_group("mamba", 0)]);
        let mut st1 = SchedulerState::new();
        let (_, s1) = drain_req(&mut st1, &pm, "s1", prompt.clone(), 4);
        assert_eq!(
            step_store_summary(&s1),
            vec![
                (Some(0), None, vec![keys[0] as i64, keys[1] as i64]),
                (Some(1), None, vec![keys[0] as i64, keys[1] as i64]),
            ],
            "seq 1: final sampled token fills b2 without forward pass, no Mamba decode store"
        );
        assert_eq!(drain_req(&mut st1, &pm, "s1-ext", ext1.clone(), 1).0, 8);

        let mut st2 = SchedulerState::new();
        let (_, s2) = drain_req(&mut st2, &pm, "s2", prompt.clone(), 9);
        assert_eq!(
            step_store_summary(&s2),
            vec![
                (Some(0), None, vec![keys[0] as i64, keys[1] as i64]),
                (Some(1), None, vec![keys[0] as i64, keys[1] as i64]),
                (Some(0), Some(keys[1] as i64), vec![keys[2] as i64]),
                (Some(0), Some(keys[2] as i64), vec![keys[3] as i64]),
                (Some(1), Some(keys[2] as i64), vec![keys[3] as i64]),
            ],
            "seq 2: finish caches only latest decode block b3, not b2"
        );
        let finish_step = s2.last().expect("finish pass");
        assert!(finish_step.spans.is_empty(), "on-free Mamba store is dense");
        let mamba_ev = stored_events(finish_step.batch.as_ref().expect("finish batch"))
            .into_iter()
            .find(|s| s.group_idx == Some(1))
            .expect("mamba store");
        assert_eq!(mamba_ev.kv_cache_spec_kind.as_deref(), Some("mamba"));
        assert_eq!(mamba_ev.kv_cache_spec_sliding_window, None);
        assert_eq!(mamba_ev.parent_block_hash, Some(keys[2] as i64));
        assert_eq!(mamba_ev.blocks.len(), 1);
        assert_eq!(mamba_ev.blocks[0].token_ids, vec![205, 206, 207, 208]);
        assert!(finish_step.inserted.contains(&(keys[3], 0b11)));
        let mut st2_mid = SchedulerState::new();
        let _ = drain_req(&mut st2_mid, &pm, "s2-m", prompt.clone(), 9);
        assert_eq!(
            drain_req(&mut st2, &pm, "s2-full", ext2_full.clone(), 1).0,
            16
        );
        assert_eq!(
            drain_req(&mut st2_mid, &pm, "s2-mid", ext2_mid.clone(), 1).0,
            8
        );

        let mut st3 = SchedulerState::new();
        let (r3, _rx3) = req("s3", prompt.clone(), 9);
        st3.enqueue(r3, &pm);
        for _ in 0..5 {
            st3.step(&pm);
        }
        let ab = st3.abort_request("s3", &pm);
        assert_eq!(ab.sends.len(), 1);
        assert_eq!(ab.inserted, vec![(keys[2], 0b11)]);
        let ab_stores = stored_events(ab.batch.as_ref().expect("abort mamba batch"));
        assert_eq!(ab_stores.len(), 1);
        assert_eq!(ab_stores[0].group_idx, Some(1));
        assert_eq!(ab_stores[0].parent_block_hash, Some(keys[1] as i64));
        assert_eq!(ab_stores[0].blocks[0].block_hash, keys[2] as i64);
        assert_eq!(ab_stores[0].blocks[0].token_ids, vec![201, 202, 203, 204]);
        assert_eq!(drain_req(&mut st3, &pm, "s3-ext", ext3.clone(), 1).0, 12);

        let mut no_cache = pm.clone();
        no_cache.prefix_cache = false;
        let mut st_off = SchedulerState::new();
        let (_, s_off) = drain_req(&mut st_off, &no_cache, "off", prompt.clone(), 9);
        assert!(s_off.iter().all(|s| s.batch.is_none()));

        let k = |i: usize| keys[i] as i64;
        for (label, groups, w1, w2_r1, w2_full, w2_mid, w3_r1, w3_r2) in [
            (
                "full_attention",
                vec![KvCacheGroup::full_attention()],
                (
                    vec![(Some(0), None, vec![k(0), k(1)])],
                    8u32,
                    vec![(Some(0), Some(k(1)), vec![k(2)])],
                ),
                vec![
                    (Some(0), None, vec![k(0), k(1)]),
                    (Some(0), Some(k(1)), vec![k(2)]),
                    (Some(0), Some(k(2)), vec![k(3)]),
                ],
                (16u32, vec![]),
                (12u32, vec![]),
                vec![
                    (Some(0), None, vec![k(0), k(1)]),
                    (Some(0), Some(k(1)), vec![k(2)]),
                ],
                (12u32, vec![]),
            ),
            (
                "full_attention,sliding_window:4",
                vec![
                    KvCacheGroup::full_attention(),
                    test_group("sliding_window", 4),
                ],
                (
                    vec![
                        (Some(0), None, vec![k(0), k(1)]),
                        (Some(1), None, vec![k(0), k(1)]),
                    ],
                    8u32,
                    vec![
                        (Some(0), Some(k(1)), vec![k(2)]),
                        (Some(1), Some(k(1)), vec![k(2)]),
                    ],
                ),
                vec![
                    (Some(0), None, vec![k(0), k(1)]),
                    (Some(1), None, vec![k(0), k(1)]),
                    (Some(0), Some(k(1)), vec![k(2)]),
                    (Some(0), Some(k(2)), vec![k(3)]),
                ],
                (8u32, vec![(Some(1), Some(k(1)), vec![k(3)])]),
                (8u32, vec![(Some(1), Some(k(1)), vec![k(2)])]),
                vec![
                    (Some(0), None, vec![k(0), k(1)]),
                    (Some(1), None, vec![k(0), k(1)]),
                    (Some(0), Some(k(1)), vec![k(2)]),
                ],
                (8u32, vec![(Some(1), Some(k(1)), vec![k(2)])]),
            ),
        ] {
            let p = params(groups);
            let mut a1 = SchedulerState::new();
            let (_, r1s) = drain_req(&mut a1, &p, "b1", prompt.clone(), 4);
            let (c1, r2s) = drain_req(&mut a1, &p, "b1e", ext1.clone(), 1);
            assert_eq!(
                (step_store_summary(&r1s), c1, step_store_summary(&r2s)),
                w1,
                "{label} seq1"
            );

            let mut a2 = SchedulerState::new();
            let (_, r1s) = drain_req(&mut a2, &p, "b2", prompt.clone(), 9);
            assert_eq!(step_store_summary(&r1s), w2_r1, "{label} seq2 r1");
            let (cf, sfs) = drain_req(&mut a2, &p, "b2f", ext2_full.clone(), 1);
            assert_eq!((cf, step_store_summary(&sfs)), w2_full, "{label} seq2 full");
            let mut a2m = SchedulerState::new();
            let _ = drain_req(&mut a2m, &p, "b2m", prompt.clone(), 9);
            let (cm, sms) = drain_req(&mut a2m, &p, "b2me", ext2_mid.clone(), 1);
            assert_eq!((cm, step_store_summary(&sms)), w2_mid, "{label} seq2 mid");

            let mut a3 = SchedulerState::new();
            let (rq, _rx) = req("b3", prompt.clone(), 9);
            a3.enqueue(rq, &p);
            let steps: Vec<_> = (0..5).map(|_| a3.step(&p)).collect();
            assert_eq!(a3.abort("b3", &p).len(), 1, "{label} seq3 no abort batch");
            let (c3, r3s) = drain_req(&mut a3, &p, "b3e", ext3.clone(), 1);
            assert_eq!(step_store_summary(&steps), w3_r1, "{label} seq3 r1");
            assert_eq!((c3, step_store_summary(&r3s)), w3_r2, "{label} seq3 r2");
        }
    }

    #[test]
    fn mamba_free_time_store_handles_short_salted_prompt_group_order_two_mamba_and_prefill_abort() {
        let out: Vec<u32> = (201..=209).collect();
        let ps = EngineParams {
            block_size: 4,
            kv_cache_groups: vec![KvCacheGroup::full_attention(), test_group("mamba", 0)],
            output_prefix: out.clone(),
            ..Default::default()
        };
        let mut st = SchedulerState::new();
        let (r0, _rx0) = req("short", vec![1, 2], 3);
        st.enqueue_salted(r0, None, Some("s1".to_string()), &ps);
        let mut steps = Vec::new();
        while !st.is_idle() {
            steps.push(st.step(&ps));
        }
        let h0 = namespaced_blocks(&[1, 2, 201, 202], 4, Some("s1"), None).0[0];
        let fin = stored_events(steps.last().and_then(|s| s.batch.as_ref()).expect("batch"));
        let ms = fin
            .iter()
            .find(|s| s.group_idx == Some(1))
            .expect("mamba b0");
        assert_eq!(ms.parent_block_hash, None);
        assert_eq!(ms.cache_salt.as_deref(), Some("s1"));
        assert_eq!(ms.blocks[0].block_hash, h0 as i64);
        assert_eq!(ms.blocks[0].token_ids, vec![1, 2, 201, 202]);
        assert_eq!(
            ms.blocks[0].extra_keys,
            vec![common::KvBlockExtraKey {
                key: Some(common::kv_block_extra_key::Key::Text("s1".to_string()))
            }]
        );
        let ext: Vec<u32> = vec![1, 2, 201, 202, 203, 99];
        let (r_hit, _rx_h) = req("hit", ext.clone(), 0);
        st.enqueue_salted(r_hit, None, Some("s1".to_string()), &ps);
        assert_eq!(st.step(&ps).admitted[0].cached_tokens, 4);
        let (r_miss, _rx_m) = req("miss", ext, 0);
        st.enqueue_salted(r_miss, None, None, &ps);
        assert_eq!(st.step(&ps).admitted[0].cached_tokens, 0);

        let full_seq: Vec<u32> = (1..=8).chain(out.iter().copied()).collect();
        let keys = Engine::block_keys(&full_seq, 4);
        let ext_full: Vec<u32> = full_seq.iter().copied().chain([99]).collect();

        let p_first = EngineParams {
            kv_cache_groups: vec![test_group("mamba", 0), KvCacheGroup::full_attention()],
            ..ps.clone()
        };
        let mut st_f = SchedulerState::new();
        let (_, s_f) = drain_req(&mut st_f, &p_first, "m0", (1..=8).collect(), 9);
        assert_eq!(
            step_store_summary(&s_f[s_f.len() - 1..]),
            vec![
                (Some(1), Some(keys[2] as i64), vec![keys[3] as i64]),
                (Some(0), Some(keys[2] as i64), vec![keys[3] as i64]),
            ],
            "mamba at index 0 stores b3 with group_idx 0"
        );
        assert_eq!(
            drain_req(&mut st_f, &p_first, "m0-e", ext_full.clone(), 1).0,
            16
        );

        let p_two = EngineParams {
            kv_cache_groups: vec![
                KvCacheGroup::full_attention(),
                test_group("mamba", 0),
                test_group("mamba", 0),
            ],
            ..ps.clone()
        };
        let mut st_t = SchedulerState::new();
        let (_, s_t) = drain_req(&mut st_t, &p_two, "m2", (1..=8).collect(), 9);
        let fin_t = stored_events(s_t.last().unwrap().batch.as_ref().unwrap());
        let mamba_groups: Vec<_> = fin_t
            .iter()
            .filter(|s| s.kv_cache_spec_kind.as_deref() == Some("mamba"))
            .map(|s| (s.group_idx, s.parent_block_hash, s.blocks[0].block_hash))
            .collect();
        assert_eq!(
            mamba_groups,
            vec![
                (Some(1), Some(keys[2] as i64), keys[3] as i64),
                (Some(2), Some(keys[2] as i64), keys[3] as i64),
            ],
            "both mamba groups cache b3 on free"
        );
        let (_, s_t2) = drain_req(&mut st_t, &p_two, "m2-again", (1..=8).collect(), 9);
        assert!(
            step_store_summary(&s_t2).is_empty(),
            "neither mamba group emits a second store when holding b3"
        );
        assert_eq!(drain_req(&mut st_t, &p_two, "m2-e", ext_full, 1).0, 16);

        let p_chunk = EngineParams {
            max_batched_tokens: 4,
            ..ps.clone()
        };
        let unrec_chunk = unrecorded_mask(&p_chunk.kv_cache_groups);
        let pre_prompt: Vec<u32> = (1..=16).collect();
        let pre_keys = Engine::block_keys(&pre_prompt, 4);
        let pre_probe: Vec<u32> = (1..=8).chain(501..=505).collect();

        let mut st_pre = SchedulerState::new();
        let (rp, _rxp) = req("pre", pre_prompt.clone(), 5);
        st_pre.enqueue(rp, &p_chunk);
        let _ = st_pre.step(&p_chunk);
        let _ = st_pre.step(&p_chunk);
        assert_eq!(st_pre.running[0].held.len(), 2);
        assert_eq!(
            st_pre.pool.groups_of(pre_keys[1], unrec_chunk) & (1u8 << 1),
            0,
            "precondition: block 1 has no mamba bit before mid-prefill abort"
        );
        let ab_pre = st_pre.abort_request("pre", &p_chunk);
        assert_eq!(ab_pre.sends.len(), 1);
        assert!(
            ab_pre.batch.is_none() && ab_pre.inserted.is_empty(),
            "mid-prefill abort must not cache unretained prompt block 1 in mamba"
        );
        assert_eq!(
            st_pre.pool.groups_of(pre_keys[1], unrec_chunk) & (1u8 << 1),
            0
        );
        assert_eq!(
            drain_req(&mut st_pre, &p_chunk, "pre-probe", pre_probe.clone(), 0).0,
            0
        );

        let mut st_pre_drop = SchedulerState::new();
        let (rpd, rxpd) = req("pre-drop", pre_prompt, 5);
        st_pre_drop.enqueue(rpd, &p_chunk);
        let _ = st_pre_drop.step(&p_chunk);
        let _ = st_pre_drop.step(&p_chunk);
        assert_eq!(st_pre_drop.running[0].held.len(), 2);
        assert_eq!(
            st_pre_drop.pool.groups_of(pre_keys[1], unrec_chunk) & (1u8 << 1),
            0,
            "precondition: block 1 has no mamba bit before mid-prefill drop"
        );
        drop(rxpd);
        let pre_drop_step = st_pre_drop.step(&p_chunk);
        assert!(st_pre_drop.is_idle());
        assert!(
            pre_drop_step.batch.is_none() && pre_drop_step.inserted.is_empty(),
            "mid-prefill dropped receiver must not cache unretained prompt block 1 in mamba"
        );
        assert_eq!(
            drain_req(&mut st_pre_drop, &p_chunk, "pre-drop-probe", pre_probe, 0).0,
            0
        );

        let mut st_drop = SchedulerState::new();
        let (rd, rxd) = req("drop", (1..=8).collect(), 9);
        st_drop.enqueue(rd, &ps);
        for _ in 0..5 {
            st_drop.step(&ps);
        }
        drop(rxd);
        let release_step = st_drop.step(&ps);
        assert_eq!(
            step_store_summary(&[release_step]),
            vec![(Some(1), Some(keys[1] as i64), vec![keys[2] as i64])]
        );
        let ext_drop: Vec<u32> = (1..=8).chain(201..=205).chain([99]).collect();
        assert_eq!(drain_req(&mut st_drop, &ps, "drop-e", ext_drop, 1).0, 12);

        let p_mc = EngineParams {
            output_prefix: Vec::new(),
            ..ps
        };
        let mut st_mc = SchedulerState::new();
        let (mut c0, _rx_c0) = req("mc", (1..=8).collect(), 9);
        let (mut c1, _rx_c1) = req("mc", (1..=8).collect(), 9);
        (c0.choice, c1.choice) = (0, 1);
        st_mc.enqueue(c0, &p_mc);
        st_mc.enqueue(c1, &p_mc);
        for _ in 0..5 {
            st_mc.step(&p_mc);
        }
        let ab_mc = st_mc.abort_request("mc", &p_mc);
        assert_eq!(ab_mc.sends.len(), 2);
        let mc_stores = stored_events(ab_mc.batch.as_ref().expect("multi-choice batch"));
        assert_eq!(mc_stores.len(), 2);
        assert_ne!(
            mc_stores[0].blocks[0].block_hash,
            mc_stores[1].blocks[0].block_hash
        );
    }

    #[test]
    fn mamba_caches_decode_block_on_preemption_not_on_reset() {
        let out: Vec<u32> = (201..=209).collect();
        let p = EngineParams {
            block_size: 4,
            kv_capacity_tokens: 28,
            kv_cache_groups: vec![KvCacheGroup::full_attention(), test_group("mamba", 0)],
            output_prefix: out.clone(),
            ..Default::default()
        };
        let full_r1: Vec<u32> = (1..=8).chain(out.iter().copied()).collect();
        let k1 = Engine::block_keys(&full_r1, 4);
        let mut st = SchedulerState::new();
        let (r0, _rx0) = req("r0", (1001..=1006).collect(), 7);
        let (r1, _rx1) = req("r1", (1..=8).collect(), 7);
        st.enqueue(r0, &p);
        st.enqueue(r1, &p);
        for _ in 0..6 {
            st.step(&p);
        }
        assert_eq!(st.preemptions, 0);
        let p7 = st.step(&p);
        assert_eq!(st.preemptions, 1, "pass 7 preempts r1 under KV pressure");
        let p7_stores = stored_events(p7.batch.as_ref().expect("preemption batch"));
        assert!(
            p7_stores.iter().any(|s| {
                s.group_idx == Some(1)
                    && s.parent_block_hash == Some(k1[1] as i64)
                    && s.blocks.len() == 1
                    && s.blocks[0].block_hash == k1[2] as i64
            }),
            "preemption caches r1's latest decode block b2 in mamba"
        );
        assert_eq!(
            p7.snapshot.num_waiting_uncached_tokens, 2,
            "requeued r1 matches b0..b2 (12 of 14 tokens)"
        );
        let p8 = st.step(&p);
        assert!(st.is_idle(), "r1 resumes, computes 2 tail tokens, finishes");
        assert!(
            p8.batch.is_none(),
            "finish emits no duplicate mamba store for already-cached b2"
        );
        verify_pool(&st, &p, "preempt-resume");

        let mut st_rst = SchedulerState::new();
        let (rr, _rxr) = req("rst", (1..=8).collect(), 9);
        st_rst.enqueue(rr, &p);
        for _ in 0..5 {
            st_rst.step(&p);
        }
        st_rst.reset();
        let cleared = st_rst.step(&p);
        let batch = cleared.batch.expect("cleared batch");
        assert!(
            stored_events(&batch)
                .into_iter()
                .all(|s| s.group_idx != Some(1) || s.blocks[0].block_hash != k1[2] as i64),
            "reset emits no mamba on-free decode store before Cleared"
        );
        assert!(matches!(
            batch.events.first().and_then(|e| e.data.as_ref()),
            Some(common::kv_cache_event::Data::Cleared(_))
        ));
    }

    #[test]
    fn mamba_same_pass_preemption_eviction_coalesces_store_and_refreshes_waiting_uncached() {
        let p = EngineParams {
            block_size: 4,
            kv_capacity_tokens: 48,
            kv_cache_groups: vec![KvCacheGroup::full_attention(), test_group("mamba", 0)],
            ..Default::default()
        };
        let mut st = SchedulerState::new();
        let (ra, _rxa) = req("a", (101..=108).collect(), 9);
        let (rb, _rxb) = req("b", (201..=208).collect(), 9);
        let (rc, _rxc) = req("c", (301..=308).collect(), 9);
        st.enqueue(ra, &p);
        st.enqueue(rb, &p);
        st.enqueue(rc, &p);

        let mut by_engine: KeyMap<u8> = KeyMap::default();
        let mut pending: KeyMap<u8> = KeyMap::default();
        let apply_deferred =
            |batch: &common::KvEventBatch, by_engine: &mut KeyMap<u8>, pending: &mut KeyMap<u8>| {
                let mut deferred = Vec::new();
                for ev in &batch.events {
                    match &ev.data {
                        Some(common::kv_cache_event::Data::Stored(s)) if s.group_idx == Some(1) => {
                            deferred.push(s);
                        }
                        Some(common::kv_cache_event::Data::Stored(s)) if s.group_idx == Some(0) => {
                            for blk in &s.blocks {
                                let h = blk.block_hash as u64;
                                let pend = pending.remove(&h).unwrap_or(0);
                                *by_engine.entry(h).or_insert(0) |= 1u8 | pend;
                            }
                        }
                        Some(common::kv_cache_event::Data::Removed(r)) => {
                            let bit = 1u8 << r.group_idx.expect("group_idx");
                            for &h in &r.block_hashes {
                                let h = h as u64;
                                if bit == 1 {
                                    by_engine.remove(&h);
                                } else if let Some(m) = by_engine.get_mut(&h) {
                                    *m &= !bit;
                                }
                            }
                        }
                        _ => {}
                    }
                }
                for s in deferred {
                    for blk in &s.blocks {
                        let h = blk.block_hash as u64;
                        if let Some(m) = by_engine.get_mut(&h) {
                            *m |= 1u8 << 1;
                        } else {
                            *pending.entry(h).or_insert(0) |= 1u8 << 1;
                        }
                    }
                }
            };

        for _ in 0..8 {
            let step = st.step(&p);
            if let Some(batch) = &step.batch {
                apply_deferred(batch, &mut by_engine, &mut pending);
            }
        }
        let c2 = st.running[2].held[2];
        let unrec = unrecorded_mask(&p.kv_cache_groups);
        assert_eq!(st.pool.groups_of(c2, unrec), 0b01);

        let p9 = st.step(&p);
        assert_eq!(st.preemptions, 1);
        assert_eq!(st.waiting.len(), 1);
        assert!(p9.evicted.contains(&c2), "decoder b evicts c2 in pass 9");
        assert_eq!(
            p9.snapshot.num_waiting_uncached_tokens, 8,
            "waiting_uncached_tokens refreshed after same-pass eviction of c2"
        );
        assert_eq!(st.waiting_uncached_tokens(&p), 8);
        let b9 = p9.batch.as_ref().expect("pass 9 batch");
        let b9_mamba_stored: Vec<i64> = stored_events(b9)
            .into_iter()
            .filter(|s| s.group_idx == Some(1))
            .flat_map(|s| s.blocks.iter().map(|b| b.block_hash))
            .collect();
        assert!(
            !b9_mamba_stored.contains(&(c2 as i64)),
            "transient same-pass mamba Stored for evicted c2 must be coalesced"
        );
        assert_eq!(
            b9_mamba_stored.len(),
            2,
            "surviving free-time mamba stores for a3 and b3 stay in the batch"
        );
        assert!(
            !b9.events.iter().any(|ev| matches!(
                &ev.data,
                Some(common::kv_cache_event::Data::Removed(r))
                    if r.group_idx == Some(1) && r.block_hashes.contains(&(c2 as i64))
            )),
            "transient same-pass mamba Removed for evicted c2 must be coalesced"
        );
        assert!(b9.events.iter().any(|ev| matches!(
            &ev.data,
            Some(common::kv_cache_event::Data::Removed(r))
                if r.group_idx == Some(0) && r.block_hashes.contains(&(c2 as i64))
        )));
        apply_deferred(b9, &mut by_engine, &mut pending);
        assert!(pending.is_empty(), "deferred replay leaves no pending c2");

        let p10 = st.step(&p);
        assert!(st.is_idle(), "c resumes, recomputes 8 tokens, finishes");
        let b10 = p10.batch.as_ref().expect("pass 10 batch");
        apply_deferred(b10, &mut by_engine, &mut pending);
        assert!(pending.is_empty());
        assert_eq!(
            by_engine.get(&c2).copied(),
            Some(0b01),
            "recomputed c2 has no stale mamba bit after deferred replay"
        );
        assert_eq!(st.pool.groups_of(c2, unrec), 0b01);
        for &k in st.pool.refs.keys() {
            assert_eq!(
                by_engine.get(&k).copied(),
                Some(st.pool.groups_of(k, unrec)),
                "gateway view matches pool for {k:#x}"
            );
        }
        verify_pool(&st, &p, "same-pass-preempt-evict");

        let p_fa = EngineParams {
            kv_cache_groups: vec![KvCacheGroup::full_attention()],
            ..p.clone()
        };
        let mut st_fa = SchedulerState::new();
        let mut _fa_rxs = Vec::new();
        for (id, base) in [("fa-a", 101u32), ("fa-b", 201), ("fa-c", 301)] {
            let (r, rx) = req(id, (base..base + 8).collect(), 9);
            st_fa.enqueue(r, &p_fa);
            _fa_rxs.push(rx);
        }
        for _ in 0..8 {
            st_fa.step(&p_fa);
        }
        let c2_fa = st_fa.running[2].held[2];
        let p9_fa = st_fa.step(&p_fa);
        assert_eq!(st_fa.preemptions, 1);
        assert!(p9_fa.evicted.contains(&c2_fa));
        assert_eq!(
            p9_fa.snapshot.num_waiting_uncached_tokens, 8,
            "full_attention requeued uncached_tokens refreshed from 4 to 8 after eviction"
        );
        assert_eq!(st_fa.waiting_uncached_tokens(&p_fa), 8);
        let _ = st_fa.step(&p_fa);
        assert!(st_fa.is_idle());
        verify_pool(&st_fa, &p_fa, "full-attention-preempt-evict");

        for (label, cfg) in [("full_attention", &p_fa), ("hybrid_mamba", &p)] {
            let p_rst = EngineParams {
                max_batched_tokens: 13,
                ..cfg.clone()
            };
            let mut st_r = SchedulerState::new();
            let (ra, _rxa) = req("rst-a", (1..=8).collect(), 9);
            let (rb, _rxb) = req("rst-b", (101..=108).collect(), 9);
            st_r.enqueue(ra, &p_rst);
            st_r.enqueue(rb, &p_rst);
            for _ in 0..6 {
                st_r.step(&p_rst);
            }
            assert_eq!(st_r.running.len(), 2);
            assert_eq!(st_r.running[1].seq_len(), 13);
            st_r.reset();
            let cleared = st_r.step(&p_rst);
            assert_eq!(
                st_r.waiting.len(),
                1,
                "{label}: second request stays queued on reset"
            );
            assert_eq!(
                st_r.waiting_uncached_tokens(&p_rst),
                13,
                "{label}: reset refreshes requeued uncached_tokens against empty pool"
            );
            assert_eq!(
                cleared.snapshot.num_waiting_uncached_tokens, 13,
                "{label}: reset snapshot reflects refreshed uncached_tokens"
            );
        }

        let p_wait = EngineParams {
            block_size: 4,
            kv_capacity_tokens: 20,
            max_running: 1,
            ..Default::default()
        };
        let mut st_w = SchedulerState::new();
        let warm_prompt: Vec<u32> = (1..=8).collect();
        let warm_keys = Engine::block_keys(&warm_prompt, 4);
        let _ = drain_req(&mut st_w, &p_wait, "warm", warm_prompt, 0);
        let (r_run, _rx_run) = req("run", (101..=108).collect(), 6);
        st_w.enqueue(r_run, &p_wait);
        for _ in 0..4 {
            st_w.step(&p_wait);
        }
        let wait_prompt: Vec<u32> = (1..=8).chain(501..=505).collect();
        let (r_wait, _rx_wait) = req("wait", wait_prompt, 1);
        st_w.enqueue(r_wait, &p_wait);
        assert_eq!(st_w.waiting.len(), 1);
        assert!(st_w.waiting[0].resume.is_none());
        assert_eq!(st_w.waiting[0].uncached_tokens, Some(5));
        assert!(st_w.pool.refs.contains_key(&warm_keys[1]));
        let p5 = st_w.step(&p_wait);
        assert!(
            p5.evicted.contains(&warm_keys[1]) && !st_w.pool.refs.contains_key(&warm_keys[1]),
            "precondition: pass 5 evicts waiter's cached block b1"
        );
        assert_eq!(
            st_w.waiting[0].uncached_tokens,
            Some(5),
            "never-admitted waiter keeps queued uncached_tokens (5, not 9) after eviction"
        );
        assert_eq!(
            p5.snapshot.num_waiting_uncached_tokens, 5,
            "never-admitted waiter snapshot keeps arrival count (5, not 9) after eviction"
        );
    }

    #[test]
    fn mamba_refresh_runs_when_evicted_block_is_reinserted_without_mamba_bit() {
        let p = EngineParams {
            block_size: 2,
            kv_capacity_tokens: 12,
            kv_cache_groups: vec![KvCacheGroup::full_attention(), test_group("mamba", 0)],
            output_prefix: vec![9; 4],
            ..Default::default()
        };
        let shared_key = Engine::block_keys(&[3, 4, 9, 9], 2)[1];
        let unrec = unrecorded_mask(&p.kv_cache_groups);
        let mut st = SchedulerState::new();
        let (r1, _rx1) = req("r1", vec![1, 2], 3);
        let (r2, _rx2) = req("r2", vec![3, 4], 4);
        let (r3, _rx3) = req("r3", vec![3, 4, 9], 4);
        st.enqueue(r1, &p);
        st.enqueue(r2, &p);
        st.enqueue(r3, &p);
        let _ = st.step(&p);
        let _ = st.step(&p);
        let p3 = st.step(&p);
        assert_eq!(st.preemptions, 1);
        assert_eq!(st.waiting.len(), 1);
        assert!(
            p3.raw_evicted.contains(&shared_key) && p3.evicted.is_empty(),
            "precondition: shared block evicted then reinserted in pass 3"
        );
        assert_eq!(
            st.pool.groups_of(shared_key, unrec),
            0b01,
            "precondition: reinserted block holds main-attention bit only"
        );
        assert_eq!(
            st.waiting_uncached_tokens(&p),
            3,
            "requeued r3 counted as 3 after raw eviction stripped mamba bit"
        );
        assert_eq!(p3.snapshot.num_waiting_uncached_tokens, 3);
        verify_pool(&st, &p, "shared-prefix-reinsert");
    }

    #[test]
    fn l3_write_refreshes_requeued_uncached_tokens_before_snapshot() {
        let p = EngineParams {
            block_size: 2,
            kv_capacity_tokens: 4,
            global_l3_blocks: 1,
            max_batched_tokens: 2,
            reserve_full_isl: false,
            ..Default::default()
        };
        let tier: &'static Mutex<GlobalL3> = Box::leak(Box::new(Mutex::new(GlobalL3::default())));
        let mut st = SchedulerState::new();
        st.l3 = tier;
        let (r1, _rx1) = req("l3-r1", vec![1], 3);
        let (r2, _rx2) = req("l3-r2", vec![2; 4], 0);
        st.enqueue(r1, &p);
        st.enqueue(r2, &p);
        for _ in 0..2 {
            let mut step = st.step(&p);
            finish_pass(&st, &mut step, &p);
        }
        let peer_key = Engine::block_keys(&[2, 2], 2)[0];
        tier.lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(&[peer_key], p.global_l3_blocks);
        st.reset();
        let mut reset_step = st.step(&p);
        assert_eq!(st.waiting.len(), 1);
        assert_eq!(
            reset_step.snapshot.num_waiting_uncached_tokens, 2,
            "precondition: before L3 write peer block [2,2] still looks restorable"
        );
        finish_pass(&st, &mut reset_step, &p);
        assert_eq!(
            st.waiting_uncached_tokens(&p),
            4,
            "post-L3-write recount sees requeued waiter as 4"
        );
        assert_eq!(
            reset_step.snapshot.num_waiting_uncached_tokens, 4,
            "published snapshot reflects L3 eviction of [2,2]"
        );
    }

    #[test]
    fn l3_trim_without_inserts_refreshes_requeued_uncached_tokens_before_snapshot() {
        let p = EngineParams {
            block_size: 4,
            kv_capacity_tokens: 8,
            global_l3_blocks: 1,
            max_batched_tokens: 4,
            reserve_full_isl: false,
            ..Default::default()
        };
        let tier: &'static Mutex<GlobalL3> = Box::leak(Box::new(Mutex::new(GlobalL3::default())));
        let mut st = SchedulerState::new();
        st.l3 = tier;
        let (r1, _rx1) = req("l3t-r1", vec![1; 3], 6);
        let (r2, _rx2) = req("l3t-r2", vec![2; 8], 0);
        st.enqueue(r1, &p);
        st.enqueue(r2, &p);
        for _ in 0..2 {
            let mut step = st.step(&p);
            finish_pass(&st, &mut step, &p);
        }
        st.reset();
        let mut s3 = st.step(&p);
        finish_pass(&st, &mut s3, &p);
        assert_eq!(st.waiting.len(), 1);
        assert!(st.waiting[0].resume.is_some());

        let peer_old = Engine::block_keys(&[2; 4], 4)[0];
        let peer_new = Engine::block_keys(&[7; 4], 4)[0];
        {
            let mut l3 = tier.lock().unwrap_or_else(|e| e.into_inner());
            l3.insert(&[peer_old], 2);
            l3.insert(&[peer_new], 2);
            assert_eq!(l3.stats().0, 2);
        }

        L3_PREFIX_SCANS.set(0);
        let mut s4 = st.step_pass(&p, Instant::now());
        let step_pass_scans = L3_PREFIX_SCANS.get();
        assert_eq!(
            step_pass_scans, 1,
            "step_pass probes L3 only for admission check, not again for snapshot"
        );
        assert_eq!(st.waiting.len(), 1);
        assert!(st.waiting[0].resume.is_some());
        assert!(
            s4.inserted.is_empty(),
            "precondition: pass 4 inserts no blocks"
        );
        assert_eq!(
            st.waiting_uncached_tokens(&p),
            4,
            "precondition: before trim over-capacity L3 still holds [2;4]"
        );
        L3_PREFIX_SCANS.set(0);
        finish_pass(&st, &mut s4, &p);
        assert_eq!(
            L3_PREFIX_SCANS.get(),
            1,
            "finish_pass counts the requeued waiter once after the tier write"
        );
        assert_eq!(
            s4.snapshot.num_waiting_uncached_tokens, 8,
            "finish_pass trims tier and updates snapshot from 4 to 8 even with no inserts"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn l3_spawned_pass_publishes_waiting_uncached_tokens() {
        let p = EngineParams {
            block_size: 4,
            global_l3_blocks: 1024,
            max_running: 1,
            timing: TimingModel::Linear {
                prefill_tps: 100_000.0,
                decode_base_ms: 10.0,
                decode_per_req_ms: 0.0,
            },
            ..Default::default()
        };
        let engine = Engine::spawn(p);
        engine.pause();
        let (r1, mut rx1) = req("l3-live-r1", (980_001..980_009).collect(), 20);
        let (r2, _rx2) = req("l3-live-r2", (980_101..980_113).collect(), 1);
        engine.submit(r1);
        engine.submit(r2);
        engine.restart_publisher().await.expect("applied");
        engine.resume();

        let ev = tokio::time::timeout(Duration::from_secs(5), rx1.recv())
            .await
            .expect("first token")
            .expect("stream open");
        assert!(matches!(ev, GenEvent::Token { .. }));
        engine.pause();
        engine.restart_publisher().await.expect("applied");
        let snap = engine.load();
        assert_eq!(snap.num_running_reqs, 1);
        assert_eq!(snap.num_waiting_reqs, 1);
        assert_eq!(
            snap.num_waiting_uncached_tokens, 12,
            "live pass snapshot fills num_waiting_uncached_tokens through finish_pass"
        );
    }

    #[test]
    fn finish_mamba_store_without_eviction_lowers_requeued_snapshot_not_fresh_waiter() {
        let p = EngineParams {
            block_size: 4,
            kv_capacity_tokens: 28,
            max_batched_tokens: 19,
            kv_cache_groups: vec![KvCacheGroup::full_attention(), test_group("mamba", 0)],
            output_prefix: vec![9; 10],
            ..Default::default()
        };
        let mut st = SchedulerState::new();
        let (r3, _rx3) = req("r3", (101..=107).collect(), 20);
        let (r1, _rx1) = req("r1", (1..=8).chain([9]).collect(), 5);
        let wait_prompt: Vec<u32> = (1..=8).chain([9, 9, 9, 9, 77]).collect();
        let (r2, _rx2) = req("r2", wait_prompt.clone(), 0);
        st.enqueue(r3, &p);
        st.enqueue(r1, &p);
        st.enqueue(r2, &p);

        for _ in 0..4 {
            st.step(&p);
        }
        assert_eq!(st.preemptions, 1);
        assert_eq!(st.waiting.len(), 1);
        assert!(st.waiting[0].resume.is_some());
        assert_eq!(st.snapshot(&p).num_waiting_uncached_tokens, 5);

        let (r_fresh, _rx_fresh) = req("fresh", wait_prompt, 0);
        st.enqueue(r_fresh, &p);
        assert_eq!(st.waiting.len(), 2);
        assert!(st.waiting[1].resume.is_none());
        assert_eq!(st.snapshot(&p).num_waiting_uncached_tokens, 10);

        let p5 = st.step(&p);
        assert!(
            p5.raw_evicted.is_empty() && !p5.cleared,
            "precondition: pass 5 has no eviction and no clear"
        );
        let b5_stores = stored_events(p5.batch.as_ref().expect("pass 5 mamba store"));
        assert_eq!(b5_stores.len(), 1);
        assert_eq!(b5_stores[0].group_idx, Some(1));
        assert_eq!(
            p5.snapshot.num_waiting_uncached_tokens, 6,
            "requeued r2 drops from 5 to 1 after finish mamba store while fresh waiter keeps 5"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn abort_mamba_store_lowers_requeued_snapshot_not_fresh_waiter() {
        let p = EngineParams {
            block_size: 4,
            kv_capacity_tokens: 28,
            max_batched_tokens: 19,
            kv_cache_groups: vec![KvCacheGroup::full_attention(), test_group("mamba", 0)],
            output_prefix: vec![9; 10],
            timing: TimingModel::Linear {
                prefill_tps: 100_000.0,
                decode_base_ms: 10.0,
                decode_per_req_ms: 0.0,
            },
            ..Default::default()
        };
        let engine = Engine::spawn(p);
        engine.pause();
        let (r3, _rx3) = req("ab-r3", (101..=107).collect(), 200);
        let (r1, mut rx1) = req("ab-r1", (1..=8).chain([9]).collect(), 200);
        let wait_prompt: Vec<u32> = (1..=8).chain([9, 9, 9, 9, 77]).collect();
        let (r2, _rx2) = req("ab-r2", wait_prompt.clone(), 0);
        engine.submit(r3);
        engine.submit(r1);
        engine.submit(r2);
        engine.restart_publisher().await.expect("applied");
        engine.resume();

        let mut toks = 0u32;
        while toks < 4 {
            let ev = tokio::time::timeout(Duration::from_secs(5), rx1.recv())
                .await
                .expect("r1 token")
                .expect("r1 open");
            if matches!(ev, GenEvent::Token { .. }) {
                toks += 1;
            }
        }
        engine.pause();
        engine.restart_publisher().await.expect("applied");
        let before = engine.load();
        assert_eq!(before.num_preemptions, 1);
        assert_eq!(before.num_waiting_reqs, 1);
        assert_eq!(before.num_waiting_uncached_tokens, 5);

        let (r_fresh, _rx_fresh) = req("ab-fresh", wait_prompt, 0);
        engine.submit(r_fresh);
        engine.abort("ab-r1".to_string());
        loop {
            let ev = tokio::time::timeout(Duration::from_secs(5), rx1.recv())
                .await
                .expect("abort done")
                .expect("r1 open");
            if let GenEvent::Done { finish_reason, .. } = ev {
                assert_eq!(finish_reason, "abort");
                break;
            }
        }
        let after = engine.load();
        assert_eq!(after.num_waiting_reqs, 2);
        assert_eq!(
            after.num_waiting_uncached_tokens, 6,
            "abort snapshot counts requeued r2 as 1 after mamba store while fresh waiter keeps 5"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn sparse_group_gains_shorter_prefix_blocks_and_updates_mirror() {
        let p = EngineParams {
            block_size: 4,
            kv_cache_groups: vec![
                KvCacheGroup::full_attention(),
                test_group("sliding_window", 8),
            ],
            ..Default::default()
        };
        let long_p: Vec<u32> = (1..=20).collect();
        let short_p: Vec<u32> = (1..=12).collect();
        let probe_13: Vec<u32> = (1..=12).chain([99]).collect();
        let keys = Engine::block_keys(&long_p, 4);
        let engine = Engine::spawn(p);
        let mut published = engine.subscribe_published();
        let run = |id: &str, prompt: Vec<u32>| {
            let (tx, mut rx) = mpsc::unbounded_channel();
            engine.submit(NewRequest {
                request_id: id.to_string(),
                prompt_token_ids: prompt,
                max_new: 0,
                choice: 0,
                events: tx,
            });
            async move {
                while let Some(ev) = tokio::time::timeout(Duration::from_secs(60), rx.recv())
                    .await
                    .expect("completes")
                {
                    if let GenEvent::Done { cached_tokens, .. } = ev {
                        return cached_tokens;
                    }
                }
                panic!("missing Done");
            }
        };
        let _ = run("long", long_p).await;
        let _ = tokio::time::timeout(Duration::from_secs(60), published.next())
            .await
            .expect("long batch");
        assert_eq!(
            engine
                .cached_tokens_for(&(1..=21).collect::<Vec<_>>())
                .cached_tokens,
            20
        );
        assert_eq!(run("short", short_p).await, 0);
        let item = tokio::time::timeout(Duration::from_secs(60), published.next())
            .await
            .expect("short gain batch")
            .expect("open");
        let stores: Vec<_> = stored_events(&item.batch)
            .into_iter()
            .map(|s| {
                (
                    s.group_idx,
                    s.parent_block_hash,
                    s.blocks.iter().map(|b| b.block_hash).collect::<Vec<_>>(),
                )
            })
            .collect();
        assert_eq!(
            stores,
            vec![(Some(1), None, vec![keys[0] as i64, keys[1] as i64])],
            "gains only b0..b1, skipping already-held b2 and main group"
        );
        assert!(item.spans.is_empty(), "span cut at b1 is dense");
        assert_eq!(
            engine
                .cached_tokens_for(&(1..=9).collect::<Vec<_>>())
                .cached_tokens,
            8
        );
        assert_eq!(engine.cached_tokens_for(&probe_13).cached_tokens, 12);
        assert_eq!(
            run("probe", probe_13).await,
            12,
            "admission agrees with cached_tokens_for"
        );
    }

    #[test]
    fn sparse_gain_emits_no_duplicate_stores_and_evicts_every_gained_pair_once() {
        let decode_out = vec![201, 202, 203, 204];
        let run_case = |name: &str,
                        groups: Vec<KvCacheGroup>,
                        cap_tokens: u64,
                        seq: &[(&str, Vec<u32>, u32)],
                        watch: &[(u64, u32)]| {
            let p = EngineParams {
                block_size: 4,
                kv_capacity_tokens: cap_tokens,
                kv_cache_groups: groups,
                output_prefix: decode_out.clone(),
                ..Default::default()
            };
            let mut st = SchedulerState::new();
            let mut live: BTreeSet<(u64, u32)> = BTreeSet::new();
            let mut removed: HashMap<(u64, u32), usize> = HashMap::new();
            for (id, prompt, max_new) in seq {
                let (_, steps) = drain_req(&mut st, &p, id, prompt.clone(), *max_new);
                for ev in steps
                    .iter()
                    .filter_map(|s| s.batch.as_ref())
                    .flat_map(|b| &b.events)
                {
                    match &ev.data {
                        Some(common::kv_cache_event::Data::Stored(s)) => {
                            let g = s.group_idx.expect("group_idx");
                            for b in &s.blocks {
                                assert!(
                                    live.insert((b.block_hash as u64, g)),
                                    "{name} {id}: duplicate store ({:#x}, g={g})",
                                    b.block_hash
                                );
                            }
                        }
                        Some(common::kv_cache_event::Data::Removed(r)) => {
                            let g = r.group_idx.expect("group_idx");
                            for &h in &r.block_hashes {
                                assert!(
                                    live.remove(&(h as u64, g)),
                                    "{name} {id}: removed absent ({h:#x}, g={g})"
                                );
                                *removed.entry((h as u64, g)).or_default() += 1;
                            }
                        }
                        _ => {}
                    }
                }
            }
            for &pair in watch {
                assert!(
                    !live.contains(&pair) && removed.get(&pair) == Some(&1),
                    "{name}: expected gained pair {pair:?} evicted once, live={} removed={:?}",
                    live.contains(&pair),
                    removed.get(&pair)
                );
            }
        };

        let p_dec: Vec<u32> = (1..=8).chain(decode_out.iter().copied()).collect();
        let k_dec = Engine::block_keys(&p_dec, 4);
        let k_long = Engine::block_keys(&(301..=320).collect::<Vec<_>>(), 4);
        let p_mid: Vec<u32> = (601..=608).chain(701..=704).collect();
        let k_mid = Engine::block_keys(&p_mid, 4);
        run_case(
            "hybrid_w8",
            vec![
                KvCacheGroup::full_attention(),
                test_group("sliding_window", 8),
            ],
            28,
            &[
                ("d1", (1..=8).collect(), 4),
                ("d2", p_dec.clone(), 0),
                ("flush1", (1001..=1028).collect(), 0),
                ("s1", (301..=320).collect(), 0),
                ("s2", (301..=312).collect(), 0),
                ("flush2", (2001..=2028).collect(), 0),
                ("m1", (601..=608).chain(651..=658).collect(), 0),
                ("m2", p_mid, 0),
                ("flush3", (3001..=3028).collect(), 0),
            ],
            &[
                (k_dec[2], 0),
                (k_dec[2], 1),
                (k_long[0], 1),
                (k_long[1], 1),
                (k_long[2], 1),
                (k_mid[0], 1),
                (k_mid[2], 1),
            ],
        );
        let p_win: Vec<u32> = p_dec.iter().copied().chain(50..=53).collect();
        let k_win = Engine::block_keys(&p_win, 4);
        run_case(
            "window_only_w4",
            vec![test_group("sliding_window", 4)],
            20,
            &[
                ("w1", (1..=8).collect(), 4),
                ("w2", p_win, 0),
                ("flush", (4001..=4020).collect(), 0),
            ],
            &[(k_win[2], 0), (k_win[3], 0)],
        );
    }

    #[test]
    fn all_main_group_configurations_unchanged_on_recomputed_blocks() {
        let decode_out = vec![201, 202, 203, 204];
        let p1: Vec<u32> = (1..=8).collect();
        let p2: Vec<u32> = (1..=8).chain(decode_out.iter().copied()).collect();
        let p3: Vec<u32> = p2.iter().copied().chain([99, 301, 302, 303]).collect();
        let p4: Vec<u32> = p3.iter().copied().chain([401]).collect();
        let keys = Engine::block_keys(&p3, 4);
        for kind in KvCacheGroup::MAIN_KINDS {
            let p = EngineParams {
                block_size: 4,
                kv_cache_groups: vec![test_group(kind, 0)],
                output_prefix: decode_out.clone(),
                ..Default::default()
            };
            let mut st = SchedulerState::new();
            let (c1, s1) = drain_req(&mut st, &p, "r1", p1.clone(), 5);
            assert_eq!(c1, 0, "{kind}: r1");
            assert_eq!(
                step_store_summary(&s1),
                vec![
                    (Some(0), None, vec![keys[0] as i64, keys[1] as i64]),
                    (Some(0), Some(keys[1] as i64), vec![keys[2] as i64]),
                ],
                "{kind}: r1 stores"
            );
            let (c2, s2) = drain_req(&mut st, &p, "r2", p2.clone(), 0);
            assert_eq!(c2, 8, "{kind}: r2");
            assert!(step_store_summary(&s2).is_empty(), "{kind}: r2 no store");
            assert!(
                s2.iter().all(|s| s.inserted.is_empty()),
                "{kind}: r2 mirror delta empty"
            );
            let (c3, s3) = drain_req(&mut st, &p, "r3", p3.clone(), 0);
            assert_eq!(c3, 12, "{kind}: r3");
            assert_eq!(
                step_store_summary(&s3),
                vec![(Some(0), Some(keys[2] as i64), vec![keys[3] as i64])],
                "{kind}: r3 stores b3"
            );
            let (c4, s4) = drain_req(&mut st, &p, "r4", p4.clone(), 0);
            assert_eq!(c4, 16, "{kind}: r4");
            assert!(step_store_summary(&s4).is_empty(), "{kind}: r4 no store");
            assert!(
                s1.iter()
                    .chain(&s2)
                    .chain(&s3)
                    .chain(&s4)
                    .all(|s| s.spans.is_empty()),
                "{kind}: no spans"
            );
        }
    }

    #[test]
    fn sparse_lookup_all_main_group_configurations_unchanged() {
        let keys = [11u64, 22, 33];
        let two_main = || {
            vec![
                KvCacheGroup::full_attention(),
                test_group("mla_attention", 0),
            ]
        };
        for groups in [
            vec![KvCacheGroup::full_attention()],
            vec![test_group("mla_attention", 0)],
            vec![test_group("sink_full_attention", 0)],
            two_main(),
        ] {
            assert_eq!(
                match_blocks_in_groups(3, &keys, Some(12), &groups, 4, None, |_| 0b11),
                (3, false),
                "all-main groups defer last-block rule and L3 to caller"
            );
        }
        let seq: Vec<(Vec<u32>, u32, u32, u32)> = vec![
            ((1..=13).collect(), 0, 0, 0),
            ((1..=12).collect(), 1, 8, 8),
            ((1..=13).collect(), 1, 12, 8),
            ((1..=11).collect(), 1, 8, 8),
            ((1..=12).chain(50..=57).collect(), 0, 12, 8),
            ((1..=12).chain(50..=57).collect(), 1, 16, 16),
        ];
        for step in [None, Some(8)] {
            for (tag, groups) in [
                ("one_main", vec![KvCacheGroup::full_attention()]),
                ("two_main", two_main()),
            ] {
                let mut probe = SyncProbe::new(bs4_groups(groups, step));
                for (i, (p, max_new, s1, s8)) in seq.iter().enumerate() {
                    let want = if step.is_some() { *s8 } else { *s1 };
                    probe.check(&format!("r{i}"), p.clone(), *max_new, want, tag);
                }
            }
        }
        let one = base_params(4, 20, 5, 4);
        let two = EngineParams {
            kv_cache_groups: two_main(),
            ..one.clone()
        };
        for seed in 0..20u64 {
            let (t1, _) = run_prop("one_main", seed, &one, (16, 8, 300));
            let (t2, _) = run_prop("two_main", seed, &two, (16, 8, 300));
            assert_eq!(
                (t1.deliveries, t1.outcomes, t1.preemptions, t1.passes),
                (t2.deliveries, t2.outcomes, t2.preemptions, t2.passes),
                "seed={seed}"
            );
        }
    }

    #[test]
    fn sparse_store_span_and_parent_start_at_first_computed_block() {
        let p = EngineParams {
            block_size: 4,
            kv_cache_groups: vec![
                KvCacheGroup::full_attention(),
                test_group("sliding_window", 4),
            ],
            ..Default::default()
        };
        let r1: Vec<u32> = (1..=16).collect();
        let r2: Vec<u32> = (1..=8).chain(201..=208).collect();
        let r3: Vec<u32> = r2.iter().copied().chain([209]).collect();
        let k2 = Engine::block_keys(&r2, 4);
        let mut st = SchedulerState::new();
        let (_, _) = drain_req(&mut st, &p, "r1", r1, 0);
        let (c2, s2) = drain_req(&mut st, &p, "r2", r2.clone(), 0);
        assert_eq!(c2, 0);
        assert_eq!(
            step_store_summary(&s2),
            vec![
                (
                    Some(0),
                    Some(k2[1] as i64),
                    vec![k2[2] as i64, k2[3] as i64]
                ),
                (Some(1), None, vec![k2[2] as i64, k2[3] as i64]),
            ],
            "sparse store anchors at first computed block (block 0, parent None)"
        );
        assert_eq!(s2[0].spans, vec![(1, r2)], "span covers from block 0");
        let (c3, _) = drain_req(&mut st, &p, "r3", r3, 0);
        assert_eq!(c3, 16);
    }

    #[test]
    fn main_group_push_stored_splits_fresh_blocks_at_an_index_gap() {
        let p = EngineParams {
            block_size: 4,
            ..Default::default()
        };
        let prompt: Vec<u32> = (1..=12).collect();
        let keys = Engine::block_keys(&prompt, 4);
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut st = SchedulerState::new();
        for &k in &keys {
            assert!(st.pool.register(k));
        }
        st.running.push(RunningReq {
            request_id: "gap".to_string(),
            events: EventSink::Plain(tx),
            seq_keys: keys.clone(),
            seq_prompt: prompt,
            seq_key: None,
            cache_salt: None,
            namespace: None,
            prompt_tokens: 12,
            cached_tokens: 0,
            computed: 12,
            max_new: 0,
            generated: 0,
            resumed_output: 0,
            output_ids: Vec::new(),
            held: keys.clone(),
            partial: false,
            pending: Vec::new(),
            rolling_hash: 0,
            token_seed: 0,
            choice: 0,
            scheduling: Vec::new(),
        });
        let completed = vec![
            Completed {
                index: 0,
                key: keys[0],
                tokens: vec![1, 2, 3, 4],
                fresh: true,
            },
            Completed {
                index: 2,
                key: keys[2],
                tokens: vec![9, 10, 11, 12],
                fresh: true,
            },
        ];
        let (mut kv, mut spans, mut inserted) = (Vec::new(), Vec::new(), Vec::new());
        st.push_stored(&mut kv, &mut spans, &mut inserted, 0, completed, &p);
        let stores: Vec<_> = kv
            .iter()
            .filter_map(|e| match &e.data {
                Some(common::kv_cache_event::Data::Stored(s)) => Some((
                    s.parent_block_hash,
                    s.blocks.iter().map(|b| b.block_hash).collect::<Vec<_>>(),
                )),
                _ => None,
            })
            .collect();
        assert_eq!(
            stores,
            vec![
                (None, vec![keys[0] as i64]),
                (Some(keys[1] as i64), vec![keys[2] as i64]),
            ],
            "fresh blocks separated by an index gap emit two stores under their own parents"
        );
        assert!(spans.is_empty());
        assert_eq!(inserted, vec![keys[0], keys[2]]);
    }

    #[test]
    fn hybrid_chunked_sparse_store_keeps_main_parent_without_sparse_bit() {
        let p = EngineParams {
            block_size: 4,
            max_batched_tokens: 8,
            kv_cache_groups: vec![
                KvCacheGroup::full_attention(),
                test_group("sliding_window", 4),
            ],
            ..Default::default()
        };
        let prompt: Vec<u32> = (1..=16).collect();
        let keys = Engine::block_keys(&prompt, 4);
        let mut st = SchedulerState::new();
        let (_, steps) = drain_req(&mut st, &p, "chunk", prompt, 0);
        assert_eq!(steps.len(), 2);
        assert_eq!(
            step_store_summary(&steps[..1]),
            vec![(Some(0), None, vec![keys[0] as i64, keys[1] as i64])],
            "chunk 1 stores b0..b1 in main group only"
        );
        assert_eq!(
            step_store_summary(&steps[1..]),
            vec![
                (
                    Some(0),
                    Some(keys[1] as i64),
                    vec![keys[2] as i64, keys[3] as i64]
                ),
                (
                    Some(1),
                    Some(keys[1] as i64),
                    vec![keys[2] as i64, keys[3] as i64]
                ),
            ],
            "chunk 2 sparse store keeps main parent k1 even though k1 lacks group 1 bit"
        );
    }

    #[test]
    fn step_inserted_lists_only_fresh_and_gained_keys_once_each() {
        let p = EngineParams {
            block_size: 4,
            kv_cache_groups: vec![
                KvCacheGroup::full_attention(),
                test_group("sliding_window", 8),
                test_group("mamba", 0),
            ],
            ..Default::default()
        };
        let r1: Vec<u32> = (1..=24).collect();
        let r2: Vec<u32> = (1..=12).chain(301..=304).collect();
        let r3: Vec<u32> = r2.iter().copied().chain([305]).collect();
        let r4: Vec<u32> = (1..=25).collect();
        let k2 = Engine::block_keys(&r2, 4);
        let mut st = SchedulerState::new();
        let (_, _) = drain_req(&mut st, &p, "r1", r1, 0);
        let (c2, s2) = drain_req(&mut st, &p, "r2", r2, 0);
        assert_eq!(c2, 0);
        assert_eq!(
            s2[0].inserted,
            vec![(k2[3], 0b111), (k2[1], 0b011), (k2[2], 0b111)],
            "omits untouched b0 and lists fresh y3, g1-gained b1, and g1+g2-gained b2 once each"
        );
        let (c3, _) = drain_req(&mut st, &p, "r3", r3, 0);
        let (c4, _) = drain_req(&mut st, &p, "r4", r4, 0);
        assert_eq!((c3, c4), (16, 24));

        let p_two = EngineParams {
            block_size: 4,
            kv_cache_groups: vec![
                KvCacheGroup::full_attention(),
                test_group("sliding_window", 4),
            ],
            ..Default::default()
        };
        let q1_prompt: Vec<u32> = (401..=416).collect();
        let q2_prompt: Vec<u32> = (401..=408).collect();
        let kq = Engine::block_keys(&q1_prompt, 4);
        let mut st_two = SchedulerState::new();
        let (q1, _rx1) = req("q1", q1_prompt, 0);
        let (q2, _rx2) = req("q2", q2_prompt, 0);
        st_two.enqueue(q1, &p_two);
        st_two.enqueue(q2, &p_two);
        let step = st_two.step(&p_two);
        assert_eq!(
            step.inserted,
            vec![(kq[0], 0b11), (kq[1], 0b11), (kq[2], 0b11), (kq[3], 0b11),],
            "two requests in one pass deduplicate fresh + gained keys"
        );
    }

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
        let p = EngineParams {
            block_size: 4,
            kv_capacity_tokens: 32,
            max_running: 64,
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
        let order: Vec<u64> = std::iter::from_fn(|| pool.evict_lru()).collect();
        assert_eq!(order, vec![4, 3, 5, 2, 1]);
    }

    fn removed_hashes(step: &Step) -> Vec<u64> {
        step.batch
            .iter()
            .flat_map(|b| &b.events)
            .filter_map(|e| match &e.data {
                Some(common::kv_cache_event::Data::Removed(r)) => Some(&r.block_hashes),
                _ => None,
            })
            .flat_map(|hs| hs.iter().map(|&h| h as u64))
            .collect()
    }

    fn seed_idle_pair(p: &EngineParams) -> (SchedulerState, Vec<u64>, Vec<u64>) {
        let mut st = SchedulerState::new();
        let (a, b): (Vec<u32>, Vec<u32>) = ((1..=8).collect(), (100..108).collect());
        let (ak, bk) = (Engine::block_keys(&a, 4), Engine::block_keys(&b, 4));
        for (id, prompt) in [("seed-a", a), ("seed-b", b)] {
            let (r, _rx) = req(id, prompt, 0);
            st.enqueue(r, p);
            while !st.is_idle() {
                st.step(p);
            }
        }
        (st, ak, bk)
    }

    #[test]
    fn a_failed_admission_keeps_cached_prefix_in_tail_first_order() {
        let p = base_params(4, 20, 64, 4);
        let mut st = SchedulerState::new();
        let seed_prompt: Vec<u32> = (1..=12).collect();
        let keys = Engine::block_keys(&seed_prompt, 4);
        let (seed, _rx_seed) = req("seed", seed_prompt, 0);
        st.enqueue(seed, &p);
        st.step(&p);
        assert_eq!(st.pool.cached(), 3);

        let (holder, _rx_holder) = req("holder", (100..111).collect(), 3);
        let waiter_prompt: Vec<u32> = (1..=8).chain(200..212).collect();
        let (waiter, _rx_waiter) = req("waiter", waiter_prompt, 2);
        st.enqueue(holder, &p);
        st.enqueue(waiter, &p);
        let pass1 = st.step(&p);
        assert_eq!(pass1.evicted, vec![keys[2]], "holder evicts the idle tail");
        assert_eq!(st.running.len(), 1);
        assert_eq!(
            st.waiting.len(),
            1,
            "waiter with cached [k0, k1] stays queued without room"
        );

        let pass2 = st.step(&p);
        assert_eq!(
            pass2.evicted,
            vec![keys[1]],
            "pressure after refused admission evicts prefix tail k1, not head k0"
        );
        assert_eq!(removed_hashes(&pass2), vec![keys[1]]);
        assert!(st.pool.refs.contains_key(&keys[0]), "prefix head survives");

        st.step(&p);
        assert!(st.running.is_empty(), "holder finished");
        let pass4 = st.step(&p);
        assert_eq!(pass4.admitted.len(), 1);
        assert_eq!(
            pass4.admitted[0].cached_tokens, 4,
            "waiter still reuses surviving prefix head k0"
        );
        verify_pool(&st, &p, "plain refused admission");
    }

    #[test]
    fn a_failed_admission_does_not_leave_window_only_prefix_head_unreferenced() {
        let p = EngineParams {
            kv_cache_groups: vec![KvCacheGroup {
                kind: "sliding_window".into(),
                sliding_window: 4,
            }],
            ..base_params(4, 20, 64, 4)
        };
        let mut st = SchedulerState::new();
        let seed_prompt: Vec<u32> = (1..=12).collect();
        let keys = Engine::block_keys(&seed_prompt, 4);
        let (seed, _rx_seed) = req("seed", seed_prompt, 0);
        st.enqueue(seed, &p);
        st.step(&p);
        verify_pool(&st, &p, "seed");

        let (holder, _rx_holder) = req("holder", (100..111).collect(), 3);
        let waiter_prompt: Vec<u32> = (1..=8).chain(200..212).collect();
        let (waiter, _rx_waiter) = req("waiter", waiter_prompt, 2);
        st.enqueue(holder, &p);
        st.enqueue(waiter, &p);
        let pass1 = st.step(&p);
        assert_eq!(pass1.evicted, vec![keys[2]]);
        assert_eq!(
            st.waiting.len(),
            1,
            "waiter with cached [k0, k1] stays queued without room"
        );
        verify_pool(&st, &p, "after refused admission");

        let pass2 = st.step(&p);
        verify_pool(&st, &p, "after pressure eviction");

        st.step(&p);
        assert!(st.running.is_empty(), "holder finished");
        verify_pool(&st, &p, "after holder done");

        st.step(&p);
        assert_eq!(st.running.len(), 1, "waiter admitted");
        verify_pool(&st, &p, "after waiter admitted");
        assert_eq!(
            pass2.evicted,
            vec![keys[1]],
            "window-only pressure evicts k1 so k0 cannot vanish under retained k1"
        );
    }

    #[test]
    fn a_refused_admission_does_not_keep_an_old_prefix_above_newer_idle_blocks() {
        let configs = [
            ("plain", base_params(4, 24, 64, 4)),
            (
                "window_only",
                EngineParams {
                    kv_cache_groups: vec![KvCacheGroup {
                        kind: "sliding_window".into(),
                        sliding_window: 8,
                    }],
                    ..base_params(4, 24, 64, 4)
                },
            ),
        ];
        for (name, p) in configs {
            let mut st = SchedulerState::new();
            let (old, newer): (Vec<u32>, Vec<u32>) = ((1..=12).collect(), (301..=308).collect());
            let (ok, nk) = (Engine::block_keys(&old, 4), Engine::block_keys(&newer, 4));
            for (id, prompt) in [("old", old), ("newer", newer)] {
                let (r, _rx) = req(id, prompt, 0);
                st.enqueue(r, &p);
                st.step(&p);
            }
            let (holder, _rx_h) = req("holder", (100..107).collect(), 6);
            let (waiter, _rx_w) = req("waiter", (1..=8).chain(500..512).collect(), 0);
            st.enqueue(holder, &p);
            st.enqueue(waiter, &p);
            assert_eq!(st.step(&p).evicted, vec![ok[2]], "{name}: pass2");
            let pass3 = st.step(&p);
            assert_eq!(pass3.evicted, vec![ok[1]], "{name}: pass3");
            assert_eq!(removed_hashes(&pass3), vec![ok[1]], "{name}: pass3 Removed");
            for _ in 4..=6 {
                assert!(st.step(&p).evicted.is_empty(), "{name}: quiet pass");
                assert_eq!(st.waiting.len(), 1, "{name}: waiter stays queued");
            }
            let pass7 = st.step(&p);
            assert_eq!(pass7.evicted, vec![ok[0]], "{name}: pass7");
            assert_eq!(removed_hashes(&pass7), vec![ok[0]], "{name}: pass7 Removed");
            assert!(
                st.running.is_empty()
                    && st.pool.refs.contains_key(&nk[0])
                    && st.pool.refs.contains_key(&nk[1]),
                "{name}: newer blocks survive"
            );
            let pass8 = st.step(&p);
            assert_eq!(
                pass8.admitted[0].cached_tokens, 0,
                "{name}: old prefix gone"
            );
            assert!(
                pass8.evicted.starts_with(&[nk[1], nk[0]]),
                "{name}: {:?}",
                pass8.evicted
            );
            verify_pool(&st, &p, name);
        }
    }

    #[test]
    fn a_refused_admission_leaves_the_pool_identical() {
        let p = base_params(4, 20, 64, 4);
        let mut st = SchedulerState::new();
        let (seed, _rx_s) = req("seed", (1..=8).collect(), 0);
        st.enqueue(seed, &p);
        st.step(&p);
        let (holder, _rx_h) = req("holder", (100..108).collect(), 6);
        st.enqueue(holder, &p);
        st.step(&p);
        let (waiter, _rx_w) = req("waiter", (1..=8).chain(200..208).collect(), 0);
        st.enqueue(waiter, &p);
        let before = st.pool.clone();
        let pass = st.step(&p);
        assert!(pass.evicted.is_empty() && st.waiting.len() == 1);
        assert_eq!(st.pool, before, "fresh refused admission touched pool");
        verify_pool(&st, &p, "fresh refused admission");
    }

    #[test]
    fn a_refused_readmission_after_preemption_leaves_the_pool_identical() {
        let p_pre = base_params(4, 16, 64, 4);
        let mut st = SchedulerState::new();
        let r2_prompt: Vec<u32> = (1..=7).collect();
        let k0 = Engine::block_keys(&r2_prompt, 4)[0];
        let (r1, _rx_1) = req("r1", (100..107).collect(), 6);
        let (r2, _rx_2) = req("r2", r2_prompt, 6);
        st.enqueue(r1, &p_pre);
        st.enqueue(r2, &p_pre);
        st.step(&p_pre);
        st.step(&p_pre);
        assert_eq!(st.preemptions, 1);
        assert!(st.waiting[0].resume.is_some() && st.pool.tick_of.contains_key(&k0));
        let before = st.pool.clone();
        let pass = st.step(&p_pre);
        assert!(pass.evicted.is_empty() && st.waiting.len() == 1 && st.waiting[0].resume.is_some());
        assert_eq!(st.pool, before, "preempted refused admission touched pool");
        verify_pool(&st, &p_pre, "preempted refused admission");
    }

    #[test]
    fn an_admission_with_the_full_isl_gate_keeps_its_idle_prefix_and_evicts_others() {
        let p = base_params(4, 20, 64, 4);
        let (mut st, ak, bk) = seed_idle_pair(&p);
        let (holder, _rx_h) = req("holder", (200..201).collect(), 3);
        st.enqueue(holder, &p);
        assert!(st.step(&p).evicted.is_empty());
        let (admit, _rx_a) = req("admit", (1..=8).chain(300..307).collect(), 2);
        st.enqueue(admit, &p);
        let pass = st.step(&p);
        assert_eq!(
            (pass.admitted[0].cached_tokens, &pass.evicted),
            (8, &vec![bk[1], bk[0]])
        );
        assert_eq!(removed_hashes(&pass), vec![bk[1], bk[0]]);
        assert_eq!(
            (st.pool.refs.get(&ak[0]), st.pool.refs.get(&ak[1])),
            (Some(&1), Some(&1))
        );
        verify_pool(&st, &p, "full isl admission");
    }

    #[test]
    fn an_admission_without_the_full_isl_gate_keeps_its_idle_prefix_and_evicts_others() {
        let p = EngineParams {
            reserve_full_isl: false,
            ..base_params(4, 20, 5, 4)
        };
        let (mut st, ak, bk) = seed_idle_pair(&p);
        let (holder, _rx_h) = req("holder", (200..201).collect(), 3);
        st.enqueue(holder, &p);
        st.step(&p);
        let (admit, _rx_a) = req("admit", (1..=8).chain(300..312).collect(), 0);
        st.enqueue(admit, &p);
        let pass = st.step(&p);
        assert_eq!(
            (pass.admitted[0].cached_tokens, &pass.evicted),
            (8, &vec![bk[1]])
        );
        assert_eq!(removed_hashes(&pass), vec![bk[1]]);
        assert!(st.pool.refs.contains_key(&bk[0]));
        assert_eq!(
            (st.pool.refs.get(&ak[0]), st.pool.refs.get(&ak[1])),
            (Some(&1), Some(&1))
        );
        verify_pool(&st, &p, "no-full-isl admission");
    }

    #[test]
    fn an_admission_into_an_idle_engine_keeps_its_idle_prefix_and_evicts_others() {
        let p = base_params(4, 20, 64, 4);
        let (mut st, ak, bk) = seed_idle_pair(&p);
        let (admit, _rx_a) = req("admit", (1..=8).chain(300..315).collect(), 2);
        st.enqueue(admit, &p);
        let pass = st.step(&p);
        assert_eq!(
            (pass.admitted[0].cached_tokens, &pass.evicted),
            (8, &vec![bk[1], bk[0]])
        );
        assert_eq!(removed_hashes(&pass), vec![bk[1], bk[0]]);
        assert_eq!(st.pool.allocated, 6);
        assert_eq!(
            (st.pool.refs.get(&ak[0]), st.pool.refs.get(&ak[1])),
            (Some(&1), Some(&1))
        );
        verify_pool(&st, &p, "forced idle admission");
    }

    #[test]
    fn kv_pressure_evicts_lru_and_emits_removed_before_stored() {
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

    fn apply_step_cache(
        step: &Step,
        event_keys: &mut BTreeSet<u64>,
        mirror_keys: &mut BTreeSet<u64>,
    ) {
        if let Some(batch) = &step.batch {
            for ev in &batch.events {
                match &ev.data {
                    Some(common::kv_cache_event::Data::Stored(stored)) => {
                        for b in &stored.blocks {
                            event_keys.insert(b.block_hash as u64);
                        }
                    }
                    Some(common::kv_cache_event::Data::Removed(removed)) => {
                        for &h in &removed.block_hashes {
                            event_keys.remove(&(h as u64));
                        }
                    }
                    Some(common::kv_cache_event::Data::Cleared(_)) => {
                        event_keys.clear();
                    }
                    None => {}
                }
            }
        }
        if step.cleared {
            mirror_keys.clear();
        }
        for &k in &step.evicted {
            mirror_keys.remove(&k);
        }
        for &(k, _) in &step.inserted {
            mirror_keys.insert(k);
        }
    }

    fn assert_cache_views_match(
        st: &SchedulerState,
        event_keys: &BTreeSet<u64>,
        mirror_keys: &BTreeSet<u64>,
        label: &str,
    ) {
        let pool_keys: BTreeSet<u64> = st.pool.refs.keys().copied().collect();
        let group_keys: BTreeSet<u64> = st.pool.groups.keys().copied().collect();
        assert_eq!(event_keys, &pool_keys, "{label}: event stream vs pool.refs");
        assert_eq!(mirror_keys, &pool_keys, "{label}: mirror vs pool.refs");
        assert_eq!(&group_keys, &pool_keys, "{label}: pool.groups vs pool.refs");
    }

    #[test]
    fn fits_and_reserve_above_capacity_never_evict_for_a_refused_allocation() {
        let mut pool = BlockPool {
            allocated: 2,
            ..Default::default()
        };
        for h in 1..=2u64 {
            assert!(pool.register(h));
        }
        pool.unref_request(&[1, 2]);
        let mut forced_evicted = Vec::new();
        pool.force_reserve(4, 2, &mut forced_evicted);
        assert_eq!(forced_evicted, vec![2, 1]);
        assert_eq!(
            (pool.allocated, pool.referenced(), pool.free_lru.len()),
            (4, 4, 0)
        );

        let mut over = BlockPool {
            allocated: 6,
            ..Default::default()
        };
        for h in 1..=2u64 {
            assert!(over.register(h));
        }
        over.unref_request(&[1, 2]);
        assert_eq!(
            (over.allocated, over.referenced(), over.free_lru.len()),
            (6, 4, 2)
        );
        assert!(over.fits(0, 2));
        assert!(!over.fits(1, 2));
        assert!(!over.fits(2, 2));
        let mut evicted = Vec::new();
        assert!(!over.reserve(2, 2, &mut evicted));
        assert!(
            evicted.is_empty(),
            "refused reserve must not evict: {evicted:?}"
        );
        assert_eq!(over.refs.len(), 2);
        assert_eq!(over.allocated, 6);

        let mut idle = BlockPool {
            allocated: 5,
            ..Default::default()
        };
        for h in 1..=5u64 {
            assert!(idle.register(h));
        }
        idle.unref_request(&[1, 2, 3, 4, 5]);
        assert!(!idle.fits(3, 2));
        let mut evicted = Vec::new();
        assert!(!idle.reserve(3, 2, &mut evicted));
        assert!(
            evicted.is_empty(),
            "oversized reserve at idle must not evict"
        );
        assert_eq!(idle.refs.len(), 5);
        assert!(idle.fits(2, 2));
        assert!(idle.reserve(2, 2, &mut evicted));
        assert_eq!(evicted, vec![5, 4, 3, 2, 1]);
        assert_eq!(idle.allocated, 2);

        let mut partial = BlockPool {
            allocated: 6,
            ..Default::default()
        };
        for h in 1..=4u64 {
            assert!(partial.register(h));
        }
        partial.unref_request(&[1, 2, 3, 4]);
        assert_eq!((partial.allocated, partial.referenced()), (6, 2));
        assert!(!partial.fits(3, 4));
        let mut evicted = Vec::new();
        assert!(!partial.reserve(3, 4, &mut evicted));
        assert!(evicted.is_empty());
        assert_eq!(partial.refs.len(), 4);
        assert!(partial.fits(2, 4));
        assert!(partial.reserve(2, 4, &mut evicted));
        assert_eq!(evicted, vec![4, 3, 2, 1]);
        assert_eq!(partial.allocated, 4);
    }

    #[test]
    fn fits_with_prefix_counts_distinct_idle_blocks_without_mutating_pool() {
        let mut pool = BlockPool {
            allocated: 4,
            ..Default::default()
        };
        for h in 1..=4u64 {
            assert!(pool.register(h));
        }
        pool.unref_request(&[1, 2]);
        let before = pool.clone();
        assert!(pool.fits_with_prefix(0, 1, &[1, 2]));
        assert!(pool.fits_with_prefix(2, 5, &[3, 4]));
        assert!(pool.fits_with_prefix(2, 5, &[1, 1, 3]));
        assert!(!pool.fits_with_prefix(2, 5, &[1, 2]));
        for prefix in [
            &[][..],
            &[1],
            &[2, 1],
            &[1, 1, 3],
            &[3, 4],
            &[1, 2, 3, 4],
            &[9],
            &[1, 9, 2],
        ] {
            for n in 0..=6 {
                for capacity in 0..=6 {
                    let mut after = pool.clone();
                    for &k in prefix {
                        after.hit(k);
                    }
                    assert_eq!(
                        pool.fits_with_prefix(n, capacity, prefix),
                        after.fits(n, capacity),
                        "prefix={prefix:?} n={n} capacity={capacity}"
                    );
                }
            }
        }
        assert_eq!(pool, before);
    }

    #[test]
    fn oversized_request_keeps_events_mirror_and_pool_in_sync() {
        for reserve_full_isl in [true, false] {
            let p = EngineParams {
                block_size: 4,
                kv_capacity_tokens: 8,
                max_batched_tokens: 64,
                max_running: 2,
                prefix_cache: true,
                reserve_full_isl,
                ..Default::default()
            };
            let mut st = SchedulerState::new();
            let mut event_keys = BTreeSet::new();
            let mut mirror_keys = BTreeSet::new();

            let (r0, _rx0) = req("r0", (1..=8).collect(), 0);
            st.enqueue(r0, &p);
            let step0 = st.step(&p);
            apply_step_cache(&step0, &mut event_keys, &mut mirror_keys);
            assert_cache_views_match(
                &st,
                &event_keys,
                &mirror_keys,
                &format!("reserve_full_isl={reserve_full_isl} pass 0"),
            );
            assert_eq!(st.pool.refs.len(), 2);

            let (r1, _rx1) = req("r1", (100..112).collect(), 2);
            let (r2, _rx2) = req("r2", (200..204).collect(), 1);
            st.enqueue(r1, &p);
            st.enqueue(r2, &p);
            let step1 = st.step(&p);
            apply_step_cache(&step1, &mut event_keys, &mut mirror_keys);
            assert_cache_views_match(
                &st,
                &event_keys,
                &mirror_keys,
                &format!("reserve_full_isl={reserve_full_isl} pass 1"),
            );
            assert_eq!(
                step1.evicted.len(),
                2,
                "reserve_full_isl={reserve_full_isl}: forced admission reclaims and publishes r0's idle blocks"
            );
            assert_eq!(st.pool.refs.len(), 3);
            assert_eq!(st.waiting.len(), 1, "r2 waits while oversized r1 runs");

            for pass in 2..20 {
                if st.is_idle() {
                    break;
                }
                let step = st.step(&p);
                apply_step_cache(&step, &mut event_keys, &mut mirror_keys);
                assert_cache_views_match(
                    &st,
                    &event_keys,
                    &mirror_keys,
                    &format!("reserve_full_isl={reserve_full_isl} pass {pass}"),
                );
            }
            assert!(st.is_idle(), "all three requests finish");
            assert!(
                st.pool.allocated <= p.capacity_blocks(),
                "pool returns within capacity once r2 runs: {}",
                st.pool.allocated
            );
        }
    }

    #[test]
    fn consecutive_oversized_requests_reclaim_idle_blocks_without_unbounded_growth() {
        for reserve_full_isl in [true, false] {
            let p = EngineParams {
                block_size: 4,
                kv_capacity_tokens: 8,
                max_batched_tokens: 64,
                max_running: 2,
                prefix_cache: true,
                reserve_full_isl,
                ..Default::default()
            };
            let mut st = SchedulerState::new();
            let mut event_keys = BTreeSet::new();
            let mut mirror_keys = BTreeSet::new();
            for i in 0..5u32 {
                let base = (i + 1) * 100;
                let (r, _rx) = req(&format!("big-{i}"), (base..base + 12).collect(), 0);
                st.enqueue(r, &p);
                let step = st.step(&p);
                apply_step_cache(&step, &mut event_keys, &mut mirror_keys);
                assert_cache_views_match(
                    &st,
                    &event_keys,
                    &mirror_keys,
                    &format!("reserve_full_isl={reserve_full_isl} req {i}"),
                );
                assert_eq!(
                    step.evicted.len(),
                    if i == 0 { 0 } else { 3 },
                    "reserve_full_isl={reserve_full_isl} req {i}: previous idle blocks reclaimed"
                );
                assert_eq!(st.pool.refs.len(), 3);
                assert_eq!(st.pool.allocated, 3);
            }
        }
    }

    #[test]
    fn ensure_forced_reserve_reclaims_and_publishes_idle_blocks() {
        let p = EngineParams {
            block_size: 4,
            kv_capacity_tokens: 8,
            max_batched_tokens: 8,
            max_running: 2,
            prefix_cache: true,
            reserve_full_isl: false,
            ..Default::default()
        };
        let mut st = SchedulerState::new();
        let mut event_keys = BTreeSet::new();
        let mut mirror_keys = BTreeSet::new();
        let (r0, _rx0) = req("idle", (1..=4).collect(), 0);
        let (r1, _rx1) = req("growing", (100..116).collect(), 0);
        st.enqueue(r0, &p);
        st.enqueue(r1, &p);

        let step0 = st.step(&p);
        apply_step_cache(&step0, &mut event_keys, &mut mirror_keys);
        assert_cache_views_match(&st, &event_keys, &mirror_keys, "pass 0");
        let idle_key = Engine::block_keys(&(1..=4).collect::<Vec<_>>(), 4)[0];
        assert_eq!(st.running.len(), 1);
        assert_eq!(st.pool.free_lru.len(), 1);

        let step1 = st.step(&p);
        apply_step_cache(&step1, &mut event_keys, &mut mirror_keys);
        assert_cache_views_match(&st, &event_keys, &mirror_keys, "pass 1");
        assert_eq!(
            step1.evicted,
            vec![idle_key],
            "ensure's forced reserve must reclaim and publish the idle block"
        );
        assert_eq!(st.pool.allocated, 3);
        assert!(st.pool.free_lru.is_empty());
    }

    #[test]
    fn ensure_and_preemption_keep_events_mirror_and_pool_in_sync() {
        for (prefill_first, prefill_plan_ahead, reserve_full_isl) in [
            (false, false, true),
            (false, false, false),
            (true, false, true),
            (true, false, false),
            (true, true, true),
            (true, true, false),
        ] {
            let p = EngineParams {
                block_size: 4,
                kv_capacity_tokens: 16,
                max_batched_tokens: 16,
                max_running: 4,
                prefix_cache: true,
                prefill_first,
                prefill_plan_ahead,
                reserve_full_isl,
                ..Default::default()
            };
            let mut st = SchedulerState::new();
            let mut event_keys = BTreeSet::new();
            let mut mirror_keys = BTreeSet::new();
            let mut rxs = Vec::new();
            let (r0, rx0) = req("idle-seed", (1..=8).collect(), 0);
            st.enqueue(r0, &p);
            rxs.push(rx0);
            let step = st.step(&p);
            apply_step_cache(&step, &mut event_keys, &mut mirror_keys);
            assert_cache_views_match(&st, &event_keys, &mirror_keys, "seed");

            // r1 (seq_len 7 after prefill) stays in 2 blocks on the next pass while r2
            // (seq_len 8) needs a 3rd block in a 4-block pool and self-preempts in ensure.
            let (r1, rx1) = req("r1", (100..106).collect(), 12);
            let (r2, rx2) = req("r2", (200..207).collect(), 12);
            let (r3, rx3) = req("r3-oversized", (300..320).collect(), 2);
            let (r4, rx4) = req("r4-tail", (400..404).collect(), 2);
            for (r, rx) in [(r1, rx1), (r2, rx2), (r3, rx3), (r4, rx4)] {
                st.enqueue(r, &p);
                rxs.push(rx);
            }
            for pass in 0..200 {
                if st.is_idle() {
                    break;
                }
                let step = st.step(&p);
                apply_step_cache(&step, &mut event_keys, &mut mirror_keys);
                assert_cache_views_match(
                    &st,
                    &event_keys,
                    &mirror_keys,
                    &format!(
                        "prefill_first={prefill_first} reserve_full_isl={reserve_full_isl} pass={pass}"
                    ),
                );
            }
            assert!(st.is_idle());
            assert!(
                st.preemptions > 0,
                "prefill_first={prefill_first} reserve_full_isl={reserve_full_isl}: expected preemption"
            );
            drop(rxs);
        }
    }

    #[test]
    fn full_isl_reservation_admits_only_prompts_that_fit_and_blocks_head_of_line() {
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

    #[test]
    fn scheduling_events_record_admission_preemption_and_waiting_abort_in_order() {
        let tag = |kind: SchedKind| match kind {
            SchedKind::Queued => 'Q',
            SchedKind::Scheduled => 'S',
            SchedKind::Preempted => 'P',
        };
        let check = |events: &[SchedEvent], want: &str| -> Vec<Instant> {
            let got: String = events.iter().map(|e| tag(e.kind)).collect();
            assert_eq!(got, want);
            let times: Vec<_> = events.iter().map(|e| e.at).collect();
            assert!(times.windows(2).all(|w| w[0] <= w[1]));
            times
        };
        let assert_abort_empty = |aborted: Vec<(EventSink, GenEvent)>| {
            assert_eq!(aborted.len(), 1);
            let GenEvent::Done {
                finish_reason: "abort",
                scheduling,
                ..
            } = &aborted[0].1
            else {
                panic!("expected abort Done, got {:?}", aborted[0].1);
            };
            assert!(scheduling.is_empty(), "abort carried {scheduling:?}");
        };
        let run_idle = |st: &mut SchedulerState, p: &EngineParams| {
            for _ in 0..500 {
                for (tx, ev) in st.step(p).sends {
                    let _ = tx.send(ev);
                }
                if st.is_idle() {
                    return;
                }
            }
            panic!("scheduler did not drain");
        };
        let drain = |rx: &mut mpsc::UnboundedReceiver<GenEvent>| -> Vec<Vec<SchedEvent>> {
            std::iter::from_fn(|| rx.try_recv().ok())
                .map(|ev| match ev {
                    GenEvent::Token { scheduling, .. } | GenEvent::Done { scheduling, .. } => {
                        scheduling
                    }
                })
                .collect()
        };

        let p = EngineParams {
            block_size: 4,
            kv_capacity_tokens: 64,
            max_running: 64,
            ..Default::default()
        };
        let mut st = SchedulerState::new();
        let (r_norm, mut rx_norm) = req("norm", (0..24).collect(), 3);
        st.enqueue(r_norm, &p);
        run_idle(&mut st, &p);
        let norm = drain(&mut rx_norm);
        assert_eq!(norm.len(), 4);
        check(&norm[0], "QS");
        assert!(norm[1..].iter().all(Vec::is_empty));

        let (r_zero, mut rx_zero) = req("zero", (50..74).collect(), 0);
        st.enqueue(r_zero, &p);
        run_idle(&mut st, &p);
        let zero = drain(&mut rx_zero);
        assert_eq!(zero.len(), 1);
        check(&zero[0], "QS");

        let (r1, mut rx1) = req("p1", (0..24).collect(), 40);
        let (r2, mut rx2) = req("p2", (100..124).collect(), 40);
        st.enqueue(r1, &p);
        st.enqueue(r2, &p);
        run_idle(&mut st, &p);
        assert!(st.preemptions >= 1);
        let _ = drain(&mut rx1);
        let p2 = drain(&mut rx2);
        let t0 = check(&p2[0], "QS");
        let resumed: Vec<_> = p2[1..].iter().filter(|ev| !ev.is_empty()).collect();
        assert_eq!(resumed.len(), 1);
        let t1 = check(resumed[0], "PS");
        assert!(t0[1] <= t1[0]);

        let tight = EngineParams {
            block_size: 4,
            kv_capacity_tokens: 20,
            max_batched_tokens: 12,
            reserve_full_isl: false,
            prefix_cache: false,
            ..Default::default()
        };
        let mut st_pre = SchedulerState::new();
        let (f1, mut rxf1) = req("f1", (1..=8).collect(), 12);
        let (f2, mut rxf2) = req("f2", (101..=112).collect(), 2);
        st_pre.enqueue(f1, &tight);
        st_pre.enqueue(f2, &tight);
        run_idle(&mut st_pre, &tight);
        let _ = drain(&mut rxf1);
        let f2_ev = drain(&mut rxf2);
        assert_eq!(f2_ev.len(), 3);
        check(&f2_ev[0], "QSPS");
        assert!(f2_ev[1..].iter().all(Vec::is_empty));

        let (waiter, _rx_wait) = req("waiter", (1..=8).collect(), 2);
        st.enqueue(waiter, &p);
        assert_abort_empty(st.abort("waiter", &p));

        let (preempted_waiter, mut rx_pw) = req("preempted-waiter", (1..=16).collect(), 4);
        st.enqueue(preempted_waiter, &p);
        for (tx, ev) in st.step(&p).sends {
            let _ = tx.send(ev);
        }
        let pw_first = drain(&mut rx_pw);
        assert_eq!(pw_first.len(), 1);
        check(&pw_first[0], "QS");
        st.preempt_last(&p);
        assert_abort_empty(st.abort("preempted-waiter", &p));

        let chunked = EngineParams {
            max_batched_tokens: 8,
            prefix_cache: false,
            ..p.clone()
        };
        let (running_pre, mut rx_rp) = req("running-pre", (1..=24).collect(), 2);
        st.enqueue(running_pre, &chunked);
        for (tx, ev) in st.step(&chunked).sends {
            let _ = tx.send(ev);
        }
        assert!(drain(&mut rx_rp).is_empty());
        assert_abort_empty(st.abort("running-pre", &chunked));
    }

    #[tokio::test(start_paused = true)]
    async fn paused_clock_measures_modeled_prefill_interval_with_and_without_overhead() {
        tokio::time::advance(Duration::from_secs(10)).await;
        for overhead_ms in [0.0, 250.0] {
            let engine = Engine::spawn(EngineParams {
                timing: TimingModel::Linear {
                    prefill_tps: 8_000.0,
                    decode_base_ms: 10.0,
                    decode_per_req_ms: 0.0,
                },
                prefix_cache: false,
                request_overhead_ms: overhead_ms,
                ..Default::default()
            });
            let (request, mut rx) = req("paused", vec![7; 400], 2);
            engine.submit(request);
            let ev = rx.recv().await.expect("first token");
            let delivered = Instant::now();
            let GenEvent::Token { scheduling, .. } = ev else {
                panic!("expected Token, got {ev:?}");
            };
            let [q, s] = scheduling.as_slice() else {
                panic!("expected [Queued, Scheduled], got {scheduling:?}");
            };
            assert_eq!((q.kind, s.kind), (SchedKind::Queued, SchedKind::Scheduled));
            assert!(q.at <= s.at && s.at <= delivered);
            let secs = |at: Instant| at.saturating_duration_since(engine.clock()).as_secs_f64();
            let span = secs(delivered) - secs(s.at);
            assert!(
                (span - 0.050).abs() < 1e-6,
                "overhead={overhead_ms}: expected 0.050s modeled interval, got {span}"
            );
        }
    }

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

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn drops_armed_while_a_batch_is_in_flight_are_taken_unreplayable_first() {
        async fn wait_until(what: &str, reached: impl Fn() -> bool) {
            let waited = tokio::time::timeout(Duration::from_secs(5), async {
                while !reached() {
                    tokio::task::yield_now().await;
                }
            });
            assert!(waited.await.is_ok(), "not {what} in 5 s");
        }

        let engine = live();
        engine.restart_publisher().await.expect("applied");
        let mut published = engine.subscribe_published();

        engine.pause();
        let mut answers = vec![submit(&engine, "in-flight", vec![1; 64])];
        wait_until("queued", || engine.in_flight() == 1).await;

        // The pass keeps its batch for replay, which clears the notice, then needs this lock.
        let (locked_tx, locked_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel::<()>();
        let shared = Arc::clone(&engine.shared);
        let holder = std::thread::spawn(move || {
            let _held = shared.snapshot.read().expect("the snapshot");
            let _ = locked_tx.send(());
            let _ = release_rx.blocking_recv();
        });
        locked_rx.await.expect("holder acquired the snapshot lock");
        engine.resume();
        let notice = &engine.shared.faults.restart_notice;
        wait_until("kept for replay", || !notice.load(Ordering::Relaxed)).await;
        engine.fault_drop_unreplayable(1);
        engine.fault_drop(1);
        drop(release_tx);
        holder.join().expect("holder thread");

        let mut taken = Vec::new();
        for request in 1..=3 {
            if request > 1 {
                // Sent alone, so it has a pass and a batch of its own.
                answers.push(submit(&engine, "later", vec![request; 64]));
            }
            let item = tokio::time::timeout(Duration::from_secs(5), published.next())
                .await
                .expect("a published batch")
                .expect("the engine lives");
            taken.push((item.batch.sequence_number, item.dropped, item.unreplayable));
        }
        assert_eq!(
            taken,
            [(1, false, false), (2, true, true), (3, true, false)],
            "(sequence, dropped, unreplayable)"
        );
        let kept = engine.shared.kv_replay.lock().expect("the replay buffer");
        let kept: Vec<_> = kept.iter().map(|batch| batch.sequence_number).collect();
        assert_eq!(kept, [1, 3]);
    }

    #[tokio::test(start_paused = true)]
    async fn a_dropped_batch_is_counted_where_it_is_kept_for_replay() {
        const DROPS: u32 = 1_000;
        /// Read with the buffer held: equal, so whoever has read the count finds the batches there.
        fn counted_and_kept(engine: &Engine) -> (u64, usize) {
            let kept = engine.shared.kv_replay.lock().expect("the replay buffer");
            (engine.fault_status().dropped_total, kept.len())
        }

        let engine = live();
        engine.fault_drop(DROPS);
        let running = Arc::new(());
        let (still_running, watched) = (Arc::downgrade(&running), engine.clone());
        let reader = std::thread::spawn(move || {
            let mut torn = 0;
            while still_running.strong_count() > 0 {
                let (counted, kept) = counted_and_kept(&watched);
                torn += u32::from(counted != kept as u64);
                std::thread::yield_now();
            }
            torn
        });
        for request in 0..DROPS {
            let mut answer = submit(&engine, "dropped", vec![request; 64]);
            drain_to_done(&mut answer).await;
        }
        drop(running);
        let torn = reader.join().expect("reader thread");
        assert_eq!(torn, 0, "reads with a drop counted and not kept");
        assert_eq!(counted_and_kept(&engine), (1_000, 1_000));
    }

    #[test]
    fn a_batch_takes_one_drop_the_unreplayable_ones_first() {
        let (kv_tx, _) = broadcast::channel(1);
        let (publish_tx, _) = mpsc::unbounded_channel();
        let (deliver_tx, _) = mpsc::unbounded_channel();
        let shared = EngineShared::new(
            &EngineParams::default(),
            String::new(),
            kv_tx,
            publish_tx,
            deliver_tx,
        );
        *locked(&shared.faults.controls) = ControlState {
            unreplayable: Armed {
                pending: 2,
                taken: 0,
            },
            replayable: Armed {
                pending: 1,
                taken: 0,
            },
            replay: Armed {
                pending: 1,
                taken: 0,
            },
            ..ControlState::default()
        };
        let taken: Vec<_> = (0..4)
            .map(|_| {
                let (staged, _, _) = stage_kv_batch(&shared, Some(Default::default()), 8);
                let (_, dropped, unreplayable) = staged.expect("staged");
                (dropped, unreplayable)
            })
            .collect();
        let (unreplayable, replayable, sent) = ((true, true), (true, false), (false, false));
        assert_eq!(taken, [unreplayable, unreplayable, replayable, sent]);
        let left = *locked(&shared.faults.controls);
        assert_eq!(
            left.unreplayable,
            Armed {
                pending: 0,
                taken: 2
            }
        );
        assert_eq!(
            left.replayable,
            Armed {
                pending: 0,
                taken: 1
            }
        );
        assert_eq!(
            left.replay,
            Armed {
                pending: 1,
                taken: 0
            },
            "a replay request's own"
        );
    }

    #[tokio::test]
    async fn replay_stream_marks_batches_replayed_and_live_stream_does_not() {
        let engine = live();
        let mut live_stream = engine.subscribe_kv(0);
        let _rx1 = submit(&engine, "a", vec![1; 64]);
        let first_live = next_batch(&mut live_stream, Duration::from_secs(5))
            .await
            .expect("live batch");
        assert!(
            !first_live.replayed,
            "live batches must have replayed=false"
        );

        let mut replay_stream = engine.subscribe_kv(0);
        let replayed = next_batch(&mut replay_stream, Duration::from_secs(5))
            .await
            .expect("replayed batch");
        assert_eq!(replayed.sequence_number, first_live.sequence_number);
        assert!(
            replayed.replayed,
            "replay stream batches must have replayed=true"
        );

        let _rx2 = submit(&engine, "b", vec![2; 64]);
        let after_replay = next_batch(&mut replay_stream, Duration::from_secs(5))
            .await
            .expect("live batch after replay");
        assert_eq!(after_replay.sequence_number, first_live.sequence_number + 1);
        assert!(
            !after_replay.replayed,
            "live batches after replay must have replayed=false"
        );
    }

    #[tokio::test]
    async fn a_restart_notice_is_stamped_at_its_send_and_carries_no_replay_mark() {
        let engine = live();
        engine.restart_publisher().await.expect("applied");
        let asked_at = unix_seconds();
        let mut stream = engine.subscribe_kv(0);
        let notice = next_batch(&mut stream, Duration::from_secs(5))
            .await
            .expect("the restart notice");
        assert_eq!(notice.sequence_number, 0);
        assert!(notice.timestamp >= asked_at, "stamped at the subscription");
        assert!(!notice.replayed, "a notice is no stored batch");
    }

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

    #[tokio::test]
    async fn a_lost_batch_still_releases_the_first_of_a_pair() {
        let engine = live();
        let mut live_stream = engine.subscribe_kv(0);
        let mut published = engine.subscribe_published();
        engine.fault_swap(1);
        let _rx1 = submit(&engine, "a", vec![1; 64]);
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
        let _rx2 = submit(&engine, "b", vec![2; 64]);
        let mut resumed = engine.subscribe_kv(first.sequence_number);
        let next = next_batch(&mut resumed, Duration::from_secs(5))
            .await
            .expect("the next batch");
        assert_eq!(next.sequence_number, 2);
        assert_eq!(engine.fault_status().stream_cuts, 1);
        drop(resumed);
        engine.fault_cut_streams();
        assert_eq!(engine.fault_status().stream_cuts, 1);
    }

    #[tokio::test]
    async fn fail_hook_answers_the_next_n_requests_then_clears() {
        let engine = live();
        assert_eq!(engine.inject(), None, "nothing armed");
        engine
            .fault_fail(Some(RequestFault {
                status: 503,
                stall: Duration::ZERO,
                after_tokens: None,
                finish_error: false,
                error: None,
                scope: FaultScope::Requests(2),
            }))
            .expect("armed");
        let injected = Injected {
            status: 503,
            stall: Duration::ZERO,
            after_tokens: None,
            finish_error: false,
            error: None,
        };
        assert_eq!(engine.inject(), Some(injected.clone()));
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
    async fn fail_hook_refuses_and_normalizes_as_the_admin_api_does() {
        let engine = live();
        let fault = RequestFault {
            status: 503,
            stall: Duration::ZERO,
            after_tokens: None,
            finish_error: false,
            error: None,
            scope: FaultScope::Requests(1),
        };
        engine.fault_fail(Some(fault.clone())).expect("armed");
        for bad in [
            RequestFault {
                scope: FaultScope::Requests(0),
                ..fault.clone()
            },
            RequestFault {
                status: 200,
                ..fault.clone()
            },
            RequestFault {
                status: 0,
                after_tokens: Some(2),
                ..fault.clone()
            },
            RequestFault {
                error: Some(ErrorCause {
                    code: String::new(),
                    message: "empty".into(),
                    retryable: false,
                }),
                ..fault.clone()
            },
            RequestFault {
                status: 0,
                error: Some(ErrorCause {
                    code: "validation_error".into(),
                    message: "no status".into(),
                    retryable: false,
                }),
                ..fault.clone()
            },
        ] {
            let refused = engine.fault_fail(Some(bad.clone())).expect_err("refused");
            assert_eq!(refused.kind(), io::ErrorKind::InvalidInput, "{bad:?}");
            assert_eq!(
                engine.fault_status().fail,
                Some(fault.clone()),
                "still armed"
            );
        }

        let cause = ErrorCause {
            code: "engine_paused".into(),
            message: "paused".into(),
            retryable: true,
        };
        for (status, after_tokens, cut_after, error) in [
            (0, None, 0, None),
            (500, None, 0, Some(cause.clone())),
            (0, Some(3), 3, Some(cause)),
        ] {
            let finish = RequestFault {
                status,
                after_tokens,
                finish_error: true,
                error: error.clone(),
                ..fault.clone()
            };
            engine.fault_fail(Some(finish)).expect("armed");
            let injected = engine.inject().expect("armed");
            assert_eq!(injected.after_tokens, Some(cut_after));
            assert!(injected.finish_error);
            assert_eq!(injected.error, error);
        }
    }

    #[tokio::test]
    async fn a_fail_hook_that_would_do_nothing_clears_the_armed_fault() {
        let engine = live();
        let fault = RequestFault {
            status: 503,
            stall: Duration::ZERO,
            after_tokens: None,
            finish_error: false,
            error: None,
            scope: FaultScope::Open,
        };
        for scope in [
            FaultScope::Open,
            FaultScope::Requests(0),
            FaultScope::Requests(3),
            FaultScope::Until(Instant::now() + Duration::from_secs(60)),
        ] {
            engine.fault_fail(Some(fault.clone())).expect("armed");
            assert_eq!(engine.fault_status().fail, Some(fault.clone()));
            let no_op = RequestFault {
                status: 0,
                scope,
                ..fault.clone()
            };
            engine.fault_fail(Some(no_op)).expect("cleared");
            assert_eq!(engine.fault_status().fail, None, "{scope:?}");
            assert_eq!(engine.inject(), None, "{scope:?}");
        }

        let stall = Duration::from_nanos(1);
        let stalls = RequestFault {
            status: 0,
            stall,
            ..fault
        };
        engine.fault_fail(Some(stalls)).expect("armed");
        assert_eq!(engine.inject().expect("armed").stall, stall);
    }

    #[tokio::test]
    async fn load_fail_hook_refuses_what_is_no_error_status_and_keeps_the_armed_one() {
        let engine = live();
        engine.fault_load_fail(503).expect("armed");
        for bad in [1, 200, 399, 600] {
            let refused = engine.fault_load_fail(bad).expect_err("refused");
            assert_eq!(refused.kind(), io::ErrorKind::InvalidInput, "{bad}");
            assert_eq!(engine.fault_status().load_fail_status, 503, "{bad}");
        }
        assert_eq!(engine.load_refused(), Some(503));
        engine.fault_load_fail(0).expect("cleared");
        assert_eq!(engine.load_refused(), None);
    }

    #[tokio::test]
    async fn spawn_named_assigns_fresh_and_sibling_groups() {
        assert_eq!(owner("grpc:8000:r0"), "grpc:8000");
        assert_eq!(owner("grpc:8000:r12"), "grpc:8000");
        assert_eq!(owner("grpc:8000:r"), "grpc:8000:r");
        assert_eq!(owner("grpc:restart-stopped"), "grpc:restart-stopped");
        assert_eq!(owner("grpc:8000"), "grpc:8000");

        let group_of = |e: &Engine| locked(e.controls()).group;
        let dp = "grpc:eng-sibling-dp";
        let old =
            [0, 1].map(|r| Engine::spawn_named(Default::default(), format!("{dp}:r{r}"), false));
        Engine::register_group(&old);
        let old_g = group_of(&old[0]);
        for e in &old {
            e.retire_from_oracle();
        }
        let r0 = Engine::spawn_named(Default::default(), format!("{dp}:r0"), true);
        let r1 = Engine::spawn_named(Default::default(), format!("{dp}:r1"), true);
        let r2 = Engine::spawn_named(Default::default(), format!("{dp}:r2"), true);
        let g = group_of(&r0);
        assert!(g > old_g && group_of(&r1) == g && group_of(&r2) == g);

        let r0_rep = Engine::spawn_named(Default::default(), format!("{dp}:r0"), true);
        assert!(group_of(&r0_rep) > g);
        let single = Engine::spawn_named(Default::default(), dp.into(), true);
        assert!(group_of(&single) > group_of(&r0_rep));
        let dp_again = Engine::spawn_named(Default::default(), format!("{dp}:r0"), true);
        assert!(group_of(&dp_again) > group_of(&single));

        let drain = "grpc:eng-drain-retired-dp";
        let d0 = Engine::spawn_named(Default::default(), format!("{drain}:r0"), true);
        let d_rep = Engine::spawn_named(Default::default(), format!("{drain}:r0"), true);
        let d_rep_g = group_of(&d_rep);
        assert!(d_rep_g > group_of(&d0));
        d_rep.retire_from_oracle();
        let d1 = Engine::spawn_named(Default::default(), format!("{drain}:r1"), true);
        assert!(group_of(&d1) > d_rep_g);

        let http_w = "http:eng-standalone-atomic";
        let h1 = Engine::spawn_named(Default::default(), http_w.into(), true);
        let h2 = Engine::spawn_named(Default::default(), http_w.into(), true);
        assert!(group_of(&h2) > group_of(&h1));

        for e in [r0, r1, r2, r0_rep, single, dp_again, d0, d1, h1, h2] {
            e.retire_from_oracle();
        }
    }

    #[tokio::test]
    async fn fail_hook_timed_scope_elapses_and_cuts_count_apart() {
        let engine = live();
        engine
            .fault_fail(Some(RequestFault {
                status: 500,
                stall: Duration::from_millis(5),
                after_tokens: Some(3),
                finish_error: false,
                error: None,
                scope: FaultScope::Until(Instant::now() + Duration::from_millis(100)),
            }))
            .expect("armed");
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
        engine
            .fault_fail(Some(RequestFault {
                status: 429,
                stall: Duration::ZERO,
                after_tokens: None,
                finish_error: false,
                error: None,
                scope: FaultScope::Open,
            }))
            .expect("armed");
        assert!(engine.inject().is_some());
        assert!(engine.inject().is_some());
        engine.fault_fail(None).expect("armed");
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
        let silence = engine
            .output_silence()
            .expect("the request is still in flight");
        assert!(
            silence + Duration::from_millis(150) <= dispatched.elapsed(),
            "a pass ran: {silence:?}"
        );
    }

    #[tokio::test]
    async fn a_load_lag_reports_the_counts_of_that_long_ago() {
        let lag = Duration::from_millis(100);
        let engine = live();
        engine.fault_load_lag_ms(100);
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

    #[tokio::test]
    async fn a_load_freeze_holds_the_report_while_the_engine_serves() {
        let engine = live();
        let (request, mut rx) = req("a", vec![3; 32], 40);
        engine.submit(request);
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
        let mut rx = submit(&engine, "short", vec![3; 16]);
        first_token_after(&mut rx).await;
        drain(&mut rx).await;
        engine.fault_cold_shape_ms(4_000);
        assert_eq!(engine.fault_status().cold_shape_ms, 4_000);
        let mut rx = submit(&engine, "short-again", vec![3; 16]);
        assert!(
            first_token_after(&mut rx).await < Duration::from_secs(4),
            "a shape run before the hook was set runs at once"
        );
        drain(&mut rx).await;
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
        let waited = submitted.elapsed();
        assert!(
            (Duration::from_millis(400)..Duration::from_secs(4)).contains(&waited),
            "the first token came {waited:?} after the submit"
        );
        drain(&mut rx).await;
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

    type GenRx = mpsc::UnboundedReceiver<GenEvent>;

    fn linear_engine(prefill_tps: f64, decode_base_ms: f64) -> Engine {
        Engine::spawn(EngineParams {
            timing: TimingModel::Linear {
                prefill_tps,
                decode_base_ms,
                decode_per_req_ms: 0.0,
            },
            ..Default::default()
        })
    }

    async fn recv_event(rx: &mut GenRx) -> GenEvent {
        tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await
            .expect("event within deadline")
            .expect("stream open")
    }

    async fn drain_to_done(rx: &mut GenRx) -> (u32, &'static str) {
        let mut tokens = 0u32;
        loop {
            match recv_event(rx).await {
                GenEvent::Token { .. } => tokens += 1,
                GenEvent::Done { finish_reason, .. } => return (tokens, finish_reason),
            }
        }
    }

    fn has_admitted(id: &str) -> bool {
        records_since(0, usize::MAX)
            .iter()
            .any(|r| r.request_id == id)
    }

    fn submit_with(engine: &Engine, id: &str, prompt: Vec<u32>, max_new: u32) -> GenRx {
        let (request, rx) = req(id, prompt, max_new);
        engine.submit(request);
        rx
    }

    async fn fence(engine: &Engine) {
        let n = engine.fault_status().restarts;
        engine.restart_publisher().await.expect("restart applied");
        assert!(engine.fault_status().restarts > n);
    }

    async fn sleep_ms(ms: u64) {
        tokio::time::sleep(Duration::from_millis(ms)).await;
    }

    async fn warm_idle(
        decode_ms: f64,
        id: &str,
        prompt: Vec<u32>,
        max_new: u32,
    ) -> (Engine, LoadSnapshot) {
        let engine = linear_engine(1600.0, decode_ms);
        let mut rx = submit_with(&engine, id, prompt, max_new);
        assert_eq!(drain_to_done(&mut rx).await, (max_new, "length"));
        sleep_ms(7).await;
        let snap = engine.load();
        assert!(
            snap.gen_throughput > 0.0 && (snap.num_running_reqs, snap.num_waiting_reqs) == (0, 0)
        );
        (engine, snap)
    }

    fn assert_same_gen_tp(before: f64, after: f64) {
        assert_eq!(after.to_bits(), before.to_bits(), "{before} -> {after}");
    }

    async fn expect_token_at(rx: &mut GenRx, since: Instant, at_ms: u64) {
        let ev = recv_event(rx).await;
        assert!(matches!(ev, GenEvent::Token { .. }), "got {ev:?}");
        assert_eq!(since.elapsed(), Duration::from_millis(at_ms));
    }

    async fn expect_done_at(rx: &mut GenRx, since: Instant, tokens: u32, at_ms: u64) {
        assert_eq!(drain_to_done(rx).await, (tokens, "length"));
        assert_eq!(since.elapsed(), Duration::from_millis(at_ms));
    }

    async fn expect_abort(rx: &mut GenRx, prompt: u32) {
        let ev = recv_event(rx).await;
        let ok = matches!(
            ev,
            GenEvent::Done { finish_reason: "abort", prompt_tokens, completion_tokens: 0, cached_tokens: 0, ref scheduling }
                if prompt_tokens == prompt && scheduling.is_empty()
        );
        assert!(ok, "expected abort without admission, got {ev:?}");
    }

    async fn no_batch(kv: &mut KvEventStream, ms: u64) {
        assert!(next_batch(kv, Duration::from_millis(ms)).await.is_none());
    }

    #[tokio::test(start_paused = true)]
    async fn cold_shape_hold_abort_during_hold_still_computes_held_pass() {
        let engine = linear_engine(1000.0, 13.0);
        let mut kv = engine.subscribe_kv(0);
        engine.fault_cold_shape_ms(130);
        let t0 = Instant::now();
        let mut rx = submit_with(&engine, "cold-pin-aborted", vec![5; 64], 3);
        sleep_ms(45).await;
        engine.abort("cold-pin-aborted".to_string());

        let (_, finish_reason) = drain_to_done(&mut rx).await;
        assert_eq!(finish_reason, "abort");
        assert_eq!(t0.elapsed(), Duration::from_millis(194));
        assert!(has_admitted("cold-pin-aborted"));
        let batch = next_batch(&mut kv, Duration::from_secs(5))
            .await
            .expect("prompt blocks stored");
        assert_eq!(batch.sequence_number, 1);
        let stored_blocks: usize = batch
            .events
            .iter()
            .filter_map(|e| match &e.data {
                Some(common::kv_cache_event::Data::Stored(s)) => Some(s.blocks.len()),
                _ => None,
            })
            .sum();
        assert_eq!((stored_blocks, engine.cache_len()), (4, 4));
        sleep_ms(9).await;
        let snap = engine.load();
        assert_eq!(
            (
                snap.num_running_reqs,
                snap.num_waiting_reqs,
                snap.num_used_tokens
            ),
            (0, 0, 0)
        );
        assert_eq!(engine.in_flight(), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn cold_shape_hold_arrival_during_hold_waits_for_next_pass() {
        async fn run_pair(second_delay_ms: u64) -> (Duration, Duration) {
            let engine = linear_engine(1000.0, 19.0);
            engine.fault_cold_shape_ms(120);
            let t0 = Instant::now();
            let mut rx1 = submit_with(&engine, "cold-pin-first", vec![30; 48], 2);
            if second_delay_ms > 0 {
                sleep_ms(second_delay_ms).await;
            }
            let mut rx2 = submit_with(&engine, "cold-pin-second", vec![31; 48], 3);
            assert!(matches!(recv_event(&mut rx1).await, GenEvent::Token { .. }));
            let first_at = t0.elapsed();
            assert!(matches!(recv_event(&mut rx2).await, GenEvent::Token { .. }));
            let second_at = t0.elapsed();
            assert_eq!(drain_to_done(&mut rx1).await, (1, "length"));
            assert_eq!(drain_to_done(&mut rx2).await, (2, "length"));
            (first_at, second_at)
        }

        let control = run_pair(0).await;
        let during_hold = run_pair(37).await;
        assert_eq!(
            control,
            (Duration::from_millis(216), Duration::from_millis(216))
        );
        assert_eq!(
            during_hold,
            (Duration::from_millis(168), Duration::from_millis(235))
        );
        assert!(during_hold.1 > control.1);
    }

    #[tokio::test(start_paused = true)]
    async fn cold_shape_hold_pause_during_hold_takes_effect_after_held_pass() {
        let engine = linear_engine(1000.0, 16.0);
        engine.fault_cold_shape_ms(125);
        let t0 = Instant::now();
        let mut rx = submit_with(&engine, "cold-pin-paused", vec![51; 32], 2);
        sleep_ms(43).await;
        engine.pause();

        expect_token_at(&mut rx, t0, 157).await;
        sleep_ms(310).await;
        assert!(
            rx.try_recv().is_err(),
            "pause holds the next pass after the held pass"
        );
        let resumed = Instant::now();
        engine.resume();
        expect_done_at(&mut rx, resumed, 1, 16).await;
    }

    #[test]
    fn pass_schedule_advances_deadlines_bounds_lag_and_restarts() {
        let t0 = Instant::now();
        let (ms, us, ns) = (
            Duration::from_millis,
            Duration::from_micros,
            Duration::from_nanos,
        );

        let mut s = PassSchedule::default();
        s.arm(t0);
        assert_eq!(s.next(t0, ms(10)), PassWait::SleepUntil(t0 + ms(10)));
        assert_eq!(
            s.next(t0 + ms(10), ms(6)),
            PassWait::SleepUntil(t0 + ms(16))
        );
        assert_eq!(
            s.next(t0 + ms(16), ms(6)),
            PassWait::SleepUntil(t0 + ms(22))
        );

        let mut s = PassSchedule::default();
        s.arm(t0);
        assert_eq!(
            s.next(t0 + ms(2), ms(10)),
            PassWait::SleepUntil(t0 + ms(10))
        );
        s.arm(t0 + ms(12));
        assert_eq!(
            s.next(t0 + ms(12), ms(6)),
            PassWait::SleepUntil(t0 + ms(16))
        );
        s.arm(t0 + ms(21) + us(999));
        assert_eq!(
            s.next(t0 + ms(21) + us(999), ms(6)),
            PassWait::SleepUntil(t0 + ms(22))
        );

        let mut s = PassSchedule::default();
        s.arm(t0);
        assert_eq!(s.next(t0 + ms(6), ms(6)), PassWait::Yield);
        assert_eq!(s.next(t0 + ms(7), ms(6)), PassWait::SleepUntil(t0 + ms(12)));
        s = PassSchedule::default();
        s.arm(t0);
        assert_eq!(s.next(t0 + ms(12), ms(6)), PassWait::Yield);
        assert_eq!(
            s.next(t0 + ms(12), ms(10)),
            PassWait::SleepUntil(t0 + ms(16))
        );
        s = PassSchedule::default();
        s.arm(t0);
        let over = t0 + ms(12) + ns(1);
        assert_eq!(s.next(over, ms(6)), PassWait::Yield);
        assert_eq!(s.next(over, ms(6)), PassWait::SleepUntil(over + ms(6)));

        let mut s = PassSchedule::default();
        s.arm(t0);
        assert_eq!(s.next(t0, ms(10)), PassWait::SleepUntil(t0 + ms(10)));
        let at_arm_cap = t0 + ms(10) + MAX_SCHEDULE_LAG;
        s.arm(at_arm_cap);
        assert_eq!(
            s.next(at_arm_cap, ms(600)),
            PassWait::SleepUntil(t0 + ms(610))
        );
        let mut s = PassSchedule::default();
        s.arm(t0);
        assert_eq!(s.next(t0, ms(10)), PassWait::SleepUntil(t0 + ms(10)));
        let past_arm_cap = at_arm_cap + ns(1);
        s.arm(past_arm_cap);
        assert_eq!(
            s.next(past_arm_cap, ms(600)),
            PassWait::SleepUntil(past_arm_cap + ms(600))
        );

        let at_cap = t0 + ms(200) + MAX_SCHEDULE_LAG;
        let over_cap = at_cap + ns(1);
        let mut s = PassSchedule::default();
        s.arm(t0);
        assert_eq!(s.next(at_cap, ms(200)), PassWait::Yield);
        assert_eq!(s.next(at_cap, ms(200)), PassWait::SleepUntil(t0 + ms(400)));
        let mut s = PassSchedule::default();
        s.arm(t0);
        assert_eq!(s.next(over_cap, ms(200)), PassWait::Yield);
        assert_eq!(
            s.next(over_cap, ms(6)),
            PassWait::SleepUntil(over_cap + ms(6))
        );
        let mut s = PassSchedule::default();
        s.arm(t0);
        assert_eq!(s.next(t0, ms(200)), PassWait::SleepUntil(t0 + ms(200)));
        s.arm(over_cap);
        assert_eq!(
            s.next(over_cap, ms(2_000)),
            PassWait::SleepUntil(over_cap + ms(2_000))
        );

        let mut s = PassSchedule::default();
        s.arm(t0);
        assert_eq!(s.next(t0, ms(10)), PassWait::SleepUntil(t0 + ms(10)));
        s.reset();
        let after = t0 + Duration::from_secs(5);
        assert_eq!(s.next(after, ms(6)), PassWait::SleepUntil(after + ms(6)));
        s.reset();
        s.arm(after);
        assert_eq!(
            s.next(after + ms(1), ms(6)),
            PassWait::SleepUntil(after + ms(6))
        );

        let zero_decode = EngineParams {
            timing: TimingModel::Linear {
                prefill_tps: 1600.0,
                decode_base_ms: 0.0,
                decode_per_req_ms: 0.0,
            },
            ..Default::default()
        };
        let mut state = SchedulerState::new();
        let (request, _rx) = req("floor", vec![1; 16], 3);
        state.enqueue(request, &zero_decode);
        let _ = state.step(&zero_decode);
        let floored = state.step(&zero_decode).duration;
        assert_eq!(floored, ms(1), "zero-cost decode pass keeps its 1 ms floor");
        let mut s = PassSchedule::default();
        s.arm(t0);
        assert_eq!(s.next(t0, floored), PassWait::SleepUntil(t0 + ms(1)));
        // Delivery longer than the 1 ms pass still yields rather than re-sleeping a full 1 ms.
        s.arm(t0 + us(2200));
        assert_eq!(s.next(t0 + us(2500), floored), PassWait::Yield);
        let reset_at = t0 + us(4100);
        s.arm(t0 + us(3800));
        assert_eq!(s.next(reset_at, floored), PassWait::Yield);
        s.arm(reset_at);
        assert_eq!(
            s.next(reset_at, floored),
            PassWait::SleepUntil(reset_at + ms(1))
        );

        let mut tp = SchedulerState::new();
        let end1 = Instant::now();
        assert_eq!(tp.record_prefill_sample(end1, 1_000.0), 1_000.0);
        assert_eq!(tp.prefill_at(), Some(end1));
        let end2 = end1 + PREFILL_RATE_TTL;
        let averaged = tp.record_prefill_sample(end2, 2_000.0);
        assert!((averaged - ewma(1_000.0, 2_000.0, 0.3)).abs() < 1e-6);
        assert_eq!(tp.prefill_at(), Some(end2));
        let end3 = end2 + PREFILL_RATE_TTL + ns(1);
        assert_eq!(tp.record_prefill_sample(end3, 3_000.0), 3_000.0);
        assert_eq!(tp.prefill_at(), Some(end3));
    }

    #[tokio::test(start_paused = true)]
    async fn run_loop_paces_by_deadline_under_late_wakes_and_caps_stall_catchup() {
        async fn tok(rx: &mut mpsc::UnboundedReceiver<GenEvent>) {
            assert!(matches!(rx.recv().await, Some(GenEvent::Token { .. })));
        }
        async fn done(rx: &mut mpsc::UnboundedReceiver<GenEvent>) {
            assert!(matches!(rx.recv().await, Some(GenEvent::Done { .. })));
        }
        let ms = Duration::from_millis;
        let engine = Engine::spawn(EngineParams {
            timing: TimingModel::Linear {
                prefill_tps: 1600.0,
                decode_base_ms: 10.0,
                decode_per_req_ms: 0.0,
            },
            ..Default::default()
        });

        let t0 = tokio::time::Instant::now();
        let (request, mut rx) = req("pace", vec![1; 16], 5);
        engine.submit(request);
        tokio::task::yield_now().await;
        for (step_ms, want_ms) in [(13, 13), (12, 25), (11, 36)] {
            tokio::time::advance(ms(step_ms)).await;
            tok(&mut rx).await;
            assert_eq!(t0.elapsed(), ms(want_ms));
        }
        tok(&mut rx).await;
        assert_eq!(
            t0.elapsed(),
            ms(40),
            "pass 4 lands on its modelled deadline instead of drifting to 46 ms"
        );
        tok(&mut rx).await;
        done(&mut rx).await;
        assert_eq!(t0.elapsed(), ms(50));

        tokio::task::yield_now().await;
        let t1 = tokio::time::Instant::now();
        let (first, mut rx_a) = req("single-a", vec![2; 16], 1);
        let (second, mut rx_b) = req("single-b", vec![3; 16], 1);
        engine.submit(first);
        tokio::task::yield_now().await;
        engine.submit(second);
        tokio::time::advance(ms(13)).await;
        tok(&mut rx_a).await;
        done(&mut rx_a).await;
        tok(&mut rx_b).await;
        done(&mut rx_b).await;
        assert_eq!(
            t1.elapsed(),
            ms(20),
            "a request already queued in rx stays in the same busy period"
        );

        tokio::task::yield_now().await;
        let t2 = tokio::time::Instant::now();
        let (stalled, mut rx_s) = req("stall", vec![4; 16], 6);
        engine.submit(stalled);
        tok(&mut rx_s).await;
        assert_eq!(t2.elapsed(), ms(10));
        tokio::time::advance(ms(20)).await;
        tok(&mut rx_s).await;
        assert!(
            rx_s.try_recv().is_err(),
            "late pass 3 yielded to the runtime before delivering token 3"
        );
        tok(&mut rx_s).await;
        assert_eq!(t2.elapsed(), ms(30));
        tok(&mut rx_s).await;
        assert_eq!(t2.elapsed(), ms(40));
        tokio::time::advance(ms(500)).await;
        tok(&mut rx_s).await;
        assert_eq!(t2.elapsed(), ms(540));
        tok(&mut rx_s).await;
        done(&mut rx_s).await;
        assert_eq!(
            t2.elapsed(),
            ms(550),
            "after a 500 ms stall, pass 6 waits a full 10 ms with no burst"
        );

        tokio::task::yield_now().await;
        let t3 = tokio::time::Instant::now();
        let (short, mut rx_short) = req("short-done", vec![5; 16], 1);
        let (long, mut rx_long) = req("long-queued", vec![6; 960], 1);
        engine.submit(short);
        tokio::task::yield_now().await;
        engine.submit(long);
        tokio::time::advance(ms(510)).await;
        tok(&mut rx_short).await;
        done(&mut rx_short).await;
        tok(&mut rx_long).await;
        done(&mut rx_long).await;
        assert_eq!(
            t3.elapsed(),
            ms(1_110),
            "600 ms prefill waits its full duration instead of inheriting 500 ms of wake lateness"
        );

        tokio::task::yield_now().await;
        let t4 = tokio::time::Instant::now();
        let (dec, mut rx_dec) = req("mid-dec", vec![7; 16], 3);
        let (big, mut rx_big) = req("mid-big", vec![8; 3_200], 1);
        engine.submit(dec);
        tok(&mut rx_dec).await;
        assert_eq!(t4.elapsed(), ms(10));
        engine.submit(big);
        tokio::time::advance(ms(2_010)).await;
        tok(&mut rx_dec).await;
        assert_eq!(t4.elapsed(), ms(2_020));
        tok(&mut rx_dec).await;
        done(&mut rx_dec).await;
        tok(&mut rx_big).await;
        done(&mut rx_big).await;
        assert_eq!(
            t4.elapsed(),
            ms(4_030),
            "2000 ms prefill + 10 ms decode starts fresh after the 2 s stall"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn run_loop_restarts_schedule_after_idle_pause_and_cold_shape_hold() {
        async fn tok(rx: &mut mpsc::UnboundedReceiver<GenEvent>) {
            assert!(matches!(rx.recv().await, Some(GenEvent::Token { .. })));
        }
        async fn done(rx: &mut mpsc::UnboundedReceiver<GenEvent>) {
            assert!(matches!(rx.recv().await, Some(GenEvent::Done { .. })));
        }
        let ms = Duration::from_millis;
        let engine = Engine::spawn(EngineParams {
            timing: TimingModel::Linear {
                prefill_tps: 1600.0,
                decode_base_ms: 10.0,
                decode_per_req_ms: 0.0,
            },
            ..Default::default()
        });

        let before_submit = Instant::now();
        let (warmup, mut rx) = req("idle-a", vec![1; 16], 2);
        engine.submit(warmup);
        tokio::task::yield_now().await;
        assert_eq!(
            engine.load().prefill_throughput,
            None,
            "prefill sample is not published before pass completion"
        );
        tok(&mut rx).await;
        assert_eq!(
            engine.load().prefill_throughput,
            Some(1600.0),
            "prefill sample is published on the prefill pass's own snapshot"
        );
        let prefill_at = engine
            .shared
            .snapshot
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .prefill_at
            .expect("prefill sample stamped on completion");
        assert!(
            prefill_at >= before_submit && prefill_at <= Instant::now(),
            "prefill_at is stamped at real pass completion, never in the future"
        );
        tok(&mut rx).await;
        done(&mut rx).await;
        tokio::task::yield_now().await;
        tokio::time::advance(ms(5)).await;
        let t_idle = tokio::time::Instant::now();
        let (after_idle, mut rx) = req("idle-b", vec![2; 16], 2);
        engine.submit(after_idle);
        tok(&mut rx).await;
        assert_eq!(
            t_idle.elapsed(),
            ms(10),
            "even a 5 ms idle gap inside MAX_SCHEDULE_LAG is never caught up"
        );
        tok(&mut rx).await;
        done(&mut rx).await;
        assert_eq!(t_idle.elapsed(), ms(20));

        tokio::task::yield_now().await;
        let (empty, mut rx_empty) = req("empty-zero", Vec::new(), 0);
        engine.submit(empty);
        tokio::task::yield_now().await;
        assert!(
            rx_empty.try_recv().is_err(),
            "a zero-duration pass still yields to the runtime before delivering"
        );
        done(&mut rx_empty).await;

        tokio::task::yield_now().await;
        let t_pause = tokio::time::Instant::now();
        let (paused_req, mut rx) = req("pause", vec![3; 16], 5);
        engine.submit(paused_req);
        tok(&mut rx).await;
        assert_eq!(t_pause.elapsed(), ms(10));
        engine.pause();
        tok(&mut rx).await;
        assert_eq!(t_pause.elapsed(), ms(20));
        tokio::task::yield_now().await;
        tokio::time::advance(ms(5)).await;
        assert!(rx.try_recv().is_err(), "no token delivered while paused");
        engine.resume();
        tok(&mut rx).await;
        assert_eq!(
            t_pause.elapsed(),
            ms(35),
            "a 5 ms pause inside MAX_SCHEDULE_LAG is never caught up"
        );
        engine.pause();
        tok(&mut rx).await;
        assert_eq!(t_pause.elapsed(), ms(45));
        tokio::task::yield_now().await;
        tokio::time::advance(ms(500)).await;
        assert!(rx.try_recv().is_err(), "no token delivered while paused");
        engine.resume();
        tok(&mut rx).await;
        done(&mut rx).await;
        assert_eq!(t_pause.elapsed(), ms(555));

        tokio::task::yield_now().await;
        let t_cold = tokio::time::Instant::now();
        let (base, mut rx_a) = req("cold-a", vec![4; 16], 4);
        engine.submit(base);
        tok(&mut rx_a).await;
        assert_eq!(t_cold.elapsed(), ms(10));
        engine.fault_cold_shape_ms(5);
        let (longer, mut rx_b) = req("cold-b", vec![5; 32], 2);
        engine.submit(longer);
        tok(&mut rx_a).await;
        assert_eq!(t_cold.elapsed(), ms(20));
        tok(&mut rx_a).await;
        tok(&mut rx_b).await;
        assert_eq!(
            t_cold.elapsed(),
            ms(55),
            "20 ms prior + 5 ms hold (inside MAX_SCHEDULE_LAG) + 20 ms prefill + 10 ms decode"
        );
        tok(&mut rx_a).await;
        done(&mut rx_a).await;
        tok(&mut rx_b).await;
        done(&mut rx_b).await;
        assert_eq!(t_cold.elapsed(), ms(65));
    }

    #[tokio::test(start_paused = true)]
    async fn idle_stale_abort_runs_no_pass_and_keeps_throughput() {
        let (engine, before) = warm_idle(13.0, "idle-stale-warm", vec![3; 32], 4).await;
        let mut kv = engine.subscribe_kv(u64::MAX);

        engine.abort("unknown-single".to_string());
        sleep_ms(9).await;
        let after = engine.load();
        assert_same_gen_tp(before.gen_throughput, after.gen_throughput);
        assert_eq!(after, before);
        no_batch(&mut kv, 21).await;

        for id in ["unknown-a", "unknown-b", "unknown-c"] {
            engine.abort(id.to_string());
            sleep_ms(6).await;
        }
        let after = engine.load();
        assert_same_gen_tp(before.gen_throughput, after.gen_throughput);
        assert_eq!((after, engine.in_flight()), (before, 0));
        no_batch(&mut kv, 21).await;
    }

    #[tokio::test(start_paused = true)]
    async fn request_and_its_abort_queued_together_on_an_idle_engine_run_no_pass() {
        let (engine, before) = warm_idle(13.0, "idle-pair-warm", vec![3; 32], 4).await;
        let mut kv = engine.subscribe_kv(u64::MAX);
        let mut rx = submit_with(&engine, "idle-pair-aborted", vec![4; 48], 3);
        engine.abort("idle-pair-aborted".to_string());
        expect_abort(&mut rx, 48).await;
        sleep_ms(9).await;
        let after = engine.load();
        assert_same_gen_tp(before.gen_throughput, after.gen_throughput);
        assert_eq!((after, engine.in_flight()), (before, 0));
        assert!(!has_admitted("idle-pair-aborted"));
        no_batch(&mut kv, 21).await;
    }

    #[tokio::test(start_paused = true)]
    async fn unpaused_abort_of_only_running_request_runs_no_empty_pass() {
        async fn run_cancel(cancel_after: Option<usize>) -> LoadSnapshot {
            let (engine, _) = warm_idle(19.0, "cancel-warm", vec![6; 32], 4).await;
            let max_new = cancel_after.map_or(3, |_| 7);
            let mut rx = submit_with(&engine, "cancel-only", vec![7; 48], max_new);
            let mut tokens = 0usize;
            loop {
                match recv_event(&mut rx).await {
                    GenEvent::Token { .. } => {
                        tokens += 1;
                        if cancel_after == Some(tokens) {
                            engine.abort("cancel-only".to_string());
                        }
                    }
                    GenEvent::Done { finish_reason, .. } => {
                        assert_eq!(
                            finish_reason,
                            if cancel_after.is_some() {
                                "abort"
                            } else {
                                "length"
                            }
                        );
                        break;
                    }
                }
            }
            sleep_ms(11).await;
            let snap = engine.load();
            assert_eq!(
                (
                    snap.num_running_reqs,
                    snap.num_waiting_reqs,
                    engine.in_flight()
                ),
                (0, 0, 0)
            );
            snap
        }

        let control = run_cancel(None).await;
        let cancelled = run_cancel(Some(2)).await;
        assert_same_gen_tp(control.gen_throughput, cancelled.gen_throughput);
        assert_eq!(cancelled, control);
    }

    #[tokio::test(start_paused = true)]
    async fn paused_abort_of_only_waiting_request_skips_pass_on_resume() {
        let (engine, before) = warm_idle(14.0, "paused-abort-warm", vec![5; 32], 4).await;

        engine.pause();
        let mut rx_cancelled = submit_with(&engine, "paused-abort-only", vec![7; 48], 3);
        sleep_ms(8).await;
        assert_eq!(engine.in_flight(), 1);
        engine.abort("paused-abort-only".to_string());
        expect_abort(&mut rx_cancelled, 48).await;
        assert_eq!(engine.in_flight(), 0);

        engine.resume();
        sleep_ms(11).await;
        let after = engine.load();
        assert_same_gen_tp(before.gen_throughput, after.gen_throughput);
        assert_eq!((after, engine.output_silence()), (before, None));

        let t_next = Instant::now();
        let mut rx_next = submit_with(&engine, "paused-abort-after", vec![9; 64], 2);
        expect_done_at(&mut rx_next, t_next, 2, 54).await;
    }

    #[tokio::test(start_paused = true)]
    async fn idle_restart_publisher_answers_without_running_a_pass() {
        let (engine, before) = warm_idle(15.0, "idle-restart-warm", vec![6; 32], 4).await;
        let inc_before = engine.kv_incarnation();
        assert_eq!(before.num_kv_batches, 1);

        tokio::time::timeout(Duration::from_secs(5), engine.restart_publisher())
            .await
            .expect("restart_publisher answered")
            .expect("applied");
        sleep_ms(9).await;
        let after = engine.load();
        assert_same_gen_tp(before.gen_throughput, after.gen_throughput);
        assert_eq!(
            after.cache_hit_rate.to_bits(),
            before.cache_hit_rate.to_bits()
        );
        assert_eq!(after.num_kv_batches, 0);
        assert_eq!((after.num_running_reqs, after.num_waiting_reqs), (0, 0));
        assert_ne!(engine.kv_incarnation(), inc_before);
        assert_eq!(engine.fault_status().restarts, 1);
    }

    #[tokio::test(start_paused = true)]
    async fn idle_restart_publisher_at_reports_zero_batches_until_first_batch_is_built() {
        let (engine, before) = warm_idle(15.0, "idle-restart-at-warm", vec![6; 32], 2).await;
        assert_eq!(before.num_kv_batches, 1);

        engine.restart_publisher_at(50).await.expect("applied");
        sleep_ms(9).await;
        assert_eq!(engine.load().num_kv_batches, 0);
        assert_eq!(engine.load_truth().num_kv_batches, 0);

        let mut no_kv = submit_with(&engine, "no-kv-short", vec![1, 2, 3], 1);
        assert_eq!(drain_to_done(&mut no_kv).await, (1, "length"));
        assert_eq!(engine.load().num_kv_batches, 0);
        assert_eq!(engine.load_truth().num_kv_batches, 0);

        let mut batches = engine.subscribe_kv(0);
        let notice = next_batch(&mut batches, Duration::from_secs(5))
            .await
            .expect("restart notice");
        assert_eq!(notice.sequence_number, 0);

        let mut rx1 = submit_with(&engine, "first-at-50", vec![11; 64], 1);
        let first = next_batch(&mut batches, Duration::from_secs(5))
            .await
            .expect("batch at 50");
        assert_eq!(first.sequence_number, 50);
        assert_eq!(drain_to_done(&mut rx1).await, (1, "length"));
        assert_eq!(engine.load().num_kv_batches, 50);
        assert_eq!(engine.load_truth().num_kv_batches, 50);

        let mut rx2 = submit_with(&engine, "second-at-51", vec![12; 64], 1);
        let second = next_batch(&mut batches, Duration::from_secs(5))
            .await
            .expect("batch at 51");
        assert_eq!(second.sequence_number, 51);
        assert_eq!(drain_to_done(&mut rx2).await, (1, "length"));
        assert_eq!(engine.load().num_kv_batches, 51);
        assert_eq!(engine.load_truth().num_kv_batches, 51);
    }

    #[tokio::test(start_paused = true)]
    async fn idle_reset_runs_pass_clears_cache_and_publishes_cleared() {
        let (engine, _) = warm_idle(18.0, "idle-reset-warm", vec![8; 48], 2).await;
        let mut kv = engine.subscribe_kv(1);
        assert_eq!(engine.cache_len(), 3);

        engine.reset();
        let cleared = next_batch(&mut kv, Duration::from_secs(5))
            .await
            .expect("cleared batch");
        assert_eq!(cleared.sequence_number, 2);
        assert!(cleared
            .events
            .iter()
            .any(|e| matches!(e.data, Some(common::kv_cache_event::Data::Cleared(_)))));
        sleep_ms(9).await;
        assert_eq!(
            (engine.cache_len(), engine.load().num_cached_blocks),
            (0, 0)
        );
    }

    #[tokio::test(start_paused = true)]
    async fn busy_stale_abort_matches_control_passes_tokens_and_times() {
        async fn trace(send_stale: bool) -> (Vec<(Duration, u32)>, Duration, LoadSnapshot) {
            let engine = linear_engine(1600.0, 17.0);
            let t0 = Instant::now();
            let mut rx = submit_with(&engine, "busy-req", vec![11; 32], 5);
            let mut tokens = Vec::new();
            let done_at = loop {
                match recv_event(&mut rx).await {
                    GenEvent::Token { token_id, .. } => {
                        tokens.push((t0.elapsed(), token_id));
                        if send_stale && matches!(tokens.len(), 1 | 3) {
                            engine.abort(format!("busy-unknown-{}", tokens.len()));
                        }
                    }
                    GenEvent::Done { finish_reason, .. } => {
                        assert_eq!(finish_reason, "length");
                        break t0.elapsed();
                    }
                }
            };
            sleep_ms(7).await;
            (tokens, done_at, engine.load())
        }

        let (control, with_stale) = (trace(false).await, trace(true).await);
        assert_eq!((with_stale.0, with_stale.1), (control.0, control.1));
        assert_same_gen_tp(control.2.gen_throughput, with_stale.2.gen_throughput);
        assert_eq!(with_stale.2, control.2);
    }

    #[tokio::test]
    async fn output_silence_is_none_while_idle_and_counts_from_the_dispatch() {
        let engine = live();
        assert_eq!(engine.output_silence(), None, "nothing in flight");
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
        engine.restart_publisher().await.expect("applied");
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
    async fn restart_publisher_at_refuses_the_end_marker_and_reports_a_stopped_engine() {
        let engine = live();
        let refused = engine.restart_publisher_at(u64::MAX).await;
        assert_eq!(
            refused.expect_err("reserved").kind(),
            io::ErrorKind::InvalidInput
        );

        let (tx, mut rx) = mpsc::unbounded_channel();
        let stopped = Engine {
            tx,
            shared: Arc::clone(&engine.shared),
        };
        let (unanswered, ()) = tokio::join!(stopped.restart_publisher_at(5), async {
            drop(rx.recv().await);
        });
        assert_eq!(
            unanswered.expect_err("answer dropped").kind(),
            io::ErrorKind::BrokenPipe
        );
        drop(rx);
        for closed in [
            stopped.restart_publisher_at(5).await,
            stopped.restart_publisher().await,
        ] {
            assert_eq!(
                closed.expect_err("channel closed").kind(),
                io::ErrorKind::BrokenPipe
            );
        }
        assert_eq!(engine.fault_status().generation, 0);
    }

    #[tokio::test(start_paused = true)]
    async fn both_restarts_report_a_restart_the_engine_has_not_applied() {
        let engine = live();
        engine.fault_cold_shape_ms(6_000);
        let _rx = submit(&engine, "cold", vec![4; 64]);
        tokio::time::sleep(Duration::from_millis(1)).await;
        for held in [
            engine.restart_publisher_at(50).await,
            engine.restart_publisher().await,
        ] {
            assert_eq!(
                held.expect_err("engine held").kind(),
                io::ErrorKind::TimedOut
            );
        }
        assert_eq!(engine.fault_status().generation, 0);

        tokio::time::sleep(Duration::from_secs(4)).await;
        assert_eq!(
            engine.fault_status().generation,
            2,
            "both applied after the hold"
        );
        engine.restart_publisher().await.expect("applied");
        assert_eq!(engine.fault_status().generation, 3);
    }

    #[tokio::test(start_paused = true)]
    async fn an_ended_rank_applies_neither_a_queued_restart_nor_a_new_one() {
        let engine = live();
        engine.fault_cold_shape_ms(1_500);
        let _rx = submit(&engine, "cold", vec![4; 64]);
        tokio::time::sleep(Duration::from_millis(1)).await;
        let asked_at = Instant::now();
        let (queued, new) = tokio::join!(engine.restart_publisher(), async {
            tokio::time::sleep(Duration::from_millis(1)).await;
            engine.retire_from_oracle();
            let new = engine.restart_publisher_at(5).await;
            assert_eq!(asked_at.elapsed(), Duration::from_millis(1), "not queued");
            new
        });
        assert!(
            asked_at.elapsed() > Duration::from_secs(1),
            "read after the hold"
        );
        for refused in [queued, new] {
            let kind = refused.expect_err("the rank has ended").kind();
            assert_eq!(kind, io::ErrorKind::BrokenPipe);
        }
        assert_eq!(engine.fault_status().generation, 0);
    }

    #[tokio::test]
    async fn a_spent_sequence_publishes_nothing_until_the_next_restart() {
        let engine = live();
        let mut batches = engine.subscribe_kv(0);
        let last = u64::MAX - 1;
        engine.restart_publisher_at(last).await.expect("applied");
        let _rx1 = submit(&engine, "last", vec![4; 64]);
        let batch = next_batch(&mut batches, Duration::from_secs(5)).await;
        assert_eq!(batch.expect("the last sequence").sequence_number, last);
        for (id, token) in [("spent-1", 5), ("spent-2", 6)] {
            let mut rx = submit(&engine, id, vec![token; 64]);
            assert_eq!(drain_to_done(&mut rx).await, (1, "length"));
        }
        assert_eq!(engine.load_truth().num_kv_batches, i64::MAX);

        engine.restart_publisher_at(7).await.expect("applied");
        let _rx2 = submit(&engine, "again", vec![7; 64]);
        let batch = next_batch(&mut batches, Duration::from_secs(5)).await;
        assert_eq!(batch.expect("a batch after the restart").sequence_number, 7);
    }

    #[tokio::test]
    async fn zero_replay_capacity_resume_after_restart_does_not_emit_seq_zero() {
        let engine = Engine::spawn(EngineParams {
            kv_replay_capacity: 0,
            ..EngineParams::default()
        });
        engine.restart_publisher().await.expect("applied");
        let inc_b = engine.kv_incarnation();
        let mut live_stream = engine.subscribe_kv(0);
        let notice = next_batch(&mut live_stream, Duration::from_secs(5))
            .await
            .expect("seq-0 notice before first post-restart batch");
        assert_eq!(
            (notice.sequence_number, notice.publisher_incarnation),
            (0, inc_b)
        );
        let _rx1 = submit(&engine, "a", vec![4; 64]);
        let first = next_batch(&mut live_stream, Duration::from_secs(5))
            .await
            .expect("first post-restart batch");
        assert_eq!(
            (first.sequence_number, first.publisher_incarnation),
            (1, inc_b)
        );
        let mut resumed = engine.subscribe_kv(first.sequence_number);
        let _rx2 = submit(&engine, "b", vec![5; 64]);
        let second = next_batch(&mut resumed, Duration::from_secs(5))
            .await
            .expect("second post-restart batch");
        assert_eq!(
            (second.sequence_number, second.publisher_incarnation),
            (2, inc_b),
            "valid same-incarnation resume after real batch must not emit a false seq-0 restart"
        );
    }

    #[tokio::test]
    async fn the_restart_notice_stands_until_a_batch_is_sent_or_kept_for_replay() {
        use futures::FutureExt;

        let immediate = |engine: &Engine| {
            let mut batches = engine.subscribe_kv(0);
            let mut at_once = Vec::new();
            while let Some(Some(Ok(batch))) = batches.next().now_or_never() {
                assert_eq!(batch.publisher_incarnation, engine.kv_incarnation());
                at_once.push(batch.sequence_number);
            }
            at_once
        };

        type Hook = fn(&Engine);
        let sent: Hook = |_| ();
        let lost_live: Hook = |engine| engine.fault_drop(1);
        let lost: Hook = |engine| engine.fault_drop_unreplayable(1);
        let held_swap: Hook = |engine| engine.fault_swap(1);
        for (case, kv_replay_capacity, hook, waits_swap, while_held, after_send) in [
            ("sent and kept", 8, sent, false, &[][..], &[1][..]),
            ("kept", 8, lost_live, false, &[], &[1]),
            ("lost", 8, lost, false, &[], &[0]),
            ("sent", 0, sent, false, &[], &[]),
            (
                "lost, with no buffer to keep it",
                0,
                lost_live,
                false,
                &[],
                &[0],
            ),
            ("lost, with no buffer", 0, lost, false, &[], &[0]),
            ("held for swap, kept", 8, held_swap, true, &[1], &[1]),
            (
                "held for swap, with no buffer",
                0,
                held_swap,
                true,
                &[0],
                &[],
            ),
        ] {
            let engine = Engine::spawn(EngineParams {
                kv_replay_capacity,
                ..EngineParams::default()
            });
            engine.restart_publisher().await.expect("applied");
            let mut published = engine.subscribe_published();
            hook(&engine);
            let _rx = submit(&engine, "first", vec![4; 64]);
            if waits_swap {
                tokio::time::timeout(Duration::from_secs(5), async {
                    while !engine.fault_status().swap_waiting {
                        tokio::task::yield_now().await;
                    }
                })
                .await
                .expect("first batch held for swap");
                assert_eq!(
                    immediate(&engine),
                    while_held,
                    "{case} (while swap_waiting)"
                );
                engine.fault_swap(0);
            }
            assert_eq!(next_places(&mut published, 1).await, [(1, Place::InTurn)]);
            assert_eq!(immediate(&engine), after_send, "{case}");
        }

        let engine = Engine::spawn(EngineParams {
            kv_replay_capacity: 0,
            ..EngineParams::default()
        });
        let mut published = engine.subscribe_published();
        engine.fault_delay_ms(60);
        let mut rx = submit(&engine, "pre-restart", vec![7; 64]);
        let _ = tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await
            .expect("pre-restart event")
            .expect("stream open");
        engine.restart_publisher().await.expect("applied");
        engine.fault_delay_ms(0);
        assert_eq!(next_places(&mut published, 1).await, [(1, Place::InTurn)]);
        assert_eq!(
            immediate(&engine),
            [0],
            "stale pre-restart broadcast must not clear the new generation's restart notice"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 3)]
    async fn a_stale_publish_cannot_erase_a_concurrent_restarts_notice() {
        use futures::FutureExt;

        let engine = Engine::spawn(EngineParams {
            kv_replay_capacity: 0,
            ..EngineParams::default()
        });
        let mut published = engine.subscribe_published();
        let (gate, entered_rx) = PublishClearGate::hold(&engine);

        let _rx = submit(&engine, "gen0", vec![9; 64]);
        tokio::time::timeout(Duration::from_secs(5), entered_rx)
            .await
            .expect("publish reached clear hook")
            .expect("entered signal");

        let restart_engine = engine.clone();
        #[expect(clippy::disallowed_methods, reason = "joined before test returns")]
        let restart = tokio::spawn(async move { restart_engine.restart_publisher().await });

        tokio::time::timeout(Duration::from_secs(5), async {
            let mut held_polls = 0u32;
            while !restart.is_finished() && held_polls < 64 {
                if engine.shared.kv_replay.try_lock().is_err() {
                    held_polls += 1;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("restart reached kv_replay lock or completed");
        let finished_while_held = restart.is_finished();

        gate.release();
        tokio::time::timeout(Duration::from_secs(5), restart)
            .await
            .expect("restart finishes after release")
            .expect("restart task ok")
            .expect("restart applied");
        assert_eq!(next_places(&mut published, 1).await, [(1, Place::InTurn)]);

        let mut fresh = engine.subscribe_kv(0);
        let mut at_once = Vec::new();
        while let Some(Some(Ok(batch))) = fresh.next().now_or_never() {
            assert_eq!(batch.publisher_incarnation, engine.kv_incarnation());
            at_once.push(batch.sequence_number);
        }
        assert_eq!(
            at_once,
            [0],
            "concurrent restart notice must not be erased by racing gen-0 publish"
        );
        assert!(
            !finished_while_held,
            "restart must wait on controls guard held across publish's conditional clear"
        );
    }

    #[tokio::test]
    async fn delayed_pre_restart_batch_is_discarded_after_resubscribe() {
        let engine = live();
        let inc_a = engine.kv_incarnation();
        engine.fault_delay_ms(250);
        let mut rx1 = submit(&engine, "a", vec![6; 64]);
        let token = tokio::time::timeout(Duration::from_secs(5), rx1.recv())
            .await
            .expect("a token")
            .expect("stream open");
        assert!(matches!(token, GenEvent::Token { .. }));
        engine.restart_publisher().await.expect("applied");
        let inc_b = engine.kv_incarnation();
        assert_ne!(inc_b, inc_a);
        engine.fault_delay_ms(0);
        let mut resumed = engine.subscribe_kv(0);
        let notice = next_batch(&mut resumed, Duration::from_secs(5))
            .await
            .expect("post-restart seq-0 notice");
        assert_eq!(
            (notice.sequence_number, notice.publisher_incarnation),
            (0, inc_b)
        );
        let leaked = next_batch(&mut resumed, Duration::from_millis(350)).await;
        assert!(
            leaked.is_none(),
            "delayed pre-restart batch must not leak after resubscribe: {leaked:?}"
        );
        let _rx2 = submit(&engine, "b", vec![7; 64]);
        let after = next_batch(&mut resumed, Duration::from_secs(5))
            .await
            .expect("post-restart live batch");
        assert_eq!(
            (after.sequence_number, after.publisher_incarnation),
            (1, inc_b)
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn restart_publisher_holds_replay_lock_across_incarnation_rotation() {
        let engine = live();
        let mut live_stream = engine.subscribe_kv(0);
        let _rx = submit(&engine, "a", vec![4; 64]);
        let before = next_batch(&mut live_stream, Duration::from_secs(5))
            .await
            .expect("initial batch");
        let inc_a = before.publisher_incarnation;

        let (locked_tx, locked_rx) = oneshot::channel();
        let (release_tx, release_rx) = {
            use std::sync::mpsc::channel;
            channel()
        };
        let shared = Arc::clone(&engine.shared);
        let holder = std::thread::spawn(move || {
            let guard = shared.kv_replay.lock().unwrap_or_else(|p| p.into_inner());
            let _ = locked_tx.send(());
            let _ = release_rx.recv();
            drop(guard);
        });
        locked_rx.await.expect("holder acquired replay lock");

        let (ack, applied) = oneshot::channel();
        engine
            .tx
            .send(EngineMsg::RestartPublisher(0, ack))
            .expect("engine actor alive");
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(
            engine.kv_incarnation(),
            inc_a,
            "incarnation must not rotate before restart_publisher acquires kv_replay"
        );

        let _ = release_tx.send(());
        holder.join().expect("holder thread");
        tokio::time::timeout(Duration::from_secs(2), applied)
            .await
            .expect("restart applied in time")
            .expect("restart ack");
        let inc_b = engine.kv_incarnation();
        assert_ne!(inc_b, inc_a);
        let mut resumed = engine.subscribe_kv(0);
        let notice = next_batch(&mut resumed, Duration::from_secs(5))
            .await
            .expect("post-restart seq-0 notice");
        assert_eq!(
            (notice.sequence_number, notice.publisher_incarnation),
            (0, inc_b)
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn pass_publishes_state_before_delivering_events() {
        #[derive(Clone, Copy, Debug)]
        enum LockCase {
            Mirror,
            KvReplay,
            Snapshot,
            Release,
        }

        async fn run_case(case: LockCase, overhead_ms: f64) -> Option<String> {
            let engine = Engine::spawn(EngineParams {
                block_size: 16,
                prefix_cache: true,
                request_overhead_ms: overhead_ms,
                timing: TimingModel::Linear {
                    prefill_tps: 100_000.0,
                    decode_base_ms: 0.5,
                    decode_per_req_ms: 0.0,
                },
                ..EngineParams::default()
            });

            let stop_tick = Arc::new(AtomicBool::new(false));
            // Prime `deliver` into `sleep_until` so a leaked `deliver_tx.send` does not
            // park it in `run`'s unstealable LIFO slot; the ticker keeps another worker
            // driving timers while `run` blocks on the held lock.
            let (ticker, _prime_rx) = if overhead_ms > 0.0 {
                let stop = Arc::clone(&stop_tick);
                #[expect(
                    clippy::disallowed_methods,
                    reason = "ticker task is stopped and awaited before run_case returns"
                )]
                let task = tokio::spawn(async move {
                    while !stop.load(Ordering::Relaxed) {
                        tokio::time::sleep(Duration::from_millis(1)).await;
                    }
                });
                engine.pause();
                let (prime, prime_rx) = req("pub-order-prime", vec![9], 1);
                engine.submit(prime);
                let deadline = Instant::now() + Duration::from_secs(5);
                while engine.in_flight() < 1 {
                    assert!(Instant::now() < deadline, "{case:?}: prime never queued");
                    tokio::task::yield_now().await;
                }
                engine.resume();
                while engine.in_flight() > 0 {
                    assert!(Instant::now() < deadline, "{case:?}: prime never finished");
                    tokio::task::yield_now().await;
                }
                (Some(task), Some(prime_rx))
            } else {
                (None, None)
            };

            engine.pause();
            if matches!(case, LockCase::Snapshot) {
                engine.fault_duplicate(1);
            }
            let kv_rx = engine.shared.kv_tx.subscribe();
            let prompt: Vec<u32> = (1..=32).collect();
            let (request, rx) = req(
                &format!("pub-order-{case:?}-{overhead_ms}"),
                prompt.clone(),
                2,
            );
            engine.submit(request);
            let deadline = Instant::now() + Duration::from_secs(5);
            while engine.in_flight() < 1 {
                assert!(Instant::now() < deadline, "{case:?}: request never queued");
                tokio::task::yield_now().await;
            }

            let (locked_tx, locked_rx) = oneshot::channel();
            let (resume_tx, resume_rx) = {
                use std::sync::mpsc::channel;
                channel()
            };
            let shared = Arc::clone(&engine.shared);
            let holder_engine = engine.clone();
            let holder = std::thread::spawn(move || {
                use std::sync::TryLockError;

                let (mut rx, mut kv_rx) = (rx, kv_rx);
                let poll = |rx: &mut mpsc::UnboundedReceiver<GenEvent>,
                            kv_rx: &mut broadcast::Receiver<Published>| {
                    let _ = locked_tx.send(());
                    let _ = resume_rx.recv();
                    let mut leaked = [false; 4];
                    let check = |rx: &mut mpsc::UnboundedReceiver<GenEvent>,
                                 kv_rx: &mut broadcast::Receiver<Published>,
                                 leaked: &mut [bool; 4]| {
                        let mut replay_contended = false;
                        if rx.try_recv().is_ok() {
                            leaked[0] = true;
                        }
                        if matches!(case, LockCase::Snapshot) {
                            if kv_rx.try_recv().is_ok()
                                || shared.faults.duplicated_total.load(Ordering::Relaxed) > 0
                            {
                                leaked[1] = true;
                            }
                            match shared.kv_replay.try_lock() {
                                Ok(buf) if !buf.is_empty() => leaked[2] = true,
                                Ok(_) => {}
                                Err(TryLockError::WouldBlock) => replay_contended = true,
                                Err(TryLockError::Poisoned(p)) => {
                                    if !p.into_inner().is_empty() {
                                        leaked[2] = true;
                                    }
                                }
                            }
                        }
                        if matches!(case, LockCase::KvReplay)
                            && holder_engine.load().num_kv_batches > 0
                        {
                            leaked[3] = true;
                        }
                        match case {
                            LockCase::Mirror => true,
                            LockCase::KvReplay => holder_engine.cache_len() == 2,
                            LockCase::Snapshot => {
                                holder_engine.cache_len() == 2 && replay_contended
                            }
                            LockCase::Release => holder_engine.load().num_kv_batches == 1,
                        }
                    };
                    let reach_deadline = std::time::Instant::now() + Duration::from_secs(5);
                    let mut reached = false;
                    while std::time::Instant::now() < reach_deadline {
                        reached = check(rx, kv_rx, &mut leaked);
                        if reached || leaked.iter().any(|&v| v) {
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    if reached && !leaked.iter().any(|&v| v) {
                        let until = std::time::Instant::now() + Duration::from_millis(50);
                        while std::time::Instant::now() < until {
                            check(rx, kv_rx, &mut leaked);
                            if leaked.iter().any(|&v| v) {
                                break;
                            }
                            std::thread::sleep(Duration::from_millis(1));
                        }
                        check(rx, kv_rx, &mut leaked);
                    }
                    (reached, leaked)
                };
                let (reached, leaked) = match case {
                    LockCase::Mirror => {
                        let _g = shared
                            .cache_mirror
                            .read()
                            .unwrap_or_else(|p| p.into_inner());
                        poll(&mut rx, &mut kv_rx)
                    }
                    LockCase::KvReplay => {
                        let _g = shared.kv_replay.lock().unwrap_or_else(|p| p.into_inner());
                        poll(&mut rx, &mut kv_rx)
                    }
                    LockCase::Snapshot => {
                        let _g = shared.snapshot.read().unwrap_or_else(|p| p.into_inner());
                        poll(&mut rx, &mut kv_rx)
                    }
                    LockCase::Release => {
                        let _g = shared
                            .faults
                            .swap_held
                            .lock()
                            .unwrap_or_else(|p| p.into_inner());
                        poll(&mut rx, &mut kv_rx)
                    }
                };
                (reached, leaked, rx, kv_rx)
            });

            locked_rx.await.expect("holder locked");
            engine.resume();
            let _ = resume_tx.send(());

            let (reached, [event_leaked, kv_leaked, replay_leaked, load_leaked], mut rx, mut kv_rx) =
                tokio::task::spawn_blocking(move || holder.join().expect("holder thread"))
                    .await
                    .expect("join holder");
            stop_tick.store(true, Ordering::Relaxed);
            if let Some(task) = ticker {
                let _ = task.await;
            }
            if event_leaked || kv_leaked || replay_leaked || load_leaked {
                return Some(format!(
                    "{case:?} overhead_ms={overhead_ms}: event_leaked={event_leaked} kv_leaked={kv_leaked} replay_leaked={replay_leaked} load_leaked={load_leaked}"
                ));
            }
            if !reached {
                return Some(format!(
                    "{case:?} overhead_ms={overhead_ms}: pass did not reach the held lock within 5 s \
                     (or, in Snapshot, reached it without holding kv_replay)"
                ));
            }

            assert_eq!(drain_to_done(&mut rx).await, (2, "length"));
            if matches!(case, LockCase::Snapshot) {
                let item = tokio::time::timeout(Duration::from_secs(5), kv_rx.recv())
                    .await
                    .expect("post-release KV batch")
                    .expect("broadcast open");
                assert_eq!(item.batch.sequence_number, 1);
                assert_eq!(engine.fault_status().duplicated_total, 1);
            }
            assert_eq!(engine.load().num_running_reqs, 0);
            assert_eq!(engine.cache_len(), 2);
            assert_eq!(engine.cached_tokens_for(&prompt).cached_tokens, 16);
            None
        }

        let mut failures = Vec::new();
        for overhead_ms in [0.0, 12.0] {
            for case in [
                LockCase::Snapshot,
                LockCase::Mirror,
                LockCase::KvReplay,
                LockCase::Release,
            ] {
                if let Some(failure) = run_case(case, overhead_ms).await {
                    failures.push(failure);
                }
            }
        }
        assert!(
            failures.is_empty(),
            "events or KV batch escaped before state publish: {failures:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn reader_woken_by_done_sees_published_pass_state() {
        let fast = EngineParams {
            block_size: 16,
            prefix_cache: true,
            kv_capacity_tokens: 524_288,
            timing: TimingModel::Linear {
                prefill_tps: 100_000.0,
                decode_base_ms: 0.2,
                decode_per_req_ms: 0.0,
            },
            ..EngineParams::default()
        };
        let e_rec = Engine::spawn(fast.clone());
        let e_pf = Engine::spawn(EngineParams {
            timing: TimingModel::Polynomial {
                prefill: [0.2, 0.001, 0.0],
                decode: [0.2, 0.0, 0.0],
            },
            ..fast.clone()
        });
        let e_out = Engine::spawn(fast.clone());
        let e_inf = Engine::spawn(fast.clone());
        let e_all = Engine::spawn(fast);

        let wait_done = |rx: &mut mpsc::UnboundedReceiver<GenEvent>| {
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            loop {
                match rx.try_recv() {
                    Ok(GenEvent::Done { .. }) => return,
                    Ok(GenEvent::Token { .. }) => {}
                    Err(mpsc::error::TryRecvError::Empty) => {
                        assert!(std::time::Instant::now() < deadline, "no Done within 5 s");
                        std::thread::yield_now();
                    }
                    Err(mpsc::error::TryRecvError::Disconnected) => panic!("engine closed"),
                }
            }
        };

        tokio::task::spawn_blocking(move || {
            for i in 0..150u32 {
                let base = 60_000_000 + i * 64;
                let id = format!("pub-rec-{i}");
                let cursor = records().lock().unwrap_or_else(|p| p.into_inner()).0;
                let (request, mut rx) = req(&id, (base..base + 48).collect(), 1);
                e_rec.submit(request);
                wait_done(&mut rx);
                assert!(
                    records_since(cursor, usize::MAX)
                        .iter()
                        .any(|r| r.request_id == id),
                    "records iter {i}: admitted record missing at Done"
                );
            }

            let mut prev_rate = None;
            for i in 0..150u32 {
                let base = 61_000_000 + i * 64;
                let len = if i % 2 == 0 { 16 } else { 64 };
                let (request, mut rx) =
                    req(&format!("pub-pf-{i}"), (base..base + len).collect(), 1);
                e_pf.submit(request);
                wait_done(&mut rx);
                let rate = e_pf.load().prefill_throughput;
                assert!(
                    rate.is_some() && rate != prev_rate,
                    "prefill iter {i}: got {rate:?}, prev {prev_rate:?}"
                );
                prev_rate = rate;
            }

            for i in 0..150u32 {
                let base = 62_000_000 + i * 64;
                e_out.pause();
                let (request, mut rx) =
                    req(&format!("pub-out-{i}"), (base..base + 30).collect(), 1);
                e_out.submit(request);
                let admit_deadline = std::time::Instant::now() + Duration::from_secs(5);
                while e_out.in_flight() < 1 {
                    assert!(
                        std::time::Instant::now() < admit_deadline,
                        "note_output iter {i}: request never queued within 5 s"
                    );
                    std::thread::yield_now();
                }
                e_out
                    .shared
                    .last_output_ms
                    .store(u64::MAX, Ordering::SeqCst);
                e_out.resume();
                wait_done(&mut rx);
                let after_ms = e_out.shared.last_output_ms.load(Ordering::Relaxed);
                assert_ne!(
                    after_ms,
                    u64::MAX,
                    "note_output iter {i}: clock not refreshed"
                );
            }

            for i in 0..150u32 {
                let base = 63_000_000 + i * 64;
                let (request, mut rx) =
                    req(&format!("pub-inf-{i}"), (base..base + 32).collect(), 1);
                e_inf.submit(request);
                wait_done(&mut rx);
                assert_eq!(e_inf.in_flight(), 0, "in_flight iter {i}");
                assert_eq!(e_inf.output_silence(), None, "output_silence iter {i}");
            }

            for i in 0..150u32 {
                let base = 64_000_000 + i * 64;
                let prompt: Vec<u32> = (base..base + 48).collect();
                e_all.fault_drop(1);
                let (request, mut rx) = req(&format!("pub-all-{i}"), prompt.clone(), 1);
                e_all.submit(request);
                wait_done(&mut rx);
                let expected_blocks = (i as usize + 1) * 3;
                let expected_seq = u64::from(i + 1);
                let load = e_all.load();
                assert_eq!(load.num_running_reqs, 0, "all iter {i}: num_running_reqs");
                assert_eq!(
                    load.num_cached_blocks, expected_blocks as i32,
                    "all iter {i}: num_cached_blocks"
                );
                assert_eq!(
                    load.num_kv_batches, expected_seq as i64,
                    "all iter {i}: num_kv_batches"
                );
                assert_eq!(
                    e_all.cache_len(),
                    expected_blocks,
                    "all iter {i}: cache_len"
                );
                assert_eq!(
                    e_all.cached_tokens_for(&prompt).cached_tokens,
                    32,
                    "all iter {i}: cached_tokens_for"
                );
                assert_eq!(
                    e_all.fault_status().dropped_total,
                    expected_seq,
                    "all iter {i}: dropped_total"
                );
                let seq = e_all
                    .shared
                    .kv_replay
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .back()
                    .map(|b| b.sequence_number);
                assert_eq!(seq, Some(expected_seq), "all iter {i}: kv_replay");
            }
        })
        .await
        .expect("reader checks");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn abort_publishes_state_before_delivering_events() {
        #[derive(Clone, Copy, Debug)]
        enum LockCase {
            Mirror,
            KvReplay,
            Snapshot,
            Release,
        }

        async fn run_case(case: LockCase, overhead_ms: f64) -> Option<String> {
            let engine = Engine::spawn(EngineParams {
                block_size: 4,
                prefix_cache: true,
                kv_cache_groups: vec![KvCacheGroup::full_attention(), test_group("mamba", 0)],
                request_overhead_ms: overhead_ms,
                timing: TimingModel::Linear {
                    prefill_tps: 100_000.0,
                    decode_base_ms: 0.5,
                    decode_per_req_ms: 0.0,
                },
                ..EngineParams::default()
            });

            let stop_tick = Arc::new(AtomicBool::new(false));
            let (ticker, _prime_rx) = if overhead_ms > 0.0 {
                let stop = Arc::clone(&stop_tick);
                #[expect(
                    clippy::disallowed_methods,
                    reason = "ticker task is stopped and awaited before run_case returns"
                )]
                let task = tokio::spawn(async move {
                    while !stop.load(Ordering::Relaxed) {
                        tokio::time::sleep(Duration::from_millis(1)).await;
                    }
                });
                let (prime, mut prime_rx) = req("abort-pub-prime", vec![901, 902], 1);
                engine.submit(prime);
                assert_eq!(drain_to_done(&mut prime_rx).await, (1, "length"));
                (Some(task), Some(prime_rx))
            } else {
                (None, None)
            };

            let prompt: Vec<u32> = (1..=8).collect();
            let id = format!("abort-pub-{case:?}-{overhead_ms}");
            let (request, mut rx) = req(&id, prompt.clone(), 10_000);
            engine.submit(request);
            let mut emitted = Vec::new();
            let deadline = Instant::now() + Duration::from_secs(5);
            while emitted.len() < 5 || engine.cache_len() < 3 {
                let ev = tokio::time::timeout_at(deadline, rx.recv())
                    .await
                    .expect("token before pause")
                    .expect("stream open");
                if let GenEvent::Token { token_id, .. } = ev {
                    emitted.push(token_id);
                }
            }
            engine.pause();
            engine.restart_publisher().await.expect("applied");
            let generated =
                engine.load().num_resident_tokens.expect("resident") as usize - prompt.len();
            let drain_deadline = Instant::now() + Duration::from_secs(5);
            while emitted.len() < generated {
                let ev = tokio::time::timeout_at(drain_deadline, rx.recv())
                    .await
                    .expect("drain delayed tokens")
                    .expect("stream open");
                if let GenEvent::Token { token_id, .. } = ev {
                    emitted.push(token_id);
                }
            }
            let held_blocks = engine.cache_len();
            assert!(held_blocks >= 3, "{case:?}: expected at least 3 blocks");
            let ext: Vec<u32> = prompt
                .iter()
                .copied()
                .chain(emitted[..(held_blocks - 2) * 4].iter().copied())
                .chain([99])
                .collect();
            let want_cached = (held_blocks * 4) as u32;
            assert_eq!(engine.cached_tokens_for(&ext).cached_tokens, 8);

            let abort_gen = engine.fault_status().generation;
            if matches!(case, LockCase::Snapshot) {
                engine.fault_duplicate(1);
            }
            let kv_rx = engine.shared.kv_tx.subscribe();
            let (locked_tx, locked_rx) = oneshot::channel();
            let (resume_tx, resume_rx) = {
                use std::sync::mpsc::channel;
                channel()
            };
            let shared = Arc::clone(&engine.shared);
            let holder_engine = engine.clone();
            let ext_holder = ext.clone();
            let holder = std::thread::spawn(move || {
                use std::sync::TryLockError;

                let (mut rx, mut kv_rx) = (rx, kv_rx);
                let poll = |rx: &mut mpsc::UnboundedReceiver<GenEvent>,
                            kv_rx: &mut broadcast::Receiver<Published>| {
                    let _ = locked_tx.send(());
                    let _ = resume_rx.recv();
                    let mut leaked = [false; 4];
                    let check = |rx: &mut mpsc::UnboundedReceiver<GenEvent>,
                                 kv_rx: &mut broadcast::Receiver<Published>,
                                 leaked: &mut [bool; 4]| {
                        let mut replay_contended = false;
                        if rx.try_recv().is_ok() {
                            leaked[0] = true;
                        }
                        if matches!(case, LockCase::Snapshot) {
                            while let Ok(item) = kv_rx.try_recv() {
                                if item.generation == abort_gen {
                                    leaked[1] = true;
                                }
                            }
                            if shared.faults.duplicated_total.load(Ordering::Relaxed) > 0 {
                                leaked[1] = true;
                            }
                            match shared.kv_replay.try_lock() {
                                Ok(buf) if !buf.is_empty() => leaked[2] = true,
                                Ok(_) => {}
                                Err(TryLockError::WouldBlock) => replay_contended = true,
                                Err(TryLockError::Poisoned(p)) => {
                                    if !p.into_inner().is_empty() {
                                        leaked[2] = true;
                                    }
                                }
                            }
                        }
                        if matches!(case, LockCase::KvReplay)
                            && holder_engine.load().num_running_reqs == 0
                        {
                            leaked[3] = true;
                        }
                        match case {
                            LockCase::Mirror => shared.abort_mirror_wait.load(Ordering::Acquire),
                            LockCase::KvReplay => {
                                holder_engine.cached_tokens_for(&ext_holder).cached_tokens
                                    == want_cached
                            }
                            LockCase::Snapshot => {
                                holder_engine.cached_tokens_for(&ext_holder).cached_tokens
                                    == want_cached
                                    && replay_contended
                            }
                            LockCase::Release => {
                                let snap = holder_engine.load();
                                snap.num_running_reqs == 0 && snap.num_kv_batches == 1
                            }
                        }
                    };
                    let reach_deadline = std::time::Instant::now() + Duration::from_secs(5);
                    let mut reached = false;
                    while std::time::Instant::now() < reach_deadline {
                        reached = check(rx, kv_rx, &mut leaked);
                        if reached || leaked.iter().any(|&v| v) {
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    if reached && !leaked.iter().any(|&v| v) {
                        let until = std::time::Instant::now() + Duration::from_millis(50);
                        while std::time::Instant::now() < until {
                            check(rx, kv_rx, &mut leaked);
                            if leaked.iter().any(|&v| v) {
                                break;
                            }
                            std::thread::sleep(Duration::from_millis(1));
                        }
                        check(rx, kv_rx, &mut leaked);
                    }
                    (reached, leaked)
                };
                let (reached, leaked) = match case {
                    LockCase::Mirror => {
                        let _g = shared
                            .cache_mirror
                            .read()
                            .unwrap_or_else(|p| p.into_inner());
                        poll(&mut rx, &mut kv_rx)
                    }
                    LockCase::KvReplay => {
                        let _g = shared.kv_replay.lock().unwrap_or_else(|p| p.into_inner());
                        poll(&mut rx, &mut kv_rx)
                    }
                    LockCase::Snapshot => {
                        let _g = shared.snapshot.read().unwrap_or_else(|p| p.into_inner());
                        poll(&mut rx, &mut kv_rx)
                    }
                    LockCase::Release => {
                        let _g = shared
                            .faults
                            .swap_held
                            .lock()
                            .unwrap_or_else(|p| p.into_inner());
                        poll(&mut rx, &mut kv_rx)
                    }
                };
                (reached, leaked, rx, kv_rx)
            });

            locked_rx.await.expect("holder locked");
            engine.abort(id);
            let _ = resume_tx.send(());

            let (reached, [event_leaked, kv_leaked, replay_leaked, load_leaked], mut rx, mut kv_rx) =
                tokio::task::spawn_blocking(move || holder.join().expect("holder thread"))
                    .await
                    .expect("join holder");
            stop_tick.store(true, Ordering::Relaxed);
            if let Some(task) = ticker {
                let _ = task.await;
            }
            if event_leaked || kv_leaked || replay_leaked || load_leaked {
                return Some(format!(
                    "{case:?} overhead_ms={overhead_ms}: event_leaked={event_leaked} kv_leaked={kv_leaked} replay_leaked={replay_leaked} load_leaked={load_leaked}"
                ));
            }
            if !reached {
                return Some(format!(
                    "{case:?} overhead_ms={overhead_ms}: abort did not reach held lock within 5 s"
                ));
            }

            assert_eq!(drain_to_done(&mut rx).await, (0, "abort"));
            let item = loop {
                let item = tokio::time::timeout(Duration::from_secs(5), kv_rx.recv())
                    .await
                    .expect("post-release abort KV batch")
                    .expect("broadcast open");
                if item.generation == abort_gen {
                    break item;
                }
            };
            assert_eq!(item.batch.sequence_number, 1);
            let stores = stored_events(&item.batch);
            assert_eq!(stores.len(), 1);
            assert_eq!(stores[0].group_idx, Some(1));
            if matches!(case, LockCase::Snapshot) {
                assert_eq!(engine.fault_status().duplicated_total, 1);
            }
            assert_eq!(engine.load().num_running_reqs, 0);
            assert_eq!(engine.load().num_kv_batches, 1);
            assert_eq!(engine.cached_tokens_for(&ext).cached_tokens, want_cached);
            None
        }

        let mut failures = Vec::new();
        for overhead_ms in [0.0, 12.0] {
            for case in [
                LockCase::Snapshot,
                LockCase::Mirror,
                LockCase::KvReplay,
                LockCase::Release,
            ] {
                if let Some(failure) = run_case(case, overhead_ms).await {
                    failures.push(failure);
                }
            }
        }
        assert!(
            failures.is_empty(),
            "abort events or KV batch escaped before state publish: {failures:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn reader_woken_by_abort_done_sees_published_state() {
        let engine = Engine::spawn(EngineParams {
            block_size: 4,
            prefix_cache: true,
            kv_cache_groups: vec![KvCacheGroup::full_attention(), test_group("mamba", 0)],
            timing: TimingModel::Linear {
                prefill_tps: 100_000.0,
                decode_base_ms: 0.2,
                decode_per_req_ms: 0.0,
            },
            ..EngineParams::default()
        });
        let handle = tokio::runtime::Handle::current();
        let eng = engine.clone();
        let last_ext = tokio::task::spawn_blocking(move || {
            let mut prev_blocks = 0usize;
            let mut last = (Vec::new(), 0u32);
            for i in 0..40u32 {
                let base = 70_000_000 + i * 64;
                let prompt: Vec<u32> = (base..base + 8).collect();
                let id = format!("abort-wake-{i}");
                let (request, mut rx) = req(&id, prompt.clone(), 10_000);
                eng.submit(request);
                let mut emitted = Vec::new();
                let deadline = std::time::Instant::now() + Duration::from_secs(5);
                while emitted.len() < 5 || eng.cache_len() < prev_blocks + 3 {
                    match rx.try_recv() {
                        Ok(GenEvent::Token { token_id, .. }) => emitted.push(token_id),
                        Ok(GenEvent::Done { .. }) => panic!("unexpected Done iter {i}"),
                        Err(mpsc::error::TryRecvError::Empty) => {
                            assert!(std::time::Instant::now() < deadline, "iter {i} stalled");
                            std::thread::yield_now();
                        }
                        Err(mpsc::error::TryRecvError::Disconnected) => panic!("closed"),
                    }
                }
                eng.pause();
                handle.block_on(eng.restart_publisher()).expect("applied");
                while let Ok(GenEvent::Token { token_id, .. }) = rx.try_recv() {
                    emitted.push(token_id);
                }
                let gained = eng.cache_len() - prev_blocks;
                prev_blocks = eng.cache_len();
                let ext: Vec<u32> = prompt
                    .iter()
                    .copied()
                    .chain(emitted[..(gained - 2) * 4].iter().copied())
                    .chain([99])
                    .collect();
                let want_cached = (gained * 4) as u32;
                assert_eq!(eng.cached_tokens_for(&ext).cached_tokens, 8);
                eng.fault_drop(1);
                eng.abort(id);
                let done_deadline = std::time::Instant::now() + Duration::from_secs(5);
                loop {
                    match rx.try_recv() {
                        Ok(GenEvent::Done { finish_reason, .. }) => {
                            assert_eq!(finish_reason, "abort");
                            break;
                        }
                        Ok(GenEvent::Token { .. }) => {}
                        Err(mpsc::error::TryRecvError::Empty) => {
                            assert!(
                                std::time::Instant::now() < done_deadline,
                                "iter {i} no Done"
                            );
                            std::thread::yield_now();
                        }
                        Err(mpsc::error::TryRecvError::Disconnected) => panic!("closed"),
                    }
                }
                let load = eng.load();
                assert_eq!(load.num_running_reqs, 0, "iter {i}: num_running_reqs");
                assert_eq!(load.num_kv_batches, 1, "iter {i}: num_kv_batches");
                assert_eq!(eng.in_flight(), 0, "iter {i}: in_flight");
                assert_eq!(
                    eng.cached_tokens_for(&ext).cached_tokens,
                    want_cached,
                    "iter {i}: cached_tokens_for"
                );
                assert_eq!(
                    eng.fault_status().dropped_total,
                    u64::from(i + 1),
                    "iter {i}: dropped_total"
                );
                let seq = eng
                    .shared
                    .kv_replay
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .back()
                    .map(|b| b.sequence_number);
                assert_eq!(seq, Some(1), "iter {i}: kv_replay");
                last = (ext, want_cached);
                eng.resume();
            }
            last
        })
        .await
        .expect("abort reader checks");

        let (ext, want_cached) = last_ext;
        let (probe, mut rx_p) = req("abort-wake-probe", ext, 1);
        engine.submit(probe);
        let mut got = 0;
        while let Some(ev) = tokio::time::timeout(Duration::from_secs(5), rx_p.recv())
            .await
            .expect("probe done")
        {
            if let GenEvent::Done { cached_tokens, .. } = ev {
                got = cached_tokens;
                break;
            }
        }
        assert_eq!(got, want_cached);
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
        assert!(
            engine.admit().now_or_never().is_some(),
            "admitted without a wait"
        );
        engine.fault_admit_delay_ms(150);
        let t0 = Instant::now();
        engine.admit().await;
        assert!(
            t0.elapsed() >= Duration::from_millis(150),
            "held for the delay: {:?}",
            t0.elapsed()
        );
        engine.fault_admit_delay_ms(0);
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

    fn push_req(
        st: &mut SchedulerState,
        p: &EngineParams,
        id: &str,
        tok: u32,
        len: usize,
        max_new: u32,
    ) -> mpsc::UnboundedReceiver<GenEvent> {
        let (r, rx) = req(id, vec![tok; len], max_new);
        st.enqueue(r, p);
        rx
    }

    fn run_step(st: &mut SchedulerState, p: &EngineParams) -> (Vec<String>, Duration) {
        let step = st.step(p);
        let out = (
            step.admitted.iter().map(|a| a.request_id.clone()).collect(),
            step.duration,
        );
        for (tx, ev) in step.sends {
            let _ = tx.send(ev);
        }
        out
    }

    fn plan_ahead(budget: u32) -> EngineParams {
        EngineParams {
            prefill_first: true,
            prefill_plan_ahead: true,
            ..base_params(16, 524_288, budget, 256)
        }
    }

    fn with_decoder(p: &EngineParams) -> (SchedulerState, mpsc::UnboundedReceiver<GenEvent>) {
        let mut st = SchedulerState::new();
        let mut rxd = push_req(&mut st, p, "d0", 1, 16, 8);
        run_step(&mut st, p);
        run_step(&mut st, p);
        drain_events(&mut rxd);
        (st, rxd)
    }

    #[test]
    fn prefill_plan_ahead_holds_late_arrival_across_decode_and_admits_idle_and_during_decode() {
        let (p, mut st) = (plan_ahead(8192), SchedulerState::new());
        let mut rx0 = push_req(&mut st, &p, "d0", 1, 32, 8);
        assert_eq!(run_step(&mut st, &p).0, ["d0"]);
        assert_eq!(drain_events(&mut rx0).0, 1);
        let mut rxl = push_req(&mut st, &p, "late", 2, 32, 4);
        assert!(run_step(&mut st, &p).0.is_empty());
        assert_eq!((drain_events(&mut rx0).0, drain_events(&mut rxl).0), (1, 0));
        assert_eq!(run_step(&mut st, &p).0, ["late"]);
        assert_eq!((drain_events(&mut rx0).0, drain_events(&mut rxl).0), (0, 1));
        assert!(run_step(&mut st, &p).0.is_empty());
        assert_eq!((drain_events(&mut rx0).0, drain_events(&mut rxl).0), (1, 1));
        assert!(st.planned_cutoff.is_none());
        let _ad = push_req(&mut st, &p, "after_decode", 3, 32, 2);
        assert_eq!(run_step(&mut st, &p).0, ["after_decode"]);

        let off = EngineParams {
            prefill_plan_ahead: true,
            ..Default::default()
        };
        let mut st = SchedulerState::new();
        let _a = push_req(&mut st, &off, "a", 1, 32, 4);
        assert_eq!(run_step(&mut st, &off).0, ["a"]);
        let _b = push_req(&mut st, &off, "b", 2, 32, 4);
        assert_eq!(run_step(&mut st, &off).0, ["b"]);
    }

    #[test]
    fn prefill_plan_ahead_chains_planned_prefill_passes_ahead_of_late_arrival() {
        let p = plan_ahead(64);
        let (mut st, mut rxd) = with_decoder(&p);
        let _r1 = push_req(&mut st, &p, "p1", 2, 64, 4);
        let _r2 = push_req(&mut st, &p, "p2", 3, 32, 4);
        assert_eq!(run_step(&mut st, &p).0, ["p1"]);
        assert_eq!(drain_events(&mut rxd).0, 0);
        let _rxl = push_req(&mut st, &p, "late", 4, 16, 4);
        assert_eq!(run_step(&mut st, &p).0, ["p2"]);
        assert_eq!(drain_events(&mut rxd).0, 0);
        assert_eq!(run_step(&mut st, &p).0, ["late"]);
        assert_eq!(drain_events(&mut rxd).0, 0);
        assert!(run_step(&mut st, &p).0.is_empty());
        assert_eq!(drain_events(&mut rxd).0, 1);
    }

    #[test]
    fn prefill_plan_ahead_decode_pass_with_waiting_prompts_fixes_following_prefill_pass() {
        let p = plan_ahead(256);
        let (mut st, mut rxd) = with_decoder(&p);
        let mut rx1 = push_req(&mut st, &p, "p1", 2, 32, 8);
        assert_eq!(run_step(&mut st, &p).0, ["p1"]);
        assert_eq!((drain_events(&mut rxd).0, drain_events(&mut rx1).0), (0, 1));

        let mut rx2 = push_req(&mut st, &p, "p2", 3, 32, 8);
        assert!(run_step(&mut st, &p).0.is_empty());
        assert_eq!(
            (
                drain_events(&mut rxd).0,
                drain_events(&mut rx1).0,
                drain_events(&mut rx2).0
            ),
            (1, 1, 0)
        );

        let mut rx3 = push_req(&mut st, &p, "p3", 4, 32, 8);
        assert_eq!(run_step(&mut st, &p).0, ["p2"]);
        assert_eq!(
            (
                drain_events(&mut rxd).0,
                drain_events(&mut rx1).0,
                drain_events(&mut rx2).0,
                drain_events(&mut rx3).0
            ),
            (0, 0, 1, 0)
        );

        let mut rx4 = push_req(&mut st, &p, "p4", 5, 32, 8);
        assert_eq!(run_step(&mut st, &p).0, ["p3"]);
        assert_eq!(
            (
                drain_events(&mut rxd).0,
                drain_events(&mut rx2).0,
                drain_events(&mut rx3).0,
                drain_events(&mut rx4).0
            ),
            (0, 0, 1, 0)
        );

        assert_eq!(run_step(&mut st, &p).0, ["p4"]);
        assert_eq!(
            (
                drain_events(&mut rxd).0,
                drain_events(&mut rx3).0,
                drain_events(&mut rx4).0
            ),
            (0, 0, 1)
        );

        assert!(run_step(&mut st, &p).0.is_empty());
        assert_eq!(
            (
                drain_events(&mut rxd).0,
                drain_events(&mut rx1).0,
                drain_events(&mut rx2).0,
                drain_events(&mut rx3).0,
                drain_events(&mut rx4).0
            ),
            (1, 1, 1, 1, 1)
        );
        assert!(st.planned_cutoff.is_none());
    }

    #[test]
    fn prefill_plan_ahead_empty_following_pass_admits_late_prompt_without_floor() {
        let p = EngineParams {
            timing: TimingModel::Linear {
                prefill_tps: 1000.0,
                decode_base_ms: 10.0,
                decode_per_req_ms: 0.0,
            },
            ..plan_ahead(32)
        };
        let want = Duration::from_millis(32);
        for case in 0..6u8 {
            let mut st = SchedulerState::new();
            let max_new = match case {
                0 | 3 => 1,
                5 => 2,
                _ => 4,
            };
            let rx0 = push_req(&mut st, &p, "r0", 1, 32, max_new);
            let _rxp = (case == 3).then(|| push_req(&mut st, &p, "p0", 3, 32, 2));
            assert_eq!(run_step(&mut st, &p).0, ["r0"]);
            let _rxp5 = (case == 5).then(|| {
                let rx = push_req(&mut st, &p, "p0", 3, 32, 2);
                assert!(run_step(&mut st, &p).0.is_empty());
                assert!(st.running.is_empty() && st.planned_cutoff.is_some());
                rx
            });
            match case {
                1 => assert_eq!(st.abort("r0", &p).len(), 1),
                2 => drop(rx0),
                3 | 5 => assert_eq!(st.abort("p0", &p).len(), 1),
                _ => {}
            }
            let _rxl = push_req(&mut st, &p, "late", 2, 32, 2);
            let (admitted, dur) = run_step(&mut st, &p);
            if case == 4 {
                assert!(admitted.is_empty(), "non-empty control decodes r0");
            } else {
                assert_eq!(admitted, ["late"], "case={case}");
                assert_eq!(dur, want, "case={case}");
            }
        }
    }

    #[test]
    fn prefill_plan_ahead_blocked_planned_prompt_does_not_open_pass_to_late_arrival() {
        let p_run = EngineParams {
            max_running: 1,
            ..plan_ahead(8192)
        };
        let p_kv = EngineParams {
            prefill_first: true,
            prefill_plan_ahead: true,
            ..base_params(4, 20, 8192, 4)
        };
        for (p, r0_len, p1_len, late_len) in [(p_run, 16, 16, 16), (p_kv, 12, 8, 2)] {
            let mut st = SchedulerState::new();
            let mut rx0 = push_req(&mut st, &p, "r0", 1, r0_len, 2);
            let _rxp1 = push_req(&mut st, &p, "p1", 2, p1_len, 4);
            run_step(&mut st, &p);
            drain_events(&mut rx0);
            let _rxl = push_req(&mut st, &p, "late", 3, late_len, 1);
            assert!(run_step(&mut st, &p).0.is_empty());
            assert_eq!((st.waiting.len(), drain_events(&mut rx0).0), (2, 1));
            assert!(st.planned_cutoff.is_some());
            let _rxd = push_req(&mut st, &p, "during_decode", 4, 2, 2);
            let admitted = run_step(&mut st, &p).0;
            if p.max_running == 1 {
                assert_eq!(admitted, ["p1"]);
            } else {
                assert_eq!(admitted, ["p1", "late"]);
                assert_eq!(run_step(&mut st, &p).0, ["during_decode"]);
            }
        }
    }

    #[test]
    fn prefill_plan_ahead_chunked_prefill_remainder_counts_as_waiting() {
        let p = plan_ahead(64);
        let (mut st, mut rxd) = with_decoder(&p);
        let mut rxb = push_req(&mut st, &p, "big", 2, 96, 4);
        assert_eq!(run_step(&mut st, &p).0, ["big"]);
        assert_eq!((drain_events(&mut rxd).0, drain_events(&mut rxb).0), (0, 0));
        let _rxl = push_req(&mut st, &p, "late", 3, 16, 4);
        assert!(run_step(&mut st, &p).0.is_empty());
        assert_eq!((drain_events(&mut rxd).0, drain_events(&mut rxb).0), (0, 1));
        assert_eq!(run_step(&mut st, &p).0, ["late"]);
        assert_eq!(drain_events(&mut rxd).0, 0);
        assert!(run_step(&mut st, &p).0.is_empty());
        assert_eq!((drain_events(&mut rxd).0, drain_events(&mut rxb).0), (1, 1));
    }

    #[test]
    fn prefill_plan_ahead_preemption_resume_and_abort_of_planned_prompts() {
        let p = plan_ahead(64);
        let mut st = SchedulerState::new();
        let _rx0 = push_req(&mut st, &p, "r0", 1, 16, 4);
        run_step(&mut st, &p);
        st.reset();
        let _rxl = push_req(&mut st, &p, "late", 2, 16, 2);
        let step1 = st.step(&p);
        assert!(step1.cleared && step1.admitted.is_empty());
        assert_eq!(
            (
                st.running.len(),
                st.running[0].request_id.as_str(),
                st.waiting.len()
            ),
            (1, "r0", 1)
        );
        assert_eq!(run_step(&mut st, &p).0, ["late"]);

        let p_sp = EngineParams {
            prefill_first: true,
            prefill_plan_ahead: true,
            reserve_full_isl: false,
            prefix_cache: false,
            ..base_params(4, 16, 4, 2)
        };
        let mut st = SchedulerState::new();
        let mut rxa0 = push_req(&mut st, &p_sp, "a0", 1, 8, 4);
        let _rxa1 = push_req(&mut st, &p_sp, "a1", 2, 8, 4);
        for _ in 0..3 {
            run_step(&mut st, &p_sp);
        }
        drain_events(&mut rxa0);
        run_step(&mut st, &p_sp);
        assert_eq!((st.preemptions, drain_events(&mut rxa0).0), (1, 1));
        let sp_cutoff = st.planned_cutoff.expect("resumed victim fixes next pass");
        let _rxs = push_req(&mut st, &p_sp, "during_sp", 3, 2, 2);
        assert_eq!(st.effective_cutoff(), Some(sp_cutoff));
        assert!(run_step(&mut st, &p_sp).0.is_empty());
        assert_eq!(
            st.waiting.front().expect("held").req.request_id,
            "during_sp"
        );

        let (mut st, mut rxd) = with_decoder(&p);
        let _p0 = push_req(&mut st, &p, "p0", 2, 64, 4);
        let _p1 = push_req(&mut st, &p, "p1", 3, 16, 4);
        run_step(&mut st, &p);
        assert_eq!(st.abort("p1", &p).len(), 1);
        let _rxl = push_req(&mut st, &p, "late", 4, 16, 2);
        assert!(run_step(&mut st, &p).0.is_empty());
        assert_eq!(drain_events(&mut rxd).0, 1);
        let _rxdd = push_req(&mut st, &p, "during_decode", 5, 16, 2);
        assert_eq!(run_step(&mut st, &p).0, ["late"]);
        assert_eq!(drain_events(&mut rxd).0, 0);
        assert_eq!(run_step(&mut st, &p).0, ["during_decode"]);
        assert_eq!(drain_events(&mut rxd).0, 0);

        let mut st = SchedulerState::new();
        let _p0 = push_req(&mut st, &p, "p0", 2, 64, 4);
        let _p1 = push_req(&mut st, &p, "p1", 3, 16, 4);
        let _p2 = push_req(&mut st, &p, "p2", 4, 16, 4);
        assert_eq!(run_step(&mut st, &p).0, ["p0"]);
        assert_eq!(st.abort("p1", &p).len(), 1);
        let _rxl = push_req(&mut st, &p, "late", 5, 16, 2);
        assert_eq!(run_step(&mut st, &p).0, ["p2"]);
        assert_eq!(run_step(&mut st, &p).0, ["late"]);
    }

    #[test]
    fn prefill_plan_ahead_cold_shape_hold_defers_until_admitting_pass() {
        let (p, p32, hold) = (
            plan_ahead(128),
            plan_ahead(32),
            Some(Duration::from_millis(100)),
        );
        let mut st = SchedulerState::new();
        let _rx0 = push_req(&mut st, &p, "r0", 1, 32, 4);
        assert_eq!(st.cold_shape_hold(100), hold);
        st.step(&p);
        let _rxl = push_req(&mut st, &p, "late", 2, 64, 2);
        assert_eq!((st.cold_shape_hold(100), st.longest_run), (None, 32));
        assert!(run_step(&mut st, &p).0.is_empty());
        let _rxl2 = push_req(&mut st, &p, "late2", 3, 96, 2);
        assert_eq!((st.cold_shape_hold(100), st.longest_run), (hold, 64));
        assert_eq!(run_step(&mut st, &p).0, ["late"]);
        assert_eq!((st.cold_shape_hold(100), st.longest_run), (hold, 96));
        assert_eq!(run_step(&mut st, &p).0, ["late2"]);

        let mut st = SchedulerState::new();
        let _a0 = push_req(&mut st, &p32, "a0", 1, 32, 4);
        st.cold_shape_hold(0);
        let _p1 = push_req(&mut st, &p32, "p1", 2, 64, 2);
        assert_eq!(run_step(&mut st, &p32).0, ["a0"]);
        assert_eq!(st.cold_shape_hold(100), hold);

        let mut st = SchedulerState::new();
        let _b0 = push_req(&mut st, &p32, "b0", 1, 32, 4);
        st.cold_shape_hold(0);
        st.step(&p32);
        assert_eq!(st.abort("b0", &p32).len(), 1);
        let _e = push_req(&mut st, &p32, "late_empty", 2, 64, 2);
        assert_eq!(st.cold_shape_hold(100), hold);
        assert_eq!(run_step(&mut st, &p32).0, ["late_empty"]);

        let mut st = SchedulerState::new();
        let _c0 = push_req(&mut st, &p, "c0", 1, 32, 2);
        st.cold_shape_hold(0);
        run_step(&mut st, &p);
        let rx_p = push_req(&mut st, &p, "planned", 2, 64, 1);
        assert!(run_step(&mut st, &p).0.is_empty());
        let _rx_l = push_req(&mut st, &p, "late_96", 3, 96, 1);
        assert_eq!((st.cold_shape_hold(100), st.longest_run), (hold, 64));
        drop(rx_p);
        assert_eq!(run_step(&mut st, &p).0, ["late_96"]);
        assert_eq!(st.longest_run, 96);
        let _rx_a = push_req(&mut st, &p, "after_96", 4, 96, 1);
        assert_eq!(st.cold_shape_hold(100), None);
    }

    #[tokio::test(start_paused = true)]
    async fn prefill_plan_ahead_cancellation_during_cold_shape_hold_holds_late_prompt_once() {
        let ms = Duration::from_millis;
        for clear_before_cancel in [false, true] {
            let engine = Engine::spawn(EngineParams {
                timing: TimingModel::Linear {
                    prefill_tps: 1000.0,
                    decode_base_ms: 10.0,
                    decode_per_req_ms: 0.0,
                },
                ..plan_ahead(128)
            });
            engine.fault_cold_shape_ms(100);
            let t0 = tokio::time::Instant::now();
            let (r0, mut rx0) = req("r0", vec![1; 32], 2);
            engine.submit(r0);
            tokio::time::sleep(ms(110)).await;
            let (p1, rx_p1) = req("p1", vec![2; 64], 1);
            engine.submit(p1);
            assert!(matches!(rx0.recv().await, Some(GenEvent::Token { .. })));
            assert_eq!(t0.elapsed(), ms(132));

            tokio::time::sleep(ms(3)).await;
            let (late, mut rx_late) = req("late", vec![3; 96], 1);
            engine.submit(late);
            assert!(matches!(rx0.recv().await, Some(GenEvent::Token { .. })));
            assert!(matches!(rx0.recv().await, Some(GenEvent::Done { .. })));
            assert_eq!(t0.elapsed(), ms(142));

            tokio::time::sleep(ms(50)).await;
            if clear_before_cancel {
                engine.fault_cold_shape_ms(0);
            }
            drop(rx_p1);
            assert!(matches!(rx_late.recv().await, Some(GenEvent::Token { .. })));
            assert!(matches!(rx_late.recv().await, Some(GenEvent::Done { .. })));
            let want_late = if clear_before_cancel {
                ms(338)
            } else {
                ms(438)
            };
            assert_eq!(
                t0.elapsed(),
                want_late,
                "clear_before_cancel={clear_before_cancel}"
            );

            engine.fault_cold_shape_ms(100);
            let t_after = tokio::time::Instant::now();
            let (after, mut rx_after) = req("after", vec![4; 96], 1);
            engine.submit(after);
            assert!(matches!(
                rx_after.recv().await,
                Some(GenEvent::Token { .. })
            ));
            assert!(matches!(rx_after.recv().await, Some(GenEvent::Done { .. })));
            assert_eq!(
                t_after.elapsed(),
                ms(96),
                "clear_before_cancel={clear_before_cancel}: 96-token shape already ran"
            );
        }
    }

    #[tokio::test(start_paused = true)]
    async fn prefill_plan_ahead_pause_between_passes_keeps_plan() {
        let ms = Duration::from_millis;
        let engine = Engine::spawn(EngineParams {
            timing: TimingModel::Linear {
                prefill_tps: 1000.0,
                decode_base_ms: 80.0,
                decode_per_req_ms: 0.0,
            },
            ..plan_ahead(100)
        });
        let (r0, mut rx0) = req("r0", vec![1; 100], 4);
        engine.submit(r0);
        tokio::task::yield_now().await;
        engine.pause();
        assert!(matches!(rx0.recv().await, Some(GenEvent::Token { .. })));

        let (late, mut rxl) = req("late", vec![2; 40], 2);
        engine.submit(late);
        tokio::time::sleep(ms(500)).await;
        assert!(rx0.try_recv().is_err() && rxl.try_recv().is_err());

        let resumed = tokio::time::Instant::now();
        engine.resume();
        assert!(matches!(rx0.recv().await, Some(GenEvent::Token { .. })));
        assert_eq!(resumed.elapsed(), ms(80));
        assert!(rxl.try_recv().is_err());
        assert!(matches!(rxl.recv().await, Some(GenEvent::Token { .. })));
        assert_eq!(resumed.elapsed(), ms(120));
        assert!(rx0.try_recv().is_err());
    }

    #[test]
    fn prefill_plan_ahead_bounded_to_at_most_one_extra_pass_on_seeded_sweep() {
        let run = |p: &EngineParams, arr: &[(usize, Vec<u32>, u32)]| -> Vec<(usize, usize)> {
            let (mut st, mut rxs, mut next) = (SchedulerState::new(), Vec::new(), 0);
            let (mut admit, mut first) = (vec![usize::MAX; arr.len()], vec![usize::MAX; arr.len()]);
            for pass in 0..800 {
                while next < arr.len() && arr[next].0 == pass {
                    let (r, rx) = req(&format!("r{next}"), arr[next].1.clone(), arr[next].2);
                    st.enqueue(r, p);
                    rxs.push((next, rx));
                    next += 1;
                }
                for id in run_step(&mut st, p).0 {
                    admit[id[1..].parse::<usize>().expect("index")] = pass;
                }
                for (idx, rx) in &mut rxs {
                    if first[*idx] == usize::MAX && drain_events(rx).0 > 0 {
                        first[*idx] = pass;
                    }
                }
                if next == arr.len() && st.is_idle() {
                    break;
                }
            }
            assert!(st.is_idle());
            admit.into_iter().zip(first).collect()
        };
        for prefix_cache in [false, true] {
            for budget in [4u32, 12, 32] {
                let off = EngineParams {
                    prefix_cache,
                    prefill_first: true,
                    ..base_params(4, 4096, budget, 64)
                };
                let on = EngineParams {
                    prefill_plan_ahead: true,
                    ..off.clone()
                };
                let mut delayed = 0usize;
                for seed in 0..60u64 {
                    let mut s = seed ^ (u64::from(budget) << 16) ^ u64::from(prefix_cache);
                    let mut arr: Vec<_> = (0..4 + rng_next(&mut s, 8))
                        .map(|i| {
                            let len = 1 + rng_next(&mut s, (budget as usize) * 2);
                            let sh = prefix_cache && rng_next(&mut s, 2) == 0;
                            let pr = (0..len as u32)
                                .map(|k| {
                                    if sh && k < 8 {
                                        100 + k
                                    } else {
                                        10_000 * (i as u32 + 1) + k
                                    }
                                })
                                .collect();
                            (rng_next(&mut s, 10), pr, 1 + rng_next(&mut s, 5) as u32)
                        })
                        .collect();
                    arr.sort_by_key(|a| a.0);
                    for (i, ((admit_off, first_off), (admit_on, first_on))) in
                        run(&off, &arr).into_iter().zip(run(&on, &arr)).enumerate()
                    {
                        assert!(
                            admit_on <= admit_off + 1 && first_on <= first_off + 1,
                            "cache={prefix_cache} budget={budget} seed={seed} req={i}: ({admit_off},{first_off}) -> ({admit_on},{first_on})"
                        );
                        delayed += usize::from(admit_on == admit_off + 1);
                    }
                }
                assert!(delayed > 0, "cache={prefix_cache} budget={budget}");
            }
        }
    }

    fn run_and_verify(
        st: &mut SchedulerState,
        p: &EngineParams,
        mut arrivals: Vec<(usize, NewRequest)>,
        mut receivers: Vec<(u32, u32, mpsc::UnboundedReceiver<GenEvent>)>,
        max_passes: usize,
        context: &str,
    ) {
        let mut counts = vec![0u32; receivers.len()];
        let mut done = vec![false; receivers.len()];
        let mut pass = 0;
        while (!arrivals.is_empty() || !st.is_idle()) && pass < max_passes {
            let mut later = Vec::new();
            for (at, r) in arrivals.drain(..) {
                if at <= pass {
                    st.enqueue(r, p);
                } else {
                    later.push((at, r));
                }
            }
            arrivals = later;
            let step = st.step(p);
            for (tx, ev) in step.sends {
                let _ = tx.send(ev);
            }
            for (idx, (prompt_len, max_new, rx)) in receivers.iter_mut().enumerate() {
                while let Ok(ev) = rx.try_recv() {
                    match ev {
                        GenEvent::Token { .. } => {
                            assert!(!done[idx], "{context}: token after Done for req {idx}");
                            counts[idx] += 1;
                        }
                        GenEvent::Done {
                            finish_reason,
                            prompt_tokens,
                            completion_tokens,
                            ..
                        } => {
                            assert!(!done[idx], "{context}: duplicate Done for req {idx}");
                            assert_eq!(finish_reason, "length", "{context}: req {idx}");
                            assert_eq!(prompt_tokens, *prompt_len, "{context}: req {idx}");
                            assert_eq!(completion_tokens, *max_new, "{context}: req {idx}");
                            done[idx] = true;
                        }
                    }
                }
            }
            pass += 1;
        }
        assert!(
            arrivals.is_empty() && st.is_idle(),
            "{context}: did not drain within {max_passes} passes (running={}, waiting={}, preemptions={})",
            st.running.len(),
            st.waiting.len(),
            st.preemptions
        );
        for (idx, (_, max_new, _)) in receivers.iter().enumerate() {
            assert!(done[idx], "{context}: req {idx} missing Done");
            assert_eq!(counts[idx], *max_new, "{context}: req {idx} token count");
        }
        assert_eq!(
            st.pool.referenced(),
            0,
            "{context}: leaked referenced blocks"
        );
        assert_eq!(
            st.pool.allocated as usize,
            st.pool.cached(),
            "{context}: leaked anonymous blocks"
        );
    }

    #[test]
    fn prefill_first_without_full_isl_drains_with_prefix_cache() {
        let p = EngineParams {
            block_size: 4,
            kv_capacity_tokens: 16,
            max_batched_tokens: 3,
            max_running: 2,
            prefill_first: true,
            reserve_full_isl: false,
            prefix_cache: true,
            ..Default::default()
        };
        let mut st = SchedulerState::new();
        let (r0, rx0) = req("r0", (1..=9).collect(), 3);
        let (r1, rx1) = req("r1", (100..106).collect(), 3);
        run_and_verify(
            &mut st,
            &p,
            vec![(0, r0), (0, r1)],
            vec![(9, 3, rx0), (6, 3, rx1)],
            200,
            "variant_a_prefix_cache",
        );
        assert!(st.preemptions >= 1);
    }

    #[test]
    fn prefill_first_without_full_isl_drains_without_prefix_cache() {
        let p = EngineParams {
            block_size: 4,
            kv_capacity_tokens: 16,
            max_batched_tokens: 4,
            max_running: 2,
            prefill_first: true,
            reserve_full_isl: false,
            prefix_cache: false,
            ..Default::default()
        };
        let mut st = SchedulerState::new();
        let (r0, rx0) = req("r0", (1..=8).collect(), 4);
        let (r1, rx1) = req("r1", (100..108).collect(), 4);
        run_and_verify(
            &mut st,
            &p,
            vec![(0, r0), (0, r1)],
            vec![(8, 4, rx0), (8, 4, rx1)],
            200,
            "variant_b_no_prefix_cache",
        );
        assert!(st.preemptions >= 1);
    }

    #[test]
    fn prefill_first_self_preemption_decodes_instead_of_readmitting() {
        let p = EngineParams {
            block_size: 4,
            kv_capacity_tokens: 16,
            max_batched_tokens: 4,
            max_running: 2,
            prefill_first: true,
            reserve_full_isl: false,
            prefix_cache: false,
            ..Default::default()
        };
        let mut st = SchedulerState::new();
        let (r0, mut rx0) = req("r0", (1..=8).collect(), 4);
        let (r1, _rx1) = req("r1", (100..108).collect(), 4);
        st.enqueue(r0, &p);
        st.enqueue(r1, &p);
        for _ in 0..3 {
            let step = st.step(&p);
            for (tx, ev) in step.sends {
                let _ = tx.send(ev);
            }
        }
        while rx0.try_recv().is_ok() {}
        let step = st.step(&p);
        for (tx, ev) in step.sends {
            let _ = tx.send(ev);
        }
        assert_eq!(st.preemptions, 1);
        assert_eq!((st.running.len(), st.waiting.len()), (1, 1));
        assert!(
            matches!(rx0.try_recv(), Ok(GenEvent::Token { .. })),
            "decoder advances in the pass where the prefiller self-preempts"
        );
    }

    #[test]
    fn self_preemption_skips_waiting_admission_without_prefill_first() {
        let p = EngineParams {
            block_size: 4,
            kv_capacity_tokens: 16,
            max_batched_tokens: 4,
            max_running: 2,
            reserve_full_isl: false,
            prefix_cache: false,
            ..Default::default()
        };
        let mut st = SchedulerState::new();
        let (r0, _rx0) = req("r0", (1..=8).collect(), 4);
        let (r1, _rx1) = req("r1", (100..108).collect(), 4);
        st.enqueue(r0, &p);
        st.enqueue(r1, &p);
        for _ in 0..4 {
            st.step(&p);
        }
        assert_eq!(st.preemptions, 1);
        assert_eq!((st.running.len(), st.waiting.len()), (1, 1));
    }

    #[test]
    fn prefill_first_without_full_isl_seeded_sweep_drains() {
        struct Rng(u64);
        impl Rng {
            fn next(&mut self) -> u64 {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                self.0
            }
            fn range(&mut self, lo: u32, hi: u32) -> u32 {
                lo + (self.next() % u64::from(hi - lo + 1)) as u32
            }
        }

        let configs = [
            (4u32, 16u64, 4u32, 4usize, false),
            (4, 16, 3, 2, true),
            (4, 16, 2, 4, true),
            (4, 16, 1, 3, false),
            (4, 24, 5, 4, false),
            (8, 32, 4, 3, true),
            (8, 32, 8, 4, false),
        ];

        let configs: Vec<_> = configs
            .into_iter()
            .flat_map(|(b, k, m, r, c)| [(b, k, m, r, c, false), (b, k, m, r, c, true)])
            .collect();

        for (
            cfg_idx,
            &(
                block_size,
                kv_capacity_tokens,
                max_batched_tokens,
                max_running,
                prefix_cache,
                prefill_plan_ahead,
            ),
        ) in configs.iter().enumerate()
        {
            let p = EngineParams {
                block_size,
                kv_capacity_tokens,
                max_batched_tokens,
                max_running,
                prefill_first: true,
                prefill_plan_ahead,
                reserve_full_isl: false,
                prefix_cache,
                ..Default::default()
            };
            let max_total_tokens = kv_capacity_tokens as u32;
            let shared_prefix: Vec<u32> = (1..=(2 * block_size)).collect();
            let mut cfg_preemptions = 0u64;
            for seed in 0..30u64 {
                let mut rng =
                    Rng((cfg_idx as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (seed + 1));
                let n_reqs = rng.range(2, 6) as usize;
                let mut st = SchedulerState::new();
                let mut arrivals = Vec::with_capacity(n_reqs);
                let mut receivers = Vec::with_capacity(n_reqs);
                for idx in 0..n_reqs {
                    let prompt_len =
                        rng.range(1, max_total_tokens.saturating_sub(block_size).max(1));
                    let max_new_cap = max_total_tokens.saturating_sub(prompt_len).min(8);
                    let max_new = rng.range(0, max_new_cap);
                    let mut prompt = Vec::with_capacity(prompt_len as usize);
                    if prefix_cache && rng.range(0, 1) == 1 {
                        prompt.extend(shared_prefix.iter().take(prompt_len as usize).copied());
                    }
                    let base = (idx as u32 + 1) * 1000 + (seed as u32) * 17;
                    while prompt.len() < prompt_len as usize {
                        prompt.push(base + prompt.len() as u32);
                    }
                    let arrive_at = if idx < 2 { 0 } else { rng.range(0, 6) as usize };
                    let (r, rx) = req(&format!("r{idx}"), prompt, max_new);
                    arrivals.push((arrive_at, r));
                    receivers.push((prompt_len, max_new, rx));
                }
                let ctx = format!("cfg={cfg_idx} seed={seed}");
                run_and_verify(&mut st, &p, arrivals, receivers, 600, &ctx);
                cfg_preemptions += st.preemptions;
            }
            assert!(cfg_preemptions > 0, "cfg={cfg_idx}: no seed preempted");
        }
    }

    fn drain_events(
        rx: &mut mpsc::UnboundedReceiver<GenEvent>,
    ) -> (u32, Option<(&'static str, u32, u32)>) {
        let mut tokens = 0;
        let mut done = None;
        while let Ok(ev) = rx.try_recv() {
            match ev {
                GenEvent::Token { .. } => tokens += 1,
                GenEvent::Done {
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                    ..
                } => {
                    assert!(done.is_none(), "expected a single Done event");
                    done = Some((finish_reason, prompt_tokens, completion_tokens));
                }
            }
        }
        (tokens, done)
    }

    #[test]
    fn empty_prompt_prefill_first_does_not_preempt_finished_request() {
        for prefix_cache in [false, true] {
            let p = EngineParams {
                block_size: 4,
                kv_capacity_tokens: 8,
                max_batched_tokens: 16,
                max_running: 2,
                prefill_first: true,
                prefix_cache,
                ..Default::default()
            };
            let mut st = SchedulerState::new();
            let (r0, mut rx0) = req("r0", vec![1, 2, 3], 3);
            st.enqueue(r0, &p);
            for (tx, ev) in st.step(&p).sends {
                let _ = tx.send(ev);
            }
            let (r1, mut rx1) = req("r1", vec![], 1);
            st.enqueue(r1, &p);
            for _ in 0..32 {
                for (tx, ev) in st.step(&p).sends {
                    let _ = tx.send(ev);
                }
                if st.is_idle() {
                    break;
                }
            }
            assert!(st.is_idle(), "prefix_cache={prefix_cache}: drained");
            assert_eq!(
                drain_events(&mut rx1),
                (1, Some(("length", 0, 1))),
                "prefix_cache={prefix_cache}: r1 must emit exactly max_new=1 token"
            );
            assert_eq!(
                st.preemptions, 0,
                "prefix_cache={prefix_cache}: finished request was preempted"
            );
            assert_eq!(
                drain_events(&mut rx0),
                (3, Some(("length", 3, 3))),
                "prefix_cache={prefix_cache}: r0 must emit its 3 tokens"
            );
        }
    }

    #[test]
    fn empty_prompt_prefill_first_keeps_cache_mirror_synced() {
        let p = EngineParams {
            block_size: 1,
            kv_capacity_tokens: 3,
            max_batched_tokens: 16,
            max_running: 2,
            prefill_first: true,
            prefix_cache: true,
            ..Default::default()
        };
        let mut st = SchedulerState::new();
        let mut mirror: KeyMap<u8> = KeyMap::default();
        let check = |pass: usize, st: &SchedulerState, step: &Step, mirror: &mut KeyMap<u8>| {
            apply_mirror(mirror, step.cleared, &step.evicted, &step.inserted);
            assert_eq!(
                mirror.len(),
                st.pool.refs.len(),
                "pass {pass}: mirror size diverged from pool.refs"
            );
            for k in st.pool.refs.keys() {
                assert!(
                    mirror.contains_key(k),
                    "pass {pass}: mirror missing pool key {k}"
                );
            }
            for (key, _) in &step.inserted {
                assert!(
                    !step.evicted.contains(key),
                    "pass {pass}: key {key} reported in both inserted and evicted"
                );
            }
        };

        let (r0, mut rx0) = req("r0", vec![1], 3);
        st.enqueue(r0, &p);
        let step = st.step(&p);
        check(0, &st, &step, &mut mirror);
        for (tx, ev) in step.sends {
            let _ = tx.send(ev);
        }

        let (r1, mut rx1) = req("r1", vec![], 2);
        st.enqueue(r1, &p);
        for pass in 1..32 {
            let step = st.step(&p);
            check(pass, &st, &step, &mut mirror);
            for (tx, ev) in step.sends {
                let _ = tx.send(ev);
            }
            if st.is_idle() {
                break;
            }
        }
        assert!(st.is_idle());
        assert_eq!(drain_events(&mut rx0), (3, Some(("length", 1, 3))));
        assert_eq!(drain_events(&mut rx1), (2, Some(("length", 0, 2))));
    }

    #[test]
    fn empty_prompt_zero_limit_prefill_first_is_not_preempted() {
        let p = EngineParams {
            block_size: 4,
            kv_capacity_tokens: 4,
            max_batched_tokens: 16,
            max_running: 2,
            prefill_first: true,
            prefix_cache: false,
            ..Default::default()
        };
        let mut st = SchedulerState::new();
        let (r0, mut rx0) = req("r0", vec![1, 2, 3], 3);
        st.enqueue(r0, &p);
        for (tx, ev) in st.step(&p).sends {
            let _ = tx.send(ev);
        }

        let (r1, mut rx1) = req("r1", vec![], 0);
        st.enqueue(r1, &p);
        for (tx, ev) in st.step(&p).sends {
            let _ = tx.send(ev);
        }
        assert_eq!(
            st.preemptions, 0,
            "zero-limit empty prompt finished in pass 1 and must not be preempted"
        );
        assert_eq!(
            drain_events(&mut rx1),
            (0, Some(("length", 0, 0))),
            "r1 must finish in its admission pass with zero tokens"
        );

        for _ in 0..16 {
            for (tx, ev) in st.step(&p).sends {
                let _ = tx.send(ev);
            }
            if st.is_idle() {
                break;
            }
        }
        assert!(st.is_idle());
        assert_eq!(drain_events(&mut rx0), (3, Some(("length", 3, 3))));
    }

    #[test]
    fn empty_prompt_prefill_first_emits_at_most_one_token_per_pass() {
        let p = EngineParams {
            kv_capacity_tokens: 64,
            prefill_first: true,
            ..Default::default()
        };
        let mut st = SchedulerState::new();
        let (r1, mut rx1) = req("r1", vec![], 3);
        st.enqueue(r1, &p);
        let mut passes = 0;
        let mut total_tokens = 0;
        let mut done = None;
        for _ in 0..16 {
            let step = st.step(&p);
            passes += 1;
            for (tx, ev) in step.sends {
                let _ = tx.send(ev);
            }
            let (toks, d) = drain_events(&mut rx1);
            assert!(
                toks <= 1,
                "pass {passes} emitted {toks} tokens for one request"
            );
            total_tokens += toks;
            if d.is_some() {
                done = d;
            }
            if st.is_idle() {
                break;
            }
        }
        assert!(st.is_idle());
        assert_eq!(passes, 3);
        assert_eq!(total_tokens, 3);
        assert_eq!(done, Some(("length", 0, 3)));
    }

    #[test]
    fn same_pass_evict_and_reinsert_reports_disjoint_mirror_delta() {
        let p = EngineParams {
            block_size: 2,
            kv_capacity_tokens: 6,
            max_batched_tokens: 16,
            max_running: 2,
            prefix_cache: true,
            prefill_first: false,
            ..Default::default()
        };
        let mut st = SchedulerState::new();
        let mut mirror_evict_first: KeyMap<u8> = KeyMap::default();
        let mut mirror_insert_first: KeyMap<u8> = KeyMap::default();

        let (r0, _rx0) = req("r0", vec![1, 2], 0);
        st.enqueue(r0, &p);
        let step0 = st.step(&p);
        let k12 = step0.inserted[0].0;
        apply_mirror(
            &mut mirror_evict_first,
            step0.cleared,
            &step0.evicted,
            &step0.inserted,
        );
        apply_mirror(
            &mut mirror_insert_first,
            step0.cleared,
            &step0.evicted,
            &step0.inserted,
        );

        let (r_pad, _rx_pad) = req("pad", vec![9, 10], 0);
        st.enqueue(r_pad, &p);
        let step1 = st.step(&p);
        apply_mirror(
            &mut mirror_evict_first,
            step1.cleared,
            &step1.evicted,
            &step1.inserted,
        );
        apply_mirror(
            &mut mirror_insert_first,
            step1.cleared,
            &step1.evicted,
            &step1.inserted,
        );

        let (r1, _rx1) = req("r1", vec![3, 4, 5, 6], 0);
        let (r2, _rx2) = req("r2", vec![1, 2], 0);
        st.enqueue(r1, &p);
        st.enqueue(r2, &p);
        let step2 = st.step(&p);

        assert!(st.pool.refs.contains_key(&k12), "r2 re-inserted k12");
        assert!(
            step2.inserted.iter().any(|(k, _)| *k == k12),
            "re-inserted key stays in step.inserted"
        );
        assert!(
            !step2.evicted.contains(&k12),
            "re-inserted key must not also be reported in step.evicted"
        );
        apply_mirror(
            &mut mirror_evict_first,
            step2.cleared,
            &step2.evicted,
            &step2.inserted,
        );
        mirror_insert_first.extend(step2.inserted.iter().copied());
        for k in &step2.evicted {
            mirror_insert_first.remove(k);
        }
        assert_eq!(mirror_evict_first.len(), st.pool.refs.len());
        assert_eq!(mirror_insert_first.len(), st.pool.refs.len());
        for k in st.pool.refs.keys() {
            assert!(mirror_evict_first.contains_key(k));
            assert!(mirror_insert_first.contains_key(k));
        }
    }

    #[test]
    fn resumed_request_at_output_limit_does_not_sample_extra_token() {
        for budget in [16, 2] {
            let p = EngineParams {
                block_size: 4,
                kv_capacity_tokens: 16,
                max_batched_tokens: budget,
                prefix_cache: false,
                ..Default::default()
            };
            let mut st = SchedulerState::new();
            let (r, mut rx) = req("resumed", vec![1, 2, 3, 4], 1);
            st.enqueue(r, &p);
            st.waiting.front_mut().expect("queued").resume = Some(Resume {
                generated: 1,
                output_ids: vec![100],
                cached_tokens: 0,
                token_seed: 0,
            });
            for _ in 0..16 {
                for (tx, ev) in st.step(&p).sends {
                    let _ = tx.send(ev);
                }
                if st.is_idle() {
                    break;
                }
            }
            assert!(st.is_idle(), "budget={budget}: drained");
            assert_eq!(
                drain_events(&mut rx),
                (0, Some(("length", 4, 1))),
                "budget={budget}: already-reached max_new must emit no extra token"
            );
        }
    }

    #[test]
    fn empty_prompt_prefill_first_drains_after_self_preemption() {
        for prefix_cache in [false, true] {
            for r1_max_new in [1u32, 2] {
                let p = EngineParams {
                    block_size: 4,
                    kv_capacity_tokens: 8,
                    max_batched_tokens: 3,
                    max_running: 2,
                    prefill_first: true,
                    reserve_full_isl: false,
                    prefix_cache,
                    ..Default::default()
                };
                let mut st = SchedulerState::new();
                let (r0, rx0) = req("r0", vec![1], 2);
                let (r1, rx1) = req("r1", vec![], r1_max_new);
                let (r2, rx2) = req("r2", vec![1, 2, 3, 4], 1);
                let ctx = format!("prefix_cache={prefix_cache} r1_max_new={r1_max_new}");
                run_and_verify(
                    &mut st,
                    &p,
                    vec![(0, r0), (1, r1), (1, r2)],
                    vec![(1, 2, rx0), (0, r1_max_new, rx1), (4, 1, rx2)],
                    32,
                    &ctx,
                );
                if r1_max_new == 1 {
                    assert!(
                        st.preemptions >= 1,
                        "{ctx}: expected r2 to self-preempt before draining"
                    );
                }
            }
        }
    }

    fn rng_next(state: &mut u64, n: usize) -> usize {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) as usize) % n
    }

    #[derive(Default)]
    struct PropReq {
        id: String,
        arrive: usize,
        prompt: Vec<u32>,
        max_new: u32,
        abort_at: Option<usize>,
        drop_at: Option<usize>,
        rx: Option<mpsc::UnboundedReceiver<GenEvent>>,
        tokens: Vec<u32>,
        cached: Option<u32>,
        done: Option<&'static str>,
        aborted: bool,
        dropped: bool,
    }

    const COV_REMOVED: u16 = 1 << 0;
    const COV_CLEARED: u16 = 1 << 1;
    const COV_CACHED: u16 = 1 << 2;
    const COV_OVER_CAP: u16 = 1 << 3;
    const COV_ABORT: u16 = 1 << 4;
    const COV_DROP: u16 = 1 << 5;
    const COV_ZERO_NEW: u16 = 1 << 6;
    const COV_PREEMPT: u16 = 1 << 7;
    const COV_EMPTY_PROMPT: u16 = 1 << 8;
    const COV_GAINED: u16 = 1 << 9;
    const COV_DECODE_DELAYED: u16 = 1 << 10;
    const COV_LAST_TOKEN_BLOCK: u16 = 1 << 11;

    #[derive(Debug, PartialEq)]
    enum Delivered {
        Token(u32),
        Done(&'static str),
    }

    #[derive(Debug, PartialEq)]
    struct ReqOutcome {
        id: String,
        tokens: Vec<u32>,
        done: Option<&'static str>,
        cached: Option<u32>,
    }

    #[derive(Debug, PartialEq)]
    struct PropTrace {
        batches: Vec<(usize, u64, Vec<common::KvCacheEvent>)>,
        deliveries: Vec<(usize, String, Delivered)>,
        outcomes: Vec<ReqOutcome>,
        preemptions: u64,
        passes: usize,
    }

    impl PropReq {
        fn drain(
            &mut self,
            pass: usize,
            p: &EngineParams,
            cov: &mut u16,
            deliveries: &mut Vec<(usize, String, Delivered)>,
            ctx: &str,
        ) -> u32 {
            let bs = p.block_size.max(1);
            let mut step_toks = 0u32;
            let Some(rx) = self.rx.as_mut() else {
                return 0;
            };
            while let Ok(ev) = rx.try_recv() {
                assert!(
                    self.done.is_none(),
                    "{ctx}: event after Done for {}",
                    self.id
                );
                let (pt, ct) = match ev {
                    GenEvent::Token {
                        token_id,
                        prompt_tokens,
                        cached_tokens,
                        ..
                    } => {
                        step_toks += 1;
                        self.tokens.push(token_id);
                        deliveries.push((pass, self.id.clone(), Delivered::Token(token_id)));
                        assert!(
                            self.tokens.len() <= self.max_new as usize,
                            "{ctx}: {} emitted {} tokens past max_new {}",
                            self.id,
                            self.tokens.len(),
                            self.max_new
                        );
                        (prompt_tokens, cached_tokens)
                    }
                    GenEvent::Done {
                        finish_reason,
                        prompt_tokens,
                        completion_tokens,
                        cached_tokens,
                        ..
                    } => {
                        assert_eq!(
                            completion_tokens,
                            self.tokens.len() as u32,
                            "{ctx}: completion_tokens mismatch for {}",
                            self.id
                        );
                        match finish_reason {
                            "length" => {
                                assert!(!self.aborted, "{ctx}: aborted {} got length", self.id);
                                assert_eq!(
                                    completion_tokens, self.max_new,
                                    "{ctx}: {} finished early",
                                    self.id
                                );
                                *cov |= u16::from(self.max_new == 0) * COV_ZERO_NEW;
                                *cov |= u16::from(self.prompt.is_empty()) * COV_EMPTY_PROMPT;
                            }
                            "abort" => assert!(self.aborted, "{ctx}: unexpected abort {}", self.id),
                            other => panic!("{ctx}: unexpected finish_reason {other}"),
                        }
                        self.done = Some(finish_reason);
                        deliveries.push((pass, self.id.clone(), Delivered::Done(finish_reason)));
                        (prompt_tokens, cached_tokens)
                    }
                };
                let step = p.prefix_hit_step.unwrap_or(bs);
                let lim = if p.prefix_cache && pt > 0 {
                    ((pt - 1) / step) * step
                } else {
                    0
                };
                assert_eq!(
                    pt,
                    self.prompt.len() as u32,
                    "{ctx}: prompt_tokens mismatch for {}",
                    self.id
                );
                assert!(
                    ct % step == 0 && ct <= lim,
                    "{ctx}: cached_tokens {ct} out of range (step={step}, max={lim}) for {}",
                    self.id
                );
                assert!(
                    self.cached.replace(ct).is_none_or(|x| x == ct),
                    "{ctx}: cached_tokens changed for {}",
                    self.id
                );
                *cov |= u16::from(ct > 0) * COV_CACHED;
            }
            assert!(
                step_toks <= 1,
                "{ctx}: {} emitted {step_toks} tokens in one pass",
                self.id
            );
            step_toks
        }
    }

    fn gen_workload(
        mut s: u64,
        bs: usize,
        max_p: usize,
        max_n: u32,
    ) -> (Vec<PropReq>, Option<usize>) {
        let reqs = (0..3 + rng_next(&mut s, 9))
            .map(|idx| {
                let arrive = rng_next(&mut s, 7);
                let len = match rng_next(&mut s, 10) {
                    0 => 0,
                    1..=3 => {
                        let m = 1 + rng_next(&mut s, (max_p / bs.max(1)).max(1));
                        (m * bs + rng_next(&mut s, 3))
                            .saturating_sub(1)
                            .clamp(1, max_p)
                    }
                    _ => 1 + rng_next(&mut s, max_p),
                };
                let prompt: Vec<u32> = if rng_next(&mut s, 3) < 2 {
                    let (shared, stem) = (
                        rng_next(&mut s, len + 1),
                        1_000 * (1 + rng_next(&mut s, 3) as u32),
                    );
                    (0..shared as u32)
                        .map(|i| stem + i)
                        .chain((shared..len).map(|_| 50_000 + rng_next(&mut s, 200) as u32))
                        .collect()
                } else {
                    (0..len as u32)
                        .map(|i| 100_000 + (idx as u32) * 1_000 + i)
                        .collect()
                };
                let max_new = match rng_next(&mut s, 8) {
                    0 => 0,
                    1 => 1,
                    _ => 2 + rng_next(&mut s, max_n.saturating_sub(1).max(1) as usize) as u32,
                };
                let (abort_at, drop_at) = match rng_next(&mut s, 10) {
                    0 => (Some(arrive + rng_next(&mut s, 6)), None),
                    1 => (None, Some(arrive + rng_next(&mut s, 6))),
                    _ => (None, None),
                };
                PropReq {
                    id: format!("req-{idx}"),
                    arrive,
                    prompt,
                    max_new,
                    abort_at,
                    drop_at,
                    ..Default::default()
                }
            })
            .collect();
        (
            reqs,
            (rng_next(&mut s, 5) == 0).then(|| 1 + rng_next(&mut s, 8)),
        )
    }

    fn verify_pool(st: &SchedulerState, p: &EngineParams, ctx: &str) -> bool {
        let (pool, bs) = (&st.pool, p.block_size.max(1));
        assert_eq!(pool.free_lru.len(), pool.tick_of.len(), "{ctx}: lru len");
        let lru = pool
            .free_lru
            .iter()
            .all(|&(t, h)| pool.tick_of.get(&h) == Some(&t) && pool.refs.get(&h) == Some(&0));
        assert!(lru, "{ctx}: free_lru/tick_of/refs mismatch");
        let part = st.running.iter().filter(|r| r.partial).count() as u64;
        if p.prefix_cache {
            let mut want: KeyMap<u32> = KeyMap::default();
            for h in st.running.iter().flat_map(|r| r.held.iter().copied()) {
                *want.entry(h).or_default() += 1;
            }
            for (&h, &r) in &pool.refs {
                assert_eq!(r, want.get(&h).copied().unwrap_or(0), "{ctx}: ref {h}");
                assert_eq!(r == 0, pool.tick_of.contains_key(&h), "{ctx}: lru {h}");
            }
            assert!(
                want.iter().all(|(h, w)| pool.refs.get(h) == Some(w)),
                "{ctx}: running held block missing from pool.refs"
            );
            assert_eq!(
                pool.allocated,
                pool.refs.len() as u64 + part,
                "{ctx}: allocated != cached + partial blocks"
            );
        } else {
            assert!(
                pool.refs.is_empty() && pool.free_lru.is_empty(),
                "{ctx}: cache structures non-empty with prefix_cache=false"
            );
            let held: u64 = st.running.iter().map(|r| r.held.len() as u64).sum::<u64>() + part;
            assert_eq!(pool.allocated, held, "{ctx}: anonymous allocated mismatch");
        }
        let (cap, used) = (p.capacity_blocks(), pool.referenced());
        // A lone request that cannot fit is over-allocated rather than deadlocked.
        let lim = if st.running.len() == 1 {
            cap.max(blocks_for(st.running[0].seq_len(), bs))
        } else {
            cap
        };
        assert!(
            used <= lim,
            "{ctx}: referenced blocks {used} exceeded limit {lim} (running={})",
            st.running.len()
        );
        assert!(
            st.running.len() <= p.max_running,
            "{ctx}: running {} exceeded max_running {}",
            st.running.len(),
            p.max_running
        );
        assert_eq!(
            st.held_ids.values().sum::<usize>(),
            st.in_flight(),
            "{ctx}: held_ids count != in_flight"
        );
        used > cap
    }

    fn run_prop(
        label: &str,
        seed: u64,
        p: &EngineParams,
        shape: (usize, u32, usize),
    ) -> (PropTrace, u16) {
        let (bs, (max_p, max_n, max_passes)) = (p.block_size.max(1), shape);
        let (mut reqs, reset_pass) = gen_workload(seed, bs as usize, max_p, max_n);
        let main_idx = p
            .kv_cache_groups
            .iter()
            .position(|g| KvCacheGroup::MAIN_KINDS.contains(&g.kind.as_str()));
        let unrec = unrecorded_mask(&p.kv_cache_groups);
        let last_ev = reqs
            .iter()
            .map(|r| {
                r.arrive
                    .max(r.abort_at.unwrap_or(0))
                    .max(r.drop_at.unwrap_or(0))
            })
            .chain(reset_pass)
            .max()
            .unwrap_or(0);
        let mut st = SchedulerState::new();
        let mut sets = vec![BTreeSet::<u64>::new(); p.kv_cache_groups.len().clamp(1, 8)];
        let mut mirror: KeyMap<u8> = KeyMap::default();
        let mut storable_before_pass: KeySet = reqs
            .iter()
            .flat_map(|t| prompt_blocks(&t.prompt, bs as usize).0)
            .collect();
        let mut all_stored: KeySet = KeySet::default();
        let mut cutoff_withheld: HashMap<String, usize> = HashMap::new();
        let (mut seq, mut eid, mut passes, mut cov) = (0u64, 0u64, 0, 0u16);
        let (mut batches, mut deliveries) = (Vec::new(), Vec::new());

        for pass in 0..max_passes {
            passes = pass + 1;
            let ctx = format!("{label} seed={seed} pass={pass}");
            for t in &mut reqs {
                if t.arrive == pass {
                    let (r, rx) = req(&t.id, t.prompt.clone(), t.max_new);
                    st.enqueue(r, p);
                    t.rx = Some(rx);
                }
                if t.drop_at == Some(pass) && t.done.is_none() {
                    cov |= COV_DROP;
                    (t.rx, t.dropped) = (None, true);
                }
                if t.abort_at == Some(pass) {
                    let active = pass >= t.arrive && !t.dropped && !t.aborted && t.done.is_none();
                    let out = st.abort_request(&t.id, p);
                    if active {
                        assert_eq!(out.sends.len(), 1, "{ctx}: abort count for {}", t.id);
                        (t.aborted, cov) = (true, cov | COV_ABORT);
                    } else if t.done.is_some() {
                        assert!(
                            out.sends.is_empty() && out.batch.is_none() && out.inserted.is_empty(),
                            "{ctx}: abort after Done for {}",
                            t.id
                        );
                    }
                    if let Some(b) = &out.batch {
                        assert!(
                            p.prefix_cache,
                            "{ctx}: abort KV batch emitted with prefix_cache=false"
                        );
                        assert_eq!(
                            b.sequence_number,
                            seq + 1,
                            "{ctx}: abort sequence_number jump"
                        );
                        seq = b.sequence_number;
                        for ev in &b.events {
                            assert!(
                                ev.event_id > eid,
                                "{ctx}: abort event_id {} did not rise above {eid}",
                                ev.event_id
                            );
                            eid = ev.event_id;
                            match &ev.data {
                                Some(common::kv_cache_event::Data::Stored(s)) => {
                                    let g = s.group_idx.expect("group_idx") as usize;
                                    for blk in &s.blocks {
                                        let key = blk.block_hash as u64;
                                        all_stored.insert(key);
                                        if main_idx != Some(g) && mirror.contains_key(&key) {
                                            cov |= COV_GAINED;
                                        }
                                        assert!(
                                            sets[g].insert(key),
                                            "{ctx}: abort Stored duplicate hash {:#x} in g={g}",
                                            blk.block_hash
                                        );
                                    }
                                }
                                other => panic!("{ctx}: unexpected abort event {other:?}"),
                            }
                        }
                        batches.push((pass, b.sequence_number, b.events.clone()));
                    }
                    apply_mirror(&mut mirror, false, &[], &out.inserted);
                    for (tx, ev) in out.sends {
                        tx.send(ev)
                            .unwrap_or_else(|_| panic!("{ctx}: abort send to closed {}", t.id));
                    }
                    t.drain(pass, p, &mut cov, &mut deliveries, &ctx);
                    if active {
                        assert_eq!(t.done, Some("abort"), "{ctx}: missing abort Done");
                        assert!(st.abort(&t.id, p).is_empty(), "{ctx}: repeat abort");
                    }
                    cov |= u16::from(verify_pool(&st, p, &ctx)) * COV_OVER_CAP;
                }
            }
            if reset_pass == Some(pass) {
                st.reset();
            }
            let running_before: Vec<String> =
                st.running.iter().map(|r| r.request_id.clone()).collect();
            let decoders_before: BTreeSet<String> = st
                .running
                .iter()
                .filter(|r| !r.events.is_closed() && !r.prefilling())
                .map(|r| r.request_id.clone())
                .collect();
            let prefilling_before: Vec<(String, u32)> = st
                .running
                .iter()
                .filter(|r| !r.events.is_closed() && r.prefilling())
                .map(|r| (r.request_id.clone(), r.computed))
                .collect();
            let waiting_before: Vec<String> = st
                .waiting
                .iter()
                .filter(|w| !w.req.events.is_closed())
                .map(|w| w.req.request_id.clone())
                .collect();
            let withheld_before: Vec<String> = st
                .effective_cutoff()
                .map(|cutoff| {
                    st.waiting
                        .iter()
                        .filter(|w| !w.req.events.is_closed() && w.arrival_seq >= cutoff)
                        .map(|w| w.req.request_id.clone())
                        .collect()
                })
                .unwrap_or_default();
            let preempts_before = st.preemptions;
            let step = st.step(p);
            for id in withheld_before {
                assert!(
                    st.waiting.iter().any(|w| w.req.request_id == id),
                    "{ctx}: plan-ahead cutoff admitted late arrival {id}"
                );
                let count = cutoff_withheld.entry(id.clone()).or_default();
                *count += 1;
                assert!(
                    *count <= 1,
                    "{ctx}: plan-ahead cutoff withheld {id} {count} times"
                );
            }
            let pressure_preempted = !step.cleared && st.preemptions > preempts_before;
            if pressure_preempted {
                cov |= COV_PREEMPT;
            }
            let admitted_any = waiting_before
                .iter()
                .any(|id| !st.waiting.iter().any(|w| &w.req.request_id == id));
            let continued_prefill = prefilling_before.iter().any(|(id, comp)| {
                !st.waiting.iter().any(|w| &w.req.request_id == id)
                    && st
                        .running
                        .iter()
                        .find(|r| &r.request_id == id)
                        .is_none_or(|r| r.computed > *comp)
            });
            let hold_decoders =
                p.prefill_first && !step.cleared && (admitted_any || continued_prefill);
            for (tx, ev) in step.sends {
                tx.send(ev)
                    .unwrap_or_else(|_| panic!("{ctx}: step sent to closed receiver"));
            }
            let mut same_pass_blocks: Vec<(u64, bool)> = Vec::new();
            for t in &mut reqs {
                let emitted = t.drain(pass, p, &mut cov, &mut deliveries, &ctx);
                if p.prefix_cache
                    && emitted == 1
                    && (t.prompt.len() + t.tokens.len()).is_multiple_of(bs as usize)
                {
                    let mut seq_toks = t.prompt.clone();
                    seq_toks.extend_from_slice(&t.tokens);
                    if let Some(&key) = prompt_blocks(&seq_toks, bs as usize).0.last() {
                        same_pass_blocks.push((key, t.done.is_none()));
                    }
                }
                if hold_decoders && decoders_before.contains(&t.id) {
                    assert_eq!(
                        emitted, 0,
                        "{ctx}: prefill_first decoded existing {} in a pass that prefilled",
                        t.id
                    );
                }
                if t.dropped {
                    assert!(
                        !st.running.iter().any(|r| r.request_id == t.id),
                        "{ctx}: dropped {} remained in running",
                        t.id
                    );
                    // A running request preempted in the prefill_first decode loop leaves waiting on the next pass.
                    let requeued_victim = p.prefill_first
                        && pressure_preempted
                        && t.drop_at == Some(pass)
                        && running_before.iter().any(|id| id == &t.id);
                    if !requeued_victim {
                        assert!(
                            !st.waiting.iter().any(|w| w.req.request_id == t.id),
                            "{ctx}: dropped {} remained in waiting",
                            t.id
                        );
                    }
                }
            }
            let mut stored_in_pass: KeySet = KeySet::default();
            if let Some(b) = &step.batch {
                assert!(
                    p.prefix_cache,
                    "{ctx}: KV batch emitted with prefix_cache=false"
                );
                assert_eq!(b.sequence_number, seq + 1, "{ctx}: sequence_number jump");
                seq = b.sequence_number;
                let mut pass_group_stored: BTreeSet<(usize, u64)> = BTreeSet::new();
                for (ev_idx, ev) in b.events.iter().enumerate() {
                    assert!(
                        ev.event_id > eid,
                        "{ctx}: event_id {} did not rise above {eid}",
                        ev.event_id
                    );
                    eid = ev.event_id;
                    match &ev.data {
                        Some(common::kv_cache_event::Data::Cleared(_)) => {
                            cov |= COV_CLEARED;
                            sets.iter_mut().for_each(BTreeSet::clear);
                            pass_group_stored.clear();
                        }
                        Some(common::kv_cache_event::Data::Removed(r)) => {
                            cov |= COV_REMOVED;
                            let g = r.group_idx.expect("group_idx") as usize;
                            for &h in &r.block_hashes {
                                if main_idx != Some(g) {
                                    assert!(
                                        !pass_group_stored.contains(&(g, h as u64)),
                                        "{ctx}: transient same-pass Stored+Removed for ({h:#x}, g={g})"
                                    );
                                }
                                assert!(
                                    sets[g].remove(&(h as u64)),
                                    "{ctx}: Removed absent hash {h:#x} in g={g}"
                                );
                            }
                        }
                        Some(common::kv_cache_event::Data::Stored(s)) => {
                            let g = s.group_idx.expect("group_idx") as usize;
                            if let Some((_, span)) = step.spans.iter().find(|(at, _)| *at == ev_idx)
                            {
                                let want: Vec<u32> = s
                                    .blocks
                                    .iter()
                                    .flat_map(|blk| blk.token_ids.iter().copied())
                                    .collect();
                                assert!(
                                    span.len().is_multiple_of(bs as usize)
                                        && span.len() > want.len()
                                        && span[span.len() - want.len()..] == want[..],
                                    "{ctx}: span tail mismatch in g={g}"
                                );
                            }
                            for blk in &s.blocks {
                                let key = blk.block_hash as u64;
                                if main_idx != Some(g) {
                                    pass_group_stored.insert((g, key));
                                }
                                stored_in_pass.insert(key);
                                all_stored.insert(key);
                                if !step.cleared
                                    && main_idx != Some(g)
                                    && mirror.contains_key(&key)
                                    && !step.raw_evicted.contains(&key)
                                {
                                    cov |= COV_GAINED;
                                }
                                assert!(
                                    sets[g].insert(key),
                                    "{ctx}: Stored duplicate hash {:#x} in g={g}",
                                    blk.block_hash
                                );
                            }
                        }
                        None => panic!("{ctx}: empty KvCacheEvent"),
                    }
                }
                for &(at, _) in &step.spans {
                    let ev = b.events.get(at).unwrap_or_else(|| {
                        panic!("{ctx}: span index {at} out of bounds ({})", b.events.len())
                    });
                    match &ev.data {
                        Some(common::kv_cache_event::Data::Stored(s)) => {
                            let g = s.group_idx.expect("group_idx") as usize;
                            assert_ne!(
                                main_idx,
                                Some(g),
                                "{ctx}: span index {at} names main group {g}"
                            );
                        }
                        other => panic!("{ctx}: span index {at} names non-Stored {other:?}"),
                    }
                }
                batches.push((pass, b.sequence_number, b.events.clone()));
            } else {
                assert!(step.spans.is_empty(), "{ctx}: spans emitted without batch");
            }
            for (key, continues) in same_pass_blocks {
                if !storable_before_pass.contains(&key) {
                    cov |= COV_DECODE_DELAYED;
                    assert!(
                        !stored_in_pass.contains(&key),
                        "{ctx}: Stored carried decode block {key:#x} in the pass that filled it"
                    );
                }
                if continues {
                    storable_before_pass.insert(key);
                }
            }
            for &(k, _) in &step.inserted {
                assert!(
                    !step.evicted.contains(&k),
                    "{ctx}: key {k:#x} reported in both inserted and evicted"
                );
            }
            apply_mirror(&mut mirror, step.cleared, &step.evicted, &step.inserted);
            if p.prefix_cache {
                let refs = &st.pool.refs;
                for (g, set) in sets.iter().enumerate() {
                    let want = refs
                        .keys()
                        .copied()
                        .filter(|&k| st.pool.groups_of(k, unrec) & (1 << g) != 0)
                        .collect();
                    assert_eq!(set, &want, "{ctx}: events != pool g={g}");
                }
                if let Some(m) = main_idx {
                    assert_eq!(
                        sets[m],
                        refs.keys().copied().collect(),
                        "{ctx}: main != refs"
                    );
                }
                let ok = mirror.len() == refs.len()
                    && refs
                        .keys()
                        .all(|&k| mirror.get(&k) == Some(&st.pool.groups_of(k, unrec)));
                assert!(ok, "{ctx}: cache_mirror != pool");
            } else {
                assert!(mirror.is_empty(), "{ctx}: mirror non-empty with cache off");
            }
            cov |= u16::from(verify_pool(&st, p, &ctx)) * COV_OVER_CAP;
            let mut saw_fresh = false;
            for w in &st.waiting {
                if w.resume.is_some() {
                    assert!(
                        !saw_fresh,
                        "{ctx}: resumed entry followed never-admitted entry in waiting"
                    );
                    assert!(
                        w.uncached_tokens.is_none(),
                        "{ctx}: resumed entry stored arrival uncached_tokens"
                    );
                } else {
                    assert!(
                        w.uncached_tokens.is_some(),
                        "{ctx}: fresh entry missing arrival uncached_tokens"
                    );
                    saw_fresh = true;
                }
            }
            let s = &step.snapshot;
            assert_eq!(
                s.num_running_reqs,
                st.running.len() as i32,
                "{ctx}: snap running"
            );
            assert_eq!(
                s.num_waiting_reqs,
                st.waiting.len() as i32,
                "{ctx}: snap waiting"
            );
            assert_eq!(
                s.num_used_tokens,
                (st.pool.referenced() * u64::from(bs)) as i32,
                "{ctx}: snap used_tokens"
            );
            assert_eq!(
                s.num_cached_blocks,
                st.pool.cached() as i32,
                "{ctx}: snap cached"
            );
            assert_eq!(s.num_kv_batches, seq as i64, "{ctx}: snap kv_batches");
            if pass >= last_ev && st.is_idle() {
                break;
            }
        }
        let end = format!("{label} seed={seed} end");
        assert!(st.is_idle(), "{end}: did not drain in {max_passes} passes");
        assert_eq!(
            st.pool.referenced(),
            0,
            "{end}: blocks still referenced at idle"
        );
        assert!(st.held_ids.is_empty(), "{end}: held_ids non-empty at idle");
        assert_eq!(
            st.snapshot(p).num_resident_tokens,
            Some(0),
            "{end}: resident tokens non-zero at idle"
        );
        if p.prefix_cache {
            let mut legit: KeySet = KeySet::default();
            for t in &reqs {
                let take = if t.done == Some("length") {
                    t.tokens.len().saturating_sub(1)
                } else {
                    t.tokens.len()
                };
                let mut seq_toks = t.prompt.clone();
                seq_toks.extend_from_slice(&t.tokens[..take]);
                legit.extend(prompt_blocks(&seq_toks, bs as usize).0);
            }
            for t in &reqs {
                if t.done == Some("length")
                    && !t.tokens.is_empty()
                    && (t.prompt.len() + t.tokens.len()).is_multiple_of(bs as usize)
                {
                    let mut seq_toks = t.prompt.clone();
                    seq_toks.extend_from_slice(&t.tokens);
                    if let Some(&key) = prompt_blocks(&seq_toks, bs as usize).0.last() {
                        if !legit.contains(&key) {
                            cov |= COV_LAST_TOKEN_BLOCK;
                            assert!(
                                !all_stored.contains(&key) && !st.pool.refs.contains_key(&key),
                                "{end}: finished {}'s last-token block {key:#x} was stored",
                                t.id
                            );
                        }
                    }
                }
            }
        }
        let outcomes = reqs
            .into_iter()
            .map(|t| {
                if !t.dropped {
                    let want = if t.aborted { "abort" } else { "length" };
                    assert_eq!(t.done, Some(want), "{end}: {} terminal outcome", t.id);
                    if !t.aborted {
                        assert_eq!(
                            t.tokens.len(),
                            t.max_new as usize,
                            "{end}: {} token count",
                            t.id
                        );
                    }
                }
                ReqOutcome {
                    id: t.id,
                    tokens: t.tokens,
                    done: t.done,
                    cached: t.cached,
                }
            })
            .collect();
        let trace = PropTrace {
            batches,
            deliveries,
            outcomes,
            preemptions: st.preemptions,
            passes,
        };
        (trace, cov)
    }

    fn base_params(block_size: u32, cap: u64, budget: u32, max_running: usize) -> EngineParams {
        EngineParams {
            block_size,
            kv_capacity_tokens: cap,
            max_batched_tokens: budget,
            max_running,
            ..EngineParams::default()
        }
    }

    #[test]
    fn scheduler_invariants_hold_across_roomy_and_pressured_workloads() {
        let tiny = base_params(4, 20, 5, 4);
        let t = (10, 10, 600);
        let configs = [
            ("roomy", base_params(4, 512, 64, 8), (24, 10, 600)),
            ("tiny_default", tiny.clone(), t),
            (
                "tiny_no_reserve",
                EngineParams {
                    reserve_full_isl: false,
                    ..tiny.clone()
                },
                t,
            ),
            (
                "tiny_prefill_first",
                EngineParams {
                    prefill_first: true,
                    ..tiny.clone()
                },
                t,
            ),
            (
                "tiny_prefill_first_no_reserve",
                EngineParams {
                    prefill_first: true,
                    reserve_full_isl: false,
                    // Under one block: a first chunk caches nothing, so a self-preempted prefill
                    // re-admitted in the same pass would redo it forever and starve the decoders.
                    max_batched_tokens: 3,
                    ..tiny.clone()
                },
                t,
            ),
            (
                "tiny_big_budget",
                EngineParams {
                    max_batched_tokens: 128,
                    ..tiny.clone()
                },
                t,
            ),
            (
                "tiny_prompt_seed",
                EngineParams {
                    output_seed: OutputSeed::Prompt,
                    ..tiny
                },
                t,
            ),
            ("tiny_bs1", base_params(1, 12, 4, 4), (6, 6, 600)),
            (
                "tiny_bs1_prefill_first",
                EngineParams {
                    prefill_first: true,
                    ..base_params(1, 6, 4, 4)
                },
                (6, 6, 600),
            ),
            ("tiny_bs16", base_params(16, 64, 20, 4), (36, 12, 600)),
        ];
        let configs: Vec<_> = configs
            .into_iter()
            .flat_map(|(n, p, s)| {
                let mut v = vec![(n.to_string(), p.clone(), s)];
                if p.prefill_first {
                    v.push((
                        format!("{n}_plan_ahead"),
                        EngineParams {
                            prefill_plan_ahead: true,
                            ..p
                        },
                        s,
                    ));
                }
                v
            })
            .collect();
        let mut all = 0u16;
        for (name, p, shape) in &configs {
            let mut cov = 0u16;
            for seed in 0..300u64 {
                cov |= run_prop(name, seed, p, *shape).1;
            }
            let per_cfg = COV_CACHED
                | COV_EMPTY_PROMPT
                | if name == "roomy" {
                    0
                } else {
                    COV_PREEMPT | COV_REMOVED
                };
            assert_eq!(
                cov & per_cfg,
                per_cfg,
                "{name}: coverage {cov:#b} missing {per_cfg:#b}"
            );
            all |= cov;
        }
        let want = COV_REMOVED
            | COV_CLEARED
            | COV_CACHED
            | COV_ABORT
            | COV_DROP
            | COV_ZERO_NEW
            | COV_PREEMPT
            | COV_EMPTY_PROMPT
            | COV_DECODE_DELAYED
            | COV_LAST_TOKEN_BLOCK;
        assert_eq!(all & want, want, "coverage {all:#b} missing {want:#b}");
    }

    #[test]
    fn scheduler_invariants_hold_for_lone_oversized_requests_and_single_slot() {
        let tiny = base_params(4, 8, 5, 4);
        let configs = [
            ("oversized_cache", tiny.clone()),
            (
                "oversized_cache_no_isl",
                EngineParams {
                    reserve_full_isl: false,
                    ..tiny.clone()
                },
            ),
            (
                "single_slot",
                EngineParams {
                    max_running: 1,
                    prefill_first: true,
                    reserve_full_isl: false,
                    ..tiny.clone()
                },
            ),
            (
                "single_slot_plan_ahead",
                EngineParams {
                    max_running: 1,
                    prefill_first: true,
                    prefill_plan_ahead: true,
                    reserve_full_isl: false,
                    ..tiny.clone()
                },
            ),
            (
                "oversized_no_cache",
                EngineParams {
                    prefix_cache: false,
                    ..tiny.clone()
                },
            ),
            (
                "oversized_no_isl",
                EngineParams {
                    prefix_cache: false,
                    reserve_full_isl: false,
                    ..tiny
                },
            ),
        ];
        for (name, p) in &configs {
            let mut cov = 0u16;
            for seed in 0..300u64 {
                cov |= run_prop(name, seed, p, (24, 10, 800)).1;
            }
            let want = COV_OVER_CAP
                | (u16::from(p.max_running > 1) * COV_PREEMPT)
                | (u16::from(p.prefix_cache) * COV_CACHED);
            assert_eq!(
                cov & want,
                want,
                "{name}: coverage {cov:#b} missing {want:#b}"
            );
        }
    }

    #[test]
    fn scheduler_invariants_hold_across_multiple_kv_cache_groups() {
        let sw = |w| KvCacheGroup {
            kind: "sliding_window".into(),
            sliding_window: w,
        };
        let mamba = KvCacheGroup {
            kind: "mamba".into(),
            sliding_window: 0,
        };
        let hybrid = |bs, cap, budget, win| EngineParams {
            kv_cache_groups: vec![sw(win), KvCacheGroup::full_attention(), mamba.clone()],
            ..base_params(bs, cap, budget, 4)
        };
        let win_only = EngineParams {
            kv_cache_groups: vec![sw(8)],
            ..base_params(4, 20, 5, 4)
        };
        let win_only_1blk = EngineParams {
            kv_cache_groups: vec![sw(4)],
            ..base_params(4, 20, 5, 4)
        };
        let win_mamba = EngineParams {
            kv_cache_groups: vec![sw(8), mamba.clone()],
            ..base_params(4, 20, 5, 4)
        };
        let configs = [
            ("hybrid_bs4", hybrid(4, 20, 5, 8), (12, 8, 600)),
            ("hybrid_bs1", hybrid(1, 12, 4, 4), (6, 6, 600)),
            ("hybrid_bs16", hybrid(16, 64, 20, 8), (36, 12, 600)),
            ("window_only", win_only, (16, 8, 600)),
            ("window_only_1blk", win_only_1blk, (12, 8, 600)),
            ("window_mamba", win_mamba, (16, 8, 600)),
        ];
        let want = COV_REMOVED | COV_CACHED | COV_GAINED;
        for (name, p, shape) in &configs {
            let mut cov = 0u16;
            for seed in 0..200u64 {
                cov |= run_prop(name, seed, p, *shape).1;
            }
            assert_eq!(
                cov & want,
                want,
                "{name}: multi-group coverage {cov:#b} missing {want:#b}"
            );
        }
        for (name, groups, want_w1) in [
            ("window_only_w1", vec![sw(1)], 0),
            (
                "hybrid_w1",
                vec![sw(1), KvCacheGroup::full_attention()],
                COV_REMOVED,
            ),
        ] {
            let p = EngineParams {
                kv_cache_groups: groups,
                ..base_params(4, 20, 5, 4)
            };
            let cov = (0..200u64).fold(0u16, |c, s| c | run_prop(name, s, &p, (12, 8, 600)).1);
            assert_eq!(cov & COV_REMOVED, want_w1, "{name}: coverage {cov:#b}");
            assert_eq!(cov & COV_CACHED, 0, "{name}: window of one must not hit");
        }
    }

    #[test]
    fn scheduler_step_is_deterministic_for_the_same_seed_and_params() {
        let tiny = base_params(4, 20, 5, 4);
        let sw = KvCacheGroup {
            kind: "sliding_window".into(),
            sliding_window: 8,
        };
        let configs = [
            ("det_roomy", base_params(4, 512, 64, 8)),
            ("det_tiny", tiny.clone()),
            (
                "det_prefill_first",
                EngineParams {
                    prefill_first: true,
                    ..tiny.clone()
                },
            ),
            (
                "det_prefill_first_plan_ahead",
                EngineParams {
                    prefill_first: true,
                    prefill_plan_ahead: true,
                    ..tiny.clone()
                },
            ),
            (
                "det_hybrid",
                EngineParams {
                    kv_cache_groups: vec![sw, KvCacheGroup::full_attention()],
                    ..tiny
                },
            ),
        ];
        for (name, p) in &configs {
            for seed in 0..150u64 {
                let (a, _) = run_prop(name, seed, p, (10, 10, 600));
                let (b, _) = run_prop(name, seed, p, (10, 10, 600));
                assert_eq!(a, b, "{name} seed={seed}: non-deterministic trace");
            }
        }
    }

    #[test]
    fn scheduler_invariants_hold_with_prefix_hit_step() {
        let check = |name, p: &EngineParams, shape, want| {
            let cov = (0..200u64).fold(0u16, |c, s| c | run_prop(name, s, p, shape).1);
            assert_eq!(cov & want, want, "{name}: {cov:#b} missing {want:#b}");
        };
        let mut roomy = base_params(4, 512, 64, 8);
        roomy.prefix_hit_step = Some(16);
        check("step_roomy", &roomy, (32, 10, 600), COV_CACHED);

        let mut tiny = base_params(4, 20, 5, 4);
        tiny.prefix_hit_step = Some(8);
        let (pr, sh) = (COV_CACHED | COV_PREEMPT | COV_REMOVED, (16, 10, 600));
        for (name, pf, isl) in [
            ("step_tiny", false, true),
            ("step_pf", true, true),
            ("step_no_isl", false, false),
        ] {
            let mut p = tiny.clone();
            (p.prefill_first, p.reserve_full_isl) = (pf, isl);
            check(name, &p, sh, pr);
        }
        let mut hybrid = tiny.clone();
        hybrid.kv_capacity_tokens = 24;
        let grp = |k: &str, w| KvCacheGroup {
            kind: k.into(),
            sliding_window: w,
        };
        hybrid.kv_cache_groups = vec![
            grp("sliding_window", 8),
            KvCacheGroup::full_attention(),
            grp("mamba", 0),
        ];
        check(
            "step_hybrid",
            &hybrid,
            (16, 8, 600),
            COV_CACHED | COV_REMOVED,
        );
        tiny.kv_capacity_tokens = 8;
        let over = COV_OVER_CAP | COV_PREEMPT | COV_CACHED;
        check("step_oversized", &tiny, (24, 10, 800), over);
    }

    #[tokio::test(start_paused = true)]
    async fn paused_clock_drives_fault_until_output_silence_and_prefill_ttl() {
        let engine = Engine::spawn(EngineParams {
            timing: TimingModel::Linear {
                prefill_tps: 1600.0,
                decode_base_ms: 10.0,
                decode_per_req_ms: 0.0,
            },
            ..Default::default()
        });

        engine
            .fault_fail(Some(RequestFault {
                status: 503,
                stall: Duration::ZERO,
                after_tokens: None,
                finish_error: false,
                error: None,
                scope: FaultScope::Until(Instant::now() + Duration::from_secs(30)),
            }))
            .expect("armed");
        assert!(engine.inject().is_some());
        tokio::time::advance(Duration::from_secs(29)).await;
        assert!(engine.fault_status().fail.is_some());
        tokio::time::advance(Duration::from_secs(1)).await;
        assert_eq!(engine.fault_status().fail, None);
        assert_eq!(engine.inject(), None);

        engine.pause();
        let (request, mut rx) = req("paused-silence", vec![1; 16], 2);
        engine.submit(request);
        tokio::task::yield_now().await;
        let before = engine.output_silence().expect("in flight while paused");
        tokio::time::advance(Duration::from_secs(5)).await;
        let after = engine.output_silence().expect("still in flight");
        assert_eq!(after.saturating_sub(before), Duration::from_secs(5));

        engine.resume();
        assert!(matches!(rx.recv().await, Some(GenEvent::Token { .. })));
        assert!(matches!(rx.recv().await, Some(GenEvent::Token { .. })));
        assert!(matches!(rx.recv().await, Some(GenEvent::Done { .. })));
        tokio::task::yield_now().await;
        assert_eq!(engine.load().prefill_throughput, Some(1600.0));

        tokio::time::advance(PREFILL_RATE_TTL - Duration::from_millis(10)).await;
        assert_eq!(engine.load().prefill_throughput, Some(1600.0));
        tokio::time::advance(Duration::from_millis(1)).await;
        assert_eq!(engine.load().prefill_throughput, None);
    }

    #[tokio::test(start_paused = true)]
    async fn paused_clock_drives_load_lag_delay_overhead_and_admit_rate() {
        use futures::FutureExt;

        tokio::time::advance(Duration::from_secs(10)).await;
        let engine = Engine::spawn(EngineParams {
            timing: TimingModel::Linear {
                prefill_tps: 1600.0,
                decode_base_ms: 10.0,
                decode_per_req_ms: 0.0,
            },
            request_overhead_ms: 250.0,
            ..Default::default()
        });

        engine.fault_load_lag_ms(500);
        let mut busy = LoadSnapshot::idle(&EngineParams::default());
        busy.num_running_reqs = 4;
        engine.shared.publish(&SchedulerState::new(), busy);
        assert_eq!(engine.load().num_running_reqs, 0);
        assert_eq!(engine.load_truth().num_running_reqs, 4);
        tokio::time::advance(Duration::from_millis(499)).await;
        assert_eq!(engine.load().num_running_reqs, 0);
        tokio::time::advance(Duration::from_millis(1)).await;
        assert_eq!(engine.load().num_running_reqs, 4);

        let mut live_stream = engine.subscribe_kv(0);
        engine.fault_delay_ms(5_000);
        let (request, mut rx) = req("delayed", vec![7; 64], 1);
        engine.submit(request);
        tokio::time::sleep(Duration::from_millis(289)).await;
        assert!(rx.try_recv().is_err());
        tokio::time::sleep(Duration::from_millis(1)).await;
        tokio::task::yield_now().await;
        assert!(matches!(rx.try_recv(), Ok(GenEvent::Token { .. })));
        assert!(matches!(rx.try_recv(), Ok(GenEvent::Done { .. })));

        tokio::time::sleep(Duration::from_millis(4_749)).await;
        assert!(live_stream.next().now_or_never().is_none());
        tokio::time::sleep(Duration::from_millis(1)).await;
        tokio::task::yield_now().await;
        assert!(matches!(
            live_stream.next().now_or_never(),
            Some(Some(Ok(_)))
        ));

        engine.fault_admit_per_sec(2);
        let t_admit = Instant::now();
        for _ in 0..3 {
            engine.admit().await;
        }
        assert_eq!(t_admit.elapsed(), Duration::from_secs(1));
    }

    #[test]
    fn request_namespace_media_in_ignores_zero_length_and_respects_bounds() {
        let item = |id: &str, offset: usize, length: usize| BlockMedia {
            identifier: id.to_string(),
            offset,
            length,
        };
        let ns = RequestNamespace {
            lora: None,
            media: vec![
                item("zero0", 0, 0),
                item("zero2", 2, 0),
                item("zero4", 4, 0),
                item("zero6", 6, 0),
                item("in0", 1, 2),
                item("end4", 1, 3),
                item("cross", 2, 3),
                item("at4", 4, 2),
                item("at8", 8, 1),
            ],
        };
        let b0: Vec<_> = ns.media_in(0, 4).collect();
        let b1: Vec<_> = ns.media_in(4, 4).collect();
        assert_eq!(b0, vec![("in0", 1), ("end4", 1), ("cross", 2)]);
        assert_eq!(b1, vec![("cross", -2), ("at4", 0)]);

        let zero_only = RequestNamespace {
            lora: None,
            media: vec![item("z0", 0, 0), item("z2", 2, 0), item("z6", 6, 0)],
        };
        let prompt: Vec<u32> = (1..=10).collect();
        assert_eq!(
            namespaced_blocks(&prompt, 4, None, Some(&zero_only)),
            prompt_blocks(&prompt, 4)
        );
        assert!(extra_keys(Some(&zero_only), None, 0, 4).is_empty());
        assert!(extra_keys(Some(&zero_only), None, 4, 4).is_empty());
    }

    #[test]
    fn request_namespace_adapter_preserves_name_without_id_and_skips_empty_name() {
        let mk = |id: Option<i64>, name: &str| RequestNamespace {
            lora: Some(AdapterNamespace {
                id,
                name: name.to_string(),
            }),
            media: Vec::new(),
        };
        assert_eq!(RequestNamespace::default().adapter(), None);
        assert_eq!(mk(Some(9), "").adapter(), None);
        assert_eq!(
            mk(Some(7), "a").adapter(),
            Some(&AdapterNamespace {
                id: Some(7),
                name: "a".to_string(),
            })
        );
        assert_eq!(
            mk(None, "a").adapter(),
            Some(&AdapterNamespace {
                id: None,
                name: "a".to_string(),
            })
        );
        let probe = vec![1, 2, 3, 4];
        assert_eq!(
            namespaced_blocks(&probe, 4, None, Some(&mk(Some(9), ""))),
            prompt_blocks(&probe, 4)
        );
        assert_ne!(
            namespaced_blocks(&probe, 4, None, Some(&mk(Some(7), "a"))),
            prompt_blocks(&probe, 4)
        );
        assert_eq!(
            namespaced_blocks(&probe, 4, None, Some(&mk(Some(7), "a"))),
            namespaced_blocks(&probe, 4, None, Some(&mk(None, "a")))
        );

        let p = EngineParams {
            block_size: 4,
            kv_cache_groups: vec![KvCacheGroup::full_attention(), test_group("mamba", 0)],
            ..Default::default()
        };
        for want_id in [Some(7), None] {
            let ns = Arc::new(mk(want_id, "a"));
            let prompt = vec![1, 2, 3, 4];
            let (keys, _) = namespaced_blocks(&prompt, 4, None, Some(&ns));
            let (tx, _rx) = mpsc::unbounded_channel();
            let mut st = SchedulerState::new();
            assert!(st.pool.register(keys[0]));
            st.running.push(RunningReq {
                request_id: "lora".to_string(),
                events: EventSink::Plain(tx),
                seq_keys: keys.clone(),
                seq_prompt: prompt.clone(),
                seq_key: None,
                cache_salt: None,
                namespace: Some(ns),
                prompt_tokens: 2,
                cached_tokens: 0,
                computed: 2,
                max_new: 2,
                generated: 2,
                resumed_output: 0,
                output_ids: vec![3, 4],
                held: keys.clone(),
                partial: false,
                pending: Vec::new(),
                rolling_hash: 0,
                token_seed: 0,
                choice: 0,
                scheduling: Vec::new(),
            });
            let (mut kv, mut spans, mut inserted) = (Vec::new(), Vec::new(), Vec::new());
            let completed = vec![Completed {
                index: 0,
                key: keys[0],
                tokens: prompt,
                fresh: true,
            }];
            st.push_stored(&mut kv, &mut spans, &mut inserted, 0, completed, &p);
            let r = st.running.pop().expect("running req");
            st.cache_mamba_on_free(&r, &mut kv, &mut inserted, &p);
            let stored: Vec<_> = kv
                .iter()
                .filter_map(|e| match &e.data {
                    Some(common::kv_cache_event::Data::Stored(s)) => Some(s),
                    _ => None,
                })
                .collect();
            assert_eq!(stored.len(), 2);
            for s in stored {
                assert_eq!(s.lora_name.as_deref(), Some("a"));
                assert_eq!(s.blocks[0].lora_id, want_id);
                assert_eq!(
                    s.blocks[0].extra_keys,
                    vec![common::KvBlockExtraKey {
                        key: Some(common::kv_block_extra_key::Key::Text("a".to_string())),
                    }]
                );
            }
        }
    }

    #[tokio::test]
    async fn media_namespace_partitions_mixed_block_size_l3_arrival_oracle() {
        async fn run_one(
            engine: &Engine,
            id: &str,
            prompt: Vec<u32>,
            namespace: Option<Arc<RequestNamespace>>,
        ) -> RequestRecord {
            let (tx, mut rx) = mpsc::unbounded_channel();
            engine.submit_partitioned(
                NewRequest {
                    request_id: id.to_string(),
                    prompt_token_ids: prompt,
                    max_new: 1,
                    choice: 0,
                    events: tx,
                },
                None,
                namespace,
            );
            while let Some(ev) = tokio::time::timeout(Duration::from_secs(10), rx.recv())
                .await
                .expect("request completes")
            {
                if matches!(ev, GenEvent::Done { .. }) {
                    break;
                }
            }
            records_since(0, usize::MAX)
                .into_iter()
                .find(|r| r.request_id == id)
                .expect("request record")
        }

        let _tier_fleet = TIER_FLEET.lock().await;
        let fast = TimingModel::Linear {
            prefill_tps: 1e9,
            decode_base_ms: 0.0,
            decode_per_req_ms: 0.0,
        };
        let l3_peer4 = Engine::spawn_named(
            EngineParams {
                block_size: 4,
                global_l3_blocks: 1024,
                global_l3_ms_per_token: 0.0,
                timing: fast.clone(),
                ..Default::default()
            },
            "media-oracle-l3-bs4".into(),
            true,
        );
        let l3_recv6 = Engine::spawn_named(
            EngineParams {
                block_size: 6,
                global_l3_blocks: 0,
                timing: fast,
                ..Default::default()
            },
            "media-oracle-l3-bs6".into(),
            true,
        );
        let media_ns = |id: &str| {
            Arc::new(RequestNamespace {
                lora: None,
                media: vec![BlockMedia {
                    identifier: id.to_string(),
                    offset: 1,
                    length: 2,
                }],
            })
        };
        let img_a = media_ns("l3-img-a");
        let img_b = media_ns("l3-img-b");
        let p4: Vec<u32> = (99_700..99_734).collect();
        run_one(
            &l3_peer4,
            "media-l3bs-warm",
            p4[..8].to_vec(),
            Some(img_a.clone()),
        )
        .await;
        let ns_p4 = namespaced_blocks(&p4, 4, None, Some(&img_a)).0;
        {
            let mut l3 = global_l3().lock().unwrap_or_else(|p| p.into_inner());
            for k in &ns_p4[..2] {
                if let Some(t) = l3.tick_of.remove(k) {
                    l3.lru.remove(&(t, *k));
                }
            }
            l3.insert(&ns_p4[2..6], 1024);
            assert_eq!(
                l3.match_prefix(&ns_p4),
                0,
                "tier alone must match no prefix before extending the peer's local hit"
            );
        }
        let rec = run_one(&l3_recv6, "media-l3bs-hit", p4.clone(), Some(img_a)).await;
        assert_eq!(
            rec.oracle_tokens, 24,
            "other-block-size score_class extends local match with media-namespaced L3 blocks"
        );
        let rec = run_one(&l3_recv6, "media-l3bs-other", p4.clone(), Some(img_b)).await;
        assert_eq!(rec.oracle_tokens, 0);
        let rec = run_one(&l3_recv6, "media-l3bs-none", p4, None).await;
        assert_eq!(rec.oracle_tokens, 0);
    }

    #[test]
    fn pass_load_captures_same_pass_shared_prefix_multi_finish() {
        let p = EngineParams {
            block_size: 16,
            kv_capacity_tokens: 16 * 64,
            max_running: 2,
            max_batched_tokens: 256,
            prefix_cache: true,
            ..EngineParams::default()
        };
        let mut st = SchedulerState::new();
        let mut prompt_a: Vec<u32> = (1..=16).collect();
        prompt_a.extend(101..=114);
        let mut prompt_b: Vec<u32> = (1..=16).collect();
        prompt_b.extend(201..=214);
        let (ra, _rxa) = req("a", prompt_a, 2);
        let (rb, _rxb) = req("b", prompt_b, 2);
        st.enqueue(ra, &p);
        st.enqueue(rb, &p);

        let s1 = st.step(&p);
        assert_eq!(
            s1.pass_load,
            PassLoad {
                num_running: 2,
                num_waiting: 0,
                kv_active_pages: 3,
                kv_total_pages: 64,
            }
        );

        let s2 = st.step(&p);
        assert_eq!(
            s2.pass_load,
            PassLoad {
                num_running: 2,
                num_waiting: 0,
                kv_active_pages: 3,
                kv_total_pages: 64,
            }
        );
        assert_eq!(s2.snapshot.num_running_reqs, 0);
    }

    #[test]
    fn pass_load_captures_finish_with_queued_waiter_and_post_admission_next_pass() {
        let p = EngineParams {
            block_size: 16,
            kv_capacity_tokens: 16 * 64,
            max_running: 1,
            max_batched_tokens: 256,
            ..EngineParams::default()
        };
        let mut st = SchedulerState::new();
        let (ra, _rxa) = req("a", (1..=14).collect(), 1);
        let (rb, _rxb) = req("b", (101..=114).collect(), 1);
        st.enqueue(ra, &p);
        st.enqueue(rb, &p);

        let s1 = st.step(&p);
        assert_eq!(
            s1.pass_load,
            PassLoad {
                num_running: 1,
                num_waiting: 1,
                kv_active_pages: 1,
                kv_total_pages: 64,
            }
        );

        let s2 = st.step(&p);
        assert_eq!(
            s2.pass_load,
            PassLoad {
                num_running: 1,
                num_waiting: 0,
                kv_active_pages: 1,
                kv_total_pages: 64,
            }
        );
    }

    #[test]
    fn pass_load_captures_preemption_force_reserve_clamp_and_zero_kv() {
        for prefill_first in [false, true] {
            let p_preempt = EngineParams {
                block_size: 16,
                kv_capacity_tokens: 16 * 2,
                max_running: 2,
                max_batched_tokens: 256,
                prefix_cache: false,
                prefill_first,
                ..EngineParams::default()
            };
            let mut st = SchedulerState::new();
            let (ra, _rxa) = req("a", (1..=14).collect(), 3);
            let (rb, _rxb) = req("b", (101..=114).collect(), 3);
            st.enqueue(ra, &p_preempt);
            st.enqueue(rb, &p_preempt);

            let s1 = st.step(&p_preempt);
            let s2 = st.step(&p_preempt);
            assert_eq!(
                s1.pass_load,
                PassLoad {
                    num_running: 2,
                    num_waiting: 0,
                    kv_active_pages: 2,
                    kv_total_pages: 2,
                },
                "prefill_first={prefill_first}"
            );
            assert_eq!(s2.pass_load, s1.pass_load, "prefill_first={prefill_first}");

            // Pass 3 grows `a` past 16 tokens and preempts `b` back to waiting.
            let s3 = st.step(&p_preempt);
            assert_eq!(
                s3.pass_load,
                PassLoad {
                    num_running: 1,
                    num_waiting: 1,
                    kv_active_pages: 2,
                    kv_total_pages: 2,
                },
                "prefill_first={prefill_first}"
            );

            // Single-request boundary page allocation under both decode loops.
            let p_single = EngineParams {
                block_size: 16,
                kv_capacity_tokens: 16 * 8,
                max_running: 2,
                max_batched_tokens: 256,
                prefix_cache: false,
                prefill_first,
                ..EngineParams::default()
            };
            let mut st_single = SchedulerState::new();
            let (rs, _rxs) = req("s", (1..=14).collect(), 4);
            st_single.enqueue(rs, &p_single);
            let pages: Vec<u64> = (0..4)
                .map(|_| st_single.step(&p_single).pass_load.kv_active_pages)
                .collect();
            assert_eq!(pages, vec![1, 1, 2, 2], "prefill_first={prefill_first}");
        }

        // Single-request force_reserve allocates 2 blocks against a 1-block pool; clamped to 1.
        let p_clamp = EngineParams {
            block_size: 16,
            kv_capacity_tokens: 16,
            max_running: 1,
            max_batched_tokens: 256,
            prefix_cache: false,
            ..EngineParams::default()
        };
        let mut st_clamp = SchedulerState::new();
        let (rc, _rxc) = req("c", (1..=14).collect(), 3);
        st_clamp.enqueue(rc, &p_clamp);
        let _ = st_clamp.step(&p_clamp);
        let _ = st_clamp.step(&p_clamp);
        let s_clamp = st_clamp.step(&p_clamp);
        assert_eq!(
            s_clamp.pass_load,
            PassLoad {
                num_running: 1,
                num_waiting: 0,
                kv_active_pages: 1,
                kv_total_pages: 1,
            }
        );

        // Zero KV capacity reports all zeros (load: None on the wire).
        let p_zero = EngineParams {
            block_size: 16,
            kv_capacity_tokens: 0,
            max_running: 2,
            ..EngineParams::default()
        };
        let mut st_zero = SchedulerState::new();
        let (rz, _rxz) = req("z", (1..=8).collect(), 1);
        st_zero.enqueue(rz, &p_zero);
        assert_eq!(st_zero.step(&p_zero).pass_load, PassLoad::default());
    }

    #[tokio::test(start_paused = true)]
    async fn submit_for_pass_keeps_originating_pass_under_request_overhead() {
        let p = EngineParams {
            block_size: 16,
            kv_capacity_tokens: 16 * 64,
            max_running: 4,
            max_batched_tokens: 256,
            timing: TimingModel::Linear {
                prefill_tps: 100_000.0,
                decode_base_ms: 100.0,
                decode_per_req_ms: 0.0,
            },
            request_overhead_ms: 250.0,
            ..EngineParams::default()
        };
        let overhead = ms_to_duration(p.request_overhead_ms);
        let decode_step =
            ms_to_duration(p.timing.decode_ms(1, 0, p.kv_capacity_tokens) * p.pass_time_scale);
        let (engine, mut pass_rx) = Engine::spawn_named_for_pass(p, "test-pass-load".into(), false);
        engine.pause();
        let _l1 = engine.submit_for_pass("r1".into(), (1..=14).collect(), 4, 1, &pass_rx);
        let _l2 = engine.submit_for_pass("r2".into(), (101..=114).collect(), 2, 2, &pass_rx);
        fence(&engine).await;
        let resumed_at = Instant::now();
        engine.resume();

        // Pass 1 (28 prefill tokens at 100k tps = ~0.28ms) must NOT arrive before the 250ms
        // request overhead elapses, and must arrive once it has elapsed.
        assert!(
            tokio::time::timeout(overhead - Duration::from_millis(10), pass_rx.recv())
                .await
                .is_err(),
            "pass batch arrived before request_overhead_ms elapsed"
        );

        let mut batches = Vec::new();
        let mut received_at = Vec::new();
        let mut done_seqs = 0usize;
        tokio::time::timeout(Duration::from_secs(10), async {
            while let Some(batch) = pass_rx.recv().await {
                received_at.push(resumed_at.elapsed());
                let seqs: Vec<(u64, bool)> = batch
                    .events
                    .iter()
                    .map(|(seq, ev)| (*seq, matches!(ev, GenEvent::Done { .. })))
                    .collect();
                done_seqs += seqs.iter().filter(|(_, d)| *d).count();
                batches.push((seqs, batch.pass_load));
                if done_seqs == 2 {
                    break;
                }
            }
        })
        .await
        .expect("all delayed pass batches must arrive within 10s");
        assert!(
            received_at[0] >= overhead,
            "pass 1 arrived at {:?}, before request overhead {overhead:?}",
            received_at[0]
        );
        assert!(
            received_at
                .windows(2)
                .all(|w| w[1].saturating_sub(w[0]) >= decode_step),
            "delayed pass batches must stay at least one decode pass ({decode_step:?}) apart: {received_at:?}"
        );
        // Passes 1-2: r1 + r2 share (2, 0, 2, 64) with r2 finishing on pass 2; passes 3-4:
        // r1 grows to 2 pages alone (1, 0, 2, 64) and finishes on pass 4.
        assert_eq!(batches.len(), 4);
        assert_eq!(
            batches[0],
            (
                vec![(1, false), (2, false)],
                PassLoad {
                    num_running: 2,
                    num_waiting: 0,
                    kv_active_pages: 2,
                    kv_total_pages: 64,
                },
            )
        );
        assert_eq!(
            batches[1],
            (
                vec![(1, false), (2, false), (2, true)],
                PassLoad {
                    num_running: 2,
                    num_waiting: 0,
                    kv_active_pages: 2,
                    kv_total_pages: 64,
                },
            )
        );
        assert_eq!(
            batches[2],
            (
                vec![(1, false)],
                PassLoad {
                    num_running: 1,
                    num_waiting: 0,
                    kv_active_pages: 2,
                    kv_total_pages: 64,
                },
            )
        );
        assert_eq!(
            batches[3],
            (
                vec![(1, false), (1, true)],
                PassLoad {
                    num_running: 1,
                    num_waiting: 0,
                    kv_active_pages: 2,
                    kv_total_pages: 64,
                },
            )
        );
    }

    #[test]
    fn reported_kv_pages_covers_zero_sub_block_and_ordinary_pools() {
        let mk = |kv_capacity_tokens| EngineParams {
            block_size: 16,
            kv_capacity_tokens,
            ..EngineParams::default()
        };
        assert_eq!(mk(0).reported_kv_pages(), 0);
        assert_eq!(mk(8).reported_kv_pages(), 1);
        assert_eq!(mk(16 * 64).reported_kv_pages(), 64);
    }

    #[tokio::test(start_paused = true)]
    async fn submit_for_pass_reap_closed_frees_paused_running_waiting_arriving_and_receiver_drop() {
        let p = EngineParams {
            block_size: 16,
            kv_capacity_tokens: 16 * 8,
            max_running: 1,
            max_batched_tokens: 256,
            timing: TimingModel::Linear {
                prefill_tps: 1e9,
                decode_base_ms: 10.0,
                decode_per_req_ms: 0.0,
            },
            ..EngineParams::default()
        };
        let (engine, mut pass_rx) =
            Engine::spawn_named_for_pass(p, "test-pass-load-reap-paused".into(), false);

        let lease_run = engine.submit_for_pass("run-p".into(), vec![1; 8], 4096, 1, &pass_rx);
        let first = tokio::time::timeout(Duration::from_secs(10), pass_rx.recv())
            .await
            .expect("first pass must arrive within 10s")
            .expect("first pass");
        assert!(matches!(
            first.events.as_slice(),
            [(1, GenEvent::Token { .. })]
        ));

        let lease_wait = engine.submit_for_pass("wait-p".into(), vec![2; 8], 4096, 2, &pass_rx);
        tokio::time::timeout(Duration::from_secs(10), async {
            while let Some(batch) = pass_rx.recv().await {
                assert!(matches!(
                    batch.events.as_slice(),
                    [(1, GenEvent::Token { .. })]
                ));
                if batch.pass_load.num_waiting == 1 {
                    break;
                }
            }
        })
        .await
        .expect("waiting request must appear in pass_load within 10s");

        engine.pause();
        fence(&engine).await;
        let before = engine.load();
        assert_eq!(
            (
                engine.in_flight(),
                before.num_running_reqs,
                before.num_waiting_reqs,
            ),
            (2, 1, 1)
        );
        assert!(before.num_used_tokens >= 16);

        drop(lease_run);
        drop(lease_wait);
        engine.reap_closed();
        fence(&engine).await;
        let after = engine.load();
        assert_eq!(
            (
                engine.in_flight(),
                after.num_running_reqs,
                after.num_waiting_reqs,
                after.num_used_tokens,
            ),
            (0, 0, 0, 0)
        );

        let lease_closed =
            engine.submit_for_pass("arrived-closed".into(), vec![3; 8], 4, 3, &pass_rx);
        drop(lease_closed);
        engine.reap_closed();
        fence(&engine).await;
        let after_arrival = engine.load();
        assert_eq!(
            (
                engine.in_flight(),
                after_arrival.num_running_reqs,
                after_arrival.num_waiting_reqs,
            ),
            (0, 0, 0)
        );

        // Dropping the rank-wide receiver closes every live lease on that engine at once.
        let _keep1 = engine.submit_for_pass("rx-drop-1".into(), vec![4; 8], 4096, 4, &pass_rx);
        let _keep2 = engine.submit_for_pass("rx-drop-2".into(), vec![5; 8], 4096, 5, &pass_rx);
        fence(&engine).await;
        assert_eq!(engine.in_flight(), 2);
        drop(pass_rx);
        engine.reap_closed();
        fence(&engine).await;
        let after_rx_drop = engine.load();
        assert_eq!(
            (
                engine.in_flight(),
                after_rx_drop.num_running_reqs,
                after_rx_drop.num_waiting_reqs,
                after_rx_drop.num_used_tokens,
            ),
            (0, 0, 0, 0)
        );
    }

    #[tokio::test(start_paused = true)]
    async fn submit_for_pass_step_pass_retires_dropped_running_and_waiting() {
        let p = EngineParams {
            block_size: 16,
            kv_capacity_tokens: 16 * 8,
            max_running: 1,
            max_batched_tokens: 256,
            timing: TimingModel::Linear {
                prefill_tps: 1e9,
                decode_base_ms: 10.0,
                decode_per_req_ms: 0.0,
            },
            ..EngineParams::default()
        };
        let (engine, mut pass_rx) =
            Engine::spawn_named_for_pass(p, "test-pass-load-reap-step".into(), false);

        let lease_run = engine.submit_for_pass("run-s".into(), vec![1; 8], 4096, 1, &pass_rx);
        let first = tokio::time::timeout(Duration::from_secs(10), pass_rx.recv())
            .await
            .expect("first pass must arrive within 10s")
            .expect("first pass");
        assert!(matches!(
            first.events.as_slice(),
            [(1, GenEvent::Token { .. })]
        ));

        let lease_wait = engine.submit_for_pass("wait-s".into(), vec![2; 8], 4096, 2, &pass_rx);
        tokio::time::timeout(Duration::from_secs(10), async {
            while let Some(batch) = pass_rx.recv().await {
                assert!(matches!(
                    batch.events.as_slice(),
                    [(1, GenEvent::Token { .. })]
                ));
                if batch.pass_load.num_waiting == 1 {
                    break;
                }
            }
        })
        .await
        .expect("waiting request must appear in pass_load within 10s");

        // Pause so both leases drop while `run-s` is in `running` and `wait-s` is in `waiting`,
        // then resume without `reap_closed` so `step_pass` must retire both itself.
        engine.pause();
        fence(&engine).await;
        drop(lease_run);
        drop(lease_wait);

        let _lease_keep = engine.submit_for_pass("survivor".into(), vec![3; 8], 1, 3, &pass_rx);
        let t0 = tokio::time::Instant::now();
        engine.resume();

        let mut done_load = None;
        tokio::time::timeout(Duration::from_secs(10), async {
            while let Some(batch) = pass_rx.recv().await {
                if batch
                    .events
                    .iter()
                    .any(|(seq, ev)| *seq == 3 && matches!(ev, GenEvent::Done { .. }))
                {
                    done_load = Some(batch.pass_load);
                    break;
                }
            }
        })
        .await
        .expect("survivor must finish within 10s after dropped leases retire");
        let elapsed = t0.elapsed();
        assert!(
            elapsed < Duration::from_secs(1),
            "dropped PassLease requests held the slot for {elapsed:?} instead of retiring in step_pass"
        );
        assert_eq!(
            done_load,
            Some(PassLoad {
                num_running: 1,
                num_waiting: 0,
                kv_active_pages: 1,
                kv_total_pages: 8,
            })
        );

        fence(&engine).await;
        let idle = engine.load();
        assert_eq!(
            (
                engine.in_flight(),
                idle.num_running_reqs,
                idle.num_waiting_reqs,
                idle.num_used_tokens,
            ),
            (0, 0, 0, 0)
        );
    }

    #[tokio::test(start_paused = true)]
    async fn submit_for_pass_engine_stop_closes_receiver_before_delayed_overhead_deadline() {
        let mut p = base_params(16, 16 * 8, 256, 1);
        p.timing = TimingModel::linear();
        p.request_overhead_ms = 60_000.0;
        let (engine, mut pass_rx) =
            Engine::spawn_named_for_pass(p, "test-pass-eof-overhead".into(), false);

        let _la = engine.submit_for_pass("a".into(), vec![1; 8], 4096, 1, &pass_rx);
        let _lb = engine.submit_for_pass("b".into(), vec![2; 8], 4096, 2, &pass_rx);
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert_eq!(engine.in_flight(), 2);
        let snap = engine.load();
        assert_eq!((snap.num_running_reqs, snap.num_waiting_reqs), (1, 1));
        match pass_rx.rx.try_recv() {
            Err(mpsc::error::TryRecvError::Empty) => {}
            Err(mpsc::error::TryRecvError::Disconnected) => {
                panic!("engine exited and closed pass_rx before explicit stop");
            }
            Ok(_) => panic!("delayed batch arrived before 60s request_overhead_ms elapsed"),
        }

        engine.stop_for_test();
        let next = tokio::time::timeout(Duration::from_secs(1), pass_rx.recv())
            .await
            .expect("pass_rx must close immediately on engine stop before 60s overhead deadline");
        assert!(
            next.is_none(),
            "ended engine must drop delayed batches and close pass_rx"
        );
    }
}
