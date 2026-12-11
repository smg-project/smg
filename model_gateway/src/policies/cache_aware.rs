/*
    Cache-Aware Load Balancing Router

    Routes by cache affinity. Count pressure is judged per candidate, not
    fleet-wide: an affinity pick loaded well past the pool's mean spills to
    LeastLoad's expected-wait winner (see "Load Balancing" below), and cache
    affinity is abandoned fleet-wide only under backend KV pressure.

    Three types of cache-aware routing (mutually exclusive, selected by
    what a request carries and KV event availability):

    1. Event-Driven (requests routed by token ids, with KV events)
    -------------------------------------------
    Uses the KV index's overlap scoring from KvEventMonitor. Routes based
    on actual backend KV cache state. Selects the worker with the highest
    overlap count; LeastLoad breaks equal-affinity ties in one call, the
    choice and its credit together (from eight candidates up the scores are
    read without the tally's write guard).
    Falls back to LeastLoad when no cache overlap exists. Over a pool larger
    than 32 workers the decision reads the holders of the request's blocks
    and a sample of 16 others, not the pool (see `FLEET_SAMPLE`).

    2. Approximate Token Tree (requests routed by token ids, no KV events)
    -------------------------------------------
    Maintains a TokenTree per model tracking which token prefixes were routed
    where. If match_rate > cache_threshold, routes to the best-matching worker.
    Otherwise routes with LeastLoad's expected-wait algorithm.

    3. Approximate String Tree (requests routed by text)
    -------------------------------------------
    Same algorithm as (2) but operates on raw text characters instead of
    token IDs, avoiding tokenization overhead.

    Cache Namespaces (cache_salt / extra_key / LoRA)
    -------------------------------------------
    A request that carries cache-partition fields keys the approximate trees
    and the hash index under a namespace marker (see cache_namespace.rs), so
    requests the engine cannot serve from one cache never match each other.
    Every live namespace holds its own copy of a shared prefix: max_tree_size
    bounds the SUM across namespaces, so size it for tenants x working set,
    and a per-request salt makes every request a unique path. The
    event-driven mode is unpartitioned (both sides re-hash token ids), and
    the typed gRPC/ZMQ wires stay unpartitioned until they forward the fields
    to the engine.

    Load Balancing (Expected Wait)
    -------------------------------------------
    The spill gate is applied per candidate (over_count_pressure_gate,
    over_queue_gate, candidate_requires_spill): each worker's effective request
    load is the larger of this router's in-flight count and the engine's
    reported concurrency (running + waiting), so multi-replica routers see the
    engine's real load while local bursts between polls still show up
    immediately. A selected holder spills when its effective load is over
    balance_rel_threshold times the healthy-fleet mean AND over the mean by the
    absolute margin (balance_abs_threshold, capped at the larger of the count's
    natural swing and the held prefix's price; see absolute_margin), OR when
    its reported waiting queue (waiting uncached tokens, or waiting requests
    priced at the mean prefill) exceeds the pool's least-backlogged worker by
    more than both its held prefix and one mean prefill. A spilled request goes
    to LeastLoad's expected-wait winner (one call,
    the choice and its credit; see `select_expected_wait`) among the workers
    under the same gate, and so does a request with
    no cache match (ungated_candidates). Cache affinity is abandoned fleet-wide
    only under backend KV pressure (is_kv_imbalanced: the KV-usage spread or
    the overload ceiling, both read from backend token usage); without token
    usage those triggers are inert.

    Hash Index Under-Layer (cache_index = hash)
    -------------------------------------------
    Replaces all three tree modes with a TTL'd exact-match placement map
    keyed on request heads at the cache_boundaries token positions; the
    radix trees are neither consulted nor populated. Selection probes
    boundaries deepest-first for a live holder and records the dispatched
    worker at every applicable boundary.

    Configuration Parameters:
    ------------------------
    cache_threshold:         Min prefix match ratio for highest-match routing (0.0-1.0)
    balance_abs_threshold:   Absolute margin of the spill gate (requests above the fleet mean); capped at
                             the larger of the in-flight count's natural swing at the pool's mean and
                             the held prefix's price, never under four unless the configured value
                             itself is lower (0: the relative part alone)
    balance_prefix_margin_tokens: Price of a held prefix in the absolute margin: a holder's margin is at
                             least its held tokens over this many tokens per request, up to the
                             configured absolute threshold (0, the default: the held prefix does not
                             count; decode picks are never priced)
    balance_uncached_credit: Credit a pick on a holder with the prompt it still has to prefill (never
                             under the mean prefill nor over the whole prompt) instead of the whole
                             prompt (default off; decode picks keep the whole prompt)
    balance_rel_threshold:   Relative margin of the spill gate (multiple of the fleet mean)
    eviction_interval_secs:  Interval between LRU eviction / TTL sweep cycles
    max_tree_size:           Max total size of each model's approximate tree, summed over
                             all workers (for each worker the chars of the nodes it stands
                             on plus 1024 for each such node, or its tokens); enforced by
                             eviction
    block_size:              Backend KV cache block size for event-driven routing
    cache_index:             Under-layer: tree (radix trees) or hash (placement map)
    cache_ttl_secs:          Seconds a hash-index placement stays routable
    cache_boundaries:        Ascending token positions for hash-index keying
*/

use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Weak,
    },
    time::{Duration, Instant},
};

use arc_swap::ArcSwap;
#[cfg(test)]
use kv_index::PLACEMENT_HOLDER_CAP;
use kv_index::{
    compute_request_content_hashes, request_prefix_hashes, salt::request_content_hashes_with_seed,
    ContentHash, ModelPlacements, ModelTrees, OverlapScores, TenantId, TokenTree, Tree,
};
use parking_lot::RwLock;
use rand::RngExt;
use serde::{Deserialize, Serialize};
use smg_grand_central::engine::{CacheIndex, TEXT_BYTES_PER_TOKEN};
use smg_worker::{
    health::liveness,
    identity::{basic::Worker, endpoint::Endpoint},
    load::state::{LoadReceiver, LoadSnapshot},
    worker::WorkerLoadResponse,
};
use tracing::{debug, error, warn};

#[cfg(test)]
use super::TEXT_MARKER_LEN;
use super::{
    cost::{
        self, CandidateInputs, OptimisticAccounting, Pick, RequestInputs, WorkerSelectionPolicy,
    },
    least_load::{TallyReadGuard, DEFAULT_MEAN_PREFILL_TOKENS},
    normalize_model_key,
    utils::PeriodicTask,
    CacheAwareConfig, CacheNamespace, LeastLoadPolicy, LoadBalancingPolicy, NamedList,
    SelectWorkerInfo, WorkerRole,
};
use crate::{
    config::CacheIndexKind,
    mesh::adapters::tree_sync::{RepairEntry, TreeDelta, TreeRepairPage, TreeSyncAdapter},
    observability::{cache_trace, metrics::Metrics},
    policies::kv_index::{event_monitor::KvEventMonitor, index_backend::KvIndex},
};

/// An overlap of at most this many blocks counts as a miss for the warm-up
/// slice: a chat template's head is this long, shared by every holder, and
/// recomputing it costs less than keeping a returned worker idle.
const WARMUP_MISS_BLOCKS: f64 = 4.0;

/// A hit whose best overlap is at most this share of the request is a
/// shallow one: diverting it to a thin worker recomputes little, so these go
/// first (see [`CacheAwarePolicy::warmup_divert`]).
const DIVERT_SHALLOW_SHARE: f64 = 0.5;

/// A thin worker with requests in flight gets no second diversion sooner than
/// this after its last one.
const DIVERT_WINDOW_MS: u64 = 2_000;

/// How many eligible workers an event-driven decision reads beside the
/// holders of the request's blocks once the pool is larger than twice this:
/// they are the miss path's choices, the spill targets, the rows an
/// all-workers selection policy ranks, and the sample the count-pressure
/// gate's fleet mean is taken from. Sixteen choices balance as a full scan
/// does (two already do, the power of d choices), and cost the same at 128
/// workers as at 10,000. A pool of at most twice this many workers is read
/// whole, so nothing changes for a small fleet.
const FLEET_SAMPLE: usize = 16;

/// How long a pool table serves before a decision rebuilds it: a worker the
/// index interned after the build gains affinity within this, and a worker
/// that entered the warm-up window is sliced to within this. An index id
/// that changed hands has the table rebuilt sooner ([`Rows::numbered`]).
const POOL_TABLE_REFRESH_MS: u64 = 1_000;

/// Pool tables kept at once for the lists no caller named: one per list of
/// workers the policy is handed and index it reads; past this the oldest
/// goes. A list its caller names ([`NamedList`]: a model's regular pool, a
/// PD role's pool, each partner list of a PD fleet) has a table of its own
/// for as long as the list lives, whatever part of it a request may use, and
/// is not counted here. What stays unnamed is a retry over the untried
/// workers and a list narrowed by a candidate filter or a wire pin: eight is
/// room for those while a lookup reads at most eight tables.
const POOL_TABLES_KEPT: usize = 8;

/// The floor of the swing-sized absolute margin of the spill gate: with a
/// configured `balance_abs_threshold` of at least this, a worker at most this
/// many requests above the fleet mean is never over the gate, so a handful of
/// requests on an otherwise idle fleet keep their cache affinity; a lower
/// configured value lowers the margin below it (see
/// [`CacheAwarePolicy::absolute_margin`]).
const MIN_ABSOLUTE_MARGIN: f64 = 4.0;

/// Maximum age of a backend load report read by the per-candidate spill gate.
/// Pushed load streams refresh every 100 ms with a 1 s heartbeat; reports older
/// than this (such as default 10 s HTTP polls or failed-fetch carry-over) fall
/// back to local in-flight counts so an idle holder does not keep spilling hits
/// on stale concurrency or queue readings.
const SPILL_REPORT_MAX_AGE: Duration = Duration::from_secs(2);

/// Pool-level load summary captured once per decision for the spill gate:
/// the active backend load snapshot and capture instant (both `None` on dark
/// fleets), the mean local in-flight load across all eligible or sampled
/// workers, the mean effective request load across freshly reporting workers
/// (`None` when none report), whether every eligible/sampled worker reported
/// freshly, and the minimum estimated waiting backlog across fresh reporters
/// (`None` when none report).
#[derive(Clone, Copy)]
struct SpillPoolContext<'a> {
    loads: Option<&'a LoadSnapshot>,
    now: Option<Instant>,
    avg_local_load: f64,
    avg_reported_load: Option<f64>,
    all_reported: bool,
    min_backlog: Option<u64>,
}

impl SpillPoolContext<'_> {
    /// Summary fleet mean load exposed to selection policies (`RequestInputs`)
    /// and trace metadata: reported mean when every eligible worker reported
    /// freshly, else local mean.
    #[inline]
    fn summary_avg_load(self) -> f64 {
        if self.all_reported {
            self.avg_reported_load.unwrap_or(self.avg_local_load)
        } else {
            self.avg_local_load
        }
    }
}

/// Per-worker fresh DP-rank aggregate used by the cache-aware spill gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FreshRankLoad {
    running_reqs: u64,
    waiting_reqs: u64,
    queued_tokens: u64,
    all_fresh: bool,
    oldest_fresh_sampled_at: Instant,
    newest_fresh_sampled_at: Instant,
}

/// Number of DP ranks a worker object represents: its registered `dp_size`
/// when unranked (aggregated multi-rank worker), else 1. Does not parse
/// cluster-level `dp_size` labels (which multi-frontend vLLM and nested
/// gateways advertise as the wider cluster size) and is not capped at 64 so
/// truncated reports stay conservative lower bounds.
#[inline]
fn expected_dp_ranks(worker: &dyn Worker) -> usize {
    let spec = &worker.metadata().spec;
    match (spec.dp_rank, spec.dp_size) {
        (None, Some(width)) => width.max(1),
        _ => 1,
    }
}

/// Finalize queued token-work for one worker's fresh rows: rows whose backend
/// explicitly reported `waiting_uncached_tokens` keep their exact measured
/// value (including 0), while rows without an explicit token presence flag use
/// their summed positive token count if reported else
/// `waiting_reqs * DEFAULT_MEAN_PREFILL_TOKENS`.
#[inline]
fn resolve_queued_tokens(known_tokens: u64, unknown_tokens: u64, unknown_waiting_reqs: u64) -> u64 {
    let fallback_or_reported = if unknown_tokens > 0 {
        unknown_tokens
    } else {
        unknown_waiting_reqs.saturating_mul(u64::from(DEFAULT_MEAN_PREFILL_TOKENS))
    };
    known_tokens.saturating_add(fallback_or_reported)
}

/// Aggregate request and waiting-queue counts over DP-rank entries sampled
/// within `max_age` of `now`; `None` when every contributing rank is stale.
fn fresh_rank_load(
    report: &WorkerLoadResponse,
    expected_ranks: usize,
    now: Instant,
    fallback: Instant,
    max_age: Duration,
) -> Option<FreshRankLoad> {
    if report.loads.is_empty() {
        return (now.saturating_duration_since(fallback) <= max_age).then_some(FreshRankLoad {
            running_reqs: 0,
            waiting_reqs: 0,
            queued_tokens: 0,
            all_fresh: report.whole_worker_aggregate
                || (report.dp_rank_count == 0 && expected_ranks <= 1),
            oldest_fresh_sampled_at: fallback,
            newest_fresh_sampled_at: fallback,
        });
    }
    let mut fresh_count = 0usize;
    let mut running_reqs = 0u64;
    let mut waiting_reqs = 0u64;
    let mut known_tokens = 0u64;
    let mut unknown_tokens = 0u64;
    let mut unknown_waiting_reqs = 0u64;
    let mut oldest: Option<Instant> = None;
    let mut newest: Option<Instant> = None;
    let is_fleet_rollup = !report.ranks_are_dp_ranks();
    let mut fleet_groups: rustc_hash::FxHashMap<Option<&str>, (u64, u64, u64)> =
        rustc_hash::FxHashMap::default();
    for rank in &report.loads {
        let at = rank.sampled_at.unwrap_or(fallback).min(fallback);
        if now.saturating_duration_since(at) <= max_age {
            fresh_count += 1;
            let rank_waiting = u64::try_from(rank.num_waiting_reqs.max(0)).unwrap_or(0);
            let rank_tokens = u64::try_from(rank.num_waiting_uncached_tokens.max(0)).unwrap_or(0);
            running_reqs = running_reqs
                .saturating_add(u64::try_from(rank.num_running_reqs.max(0)).unwrap_or(0));
            waiting_reqs = waiting_reqs.saturating_add(rank_waiting);
            if is_fleet_rollup {
                let key = rank.worker.as_deref();
                let (dk, dut, duw) = if rank.waiting_uncached_tokens_known {
                    (rank_tokens, 0, 0)
                } else {
                    (0, rank_tokens, rank_waiting)
                };
                let entry = fleet_groups.entry(key).or_insert((0, 0, 0));
                entry.0 = entry.0.saturating_add(dk);
                entry.1 = entry.1.saturating_add(dut);
                entry.2 = entry.2.saturating_add(duw);
            } else if rank.waiting_uncached_tokens_known {
                known_tokens = known_tokens.saturating_add(rank_tokens);
            } else {
                unknown_tokens = unknown_tokens.saturating_add(rank_tokens);
                unknown_waiting_reqs = unknown_waiting_reqs.saturating_add(rank_waiting);
            }
            oldest = Some(oldest.map_or(at, |prev| prev.min(at)));
            newest = Some(newest.map_or(at, |prev| prev.max(at)));
        }
    }
    let oldest_fresh_sampled_at = oldest?;
    let newest_fresh_sampled_at = newest?;
    let queued_tokens = if is_fleet_rollup {
        fleet_groups.into_values().fold(0u64, |acc, (k, ut, uw)| {
            acc.saturating_add(resolve_queued_tokens(k, ut, uw))
        })
    } else {
        resolve_queued_tokens(known_tokens, unknown_tokens, unknown_waiting_reqs)
    };
    let listed = report.loads.len();
    let complete =
        report.whole_worker_aggregate || (report.lists_every_rank() && listed >= expected_ranks);
    Some(FreshRankLoad {
        running_reqs,
        waiting_reqs,
        queued_tokens,
        all_fresh: fresh_count == listed && complete,
        oldest_fresh_sampled_at,
        newest_fresh_sampled_at,
    })
}

/// Unreflected active post-sample dispatches `(tokens, reqs)` across staggered
/// fresh DP-rank samples: walks fresh rank timestamps newest-to-oldest so an
/// idle rank heartbeat cannot erase active sends to an older rank while sends
/// reflected in a busy newer rank are not double-counted.
fn unreflected_fresh_credit(
    report: &WorkerLoadResponse,
    now: Instant,
    fallback: Instant,
    max_age: Duration,
    fresh: FreshRankLoad,
    mut after: impl FnMut(Instant) -> (u64, usize),
) -> (u64, usize) {
    if report.loads.len() <= 1 || fresh.oldest_fresh_sampled_at == fresh.newest_fresh_sampled_at {
        return after(fresh.newest_fresh_sampled_at);
    }
    let (oldest_tokens, oldest_reqs) = after(fresh.oldest_fresh_sampled_at);
    if oldest_reqs == 0 {
        return (0, 0);
    }
    const STACK_CAP: usize = 16;
    let mut stack_ranks = [(fallback, 0usize); STACK_CAP];
    let mut heap_ranks = Vec::new();
    let mut stack_len = 0usize;
    let use_heap = report.loads.len() > STACK_CAP;
    if use_heap {
        heap_ranks.reserve(report.loads.len());
    }
    for rank in &report.loads {
        let at = rank.sampled_at.unwrap_or(fallback).min(fallback);
        if now.saturating_duration_since(at) > max_age {
            continue;
        }
        let load = usize::try_from(
            i64::from(rank.num_running_reqs.max(0))
                .saturating_add(i64::from(rank.num_waiting_reqs.max(0))),
        )
        .unwrap_or(usize::MAX);
        if use_heap {
            heap_ranks.push((at, load));
        } else {
            stack_ranks[stack_len] = (at, load);
            stack_len += 1;
        }
    }
    let ranks: &mut [(Instant, usize)] = if use_heap {
        &mut heap_ranks
    } else {
        &mut stack_ranks[..stack_len]
    };
    ranks.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
    let (mut tokens, mut reqs) = after(fresh.newest_fresh_sampled_at);
    let mut avail_reported = 0usize;
    let mut prev_tokens = tokens;
    let mut prev_reqs = reqs;
    let mut i = 0;
    while i < ranks.len() {
        let t_hi = ranks[i].0;
        while i < ranks.len() && ranks[i].0 == t_hi {
            avail_reported = avail_reported.saturating_add(ranks[i].1);
            i += 1;
        }
        let Some(&(t_lo, _)) = ranks.get(i) else {
            break;
        };
        let (cum_tokens, cum_reqs) = if t_lo == fresh.oldest_fresh_sampled_at {
            (oldest_tokens, oldest_reqs)
        } else {
            after(t_lo)
        };
        let interval_reqs = cum_reqs.saturating_sub(prev_reqs);
        let interval_tokens = cum_tokens.saturating_sub(prev_tokens);
        prev_reqs = cum_reqs;
        prev_tokens = cum_tokens;
        if interval_reqs == 0 {
            continue;
        }
        let reflected = interval_reqs.min(avail_reported);
        avail_reported -= reflected;
        let unreflected = interval_reqs - reflected;
        if unreflected > 0 {
            reqs = reqs.saturating_add(unreflected);
            let unreflected_tokens = if reflected == 0 {
                interval_tokens
            } else {
                interval_tokens.saturating_mul(unreflected as u64) / interval_reqs as u64
            };
            tokens = tokens.saturating_add(unreflected_tokens);
        }
    }
    (tokens, reqs)
}

/// Fresh DP-rank load summary and unreflected post-sample credit `(tokens, reqs)`
/// for `worker` within [`SPILL_REPORT_MAX_AGE`] of `now`; `None` when absent or
/// when every contributing rank is stale.
#[inline]
fn fresh_rank_credit_for(
    loads: Option<&LoadSnapshot>,
    worker: &dyn Worker,
    now: Option<Instant>,
    tally: Option<&TallyReadGuard<'_>>,
) -> Option<(FreshRankLoad, u64, usize)> {
    let now = now?;
    let url = worker.url();
    let (report, sampled_at) = loads?.report(url)?;
    let fresh = fresh_rank_load(
        report,
        expected_dp_ranks(worker),
        now,
        sampled_at,
        SPILL_REPORT_MAX_AGE,
    )?;
    let (since_tokens, since_reqs) = tally.map_or((0, 0), |t| {
        unreflected_fresh_credit(report, now, sampled_at, SPILL_REPORT_MAX_AGE, fresh, |at| {
            t.outstanding_credit_after(url, at)
        })
    });
    Some((fresh, since_tokens, since_reqs))
}

/// Backend-reported concurrency (`running + waiting`) from a fresh rank summary.
#[inline]
fn reported_requests(fresh: FreshRankLoad) -> usize {
    usize::try_from(fresh.running_reqs.saturating_add(fresh.waiting_reqs)).unwrap_or(usize::MAX)
}

/// Request load the spill gate reads for one worker: when a fresh backend
/// report (complete or partial lower bound) is present, the larger of this
/// router's local in-flight count and
/// `fresh_running + fresh_waiting + outstanding_since_poll.min(local)`,
/// so multi-replica routers observe real engine concurrency and concurrent
/// local bursts between samples still show up immediately, while completed
/// requests drop out via their per-dispatch guard.
#[inline]
fn effective_load(
    local: usize,
    fresh: Option<FreshRankLoad>,
    outstanding_since_poll_reqs: usize,
) -> usize {
    match fresh {
        Some(fresh) => local
            .max(reported_requests(fresh).saturating_add(outstanding_since_poll_reqs.min(local))),
        None => local,
    }
}

/// Queued token-work stated by fresh DP ranks (resolved inside
/// [`fresh_rank_load`]).
#[inline]
fn reported_queued_tokens(fresh: Option<FreshRankLoad>) -> u64 {
    fresh.map_or(0, |fresh| fresh.queued_tokens)
}

/// Estimated waiting backlog in tokens for a fully-fresh reporting worker's
/// pool baseline: reported queued token-work plus active post-sample dispatches
/// (capped by `local` so completed requests between polls do not inflate the
/// baseline) and any local in-flight requests accounted for by neither, priced
/// at `DEFAULT_MEAN_PREFILL_TOKENS`.
#[inline]
fn worker_backlog(
    local: usize,
    fresh: FreshRankLoad,
    since_poll_tokens: u64,
    since_poll_reqs: usize,
) -> u64 {
    let queued = reported_queued_tokens(Some(fresh));
    let active_since_reqs = since_poll_reqs.min(local);
    let active_since_tokens = if active_since_reqs == 0 || since_poll_reqs == 0 {
        0
    } else if active_since_reqs == since_poll_reqs {
        since_poll_tokens
    } else {
        since_poll_tokens.saturating_mul(active_since_reqs as u64) / since_poll_reqs as u64
    };
    let accounted = reported_requests(fresh).saturating_add(active_since_reqs);
    let unaccounted = local.saturating_sub(accounted) as u64;
    queued
        .saturating_add(active_since_tokens)
        .saturating_add(unaccounted.saturating_mul(u64::from(DEFAULT_MEAN_PREFILL_TOKENS)))
}

/// Whether a worker's excess reported waiting queue warrants spilling past
/// `held_tokens` (0 for decode, misses and spill targets): the worker must be
/// actively queueing above the pool's least-backlogged worker by more than
/// both the cached prefix a spill target would recompute and one mean prefill
/// (`DEFAULT_MEAN_PREFILL_TOKENS`), keeping transient single-request blips
/// and uniformly saturated pools from thrashing cache affinity.
#[inline]
fn over_queue_gate(queued_tokens: u64, min_backlog: u64, held_tokens: f64) -> bool {
    if queued_tokens <= min_backlog {
        return false;
    }
    let excess = (queued_tokens - min_backlog) as f64;
    let floor = held_tokens.max(f64::from(DEFAULT_MEAN_PREFILL_TOKENS));
    excess > floor
}

/// What a decision's prefix lengths count: the token tree and the event
/// index count tokens, while the string tree sizes matches in UTF-8 bytes so
/// multi-byte scripts (such as CJK) align with [`TEXT_BYTES_PER_TOKEN`]. The
/// spill gate prices a held prefix in tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PrefixUnit {
    Tokens,
    Bytes,
}

impl PrefixUnit {
    /// `units` of this kind in tokens: UTF-8 bytes at [`TEXT_BYTES_PER_TOKEN`]
    /// a token, matching `smg_grand_central`'s untokenized text sizing.
    fn tokens(self, units: f64) -> f64 {
        match self {
            Self::Tokens => units,
            Self::Bytes => units / f64::from(TEXT_BYTES_PER_TOKEN),
        }
    }
}

/// Cache-aware routing policy
///
/// Routes requests by cache affinity; a pick on a worker loaded well past
/// the pool's mean spills to LeastLoad expected-wait routing (the
/// per-candidate count gate), and backend KV pressure abandons affinity
/// fleet-wide.
/// Maintains separate trees per model for multi-model support.
/// Supports mesh synchronization of tree operations across cluster nodes.
/// When mesh is not enabled, the policy works independently without synchronization.
///
/// Supports requests routed by text and requests routed by token ids:
/// - requests routed by text use StringTree (character-based prefix matching)
/// - requests routed by token ids use TokenTree (token-based prefix matching, page-aligned)
#[derive(Debug)]
pub struct CacheAwarePolicy {
    config: CacheAwareConfig,
    /// Expected-wait selector used after cache affinity has narrowed the
    /// candidate set. It owns backend snapshots and since-poll dispatch credit,
    /// one call chooses and credits the final worker (see `select_expected_wait`
    /// for what its write guard covers).
    load_scorer: LeastLoadPolicy,
    /// Selection policy run over the per-worker inputs gathered for each
    /// request (`cost` module); the default, the one the catalog holds,
    /// reproduces the affinity-group decision exactly.
    selection: WorkerSelectionPolicy,
    /// Optimistic self-accounting of dispatches the engines have not yet
    /// reported; `None` unless `selection_accounting_ttl_ms > 0`.
    accounting: Option<OptimisticAccounting>,
    /// The trees by model: string-based for requests routed by text,
    /// token-based for requests routed by token ids. Shared with
    /// the eviction task.
    trees: Arc<ModelTrees>,
    _eviction_task: Option<PeriodicTask>,
    /// Event-driven KV cache monitor for overlap scoring (gRPC workers only).
    kv_monitor: RwLock<Option<Arc<KvEventMonitor>>>,
    /// Whether [`Self::load_rx`] is wired, mirrored as one atomic so a dark
    /// fleet skips the read lock on the hot path.
    has_load_rx: AtomicBool,
    /// The worker monitor's load feed, read on the hot path for the spill
    /// gate, the KV-usage imbalance trigger and the waiting-prefill decay;
    /// the expected-wait scorer holds its own handle to the same feed. `None`
    /// until wired by the registry (then the policy stays count-only).
    load_rx: RwLock<Option<LoadReceiver>>,
    /// Misses seen by the warm-up slice; every `period`th goes to a warming
    /// worker (see [`liveness::Warmup`]).
    warmup_misses: AtomicU64,
    /// Hits seen since the last diversion to a thin worker, and whether a
    /// shallow one was among them (see [`Self::warmup_divert`]).
    divert_hits: AtomicU64,
    divert_shallow_seen: AtomicBool,
    /// The tables of the lists nobody named, at most [`POOL_TABLES_KEPT`]
    /// (see [`PoolTable`]).
    pool_tables: ArcSwap<Vec<Arc<WorkersTable>>>,
    /// The tables of the lists their callers named, ascending by
    /// [`NamedTable::key`]: one a live list and index, built once a refresh
    /// period, and again once an index id changed hands, whatever part of
    /// the list each request may use.
    named_tables: ArcSwap<Vec<Arc<NamedTable>>>,
    /// Holders dropped since a named table was last published because a
    /// named list's candidate was not the list's worker at the position its
    /// caller gave ([`PoolTable::candidate_at`]): said at the next publish,
    /// which starts the count again.
    misplaced: AtomicU64,
    /// Set while one decision rebuilds a pool table so the others keep
    /// serving the one they have.
    pool_table_building: AtomicBool,
    /// Whether the mesh adapter is attached, as one atomic for the request
    /// path (it mirrors [`Self::mesh_tree_sync`]; both flip in
    /// [`Self::set_mesh_tree_sync`]). While it is, every routed path is
    /// inserted with its hash, so the tree resolves a peer's delta that
    /// names the path, and published as a delta; detached, no hash is
    /// computed and nothing is published. The trees own the lookup: a hash
    /// is forgotten exactly when its node is evicted, so a delta for a path
    /// this gateway no longer holds reads as unknown and the peer is asked.
    mesh_attached: AtomicBool,
    /// Outbound bridge into the mesh `td:` broadcast namespace.
    /// `Some` after [`Self::set_mesh_tree_sync`] (called by mesh wiring
    /// at startup); `None` when mesh is disabled, in which case
    /// `sync_local_insert` is a no-op.
    mesh_tree_sync: RwLock<Option<Arc<TreeSyncAdapter>>>,
    /// Hash-mode placement index (`cache_index = hash`): model →
    /// (boundary, head hash) → live holders, in the index crate's store
    /// ([`ModelPlacements`]). Empty in tree mode. A holder is live while
    /// its last touch is within `cache_ttl_secs`.
    placement_index: Arc<ModelPlacements>,
}

/// What the placement index reads of a partition: its two marker ids.
impl From<CacheNamespace> for [u32; 2] {
    fn from(namespace: CacheNamespace) -> Self {
        namespace.token_marker()
    }
}

/// The hash of a token head for the placement index: the index crate's
/// ([`kv_index::hash_token_head`]), which reads the namespace's token
/// marker for a partitioned head.
fn hash_token_head(namespace: Option<CacheNamespace>, head: &[u32]) -> u64 {
    kv_index::hash_token_head(namespace, head)
}

/// Total size across tenants (cached characters plus 1024 for each node)
/// and the tenant count for one model's string tree. O(tenants): sums the
/// tree's maintained counters.
fn string_tree_totals(tree: &Tree) -> (usize, usize) {
    let counts = tree.get_tenant_char_count();
    (counts.values().sum(), counts.len())
}

/// Total cached tokens across tenants and the tenant count for one
/// model's token tree. O(tenants): sums the tree's maintained counters.
fn token_tree_totals(tree: &TokenTree) -> (usize, usize) {
    let counts = tree.get_tenant_token_counts();
    (counts.values().sum(), counts.len())
}

/// One eviction pass over every tree of `trees` at `max_tree_size`, with the
/// per-model gauges and the log line of the tree sizes: what the eviction
/// task runs on its interval.
pub(super) fn evict_trees(trees: &ModelTrees, max_tree_size: usize) {
    // Evict string trees (requests routed by text)
    let mut total_size: usize = 0;
    let mut string_hashed: usize = 0;
    trees.evict_string_trees(max_tree_size, |model_id, tree| {
        let (size, tenants) = string_tree_totals(tree);
        total_size += size;
        string_hashed += tree.hashed_paths();
        Metrics::set_cache_tree_chars(model_id, size);
        Metrics::set_cache_tree_tenants(model_id, "string", tenants);

        debug!(
            "String tree eviction completed for model {}, max_size: {}",
            model_id, max_tree_size
        );
    });
    // Evict token trees (requests routed by token ids)
    let mut total_tokens: usize = 0;
    let mut token_hashed: usize = 0;
    trees.evict_token_trees(max_tree_size, |model_id, tree| {
        let (tokens, tenants) = token_tree_totals(tree);
        total_tokens += tokens;
        token_hashed += tree.hashed_paths();
        Metrics::set_cache_tree_tokens(model_id, tokens);
        Metrics::set_cache_tree_tenants(model_id, "token", tenants);

        debug!(
            "Token tree eviction completed for model {}, max_size: {}",
            model_id, max_tree_size
        );
    });
    // Log tree sizes — model counts, aggregate sizes and the
    // paths a mesh hash names, from the per-tenant counters.
    // DO NOT call tree.snapshot() here — it clones all
    // edge text (~170 MB) every cycle.
    tracing::info!(
        "Tree memory: string_trees={} models / {} chars with 1024 a node / {} hashed paths, \
         token_trees={} models / {} tokens / {} hashed paths",
        trees.string_tree_count(),
        total_size,
        string_hashed,
        trees.token_tree_count(),
        total_tokens,
        token_hashed,
    );
}

impl CacheAwarePolicy {
    pub fn new() -> Self {
        Self::with_config(CacheAwareConfig::default())
    }

    pub fn with_config(mut config: CacheAwareConfig) -> Self {
        // Deepest-first probing assumes sorted, deduped, non-zero boundaries.
        config.cache_boundaries.retain(|&p| p > 0);
        config.cache_boundaries.sort_unstable();
        config.cache_boundaries.dedup();

        // Token trees sized to the backend's KV page (`block_size`): affinity
        // below one backend page is unusable by the engine.
        let trees = Arc::new(ModelTrees::new(config.block_size));
        let placement_index = Arc::new(ModelPlacements::new());

        // Start background eviction thread if configured
        let eviction_task = if config.cache_index == CacheIndexKind::Hash {
            (config.eviction_interval_secs > 0).then(|| {
                let placement_clone = Arc::clone(&placement_index);
                let ttl = Duration::from_secs(config.cache_ttl_secs);
                PeriodicTask::spawn(config.eviction_interval_secs, "PlacementSweep", move || {
                    Self::sweep_placement_index(&placement_clone, ttl, Instant::now());
                })
            })
        } else if config.eviction_interval_secs > 0 {
            let trees_clone = Arc::clone(&trees);
            let max_tree_size = config.max_tree_size;

            Some(PeriodicTask::spawn(
                config.eviction_interval_secs,
                "Eviction",
                move || evict_trees(&trees_clone, max_tree_size),
            ))
        } else {
            None
        };

        let selection_policy_name = config
            .selection_policy
            .as_deref()
            .unwrap_or(cost::DEFAULT_POLICY);
        let selection = cost::build(selection_policy_name, config.selection_temperature)
            .unwrap_or_else(|err| {
                // Configuration validation rejects this before a policy is built;
                // a policy constructed outside that path still routes, with the
                // default decision, rather than failing every request.
                error!(%err, "Invalid selection policy; using {}", cost::DEFAULT_POLICY);
                cost::default_policy(config.selection_temperature)
            });
        let accounting = (config.selection_accounting_ttl_ms > 0).then(|| {
            OptimisticAccounting::new(Duration::from_millis(config.selection_accounting_ttl_ms))
        });

        Self {
            config,
            load_scorer: LeastLoadPolicy::new(),
            selection,
            accounting,
            trees,
            _eviction_task: eviction_task,
            kv_monitor: RwLock::new(None),
            has_load_rx: AtomicBool::new(false),
            load_rx: RwLock::new(None),
            warmup_misses: AtomicU64::new(0),
            divert_hits: AtomicU64::new(0),
            divert_shallow_seen: AtomicBool::new(false),
            pool_tables: ArcSwap::from_pointee(Vec::new()),
            named_tables: ArcSwap::from_pointee(Vec::new()),
            misplaced: AtomicU64::new(0),
            pool_table_building: AtomicBool::new(false),
            mesh_attached: AtomicBool::new(false),
            mesh_tree_sync: RwLock::new(None),
            placement_index,
        }
    }

    /// Test-only: the mesh flag without an adapter, so tests of the hashed
    /// inserts and of a delta's resolution need no mesh wiring; production
    /// code goes through [`Self::set_mesh_tree_sync`], which flips both
    /// fields together.
    #[cfg(test)]
    pub fn set_mesh_attached_for_test(&self, attached: bool) {
        self.mesh_attached.store(attached, Ordering::Relaxed);
    }

    fn mesh_attached(&self) -> bool {
        self.mesh_attached.load(Ordering::Relaxed)
    }

    // ---- The four readings of a request's cache namespace ----
    //
    // A request in a cache namespace is keyed under the namespace's marker
    // and an unpartitioned request under its plain key with any marker
    // material stripped, so the two key spaces are disjoint by construction
    // (see cache_namespace.rs). The approximate trees read the rule through
    // `keyed_tokens` / `keyed_text`, hash mode through `placement_tokens`,
    // the event-driven index through `event_content_hashes`.

    /// The token tree's key for `tokens` and the length of the marker at its
    /// head: the one rule ([`CacheNamespace::keyed_tokens`]) at this
    /// policy's page.
    #[inline]
    fn keyed_tokens<'a>(
        &self,
        info: &SelectWorkerInfo,
        tokens: &'a [u32],
    ) -> (Cow<'a, [u32]>, usize) {
        let page_size = self.config.block_size.max(1);
        if info.role == WorkerRole::Prefill {
            if let Ok(Some(marked)) = PREFILL_IMAGE_PREFIX.try_with(|prefix| {
                let mut marked = tokens.to_vec();
                for (offset, marker) in prefix.iter() {
                    marked
                        .get_mut(*offset..*offset + marker.len())?
                        .copy_from_slice(marker);
                }
                Some(marked)
            }) {
                return match info.cache_namespace {
                    Some(namespace) => (
                        Cow::Owned(namespace.prefixed_tokens(&marked, page_size)),
                        CacheNamespace::token_marker_len(page_size),
                    ),
                    None => (Cow::Owned(marked), 0),
                };
            }
        }
        CacheNamespace::keyed_tokens(info.cache_namespace, tokens, page_size)
    }

    /// The string tree's key for `text` and the length of the marker at its
    /// head: the one rule ([`CacheNamespace::keyed_text`]), which the
    /// placement inputs name a request's entry in a lent string tree by.
    #[inline]
    pub(crate) fn keyed_text<'a>(info: &SelectWorkerInfo, text: &'a str) -> (Cow<'a, str>, usize) {
        CacheNamespace::keyed_text(info.cache_namespace, text)
    }

    /// Hash mode's key material: a namespaced request's tokens as sent (its
    /// head is hashed under the namespace, see `hash_token_head`); an
    /// unpartitioned head stripped of marker material like the tree keys, so
    /// the placement key spaces stay disjoint by construction too. `None`
    /// for an untokenized request.
    #[inline]
    fn placement_tokens<'a>(info: &SelectWorkerInfo<'a>) -> Option<&'a [u32]> {
        match info.cache_namespace {
            Some(_) => info.tokens,
            None => info.tokens.map(CacheNamespace::unpartitioned_tokens),
        }
    }

    /// The event-driven index's block hashes for `tokens`. The engines fold
    /// the LoRA name and cache salt into their block hashes and the monitor
    /// recomputes stored blocks under the same seed, so a request in a
    /// namespace is hashed under it and matches only its own blocks; a plain
    /// request keeps the plain hash.
    #[inline]
    fn event_content_hashes(
        info: &SelectWorkerInfo,
        tokens: &[u32],
        block_size: usize,
    ) -> Vec<ContentHash> {
        match info.cache_namespace {
            Some(namespace) => {
                request_content_hashes_with_seed(tokens, block_size, namespace.event_seed())
            }
            None => compute_request_content_hashes(tokens, block_size),
        }
    }

    /// Test-only view of the effective config so registry tests can
    /// assert operator tunables propagated.
    #[cfg(test)]
    pub(crate) fn config_for_test(&self) -> &CacheAwareConfig {
        &self.config
    }

    /// Test-only: whether a KV event monitor is attached, so registry
    /// tests can assert injection at publication.
    #[cfg(test)]
    pub(crate) fn kv_event_monitor_is_set_for_test(&self) -> bool {
        self.kv_monitor.read().is_some()
    }

    /// Test-only view onto the mesh flag so integration tests outside this
    /// file can assert wiring flipped it. Not part of the public API.
    #[cfg(test)]
    pub fn mesh_attached_for_test(&self) -> bool {
        self.mesh_attached()
    }

    /// Attach the mesh outbound bridge and raise the mesh flag in one
    /// atomic step; pass `None` to detach and lower it. The pair moves
    /// together because a hashed insert has no reader without the mesh (a
    /// hash per request would be computed for nobody), and the
    /// producer-side `sync_local_insert` calls only fire while it is on.
    ///
    /// Interior-mutability setter so it composes with policies stored
    /// behind `Arc<dyn LoadBalancingPolicy>` after construction, matching
    /// `set_kv_event_monitor` / `set_load_receiver`.
    pub fn set_mesh_tree_sync(&self, adapter: Option<Arc<TreeSyncAdapter>>) {
        let attached = adapter.is_some();
        let mut guard = self.mesh_tree_sync.write();
        *guard = adapter;
        // Store under the guard so no observer can see the pair
        // split (adapter attached ↔ flag on).
        self.mesh_attached.store(attached, Ordering::Relaxed);
    }

    /// Publish one local tree change to the mesh outbound buffer.
    /// No-op when no adapter is attached — cheap check on the hot path.
    /// The `Arc` is cloned out before invoking `on_local_insert` so the
    /// adapter callback never runs under our read lock (avoids a future
    /// deadlock if the adapter path ever wants to write back into any
    /// policy state).
    fn sync_local_insert(&self, model_id: &str, delta: TreeDelta) {
        let adapter = self.mesh_tree_sync.read().as_ref().map(Arc::clone);
        if let Some(adapter) = adapter {
            adapter.on_local_insert(model_id, delta);
        }
    }

    /// Set event-driven KV cache monitor (thread-safe, can be called after construction).
    /// Uses interior mutability so this works on policies behind `Arc<dyn LoadBalancingPolicy>`.
    pub fn set_kv_event_monitor(&self, monitor: Option<Arc<KvEventMonitor>>) {
        *self.kv_monitor.write() = monitor;
    }

    #[cfg(test)]
    pub(crate) fn has_load_receiver_for_test(&self) -> bool {
        self.load_rx.read().is_some()
    }

    /// Test-only: the worker URLs the string tree of `model_id` routes to,
    /// sorted, so registry tests can assert the paths that fill and empty a
    /// tree.
    #[cfg(test)]
    pub(crate) fn tree_tenants_for_test(&self, model_id: &str) -> Vec<String> {
        let mut tenants: Vec<String> = self
            .trees
            .string_tree(normalize_model_key(model_id))
            .map(|tree| tree.get_tenant_char_count().into_keys().collect())
            .unwrap_or_default();
        tenants.sort();
        tenants
    }

    /// Current non-empty backend load snapshot, or `None` when no receiver is
    /// wired or no worker has reported yet. Checks `has_load_rx` first so dark
    /// fleets avoid taking the read lock on every request.
    fn active_load_snapshot(&self) -> Option<Arc<LoadSnapshot>> {
        if !self.has_load_rx.load(Ordering::Acquire) {
            return None;
        }
        let snapshot = {
            let guard = self.load_rx.read();
            let snapshot = guard.as_ref()?.borrow().clone();
            snapshot
        };
        (!snapshot.is_empty()).then_some(snapshot)
    }

    #[cfg(test)]
    fn is_kv_imbalanced(&self, workers: &[Arc<dyn Worker>], healthy_indices: &[usize]) -> bool {
        if !self.kv_pressure_gate_configured() {
            return false;
        }
        let loads = self.active_load_snapshot();
        self.is_kv_imbalanced_with_loads(workers, healthy_indices, loads.as_deref())
    }

    /// True when backend KV pressure demands abandoning cache affinity.
    ///
    /// Two triggers, OR'd together, both requiring a backend `token_usage`
    /// snapshot and disabled at their `1.0` default (utilization and spread
    /// are both `<= 1.0`, so `> 1.0` never fires):
    ///
    /// - **overload** (`overload_token_usage_threshold`): the hottest engine's
    ///   KV utilization exceeds the ceiling — a critically-saturated engine,
    ///   shed regardless of balance. Set high (e.g. 0.9) as a safety valve.
    /// - **KV spread** (`balance_token_usage_threshold`): the hottest engine is
    ///   materially more KV-saturated than the coldest, i.e. a cooler engine
    ///   exists to spill toward. This is the true balance signal for long-context
    ///   workloads, and — unlike request counts, which each gateway sees only
    ///   locally — it is invariant to the number of gateway replicas.
    ///
    /// Request-count dispersion is deliberately NOT a trigger here: a global
    /// spread check is either noise-triggered (small thresholds fire on
    /// steady-state variance and disable affinity outright) or blind (large
    /// thresholds admit a single deep queue sitting under them). Count
    /// pressure is instead applied per request, to the selected candidate,
    /// in [`Self::candidate_requires_spill`].
    fn is_kv_imbalanced_with_loads(
        &self,
        workers: &[Arc<dyn Worker>],
        healthy_indices: &[usize],
        loads: Option<&LoadSnapshot>,
    ) -> bool {
        // Both defaults are 1.0, above the maximum clamped utilization and
        // spread. CacheAware now polls loads for LeastLoad even at defaults,
        // so return before touching the snapshot or scanning the fleet.
        if !self.kv_pressure_gate_configured() {
            return false;
        }

        // KV-based triggers — need a load snapshot; both default 1.0 = disabled.
        if let Some((min_usage, max_usage)) =
            Self::backend_token_usage_bounds(workers, healthy_indices, loads)
        {
            // Overload: a single engine is critically saturated.
            if max_usage > f64::from(self.config.overload_token_usage_threshold) {
                return true;
            }
            // KV imbalance: a hot engine with a materially cooler home.
            if max_usage - min_usage > f64::from(self.config.balance_token_usage_threshold) {
                return true;
            }
        }
        false
    }

    /// Min and max backend KV-cache utilization (0.0–1.0) across healthy workers
    /// that have a `WorkerMonitor` snapshot entry, as `(min, max)`. `None` when
    /// no receiver is wired or no healthy worker has a load entry: the KV
    /// triggers are then inert, and the per-candidate spill gate is the only
    /// balance.
    fn backend_token_usage_bounds(
        workers: &[Arc<dyn Worker>],
        healthy_indices: &[usize],
        loads: Option<&LoadSnapshot>,
    ) -> Option<(f64, f64)> {
        let loads = loads?;
        let mut bounds: Option<(f64, f64)> = None;
        for &idx in healthy_indices {
            if let Some(load) = loads.get(workers[idx].url()) {
                let usage = load.effective_kv_pressure();
                bounds = Some(match bounds {
                    Some((min, max)) => (min.min(usage), max.max(usage)),
                    None => (usage, usage),
                });
            }
        }
        bounds
    }

    /// Give every worker a root in the two trees of its model (the string
    /// tree for text, the token tree for tokens), so the trees route to it
    /// before it has served a request.
    pub fn init_workers(&self, workers: &[Arc<dyn Worker>]) {
        for worker in workers {
            self.add_worker(worker.as_ref());
        }
    }

    /// Give one worker its root in the two trees of its model. Hash mode
    /// keeps no tree state.
    pub fn add_worker(&self, worker: &dyn Worker) {
        if self.config.cache_index == CacheIndexKind::Hash {
            return;
        }
        let tree_key = normalize_model_key(worker.model_id());
        self.trees.add_tenant(tree_key, worker.url());
    }

    /// Remove a worker from the trees
    pub fn remove_worker(&self, worker: &dyn Worker) {
        self.remove_worker_by_url(worker.url());
    }

    /// Remove a worker by URL, purging its tenant from every model's string
    /// and token tree. A removed worker's tenant count never grows again, so
    /// size-based eviction alone would retain its subtree forever.
    pub fn remove_worker_by_url(&self, url: &str) {
        self.load_scorer.remove_worker(url);
        let tenant: TenantId = Arc::from(url);
        self.trees.remove_tenant(&tenant);
        self.placement_index.remove_worker(url);
    }

    /// `model_id`'s string tree, for tests that seed and read its tenants.
    #[cfg(test)]
    pub(crate) fn string_tree(&self, model_id: &str) -> Option<Arc<Tree>> {
        self.trees.string_tree(normalize_model_key(model_id))
    }

    /// Remove several workers from one model. Tree cleanup remains precise per
    /// tenant, while hash-placement state is scanned only once for the batch.
    pub(crate) fn remove_workers_from_model(&self, model_id: &str, worker_urls: &HashSet<String>) {
        let model_id = normalize_model_key(model_id);
        let tenants: Vec<TenantId> = worker_urls
            .iter()
            .map(|worker_url| TenantId::from(worker_url.as_str()))
            .collect();
        self.trees.remove_tenants_from_model(model_id, &tenants);
        self.placement_index
            .remove_workers_from_model(model_id, worker_urls);
    }

    /// Test-only: one eviction pass over every tree at `max_size`, what the
    /// eviction task does on its interval (without the gauges it publishes).
    #[cfg(test)]
    pub(crate) fn evict_cache(&self, max_size: usize) {
        // Evict string trees (requests routed by text)
        self.trees.evict_string_trees(max_size, |model_id, _| {
            debug!(
                "String tree eviction for model {}, max_size: {}",
                model_id, max_size
            );
        });
        // Evict token trees (requests routed by token ids)
        self.trees.evict_token_trees(max_size, |model_id, _| {
            debug!(
                "Token tree eviction for model {}, max_size: {}",
                model_id, max_size
            );
        });
    }

    /// Select the expected-wait worker (used when KV pressure abandons
    /// affinity), then record only that final dispatch in the local tree.
    /// Handles requests routed by token ids and requests routed by text.
    fn select_worker_fallback(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo,
        healthy_indices: &[usize],
        model_id: &str,
    ) -> Option<usize> {
        let selected = self.select_expected_wait(workers, healthy_indices, info)?;
        let worker_url = workers[selected].url();

        // Even in imbalanced mode, update the appropriate tree to maintain cache
        // state, under the request's cache namespace so a partitioned request
        // never seeds affinity for other partitions. Prefer the token tree for
        // a request that carries token ids, fall back to the string tree for text.
        if let Some(tokens) = info.tokens {
            let (keyed, _marker_len) = self.keyed_tokens(info, tokens);
            let tokens: &[u32] = &keyed;
            // Routed by token ids: update token tree
            let tree = self.trees.token_tree(model_id);
            if let Some(tree) = tree {
                // With the mesh attached the path's hash rides on the insert, so
                // a peer's delta that names this path resolves to its node here.
                // The hash is of the page-aligned prefix, the path the tree
                // stores: every sequence that ends at a node names it by the one
                // hash a repair page's entry (an aligned path) names it by.
                let aligned = tree.aligned_len(tokens.len());
                if self.mesh_attached() && aligned > 0 {
                    tree.insert_tokens_with_hash(
                        tokens,
                        worker_url,
                        kv_index::hash_token_path(&tokens[..aligned]),
                    );
                } else {
                    tree.insert_tokens(tokens, worker_url);
                }
            }
        } else if let Some(text) = info.request_text {
            let (keyed, _marker_len) = Self::keyed_text(info, text);
            let text: &str = &keyed;
            // Routed by text: update string tree
            let tree = self.trees.string_tree(model_id);

            if let Some(tree) = tree {
                // The empty text ends at the root, which no hash names.
                if self.mesh_attached() && !text.is_empty() {
                    tree.insert_text_with_hash(text, worker_url, kv_index::hash_node_path(text));
                } else {
                    tree.insert_text(text, worker_url);
                }
            } else {
                debug!(
                    "Warning: No string tree found for model '{}', skipping cache update",
                    model_id
                );
            }
        }

        debug!(
            branch = "kv_pressure_expected_wait",
            worker = workers[selected].redacted_url(),
            model_id,
            "Cache-aware selection"
        );
        Some(selected)
    }
}

/// Which of the two local trees a hash query targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TreeKind {
    String,
    Token,
}

/// Handle the policy exposes so mesh-adjacent consumers can apply
/// remote tenant inserts against the local tree without reaching
/// into private fields. Defined here (not in the adapter) to keep
/// the dependency direction `adapter → policy`.
pub trait TreeHandle: Send + Sync + std::fmt::Debug {
    /// If the local tree holds the node that ends the path `node_hash`
    /// names (a path this gateway inserted with its hash: a request it
    /// routed while the mesh was attached, or a repaired entry), record
    /// `worker_url` as a tenant of that whole path and return `true`.
    /// Returns `false` when it does not — the path was evicted or never
    /// seen — and the caller is expected to request repair so the path
    /// can be reconstructed from a peer.
    ///
    /// This subsumes "is the hash known?" plus "apply the
    /// insert": the adapter doesn't need separate read+write
    /// trips, and the text never crosses the trait boundary (the
    /// tree that owns the node owns the lookup and its eviction).
    fn apply_known_remote_insert(
        &self,
        model_id: &str,
        tree_kind: TreeKind,
        node_hash: u64,
        worker_url: &str,
    ) -> bool;

    /// Open a stream of `RepairEntry` for one `(model_id,
    /// tree_kind)`, in the deterministic pre-order produced by
    /// the underlying tree's `iter_entries`. Returns `None` if
    /// no tree exists locally for that model. Paging is wire
    /// shape and lives in the adapter, not on this trait — the
    /// stream just yields entries one at a time.
    fn open_repair_stream(
        &self,
        model_id: &str,
        tree_kind: TreeKind,
    ) -> Option<Box<dyn Iterator<Item = RepairEntry> + Send>>;

    /// Apply every entry in `page` to the local `(model_id,
    /// tree_kind)` tree, creating the tree if it doesn't yet
    /// exist locally. Returns the number of entries successfully
    /// applied (entries whose variant doesn't match `tree_kind`
    /// are logged and skipped, not applied). Idempotent —
    /// reapplying the same page is a no-op on the tree state
    /// because the underlying radix tree's `insert_text` /
    /// `insert_tokens` are themselves idempotent for the same
    /// `(path, tenant)` pair.
    fn apply_repair_page(&self, page: &TreeRepairPage) -> usize;
}

impl TreeHandle for CacheAwarePolicy {
    fn apply_known_remote_insert(
        &self,
        model_id: &str,
        tree_kind: TreeKind,
        node_hash: u64,
        worker_url: &str,
    ) -> bool {
        // Normalize empty → UNKNOWN_MODEL_ID so lookups match the
        // key shape every insert site already uses.
        let model_id = normalize_model_key(model_id);
        match tree_kind {
            TreeKind::String => {
                let tree = self.trees.string_tree(model_id);
                tree.is_some_and(|tree| tree.insert_tenant_by_hash(node_hash, worker_url))
            }
            TreeKind::Token => {
                let tree = self.trees.token_tree(model_id);
                tree.is_some_and(|tree| tree.insert_tenant_by_hash(node_hash, worker_url))
            }
        }
    }

    fn open_repair_stream(
        &self,
        model_id: &str,
        tree_kind: TreeKind,
    ) -> Option<Box<dyn Iterator<Item = RepairEntry> + Send>> {
        let model_id = normalize_model_key(model_id);
        match tree_kind {
            TreeKind::String => {
                let tree = self.trees.string_tree(model_id)?;
                Some(Box::new(tree.iter_entries().map(|(path, tenants)| {
                    RepairEntry::String { path, tenants }
                })))
            }
            TreeKind::Token => {
                let tree = self.trees.token_tree(model_id)?;
                Some(Box::new(tree.iter_entries().map(|(tokens, tenants)| {
                    RepairEntry::Token { tokens, tenants }
                })))
            }
        }
    }

    fn apply_repair_page(&self, page: &TreeRepairPage) -> usize {
        let model_id = normalize_model_key(&page.model_id);
        let mut applied: usize = 0;
        match page.tree_kind {
            TreeKind::String => {
                // Create the tree on first repair page if it
                // doesn't exist yet locally — repair is the
                // primary cold-start path for a fresh peer.
                let tree = self.trees.string_tree_or_new(model_id);
                for entry in &page.entries {
                    match entry {
                        RepairEntry::String { path, tenants } => {
                            // The path rides with its hash, so a later delta
                            // that names it resolves to this node; a node this
                            // gateway named from its own request keeps that hash
                            // (a repair fills, it never displaces).
                            let path_hash = kv_index::hash_node_path(path);
                            for (tenant, _epoch) in tenants {
                                tree.insert_text_with_hash_unless_named(path, tenant, path_hash);
                            }
                            applied += 1;
                        }
                        RepairEntry::Token { .. } => {
                            warn!(
                                model_id,
                                session_id = %page.session_id,
                                page_index = page.page_index,
                                "RepairEntry variant mismatch: page kind=String but entry kind=Token; skipping",
                            );
                        }
                    }
                }
            }
            TreeKind::Token => {
                let tree = self.trees.token_tree_or_new(model_id);
                for entry in &page.entries {
                    match entry {
                        RepairEntry::Token { tokens, tenants } => {
                            // A request names the sequence it routed, a repair
                            // the page-aligned path the tree holds: the node
                            // keeps the hash this gateway recorded itself and the
                            // repair fills the rest.
                            let path_hash = kv_index::hash_token_path(tokens);
                            for (tenant, _epoch) in tenants {
                                tree.insert_tokens_with_hash_unless_named(
                                    tokens, tenant, path_hash,
                                );
                            }
                            applied += 1;
                        }
                        RepairEntry::String { .. } => {
                            warn!(
                                model_id,
                                session_id = %page.session_id,
                                page_index = page.page_index,
                                "RepairEntry variant mismatch: page kind=Token but entry kind=String; skipping",
                            );
                        }
                    }
                }
            }
        }
        applied
    }
}

/// One positive-overlap candidate: slice index, undecayed overlap in blocks
/// (the tree paths report matched units over the block size) and the possibly
/// decayed score the affinity-group decision ranks on.
struct OverlapCandidate {
    idx: usize,
    raw_score: f64,
    effective_score: f64,
    /// The overlap the index scored and the cache group that bound it, when
    /// the worker's group view shrank the score ([`KvIndex::cap_by_groups`]).
    group_cap: Option<(u32, u32)>,
}

/// One list of workers by their ids in one KV index, read in one pass over
/// the list and kept for [`POOL_TABLE_REFRESH_MS`]. The rows are of the
/// index they were read against, since an index numbers its workers in its
/// own space. An overlap lookup's `index id -> blocks` result maps to
/// candidates through them instead of a string lookup per healthy worker
/// per request, and the warm-up slice reads the workers inside its window
/// from them instead of scanning the pool on every thin miss. They are read
/// again inside the period once the index hands a removed worker's id to
/// another: a kept id may then be the new worker's.
#[derive(Debug)]
struct Rows {
    /// Gateway clock at the build, for the refresh.
    built_ms: u64,
    /// The index the ids below are of, as a weak handle: it keeps no index
    /// alive, and it keeps the index's allocation, so the address is never
    /// another index's while the rows live.
    index: Weak<KvIndex>,
    /// The index's count of ids handed out a second time, read ahead of the
    /// ids below: they are the index's while it reads the same
    /// ([`Self::numbered`]).
    reused: u64,
    /// The index id of the worker at each row; `None` while it is not
    /// interned.
    id_at: Vec<Option<u32>>,
    /// Index id -> row.
    row_of: HashMap<u32, u32>,
    /// The fleet's index level at the build: the upper median of the
    /// workers' index sizes, what a thin worker is thin against.
    fleet_level: usize,
    /// Rows of the warm-up slice's candidates at the build: the workers
    /// thinner than the fleet (an index emptied by a resync, or never fed)
    /// whatever their age, else the workers inside the warm-up window
    /// (admitted within it, index still growing) unless every worker was (a
    /// young fleet slices nothing).
    warming: Vec<u32>,
    /// Rows of the thin workers alone, the targets of the hit diversion
    /// (see [`CacheAwarePolicy::warmup_divert`]).
    thin: Vec<u32>,
}

impl Rows {
    /// One pass over the list: the string lookup per worker happens here,
    /// once per list and refresh, not per request.
    fn read(workers: &[Arc<dyn Worker>], indexer: &Arc<KvIndex>, now_ms: u64) -> Self {
        let warmup = liveness::warmup();
        // Ahead of the ids: one that changes hands under this pass leaves
        // the rows a count the index has moved past.
        let reused = indexer.numbers_reused();
        let mut id_at = Vec::with_capacity(workers.len());
        let mut row_of = HashMap::with_capacity(workers.len());
        let mut sized: Vec<Option<(usize, usize)>> = Vec::with_capacity(workers.len());
        for (row, worker) in workers.iter().enumerate() {
            let id = indexer.worker_id(worker.url());
            id_at.push(id);
            if let Some(id) = id {
                row_of.insert(id, row as u32);
            }
            // Index size, and its growth since the admission for the age rule
            // (the baseline restarts when the count drops); thinness is read
            // against the fleet's level below, whatever the growth.
            sized.push(id.map(|id| {
                let indexed = indexer.worker_block_count(id);
                (indexed, worker.warmup_growth(indexed))
            }));
        }
        // The fleet's level: the upper median of the sizes, so one emptied
        // worker does not drag it down.
        let mut sizes: Vec<usize> = sized
            .iter()
            .map(|sized| sized.map_or(0, |(indexed, _)| indexed))
            .collect();
        sizes.sort_unstable();
        let fleet_level = sizes.get(sizes.len() / 2).copied().unwrap_or(0);
        let mut thin = Vec::new();
        let mut young = Vec::new();
        if warmup.share > 0.0 {
            for (row, (worker, sized)) in workers.iter().zip(&sized).enumerate() {
                let (indexed, grown) = match sized {
                    Some((indexed, grown)) => (*indexed, Some(*grown)),
                    None => (0, None),
                };
                if !warmup.applies(worker.admitted_age(), grown, indexed, fleet_level) {
                    continue;
                }
                if warmup.is_thin(indexed, fleet_level) {
                    thin.push(row as u32);
                } else {
                    young.push(row as u32);
                }
            }
        }
        // A thin worker is a candidate whatever the fleet's age; workers
        // warming only because they are young are candidates only when the
        // fleet is not all young.
        let warming = if !thin.is_empty() {
            thin.clone()
        } else if young.len() < workers.len() {
            young
        } else {
            Vec::new()
        };
        Self {
            built_ms: now_ms,
            index: Arc::downgrade(indexer),
            reused,
            id_at,
            row_of,
            fleet_level,
            warming,
            thin,
        }
    }

    /// Whether the rows were read against `indexer`.
    fn of_index(&self, indexer: &Arc<KvIndex>) -> bool {
        std::ptr::eq(self.index.as_ptr(), Arc::as_ptr(indexer))
    }

    /// Whether the rows are within their refresh period.
    fn fresh(&self, now_ms: u64) -> bool {
        now_ms.saturating_sub(self.built_ms) < POOL_TABLE_REFRESH_MS
    }

    /// Whether the ids the rows read are still `indexer`'s: it handed none
    /// out a second time since. The count does not say which id it handed
    /// on: once it moved, any id of the rows may be another worker's, and
    /// every list's rows over that index are read again. The holder lookup
    /// tests it ([`CacheAwarePolicy::overlap_holders`]), and so does each
    /// warm-up read of a row's block count
    /// ([`CacheAwarePolicy::warmup_slice`],
    /// [`CacheAwarePolicy::warmup_divert`]), behind the read: rows that
    /// stand while another decision reads them again decide nothing by an
    /// id that changed hands.
    fn numbered(&self, indexer: &KvIndex) -> bool {
        indexer.numbers_reused() == self.reused
    }
}

/// The table of a list its caller named ([`NamedList`]): the rows of the
/// whole list, whatever part of it a request may use, so the fleet's level
/// and the warm-up's candidates do not move with the workers that were open
/// at the build. A named list has one table for as long as it lives, found
/// by the list's and the index's own addresses: the registry's slice of a
/// model's pool, a PD role's pool whose open workers change with every
/// request, a partner list.
#[derive(Debug)]
struct NamedTable {
    /// The list, as a weak handle of the snapshot's own allocation: it
    /// keeps no worker alive, and it keeps the allocation, so the address
    /// is never another list's while the table lives.
    list: Weak<[Arc<dyn Worker>]>,
    rows: Rows,
}

impl NamedTable {
    fn build(list: &Arc<[Arc<dyn Worker>]>, indexer: &Arc<KvIndex>, now_ms: u64) -> Self {
        Self {
            list: Arc::downgrade(list),
            rows: Rows::read(list, indexer, now_ms),
        }
    }

    /// The table's place among the kept ones: the addresses of its list and
    /// of its index, each its own while the table holds the weak handle.
    fn key(&self) -> (usize, usize) {
        (
            self.list.as_ptr().cast::<()>() as usize,
            self.rows.index.as_ptr() as usize,
        )
    }

    /// Whether the list and the index both live: nothing asks for a dead
    /// table again, so it leaves at the next publish.
    fn live(&self) -> bool {
        self.list.strong_count() > 0 && self.rows.index.strong_count() > 0
    }
}

/// The table of a list nobody named, by the worker at each position at the
/// build: it answers for a slice that holds the same worker at every
/// position, wherever the slice lives.
#[derive(Debug)]
struct WorkersTable {
    /// The worker at each position, as weak handles: they keep no worker
    /// alive, and they keep each worker's allocation, so an address the
    /// table holds is never another worker's while the table lives.
    worker_at: Vec<Weak<dyn Worker>>,
    rows: Rows,
}

impl WorkersTable {
    fn build(workers: &[Arc<dyn Worker>], indexer: &Arc<KvIndex>, now_ms: u64) -> Self {
        Self {
            worker_at: workers.iter().map(Arc::downgrade).collect(),
            rows: Rows::read(workers, indexer, now_ms),
        }
    }

    /// Whether `worker` is the worker the table was built from at
    /// `position`.
    fn holds(&self, position: usize, worker: &Arc<dyn Worker>) -> bool {
        self.worker_at
            .get(position)
            .is_some_and(|kept| std::ptr::addr_eq(kept.as_ptr(), Arc::as_ptr(worker)))
    }

    /// Whether the table was built from `workers` against `indexer`: the
    /// same index, and the same worker at every position, in one pass that
    /// stops at the first difference. The slice's address says nothing: a
    /// `Vec` built per request repeats one with another list in it, and
    /// never repeats across threads.
    fn describes(&self, workers: &[Arc<dyn Worker>], indexer: &Arc<KvIndex>) -> bool {
        self.rows.of_index(indexer)
            && self.worker_at.len() == workers.len()
            && workers
                .iter()
                .enumerate()
                .all(|(position, worker)| self.holds(position, worker))
    }
}

/// The table one decision reads its candidates through. A named list's
/// table comes with the caller's name for the list, so a use of a row needs
/// nothing else to place it: a named table without a name, or a name over a
/// table by its workers, cannot be written.
enum PoolTable<'a> {
    /// The table of the whole list, the caller's word on which part of it
    /// the candidates are, and the policy's count of the holders that word
    /// misplaced ([`CacheAwarePolicy::misplaced`]).
    Named {
        table: Arc<NamedTable>,
        named: NamedList<'a>,
        misplaced: &'a AtomicU64,
    },
    /// The table of exactly the candidates.
    Workers(Arc<WorkersTable>),
}

impl PoolTable<'_> {
    fn rows(&self) -> &Rows {
        match self {
            Self::Named { table, .. } => &table.rows,
            Self::Workers(table) => &table.rows,
        }
    }

    /// The candidate holding index worker `id`, when the request may use
    /// it ([`Self::candidate_at`]).
    fn candidate(&self, id: u32, workers: &[Arc<dyn Worker>]) -> Option<usize> {
        let row = *self.rows().row_of.get(&id)? as usize;
        self.candidate_at(row, workers)
    }

    /// The candidate that is the table's worker at `row`. The rows of a
    /// table by its workers are its slice's positions, each checked against
    /// the worker it was built from. A named table's row is a position of
    /// the whole list: its place among the candidates comes from the
    /// caller's positions, and the candidate there must be the list's own
    /// worker at the row, one pointer compare. A caller whose positions do
    /// not match its workers loses the holder, counted on the policy, and
    /// is never handed another worker in its place.
    fn candidate_at(&self, row: usize, workers: &[Arc<dyn Worker>]) -> Option<usize> {
        match self {
            Self::Workers(table) => {
                let same_worker = workers
                    .get(row)
                    .is_some_and(|worker| table.holds(row, worker));
                same_worker.then_some(row)
            }
            Self::Named {
                named, misplaced, ..
            } => {
                let candidate = named.candidate(row)?;
                let same_worker = workers.get(candidate).zip(named.list.get(row)).is_some_and(
                    |(worker, listed)| std::ptr::addr_eq(Arc::as_ptr(worker), Arc::as_ptr(listed)),
                );
                if !same_worker {
                    misplaced.fetch_add(1, Ordering::Relaxed);
                    return None;
                }
                Some(candidate)
            }
        }
    }
}

/// What the sampled decision made of a request.
enum Sampled {
    /// The event-driven decision over the holders and a sample of the pool:
    /// the selection, or `None` when it declined every candidate.
    Decided(Option<usize>),
    /// Not a request for the sampled decision: the pool is small, the request
    /// carries no tokens or has no event index, the configuration wants the
    /// KV-pressure gate (a reading of the whole fleet), or the sample held no
    /// eligible worker. The scan decides.
    Scan,
}

/// Which holders a decision gathers from the overlap scores. A shared chat
/// template puts a shallow overlap on most of a fleet, so the scores name
/// nearly every worker; the decision must not pay per named worker.
#[derive(Clone, Copy)]
enum Gather {
    /// The eligible holders of the deepest overlap only: what the exact
    /// maximum-group decision reads (the default policy at temperature zero,
    /// no decay in effect, no accounting). A tie wider than `cap` (a fleet
    /// sharing a chat template's head, a prompt reaching no further) is a
    /// uniform draw of `cap` of them: the expected-wait selector breaks the
    /// tie among those, as a miss is placed among a sample of the pool.
    TopGroup { cap: Option<usize> },
    /// Every eligible holder in slice order, the `cap` deepest when set.
    All { cap: Option<usize> },
}

/// Pressure-tuning inputs for [`CacheAwarePolicy::overlap_candidates_for_hashes`]: the two
/// config knobs plus the immutable load snapshot captured from the load
/// receiver at selection time, from which each worker's waiting-prefill
/// backlog (queued uncached tokens, clamped non-negative) is derived at
/// lookup. `waiting_prefill_tokens` is `None` when decay is off or no load
/// receiver is wired; workers absent from the snapshot are never decayed.
struct OverlapTuning<'a> {
    overlap_decay: f32,
    /// Zero means the exact maximum-overlap group; the policy carries the
    /// temperature for its draw, the host reads it to know which holders to
    /// gather (see [`CacheAwarePolicy::exact_maximum_decision`]).
    selection_temperature: f32,
    waiting_prefill_tokens: Option<&'a LoadSnapshot>,
}

impl LoadBalancingPolicy for CacheAwarePolicy {
    fn select_worker(&self, workers: &[Arc<dyn Worker>], info: &SelectWorkerInfo) -> Option<usize> {
        // The event-driven decision over a large pool reads the holders of
        // the request's blocks and a bounded sample of the rest; every other
        // path, and a pool the sample would cover anyway, reads the pool.
        if let Sampled::Decided(selected) = self.select_worker_sampled(workers, info) {
            return selected;
        }
        self.select_worker_scanned(workers, info)
    }

    fn on_request_complete(&self, worker_url: &str) {
        if let Some(accounting) = &self.accounting {
            accounting.release(worker_url);
        }
        self.selection.on_request_complete(worker_url);
    }

    /// Yes only while the policy books dispatches: its optimistic accounting
    /// stands (`selection_accounting_ttl_ms > 0`) or the picker of its
    /// selection policy acts on a request's end. Else `on_request_complete`
    /// does nothing, and a registry need not walk to it.
    fn hears_request_complete(&self) -> bool {
        self.accounting.is_some() || self.selection.hears_request_complete()
    }

    fn name(&self) -> &'static str {
        "cache_aware"
    }

    /// The count-pressure gate moves a request off a holder loaded well past
    /// the pool's mean (`candidate_requires_spill`; with a prefix price set,
    /// the deeper the prefix it holds, the further past), so the holder of a
    /// request's prefix keeps it until then.
    fn balances_load_against_affinity(&self) -> bool {
        true
    }

    fn needs_request_text(&self) -> bool {
        true // Cache-aware policy needs request text for cache affinity
    }

    /// With token ids the selection never reads the text (`select_worker`
    /// takes the ids first and the text only without them), so a tokenized
    /// request keeps no copy of its prompt for a retry's re-selection.
    fn needs_request_text_with_tokens(&self) -> bool {
        false
    }

    fn set_load_receiver(&self, rx: Option<LoadReceiver>) {
        // The scorer reads the feed for the expected wait; this policy reads
        // it for the spill gate, KV pressure and the waiting-prefill decay.
        let has_rx = rx.is_some();
        self.load_scorer.set_load_receiver(rx.clone());
        self.load_scorer.set_completion_tracking(has_rx);
        let mut guard = self.load_rx.write();
        *guard = rx;
        self.has_load_rx.store(has_rx, Ordering::Release);
    }

    /// Expected-wait selection needs backend snapshots for every CacheAware
    /// configuration; KV pressure and overlap decay consume them as well.
    fn needs_backend_loads(&self) -> bool {
        true
    }

    /// The event-driven path reads the model's KV-event index; without it
    /// the selection falls back to the approximate token tree.
    fn needs_kv_events(&self) -> bool {
        true
    }

    fn remove_worker(&self, url: &str) {
        // The CacheAware-specific removal path already prunes trees and hash
        // placements before the registry invokes this generic load-aware
        // hook. Keep this hook scoped to LeastLoad state so worker churn does
        // not repeat the full all-model cache scan.
        self.load_scorer.remove_worker(url);
        if let Some(accounting) = &self.accounting {
            accounting.forget_worker(url);
        }
        self.selection.on_worker_removed(url);
    }

    fn reconcile_in_flight(&self, worker_url: &str, in_flight: usize) {
        let released = self
            .accounting
            .as_ref()
            .map_or(0, |accounting| accounting.reconcile(worker_url, in_flight));
        self.selection.reconcile_in_flight(worker_url, in_flight);
        if released > 0 {
            Metrics::record_policy_inflight_reconciled(self.name(), released);
            debug!(
                worker = Endpoint::redacted_url(worker_url).as_str(),
                in_flight, released, "Released bookings whose completion never arrived"
            );
        }
    }

    fn reset(&self) {
        self.load_scorer.reset();
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Sparse key substitutions for gateway-processed images, in prompt order.
pub(crate) type PrefillImagePrefix = Arc<[(usize, [u32; 4])]>;

tokio::task_local! {
    static PREFILL_IMAGE_PREFIX: PrefillImagePrefix;
}

pub(crate) fn with_prefill_image_prefix<T>(
    prefix: Option<&PrefillImagePrefix>,
    select: impl FnOnce() -> T,
) -> T {
    match prefix {
        Some(prefix) => PREFILL_IMAGE_PREFIX.sync_scope(Arc::clone(prefix), select),
        None => select(),
    }
}

/// The event-driven index resolved once per request for the selection.
struct EventIndex<'a> {
    indexer: Arc<KvIndex>,
    block_size: usize,
    model_id: &'a str,
}

// Private helper methods for select_worker
impl CacheAwarePolicy {
    /// The decision over the whole pool: one eligibility read per worker,
    /// then the hash, tree or event-driven path. The sampled decision covers
    /// the event-driven path over a large pool; this is everything else.
    fn select_worker_scanned(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo,
    ) -> Option<usize> {
        let request_text = info.request_text;
        let request_tokens = info.tokens;

        // Single O(workers) gather: read each worker once via routing_state()
        // (status + load + processed + overload veto under one ArcSwap guard),
        // replacing the former separate passes whose per-worker guard traffic
        // dominated routing CPU at scale. Collects eligible indices, the
        // effective load sum and the minimum waiting backlog (for the
        // per-request spill gate). Final selection and credit are delegated to
        // one LeastLoad call after affinity is resolved
        // (`select_expected_wait` says what its write guard covers).
        let loads = self.active_load_snapshot();
        let loads_ref = loads.as_deref();
        let now = loads_ref.map(|_| Instant::now());
        let mut healthy_indices: Vec<usize> = Vec::with_capacity(workers.len());
        let mut local_sum = 0usize;
        let mut reported_sum = 0usize;
        let mut reported_count = 0usize;
        let mut min_backlog = u64::MAX;
        if loads_ref.is_none() {
            for (idx, worker) in workers.iter().enumerate() {
                let state = worker.routing_state();
                let eligible = info.admits(state);
                if cache_trace::enabled() && !eligible {
                    cache_trace::gate(serde_json::json!({
                        "phase": "eligibility", "worker": worker.redacted_url(),
                        "load": state.load, "overloaded": state.overloaded,
                        "eligible": false,
                    }));
                }
                if eligible {
                    healthy_indices.push(idx);
                    local_sum += state.load;
                }
            }
        } else {
            let tally = self.load_scorer.read_tally();
            for (idx, worker) in workers.iter().enumerate() {
                let state = worker.routing_state();
                let eligible = info.admits(state);
                if cache_trace::enabled() && !eligible {
                    cache_trace::gate(serde_json::json!({
                        "phase": "eligibility", "worker": worker.redacted_url(),
                        "load": state.load, "overloaded": state.overloaded,
                        "eligible": false,
                    }));
                }
                // The overload veto costs nothing here: `state` is the word this
                // pass already loaded for health, circuit breaker and load.
                if eligible {
                    healthy_indices.push(idx);
                    local_sum += state.load;
                    if let Some((fresh, since_tokens, since_reqs)) =
                        fresh_rank_credit_for(loads_ref, worker.as_ref(), now, Some(&tally))
                            .filter(|(fresh, _, _)| fresh.all_fresh)
                    {
                        reported_sum += effective_load(state.load, Some(fresh), since_reqs);
                        min_backlog = min_backlog.min(worker_backlog(
                            state.load,
                            fresh,
                            since_tokens,
                            since_reqs,
                        ));
                        reported_count += 1;
                    }
                }
            }
        }

        if healthy_indices.is_empty() {
            return None;
        }
        let spill = SpillPoolContext {
            loads: loads_ref,
            now,
            avg_local_load: local_sum as f64 / healthy_indices.len() as f64,
            avg_reported_load: (reported_count > 0)
                .then(|| reported_sum as f64 / reported_count as f64),
            all_reported: reported_count == healthy_indices.len(),
            min_backlog: (reported_count > 0).then_some(min_backlog),
        };

        // Determine the model for this set of workers (router pre-filters by model)
        // All workers should be from the same model
        let model_id = normalize_model_key(workers[healthy_indices[0]].model_id());

        // Hash mode: TTL'd exact-match placement index; the radix trees are
        // neither consulted nor populated.
        if self.config.cache_index == CacheIndexKind::Hash {
            return self.select_worker_hash(workers, info, &healthy_indices, spill, model_id);
        }

        // Abandon cache affinity fleet-wide only under backend KV pressure;
        // request-count and waiting-queue pressure are applied per request to
        // the selected candidate inside each affinity path.
        if self.is_kv_imbalanced_with_loads(workers, &healthy_indices, loads_ref) {
            return self.select_worker_fallback(workers, info, &healthy_indices, model_id);
        }

        // Cache-aware routing when balanced — three types (mutually exclusive):
        //   1. Event-driven: KV index overlap scoring (token ids, with KV events)
        //   2. Approximate token tree: TokenTree prefix matching (token ids, no events)
        //   3. Approximate string tree: Tree prefix matching (text)
        if let Some(tokens) = request_tokens {
            // Event-driven mode re-hashes engine-reported blocks from their
            // token ids on both sides, so it keys a namespace through the
            // hash seed rather than a marker (see cache_namespace.rs); the
            // approximate and hash modes below key under the marker.
            if let Some(index) = self.event_index_for(model_id) {
                self.select_worker_event_driven(
                    workers,
                    tokens,
                    &healthy_indices,
                    spill,
                    &index,
                    info,
                )
            } else {
                self.select_worker_with_tokens(
                    workers,
                    tokens,
                    &healthy_indices,
                    spill,
                    model_id,
                    info,
                )
            }
        } else {
            let text = request_text.unwrap_or("");
            self.select_worker_with_text(workers, text, &healthy_indices, spill, model_id, info)
        }
    }

    /// The event-driven decision for a pool larger than twice
    /// [`FLEET_SAMPLE`]: eligibility is read for a uniform sample of the pool
    /// (the miss path's choices, the spill targets, the count-pressure gate's
    /// fleet mean) and for the holders the index names, never for the whole
    /// pool. A sample without one eligible worker defers to the scan, which
    /// finds any that remain.
    ///
    /// A pool is one model's workers (the router pre-filters by model), and
    /// the scan names the model from its first healthy one. The first worker
    /// names it here, before a worker is drawn: a model without an event
    /// index is the scan's to decide, and no sample is drawn and read for a
    /// decision that has no use for it.
    fn select_worker_sampled(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo,
    ) -> Sampled {
        let Some(tokens) = info.tokens else {
            return Sampled::Scan;
        };
        if workers.len() <= 2 * FLEET_SAMPLE
            || self.config.cache_index == CacheIndexKind::Hash
            || self.kv_pressure_gate_configured()
        {
            return Sampled::Scan;
        }
        let pool_model = normalize_model_key(workers[0].model_id());
        let Some(pool_index) = self.event_index_for(pool_model) else {
            return Sampled::Scan;
        };
        let loads = self.active_load_snapshot();
        let loads_ref = loads.as_deref();
        let now = loads_ref.map(|_| Instant::now());
        let mut sample = [0usize; FLEET_SAMPLE];
        let mut sampled = 0usize;
        let mut local_sum = 0usize;
        let mut reported_sum = 0usize;
        let mut reported_count = 0usize;
        let mut min_backlog = u64::MAX;
        let mut rng = rand::rng();
        if loads_ref.is_none() {
            // Draws with replacement, repeats dropped: above twice the sample
            // size a repeat costs a slot and nothing else.
            for _ in 0..2 * FLEET_SAMPLE {
                if sampled == FLEET_SAMPLE {
                    break;
                }
                let idx = rng.random_range(0..workers.len());
                if sample[..sampled].contains(&idx) {
                    continue;
                }
                let state = workers[idx].routing_state();
                if info.admits(state) {
                    sample[sampled] = idx;
                    sampled += 1;
                    local_sum += state.load;
                }
            }
        } else {
            let tally = self.load_scorer.read_tally();
            for _ in 0..2 * FLEET_SAMPLE {
                if sampled == FLEET_SAMPLE {
                    break;
                }
                let idx = rng.random_range(0..workers.len());
                if sample[..sampled].contains(&idx) {
                    continue;
                }
                let state = workers[idx].routing_state();
                if info.admits(state) {
                    sample[sampled] = idx;
                    sampled += 1;
                    local_sum += state.load;
                    if let Some((fresh, since_tokens, since_reqs)) =
                        fresh_rank_credit_for(loads_ref, workers[idx].as_ref(), now, Some(&tally))
                            .filter(|(fresh, _, _)| fresh.all_fresh)
                    {
                        reported_sum += effective_load(state.load, Some(fresh), since_reqs);
                        min_backlog = min_backlog.min(worker_backlog(
                            state.load,
                            fresh,
                            since_tokens,
                            since_reqs,
                        ));
                        reported_count += 1;
                    }
                }
            }
        }
        if sampled == 0 {
            return Sampled::Scan;
        }
        let sample = &mut sample[..sampled];
        sample.sort_unstable();
        let spill = SpillPoolContext {
            loads: loads_ref,
            now,
            avg_local_load: local_sum as f64 / sampled as f64,
            avg_reported_load: (reported_count > 0)
                .then(|| reported_sum as f64 / reported_count as f64),
            all_reported: reported_count == sampled,
            min_backlog: (reported_count > 0).then_some(min_backlog),
        };
        // The sample's first worker names the index the decision reads; on a
        // pool of one model that is the pool's own.
        let model_id = normalize_model_key(workers[sample[0]].model_id());
        let index = if model_id == pool_model {
            pool_index
        } else {
            let Some(index) = self.event_index_for(model_id) else {
                return Sampled::Scan;
            };
            index
        };
        Sampled::Decided(
            self.select_worker_event_driven(workers, tokens, sample, spill, &index, info),
        )
    }

    /// Whether the decision is the exact maximum-overlap group: the default
    /// selection policy at temperature zero, no decay in effect and no
    /// accounting. Then only the deepest holders are gathered; every other
    /// configuration reads each holder.
    fn exact_maximum_decision(&self, tuning: &OverlapTuning<'_>) -> bool {
        self.selection.name() == cost::DEFAULT_POLICY
            && tuning.selection_temperature <= 0.0
            && self.accounting.is_none()
            && (tuning.overlap_decay <= 0.0 || tuning.waiting_prefill_tokens.is_none())
    }

    /// Whether the KV-pressure gate is configured: it reads the whole
    /// fleet's token usage, so the decision reads the pool.
    fn kv_pressure_gate_configured(&self) -> bool {
        self.config.balance_token_usage_threshold < 1.0
            || self.config.overload_token_usage_threshold < 1.0
    }

    /// The table of a named list under `indexer`: found among the kept ones
    /// by the two addresses, built from the whole list, and refreshed like
    /// any other. A publish drops the tables whose list or index died, so
    /// the kept ones are the live lists', however many they are, and says
    /// what the callers' positions lost since the last one. The decisions
    /// that meet a list before its first table is published each build one,
    /// and the last publish stays: the single flight is the rebuild's
    /// alone.
    fn named_table(
        &self,
        list: &Arc<[Arc<dyn Worker>]>,
        indexer: &Arc<KvIndex>,
        now_ms: u64,
    ) -> Arc<NamedTable> {
        let key = (
            Arc::as_ptr(list).cast::<()>() as usize,
            Arc::as_ptr(indexer) as usize,
        );
        let mut rebuilds = false;
        {
            let tables = self.named_tables.load();
            if let Ok(at) = tables.binary_search_by_key(&key, |table| table.key()) {
                let table = &tables[at];
                if (table.rows.fresh(now_ms) && table.rows.numbered(indexer))
                    || self.pool_table_building.swap(true, Ordering::AcqRel)
                {
                    return Arc::clone(table);
                }
                rebuilds = true;
            }
        }
        let table = Arc::new(NamedTable::build(list, indexer, now_ms));
        self.named_tables.rcu(|tables| {
            let mut next: Vec<Arc<NamedTable>> = tables
                .iter()
                .filter(|kept| kept.live() && kept.key() != key)
                .cloned()
                .collect();
            let at = next.partition_point(|kept| kept.key() < key);
            next.insert(at, Arc::clone(&table));
            next
        });
        let misplaced = self.misplaced.swap(0, Ordering::Relaxed);
        if misplaced > 0 {
            // The count is the policy's; the list is the one published now.
            let first = list.first();
            warn!(
                misplaced,
                model_id = first.map(|worker| worker.model_id()),
                role = ?first.map(|worker| worker.worker_type()),
                "Callers' positions did not match their named lists; the holders were dropped"
            );
        }
        if rebuilds {
            self.pool_table_building.store(false, Ordering::Release);
        }
        table
    }

    /// The table of a list nobody named under `indexer`: the one kept when
    /// it is fresh and its ids are still the index's ([`Rows::numbered`]),
    /// a stale one while another decision rebuilds it, else
    /// built here and published, the oldest leaving past
    /// [`POOL_TABLES_KEPT`].
    fn workers_table(
        &self,
        workers: &[Arc<dyn Worker>],
        indexer: &Arc<KvIndex>,
        now_ms: u64,
    ) -> Arc<WorkersTable> {
        let mut rebuilds = false;
        {
            let tables = self.pool_tables.load();
            if let Some(table) = tables
                .iter()
                .find(|table| table.describes(workers, indexer))
            {
                if (table.rows.fresh(now_ms) && table.rows.numbered(indexer))
                    || self.pool_table_building.swap(true, Ordering::AcqRel)
                {
                    return Arc::clone(table);
                }
                rebuilds = true;
            }
        }
        let table = Arc::new(WorkersTable::build(workers, indexer, now_ms));
        self.pool_tables.rcu(|tables| {
            let mut next: Vec<Arc<WorkersTable>> = tables
                .iter()
                .filter(|kept| !kept.describes(workers, indexer))
                .cloned()
                .collect();
            if next.len() >= POOL_TABLES_KEPT {
                if let Some(oldest) = next
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, kept)| kept.rows.built_ms)
                    .map(|(position, _)| position)
                {
                    next.swap_remove(oldest);
                }
            }
            next.push(Arc::clone(&table));
            next
        });
        if rebuilds {
            self.pool_table_building.store(false, Ordering::Release);
        }
        table
    }

    /// The pool table for `workers` under `indexer`. A list its caller
    /// names has the table of the whole list ([`Self::named_table`]), read
    /// through that name; any other is found by the workers it holds
    /// ([`Self::workers_table`]). Either way only the rebuild of a stale
    /// table takes the building flag, and only it gives the flag back: a
    /// table built for a list that had none leaves a rebuild running beside
    /// it its flag.
    fn pool_table<'a>(
        &'a self,
        workers: &[Arc<dyn Worker>],
        named: Option<&NamedList<'a>>,
        indexer: &Arc<KvIndex>,
        now_ms: u64,
    ) -> PoolTable<'a> {
        match named {
            Some(named) => PoolTable::Named {
                table: self.named_table(named.list, indexer, now_ms),
                named: *named,
                misplaced: &self.misplaced,
            },
            None => PoolTable::Workers(self.workers_table(workers, indexer, now_ms)),
        }
    }

    /// The union of two ascending position lists, ascending: the eligible
    /// workers a decision read and the holders, which a sampled decision's
    /// list need not contain.
    fn merge_rows(eligible: &[usize], candidates: &[OverlapCandidate]) -> Vec<usize> {
        let mut rows = Vec::with_capacity(eligible.len() + candidates.len());
        let (mut i, mut j) = (0, 0);
        loop {
            let next = match (eligible.get(i), candidates.get(j)) {
                (Some(&idx), Some(candidate)) if idx < candidate.idx => {
                    i += 1;
                    idx
                }
                (Some(&idx), Some(candidate)) if idx == candidate.idx => {
                    i += 1;
                    j += 1;
                    idx
                }
                (_, Some(candidate)) => {
                    j += 1;
                    candidate.idx
                }
                (Some(&idx), None) => {
                    i += 1;
                    idx
                }
                (None, None) => break,
            };
            rows.push(next);
        }
        rows
    }

    /// The event-driven index for this model: its indexer and block size.
    /// `None` when there is no monitor or indexer, or the indexer is empty
    /// (startup, reconnect), so routing falls through to the approximate
    /// token tree instead of taking the event-driven path with no data and
    /// landing on a fallback. One monitor lock and one indexer lookup serve
    /// both this check and the selection that follows.
    fn event_index_for<'a>(&self, model_id: &'a str) -> Option<EventIndex<'a>> {
        let guard = self.kv_monitor.read();
        let monitor = guard.as_ref()?;
        let indexer = monitor.get_indexer(model_id)?;
        if indexer.is_empty() {
            return None;
        }
        // Per-model block_size: learned from events > config default
        let block_size = monitor
            .block_size(model_id)
            .unwrap_or(self.config.block_size);
        Some(EventIndex {
            indexer,
            block_size,
            model_id,
        })
    }

    /// How many pool tables are kept: the named lists', then the unnamed
    /// lists'. What a test of the routers reads of them.
    #[cfg(test)]
    pub(crate) fn kept_tables(&self) -> (usize, usize) {
        (
            self.named_tables.load().len(),
            self.pool_tables.load().len(),
        )
    }

    /// Check if an event-driven indexer exists with data for this model.
    #[cfg(test)]
    fn has_event_indexer(&self, model_id: &str) -> bool {
        self.event_index_for(model_id).is_some()
    }

    /// The shared load snapshot for waiting-prefill decay, or `None` when
    /// decay is off or no active snapshot was captured for this decision.
    fn waiting_prefill_snapshot<'a>(
        &self,
        spill: SpillPoolContext<'a>,
    ) -> Option<&'a LoadSnapshot> {
        (self.config.overlap_decay > 0.0)
            .then_some(spill.loads)
            .flatten()
    }

    /// Request inputs for the tree paths: units are tokens (token tree) or
    /// chars (string tree); the trees carry no prefix hashes.
    fn tree_request(&self, units: usize, avg_load: f64) -> RequestInputs<'static> {
        let block_size = self.config.block_size.max(1);
        RequestInputs {
            prompt_tokens: units,
            block_size,
            request_blocks: (units / block_size).max(1),
            avg_load,
            prefix_hashes: None,
        }
    }

    /// Select one final worker with LeastLoad's expected-wait algorithm and
    /// credit it, in one call. Up to `HELD_GUARD_CANDIDATES` candidates (the
    /// usual holder set) one write guard covers the scores and the credit;
    /// above it (a spill set on most pools) the scores are read without the
    /// tally's write guard and the credit lands under it, so every decision
    /// in flight at once can pick the same worker before any of their
    /// credits lands (see `select_min_expected_wait`). CacheAware must call
    /// this exactly once per successful dispatch, after cache affinity and
    /// spill logic have fixed the candidate set.
    fn select_expected_wait(
        &self,
        workers: &[Arc<dyn Worker>],
        candidates: &[usize],
        info: &SelectWorkerInfo,
    ) -> Option<usize> {
        self.load_scorer
            .select_min_expected_wait(workers, candidates, info, self.name())
    }

    /// [`Self::select_expected_wait`] over holders of the request's prefix,
    /// `held` giving the tokens each holds. With `balance_uncached_credit`
    /// the winner is credited the prompt it still has to prefill, its token
    /// count less the held tokens, never under the mean prefill nor over the
    /// whole prompt (a miss's credit), instead of the whole prompt: a hit on
    /// a long cached conversation is not booked as the full context's work,
    /// so the next miss is not steered away from that worker as if it were.
    /// Requests without token ids keep the mean-prefill credit, and decode
    /// picks the whole prompt (a decode worker prefills nothing).
    fn select_expected_wait_on_holders(
        &self,
        workers: &[Arc<dyn Worker>],
        candidates: &[usize],
        held: &[(usize, f64)],
        info: &SelectWorkerInfo,
    ) -> Option<usize> {
        let credited = self.config.balance_uncached_credit && info.role != WorkerRole::Decode;
        let Some(tokens) = info.tokens.filter(|_| credited) else {
            return self.select_expected_wait(workers, candidates, info);
        };
        let prompt = tokens.len() as u64;
        let floor = u64::from(self.load_scorer.mean_prefill_tokens());
        let uncached = |idx: usize| {
            let held_tokens = held
                .iter()
                .find(|&&(holder, _)| holder == idx)
                .map_or(0.0, |&(_, held_tokens)| held_tokens);
            ((prompt as f64 - held_tokens).max(0.0) as u64)
                .max(floor)
                .min(prompt)
        };
        self.load_scorer.select_min_expected_wait_credited(
            workers,
            candidates,
            info,
            self.name(),
            Some(&uncached),
        )
    }

    /// The count-pressure gate's comparison alone, with no trace record: a
    /// worker holding more than `balance_rel_threshold` times the mean load
    /// AND the absolute margin ([`Self::absolute_margin`]) above it is over
    /// the gate. `held_tokens` is the request's prefix the worker already
    /// holds (0 for a worker that is not a holder). The affinity path
    /// records its decision through [`Self::candidate_requires_spill`]; the
    /// warm-up slice checks its candidates here, so a thin-overlap miss
    /// writes no gate entries for workers it did not pick.
    fn over_count_pressure_gate(&self, load: f64, avg_load: f64, held_tokens: f64) -> bool {
        load > avg_load * f64::from(self.config.balance_rel_threshold)
            && load > avg_load + self.absolute_margin(avg_load, held_tokens)
    }

    /// The gate's absolute margin at `avg_load` for a worker holding
    /// `held_tokens` of the request's prefix: `balance_abs_threshold`
    /// requests above the mean, capped at the larger of the in-flight
    /// count's natural swing at this mean (two standard deviations of a
    /// Poisson count, `2 * sqrt(avg_load)`, rounded up to whole requests)
    /// and the held prefix's price ([`Self::held_prefix_margin`]), and never
    /// under [`MIN_ABSOLUTE_MARGIN`] unless the configured value is lower
    /// still (0 leaves the relative margin to decide alone). A fixed
    /// absolute margin sized for a large pool cannot clear in a pool whose
    /// per-worker in-flight count stays below it (two workers at 32 in
    /// flight: the busier one would need 80 at a margin of 64), so cache
    /// affinity there was never balanced at all, whatever the skew. Sized to
    /// the swing, the margin still tells steady-state variance from pressure
    /// at every mean: a worker two standard deviations above the fleet is
    /// not noise (a mean of 16: eight requests; a mean of 4: four), the
    /// configured value caps it, and the floor keeps a handful of requests
    /// on an otherwise idle fleet from counting as pressure. A spill gives
    /// the held prefix up, and the spill target prefills it again (a long
    /// conversation's follow-up holds nearly all of its context): with a
    /// price set, the holder keeps the request until its excess load is
    /// worth that recompute, so a deep prefix stays put up to the configured
    /// margin and a shallow one balances as the swing allows. The price
    /// counts the holder's whole match, even when the spill target holds
    /// part of it. The margin is not tied
    /// to the relative one, so a tight relative threshold (1.1) does not
    /// turn one idle worker in a loaded fleet into a spill of every busy
    /// holder.
    fn absolute_margin(&self, avg_load: f64, held_tokens: f64) -> f64 {
        let configured = self.config.balance_abs_threshold as f64;
        let swing = (2.0 * avg_load.sqrt()).ceil();
        configured.min(
            swing
                .max(MIN_ABSOLUTE_MARGIN)
                .max(self.held_prefix_margin(held_tokens)),
        )
    }

    /// A held prefix in requests' worth of prefill: `held_tokens` over
    /// `balance_prefix_margin_tokens`, rounded up. 0 when the price is 0 (the
    /// default), which leaves the margin to the swing alone.
    fn held_prefix_margin(&self, held_tokens: f64) -> f64 {
        let price = self.config.balance_prefix_margin_tokens;
        if price == 0 || held_tokens <= 0.0 {
            return 0.0;
        }
        (held_tokens / f64::from(price)).ceil()
    }

    /// Fresh backend rank summary (complete or partial lower bound) and
    /// outstanding post-sample dispatch count for `worker`, read under the
    /// caller's shared tally guard so gate loops never re-lock per candidate.
    #[inline]
    fn spill_inputs(
        worker: &dyn Worker,
        spill: SpillPoolContext<'_>,
        tally: Option<&TallyReadGuard<'_>>,
    ) -> (Option<FreshRankLoad>, usize) {
        match fresh_rank_credit_for(spill.loads, worker, spill.now, tally) {
            Some((fresh, _, since_reqs)) => (Some(fresh), since_reqs),
            None => (None, 0),
        }
    }

    /// Count-pressure comparison using separated fresh-reporter and local-pool
    /// baselines so an expired peer never drags the reported mean down, while
    /// local load still spills across mixed or dark fleets without falsely
    /// spilling balanced multi-replica pools where every peer reports.
    #[inline]
    fn over_dual_count_gate(
        &self,
        local: usize,
        fresh: Option<FreshRankLoad>,
        since_reqs: usize,
        spill: SpillPoolContext<'_>,
        priced_held: f64,
    ) -> bool {
        if fresh.is_some() {
            let eff = effective_load(local, fresh, since_reqs) as f64;
            let reported_over = spill
                .avg_reported_load
                .is_some_and(|avg| self.over_count_pressure_gate(eff, avg, priced_held));
            let local_over = !spill.all_reported
                && self.over_count_pressure_gate(local as f64, spill.avg_local_load, priced_held);
            reported_over || local_over
        } else {
            self.over_count_pressure_gate(local as f64, spill.avg_local_load, priced_held)
        }
    }

    /// The spill gate's comparison alone, with no trace record: a worker trips
    /// when its count clears the dual count-pressure gate OR when its fresh
    /// reported waiting queue exceeds the reporting pool's least-backlogged
    /// worker by more than both `held_tokens` and one mean prefill.
    fn over_spill_gate(
        &self,
        workers: &[Arc<dyn Worker>],
        idx: usize,
        spill: SpillPoolContext<'_>,
        held_tokens: f64,
        price_held: bool,
        tally: Option<&TallyReadGuard<'_>>,
    ) -> bool {
        let worker = workers[idx].as_ref();
        let local = worker.load();
        let priced_held = if price_held { held_tokens } else { 0.0 };
        if spill.loads.is_none() {
            return self.over_count_pressure_gate(local as f64, spill.avg_local_load, priced_held);
        }
        let (report, since_reqs) = Self::spill_inputs(worker, spill, tally);
        if self.over_dual_count_gate(local, report, since_reqs, spill, priced_held) {
            return true;
        }
        let Some(min_backlog) = spill.min_backlog else {
            return false;
        };
        let queued = reported_queued_tokens(report);
        over_queue_gate(queued, min_backlog, held_tokens)
    }

    /// Per-request spill predicate: over `balance_rel_threshold` times the
    /// relevant pool mean AND the absolute margin above it (reported effective
    /// load among fresh reporters, plus local in-flight across all eligible
    /// workers whenever any peer lacks a fresh report), OR actively queueing
    /// above the reporting pool's least-backlogged worker by more than both
    /// `held_tokens` and one mean prefill. When tripped, the request spills to
    /// the expected-wait worker instead. Affinity paths insert for the spill
    /// target, so a prefix whose home saturates gains an additional tenant —
    /// hot prefixes replicate instead of queueing behind one engine. Both
    /// count margins must clear so the count gate neither fires on
    /// steady-state variance (relative alone would, at low means) nor stays
    /// blind to a deep queue (absolute alone would, at high means). Outside
    /// the fleet-wide KV-pressure fallback, a request with no holder is routed
    /// among the workers under the same gate ([`Self::ungated_candidates`]),
    /// so a burst of misses is bounded by the margins a hit spills at.
    fn candidate_requires_spill(
        &self,
        workers: &[Arc<dyn Worker>],
        selected: usize,
        spill: SpillPoolContext<'_>,
        held_tokens: f64,
        price_held: bool,
        tally: Option<&TallyReadGuard<'_>>,
    ) -> bool {
        let worker = workers[selected].as_ref();
        let local = worker.load();
        let priced_held = if price_held { held_tokens } else { 0.0 };
        if spill.loads.is_none() && !cache_trace::enabled() {
            return self.over_count_pressure_gate(local as f64, spill.avg_local_load, priced_held);
        }
        let (report, since_reqs) = Self::spill_inputs(worker, spill, tally);
        let reported = report.map_or(0, reported_requests);
        let load = effective_load(local, report, since_reqs) as f64;
        let count_spill = self.over_dual_count_gate(local, report, since_reqs, spill, priced_held);
        let queued = reported_queued_tokens(report);
        let queue_spill = spill
            .min_backlog
            .is_some_and(|min_backlog| over_queue_gate(queued, min_backlog, held_tokens));
        let requires_spill = count_spill || queue_spill;
        if cache_trace::enabled() {
            let trace_avg = if report.is_some() {
                spill.avg_reported_load.unwrap_or(spill.avg_local_load)
            } else {
                spill.avg_local_load
            };
            cache_trace::gate(serde_json::json!({
                "worker": workers[selected].redacted_url(), "load": load, "local_load": local,
                "reported_requests": reported, "since_poll_requests": since_reqs,
                "average_load": trace_avg, "average_local_load": spill.avg_local_load,
                "relative_threshold": self.config.balance_rel_threshold,
                "absolute_threshold": self.config.balance_abs_threshold,
                "held_tokens": held_tokens,
                "prefix_margin_tokens": self.config.balance_prefix_margin_tokens,
                "absolute_margin": self.absolute_margin(trace_avg, priced_held),
                "queued_tokens": queued, "min_backlog": spill.min_backlog,
                "count_spill": count_spill, "queue_spill": queue_spill, "spill": requires_spill,
            }));
        }
        requires_spill
    }

    /// The warm-up slice: one cache miss in `1 / share` goes to the
    /// least-loaded warming worker, so a returned, new or emptied worker
    /// builds a cache instead of idling behind the fleet's affinity (on the
    /// real fleet a restarted worker went a minute without a request; in the
    /// soaks a worker whose index a publisher-restart resync had emptied never
    /// saw a request again, every prompt holding an overlap elsewhere). The
    /// candidates are the pool table's, chosen at its build (refreshed every
    /// second, sooner once an index id changed hands): workers thinner than
    /// the fleet (see
    /// [`liveness::Warmup::is_thin`]) whatever the fleet's age, else the
    /// workers inside the warm-up window unless every worker is (a young
    /// fleet slices nothing, a miss getting a load-balanced pick anyway); a
    /// settled fleet pays nothing here. Each candidate is checked live before
    /// the pick: still eligible, still warming, and under the count-pressure
    /// gate an affinity pick obeys (`balance_rel_threshold` times the mean
    /// in-flight and the absolute margin above it), so a thin worker that
    /// cannot admit what it is sent (an in-transit backlog, a throttled
    /// admission) is not fed one miss in `1 / share` while the rest of the
    /// pool idles. The pick is credited through the expected-wait selector
    /// like any other.
    fn warmup_slice(
        &self,
        workers: &[Arc<dyn Worker>],
        table: &PoolTable<'_>,
        indexer: &KvIndex,
        info: &SelectWorkerInfo,
        spill: SpillPoolContext<'_>,
    ) -> Option<usize> {
        if table.rows().warming.is_empty() {
            return None;
        }
        let warmup = liveness::warmup();
        if warmup.share <= 0.0 {
            return None;
        }
        let mut pick: Option<(usize, usize)> = None;
        let mut tied = 0u32;
        let mut rng = rand::rng();
        {
            let tally = spill.loads.map(|_| self.load_scorer.read_tally());
            for &row in &table.rows().warming {
                let row = row as usize;
                let Some(idx) = table.candidate_at(row, workers) else {
                    continue;
                };
                let worker = &workers[idx];
                let state = worker.routing_state();
                if !info.admits(state) {
                    continue;
                }
                let indexed = table.rows().id_at[row].map(|id| indexer.worker_block_count(id));
                // The count is this worker's while the index handed no id out
                // again since the rows were read; behind that it may be another
                // worker's, so nothing is sliced by it and no baseline booked.
                if !table.rows().numbered(indexer) {
                    return None;
                }
                let grown = indexed.map(|indexed| worker.warmup_growth(indexed));
                if !warmup.applies(
                    worker.admitted_age(),
                    grown,
                    indexed.unwrap_or(0),
                    table.rows().fleet_level,
                ) {
                    continue;
                }
                if self.over_spill_gate(workers, idx, spill, 0.0, false, tally.as_ref()) {
                    continue;
                }
                match pick {
                    Some((_, load)) if state.load > load => {}
                    Some((_, load)) if state.load == load => {
                        // Equal loads draw uniformly: an idle warming fleet must
                        // not hand every slice to its lowest position.
                        tied += 1;
                        if rng.random_range(0..=tied) == 0 {
                            pick = Some((idx, state.load));
                        }
                    }
                    _ => {
                        pick = Some((idx, state.load));
                        tied = 0;
                    }
                }
            }
        }
        let (idx, _) = pick?;
        if !self
            .warmup_misses
            .fetch_add(1, Ordering::Relaxed)
            .is_multiple_of(warmup.period())
        {
            return None;
        }
        self.select_expected_wait(workers, &[idx], info)
    }

    /// The thin worker's share of hits. On a replay where every request has
    /// a holder (the Mooncake trace: a system prompt or a chat template in
    /// front of everything) the miss path never runs, so a worker whose
    /// index a resync emptied gets nothing from the slice and idles for good
    /// (the churn runs c1 and c2, the soaks s6 and s7: one worker lost per
    /// publisher restart, for half an hour). One hit in
    /// `Warmup::divert_every` therefore goes to the least-loaded thin worker
    /// although another holds its prefix, the recompute accepted: shallow
    /// overlaps first (at most [`DIVERT_SHALLOW_SHARE`] of the request), any
    /// hit once a window of `divert_every` hits passed without a shallow
    /// one, but a deep hit only away from a holder with more in flight than
    /// the thin worker (the least loaded of the request's deepest holders in
    /// `candidates`, where the request goes otherwise): recomputing a deep
    /// overlap is worth it where the request would queue, not on an idle
    /// fleet, where a single client's multi-turn continuations were
    /// recomputed from scratch on every worker joining a scale-out, one
    /// continuation in eight losing its whole context; never while the thin
    /// worker has anything in flight unless its last diversion is older than
    /// [`DIVERT_WINDOW_MS`] (the stamp lives on the worker, so it survives
    /// the table's rebuilds), so a hot fleet is not disturbed; and only until
    /// its index crosses the thinness ratio of the fleet's level. Equal loads
    /// draw uniformly like the slice. A fleet with no thin worker returns
    /// before any clock read or counter: this costs the steady state nothing.
    /// Protection and the liveness vetoes apply through the routing state as
    /// everywhere; the pick is credited through the expected-wait selector
    /// like the slice's.
    fn warmup_divert(
        &self,
        workers: &[Arc<dyn Worker>],
        table: &PoolTable<'_>,
        indexer: &KvIndex,
        info: &SelectWorkerInfo,
        candidates: &[OverlapCandidate],
        overlap_share: f64,
    ) -> Option<usize> {
        if table.rows().thin.is_empty() {
            return None;
        }
        let warmup = liveness::warmup();
        if warmup.divert_every == 0 || warmup.share <= 0.0 {
            return None;
        }
        let shallow = overlap_share <= DIVERT_SHALLOW_SHARE;
        if shallow {
            self.divert_shallow_seen.store(true, Ordering::Relaxed);
        }
        let hits = self
            .divert_hits
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_add(1);
        let shallow_seen = self.divert_shallow_seen.load(Ordering::Relaxed);
        let due = (hits >= warmup.divert_every && (shallow || !shallow_seen))
            || hits >= warmup.divert_every.saturating_mul(2);
        if !due {
            return None;
        }
        // What a deep hit's thin worker is measured against: the least
        // loaded of the request's deepest holders, read only once a deep hit
        // is due. A thin worker among them recomputes nothing and is exempt.
        let deepest: Vec<usize> = if shallow {
            Vec::new()
        } else {
            let best = candidates
                .iter()
                .map(|candidate| candidate.raw_score)
                .fold(0.0_f64, f64::max);
            candidates
                .iter()
                .filter(|candidate| candidate.raw_score >= best)
                .map(|candidate| candidate.idx)
                .collect()
        };
        let holder_load = deepest.iter().map(|&holder| workers[holder].load()).min();
        let now = liveness::now_ms();
        let mut pick: Option<(usize, usize)> = None;
        let mut tied = 0u32;
        let mut rng = rand::rng();
        for &row in &table.rows().thin {
            let row = row as usize;
            let Some(idx) = table.candidate_at(row, workers) else {
                continue;
            };
            let worker = &workers[idx];
            let state = worker.routing_state();
            if !info.admits(state) {
                continue;
            }
            let indexed = table.rows().id_at[row].map_or(0, |id| indexer.worker_block_count(id));
            // As in the slice: a count read by an id that changed hands
            // since the rows were read diverts no hit.
            if !table.rows().numbered(indexer) {
                return None;
            }
            if !warmup.is_thin(indexed, table.rows().fleet_level) {
                continue;
            }
            if state.load > 0 && now < worker.divert_until_ms() {
                continue;
            }
            if holder_load.is_some_and(|holder_load| state.load >= holder_load)
                && !deepest.contains(&idx)
            {
                continue;
            }
            match pick {
                Some((_, load)) if state.load > load => {}
                Some((_, load)) if state.load == load => {
                    tied += 1;
                    if rng.random_range(0..=tied) == 0 {
                        pick = Some((idx, state.load));
                    }
                }
                _ => {
                    pick = Some((idx, state.load));
                    tied = 0;
                }
            }
        }
        let (idx, _) = pick?;
        self.divert_hits.store(0, Ordering::Relaxed);
        self.divert_shallow_seen.store(false, Ordering::Relaxed);
        workers[idx].note_diverted(now + DIVERT_WINDOW_MS);
        self.select_expected_wait(workers, &[idx], info)
    }

    /// Resolve an affinity score group to one final worker. Each affinity
    /// candidate comes with the tokens of the request's prefix it holds,
    /// which its pressure gate weighs, except on a decode pick: a decode
    /// worker prefills nothing again, so it keeps the swing's margin. Safe
    /// affinity candidates retain
    /// priority; only when every tied holder trips the pressure gate do we
    /// scan the healthy fleet for non-gated spill targets. The expected-wait
    /// selector both chooses and credits the result under one lock, so no
    /// provisional holder is ever accounted.
    fn select_final_from_affinity(
        &self,
        workers: &[Arc<dyn Worker>],
        affinity_candidates: &[(usize, f64)],
        healthy_indices: &[usize],
        spill: SpillPoolContext<'_>,
        info: &SelectWorkerInfo,
    ) -> Option<usize> {
        let decode = info.role == WorkerRole::Decode;
        let priced = self.config.balance_prefix_margin_tokens > 0 && !decode;
        let (safe_affinity, margin_held, spill_or_ungated) = {
            let tally = spill.loads.map(|_| self.load_scorer.read_tally());
            let safe_affinity: Vec<usize> = affinity_candidates
                .iter()
                .filter(|&&(idx, held_tokens)| {
                    let held_tokens = if decode { 0.0 } else { held_tokens };
                    !self.candidate_requires_spill(
                        workers,
                        idx,
                        spill,
                        held_tokens,
                        priced,
                        tally.as_ref(),
                    )
                })
                .map(|&(idx, _)| idx)
                .collect();
            if !safe_affinity.is_empty() {
                // Kept only by the held prefix: the swing-sized margin alone
                // would have spilled every safe holder.
                let margin_held = priced
                    && safe_affinity.iter().all(|&idx| {
                        let worker = workers[idx].as_ref();
                        let (report, since_reqs) =
                            Self::spill_inputs(worker, spill, tally.as_ref());
                        self.over_dual_count_gate(worker.load(), report, since_reqs, spill, 0.0)
                    });
                (safe_affinity, margin_held, Vec::new())
            } else if affinity_candidates.is_empty() {
                let candidates =
                    self.ungated_candidates(workers, healthy_indices, spill, tally.as_ref());
                (Vec::new(), false, candidates)
            } else {
                // A spill target gives no prefix up: its gate is the swing's.
                let spill_candidates: Vec<usize> = healthy_indices
                    .iter()
                    .copied()
                    .filter(|&idx| {
                        !self.candidate_requires_spill(
                            workers,
                            idx,
                            spill,
                            0.0,
                            false,
                            tally.as_ref(),
                        )
                    })
                    .collect();
                (Vec::new(), false, spill_candidates)
            }
        };
        if !safe_affinity.is_empty() {
            if margin_held {
                Metrics::record_cache_aware_prefix_margin_held();
            }
            return self.select_expected_wait_on_holders(
                workers,
                &safe_affinity,
                affinity_candidates,
                info,
            );
        }

        // A miss has no affinity candidates and is not a spill, but it goes
        // to the expected-wait worker among the eligible workers under the
        // same spill gate, so a burst of misses is bounded by the
        // margins a hit spills at. Expected wait alone keeps no count bound:
        // its queue and rate signals are a poll old, and a burst routed on
        // them piles onto one worker while another has free slots. A true
        // spill excludes other workers that trip the same gate, preventing a
        // fallback from reselecting a hot holder.
        if affinity_candidates.is_empty() {
            return self.select_expected_wait(workers, &spill_or_ungated, info);
        }
        let candidates = if spill_or_ungated.is_empty() {
            healthy_indices
        } else {
            &spill_or_ungated
        };
        self.select_expected_wait(workers, candidates, info)
    }

    /// The eligible workers under the spill gate at the swing's margin (a
    /// request with no holder gives no prefix up), compared without a trace
    /// record like the warm-up slice's check, so a miss writes no gate entries
    /// for workers it did not pick. The lightest worker never clears the
    /// snapshot mean, but the pool mean and per-worker load re-read can
    /// disagree under concurrent dispatch, so the guard keeps a selection from
    /// returning no worker.
    fn ungated_candidates(
        &self,
        workers: &[Arc<dyn Worker>],
        healthy_indices: &[usize],
        spill: SpillPoolContext<'_>,
        tally: Option<&TallyReadGuard<'_>>,
    ) -> Vec<usize> {
        let ungated: Vec<usize> = healthy_indices
            .iter()
            .copied()
            .filter(|&idx| !self.over_spill_gate(workers, idx, spill, 0.0, false, tally))
            .collect();
        if ungated.is_empty() {
            healthy_indices.to_vec()
        } else {
            ungated
        }
    }

    /// Run the selection policy over this request's inputs and resolve its
    /// pick with the host's gate, expected-wait selector and credit.
    ///
    /// `candidates` are the positive-overlap workers with their decayed
    /// scores. Policies that also want cold workers or backend loads declare
    /// it in their `Needs`; the default policy declares neither, so with no
    /// accounting its hot path gathers exactly what the affinity-group
    /// decision did and reaches the same `select_final_from_affinity` call.
    ///
    /// - `Pick::Group`: the affinity group, resolved as before (pressure
    ///   gate, then expected wait, which credits the result).
    /// - `Pick::None`: the miss path (expected wait over the eligible workers
    ///   under the count-pressure gate).
    /// - `Pick::Final`: that worker, credited the whole prompt through the
    ///   expected-wait selector; the policy owns the load trade-off, so the
    ///   count-pressure gate does not apply.
    ///
    /// `unit` is what the request's lengths count (tokens, or the string
    /// tree's characters); the gate prices each holder's prefix in tokens.
    #[expect(clippy::too_many_arguments, reason = "hot-path plumbing, not state")]
    fn resolve_selection(
        &self,
        workers: &[Arc<dyn Worker>],
        healthy_indices: &[usize],
        candidates: &[OverlapCandidate],
        request: &RequestInputs<'_>,
        unit: PrefixUnit,
        spill: SpillPoolContext<'_>,
        info: &SelectWorkerInfo,
    ) -> Option<usize> {
        let needs = self.selection.needs();
        let accounting = self.accounting.as_ref();
        let wants_all = needs.all_workers || accounting.is_some();
        if candidates.is_empty() && !wants_all {
            return self.select_final_from_affinity(workers, &[], healthy_indices, spill, info);
        }

        // With `all_workers` the rows are the eligible workers the decision
        // read merged with the holders, in slice order (a sampled decision
        // reads eligibility for a bounded sample of the pool beside the
        // holders, so the two lists differ); otherwise the candidates are
        // the rows and no list is built.
        let all_rows: Vec<usize> = if wants_all {
            Self::merge_rows(healthy_indices, candidates)
        } else {
            Vec::new()
        };
        let predicted = match (accounting, request.prefix_hashes) {
            (Some(accounting), Some(hashes)) => accounting.predicted_overlaps(hashes),
            _ => Vec::new(),
        };
        let gather = |idx: usize, raw: f64, effective: f64| {
            let url = workers[idx].url();
            let predicted_blocks = predicted
                .iter()
                .find(|(predicted_url, _)| &**predicted_url == url)
                .map_or(0.0, |(_, blocks)| *blocks);
            // A prediction deeper than the index's view stands in for both
            // scores: the blocks are expected to be resident by the time the
            // request lands, so no decay is applied to them.
            let (device_blocks, effective_score) = if predicted_blocks > raw {
                (predicted_blocks, predicted_blocks)
            } else {
                (raw, effective)
            };
            CandidateInputs {
                idx,
                url,
                device_blocks,
                effective_score,
            }
        };
        let inputs: Vec<CandidateInputs<'_>> = if wants_all {
            // Rows and candidates are both in slice order, so one merge pass
            // pairs them.
            let mut next = candidates.iter().peekable();
            all_rows
                .iter()
                .map(|&idx| {
                    let (raw, effective) = next
                        .next_if(|candidate| candidate.idx == idx)
                        .map_or((0.0, 0.0), |candidate| {
                            (candidate.raw_score, candidate.effective_score)
                        });
                    gather(idx, raw, effective)
                })
                .collect()
        } else {
            candidates
                .iter()
                .map(|candidate| {
                    gather(
                        candidate.idx,
                        candidate.raw_score,
                        candidate.effective_score,
                    )
                })
                .collect()
        };
        if cache_trace::enabled() {
            if inputs.len() > 32 {
                cache_trace::mark_truncated();
            }
            for candidate in inputs.iter().take(32) {
                // The candidate's address stays whole for the policies that
                // match on it; the row names the worker masked.
                cache_trace::score(serde_json::json!({
                    "source": "policy_affinity", "worker": workers[candidate.idx].redacted_url(),
                    "device_blocks": candidate.device_blocks, "effective_score": candidate.effective_score,
                    "request_blocks": request.request_blocks, "block_size": request.block_size,
                    "selection_policy": self.selection.name(),
                }));
            }
        }
        let selected = match self.selection.select(request, &inputs) {
            Pick::None => {
                self.select_final_from_affinity(workers, &[], healthy_indices, spill, info)
            }
            Pick::Group(rows) => {
                // Each holder with the prefix it holds, in tokens.
                let group: Vec<(usize, f64)> = rows
                    .iter()
                    .map(|&row| {
                        let candidate = &inputs[row];
                        let held_units =
                            candidate.device_blocks.max(0.0) * request.block_size as f64;
                        (candidate.idx, unit.tokens(held_units))
                    })
                    .collect();
                self.select_final_from_affinity(workers, &group, healthy_indices, spill, info)
            }
            Pick::Final(row) => {
                let idx = inputs[row].idx;
                self.select_expected_wait(workers, &[idx], info)
                    .or_else(|| self.select_expected_wait(workers, healthy_indices, info))
            }
        }?;

        if let Some(dispatched) = inputs.iter().find(|candidate| candidate.idx == selected) {
            self.selection.on_dispatch(request, dispatched);
            if let Some(accounting) = accounting {
                let uncached = dispatched.uncached_prompt_tokens(request) as u64;
                accounting.record_dispatch(
                    dispatched.url,
                    uncached,
                    request.prefix_hashes.unwrap_or(&[]),
                );
            }
        }
        Some(selected)
    }

    /// Pick an effective-affinity score group while preserving temperature.
    /// At temperature zero this is the exact maximum. With temperature, the
    /// existing softmax samples one worker; expanding that draw back to every
    /// equal-score worker preserves each score group's aggregate probability,
    /// then LeastLoad breaks the tie inside the sampled group.
    ///
    /// Kept as the reference for the default selection policy, which must
    /// reproduce it (see the pin tests); production goes through
    /// `resolve_selection`.
    #[cfg(test)]
    fn affinity_score_group(
        candidates: &[OverlapCandidate],
        selection_temperature: f32,
    ) -> Vec<usize> {
        let selected_idx = if selection_temperature > 0.0 {
            Self::sample_by_temperature(candidates, selection_temperature)
        } else {
            candidates
                .iter()
                .max_by(|a, b| a.effective_score.total_cmp(&b.effective_score))
                .map(|candidate| candidate.idx)
        };
        let Some(selected_score) = selected_idx.and_then(|idx| {
            candidates
                .iter()
                .find(|candidate| candidate.idx == idx)
                .map(|candidate| candidate.effective_score)
        }) else {
            return Vec::new();
        };
        candidates
            .iter()
            .filter(|candidate| candidate.effective_score == selected_score)
            .map(|candidate| candidate.idx)
            .collect()
    }

    /// Pressure-select among the tenants holding the matched prefix.
    ///
    /// Every matched tenant serves the same prefix, so raw overlap cannot
    /// discriminate; waiting-prefill decay can split affinity score bands,
    /// then LeastLoad resolves only the selected equal-score group.
    #[expect(clippy::too_many_arguments, reason = "hot-path plumbing, not state")]
    fn select_matched_candidate(
        &self,
        workers: &[Arc<dyn Worker>],
        healthy_indices: &[usize],
        matched_tenants: &[TenantId],
        matched_units: usize,
        request: &RequestInputs<'_>,
        unit: PrefixUnit,
        spill: SpillPoolContext<'_>,
        info: &SelectWorkerInfo,
    ) -> Option<usize> {
        let request_units = request.prompt_tokens;
        let matched_blocks = (matched_units / self.config.block_size.max(1)) as f64;
        let mut candidates: Vec<OverlapCandidate> = Vec::new();
        for &idx in healthy_indices {
            let url = workers[idx].url();
            if matched_tenants.iter().any(|tenant| tenant.as_ref() == url) {
                candidates.push(OverlapCandidate {
                    idx,
                    raw_score: matched_blocks,
                    effective_score: 1.0,
                    group_cap: None,
                });
            }
        }
        let waiting = self.waiting_prefill_snapshot(spill);
        let tuning = OverlapTuning {
            overlap_decay: self.config.overlap_decay,
            selection_temperature: self.config.selection_temperature,
            waiting_prefill_tokens: waiting,
        };
        let request_blocks = (request_units / self.config.block_size).max(1);
        if cache_trace::enabled() {
            if healthy_indices.len() > 32 {
                cache_trace::mark_truncated();
            }
            for &idx in healthy_indices.iter().take(32) {
                let holder = matched_tenants
                    .iter()
                    .any(|tenant| tenant.as_ref() == workers[idx].url());
                cache_trace::score(serde_json::json!({
                    "source": "approximate_tree", "worker": workers[idx].redacted_url(),
                    "matched_units": holder.then_some(matched_units),
                    "match_status": if holder { "deepest_holder" } else { "shallower_match_unknown" },
                    "input_units": request.prompt_tokens, "block_size": self.config.block_size,
                }));
            }
        }
        Self::apply_overlap_decay(
            workers,
            &mut candidates,
            request_blocks,
            self.config.block_size,
            &tuning,
        );
        self.resolve_selection(
            workers,
            healthy_indices,
            &candidates,
            request,
            unit,
            spill,
            info,
        )
    }

    /// Event-driven routing: KV index overlap scoring (Type 1).
    ///
    /// Self-contained — when overlap is found, selects the worker with the best
    /// cache match. When no overlap (cold start, novel tokens, short request),
    /// falls back to expected wait. Does NOT fall back to approximate token tree.
    fn select_worker_event_driven(
        &self,
        workers: &[Arc<dyn Worker>],
        tokens: &[u32],
        healthy_indices: &[usize],
        spill: SpillPoolContext<'_>,
        index: &EventIndex<'_>,
        info: &SelectWorkerInfo,
    ) -> Option<usize> {
        let EventIndex {
            indexer,
            block_size,
            model_id,
        } = index;
        let block_size = *block_size;

        let waiting_prefill_tokens = self.waiting_prefill_snapshot(spill);
        let tuning = OverlapTuning {
            overlap_decay: self.config.overlap_decay,
            selection_temperature: self.config.selection_temperature,
            waiting_prefill_tokens,
        };

        let content_hashes = Self::event_content_hashes(info, tokens, block_size);
        let table = self.pool_table(workers, info.named.as_ref(), indexer, liveness::now_ms());
        // Over a sampled pool the candidates read are bounded as the pool
        // is: a tie among the deepest holders is drawn from, and an
        // all-workers policy ranks the sample and the deepest holders; a
        // shallow shared prefix is not a reason to read a thousand workers.
        let cap = (workers.len() > 2 * FLEET_SAMPLE).then_some(FLEET_SAMPLE);
        let gather = if self.exact_maximum_decision(&tuning) {
            Gather::TopGroup { cap }
        } else {
            let wants_all = self.selection.needs().all_workers || self.accounting.is_some();
            Gather::All {
                cap: cap.filter(|_| wants_all),
            }
        };
        let candidates = Self::overlap_candidates_for_hashes(
            workers,
            &content_hashes,
            &table,
            indexer,
            block_size,
            &tuning,
            gather,
            info,
        );
        // Chain hashes are computed only for policies (or accounting) keyed
        // on prefixes; the default decision never pays for them.
        let prefix_hashes: Vec<u64> =
            if self.selection.needs().prefix_hashes || self.accounting.is_some() {
                request_prefix_hashes(&content_hashes)
                    .into_iter()
                    .map(|hash| hash.0)
                    .collect()
            } else {
                Vec::new()
            };
        let request = RequestInputs {
            prompt_tokens: tokens.len(),
            block_size,
            request_blocks: content_hashes.len().max(1),
            avg_load: spill.summary_avg_load(),
            prefix_hashes: (!prefix_hashes.is_empty()).then_some(prefix_hashes.as_slice()),
        };
        // A miss for the warm-up slice is no overlap or a thin one: chat requests
        // share their template's head with every holder, which is affinity in
        // name only. Thin is at most the tree-mode `cache_threshold` share of
        // the request, or a few blocks outright when they are under half of
        // it (the head of a short request; a short request cached whole is a
        // hit and stays with its holder).
        let best_overlap = candidates
            .iter()
            .map(|candidate| candidate.raw_score)
            .fold(0.0_f64, f64::max);
        let request_blocks = request.request_blocks as f64;
        // The chosen worker's undecayed overlap in blocks is the predicted
        // overlap of a decision, observed at every exit (the warm-up
        // placements included, where it is thin or nothing) so the
        // histogram's count is the count of event-driven decisions.
        let overlap_of = |idx: usize| {
            candidates
                .iter()
                .find(|candidate| candidate.idx == idx)
                .map_or(0.0, |candidate| candidate.raw_score)
        };
        let observe = |overlap: f64| {
            Metrics::record_cache_aware_match_ratio(overlap / request_blocks);
        };
        let thin_overlap = best_overlap / request_blocks <= f64::from(self.config.cache_threshold)
            || (best_overlap <= WARMUP_MISS_BLOCKS && best_overlap * 2.0 < request_blocks);
        if thin_overlap {
            if let Some(idx) = self.warmup_slice(workers, &table, indexer, info, spill) {
                Metrics::record_worker_cache_aware_policy_branch("warmup_slice");
                observe(overlap_of(idx));
                debug!(
                    worker = workers[idx].redacted_url(),
                    branch = "warmup_slice",
                    request_blocks = content_hashes.len(),
                    "Cache miss routed to a warming worker"
                );
                return Some(idx);
            }
        } else if let Some(idx) = self.warmup_divert(
            workers,
            &table,
            indexer,
            info,
            &candidates,
            best_overlap / request_blocks,
        ) {
            Metrics::record_worker_cache_aware_policy_branch("warmup_divert");
            observe(overlap_of(idx));
            debug!(
                worker = workers[idx].redacted_url(),
                branch = "warmup_divert",
                overlap_blocks = best_overlap as u64,
                request_blocks = content_hashes.len(),
                "Cache hit diverted to a thin worker"
            );
            return Some(idx);
        }
        let had_overlap = !candidates.is_empty();
        let idx = self.resolve_selection(
            workers,
            healthy_indices,
            &candidates,
            &request,
            PrefixUnit::Tokens,
            spill,
            info,
        )?;
        // `overlap_blocks` is the chosen worker's undecayed overlap, so a
        // per-decision join against the engine's `cached_tokens` compares
        // blocks and not only the branch.
        let overlap = overlap_of(idx);
        let overlap_blocks = overlap as u64;
        let branch = if !had_overlap {
            "event_miss"
        } else if overlap_blocks > 0 {
            "event_hit"
        } else {
            "event_spill"
        };
        Metrics::record_worker_cache_aware_policy_branch(branch);
        observe(overlap);
        debug!(
            worker = workers[idx].redacted_url(),
            branch,
            overlap_blocks,
            request_blocks = content_hashes.len(),
            policy = self.selection.name(),
            model_id,
            "Event-driven routing"
        );
        if cache_trace::enabled() {
            let mut prediction = serde_json::json!({
                "source": "event_index_overlap", "branch": branch,
                "overlap_blocks": overlap_blocks, "request_blocks": content_hashes.len(), "block_size": block_size,
            });
            // The index's overlap before the chosen worker's cache groups
            // bounded it, and the group that did: what a join against the
            // engine's cached tokens reads on a hybrid model.
            let group_cap = candidates
                .iter()
                .find(|candidate| candidate.idx == idx)
                .and_then(|candidate| candidate.group_cap);
            if let Some((uncapped, group)) = group_cap {
                prediction["uncapped_blocks"] = uncapped.into();
                prediction["capped_by_group"] = group.into();
            }
            cache_trace::prediction(prediction);
        }
        Some(idx)
    }

    /// Build positive-overlap candidates for event-driven routing.
    ///
    /// Returns each eligible worker with a positive, optionally decayed
    /// overlap score. This helper neither selects nor credits a worker:
    /// `affinity_score_group` chooses the effective-score group (exact maximum
    /// at temperature zero; a softmax-sampled group otherwise), and
    /// `select_final_from_affinity` uses LeastLoad to choose and credit one
    /// final worker from that group. An empty result means no full-block
    /// overlap, or rows read before an index id changed hands. The tests
    /// name the eligible set themselves.
    #[cfg(test)]
    fn overlap_candidates(
        workers: &[Arc<dyn Worker>],
        tokens: &[u32],
        healthy_indices: &[usize],
        indexer: &Arc<KvIndex>,
        block_size: usize,
        tuning: &OverlapTuning<'_>,
    ) -> Vec<OverlapCandidate> {
        let content_hashes = compute_request_content_hashes(tokens, block_size);
        let table = PoolTable::Workers(Arc::new(WorkersTable::build(
            workers,
            indexer,
            liveness::now_ms(),
        )));
        let mut candidates = Self::overlap_holders(
            workers,
            &content_hashes,
            &table,
            indexer,
            block_size,
            Gather::All { cap: None },
            &SelectWorkerInfo::default(),
        );
        candidates.retain(|candidate| healthy_indices.contains(&candidate.idx));
        if !candidates.is_empty() {
            Self::apply_overlap_decay(
                workers,
                &mut candidates,
                content_hashes.len(),
                block_size,
                tuning,
            );
        }
        candidates
    }

    /// `overlap_candidates` over already-computed block hashes.
    #[expect(
        clippy::too_many_arguments,
        reason = "the holder gather threads the selection's inputs through"
    )]
    fn overlap_candidates_for_hashes(
        workers: &[Arc<dyn Worker>],
        content_hashes: &[ContentHash],
        table: &PoolTable<'_>,
        indexer: &KvIndex,
        block_size: usize,
        tuning: &OverlapTuning<'_>,
        gather: Gather,
        info: &SelectWorkerInfo,
    ) -> Vec<OverlapCandidate> {
        let mut candidates = Self::overlap_holders(
            workers,
            content_hashes,
            table,
            indexer,
            block_size,
            gather,
            info,
        );
        if candidates.is_empty() {
            return candidates;
        }

        Self::apply_overlap_decay(
            workers,
            &mut candidates,
            content_hashes.len(),
            block_size,
            tuning,
        );

        candidates
    }

    /// The eligible holders of the request's blocks with their undecayed
    /// overlap, in slice order: the index names them by id, the pool table
    /// places them, and eligibility is read for them alone, so the cost
    /// follows the holders gathered and not the pool. A holder with a group
    /// view (a hybrid model's worker) is scored at what its cache groups can
    /// serve of the index's overlap, the engine's own rule, before the
    /// holders are gathered ([`KvIndex::cap_by_groups`]).
    fn overlap_holders(
        workers: &[Arc<dyn Worker>],
        content_hashes: &[ContentHash],
        table: &PoolTable<'_>,
        indexer: &KvIndex,
        block_size: usize,
        gather: Gather,
        info: &SelectWorkerInfo,
    ) -> Vec<OverlapCandidate> {
        if content_hashes.is_empty() {
            return Vec::new();
        }

        let started = Instant::now();
        let mut overlap = indexer.find_matches(content_hashes, false);
        Metrics::record_kv_index_lookup(indexer.name(), started.elapsed().as_secs_f64());
        if overlap.scores.is_empty() {
            return Vec::new();
        }
        let caps = indexer.cap_by_groups(content_hashes, block_size, &mut overlap);
        // An id handed on since the rows were read holds its new worker's
        // blocks and group view: such a lookup names nobody. The count is
        // read behind both reads of the index by id.
        if overlap.scores.is_empty() || !table.rows().numbered(indexer) {
            return Vec::new();
        }

        let mut candidates = match gather {
            Gather::TopGroup { cap } => Self::top_group(workers, table, &overlap, cap, info),
            Gather::All { cap } => Self::all_holders(workers, table, &overlap, cap, info),
        };
        for cap in &caps {
            let Some(idx) = table.candidate(cap.worker, workers) else {
                continue;
            };
            if let Some(candidate) = candidates.iter_mut().find(|candidate| candidate.idx == idx) {
                candidate.group_cap = Some((cap.uncapped, cap.group));
            }
        }
        // Downstream reads candidates in slice order: the all-workers merge
        // in `resolve_selection` and the tie-breaks.
        candidates.sort_unstable_by_key(|candidate| candidate.idx);
        candidates
    }

    /// The eligible holders of the deepest overlap: one pass over the
    /// scores for the depth, one to place and read those holders. When none
    /// of them is in this pool and routable (a PD role's pool sharing the
    /// model's index with the other role, a holder down), the full gather
    /// decides, so the result is always the deepest group a scan of the pool
    /// would have found.
    fn top_group(
        workers: &[Arc<dyn Worker>],
        table: &PoolTable<'_>,
        overlap: &OverlapScores,
        cap: Option<usize>,
        info: &SelectWorkerInfo,
    ) -> Vec<OverlapCandidate> {
        let deepest = overlap.scores.values().copied().max().unwrap_or(0);
        if deepest == 0 {
            return Vec::new();
        }
        let group = Self::holders_at(workers, table, overlap, deepest, cap, info);
        if !group.is_empty() {
            return group;
        }
        let mut all = Self::all_holders(workers, table, overlap, None, info);
        let best = all
            .iter()
            .map(|candidate| candidate.raw_score)
            .fold(0.0_f64, f64::max);
        all.retain(|candidate| candidate.raw_score == best);
        Self::draw(&mut all, cap);
        all
    }

    /// The eligible holders in this pool whose overlap is exactly `depth`
    /// blocks; `cap` of the tied holders, drawn uniformly, when they are more.
    fn holders_at(
        workers: &[Arc<dyn Worker>],
        table: &PoolTable<'_>,
        overlap: &OverlapScores,
        depth: u32,
        cap: Option<usize>,
        info: &SelectWorkerInfo,
    ) -> Vec<OverlapCandidate> {
        let mut tied: Vec<u32> = overlap
            .scores
            .iter()
            .filter(|(_, &score)| score == depth)
            .map(|(&id, _)| id)
            .collect();
        Self::draw(&mut tied, cap);
        let mut group = Vec::with_capacity(tied.len());
        for id in tied {
            let Some(idx) = table.candidate(id, workers) else {
                continue;
            };
            if !info.admits(workers[idx].routing_state()) {
                continue;
            }
            group.push(OverlapCandidate {
                idx,
                raw_score: f64::from(depth),
                effective_score: f64::from(depth),
                group_cap: None,
            });
        }
        group
    }

    /// Keep a uniform draw of `cap` items when there are more.
    fn draw<T>(items: &mut Vec<T>, cap: Option<usize>) {
        let Some(cap) = cap else {
            return;
        };
        if items.len() <= cap {
            return;
        }
        let mut rng = rand::rng();
        for i in 0..cap {
            let j = rng.random_range(i..items.len());
            items.swap(i, j);
        }
        items.truncate(cap);
    }

    /// Every eligible holder in this pool with a positive overlap; the `cap`
    /// deepest of them when set.
    fn all_holders(
        workers: &[Arc<dyn Worker>],
        table: &PoolTable<'_>,
        overlap: &OverlapScores,
        cap: Option<usize>,
        info: &SelectWorkerInfo,
    ) -> Vec<OverlapCandidate> {
        let mut candidates: Vec<OverlapCandidate> = Vec::with_capacity(overlap.scores.len());
        for (&id, &score) in &overlap.scores {
            if score == 0 {
                continue;
            }
            let Some(idx) = table.candidate(id, workers) else {
                continue;
            };
            if !info.admits(workers[idx].routing_state()) {
                continue;
            }
            candidates.push(OverlapCandidate {
                idx,
                raw_score: f64::from(score),
                effective_score: f64::from(score),
                group_cap: None,
            });
        }
        if let Some(cap) = cap {
            if candidates.len() > cap {
                candidates
                    .select_nth_unstable_by(cap - 1, |a, b| b.raw_score.total_cmp(&a.raw_score));
                candidates.truncate(cap);
            }
        }
        candidates
    }

    /// Anti-hotspot decay: divide each candidate's overlap score by
    /// `1 + overlap_decay * x`, where `x` is the candidate's waiting-prefill
    /// backlog in blocks, in excess of the minimum among candidates WITH load
    /// data, normalized by the request's own block count ("how many of *this*
    /// request's prefills is the worker already behind by"). The rational form
    /// keeps the multiplier in (0, 1] with no clamping: exactly 1 at the
    /// fleet floor, asymptotic to 0 under extreme backlog. Candidates without
    /// a load entry are never decayed — missing data must not punish.
    fn apply_overlap_decay(
        workers: &[Arc<dyn Worker>],
        candidates: &mut [OverlapCandidate],
        request_blocks: usize,
        block_size: usize,
        tuning: &OverlapTuning<'_>,
    ) {
        let (Some(waiting), true) = (tuning.waiting_prefill_tokens, tuning.overlap_decay > 0.0)
        else {
            return;
        };
        let backlog_of = |c: &OverlapCandidate| {
            waiting
                .get(workers[c.idx].url())
                .map(|load| load.total_waiting_uncached_tokens().max(0))
        };
        let Some(min_backlog) = candidates.iter().filter_map(&backlog_of).min() else {
            return;
        };
        // request_blocks >= 1 (empty-hash requests returned earlier);
        // block_size > 0 is config-validated.
        for candidate in candidates.iter_mut() {
            let Some(backlog) = backlog_of(candidate) else {
                continue;
            };
            let excess_blocks = (backlog - min_backlog) as f64 / block_size as f64;
            let x = excess_blocks / request_blocks as f64;
            candidate.effective_score /= 1.0 + f64::from(tuning.overlap_decay) * x;
        }
    }

    /// Softmax selection over min-max normalized effective scores. The
    /// normalization makes temperature scale-free: only a candidate's
    /// relative position within the current score spread matters, so one
    /// temperature setting behaves the same whether overlaps span 2 blocks
    /// or 2000. The best candidate's exponent is exactly 0 (overflow-safe);
    /// a degenerate spread (all equal) is a uniform draw. Inverse-CDF
    /// sampling with a last-row fallback against floating-point drift.
    #[cfg(test)]
    fn sample_by_temperature(candidates: &[OverlapCandidate], temperature: f32) -> Option<usize> {
        let first = candidates.first()?;
        let (min, max) = candidates.iter().fold(
            (first.effective_score, first.effective_score),
            |(min, max), c| (min.min(c.effective_score), max.max(c.effective_score)),
        );
        let range = max - min;
        if range <= 0.0 {
            return Some(candidates[rand::rng().random_range(0..candidates.len())].idx);
        }
        let weights: Vec<f64> = candidates
            .iter()
            .map(|c| (((c.effective_score - min) / range - 1.0) / f64::from(temperature)).exp())
            .collect();
        let total: f64 = weights.iter().sum();
        let draw = rand::rng().random::<f64>() * total;
        let mut cumulative = 0.0;
        for (candidate, weight) in candidates.iter().zip(&weights) {
            cumulative += weight;
            if cumulative >= draw {
                return Some(candidate.idx);
            }
        }
        candidates.last().map(|c| c.idx)
    }

    /// One decision per tree-routed request: the branch counter and match
    /// ratio histogram always, the debug line when enabled. `selected_url ==
    /// None` means the caller fell back to `fallback_url` (first healthy).
    fn log_tree_decision(
        &self,
        selected_url: Option<&str>,
        fallback_url: Option<&str>,
        matched_units: usize,
        input_units: usize,
        matched_tenants: &[TenantId],
        model_id: &str,
    ) {
        // The branch mirrors the selection's f32 arithmetic; the histogram
        // divides in f64 so exact deciles stay in their bucket (widening the
        // f32 ratio would turn 1/10 into 0.100000001 > 0.1).
        let (matched_ratio, histogram_ratio) = if input_units == 0 {
            (0.0, 0.0)
        } else {
            (
                matched_units as f32 / input_units as f32,
                matched_units as f64 / input_units as f64,
            )
        };
        let branch = match selected_url {
            None => "first_healthy_fallback",
            Some(_) if matched_ratio <= self.config.cache_threshold => "expected_wait_fallback",
            Some(url) => {
                if matched_tenants.iter().any(|tenant| tenant.as_ref() == url) {
                    "tree_match"
                } else {
                    "spill"
                }
            }
        };
        Metrics::record_worker_cache_aware_policy_branch(branch);
        Metrics::record_cache_aware_match_ratio(histogram_ratio);
        // `credited_units` is what the served worker is expected to have
        // cached: the matched prefix only when it serves the request. On the
        // fallback and spill branches the match belongs to another tenant, so
        // a join against the engine's cached tokens must not count it.
        let credited_units = if branch == "tree_match" {
            matched_units
        } else {
            0
        };
        if cache_trace::enabled() {
            cache_trace::prediction(serde_json::json!({
                "source": "approximate_tree", "branch": branch,
                "matched_units": matched_units, "input_units": input_units, "credited_units": credited_units,
            }));
        }
        debug!(
            index = "tree",
            branch,
            worker = selected_url
                .or(fallback_url)
                .map(Endpoint::redacted_url)
                .as_deref()
                .unwrap_or("none"),
            model_id,
            matched_ratio = f64::from(matched_ratio),
            threshold = f64::from(self.config.cache_threshold),
            matched_units,
            input_units,
            credited_units,
            "Cache-aware selection"
        );
    }

    /// One decision line per hash-mode selection. `level` is the matched
    /// boundary (0 for the fallback branches), `worker` the selected worker's
    /// masked address.
    fn log_hash_decision(branch: &'static str, level: usize, worker: &str, model_id: &str) {
        if cache_trace::enabled() {
            cache_trace::prediction(serde_json::json!({
                "source": "approximate_hash_index", "branch": branch, "level": level,
            }));
        }
        debug!(
            index = "hash",
            branch, level, worker, model_id, "Cache-aware selection"
        );
    }

    /// Hash-mode selection: probe the placement index deepest-boundary-first
    /// for a live holder of this request's head, then record the dispatch at
    /// every applicable boundary.
    fn select_worker_hash(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo,
        healthy_indices: &[usize],
        spill: SpillPoolContext<'_>,
        model_id: &str,
    ) -> Option<usize> {
        let now = Instant::now();

        // Hash mode keys on token ids; untokenized requests stay load-balanced.
        let tokens: &[u32] = Self::placement_tokens(info).unwrap_or(&[]);
        let applicable_end = self
            .config
            .cache_boundaries
            .partition_point(|&p| p <= tokens.len());
        let applicable = &self.config.cache_boundaries[..applicable_end];

        // Backend KV pressure sheds fleet-wide ahead of any spill gate, as the
        // tree path does for every request it routes.
        if self.is_kv_imbalanced_with_loads(workers, healthy_indices, spill.loads) {
            return self.hash_expected_wait(
                workers,
                info,
                healthy_indices,
                model_id,
                "kv_pressure_expected_wait",
                tokens,
                applicable,
                now,
            );
        }

        // Untokenized or head-only traffic has no holder to find: it stays
        // load-balanced, bounded by the spill gate like a tree miss.
        if applicable.is_empty() {
            let candidates = {
                let tally = spill.loads.map(|_| self.load_scorer.read_tally());
                self.ungated_candidates(workers, healthy_indices, spill, tally.as_ref())
            };
            let branch = if tokens.is_empty() {
                "expected_wait_fallback"
            } else {
                "short_request"
            };
            return self.hash_expected_wait(
                workers,
                info,
                &candidates,
                model_id,
                branch,
                tokens,
                applicable,
                now,
            );
        }

        let url_to_idx = Self::healthy_url_index(workers, healthy_indices);
        for &boundary in applicable.iter().rev() {
            let key = (
                boundary,
                hash_token_head(info.cache_namespace, &tokens[..boundary]),
            );
            let holder_candidates = self.live_holder_candidates(&url_to_idx, model_id, key, now);
            if holder_candidates.is_empty() {
                continue;
            }
            // A holder of this boundary holds `boundary` tokens of the prompt.
            let holders: Vec<(usize, f64)> = holder_candidates
                .iter()
                .map(|&idx| (idx, boundary as f64))
                .collect();
            let selected =
                self.select_final_from_affinity(workers, &holders, healthy_indices, spill, info)?;
            let branch = if holder_candidates.contains(&selected) {
                "hash_hit"
            } else {
                "hash_spill"
            };
            self.record_placement(
                model_id,
                info.cache_namespace,
                tokens,
                applicable,
                workers[selected].url(),
                now,
            );
            Self::log_hash_decision(branch, boundary, workers[selected].redacted_url(), model_id);
            return Some(selected);
        }

        // No live holder at any boundary: bounded by the spill gate
        // like a tree miss.
        let candidates = {
            let tally = spill.loads.map(|_| self.load_scorer.read_tally());
            self.ungated_candidates(workers, healthy_indices, spill, tally.as_ref())
        };
        self.hash_expected_wait(
            workers,
            info,
            &candidates,
            model_id,
            "expected_wait_fallback",
            tokens,
            applicable,
            now,
        )
    }

    /// Expected-wait dispatch over `candidates` for hash-path fallback
    /// branches; records only the final worker when boundaries apply.
    #[expect(clippy::too_many_arguments, reason = "hot-path plumbing, not state")]
    fn hash_expected_wait(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo,
        candidates: &[usize],
        model_id: &str,
        branch: &'static str,
        tokens: &[u32],
        applicable: &[usize],
        now: Instant,
    ) -> Option<usize> {
        let idx = self.select_expected_wait(workers, candidates, info)?;
        if !applicable.is_empty() {
            self.record_placement(
                model_id,
                info.cache_namespace,
                tokens,
                applicable,
                workers[idx].url(),
                now,
            );
        }
        Self::log_hash_decision(branch, 0, workers[idx].redacted_url(), model_id);
        Some(idx)
    }

    /// URL → healthy worker indices. Duplicate URLs represent equal-affinity
    /// candidates and remain available to LeastLoad's expected-wait tie-break.
    fn healthy_url_index<'a>(
        workers: &'a [Arc<dyn Worker>],
        healthy_indices: &[usize],
    ) -> HashMap<&'a str, Vec<usize>> {
        let mut url_to_idx: HashMap<&str, Vec<usize>> =
            HashMap::with_capacity(healthy_indices.len());
        for &idx in healthy_indices {
            url_to_idx.entry(workers[idx].url()).or_default().push(idx);
        }
        url_to_idx
    }

    /// Every healthy worker whose URL is a live holder of `key`.
    /// Expired holders are pruned in place (lazy expiry on read). Guarded
    /// work is O(holder cap): resolution goes through `url_to_idx`.
    fn live_holder_candidates(
        &self,
        url_to_idx: &HashMap<&str, Vec<usize>>,
        model_id: &str,
        key: (usize, u64),
        now: Instant,
    ) -> Vec<usize> {
        let ttl = Duration::from_secs(self.config.cache_ttl_secs);
        self.placement_index
            .live_holders(model_id, key, now, ttl, |holders| {
                holders
                    .iter()
                    .filter_map(|h| url_to_idx.get(h.worker_url.as_str()))
                    .flatten()
                    .copied()
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Record/touch `worker_url` at every applicable boundary of this
    /// request; above the holder cap the stalest holder is evicted.
    fn record_placement(
        &self,
        model_id: &str,
        namespace: Option<CacheNamespace>,
        tokens: &[u32],
        boundaries: &[usize],
        worker_url: &str,
        now: Instant,
    ) {
        let ttl = Duration::from_secs(self.config.cache_ttl_secs);
        self.placement_index.record(
            model_id, namespace, tokens, boundaries, worker_url, now, ttl,
        );
    }

    /// Drop expired holders and empty keys; refresh the per-model entry
    /// gauge. Returns total live entries across models. The owner of the
    /// maps Grand Central is lent sweeps them by this call too.
    pub(super) fn sweep_placement_index(
        index: &ModelPlacements,
        ttl: Duration,
        now: Instant,
    ) -> usize {
        index.sweep(ttl, now, Metrics::set_cache_placement_entries)
    }

    /// Select worker using token-based tree (requests routed by token ids)
    fn select_worker_with_tokens(
        &self,
        workers: &[Arc<dyn Worker>],
        tokens: &[u32],
        healthy_indices: &[usize],
        spill: SpillPoolContext<'_>,
        model_id: &str,
        info: &SelectWorkerInfo,
    ) -> Option<usize> {
        let tree = self.trees.token_tree_or_new(model_id);

        // The namespaced key (see `keyed_tokens`); a match count read from
        // the tree has `marker_len` subtracted.
        let (keyed, marker_len) = self.keyed_tokens(info, tokens);
        let keyed: &[u32] = &keyed;

        // With the mesh attached the path's hash rides on the insert (the tree
        // remembers the node that ends this path, so a peer's delta naming the
        // hash resolves there) and on the delta published below. The hash is of
        // the page-aligned prefix, the path the tree stores, so every prompt
        // that ends at a node names it by the one hash a repair page's entry
        // (an aligned path) names it by; a prompt under one page is never
        // inserted, so there is no node to name and no delta.
        let aligned = tree.aligned_len(keyed.len());
        let path_hash = (self.mesh_attached() && aligned > 0)
            .then(|| kv_index::hash_token_path(&keyed[..aligned]));

        // One fused descent: match first, choose and credit the final worker
        // from the affinity/spill candidate set in one LeastLoad call, then
        // insert only that worker before the closure returns.
        let mut selected_idx: Option<usize> = None;
        let result = tree.match_and_insert_with_hash(keyed, path_hash, |result| {
            let matched = result.matched_token_count.saturating_sub(marker_len);
            let input = result.input_token_count.saturating_sub(marker_len);
            let match_rate = if input == 0 {
                0.0
            } else {
                matched as f32 / input as f32
            };
            let request = self.tree_request(tokens.len(), spill.summary_avg_load());
            selected_idx = if match_rate > self.config.cache_threshold {
                self.select_matched_candidate(
                    workers,
                    healthy_indices,
                    &result.matched_tenants,
                    matched,
                    &request,
                    PrefixUnit::Tokens,
                    spill,
                    info,
                )
            } else {
                self.resolve_selection(
                    workers,
                    healthy_indices,
                    &[],
                    &request,
                    PrefixUnit::Tokens,
                    spill,
                    info,
                )
            };
            selected_idx.map(|idx| workers[idx].url())
        });

        self.log_tree_decision(
            selected_idx.map(|idx| workers[idx].url()),
            healthy_indices.first().map(|&idx| workers[idx].url()),
            result.matched_token_count.saturating_sub(marker_len),
            result.input_token_count.saturating_sub(marker_len),
            &result.matched_tenants,
            model_id,
        );

        let idx = selected_idx?;
        if let Some(node_hash) = path_hash {
            self.sync_local_insert(
                model_id,
                TreeDelta {
                    tree_kind: TreeKind::Token,
                    node_hash,
                    worker_url: workers[idx].url().to_string(),
                    epoch: 0,
                },
            );
        }
        Some(idx)
    }

    /// Select worker using string-based tree (requests routed by text)
    fn select_worker_with_text(
        &self,
        workers: &[Arc<dyn Worker>],
        text: &str,
        healthy_indices: &[usize],
        spill: SpillPoolContext<'_>,
        model_id: &str,
        info: &SelectWorkerInfo,
    ) -> Option<usize> {
        let tree = self.trees.string_tree_or_new(model_id);

        // Same partition rule as the token tree, in chars.
        let (keyed, marker_len) = Self::keyed_text(info, text);
        let keyed: &str = &keyed;

        // The hash rides on the insert and the delta while the mesh is
        // attached (see `select_worker_with_tokens`); the empty text ends at
        // the root, which no hash names.
        let path_hash =
            (self.mesh_attached() && !keyed.is_empty()).then(|| kv_index::hash_node_path(keyed));

        // Unpartitioned keys strip leading marker delimiters; size the exact
        // text slice the tree matched against.
        let body = if marker_len == 0 { keyed } else { text };
        let input_bytes = body.len();
        let mut matched_bytes_out = 0usize;
        let mut selected_idx: Option<usize> = None;
        let result = tree.match_and_insert_with_hash(keyed, path_hash, |result| {
            let matched_chars = result.matched_char_count.saturating_sub(marker_len);
            // Fast paths avoid scanning `body` on misses, full hits, and pure-ASCII inputs.
            let matched = if matched_chars == 0 {
                0
            } else if result.matched_char_count == result.input_char_count {
                input_bytes
            } else if result.input_char_count.saturating_sub(marker_len) == input_bytes {
                matched_chars
            } else {
                body.chars().take(matched_chars).map(char::len_utf8).sum()
            };
            matched_bytes_out = matched;
            let input = input_bytes;
            let match_rate = if input == 0 {
                0.0
            } else {
                matched as f32 / input as f32
            };
            let request = self.tree_request(input, spill.summary_avg_load());
            selected_idx = if match_rate > self.config.cache_threshold {
                self.select_matched_candidate(
                    workers,
                    healthy_indices,
                    &result.matched_tenants,
                    matched,
                    &request,
                    PrefixUnit::Bytes,
                    spill,
                    info,
                )
            } else {
                self.resolve_selection(
                    workers,
                    healthy_indices,
                    &[],
                    &request,
                    PrefixUnit::Bytes,
                    spill,
                    info,
                )
            };
            selected_idx.map(|idx| workers[idx].url())
        });

        self.log_tree_decision(
            selected_idx.map(|idx| workers[idx].url()),
            healthy_indices.first().map(|&idx| workers[idx].url()),
            matched_bytes_out,
            input_bytes,
            &result.matched_tenants,
            model_id,
        );

        let idx = selected_idx?;
        if let Some(node_hash) = path_hash {
            self.sync_local_insert(
                model_id,
                TreeDelta {
                    tree_kind: TreeKind::String,
                    node_hash,
                    worker_url: workers[idx].url().to_string(),
                    epoch: 0,
                },
            );
        }
        Some(idx)
    }
}

impl Default for CacheAwarePolicy {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests;
