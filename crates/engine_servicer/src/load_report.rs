use std::{borrow::Cow, collections::BTreeMap, time::Duration};

use engine_zmq_adapter::ZmqEngineClient;
use engine_zmq_client::ConnectedEngine;
use openai_protocol::worker::{SchedulerLoadSnapshot, WorkerLoadResponse};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ReportedSample {
    pub(crate) received_at: std::time::Instant,
    pub(crate) age: Duration,
    pub(crate) measured_at: tokio::time::Instant,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SampleMeta {
    pub(crate) reported: ReportedSample,
    /// `false` when raw `token_usage` was non-finite and sanitized so push consumers keep sample
    /// timing but mark `dp_rank_count = Some(0)` instead of certifying active KV.
    pub(crate) usage_verified: bool,
}

pub(crate) type Sample = Option<SampleMeta>;

pub(crate) struct RankSample {
    pub(crate) snapshot: SchedulerLoadSnapshot,
    pub(crate) waiting_uncached_tokens: Option<u64>,
    pub(crate) reported: ReportedSample,
}

pub(crate) fn client_sample(client: &ZmqEngineClient, rank: u32) -> Option<RankSample> {
    let sample = client.rank_load_sample_by_rank(rank)?;
    Some(RankSample {
        snapshot: sample.snapshot,
        waiting_uncached_tokens: sample.waiting_uncached_tokens,
        reported: ReportedSample {
            received_at: sample.received_at,
            age: sample.age,
            measured_at: sample.measured_at,
        },
    })
}

pub(crate) struct RankFigures {
    pub(crate) dp_rank: i32,
    pub(crate) running: i32,
    pub(crate) waiting: i32,
    pub(crate) total: i32,
    pub(crate) used_tokens: i32,
    pub(crate) max_total_num_tokens: i32,
    pub(crate) usage: f64,
}

/// `+Inf` reads as a full cache so it keeps tripping overload vetoes; `NaN` and `-Inf` read as `0`.
fn sanitized_usage(raw: f64) -> f64 {
    if raw == f64::INFINITY {
        1.0
    } else if raw.is_finite() {
        raw
    } else {
        0.0
    }
}

impl RankFigures {
    pub(crate) fn of(load: &SchedulerLoadSnapshot, kv_capacity_tokens: i32) -> Self {
        let usage = sanitized_usage(load.token_usage);
        let used_tokens = (load.token_usage * f64::from(kv_capacity_tokens)).round();
        Self {
            dp_rank: load.dp_rank,
            running: load.num_running_reqs,
            waiting: load.num_waiting_reqs,
            total: load.num_running_reqs.saturating_add(load.num_waiting_reqs),
            used_tokens: used_tokens.clamp(0.0, f64::from(i32::MAX)) as i32,
            max_total_num_tokens: kv_capacity_tokens,
            usage,
        }
    }
}

/// Keyed by managed rank ID; missing or `0` states none. The handshake's `max_num_seqs` is in the
/// launcher flag's units (the SGLang plugin multiplies it by the width), so either splits across
/// `width` ranks as SGLang's `warmup_inputs` does: rounded down, min one. Without a launcher
/// limit, an indexed engine takes precedence over opaque peers and duplicate opaque ranks state
/// none.
pub(crate) fn rank_windows(
    engines: &[ConnectedEngine],
    launcher: i32,
    width: u64,
) -> BTreeMap<i32, i32> {
    let width = width.max(1);
    let share = |total: u64| match total {
        0 => 0,
        _ => i32::try_from((total / width).max(1)).unwrap_or(i32::MAX),
    };
    let key = |engine: &ConnectedEngine| {
        let rank = engine
            .engine_id
            .engine_index()
            .unwrap_or(engine.ready_response.data_parallel_rank);
        i32::try_from(rank).unwrap_or(i32::MAX)
    };
    if let Some(total) = u64::try_from(launcher).ok().filter(|&n| n > 0) {
        let window = share(total);
        return engines.iter().map(|engine| (key(engine), window)).collect();
    }
    let mut windows = BTreeMap::new();
    for engine in engines {
        windows
            .entry(key(engine))
            .and_modify(|window| *window = 0)
            .or_insert_with(|| share(engine.ready_response.max_num_seqs));
    }
    for engine in engines {
        if engine.engine_id.engine_index().is_some() {
            windows.insert(key(engine), share(engine.ready_response.max_num_seqs));
        }
    }
    windows
}

pub(crate) fn rank_ids(count: usize) -> impl Iterator<Item = i32> {
    (0..count).map(|rank| i32::try_from(rank).unwrap_or(i32::MAX))
}

#[cfg(test)]
pub(crate) struct RankLoad {
    pub(crate) running: i32,
    pub(crate) waiting: i32,
    pub(crate) usage: f64,
}

pub(crate) struct Aggregate {
    pub(crate) running: i32,
    pub(crate) waiting: i32,
    pub(crate) total: i32,
    /// The mean sanitized usage ratio across all ranks; 0 with no rank or sum overflow.
    pub(crate) avg_usage: f64,
}

#[derive(Default)]
struct AggregateAcc {
    running: i32,
    waiting: i32,
    usage_sum: f64,
    usage_count: usize,
}

impl AggregateAcc {
    fn push(&mut self, running: i32, waiting: i32, usage: f64) {
        self.running = self.running.saturating_add(running);
        self.waiting = self.waiting.saturating_add(waiting);
        self.usage_sum += sanitized_usage(usage);
        self.usage_count += 1;
    }

    fn push_idle(&mut self) {
        self.usage_count += 1;
    }

    fn finish(self) -> Aggregate {
        let avg_usage = if self.usage_count == 0 || !self.usage_sum.is_finite() {
            0.0
        } else {
            self.usage_sum / self.usage_count as f64
        };
        Aggregate {
            running: self.running,
            waiting: self.waiting,
            total: self.running.saturating_add(self.waiting),
            avg_usage,
        }
    }
}

#[cfg(test)]
impl Aggregate {
    pub(crate) fn of(ranks: impl IntoIterator<Item = RankLoad>) -> Self {
        let mut acc = AggregateAcc::default();
        for rank in ranks {
            acc.push(rank.running, rank.waiting, rank.usage);
        }
        acc.finish()
    }
}

pub(crate) fn mean(values: impl ExactSizeIterator<Item = f64>) -> f64 {
    let (mut sum, mut count) = (0.0_f64, 0_usize);
    for value in values {
        if value.is_finite() {
            sum += value;
            count += 1;
        }
    }
    if count == 0 || !sum.is_finite() {
        return 0.0;
    }
    sum / count as f64
}

fn sorted_ranks(ranks: &[i32]) -> Cow<'_, [i32]> {
    if ranks.is_sorted() {
        Cow::Borrowed(ranks)
    } else {
        let mut owned = ranks.to_vec();
        owned.sort_unstable();
        Cow::Owned(owned)
    }
}

/// Zero-fills unreported managed ranks, as the Python servicer reports an idle scheduler, so a
/// records-only stream reads an idle rank as idle, never as gone.
pub(crate) fn rank_entries<L>(
    mut snapshot: Vec<SchedulerLoadSnapshot>,
    mut kv_capacity_tokens: impl FnMut(i32) -> i32,
    ranks: &[i32],
    dp_rank: Option<i32>,
    mut reported: impl FnMut(&SchedulerLoadSnapshot, &RankFigures) -> L,
    mut unreported: impl FnMut(i32, i32) -> L,
) -> (Vec<L>, Aggregate) {
    let asked = |rank: i32| dp_rank.is_none_or(|wanted| wanted == rank);
    snapshot.retain(|load| asked(load.dp_rank));
    if !snapshot.is_sorted_by_key(|load| load.dp_rank) {
        snapshot.sort_by_key(|load| load.dp_rank);
    }

    let ranks = sorted_ranks(ranks);
    let capacity = if dp_rank.is_some() { 1 } else { ranks.len() }.max(snapshot.len());
    let mut out = Vec::with_capacity(capacity);
    let mut agg = AggregateAcc::default();

    let mut snaps = snapshot.into_iter().peekable();
    let mut wanted = ranks.iter().copied().filter(|&rank| asked(rank)).peekable();
    loop {
        let next_snap = snaps.peek().map(|load| load.dp_rank);
        let next_rank = wanted.peek().copied();
        let emit_unreported = match (next_snap, next_rank) {
            (None, None) => break,
            (None, Some(rank)) => Some(rank),
            (Some(sr), Some(rank)) if rank < sr => Some(rank),
            (Some(_), _) => None,
        };
        if let Some(rank) = emit_unreported {
            wanted.next();
            agg.push_idle();
            out.push(unreported(rank, kv_capacity_tokens(rank)));
        } else if let Some(first) = snaps.next() {
            let rank = first.dp_rank;
            let mut push_reported = |load: SchedulerLoadSnapshot| {
                let figures = RankFigures::of(&load, kv_capacity_tokens(rank));
                agg.push(figures.running, figures.waiting, figures.usage);
                out.push(reported(&load, &figures));
            };
            push_reported(first);
            while let Some(load) = snaps.next_if(|load| load.dp_rank == rank) {
                push_reported(load);
            }
            while wanted.next_if_eq(&rank).is_some() {}
        }
    }
    (out, agg.finish())
}

/// `verified` is `true` only when no row is a zero-filled placeholder, every included snapshot
/// reported finite `token_usage`, and, for an unpinned query, the snapshots covered all `ranks`.
pub(crate) fn rank_entries_verified<L>(
    reported: WorkerLoadResponse,
    kv_capacity_tokens: impl FnMut(i32) -> i32,
    ranks: &[i32],
    dp_rank: Option<i32>,
    mut reported_fn: impl FnMut(&SchedulerLoadSnapshot, &RankFigures) -> L,
    mut unreported_fn: impl FnMut(i32, i32) -> L,
) -> (Vec<L>, Aggregate, bool) {
    let reported_unverified = reported.dp_rank_count_unverified;
    let reported_count = reported.loads.len();
    let n = ranks.len();
    let mut any_placeholder = false;
    let mut any_non_finite_usage = false;
    let (loads, aggregate) = rank_entries(
        reported.loads,
        kv_capacity_tokens,
        ranks,
        dp_rank,
        |load, figures| {
            if !load.token_usage.is_finite() {
                any_non_finite_usage = true;
            }
            reported_fn(load, figures)
        },
        |rank, max_total_num_tokens| {
            any_placeholder = true;
            unreported_fn(rank, max_total_num_tokens)
        },
    );
    let verified = !loads.is_empty()
        && !any_placeholder
        && !any_non_finite_usage
        && match dp_rank {
            None => n > 0 && !reported_unverified && reported_count == n && loads.len() == n,
            Some(_) => loads.len() == 1,
        };
    (loads, aggregate, verified)
}

/// `Some((entry, Some(meta)))` when the rank's snapshot came from the engine (`meta.usage_verified`
/// is `false` for non-finite raw `token_usage`), `Some((entry, None))` for a zero-filled managed
/// rank, `None` for any unmanaged rank.
pub(crate) fn rank_entry_with_status<L>(
    load: impl FnOnce(u32) -> Option<RankSample>,
    mut kv_capacity_tokens: impl FnMut(i32) -> i32,
    ranks: &[i32],
    dp_rank: Option<i32>,
    reported: impl FnOnce(&RankSample, &RankFigures) -> L,
    unreported: impl FnOnce(i32, i32) -> L,
) -> Option<(L, Sample)> {
    let rank = dp_rank.or_else(|| ranks.first().copied()).unwrap_or(0);
    let index = u32::try_from(rank).ok()?;
    let kv_capacity = kv_capacity_tokens(rank);
    match load(index) {
        Some(sample) => {
            let figures = RankFigures::of(&sample.snapshot, kv_capacity);
            let meta = SampleMeta {
                reported: sample.reported,
                usage_verified: sample.snapshot.token_usage.is_finite(),
            };
            Some((reported(&sample, &figures), Some(meta)))
        }
        None if ranks.contains(&rank) => Some((unreported(rank, kv_capacity), None)),
        None => None,
    }
}

#[cfg(test)]
#[path = "../tests/unit/load_report/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "../tests/unit/load_report/guard_and_merge.rs"]
mod guard_and_merge;
