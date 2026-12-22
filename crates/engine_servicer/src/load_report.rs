use std::{collections::BTreeMap, time::Duration};

use engine_zmq_adapter::ZmqEngineClient;
use engine_zmq_client::ConnectedEngine;
use openai_protocol::worker::{SchedulerLoadSnapshot, WorkerLoadResponse};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ReportedSample {
    pub(crate) received_at: std::time::Instant,
    pub(crate) age: Duration,
    pub(crate) measured_at: tokio::time::Instant,
}

pub(crate) type Sample = Option<ReportedSample>;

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

impl RankFigures {
    pub(crate) fn of(load: &SchedulerLoadSnapshot, kv_capacity_tokens: i32) -> Self {
        let used_tokens = (load.token_usage * f64::from(kv_capacity_tokens)).round();
        Self {
            dp_rank: load.dp_rank,
            running: load.num_running_reqs,
            waiting: load.num_waiting_reqs,
            total: load.num_running_reqs.saturating_add(load.num_waiting_reqs),
            used_tokens: used_tokens.clamp(0.0, f64::from(i32::MAX)) as i32,
            max_total_num_tokens: kv_capacity_tokens,
            usage: load.token_usage,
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

/// A report zero-fills these, as the Python servicer reports an idle scheduler, so a records-only
/// stream reads an idle rank as idle, never as gone.
pub(crate) fn unreported_ranks<'a>(
    ranks: &'a [i32],
    reported: &'a [i32],
) -> impl Iterator<Item = i32> + 'a {
    ranks
        .iter()
        .copied()
        .filter(move |rank| !reported.contains(rank))
}

pub(crate) struct RankLoad {
    pub(crate) running: i32,
    pub(crate) waiting: i32,
    pub(crate) usage: f64,
}

pub(crate) struct Aggregate {
    pub(crate) running: i32,
    pub(crate) waiting: i32,
    pub(crate) total: i32,
    /// The mean usage ratio; 0 with no rank.
    pub(crate) avg_usage: f64,
}

impl Aggregate {
    pub(crate) fn of(ranks: impl IntoIterator<Item = RankLoad>) -> Self {
        let (mut running, mut waiting, mut usage_sum, mut count) = (0_i32, 0_i32, 0.0_f64, 0_usize);
        for rank in ranks {
            running = running.saturating_add(rank.running);
            waiting = waiting.saturating_add(rank.waiting);
            usage_sum += rank.usage;
            count += 1;
        }
        let avg_usage = if count == 0 {
            0.0
        } else {
            usage_sum / count as f64
        };
        Self {
            running,
            waiting,
            total: running.saturating_add(waiting),
            avg_usage,
        }
    }
}

pub(crate) fn mean(values: impl ExactSizeIterator<Item = f64>) -> f64 {
    let count = values.len();
    if count == 0 {
        return 0.0;
    }
    values.sum::<f64>() / count as f64
}

pub(crate) fn rank_entries<L>(
    snapshot: Vec<SchedulerLoadSnapshot>,
    mut kv_capacity_tokens: impl FnMut(i32) -> i32,
    ranks: &[i32],
    dp_rank: Option<i32>,
    mut reported: impl FnMut(&SchedulerLoadSnapshot, &RankFigures) -> L,
    mut unreported: impl FnMut(i32, i32) -> L,
) -> (Vec<L>, Aggregate) {
    let asked = |rank: i32| dp_rank.is_none_or(|wanted| wanted == rank);
    let mut entries: Vec<(i32, L)> = Vec::with_capacity(ranks.len());
    let mut shares = Vec::with_capacity(ranks.len());
    for load in snapshot.into_iter().filter(|load| asked(load.dp_rank)) {
        let figures = RankFigures::of(&load, kv_capacity_tokens(load.dp_rank));
        shares.push(RankLoad {
            running: figures.running,
            waiting: figures.waiting,
            usage: figures.usage,
        });
        entries.push((figures.dp_rank, reported(&load, &figures)));
    }
    let seen: Vec<i32> = entries.iter().map(|(rank, _)| *rank).collect();
    for rank in unreported_ranks(ranks, &seen).filter(|&rank| asked(rank)) {
        shares.push(RankLoad {
            running: 0,
            waiting: 0,
            usage: 0.0,
        });
        entries.push((rank, unreported(rank, kv_capacity_tokens(rank))));
    }
    entries.sort_by_key(|(rank, _)| *rank);
    (
        entries.into_iter().map(|(_, entry)| entry).collect(),
        Aggregate::of(shares),
    )
}

/// `verified` is `true` only when no row is a zero-filled placeholder and, for an unpinned query,
/// the snapshots covered all `ranks`.
pub(crate) fn rank_entries_verified<L>(
    reported: WorkerLoadResponse,
    kv_capacity_tokens: impl FnMut(i32) -> i32,
    ranks: &[i32],
    dp_rank: Option<i32>,
    reported_fn: impl FnMut(&SchedulerLoadSnapshot, &RankFigures) -> L,
    mut unreported_fn: impl FnMut(i32, i32) -> L,
) -> (Vec<L>, Aggregate, bool) {
    let reported_unverified = reported.dp_rank_count_unverified;
    let reported_count = reported.loads.len();
    let n = ranks.len();
    let mut any_placeholder = false;
    let (loads, aggregate) = rank_entries(
        reported.loads,
        kv_capacity_tokens,
        ranks,
        dp_rank,
        reported_fn,
        |rank, max_total_num_tokens| {
            any_placeholder = true;
            unreported_fn(rank, max_total_num_tokens)
        },
    );
    let verified = !loads.is_empty()
        && !any_placeholder
        && match dp_rank {
            None => n > 0 && !reported_unverified && reported_count == n && loads.len() == n,
            Some(_) => loads.len() == 1,
        };
    (loads, aggregate, verified)
}

/// `Some((entry, Some(sample)))` when the rank's snapshot came from the engine,
/// `Some((entry, None))` for a zero-filled managed rank, `None` for any unmanaged rank.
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
            Some((reported(&sample, &figures), Some(sample.reported)))
        }
        None if ranks.contains(&rank) => Some((unreported(rank, kv_capacity), None)),
        None => None,
    }
}

#[cfg(test)]
#[path = "../tests/unit/load_report/tests.rs"]
mod tests;
