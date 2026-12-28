use std::{
    iter,
    sync::Arc,
    time::{Duration, Instant},
};

use smg_worker::{
    load::state::{OverlapRank, ScoredSummary},
    worker::{NamedValue, SchedulerLoadSnapshot, WorkerLoadResponse},
};

use crate::{
    document::spec::AcrossRanks,
    engine::view::{Candidate, LoadRow, OverlapView, Role, SignalSource},
    load::signals::SignalColumn,
};

/// One worker's load row sums request and token counts and averages KV
/// ratios across the ranks. A prefill's drain is its measured input
/// capacity, which only a complete report with every rank's rate states: a
/// partial report or a rank without a rate leaves it unknown (zero), and
/// the scorer prices the worker at the fleet's nominal rate. Any other
/// role's drain is the generation rate of the ranks with a request running.
/// A known rate under one token a second reads as one, zero being unknown.
/// The resident tokens are counted by a complete report alone, and `max_running`
/// additionally requires every rank to state a positive window.
/// Their sum over the ranks is exact in any order of the ranks, in a count
/// wider than a rank's: the row's field reads a sum past it as the most it
/// states and one under zero as none, and nothing wraps.
/// `source` says where the report came from. Age runs from the oldest rank
/// to `now`. An unstamped rank or an empty report uses `sampled_at`.
pub fn load_row(
    report: &WorkerLoadResponse,
    role: Role,
    now: Instant,
    sampled_at: Instant,
    source: SignalSource,
) -> LoadRow {
    let (mut row, oldest) = sampled_row(report, role, sampled_at, source);
    let age = now.saturating_duration_since(oldest).as_millis();
    row.report_age_ms = u32::try_from(age).unwrap_or(u32::MAX);
    row
}

/// Project a worker-owned [`ScoredSummary`] into a [`LoadRow`] for `role` and `source`.
#[inline(always)]
pub(crate) fn load_row_of(summary: &ScoredSummary, role: Role, source: SignalSource) -> LoadRow {
    LoadRow {
        running: summary.running,
        queued: summary.queued,
        queue_complete: summary.queue_complete,
        waiting_uncached_tokens: summary.waiting_uncached_tokens,
        kv_usage_permille: summary.kv_usage_permille,
        active_kv_permille: summary.active_kv_permille,
        live_rate: if role == Role::Prefill {
            summary.prefill_rate
        } else {
            summary.gen_rate
        },
        resident_tokens: summary.resident_tokens,
        resident_counted: summary.resident_counted,
        report_age_ms: 0,
        source,
        max_running: summary.max_running,
    }
}

/// Project a [`ScoredSummary`] for a non-prefill (`Role::Single`) pool with no role branch.
#[inline(always)]
pub(crate) fn load_row_regular(summary: &ScoredSummary, report_age_ms: u32) -> LoadRow {
    LoadRow {
        running: summary.running,
        queued: summary.queued,
        queue_complete: summary.queue_complete,
        waiting_uncached_tokens: summary.waiting_uncached_tokens,
        kv_usage_permille: summary.kv_usage_permille,
        active_kv_permille: summary.active_kv_permille,
        live_rate: summary.gen_rate,
        resident_tokens: summary.resident_tokens,
        resident_counted: summary.resident_counted,
        report_age_ms,
        source: summary.source.into(),
        max_running: summary.max_running,
    }
}

/// A decision sets the age later on its own clock.
pub(crate) fn sampled_row(
    report: &WorkerLoadResponse,
    role: Role,
    sampled_at: Instant,
    source: SignalSource,
) -> (LoadRow, Instant) {
    let (summary, oldest) = ScoredSummary::from_report(report, sampled_at);
    (load_row_of(&summary, role, source), oldest)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum ReportSample {
    Report {
        width: i32,
        at: Instant,
        revision: u64,
    },
    Rank {
        id: i32,
        at: Option<Instant>,
        excluded: bool,
    },
}

/// Returns whether `report` at `at` and `revision` differs from `previous` (always, when
/// `previous` is empty), and leaves `previous` holding its samples.
pub(crate) fn report_samples(
    report: &WorkerLoadResponse,
    at: Instant,
    revision: u64,
    previous: &mut Vec<ReportSample>,
) -> bool {
    let header = ReportSample::Report {
        width: report.dp_rank_count,
        at,
        revision,
    };
    let ranks = || {
        report.loads.iter().map(|rank| ReportSample::Rank {
            id: rank.dp_rank,
            at: rank.sampled_at,
            excluded: rank.verdict_excluded,
        })
    };
    let mut changed = true;
    if previous.first() == Some(&header) && previous.len() == report.loads.len() + 1 {
        let saved = &mut previous[1..];
        if saved.iter().copied().eq(ranks()) {
            return false;
        }
        if !saved.is_sorted() || !ranks().is_sorted() {
            let mut current: Vec<_> = ranks().collect();
            current.sort_unstable();
            saved.sort_unstable();
            changed = saved != current.as_slice();
        }
    }
    // Keep the input order so an unchanged snapshot needs no sort.
    previous.clear();
    previous.extend(iter::once(header).chain(ranks()));
    changed
}

/// `columns` must stand in name order, as [`AppliedSpec::signal_columns`] gives them: a name is
/// found by binary search. A row has a value only where every rank states the name under one
/// unit; a value is sampled at its entry's instant, less its own age where stated.
///
/// [`AppliedSpec::signal_columns`]: crate::document::AppliedSpec::signal_columns
pub fn signal_values(
    report: &WorkerLoadResponse,
    columns: &[SignalColumn],
    sampled_at: Instant,
    each: impl FnMut(&SignalColumn, &str, f64, Instant),
) {
    signal_values_with_freshness(report, columns, sampled_at, None, each);
}

pub(crate) fn signal_values_with_freshness(
    report: &WorkerLoadResponse,
    columns: &[SignalColumn],
    sampled_at: Instant,
    rank_fresh_at: Option<&[Option<Instant>]>,
    mut each: impl FnMut(&SignalColumn, &str, f64, Instant),
) {
    // A rank out of the current ones states no value, so no name has every rank.
    if columns.is_empty() || report.current_ranks().count() < report.loads.len() {
        return;
    }
    let own_at = |i: usize, rank: &SchedulerLoadSnapshot| {
        rank_fresh_at
            .and_then(|fresh| fresh.get(i).copied().flatten())
            .or(rank.sampled_at)
            .unwrap_or(sampled_at)
    };
    let ranks = match report.loads.as_slice() {
        [] => return,
        [rank] if columns.len() <= u64::BITS as usize => {
            let own = own_at(0, rank);
            let mut read = 0u64;
            for stated in rank.named_values() {
                let Some(at) = column_of(columns, &stated.name) else {
                    continue;
                };
                let bit = 1u64 << at;
                if read & bit == 0 {
                    read |= bit;
                    let sampled = sampled(&stated, own);
                    each(&columns[at], &stated.unit, stated.value, sampled);
                }
            }
            return;
        }
        ranks => ranks,
    };
    let mut made: Vec<Option<Made>> = vec![None; columns.len()];
    for (nth, rank) in (0u32..).zip(ranks) {
        let own = own_at(nth as usize, rank);
        for stated in rank.named_values() {
            let Some(at) = column_of(columns, &stated.name) else {
                continue;
            };
            let sampled = sampled(&stated, own);
            let across = columns[at].across_ranks();
            Made::join(
                &mut made[at],
                nth,
                across,
                &stated.unit,
                stated.value,
                sampled,
            );
        }
    }
    hand(columns, made, ranks.len() as u32, each);
}

fn column_of(columns: &[SignalColumn], name: &str) -> Option<usize> {
    let found = columns.binary_search_by(|column| column.name().cmp(name));
    found.ok()
}

fn sampled(stated: &NamedValue, sampled_at: Instant) -> Instant {
    stated.age_ms.map_or(sampled_at, |age| {
        let age = Duration::from_millis(u64::from(age));
        sampled_at.checked_sub(age).unwrap_or(sampled_at)
    })
}

fn hand(
    columns: &[SignalColumn],
    made: impl IntoIterator<Item = Option<Made>>,
    count: u32,
    mut each: impl FnMut(&SignalColumn, &str, f64, Instant),
) {
    for (column, made) in columns.iter().zip(made) {
        let Some(made) = made.filter(|made| made.ranks == count) else {
            continue;
        };
        let value = match column.across_ranks() {
            AcrossRanks::Mean => made.value / f64::from(count),
            AcrossRanks::Sum | AcrossRanks::Max | AcrossRanks::Min => made.value,
        };
        each(column, &made.unit, value, made.oldest);
    }
}

#[derive(Clone, Debug)]
struct Made {
    ranks: u32,
    unit: Arc<str>,
    value: f64,
    oldest: Instant,
}

impl Made {
    fn join(
        slot: &mut Option<Self>,
        nth: u32,
        across: AcrossRanks,
        unit: &Arc<str>,
        value: f64,
        sampled: Instant,
    ) {
        match slot {
            None if nth == 0 => {
                *slot = Some(Self {
                    ranks: 1,
                    unit: Arc::clone(unit),
                    value,
                    oldest: sampled,
                });
            }
            Some(row) if row.ranks == nth => {
                if row.unit == *unit {
                    row.ranks += 1;
                    row.value = joined(across, row.value, value);
                    row.oldest = row.oldest.min(sampled);
                } else {
                    *slot = None;
                }
            }
            // A rank before this one left the name out or stated
            // another unit, or this rank states the name once more.
            _ => {}
        }
    }
}

fn joined(across: AcrossRanks, so_far: f64, next: f64) -> f64 {
    match across {
        AcrossRanks::Sum | AcrossRanks::Mean => so_far + next,
        AcrossRanks::Max | AcrossRanks::Min if !(so_far.is_finite() && next.is_finite()) => {
            f64::NAN
        }
        AcrossRanks::Max => so_far.max(next),
        AcrossRanks::Min => so_far.min(next),
    }
}

/// The cutoff by `through` and the waiting tokens of rank 0's placeholder that alone stands past
/// `rel`. Ranks stand newest first and `through` never falls, so the second answers for the rest.
pub(crate) fn single_placeholder_cap(
    view: &OverlapView<'_>,
    row: &Candidate,
    rel: u64,
    through: impl Fn(u64) -> u64,
) -> Option<(u64, u32)> {
    let ranks = view.ranks_of(row)?;
    let cutoff = |rank: &OverlapRank| {
        let at = rank.observe_at.saturating_duration_since(view.origin);
        through(u64::try_from(at.as_micros()).unwrap_or(u64::MAX))
    };
    let first = ranks.first()?;
    let hi = cutoff(first);
    let waits = |rank: &&OverlapRank| rank.waiting_tokens > 0 || rank.waiting_reqs > 0;
    let next = ranks.get(1).filter(waits).map_or(0, cutoff);
    // A servicer sends rank 0 as it reads it. Another rank's placeholder waits behind that one and
    // states no age for it, so its date can be later than sends that it does not hold.
    let dated = first.is_placeholder && first.dp_rank == 0;
    (next <= rel && rel < hi && dated && first.waiting_reqs == 0)
        .then_some((hi, first.waiting_tokens))
}

#[cfg(test)]
#[path = "../../tests/unit/load/load_report/tests.rs"]
pub(crate) mod tests;
