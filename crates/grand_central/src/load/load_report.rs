use std::{
    cell::RefCell,
    iter, mem,
    sync::Arc,
    time::{Duration, Instant},
};

use smg_worker::{
    identity::{
        basic::Worker,
        running_window::{StatedWindow, WindowAccumulator},
    },
    load::state::{LoadSnapshot, OverlapRank},
    worker::{NamedValue, SchedulerLoadSnapshot, WorkerLoadResponse},
};

use crate::{
    document::spec::AcrossRanks,
    engine::view::{permille, Candidate, LoadRow, Phase, Role, SignalSource},
    load::signals::SignalColumn,
    tracking::dispatch_credit::released_through,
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

/// A decision sets the age later on its own clock.
pub(crate) fn sampled_row(
    report: &WorkerLoadResponse,
    role: Role,
    sampled_at: Instant,
    source: SignalSource,
) -> (LoadRow, Instant) {
    let mut oldest = None;
    let mut running: i64 = 0;
    let mut queued: i64 = 0;
    let mut uncached: i64 = 0;
    let mut kv_usage = 0.0f64;
    let mut active_kv = 0.0f64;
    let mut live_rate = 0.0f64;
    // A rank out of the current ones counts as one the report left out.
    let counted = report.current_ranks().count();
    let complete = report.lists_every_rank() && counted == report.loads.len();
    let mut prefill_rate: Option<f64> = complete.then_some(0.0);
    let mut resident: Option<i128> = complete.then_some(0);
    let mut window = WindowAccumulator::default();
    let mut queue_complete = complete
        && !report.dp_rank_count_unverified
        && usize::try_from(report.dp_rank_count).ok() == Some(counted);
    // Ordinary rows can be reordered. An ordered listing can prove uniqueness
    // at any rank number; unordered listings outside the bitset stay unknown.
    let (mut queue_ranks, mut last_rank) = (0u64, -1);
    let (mut queue_ordered, mut queue_distinct) = (true, true);
    for rank in report.current_ranks() {
        if queue_complete {
            let id = rank.dp_rank;
            queue_complete = id >= 0
                && rank.worker.is_none()
                && !rank.is_placeholder
                && rank.num_running_reqs >= 0
                && rank.num_waiting_reqs >= 0
                && rank.num_waiting_uncached_tokens >= 0
                // A missing count or token measurement can appear as zero.
                && (rank.num_waiting_uncached_tokens > 0) == (rank.num_waiting_reqs > 0);
            queue_ordered &= last_rank < id;
            last_rank = id;
            if (0..64).contains(&id) {
                let bit = 1u64 << id;
                queue_distinct &= queue_ranks & bit == 0;
                queue_ranks |= bit;
            } else {
                queue_distinct = false;
            }
        }
        let own = rank.sampled_at.unwrap_or(sampled_at);
        oldest = Some(own.min(oldest.unwrap_or(own)));
        running += i64::from(rank.num_running_reqs);
        queued += i64::from(rank.num_waiting_reqs);
        uncached += i64::from(rank.num_waiting_uncached_tokens);
        if complete {
            window.push(rank.max_running_requests);
        }
        kv_usage += rank.token_usage;
        active_kv += rank.active_token_usage.unwrap_or(rank.token_usage);
        match role {
            Role::Prefill => {
                prefill_rate = prefill_rate
                    .zip(
                        rank.prefill_throughput
                            .filter(|rate| rate.is_finite() && *rate > 0.0),
                    )
                    .map(|(sum, rate)| sum + rate);
            }
            _ if rank.num_running_reqs > 0 => live_rate += rank.gen_throughput,
            _ => {}
        }
        resident = resident
            .zip(rank.num_resident_tokens)
            .map(|(sum, count)| sum + i128::from(count));
    }
    if role == Role::Prefill {
        live_rate = prefill_rate.unwrap_or(0.0);
    }
    let max_running = if complete {
        match window.finish() {
            StatedWindow::Known(window) => window,
            StatedWindow::None | StatedWindow::Incomplete => 0,
        }
    } else {
        0
    };
    let ranks = counted.max(1) as f64;
    let row = LoadRow {
        running: narrow(running),
        queued: narrow(queued),
        queue_complete: queue_complete && (queue_ordered || queue_distinct),
        waiting_uncached_tokens: narrow(uncached),
        kv_usage_permille: permille(kv_usage / ranks),
        active_kv_permille: permille(active_kv / ranks),
        live_rate: if live_rate.is_finite() && live_rate > 0.0 {
            // Zero says no rate: cut to it, a rate under one token a second
            // would drain its row at the mean rate of the row's peers.
            live_rate.clamp(1.0, f64::from(u32::MAX)) as u32
        } else {
            0
        },
        resident_tokens: resident.map_or(0, narrow),
        // Counted when the report is complete and every rank it lists sends it.
        resident_counted: resident.is_some(),
        report_age_ms: 0,
        source,
        max_running,
    };
    (row, oldest.unwrap_or(sampled_at))
}

fn narrow(count: impl Into<i128>) -> u32 {
    u32::try_from(count.into().max(0)).unwrap_or(u32::MAX)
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
        placeholder: bool,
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
            placeholder: rank.is_placeholder,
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

pub(crate) type OverlapCap = (u64, u64, bool);
pub(crate) type OverlapTable = Vec<(u64, Box<[OverlapRank]>)>;
type OverlapSlot = (Instant, Arc<OverlapTable>, bool);
thread_local! {
    static OVERLAP: RefCell<[Option<OverlapSlot>; 4]> = const { RefCell::new([None, None, None, None]) };
}

pub(crate) fn overlap_from_workers(
    ws: &[Arc<dyn Worker>],
    loads: &LoadSnapshot,
) -> Option<Arc<OverlapTable>> {
    if !loads.has_placeholder_waiting() {
        return None;
    }
    let mut rows: OverlapTable = Vec::new();
    for (i, w) in ws.iter().enumerate() {
        if let Some((p, r)) = loads
            .scored_for(w.as_ref())
            .and_then(|(s, _)| Some((s.publication, s.overlap?)))
        {
            rows.resize_with(i + 1, Default::default);
            rows[i] = (p, r.into());
        }
    }
    (!rows.is_empty()).then(|| Arc::new(rows))
}

#[must_use]
pub(crate) struct OverlapGuard(usize, Option<OverlapSlot>);
impl Drop for OverlapGuard {
    fn drop(&mut self) {
        let _ = OVERLAP.try_with(|s| s.borrow_mut()[self.0] = self.1.take());
    }
}

#[cold]
pub(crate) fn mount_overlap(
    (p, o): (Phase, Instant),
    cached: Option<Option<Arc<OverlapTable>>>,
    (ws, loads): (Option<&[Arc<dyn Worker>]>, &LoadSnapshot),
) -> OverlapGuard {
    let next = match (cached, ws) {
        (Some(t), _) => t.map(|t| (o, t, false)),
        (None, Some(w)) => overlap_from_workers(w, loads).map(|t| (o, t, false)),
        (None, None) => Some((o, Arc::default(), true)),
    };
    let prev = OVERLAP.with(|s| mem::replace(&mut s.borrow_mut()[p as usize], next));
    OverlapGuard(p as usize, prev)
}

#[cold]
pub(crate) fn record_overlap(role: Role, w: &dyn Worker, row: &Candidate, loads: &LoadSnapshot) {
    if let Some(r) = loads.overlap_ranks_for(w) {
        OVERLAP.with(|s| {
            let mut s = s.borrow_mut();
            let i = match &s[role as usize] {
                Some((_, _, true)) => Some(role as usize),
                Some(_) => None,
                None => s.iter().position(|x| x.as_ref().is_some_and(|x| x.2)),
            };
            if let Some((_, t, true)) = i.and_then(|i| s[i].as_mut()) {
                let (rows, i) = (Arc::make_mut(t), row.position as usize);
                rows.resize_with(rows.len().max(i + 1), Default::default);
                rows[i] = (row.load_publication, r.into());
            }
        });
    }
}

pub(crate) fn overlap_caps(
    (phase, row, mean): (Phase, &Candidate, Option<u32>),
    (delay, ttl): (u64, u64),
) -> Option<(Vec<OverlapCap>, u64, u64)> {
    OVERLAP.with(|s| {
        let s = s.borrow();
        let (o, rows, _) = s[phase as usize].as_ref()?;
        let (_, ranks) = rows
            .get(row.position as usize)
            .filter(|(p, _)| *p != 0 && *p == row.load_publication)?;
        let (mut out, mut total, mut ph) = (Vec::with_capacity(ranks.len()), 0u64, 0u64);
        for r in ranks {
            let cap = if r.is_placeholder || r.waiting_tokens > 0 {
                u64::from(r.waiting_tokens)
            } else {
                mean.map_or(0, |m| u64::from(r.waiting_reqs) * u64::from(m))
            };
            if cap > 0 {
                (ph, total) = (ph + u64::from(r.is_placeholder) * cap, total + cap);
                let (at, d, t) = if r.is_placeholder {
                    (r.observe_at, 0, 0)
                } else {
                    (r.sampled_at, delay, ttl)
                };
                let us =
                    u64::try_from(at.saturating_duration_since(*o).as_micros()).unwrap_or(u64::MAX);
                out.push((released_through(us, d, t), cap, r.is_placeholder));
            }
        }
        out.sort_unstable_by_key(|c| c.0);
        Some((out, total, ph))
    })
}

#[cfg(test)]
#[path = "../../tests/unit/load/load_report/tests.rs"]
pub(crate) mod tests;
