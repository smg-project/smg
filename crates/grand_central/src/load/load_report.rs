//! A worker's load row from its report, for a worker list's records.

use std::{
    iter,
    sync::Arc,
    time::{Duration, Instant},
};

use smg_worker::{
    identity::metadata::attention_dp_divisor,
    worker::{NamedValue, WorkerLoadResponse},
};

use crate::{
    document::spec::AcrossRanks,
    engine::view::{permille, LoadRow, Role, SignalSource},
    load::signals::SignalColumn,
};

/// Per-worker interpretation options for [`load_row_with_options`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LoadRowOptions {
    /// Disable active-KV token counting for runtimes whose telemetry cannot
    /// yet supply fresh per-rank active occupancy (for example, TokenSpeed).
    pub disable_active_kv: bool,
    /// Whether the worker is pinned to a single DP rank (`dp_rank.is_some()`).
    pub rank_pinned: bool,
    /// Shared attention-DP group width: `None` for plain DP (every verified
    /// scheduler is an independent replica), `Some(0)` when legacy
    /// `enable_dp_attention=true` places all schedulers in one group, or
    /// `Some(k)` for `attn_dp_size = k`.
    pub attention_dp_width: Option<u32>,
}

impl LoadRowOptions {
    /// Divisor (`>= 1`) applied to a decode worker's scheduler-scaled drain
    /// rate so attention-DP schedulers sharing one tensor-parallel group
    /// divide one replica's rate across the group — both grouped (`k / k`)
    /// and rank-pinned (`1 / k`) — without scaling an unpinned worker below
    /// `1x` on an unverified or single-row aggregate report.
    fn attention_dp_divisor(self, verified_schedulers: Option<u32>) -> u32 {
        attention_dp_divisor(
            self.rank_pinned,
            self.attention_dp_width,
            verified_schedulers,
        )
    }
}

/// One worker's load row sums request and token counts and averages KV
/// ratios across the ranks. A prefill's drain is its measured input
/// capacity, which only a complete report with every rank's rate states: a
/// partial report or a rank without a rate leaves it unknown (zero), and
/// the scorer prices the worker at the fleet's nominal rate. Any other
/// role's drain is the generation rate of the ranks with a request running.
/// A known rate under one token a second reads as one, zero being unknown.
/// The resident tokens are counted by such a complete report alone: a
/// rank the report leaves out holds tokens no sum of the others states.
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
    load_row_with_options(
        report,
        role,
        LoadRowOptions::default(),
        now,
        sampled_at,
        source,
    )
}

/// Outcome of [`sampled_row_with_options`]: the summed row at rest, the oldest
/// and newest rank sample instants in the sum, and active KV tokens reported
/// by ranks sampled strictly after `oldest` (`0` when all ranks share one
/// sample instant or when active KV counting is inactive).
pub(crate) struct SampledLoadRow {
    pub(crate) row: LoadRow,
    pub(crate) oldest: Instant,
    pub(crate) newest: Instant,
    pub(crate) fresher_active_kv_tokens: u32,
}

/// [`load_row`] with per-worker [`LoadRowOptions`] controlling active-KV
/// opt-out and attention-DP replica scaling.
pub(crate) fn load_row_with_options(
    report: &WorkerLoadResponse,
    role: Role,
    options: LoadRowOptions,
    now: Instant,
    sampled_at: Instant,
    source: SignalSource,
) -> LoadRow {
    let sampled = sampled_row_with_options(report, role, options, sampled_at, source);
    let mut row = sampled.row;
    let age = now.saturating_duration_since(sampled.oldest).as_millis();
    row.report_age_ms = u32::try_from(age).unwrap_or(u32::MAX);
    row
}

/// The summed row with age zero, the oldest and newest rank samples in the
/// sum, and active KV tokens reported by ranks fresher than `oldest`. A
/// decision sets the age later on its own clock.
pub(crate) fn sampled_row_with_options(
    report: &WorkerLoadResponse,
    role: Role,
    options: LoadRowOptions,
    sampled_at: Instant,
    source: SignalSource,
) -> SampledLoadRow {
    let mut oldest = None;
    let mut newest = None;
    let mut running: i64 = 0;
    let mut queued: i64 = 0;
    let mut uncached: i64 = 0;
    let mut max_running: i64 = 0;
    let mut kv_usage = 0.0f64;
    let mut active_kv = 0.0f64;
    let mut live_rate = 0.0f64;
    let complete = report.lists_every_rank();
    let verified_dp_ranks = report.verified_dp_rank_count();
    let mut prefill_rate: Option<f64> = complete.then_some(0.0);
    let mut resident: Option<i128> = complete.then_some(0);
    let active_kv_tokens: Option<u64> = if options.disable_active_kv {
        None
    } else {
        verified_dp_ranks.and_then(|_| report.sum_active_kv_tokens())
    };
    for rank in &report.loads {
        let own = rank.sampled_at.unwrap_or(sampled_at);
        oldest = Some(own.min(oldest.unwrap_or(own)));
        newest = Some(own.max(newest.unwrap_or(own)));
        running += i64::from(rank.num_running_reqs);
        queued += i64::from(rank.num_waiting_reqs);
        uncached += i64::from(rank.num_waiting_uncached_tokens);
        max_running += i64::from(rank.max_running_requests);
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
    let oldest = oldest.unwrap_or(sampled_at);
    let newest = newest.unwrap_or(sampled_at);
    let fresher_active_kv_tokens = if active_kv_tokens.is_some() && oldest < newest {
        report
            .sum_active_kv_tokens_where(|rank| rank.sampled_at.unwrap_or(sampled_at) > oldest)
            .map_or(0, |count| u32::try_from(count).unwrap_or(u32::MAX))
    } else {
        0
    };
    let ranks = report.loads.len().max(1) as f64;
    let row = LoadRow {
        running: narrow(running),
        queued: narrow(queued),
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
        active_kv_tokens: active_kv_tokens
            .map_or(0, |count| u32::try_from(count).unwrap_or(u32::MAX)),
        active_kv_tokens_counted: active_kv_tokens.is_some(),
        active_kv_invalid: active_kv.is_nan(),
        dp_ranks: verified_dp_ranks.map_or(0, |n| u16::try_from(n).unwrap_or(u16::MAX)),
        attn_dp_width: u16::try_from(options.attention_dp_divisor(verified_dp_ranks))
            .unwrap_or(u16::MAX),
        report_age_ms: 0,
        source,
        max_running: narrow(max_running),
    };
    SampledLoadRow {
        row,
        oldest,
        newest,
        fresher_active_kv_tokens,
    }
}

/// A summed engine count as the row's field: negative reads as none, and a
/// sum past the field as the most it states.
fn narrow(count: impl Into<i128>) -> u32 {
    u32::try_from(count.into().max(0)).unwrap_or(u32::MAX)
}

/// One sample of a report: its header first, then one per rank.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum ReportSample {
    Report { width: i32, at: Instant },
    Rank { id: i32, at: Option<Instant> },
}

/// A poll can carry a push's time and update other ranks. Compare the
/// report time, width and rank samples across gaps, ignoring rank order.
/// Returns whether `report` at `at` differs from `previous` (always, when
/// `previous` is empty), and leaves `previous` holding its samples.
pub(crate) fn report_samples(
    report: &WorkerLoadResponse,
    at: Instant,
    previous: &mut Vec<ReportSample>,
) -> bool {
    let header = ReportSample::Report {
        width: report.dp_rank_count,
        at,
    };
    let ranks = || {
        report.loads.iter().map(|rank| ReportSample::Rank {
            id: rank.dp_rank,
            at: rank.sampled_at,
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

/// One row's values of the declared signals from its report, each handed
/// to `each` under its column, with the unit the report states, the value
/// and its sample instant: the crate's one conversion of a report's named
/// values, beside the report's row ([`load_row`]), so every reader makes
/// the same values of the same report. The column is the one of `columns`
/// the value was made under.
///
/// `columns` are the declared signals in name order
/// ([`AppliedSpec::signal_columns`](crate::document::AppliedSpec::signal_columns)):
/// a name the document does not declare is not offered. A row has a value
/// only where every rank of the report states the name, under one unit: a
/// sum over some of the ranks would understate the row, as the resident
/// tokens are counted. The ranks' values are made one as the signal
/// declares ([`AcrossRanks`]), under the oldest sample among them. A rank
/// that states a name twice is read at its first statement. A report of
/// one rank, as a rank's own record and a scoped answer are, hands that
/// rank's values as they are and allocates nothing.
///
/// Each rank's entry is read as one sample. An entry that states its own
/// sample instant is read at it
/// ([`SchedulerLoadSnapshot::sampled_at`](smg_worker::worker::SchedulerLoadSnapshot::sampled_at)):
/// the report a worker over several ranks pushes lists each rank at its
/// latest record, and its one instant is its last record's, of whatever
/// rank. An entry that states none is as old as its report.
///
/// `sampled_at` is the sample instant of the report: a record's own, a
/// polled answer's stamp, else the poll's start. A value is sampled at
/// its entry's instant, less its own age where the report states one:
/// the age is the engine's, as of the report it made. A polled value
/// with no stamp is so never dated after its poll began, as its row is
/// not. A stamped one is dated no later than its answer's receipt.
pub fn signal_values(
    report: &WorkerLoadResponse,
    columns: &[SignalColumn],
    sampled_at: Instant,
    mut each: impl FnMut(&SignalColumn, &str, f64, Instant),
) {
    if columns.is_empty() {
        return;
    }
    let ranks = match report.loads.as_slice() {
        [] => return,
        // One rank: nothing is kept. Each declared name has a bit, set at
        // the name's first statement.
        [rank] if columns.len() <= u64::BITS as usize => {
            let own = rank.sampled_at.unwrap_or(sampled_at);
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
        let own = rank.sampled_at.unwrap_or(sampled_at);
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

/// The place of the declared signal `name` among `columns`, which stand in
/// name order.
fn column_of(columns: &[SignalColumn], name: &str) -> Option<usize> {
    let found = columns.binary_search_by(|column| column.name().cmp(name));
    found.ok()
}

/// When `stated` was sampled, by an entry sampled at `sampled_at`: then,
/// less the value's own age where the report states one.
fn sampled(stated: &NamedValue, sampled_at: Instant) -> Instant {
    stated.age_ms.map_or(sampled_at, |age| {
        let age = Duration::from_millis(u64::from(age));
        sampled_at.checked_sub(age).unwrap_or(sampled_at)
    })
}

/// Hands `each` the value of every column that all `count` ranks joined
/// ([`Made::join`]), made one as the column's signal declares.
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

/// One declared signal's value over the ranks read so far.
#[derive(Clone, Debug)]
struct Made {
    /// How many ranks stated the name, each rank from the first.
    ranks: u32,
    unit: Arc<str>,
    value: f64,
    oldest: Instant,
}

impl Made {
    /// Joins the `nth` rank's statement of a name to the name's `slot`:
    /// its `value` under its `unit`, sampled at `sampled`. A rank's later
    /// statement of the same name is passed over.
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
            // Every rank before this one stated the name, and this is
            // the rank's first statement of it. Under another unit the
            // row has no value: its slot is emptied, and a slot is
            // filled at the first rank alone, so no later statement
            // is read.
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

/// The value over one more rank. A rank's value that is no finite number
/// makes the row's none, under every reduction: the write of its cell then
/// refuses it, where a maximum would pass it over.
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

#[cfg(test)]
#[path = "../../tests/unit/load/load_report/tests.rs"]
pub(crate) mod tests;
