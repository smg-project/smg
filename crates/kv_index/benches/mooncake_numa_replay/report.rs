//! Latency percentile math, paced open-loop verdicts, and summary/`RESULT` formatting.

use std::fmt::Write as _;

use anyhow::{ensure, Context, Result};
use kv_index::{ChainIndexStats, ShardedChainIndex};

#[derive(Clone, Copy)]
pub(super) struct LatencyPct {
    pub(super) p50: f64,
    pub(super) p99: f64,
    pub(super) p999: f64,
}

pub(super) struct PacedMetrics {
    pub(super) offered: f64,
    pub(super) issue_span_ms: f64,
    pub(super) drain_ms: f64,
    pub(super) generator_valid: bool,
    pub(super) kept_up: bool,
    pub(super) sustained: bool,
}

pub(super) struct ReportView<'a> {
    pub(super) source: &'a str,
    pub(super) result_source: &'a str,
    pub(super) numa_nodes: usize,
    pub(super) lanes: usize,
    pub(super) all_pinned: bool,
    pub(super) shards: usize,
    pub(super) placement: &'a str,
    pub(super) query_mode: &'a str,
    pub(super) achieved: f64,
    pub(super) paced: Option<&'a PacedMetrics>,
    pub(super) lookup: Option<LatencyPct>,
    pub(super) apply: Option<LatencyPct>,
    pub(super) hwm_mib: Option<f64>,
    pub(super) index_mib: f64,
    pub(super) exact: &'a str,
}

pub(super) fn index_memory_bytes<T>(
    indexes: &[T],
    mut stats_of: impl FnMut(&T) -> ChainIndexStats,
) -> usize {
    indexes
        .iter()
        .map(|idx| {
            let stats = stats_of(idx);
            stats.arena_chunk_bytes + stats.slab_bytes
        })
        .sum()
}

pub(super) fn pct_us(samples: &[u64], num: usize, den: usize) -> Option<f64> {
    if samples.is_empty() {
        return None;
    }
    let i = samples
        .len()
        .saturating_mul(num)
        .div_ceil(den)
        .saturating_sub(1);
    Some(samples[i] as f64 / 1e3)
}

pub(super) fn summarize_latencies(samples: &[u64]) -> Option<LatencyPct> {
    Some(LatencyPct {
        p50: pct_us(samples, 50, 100)?,
        p99: pct_us(samples, 99, 100)?,
        p999: pct_us(samples, 999, 1000)?,
    })
}

pub(super) fn compute_paced_metrics(
    block_ops: u64,
    win_ns: u64,
    issue_span_ns: u64,
    max_fin_ns: u64,
) -> PacedMetrics {
    let offered = block_ops as f64 * 1e9 / win_ns as f64;
    let drain_ms = max_fin_ns.saturating_sub(issue_span_ns) as f64 / 1e6;
    let win = u128::from(win_ns);
    let generator_valid = u128::from(issue_span_ns) <= (win * 101) / 100;
    let kept_up = generator_valid && u128::from(max_fin_ns) <= (win * 110) / 100;
    let sustained = generator_valid && u128::from(max_fin_ns.max(1)) * 99 <= win * 100;
    PacedMetrics {
        offered,
        issue_span_ms: issue_span_ns as f64 / 1e6,
        drain_ms,
        generator_valid,
        kept_up,
        sustained,
    }
}

pub(super) fn format_exactness_verdict(
    shard_local: bool,
    live_blocks: usize,
    checked_queries: usize,
    total_queries: usize,
) -> String {
    let key = if shard_local {
        "shard_local_lookups"
    } else {
        "lookups"
    };
    if checked_queries < total_queries {
        format!("exactness ok (live={live_blocks},{key}_sampled={checked_queries}/{total_queries})")
    } else {
        format!("exactness ok (live={live_blocks},{key}={checked_queries})")
    }
}

pub(super) fn format_summary(v: &ReportView<'_>) -> String {
    let mut line = String::with_capacity(320);
    let hwm_col = v
        .hwm_mib
        .map_or_else(|| "-".to_owned(), |x| format!("{x:.1}"));
    let (off_col, gv_col, ku_col, sus_col, issue_col, drain_col) = match v.paced {
        Some(p) => (
            format!("{:.2}M", p.offered / 1e6),
            p.generator_valid.to_string(),
            p.kept_up.to_string(),
            p.sustained.to_string(),
            format!("{:.2}", p.issue_span_ms),
            format!("{:.2}", p.drain_ms),
        ),
        None => (
            "uncapped".into(),
            "na".into(),
            "na".into(),
            "na".into(),
            "na".into(),
            "na".into(),
        ),
    };
    let _ = write!(
        line,
        "source={} numa_nodes={} lanes={} pin={} shards={} placement={} query_mode={} offered={off_col} achieved={:.2}M block_ops/s generator_valid={gv_col} kept_up={ku_col} sustained={sus_col} issue_ms={issue_col} drain_ms={drain_col}",
        v.source,
        v.numa_nodes,
        v.lanes,
        v.all_pinned,
        v.shards,
        v.placement,
        v.query_mode,
        v.achieved / 1e6,
    );
    if let Some(l) = v.lookup {
        let _ = write!(
            line,
            " lookup_us(p50={:.2},p99={:.2},p99.9={:.2})",
            l.p50, l.p99, l.p999
        );
    }
    if let Some(a) = v.apply {
        let _ = write!(
            line,
            " apply_us(p50={:.2},p99={:.2},p99.9={:.2})",
            a.p50, a.p99, a.p999
        );
    }
    let _ = write!(
        line,
        " vm_hwm_mib={hwm_col} index_mib={:.1} {}",
        v.index_mib, v.exact
    );
    line
}

fn format_rate(rate: f64) -> String {
    if !rate.is_finite() {
        return format!("{rate}");
    }
    if rate == 0.0 {
        return "0.00".to_owned();
    }
    let abs = rate.abs();
    if abs >= 0.01 {
        format!("{rate:.2}")
    } else if abs >= 1e-12 {
        let decimals = (-abs.log10().floor() as usize).saturating_add(2);
        format!("{rate:.decimals$}")
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_owned()
    } else {
        format!("{rate:.3e}")
    }
}

pub(super) fn format_result(v: &ReportView<'_>) -> Option<String> {
    let hwm = v.hwm_mib?;
    let mut line = String::with_capacity(320);
    if let Some(p) = v.paced {
        let (metric, val, extra_apply) = match (v.lookup, v.apply) {
            (Some(l), a) => ("mooncake_replay_lookup_p99_us", l.p99, a.map(|x| x.p99)),
            (None, Some(a)) => ("mooncake_replay_apply_p99_us", a.p99, None),
            (None, None) => return None,
        };
        let offered = format_rate(p.offered);
        let achieved = format_rate(v.achieved);
        let _ = write!(
            line,
            "RESULT metric={metric} value={val:.2} unit=us source={} shards={} lanes={} pin={} placement={} query_mode={} offered={offered} achieved_block_ops_per_sec={achieved} generator_valid={} kept_up={} sustained={} issue_ms={:.2} drain_ms={:.2}",
            v.result_source,
            v.shards,
            v.lanes,
            v.all_pinned,
            v.placement,
            v.query_mode,
            p.generator_valid,
            p.kept_up,
            p.sustained,
            p.issue_span_ms,
            p.drain_ms,
        );
        if let Some(ap99) = extra_apply {
            let _ = write!(line, " apply_p99_us={ap99:.2}");
        }
        let _ = write!(line, " vm_hwm_mib={hwm:.1}");
    } else {
        let achieved = format_rate(v.achieved);
        let _ = write!(
            line,
            "RESULT metric=mooncake_replay_block_ops_per_sec value={achieved} unit=block_ops_per_sec source={} shards={} lanes={} pin={} placement={} query_mode={} offered=uncapped",
            v.result_source,
            v.shards,
            v.lanes,
            v.all_pinned,
            v.placement,
            v.query_mode,
        );
        if let Some(l) = v.lookup {
            let _ = write!(line, " lookup_p99_us={:.2}", l.p99);
        }
        if let Some(a) = v.apply {
            let _ = write!(line, " apply_p99_us={:.2}", a.p99);
        }
        let _ = write!(line, " vm_hwm_mib={hwm:.1}");
    }
    Some(line)
}

pub(super) fn self_test_report() -> Result<()> {
    // Paced verdict separation: 1.01x issue (generator_valid), 1.10x fin (kept_up), 99% sustained.
    let pm_ok = compute_paced_metrics(1_000_000, 100_000_000, 100_000_000, 105_000_000);
    ensure!(
        pm_ok.generator_valid
            && pm_ok.kept_up
            && !pm_ok.sustained
            && (pm_ok.drain_ms - 5.0).abs() < 1e-9,
        "100ms issue / 105ms fin must be kept_up && !sustained with 5ms drain"
    );
    let pm_sus = compute_paced_metrics(1_000_000, 100_000_000, 100_000_000, 100_500_000);
    ensure!(
        pm_sus.generator_valid && pm_sus.kept_up && pm_sus.sustained,
        "100ms issue / 100.5ms fin must be kept_up && sustained"
    );
    let pm_gen = compute_paced_metrics(1_000_000, 100_000_000, 102_000_000, 102_500_000);
    ensure!(
        !pm_gen.generator_valid
            && !pm_gen.kept_up
            && !pm_gen.sustained
            && (pm_gen.drain_ms - 0.5).abs() < 1e-9,
        "102ms issue / 102.5ms fin must fail generator_valid with 0.5ms drain"
    );
    let pm_slow = compute_paced_metrics(1_000_000, 100_000_000, 100_000_000, 111_000_000);
    ensure!(
        pm_slow.generator_valid && !pm_slow.kept_up && !pm_slow.sustained,
        "111ms fin must fail kept_up"
    );
    let pm_early = compute_paced_metrics(1_000_000, 100_000_000, 80_000_000, 95_000_000);
    ensure!(
        (pm_early.drain_ms - 15.0).abs() < 1e-9,
        "80ms issue / 95ms fin in 100ms window must report 15ms drain (got {})",
        pm_early.drain_ms
    );
    let pm_eq = compute_paced_metrics(409, 99_000_000, 99_000_000, 100_000_000);
    ensure!(
        pm_eq.generator_valid && pm_eq.kept_up && pm_eq.sustained,
        "exact 99% sustained boundary must pass"
    );
    let pm_below = compute_paced_metrics(409, 99_000_000, 99_000_000, 100_000_001);
    ensure!(
        pm_below.generator_valid && pm_below.kept_up && !pm_below.sustained,
        "just below 99% sustained boundary must fail"
    );
    ensure!(
        pct_us(&[], 99, 100).is_none(),
        "empty samples must not yield 0.0"
    );
    let ev_view = ReportView {
        source: "ev",
        result_source: "ev",
        numa_nodes: 1,
        lanes: 1,
        all_pinned: false,
        shards: 1,
        placement: "unpinned",
        query_mode: "all-shards",
        achieved: 1e6,
        paced: Some(&pm_sus),
        lookup: None,
        apply: Some(LatencyPct {
            p50: 1.0,
            p99: 2.0,
            p999: 3.0,
        }),
        hwm_mib: Some(10.0),
        index_mib: 1.0,
        exact: "exactness ok",
    };
    let ev_sum = format_summary(&ev_view);
    let ev_res = format_result(&ev_view).context("missing event-only RESULT")?;
    ensure!(
        !ev_sum.contains("lookup_us")
            && ev_sum.contains("apply_us")
            && ev_res.contains("metric=mooncake_replay_apply_p99_us")
            && !ev_res.contains("lookup_p99_us"),
        "event-only output leaked lookup metric: {ev_sum} | {ev_res}"
    );
    let q_view = ReportView {
        paced: None,
        lookup: Some(LatencyPct {
            p50: 1.0,
            p99: 2.0,
            p999: 3.0,
        }),
        apply: None,
        ..ev_view
    };
    let q_sum = format_summary(&q_view);
    let q_res = format_result(&q_view).context("missing query-only RESULT")?;
    ensure!(
        q_sum.contains("lookup_us")
            && !q_sum.contains("apply_us")
            && q_res.contains("lookup_p99_us=")
            && !q_res.contains("apply_p99_us"),
        "query-only output leaked apply metric: {q_sum} | {q_res}"
    );
    let pm_frac = compute_paced_metrics(1, 4_000_000_000, 4_000_000_000, 4_000_000_000);
    ensure!(
        pm_frac.generator_valid && pm_frac.kept_up && pm_frac.sustained,
        "1-block 4s trial must sustain"
    );
    let frac_view = ReportView {
        achieved: 0.25,
        paced: Some(&pm_frac),
        ..ev_view
    };
    let frac_res = format_result(&frac_view).context("missing fractional-rate RESULT")?;
    ensure!(
        frac_res.contains("offered=0.25 achieved_block_ops_per_sec=0.25")
            && frac_res.contains("sustained=true"),
        "fractional-rate paced RESULT lost precision: {frac_res}"
    );
    let pm_tiny = compute_paced_metrics(1, 1_000_000_000_000, 1_000_000_000_000, 1_000_000_000_000);
    let tiny_view = ReportView {
        achieved: 0.00025,
        paced: Some(&pm_tiny),
        ..ev_view
    };
    let tiny_res = format_result(&tiny_view).context("missing sub-0.01 RESULT")?;
    ensure!(
        tiny_res.contains("offered=0.001 achieved_block_ops_per_sec=0.00025"),
        "sub-0.01 paced RESULT lost precision: {tiny_res}"
    );
    let uncapped_frac_view = ReportView {
        achieved: 0.25,
        paced: None,
        ..ev_view
    };
    let uncapped_frac_res =
        format_result(&uncapped_frac_view).context("missing uncapped fractional RESULT")?;
    ensure!(
        uncapped_frac_res
            .contains("metric=mooncake_replay_block_ops_per_sec value=0.25 unit=block_ops_per_sec"),
        "uncapped fractional RESULT lost precision: {uncapped_frac_res}"
    );
    ensure!(
        format_rate(0.0) == "0.00"
            && format_rate(-0.0) == "0.00"
            && format_rate(1e-15) == "1.000e-15",
        "unexpected boundary format_rate output"
    );
    ensure!(
        format_exactness_verdict(false, 1, 1024, 1025)
            == "exactness ok (live=1,lookups_sampled=1024/1025)"
            && format_exactness_verdict(true, 1, 1024, 1025)
                == "exactness ok (live=1,shard_local_lookups_sampled=1024/1025)"
            && format_exactness_verdict(false, 2, 1025, 1025)
                == "exactness ok (live=2,lookups=1025)"
            && format_exactness_verdict(true, 2, 1025, 1025)
                == "exactness ok (live=2,shard_local_lookups=1025)",
        "unexpected exactness verdict formatting"
    );
    let mut empty_scans = 0usize;
    let empty_bytes = index_memory_bytes(&[] as &[ChainIndexStats], |s| {
        empty_scans += 1;
        *s
    });
    ensure!(
        empty_scans == 0 && empty_bytes == 0,
        "empty index slice must perform 0 scans and sum to 0"
    );
    let mock_stats = [
        ChainIndexStats {
            arena_chunk_bytes: 100,
            slab_bytes: 23,
            ..ChainIndexStats::default()
        },
        ChainIndexStats {
            arena_chunk_bytes: 400,
            slab_bytes: 56,
            ..ChainIndexStats::default()
        },
    ];
    let mut mock_scans = 0usize;
    let mock_bytes = index_memory_bytes(&mock_stats, |s| {
        mock_scans += 1;
        *s
    });
    ensure!(
        mock_scans == mock_stats.len() && mock_bytes == 579,
        "index_memory_bytes must scan each index once and sum arena+slab \
         (scans={mock_scans}, bytes={mock_bytes})"
    );
    let real_idxs = [ShardedChainIndex::new(1, 8), ShardedChainIndex::new(2, 8)];
    let mut real_scans = 0usize;
    let real_bytes = index_memory_bytes(&real_idxs, |idx| {
        real_scans += 1;
        idx.stats()
    });
    let expected_bytes: usize = real_idxs
        .iter()
        .map(|idx| {
            let s = idx.stats();
            s.arena_chunk_bytes + s.slab_bytes
        })
        .sum();
    ensure!(
        real_scans == real_idxs.len() && real_bytes == expected_bytes && real_bytes > 0,
        "index_memory_bytes must scan each ShardedChainIndex once \
         (scans={real_scans}, bytes={real_bytes}, expected={expected_bytes})"
    );
    Ok(())
}
