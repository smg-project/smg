use std::{
    io::Write,
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use anyhow::{anyhow, bail, ensure, Context, Result};
use clap::Args;
use futures::{future::join_all, FutureExt, StreamExt};
use serde_json::{json, Value};

use crate::{
    engine::TimingModel,
    sse::{LineSplitter, SplitError, MAX_SSE_EVENT_BYTES},
};

type Instant = tokio::time::Instant;

const WORDS: [&str; 8] = [
    "time", "year", "people", "way", "day", "thing", "life", "world",
];

pub const DEFAULT_ANSWER_TOKENS: u32 = 8;
pub const DEFAULT_DECODE_TOKENS: u32 = 64;
pub const MIN_DECODE_TOKENS: u32 = 4;
pub const MAX_DECODE_BATCH: usize = 4096;
pub const DEFAULT_BATCHED_PREFILL_LENGTH: usize = 512;
pub const MIN_BATCHED_PREFILL_BATCH: usize = 2;
pub const MAX_BATCHED_PREFILL_BATCH: usize = 4096;
pub const BATCHED_PREFILL_REF_MIN_FRAC: f64 = 0.25;
pub const BATCHED_PREFILL_PASS_MIN_FRAC: f64 = 0.5;
pub const BATCHED_PREFILL_SPLIT_FRAC: f64 = 0.5;
// Far above f64 rounding, far below any timer's resolution.
const FLAT_REL: f64 = 1e-9;
const OPENER_MAX_LEN: usize = 1024;
const OPENER_LEAD_FRAC: f64 = 0.2;
const OPENER_LEAD_MIN_MS: f64 = 2.0;
const OPENER_LEAD_MAX_MS: f64 = 15.0;
const DECODE_PROMPT_WORDS: usize = 16;
const BURST_JOIN_WINDOW: Duration = Duration::from_millis(1);
const HIGH_TOKENS_PER_EVENT_NOTE_THRESHOLD: f64 = 1.1;

pub type DecodeBatches = Vec<usize>;
pub type BatchedPrefillBatches = Vec<usize>;

#[derive(Debug, Clone, Default)]
pub struct Measurements {
    pub prefill: Vec<(f64, f64)>,
    pub batched_prefill: Vec<(f64, f64)>,
    pub decode: Vec<(f64, f64)>,
    pub decode_batch: Vec<(usize, f64)>,
    pub kv_capacity_tokens: Option<u64>,
    pub prefill_answer_tokens: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecodeBurst {
    pub time_ms: f64,
    pub visible_events: u64,
}

#[derive(Debug, Clone)]
pub struct DecodeStreamSample {
    pub bursts: Vec<DecodeBurst>,
    pub completion_tokens: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BatchedPrefillSample {
    pub usage: Option<(u32, u32)>,
    pub started_ms: f64,
    pub first_ms: f64,
}

#[derive(Debug, Clone, Default)]
pub struct BatchedPrefillWave {
    pub opener_first_ms: f64,
    pub opener_finished_before_burst: bool,
    pub burst: Vec<BatchedPrefillSample>,
}

#[derive(Debug, Clone)]
pub struct FitOutput {
    pub json: Value,
    pub notes: Vec<String>,
    pub decode_failure: Option<String>,
    pub batched_prefill_failure: Option<String>,
}

#[derive(Args, Debug, Clone)]
pub struct CalibrateConfig {
    #[arg(long)]
    pub endpoint: String,
    #[arg(long, default_value = "mock-model")]
    pub model: String,
    #[arg(long, value_delimiter = ',', default_values_t = [128, 256, 512, 1024, 2048, 4096])]
    pub lengths: Vec<usize>,
    #[arg(long, default_value_t = 3)]
    pub repeats: usize,
    /// Output tokens requested per prefill sweep request (must be >= 1).
    #[arg(long, default_value_t = DEFAULT_ANSWER_TOKENS, value_parser = parse_answer_tokens)]
    pub answer_tokens: u32,
    /// Opt-in comma-separated concurrent batch sizes for the decode sweep (at least 2 distinct values in 1..=4096).
    #[arg(long, value_name = "B1,B2,...", value_parser = parse_decode_batches)]
    pub decode_batches: Option<DecodeBatches>,
    /// Output tokens requested per decode sweep request (must be >= 4; requires --decode-batches).
    #[arg(
        long,
        default_value_t = DEFAULT_DECODE_TOKENS,
        value_parser = parse_decode_tokens,
        requires = "decode_batches"
    )]
    pub decode_tokens: u32,
    /// Opt-in comma-separated concurrent burst sizes for the batched prefill sweep (at least 2 distinct values in 2..=4096).
    #[arg(long, value_name = "K1,K2,...", value_parser = parse_batched_prefill_batches)]
    pub batched_prefill_batches: Option<BatchedPrefillBatches>,
    /// Per-request prompt word length for batched prefill bursts (must be >= 1; requires --batched-prefill-batches).
    #[arg(
        long,
        default_value_t = DEFAULT_BATCHED_PREFILL_LENGTH,
        value_parser = parse_batched_prefill_length,
        requires = "batched_prefill_batches"
    )]
    pub batched_prefill_length: usize,
    #[arg(long)]
    pub kv_capacity_tokens: Option<u64>,
    #[arg(long, default_value_t = 120)]
    pub timeout_secs: u64,
    #[arg(long, value_parser = parse_json_object)]
    pub chat_template_kwargs: Option<Value>,
    #[arg(long)]
    pub seed: Option<u64>,
}

pub fn parse_answer_tokens(raw: &str) -> Result<u32, String> {
    match raw.trim().parse::<u32>() {
        Ok(0) => Err("answer-tokens must be at least 1, got 0".into()),
        Ok(v) => Ok(v),
        Err(_) => Err(format!(
            "answer-tokens must be a positive integer, got {raw}"
        )),
    }
}

pub fn parse_decode_batches(raw: &str) -> Result<DecodeBatches, String> {
    let out: Vec<usize> = raw
        .split(',')
        .map(|part| {
            part.trim().parse::<usize>().map_err(|_| {
                format!("decode-batches must be comma-separated positive integers, got {raw}")
            })
        })
        .collect::<Result<_, _>>()?;
    validate_decode_batches(&out).map_err(|e| e.to_string())?;
    Ok(out)
}

pub fn parse_decode_tokens(raw: &str) -> Result<u32, String> {
    match raw.trim().parse::<u32>() {
        Ok(v) if v >= MIN_DECODE_TOKENS => Ok(v),
        Ok(v) => Err(format!(
            "decode-tokens must be at least {MIN_DECODE_TOKENS}, got {v}"
        )),
        Err(_) => Err(format!(
            "decode-tokens must be an integer >= {MIN_DECODE_TOKENS}, got {raw}"
        )),
    }
}

fn validate_decode_batches(batches: &[usize]) -> Result<()> {
    ensure!(
        batches.len() >= 2,
        "decode-batches requires at least 2 distinct batch sizes, got {}",
        batches.len()
    );
    let mut seen = Vec::with_capacity(batches.len());
    for &b in batches {
        ensure!(b >= 1, "decode-batches entries must be at least 1, got 0");
        ensure!(
            b <= MAX_DECODE_BATCH,
            "decode-batches entries must be at most {MAX_DECODE_BATCH}, got {b}"
        );
        ensure!(
            !seen.contains(&b),
            "decode-batches contains duplicate batch size {b}"
        );
        seen.push(b);
    }
    Ok(())
}

pub fn parse_batched_prefill_batches(raw: &str) -> Result<BatchedPrefillBatches, String> {
    let out: Vec<usize> = raw
        .split(',')
        .map(|part| {
            part.trim().parse::<usize>().map_err(|_| {
                format!(
                    "batched-prefill-batches must be comma-separated integers >= {MIN_BATCHED_PREFILL_BATCH}, got {raw}"
                )
            })
        })
        .collect::<Result<_, _>>()?;
    validate_batched_prefill_batches(&out).map_err(|e| e.to_string())?;
    Ok(out)
}

pub fn parse_batched_prefill_length(raw: &str) -> Result<usize, String> {
    match raw.trim().parse::<usize>() {
        Ok(0) => Err("batched-prefill-length must be at least 1, got 0".into()),
        Ok(v) => Ok(v),
        Err(_) => Err(format!(
            "batched-prefill-length must be a positive integer, got {raw}"
        )),
    }
}

fn validate_batched_prefill_batches(batches: &[usize]) -> Result<()> {
    ensure!(
        batches.len() >= 2,
        "batched-prefill-batches requires at least 2 distinct burst sizes, got {}",
        batches.len()
    );
    let mut seen = Vec::with_capacity(batches.len());
    for &b in batches {
        ensure!(
            b >= MIN_BATCHED_PREFILL_BATCH,
            "batched-prefill-batches entries must be at least {MIN_BATCHED_PREFILL_BATCH}, got {b}"
        );
        ensure!(
            b <= MAX_BATCHED_PREFILL_BATCH,
            "batched-prefill-batches entries must be at most {MAX_BATCHED_PREFILL_BATCH}, got {b}"
        );
        ensure!(
            !seen.contains(&b),
            "batched-prefill-batches contains duplicate burst size {b}"
        );
        seen.push(b);
    }
    Ok(())
}

pub fn parse_json_object(raw: &str) -> Result<Value, String> {
    match serde_json::from_str::<Value>(raw) {
        Ok(v) if v.is_object() => Ok(v),
        Ok(_) => Err(format!("expected a JSON object, got {raw}")),
        Err(e) => Err(format!("not JSON: {e}")),
    }
}

pub fn median(values: &[f64]) -> Option<f64> {
    let mut xs: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    xs.sort_by(f64::total_cmp);
    let n = xs.len();
    (n > 0).then(|| 0.5 * (xs[(n - 1) / 2] + xs[n / 2]))
}

fn finite(pts: &[(f64, f64)]) -> Vec<(f64, f64)> {
    pts.iter()
        .copied()
        .filter(|p| p.0.is_finite() && p.1.is_finite())
        .collect()
}

/// Sort prefill points by token count and collapse repeated x via median.
pub fn fit_prefill_table(points: &[(f64, f64)]) -> Vec<[f64; 2]> {
    let mut pts: Vec<_> = finite(points)
        .into_iter()
        .filter_map(|(x, y)| (x >= 0.0).then_some((x + 0.0, y)))
        .collect();
    pts.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut out, mut i) = (Vec::new(), 0);
    while i < pts.len() {
        let (x0, start) = (pts[i].0, i);
        while i < pts.len() && (pts[i].0 - x0).abs() <= 1e-9 {
            i += 1;
        }
        let ys: Vec<f64> = pts[start..i].iter().map(|p| p.1).collect();
        if let Some(m) = median(&ys) {
            out.push([x0, m]);
        }
    }
    out
}

fn line_stats(pts: &[(f64, f64)]) -> (f64, f64, Option<f64>) {
    let n = pts.len() as f64;
    let mx = pts.iter().map(|p| p.0).sum::<f64>() / n;
    let my = pts.iter().map(|p| p.1).sum::<f64>() / n;
    let sxx: f64 = pts.iter().map(|p| (p.0 - mx).powi(2)).sum();
    let sxy: f64 = pts.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
    (mx, my, (sxx > 1e-12).then_some(sxy / sxx))
}

/// Least-squares line `[intercept, slope]` (slope >= 0); constant when x does not vary.
pub fn fit_line(points: &[(f64, f64)]) -> Option<([f64; 2], Option<String>)> {
    let pts = finite(points);
    if pts.is_empty() {
        return None;
    }
    let (mx, my, slope) = line_stats(&pts);
    let Some(raw) = slope else {
        let note = "batched prefill < 2 distinct totals: fitted constant".into();
        return Some(([my, 0.0], Some(note)));
    };
    let s = raw.max(0.0);
    Some(([my - s * mx, s], None))
}

fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let piv = (col..3).max_by(|&r1, &r2| a[r1][col].abs().total_cmp(&a[r2][col].abs()))?;
        if a[piv][col].abs() <= 1e-18 {
            return None;
        }
        a.swap(col, piv);
        b.swap(col, piv);
        for row in (col + 1)..3 {
            let f = a[row][col] / a[col][col];
            for k in col..3 {
                a[row][k] -= f * a[col][k];
            }
            b[row] -= f * b[col];
        }
    }
    let mut x = [0.0; 3];
    for row in (0..3).rev() {
        let rem: f64 = ((row + 1)..3).map(|k| a[row][k] * x[k]).sum();
        x[row] = (b[row] - rem) / a[row][row];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

/// Least-squares quadratic `[d, e, f]` over utilisation `u`; drops degree below 3 distinct `u`.
pub fn fit_poly2(points: &[(f64, f64)]) -> ([f64; 3], Option<String>) {
    let mut pts = finite(points);
    if pts.is_empty() {
        let msg = "no decode points: wrote default decode polynomial".into();
        return (TimingModel::POLY_DECODE, Some(msg));
    }
    pts.sort_by(|a, b| a.0.total_cmp(&b.0));
    let distinct = pts
        .windows(2)
        .filter(|w| (w[1].0 - w[0].0).abs() > 1e-9)
        .count()
        + 1;
    let (mx, my, slope) = line_stats(&pts);
    let linear = slope.map_or([my, 0.0, 0.0], |e| [my - e * mx, e, 0.0]);
    if distinct < 2 {
        let msg = format!("decode < 3 distinct utilisations ({distinct}): fitted degree 0");
        return ([my, 0.0, 0.0], Some(msg));
    }
    if distinct == 2 {
        let msg = "decode < 3 distinct utilisations (2): fitted degree 1".into();
        return (linear, Some(msg));
    }
    // Center t = u - mx so the 3x3 normal matrix stays conditioned at small u.
    let (mut a, mut b) = ([[0.0; 3]; 3], [0.0; 3]);
    for &(u, y) in &pts {
        let p = [1.0, u - mx, (u - mx).powi(2)];
        for r in 0..3 {
            b[r] += p[r] * y;
            for c in 0..3 {
                a[r][c] += p[r] * p[c];
            }
        }
    }
    match solve_3x3(a, b) {
        Some([c0, c1, c2]) => ([c0 - c1 * mx + c2 * mx * mx, c1 - 2.0 * c2 * mx, c2], None),
        None => (
            linear,
            Some("decode normal equations singular: fitted degree 1".into()),
        ),
    }
}

/// Sort decode points by batch size (>= 1) and collapse repeated batch sizes via median.
pub fn fit_decode_table(points: &[(usize, f64)]) -> Vec<(usize, f64)> {
    let mut pts: Vec<_> = points
        .iter()
        .copied()
        .filter(|&(b, y)| b >= 1 && y.is_finite() && y >= 0.0)
        .map(|(b, y)| (b, y + 0.0))
        .collect();
    pts.sort_by_key(|p| p.0);
    let (mut out, mut i) = (Vec::new(), 0);
    while i < pts.len() {
        let (b0, start) = (pts[i].0, i);
        while i < pts.len() && pts[i].0 == b0 {
            i += 1;
        }
        let ys: Vec<f64> = pts[start..i].iter().map(|p| p.1).collect();
        if let Some(m) = median(&ys) {
            out.push((b0, m));
        }
    }
    out
}

/// Per-token decode step (ms): window mean over timed bursts per stream, median across streams.
pub fn decode_step_ms(streams: &[DecodeStreamSample]) -> Result<f64, &'static str> {
    if streams.is_empty() {
        return Err("no streams");
    }
    let (mut w_start, mut w_end) = (f64::NEG_INFINITY, f64::INFINITY);
    for s in streams {
        if matches!(s.completion_tokens, Some(0 | 1)) {
            return Err("completion_tokens below 2");
        }
        if s.bursts.len() < 2 {
            return Err("fewer than 2 timed bursts");
        }
        if s.bursts
            .iter()
            .any(|b| !b.time_ms.is_finite() || b.visible_events == 0)
            || !s.bursts.windows(2).all(|w| w[1].time_ms >= w[0].time_ms)
        {
            return Err("invalid burst timestamps");
        }
        w_start = w_start.max(s.bursts.first().ok_or("fewer than 2 timed bursts")?.time_ms);
        w_end = w_end.min(s.bursts.last().ok_or("fewer than 2 timed bursts")?.time_ms);
    }
    if w_start >= w_end {
        return Err(if streams.len() == 1 {
            "zero-duration decode window"
        } else {
            "streams did not overlap during decode"
        });
    }
    let mut steps = Vec::with_capacity(streams.len());
    for s in streams {
        let total_events: u64 = s.bursts.iter().map(|b| b.visible_events).sum();
        let tokens_per_event = s
            .completion_tokens
            .map_or(1.0, |c| c as f64 / total_events as f64);
        let mut inside = s
            .bursts
            .iter()
            .filter(|b| b.time_ms >= w_start && b.time_ms <= w_end);
        let Some(first) = inside.next() else {
            return Err("fewer than 2 bursts inside overlap window");
        };
        let mut last_time = first.time_ms;
        let mut later_events = 0u64;
        let mut count = 1usize;
        for b in inside {
            last_time = b.time_ms;
            later_events += b.visible_events;
            count += 1;
        }
        if count < 2 {
            return Err("fewer than 2 bursts inside overlap window");
        }
        let span = last_time - first.time_ms;
        if span <= 0.0 {
            return Err("zero elapsed time inside overlap window");
        }
        steps.push(span / (later_events as f64 * tokens_per_event));
    }
    median(&steps).ok_or("no finite decode steps")
}

fn prefill_table_ttft(table: &[[f64; 2]], x: f64) -> Option<f64> {
    let first = *table.first()?;
    if x <= first[0] || table.len() == 1 {
        return Some(first[1]);
    }
    for w in table.windows(2) {
        let ([x0, y0], [x1, y1]) = (w[0], w[1]);
        if x <= x1 {
            return Some(y0 + (y1 - y0) * (x - x0) / (x1 - x0).max(f64::EPSILON));
        }
    }
    table.last().map(|p| p[1])
}

pub fn batched_prefill_ref_sample(
    wave: &BatchedPrefillWave,
    requested_len: usize,
) -> Result<(f64, f64, bool), String> {
    if wave.opener_finished_before_burst {
        return Err("reference did not finish launching before opener completed".into());
    }
    let [sample] = wave.burst.as_slice() else {
        return Err("reference wave must hold 1 stream".into());
    };
    if !wave.opener_first_ms.is_finite()
        || !sample.started_ms.is_finite()
        || !sample.first_ms.is_finite()
    {
        return Err("invalid reference timestamps".into());
    }
    if sample.started_ms >= wave.opener_first_ms {
        return Err("reference did not finish launching before opener completed".into());
    }
    let pass_ms = sample.first_ms - wave.opener_first_ms;
    if !(pass_ms.is_finite() && pass_ms > 0.0) {
        return Err("reference first token arrived at or before opener".into());
    }
    let (uncached, fallback) = resolve_uncached_tokens(sample.usage, requested_len);
    if uncached == 0 {
        return Err("reference request had zero uncached tokens".into());
    }
    Ok((f64::from(uncached), pass_ms, fallback))
}

pub fn batched_prefill_point(
    wave: &BatchedPrefillWave,
    requested_len: usize,
    ref_pass_ms: f64,
) -> Result<(f64, f64, bool), String> {
    if wave.opener_finished_before_burst {
        return Err("burst did not finish launching before opener completed".into());
    }
    if wave.burst.len() < MIN_BATCHED_PREFILL_BATCH {
        return Err(format!(
            "fewer than {MIN_BATCHED_PREFILL_BATCH} burst streams"
        ));
    }
    if !wave.opener_first_ms.is_finite() {
        return Err("invalid opener timestamp".into());
    }
    if !(ref_pass_ms.is_finite() && ref_pass_ms > 0.0) {
        return Err("invalid reference pass time".into());
    }
    let mut first_ms = Vec::with_capacity(wave.burst.len());
    let mut max_started = f64::NEG_INFINITY;
    let mut min_first = f64::INFINITY;
    let mut max_first = f64::NEG_INFINITY;
    let mut total_uncached = 0u64;
    let mut used_fallback = false;
    for s in &wave.burst {
        if !s.started_ms.is_finite() || !s.first_ms.is_finite() {
            return Err("invalid burst timestamps".into());
        }
        max_started = max_started.max(s.started_ms);
        min_first = min_first.min(s.first_ms);
        max_first = max_first.max(s.first_ms);
        first_ms.push(s.first_ms);
        let (uncached, fallback) = resolve_uncached_tokens(s.usage, requested_len);
        used_fallback |= fallback;
        if uncached == 0 {
            return Err("burst request had zero uncached tokens".into());
        }
        total_uncached = total_uncached.saturating_add(u64::from(uncached));
    }
    if max_started >= wave.opener_first_ms {
        return Err("burst did not finish launching before opener completed".into());
    }
    let min_pass = BATCHED_PREFILL_PASS_MIN_FRAC * ref_pass_ms;
    let earliest_after_opener = min_first - wave.opener_first_ms;
    if earliest_after_opener < min_pass {
        return Err(format!(
            "burst first token arrived {earliest_after_opener:.1}ms after opener (< {min_pass:.1}ms minimum; shared opener pass)"
        ));
    }
    let med_first = median(&first_ms).ok_or_else(|| "no finite burst timestamps".to_string())?;
    let pass_ms = med_first - wave.opener_first_ms;
    let spread_ms = max_first - min_first;
    let max_spread = BATCHED_PREFILL_SPLIT_FRAC * ref_pass_ms;
    if spread_ms > max_spread {
        return Err(format!(
            "first-token spread {spread_ms:.1}ms exceeds {max_spread:.1}ms (burst split across passes)"
        ));
    }
    Ok((total_uncached as f64, pass_ms, used_fallback))
}

fn opener_length_for(lengths: &[usize]) -> usize {
    lengths
        .iter()
        .copied()
        .filter(|&l| l <= OPENER_MAX_LEN)
        .max()
        .unwrap_or_else(|| lengths.iter().copied().min().unwrap_or(1))
}

pub fn fit_calibration(input: &Measurements) -> Result<FitOutput> {
    let table = fit_prefill_table(&input.prefill);
    ensure!(!table.is_empty(), "no prefill points measured");
    let mut notes = Vec::new();
    let decode_table = fit_decode_table(&input.decode_batch);
    let write_decode_table = decode_table.len() >= 2 && table.len() >= 2;
    let mut json = json!({
        "prefill_table_ms": table,
    });
    if write_decode_table {
        json["decode_table_vs_batch_ms"] = json!(decode_table);
    } else if !input.decode_batch.is_empty() {
        if decode_table.len() < 2 {
            notes.push(format!(
                "decode batch table < 2 distinct batch sizes ({}): omitted decode_table_vs_batch_ms",
                decode_table.len()
            ));
        } else {
            notes.push(
                "prefill < 2 distinct lengths: omitted decode_table_vs_batch_ms (loader requires at least 2 prefill points)".into(),
            );
        }
    }
    if !write_decode_table || !input.decode.is_empty() {
        let ([d, e, f], decode_note) = fit_poly2(&input.decode);
        notes.extend(decode_note);
        json["decode_fit_vs_utilisation_ms"] =
            json!({"d_ms": d, "e_ms_per_u": e, "f_ms_per_u2": f});
    }
    if table.len() == 1 {
        let a = table[0][1];
        json["prefill_fit_ms"] = json!({"a_ms": a, "b_ms_per_token": 0.0, "c_ms_per_token2": 0.0});
        notes.push("prefill < 2 distinct lengths: wrote constant prefill_fit_ms fallback".into());
    }
    if let Some(([b0, b1], note)) = fit_line(&input.batched_prefill) {
        json["prefill_pass_ms"] = json!({"intercept_ms": b0, "ms_per_token": b1});
        notes.extend(note);
    }
    if let Some(cap) = input.kv_capacity_tokens {
        json["kv_capacity_tokens"] = json!(cap);
    }
    if let Some(n) = input.prefill_answer_tokens {
        json["prefill_answer_tokens"] = json!(n);
    }
    Ok(FitOutput {
        json,
        notes,
        decode_failure: None,
        batched_prefill_failure: None,
    })
}

pub fn write_fit_output(out: &Path, fit: &FitOutput, log: &mut impl Write) -> Result<()> {
    if let Err(err) = crate::engine::Calibration::from_value(&fit.json) {
        bail!(
            "calibration rejected by loader ({err}); did not write {}",
            out.display()
        );
    }
    if let Some(dir) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    }
    let body = format!("{}\n", serde_json::to_string_pretty(&fit.json)?);
    std::fs::write(out, body).with_context(|| format!("write {}", out.display()))?;
    let _ = writeln!(log, "wrote {}", out.display());
    match (&fit.decode_failure, &fit.batched_prefill_failure) {
        (Some(dec), Some(batched)) => bail!(
            "{dec}; {batched}; {} holds no decode_table_vs_batch_ms or prefill_pass_ms",
            out.display()
        ),
        (Some(reason), None) => bail!(
            "{reason}; {} holds no decode_table_vs_batch_ms",
            out.display()
        ),
        (None, Some(reason)) => bail!("{reason}; {} holds no prefill_pass_ms", out.display()),
        (None, None) => Ok(()),
    }
}

pub fn resolve_uncached_tokens(usage: Option<(u32, u32)>, requested: usize) -> (u32, bool) {
    match usage {
        Some((p, c)) => (p.saturating_sub(c), false),
        None => (u32::try_from(requested).unwrap_or(u32::MAX), true),
    }
}

fn fresh_seed() -> u64 {
    static RUN_SEQ: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64;
    nanos
        ^ RUN_SEQ
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

fn splitmix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub fn unique_prompt(seed: u64, nonce: u64, word_count: usize) -> String {
    let mut x = nonce
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(seed ^ 0xD1B5_4A32_D192_ED03);
    let mut out = format!("c{:016x}", splitmix64(x));
    for _ in 1..word_count {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        out.push(' ');
        out.push_str(WORDS[(splitmix64(x) % WORDS.len() as u64) as usize]);
    }
    out
}

#[expect(
    clippy::disallowed_methods,
    reason = "installs TLS crypto provider first"
)]
fn http_client(timeout: Duration) -> Result<reqwest::Client> {
    crate::tls::install_crypto_provider();
    Ok(reqwest::Client::builder().timeout(timeout).build()?)
}

struct SseStream {
    lines: LineSplitter,
    event_data: String,
    first_token: Option<Instant>,
    bursts: Vec<(Instant, u64)>,
    finish_signal: Option<Instant>,
    saw_stop: bool,
    completion_tokens: Option<u64>,
    usage: Option<(u32, u32)>,
    saw_done: bool,
}

impl Default for SseStream {
    fn default() -> Self {
        Self {
            lines: LineSplitter::new(Some(MAX_SSE_EVENT_BYTES)),
            event_data: String::new(),
            first_token: None,
            bursts: Vec::new(),
            finish_signal: None,
            saw_stop: false,
            completion_tokens: None,
            usage: None,
            saw_done: false,
        }
    }
}

fn split_error(err: SplitError<anyhow::Error>) -> anyhow::Error {
    match err {
        SplitError::LineTooLong { limit } => anyhow!("SSE line exceeded {limit} bytes"),
        SplitError::Callback(err) => err,
    }
}

impl SseStream {
    #[cfg(test)]
    fn feed_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        let at = Instant::now();
        let visible = self.feed_bytes_at(bytes, at)?;
        if visible > 0 {
            self.bursts.push((at, visible));
        }
        Ok(())
    }

    fn feed_bytes_at(&mut self, bytes: &[u8], at: Instant) -> Result<u64> {
        let mut visible = 0u64;
        let mut lines = std::mem::take(&mut self.lines);
        let res = lines.try_feed(bytes, |raw| {
            visible += self.feed_line(&String::from_utf8_lossy(raw), at)?;
            Ok(())
        });
        self.lines = lines;
        res.map_err(split_error)?;
        Ok(visible)
    }

    fn feed_line(&mut self, line: &str, at: Instant) -> Result<u64> {
        if line.is_empty() {
            return self.flush(at);
        }
        if let Some(rest) = line.strip_prefix("data:") {
            let payload = rest.strip_prefix(' ').unwrap_or(rest);
            let add = payload.len() + usize::from(!self.event_data.is_empty());
            ensure!(
                self.event_data.len() + add <= MAX_SSE_EVENT_BYTES,
                "SSE event exceeded {MAX_SSE_EVENT_BYTES} bytes"
            );
            if !self.event_data.is_empty() {
                self.event_data.push('\n');
            }
            self.event_data.push_str(payload);
        }
        Ok(0)
    }

    fn flush(&mut self, at: Instant) -> Result<u64> {
        if self.event_data.is_empty() {
            return Ok(0);
        }
        let data = std::mem::take(&mut self.event_data);
        if data.trim() == "[DONE]" {
            self.saw_done = true;
            return Ok(0);
        }
        let v: Value = serde_json::from_str(&data).context("malformed SSE JSON")?;
        if let Some(err) = v.get("error").filter(|e| !e.is_null()) {
            bail!("stream error: {err}");
        }
        let choice = v.pointer("/choices/0");
        if let Some(reason) = choice
            .and_then(|c| c.get("finish_reason"))
            .and_then(Value::as_str)
        {
            ensure!(
                !matches!(reason, "error" | "abort"),
                "stream finished with {reason}"
            );
            if reason == "stop" {
                self.saw_stop = true;
            }
            self.finish_signal.get_or_insert(at);
        }
        let delta = choice.and_then(|c| c.get("delta"));
        let has_tok = ["content", "reasoning_content", "reasoning"]
            .into_iter()
            .filter_map(|k| delta?.get(k)?.as_str())
            .any(|s| !s.is_empty());
        if has_tok {
            self.first_token.get_or_insert(at);
        }
        if let Some(u) = v.get("usage").filter(|u| !u.is_null()) {
            if let Some(c) = u.get("completion_tokens").and_then(Value::as_u64) {
                self.completion_tokens = Some(c);
            }
            if let Some(prompt) = u
                .get("prompt_tokens")
                .and_then(Value::as_u64)
                .and_then(|n| u32::try_from(n).ok())
            {
                let cached = u
                    .pointer("/prompt_tokens_details/cached_tokens")
                    .or_else(|| u.get("cached_tokens"))
                    .and_then(Value::as_u64)
                    .map_or(0, |n| u32::try_from(n).unwrap_or(u32::MAX));
                self.usage = Some((prompt, cached));
            }
        }
        Ok(u64::from(has_tok))
    }

    fn close(&mut self) -> Result<()> {
        self.close_at(Instant::now())
    }

    fn close_at(&mut self, at: Instant) -> Result<()> {
        let mut visible = 0u64;
        let mut lines = std::mem::take(&mut self.lines);
        let res = lines.finish(|raw| {
            visible += self.feed_line(&String::from_utf8_lossy(raw), at)?;
            Ok(())
        });
        self.lines = lines;
        res.map_err(split_error)?;
        visible += self.flush(at)?;
        if visible > 0 {
            self.bursts.push((at, visible));
        }
        ensure!(self.saw_done, "SSE stream truncated before [DONE]");
        Ok(())
    }

    fn finish(self, started: Instant) -> Result<(Option<(u32, u32)>, f64)> {
        let sample = self.finish_at(started, started)?;
        Ok((sample.usage, sample.first_ms))
    }

    fn finish_at(mut self, started: Instant, origin: Instant) -> Result<BatchedPrefillSample> {
        self.close()?;
        let first = match (self.first_token, self.completion_tokens) {
            (Some(t), _) => t,
            (None, Some(1)) => self
                .finish_signal
                .ok_or_else(|| anyhow!("stream produced no tokens"))?,
            (None, Some(n)) if n > 1 => bail!(
                "no visible token in {n} completion tokens, so the first token cannot be timed; rerun with --answer-tokens 1"
            ),
            _ => bail!("stream produced no tokens"),
        };
        Ok(BatchedPrefillSample {
            usage: self.usage,
            started_ms: started.saturating_duration_since(origin).as_secs_f64() * 1000.0,
            first_ms: first.saturating_duration_since(origin).as_secs_f64() * 1000.0,
        })
    }

    fn finish_decode(mut self, origin: Instant) -> Result<DecodeStreamSample> {
        self.close()?;
        if self.bursts.is_empty() {
            match self.completion_tokens {
                Some(n) if n > 1 => bail!(
                    "no visible token in {n} completion tokens, so decode steps cannot be timed"
                ),
                Some(1) => {
                    return Ok(DecodeStreamSample {
                        bursts: Vec::new(),
                        completion_tokens: Some(1),
                    });
                }
                c @ (None | Some(0)) if self.saw_stop => {
                    return Ok(DecodeStreamSample {
                        bursts: Vec::new(),
                        completion_tokens: c,
                    });
                }
                _ => bail!("stream produced no tokens"),
            }
        }
        let bursts = self
            .bursts
            .into_iter()
            .map(|(t, visible_events)| DecodeBurst {
                time_ms: t.saturating_duration_since(origin).as_secs_f64() * 1000.0,
                visible_events,
            })
            .collect();
        Ok(DecodeStreamSample {
            bursts,
            completion_tokens: self.completion_tokens,
        })
    }
}

async fn read_error_snippet(resp: reqwest::Response) -> String {
    const LIMIT: usize = 512;
    let mut stream = resp.bytes_stream();
    let mut buf = Vec::new();
    while let Some(chunk) = stream.next().await {
        match chunk {
            Ok(bytes) => {
                let take = bytes.len().min(LIMIT - buf.len());
                buf.extend_from_slice(&bytes[..take]);
                if buf.len() >= LIMIT {
                    break;
                }
            }
            Err(e) => {
                let prefix = String::from_utf8_lossy(&buf);
                return format!("{} (body read error: {e})", prefix.trim());
            }
        }
    }
    String::from_utf8_lossy(&buf).trim().to_string()
}

async fn send_sse_request(
    client: &reqwest::Client,
    url: &str,
    body: &Value,
) -> Result<(Instant, reqwest::Response)> {
    let started = Instant::now();
    let resp = client.post(url).json(body).send().await.context("send")?;
    let status = resp.status();
    if !status.is_success() {
        let snippet = read_error_snippet(resp).await;
        bail!("HTTP {}: {snippet}", status.as_u16());
    }
    Ok((started, resp))
}

async fn read_prefill_sse<S, B, E>(stream: S) -> Result<SseStream>
where
    S: futures::Stream<Item = std::result::Result<B, E>>,
    B: AsRef<[u8]>,
    E: std::error::Error + Send + Sync + 'static,
{
    tokio::pin!(stream);
    let mut sse = SseStream::default();
    while let Some(chunk) = stream.next().await {
        let at = Instant::now();
        sse.feed_bytes_at(chunk.context("read stream")?.as_ref(), at)?;
    }
    Ok(sse)
}

async fn read_decode_sse<S, B, E>(stream: S) -> Result<SseStream>
where
    S: futures::Stream<Item = std::result::Result<B, E>>,
    B: AsRef<[u8]>,
    E: std::error::Error + Send + Sync + 'static,
{
    read_decode_sse_with_window(stream, BURST_JOIN_WINDOW).await
}

async fn read_decode_sse_with_window<S, B, E>(stream: S, join_window: Duration) -> Result<SseStream>
where
    S: futures::Stream<Item = std::result::Result<B, E>>,
    B: AsRef<[u8]>,
    E: std::error::Error + Send + Sync + 'static,
{
    let stream = stream.fuse();
    tokio::pin!(stream);
    let mut sse = SseStream::default();
    while let Some(first) = stream.next().await {
        let at = Instant::now();
        let mut visible = sse.feed_bytes_at(first.context("read stream")?.as_ref(), at)?;
        if visible == 0 {
            continue;
        }
        let mut eof = false;
        loop {
            let next_item = match stream.next().now_or_never() {
                Some(item) => Some(item),
                None => {
                    tokio::task::yield_now().await;
                    if at.elapsed() >= join_window {
                        break;
                    }
                    stream.next().now_or_never()
                }
            };
            match next_item {
                Some(Some(chunk)) => {
                    visible += sse.feed_bytes_at(chunk.context("read stream")?.as_ref(), at)?;
                }
                Some(None) => {
                    eof = true;
                    break;
                }
                None => break,
            }
        }
        sse.bursts.push((at, visible));
        if eof {
            break;
        }
    }
    Ok(sse)
}

async fn stream_prefill(
    client: &reqwest::Client,
    url: &str,
    body: &Value,
    timeout: Duration,
) -> Result<(Option<(u32, u32)>, f64)> {
    tokio::time::timeout(timeout, async {
        let (started, resp) = send_sse_request(client, url, body).await?;
        read_prefill_sse(resp.bytes_stream()).await?.finish(started)
    })
    .await
    .map_err(|_| anyhow!("request timed out after {}s", timeout.as_secs()))?
}

async fn stream_prefill_at(
    client: &reqwest::Client,
    url: &str,
    body: &Value,
    timeout: Duration,
    origin: Instant,
) -> Result<BatchedPrefillSample> {
    tokio::time::timeout(timeout, async {
        let (started, resp) = send_sse_request(client, url, body).await?;
        read_prefill_sse(resp.bytes_stream())
            .await?
            .finish_at(started, origin)
    })
    .await
    .map_err(|_| anyhow!("request timed out after {}s", timeout.as_secs()))?
}

async fn opener_before<O>(
    opener: impl std::future::Future<Output = O>,
    lead: impl std::future::Future<Output = ()>,
) -> Option<O> {
    tokio::select! {
        biased;
        res = opener => Some(res),
        () = lead => None,
    }
}

async fn stream_batched_prefill_wave(
    client: &reqwest::Client,
    url: &str,
    opener: &Value,
    burst: &[Value],
    lead: Duration,
    timeout: Duration,
) -> Result<BatchedPrefillWave> {
    let origin = Instant::now();
    let deadline = origin + timeout;
    let opener_fut = async {
        let resp = tokio::time::timeout_at(deadline, client.post(url).json(opener).send())
            .await
            .map_err(|_| anyhow!("request timed out after {}s", timeout.as_secs()))?
            .context("send")?;
        if !resp.status().is_success() {
            return Ok::<_, anyhow::Error>(Err(resp));
        }
        let sample = tokio::time::timeout_at(deadline, read_prefill_sse(resp.bytes_stream()))
            .await
            .map_err(|_| anyhow!("request timed out after {}s", timeout.as_secs()))??
            .finish_at(origin, origin)?;
        Ok(Ok(sample))
    };
    tokio::pin!(opener_fut);
    if !lead.is_zero() {
        if let Some(outcome) = opener_before(&mut opener_fut, tokio::time::sleep(lead)).await {
            return match outcome? {
                Err(resp) => {
                    let status = resp.status().as_u16();
                    let snippet = tokio::time::timeout_at(deadline, read_error_snippet(resp))
                        .await
                        .unwrap_or_default();
                    bail!("HTTP {status}: {snippet}");
                }
                Ok(sample) => Ok(BatchedPrefillWave {
                    opener_first_ms: sample.first_ms,
                    opener_finished_before_burst: true,
                    burst: Vec::new(),
                }),
            };
        }
    }
    let burst_fut = join_all(
        burst
            .iter()
            .map(|body| stream_prefill_at(client, url, body, timeout, origin)),
    );
    let (opener_res, burst_res) = tokio::join!(opener_fut, burst_fut);
    let opener_sample = match opener_res? {
        Ok(sample) => sample,
        Err(resp) => {
            let status = resp.status().as_u16();
            let snippet = tokio::time::timeout_at(deadline, read_error_snippet(resp))
                .await
                .unwrap_or_default();
            bail!("HTTP {status}: {snippet}");
        }
    };
    let burst_samples = burst_res.into_iter().collect::<Result<Vec<_>>>()?;
    Ok(BatchedPrefillWave {
        opener_first_ms: opener_sample.first_ms,
        opener_finished_before_burst: false,
        burst: burst_samples,
    })
}

async fn stream_decode(
    client: &reqwest::Client,
    url: &str,
    body: &Value,
    timeout: Duration,
    origin: Instant,
) -> Result<DecodeStreamSample> {
    tokio::time::timeout(timeout, async {
        let (_, resp) = send_sse_request(client, url, body).await?;
        read_decode_sse(resp.bytes_stream())
            .await?
            .finish_decode(origin)
    })
    .await
    .map_err(|_| anyhow!("request timed out after {}s", timeout.as_secs()))?
}

fn high_tokens_per_event_ratio(samples: &[DecodeStreamSample]) -> Option<f64> {
    samples.iter().find_map(|s| {
        let tokens = s.completion_tokens?;
        let events: u64 = s.bursts.iter().map(|b| b.visible_events).sum();
        if events == 0 {
            return None;
        }
        let ratio = tokens as f64 / events as f64;
        (ratio > HIGH_TOKENS_PER_EVENT_NOTE_THRESHOLD).then_some(ratio)
    })
}

fn chat_body(cfg: &CalibrateConfig, prompt: String, max_tokens: u32) -> Value {
    let mut body = json!({
        "model": cfg.model, "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens, "temperature": 0, "stream": true,
        "stream_options": {"include_usage": true},
    });
    if let Some(kwargs) = &cfg.chat_template_kwargs {
        body["chat_template_kwargs"] = kwargs.clone();
    }
    body
}

pub async fn run(cfg: &CalibrateConfig, log: &mut impl Write) -> Result<FitOutput> {
    let valid = !cfg.lengths.is_empty()
        && !cfg.lengths.contains(&0)
        && cfg.repeats > 0
        && cfg.answer_tokens > 0
        && cfg.decode_tokens >= MIN_DECODE_TOKENS
        && cfg.batched_prefill_length >= 1
        && cfg.kv_capacity_tokens != Some(0);
    ensure!(
        valid,
        "positive lengths, repeats, answer_tokens, batched_prefill_length, kv_capacity_tokens, and decode_tokens >= {MIN_DECODE_TOKENS}"
    );
    let distinct_lengths = || {
        let mut unique = cfg.lengths.clone();
        unique.sort_unstable();
        unique.dedup();
        unique.len()
    };
    if let Some(batches) = &cfg.decode_batches {
        validate_decode_batches(batches)?;
        let n = distinct_lengths();
        ensure!(
            n >= 2,
            "decode-batches requires at least 2 distinct lengths for prefill_table_ms, got {n}"
        );
    }
    if let Some(batches) = &cfg.batched_prefill_batches {
        validate_batched_prefill_batches(batches)?;
        let n = distinct_lengths();
        ensure!(
            n >= 2,
            "batched-prefill-batches requires at least 2 distinct lengths for prefill_table_ms, got {n}"
        );
    }
    let seed = cfg.seed.unwrap_or_else(fresh_seed);
    let _ = writeln!(log, "seed={seed}");
    let timeout = Duration::from_secs(cfg.timeout_secs.max(1));
    let client = http_client(timeout)?;
    let url = format!("{}/v1/chat/completions", cfg.endpoint.trim_end_matches('/'));
    run_with_sweeps(
        cfg,
        seed,
        log,
        |body| {
            let (client, url) = (&client, &url);
            async move { stream_prefill(client, url, &body, timeout).await }
        },
        |bodies| {
            let (client, url) = (&client, &url);
            async move {
                let origin = Instant::now();
                let results = join_all(
                    bodies
                        .iter()
                        .map(|body| stream_decode(client, url, body, timeout, origin)),
                )
                .await;
                results.into_iter().collect::<Result<Vec<_>>>()
            }
        },
        |opener, burst, lead| {
            let (client, url) = (&client, &url);
            async move {
                stream_batched_prefill_wave(client, url, &opener, &burst, lead, timeout).await
            }
        },
    )
    .await
}

/// Runs the sweep loops for a config already validated by [`run`].
#[cfg(test)]
async fn run_with<P, PFut, D, DFut>(
    cfg: &CalibrateConfig,
    seed: u64,
    log: &mut impl Write,
    prefill_req: P,
    decode_wave: D,
) -> Result<FitOutput>
where
    P: FnMut(Value) -> PFut,
    PFut: std::future::Future<Output = Result<(Option<(u32, u32)>, f64)>>,
    D: FnMut(Vec<Value>) -> DFut,
    DFut: std::future::Future<Output = Result<Vec<DecodeStreamSample>>>,
{
    run_with_sweeps(
        cfg,
        seed,
        log,
        prefill_req,
        decode_wave,
        |_opener, _burst, _lead| async { bail!("no batched prefill driver") },
    )
    .await
}

async fn run_with_sweeps<P, PFut, D, DFut, B, BFut>(
    cfg: &CalibrateConfig,
    seed: u64,
    log: &mut impl Write,
    mut prefill_req: P,
    mut decode_wave: D,
    mut batched_prefill_wave: B,
) -> Result<FitOutput>
where
    P: FnMut(Value) -> PFut,
    PFut: std::future::Future<Output = Result<(Option<(u32, u32)>, f64)>>,
    D: FnMut(Vec<Value>) -> DFut,
    DFut: std::future::Future<Output = Result<Vec<DecodeStreamSample>>>,
    B: FnMut(Value, Vec<Value>, Duration) -> BFut,
    BFut: std::future::Future<Output = Result<BatchedPrefillWave>>,
{
    let (mut prefill, mut nonce, mut warned) = (Vec::new(), 0u64, false);
    for &len in &cfg.lengths {
        let (mut xs, mut ys) = (Vec::new(), Vec::new());
        for _ in 0..cfg.repeats {
            nonce += 1;
            let body = chat_body(cfg, unique_prompt(seed, nonce, len), cfg.answer_tokens);
            let (usage, ms) = prefill_req(body)
                .await
                .with_context(|| format!("prefill len={len}"))?;
            let (u, fallback) = resolve_uncached_tokens(usage, len);
            if fallback && !warned {
                warned = true;
                let _ = writeln!(log, "note: endpoint returned no usage in stream; falling back to requested prompt lengths");
            }
            xs.push(f64::from(u));
            ys.push(ms);
        }
        let (x, y) = (
            median(&xs).context("no prefill")?,
            median(&ys).context("no prefill")?,
        );
        prefill.push((x, y));
        let _ = writeln!(
            log,
            "prefill len={len} uncached={x:.0} ttft_ms={y:.2} repeats={}",
            cfg.repeats
        );
    }
    let mut decode_batch = Vec::new();
    let mut decode_failure = None;
    if let Some(batches) = &cfg.decode_batches {
        let prefill_points = fit_prefill_table(&prefill).len();
        if prefill_points < 2 {
            let reason = format!(
                "prefill sweep measured fewer than 2 distinct uncached lengths ({prefill_points})"
            );
            let _ = writeln!(
                log,
                "note: {reason}: skipped decode sweep (loader requires at least 2 prefill points for decode_table_vs_batch_ms)"
            );
            decode_failure = Some(reason);
        } else {
            let mut warned_decode_usage = false;
            let mut warned_high_ratio = false;
            let mut skip_reasons = Vec::new();
            for &batch in batches {
                let mut ys = Vec::new();
                let mut batch_err = None;
                let mut last_skip = None;
                for _ in 0..cfg.repeats {
                    let bodies: Vec<Value> = (0..batch)
                        .map(|_| {
                            nonce += 1;
                            chat_body(
                                cfg,
                                unique_prompt(seed, nonce, DECODE_PROMPT_WORDS),
                                cfg.decode_tokens,
                            )
                        })
                        .collect();
                    let samples: Vec<_> = match decode_wave(bodies).await {
                        Ok(samples) => samples,
                        Err(err) => {
                            batch_err = Some(err);
                            break;
                        }
                    };
                    match decode_step_ms(&samples) {
                        Ok(ms) => {
                            if !warned_decode_usage
                                && samples.iter().any(|s| s.completion_tokens.is_none())
                            {
                                warned_decode_usage = true;
                                let _ = writeln!(
                                    log,
                                    "note: endpoint returned no completion_tokens in decode stream; assuming one token per visible event"
                                );
                            }
                            if !warned_high_ratio {
                                if let Some(ratio) = high_tokens_per_event_ratio(&samples) {
                                    warned_high_ratio = true;
                                    let _ = writeln!(
                                        log,
                                        "note: decode batch={batch} saw {ratio:.2} completion tokens per visible event (> {HIGH_TOKENS_PER_EVENT_NOTE_THRESHOLD}); step time assumes tokens are spread evenly over visible events, so unevenly distributed hidden tokens can bias it either way (for example, a hidden reasoning prefix reads low)"
                                    );
                                }
                            }
                            ys.push(ms);
                        }
                        Err(reason) => last_skip = Some(reason),
                    }
                }
                if let Some(err) = batch_err {
                    let _ = writeln!(log, "note: decode batch={batch} skipped: {err:#}");
                    skip_reasons.push(format!("batch={batch}: {err:#}"));
                } else if let Some(ms) = median(&ys) {
                    decode_batch.push((batch, ms));
                    let _ = writeln!(
                        log,
                        "decode batch={batch} step_ms={ms:.2} repeats={}/{}",
                        ys.len(),
                        cfg.repeats
                    );
                    if ys.len() < cfg.repeats {
                        let why = last_skip.unwrap_or("invalid decode repeat");
                        let _ = writeln!(
                            log,
                            "note: decode batch={batch} succeeded in only {}/{} repeats ({why})",
                            ys.len(),
                            cfg.repeats
                        );
                    }
                } else {
                    let why = last_skip.unwrap_or("no valid decode repeats");
                    let _ = writeln!(
                        log,
                        "note: decode batch={batch} skipped: {why} (0/{} repeats valid)",
                        cfg.repeats
                    );
                    skip_reasons.push(format!("batch={batch}: {why}"));
                }
            }
            if decode_batch.len() < 2 {
                if decode_batch.is_empty() {
                    let _ = writeln!(
                        log,
                        "note: decode sweep kept 0 of {} batch sizes (< 2 required): omitted decode_table_vs_batch_ms",
                        batches.len()
                    );
                }
                decode_failure = Some(format!(
                    "decode sweep kept {} of {} batch sizes (< 2 required): {}",
                    decode_batch.len(),
                    batches.len(),
                    skip_reasons.join("; ")
                ));
            } else {
                let candidate = fit_decode_table(&decode_batch);
                let probe = json!({
                    "prefill_table_ms": [[0.0, 0.0], [1.0, 0.0]],
                    "decode_table_vs_batch_ms": candidate,
                });
                if let Err(err) = crate::engine::Calibration::from_value(&probe) {
                    decode_batch.clear();
                    let _ = writeln!(
                        log,
                        "note: fitted decode_table_vs_batch_ms rejected by loader ({err}): omitted decode_table_vs_batch_ms"
                    );
                    decode_failure = Some(format!(
                        "fitted decode_table_vs_batch_ms rejected by loader: {err}"
                    ));
                }
            }
        }
    }
    let mut batched_prefill = Vec::new();
    let mut batched_prefill_failure = None;
    if let Some(batches) = &cfg.batched_prefill_batches {
        let prefill_table = fit_prefill_table(&prefill);
        let prefill_points = prefill_table.len();
        if prefill_points < 2 {
            let reason = format!(
                "prefill sweep measured fewer than 2 distinct uncached lengths ({prefill_points})"
            );
            let _ = writeln!(
                log,
                "note: {reason}: skipped batched prefill sweep (loader requires at least 2 prefill points for prefill_pass_ms)"
            );
            batched_prefill_failure = Some(reason);
        } else {
            let opener_len = opener_length_for(&cfg.lengths);
            let opener_ms = cfg
                .lengths
                .iter()
                .zip(prefill.iter())
                .find_map(|(&l, &(_, ms))| (l == opener_len).then_some(ms))
                .unwrap_or(20.0);
            let lead = Duration::from_secs_f64(
                (opener_ms * OPENER_LEAD_FRAC).clamp(OPENER_LEAD_MIN_MS, OPENER_LEAD_MAX_MS)
                    / 1000.0,
            );
            let (mut ref_xs, mut ref_ys) = (Vec::new(), Vec::new());
            let mut ref_err = None;
            let mut ref_last_skip = None;
            for _ in 0..cfg.repeats {
                nonce += 1;
                let opener = chat_body(cfg, unique_prompt(seed, nonce, opener_len), 1);
                nonce += 1;
                let single = vec![chat_body(
                    cfg,
                    unique_prompt(seed, nonce, cfg.batched_prefill_length),
                    cfg.answer_tokens,
                )];
                let wave = match batched_prefill_wave(opener, single, lead).await {
                    Ok(wave) => wave,
                    Err(err) => {
                        ref_err = Some(err);
                        break;
                    }
                };
                match batched_prefill_ref_sample(&wave, cfg.batched_prefill_length) {
                    Ok((tokens, ms, fallback)) => {
                        if fallback && !warned {
                            warned = true;
                            let _ = writeln!(log, "note: endpoint returned no usage in stream; falling back to requested prompt lengths");
                        }
                        ref_xs.push(tokens);
                        ref_ys.push(ms);
                    }
                    Err(reason) => ref_last_skip = Some(reason),
                }
            }
            let ref_result: Result<f64, String> = if let Some(err) = ref_err {
                Err(format!("batched prefill reference failed: {err:#}"))
            } else if ref_ys.len() * 2 <= cfg.repeats {
                let why = ref_last_skip
                    .as_deref()
                    .unwrap_or("no valid reference repeats");
                let hint = if why.contains("launching before opener") {
                    if opener_len < OPENER_MAX_LEN {
                        format!(
                            "; opener is too short, include a longer --lengths entry up to {OPENER_MAX_LEN}"
                        )
                    } else {
                        format!(
                            "; opener is already at {opener_len} words: check for a client launch stall or an engine answering much faster than in the prefill sweep"
                        )
                    }
                } else if why.contains("at or before opener") {
                    "; opener did not hold the reference into its own pass (opener too short or longer than the engine's per-pass budget, or a router is in between)".to_string()
                } else {
                    String::new()
                };
                Err(format!(
                    "batched prefill reference failed: {why} ({}/{} repeats valid){hint}",
                    ref_ys.len(),
                    cfg.repeats
                ))
            } else if let (Some(ref_tokens), Some(ref_pass_ms)) = (median(&ref_xs), median(&ref_ys))
            {
                let t1 = prefill_table_ttft(&prefill_table, ref_tokens).unwrap_or(0.0);
                let min_ref = BATCHED_PREFILL_REF_MIN_FRAC * t1;
                if ref_pass_ms < min_ref {
                    let lo = prefill_table.first().map_or(0.0, |p| p[0]);
                    let hint = if ref_tokens < lo {
                        "put --batched-prefill-length inside the range of --lengths or raise it"
                    } else {
                        "opener did not hold the reference into its own pass, or the pass is short next to per-request overhead (raise --batched-prefill-length)"
                    };
                    Err(format!(
                        "batched prefill reference pass {ref_pass_ms:.2}ms is below {min_ref:.2}ms ({BATCHED_PREFILL_REF_MIN_FRAC} * single-request {t1:.2}ms); {hint}"
                    ))
                } else {
                    let _ = writeln!(
                        log,
                        "batched_prefill ref total_uncached={ref_tokens:.0} pass_ms={ref_pass_ms:.2} t1_ms={t1:.2} repeats={}/{}",
                        ref_ys.len(),
                        cfg.repeats
                    );
                    Ok(ref_pass_ms)
                }
            } else {
                Err("batched prefill reference produced no finite pass time".into())
            };
            match ref_result {
                Err(reason) => {
                    let _ = writeln!(log, "note: {reason}: omitted prefill_pass_ms");
                    batched_prefill_failure = Some(reason);
                }
                Ok(ref_pass_ms) => {
                    let mut skip_reasons = Vec::new();
                    for &batch in batches {
                        let (mut xs, mut ys) = (Vec::new(), Vec::new());
                        let mut batch_err = None;
                        let mut last_skip = None;
                        for _ in 0..cfg.repeats {
                            nonce += 1;
                            let opener = chat_body(cfg, unique_prompt(seed, nonce, opener_len), 1);
                            let burst: Vec<Value> = (0..batch)
                                .map(|_| {
                                    nonce += 1;
                                    chat_body(
                                        cfg,
                                        unique_prompt(seed, nonce, cfg.batched_prefill_length),
                                        cfg.answer_tokens,
                                    )
                                })
                                .collect();
                            let wave = match batched_prefill_wave(opener, burst, lead).await {
                                Ok(wave) => wave,
                                Err(err) => {
                                    batch_err = Some(err);
                                    break;
                                }
                            };
                            match batched_prefill_point(
                                &wave,
                                cfg.batched_prefill_length,
                                ref_pass_ms,
                            ) {
                                Ok((total, ms, fallback)) => {
                                    if fallback && !warned {
                                        warned = true;
                                        let _ = writeln!(log, "note: endpoint returned no usage in stream; falling back to requested prompt lengths");
                                    }
                                    xs.push(total);
                                    ys.push(ms);
                                }
                                Err(reason) => last_skip = Some(reason),
                            }
                        }
                        if let Some(err) = batch_err {
                            let _ = writeln!(
                                log,
                                "note: batched_prefill batch={batch} skipped: {err:#}"
                            );
                            skip_reasons.push(format!("batch={batch}: {err:#}"));
                        } else if ys.len() * 2 > cfg.repeats {
                            if let (Some(x), Some(y)) = (median(&xs), median(&ys)) {
                                batched_prefill.push((x, y));
                                let _ = writeln!(
                                    log,
                                    "batched_prefill batch={batch} total_uncached={x:.0} pass_ms={y:.2} repeats={}/{}",
                                    ys.len(),
                                    cfg.repeats
                                );
                                if ys.len() < cfg.repeats {
                                    let why =
                                        last_skip.as_deref().unwrap_or("invalid batched repeat");
                                    let _ = writeln!(
                                        log,
                                        "note: batched_prefill batch={batch} succeeded in only {}/{} repeats ({why})",
                                        ys.len(),
                                        cfg.repeats
                                    );
                                }
                            }
                        } else {
                            let why = last_skip.as_deref().unwrap_or("no valid batched repeats");
                            let _ = writeln!(
                                log,
                                "note: batched_prefill batch={batch} skipped: {why} ({}/{} repeats valid)",
                                ys.len(),
                                cfg.repeats
                            );
                            skip_reasons.push(format!("batch={batch}: {why}"));
                        }
                    }
                    let distinct_totals = {
                        let mut sorted: Vec<f64> = batched_prefill.iter().map(|p| p.0).collect();
                        sorted.sort_by(f64::total_cmp);
                        if sorted.is_empty() {
                            0
                        } else {
                            sorted
                                .windows(2)
                                .filter(|w| (w[1] - w[0]).abs() > 1e-9)
                                .count()
                                + 1
                        }
                    };
                    if distinct_totals < 2 {
                        let kept = batched_prefill.len();
                        batched_prefill.clear();
                        let _ = writeln!(
                            log,
                            "note: batched prefill sweep kept {kept} of {} burst sizes ({distinct_totals} distinct totals, < 2 required): omitted prefill_pass_ms",
                            batches.len()
                        );
                        let detail = if skip_reasons.is_empty() {
                            format!("{distinct_totals} distinct total token counts")
                        } else {
                            skip_reasons.join("; ")
                        };
                        batched_prefill_failure = Some(format!(
                            "batched prefill sweep kept {kept} of {} burst sizes (< 2 distinct totals required): {detail}",
                            batches.len()
                        ));
                    } else if let Some((raw_slope, drop_ms, span_x, mean_y)) = {
                        let pts = finite(&batched_prefill);
                        let (_, mean_y, raw_slope) = line_stats(&pts);
                        let (min_x, max_x) = pts
                            .iter()
                            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| {
                                (lo.min(p.0), hi.max(p.0))
                            });
                        let span_x = max_x - min_x;
                        raw_slope.and_then(|s| {
                            let drop_ms = -s * span_x;
                            (drop_ms > FLAT_REL * mean_y).then_some((s, drop_ms, span_x, mean_y))
                        })
                    } {
                        batched_prefill.clear();
                        let reason = format!(
                            "batched prefill sweep fell by {drop_ms:.3e} ms over {span_x:.1} tokens (raw slope {raw_slope:.3e} ms/token, exceeding {FLAT_REL:.0e} * mean {mean_y:.2} ms); rerun with more --repeats or burst sizes further apart"
                        );
                        let _ = writeln!(log, "note: {reason}: omitted prefill_pass_ms");
                        batched_prefill_failure = Some(reason);
                    } else if let Some(([b0, b1], _)) = fit_line(&batched_prefill) {
                        let probe = json!({
                            "prefill": [0.0, 0.0, 0.0],
                            "decode": [0.0, 0.0, 0.0],
                            "prefill_pass_ms": {"intercept_ms": b0, "ms_per_token": b1},
                        });
                        if let Err(err) = crate::engine::Calibration::from_value(&probe) {
                            batched_prefill.clear();
                            let _ = writeln!(
                                log,
                                "note: fitted prefill_pass_ms rejected by loader ({err}): omitted prefill_pass_ms"
                            );
                            batched_prefill_failure =
                                Some(format!("fitted prefill_pass_ms rejected by loader: {err}"));
                        }
                    }
                }
            }
        }
    }
    let mut fit = fit_calibration(&Measurements {
        prefill,
        batched_prefill,
        decode_batch,
        kv_capacity_tokens: cfg.kv_capacity_tokens,
        prefill_answer_tokens: Some(cfg.answer_tokens),
        ..Default::default()
    })?;
    fit.decode_failure = decode_failure;
    fit.batched_prefill_failure = batched_prefill_failure;
    for note in &fit.notes {
        let _ = writeln!(log, "note: {note}");
    }
    Ok(fit)
}

#[cfg(test)]
mod tests {
    use std::sync::{
        atomic::{AtomicUsize, Ordering as AtomicOrdering},
        Arc, Mutex,
    };

    use clap::Parser;
    use futures::channel::mpsc;
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::{TcpListener, TcpStream},
        sync::oneshot,
    };

    use super::*;
    use crate::{
        config::Config,
        engine::{Calibration, EngineParams},
        http,
    };

    #[derive(Parser, Debug)]
    struct TestCli {
        #[command(flatten)]
        cfg: CalibrateConfig,
    }

    async fn read_http_json_body(sock: &mut TcpStream) -> Option<Value> {
        let mut buf = Vec::new();
        let mut tmp = [0u8; 4096];
        let header_end = loop {
            let n = sock.read(&mut tmp).await.ok()?;
            if n == 0 {
                return None;
            }
            buf.extend_from_slice(&tmp[..n]);
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos + 4;
            }
        };
        let headers = String::from_utf8_lossy(&buf[..header_end]);
        let content_len = headers
            .lines()
            .find_map(|line| {
                let (k, v) = line.split_once(':')?;
                k.eq_ignore_ascii_case("content-length")
                    .then(|| v.trim().parse::<usize>().ok())
                    .flatten()
            })
            .unwrap_or(0);
        while buf.len() < header_end + content_len {
            let n = sock.read(&mut tmp).await.ok()?;
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&tmp[..n]);
        }
        let body = buf.get(header_end..header_end + content_len)?;
        serde_json::from_slice(body).ok()
    }

    #[test]
    fn fits_recover_synthetic_table_line_and_quadratic_and_load_into_timing_model() {
        let want_table = [
            (128.0, 22.0),
            (512.0, 41.0),
            (2048.0, 95.0),
            (4096.0, 170.0),
        ];
        let (pb, pm, want_dec, cap) = (30.0, 0.015, [4.5, 24.0, -6.0], 100_000u64);
        let fit = fit_calibration(&Measurements {
            prefill: vec![want_table[3], want_table[0], want_table[2], want_table[1]],
            batched_prefill: [2048.0, 4096.0, 8192.0].map(|t| (t, pb + pm * t)).to_vec(),
            decode: [0.05, 0.25, 0.55, 0.85]
                .map(|u| (u, want_dec[0] + want_dec[1] * u + want_dec[2] * u * u))
                .to_vec(),
            kv_capacity_tokens: Some(cap),
            prefill_answer_tokens: Some(DEFAULT_ANSWER_TOKENS),
            ..Default::default()
        })
        .expect("fit succeeds");
        assert!(fit.notes.is_empty(), "{:?}", fit.notes);
        assert_eq!(
            fit.json["prefill_answer_tokens"],
            json!(DEFAULT_ANSWER_TOKENS)
        );
        let cal = Calibration::from_value(&fit.json).expect("Calibration::from_value loads output");
        let mut without_meta = fit.json.clone();
        without_meta
            .as_object_mut()
            .expect("json object")
            .remove("prefill_answer_tokens");
        assert_eq!(
            Calibration::from_value(&without_meta).expect("loads without prefill_answer_tokens"),
            cal
        );
        assert_eq!(cal.kv_capacity_tokens, Some(cap));
        let TimingModel::Calibrated {
            table,
            pass_intercept_ms,
            pass_ms_per_token,
            decode,
            decode_table: None,
        } = TimingModel::fitted(&cal)
        else {
            panic!("expected Calibrated timing model");
        };
        assert_eq!(table.len(), want_table.len());
        for ((x, y), (wx, wy)) in table.iter().zip(want_table) {
            assert!((x - wx).abs() < 1e-6 && (y - wy).abs() < 1e-6);
        }
        assert!((pass_intercept_ms - pb).abs() < 1e-6 && (pass_ms_per_token - pm).abs() < 1e-9);
        for (got, want) in decode.iter().zip(want_dec) {
            assert!((got - want).abs() < 1e-6, "got {got}, want {want}");
        }
    }

    #[test]
    fn degenerate_inputs_follow_documented_fallbacks() {
        let one = fit_calibration(&Measurements {
            prefill: vec![(512.0, 40.0)],
            batched_prefill: vec![(2048.0, 75.0)],
            decode: vec![(0.2, 12.0)],
            kv_capacity_tokens: Some(4096),
            ..Default::default()
        })
        .expect("single-point fit");
        let TimingModel::Polynomial { prefill, decode } =
            TimingModel::fitted(&Calibration::from_value(&one.json).expect("loads"))
        else {
            panic!("single prefill point falls back to Polynomial");
        };
        assert_eq!(prefill, [40.0, 0.0, 0.0]);
        assert_eq!(decode, [12.0, 0.0, 0.0]);
        assert!(one.notes.iter().any(|n| n.contains("degree 0")));
        assert_eq!(
            fit_prefill_table(&[(256.0, 10.0), (256.0, 30.0), (256.0, 20.0), (128.0, 8.0)]),
            vec![[128.0, 8.0], [256.0, 20.0]]
        );
        let ([d, e, f], note) = fit_poly2(&[(0.1, 7.0), (0.5, 15.0), (0.5, 15.0)]);
        assert!((d - 5.0).abs() < 1e-9 && (e - 20.0).abs() < 1e-9 && f == 0.0 && note.is_some());
        assert_eq!(fit_poly2(&[]).0, TimingModel::POLY_DECODE);
    }

    fn decode_bursts(bursts: &[(f64, u64)], completion_tokens: Option<u64>) -> DecodeStreamSample {
        DecodeStreamSample {
            bursts: bursts
                .iter()
                .map(|&(time_ms, visible_events)| DecodeBurst {
                    time_ms,
                    visible_events,
                })
                .collect(),
            completion_tokens,
        }
    }

    fn decode_sample(times: &[f64], completion_tokens: Option<u64>) -> DecodeStreamSample {
        let pairs: Vec<_> = times.iter().map(|&t| (t, 1)).collect();
        decode_bursts(&pairs, completion_tokens)
    }

    #[test]
    fn decode_step_ms_uses_overlap_window_bursts_scaling_and_rejects_invalid_samples() {
        let three_per_burst = vec![
            decode_bursts(&[(0.0, 3), (30.0, 3), (60.0, 3), (90.0, 3)], Some(12)),
            decode_bursts(&[(0.0, 3), (30.0, 3), (60.0, 3), (90.0, 3)], Some(12)),
        ];
        assert_eq!(decode_step_ms(&three_per_burst), Ok(10.0));
        let shifted: Vec<_> = three_per_burst
            .iter()
            .map(|s| DecodeStreamSample {
                bursts: s
                    .bursts
                    .iter()
                    .map(|b| DecodeBurst {
                        time_ms: b.time_ms + 500.0,
                        visible_events: b.visible_events,
                    })
                    .collect(),
                completion_tokens: s.completion_tokens,
            })
            .collect();
        assert_eq!(decode_step_ms(&shifted), Ok(10.0));

        let varied_bursts = decode_bursts(
            &[
                (0.0, 1),
                (20.0, 1),
                (60.0, 2),
                (80.0, 1),
                (100.0, 1),
                (140.0, 2),
            ],
            Some(8),
        );
        assert_eq!(decode_step_ms(&[varied_bursts]), Ok(20.0));

        let mut merged_times = Vec::with_capacity(48);
        for k in 0..16 {
            let base = (k * 4) as f64 * 20.0;
            merged_times.push(base);
            merged_times.push(base + 20.0);
            merged_times.push(base + 60.0);
        }
        let merged = decode_step_ms(&[decode_sample(&merged_times, Some(64))]).expect("merged");
        assert!(
            (merged - 20.0).abs() < 0.5,
            "1,1,2 token pattern at 20ms/token should yield ~20ms, got {merged:.3}ms"
        );

        let invisible_times: Vec<f64> = (0..60).map(|i| (i + 4) as f64 * 20.0).collect();
        let inv = decode_step_ms(&[decode_sample(&invisible_times, Some(64))]).expect("invisible");
        assert!(
            (inv - 20.0).abs() <= 1.5,
            "64 tokens over 60 events at 20ms should stay within edge error, got {inv:.3}ms"
        );

        let a: Vec<f64> = (0..=10)
            .map(|i| i as f64 * 15.0)
            .chain((1..=3).map(|k| 150.0 + 50.0 * k as f64))
            .collect();
        let b: Vec<f64> = (0..=3)
            .map(|k| 150.0 + 50.0 * k as f64)
            .chain((1..=10).map(|k| 300.0 + 15.0 * k as f64))
            .collect();
        assert_eq!(
            decode_step_ms(&[decode_sample(&a, None), decode_sample(&b, None)]),
            Ok(50.0)
        );

        let every_20ms = |start: f64, n: usize| -> Vec<f64> {
            (0..n).map(|i| start + 20.0 * i as f64).collect()
        };
        assert_eq!(
            decode_step_ms(&[
                decode_sample(&every_20ms(10.0, 10), Some(20)),
                decode_sample(&every_20ms(0.0, 11), None),
                decode_sample(&every_20ms(5.0, 11), None),
            ]),
            Ok(20.0)
        );
        assert_eq!(
            decode_step_ms(&[
                decode_sample(&every_20ms(10.0, 10), Some(20)),
                decode_sample(&every_20ms(0.0, 11), None),
                decode_sample(&every_20ms(5.0, 11), Some(44)),
            ]),
            Ok(10.0)
        );

        assert_eq!(
            decode_step_ms(&[
                decode_sample(&[0.0, 10.0, 20.0], None),
                decode_sample(&[30.0, 40.0, 50.0], None),
            ]),
            Err("streams did not overlap during decode")
        );
        assert_eq!(
            decode_step_ms(&[
                decode_sample(&[0.0, 10.0, 25.0], None),
                decode_sample(&[20.0, 30.0, 40.0], None),
            ]),
            Err("fewer than 2 bursts inside overlap window")
        );
        assert_eq!(
            decode_step_ms(&[decode_sample(&[10.0], Some(2))]),
            Err("fewer than 2 timed bursts")
        );
        assert_eq!(
            decode_step_ms(&[decode_sample(&[0.0, 10.0], Some(1))]),
            Err("completion_tokens below 2")
        );
        assert_eq!(
            decode_step_ms(&[decode_sample(&[0.0, 10.0, 20.0], Some(0))]),
            Err("completion_tokens below 2")
        );
        assert_eq!(
            decode_step_ms(&[decode_sample(&[10.0, 10.0], Some(2))]),
            Err("zero-duration decode window")
        );
    }

    #[test]
    fn batched_prefill_point_computes_pass_time_and_rejects_splits_and_ordering_violations() {
        let sample = |started_ms, first_ms, prompt: u32, cached: u32| BatchedPrefillSample {
            usage: Some((prompt, cached)),
            started_ms,
            first_ms,
        };
        let clean = BatchedPrefillWave {
            opener_first_ms: 50.0,
            opener_finished_before_burst: false,
            burst: vec![
                sample(10.0, 110.0, 256, 0),
                sample(10.5, 111.0, 256, 0),
                sample(11.0, 112.0, 256, 0),
                sample(11.5, 112.5, 256, 0),
            ],
        };
        let (total, pass_ms, fallback) =
            batched_prefill_point(&clean, 256, 30.0).expect("clean burst");
        assert!(!fallback && (total - 1024.0).abs() < 1e-9);
        assert!((pass_ms - 61.5).abs() < 1e-9, "got {pass_ms}");

        let split = BatchedPrefillWave {
            opener_first_ms: 50.0,
            opener_finished_before_burst: false,
            burst: vec![
                sample(10.0, 90.0, 256, 0),
                sample(10.5, 91.0, 256, 0),
                sample(11.0, 130.0, 256, 0),
                sample(11.5, 131.0, 256, 0),
            ],
        };
        assert!(
            batched_prefill_point(&split, 256, 30.0)
                .unwrap_err()
                .contains("split across passes"),
            "two-pass split rejected"
        );

        let mut straggler = (0..15)
            .map(|i| sample(10.0 + i as f64 * 0.1, 223.6, 256, 0))
            .collect::<Vec<_>>();
        straggler.push(sample(12.0, 253.84, 256, 0));
        let split_15_1 = BatchedPrefillWave {
            opener_first_ms: 50.0,
            opener_finished_before_burst: false,
            burst: straggler,
        };
        assert!(
            batched_prefill_point(&split_15_1, 256, 30.0)
                .unwrap_err()
                .contains("split across passes"),
            "15+1 straggler split at k=16 rejected"
        );

        let shared_opener = BatchedPrefillWave {
            opener_first_ms: 50.0,
            opener_finished_before_burst: false,
            burst: vec![
                sample(10.0, 50.1, 256, 0),
                sample(10.1, 50.2, 256, 0),
                sample(10.2, 50.3, 256, 0),
                sample(10.3, 50.4, 256, 0),
            ],
        };
        assert!(
            batched_prefill_point(&shared_opener, 256, 30.0)
                .unwrap_err()
                .contains("shared opener pass"),
            "burst sharing opener pass rejected"
        );

        let before_opener = BatchedPrefillWave {
            opener_first_ms: 50.0,
            opener_finished_before_burst: false,
            burst: vec![sample(10.0, 49.0, 256, 0), sample(10.5, 90.0, 256, 0)],
        };
        assert!(batched_prefill_point(&before_opener, 256, 30.0)
            .unwrap_err()
            .contains("shared opener pass"));

        let late_launch = BatchedPrefillWave {
            opener_first_ms: 50.0,
            opener_finished_before_burst: false,
            burst: vec![sample(10.0, 90.0, 256, 0), sample(51.0, 91.0, 256, 0)],
        };
        assert!(batched_prefill_point(&late_launch, 256, 30.0)
            .unwrap_err()
            .contains("launching before opener"));

        let cached_zero = BatchedPrefillWave {
            opener_first_ms: 50.0,
            opener_finished_before_burst: false,
            burst: vec![sample(10.0, 90.0, 256, 256), sample(10.5, 91.0, 256, 0)],
        };
        assert!(batched_prefill_point(&cached_zero, 256, 30.0)
            .unwrap_err()
            .contains("zero uncached"));

        let single = BatchedPrefillWave {
            opener_first_ms: 50.0,
            opener_finished_before_burst: false,
            burst: vec![sample(10.0, 90.0, 256, 0)],
        };
        assert!(batched_prefill_point(&single, 256, 30.0)
            .unwrap_err()
            .contains("fewer than 2"));

        let (rt, rm, ref_fallback) =
            batched_prefill_ref_sample(&single, 256).expect("valid single-stream reference");
        assert!(!ref_fallback && (rt - 256.0).abs() < 1e-9 && (rm - 40.0).abs() < 1e-9);
        for bad_burst in [
            vec![],
            vec![sample(10.0, 90.0, 256, 0), sample(10.5, 90.5, 256, 0)],
        ] {
            let err = batched_prefill_ref_sample(
                &BatchedPrefillWave {
                    opener_first_ms: 50.0,
                    opener_finished_before_burst: false,
                    burst: bad_burst,
                },
                256,
            )
            .unwrap_err();
            assert!(err.contains("1 stream"), "{err}");
        }
        let ref_late = BatchedPrefillWave {
            opener_first_ms: 50.0,
            opener_finished_before_burst: false,
            burst: vec![sample(51.0, 90.0, 256, 0)],
        };
        assert!(batched_prefill_ref_sample(&ref_late, 256)
            .unwrap_err()
            .contains("launching before opener"));
    }

    #[test]
    fn fit_calibration_writes_decode_table_and_omits_when_loader_requirements_unmet() {
        let fit = fit_calibration(&Measurements {
            prefill: vec![(128.0, 20.0), (512.0, 40.0)],
            decode_batch: vec![(8, 24.0), (1, 10.0), (4, 16.0), (4, 20.0)],
            ..Default::default()
        })
        .expect("fit succeeds");
        assert!(fit.notes.is_empty(), "{:?}", fit.notes);
        assert_eq!(
            fit.json["decode_table_vs_batch_ms"],
            json!([[1, 10.0], [4, 18.0], [8, 24.0]])
        );
        assert!(fit.json.get("decode_fit_vs_utilisation_ms").is_none());
        let cal = Calibration::from_value(&fit.json).expect("loads with decode table");
        let model = TimingModel::fitted(&cal);
        assert!(!model.reads_utilisation());
        let TimingModel::Calibrated {
            decode_table: Some(rows),
            ..
        } = model
        else {
            panic!("expected Calibrated with decode_table");
        };
        assert_eq!(rows, vec![(1.0, 10.0), (4.0, 18.0), (8.0, 24.0)]);

        let too_few_batches = fit_calibration(&Measurements {
            prefill: vec![(128.0, 20.0), (512.0, 40.0)],
            decode_batch: vec![(1, 10.0)],
            ..Default::default()
        })
        .expect("single batch omits table");
        assert!(too_few_batches
            .json
            .get("decode_table_vs_batch_ms")
            .is_none());
        assert!(too_few_batches
            .notes
            .iter()
            .any(|n| n.contains("decode_table_vs_batch_ms")));
        Calibration::from_value(&too_few_batches.json).expect("fallback still loads");

        let single_prefill = fit_calibration(&Measurements {
            prefill: vec![(128.0, 20.0)],
            decode_batch: vec![(1, 10.0), (4, 18.0)],
            ..Default::default()
        })
        .expect("single prefill omits decode table");
        assert!(single_prefill
            .json
            .get("decode_table_vs_batch_ms")
            .is_none());
        assert!(single_prefill
            .notes
            .iter()
            .any(|n| n.contains("prefill < 2") && n.contains("decode_table_vs_batch_ms")));
        Calibration::from_value(&single_prefill.json).expect("single-prefill fallback loads");
    }

    #[test]
    fn write_fit_output_refuses_every_unloadable_key_without_touching_disk() {
        let cases: [(&str, Measurements, &str); 9] = [
            (
                "prefill_table_negative",
                Measurements {
                    prefill: vec![(128.0, -1.0), (512.0, 20.0)],
                    ..Default::default()
                },
                "prefill_table_ms must be a finite number from 0 to 86400000, got -1",
            ),
            (
                "prefill_table_oversized",
                Measurements {
                    prefill: vec![(128.0, 86_400_001.0), (512.0, 20.0)],
                    ..Default::default()
                },
                "prefill_table_ms must be a finite number from 0 to 86400000, got 86400001",
            ),
            (
                "prefill_table_median_overflow",
                Measurements {
                    prefill: vec![(128.0, f64::MAX), (128.0, f64::MAX), (512.0, 10.0)],
                    ..Default::default()
                },
                "missing prefill_ms",
            ),
            (
                "prefill_fit_single_point_oversized",
                Measurements {
                    prefill: vec![(128.0, 86_400_001.0)],
                    ..Default::default()
                },
                "prefill_table_ms must be a finite number from 0 to 86400000, got 86400001",
            ),
            (
                "decode_table_oversized",
                Measurements {
                    prefill: vec![(128.0, 10.0), (512.0, 20.0)],
                    decode_batch: vec![(1, 10.0), (2, 86_400_001.0)],
                    ..Default::default()
                },
                "decode_table_vs_batch_ms[1] time must be a finite number from 0 to 86400000, got 86400001",
            ),
            (
                "decode_table_f64_batch_collision",
                Measurements {
                    prefill: vec![(128.0, 10.0), (512.0, 20.0)],
                    decode_batch: vec![(usize::MAX - 1, 10.0), (usize::MAX, 20.0)],
                    ..Default::default()
                },
                "decode_table_vs_batch_ms has repeated batch 18446744073709552000",
            ),
            (
                "decode_fit_linear_oversized",
                Measurements {
                    prefill: vec![(128.0, 10.0), (512.0, 20.0)],
                    decode: vec![(0.5, 10.0), (0.500_01, 1_010.0)],
                    ..Default::default()
                },
                "decode_fit_vs_utilisation_ms must be a finite number from -86400000 to 86400000, got ",
            ),
            (
                "decode_fit_quad_oversized",
                Measurements {
                    prefill: vec![(128.0, 10.0), (512.0, 20.0)],
                    decode: vec![(0.5, 10.0), (0.500_1, 20.0), (0.500_2, 10.0)],
                    ..Default::default()
                },
                "decode_fit_vs_utilisation_ms must be a finite number from -86400000 to 86400000, got ",
            ),
            (
                "prefill_pass_oversized_intercept",
                Measurements {
                    prefill: vec![(128.0, 10.0), (512.0, 20.0)],
                    batched_prefill: vec![(65_536.0, 2_000.0), (65_537.0, 4_000.0)],
                    ..Default::default()
                },
                "prefill_pass_ms.intercept_ms must be a finite number from -86400000 to 86400000, got -131070000",
            ),
        ];

        let dir = tempfile::tempdir().expect("tempdir");
        let existing = dir.path().join("existing.json");
        let sentinel = b"{\"existing\":\"untouched\"}\n";
        std::fs::write(&existing, sentinel).expect("seed existing file");
        let before_mtime = std::fs::metadata(&existing)
            .expect("existing metadata")
            .modified()
            .expect("existing mtime");
        std::thread::sleep(Duration::from_millis(15));

        for (label, meas, want_loader_prefix) in cases {
            let fit = fit_calibration(&meas)
                .unwrap_or_else(|e| panic!("{label}: fit_calibration must stay un-gated: {e}"));
            let loader_err = Calibration::from_value(&fit.json)
                .expect_err(&format!("{label}: loader must reject fit.json"));
            assert!(
                loader_err.starts_with(want_loader_prefix),
                "{label}: loader_err={loader_err:?} did not start with {want_loader_prefix:?}"
            );

            let nested_dir = dir.path().join(format!("missing-{label}"));
            let nested_out = nested_dir.join("cal.json");
            let mut log = Vec::new();
            let err = write_fit_output(&nested_out, &fit, &mut log)
                .expect_err(&format!("{label}: write_fit_output must refuse"))
                .to_string();
            assert_eq!(
                err,
                format!(
                    "calibration rejected by loader ({loader_err}); did not write {}",
                    nested_out.display()
                ),
                "{label}: exact refusal text"
            );
            assert!(log.is_empty(), "{label}: log must stay empty on refusal");
            assert!(
                !nested_dir.exists() && !nested_out.exists(),
                "{label}: must not create parent directory or output file"
            );

            let mut existing_log = Vec::new();
            let existing_err = write_fit_output(&existing, &fit, &mut existing_log)
                .expect_err(&format!("{label}: existing file refusal"))
                .to_string();
            assert_eq!(
                existing_err,
                format!(
                    "calibration rejected by loader ({loader_err}); did not write {}",
                    existing.display()
                ),
                "{label}: exact existing-file refusal text"
            );
            assert!(existing_log.is_empty(), "{label}: existing log empty");
            assert_eq!(
                std::fs::read(&existing).expect("read existing"),
                sentinel,
                "{label}: existing file bytes must stay untouched"
            );
            assert_eq!(
                std::fs::metadata(&existing)
                    .expect("meta after")
                    .modified()
                    .expect("mtime after"),
                before_mtime,
                "{label}: existing file mtime must stay untouched"
            );
        }
    }

    #[test]
    fn resolve_uncached_tokens_prefers_reported_usage_and_falls_back_when_absent() {
        assert_eq!(resolve_uncached_tokens(Some((140, 16)), 128), (124, false));
        assert_eq!(resolve_uncached_tokens(Some((12, 20)), 128), (0, false));
        assert_eq!(resolve_uncached_tokens(None, 128), (128, true));
    }

    #[test]
    fn sse_parser_handles_multiline_events_partial_usage_failures_and_truncation() {
        let feed = |lines: &[&str]| -> Result<(Option<(u32, u32)>, f64)> {
            let started = Instant::now();
            let mut sse = SseStream::default();
            for line in lines {
                sse.feed_bytes(line.as_bytes())?;
            }
            sse.finish(started)
        };

        let mut sse = SseStream::default();
        sse.feed_bytes(
            b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\r",
        )
        .unwrap();
        sse.feed_bytes(b"\n\r\n").unwrap();
        assert!(sse.first_token.is_none());
        sse.feed_bytes(
            b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":90,\"cached_tokens\":10},\"error\":null}\r\r",
        )
        .unwrap();
        assert!(sse.first_token.is_none());
        assert_eq!(sse.usage, Some((90, 10)));

        let (usage, _) = feed(&[
            "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\r\r",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":55}}\r\r",
            "data: [DONE]\r\r",
        ])
        .expect("bare CR event boundaries parse");
        assert_eq!(usage, Some((55, 0)));

        let p1 = unique_prompt(42, 1, 8);
        let p2 = unique_prompt(42, 2, 8);
        assert_ne!(
            &p1[..4],
            &p2[..4],
            "leading markers diverge per nonce: {p1} vs {p2}"
        );

        let (usage, _) = feed(&[
            "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]\n",
            "data: }\n",
            "\n",
            "data: {\"choices\":[],\"usage\":{\n",
            "data: \"prompt_tokens\":140,\"prompt_tokens_details\":{\"cached_tokens\":16}}}\n",
            "\n",
            "data: {\"choices\":[],\"usage\":{\"completion_tokens\":1}}\n",
            "\n",
            "data: [DONE]\n",
            "\n",
        ])
        .expect("multiline SSE parses");
        assert_eq!(usage, Some((140, 16)));

        let (usage, _) = feed(&[
            "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n",
            "\n",
            "data: {\"choices\":[],\"usage\":{\"completion_tokens\":1}}\n",
            "\n",
            "data: [DONE]\n",
            "\n",
        ])
        .expect("partial usage does not fail");
        assert_eq!(usage, None);

        let (usage, _) = feed(&[
            "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n",
            "\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":5000000000}}\n",
            "\n",
            "data: [DONE]\n",
            "\n",
        ])
        .expect("oversized prompt_tokens falls back");
        assert_eq!(usage, None);

        assert!(feed(&[
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n",
            "\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":1}}\n",
            "\n",
            "data: [DONE]\n",
            "\n",
        ])
        .is_ok());
        assert!(feed(&[
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n",
            "\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":0}}\n",
            "\n",
            "data: [DONE]\n",
            "\n",
        ])
        .is_err());
        for (reason, count) in [("stop", 2), ("length", 8)] {
            let err = feed(&[
                "data: {\"choices\":[{\"delta\":{\"content\":\"\"}}]}\n",
                "\n",
                &format!(
                    "data: {{\"choices\":[{{\"delta\":{{\"content\":\"\"}},\"finish_reason\":\"{reason}\"}}]}}\n"
                ),
                "\n",
                &format!(
                    "data: {{\"choices\":[],\"usage\":{{\"prompt_tokens\":10,\"completion_tokens\":{count}}}}}\n"
                ),
                "\n",
                "data: [DONE]\n",
                "\n",
            ])
            .unwrap_err();
            assert!(
                err.to_string().contains("--answer-tokens 1")
                    && err.to_string().contains(&count.to_string()),
                "{err:#}"
            );
        }

        for reason in ["error", "abort"] {
            assert!(feed(&[
                "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n",
                "\n",
                &format!(
                    "data: {{\"choices\":[{{\"delta\":{{}},\"finish_reason\":\"{reason}\"}}]}}\n"
                ),
                "\n",
                "data: [DONE]\n",
                "\n",
            ])
            .is_err());
        }

        let token = "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n";
        let err = feed(&[
            token,
            "\n",
            "data: {\"error\":{\"message\":\"boom\"}}\n",
            "\n",
            "data: [DONE]\n",
            "\n",
        ])
        .unwrap_err();
        assert!(err.to_string().contains("stream error"), "{err:#}");
        let err = feed(&[
            token,
            "\n",
            "data: {not-json\n",
            "\n",
            "data: [DONE]\n",
            "\n",
        ])
        .unwrap_err();
        assert!(err.to_string().contains("malformed SSE JSON"), "{err:#}");
        assert!(feed(&[token, "\n"]).is_err());
    }

    #[test]
    fn sse_stream_enforces_line_and_event_byte_limits() {
        let head = "data: {\"choices\":[{\"delta\":{\"content\":\"";
        let tail = "\"}}]}";
        let exact_line = format!(
            "{head}{}{tail}\n\ndata: [DONE]\n\n",
            "a".repeat(MAX_SSE_EVENT_BYTES - head.len() - tail.len())
        );
        let started = Instant::now();
        let mut sse = SseStream::default();
        sse.feed_bytes(exact_line.as_bytes())
            .expect("line of exactly MAX_SSE_EVENT_BYTES passes");
        sse.finish(started).expect("exact-limit line finishes");

        let mut sse = SseStream::default();
        let fill = vec![b'x'; MAX_SSE_EVENT_BYTES];
        sse.feed_bytes(&fill)
            .expect("MAX_SSE_EVENT_BYTES pending bytes do not overflow");
        let err = sse.feed_bytes(b"x").unwrap_err();
        assert_eq!(
            err.to_string(),
            format!("SSE line exceeded {MAX_SSE_EVENT_BYTES} bytes")
        );

        let half = MAX_SSE_EVENT_BYTES / 2;
        let p1_head = "{\"choices\":[{\"delta\":{\"content\":\"";
        let p1_tail = "\"}}],";
        let p1 = format!(
            "{p1_head}{}{p1_tail}",
            "a".repeat(half - p1_head.len() - p1_tail.len())
        );
        let p2_head = "\"usage\":{\"prompt_tokens\":";
        let p2_tail = "10}}";
        let exact_pad = MAX_SSE_EVENT_BYTES - half - 1 - p2_head.len() - p2_tail.len();
        let p2_exact = format!("{p2_head}{}{p2_tail}", " ".repeat(exact_pad));
        let started = Instant::now();
        let mut sse = SseStream::default();
        sse.feed_bytes(format!("data: {p1}\ndata: {p2_exact}\n\ndata: [DONE]\n\n").as_bytes())
            .expect("joined event of exactly MAX_SSE_EVENT_BYTES passes");
        let (usage, _) = sse.finish(started).expect("exact-limit event finishes");
        assert_eq!(usage, Some((10, 0)));

        let p2_over = format!("{p2_head}{}{p2_tail}", " ".repeat(exact_pad + 1));
        let mut sse = SseStream::default();
        let err = sse
            .feed_bytes(format!("data: {p1}\ndata: {p2_over}\n\n").as_bytes())
            .unwrap_err();
        assert_eq!(
            err.to_string(),
            format!("SSE event exceeded {MAX_SSE_EVENT_BYTES} bytes")
        );
    }

    #[test]
    fn sse_stream_close_flushes_unterminated_trailing_line() {
        let content = "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}";

        let started = Instant::now();
        let mut sse = SseStream::default();
        sse.feed_bytes(format!("{content}\n\ndata: [DONE]").as_bytes())
            .expect("feed with unterminated [DONE]");
        sse.finish(started)
            .expect("close flushes unterminated [DONE] line");

        let started = Instant::now();
        let mut sse = SseStream::default();
        sse.feed_bytes(
            format!(
                "{content}\n\ndata: [DONE]\n\ndata: {{\"choices\":[],\"usage\":{{\"prompt_tokens\":42,\"cached_tokens\":7}}}}"
            )
            .as_bytes(),
        )
        .expect("feed with unterminated usage");
        let (usage, _) = sse
            .finish(started)
            .expect("close flushes unterminated usage line");
        assert_eq!(usage, Some((42, 7)));

        let started = Instant::now();
        let mut sse = SseStream::default();
        sse.feed_bytes(
            format!(
                "{content}\n\ndata: {{\"choices\":[],\"usage\":{{\"prompt_tokens\":19,\"cached_tokens\":3}}}}\n\ndata: [DONE]\n\n: trailing-comment"
            )
            .as_bytes(),
        )
        .expect("feed with unterminated comment");
        let (usage, _) = sse
            .finish(started)
            .expect("unterminated non-data line changes nothing");
        assert_eq!(usage, Some((19, 3)));
    }

    #[test]
    fn sse_stream_finish_decode_records_bursts_and_rejects_invisible_or_single_tokens() {
        let decode = |reads: &[&str]| -> Result<DecodeStreamSample> {
            let origin = Instant::now();
            let mut sse = SseStream::default();
            for read in reads {
                sse.feed_bytes(read.as_bytes())?;
            }
            sse.finish_decode(origin)
        };
        let s = decode(&[
            "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"b\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"c\"},\"finish_reason\":\"length\"}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":16,\"completion_tokens\":12}}\n\n",
            "data: [DONE]\n\n",
        ])
        .expect("visible decode tokens parse");
        assert_eq!(s.bursts.len(), 3);
        assert!(s.bursts.iter().all(|b| b.visible_events == 1));
        assert_eq!(s.completion_tokens, Some(12));
        assert!(s.bursts.windows(2).all(|w| w[1].time_ms >= w[0].time_ms));

        let grouped = decode(&[
            concat!(
                "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"b\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"c\"}}]}\n\n",
            ),
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":16,\"completion_tokens\":3}}\n\n\
             data: [DONE]\n\n",
        ])
        .expect("coalesced read groups into one burst");
        assert_eq!(grouped.bursts.len(), 1);
        assert_eq!(grouped.bursts[0].visible_events, 3);

        let hidden_err = decode(&[
            "data: {\"choices\":[{\"delta\":{\"content\":\"\"},\"finish_reason\":\"length\"}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":16,\"completion_tokens\":8}}\n\n",
            "data: [DONE]\n\n",
        ])
        .unwrap_err();
        assert!(
            hidden_err.to_string().contains("no visible token"),
            "{hidden_err:#}"
        );

        let one = decode(&[
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":16,\"completion_tokens\":1}}\n\n",
            "data: [DONE]\n\n",
        ])
        .expect("clean EOS-only completion yields untimable sample instead of error");
        assert!(one.bursts.is_empty());
        assert_eq!(one.completion_tokens, Some(1));
        assert_eq!(decode_step_ms(&[one]), Err("completion_tokens below 2"));

        let one_other = decode(&[
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"length\"}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":16,\"completion_tokens\":1}}\n\n",
            "data: [DONE]\n\n",
        ])
        .expect("count=1 keeps empty sample regardless of finish_reason");
        assert!(one_other.bursts.is_empty());
        assert_eq!(one_other.completion_tokens, Some(1));
        assert_eq!(
            decode_step_ms(&[one_other]),
            Err("completion_tokens below 2")
        );

        let no_usage_stop = decode(&[
            "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n",
        ])
        .expect("stop with no usage yields untimable empty sample");
        assert!(no_usage_stop.bursts.is_empty());
        assert_eq!(no_usage_stop.completion_tokens, None);
        assert_eq!(
            decode_step_ms(&[no_usage_stop]),
            Err("fewer than 2 timed bursts")
        );

        let zero_stop = decode(&[
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":16,\"completion_tokens\":0}}\n\n",
            "data: [DONE]\n\n",
        ])
        .expect("stop with completion_tokens=0 yields untimable empty sample");
        assert!(zero_stop.bursts.is_empty());
        assert_eq!(zero_stop.completion_tokens, Some(0));
        assert_eq!(
            decode_step_ms(&[zero_stop]),
            Err("completion_tokens below 2")
        );

        let length_empty_err = decode(&[
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"length\"}]}\n\n",
            "data: [DONE]\n\n",
        ])
        .unwrap_err();
        assert!(
            length_empty_err
                .to_string()
                .contains("stream produced no tokens"),
            "{length_empty_err:#}"
        );

        let no_reason_err = decode(&[
            "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n",
            "data: [DONE]\n\n",
        ])
        .unwrap_err();
        assert!(
            no_reason_err
                .to_string()
                .contains("stream produced no tokens"),
            "{no_reason_err:#}"
        );
    }

    #[tokio::test]
    async fn sse_readers_bound_burst_join_window_and_timestamp_prefill_content_chunk() {
        let tok_a = "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n";
        let tok_b = "data: {\"choices\":[{\"delta\":{\"content\":\"b\"}}]}\n\n";
        let tok_c = "data: {\"choices\":[{\"delta\":{\"content\":\"c\"}}]}\n\n";
        let role_only =
            "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n";
        let done =
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":16,\"completion_tokens\":2}}\n\n\
                    data: [DONE]\n\n";

        tokio::time::pause();

        let (tx, rx) = mpsc::unbounded::<std::io::Result<&'static [u8]>>();
        tx.unbounded_send(Ok(tok_a.as_bytes())).unwrap();
        let origin = Instant::now();
        let (sse, ()) = tokio::join!(biased; read_decode_sse(rx), async move {
            tokio::time::advance(Duration::from_millis(15)).await;
            tx.unbounded_send(Ok(tok_b.as_bytes())).unwrap();
            tx.unbounded_send(Ok(done.as_bytes())).unwrap();
            drop(tx);
        });
        let sample = sse
            .expect("decode reader")
            .finish_decode(origin)
            .expect("sample");
        assert_eq!(
            sample.bursts.len(),
            2,
            "chunk arriving after >1ms yield must open a new burst: {:?}",
            sample.bursts
        );
        assert!(
            (sample.bursts[1].time_ms - sample.bursts[0].time_ms - 15.0).abs() < 1e-9,
            "second burst kept stale timestamp: {:?}",
            sample.bursts
        );

        let (tx, rx) = mpsc::unbounded::<std::io::Result<&'static [u8]>>();
        for chunk in [tok_a, tok_b, done] {
            tx.unbounded_send(Ok(chunk.as_bytes())).unwrap();
        }
        drop(tx);
        let queued_zero = read_decode_sse_with_window(rx, Duration::ZERO)
            .await
            .expect("queued with zero window")
            .finish_decode(Instant::now())
            .expect("sample");
        assert_eq!(queued_zero.bursts.len(), 1, "{:?}", queued_zero.bursts);
        assert_eq!(queued_zero.bursts[0].visible_events, 2);

        let (tx, rx) = mpsc::unbounded::<std::io::Result<&'static [u8]>>();
        tx.unbounded_send(Ok(tok_a.as_bytes())).unwrap();
        let (sse, ()) = tokio::join!(
            biased;
            read_decode_sse_with_window(rx, Duration::ZERO),
            async move {
                tx.unbounded_send(Ok(tok_b.as_bytes())).unwrap();
                tx.unbounded_send(Ok(done.as_bytes())).unwrap();
                drop(tx);
            }
        );
        let yielded_zero = sse
            .expect("yielded with zero window")
            .finish_decode(Instant::now())
            .expect("sample");
        assert_eq!(
            yielded_zero.bursts.len(),
            2,
            "chunk sent during yield with zero window must open a new burst: {:?}",
            yielded_zero.bursts
        );

        let (tx, rx) = mpsc::unbounded::<std::io::Result<&'static [u8]>>();
        tx.unbounded_send(Ok(tok_a.as_bytes())).unwrap();
        let (sse, ()) = tokio::join!(biased; read_decode_sse_with_window(rx, Duration::MAX), async move {
            tx.unbounded_send(Ok(tok_b.as_bytes())).unwrap();
            tx.unbounded_send(Ok(done.as_bytes())).unwrap();
            drop(tx);
        });
        let yielded_long = sse
            .expect("yielded with long window")
            .finish_decode(Instant::now())
            .expect("sample");
        assert_eq!(yielded_long.bursts.len(), 1, "{:?}", yielded_long.bursts);
        assert_eq!(yielded_long.bursts[0].visible_events, 2);

        let (tx, rx) = mpsc::unbounded::<std::io::Result<&'static [u8]>>();
        for chunk in [tok_a, tok_b, tok_c, done] {
            tx.unbounded_send(Ok(chunk.as_bytes())).unwrap();
        }
        drop(tx);
        let grouped = read_decode_sse(rx)
            .await
            .expect("grouped")
            .finish_decode(Instant::now())
            .expect("sample");
        assert_eq!(grouped.bursts.len(), 1);
        assert_eq!(grouped.bursts[0].visible_events, 3);

        let (tx, rx) = mpsc::unbounded::<std::io::Result<&'static [u8]>>();
        tx.unbounded_send(Ok(role_only.as_bytes())).unwrap();
        let started = Instant::now();
        let (sse, ()) = tokio::join!(biased; read_prefill_sse(rx), async move {
            tokio::time::advance(Duration::from_millis(20)).await;
            tx.unbounded_send(Ok(tok_a.as_bytes())).unwrap();
            tx.unbounded_send(Ok(done.as_bytes())).unwrap();
            drop(tx);
        });
        let (_, ttft_ms) = sse
            .expect("prefill reader")
            .finish(started)
            .expect("finish");
        assert!(
            (ttft_ms - 20.0).abs() < 1e-9,
            "prefill TTFT inherited earlier role-only chunk stamp: {ttft_ms:.2}ms"
        );

        tokio::time::resume();

        let fit = run_with_sse_stub(
            |body| {
                let words = prompt_word_count(body);
                let rest = format!(
                    "data: {{\"choices\":[{{\"delta\":{{\"content\":\"hi\"}}}}]}}\n\n\
                     data: {{\"choices\":[{{\"delta\":{{}},\"finish_reason\":\"stop\"}}]}}\n\n\
                     data: {{\"choices\":[],\"usage\":{{\"prompt_tokens\":{words},\"completion_tokens\":1}}}}\n\n\
                     data: [DONE]\n\n"
                );
                (
                    role_only.to_string(),
                    rest,
                    Duration::ZERO,
                    Duration::from_millis(40),
                )
            },
            |port| async move {
                let cfg = parse_cli(
                    &format!("http://127.0.0.1:{port}"),
                    &["--lengths", "16,32", "--repeats", "1", "--answer-tokens", "1"],
                )
                .expect("cli");
                run(&cfg, &mut Vec::new()).await
            },
        )
        .await
        .expect("prefill with role-only delay succeeds");
        for &(len, ttft_ms) in &calibrated_table(fit) {
            assert!(
                ttft_ms >= 30.0,
                "HTTP prefill len={len} TTFT inherited role-only chunk: {ttft_ms:.2}ms"
            );
        }
    }

    #[tokio::test(start_paused = true)]
    async fn paused_decode_reader_timestamps_bursts_coalescing_and_stall_catchup() {
        let tok = "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\n";
        let three_toks = format!("{tok}{tok}{tok}");

        let (tx, rx) = mpsc::unbounded::<std::io::Result<String>>();
        let origin = Instant::now();
        let (sse, ()) = tokio::join!(read_decode_sse(rx), async move {
            for i in 0..5usize {
                if i > 0 {
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
                tx.unbounded_send(Ok(tok.to_string())).unwrap();
            }
            tx.unbounded_send(Ok(
                "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":16,\"completion_tokens\":5}}\n\n\
                 data: [DONE]\n\n"
                    .to_string(),
            ))
            .unwrap();
        });
        let regular = sse.expect("regular").finish_decode(origin).expect("sample");
        let got_times: Vec<f64> = regular.bursts.iter().map(|b| b.time_ms).collect();
        assert_eq!(got_times, vec![0.0, 20.0, 40.0, 60.0, 80.0]);
        assert!(regular.bursts.iter().all(|b| b.visible_events == 1));
        let regular_ms = decode_step_ms(&[regular]).expect("regular step");
        assert!(
            (regular_ms - 20.0).abs() < 1e-9,
            "regular 20ms bursts gave {regular_ms}"
        );

        let (tx, rx) = mpsc::unbounded::<std::io::Result<String>>();
        let origin = Instant::now();
        let (sse, ()) = tokio::join!(read_decode_sse(rx), async move {
            for i in 0..3usize {
                if i > 0 {
                    tokio::time::sleep(Duration::from_millis(30)).await;
                }
                tx.unbounded_send(Ok(three_toks.clone())).unwrap();
            }
            tx.unbounded_send(Ok(
                "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":16,\"completion_tokens\":9}}\n\n\
                 data: [DONE]\n\n"
                    .to_string(),
            ))
            .unwrap();
        });
        let coalesced = sse
            .expect("coalesced")
            .finish_decode(origin)
            .expect("sample");
        assert_eq!(
            coalesced.bursts,
            vec![
                DecodeBurst {
                    time_ms: 0.0,
                    visible_events: 3,
                },
                DecodeBurst {
                    time_ms: 30.0,
                    visible_events: 3,
                },
                DecodeBurst {
                    time_ms: 60.0,
                    visible_events: 3,
                },
            ]
        );
        let coalesced_ms = decode_step_ms(&[coalesced]).expect("coalesced step");
        assert!(
            (coalesced_ms - 10.0).abs() < 1e-9,
            "3-per-30ms coalesced bursts gave {coalesced_ms}"
        );

        let (tx, rx) = mpsc::unbounded::<std::io::Result<String>>();
        let origin = Instant::now();
        let (sse, ()) = tokio::join!(read_decode_sse(rx), async move {
            let mut next_at = origin;
            for i in 0..10usize {
                if i > 0 {
                    next_at += Duration::from_millis(20);
                    if i == 3 {
                        tokio::time::sleep(Duration::from_millis(70)).await;
                    } else {
                        tokio::time::sleep_until(next_at).await;
                    }
                }
                tx.unbounded_send(Ok(tok.to_string())).unwrap();
            }
            tx.unbounded_send(Ok(
                "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":16,\"completion_tokens\":10}}\n\n\
                 data: [DONE]\n\n"
                    .to_string(),
            ))
            .unwrap();
        });
        let stalled = sse.expect("stalled").finish_decode(origin).expect("sample");
        assert_eq!(
            stalled.bursts,
            vec![
                DecodeBurst {
                    time_ms: 0.0,
                    visible_events: 1,
                },
                DecodeBurst {
                    time_ms: 20.0,
                    visible_events: 1,
                },
                DecodeBurst {
                    time_ms: 40.0,
                    visible_events: 1,
                },
                DecodeBurst {
                    time_ms: 110.0,
                    visible_events: 3,
                },
                DecodeBurst {
                    time_ms: 120.0,
                    visible_events: 1,
                },
                DecodeBurst {
                    time_ms: 140.0,
                    visible_events: 1,
                },
                DecodeBurst {
                    time_ms: 160.0,
                    visible_events: 1,
                },
                DecodeBurst {
                    time_ms: 180.0,
                    visible_events: 1,
                },
            ]
        );
        let stalled_ms = decode_step_ms(&[stalled]).expect("stalled step");
        assert!(
            (stalled_ms - 20.0).abs() < 1e-9,
            "mid-stream stall with catch-up gave {stalled_ms}"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn paused_decode_reader_enforces_exact_burst_join_window_boundary() {
        let tok_a = "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n";
        let tok_b = "data: {\"choices\":[{\"delta\":{\"content\":\"b\"}}]}\n\n";
        let tok_c = "data: {\"choices\":[{\"delta\":{\"content\":\"c\"}}]}\n\n";
        let done =
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":16,\"completion_tokens\":2}}\n\n\
             data: [DONE]\n\n";

        let (tx, rx) = mpsc::unbounded::<std::io::Result<&'static [u8]>>();
        tx.unbounded_send(Ok(tok_a.as_bytes())).unwrap();
        let origin = Instant::now();
        let (sse, ()) = tokio::join!(biased; read_decode_sse(rx), async move {
            tx.unbounded_send(Ok(tok_b.as_bytes())).unwrap();
            tx.unbounded_send(Ok(done.as_bytes())).unwrap();
            drop(tx);
            tokio::time::advance(BURST_JOIN_WINDOW - Duration::from_micros(1)).await;
        });
        let inside = sse.expect("inside").finish_decode(origin).expect("sample");
        assert_eq!(
            inside.bursts,
            vec![DecodeBurst {
                time_ms: 0.0,
                visible_events: 2,
            }],
            "chunk ready just before BURST_JOIN_WINDOW must join burst 0: {:?}",
            inside.bursts
        );

        let (tx, rx) = mpsc::unbounded::<std::io::Result<&'static [u8]>>();
        tx.unbounded_send(Ok(tok_a.as_bytes())).unwrap();
        let origin = Instant::now();
        let (sse, ()) = tokio::join!(biased; read_decode_sse(rx), async move {
            tx.unbounded_send(Ok(tok_b.as_bytes())).unwrap();
            tx.unbounded_send(Ok(done.as_bytes())).unwrap();
            drop(tx);
            tokio::time::advance(BURST_JOIN_WINDOW).await;
        });
        let at_edge = sse.expect("at edge").finish_decode(origin).expect("sample");
        assert_eq!(
            at_edge.bursts,
            vec![
                DecodeBurst {
                    time_ms: 0.0,
                    visible_events: 1,
                },
                DecodeBurst {
                    time_ms: 1.0,
                    visible_events: 1,
                },
            ],
            "chunk ready at exact BURST_JOIN_WINDOW must start a new burst: {:?}",
            at_edge.bursts
        );

        let (tx, rx) = mpsc::unbounded::<std::io::Result<&'static [u8]>>();
        tx.unbounded_send(Ok(tok_a.as_bytes())).unwrap();
        let origin = Instant::now();
        let (sse, ()) = tokio::join!(biased; read_decode_sse(rx), async move {
            tx.unbounded_send(Ok(tok_b.as_bytes())).unwrap();
            tokio::time::advance(Duration::from_micros(600)).await;
            tx.unbounded_send(Ok(tok_c.as_bytes())).unwrap();
            tokio::time::advance(Duration::from_micros(600)).await;
            tx.unbounded_send(Ok(done.as_bytes())).unwrap();
        });
        let chained = sse.expect("chained").finish_decode(origin).expect("sample");
        assert_eq!(
            chained.bursts,
            vec![
                DecodeBurst {
                    time_ms: 0.0,
                    visible_events: 2,
                },
                DecodeBurst {
                    time_ms: 1.2,
                    visible_events: 1,
                },
            ],
            "BURST_JOIN_WINDOW must be measured from burst start, not latest join: {:?}",
            chained.bursts
        );
    }

    #[tokio::test(start_paused = true)]
    async fn paused_prefill_reader_stamps_first_visible_token_and_ignores_later_delay() {
        let role_only =
            "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n";
        let tok_a = "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n";
        let tok_b = "data: {\"choices\":[{\"delta\":{\"content\":\"b\"}}]}\n\n";
        let done_two =
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":32,\"completion_tokens\":2}}\n\n\
             data: [DONE]\n\n";

        let (tx, rx) = mpsc::unbounded::<std::io::Result<&'static [u8]>>();
        let started = Instant::now();
        let (sse, ()) = tokio::join!(read_prefill_sse(rx), async move {
            tx.unbounded_send(Ok(role_only.as_bytes())).unwrap();
            tokio::time::sleep(Duration::from_millis(40)).await;
            tx.unbounded_send(Ok(tok_a.as_bytes())).unwrap();
            tokio::time::sleep(Duration::from_millis(300)).await;
            tx.unbounded_send(Ok(tok_b.as_bytes())).unwrap();
            tx.unbounded_send(Ok(done_two.as_bytes())).unwrap();
        });
        let (usage, ttft_ms) = sse.expect("prefill").finish(started).expect("finish");
        assert_eq!(usage, Some((32, 0)));
        assert!(
            (ttft_ms - 40.0).abs() < 1e-9,
            "expected TTFT=40.0ms (ignoring role-only and later 300ms delay), got {ttft_ms}"
        );

        let (tx, rx) = mpsc::unbounded::<std::io::Result<&'static [u8]>>();
        let started = Instant::now();
        let (sse, ()) = tokio::join!(read_prefill_sse(rx), async move {
            tx.unbounded_send(Ok(tok_a.as_bytes())).unwrap();
            tokio::time::sleep(Duration::from_millis(300)).await;
            tx.unbounded_send(Ok(tok_b.as_bytes())).unwrap();
            tx.unbounded_send(Ok(done_two.as_bytes())).unwrap();
        });
        let (_, zero_ttft) = sse
            .expect("immediate first")
            .finish(started)
            .expect("finish");
        assert!(
            zero_ttft.abs() < 1e-9,
            "immediate token 1 followed by 300ms delay gave {zero_ttft}ms"
        );

        let (tx, rx) = mpsc::unbounded::<std::io::Result<&'static [u8]>>();
        let started = Instant::now();
        let (sse, ()) = tokio::join!(read_prefill_sse(rx), async move {
            tx.unbounded_send(Ok(role_only.as_bytes())).unwrap();
            tokio::time::sleep(Duration::from_millis(300)).await;
            tx.unbounded_send(Ok(
                b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
            ))
            .unwrap();
            tokio::time::sleep(Duration::from_millis(100)).await;
            tx.unbounded_send(Ok(
                b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":32,\"completion_tokens\":1}}\n\n\
                  data: [DONE]\n\n",
            ))
            .unwrap();
        });
        let (_, stop_ttft) = sse.expect("stop fallback").finish(started).expect("finish");
        assert!(
            (stop_ttft - 300.0).abs() < 1e-9,
            "1-token finish_signal fallback gave {stop_ttft}ms"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn sse_stream_close_at_stamps_trailing_unterminated_event_with_given_instant() {
        let trailing = "data: [DONE]\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}";

        let origin = Instant::now();
        let mut sse = SseStream::default();
        sse.feed_bytes_at(trailing.as_bytes(), origin)
            .expect("feed trailing");
        assert!(sse.first_token.is_none());
        assert!(sse.bursts.is_empty());

        tokio::time::advance(Duration::from_millis(200)).await;
        let explicit = origin + Duration::from_millis(75);
        sse.close_at(explicit).expect("close_at flushes trailing");
        assert_eq!(sse.first_token, Some(explicit));
        assert_eq!(sse.bursts, vec![(explicit, 1)]);

        let origin = Instant::now();
        let mut sse_prefill = SseStream::default();
        sse_prefill
            .feed_bytes_at(trailing.as_bytes(), origin)
            .expect("feed trailing prefill");
        tokio::time::advance(Duration::from_millis(75)).await;
        let (_, ttft_ms) = sse_prefill.finish(origin).expect("finish closes at now");
        assert!(
            (ttft_ms - 75.0).abs() < 1e-9,
            "finish close() gave {ttft_ms}ms instead of 75.0ms"
        );

        let origin = Instant::now();
        let mut sse_decode = SseStream::default();
        sse_decode
            .feed_bytes_at(trailing.as_bytes(), origin)
            .expect("feed trailing decode");
        tokio::time::advance(Duration::from_millis(75)).await;
        let sample = sse_decode
            .finish_decode(origin)
            .expect("finish_decode closes at now");
        assert_eq!(
            sample.bursts,
            vec![DecodeBurst {
                time_ms: 75.0,
                visible_events: 1,
            }]
        );
    }

    #[test]
    fn calibrate_clock_does_not_panic_outside_tokio_runtime() {
        std::thread::spawn(|| {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_time()
                .start_paused(true)
                .build()
                .expect("build paused runtime");
            rt.block_on(async {
                tokio::time::advance(Duration::from_secs(10)).await;
            });
        })
        .join()
        .expect("paused runtime thread");

        let started = Instant::now();
        let mut sse = SseStream::default();
        sse.feed_bytes(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n\
              data: {\"choices\":[],\"usage\":{\"prompt_tokens\":16,\"completion_tokens\":2}}\n\n\
              data: [DONE]\n\n",
        )
        .expect("feed outside runtime");
        let (usage, _) = sse.finish(started).expect("finish outside runtime");
        assert_eq!(usage, Some((16, 0)));

        let origin = Instant::now();
        let mut dec = SseStream::default();
        dec.feed_bytes(b"data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n")
            .expect("feed burst 1");
        std::thread::sleep(Duration::from_millis(2));
        dec.feed_bytes(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"b\"}}]}\n\ndata: [DONE]\n\n",
        )
        .expect("feed burst 2");
        let sample = dec
            .finish_decode(origin)
            .expect("finish_decode outside runtime");
        assert_eq!(sample.bursts.len(), 2);
        assert!(
            sample.bursts[1].time_ms - sample.bursts[0].time_ms >= 2.0,
            "clock outside the runtime did not advance: {:?}",
            sample.bursts
        );
    }

    #[tokio::test]
    async fn driver_round_trips_against_in_process_realistic_http_worker() {
        const WANT: [(f64, f64); 3] = [(32.0, 10.0), (256.0, 130.0), (1024.0, 250.0)];
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let worker_timing = TimingModel::fitted(
            &Calibration::from_value(&json!({
                "prefill_table_ms": [[32, 10], [256, 130], [1024, 250]],
                "prefill_pass_ms": {"intercept_ms": 10.0, "ms_per_token": 0.25},
                "decode_ms": [1.0, 0.0, 0.0],
            }))
            .expect("valid worker calibration"),
        );
        let worker_cfg = Arc::new(Config {
            realistic: true,
            engine: EngineParams {
                timing: worker_timing,
                kv_capacity_tokens: 4096,
                ..EngineParams::default()
            },
            ..Config::default()
        });
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let server = http::serve_with_listener_until(worker_cfg, listener, async {
            let _ = stop_rx.await;
        });
        let cfg = CalibrateConfig {
            endpoint: format!("http://127.0.0.1:{port}"),
            model: "mock-model".into(),
            lengths: vec![32, 256, 1024],
            repeats: 3,
            answer_tokens: DEFAULT_ANSWER_TOKENS,
            decode_batches: None,
            decode_tokens: DEFAULT_DECODE_TOKENS,
            batched_prefill_batches: None,
            batched_prefill_length: DEFAULT_BATCHED_PREFILL_LENGTH,
            kv_capacity_tokens: Some(4096),
            timeout_secs: 30,
            chat_template_kwargs: None,
            seed: None,
        };
        let (mut log1, mut log2) = (Vec::new(), Vec::new());
        let ((), ((fit1, run1_ms), (fit2, run2_ms))) = tokio::join!(server, async {
            let t1 = Instant::now();
            let r1 = run(&cfg, &mut log1).await;
            let ms1 = t1.elapsed().as_secs_f64() * 1000.0;
            let t2 = Instant::now();
            let r2 = run(&cfg, &mut log2).await;
            let ms2 = t2.elapsed().as_secs_f64() * 1000.0;
            let _ = stop_tx.send(());
            ((r1, ms1), (r2, ms2))
        });
        let log_text = String::from_utf8(log1).expect("utf8 log");
        assert!(
            log_text
                .matches("falling back to requested prompt lengths")
                .count()
                <= 1,
            "fallback warning printed at most once: {log_text}"
        );
        let dir = tempfile::tempdir().expect("tempdir");
        let above_median = (cfg.repeats / 2 + 1) as f64;
        for (i, (fit, run_ms)) in [(fit1, run1_ms), (fit2, run2_ms)].into_iter().enumerate() {
            let fit = fit.expect("sweep");
            assert_eq!(
                fit.json["prefill_answer_tokens"],
                json!(DEFAULT_ANSWER_TOKENS)
            );
            let path = dir.path().join(format!("cal{i}.json"));
            std::fs::write(&path, serde_json::to_string_pretty(&fit.json).unwrap()).unwrap();
            let cal =
                Calibration::load(path.to_str().unwrap()).expect("Calibration::load succeeds");
            let TimingModel::Calibrated { table, .. } = TimingModel::fitted(&cal) else {
                panic!("expected Calibrated");
            };
            assert_eq!(table.len(), WANT.len(), "{table:?}");
            for (&(got_len, got_ms), &(want_len, min_ms)) in table.iter().zip(&WANT) {
                assert_eq!(got_len, want_len, "run {i}: {table:?}");
                assert!(
                    got_ms >= min_ms,
                    "run {i} len={want_len} TTFT {got_ms:.2}ms below configured {min_ms}ms: {table:?}"
                );
            }
            let min_total_ms: f64 = above_median * table.iter().map(|&(_, ms)| ms).sum::<f64>();
            assert!(
                min_total_ms <= run_ms + 1e-3,
                "run {i} medians imply >= {min_total_ms:.2}ms across repeats, exceeding run wall {run_ms:.2}ms: {table:?}"
            );
            assert_eq!(cal.kv_capacity_tokens, Some(4096));
        }
    }

    fn decode_cli(
        port: u16,
        batches: &str,
        tokens: usize,
        repeats: usize,
        seed: &str,
    ) -> CalibrateConfig {
        let tokens = tokens.to_string();
        let repeats = repeats.to_string();
        parse_cli(
            &format!("http://127.0.0.1:{port}"),
            &[
                "--lengths",
                "16,128",
                "--repeats",
                &repeats,
                "--answer-tokens",
                "2",
                "--decode-batches",
                batches,
                "--decode-tokens",
                &tokens,
                "--seed",
                seed,
            ],
        )
        .expect("decode cli")
    }

    async fn run_against_realistic_worker<C, Fut, T>(
        cal: &Calibration,
        max_running: usize,
        request_overhead_ms: f64,
        client: C,
    ) -> T
    where
        C: FnOnce(u16) -> Fut,
        Fut: std::future::Future<Output = T>,
    {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let worker_cfg = Arc::new(Config {
            realistic: true,
            engine: EngineParams {
                timing: TimingModel::fitted(cal),
                kv_capacity_tokens: 16_384,
                max_running,
                request_overhead_ms,
                ..EngineParams::default()
            },
            ..Config::default()
        });
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let server = http::serve_with_listener_until(worker_cfg, listener, async {
            let _ = stop_rx.await;
        });
        let ((), out) = tokio::join!(server, async {
            let res = client(port).await;
            let _ = stop_tx.send(());
            res
        });
        out
    }

    struct TimedLog {
        bytes: Vec<u8>,
        pending: Vec<u8>,
        last_boundary: Instant,
        prefill_walls: Vec<(usize, f64)>,
        decode_walls: Vec<(usize, usize, f64)>,
        batched_prefill_walls: Vec<(usize, usize, f64, f64, f64)>,
    }

    impl TimedLog {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                pending: Vec::new(),
                last_boundary: Instant::now(),
                prefill_walls: Vec::new(),
                decode_walls: Vec::new(),
                batched_prefill_walls: Vec::new(),
            }
        }

        fn text(&self) -> &str {
            std::str::from_utf8(&self.bytes).expect("utf8")
        }

        fn prefill_wall_ms(&self, len: usize) -> f64 {
            self.prefill_walls
                .iter()
                .find_map(|&(l, ms)| (l == len).then_some(ms))
                .unwrap_or_else(|| {
                    panic!(
                        "missing prefill wall for len={len}: {:?}",
                        self.prefill_walls
                    )
                })
        }

        fn decode_wall(&self, batch: usize) -> (usize, f64) {
            self.decode_walls
                .iter()
                .find_map(|&(b, valid, ms)| (b == batch).then_some((valid, ms)))
                .unwrap_or_else(|| {
                    panic!(
                        "missing decode wall for batch={batch}: {:?}",
                        self.decode_walls
                    )
                })
        }

        fn record_line(&mut self, line: &str, at: Instant) {
            if line.starts_with("seed=") {
                self.last_boundary = at;
            } else if let Some(rest) = line.strip_prefix("prefill len=") {
                if let Some(len) = rest.split_whitespace().next().and_then(|s| s.parse().ok()) {
                    let ms = at
                        .saturating_duration_since(self.last_boundary)
                        .as_secs_f64()
                        * 1000.0;
                    self.prefill_walls.push((len, ms));
                    self.last_boundary = at;
                }
            } else if let Some(rest) = line.strip_prefix("decode batch=") {
                if let (Some(batch), Some(valid)) = (
                    rest.split_whitespace().next().and_then(|s| s.parse().ok()),
                    rest.split_whitespace()
                        .find_map(|tok| tok.strip_prefix("repeats="))
                        .and_then(|r| r.split('/').next())
                        .and_then(|s| s.parse().ok()),
                ) {
                    let ms = at
                        .saturating_duration_since(self.last_boundary)
                        .as_secs_f64()
                        * 1000.0;
                    self.decode_walls.push((batch, valid, ms));
                    self.last_boundary = at;
                }
            } else if (line.starts_with("note: decode batch=") && line.contains(" skipped:"))
                || line.starts_with("batched_prefill ref ")
                || (line.starts_with("note: batched_prefill batch=") && line.contains(" skipped:"))
            {
                self.last_boundary = at;
            } else if let Some(rest) = line.strip_prefix("batched_prefill batch=") {
                let mut parts = rest.split_whitespace();
                let batch = parts.next().and_then(|s| s.parse::<usize>().ok());
                let total = rest
                    .split_whitespace()
                    .find_map(|tok| tok.strip_prefix("total_uncached="))
                    .and_then(|s| s.parse::<f64>().ok());
                let pass_ms = rest
                    .split_whitespace()
                    .find_map(|tok| tok.strip_prefix("pass_ms="))
                    .and_then(|s| s.parse::<f64>().ok());
                let valid = rest
                    .split_whitespace()
                    .find_map(|tok| tok.strip_prefix("repeats="))
                    .and_then(|r| r.split('/').next())
                    .and_then(|s| s.parse::<usize>().ok());
                if let (Some(batch), Some(total), Some(pass_ms), Some(valid)) =
                    (batch, total, pass_ms, valid)
                {
                    let wall_ms = at
                        .saturating_duration_since(self.last_boundary)
                        .as_secs_f64()
                        * 1000.0;
                    self.batched_prefill_walls
                        .push((batch, valid, total, pass_ms, wall_ms));
                    self.last_boundary = at;
                }
            }
        }
    }

    impl Write for TimedLog {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.bytes.extend_from_slice(buf);
            for &b in buf {
                if b == b'\n' {
                    let at = Instant::now();
                    let line = String::from_utf8_lossy(&self.pending).into_owned();
                    self.pending.clear();
                    self.record_line(&line, at);
                } else {
                    self.pending.push(b);
                }
            }
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    async fn timed_run(cfg: &CalibrateConfig) -> (Result<FitOutput>, TimedLog) {
        let mut log = TimedLog::new();
        let res = run(cfg, &mut log).await;
        (res, log)
    }

    fn wall_floor(repeats: usize, min_steps_per_repeat: usize) -> f64 {
        ((repeats / 2 + 1) * min_steps_per_repeat) as f64
    }

    fn assert_decode_batch_walls(
        label: &str,
        rows: &[(f64, f64)],
        log: &TimedLog,
        min_steps_per_repeat: usize,
    ) {
        for &(b, ms) in rows {
            let (valid, wall_ms) = log.decode_wall(b as usize);
            let min_ms = wall_floor(valid, min_steps_per_repeat) * ms;
            assert!(
                min_ms <= wall_ms + 1e-3,
                "{label} batch={b} step median implies >= {min_ms:.2}ms across {valid} valid repeats, exceeding batch wall {wall_ms:.2}ms: {rows:?}"
            );
        }
    }

    fn decode_table_from_fit(fit: &FitOutput) -> Vec<(f64, f64)> {
        let cal = Calibration::from_value(&fit.json).expect("loads");
        let TimingModel::Calibrated {
            decode_table: Some(rows),
            ..
        } = TimingModel::fitted(&cal)
        else {
            panic!("expected Calibrated with decode_table: {}", fit.json);
        };
        rows
    }

    #[tokio::test]
    async fn decode_sweep_round_trips_both_directions_against_realistic_http_worker() {
        const WANT: [(f64, f64); 3] = [(1.0, 12.0), (2.0, 40.0), (4.0, 80.0)];
        const TOKENS: usize = 9;
        const REPEATS: usize = 3;
        let source = Calibration::from_value(&json!({
            "prefill_table_ms": [[16, 10], [128, 25]],
            "decode_table_vs_batch_ms": [[1, 15.0], [2, 50.0], [4, 100.0]],
            "kv_capacity_tokens": 16_384,
        }))
        .expect("valid source calibration");

        let (fit1, log1) = run_against_realistic_worker(&source, 16, 80.0, |port| async move {
            timed_run(&decode_cli(port, "1,2,4", TOKENS, REPEATS, "11")).await
        })
        .await;
        let fit1 = fit1.expect("forward decode sweep");
        assert!(fit1.json.get("decode_fit_vs_utilisation_ms").is_none());

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("cal.json");
        std::fs::write(&path, serde_json::to_string_pretty(&fit1.json).unwrap()).unwrap();
        let loaded = Calibration::load(path.to_str().unwrap()).expect("Calibration::load succeeds");
        let rows1 = decode_table_from_fit(&fit1);
        let (fit2, log2) = run_against_realistic_worker(&loaded, 16, 0.0, |port| async move {
            timed_run(&decode_cli(port, "1,2,4", TOKENS, REPEATS, "19")).await
        })
        .await;
        let fit2 = fit2.expect("reverse decode sweep");
        let rows2 = decode_table_from_fit(&fit2);

        for (dir_label, rows, log) in [("forward", &rows1, &log1), ("reverse", &rows2, &log2)] {
            assert_eq!(rows.len(), WANT.len(), "{dir_label}: {rows:?}");
            for (&(gb, gms), &(wb, lo)) in rows.iter().zip(&WANT) {
                assert_eq!(gb, wb);
                assert!(
                    gms >= lo,
                    "{dir_label} batch={wb}: got {gms:.2}ms, expected >= {lo}ms"
                );
            }
            assert_decode_batch_walls(dir_label, rows, log, 1);
        }
        for (&(b1, ms1), &(b2, ms2)) in rows1.iter().zip(&rows2) {
            assert_eq!(b1, b2);
            assert!(
                ms2 >= ms1 * 0.8 && ms2 <= ms1 * 2.0 + 15.0,
                "reverse batch={b1} diverged from forward: fwd={ms1:.2}ms rev={ms2:.2}ms"
            );
        }
    }

    #[tokio::test]
    async fn decode_sweep_skips_batches_above_running_limit_and_omits_table_below_two() {
        const CAP2_TOKENS: usize = 8;
        const CAP2_REPEATS: usize = 3;
        const CAP2_MIN_BATCH1_MS: f64 = 12.0;
        const CAP2_MIN_BATCH2_MS: f64 = 40.0;
        let source = Calibration::from_value(&json!({
            "prefill_table_ms": [[16, 10], [128, 25]],
            "decode_table_vs_batch_ms": [[1, 15.0], [2, 50.0], [4, 100.0]],
        }))
        .expect("valid source calibration");

        let (fit_two, log_two) = run_against_realistic_worker(&source, 2, 0.0, |port| async move {
            timed_run(&decode_cli(port, "1,2,4", CAP2_TOKENS, CAP2_REPEATS, "23")).await
        })
        .await;
        let fit_two = fit_two.expect("cap=2 sweep succeeds");
        assert!(
            fit_two.decode_failure.is_none(),
            "{:?}",
            fit_two.decode_failure
        );
        assert!(
            log_two.text().contains("decode batch=4 skipped")
                && log_two
                    .text()
                    .contains("streams did not overlap during decode"),
            "{}",
            log_two.text()
        );
        let dir = tempfile::tempdir().expect("tempdir");
        write_fit_output(&dir.path().join("cap2.json"), &fit_two, &mut Vec::new())
            .expect("cap=2 write succeeds");
        let rows = decode_table_from_fit(&fit_two);
        assert_eq!(rows.len(), 2, "{rows:?}");
        assert_eq!((rows[0].0, rows[1].0), (1.0, 2.0));
        assert!(
            rows[0].1 >= CAP2_MIN_BATCH1_MS && rows[1].1 >= CAP2_MIN_BATCH2_MS,
            "{rows:?}"
        );
        assert_decode_batch_walls("cap=2", &rows, &log_two, 1);

        let (fit_one, log_one) = run_against_realistic_worker(&source, 1, 0.0, |port| async move {
            let mut log = Vec::new();
            let res = run(&decode_cli(port, "1,2", 12, 2, "29"), &mut log).await;
            (res, String::from_utf8(log).expect("utf8"))
        })
        .await;
        let fit_one = fit_one.expect("cap=1 keeps prefill results");
        assert!(fit_one.json.get("decode_table_vs_batch_ms").is_none());
        assert!(fit_one.json.get("decode_fit_vs_utilisation_ms").is_some());
        assert!(fit_one.decode_failure.is_some());
        assert!(
            log_one.contains("decode batch=2 skipped")
                && log_one.contains("streams did not overlap during decode")
                && log_one.contains("omitted decode_table_vs_batch_ms"),
            "{log_one}"
        );
        let cap1_path = dir.path().join("cap1.json");
        let write_err = write_fit_output(&cap1_path, &fit_one, &mut Vec::new())
            .unwrap_err()
            .to_string();
        assert!(
            write_err.contains("kept 1 of 2")
                && write_err.contains("holds no decode_table_vs_batch_ms"),
            "{write_err}"
        );
        Calibration::load(cap1_path.to_str().unwrap())
            .expect("written prefill-only file still loads");

        let (collapsed, collapsed_log) = run_with_sse_stub(
            |_| {
                let (first, rest) = sse_parts(
                    2,
                    "length",
                    "{\"prompt_tokens\":32,\"completion_tokens\":2}",
                );
                (first, rest, Duration::ZERO, Duration::ZERO)
            },
            |port| async move {
                let mut log = Vec::new();
                let res = run(&decode_cli(port, "1,2", 8, 1, "31"), &mut log).await;
                (res, String::from_utf8(log).expect("utf8"))
            },
        )
        .await;
        let collapsed = collapsed.expect("collapsed prefill still yields FitOutput");
        assert!(collapsed.json.get("decode_table_vs_batch_ms").is_none());
        assert!(collapsed.decode_failure.is_some());
        assert!(
            collapsed_log.contains("skipped decode sweep"),
            "{collapsed_log}"
        );
        let collapsed_path = dir.path().join("collapsed.json");
        let collapsed_err = write_fit_output(&collapsed_path, &collapsed, &mut Vec::new())
            .unwrap_err()
            .to_string();
        assert!(
            collapsed_err.contains("fewer than 2 distinct uncached lengths")
                && collapsed_err.contains("holds no decode_table_vs_batch_ms"),
            "{collapsed_err}"
        );
        Calibration::load(collapsed_path.to_str().unwrap())
            .expect("collapsed-prefill file still loads");
    }

    fn assert_batched_prefill_live_line(
        label: &str,
        want_intercept: f64,
        want_slope: f64,
        expected_batches: &[(usize, f64)],
        fit: &FitOutput,
        log: &TimedLog,
    ) {
        assert_eq!(fit.batched_prefill_failure, None, "{label}: {}", log.text());
        assert!(
            log.text()
                .contains("batched_prefill ref total_uncached=256 "),
            "{label}: reference pass missing: {}",
            log.text()
        );
        let loaded =
            Calibration::from_value(&fit.json).expect("fitted calibration loads back into engine");
        let (got_intercept, got_slope) = loaded.prefill_pass.expect("prefill_pass_ms present");
        let got_batches: Vec<(usize, f64)> = log
            .batched_prefill_walls
            .iter()
            .map(|&(b, _, total, _, _)| (b, total))
            .collect();
        assert_eq!(
            got_batches,
            expected_batches,
            "{label}: unexpected kept batches: {}",
            log.text()
        );
        for &(batch, valid, total, pass_ms, wall_ms) in &log.batched_prefill_walls {
            let min_wall = ((valid / 2 + 1) as f64) * pass_ms;
            assert!(
                min_wall <= wall_ms + 1.0,
                "{label} batch={batch}: pass median {pass_ms:.2}ms implies >= {min_wall:.2}ms across {valid} valid repeats, exceeding wall {wall_ms:.2}ms"
            );
            let true_ms = want_intercept + want_slope * total;
            let fitted_ms = got_intercept + got_slope * total;
            assert!(
                fitted_ms >= 0.4 * true_ms && fitted_ms <= wall_ms,
                "{label} batch={batch} total={total}: fitted {fitted_ms:.2}ms outside [{:.2}, {wall_ms:.2}] (true {true_ms:.2}ms, line=({got_intercept:.3}, {got_slope:.6}))",
                0.4 * true_ms,
            );
        }
        assert!(got_slope > 0.0, "{label}: non-positive slope {got_slope}");
        let x_min = expected_batches.first().unwrap().1;
        let x_max = expected_batches.last().unwrap().1;
        let got_span = got_slope * (x_max - x_min);
        let want_span = want_slope * (x_max - x_min);
        assert!(
            got_span >= 0.4 * want_span,
            "{label}: fitted span {got_span:.2}ms across [{x_min}, {x_max}] below 40% of {want_span:.2}ms (line=({got_intercept:.3}, {got_slope:.6}))"
        );
    }

    #[tokio::test]
    async fn batched_prefill_sweep_recovers_line_against_unpaused_realistic_worker() {
        for (want_intercept, want_slope) in [(20.0, 0.08), (-15.0, 0.09)] {
            let cal = Calibration::from_value(&json!({
                "prefill_table_ms": [[32, 12.0], [512, 50.0], [4096, 150.0]],
                "prefill_pass_ms": {"intercept_ms": want_intercept, "ms_per_token": want_slope},
                "decode_ms": [2.0, 0.0, 0.0],
            }))
            .expect("valid worker calibration");
            let (fit, log) = run_against_realistic_worker(&cal, 64, 0.0, |port| async move {
                let cfg = parse_cli(
                    &format!("http://127.0.0.1:{port}"),
                    &[
                        "--lengths",
                        "64,512",
                        "--repeats",
                        "5",
                        "--answer-tokens",
                        "2",
                        "--batched-prefill-batches",
                        "2,4,8",
                        "--batched-prefill-length",
                        "256",
                        "--seed",
                        "7",
                    ],
                )
                .expect("batched cli");
                timed_run(&cfg).await
            })
            .await;
            let fit = fit.expect("batched prefill sweep succeeds");
            assert_batched_prefill_live_line(
                &format!("unpaused({want_intercept},{want_slope})"),
                want_intercept,
                want_slope,
                &[(2, 512.0), (4, 1024.0), (8, 2048.0)],
                &fit,
                &log,
            );
        }
    }

    #[tokio::test]
    async fn batched_prefill_sweep_drops_split_bursts_above_running_limit_and_omits_line() {
        let cal = Calibration::from_value(&json!({
            "prefill_table_ms": [[32, 12.0], [512, 50.0], [4096, 150.0]],
            "prefill_pass_ms": {"intercept_ms": 20.0, "ms_per_token": 0.08},
            "decode_ms": [2.0, 0.0, 0.0],
        }))
        .expect("valid worker calibration");
        let (fit, log) = run_against_realistic_worker(&cal, 2, 0.0, |port| async move {
            let cfg = parse_cli(
                &format!("http://127.0.0.1:{port}"),
                &[
                    "--lengths",
                    "64,512",
                    "--repeats",
                    "5",
                    "--answer-tokens",
                    "2",
                    "--batched-prefill-batches",
                    "2,4,8",
                    "--batched-prefill-length",
                    "256",
                    "--seed",
                    "11",
                ],
            )
            .expect("batched cli");
            let mut log = Vec::new();
            let res = run(&cfg, &mut log).await;
            (res, String::from_utf8(log).expect("utf8"))
        })
        .await;
        let fit = fit.expect("sweep returns FitOutput even when < 2 burst sizes survive");
        assert!(fit.json.get("prefill_pass_ms").is_none(), "{log}");
        assert!(
            log.contains("batched_prefill batch=2 total_uncached=")
                && log.contains("note: batched_prefill batch=4 skipped:")
                && log.contains("split across passes")
                && log.contains("omitted prefill_pass_ms"),
            "{log}"
        );
        let dir = tempfile::tempdir().expect("tempdir");
        let out_path = dir.path().join("split.json");
        let err = write_fit_output(&out_path, &fit, &mut Vec::new())
            .unwrap_err()
            .to_string();
        assert!(err.contains("holds no prefill_pass_ms"), "{err}");
        Calibration::load(out_path.to_str().unwrap()).expect("fallback calibration still loads");

        let cal_15 = Calibration::from_value(&json!({
            "prefill_table_ms": [[32, 15.0], [256, 30.0], [1024, 60.0], [4096, 150.0]],
            "prefill_pass_ms": {"intercept_ms": 20.0, "ms_per_token": 0.04},
            "decode_ms": [2.0, 0.0, 0.0],
        }))
        .expect("valid 15+1 calibration");
        let (fit_15, log_15) = run_against_realistic_worker(&cal_15, 15, 0.0, |port| async move {
            let cfg = parse_cli(
                &format!("http://127.0.0.1:{port}"),
                &[
                    "--lengths",
                    "64,1024",
                    "--repeats",
                    "5",
                    "--answer-tokens",
                    "2",
                    "--batched-prefill-batches",
                    "2,4,8,16",
                    "--batched-prefill-length",
                    "256",
                    "--seed",
                    "13",
                ],
            )
            .expect("15+1 cli");
            timed_run(&cfg).await
        })
        .await;
        let fit_15 = fit_15.expect("15+1 sweep succeeds on surviving k=2,4,8");
        assert!(
            log_15
                .text()
                .contains("note: batched_prefill batch=16 skipped:")
                && log_15.text().contains("split across passes"),
            "k=16 (15+1) must be dropped: {}",
            log_15.text()
        );
        assert_batched_prefill_live_line(
            "15+1 drop",
            20.0,
            0.04,
            &[(2, 512.0), (4, 1024.0), (8, 2048.0)],
            &fit_15,
            &log_15,
        );
    }

    #[tokio::test]
    async fn batched_prefill_sweep_drops_shared_opener_pass_when_queued_together() {
        let cal = Calibration::from_value(&json!({
            "prefill_table_ms": [[32, 15.0], [256, 30.0], [1024, 60.0]],
            "prefill_pass_ms": {"intercept_ms": 20.0, "ms_per_token": 0.04},
            "decode_ms": [2.0, 0.0, 0.0],
        }))
        .expect("valid calibration");
        let wave = run_against_realistic_worker(&cal, 64, 0.0, |port| async move {
            let name = format!("http:{port}");
            let find_deadline = Instant::now() + Duration::from_secs(10);
            let engine = loop {
                if let Some(eng) = crate::engine::fleet_engines()
                    .into_iter()
                    .find(|e| e.name() == name)
                {
                    break eng;
                }
                assert!(
                    Instant::now() < find_deadline,
                    "engine {name} never registered in fleet_engines"
                );
                tokio::time::sleep(Duration::from_millis(5)).await;
            };
            engine.pause();
            let timeout = Duration::from_secs(30);
            let client = http_client(timeout).expect("http client");
            let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
            let cfg = stub_cfg(port, vec![64, 1024], 3, 2);
            let opener = chat_body(&cfg, unique_prompt(9, 1, 1024), 1);
            let burst: Vec<Value> = (0..4)
                .map(|i| chat_body(&cfg, unique_prompt(9, i + 2, 256), 2))
                .collect();
            let wave_fut = stream_batched_prefill_wave(
                &client,
                &url,
                &opener,
                &burst,
                Duration::from_millis(5),
                timeout,
            );
            let release_fut = async {
                let ops = crate::admin_ops::AdminOps::find(&name)
                    .expect("worker registered in AdminOps");
                let deadline = Instant::now() + Duration::from_secs(10);
                loop {
                    let received = ops.requests();
                    if received >= 5 {
                        tokio::time::sleep(Duration::from_millis(20)).await;
                        engine.resume();
                        return;
                    }
                    assert!(
                        Instant::now() < deadline,
                        "expected 5 received requests (opener + 4 burst), last saw requests={received}"
                    );
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            };
            let (wave, ()) = tokio::join!(wave_fut, release_fut);
            wave.expect("paused shared-pass HTTP wave completed")
        })
        .await;
        let err = batched_prefill_point(&wave, 256, 30.0)
            .expect_err("burst queued into opener's pass must be refused");
        assert!(
            err.contains("shared opener pass") || err.contains("launching before opener"),
            "unexpected refusal: {err}"
        );
    }

    #[tokio::test]
    async fn batched_prefill_wave_records_started_and_first_timestamps_from_wave_origin() {
        let cal = Calibration::from_value(&json!({
            "prefill_table_ms": [[32, 10.0], [256, 30.0], [1024, 240.0]],
            "prefill_pass_ms": {"intercept_ms": 20.0, "ms_per_token": 0.04},
            "decode_ms": [2.0, 0.0, 0.0],
        }))
        .expect("valid calibration");
        run_against_realistic_worker(&cal, 64, 0.0, |port| async move {
            let ops = crate::admin_ops::AdminOps::find(&format!("http:{port}"))
                .expect("worker registered in AdminOps");
            let timeout = Duration::from_secs(30);
            let client = http_client(timeout).expect("http client");
            let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
            let cfg = stub_cfg(port, vec![32, 1024], 3, 2);

            let before = ops.requests();
            let short_opener = chat_body(&cfg, unique_prompt(21, 1, 32), 1);
            let late_burst: Vec<Value> = (0..2)
                .map(|i| chat_body(&cfg, unique_prompt(21, i + 2, 256), 2))
                .collect();
            let late_wave = stream_batched_prefill_wave(
                &client,
                &url,
                &short_opener,
                &late_burst,
                Duration::from_secs(10),
                timeout,
            )
            .await
            .expect("late-launch live wave");
            assert_eq!(
                ops.requests() - before,
                1,
                "opener ending inside lead must send 0 burst requests"
            );
            assert!(late_wave.opener_finished_before_burst);
            assert!(
                late_wave.opener_first_ms > 0.0,
                "early opener must keep its measured first-token time, got {}",
                late_wave.opener_first_ms
            );
            assert!(late_wave.burst.is_empty());
            let late_ref_err = batched_prefill_ref_sample(&late_wave, 256)
                .expect_err("reference path must refuse opener-finished-early wave");
            assert_eq!(
                late_ref_err,
                "reference did not finish launching before opener completed"
            );
            let late_err = batched_prefill_point(&late_wave, 256, 30.0)
                .expect_err("burst path must refuse opener-finished-early wave");
            assert_eq!(
                late_err,
                "burst did not finish launching before opener completed"
            );

            let mut clean_waves = 0usize;
            let mut nonce = 100u64;
            for _ in 0..5 {
                nonce += 1;
                let opener = chat_body(&cfg, unique_prompt(21, nonce, 1024), 1);
                let burst: Vec<Value> = (0..2)
                    .map(|_| {
                        nonce += 1;
                        chat_body(&cfg, unique_prompt(21, nonce, 256), 2)
                    })
                    .collect();
                let wave = stream_batched_prefill_wave(
                    &client,
                    &url,
                    &opener,
                    &burst,
                    Duration::from_millis(120),
                    timeout,
                )
                .await
                .expect("clean live wave");
                let ordered = !wave.opener_finished_before_burst
                    && wave.burst.iter().all(|s| {
                        s.started_ms >= 100.0
                            && s.started_ms < wave.opener_first_ms
                            && wave.opener_first_ms < s.first_ms
                    });
                if ordered {
                    if let Ok((total, _, false)) = batched_prefill_point(&wave, 256, 30.0) {
                        if (total - 512.0).abs() < 1e-9 {
                            clean_waves += 1;
                        }
                    }
                }
            }
            assert!(
                clean_waves >= 3,
                "expected at least 3/5 clean ordered waves with started_ms >= 100 < opener_first_ms < first_ms, got {clean_waves}"
            );
        })
        .await;
    }

    #[tokio::test]
    async fn opener_before_prefers_ready_opener_over_ready_lead() {
        for i in 0..64u8 {
            assert_eq!(
                opener_before(std::future::ready(i), std::future::ready(())).await,
                Some(i),
                "tie must prefer opener on iteration {i}"
            );
        }
        assert_eq!(
            opener_before(std::future::pending::<u8>(), std::future::ready(())).await,
            None
        );
    }

    #[tokio::test]
    #[expect(clippy::disallowed_methods)]
    async fn batched_prefill_wave_races_opener_against_lead_and_drains_dispatched_burst() {
        let timeout = Duration::from_secs(30);
        let client = http_client(timeout).expect("http client");

        // Case (a): opener returns 503 status immediately and holds body past lead -> cancel burst at status line.
        let listener_a = TcpListener::bind("127.0.0.1:0").await.expect("bind a");
        let port_a = listener_a.local_addr().unwrap().port();
        let seen_a = Arc::new(AtomicUsize::new(0));
        let seen_a_srv = Arc::clone(&seen_a);
        let (stop_a_tx, mut stop_a_rx) = oneshot::channel::<()>();
        let srv_a = tokio::spawn(async move {
            let mut conns = Vec::new();
            loop {
                tokio::select! {
                    _ = &mut stop_a_rx => break,
                    Ok((mut s, _)) = listener_a.accept() => {
                        let seen = Arc::clone(&seen_a_srv);
                        conns.push(tokio::spawn(async move {
                            let _ = read_http_json_body(&mut s).await;
                            seen.fetch_add(1, AtomicOrdering::SeqCst);
                            let _ = s.write_all(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 4\r\nConnection: close\r\n\r\n").await;
                            let _ = s.flush().await;
                            tokio::time::sleep(Duration::from_millis(1_700)).await;
                            let _ = s.write_all(b"slow").await;
                        }));
                    }
                }
            }
            for h in conns {
                let _ = h.await;
            }
        });
        let cfg_a = stub_cfg(port_a, vec![32, 128], 1, 2);
        let opener_a = chat_body(&cfg_a, unique_prompt(31, 1, 32), 1);
        let burst_a: Vec<Value> = (0..4)
            .map(|i| chat_body(&cfg_a, unique_prompt(31, i + 2, 32), 2))
            .collect();
        let err_a = stream_batched_prefill_wave(
            &client,
            &format!("http://127.0.0.1:{port_a}/v1/chat/completions"),
            &opener_a,
            &burst_a,
            Duration::from_millis(1_500),
            timeout,
        )
        .await
        .expect_err("immediate opener 503 status must fail wave");
        let _ = stop_a_tx.send(());
        let _ = srv_a.await;
        assert_eq!(err_a.to_string(), "HTTP 503: slow");
        assert_eq!(
            seen_a.load(AtomicOrdering::SeqCst),
            1,
            "must send 0 burst requests when opener returns 503 status before lead ends"
        );

        // Case (c): opener fails AFTER burst is dispatched -> drain entire burst and return opener error.
        use tokio::sync::watch;

        let listener_c = TcpListener::bind("127.0.0.1:0").await.expect("bind c");
        let port_c = listener_c.local_addr().unwrap().port();
        let seen_c = Arc::new(AtomicUsize::new(0));
        let drained_c = Arc::new(AtomicUsize::new(0));
        let burst_arrived = Arc::new(tokio::sync::Notify::new());
        let (opener_sent_tx, mut opener_sent_rx) = watch::channel(false);
        let (release_burst_tx, release_burst_rx) = watch::channel(false);
        let seen_c_srv = Arc::clone(&seen_c);
        let drained_c_srv = Arc::clone(&drained_c);
        let arrived_srv = Arc::clone(&burst_arrived);
        let (stop_c_tx, mut stop_c_rx) = oneshot::channel::<()>();
        let srv_c = tokio::spawn(async move {
            let mut conns = Vec::new();
            loop {
                tokio::select! {
                    _ = &mut stop_c_rx => break,
                    Ok((mut s, _)) = listener_c.accept() => {
                        let seen = Arc::clone(&seen_c_srv);
                        let drained = Arc::clone(&drained_c_srv);
                        let arrived = Arc::clone(&arrived_srv);
                        let opener_sent = opener_sent_tx.clone();
                        let mut release_burst = release_burst_rx.clone();
                        conns.push(tokio::spawn(async move {
                            let _ = read_http_json_body(&mut s).await;
                            let idx = seen.fetch_add(1, AtomicOrdering::SeqCst);
                            if idx == 0 {
                                let _ = tokio::time::timeout(Duration::from_secs(10), async {
                                    while seen.load(AtomicOrdering::SeqCst) < 3 {
                                        arrived.notified().await;
                                    }
                                }).await;
                                let _ = s.write_all(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 4\r\nConnection: close\r\n\r\nlate").await;
                                let _ = s.flush().await;
                                let _ = s.shutdown().await;
                                let _ = opener_sent.send(true);
                            } else {
                                if seen.load(AtomicOrdering::SeqCst) >= 3 {
                                    arrived.notify_waiters();
                                }
                                let _ = release_burst.wait_for(|&go| go).await;
                                let body = "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\ndata: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":32,\"completion_tokens\":1}}\n\ndata: [DONE]\n\n";
                                let hdr = format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
                                let _ = s.write_all(hdr.as_bytes()).await;
                                if s.write_all(body.as_bytes()).await.is_ok() {
                                    drained.fetch_add(1, AtomicOrdering::SeqCst);
                                }
                                let _ = s.shutdown().await;
                            }
                        }));
                    }
                }
            }
            for h in conns {
                let _ = h.await;
            }
        });
        let cfg_c = stub_cfg(port_c, vec![32, 128], 1, 2);
        let opener_c = chat_body(&cfg_c, unique_prompt(32, 1, 32), 1);
        let burst_c: Vec<Value> = (0..2)
            .map(|i| chat_body(&cfg_c, unique_prompt(32, i + 2, 32), 2))
            .collect();
        let url_c = format!("http://127.0.0.1:{port_c}/v1/chat/completions");
        let wave_fut = stream_batched_prefill_wave(
            &client,
            &url_c,
            &opener_c,
            &burst_c,
            Duration::from_millis(5),
            timeout,
        );
        tokio::pin!(wave_fut);
        let early_exit = tokio::select! {
            res = &mut wave_fut => Some(res),
            res = tokio::time::timeout(Duration::from_secs(10), opener_sent_rx.wait_for(|&sent| sent)) => {
                res.expect("opener 503 written within 10s").expect("opener_sent watch");
                None
            }
        };
        assert!(
            early_exit.is_none(),
            "wave returned before burst responses were released: {early_exit:?}"
        );
        // Correct code cannot return while burst responses are held, so a stall cannot fail this check.
        let held = tokio::time::timeout(Duration::from_millis(300), &mut wave_fut).await;
        assert!(
            held.is_err(),
            "wave returned on late opener 503 while burst responses were still held: {held:?}"
        );
        let _ = release_burst_tx.send(true);
        let err_c = wave_fut
            .await
            .expect_err("late opener 503 must return opener error");
        let _ = stop_c_tx.send(());
        let _ = srv_c.await;
        assert_eq!(err_c.to_string(), "HTTP 503: late");
        assert_eq!(seen_c.load(AtomicOrdering::SeqCst), 3);
        assert_eq!(
            drained_c.load(AtomicOrdering::SeqCst),
            2,
            "dispatched burst must be drained before returning late opener error"
        );
    }

    #[tokio::test]
    #[expect(clippy::disallowed_methods)]
    async fn batched_prefill_wave_enforces_opener_send_stream_and_error_body_timeouts() {
        use tokio::sync::watch;

        let client = http_client(Duration::from_secs(30)).expect("http client");
        let outer = Duration::from_secs(10);

        // 1) Opener send hangs (accepts request, never writes response) -> times out, 0 burst sent.
        let l1 = TcpListener::bind("127.0.0.1:0").await.expect("bind 1");
        let p1 = l1.local_addr().unwrap().port();
        let seen1 = Arc::new(AtomicUsize::new(0));
        let (hold1_tx, hold1_rx) = watch::channel(false);
        let (stop1_tx, mut stop1_rx) = oneshot::channel::<()>();
        let seen1_s = Arc::clone(&seen1);
        let srv1 = tokio::spawn(async move {
            let mut conns = Vec::new();
            loop {
                tokio::select! {
                    _ = &mut stop1_rx => break,
                    Ok((mut s, _)) = l1.accept() => {
                        let (seen, mut hold) = (Arc::clone(&seen1_s), hold1_rx.clone());
                        conns.push(tokio::spawn(async move {
                            let _ = read_http_json_body(&mut s).await;
                            seen.fetch_add(1, AtomicOrdering::SeqCst);
                            let _ = hold.wait_for(|&done| done).await;
                        }));
                    }
                }
            }
            for h in conns {
                let _ = h.await;
            }
        });
        let cfg1 = stub_cfg(p1, vec![32, 128], 1, 2);
        let opener1 = chat_body(&cfg1, unique_prompt(41, 1, 32), 1);
        let burst1: Vec<Value> = (0..2)
            .map(|i| chat_body(&cfg1, unique_prompt(41, i + 2, 32), 2))
            .collect();
        let err1 = tokio::time::timeout(
            outer,
            stream_batched_prefill_wave(
                &client,
                &format!("http://127.0.0.1:{p1}/v1/chat/completions"),
                &opener1,
                &burst1,
                Duration::from_secs(5),
                Duration::from_millis(80),
            ),
        )
        .await
        .expect("opener send timeout must fire within outer limit")
        .expect_err("stalled opener send must return Err");
        let _ = hold1_tx.send(true);
        let _ = stop1_tx.send(());
        let _ = srv1.await;
        assert!(err1.to_string().contains("timed out"), "{err1:#}");
        assert!(
            seen1.load(AtomicOrdering::SeqCst) <= 1,
            "stalled opener send must send 0 burst requests, saw {}",
            seen1.load(AtomicOrdering::SeqCst)
        );

        // 2) Opener returns 200 SSE headers and stalls stream -> times out.
        let l2 = TcpListener::bind("127.0.0.1:0").await.expect("bind 2");
        let p2 = l2.local_addr().unwrap().port();
        let (hold2_tx, hold2_rx) = watch::channel(false);
        let (stop2_tx, mut stop2_rx) = oneshot::channel::<()>();
        let srv2 = tokio::spawn(async move {
            let mut conns = Vec::new();
            loop {
                tokio::select! {
                    _ = &mut stop2_rx => break,
                    Ok((mut s, _)) = l2.accept() => {
                        let mut hold = hold2_rx.clone();
                        conns.push(tokio::spawn(async move {
                            let _ = read_http_json_body(&mut s).await;
                            let _ = s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n").await;
                            let _ = s.flush().await;
                            let _ = hold.wait_for(|&done| done).await;
                        }));
                    }
                }
            }
            for h in conns {
                let _ = h.await;
            }
        });
        let cfg2 = stub_cfg(p2, vec![32, 128], 1, 2);
        let opener2 = chat_body(&cfg2, unique_prompt(42, 1, 32), 1);
        let burst2: Vec<Value> = (0..2)
            .map(|i| chat_body(&cfg2, unique_prompt(42, i + 2, 32), 2))
            .collect();
        let err2 = tokio::time::timeout(
            outer,
            stream_batched_prefill_wave(
                &client,
                &format!("http://127.0.0.1:{p2}/v1/chat/completions"),
                &opener2,
                &burst2,
                Duration::from_secs(5),
                Duration::from_millis(80),
            ),
        )
        .await
        .expect("opener stream timeout must fire within outer limit")
        .expect_err("stalled opener SSE stream must return Err");
        let _ = hold2_tx.send(true);
        let _ = stop2_tx.send(());
        let _ = srv2.await;
        assert!(err2.to_string().contains("timed out"), "{err2:#}");

        // 3) Opener returns 503 status inside lead and stalls error body -> bounded by deadline, 1 request.
        let l3 = TcpListener::bind("127.0.0.1:0").await.expect("bind 3");
        let p3 = l3.local_addr().unwrap().port();
        let seen3 = Arc::new(AtomicUsize::new(0));
        let (hold3_tx, hold3_rx) = watch::channel(false);
        let (stop3_tx, mut stop3_rx) = oneshot::channel::<()>();
        let seen3_s = Arc::clone(&seen3);
        let srv3 = tokio::spawn(async move {
            let mut conns = Vec::new();
            loop {
                tokio::select! {
                    _ = &mut stop3_rx => break,
                    Ok((mut s, _)) = l3.accept() => {
                        let (seen, mut hold) = (Arc::clone(&seen3_s), hold3_rx.clone());
                        conns.push(tokio::spawn(async move {
                            let _ = read_http_json_body(&mut s).await;
                            seen.fetch_add(1, AtomicOrdering::SeqCst);
                            let _ = s.write_all(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 64\r\nConnection: close\r\n\r\npart").await;
                            let _ = s.flush().await;
                            let _ = hold.wait_for(|&done| done).await;
                        }));
                    }
                }
            }
            for h in conns {
                let _ = h.await;
            }
        });
        let cfg3 = stub_cfg(p3, vec![32, 128], 1, 2);
        let opener3 = chat_body(&cfg3, unique_prompt(43, 1, 32), 1);
        let burst3: Vec<Value> = (0..2)
            .map(|i| chat_body(&cfg3, unique_prompt(43, i + 2, 32), 2))
            .collect();
        let err3 = tokio::time::timeout(
            outer,
            stream_batched_prefill_wave(
                &client,
                &format!("http://127.0.0.1:{p3}/v1/chat/completions"),
                &opener3,
                &burst3,
                Duration::from_secs(5),
                Duration::from_millis(2_200),
            ),
        )
        .await
        .expect("early 503 error body timeout must fire within outer limit")
        .expect_err("early 503 with stalled body must return Err");
        let _ = hold3_tx.send(true);
        let _ = stop3_tx.send(());
        let _ = srv3.await;
        assert_eq!(err3.to_string(), "HTTP 503: ");
        assert_eq!(seen3.load(AtomicOrdering::SeqCst), 1);

        // 4) Opener returns 503 status AFTER burst is dispatched and stalls error body -> bounded, burst sent.
        let l4 = TcpListener::bind("127.0.0.1:0").await.expect("bind 4");
        let p4 = l4.local_addr().unwrap().port();
        let seen4 = Arc::new(AtomicUsize::new(0));
        let arrived4 = Arc::new(tokio::sync::Notify::new());
        let (hold4_tx, hold4_rx) = watch::channel(false);
        let (stop4_tx, mut stop4_rx) = oneshot::channel::<()>();
        let (seen4_s, arrived4_s) = (Arc::clone(&seen4), Arc::clone(&arrived4));
        let srv4 = tokio::spawn(async move {
            let mut conns = Vec::new();
            loop {
                tokio::select! {
                    _ = &mut stop4_rx => break,
                    Ok((mut s, _)) = l4.accept() => {
                        let (seen, arrived, mut hold) = (
                            Arc::clone(&seen4_s),
                            Arc::clone(&arrived4_s),
                            hold4_rx.clone(),
                        );
                        conns.push(tokio::spawn(async move {
                            let _ = read_http_json_body(&mut s).await;
                            let idx = seen.fetch_add(1, AtomicOrdering::SeqCst);
                            if idx == 0 {
                                let _ = tokio::time::timeout(Duration::from_secs(10), async {
                                    while seen.load(AtomicOrdering::SeqCst) < 3 {
                                        arrived.notified().await;
                                    }
                                }).await;
                                let _ = s.write_all(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 64\r\nConnection: close\r\n\r\nlate").await;
                                let _ = s.flush().await;
                                let _ = hold.wait_for(|&done| done).await;
                            } else {
                                if seen.load(AtomicOrdering::SeqCst) >= 3 {
                                    arrived.notify_waiters();
                                }
                                let body = "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\ndata: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":32,\"completion_tokens\":1}}\n\ndata: [DONE]\n\n";
                                let hdr = format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
                                let _ = s.write_all(hdr.as_bytes()).await;
                                let _ = s.write_all(body.as_bytes()).await;
                            }
                        }));
                    }
                }
            }
            for h in conns {
                let _ = h.await;
            }
        });
        let cfg4 = stub_cfg(p4, vec![32, 128], 1, 2);
        let opener4 = chat_body(&cfg4, unique_prompt(44, 1, 32), 1);
        let burst4: Vec<Value> = (0..2)
            .map(|i| chat_body(&cfg4, unique_prompt(44, i + 2, 32), 2))
            .collect();
        let err4 = tokio::time::timeout(
            outer,
            stream_batched_prefill_wave(
                &client,
                &format!("http://127.0.0.1:{p4}/v1/chat/completions"),
                &opener4,
                &burst4,
                Duration::from_millis(5),
                Duration::from_millis(2_200),
            ),
        )
        .await
        .expect("late 503 error body timeout must fire within outer limit")
        .expect_err("late 503 with stalled body must return Err");
        let _ = hold4_tx.send(true);
        let _ = stop4_tx.send(());
        let _ = srv4.await;
        assert_eq!(err4.to_string(), "HTTP 503: ");
        assert_eq!(seen4.load(AtomicOrdering::SeqCst), 3);
    }

    #[tokio::test]
    async fn no_usage_stream_warns_once_per_sweep_and_uses_requested_lengths() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let (stop_tx, mut stop_rx) = oneshot::channel::<()>();
        let server = async move {
            loop {
                let (mut sock, _) = tokio::select! {
                    _ = &mut stop_rx => break,
                    accepted = listener.accept() => accepted.expect("accept"),
                };
                let mut req = [0u8; 4096];
                let _ = sock.read(&mut req).await;
                let sse =
                    "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\ndata: [DONE]\n\n";
                let resp = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{sse}",
                    sse.len()
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        };
        let cfg = CalibrateConfig {
            endpoint: format!("http://127.0.0.1:{port}"),
            model: "m".into(),
            lengths: vec![16, 64],
            repeats: 2,
            answer_tokens: DEFAULT_ANSWER_TOKENS,
            decode_batches: None,
            decode_tokens: DEFAULT_DECODE_TOKENS,
            batched_prefill_batches: None,
            batched_prefill_length: DEFAULT_BATCHED_PREFILL_LENGTH,
            kv_capacity_tokens: None,
            timeout_secs: 10,
            chat_template_kwargs: None,
            seed: None,
        };
        let mut log = Vec::new();
        let ((), fit) = tokio::join!(server, async {
            let res = run(&cfg, &mut log).await;
            let _ = stop_tx.send(());
            res
        });
        let fit = fit.expect("no-usage sweep succeeds");
        let log_text = String::from_utf8(log).expect("utf8");
        assert_eq!(
            log_text
                .matches("falling back to requested prompt lengths")
                .count(),
            1,
            "expected exactly one fallback note: {log_text}"
        );
        let cal = Calibration::from_value(&fit.json).expect("loads");
        let TimingModel::Calibrated { table, .. } = TimingModel::fitted(&cal) else {
            panic!("expected Calibrated");
        };
        assert_eq!((table[0].0, table[1].0), (16.0, 64.0));
    }

    fn prompt_word_count(body: &Value) -> usize {
        body.pointer("/messages/0/content")
            .and_then(Value::as_str)
            .map_or(0, |s| s.split_whitespace().count())
    }

    fn sse_parts(count: u64, finish_reason: &str, usage: &str) -> (String, String) {
        let first = "data: {\"choices\":[{\"delta\":{\"content\":\"t0\"}}]}\n\n".to_string();
        let mut rest = String::new();
        for i in 1..count {
            rest.push_str(&format!(
                "data: {{\"choices\":[{{\"delta\":{{\"content\":\"t{i}\"}}}}]}}\n\n"
            ));
        }
        rest.push_str(&format!(
            "data: {{\"choices\":[{{\"delta\":{{}},\"finish_reason\":\"{finish_reason}\"}}]}}\n\n\
             data: {{\"choices\":[],\"usage\":{usage}}}\n\n\
             data: [DONE]\n\n"
        ));
        (first, rest)
    }

    async fn serve_sse_stub<F>(
        listener: TcpListener,
        mut stop_rx: oneshot::Receiver<()>,
        mut reply: F,
    ) where
        F: FnMut(&Value) -> (String, String, Duration, Duration),
    {
        loop {
            let (mut sock, _) = tokio::select! {
                _ = &mut stop_rx => break,
                accepted = listener.accept() => accepted.expect("accept"),
            };
            let _ = sock.set_nodelay(true);
            let body = read_http_json_body(&mut sock).await.expect("json body");
            let (first, rest, before_first, before_rest) = reply(&body);
            let headers = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                first.len() + rest.len()
            );
            let _ = sock.write_all(headers.as_bytes()).await;
            if !before_first.is_zero() {
                tokio::time::sleep(before_first).await;
            }
            let _ = sock.write_all(first.as_bytes()).await;
            let _ = sock.flush().await;
            if !before_rest.is_zero() {
                tokio::time::sleep(before_rest).await;
            }
            let _ = sock.write_all(rest.as_bytes()).await;
            let _ = sock.flush().await;
        }
    }

    async fn run_with_sse_stub<F, C, Fut, T>(reply: F, client: C) -> T
    where
        F: FnMut(&Value) -> (String, String, Duration, Duration),
        C: FnOnce(u16) -> Fut,
        Fut: std::future::Future<Output = T>,
    {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let ((), out) = tokio::join!(serve_sse_stub(listener, stop_rx, reply), async {
            let res = client(port).await;
            let _ = stop_tx.send(());
            res
        });
        out
    }

    enum StubPlan {
        Stream {
            chunks: usize,
            events_per_write: usize,
            chunked_encoding: bool,
            stall: Option<(usize, Duration)>,
            step_for: fn(usize) -> Duration,
            usage: Option<String>,
        },
        Error {
            status: u16,
            body: &'static str,
        },
    }

    impl StubPlan {
        fn stream(chunks: usize, step_for: fn(usize) -> Duration, usage: Option<String>) -> Self {
            Self::Stream {
                chunks,
                events_per_write: 1,
                chunked_encoding: false,
                stall: None,
                step_for,
                usage,
            }
        }
    }

    struct ActiveGuard(Arc<AtomicUsize>);

    impl Drop for ActiveGuard {
        fn drop(&mut self) {
            self.0.fetch_sub(1, AtomicOrdering::SeqCst);
        }
    }

    async fn run_with_concurrent_sse_stub<F, C, Fut, T>(plan: F, client: C) -> T
    where
        F: Fn(&Value, usize) -> StubPlan + Send + Sync + 'static,
        C: FnOnce(u16) -> Fut,
        Fut: std::future::Future<Output = T>,
    {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let (stop_tx, mut stop_rx) = oneshot::channel::<()>();
        let (plan, active) = (Arc::new(plan), Arc::new(AtomicUsize::new(0)));
        let server = async move {
            let mut tasks = tokio::task::JoinSet::new();
            loop {
                let (mut sock, _) = tokio::select! {
                    _ = &mut stop_rx => break,
                    accepted = listener.accept() => accepted.expect("accept"),
                };
                let (plan, active) = (Arc::clone(&plan), Arc::clone(&active));
                tasks.spawn(async move {
                    let _ = sock.set_nodelay(true);
                    let Some(body) = read_http_json_body(&mut sock).await else {
                        return;
                    };
                    let in_flight = active.fetch_add(1, AtomicOrdering::SeqCst) + 1;
                    let _guard = ActiveGuard(Arc::clone(&active));
                    match plan(&body, in_flight) {
                        StubPlan::Error { status, body } => {
                            let resp = format!(
                                "HTTP/1.1 {status} Error\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                                body.len()
                            );
                            let _ = sock.write_all(resp.as_bytes()).await;
                            let _ = sock.flush().await;
                        }
                        StubPlan::Stream {
                            chunks,
                            events_per_write,
                            chunked_encoding,
                            stall,
                            step_for,
                            usage,
                        } => {
                            let group_sz = events_per_write.max(1);
                            let events: Vec<String> = (0..chunks)
                                .map(|i| {
                                    format!(
                                        "data: {{\"choices\":[{{\"delta\":{{\"content\":\"t{i}\"}}}}]}}\n\n"
                                    )
                                })
                                .collect();
                            let finish_reason = if chunks == 0 { "stop" } else { "length" };
                            let mut tail = format!(
                                "data: {{\"choices\":[{{\"delta\":{{}},\"finish_reason\":\"{finish_reason}\"}}]}}\n\n"
                            );
                            if let Some(u) = usage {
                                tail.push_str(&format!(
                                    "data: {{\"choices\":[],\"usage\":{u}}}\n\n"
                                ));
                            }
                            tail.push_str("data: [DONE]\n\n");
                            let writes: Vec<String> = events
                                .chunks(group_sz)
                                .map(|grp| {
                                    if chunked_encoding {
                                        grp.iter()
                                            .map(|e| format!("{:x}\r\n{e}\r\n", e.len()))
                                            .collect()
                                    } else {
                                        grp.concat()
                                    }
                                })
                                .collect();
                            let tail_write = if chunked_encoding {
                                format!("{:x}\r\n{tail}\r\n0\r\n\r\n", tail.len())
                            } else {
                                tail
                            };
                            let headers = if chunked_encoding {
                                "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\nconnection: close\r\n\r\n".to_string()
                            } else {
                                let len: usize =
                                    writes.iter().map(String::len).sum::<usize>() + tail_write.len();
                                format!(
                                    "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {len}\r\nconnection: close\r\n\r\n"
                                )
                            };
                            let _ = sock.write_all(headers.as_bytes()).await;
                            tokio::time::sleep(Duration::from_millis(25)).await;
                            let mut next_at = tokio::time::Instant::now();
                            for (i, payload) in writes.iter().enumerate() {
                                if i > 0 {
                                    let delay = step_for(active.load(AtomicOrdering::SeqCst));
                                    if !delay.is_zero() {
                                        next_at += delay;
                                        if let Some((at_idx, extra)) = stall {
                                            if i == at_idx {
                                                tokio::time::sleep_until(next_at + extra).await;
                                            } else {
                                                tokio::time::sleep_until(next_at).await;
                                            }
                                        } else {
                                            tokio::time::sleep_until(next_at).await;
                                        }
                                    }
                                }
                                let _ = sock.write_all(payload.as_bytes()).await;
                                let _ = sock.flush().await;
                            }
                            let _ = sock.write_all(tail_write.as_bytes()).await;
                            let _ = sock.flush().await;
                        }
                    }
                });
            }
            tasks.shutdown().await;
        };
        let ((), out) = tokio::join!(server, async {
            let res = client(port).await;
            let _ = stop_tx.send(());
            res
        });
        out
    }

    #[tokio::test]
    async fn decode_sweep_stub_handles_scripted_steps_multi_token_chunks_and_no_usage() {
        let (scripted_tokens, scripted_repeats) = (8, 3);
        let (scripted, scripted_log) = run_with_concurrent_sse_stub(
            |body, _| {
                let asked = body.get("max_tokens").and_then(Value::as_u64).unwrap_or(1) as usize;
                let usage = format!(
                    "{{\"prompt_tokens\":{},\"completion_tokens\":{asked}}}",
                    prompt_word_count(body)
                );
                if asked < 4 {
                    return StubPlan::stream(asked, |_| Duration::ZERO, Some(usage));
                }
                let step_for = |n: usize| Duration::from_millis(if n >= 2 { 60 } else { 15 });
                StubPlan::stream(asked, step_for, Some(usage))
            },
            |port| async move {
                timed_run(&decode_cli(
                    port,
                    "1,2",
                    scripted_tokens,
                    scripted_repeats,
                    "3",
                ))
                .await
            },
        )
        .await;
        let scripted = scripted.expect("scripted decode sweep");
        assert!(
            !scripted_log
                .text()
                .contains("completion tokens per visible event"),
            "1:1 stream should not trigger hidden-token ratio note: {}",
            scripted_log.text()
        );
        let rows = decode_table_from_fit(&scripted);
        assert_eq!(rows.len(), 2);
        assert_eq!((rows[0].0, rows[1].0), (1.0, 2.0));
        assert!(rows[0].1 >= 12.0 && rows[1].1 >= 48.0, "{rows:?}");
        assert_decode_batch_walls("scripted", &rows, &scripted_log, 1);

        let (ratio_fit, ratio_log) = run_with_concurrent_sse_stub(
            |body, _| {
                let asked = body.get("max_tokens").and_then(Value::as_u64).unwrap_or(2) as usize;
                let usage = format!(
                    "{{\"prompt_tokens\":{},\"completion_tokens\":{asked}}}",
                    prompt_word_count(body)
                );
                let chunks = if asked == 64 { 48 } else { asked };
                let step_for = |_: usize| Duration::from_millis(3);
                StubPlan::stream(chunks, step_for, Some(usage))
            },
            |port| async move {
                let mut log = Vec::new();
                let res = run(&decode_cli(port, "1,2", 64, 2, "6"), &mut log).await;
                (res, String::from_utf8(log).expect("utf8"))
            },
        )
        .await;
        let ratio_fit = ratio_fit.expect("64 tokens over 48 events succeeds");
        assert!(ratio_fit.decode_failure.is_none());
        assert_eq!(
            ratio_log
                .matches("completion tokens per visible event")
                .count(),
            1,
            "expected exactly one hidden-token ratio note: {ratio_log}"
        );
        assert!(
            ratio_log.contains("decode batch=1 saw 1.33")
                && ratio_log.contains("hidden tokens can bias it"),
            "{ratio_log}"
        );

        let (multi_tokens, multi_repeats, tok_per_event) = (64usize, 3usize, 16usize);
        let (multi, multi_log) = run_with_concurrent_sse_stub(
            move |body, _| {
                let asked = body.get("max_tokens").and_then(Value::as_u64).unwrap_or(4) as usize;
                let usage = format!(
                    "{{\"prompt_tokens\":{},\"completion_tokens\":{asked}}}",
                    prompt_word_count(body)
                );
                if asked < 4 {
                    return StubPlan::stream(asked, |_| Duration::ZERO, Some(usage));
                }
                let step_for = |_: usize| Duration::from_millis(60);
                StubPlan::stream((asked / tok_per_event).max(2), step_for, Some(usage))
            },
            |port| async move {
                timed_run(&decode_cli(port, "1,2", multi_tokens, multi_repeats, "5")).await
            },
        )
        .await;
        let multi = multi.expect("multi-token chunk sweep");
        let multi_rows = decode_table_from_fit(&multi);
        assert_eq!(multi_rows.len(), 2);
        for &(b, ms) in &multi_rows {
            assert!(
                ms >= 3.0,
                "16-token chunks at 60ms should be >= 3ms/token at batch={b}, got {ms:.2}ms"
            );
        }
        // Each valid repeat has >= 1 later event carrying tok_per_event tokens regardless of coalescing.
        assert_decode_batch_walls("16-token chunks", &multi_rows, &multi_log, tok_per_event);

        let (no_usage_tokens, no_usage_repeats) = (6, 3);
        let (no_usage, no_usage_log) = run_with_concurrent_sse_stub(
            |body, _| {
                let asked = body.get("max_tokens").and_then(Value::as_u64).unwrap_or(2) as usize;
                if asked < 4 {
                    return StubPlan::stream(asked, |_| Duration::ZERO, None);
                }
                let step_for = |n: usize| Duration::from_millis(if n >= 2 { 65 } else { 20 });
                StubPlan::stream(asked, step_for, None)
            },
            |port| async move {
                timed_run(&decode_cli(
                    port,
                    "1,2",
                    no_usage_tokens,
                    no_usage_repeats,
                    "7",
                ))
                .await
            },
        )
        .await;
        let no_usage = no_usage.expect("no-usage decode sweep succeeds");
        assert_eq!(
            no_usage_log
                .text()
                .matches("no completion_tokens in decode stream")
                .count(),
            1,
            "{}",
            no_usage_log.text()
        );
        let no_usage_rows = decode_table_from_fit(&no_usage);
        assert_eq!(no_usage_rows.len(), 2);
        assert!(
            no_usage_rows[0].1 >= 16.0 && no_usage_rows[1].1 >= 52.0,
            "{no_usage_rows:?}"
        );
        assert_decode_batch_walls("no-usage", &no_usage_rows, &no_usage_log, 1);
    }

    #[tokio::test]
    async fn decode_sweep_stub_handles_coalesced_reads_and_mid_stream_stall() {
        let (coalesced_tokens, coalesced_repeats, events_per_write) = (15, 3, 3);
        for (label, chunked_encoding) in [("chunked", true), ("content-length", false)] {
            let (direct_samples, coalesced, sweep_log) = run_with_concurrent_sse_stub(
                move |body, _| {
                    let asked =
                        body.get("max_tokens").and_then(Value::as_u64).unwrap_or(2) as usize;
                    let usage = format!(
                        "{{\"prompt_tokens\":{},\"completion_tokens\":{asked}}}",
                        prompt_word_count(body)
                    );
                    if asked < 4 {
                        return StubPlan::stream(asked, |_| Duration::ZERO, Some(usage));
                    }
                    StubPlan::Stream {
                        chunks: asked,
                        events_per_write,
                        chunked_encoding,
                        stall: None,
                        step_for: |_| Duration::from_millis(30),
                        usage: Some(usage),
                    }
                },
                |port| async move {
                    let client = http_client(Duration::from_secs(10)).expect("client");
                    let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
                    let body = json!({
                        "model": "m",
                        "messages": [{"role": "user", "content": "a b c d"}],
                        "max_tokens": 9,
                        "stream": true,
                        "stream_options": {"include_usage": true},
                    });
                    let mut samples = Vec::with_capacity(2);
                    for _ in 0..2 {
                        let t = Instant::now();
                        let s = stream_decode(
                            &client,
                            &url,
                            &body,
                            Duration::from_secs(10),
                            Instant::now(),
                        )
                        .await
                        .expect("direct coalesced read");
                        samples.push((s, t.elapsed().as_secs_f64() * 1000.0));
                    }
                    let (fit, log) = timed_run(&decode_cli(
                        port,
                        "1,2",
                        coalesced_tokens,
                        coalesced_repeats,
                        "41",
                    ))
                    .await;
                    (samples, fit, log)
                },
            )
            .await;
            let mut direct_steps = Vec::with_capacity(2);
            for (sample, direct_wall_ms) in direct_samples {
                let total: u64 = sample.bursts.iter().map(|b| b.visible_events).sum();
                assert_eq!(total, 9, "{label}: {:?}", sample.bursts);
                if !chunked_encoding {
                    assert!(
                        sample
                            .bursts
                            .iter()
                            .all(|b| b.visible_events >= 3 && b.visible_events % 3 == 0),
                        "{label}: {:?}",
                        sample.bursts
                    );
                }
                if sample.bursts.len() < 2 {
                    continue;
                }
                let span_ms = sample.bursts.last().expect("last burst").time_ms
                    - sample.bursts.first().expect("first burst").time_ms;
                let later_events: u64 = sample.bursts[1..].iter().map(|b| b.visible_events).sum();
                assert!(
                    span_ms <= direct_wall_ms + 1e-3,
                    "{label}: direct span {span_ms:.2}ms exceeded wall {direct_wall_ms:.2}ms"
                );
                let direct_ms = decode_step_ms(&[sample]).expect("direct coalesced step");
                let expected_ms = span_ms / later_events as f64;
                assert!(
                    (direct_ms - expected_ms).abs() < 1e-6,
                    "{label}: direct step {direct_ms:.4}ms != span/later_events {expected_ms:.4}ms"
                );
                direct_steps.push(direct_ms);
            }
            let max_direct_ms = direct_steps
                .iter()
                .copied()
                .reduce(f64::max)
                .unwrap_or_else(|| {
                    panic!("{label}: neither of 2 sequential direct reads had >= 2 timed bursts")
                });
            assert!(
                max_direct_ms >= 6.0,
                "{label}: direct 3-frame writes every 30ms gave {direct_steps:?}"
            );
            let coalesced = coalesced.expect("coalesced read sweep");
            let coalesced_rows = decode_table_from_fit(&coalesced);
            assert_eq!(coalesced_rows.len(), 2);
            for &(b, ms) in &coalesced_rows {
                assert!(
                    ms >= 6.0,
                    "{label}: 3 events per 30ms write below lower bound at batch={b}, got {ms:.2}ms"
                );
            }
            assert_decode_batch_walls(label, &coalesced_rows, &sweep_log, 1);
        }

        let (stalled_tokens, stalled_repeats) = (10, 3);
        let (stalled, stalled_log) = run_with_concurrent_sse_stub(
            |body, _| {
                let asked = body.get("max_tokens").and_then(Value::as_u64).unwrap_or(2) as usize;
                let usage = format!(
                    "{{\"prompt_tokens\":{},\"completion_tokens\":{asked}}}",
                    prompt_word_count(body)
                );
                if asked < 4 {
                    return StubPlan::stream(asked, |_| Duration::ZERO, Some(usage));
                }
                StubPlan::Stream {
                    chunks: asked,
                    events_per_write: 1,
                    chunked_encoding: false,
                    stall: Some((3, Duration::from_millis(70))),
                    step_for: |_| Duration::from_millis(20),
                    usage: Some(usage),
                }
            },
            |port| async move {
                timed_run(&decode_cli(
                    port,
                    "1,2",
                    stalled_tokens,
                    stalled_repeats,
                    "47",
                ))
                .await
            },
        )
        .await;
        let stalled = stalled.expect("mid-stream stall absorbed by deadline catch-up");
        let stalled_rows = decode_table_from_fit(&stalled);
        assert_eq!(stalled_rows.len(), 2);
        for &(b, ms) in &stalled_rows {
            assert!(
                ms >= 16.0,
                "70ms mid-stream stall at 20ms/step below lower bound at batch={b}, got {ms:.2}ms"
            );
        }
        assert_decode_batch_walls("stalled", &stalled_rows, &stalled_log, 1);
    }

    #[tokio::test]
    async fn decode_sweep_omits_table_and_writes_loadable_fallback_when_loader_rejects_step() {
        let cfg = fixed_cfg(vec![128, 512], 1, Some(vec![1, 2]));
        let mut log = Vec::new();
        let fit = run_with_sweeps(
            &cfg,
            7,
            &mut log,
            |body| async move {
                let words = prompt_word_count(&body) as u32;
                Ok((Some((words, 0)), if words <= 128 { 10.0 } else { 30.0 }))
            },
            |bodies| async move {
                let b = bodies.len();
                let step = if b == 1 { 100_000_000.0 } else { 10.0 };
                Ok((0..b)
                    .map(|_| DecodeStreamSample {
                        bursts: vec![
                            DecodeBurst {
                                time_ms: 0.0,
                                visible_events: 1,
                            },
                            DecodeBurst {
                                time_ms: step,
                                visible_events: 1,
                            },
                        ],
                        completion_tokens: Some(2),
                    })
                    .collect())
            },
            |_, _, _| async { bail!("batched prefill must not run") },
        )
        .await
        .expect("rejected decode table returns loadable fallback FitOutput");

        let want_loader_err =
            "decode_table_vs_batch_ms[0] time must be a finite number from 0 to 86400000, got 100000000";
        let want_failure =
            format!("fitted decode_table_vs_batch_ms rejected by loader: {want_loader_err}");
        let want_note = format!(
            "note: fitted decode_table_vs_batch_ms rejected by loader ({want_loader_err}): omitted decode_table_vs_batch_ms"
        );
        assert!(fit.json.get("decode_table_vs_batch_ms").is_none());
        assert_eq!(
            fit.json["decode_fit_vs_utilisation_ms"],
            json!({
                "d_ms": TimingModel::POLY_DECODE[0],
                "e_ms_per_u": TimingModel::POLY_DECODE[1],
                "f_ms_per_u2": TimingModel::POLY_DECODE[2],
            })
        );
        assert_eq!(fit.decode_failure.as_deref(), Some(want_failure.as_str()));
        let log_text = String::from_utf8(log).expect("utf8");
        assert!(
            log_text.lines().any(|line| line == want_note),
            "expected exact note line {want_note:?} in:\n{log_text}"
        );

        let dir = tempfile::tempdir().expect("tempdir");
        let out = dir.path().join("decode-fallback.json");
        let mut write_log = Vec::new();
        let err = write_fit_output(&out, &fit, &mut write_log)
            .expect_err("write_fit_output exits non-zero naming decode_table_vs_batch_ms")
            .to_string();
        assert_eq!(
            err,
            format!(
                "{want_failure}; {} holds no decode_table_vs_batch_ms",
                out.display()
            )
        );
        assert_eq!(
            String::from_utf8(write_log).expect("utf8"),
            format!("wrote {}\n", out.display())
        );
        let loaded = Calibration::load(out.to_str().unwrap()).expect("fallback file loads");
        assert!(loaded.decode_table.is_none());
        assert_eq!(loaded.decode, TimingModel::POLY_DECODE);
    }

    #[tokio::test(start_paused = true)]
    #[expect(clippy::disallowed_methods)]
    async fn decode_sweep_sse_stream_exceeding_loader_bound_writes_loadable_fallback() {
        use tokio::{io::AsyncWriteExt, sync::watch};

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind stub");
        let port = listener.local_addr().expect("stub addr").port();

        // Pre-build the 19,999 initial visible SSE frames once so each decode stream writes them in one shot.
        let frame = "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\n";
        let initial_frames = Arc::new(frame.repeat(19_999));
        let (done_tx, mut done_rx) = watch::channel(false);

        let srv = tokio::spawn(async move {
            let mut conns = Vec::new();
            loop {
                tokio::select! {
                    biased;
                    _ = done_rx.changed() => break,
                    accepted = listener.accept() => {
                        let Ok((mut sock, _)) = accepted else { break };
                        let burst_buf = Arc::clone(&initial_frames);
                        conns.push(tokio::spawn(async move {
                            let Some(body) = read_http_json_body(&mut sock).await else {
                                return;
                            };
                            let asked = body
                                .get("max_tokens")
                                .and_then(Value::as_u64)
                                .unwrap_or(1);
                            let words = prompt_word_count(&body);
                            let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                            let _ = sock.write_all(hdr.as_bytes()).await;
                            if asked < 4 {
                                let sse = format!(
                                    "data: {{\"choices\":[{{\"delta\":{{\"content\":\"a\"}}}}]}}\n\n\
                                     data: {{\"choices\":[{{\"delta\":{{}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{words},\"completion_tokens\":{asked}}}}}\n\n\
                                     data: [DONE]\n\n"
                                );
                                let _ = sock.write_all(sse.as_bytes()).await;
                            } else {
                                // 19,999 visible events at t = 0, then 1 at t = 10 s with completion_tokens = 2
                                // -> decode_step_ms = 10_000 * 20_000 / 2 = 100_000_000 ms > MAX_TIMING_MS.
                                let _ = sock.write_all(burst_buf.as_bytes()).await;
                                let _ = sock.flush().await;
                                tokio::time::sleep(Duration::from_secs(10)).await;
                                let tail = format!(
                                    "data: {{\"choices\":[{{\"delta\":{{\"content\":\"y\"}}}}]}}\n\n\
                                     data: {{\"choices\":[{{\"delta\":{{}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{words},\"completion_tokens\":2}}}}\n\n\
                                     data: [DONE]\n\n"
                                );
                                let _ = sock.write_all(tail.as_bytes()).await;
                            }
                            let _ = sock.shutdown().await;
                        }));
                    }
                }
            }
            for h in conns {
                let _ = h.await;
            }
        });

        let mut cfg = decode_cli(port, "1,2", 4, 1, "11");
        cfg.answer_tokens = 2;
        let mut log = Vec::new();
        let fit = run(&cfg, &mut log)
            .await
            .expect("live SSE decode overflow returns fallback FitOutput");
        let _ = done_tx.send(true);
        let _ = srv.await;

        assert!(fit.json.get("decode_table_vs_batch_ms").is_none());
        assert_eq!(
            fit.json["decode_fit_vs_utilisation_ms"],
            json!({
                "d_ms": TimingModel::POLY_DECODE[0],
                "e_ms_per_u": TimingModel::POLY_DECODE[1],
                "f_ms_per_u2": TimingModel::POLY_DECODE[2],
            })
        );
        let failure = fit
            .decode_failure
            .as_deref()
            .expect("decode_failure set on live SSE overflow");
        assert!(
            failure.starts_with(
                "fitted decode_table_vs_batch_ms rejected by loader: decode_table_vs_batch_ms[0] time must be a finite number from 0 to 86400000, got "
            ),
            "unexpected failure: {failure}"
        );
        let log_text = String::from_utf8(log).expect("utf8");
        assert!(
            log_text.contains(
                "note: fitted decode_table_vs_batch_ms rejected by loader (decode_table_vs_batch_ms[0] time must be a finite number from 0 to 86400000, got "
            ) && log_text.contains("): omitted decode_table_vs_batch_ms"),
            "unexpected log:\n{log_text}"
        );

        let dir = tempfile::tempdir().expect("tempdir");
        let out = dir.path().join("live-sse-decode-fallback.json");
        let err = write_fit_output(&out, &fit, &mut Vec::new())
            .expect_err("write_fit_output exits non-zero")
            .to_string();
        assert_eq!(
            err,
            format!(
                "{failure}; {} holds no decode_table_vs_batch_ms",
                out.display()
            )
        );
        let loaded = Calibration::load(out.to_str().unwrap()).expect("SSE fallback loads");
        assert!(loaded.decode_table.is_none());
        assert_eq!(loaded.decode, TimingModel::POLY_DECODE);
    }

    #[tokio::test]
    async fn decode_sweep_skips_batch_on_stream_error_and_keeps_other_batches() {
        let (fit_tokens, fit_repeats) = (7, 3);
        let decode_reqs = Arc::new(AtomicUsize::new(0));
        let decode_reqs_srv = Arc::clone(&decode_reqs);
        let (fit, fit_log) = run_with_concurrent_sse_stub(
            move |body, in_flight| {
                let asked = body.get("max_tokens").and_then(Value::as_u64).unwrap_or(1) as usize;
                let usage = format!(
                    "{{\"prompt_tokens\":{},\"completion_tokens\":{asked}}}",
                    prompt_word_count(body)
                );
                if asked < 4 {
                    return StubPlan::stream(asked, |_| Duration::ZERO, Some(usage));
                }
                decode_reqs_srv.fetch_add(1, AtomicOrdering::SeqCst);
                if in_flight > 2 {
                    return StubPlan::Error {
                        status: 429,
                        body: r#"{"error":"concurrency limit 2"}"#,
                    };
                }
                let step_for = |n: usize| Duration::from_millis(if n >= 2 { 60 } else { 15 });
                StubPlan::stream(asked, step_for, Some(usage))
            },
            |port| async move {
                timed_run(&decode_cli(port, "1,4,2", fit_tokens, fit_repeats, "13")).await
            },
        )
        .await;
        let fit = fit.expect("sweep keeps surviving batches when larger batch returns 429");
        assert!(fit.decode_failure.is_none(), "{:?}", fit.decode_failure);
        assert!(
            fit_log.text().contains("decode batch=4 skipped")
                && fit_log.text().contains("HTTP 429")
                && fit_log.text().contains("concurrency limit 2"),
            "{}",
            fit_log.text()
        );
        assert_eq!(
            decode_reqs.load(AtomicOrdering::SeqCst),
            fit_repeats + 4 + 2 * fit_repeats,
            "failed wave should stop batch=4 after repeat 1 (3 + 4 + 6 = 13 decode requests)"
        );
        let rows = decode_table_from_fit(&fit);
        assert_eq!(rows.len(), 2, "{rows:?}");
        assert_eq!((rows[0].0, rows[1].0), (1.0, 2.0));
        assert!(rows[0].1 >= 12.0 && rows[1].1 >= 48.0, "{rows:?}");
        assert_decode_batch_walls("surviving", &rows, &fit_log, 1);

        let (all_err, all_err_log) = run_with_concurrent_sse_stub(
            |body, _| {
                let asked = body.get("max_tokens").and_then(Value::as_u64).unwrap_or(1) as usize;
                if asked >= 4 {
                    return StubPlan::Error {
                        status: 503,
                        body: r#"{"error":"decode unavailable"}"#,
                    };
                }
                let usage = format!(
                    "{{\"prompt_tokens\":{},\"completion_tokens\":{asked}}}",
                    prompt_word_count(body)
                );
                let step_for = |_: usize| Duration::ZERO;
                StubPlan::stream(asked, step_for, Some(usage))
            },
            |port| async move {
                let mut log = Vec::new();
                let res = run(&decode_cli(port, "1,2", 8, 2, "17"), &mut log).await;
                (res, String::from_utf8(log).expect("utf8"))
            },
        )
        .await;
        let all_err = all_err.expect("prefill results survive when every decode batch errors");
        assert!(all_err.json.get("decode_table_vs_batch_ms").is_none());
        assert!(all_err.json.get("decode_fit_vs_utilisation_ms").is_some());
        assert!(all_err.decode_failure.is_some());
        assert!(
            all_err_log.contains("decode batch=1 skipped")
                && all_err_log.contains("decode batch=2 skipped")
                && all_err_log.contains("HTTP 503")
                && all_err_log.contains("omitted decode_table_vs_batch_ms"),
            "{all_err_log}"
        );
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("all-err.json");
        let err = write_fit_output(&path, &all_err, &mut Vec::new())
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("HTTP 503") && err.contains("holds no decode_table_vs_batch_ms"),
            "{err}"
        );
        Calibration::load(path.to_str().unwrap())
            .expect("written prefill file loads after decode sweep failure");
        assert_eq!(calibrated_table(all_err).len(), 2);

        let (eos_tokens, eos_repeats) = (7, 4);
        let eos_seq = Arc::new(AtomicUsize::new(0));
        let eos_seq_srv = Arc::clone(&eos_seq);
        let (eos_fit, eos_log) = run_with_concurrent_sse_stub(
            move |body, _| {
                let asked = body.get("max_tokens").and_then(Value::as_u64).unwrap_or(1) as usize;
                let words = prompt_word_count(body);
                if asked < 4 {
                    let usage =
                        format!("{{\"prompt_tokens\":{words},\"completion_tokens\":{asked}}}");
                    return StubPlan::stream(asked, |_| Duration::ZERO, Some(usage));
                }
                let seq = eos_seq_srv.fetch_add(1, AtomicOrdering::SeqCst);
                if seq == 10 {
                    let usage = format!("{{\"prompt_tokens\":{words},\"completion_tokens\":1}}");
                    return StubPlan::stream(0, |_| Duration::ZERO, Some(usage));
                }
                let usage = format!("{{\"prompt_tokens\":{words},\"completion_tokens\":{asked}}}");
                let step_for = |n: usize| Duration::from_millis(if n >= 2 { 60 } else { 15 });
                StubPlan::stream(asked, step_for, Some(usage))
            },
            |port| async move {
                timed_run(&decode_cli(port, "1,2", eos_tokens, eos_repeats, "19")).await
            },
        )
        .await;
        let eos_fit = eos_fit.expect("EOS-only repeat keeps earlier good repeats of batch=2");
        assert!(
            eos_fit.decode_failure.is_none(),
            "{:?}",
            eos_fit.decode_failure
        );
        assert!(
            eos_log.text().contains("decode batch=2 step_ms=")
                && (eos_log
                    .text()
                    .contains("note: decode batch=2 succeeded in only 3/4 repeats")
                    || eos_log
                        .text()
                        .contains("note: decode batch=2 succeeded in only 2/4 repeats"))
                && eos_log.text().contains("completion_tokens below 2"),
            "{}",
            eos_log.text()
        );
        let eos_rows = decode_table_from_fit(&eos_fit);
        assert_eq!(eos_rows.len(), 2);
        assert!(
            eos_rows[0].1 >= 12.0 && eos_rows[1].1 >= 48.0,
            "{eos_rows:?}"
        );
        assert_decode_batch_walls("EOS-repeat", &eos_rows, &eos_log, 1);

        let no_usage_eos_seq = Arc::new(AtomicUsize::new(0));
        let no_usage_eos_srv = Arc::clone(&no_usage_eos_seq);
        let (no_usage_eos, no_usage_eos_log) = run_with_concurrent_sse_stub(
            move |body, _| {
                let asked = body.get("max_tokens").and_then(Value::as_u64).unwrap_or(1) as usize;
                if asked < 4 {
                    return StubPlan::stream(asked, |_| Duration::ZERO, None);
                }
                let seq = no_usage_eos_srv.fetch_add(1, AtomicOrdering::SeqCst);
                if seq == 7 {
                    return StubPlan::stream(0, |_| Duration::ZERO, None);
                }
                let step_for = |n: usize| Duration::from_millis(if n >= 2 { 60 } else { 15 });
                StubPlan::stream(asked, step_for, None)
            },
            |port| async move {
                let mut log = Vec::new();
                let res = run(&decode_cli(port, "1,2", 7, 3, "21"), &mut log).await;
                (res, String::from_utf8(log).expect("utf8"))
            },
        )
        .await;
        let no_usage_eos =
            no_usage_eos.expect("no-usage EOS-only repeat keeps earlier good repeats of batch=2");
        assert!(
            no_usage_eos.decode_failure.is_none(),
            "{:?}",
            no_usage_eos.decode_failure
        );
        assert!(
            no_usage_eos_log.contains("decode batch=2 step_ms=")
                && (no_usage_eos_log
                    .contains("note: decode batch=2 succeeded in only 2/3 repeats")
                    || no_usage_eos_log
                        .contains("note: decode batch=2 succeeded in only 1/3 repeats"))
                && no_usage_eos_log.contains("fewer than 2 timed bursts")
                && no_usage_eos_log.contains("no completion_tokens in decode stream"),
            "{no_usage_eos_log}"
        );
        let no_usage_eos_rows = decode_table_from_fit(&no_usage_eos);
        assert_eq!(no_usage_eos_rows.len(), 2);

        let counted_eos_seq = Arc::new(AtomicUsize::new(0));
        let counted_eos_srv = Arc::clone(&counted_eos_seq);
        let (counted_eos, counted_eos_log) = run_with_concurrent_sse_stub(
            move |body, _| {
                let asked = body.get("max_tokens").and_then(Value::as_u64).unwrap_or(1) as usize;
                let words = prompt_word_count(body);
                let usage = format!("{{\"prompt_tokens\":{words},\"completion_tokens\":{asked}}}");
                if asked < 4 {
                    return StubPlan::stream(asked, |_| Duration::ZERO, Some(usage));
                }
                let seq = counted_eos_srv.fetch_add(1, AtomicOrdering::SeqCst);
                if seq == 7 {
                    return StubPlan::stream(0, |_| Duration::ZERO, None);
                }
                StubPlan::stream(asked, |_| Duration::from_millis(15), Some(usage))
            },
            |port| async move {
                let mut log = Vec::new();
                let res = run(&decode_cli(port, "1,2", 7, 3, "25"), &mut log).await;
                (res, String::from_utf8(log).expect("utf8"))
            },
        )
        .await;
        let counted_eos = counted_eos.expect("counted repeats survive discarded no-usage stop");
        assert!(
            counted_eos.decode_failure.is_none(),
            "{:?}",
            counted_eos.decode_failure
        );
        assert!(
            counted_eos_log.contains("decode batch=2 step_ms=")
                && (counted_eos_log.contains("note: decode batch=2 succeeded in only 2/3 repeats")
                    || counted_eos_log
                        .contains("note: decode batch=2 succeeded in only 1/3 repeats"))
                && counted_eos_log.contains("fewer than 2 timed bursts")
                && !counted_eos_log.contains("no completion_tokens in decode stream"),
            "discarded no-usage stop must not print fallback warning: {counted_eos_log}"
        );
        assert_eq!(decode_table_from_fit(&counted_eos).len(), 2);
    }

    fn parse_cli(endpoint: &str, extra: &[&str]) -> Result<CalibrateConfig, clap::Error> {
        let mut argv = vec!["calibrate", "--endpoint", endpoint];
        argv.extend_from_slice(extra);
        TestCli::try_parse_from(argv).map(|cli| cli.cfg)
    }

    fn stub_cfg(
        port: u16,
        lengths: Vec<usize>,
        repeats: usize,
        answer_tokens: u32,
    ) -> CalibrateConfig {
        CalibrateConfig {
            endpoint: format!("http://127.0.0.1:{port}"),
            model: "m".into(),
            lengths,
            repeats,
            answer_tokens,
            decode_batches: None,
            decode_tokens: DEFAULT_DECODE_TOKENS,
            batched_prefill_batches: None,
            batched_prefill_length: DEFAULT_BATCHED_PREFILL_LENGTH,
            kv_capacity_tokens: None,
            timeout_secs: 15,
            chat_template_kwargs: None,
            seed: Some(7),
        }
    }

    fn calibrated_table(fit: FitOutput) -> Vec<(f64, f64)> {
        let cal = Calibration::from_value(&fit.json).expect("loads");
        let TimingModel::Calibrated { table, .. } = TimingModel::fitted(&cal) else {
            panic!("expected Calibrated");
        };
        table
    }

    #[tokio::test]
    async fn answer_tokens_flag_defaults_to_eight_accepts_one_and_refuses_zero() {
        let mut cfg = parse_cli("http://127.0.0.1:1", &[]).expect("default parses");
        assert_eq!(cfg.answer_tokens, 8);
        assert_eq!(
            parse_cli("http://127.0.0.1:1", &["--answer-tokens", "1"])
                .expect("1 parses")
                .answer_tokens,
            1
        );
        let zero_err = parse_cli("http://127.0.0.1:1", &["--answer-tokens", "0"])
            .unwrap_err()
            .to_string();
        assert!(
            zero_err.contains("answer-tokens") && zero_err.contains('1'),
            "unexpected error for --answer-tokens 0: {zero_err}"
        );
        cfg.answer_tokens = 0;
        let run_err = run(&cfg, &mut Vec::new()).await.unwrap_err().to_string();
        assert!(
            run_err.contains("answer_tokens"),
            "run() should refuse answer_tokens=0: {run_err}"
        );
    }

    #[tokio::test]
    async fn decode_flags_default_off_accept_valid_lists_and_refuse_single_zero_or_duplicate() {
        let base = parse_cli("http://127.0.0.1:1", &[]).expect("default parses");
        assert_eq!(base.decode_batches, None);
        assert_eq!(base.decode_tokens, DEFAULT_DECODE_TOKENS);

        let parsed = parse_cli(
            "http://127.0.0.1:1",
            &["--decode-batches", "1,2,4", "--decode-tokens", "16"],
        )
        .expect("valid decode flags parse");
        assert_eq!(parsed.decode_batches, Some(vec![1, 2, 4]));
        assert_eq!(parsed.decode_tokens, 16);

        for bad in [
            &["--decode-batches", "4"][..],
            &["--decode-batches", "0"],
            &["--decode-batches", "1,0"],
            &["--decode-batches", "4,4"],
            &["--decode-batches", "1,4,4"],
            &["--decode-batches", "1,4097"],
            &["--decode-batches", "1,18446744073709551615"],
            &["--decode-batches", ""],
            &["--decode-tokens", "16"],
            &["--decode-batches", "1,2", "--decode-tokens", "0"],
            &["--decode-batches", "1,2", "--decode-tokens", "3"],
            &["--decode-tokens", "0"],
            &["--decode-tokens", "3"],
        ] {
            assert!(
                parse_cli("http://127.0.0.1:1", bad).is_err(),
                "expected CLI refusal for {bad:?}"
            );
        }

        for bad_batches in [
            vec![4],
            vec![1, 0],
            vec![2, 2],
            vec![1, MAX_DECODE_BATCH + 1],
        ] {
            let mut cfg = base.clone();
            cfg.decode_batches = Some(bad_batches.clone());
            let err = run(&cfg, &mut Vec::new()).await.unwrap_err().to_string();
            assert!(
                err.contains("decode-batches"),
                "run() should refuse decode_batches={bad_batches:?}: {err}"
            );
        }
        for short_lengths in [vec![16], vec![16, 16]] {
            let mut cfg = base.clone();
            cfg.lengths = short_lengths.clone();
            cfg.decode_batches = Some(vec![1, 2]);
            let err = run(&cfg, &mut Vec::new()).await.unwrap_err().to_string();
            assert!(
                err.contains("lengths"),
                "run() should refuse lengths={short_lengths:?} with decode-batches: {err}"
            );
        }
        let mut cfg = base;
        cfg.decode_tokens = 3;
        let err = run(&cfg, &mut Vec::new()).await.unwrap_err().to_string();
        assert!(
            err.contains("decode_tokens"),
            "run() should refuse decode_tokens=3: {err}"
        );
    }

    #[tokio::test]
    async fn batched_prefill_flags_default_off_accept_valid_lists_and_refuse_invalid() {
        let base = parse_cli("http://127.0.0.1:9", &[]).expect("defaults parse");
        assert_eq!(base.batched_prefill_batches, None);
        assert_eq!(base.batched_prefill_length, DEFAULT_BATCHED_PREFILL_LENGTH);

        let valid = parse_cli(
            "http://127.0.0.1:9",
            &[
                "--batched-prefill-batches",
                "2,4,8",
                "--batched-prefill-length",
                "256",
            ],
        )
        .expect("valid batched prefill flags");
        assert_eq!(valid.batched_prefill_batches, Some(vec![2, 4, 8]));
        assert_eq!(valid.batched_prefill_length, 256);

        for bad in [
            &["--batched-prefill-batches", "2"][..],
            &["--batched-prefill-batches", "0,2"][..],
            &["--batched-prefill-batches", "1,2"][..],
            &["--batched-prefill-batches", "2,2"][..],
            &["--batched-prefill-batches", "2,4097"][..],
            &["--batched-prefill-length", "256"][..],
            &[
                "--batched-prefill-batches",
                "2,4",
                "--batched-prefill-length",
                "0",
            ][..],
        ] {
            assert!(
                parse_cli("http://127.0.0.1:9", bad).is_err(),
                "must refuse {bad:?}"
            );
        }
        for short_lengths in [vec![128], vec![128, 128]] {
            let mut cfg = valid.clone();
            cfg.lengths = short_lengths.clone();
            let err = run(&cfg, &mut Vec::new()).await.unwrap_err().to_string();
            assert!(err.contains("lengths"), "{short_lengths:?}: {err}");
        }
    }

    #[tokio::test]
    async fn sweep_sends_requested_answer_tokens_and_records_in_output() {
        let seen = Arc::new(Mutex::new(Vec::<Option<u64>>::new()));
        let seen_srv = Arc::clone(&seen);
        let (fit_default, fit_explicit) = run_with_sse_stub(
            move |body| {
                let asked = body.get("max_tokens").and_then(Value::as_u64);
                seen_srv.lock().expect("lock").push(asked);
                let prompt_tokens = prompt_word_count(body) + 12;
                let count = asked.unwrap_or(1).max(1);
                let usage = format!(
                    "{{\"prompt_tokens\":{prompt_tokens},\"completion_tokens\":{count},\"prompt_tokens_details\":{{\"cached_tokens\":4}}}}"
                );
                let (first, rest) = sse_parts(count, "length", &usage);
                (first, rest, Duration::ZERO, Duration::ZERO)
            },
            |port| async move {
                let endpoint = format!("http://127.0.0.1:{port}");
                let default_cfg =
                    parse_cli(&endpoint, &["--lengths", "16,48", "--repeats", "2"]).expect("cli");
                let explicit_cfg = parse_cli(
                    &endpoint,
                    &["--lengths", "16,48", "--repeats", "2", "--answer-tokens", "3"],
                )
                .expect("cli");
                (
                    run(&default_cfg, &mut Vec::new()).await,
                    run(&explicit_cfg, &mut Vec::new()).await,
                )
            },
        )
        .await;
        let (fit_default, fit_explicit) = (
            fit_default.expect("default"),
            fit_explicit.expect("explicit"),
        );
        assert_eq!(fit_default.json["prefill_answer_tokens"], json!(8));
        assert_eq!(fit_explicit.json["prefill_answer_tokens"], json!(3));
        assert_eq!(
            *seen.lock().expect("lock"),
            [Some(8); 4]
                .into_iter()
                .chain([Some(3); 4])
                .collect::<Vec<_>>()
        );
        let table = calibrated_table(fit_default);
        assert_eq!((table[0].0, table[1].0), (24.0, 56.0));
    }

    #[tokio::test]
    async fn sweep_without_decode_batches_omits_decode_table_key() {
        let fit = run_with_sse_stub(
            |body| {
                let words = prompt_word_count(body);
                let usage = format!("{{\"prompt_tokens\":{words},\"completion_tokens\":8}}");
                let (first, rest) = sse_parts(8, "length", &usage);
                (first, rest, Duration::ZERO, Duration::ZERO)
            },
            |port| async move {
                let cfg = parse_cli(
                    &format!("http://127.0.0.1:{port}"),
                    &["--lengths", "16,48", "--repeats", "2"],
                )
                .expect("cli");
                run(&cfg, &mut Vec::new()).await
            },
        )
        .await
        .expect("prefill-only sweep succeeds");
        assert!(fit.json.get("decode_table_vs_batch_ms").is_none());
        assert!(fit.json.get("decode_fit_vs_utilisation_ms").is_some());
        let cal = Calibration::from_value(&fit.json).expect("loads without decode table");
        assert_eq!(cal.decode_table, None);
    }

    #[tokio::test]
    async fn sweep_without_batched_prefill_flags_is_byte_for_byte_unchanged() {
        // Frozen baseline bytes captured from main 5cad76f2c5 for fixed_cfg([128, 512], 3, None), seed 7.
        const EXPECTED_JSON: &str = r#"{
  "prefill_table_ms": [
    [
      128.0,
      128.0
    ],
    [
      512.0,
      512.0
    ]
  ],
  "decode_fit_vs_utilisation_ms": {
    "d_ms": 5.74,
    "e_ms_per_u": 54.01,
    "f_ms_per_u2": -25.74
  },
  "prefill_answer_tokens": 8
}"#;
        const EXPECTED_LOG: &str = "\
prefill len=128 uncached=128 ttft_ms=128.00 repeats=3
prefill len=512 uncached=512 ttft_ms=512.00 repeats=3
note: no decode points: wrote default decode polynomial
";
        let cfg = fixed_cfg(vec![128, 512], 3, None);
        let mut log_new = Vec::new();
        let new_fit = run_with_sweeps(
            &cfg,
            7,
            &mut log_new,
            echo_prefill,
            |_| async { Ok(Vec::new()) },
            |_, _, _| async { bail!("must not run batched prefill when flag is absent") },
        )
        .await
        .expect("run_with_sweeps without batched flag");
        assert_eq!(
            serde_json::to_string_pretty(&new_fit.json).unwrap(),
            EXPECTED_JSON
        );
        assert_eq!(String::from_utf8(log_new).unwrap(), EXPECTED_LOG);
        assert!(new_fit.json.get("prefill_pass_ms").is_none());
        assert_eq!(new_fit.batched_prefill_failure, None);
    }

    #[tokio::test]
    async fn one_token_first_token_delay_appears_only_when_answer_tokens_is_one() {
        const ONE_TOKEN_DELAY: Duration = Duration::from_millis(300);
        const LATER_TOKENS_DELAY: Duration = ONE_TOKEN_DELAY;
        const REPEATS: usize = 3;

        let seen = Arc::new(Mutex::new(Vec::<Option<u64>>::new()));
        let seen_srv = Arc::clone(&seen);
        let ((fit_default, def_log), (fit_one, one_log)) = run_with_sse_stub(
            move |body| {
                let raw_asked = body.get("max_tokens").and_then(Value::as_u64);
                seen_srv.lock().expect("lock").push(raw_asked);
                let asked = raw_asked.unwrap_or(1).max(1);
                let words = prompt_word_count(body);
                let usage = format!("{{\"prompt_tokens\":{words},\"completion_tokens\":{asked}}}");
                let (first, rest) = sse_parts(asked, "length", &usage);
                let before_first = if asked == 1 {
                    ONE_TOKEN_DELAY
                } else {
                    Duration::ZERO
                };
                let before_rest = if asked > 1 {
                    LATER_TOKENS_DELAY
                } else {
                    Duration::ZERO
                };
                (first, rest, before_first, before_rest)
            },
            |port| async move {
                let default_cfg = stub_cfg(port, vec![32, 128], REPEATS, DEFAULT_ANSWER_TOKENS);
                let one_cfg = stub_cfg(port, vec![32, 128], REPEATS, 1);
                (timed_run(&default_cfg).await, timed_run(&one_cfg).await)
            },
        )
        .await;
        assert_eq!(
            *seen.lock().expect("lock"),
            [Some(u64::from(DEFAULT_ANSWER_TOKENS)); 2 * REPEATS]
                .into_iter()
                .chain([Some(1); 2 * REPEATS])
                .collect::<Vec<_>>()
        );
        let t_def = calibrated_table(fit_default.expect("default sweep"));
        let t_one = calibrated_table(fit_one.expect("1-token sweep"));
        assert_eq!(t_def.len(), 2);
        assert_eq!(t_one.len(), 2);
        let default_floor = (REPEATS + 1) as f64;
        for (&(x_def, y_def), &(x_one, y_one)) in t_def.iter().zip(&t_one) {
            assert_eq!(x_def, x_one);
            let len = x_one as usize;
            assert!(
                y_one >= 250.0,
                "1-token sweep missed 300ms delay at x={x_one}: {y_one:.1}ms"
            );
            let one_wall_ms = one_log.prefill_wall_ms(len);
            let min_one_ms = wall_floor(REPEATS, 1) * y_one;
            assert!(
                min_one_ms <= one_wall_ms + 1e-3,
                "1-token len={len} median implies >= {min_one_ms:.2}ms across repeats, exceeding length wall {one_wall_ms:.2}ms: {t_one:?}"
            );
            let def_wall_ms = def_log.prefill_wall_ms(len);
            assert!(
                default_floor * y_def <= def_wall_ms,
                "default sweep len={len} TTFT included later-token delay: ttft={y_def:.2}ms len_wall={def_wall_ms:.2}ms table={t_def:?}"
            );
        }
    }

    #[tokio::test]
    async fn early_eos_before_answer_tokens_keeps_first_token_time_and_point() {
        let started = Instant::now();
        let mut sse = SseStream::default();
        let (first_evt, rest_evts) =
            sse_parts(2, "stop", "{\"prompt_tokens\":80,\"completion_tokens\":2}");
        sse.feed_bytes(first_evt.as_bytes()).unwrap();
        let first = sse.first_token.expect("first token stamped");
        sse.feed_bytes(rest_evts.as_bytes()).unwrap();
        assert_eq!(sse.first_token, Some(first));
        assert_eq!(
            sse.finish(started).expect("early EOS succeeds").0,
            Some((80, 0))
        );

        let seen = Arc::new(Mutex::new(Vec::<Option<u64>>::new()));
        let seen_srv = Arc::clone(&seen);
        let fit = run_with_sse_stub(
            move |body| {
                seen_srv
                    .lock()
                    .expect("lock")
                    .push(body.get("max_tokens").and_then(Value::as_u64));
                let (first, rest) =
                    sse_parts(2, "stop", "{\"prompt_tokens\":96,\"completion_tokens\":2}");
                (first, rest, Duration::ZERO, Duration::ZERO)
            },
            |port| async move {
                let cfg = stub_cfg(port, vec![32], 2, DEFAULT_ANSWER_TOKENS);
                run(&cfg, &mut Vec::new()).await
            },
        )
        .await
        .expect("early-EOS sweep succeeds");
        assert_eq!(*seen.lock().expect("lock"), vec![Some(8), Some(8)]);
        assert_eq!(fit.json["prefill_table_ms"][0][0], json!(96.0));
    }

    fn fixed_cfg(
        lengths: Vec<usize>,
        repeats: usize,
        decode_batches: Option<Vec<usize>>,
    ) -> CalibrateConfig {
        CalibrateConfig {
            decode_batches,
            ..stub_cfg(0, lengths, repeats, DEFAULT_ANSWER_TOKENS)
        }
    }

    async fn echo_prefill(body: Value) -> Result<(Option<(u32, u32)>, f64)> {
        let words = prompt_word_count(&body) as u32;
        Ok((Some((words, 0)), f64::from(words)))
    }

    fn fixed_decode_wave(
        batch: usize,
        step_ms: f64,
        completion_tokens: Option<u64>,
    ) -> Vec<DecodeStreamSample> {
        let times = [0.0, step_ms, 2.0 * step_ms, 3.0 * step_ms, 4.0 * step_ms];
        (0..batch)
            .map(|_| decode_sample(&times, completion_tokens))
            .collect()
    }

    fn invalid_decode_wave(batch: usize, bad: DecodeStreamSample) -> Vec<DecodeStreamSample> {
        let mut wave = fixed_decode_wave(batch - 1, 15.0, Some(5));
        wave.push(bad);
        wave
    }

    #[tokio::test]
    async fn run_with_decode_batch_uses_median_across_full_and_partial_valid_repeats() {
        let invalid_burst = |n| invalid_decode_wave(n, decode_sample(&[0.0], Some(5)));
        let mut plan: std::collections::VecDeque<Vec<DecodeStreamSample>> = [
            fixed_decode_wave(1, 15.0, Some(5)),
            fixed_decode_wave(1, 15.0, Some(5)),
            fixed_decode_wave(1, 500.0, Some(5)),
            fixed_decode_wave(1, 15.0, Some(5)),
            fixed_decode_wave(1, 15.0, Some(5)),
            invalid_burst(2),
            fixed_decode_wave(2, 15.0, Some(5)),
            fixed_decode_wave(2, 15.0, Some(5)),
            fixed_decode_wave(2, 500.0, Some(5)),
            fixed_decode_wave(2, 15.0, Some(5)),
            fixed_decode_wave(4, 15.0, Some(5)),
            fixed_decode_wave(4, 15.0, Some(5)),
            fixed_decode_wave(4, 500.0, Some(5)),
            invalid_burst(4),
            fixed_decode_wave(4, 15.0, Some(5)),
            fixed_decode_wave(8, 60.0, Some(5)),
            fixed_decode_wave(8, 60.0, Some(5)),
            fixed_decode_wave(8, 60.0, Some(5)),
            fixed_decode_wave(8, 60.0, Some(5)),
            fixed_decode_wave(8, 60.0, Some(5)),
        ]
        .into();

        let cfg = fixed_cfg(vec![32, 128], 5, Some(vec![1, 2, 4, 8]));
        let mut log = Vec::new();
        let fit = run_with(&cfg, 7, &mut log, echo_prefill, move |bodies| {
            let wave = plan.pop_front().expect("scheduled decode wave");
            assert_eq!(wave.len(), bodies.len());
            std::future::ready(Ok(wave))
        })
        .await
        .expect("run_with succeeds");

        assert_eq!(fit.decode_failure, None);
        assert_eq!(
            decode_table_from_fit(&fit),
            vec![(1.0, 15.0), (2.0, 15.0), (4.0, 15.0), (8.0, 60.0)]
        );
        let text = String::from_utf8(log).expect("utf8 log");
        assert!(
            text.contains("decode batch=1 step_ms=15.00 repeats=5/5"),
            "{text}"
        );
        assert!(
            !text.contains("note: decode batch=1 succeeded in only"),
            "{text}"
        );
        assert!(
            text.contains("decode batch=2 step_ms=15.00 repeats=4/5"),
            "{text}"
        );
        assert!(
            text.contains(
                "note: decode batch=2 succeeded in only 4/5 repeats (fewer than 2 timed bursts)"
            ),
            "{text}"
        );
        assert!(
            text.contains("decode batch=4 step_ms=15.00 repeats=4/5"),
            "{text}"
        );
        assert!(
            text.contains(
                "note: decode batch=4 succeeded in only 4/5 repeats (fewer than 2 timed bursts)"
            ),
            "{text}"
        );
        assert!(
            text.contains("decode batch=8 step_ms=60.00 repeats=5/5"),
            "{text}"
        );
        assert!(
            !text.contains("note: decode batch=8 succeeded in only"),
            "{text}"
        );

        let mut even_plan: std::collections::VecDeque<Vec<DecodeStreamSample>> = [
            fixed_decode_wave(1, 100.0, Some(5)),
            fixed_decode_wave(1, 10.0, Some(5)),
            fixed_decode_wave(1, 40.0, Some(5)),
            fixed_decode_wave(1, 20.0, Some(5)),
            fixed_decode_wave(2, 80.0, Some(5)),
            fixed_decode_wave(2, 20.0, Some(5)),
            fixed_decode_wave(2, 60.0, Some(5)),
            fixed_decode_wave(2, 40.0, Some(5)),
        ]
        .into();
        let even_cfg = fixed_cfg(vec![32, 128], 4, Some(vec![1, 2]));
        let even_fit = run_with(&even_cfg, 7, &mut Vec::new(), echo_prefill, move |bodies| {
            let wave = even_plan.pop_front().expect("even wave");
            assert_eq!(wave.len(), bodies.len());
            std::future::ready(Ok(wave))
        })
        .await
        .expect("even run_with succeeds");
        assert_eq!(
            decode_table_from_fit(&even_fit),
            vec![(1.0, 30.0), (2.0, 50.0)]
        );
    }

    #[tokio::test]
    async fn run_with_continues_after_invalid_decode_repeat_and_skips_when_none_valid() {
        let mut plan: std::collections::VecDeque<Vec<DecodeStreamSample>> = [
            invalid_decode_wave(1, decode_sample(&[0.0], Some(5))),
            invalid_decode_wave(1, decode_sample(&[0.0, 10.0], Some(1))),
            fixed_decode_wave(1, 15.0, Some(5)),
            fixed_decode_wave(1, 15.0, Some(5)),
            invalid_decode_wave(2, decode_sample(&[0.0], Some(5))),
            vec![
                decode_sample(&[0.0, 10.0, 20.0], Some(3)),
                decode_sample(&[30.0, 40.0, 50.0], Some(3)),
            ],
            invalid_decode_wave(2, decode_sample(&[0.0, 10.0], Some(1))),
            invalid_decode_wave(2, decode_sample(&[0.0, 10.0], Some(1))),
        ]
        .into();
        let mut wave_calls = Vec::new();
        let cfg = fixed_cfg(vec![32, 128], 4, Some(vec![1, 2]));
        let mut log = Vec::new();
        let fit = run_with(&cfg, 7, &mut log, echo_prefill, |bodies| {
            let wave = plan.pop_front().expect("wave");
            assert_eq!(wave.len(), bodies.len());
            wave_calls.push(bodies.len());
            std::future::ready(Ok(wave))
        })
        .await
        .expect("run_with succeeds with partial failure");

        assert_eq!(wave_calls, vec![1, 1, 1, 1, 2, 2, 2, 2]);
        let text = String::from_utf8(log).expect("utf8 log");
        assert!(
            text.contains("decode batch=1 step_ms=15.00 repeats=2/4"),
            "{text}"
        );
        assert!(
            text.contains(
                "note: decode batch=1 succeeded in only 2/4 repeats (completion_tokens below 2)"
            ),
            "{text}"
        );
        assert!(
            text.contains(
                "note: decode batch=2 skipped: completion_tokens below 2 (0/4 repeats valid)"
            ),
            "{text}"
        );
        assert!(fit.json.get("decode_table_vs_batch_ms").is_none());
        assert_eq!(
            fit.decode_failure.as_deref(),
            Some("decode sweep kept 1 of 2 batch sizes (< 2 required): batch=2: completion_tokens below 2")
        );

        let all_invalid_cfg = fixed_cfg(vec![32, 128], 2, Some(vec![1, 2]));
        let mut zero_log = Vec::new();
        let mut zero_plan: std::collections::VecDeque<Vec<DecodeStreamSample>> = [
            invalid_decode_wave(1, decode_sample(&[0.0], Some(5))),
            invalid_decode_wave(1, decode_sample(&[0.0], Some(5))),
            invalid_decode_wave(2, decode_sample(&[0.0, 10.0], Some(1))),
            invalid_decode_wave(2, decode_sample(&[0.0, 10.0], Some(1))),
        ]
        .into();
        let zero_fit = run_with(
            &all_invalid_cfg,
            7,
            &mut zero_log,
            echo_prefill,
            move |bodies| {
                let wave = zero_plan.pop_front().expect("zero wave");
                assert_eq!(wave.len(), bodies.len());
                std::future::ready(Ok(wave))
            },
        )
        .await
        .expect("all-invalid sweep still returns FitOutput");
        let zero_text = String::from_utf8(zero_log).expect("utf8 log");
        assert!(
            zero_text.contains(
                "note: decode sweep kept 0 of 2 batch sizes (< 2 required): omitted decode_table_vs_batch_ms"
            ),
            "{zero_text}"
        );
        assert_eq!(
            zero_fit.decode_failure.as_deref(),
            Some(
                "decode sweep kept 0 of 2 batch sizes (< 2 required): batch=1: fewer than 2 timed bursts; batch=2: completion_tokens below 2"
            )
        );
    }

    #[tokio::test]
    async fn run_with_aborts_batch_on_first_stream_error_and_keeps_other_batches() {
        let mut wave_calls = Vec::new();
        let cfg = fixed_cfg(vec![32, 128], 3, Some(vec![1, 4, 2]));
        let mut log = Vec::new();
        let fit = run_with(&cfg, 7, &mut log, echo_prefill, |bodies| {
            let b = bodies.len();
            wave_calls.push(b);
            if b == 4 {
                std::future::ready(Err(anyhow!("HTTP 429: overloaded")))
            } else {
                let step = if b == 1 { 15.0 } else { 50.0 };
                std::future::ready(Ok(fixed_decode_wave(b, step, Some(5))))
            }
        })
        .await
        .expect("run_with keeps other batches");

        assert_eq!(wave_calls, vec![1, 1, 1, 4, 2, 2, 2]);
        assert_eq!(fit.decode_failure, None);
        assert_eq!(decode_table_from_fit(&fit), vec![(1.0, 15.0), (2.0, 50.0)]);
        let text = String::from_utf8(log).expect("utf8 log");
        assert!(
            text.contains("note: decode batch=4 skipped: HTTP 429: overloaded"),
            "{text}"
        );

        let mut wave_calls_after_valid = Vec::new();
        let mut batch4_attempts = 0usize;
        let mut log_after_valid = Vec::new();
        let fit_after_valid = run_with(&cfg, 7, &mut log_after_valid, echo_prefill, |bodies| {
            let b = bodies.len();
            wave_calls_after_valid.push(b);
            if b == 4 {
                batch4_attempts += 1;
                if batch4_attempts == 1 {
                    std::future::ready(Ok(fixed_decode_wave(4, 30.0, Some(5))))
                } else {
                    std::future::ready(Err(anyhow!("HTTP 429: overloaded after valid repeat")))
                }
            } else {
                let step = if b == 1 { 15.0 } else { 50.0 };
                std::future::ready(Ok(fixed_decode_wave(b, step, Some(5))))
            }
        })
        .await
        .expect("run_with drops batch on error after valid repeat");

        assert_eq!(wave_calls_after_valid, vec![1, 1, 1, 4, 4, 2, 2, 2]);
        assert_eq!(fit_after_valid.decode_failure, None);
        assert_eq!(
            decode_table_from_fit(&fit_after_valid),
            vec![(1.0, 15.0), (2.0, 50.0)]
        );
        let text_after_valid = String::from_utf8(log_after_valid).expect("utf8 log");
        assert!(
            text_after_valid
                .contains("note: decode batch=4 skipped: HTTP 429: overloaded after valid repeat"),
            "{text_after_valid}"
        );
        assert!(
            !text_after_valid.contains("decode batch=4 step_ms="),
            "{text_after_valid}"
        );
        assert!(
            !text_after_valid.contains("note: decode batch=4 succeeded in only"),
            "{text_after_valid}"
        );
    }

    #[tokio::test]
    async fn run_with_batched_prefill_recovers_negative_intercept_skips_errors_and_handles_partials(
    ) {
        let mut cfg = fixed_cfg(vec![128, 1024], 3, None);
        cfg.batched_prefill_batches = Some(vec![2, 4, 6, 8]);
        cfg.batched_prefill_length = 1024;
        let sample = |started_ms, first_ms, prompt: u32| BatchedPrefillSample {
            usage: Some((prompt, 0)),
            started_ms,
            first_ms,
        };
        let prefill_40ms = |body: Value| async move {
            let words = prompt_word_count(&body) as u32;
            let ms = if words <= 128 { 10.0 } else { 40.0 };
            Ok((Some((words, 0)), ms))
        };
        let (mut seen_k4, mut seen_k6, mut seen_k8) = (0usize, 0usize, 0usize);
        let seen_leads = Arc::new(Mutex::new(Vec::<(usize, Duration)>::new()));
        let seen_leads_cb = Arc::clone(&seen_leads);
        let mut log = Vec::new();
        let fit = run_with_sweeps(
            &cfg,
            7,
            &mut log,
            prefill_40ms,
            |_| async { Ok(Vec::new()) },
            move |opener, burst, lead| {
                assert_eq!(opener["max_tokens"], 1, "opener requests 1 token");
                let k = burst.len();
                seen_leads_cb.lock().unwrap().push((k, lead));
                let is_split = if k == 4 {
                    seen_k4 += 1;
                    seen_k4 == 1
                } else if k == 6 {
                    seen_k6 += 1;
                    seen_k6 <= 2
                } else {
                    false
                };
                let k8_err = if k == 8 {
                    seen_k8 += 1;
                    seen_k8 == 3
                } else {
                    false
                };
                async move {
                    if k8_err {
                        bail!("HTTP 503: overloaded");
                    }
                    let opener_ms = 60.0;
                    // Deliberately off the (-25, 100/2048) line so writing the reference or k=8 fails the fit.
                    let pass_ms = match k {
                        1 => 55.0,
                        2 => 75.0,
                        8 => 900.0,
                        _ => 175.0,
                    };
                    let burst = if is_split {
                        (0..k)
                            .map(|i| {
                                let offset = if i < k / 2 { 60.0 } else { 175.0 };
                                sample(10.0 + i as f64 * 0.2, opener_ms + offset, 1024)
                            })
                            .collect()
                    } else {
                        (0..k)
                            .map(|i| sample(10.0 + i as f64 * 0.2, opener_ms + pass_ms, 1024))
                            .collect()
                    };
                    Ok(BatchedPrefillWave {
                        opener_first_ms: opener_ms,
                        opener_finished_before_burst: false,
                        burst,
                    })
                }
            },
        )
        .await
        .expect("batched sweep succeeds with 2 surviving burst sizes");
        assert_eq!(fit.batched_prefill_failure, None);
        let cal = Calibration::from_value(&fit.json).expect("negative intercept loads");
        let (intercept, slope) = cal.prefill_pass.expect("prefill_pass_ms written");
        assert!(
            (intercept + 25.0).abs() < 1e-9 && (slope - 100.0 / 2048.0).abs() < 1e-12,
            "got ({intercept}, {slope})"
        );
        let recorded_leads = seen_leads.lock().unwrap().clone();
        assert!(
            recorded_leads.iter().any(|&(k, _)| k == 1)
                && recorded_leads.iter().any(|&(k, _)| k >= 2),
            "expected both reference and burst waves: {recorded_leads:?}"
        );
        for &(k, lead) in &recorded_leads {
            assert_eq!(
                lead,
                Duration::from_millis(8),
                "k={k} should receive 20% of 40ms opener = 8ms, got {lead:?}"
            );
        }
        for (opener_ms, want_lead) in [
            (5.0, Duration::from_millis(2)),
            (200.0, Duration::from_millis(15)),
        ] {
            let mut clamp_cfg = fixed_cfg(vec![128, 1024], 1, None);
            clamp_cfg.batched_prefill_batches = Some(vec![2, 4]);
            clamp_cfg.batched_prefill_length = 1024;
            let leads = Arc::new(Mutex::new(Vec::<Duration>::new()));
            let leads_cb = Arc::clone(&leads);
            let _ = run_with_sweeps(
                &clamp_cfg,
                7,
                &mut Vec::new(),
                move |body| async move {
                    let words = prompt_word_count(&body) as u32;
                    Ok((Some((words, 0)), opener_ms))
                },
                |_| async { Ok(Vec::new()) },
                move |_opener, burst, lead| {
                    leads_cb.lock().unwrap().push(lead);
                    let k = burst.len();
                    async move {
                        Ok(BatchedPrefillWave {
                            opener_first_ms: opener_ms,
                            opener_finished_before_burst: false,
                            burst: (0..k)
                                .map(|i| sample(1.0 + i as f64 * 0.1, opener_ms * 2.0, 1024))
                                .collect(),
                        })
                    }
                },
            )
            .await
            .expect("clamp check sweep");
            let got = leads.lock().unwrap().clone();
            assert!(!got.is_empty());
            for lead in got {
                assert_eq!(
                    lead, want_lead,
                    "opener={opener_ms}ms should clamp lead to {want_lead:?}, got {lead:?}"
                );
            }
        }
        let text = String::from_utf8(log).expect("utf8");
        assert!(
            text.contains("batched_prefill ref total_uncached=1024 pass_ms=55.00 t1_ms=40.00")
                && text.contains(
                    "batched_prefill batch=2 total_uncached=2048 pass_ms=75.00 repeats=3/3"
                )
                && text.contains(
                    "batched_prefill batch=4 total_uncached=4096 pass_ms=175.00 repeats=2/3"
                )
                && text.contains("note: batched_prefill batch=4 succeeded in only 2/3 repeats")
                && text.contains("note: batched_prefill batch=6 skipped:")
                && text.contains("(1/3 repeats valid)")
                && text.contains("note: batched_prefill batch=8 skipped: HTTP 503: overloaded"),
            "{text}"
        );

        // Opener cap at 1024 words and smallest-entry fallback when every length exceeds 1024.
        for (lengths, want_opener_words) in [
            (vec![128, 1024, 2048, 4096], 1024usize),
            (vec![2048, 4096], 2048usize),
        ] {
            let mut cap_cfg = fixed_cfg(lengths.clone(), 1, None);
            cap_cfg.batched_prefill_batches = Some(vec![2, 4]);
            cap_cfg.batched_prefill_length = 512;
            let seen_openers = Arc::new(Mutex::new(Vec::<(usize, usize)>::new()));
            let seen_openers_cb = Arc::clone(&seen_openers);
            let cap_fit = run_with_sweeps(
                &cap_cfg,
                7,
                &mut Vec::new(),
                prefill_40ms,
                |_| async { Ok(Vec::new()) },
                move |opener, burst, _lead| {
                    let k = burst.len();
                    seen_openers_cb
                        .lock()
                        .unwrap()
                        .push((k, prompt_word_count(&opener)));
                    async move {
                        Ok(BatchedPrefillWave {
                            opener_first_ms: 50.0,
                            opener_finished_before_burst: false,
                            burst: (0..k)
                                .map(|i| sample(5.0 + i as f64 * 0.1, 100.0, 512))
                                .collect(),
                        })
                    }
                },
            )
            .await
            .expect("opener cap sweep");
            assert_eq!(cap_fit.batched_prefill_failure, None);
            let got = seen_openers.lock().unwrap().clone();
            assert_eq!(
                got,
                vec![
                    (1, want_opener_words),
                    (2, want_opener_words),
                    (4, want_opener_words),
                ],
                "lengths={lengths:?} must send {want_opener_words}-word opener for ref and every burst"
            );
        }

        // Per-cause reference failure hints.
        let dir = tempfile::tempdir().expect("tempdir");

        // 1) ref_pass_ms < 0.25 * T1 with ref_tokens BELOW prefill table -> --batched-prefill-length range hint.
        let mut below_table_cfg = cfg.clone();
        below_table_cfg.batched_prefill_length = 64;
        let below_table_ref = run_with_sweeps(
            &below_table_cfg,
            7,
            &mut Vec::new(),
            prefill_40ms,
            |_| async { Ok(Vec::new()) },
            move |_opener, burst, _lead| async move {
                let k = burst.len();
                let delta = if k == 1 { 1.0 } else { 75.0 };
                Ok(BatchedPrefillWave {
                    opener_first_ms: 60.0,
                    opener_finished_before_burst: false,
                    burst: (0..k)
                        .map(|i| sample(10.0 + i as f64 * 0.2, 60.0 + delta, 64))
                        .collect(),
                })
            },
        )
        .await
        .expect("below-table failed reference returns FitOutput");
        assert!(below_table_ref.json.get("prefill_pass_ms").is_none());
        assert_eq!(
            below_table_ref.batched_prefill_failure.as_deref(),
            Some(
                "batched prefill reference pass 1.00ms is below 2.50ms (0.25 * single-request 10.00ms); put --batched-prefill-length inside the range of --lengths or raise it"
            )
        );
        let out_path = dir.path().join("bad-ref-below-table.json");
        let err = write_fit_output(&out_path, &below_table_ref, &mut Vec::new())
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("put --batched-prefill-length inside the range of --lengths or raise it")
                && err.contains("holds no prefill_pass_ms"),
            "{err}"
        );
        Calibration::load(out_path.to_str().unwrap()).expect("fallback JSON loads");

        // 2) ref_pass_ms < 0.25 * T1 with ref_tokens ABOVE prefill table -> opener-hold / overhead hint (NOT range hint).
        let mut above_table_cfg = cfg.clone();
        above_table_cfg.batched_prefill_length = 2048;
        let above_table_ref = run_with_sweeps(
            &above_table_cfg,
            7,
            &mut Vec::new(),
            prefill_40ms,
            |_| async { Ok(Vec::new()) },
            move |_opener, burst, _lead| async move {
                let k = burst.len();
                Ok(BatchedPrefillWave {
                    opener_first_ms: 60.0,
                    opener_finished_before_burst: false,
                    burst: (0..k)
                        .map(|i| sample(10.0 + i as f64 * 0.2, 65.0, 2048))
                        .collect(),
                })
            },
        )
        .await
        .expect("above-table failed reference returns FitOutput");
        assert_eq!(
            above_table_ref.batched_prefill_failure.as_deref(),
            Some(
                "batched prefill reference pass 5.00ms is below 10.00ms (0.25 * single-request 40.00ms); opener did not hold the reference into its own pass, or the pass is short next to per-request overhead (raise --batched-prefill-length)"
            )
        );

        // 3) ref_pass_ms < 0.25 * T1 with ref_tokens INSIDE prefill table -> opener-hold / overhead hint.
        let mut in_range_cfg = cfg.clone();
        in_range_cfg.batched_prefill_length = 512;
        let in_range_ref = run_with_sweeps(
            &in_range_cfg,
            7,
            &mut Vec::new(),
            prefill_40ms,
            |_| async { Ok(Vec::new()) },
            move |_opener, burst, _lead| async move {
                let k = burst.len();
                Ok(BatchedPrefillWave {
                    opener_first_ms: 60.0,
                    opener_finished_before_burst: false,
                    burst: (0..k)
                        .map(|i| sample(10.0 + i as f64 * 0.2, 62.0, 512))
                        .collect(),
                })
            },
        )
        .await
        .expect("in-range failed reference returns FitOutput");
        assert_eq!(
            in_range_ref.batched_prefill_failure.as_deref(),
            Some(
                "batched prefill reference pass 2.00ms is below 5.71ms (0.25 * single-request 22.86ms); opener did not hold the reference into its own pass, or the pass is short next to per-request overhead (raise --batched-prefill-length)"
            )
        );

        // 4) reference arrived at/before opener -> opener-hold hint.
        let shared_ref = run_with_sweeps(
            &cfg,
            7,
            &mut Vec::new(),
            prefill_40ms,
            |_| async { Ok(Vec::new()) },
            move |_opener, burst, _lead| async move {
                let k = burst.len();
                Ok(BatchedPrefillWave {
                    opener_first_ms: 60.0,
                    opener_finished_before_burst: false,
                    burst: (0..k).map(|_| sample(10.0, 59.0, 1024)).collect(),
                })
            },
        )
        .await
        .expect("shared reference returns FitOutput");
        assert_eq!(
            shared_ref.batched_prefill_failure.as_deref(),
            Some(
                "batched prefill reference failed: reference first token arrived at or before opener (0/3 repeats valid); opener did not hold the reference into its own pass (opener too short or longer than the engine's per-pass budget, or a router is in between)"
            )
        );

        // 5) minority late-launched reference when opener is BELOW cap (512 < 1024) -> longer --lengths hint.
        let mut short_opener_cfg = cfg.clone();
        short_opener_cfg.lengths = vec![128, 512];
        let mut short_ref_seen = 0usize;
        let short_late_ref = run_with_sweeps(
            &short_opener_cfg,
            7,
            &mut Vec::new(),
            prefill_40ms,
            |_| async { Ok(Vec::new()) },
            move |_opener, burst, _lead| {
                let k = burst.len();
                let late = if k == 1 {
                    short_ref_seen += 1;
                    short_ref_seen > 1
                } else {
                    false
                };
                async move {
                    let started = if late { 70.0 } else { 10.0 };
                    Ok(BatchedPrefillWave {
                        opener_first_ms: 60.0,
                        opener_finished_before_burst: false,
                        burst: (0..k).map(|_| sample(started, 115.0, 1024)).collect(),
                    })
                }
            },
        )
        .await
        .expect("short-opener late reference returns FitOutput");
        assert!(short_late_ref.json.get("prefill_pass_ms").is_none());
        assert_eq!(
            short_late_ref.batched_prefill_failure.as_deref(),
            Some(
                "batched prefill reference failed: reference did not finish launching before opener completed (1/3 repeats valid); opener is too short, include a longer --lengths entry up to 1024"
            )
        );

        // 6) minority late-launched reference when opener is AT cap (1024) -> stall / fast-engine hint.
        let mut cap_ref_seen = 0usize;
        let cap_late_ref = run_with_sweeps(
            &cfg,
            7,
            &mut Vec::new(),
            prefill_40ms,
            |_| async { Ok(Vec::new()) },
            move |_opener, burst, _lead| {
                let k = burst.len();
                let late = if k == 1 {
                    cap_ref_seen += 1;
                    cap_ref_seen > 1
                } else {
                    false
                };
                async move {
                    let started = if late { 70.0 } else { 10.0 };
                    Ok(BatchedPrefillWave {
                        opener_first_ms: 60.0,
                        opener_finished_before_burst: false,
                        burst: (0..k).map(|_| sample(started, 115.0, 1024)).collect(),
                    })
                }
            },
        )
        .await
        .expect("cap-opener late reference returns FitOutput");
        assert!(cap_late_ref.json.get("prefill_pass_ms").is_none());
        assert_eq!(
            cap_late_ref.batched_prefill_failure.as_deref(),
            Some(
                "batched prefill reference failed: reference did not finish launching before opener completed (1/3 repeats valid); opener is already at 1024 words: check for a client launch stall or an engine answering much faster than in the prefill sweep"
            )
        );

        // Fitted intercept outside loader +-86400000 bound -> omit line, loadable fallback, non-zero exit.
        let mut extreme_cfg = fixed_cfg(vec![128, 1024], 1, None);
        extreme_cfg.batched_prefill_batches = Some(vec![2, 4]);
        extreme_cfg.batched_prefill_length = 1024;
        let extreme_fit = run_with_sweeps(
            &extreme_cfg,
            7,
            &mut Vec::new(),
            prefill_40ms,
            |_| async { Ok(Vec::new()) },
            move |_opener, burst, _lead| async move {
                let k = burst.len();
                let (pass_ms, prompts): (f64, Vec<u32>) = match k {
                    1 => (40.0, vec![1024]),
                    2 => (2_000.0, vec![32_768, 32_768]), // total = 65536
                    _ => (4_000.0, vec![16_384, 16_384, 16_384, 16_385]), // total = 65537 -> intercept = -131_070_000
                };
                Ok(BatchedPrefillWave {
                    opener_first_ms: 60.0,
                    opener_finished_before_burst: false,
                    burst: prompts
                        .into_iter()
                        .enumerate()
                        .map(|(i, p)| sample(10.0 + i as f64 * 0.1, 60.0 + pass_ms, p))
                        .collect(),
                })
            },
        )
        .await
        .expect("out-of-bounds fitted line returns FitOutput");
        assert!(extreme_fit.json.get("prefill_pass_ms").is_none());
        let extreme_path = dir.path().join("extreme-fit.json");
        let extreme_err = write_fit_output(&extreme_path, &extreme_fit, &mut Vec::new())
            .unwrap_err()
            .to_string();
        assert!(
            extreme_err.contains("prefill_pass_ms.intercept_ms")
                && extreme_err.contains("holds no prefill_pass_ms"),
            "{extreme_err}"
        );
        Calibration::load(extreme_path.to_str().unwrap())
            .expect("fallback JSON after rejected fit still loads");

        let collapsed_calls = Arc::new(AtomicUsize::new(0));
        let collapsed_calls_cb = Arc::clone(&collapsed_calls);
        let mut collapsed_log = Vec::new();
        let collapsed = run_with_sweeps(
            &cfg,
            7,
            &mut collapsed_log,
            |_body| async { Ok((Some((32, 0)), 20.0)) },
            |_| async { Ok(Vec::new()) },
            move |_opener, _burst, _lead| {
                collapsed_calls_cb.fetch_add(1, AtomicOrdering::SeqCst);
                async { bail!("must not run batched wave on 1-point prefill table") }
            },
        )
        .await
        .expect("collapsed prefill returns FitOutput");
        assert_eq!(collapsed_calls.load(AtomicOrdering::SeqCst), 0);
        assert!(collapsed.json.get("prefill_pass_ms").is_none());
        let collapsed_text = String::from_utf8(collapsed_log).expect("utf8");
        assert!(
            collapsed_text.contains("skipped batched prefill sweep"),
            "{collapsed_text}"
        );
        let collapsed_path = dir.path().join("collapsed-batched.json");
        let collapsed_err = write_fit_output(&collapsed_path, &collapsed, &mut Vec::new())
            .unwrap_err()
            .to_string();
        assert!(
            collapsed_err.contains("holds no prefill_pass_ms"),
            "{collapsed_err}"
        );

        let mut both_cfg = cfg.clone();
        both_cfg.decode_batches = Some(vec![1, 2]);
        let both_fail = run_with_sweeps(
            &both_cfg,
            7,
            &mut Vec::new(),
            prefill_40ms,
            |_| async { bail!("decode boom") },
            |_, _, _| async { bail!("batched boom") },
        )
        .await
        .expect("dual failure returns FitOutput");
        let both_path = dir.path().join("both-fail.json");
        assert_eq!(
            both_fail.batched_prefill_failure.as_deref(),
            Some("batched prefill reference failed: batched boom")
        );
        let both_err = write_fit_output(&both_path, &both_fail, &mut Vec::new())
            .unwrap_err()
            .to_string();
        assert!(
            both_err.contains("decode boom")
                && both_err.contains("batched boom")
                && !both_err.contains("inside the range of --lengths")
                && both_err.contains("decode_table_vs_batch_ms")
                && both_err.contains("prefill_pass_ms"),
            "{both_err}"
        );
        Calibration::load(both_path.to_str().unwrap()).expect("dual-failure file still loads");

        let zero_ref = run_with_sweeps(
            &cfg,
            7,
            &mut Vec::new(),
            prefill_40ms,
            |_| async { Ok(Vec::new()) },
            move |_opener, burst, _lead| async move {
                let k = burst.len();
                Ok(BatchedPrefillWave {
                    opener_first_ms: 60.0,
                    opener_finished_before_burst: false,
                    burst: (0..k)
                        .map(|_| BatchedPrefillSample {
                            usage: Some((1024, 1024)),
                            started_ms: 10.0,
                            first_ms: 115.0,
                        })
                        .collect(),
                })
            },
        )
        .await
        .expect("zero-uncached reference returns FitOutput");
        assert!(zero_ref.json.get("prefill_pass_ms").is_none());
        assert_eq!(
            zero_ref.batched_prefill_failure.as_deref(),
            Some(
                "batched prefill reference failed: reference request had zero uncached tokens (0/3 repeats valid)"
            )
        );

        let mut slope_cfg = fixed_cfg(vec![128, 1024], 1, None);
        slope_cfg.batched_prefill_batches = Some(vec![2, 4]);
        slope_cfg.batched_prefill_length = 1024;
        let mut falling_log = Vec::new();
        let falling = run_with_sweeps(
            &slope_cfg,
            7,
            &mut falling_log,
            prefill_40ms,
            |_| async { Ok(Vec::new()) },
            move |_opener, burst, _lead| async move {
                let k = burst.len();
                let pass_ms = match k {
                    1 => 40.0,
                    2 => 60.0,
                    _ => 50.0,
                };
                Ok(BatchedPrefillWave {
                    opener_first_ms: 60.0,
                    opener_finished_before_burst: false,
                    burst: (0..k)
                        .map(|i| sample(10.0 + i as f64 * 0.1, 60.0 + pass_ms, 1024))
                        .collect(),
                })
            },
        )
        .await
        .expect("falling batched sweep returns FitOutput");
        assert!(falling.json.get("prefill_pass_ms").is_none());
        let want_neg_msg = "batched prefill sweep fell by 1.000e1 ms over 2048.0 tokens (raw slope -4.883e-3 ms/token, exceeding 1e-9 * mean 55.00 ms); rerun with more --repeats or burst sizes further apart";
        assert_eq!(
            falling.batched_prefill_failure.as_deref(),
            Some(want_neg_msg)
        );
        let falling_text = String::from_utf8(falling_log).expect("utf8");
        assert!(
            falling_text.contains(&format!("note: {want_neg_msg}: omitted prefill_pass_ms")),
            "{falling_text}"
        );
        let falling_path = dir.path().join("falling-slope.json");
        let falling_err = write_fit_output(&falling_path, &falling, &mut Vec::new())
            .unwrap_err()
            .to_string();
        assert!(
            falling_err.contains(want_neg_msg) && falling_err.contains("holds no prefill_pass_ms"),
            "{falling_err}"
        );
        Calibration::load(falling_path.to_str().unwrap())
            .expect("fallback JSON after negative slope still loads");

        let flat = run_with_sweeps(
            &slope_cfg,
            7,
            &mut Vec::new(),
            prefill_40ms,
            |_| async { Ok(Vec::new()) },
            move |_opener, burst, _lead| async move {
                let k = burst.len();
                let pass_ms = if k == 1 { 40.0 } else { 60.0 };
                Ok(BatchedPrefillWave {
                    opener_first_ms: 60.0,
                    opener_finished_before_burst: false,
                    burst: (0..k)
                        .map(|i| sample(10.0 + i as f64 * 0.1, 60.0 + pass_ms, 1024))
                        .collect(),
                })
            },
        )
        .await
        .expect("flat batched sweep succeeds");
        assert_eq!(flat.batched_prefill_failure, None);
        let flat_cal = Calibration::from_value(&flat.json).expect("flat line loads");
        assert_eq!(flat_cal.prefill_pass, Some((60.0, 0.0)));
    }

    #[tokio::test]
    async fn run_with_batched_prefill_flat_tolerance_bounds() {
        let sample = |started_ms, first_ms, prompt: u32| BatchedPrefillSample {
            usage: Some((prompt, 0)),
            started_ms,
            first_ms,
        };
        let prefill_40ms = |body: Value| async move {
            let words = prompt_word_count(&body) as u32;
            let ms = if words <= 128 { 10.0 } else { 40.0 };
            Ok((Some((words, 0)), ms))
        };

        // (a) 3-point identical times [1024, 2048, 4096] at 60.3 ms (line_stats rounds to -6.6e-34) -> accepted with slope 0.
        let mut flat3_cfg = fixed_cfg(vec![128, 1024], 1, None);
        flat3_cfg.batched_prefill_batches = Some(vec![2, 4, 8]);
        flat3_cfg.batched_prefill_length = 512;
        let flat3 = run_with_sweeps(
            &flat3_cfg,
            7,
            &mut Vec::new(),
            prefill_40ms,
            |_| async { Ok(Vec::new()) },
            move |_opener, burst, _lead| async move {
                let k = burst.len();
                let pass_ms = if k == 1 { 40.0 } else { 60.3 };
                Ok(BatchedPrefillWave {
                    opener_first_ms: 60.0,
                    opener_finished_before_burst: false,
                    burst: (0..k)
                        .map(|i| sample(10.0 + i as f64 * 0.1, 60.0 + pass_ms, 512))
                        .collect(),
                })
            },
        )
        .await
        .expect("3-point flat sweep succeeds");
        assert_eq!(flat3.batched_prefill_failure, None);
        let flat3_cal = Calibration::from_value(&flat3.json).expect("3-point flat loads");
        assert_eq!(flat3_cal.prefill_pass.expect("prefill_pass_ms").1, 0.0);

        // (b) equally spaced totals [1024, 2048, 3072] with symmetric times (a, b, a) -> accepted with slope 0.
        let mut aba_cfg = fixed_cfg(vec![128, 1024], 1, None);
        aba_cfg.batched_prefill_batches = Some(vec![2, 4, 6]);
        aba_cfg.batched_prefill_length = 512;
        let aba = run_with_sweeps(
            &aba_cfg,
            7,
            &mut Vec::new(),
            prefill_40ms,
            |_| async { Ok(Vec::new()) },
            move |_opener, burst, _lead| async move {
                let k = burst.len();
                let pass_ms = match k {
                    1 => 40.0,
                    4 => 70.1,
                    _ => 60.3,
                };
                Ok(BatchedPrefillWave {
                    opener_first_ms: 60.0,
                    opener_finished_before_burst: false,
                    burst: (0..k)
                        .map(|i| sample(10.0 + i as f64 * 0.1, 60.0 + pass_ms, 512))
                        .collect(),
                })
            },
        )
        .await
        .expect("symmetric a,b,a sweep succeeds");
        assert_eq!(aba.batched_prefill_failure, None);
        let aba_cal = Calibration::from_value(&aba.json).expect("a,b,a loads");
        assert_eq!(aba_cal.prefill_pass.expect("prefill_pass_ms").1, 0.0);

        let mut two_pt_cfg = fixed_cfg(vec![128, 1024], 1, None);
        two_pt_cfg.batched_prefill_batches = Some(vec![2, 4]);
        two_pt_cfg.batched_prefill_length = 1024;

        // (c) drop of 1e-12 of mean over swept range -> within FLAT_REL (1e-9), accepted with slope 0.
        let tiny_fall = run_with_sweeps(
            &two_pt_cfg,
            7,
            &mut Vec::new(),
            prefill_40ms,
            |_| async { Ok(Vec::new()) },
            move |_opener, burst, _lead| async move {
                let k = burst.len();
                let pass_ms = match k {
                    1 => 40.0,
                    2 => 100.0,
                    _ => 100.0 - 1e-10,
                };
                Ok(BatchedPrefillWave {
                    opener_first_ms: 60.0,
                    opener_finished_before_burst: false,
                    burst: (0..k)
                        .map(|i| sample(10.0 + i as f64 * 0.1, 60.0 + pass_ms, 1024))
                        .collect(),
                })
            },
        )
        .await
        .expect("1e-12 fall succeeds");
        assert_eq!(tiny_fall.batched_prefill_failure, None);
        let tiny_cal = Calibration::from_value(&tiny_fall.json).expect("1e-12 fall loads");
        assert_eq!(tiny_cal.prefill_pass.expect("prefill_pass_ms").1, 0.0);

        // (d) drop of 1e-6 of mean over swept range -> exceeds FLAT_REL (1e-9), refused with boundary message.
        let small_fall = run_with_sweeps(
            &two_pt_cfg,
            7,
            &mut Vec::new(),
            prefill_40ms,
            |_| async { Ok(Vec::new()) },
            move |_opener, burst, _lead| async move {
                let k = burst.len();
                let pass_ms = match k {
                    1 => 40.0,
                    2 => 100.0,
                    _ => 100.0 - 1e-4,
                };
                Ok(BatchedPrefillWave {
                    opener_first_ms: 60.0,
                    opener_finished_before_burst: false,
                    burst: (0..k)
                        .map(|i| sample(10.0 + i as f64 * 0.1, 60.0 + pass_ms, 1024))
                        .collect(),
                })
            },
        )
        .await
        .expect("1e-6 fall returns FitOutput");
        assert!(small_fall.json.get("prefill_pass_ms").is_none());
        assert_eq!(
            small_fall.batched_prefill_failure.as_deref(),
            Some(
                "batched prefill sweep fell by 1.000e-4 ms over 2048.0 tokens (raw slope -4.883e-8 ms/token, exceeding 1e-9 * mean 100.00 ms); rerun with more --repeats or burst sizes further apart"
            )
        );

        // (e) drop just above FLAT_REL * mean (2e-7 ms vs 1e-7 ms bound) -> neither drop nor slope prints as zero.
        let mut edge_log = Vec::new();
        let edge_fall = run_with_sweeps(
            &two_pt_cfg,
            7,
            &mut edge_log,
            prefill_40ms,
            |_| async { Ok(Vec::new()) },
            move |_opener, burst, _lead| async move {
                let k = burst.len();
                let pass_ms = match k {
                    1 => 40.0,
                    2 => 100.0,
                    _ => 100.0 - 2e-7,
                };
                Ok(BatchedPrefillWave {
                    opener_first_ms: 60.0,
                    opener_finished_before_burst: false,
                    burst: (0..k)
                        .map(|i| sample(10.0 + i as f64 * 0.1, 60.0 + pass_ms, 1024))
                        .collect(),
                })
            },
        )
        .await
        .expect("just-above-bound fall returns FitOutput");
        assert!(edge_fall.json.get("prefill_pass_ms").is_none());
        let want_edge_msg = "batched prefill sweep fell by 2.000e-7 ms over 2048.0 tokens (raw slope -9.766e-11 ms/token, exceeding 1e-9 * mean 100.00 ms); rerun with more --repeats or burst sizes further apart";
        assert_eq!(
            edge_fall.batched_prefill_failure.as_deref(),
            Some(want_edge_msg)
        );
        let edge_text = String::from_utf8(edge_log).expect("utf8");
        assert!(
            edge_text.contains(&format!("note: {want_edge_msg}: omitted prefill_pass_ms")),
            "{edge_text}"
        );

        // (f) fractional 0.5-token median span -> span preserves its decimal place instead of printing 0.
        let mut frac_cfg = fixed_cfg(vec![128, 1024], 2, None);
        frac_cfg.batched_prefill_batches = Some(vec![2, 4]);
        frac_cfg.batched_prefill_length = 1024;
        let seen_k4 = Arc::new(AtomicUsize::new(0));
        let seen_k4_cb = Arc::clone(&seen_k4);
        let mut frac_log = Vec::new();
        let frac_fall = run_with_sweeps(
            &frac_cfg,
            7,
            &mut frac_log,
            prefill_40ms,
            |_| async { Ok(Vec::new()) },
            move |_opener, burst, _lead| {
                let k = burst.len();
                let rep = if k == 4 {
                    seen_k4_cb.fetch_add(1, AtomicOrdering::SeqCst)
                } else {
                    0
                };
                async move {
                    let (pass_ms, tokens): (f64, Vec<u32>) = match k {
                        1 => (40.0, vec![1024]),
                        2 => (100.0, vec![1024, 1024]),
                        _ => (
                            100.0 - 2e-7,
                            if rep == 0 {
                                vec![512, 512, 512, 512]
                            } else {
                                vec![512, 512, 512, 513]
                            },
                        ),
                    };
                    Ok(BatchedPrefillWave {
                        opener_first_ms: 60.0,
                        opener_finished_before_burst: false,
                        burst: tokens
                            .into_iter()
                            .enumerate()
                            .map(|(i, n)| sample(10.0 + i as f64 * 0.1, 60.0 + pass_ms, n))
                            .collect(),
                    })
                }
            },
        )
        .await
        .expect("fractional-span fall returns FitOutput");
        assert!(frac_fall.json.get("prefill_pass_ms").is_none());
        let want_frac_msg = "batched prefill sweep fell by 2.000e-7 ms over 0.5 tokens (raw slope -4.000e-7 ms/token, exceeding 1e-9 * mean 100.00 ms); rerun with more --repeats or burst sizes further apart";
        assert_eq!(
            frac_fall.batched_prefill_failure.as_deref(),
            Some(want_frac_msg)
        );
        let frac_text = String::from_utf8(frac_log).expect("utf8");
        assert!(
            frac_text.contains(&format!("note: {want_frac_msg}: omitted prefill_pass_ms")),
            "{frac_text}"
        );
    }

    #[tokio::test]
    async fn run_with_aggregates_prefill_medians_warnings_and_skips_decode_below_two_uncached() {
        let mut prefill_plan: std::collections::VecDeque<(Option<(u32, u32)>, f64)> = [
            (Some((48, 8)), 100.0),
            (Some((64, 4)), 10.0),
            (Some((32, 0)), 20.0),
            (Some((184, 4)), 40.0),
            (Some((112, 0)), 60.0),
            (Some((132, 4)), 400.0),
        ]
        .into();
        let cfg = fixed_cfg(vec![32, 128], 3, None);
        let mut log = Vec::new();
        let fit = run_with(
            &cfg,
            7,
            &mut log,
            move |_| std::future::ready(Ok(prefill_plan.pop_front().expect("prefill sample"))),
            |_| std::future::ready(Ok(Vec::new())),
        )
        .await
        .expect("prefill median sweep");

        assert_eq!(calibrated_table(fit), vec![(40.0, 20.0), (128.0, 60.0)]);
        let text = String::from_utf8(log).expect("utf8 log");
        assert!(
            text.contains("prefill len=32 uncached=40 ttft_ms=20.00 repeats=3"),
            "{text}"
        );
        assert!(
            text.contains("prefill len=128 uncached=128 ttft_ms=60.00 repeats=3"),
            "{text}"
        );

        let mut no_usage_log = Vec::new();
        let no_usage_fit = run_with(
            &cfg,
            7,
            &mut no_usage_log,
            |body| {
                let words = prompt_word_count(&body) as f64;
                std::future::ready(Ok((None, words)))
            },
            |_| std::future::ready(Ok(Vec::new())),
        )
        .await
        .expect("no-usage prefill sweep");
        assert_eq!(
            calibrated_table(no_usage_fit),
            vec![(32.0, 32.0), (128.0, 128.0)]
        );
        let no_usage_text = String::from_utf8(no_usage_log).expect("utf8 log");
        assert_eq!(
            no_usage_text
                .matches("falling back to requested prompt lengths")
                .count(),
            1,
            "{no_usage_text}"
        );

        let mut decode_calls = 0usize;
        let collapsed_cfg = fixed_cfg(vec![32, 128], 2, Some(vec![1, 2]));
        let mut collapsed_log = Vec::new();
        let collapsed_fit = run_with(
            &collapsed_cfg,
            7,
            &mut collapsed_log,
            |_| std::future::ready(Ok((Some((32, 0)), 15.0))),
            |_| {
                decode_calls += 1;
                std::future::ready(Ok(fixed_decode_wave(1, 15.0, Some(5))))
            },
        )
        .await
        .expect("collapsed prefill still returns FitOutput");
        assert_eq!(decode_calls, 0);
        assert!(collapsed_fit.json.get("decode_table_vs_batch_ms").is_none());
        assert_eq!(
            collapsed_fit.decode_failure.as_deref(),
            Some("prefill sweep measured fewer than 2 distinct uncached lengths (1)")
        );
        let collapsed_text = String::from_utf8(collapsed_log).expect("utf8 log");
        assert!(
            collapsed_text.contains(
                "note: prefill sweep measured fewer than 2 distinct uncached lengths (1): skipped decode sweep"
            ),
            "{collapsed_text}"
        );
    }

    #[tokio::test]
    async fn run_with_emits_decode_notes_once_checks_request_bodies_and_ratio_helper() {
        assert_eq!(
            high_tokens_per_event_ratio(&[decode_sample(&[0.0, 10.0, 20.0], Some(3))]),
            None
        );
        assert_eq!(
            high_tokens_per_event_ratio(&[decode_sample(&[0.0, 10.0, 20.0], None)]),
            None
        );
        assert_eq!(
            high_tokens_per_event_ratio(&[DecodeStreamSample {
                bursts: Vec::new(),
                completion_tokens: Some(10),
            }]),
            None
        );
        assert_eq!(
            high_tokens_per_event_ratio(&[decode_sample(&[0.0, 10.0, 20.0], Some(6))]),
            Some(2.0)
        );

        let mut cfg = fixed_cfg(vec![32, 128], 3, Some(vec![1, 2]));
        cfg.answer_tokens = 5;
        cfg.decode_tokens = 24;
        cfg.chat_template_kwargs = Some(json!({"enable_thinking": false}));
        let mut prefill_bodies = Vec::new();
        let mut decode_bodies = Vec::new();
        let mut log = Vec::new();
        let fit = run_with(
            &cfg,
            42,
            &mut log,
            |body| {
                let words = prompt_word_count(&body) as u32;
                prefill_bodies.push(body);
                std::future::ready(Ok((Some((words, 0)), f64::from(words))))
            },
            |bodies| {
                let b = bodies.len();
                decode_bodies.extend(bodies);
                let mut wave = fixed_decode_wave(b, 20.0, Some(10));
                if b == 2 {
                    wave[1].completion_tokens = None;
                }
                std::future::ready(Ok(wave))
            },
        )
        .await
        .expect("notes and bodies sweep");

        assert_eq!(fit.decode_failure, None);
        let text = String::from_utf8(log).expect("utf8 log");
        assert_eq!(
            text.matches("no completion_tokens in decode stream")
                .count(),
            1,
            "{text}"
        );
        assert_eq!(
            text.matches("completion tokens per visible event").count(),
            1,
            "{text}"
        );

        assert_eq!(prefill_bodies.len(), 6);
        assert_eq!(decode_bodies.len(), 9);
        let mut prompts = std::collections::HashSet::new();
        for body in &prefill_bodies {
            assert_eq!(body["max_tokens"], json!(cfg.answer_tokens));
            assert_eq!(body["stream"], json!(true));
            assert_eq!(body["stream_options"]["include_usage"], json!(true));
            assert_eq!(
                body["chat_template_kwargs"],
                json!({"enable_thinking": false})
            );
            assert!(prompts.insert(body["messages"][0]["content"].as_str().unwrap().to_string()));
        }
        for body in &decode_bodies {
            assert_eq!(body["max_tokens"], json!(cfg.decode_tokens));
            assert_eq!(body["stream"], json!(true));
            assert_eq!(body["stream_options"]["include_usage"], json!(true));
            assert_eq!(
                body["chat_template_kwargs"],
                json!({"enable_thinking": false})
            );
            assert_eq!(prompt_word_count(body), DECODE_PROMPT_WORDS);
            assert!(prompts.insert(body["messages"][0]["content"].as_str().unwrap().to_string()));
        }
    }
}
