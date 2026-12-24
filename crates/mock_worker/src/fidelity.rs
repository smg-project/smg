//! Compare two `replay` output folders (reference vs candidate) and score fidelity.

use std::collections::{BTreeMap, HashMap, HashSet};

const U32_COLS: [&str; 3] = ["prompt_tokens", "completion_tokens", "cached_tokens"];
const F64_COLS: [&str; 3] = ["ttft_ms", "latency_ms", "itl_mean_ms"];
const GATE_REL_EPS: f64 = 1e-9;

#[derive(Clone, Copy)]
enum Kind {
    Pct(usize, f64),
    MeanAbsPctErr(usize),
    CachedMae,
    ReuseDiff,
    Ne(usize),
    Status,
}

use Kind::{CachedMae, MeanAbsPctErr, Ne, Pct, ReuseDiff, Status};

// Indices into `F64_COLS` (0=ttft_ms, 1=latency_ms, 2=itl_mean_ms) and `U32_COLS` (0=prompt, 1=completion, 2=cached).
const SPECS: &[(&str, &str, Kind)] = &[
    ("ttft_p50_rel_err", "pct", Pct(0, 0.5)),
    ("ttft_p90_rel_err", "pct", Pct(0, 0.9)),
    ("ttft_p99_rel_err", "pct", Pct(0, 0.99)),
    ("ttft_mape", "pct", MeanAbsPctErr(0)),
    ("itl_mean_p50_rel_err", "pct", Pct(2, 0.5)),
    ("itl_mean_p90_rel_err", "pct", Pct(2, 0.9)),
    ("itl_mean_p99_rel_err", "pct", Pct(2, 0.99)),
    ("itl_mean_mape", "pct", MeanAbsPctErr(2)),
    ("latency_p50_rel_err", "pct", Pct(1, 0.5)),
    ("latency_p90_rel_err", "pct", Pct(1, 0.9)),
    ("latency_p99_rel_err", "pct", Pct(1, 0.99)),
    ("latency_mape", "pct", MeanAbsPctErr(1)),
    ("cached_tokens_mae_share", "ratio", CachedMae),
    ("prefix_reuse_diff", "ratio", ReuseDiff),
    ("prompt_tokens_mismatch", "ratio", Ne(0)),
    ("completion_tokens_mismatch", "ratio", Ne(1)),
    ("status_mismatch", "ratio", Status),
];

pub type Rows = BTreeMap<usize, RequestRow>;

#[derive(Debug, Clone, PartialEq)]
pub struct RequestRow {
    pub trace_row: Option<usize>,
    pub trace_ts_ms: Option<u64>,
    pub trace_input_length: Option<u32>,
    pub ok: Option<bool>,
    pub u32s: [Option<u32>; 3],
    pub f64s: [Option<f64>; 3],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowCounts {
    pub reference_rows: usize,
    pub candidate_rows: usize,
    pub joined_rows: usize,
    pub both_ok_rows: usize,
    pub prompt_tokens_mismatch_rows: usize,
    pub missing_cells: Vec<(&'static str, usize)>,
    pub zero_ref_timing: Vec<(&'static str, usize)>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Measure {
    pub metric: &'static str,
    pub value: Option<f64>,
    pub unit: &'static str,
    pub noise: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    pub counts: RowCounts,
    pub repeat_counts: Option<RowCounts>,
    pub measures: Vec<Measure>,
}

pub fn parse_requests_csv(text: &str, label: &str) -> Result<Rows, String> {
    let mut lines = text.lines();
    let header = lines
        .next()
        .ok_or_else(|| format!("{label}:1: empty file, expected CSV header"))?;
    let hcols: Vec<&str> = header.split(',').map(str::trim).collect();
    let mut map = HashMap::with_capacity(hcols.len());
    for (i, &name) in hcols.iter().enumerate() {
        if map.insert(name, i).is_some() {
            return Err(format!("{label}:1: duplicate column '{name}'"));
        }
    }
    let col = |n| {
        map.get(n)
            .copied()
            .ok_or_else(|| format!("{label}:1: missing '{n}'"))
    };
    let (row_i, status_i) = (col("row")?, col("status")?);
    let trace_row_i = map.get("trace_row").copied();
    let (ts_i, len_i) = (
        map.get("trace_ts_ms").copied(),
        map.get("trace_input_length").copied(),
    );
    let u_idx = [col(U32_COLS[0])?, col(U32_COLS[1])?, col(U32_COLS[2])?];
    let f_idx = [col(F64_COLS[0])?, col(F64_COLS[1])?, col(F64_COLS[2])?];

    let (hlen, mut seen_trace, mut rows) = (hcols.len(), HashSet::new(), BTreeMap::new());
    for (i, line) in lines.enumerate() {
        let (ln, c): (_, Vec<_>) = (i + 2, line.split(',').collect());
        if c.len() != hlen {
            return Err(format!(
                "{label}:{ln}: expected {hlen} columns, got {}",
                c.len()
            ));
        }
        let bad = |col, s| format!("{label}:{ln}: invalid {col} '{s}'");
        let raw = c[row_i].trim();
        let row: usize = raw.parse().map_err(|_| bad("row", raw))?;
        if rows.contains_key(&row) {
            return Err(format!("{label}:{ln}: duplicate row {row}"));
        }
        let trace_row = match trace_row_i {
            Some(ci) => {
                let s = c[ci].trim();
                let tr: usize = s.parse().map_err(|_| bad("trace_row", s))?;
                if !seen_trace.insert(tr) {
                    return Err(format!("{label}:{ln}: duplicate trace_row {tr}"));
                }
                Some(tr)
            }
            None => None,
        };
        let trace_ts_ms = ts_i
            .map(|ci| c[ci].trim())
            .filter(|s| !s.is_empty())
            .map(|s| s.parse().map_err(|_| bad("trace_ts_ms", s)))
            .transpose()?;
        let trace_input_length = len_i
            .map(|ci| c[ci].trim())
            .filter(|s| !s.is_empty())
            .map(|s| s.parse().map_err(|_| bad("trace_input_length", s)))
            .transpose()?;
        let (mut u32s, mut f64s) = ([None; 3], [None; 3]);
        for (k, &ci) in u_idx.iter().enumerate() {
            let s = c[ci].trim();
            if !s.is_empty() {
                u32s[k] = Some(s.parse().map_err(|_| bad(U32_COLS[k], s))?);
            }
        }
        for (k, &ci) in f_idx.iter().enumerate() {
            let s = c[ci].trim();
            if !s.is_empty() {
                let v = s.parse::<f64>().ok().filter(|v| v.is_finite() && *v >= 0.0);
                f64s[k] = Some(v.ok_or_else(|| bad(F64_COLS[k], s))?);
            }
        }
        let st = c[status_i].trim();
        let ok = (!st.is_empty()).then(|| st == "ok");
        // `replay` writes `prompt_tokens=0` when a stream omits `usage`; a served chat always has >=1 prompt token.
        if ok == Some(true) && u32s[0] == Some(0) {
            u32s[0] = None;
        }
        rows.insert(
            row,
            RequestRow {
                trace_row,
                trace_ts_ms,
                trace_input_length,
                ok,
                u32s,
                f64s,
            },
        );
    }
    Ok(rows)
}

fn check_alignment(a: &Rows, b: &Rows, la: &str, lb: &str) -> Result<(), String> {
    for (&row, ra) in a {
        let Some(rb) = b.get(&row) else {
            continue;
        };
        if let (Some(x), Some(y)) = (ra.trace_row, rb.trace_row) {
            if x != y {
                return Err(format!(
                    "row {row}: trace_row {x} vs {y} ({la} vs {lb}); inputs replayed different trace windows (same --skip?)"
                ));
            }
        }
        if let (Some(x), Some(y)) = (ra.trace_ts_ms, rb.trace_ts_ms) {
            if x != y {
                return Err(format!(
                    "row {row}: trace_ts_ms {x} vs {y} ({la} vs {lb}); inputs replayed different trace rows (same --trace and --skip?)"
                ));
            }
        }
        if let (Some(x), Some(y)) = (ra.trace_input_length, rb.trace_input_length) {
            if x != y {
                return Err(format!(
                    "row {row}: trace_input_length {x} vs {y} ({la} vs {lb}); inputs replayed different trace rows (same --trace and --skip?)"
                ));
            }
        }
    }
    Ok(())
}

struct PairResult {
    report: Report,
    keys: Vec<usize>,
    contrib: Vec<HashSet<usize>>,
}

pub fn compare(
    reference: &Rows,
    candidate: &Rows,
    repeat: Option<&Rows>,
) -> Result<Report, String> {
    check_alignment(reference, candidate, "reference", "candidate")?;
    let PairResult {
        report: mut main,
        keys: matched_keys,
        contrib,
    } = compare_pair(reference, candidate, "candidate", true, None)?;
    if let Some(rep) = repeat {
        check_alignment(reference, rep, "reference", "reference-repeat")?;
        check_alignment(candidate, rep, "candidate", "reference-repeat")?;
        let matched_ref: Rows = matched_keys
            .into_iter()
            .filter_map(|k| Some((k, reference.get(&k)?.clone())))
            .collect();
        let PairResult {
            report: noise,
            contrib: rep_contrib,
            ..
        } = compare_pair(&matched_ref, rep, "reference-repeat", false, Some(&contrib))?;
        for ((m, n), (need, got)) in main
            .measures
            .iter_mut()
            .zip(&noise.measures)
            .zip(contrib.iter().zip(&rep_contrib))
        {
            if !need.is_empty() && got == need {
                m.noise = n.value.map(f64::abs);
            }
        }
        main.repeat_counts = Some(noise.counts);
    }
    Ok(main)
}

fn compare_pair(
    reference: &Rows,
    candidate: &Rows,
    other: &str,
    require_non_empty: bool,
    scopes: Option<&[HashSet<usize>]>,
) -> Result<PairResult, String> {
    let (rl, cl) = (reference.len(), candidate.len());
    let joined: Vec<_> = reference
        .iter()
        .filter_map(|(&k, r)| Some((k, r, candidate.get(&k)?)))
        .collect();
    if require_non_empty && joined.is_empty() {
        return Err(format!(
            "no joined rows between reference ({rl}) and {other} ({cl}); check that both folders contain requests.csv rows"
        ));
    }
    let (mut st_miss, mut prompt_mismatch) = (0, 0);
    let (mut u_miss, mut f_miss, mut zero_ref) = ([0usize; 3], [0usize; 3], [0usize; 3]);
    let mut status_rows = Vec::new();
    let mut both_ok = Vec::new();
    for &(row, r, c) in &joined {
        let (Some(rok), Some(cok)) = (r.ok, c.ok) else {
            st_miss += 1;
            continue;
        };
        status_rows.push((row, rok, cok));
        if rok && cok {
            prompt_mismatch +=
                usize::from(matches!((r.u32s[0], c.u32s[0]), (Some(a), Some(b)) if a != b));
            for k in 0..3 {
                u_miss[k] += usize::from(r.u32s[k].is_none() || c.u32s[k].is_none());
                f_miss[k] += usize::from(r.f64s[k].is_none() || c.f64s[k].is_none());
                zero_ref[k] += usize::from(
                    matches!((r.f64s[k], c.f64s[k]), (Some(a), Some(b)) if a == 0.0 && b != 0.0),
                );
            }
            both_ok.push((row, r, c));
        }
    }
    let missing_cells = std::iter::once(("status", st_miss))
        .chain(U32_COLS.into_iter().zip(u_miss))
        .chain(F64_COLS.into_iter().zip(f_miss))
        .filter(|&(_, n)| n > 0)
        .collect();
    let zero_ref_timing = F64_COLS
        .into_iter()
        .zip(zero_ref)
        .filter(|&(_, n)| n > 0)
        .collect();
    let mut measures = Vec::with_capacity(SPECS.len());
    let mut contrib = Vec::with_capacity(SPECS.len());
    for (idx, &(metric, unit, kind)) in SPECS.iter().enumerate() {
        let scope = scopes.map(|s| &s[idx]);
        let (value, used) = eval(kind, &both_ok, &status_rows, scope);
        measures.push(Measure {
            metric,
            value,
            unit,
            noise: None,
        });
        contrib.push(used);
    }
    let counts = RowCounts {
        reference_rows: rl,
        candidate_rows: cl,
        joined_rows: joined.len(),
        both_ok_rows: both_ok.len(),
        prompt_tokens_mismatch_rows: prompt_mismatch,
        missing_cells,
        zero_ref_timing,
    };
    let keys = joined.iter().map(|&(k, _, _)| k).collect();
    let report = Report {
        counts,
        repeat_counts: None,
        measures,
    };
    Ok(PairResult {
        report,
        keys,
        contrib,
    })
}

fn eval(
    kind: Kind,
    both_ok: &[(usize, &RequestRow, &RequestRow)],
    status_rows: &[(usize, bool, bool)],
    scope: Option<&HashSet<usize>>,
) -> (Option<f64>, HashSet<usize>) {
    let keep = |row: usize| scope.is_none_or(|s| s.contains(&row));
    let mut used = HashSet::new();
    let val = match kind {
        Pct(k, p) => {
            let (mut rv, mut cv) = (Vec::new(), Vec::new());
            for &(row, r, c) in both_ok {
                if let (true, Some(a), Some(b)) = (keep(row), r.f64s[k], c.f64s[k]) {
                    used.insert(row);
                    rv.push(a);
                    cv.push(b);
                }
            }
            percentile(&mut rv, p)
                .zip(percentile(&mut cv, p))
                .and_then(|(a, b)| rel_err_pct(a, b))
        }
        MeanAbsPctErr(k) => {
            let mut pairs = Vec::new();
            for &(row, r, c) in both_ok {
                if let (true, Some(a), Some(b)) = (keep(row), r.f64s[k], c.f64s[k]) {
                    used.insert(row);
                    pairs.push((a, b));
                }
            }
            pairs
                .into_iter()
                .try_fold((0.0, 0usize), |(s, n), (a, b)| {
                    rel_err_pct(a, b).map(|e| (s + e.abs(), n + 1))
                })
                .and_then(|(s, n)| (n > 0).then(|| s / n as f64))
        }
        CachedMae => mean_of(both_ok.iter().filter_map(|&(row, r, c)| {
            if !keep(row) {
                return None;
            }
            let (rc, cc, rp, _cp) = (r.u32s[2]?, c.u32s[2]?, r.u32s[0]?, c.u32s[0]?);
            (rp > 0).then(|| {
                used.insert(row);
                (f64::from(cc) - f64::from(rc)).abs() / f64::from(rp)
            })
        })),
        ReuseDiff => {
            let mut s = [0u64; 4];
            for &(row, r, c) in both_ok {
                if !keep(row) {
                    continue;
                }
                if let (Some(a), Some(b), Some(x), Some(y)) =
                    (r.u32s[2], r.u32s[0], c.u32s[2], c.u32s[0])
                {
                    used.insert(row);
                    for (acc, v) in s.iter_mut().zip([a, b, x, y]) {
                        *acc += u64::from(v);
                    }
                }
            }
            (s[1] > 0 && s[3] > 0)
                .then(|| (s[2] as f64 / s[3] as f64 - s[0] as f64 / s[1] as f64).abs())
        }
        Ne(k) => mean_of(both_ok.iter().filter_map(|&(row, r, c)| {
            if !keep(row) {
                return None;
            }
            let (a, b) = r.u32s[k].zip(c.u32s[k])?;
            used.insert(row);
            Some(f64::from(u8::from(a != b)))
        })),
        Status => mean_of(status_rows.iter().filter_map(|&(row, a, b)| {
            if !keep(row) {
                return None;
            }
            used.insert(row);
            Some(f64::from(u8::from(a != b)))
        })),
    };
    (val, used)
}

fn mean_of(iter: impl Iterator<Item = f64>) -> Option<f64> {
    let (sum, n) = iter.fold((0.0, 0usize), |(s, n), x| (s + x, n + 1));
    (n > 0).then(|| sum / n as f64)
}

fn percentile(vals: &mut [f64], p: f64) -> Option<f64> {
    vals.sort_by(f64::total_cmp);
    // Matches `replay.rs`'s nearest-rank percentile formula.
    let rank = (vals.len().saturating_sub(1) as f64 * p).round() as usize;
    vals.get(rank).copied()
}

fn rel_err_pct(reference: f64, candidate: f64) -> Option<f64> {
    (reference != 0.0)
        .then(|| (candidate - reference) / reference.abs() * 100.0)
        .or_else(|| (candidate == 0.0).then_some(0.0))
}

pub fn parse_bounds(raw: &[String]) -> Result<Vec<(&'static str, f64)>, String> {
    let valid = SPECS.iter().map(|s| s.0).collect::<Vec<_>>().join(", ");
    let mut out = Vec::with_capacity(raw.len());
    for spec in raw {
        let Some((name, val)) = spec.split_once('=') else {
            return Err(format!("invalid --max '{spec}'; valid: {valid}"));
        };
        let Some(&(metric, _, _)) = SPECS.iter().find(|s| s.0 == name) else {
            return Err(format!("unknown metric '{name}'; valid: {valid}"));
        };
        let max = val
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite() && *v >= 0.0);
        out.push((
            metric,
            max.ok_or_else(|| format!("invalid bound '{val}' for '{metric}'"))?,
        ));
    }
    Ok(out)
}

fn fmt_val(x: f64, prec: usize) -> String {
    let s = format!("{x:.prec$}");
    if x != 0.0 && s.parse::<f64>().ok() == Some(0.0) {
        format!("{x:.2e}")
    } else {
        s
    }
}

pub fn evaluate_gate(measures: &[Measure], bounds: &[(&'static str, f64)]) -> (i32, Vec<String>) {
    let mut failures = Vec::new();
    for &(metric, max) in bounds {
        let val = measures
            .iter()
            .find(|m| m.metric == metric)
            .and_then(|m| m.value);
        if !val.is_some_and(|v| v.abs() <= max * (1.0 + GATE_REL_EPS)) {
            let got = val.map_or_else(|| "na".to_string(), |v| fmt_val(v, 4));
            failures.push(format!("{metric}={got} exceeds max {max}"));
        }
    }
    (i32::from(!failures.is_empty()), failures)
}

pub fn format_result_line(m: &Measure) -> String {
    let prec = if m.unit == "pct" { 2 } else { 4 };
    let f = |v: Option<f64>| v.map_or_else(|| "na".to_string(), |x| fmt_val(x, prec));
    let (v, n, name, unit) = (f(m.value), f(m.noise), m.metric, m.unit);
    format!("RESULT metric={name} value={v} unit={unit} noise={n}")
}

#[cfg(test)]
mod tests {
    use super::*;

    const H: &str =
        "row,status,prompt_tokens,completion_tokens,cached_tokens,ttft_ms,latency_ms,itl_mean_ms";

    fn parse(body: &str) -> Rows {
        parse_requests_csv(&format!("{H}\n{body}"), "test.csv").expect("parse")
    }

    fn val(r: &Report, name: &str) -> Option<f64> {
        r.measures
            .iter()
            .find(|m| m.metric == name)
            .and_then(|m| m.value)
    }

    fn approx(got: Option<f64>, want: f64) {
        let g = got.expect("expected Some");
        assert!((g - want).abs() < 1e-9, "got {g}, want {want}");
    }

    #[test]
    fn identical_inputs_give_zero_error_and_full_agreement() {
        let a = parse("0,ok,100,20,50,10.0,100.0,5.0\n1,ok,200,30,100,20.0,200.0,10.0\n");
        let rep = compare(&a, &a, None).expect("compare");
        for m in &rep.measures {
            approx(m.value, 0.0);
            assert_eq!(m.noise, None);
        }
        assert_eq!(rep.counts.prompt_tokens_mismatch_rows, 0);
    }

    #[test]
    fn doubled_and_halved_times_keep_percentile_sign_and_abs_mape() {
        let r = parse(
            "0,ok,100,10,50,10.0,100.0,4.0\n1,ok,100,10,50,20.0,200.0,8.0\n2,ok,100,10,50,30.0,300.0,12.0\n",
        );
        let slow = parse(
            "0,ok,100,10,25,20.0,200.0,8.0\n1,ok,100,10,100,40.0,400.0,16.0\n2,ok,100,10,50,60.0,600.0,24.0\n",
        );
        let fast = parse(
            "0,ok,100,10,50,5.0,50.0,2.0\n1,ok,100,10,50,10.0,100.0,4.0\n2,ok,100,10,50,15.0,150.0,6.0\n",
        );
        let slow_rep = compare(&r, &slow, None).expect("slow");
        let fast_rep = compare(&r, &fast, None).expect("fast");
        for &(name, unit, _) in SPECS {
            if unit == "pct" {
                approx(val(&slow_rep, name), 100.0);
                approx(
                    val(&fast_rep, name),
                    if name.ends_with("_mape") { 50.0 } else { -50.0 },
                );
            }
        }
        approx(val(&slow_rep, "cached_tokens_mae_share"), 0.25);
        approx(val(&slow_rep, "prefix_reuse_diff"), 25.0 / 300.0);
    }

    #[test]
    fn join_by_row_handles_column_orders_and_rejects_misaligned_trace() {
        let r = parse("0,ok,100,10,0,10.0,50.0,2.0\n5,ok,200,20,100,20.0,100.0,4.0\n");
        let c = parse_requests_csv(
            "latency_ms,extra,itl_mean_ms,row,ttft_ms,cached_tokens,completion_tokens,prompt_tokens,status\n\
             100.0,x,4.0,5,20.0,100,20,200,ok\n999.0,x,9.0,9,99.0,0,1,100,ok\n",
            "c.csv",
        )
        .expect("c");
        let rep = compare(&r, &c, None).expect("compare");
        assert_eq!(
            (
                rep.counts.reference_rows,
                rep.counts.candidate_rows,
                rep.counts.joined_rows
            ),
            (2, 2, 1)
        );
        approx(val(&rep, "ttft_p50_rel_err"), 0.0);

        let th = format!("trace_ts_ms,trace_input_length,{H}");
        let w1 = parse_requests_csv(
            &format!("{th}\n100,512,0,ok,100,10,0,10.0,50.0,2.0\n"),
            "w1.csv",
        )
        .expect("w1");
        let w2 = parse_requests_csv(
            &format!("{th}\n900,512,0,ok,100,10,0,10.0,50.0,2.0\n"),
            "w2.csv",
        )
        .expect("w2");
        let w3 = parse_requests_csv(
            &format!("{th}\n100,1024,0,ok,100,10,0,10.0,50.0,2.0\n"),
            "w3.csv",
        )
        .expect("w3");
        assert!(compare(&w1, &w1, Some(&w1)).is_ok());
        assert!(compare(&w1, &w2, None)
            .expect_err("ts")
            .contains("trace_ts_ms 100 vs 900"));
        assert!(compare(&w1, &w3, None)
            .expect_err("len")
            .contains("trace_input_length 512 vs 1024"));
        assert!(compare(&w1, &w1, Some(&w2))
            .expect_err("repeat")
            .contains("(reference vs reference-repeat)"));

        // Different `--skip` offsets are rejected via `trace_row` even with colliding timestamp/length or overlap.
        let trh = format!("trace_ts_ms,trace_input_length,{H},trace_row");
        let off_a = parse_requests_csv(
            &format!("{trh}\n61285,3584,0,ok,100,10,0,10.0,50.0,2.0,1724\n"),
            "a.csv",
        )
        .expect("a");
        let off_b = parse_requests_csv(
            &format!("{trh}\n61285,3584,0,ok,100,10,0,20.0,100.0,4.0,1725\n"),
            "b.csv",
        )
        .expect("b");
        assert!(compare(&off_a, &off_b, None)
            .expect_err("offset mismatch")
            .contains("row 0: trace_row 1724 vs 1725"));

        // Overlapping offset windows also fail because shared rows ran after different traffic.
        let ov_a = parse_requests_csv(
            &format!(
                "{trh}\n60000,512,0,ok,100,10,0,10.0,50.0,2.0,1723\n\
                 61285,3584,1,ok,100,10,0,20.0,100.0,4.0,1724\n"
            ),
            "ova.csv",
        )
        .expect("ova");
        let ov_b = parse_requests_csv(
            &format!(
                "{trh}\n61285,3584,0,ok,100,10,0,40.0,200.0,8.0,1724\n\
                 61285,3584,1,ok,100,10,0,99.0,999.0,9.0,1725\n"
            ),
            "ovb.csv",
        )
        .expect("ovb");
        assert!(compare(&ov_a, &ov_b, None)
            .expect_err("overlap offset")
            .contains("row 0: trace_row 1723 vs 1724"));

        // Same `--skip` with shorter `--limit` keeps row 0; repeat noise uses only matched rows, or `na` if incomplete.
        let short_cand = parse_requests_csv(
            &format!("{trh}\n60000,512,0,ok,100,10,0,20.0,100.0,4.0,1723\n"),
            "short.csv",
        )
        .expect("short");
        let noisy_unmatched_rep = parse_requests_csv(
            &format!(
                "{trh}\n60000,512,0,ok,100,10,0,10.0,50.0,2.0,1723\n\
                 61285,3584,1,ok,100,10,0,50.0,100.0,4.0,1724\n"
            ),
            "rep.csv",
        )
        .expect("rep");
        let scoped = compare(&ov_a, &short_cand, Some(&noisy_unmatched_rep)).expect("scoped");
        approx(val(&scoped, "ttft_mape"), 100.0);
        approx(
            scoped
                .measures
                .iter()
                .find(|m| m.metric == "ttft_mape")
                .and_then(|m| m.noise),
            0.0,
        );

        let partial_rep = parse_requests_csv(
            &format!("{trh}\n60000,512,0,ok,100,10,0,10.0,50.0,2.0,1723\n"),
            "prep.csv",
        )
        .expect("prep");
        let uncovered = compare(&ov_a, &ov_a, Some(&partial_rep)).expect("uncovered");
        assert_eq!(uncovered.measures[0].noise, None);
        assert_eq!(uncovered.repeat_counts.expect("rc").joined_rows, 1);

        // Mixed-version 3-way check: legacy reference without `trace_row` still rejects shifted repeat.
        let leg_ref = parse_requests_csv(
            &format!(
                "{th}\n10,512,0,ok,100,10,0,10.0,50.0,2.0\n10,512,1,ok,100,10,0,10.0,50.0,2.0\n"
            ),
            "leg.csv",
        )
        .expect("leg");
        let new_cand = parse_requests_csv(
            &format!("{trh}\n10,512,0,ok,100,10,0,10.0,50.0,2.0,0\n"),
            "nc.csv",
        )
        .expect("nc");
        let shifted_rep = parse_requests_csv(
            &format!(
                "{trh}\n10,512,0,ok,100,10,0,30.0,50.0,2.0,1\n20,512,1,ok,100,10,0,10.0,50.0,2.0,2\n"
            ),
            "sr.csv",
        )
        .expect("sr");
        let leg_cand = parse_requests_csv(
            &format!("{th}\n10,512,0,ok,100,10,0,10.0,50.0,2.0\n"),
            "lc.csv",
        )
        .expect("lc");
        assert!(compare(&leg_ref, &leg_cand, Some(&shifted_rep))
            .expect_err("full ref vs repeat scan")
            .contains("row 1: trace_ts_ms 10 vs 20 (reference vs reference-repeat)"));
        assert!(compare(&leg_ref, &new_cand, Some(&shifted_rep))
            .expect_err("shifted repeat")
            .contains("row 1: trace_ts_ms 10 vs 20 (reference vs reference-repeat)"));
        let shifted_rep_same_ts = parse_requests_csv(
            &format!("{trh}\n10,512,0,ok,100,10,0,30.0,50.0,2.0,1\n"),
            "sr2.csv",
        )
        .expect("sr2");
        assert!(compare(&leg_ref, &new_cand, Some(&shifted_rep_same_ts))
            .expect_err("cand vs repeat trace_row")
            .contains("trace_row 0 vs 1 (candidate vs reference-repeat)"));

        // Per-metric disjoint missing observations: candidate ITL on row 0, repeat ITL only on row 1 -> noise `na`.
        let r_itl = parse(
            "0,ok,100,10,0,10.0,50.0,10.0\n1,ok,100,10,0,10.0,50.0,10.0\n2,ok,100,10,0,10.0,50.0,10.0\n",
        );
        let c_itl = parse("0,ok,100,10,0,10.0,50.0,20.0\n1,ok,100,10,0,10.0,50.0,\n");
        let rep_itl = parse(
            "0,ok,100,10,0,10.0,50.0,\n1,ok,100,10,0,10.0,50.0,20.0\n2,ok,100,10,0,10.0,50.0,10.0\n",
        );
        let disjoint = compare(&r_itl, &c_itl, Some(&rep_itl)).expect("disjoint itl");
        let itl_m = disjoint
            .measures
            .iter()
            .find(|m| m.metric == "itl_mean_mape")
            .expect("itl_mean_mape");
        approx(itl_m.value, 100.0);
        assert_eq!(itl_m.noise, None);
        assert!(disjoint
            .measures
            .iter()
            .filter(|m| m.metric.starts_with("itl_"))
            .all(|m| m.noise.is_none()));
        let partial_itl = compare(&r_itl, &r_itl, Some(&rep_itl)).expect("partial itl");
        assert_eq!(
            partial_itl
                .measures
                .iter()
                .find(|m| m.metric == "itl_mean_mape")
                .and_then(|m| m.noise),
            None
        );

        // One side with `trace_row` and an older side without it still joins on `row`.
        let mixed = compare(&off_a, &parse("0,ok,100,10,0,10.0,50.0,2.0\n"), None).expect("mixed");
        assert_eq!(mixed.counts.joined_rows, 1);
    }

    #[test]
    fn failed_rows_empty_cells_zero_prompt_and_zero_ref_mape() {
        let r = parse(
            "0,ok,100,10,50,10.0,100.0,\n1,ok,100,10,50,20.0,200.0,5.0\n\
             2,ok,100,10,50,30.0,300.0,5.0\n3,http-500,0,0,0,,999.0,\n",
        );
        let c = parse(
            "0,ok,100,10,50,10.0,100.0,99.0\n1,ok,120,10,50,20.0,200.0,5.0\n\
             2,http-503,0,0,0,,999.0,\n3,send-error: reset,0,0,0,,10.0,\n",
        );
        let rep = compare(&r, &c, None).expect("compare");
        assert_eq!((rep.counts.joined_rows, rep.counts.both_ok_rows), (4, 2));
        assert!(rep.counts.missing_cells.contains(&("itl_mean_ms", 1)));
        assert_eq!(rep.counts.prompt_tokens_mismatch_rows, 1);
        approx(val(&rep, "status_mismatch"), 0.25);
        approx(val(&rep, "prompt_tokens_mismatch"), 0.5);
        approx(val(&rep, "itl_mean_p50_rel_err"), 0.0);

        // `prompt_tokens=0` on ok rows is missing (e.g. streams without usage), not a match or cache miss.
        let z = parse("0,ok,0,10,0,10.0,100.0,5.0\n");
        let zrep = compare(&z, &z, None).expect("z");
        assert_eq!(val(&zrep, "prompt_tokens_mismatch"), None);
        assert!(zrep.counts.missing_cells.contains(&("prompt_tokens", 1)));
        let ref_u = parse("0,ok,1000,10,800,10.0,100.0,5.0\n1,ok,1000,10,800,10.0,100.0,5.0\n");
        let cand_u = parse("0,ok,1000,10,800,10.0,100.0,5.0\n1,ok,0,10,0,10.0,100.0,5.0\n");
        approx(
            val(
                &compare(&ref_u, &cand_u, None).expect("partial usage"),
                "cached_tokens_mae_share",
            ),
            0.0,
        );

        // Zero reference timing paired with non-zero candidate yields `na` mean absolute pct error and fails `--max`.
        let zr = parse("0,ok,100,10,0,10.0,100.0,0.00\n1,ok,100,10,0,10.0,100.0,5.00\n");
        let zc = parse("0,ok,100,10,0,10.0,100.0,20.00\n1,ok,100,10,0,10.0,100.0,5.00\n");
        let mrep = compare(&zr, &zc, None).expect("mixed zero");
        assert_eq!(val(&mrep, "itl_mean_mape"), None);
        assert!(mrep.counts.zero_ref_timing.contains(&("itl_mean_ms", 1)));
        let b = parse_bounds(&["itl_mean_mape=0".to_string()]).expect("b");
        assert_eq!(evaluate_gate(&mrep.measures, &b).0, 1);
    }

    #[test]
    fn reference_repeat_computes_abs_noise_and_preserves_counts() {
        let r = parse("0,ok,100,10,50,10.0,100.0,5.0\n");
        let rp = parse("0,ok,200,10,50,9.0,100.0,5.0\n");
        let c = parse("0,ok,100,10,50,5.0,100.0,5.0\n");
        let rep = compare(&r, &c, Some(&rp)).expect("compare");
        approx(val(&rep, "ttft_p50_rel_err"), -50.0);
        approx(rep.measures[0].noise, 10.0);
        assert_eq!(
            format_result_line(&rep.measures[0]),
            "RESULT metric=ttft_p50_rel_err value=-50.00 unit=pct noise=10.00"
        );
        assert_eq!(rep.counts.prompt_tokens_mismatch_rows, 0);
        assert_eq!(
            rep.repeat_counts
                .expect("repeat")
                .prompt_tokens_mismatch_rows,
            1
        );
    }

    #[test]
    fn gate_bounds_abs_value_handles_exact_bound_and_rejects_unknown_metric() {
        let r = parse("0,ok,100,10,50,2.0,100.0,5.0\n");
        let exact = parse("0,ok,100,10,50,2.2,100.0,5.0\n");
        let over = parse("0,ok,100,10,50,2.201,100.0,5.0\n");
        let fast = parse("0,ok,100,10,50,1.0,100.0,5.0\n");
        let missing = parse("0,ok,100,10,50,2.0,100.0,\n");
        let bounds = parse_bounds(&["ttft_p50_rel_err=10".to_string()]).expect("bounds");
        assert_eq!(
            evaluate_gate(&compare(&r, &r, None).expect("ok").measures, &bounds).0,
            0
        );
        assert_eq!(
            evaluate_gate(&compare(&r, &exact, None).expect("exact").measures, &bounds).0,
            0
        );
        assert_eq!(
            evaluate_gate(&compare(&r, &over, None).expect("over").measures, &bounds).0,
            1
        );
        let (code, fails) =
            evaluate_gate(&compare(&r, &fast, None).expect("fast").measures, &bounds);
        assert_eq!(code, 1);
        assert!(fails[0].contains("-50.0000"));
        let itl = parse_bounds(&["itl_mean_p50_rel_err=10".to_string()]).expect("itl");
        assert_eq!(
            evaluate_gate(&compare(&r, &missing, None).expect("na").measures, &itl).0,
            1
        );
        let st_b = parse_bounds(&["status_mismatch=0".to_string()]).expect("st");
        assert_eq!(
            evaluate_gate(&compare(&r, &r, None).expect("st").measures, &st_b).0,
            0
        );
        let tiny = Measure {
            metric: "status_mismatch",
            value: Some(1.0 / 25_000.0),
            unit: "ratio",
            noise: None,
        };
        assert_eq!(
            format_result_line(&tiny),
            "RESULT metric=status_mismatch value=4.00e-5 unit=ratio noise=na"
        );
        let (code, fails) = evaluate_gate(&[tiny], &st_b);
        assert_eq!(code, 1);
        assert!(fails[0].contains("4.00e-5"), "{}", fails[0]);
        assert!(parse_bounds(&["no_such=5".to_string()])
            .expect_err("unknown")
            .contains("ttft_p50_rel_err"));
    }

    #[test]
    fn row_with_extra_comma_is_refused_with_file_and_line() {
        let csv = format!("{H},worker\n0,ok,100,10,50,10.0,100.0,5.0,w,1\n");
        let err = parse_requests_csv(&csv, "extra/requests.csv").expect_err("extra comma");
        assert!(err.contains("extra/requests.csv:2"), "{err}");
        assert!(err.contains("expected 9 columns, got 10"), "{err}");
    }

    #[test]
    fn malformed_input_names_file_and_line() {
        let cases = [
            (
                format!("{H}\n0,ok,100,10,50,bad,100.0,5.0\n"),
                "cand/requests.csv",
                "cand/requests.csv:2",
            ),
            (
                format!("{H}\n0,ok,100,10,50,-1.0,100.0,5.0\n"),
                "neg.csv",
                "neg.csv:2",
            ),
            (
                format!("{H}\n0,ok,100,10,50,1.0,10.0,1.0\n0,ok,100,10,50,1.0,10.0,1.0\n"),
                "dup.csv",
                "dup.csv:3",
            ),
            (
                format!("{H}\n0,ok,100\n"),
                "ref/requests.csv",
                "ref/requests.csv:2",
            ),
            (String::new(), "empty.csv", "empty.csv:1"),
        ];
        for (csv, label, want) in cases {
            let err = parse_requests_csv(&csv, label).expect_err(label);
            assert!(err.contains(want), "{label}: {err}");
        }
        let a = parse("0,ok,100,10,0,1.0,10.0,1.0\n");
        let b = parse("1,ok,100,10,0,1.0,10.0,1.0\n");
        assert!(compare(&a, &b, None)
            .expect_err("empty join")
            .contains("no joined rows"));
    }
}
