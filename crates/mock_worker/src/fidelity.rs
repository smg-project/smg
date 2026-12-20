//! Compare two `replay` output folders (reference vs candidate) and score fidelity.

use std::collections::{BTreeMap, HashMap};

const U32_COLS: [&str; 3] = ["prompt_tokens", "completion_tokens", "cached_tokens"];
const F64_COLS: [&str; 3] = ["ttft_ms", "latency_ms", "itl_mean_ms"];

#[derive(Clone, Copy)]
enum Kind {
    Pct(usize, f64),
    Mape(usize),
    CachedMae,
    ReuseDiff,
    Eq(usize),
    Status,
}

use Kind::{CachedMae, Eq, Mape, Pct, ReuseDiff, Status};

// Indices into `F64_COLS` (0=ttft_ms, 1=latency_ms, 2=itl_mean_ms) and `U32_COLS` (0=prompt, 1=completion, 2=cached).
const SPECS: &[(&str, &str, Kind)] = &[
    ("ttft_p50_rel_err", "pct", Pct(0, 0.5)),
    ("ttft_p90_rel_err", "pct", Pct(0, 0.9)),
    ("ttft_p99_rel_err", "pct", Pct(0, 0.99)),
    ("ttft_mape", "pct", Mape(0)),
    ("itl_mean_p50_rel_err", "pct", Pct(2, 0.5)),
    ("itl_mean_p90_rel_err", "pct", Pct(2, 0.9)),
    ("itl_mean_p99_rel_err", "pct", Pct(2, 0.99)),
    ("itl_mean_mape", "pct", Mape(2)),
    ("latency_p50_rel_err", "pct", Pct(1, 0.5)),
    ("latency_p90_rel_err", "pct", Pct(1, 0.9)),
    ("latency_p99_rel_err", "pct", Pct(1, 0.99)),
    ("latency_mape", "pct", Mape(1)),
    ("cached_tokens_mae_share", "ratio", CachedMae),
    ("prefix_reuse_diff", "ratio", ReuseDiff),
    ("prompt_tokens_match", "ratio", Eq(0)),
    ("completion_tokens_match", "ratio", Eq(1)),
    ("status_match", "ratio", Status),
];

pub type Rows = BTreeMap<usize, RequestRow>;

#[derive(Debug, Clone, PartialEq)]
pub struct RequestRow {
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
    let u_idx = [col(U32_COLS[0])?, col(U32_COLS[1])?, col(U32_COLS[2])?];
    let f_idx = [col(F64_COLS[0])?, col(F64_COLS[1])?, col(F64_COLS[2])?];

    let (hlen, mut rows) = (hcols.len(), BTreeMap::new());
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
        rows.insert(
            row,
            RequestRow {
                ok: (!st.is_empty()).then(|| st == "ok"),
                u32s,
                f64s,
            },
        );
    }
    Ok(rows)
}

pub fn compare(
    reference: &Rows,
    candidate: &Rows,
    repeat: Option<&Rows>,
) -> Result<Report, String> {
    let mut main = compare_pair(reference, candidate, "candidate")?;
    if let Some(rep) = repeat {
        let noise = compare_pair(reference, rep, "reference-repeat")?;
        for (m, n) in main.measures.iter_mut().zip(&noise.measures) {
            m.noise = n.value.map(f64::abs);
        }
    }
    Ok(main)
}

fn compare_pair(reference: &Rows, candidate: &Rows, other: &str) -> Result<Report, String> {
    let (rl, cl) = (reference.len(), candidate.len());
    let joined: Vec<_> = reference
        .iter()
        .filter_map(|(k, r)| Some((r, candidate.get(k)?)))
        .collect();
    if joined.is_empty() {
        return Err(format!("no joined rows between reference ({rl}) and {other} ({cl}); check trace and --skip/--limit"));
    }
    let (mut st_pairs, mut st_agree, mut st_miss, mut prompt_mismatch) = (0, 0, 0, 0);
    let (mut u_miss, mut f_miss) = ([0usize; 3], [0usize; 3]);
    let mut both_ok = Vec::new();
    for &(r, c) in &joined {
        let (Some(rok), Some(cok)) = (r.ok, c.ok) else {
            st_miss += 1;
            continue;
        };
        st_pairs += 1;
        st_agree += usize::from(rok == cok);
        if rok && cok {
            prompt_mismatch +=
                usize::from(matches!((r.u32s[0], c.u32s[0]), (Some(a), Some(b)) if a != b));
            for k in 0..3 {
                u_miss[k] += usize::from(r.u32s[k].is_none() || c.u32s[k].is_none());
                f_miss[k] += usize::from(r.f64s[k].is_none() || c.f64s[k].is_none());
            }
            both_ok.push((r, c));
        }
    }
    let missing_cells = std::iter::once(("status", st_miss))
        .chain(U32_COLS.into_iter().zip(u_miss))
        .chain(F64_COLS.into_iter().zip(f_miss))
        .filter(|&(_, n)| n > 0)
        .collect();
    let status = (st_pairs > 0).then(|| st_agree as f64 / st_pairs as f64);
    let measures = SPECS
        .iter()
        .map(|&(metric, unit, kind)| Measure {
            metric,
            value: eval(kind, &both_ok, status),
            unit,
            noise: None,
        })
        .collect();
    let counts = RowCounts {
        reference_rows: reference.len(),
        candidate_rows: candidate.len(),
        joined_rows: joined.len(),
        both_ok_rows: both_ok.len(),
        prompt_tokens_mismatch_rows: prompt_mismatch,
        missing_cells,
    };
    Ok(Report { counts, measures })
}

fn eval(kind: Kind, both_ok: &[(&RequestRow, &RequestRow)], status: Option<f64>) -> Option<f64> {
    let f64s = |k: usize| {
        both_ok
            .iter()
            .filter_map(move |&(r, c)| r.f64s[k].zip(c.f64s[k]))
    };
    match kind {
        Pct(k, p) => {
            let (mut rv, mut cv): (Vec<_>, Vec<_>) = f64s(k).unzip();
            rel_err_pct(percentile(&mut rv, p)?, percentile(&mut cv, p)?)
        }
        Mape(k) => mean_of(f64s(k).filter_map(|(a, b)| rel_err_pct(a, b).map(f64::abs))),
        CachedMae => mean_of(both_ok.iter().filter_map(|&(r, c)| {
            let (rc, cc, rp) = (r.u32s[2]?, c.u32s[2]?, r.u32s[0]?);
            (rp > 0).then(|| (f64::from(cc) - f64::from(rc)).abs() / f64::from(rp))
        })),
        ReuseDiff => {
            let mut s = [0u64; 4];
            for &(r, c) in both_ok {
                if let (Some(a), Some(b), Some(x), Some(y)) =
                    (r.u32s[2], r.u32s[0], c.u32s[2], c.u32s[0])
                {
                    for (acc, v) in s.iter_mut().zip([a, b, x, y]) {
                        *acc += u64::from(v);
                    }
                }
            }
            (s[1] > 0 && s[3] > 0)
                .then(|| (s[2] as f64 / s[3] as f64 - s[0] as f64 / s[1] as f64).abs())
        }
        Eq(k) => mean_of(
            both_ok
                .iter()
                .filter_map(|&(r, c)| r.u32s[k].zip(c.u32s[k]))
                .map(|(a, b)| f64::from(u8::from(a == b))),
        ),
        Status => status,
    }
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

pub fn evaluate_gate(measures: &[Measure], bounds: &[(&'static str, f64)]) -> (i32, Vec<String>) {
    let mut failures = Vec::new();
    for &(metric, max) in bounds {
        let val = measures
            .iter()
            .find(|m| m.metric == metric)
            .and_then(|m| m.value);
        if !val.is_some_and(|v| v.abs() <= max) {
            let got = val.map_or_else(|| "na".to_string(), |v| format!("{v:.4}"));
            failures.push(format!("{metric}={got} exceeds max {max}"));
        }
    }
    (i32::from(!failures.is_empty()), failures)
}

pub fn format_result_line(m: &Measure) -> String {
    let f = |v: Option<f64>| match v {
        None => "na".into(),
        Some(x) => format!("{x:.p$}", p = if m.unit == "pct" { 2 } else { 4 }),
    };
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
            approx(
                m.value,
                if m.metric.ends_with("_match") {
                    1.0
                } else {
                    0.0
                },
            );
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
    fn join_by_row_handles_differing_row_sets_and_column_orders() {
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
    }

    #[test]
    fn failed_rows_and_empty_cells_are_excluded_not_zeroed() {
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
        approx(val(&rep, "status_match"), 0.75);
        approx(val(&rep, "prompt_tokens_match"), 0.5);
        approx(val(&rep, "itl_mean_p50_rel_err"), 0.0);
    }

    #[test]
    fn reference_repeat_computes_abs_noise_floor() {
        let r = parse("0,ok,100,10,50,10.0,100.0,5.0\n");
        let rp = parse("0,ok,100,10,50,9.0,100.0,5.0\n");
        let c = parse("0,ok,100,10,50,5.0,100.0,5.0\n");
        let rep = compare(&r, &c, Some(&rp)).expect("compare");
        approx(val(&rep, "ttft_p50_rel_err"), -50.0);
        approx(rep.measures[0].noise, 10.0);
        assert_eq!(
            format_result_line(&rep.measures[0]),
            "RESULT metric=ttft_p50_rel_err value=-50.00 unit=pct noise=10.00"
        );
    }

    #[test]
    fn gate_bounds_abs_value_and_rejects_unknown_metric() {
        let r = parse("0,ok,100,10,50,10.0,100.0,5.0\n");
        let slow = parse("0,ok,100,10,50,20.0,100.0,5.0\n");
        let fast = parse("0,ok,100,10,50,5.0,100.0,5.0\n");
        let missing = parse("0,ok,100,10,50,10.0,100.0,\n");
        let bounds = parse_bounds(&["ttft_p50_rel_err=10".to_string()]).expect("bounds");
        assert_eq!(
            evaluate_gate(&compare(&r, &r, None).expect("ok").measures, &bounds).0,
            0
        );
        let (code, fails) =
            evaluate_gate(&compare(&r, &slow, None).expect("slow").measures, &bounds);
        assert_eq!(code, 1);
        assert!(fails[0].contains("ttft_p50_rel_err"));
        let (code, fails) =
            evaluate_gate(&compare(&r, &fast, None).expect("fast").measures, &bounds);
        assert_eq!(code, 1);
        assert!(fails[0].contains("-50.0000"));
        let itl = parse_bounds(&["itl_mean_p50_rel_err=10".to_string()]).expect("itl");
        assert_eq!(
            evaluate_gate(&compare(&r, &missing, None).expect("na").measures, &itl).0,
            1
        );
        assert!(parse_bounds(&["no_such=5".to_string()])
            .expect_err("unknown")
            .contains("ttft_p50_rel_err"));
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
