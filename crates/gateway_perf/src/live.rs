use std::{
    fs,
    path::{Path, PathBuf},
    thread,
    time::Duration,
};

use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{
    bed::{enqueue, script_delta, Bed, ScriptCounts},
    cells::{read_summary_counters, run_client, unreadable_counters_message, ClientRun, Settings},
    counters::snapshot,
    hms,
    paths::{answer, PathSpec},
    py_float, py_g, round3, SIDES,
};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Slo {
    pub ttft_p99_ms: f64,
    pub e2e_p99_ms: f64,
    pub error_rate: f64,
    pub achieved_fraction: f64,
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if passes &T"
)]
fn is_zero(n: &u64) -> bool {
    *n == 0
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Step {
    pub offered: f64,
    pub achieved: f64,
    pub sent: u64,
    pub ok: u64,
    pub failed: u64,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub skipped: u64,
    pub ttft_p50_ms: Option<f64>,
    pub ttft_p99_ms: Option<f64>,
    pub e2e_p50_ms: Option<f64>,
    pub e2e_p99_ms: Option<f64>,
    pub cpu_ms_per_request: Option<f64>,
    pub holds: bool,
    pub reasons: Vec<String>,
    pub rss_mb_end: f64,
    pub loadavg: f64,
    pub script: ScriptCounts,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unreadable_summary_counters: Vec<String>,
}

fn opt(v: Option<f64>) -> String {
    v.map_or_else(|| "None".to_string(), py_float)
}

fn quantile(v: &Value, group: &str, q: &str) -> Option<f64> {
    v.get(group).and_then(|g| g.get(q)).and_then(Value::as_f64)
}

fn script_reasons(script: &ScriptCounts) -> Vec<String> {
    let mut reasons = Vec::new();
    if script.misses > 0 {
        reasons.push(format!(
            "{} script misses (answers served by the engine simulator)",
            script.misses
        ));
    }
    if script.unreadable > 0 {
        reasons.push(format!(
            "{} script counters unreadable (misses unknown)",
            script.unreadable
        ));
    }
    reasons
}

/// A request the client skipped or cut off at its drain counts as an error: it has no latency
/// sample, so the quantiles alone would judge the step on the survivors.
pub fn judge_step(
    summary: &Value,
    cpu_s: f64,
    offered: f64,
    slo: &Slo,
    script: ScriptCounts,
) -> Step {
    let counters = read_summary_counters(summary);
    let sent = counters.sent;
    let skipped = counters.skipped;
    let due = sent.saturating_add(skipped);
    let failed = counters
        .failed
        .saturating_add(skipped)
        .saturating_add(counters.unfinished);
    let ttft = quantile(summary, "ttft_ms", "p99");
    let e2e = quantile(summary, "e2e_ms", "p99");
    let achieved = summary
        .get("achieved_rps")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let mut reasons = Vec::new();
    if ttft.is_none_or(|t| t > slo.ttft_p99_ms) {
        reasons.push(format!(
            "TTFT p99 {} > {} ms",
            opt(ttft),
            py_float(slo.ttft_p99_ms)
        ));
    }
    if e2e.is_none_or(|t| t > slo.e2e_p99_ms) {
        reasons.push(format!(
            "e2e p99 {} > {} ms",
            opt(e2e),
            py_float(slo.e2e_p99_ms)
        ));
    }
    if due > 0 && failed as f64 / due as f64 > slo.error_rate {
        reasons.push(format!(
            "errors {failed}/{due} > {}",
            py_g(slo.error_rate, 6)
        ));
    }
    if achieved < offered * slo.achieved_fraction {
        reasons.push(format!(
            "achieved {achieved:.0} < {:.0}% of offered {} req/s",
            slo.achieved_fraction * 100.0,
            py_g(offered, 6)
        ));
    }
    let unreadable_summary_counters: Vec<String> = counters
        .unreadable
        .iter()
        .map(|name| (*name).to_string())
        .collect();
    if let Some(msg) = unreadable_counters_message(&unreadable_summary_counters) {
        reasons.push(msg);
    }
    reasons.extend(script_reasons(&script));
    Step {
        offered,
        achieved,
        sent,
        ok: counters.ok,
        failed,
        skipped,
        ttft_p50_ms: quantile(summary, "ttft_ms", "p50"),
        ttft_p99_ms: ttft,
        e2e_p50_ms: quantile(summary, "e2e_ms", "p50"),
        e2e_p99_ms: e2e,
        cpu_ms_per_request: (sent > 0).then(|| cpu_s * 1000.0 / sent as f64),
        holds: reasons.is_empty(),
        reasons,
        rss_mb_end: 0.0,
        loadavg: 0.0,
        script,
        unreadable_summary_counters,
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Capacity {
    pub rule: String,
    pub hold: Option<f64>,
    pub strict: Option<f64>,
    pub failing_steps_below_hold: Vec<f64>,
    pub at_ceiling: bool,
    pub steps: Vec<Step>,
}

pub fn capacity(mut steps: Vec<Step>) -> Capacity {
    steps.sort_by(|a, b| a.offered.total_cmp(&b.offered));
    let hold = steps
        .iter()
        .filter(|s| s.holds)
        .map(|s| s.offered)
        .reduce(f64::max);
    let strict = steps
        .iter()
        .take_while(|s| s.holds)
        .last()
        .map(|s| s.offered);
    let failing_steps_below_hold = match hold {
        Some(hold) => steps
            .iter()
            .filter(|s| !s.holds && s.offered < hold)
            .map(|s| s.offered)
            .collect(),
        None => Vec::new(),
    };
    Capacity {
        rule: "hold: the highest offered step that holds (SLO met, client summary counters \
               readable, script counters clean); \
               strict = the last holding step before the first failing one"
            .to_string(),
        hold,
        strict,
        failing_steps_below_hold,
        at_ceiling: steps.last().is_some_and(|top| hold == Some(top.offered)),
        steps,
    }
}

#[derive(Clone, Debug)]
pub struct Ramp {
    pub rates: Vec<f64>,
    pub step_seconds: u64,
    pub step_warmup: u64,
    pub slo: Slo,
}

fn run_step(
    settings: &Settings,
    bed: &Bed,
    spec: &PathSpec,
    offered: f64,
    ramp: &Ramp,
    sdir: &Path,
) -> Result<Step> {
    enqueue(
        bed,
        &answer(spec, settings.bed.fleet.wire()),
        (offered * (ramp.step_seconds + ramp.step_warmup + 2) as f64) as usize + 256,
    )?;
    thread::sleep(Duration::from_secs(1));
    let s0 = snapshot(bed)?;
    let script0 = bed.script_counts();
    let summary = run_client(
        settings,
        bed,
        &ClientRun {
            spec,
            rate: offered,
            seconds: ramp.step_seconds,
            out: sdir,
            extra: &[],
            warmup: ramp.step_warmup,
            threads: 8,
        },
    )?;
    let s1 = snapshot(bed)?;
    let script1 = bed.script_counts();
    let script = script_delta(&script0, &script1);
    let mut step = judge_step(&summary, s1.cpu_s - s0.cpu_s, offered, &ramp.slo, script);
    step.rss_mb_end = s1.status.get("VmRSS").copied().unwrap_or(0) as f64 / 1024.0;
    step.loadavg = s1.loadavg;
    Ok(step)
}

fn script_cell(script: &ScriptCounts) -> String {
    if script.unreadable > 0 {
        format!(
            "{} / {} ({} unreadable)",
            script.hits, script.misses, script.unreadable
        )
    } else {
        format!("{} / {}", script.hits, script.misses)
    }
}

fn step_line(step: &Step) -> String {
    let script = if script_reasons(&step.script).is_empty() {
        String::new()
    } else {
        format!(
            ", script hits {} misses {} unreadable {}",
            step.script.hits, step.script.misses, step.script.unreadable
        )
    };
    format!(
        "    achieved {:.0} req/s, TTFT p50/p99 {}/{} ms, e2e p99 {} ms, CPU {} ms/req{script}, {}",
        step.achieved,
        opt(step.ttft_p50_ms),
        opt(step.ttft_p99_ms),
        opt(step.e2e_p99_ms),
        opt(step.cpu_ms_per_request.map(round3)),
        if step.holds {
            "holds".to_string()
        } else {
            format!("FAILS: {}", step.reasons.join("; "))
        }
    )
}

fn step_invalid_reasons(step: &Step) -> Vec<String> {
    let mut reasons = Vec::new();
    if let Some(msg) = unreadable_counters_message(&step.unreadable_summary_counters) {
        reasons.push(msg);
    }
    reasons.extend(script_reasons(&step.script));
    reasons
}

pub fn step_warnings(path: &str, report: &[(&str, Capacity)]) -> Vec<String> {
    report
        .iter()
        .flat_map(|(side, cap)| {
            cap.steps.iter().flat_map(move |step| {
                let who = format!("{side}/{path}/rate-{}", py_g(step.offered, 6));
                step_invalid_reasons(step)
                    .into_iter()
                    .map(move |w| format!("{who}: {w}"))
            })
        })
        .collect()
}

/// 2 when any step of any side had script misses, unreadable script counters, or unreadable client
/// summary counters (as `cpu`, `alloc` and `mem` do); 0 otherwise, including when saturated steps
/// fail their SLO with readable summaries and clean script counters.
pub fn live_exit_code(report: &[(&str, Capacity)]) -> i32 {
    let invalid = report
        .iter()
        .flat_map(|(_, cap)| &cap.steps)
        .any(|s| !step_invalid_reasons(s).is_empty());
    if invalid {
        2
    } else {
        0
    }
}

fn finish_live(
    settings: &Settings,
    spec: &PathSpec,
    ramp: &Ramp,
    steps: Vec<(&str, Vec<Step>)>,
    step_summary: Option<&Path>,
) -> Result<i32> {
    finish_live_with(
        settings,
        spec,
        ramp,
        steps,
        step_summary,
        |line| println!("{line}"),
        |line| eprintln!("{line}"),
    )
}

fn finish_live_with(
    settings: &Settings,
    spec: &PathSpec,
    ramp: &Ramp,
    steps: Vec<(&str, Vec<Step>)>,
    step_summary: Option<&Path>,
    mut out: impl FnMut(&str),
    mut err: impl FnMut(&str),
) -> Result<i32> {
    let report: Vec<(&str, Capacity)> = steps
        .into_iter()
        .map(|(side, s)| (side, capacity(s)))
        .collect();
    let sides_json: serde_json::Map<String, Value> = report
        .iter()
        .map(|(side, cap)| Ok(((*side).to_string(), serde_json::to_value(cap)?)))
        .collect::<Result<_>>()?;
    fs::write(
        settings.out.join("live.json"),
        serde_json::to_string_pretty(
            &json!({"path": spec.name, "slo": ramp.slo, "sides": sides_json}),
        )? + "\n",
    )?;
    let text = live_markdown(spec, ramp, &report, &settings.flags_text());
    fs::write(settings.out.join("live.md"), &text)?;
    out(&format!("\n{text}"));
    if let Some(summary) = step_summary.filter(|p| !p.as_os_str().is_empty()) {
        use std::io::Write;
        let mut file = fs::OpenOptions::new()
            .append(true)
            .create(true)
            .open(summary)?;
        file.write_all(text.as_bytes())?;
    }
    let warnings = step_warnings(spec.name, &report);
    let rc = live_exit_code(&report);
    if !warnings.is_empty() {
        out(&format!("WARNINGS:\n  {}", warnings.join("\n  ")));
        err(&format!(
            "gateway-perf: {} step warning(s); the run did not measure what it should",
            warnings.len()
        ));
    }
    Ok(rc)
}

pub fn run_live(settings: &Settings, spec: &PathSpec, ramp: &Ramp) -> Result<i32> {
    let sides: Vec<&str> = SIDES
        .iter()
        .copied()
        .filter(|s| settings.binaries.contains_key(*s))
        .collect();
    let mut steps: Vec<(&str, Vec<Step>)> = sides.iter().map(|s| (*s, Vec::new())).collect();
    for offered in &ramp.rates {
        for (side, side_steps) in &mut steps {
            let side: &str = side;
            let sdir = settings
                .out
                .join("live")
                .join(side)
                .join(format!("rate-{}", py_g(*offered, 6)));
            fs::create_dir_all(&sdir)?;
            let mut bed = settings.side_bed(side, &sdir.join("bed"), false)?;
            println!(
                "[{}] live {side} {} at {} req/s for {} s",
                hms(),
                spec.name,
                py_g(*offered, 6),
                ramp.step_seconds
            );
            bed.up()?;
            let measured = run_step(settings, &bed, spec, *offered, ramp, &sdir);
            bed.down();
            let step = measured?;
            println!("{}", step_line(&step));
            side_steps.push(step);
        }
    }
    let step_summary = std::env::var_os("GITHUB_STEP_SUMMARY")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    finish_live(settings, spec, ramp, steps, step_summary.as_deref())
}

pub fn live_markdown(
    spec: &PathSpec,
    ramp: &Ramp,
    report: &[(&str, Capacity)],
    flags: &str,
) -> String {
    let slo = &ramp.slo;
    let mut lines = vec![
        format!("## Live: open-loop ramp on the {} path", spec.name),
        String::new(),
        format!(
            "SLO: TTFT p99 <= {} ms, e2e p99 <= {} ms, error rate <= {}, achieved >= {:.0}% of offered; \
             {} s per step after {} s warm-up, a fresh gateway per step{flags}.",
            py_float(slo.ttft_p99_ms),
            py_float(slo.e2e_p99_ms),
            py_g(slo.error_rate, 6),
            slo.achieved_fraction * 100.0,
            ramp.step_seconds,
            ramp.step_warmup
        ),
        String::new(),
        "| side | offered req/s | achieved | TTFT p50 / p99 ms | e2e p50 / p99 ms | errors \
         | gateway CPU ms/req | RSS MB | script hits / misses | holds |"
            .to_string(),
        "|---|---|---|---|---|---|---|---|---|---|".to_string(),
    ];
    for (side, cap) in report {
        for s in &cap.steps {
            lines.push(format!(
                "| {side} | {} | {:.0} | {} / {} | {} / {} | {}/{} | {} | {:.0} | {} | {} |",
                py_g(s.offered, 6),
                s.achieved,
                opt(s.ttft_p50_ms),
                opt(s.ttft_p99_ms),
                opt(s.e2e_p50_ms),
                opt(s.e2e_p99_ms),
                s.failed,
                s.sent.saturating_add(s.skipped),
                opt(s.cpu_ms_per_request.map(round3)),
                s.rss_mb_end,
                script_cell(&s.script),
                if s.holds {
                    "yes".to_string()
                } else {
                    format!("no: {}", s.reasons.join("; "))
                }
            ));
        }
    }
    lines.push(String::new());
    for (side, r) in report {
        let ceiling = if r.at_ceiling {
            " (the top step of the ladder held: the capacity is at least this; extend --rates)"
        } else {
            ""
        };
        let failing = if r.failing_steps_below_hold.is_empty() {
            String::new()
        } else {
            let items: Vec<String> = r
                .failing_steps_below_hold
                .iter()
                .map(|v| py_float(*v))
                .collect();
            format!("; failing steps below the hold: [{}]", items.join(", "))
        };
        lines.push(format!(
            "- {side}: capacity (hold) {} req/s{ceiling}; strict first-break reading {} req/s{failing}. Rule: {}.",
            opt(r.hold),
            opt(r.strict),
            r.rule
        ));
    }
    lines.join("\n") + "\n"
}

#[cfg(test)]
#[path = "../tests/unit/live/tests.rs"]
mod tests;
