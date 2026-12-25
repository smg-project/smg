use super::*;
use crate::paths::path_named;

fn slo() -> Slo {
    Slo {
        ttft_p99_ms: 100.0,
        e2e_p99_ms: 1000.0,
        error_rate: 0.0,
        achieved_fraction: 0.95,
    }
}

fn counts(hits: u64, misses: u64, unreadable: u64, queued_left: Option<u64>) -> ScriptCounts {
    ScriptCounts {
        hits,
        misses,
        unreadable,
        queued_left,
    }
}

fn clean_script() -> ScriptCounts {
    counts(1_000, 0, 0, Some(256))
}

fn summary_with(offered: f64, ttft_p99: f64, achieved: Option<f64>, failed: u64) -> Value {
    json!({
        "sent": 1_000,
        "ok": 1_000 - failed,
        "failed": failed,
        "skipped": 0,
        "unfinished": 0,
        "achieved_rps": achieved.unwrap_or(offered),
        "ttft_ms": {"p50": 1.0, "p99": ttft_p99},
        "e2e_ms": {"p50": 2.0, "p99": 10.0},
    })
}

fn step_with(offered: f64, ttft_p99: f64, failed: u64, script: ScriptCounts) -> Step {
    judge_step(
        &summary_with(offered, ttft_p99, None, failed),
        0.5,
        offered,
        &slo(),
        script,
    )
}

fn step(offered: f64, ttft_p99: f64, achieved: Option<f64>, failed: u64) -> Step {
    judge_step(
        &summary_with(offered, ttft_p99, achieved, failed),
        0.5,
        offered,
        &slo(),
        clean_script(),
    )
}

#[test]
fn capacity_is_the_highest_holding_step_with_the_strict_reading_beside() {
    let steps = vec![
        step(200.0, 5.0, None, 0),
        step(400.0, 500.0, None, 0),
        step(800.0, 5.0, None, 0),
        step(1200.0, 500.0, None, 0),
    ];
    let cap = capacity(steps);
    assert_eq!(cap.hold, Some(800.0));
    assert_eq!(cap.strict, Some(200.0));
    assert_eq!(cap.failing_steps_below_hold, [400.0]);
    assert!(!cap.at_ceiling);
    assert!(cap.rule.contains("highest offered step"));
    assert!(cap.rule.contains("client summary counters readable"));
    assert!(cap.rule.contains("script counters clean"));
    assert!(capacity(vec![step(200.0, 5.0, None, 0), step(400.0, 5.0, None, 0)]).at_ceiling);
    assert_eq!(capacity(vec![step(100.0, 900.0, None, 0)]).hold, None);
}

#[test]
fn a_step_fails_on_errors_or_an_achieved_shortfall() {
    assert!(!step(400.0, 5.0, None, 1).holds);
    let short = step(400.0, 5.0, Some(300.0), 0);
    assert!(!short.holds);
    assert!(
        short.reasons[0].starts_with("achieved 300 < 95% of offered 400 req/s"),
        "{:?}",
        short.reasons
    );
    let good = step(400.0, 5.0, None, 0);
    assert!(good.holds);
    assert!((good.cpu_ms_per_request.unwrap() - 0.5).abs() < 1e-12);
    let slow = step(400.0, 500.0, None, 0);
    assert_eq!(slow.reasons, ["TTFT p99 500.0 > 100.0 ms"]);
    let empty = judge_step(&json!({}), 0.0, 100.0, &slo(), ScriptCounts::default());
    assert_eq!(empty.cpu_ms_per_request, None);
    assert!(
        empty
            .reasons
            .iter()
            .any(|r| r == "TTFT p99 None > 100.0 ms"),
        "{:?}",
        empty.reasons
    );
}

#[test]
fn a_request_the_drain_cut_off_counts_as_an_error() {
    let summary = json!({
        "sent": 1_000,
        "ok": 999,
        "failed": 0,
        "skipped": 0,
        "unfinished": 1,
        "achieved_rps": 400.0,
        "ttft_ms": {"p50": 1.0, "p99": 5.0},
        "e2e_ms": {"p50": 2.0, "p99": 10.0},
    });
    let cut = judge_step(&summary, 0.5, 400.0, &slo(), clean_script());
    assert!(!cut.holds);
    assert_eq!(cut.reasons.len(), 1, "{:?}", cut.reasons);
    assert!(
        cut.reasons[0].starts_with("errors 1/1000 > "),
        "{:?}",
        cut.reasons
    );

    let skipped_summary = json!({
        "sent": 1_000,
        "ok": 1_000,
        "failed": 0,
        "skipped": 1,
        "unfinished": 0,
        "achieved_rps": 400.0,
        "ttft_ms": {"p50": 1.0, "p99": 5.0},
        "e2e_ms": {"p50": 2.0, "p99": 10.0},
    });
    let skipped = judge_step(&skipped_summary, 0.5, 400.0, &slo(), clean_script());
    assert!(!skipped.holds);
    assert_eq!(skipped.failed, 1);
    assert_eq!(skipped.reasons.len(), 1, "{:?}", skipped.reasons);
    assert!(
        skipped.reasons[0].starts_with("errors 1/1001 > "),
        "{:?}",
        skipped.reasons
    );
}

#[test]
fn error_rate_uses_requests_due_as_denominator_at_the_slo_boundary() {
    let boundary_slo = Slo {
        error_rate: 0.01,
        ..slo()
    };
    let at_boundary = json!({
        "sent": 99_000,
        "ok": 99_000,
        "failed": 0,
        "skipped": 1_000,
        "unfinished": 0,
        "achieved_rps": 500.0,
        "ttft_ms": {"p50": 1.0, "p99": 5.0},
        "e2e_ms": {"p50": 2.0, "p99": 10.0},
    });
    let holds = judge_step(&at_boundary, 19.8, 500.0, &boundary_slo, clean_script());
    assert!(
        holds.holds,
        "holds={} reasons={:?}",
        holds.holds, holds.reasons
    );
    assert!(holds.reasons.is_empty(), "{:?}", holds.reasons);
    assert_eq!(
        (holds.sent, holds.ok, holds.failed, holds.skipped),
        (99_000, 99_000, 1_000, 1_000)
    );
    assert!((holds.cpu_ms_per_request.unwrap() - 0.2).abs() < 1e-12);

    let over_boundary = json!({
        "sent": 99_000,
        "ok": 99_000,
        "failed": 0,
        "skipped": 1_001,
        "unfinished": 0,
        "achieved_rps": 500.0,
        "ttft_ms": {"p50": 1.0, "p99": 5.0},
        "e2e_ms": {"p50": 2.0, "p99": 10.0},
    });
    let fails = judge_step(&over_boundary, 19.8, 500.0, &boundary_slo, clean_script());
    assert!(!fails.holds);
    assert_eq!(
        (fails.sent, fails.ok, fails.failed, fails.skipped),
        (99_000, 99_000, 1_001, 1_001)
    );
    assert_eq!(fails.reasons.len(), 1, "{:?}", fails.reasons);
    assert!(
        fails.reasons[0].starts_with("errors 1001/100001 > "),
        "{:?}",
        fails.reasons
    );
    assert_eq!(fails.reasons, ["errors 1001/100001 > 0.01"]);
    assert!((fails.cpu_ms_per_request.unwrap() - 0.2).abs() < 1e-12);
}

#[test]
fn nothing_sent_with_skipped_requests_fails_the_error_rate_rule() {
    let boundary_slo = Slo {
        error_rate: 0.01,
        ..slo()
    };
    let summary = json!({
        "sent": 0,
        "ok": 0,
        "failed": 0,
        "skipped": 5,
        "unfinished": 0,
        "achieved_rps": 0.0,
    });
    let none_sent = judge_step(&summary, 0.2, 200.0, &boundary_slo, clean_script());
    assert!(!none_sent.holds);
    assert_eq!(
        (
            none_sent.sent,
            none_sent.ok,
            none_sent.failed,
            none_sent.skipped
        ),
        (0, 0, 5, 5)
    );
    assert_eq!(none_sent.cpu_ms_per_request, None);
    assert!(
        none_sent
            .reasons
            .iter()
            .any(|r| r.starts_with("errors 5/5 > ")),
        "holds={} reasons={:?}",
        none_sent.holds,
        none_sent.reasons
    );
    assert_eq!(
        none_sent.reasons,
        [
            "TTFT p99 None > 100.0 ms",
            "e2e p99 None > 1000.0 ms",
            "errors 5/5 > 0.01",
            "achieved 0 < 95% of offered 200 req/s",
        ]
    );
}

#[test]
fn failed_skipped_and_unfinished_requests_sum_over_requests_due() {
    let summary = json!({
        "sent": 400,
        "ok": 388,
        "failed": 7,
        "skipped": 13,
        "unfinished": 5,
        "achieved_rps": 300.0,
        "ttft_ms": {"p50": 1.0, "p99": 5.0},
        "e2e_ms": {"p50": 2.0, "p99": 10.0},
    });
    let tight = Slo {
        error_rate: 0.06,
        ..slo()
    };
    let fails = judge_step(&summary, 0.6, 300.0, &tight, clean_script());
    assert!(!fails.holds);
    assert_eq!(
        (fails.sent, fails.ok, fails.failed, fails.skipped),
        (400, 388, 25, 13)
    );
    assert_eq!(fails.reasons, ["errors 25/413 > 0.06"]);
    assert!((fails.cpu_ms_per_request.unwrap() - 1.5).abs() < 1e-12);

    let loose = Slo {
        error_rate: 0.061,
        ..slo()
    };
    let holds = judge_step(&summary, 0.6, 300.0, &loose, clean_script());
    assert!(holds.holds, "{:?}", holds.reasons);
    assert!(holds.reasons.is_empty(), "{:?}", holds.reasons);
    assert!((holds.cpu_ms_per_request.unwrap() - 1.5).abs() < 1e-12);
}

#[test]
fn a_summary_with_unreadable_request_counters_keeps_a_step_from_holding() {
    let healthy = json!({
        "sent": 1_000,
        "ok": 1_000,
        "failed": 0,
        "skipped": 0,
        "unfinished": 0,
        "achieved_rps": 400.0,
        "ttft_ms": {"p50": 1.0, "p99": 5.0},
        "e2e_ms": {"p50": 2.0, "p99": 10.0},
    });
    let good = judge_step(&healthy, 0.5, 400.0, &slo(), clean_script());
    assert!(good.holds, "{:?}", good.reasons);
    assert!(good.reasons.is_empty(), "{:?}", good.reasons);
    assert_eq!((good.sent, good.ok, good.failed), (1_000, 1_000, 0));
    assert!((good.cpu_ms_per_request.unwrap() - 0.5).abs() < 1e-12);

    let mut without_failed = healthy.clone();
    without_failed.as_object_mut().unwrap().remove("failed");
    let missing_failed = judge_step(&without_failed, 0.5, 400.0, &slo(), clean_script());
    assert!(
        !missing_failed.holds,
        "holds={} reasons={:?}",
        missing_failed.holds, missing_failed.reasons
    );
    assert_eq!(
        missing_failed.reasons,
        ["client summary counters unreadable (failed)"]
    );
    assert_eq!(
        (
            missing_failed.sent,
            missing_failed.ok,
            missing_failed.failed
        ),
        (1_000, 1_000, 0)
    );

    let mut without_sent = healthy.clone();
    let obj = without_sent.as_object_mut().unwrap();
    obj.remove("sent");
    obj.insert("failed".to_string(), json!(5));
    let missing_sent = judge_step(&without_sent, 0.5, 400.0, &slo(), clean_script());
    assert!(
        !missing_sent.holds,
        "holds={} reasons={:?}",
        missing_sent.holds, missing_sent.reasons
    );
    assert_eq!(
        missing_sent.reasons,
        ["client summary counters unreadable (sent)"]
    );
    assert_eq!(
        (missing_sent.sent, missing_sent.ok, missing_sent.failed),
        (0, 1_000, 5)
    );
    assert_eq!(missing_sent.cpu_ms_per_request, None);

    let mut bad_skipped = healthy;
    bad_skipped["skipped"] = json!("0");
    let string_skipped = judge_step(&bad_skipped, 0.5, 400.0, &slo(), clean_script());
    assert!(!string_skipped.holds);
    assert_eq!(
        string_skipped.reasons,
        ["client summary counters unreadable (skipped)"]
    );
}

#[test]
fn script_misses_and_unreadable_counters_keep_a_step_from_holding() {
    let clean = step_with(400.0, 5.0, 0, clean_script());
    assert!(clean.holds);
    assert!(clean.reasons.is_empty());
    assert_eq!(clean.script, clean_script());
    assert!(!step_line(&clean).contains("script hits"));

    let missed = step_with(400.0, 5.0, 0, counts(997, 3, 0, Some(0)));
    assert!(!missed.holds);
    assert_eq!(
        missed.reasons,
        ["3 script misses (answers served by the engine simulator)"]
    );
    assert_eq!(missed.script, counts(997, 3, 0, Some(0)));
    let missed_line = step_line(&missed);
    assert!(
        missed_line.contains("script hits 997 misses 3 unreadable 0")
            && missed_line.contains("FAILS: 3 script misses"),
        "{missed_line}"
    );

    let unreadable = step_with(400.0, 5.0, 0, counts(500, 0, 2, None));
    assert!(!unreadable.holds);
    assert_eq!(
        unreadable.reasons,
        ["2 script counters unreadable (misses unknown)"]
    );
    assert!(step_line(&unreadable).contains("script hits 500 misses 0 unreadable 2"));

    let both = step_with(400.0, 5.0, 0, counts(500, 3, 2, None));
    assert!(!both.holds);
    assert_eq!(
        both.reasons,
        [
            "3 script misses (answers served by the engine simulator)",
            "2 script counters unreadable (misses unknown)",
        ]
    );

    let slo_and_both = step_with(400.0, 500.0, 0, counts(500, 3, 2, None));
    assert!(!slo_and_both.holds);
    assert_eq!(
        slo_and_both.reasons,
        [
            "TTFT p99 500.0 > 100.0 ms",
            "3 script misses (answers served by the engine simulator)",
            "2 script counters unreadable (misses unknown)",
        ]
    );

    assert_eq!(
        capacity(vec![step(200.0, 5.0, None, 0), missed]).hold,
        Some(200.0)
    );
}

#[test]
fn script_delta_subtracts_startup_baseline_and_keeps_unreadable_or_reset_invalid() {
    use crate::bed::{
        QueueRead::{Readable as Q, Unreadable as QErr},
        ScriptRead, WorkerScriptCounts,
    };

    let delta = |w0: &[Option<(u64, u64)>], q0, w1: &[Option<(u64, u64)>], q1| {
        let to_read = |ws: &[Option<(u64, u64)>], queue| ScriptRead {
            workers: ws
                .iter()
                .map(|e| e.map(|(hits, misses)| WorkerScriptCounts { hits, misses }))
                .collect(),
            queue,
        };
        script_delta(&to_read(w0, q0), &to_read(w1, q1))
    };

    assert_eq!(
        delta(
            &[Some((0, 0))],
            Q(Some(300)),
            &[Some((100, 0))],
            Q(Some(50))
        ),
        counts(100, 0, 0, Some(50))
    );
    assert_eq!(
        delta(
            &[Some((0, 1))],
            Q(Some(300)),
            &[Some((100, 1))],
            Q(Some(50))
        ),
        counts(100, 0, 0, Some(50))
    );
    assert_eq!(
        delta(&[Some((7, 1))], Q(Some(300)), &[Some((105, 3))], Q(Some(0))),
        counts(98, 2, 0, Some(0))
    );
    assert_eq!(
        delta(&[Some((0, 0))], QErr, &[Some((100, 0))], Q(Some(50))),
        counts(100, 0, 1, Some(50))
    );
    assert_eq!(
        delta(
            &[Some((0, 0)), Some((0, 0))],
            Q(Some(300)),
            &[Some((100, 0)), None],
            QErr
        ),
        counts(100, 0, 2, None)
    );
    assert_eq!(
        delta(&[Some((10, 2))], Q(Some(300)), &[Some((5, 0))], Q(Some(0))),
        counts(0, 0, 1, Some(0))
    );
    assert_eq!(
        delta(&[Some((10, 2))], Q(Some(300)), &[Some((20, 1))], Q(Some(0))),
        counts(0, 0, 1, Some(0))
    );
    assert_eq!(
        delta(&[Some((0, 1))], Q(Some(300)), &[None], Q(Some(50))),
        counts(0, 0, 1, Some(50))
    );
    assert_eq!(
        delta(&[None], Q(Some(300)), &[Some((0, 0))], Q(Some(50))),
        counts(0, 0, 1, Some(50))
    );
    assert_eq!(
        delta(
            &[Some((5, 1)), None],
            Q(Some(300)),
            &[Some((0, 0)), Some((0, 0))],
            Q(Some(50))
        ),
        counts(0, 0, 2, Some(50))
    );
}

#[test]
fn live_exit_code_is_two_on_any_script_miss_or_unreadable_counter_and_zero_on_clean_slo_failures() {
    let clean_ramp = capacity(vec![step(200.0, 5.0, None, 0), step(400.0, 500.0, None, 1)]);
    assert_eq!(live_exit_code(&[("pr", clean_ramp.clone())]), 0);
    assert!(step_warnings("stream", &[("pr", clean_ramp.clone())]).is_empty());

    let cap_hold_miss = capacity(vec![step_with(200.0, 5.0, 0, counts(998, 2, 0, Some(0)))]);
    assert_eq!(live_exit_code(&[("pr", cap_hold_miss.clone())]), 2);
    assert_eq!(
        step_warnings("stream", &[("pr", cap_hold_miss)]),
        ["pr/stream/rate-200: 2 script misses (answers served by the engine simulator)"]
    );

    let cap_fail_miss = capacity(vec![
        step(200.0, 5.0, None, 0),
        step_with(800.0, 500.0, 1, counts(995, 5, 0, Some(0))),
    ]);
    assert_eq!(live_exit_code(&[("pr", cap_fail_miss)]), 2);

    let cap_unreadable = capacity(vec![
        step(200.0, 5.0, None, 0),
        step_with(400.0, 5.0, 0, counts(500, 0, 1, None)),
    ]);
    assert_eq!(live_exit_code(&[("pr", cap_unreadable.clone())]), 2);
    assert_eq!(
        step_warnings("chat", &[("pr", cap_unreadable.clone())]),
        ["pr/chat/rate-400: 1 script counters unreadable (misses unknown)"]
    );

    assert_eq!(
        live_exit_code(&[("base", clean_ramp.clone()), ("pr", cap_unreadable.clone())]),
        2
    );
    assert_eq!(
        live_exit_code(&[("base", cap_unreadable), ("pr", clean_ramp.clone())]),
        2
    );
    assert_eq!(
        live_exit_code(&[("base", clean_ramp.clone()), ("pr", clean_ramp)]),
        0
    );
}

#[test]
fn live_exit_code_and_step_warnings_flag_unreadable_client_summary_counters() {
    let mut bad_summary = summary_with(400.0, 5.0, None, 0);
    bad_summary.as_object_mut().unwrap().remove("failed");
    let bad_step = judge_step(&bad_summary, 0.5, 400.0, &slo(), clean_script());
    assert_eq!(bad_step.unreadable_summary_counters, ["failed"]);

    let clean_ramp = capacity(vec![step(200.0, 5.0, None, 0), step(400.0, 500.0, None, 1)]);
    assert_eq!(live_exit_code(&[("pr", clean_ramp.clone())]), 0);
    assert!(step_warnings("chat", &[("pr", clean_ramp.clone())]).is_empty());

    let unreadable_ramp = capacity(vec![step(200.0, 5.0, None, 0), bad_step]);
    assert_eq!(live_exit_code(&[("pr", unreadable_ramp.clone())]), 2);
    assert_eq!(
        step_warnings("chat", &[("pr", unreadable_ramp.clone())]),
        ["pr/chat/rate-400: client summary counters unreadable (failed)"]
    );
    assert_eq!(
        live_exit_code(&[
            ("base", clean_ramp.clone()),
            ("pr", unreadable_ramp.clone())
        ]),
        2
    );
    assert_eq!(
        live_exit_code(&[("base", unreadable_ramp), ("pr", clean_ramp)]),
        2
    );

    let both_step = judge_step(&bad_summary, 0.5, 400.0, &slo(), counts(995, 5, 0, Some(0)));
    let both_ramp = capacity(vec![both_step]);
    assert_eq!(live_exit_code(&[("pr", both_ramp.clone())]), 2);
    assert_eq!(
        step_warnings("chat", &[("pr", both_ramp)]),
        [
            "pr/chat/rate-400: client summary counters unreadable (failed)",
            "pr/chat/rate-400: 5 script misses (answers served by the engine simulator)",
        ]
    );
}

#[test]
fn finish_live_writes_reports_appends_summary_and_returns_status() {
    use std::collections::BTreeMap;

    use crate::bed::BedConfig;

    let spec = path_named("chat").unwrap();
    let ramp = Ramp {
        rates: vec![200.0, 400.0],
        step_seconds: 20,
        step_warmup: 3,
        slo: slo(),
    };
    let make_settings = |out: &Path| {
        let cfg = BedConfig::new(Path::new("/bed.sh"), Path::new("/m"), Path::new("/l"), "/t");
        Settings::new(out, cfg, BTreeMap::new(), Vec::new())
    };

    let miss_dir = tempfile::tempdir().unwrap();
    let miss_steps = vec![
        step(200.0, 5.0, None, 0),
        step_with(400.0, 5.0, 0, counts(995, 5, 0, Some(0))),
    ];
    let rc = finish_live(
        &make_settings(miss_dir.path()),
        spec,
        &ramp,
        vec![("pr", miss_steps)],
        None,
    )
    .unwrap();
    assert_eq!(rc, 2);
    let mut entries: Vec<String> = fs::read_dir(miss_dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    entries.sort();
    assert_eq!(entries, ["live.json", "live.md"]);
    let json_doc: Value =
        serde_json::from_str(&fs::read_to_string(miss_dir.path().join("live.json")).unwrap())
            .unwrap();
    assert_eq!(json_doc["sides"]["pr"]["hold"], json!(200.0));
    assert_eq!(
        json_doc["sides"]["pr"]["steps"][1]["script"],
        json!({"hits": 995, "misses": 5, "unreadable": 0, "queued_left": 0})
    );
    let md = fs::read_to_string(miss_dir.path().join("live.md")).unwrap();
    assert!(md.contains("| script hits / misses | holds |"), "{md}");
    assert!(
        md.contains("| 995 / 5 | no: 5 script misses (answers served by the engine simulator) |"),
        "{md}"
    );

    let clean_dir = tempfile::tempdir().unwrap();
    let clean_steps = vec![step(200.0, 5.0, None, 0), step(400.0, 500.0, None, 0)];
    let rc = finish_live(
        &make_settings(clean_dir.path()),
        spec,
        &ramp,
        vec![("pr", clean_steps.clone())],
        None,
    )
    .unwrap();
    assert_eq!(rc, 0);
    assert!(clean_dir.path().join("live.json").is_file());
    assert!(clean_dir.path().join("live.md").is_file());

    let sum_dir = tempfile::tempdir().unwrap();
    let summary_path = sum_dir.path().join("step-summary.md");
    fs::write(&summary_path, "prior\n").unwrap();
    let rc = finish_live(
        &make_settings(sum_dir.path()),
        spec,
        &ramp,
        vec![("pr", clean_steps)],
        Some(&summary_path),
    )
    .unwrap();
    assert_eq!(rc, 0);
    let sum_md = fs::read_to_string(sum_dir.path().join("live.md")).unwrap();
    assert_eq!(
        fs::read_to_string(&summary_path).unwrap(),
        format!("prior\n{sum_md}")
    );
}

#[test]
fn finish_live_exits_two_and_warns_on_unreadable_client_summary_counters() {
    use std::collections::BTreeMap;

    use crate::bed::BedConfig;

    let spec = path_named("chat").unwrap();
    let ramp = Ramp {
        rates: vec![200.0, 400.0],
        step_seconds: 20,
        step_warmup: 3,
        slo: slo(),
    };
    let make_settings = |out: &Path| {
        let cfg = BedConfig::new(Path::new("/bed.sh"), Path::new("/m"), Path::new("/l"), "/t");
        Settings::new(out, cfg, BTreeMap::new(), Vec::new())
    };

    let mut bad_summary = summary_with(400.0, 5.0, None, 0);
    let obj = bad_summary.as_object_mut().unwrap();
    obj.remove("failed");
    obj.remove("unfinished");
    let bad_step = judge_step(&bad_summary, 0.5, 400.0, &slo(), clean_script());
    let healthy_step = step(200.0, 5.0, None, 0);

    let bad_dir = tempfile::tempdir().unwrap();
    let mut out = Vec::new();
    let mut err = Vec::new();
    let rc = finish_live_with(
        &make_settings(bad_dir.path()),
        spec,
        &ramp,
        vec![("pr", vec![healthy_step.clone(), bad_step.clone()])],
        None,
        |line| out.push(line.to_string()),
        |line| err.push(line.to_string()),
    )
    .unwrap();
    assert_eq!(rc, 2);
    assert!(
        out.iter().any(|l| {
            l == "WARNINGS:\n  pr/chat/rate-400: client summary counters unreadable (failed, unfinished)"
        }),
        "{out:?}"
    );
    assert_eq!(
        err,
        ["gateway-perf: 1 step warning(s); the run did not measure what it should"]
    );
    let json_doc: Value =
        serde_json::from_str(&fs::read_to_string(bad_dir.path().join("live.json")).unwrap())
            .unwrap();
    assert!(
        json_doc["sides"]["pr"]["steps"][0]
            .as_object()
            .unwrap()
            .get("unreadable_summary_counters")
            .is_none(),
        "healthy step must omit unreadable_summary_counters: {}",
        json_doc["sides"]["pr"]["steps"][0]
    );
    assert_eq!(
        json_doc["sides"]["pr"]["steps"][1]["unreadable_summary_counters"],
        json!(["failed", "unfinished"])
    );
    let decoded_bad: Step =
        serde_json::from_value(json_doc["sides"]["pr"]["steps"][1].clone()).unwrap();
    assert_eq!(
        decoded_bad.unreadable_summary_counters,
        ["failed", "unfinished"]
    );
    let decoded_healthy: Step =
        serde_json::from_value(json_doc["sides"]["pr"]["steps"][0].clone()).unwrap();
    assert!(decoded_healthy.unreadable_summary_counters.is_empty());

    let slo_dir = tempfile::tempdir().unwrap();
    let mut slo_out = Vec::new();
    let mut slo_err = Vec::new();
    let rc = finish_live_with(
        &make_settings(slo_dir.path()),
        spec,
        &ramp,
        vec![("pr", vec![healthy_step, step(400.0, 500.0, None, 0)])],
        None,
        |line| slo_out.push(line.to_string()),
        |line| slo_err.push(line.to_string()),
    )
    .unwrap();
    assert_eq!(rc, 0);
    assert!(
        !slo_out.iter().any(|l| l.starts_with("WARNINGS:")),
        "{slo_out:?}"
    );
    assert!(slo_err.is_empty(), "{slo_err:?}");
    let slo_doc: Value =
        serde_json::from_str(&fs::read_to_string(slo_dir.path().join("live.json")).unwrap())
            .unwrap();
    for s in slo_doc["sides"]["pr"]["steps"].as_array().unwrap() {
        assert!(
            s.as_object()
                .unwrap()
                .get("unreadable_summary_counters")
                .is_none(),
            "readable step must omit unreadable_summary_counters: {s}"
        );
    }
}

#[test]
fn step_json_round_trips_script_counters_and_loads_old_live_json() {
    let sc = counts(998, 2, 1, Some(12));
    let step = step_with(400.0, 5.0, 0, sc.clone());
    let encoded = serde_json::to_value(&step).unwrap();
    assert_eq!(
        encoded["script"],
        json!({"hits": 998, "misses": 2, "unreadable": 1, "queued_left": 12})
    );
    let decoded: Step = serde_json::from_value(encoded).unwrap();
    assert_eq!(decoded.script, sc);
    assert!(!decoded.holds);
    assert_eq!(decoded.reasons, step.reasons);

    let old_live_json = json!({
        "rule": "hold", "hold": 200.0, "strict": 200.0,
        "failing_steps_below_hold": [], "at_ceiling": true,
        "steps": [{
            "offered": 200.0, "achieved": 200.0, "sent": 1000, "ok": 1000, "failed": 0,
            "ttft_p50_ms": 1.0, "ttft_p99_ms": 5.0, "e2e_p50_ms": 2.0, "e2e_p99_ms": 10.0,
            "cpu_ms_per_request": 0.5, "holds": true, "reasons": [],
            "rss_mb_end": 128.0, "loadavg": 1.0
        }]
    });
    let old: Capacity = serde_json::from_value(old_live_json).unwrap();
    assert_eq!(old.steps.len(), 1);
    assert_eq!(old.steps[0].script, ScriptCounts::default());
    assert!(old.steps[0].holds);
}

#[test]
fn step_json_omits_zero_skipped_includes_nonzero_and_defaults_when_absent() {
    use std::collections::BTreeMap;

    use crate::bed::BedConfig;

    let spec = path_named("chat").unwrap();
    let ramp = Ramp {
        rates: vec![200.0, 400.0],
        step_seconds: 20,
        step_warmup: 3,
        slo: Slo {
            error_rate: 0.01,
            ..slo()
        },
    };
    let dir = tempfile::tempdir().unwrap();
    let cfg = BedConfig::new(Path::new("/bed.sh"), Path::new("/m"), Path::new("/l"), "/t");
    let settings = Settings::new(dir.path(), cfg, BTreeMap::new(), Vec::new());

    let no_skipped = step(200.0, 5.0, None, 0);
    let with_skipped_summary = json!({
        "sent": 400,
        "ok": 388,
        "failed": 7,
        "skipped": 13,
        "unfinished": 5,
        "achieved_rps": 400.0,
        "ttft_ms": {"p50": 1.0, "p99": 5.0},
        "e2e_ms": {"p50": 2.0, "p99": 10.0},
    });
    let with_skipped = judge_step(&with_skipped_summary, 0.6, 400.0, &ramp.slo, clean_script());

    let rc = finish_live_with(
        &settings,
        spec,
        &ramp,
        vec![("pr", vec![no_skipped, with_skipped])],
        None,
        |_| {},
        |_| {},
    )
    .unwrap();
    assert_eq!(rc, 0);

    let json_doc: Value =
        serde_json::from_str(&fs::read_to_string(dir.path().join("live.json")).unwrap()).unwrap();
    let step0 = &json_doc["sides"]["pr"]["steps"][0];
    let step1 = &json_doc["sides"]["pr"]["steps"][1];
    assert!(
        step0.as_object().unwrap().get("skipped").is_none(),
        "step without skipped requests must omit skipped: {step0}"
    );
    assert_eq!(step1["skipped"], json!(13));
    assert_eq!(step1["sent"], json!(400));
    assert_eq!(step1["failed"], json!(25));

    let decoded_absent: Step = serde_json::from_value(step0.clone()).unwrap();
    assert_eq!(decoded_absent.skipped, 0);
    let reencoded_absent = serde_json::to_value(&decoded_absent).unwrap();
    assert!(reencoded_absent
        .as_object()
        .unwrap()
        .get("skipped")
        .is_none());

    let decoded_present: Step = serde_json::from_value(step1.clone()).unwrap();
    assert_eq!(decoded_present.skipped, 13);
    assert_eq!(decoded_present.sent, 400);
    assert_eq!(decoded_present.failed, 25);
    let reencoded_present = serde_json::to_value(&decoded_present).unwrap();
    assert_eq!(reencoded_present["skipped"], json!(13));
}

#[cfg(target_os = "linux")]
#[test]
fn run_step_reads_script_counters_from_the_mock_admin_api() {
    use std::{
        collections::BTreeMap,
        io,
        path::{Path, PathBuf},
    };

    use crate::{
        bed::{BedConfig, BedScript, Ports},
        cells::tests::write_executable_script,
        http::tests::serve_with,
    };

    struct WritesRecord(PathBuf, Value);
    impl BedScript for WritesRecord {
        fn run(&self, action: &str, _env: &[(String, String)], _log: &Path) -> io::Result<i32> {
            if action == "up" {
                fs::create_dir_all(&self.0)?;
                fs::write(self.0.join("bed.json"), self.1.to_string())?;
            }
            Ok(0)
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let sdir = dir.path().join("step");
    fs::create_dir_all(&sdir).unwrap();
    let summary_path = sdir.join("summary.json");

    let server = serve_with(
        move |key| match (key, summary_path.exists()) {
            ("DELETE /admin/script/all" | "POST /admin/script/all", _) => (200, "{}".to_string()),
            ("GET /metrics", _) => (200, String::new()),
            ("GET /admin/script/grpc:40", false) => {
                (200, r#"{"hits": 5, "misses": 1}"#.to_string())
            }
            ("GET /admin/script/grpc:40", true) => {
                (200, r#"{"hits": 103, "misses": 3}"#.to_string())
            }
            ("GET /admin/script/all", false) => (200, r#"{"queued": 259}"#.to_string()),
            ("GET /admin/script/all", true) => (200, r#"{"queued": 50}"#.to_string()),
            _ => (404, "unknown".to_string()),
        },
        false,
    );

    let fake_client = dir.path().join("fake_stress_load.sh");
    write_executable_script(
        &fake_client,
        "#!/bin/sh\nout=\"\"\nwhile [ $# -gt 0 ]; do\n  if [ \"$1\" = \"--out\" ]; then out=\"$2\"; shift 2; else shift; fi\ndone\ncat > \"$out\" <<'EOF'\n{\"sent\":100,\"ok\":100,\"failed\":0,\"skipped\":0,\"unfinished\":0,\"achieved_rps\":10.0,\"ttft_ms\":{\"p50\":1.0,\"p99\":5.0},\"e2e_ms\":{\"p50\":2.0,\"p99\":10.0}}\nEOF\n",
    );

    let mut cfg = BedConfig::new(Path::new("/bed.sh"), Path::new("/m"), &fake_client, "/t");
    cfg.workers = 1;
    cfg.ports = Some(Ports {
        mock_base: 40,
        ..Ports::default()
    });
    let run_dir = sdir.join("bed");
    let record = json!({
        "gateway_pid": std::process::id(),
        "gateway_url": "http://127.0.0.1:1",
        "metrics_url": format!("{}/metrics", server.url),
        "admin_url": server.url,
    });
    let mut bed = Bed::with_script(
        &cfg,
        Path::new("/g"),
        &run_dir,
        false,
        Box::new(WritesRecord(run_dir.join("bed"), record)),
    );
    bed.up().unwrap();

    let settings = Settings::new(dir.path(), cfg, BTreeMap::new(), Vec::new());
    let ramp = Ramp {
        rates: vec![10.0],
        step_seconds: 1,
        step_warmup: 0,
        slo: slo(),
    };
    let measured = run_step(
        &settings,
        &bed,
        path_named("chat").unwrap(),
        10.0,
        &ramp,
        &sdir,
    )
    .unwrap();

    assert_eq!(measured.script, counts(98, 2, 0, Some(50)));
    assert!(!measured.holds);
    assert_eq!(
        measured.reasons,
        ["2 script misses (answers served by the engine simulator)"]
    );
    let seen = server.seen.lock().unwrap();
    let first_scrape = seen.iter().position(|r| r == "GET /metrics").unwrap();
    let last_scrape = seen.iter().rposition(|r| r == "GET /metrics").unwrap();
    assert!(first_scrape < last_scrape, "{seen:?}");
    for read in ["GET /admin/script/grpc:40", "GET /admin/script/all"] {
        assert!(
            seen[first_scrape + 1..last_scrape]
                .iter()
                .any(|r| r == read),
            "baseline {read} missing between scrapes: {seen:?}"
        );
        assert!(
            seen[last_scrape + 1..].iter().any(|r| r == read),
            "end-of-step {read} not after last scrape: {seen:?}"
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn run_step_rejects_a_step_when_one_worker_resets_while_another_misses() {
    use crate::cells::tests::{
        fake_bed_and_settings_with_workers, serve_two_worker_reset_and_miss,
    };

    let dir = tempfile::tempdir().unwrap();
    let sdir = dir.path().join("step");
    fs::create_dir_all(&sdir).unwrap();
    let summary_path = sdir.join("summary.json");
    let server = serve_two_worker_reset_and_miss(move || if summary_path.exists() { 2 } else { 0 });
    let (bed, settings) = fake_bed_and_settings_with_workers(dir.path(), &server.url, 2);
    let ramp = Ramp {
        rates: vec![10.0],
        step_seconds: 1,
        step_warmup: 0,
        slo: slo(),
    };
    let measured = run_step(
        &settings,
        &bed,
        path_named("chat").unwrap(),
        10.0,
        &ramp,
        &sdir,
    )
    .unwrap();

    assert_eq!(measured.script, counts(48, 4, 1, Some(53)));
    assert!(!measured.holds);
    assert_eq!(
        measured.reasons,
        [
            "4 script misses (answers served by the engine simulator)",
            "1 script counters unreadable (misses unknown)",
        ]
    );
}

#[test]
fn the_markdown_shows_script_counters_for_clean_missed_and_unreadable_steps() {
    let ramp = Ramp {
        rates: vec![200.0, 400.0, 800.0],
        step_seconds: 20,
        step_warmup: 3,
        slo: slo(),
    };
    let cap = capacity(vec![
        step(200.0, 5.0, None, 0),
        step_with(400.0, 5.0, 0, counts(995, 5, 0, Some(0))),
        step_with(800.0, 5.0, 0, counts(500, 0, 2, None)),
    ]);
    let text = live_markdown(path_named("chat").unwrap(), &ramp, &[("pr", cap)], "");
    assert!(text.contains("| script hits / misses | holds |"), "{text}");
    assert!(text.contains("| 1000 / 0 | yes |"), "{text}");
    assert!(
        text.contains("| 995 / 5 | no: 5 script misses (answers served by the engine simulator) |"),
        "{text}"
    );
    assert!(
        text.contains(
            "| 500 / 0 (2 unreadable) | no: 2 script counters unreadable (misses unknown) |"
        ),
        "{text}"
    );
}

#[test]
fn markdown_and_step_line_show_errors_over_requests_due_when_requests_are_skipped() {
    let boundary_slo = Slo {
        error_rate: 0.01,
        ..slo()
    };
    let ramp = Ramp {
        rates: vec![200.0, 400.0, 800.0],
        step_seconds: 20,
        step_warmup: 3,
        slo: boundary_slo.clone(),
    };
    let at_boundary = judge_step(
        &json!({
            "sent": 99_000,
            "ok": 99_000,
            "failed": 0,
            "skipped": 1_000,
            "unfinished": 0,
            "achieved_rps": 200.0,
            "ttft_ms": {"p50": 1.0, "p99": 5.0},
            "e2e_ms": {"p50": 2.0, "p99": 10.0},
        }),
        19.8,
        200.0,
        &boundary_slo,
        clean_script(),
    );
    let over_boundary = judge_step(
        &json!({
            "sent": 99_000,
            "ok": 99_000,
            "failed": 0,
            "skipped": 1_001,
            "unfinished": 0,
            "achieved_rps": 400.0,
            "ttft_ms": {"p50": 1.0, "p99": 5.0},
            "e2e_ms": {"p50": 2.0, "p99": 10.0},
        }),
        19.8,
        400.0,
        &boundary_slo,
        clean_script(),
    );
    let none_sent = judge_step(
        &json!({
            "sent": 0,
            "ok": 0,
            "failed": 0,
            "skipped": 5,
            "unfinished": 0,
            "achieved_rps": 0.0,
        }),
        0.2,
        800.0,
        &boundary_slo,
        clean_script(),
    );

    assert_eq!(
        step_line(&at_boundary),
        "    achieved 200 req/s, TTFT p50/p99 1.0/5.0 ms, e2e p99 10.0 ms, CPU 0.2 ms/req, holds"
    );
    assert_eq!(
        step_line(&over_boundary),
        "    achieved 400 req/s, TTFT p50/p99 1.0/5.0 ms, e2e p99 10.0 ms, CPU 0.2 ms/req, \
         FAILS: errors 1001/100001 > 0.01"
    );
    let none_line = step_line(&none_sent);
    assert!(
        none_line.contains("CPU None ms/req, FAILS:") && none_line.contains("errors 5/5 > 0.01"),
        "{none_line}"
    );

    let cap = capacity(vec![at_boundary, over_boundary, none_sent]);
    let text = live_markdown(path_named("chat").unwrap(), &ramp, &[("pr", cap)], "");
    assert!(
        text.contains(
            "| pr | 200 | 200 | 1.0 / 5.0 | 2.0 / 10.0 | 1000/100000 | 0.2 | 0 | 1000 / 0 | yes |"
        ),
        "{text}"
    );
    assert!(
        text.contains(
            "| pr | 400 | 400 | 1.0 / 5.0 | 2.0 / 10.0 | 1001/100001 | 0.2 | 0 | 1000 / 0 | \
             no: errors 1001/100001 > 0.01 |"
        ),
        "{text}"
    );
    assert!(
        text.contains(
            "| pr | 800 | 0 | None / None | None / None | 5/5 | None | 0 | 1000 / 0 | no:"
        ) && text.contains("errors 5/5 > 0.01"),
        "{text}"
    );
}

#[test]
fn the_markdown_carries_the_table_and_the_capacity_lines() {
    let ramp = Ramp {
        rates: vec![200.0, 400.0],
        step_seconds: 20,
        step_warmup: 3,
        slo: slo(),
    };
    let spec = path_named("chat").unwrap();
    let cap = capacity(vec![step(200.0, 5.0, None, 0), step(400.0, 500.0, None, 0)]);
    let text = live_markdown(spec, &ramp, &[("pr", cap)], "");
    assert!(
        text.starts_with("## Live: open-loop ramp on the chat path\n"),
        "{text}"
    );
    assert!(
        text.contains(
            "| pr | 200 | 200 | 1.0 / 5.0 | 2.0 / 10.0 | 0/1000 | 0.5 | 0 | 1000 / 0 | yes |"
        ),
        "{text}"
    );
    assert!(text.contains("| pr | 400 | 400 | 1.0 / 500.0 | 2.0 / 10.0 | 0/1000 | 0.5 | 0 | 1000 / 0 | no: TTFT p99 500.0 > 100.0 ms |"), "{text}");
    assert!(text.contains("- pr: capacity (hold) 200.0 req/s; strict first-break reading 200.0 req/s. Rule: hold:"), "{text}");
}
