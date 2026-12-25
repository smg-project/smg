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
    assert_eq!(
        script_delta(&counts(0, 0, 0, Some(300)), &counts(100, 0, 0, Some(50))),
        counts(100, 0, 0, Some(50))
    );
    assert_eq!(
        script_delta(&counts(0, 1, 0, Some(300)), &counts(100, 1, 0, Some(50))),
        counts(100, 0, 0, Some(50))
    );
    assert_eq!(
        script_delta(&counts(7, 1, 0, Some(300)), &counts(105, 3, 0, Some(0))),
        counts(98, 2, 0, Some(0))
    );
    assert_eq!(
        script_delta(&counts(0, 0, 1, None), &counts(100, 0, 0, Some(50))).unreadable,
        1
    );
    assert_eq!(
        script_delta(&counts(0, 0, 0, Some(300)), &counts(100, 0, 2, None)).unreadable,
        2
    );
    assert_eq!(
        script_delta(&counts(10, 2, 0, Some(300)), &counts(5, 0, 0, Some(0))).unreadable,
        1
    );
    assert_eq!(
        script_delta(&counts(10, 2, 0, Some(300)), &counts(20, 1, 0, Some(0))).unreadable,
        1
    );
}

#[test]
fn live_exit_code_is_two_on_any_script_miss_or_unreadable_counter_and_zero_on_clean_slo_failures() {
    let clean_ramp = capacity(vec![step(200.0, 5.0, None, 0), step(400.0, 500.0, None, 1)]);
    assert_eq!(live_exit_code(&[("pr", clean_ramp.clone())]), 0);
    assert!(script_warnings("stream", &[("pr", clean_ramp.clone())]).is_empty());

    let cap_hold_miss = capacity(vec![step_with(200.0, 5.0, 0, counts(998, 2, 0, Some(0)))]);
    assert_eq!(live_exit_code(&[("pr", cap_hold_miss.clone())]), 2);
    assert_eq!(
        script_warnings("stream", &[("pr", cap_hold_miss)]),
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
        script_warnings("chat", &[("pr", cap_unreadable.clone())]),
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

#[cfg(target_os = "linux")]
#[test]
fn run_step_reads_script_counters_from_the_mock_admin_api() {
    use std::{
        collections::{BTreeMap, VecDeque},
        io::{self, Read, Write},
        net::TcpListener,
        os::unix::fs::PermissionsExt,
        path::{Path, PathBuf},
        sync::{Arc, Mutex},
    };

    use crate::bed::{BedConfig, BedScript, Ports};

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

    let serve_seq = |mut routes: BTreeMap<String, VecDeque<(u16, String)>>| {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_in = Arc::clone(&seen);
        thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { break };
                let mut raw = Vec::new();
                let mut buf = [0u8; 4096];
                let mut span = None;
                while let Ok(n) = stream.read(&mut buf) {
                    if n == 0 {
                        break;
                    }
                    raw.extend_from_slice(&buf[..n]);
                    if span.is_none() {
                        if let Some(split) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                            let head = String::from_utf8_lossy(&raw[..split]);
                            let len: usize = head
                                .lines()
                                .find_map(|l| {
                                    l.to_ascii_lowercase()
                                        .strip_prefix("content-length:")
                                        .map(|v| v.trim().parse().unwrap_or(0))
                                })
                                .unwrap_or(0);
                            span = Some((split + 4, len));
                        }
                    }
                    if let Some((start, len)) = span {
                        if raw.len() >= start + len {
                            break;
                        }
                    }
                }
                let head = String::from_utf8_lossy(&raw);
                let mut parts = head.lines().next().unwrap_or_default().split_whitespace();
                let key = format!(
                    "{} {}",
                    parts.next().unwrap_or_default(),
                    parts.next().unwrap_or_default()
                );
                seen_in.lock().unwrap().push(key.clone());
                let (status, body) = routes
                    .get_mut(&key)
                    .and_then(|q| {
                        if q.len() > 1 {
                            q.pop_front()
                        } else {
                            q.front().cloned()
                        }
                    })
                    .unwrap_or_else(|| (404, "unknown".to_string()));
                let reply = format!(
                    "HTTP/1.1 {status} X\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(reply.as_bytes());
            }
        });
        (format!("http://127.0.0.1:{port}"), seen)
    };

    let (url, seen) = serve_seq(BTreeMap::from([
        (
            "DELETE /admin/script/all".to_string(),
            VecDeque::from([(200, "{}".to_string())]),
        ),
        (
            "POST /admin/script/all".to_string(),
            VecDeque::from([(200, "{}".to_string())]),
        ),
        (
            "GET /metrics".to_string(),
            VecDeque::from([(200, String::new())]),
        ),
        (
            "GET /admin/script/grpc:40".to_string(),
            VecDeque::from([
                (200, r#"{"hits": 5, "misses": 1}"#.to_string()),
                (200, r#"{"hits": 103, "misses": 3}"#.to_string()),
            ]),
        ),
        (
            "GET /admin/script/all".to_string(),
            VecDeque::from([
                (200, r#"{"queued": 259}"#.to_string()),
                (200, r#"{"queued": 50}"#.to_string()),
            ]),
        ),
    ]));
    let dir = tempfile::tempdir().unwrap();
    let sdir = dir.path().join("step");
    fs::create_dir_all(&sdir).unwrap();

    let fake_client = dir.path().join("fake_stress_load.sh");
    fs::write(
        &fake_client,
        "#!/bin/sh\nout=\"\"\nwhile [ $# -gt 0 ]; do\n  if [ \"$1\" = \"--out\" ]; then out=\"$2\"; shift 2; else shift; fi\ndone\ncat > \"$out\" <<'EOF'\n{\"sent\":100,\"ok\":100,\"failed\":0,\"skipped\":0,\"unfinished\":0,\"achieved_rps\":10.0,\"ttft_ms\":{\"p50\":1.0,\"p99\":5.0},\"e2e_ms\":{\"p50\":2.0,\"p99\":10.0}}\nEOF\n",
    )
    .unwrap();
    fs::set_permissions(&fake_client, fs::Permissions::from_mode(0o755)).unwrap();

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
        "metrics_url": format!("{url}/metrics"),
        "admin_url": url,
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
    let seen = seen.lock().unwrap();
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
