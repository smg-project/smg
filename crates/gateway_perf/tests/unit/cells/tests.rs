use super::*;
#[cfg(target_os = "linux")]
use crate::counters::STATUS_SETTLE;
#[cfg(unix)]
use crate::http::tests::{serve_with, FakeServer};
use crate::{
    bed::{Fleet, DEFAULT_GW_ARGS},
    paths::path_named,
};

pub(crate) fn results_of(base: &[(&str, &[f64])], pr: &[(&str, &[f64])]) -> Results {
    fn runs(values: &[(&str, &[f64])]) -> Vec<BTreeMap<String, f64>> {
        let n = values.iter().map(|(_, v)| v.len()).max().unwrap_or(0);
        (0..n)
            .map(|i| {
                values
                    .iter()
                    .filter_map(|(k, v)| v.get(i).map(|x| ((*k).to_string(), *x)))
                    .collect()
            })
            .collect()
    }
    Results {
        base: SideResults {
            runs: runs(base),
            ..SideResults::default()
        },
        pr: SideResults {
            runs: runs(pr),
            ..SideResults::default()
        },
        repeats: 3,
        unit: Some(String::new()),
        ..Results::default()
    }
}

fn idle_cell(side: &str) -> CellRecord {
    CellRecord {
        side: side.to_string(),
        path: "idle".to_string(),
        label: "idle".to_string(),
        window_s: 10.0,
        cpu_s: 0.1,
        perf: BTreeMap::from([
            ("instructions:u".to_string(), 1e8),
            ("instructions".to_string(), 2e8),
            ("cycles".to_string(), 3e8),
        ]),
        jemalloc: json!({"nrequests": 1_000, "bytes_requested": 100_000, "large_nrequests": 1}),
        ..CellRecord::default()
    }
}

fn loaded_cell(side: &str, label: &str) -> CellRecord {
    CellRecord {
        side: side.to_string(),
        path: "chat".to_string(),
        label: label.to_string(),
        sent: 1_000,
        window_s: 20.0,
        cpu_s: 0.7,
        status_1: BTreeMap::from([
            ("VmRSS".to_string(), 102_400),
            ("VmHWM".to_string(), 112_640),
        ]),
        perf: BTreeMap::from([
            ("instructions:u".to_string(), 7e8),
            ("instructions".to_string(), 13e8),
            ("cycles".to_string(), 16e8),
        ]),
        jemalloc: json!({
            "nrequests": 301_000,
            "bytes_requested": 100_000 + 1_000 * 1024 * 120,
            "large_nrequests": 1,
        }),
        ..CellRecord::default()
    }
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9 * b.abs().max(1.0)
}

#[test]
fn window_is_the_ceiling_of_requests_over_the_rate() {
    assert_eq!(window_seconds(10_000, 500.0), 20);
    assert_eq!(window_seconds(10_000, 250.0), 40);
    assert_eq!(window_seconds(10_001, 500.0), 21);
    assert_eq!(window_seconds(10, 0.5), 10);
    assert_eq!(window_seconds(0, 500.0), 1);
}

#[test]
fn per_request_subtracts_the_idle_rate_over_the_window() {
    let r = per_request(&loaded_cell("base", "r1"), Some(&idle_cell("base")));
    // 7e8 user instructions minus 20 s of the idle rate (1e8 / 10 s) = 5e8 over 1,000 requests
    assert!(close(r["user_instructions_per_request_M"], 0.5));
    assert!(close(r["instructions_per_request_M"], 0.9));
    assert!(close(r["cycles_per_request_M"], 1.0));
    assert!(close(r["cpu_us_per_request"], (0.7 - 0.2) / 1_000.0 * 1e6));
    assert!(close(r["allocation_calls_per_request"], 300.0));
    assert!(close(r["kib_requested_per_request"], 120.0));
    assert_eq!(r["large_allocations_per_request"], 0.0);
    assert_eq!(r["rss_mb_after_window"], 100.0);
    assert_eq!(r["hwm_mb"], 110.0);
}

#[test]
fn per_request_without_counters_or_idle_still_gives_cpu_time_and_rss() {
    let mut cell = loaded_cell("base", "r1");
    cell.perf.clear();
    cell.jemalloc = json!({"error": "none"});
    let r = per_request(&cell, None);
    let keys: Vec<&String> = r.keys().collect();
    assert_eq!(
        keys,
        ["cpu_us_per_request", "hwm_mb", "rss_mb_after_window"]
    );
    assert!(close(r["cpu_us_per_request"], 700.0));
    cell.sent = 0;
    assert!(per_request(&cell, None).is_empty());
}

#[test]
fn the_resident_set_is_reported_whole_and_in_its_anonymous_and_file_parts() {
    let mut cell = loaded_cell("base", "r1");
    cell.status_1.insert("RssAnon".to_string(), 40_960);
    cell.status_1.insert("RssFile".to_string(), 61_440);
    let r = per_request(&cell, None);
    assert_eq!(r["rss_mb_after_window"], 100.0);
    assert_eq!(r["rss_anon_mb_after_window"], 40.0);
    assert_eq!(r["rss_file_mb_after_window"], 60.0);
    cell.status_1.remove("RssFile");
    let r = per_request(&cell, None);
    assert_eq!(r["rss_anon_mb_after_window"], 40.0);
    assert!(!r.contains_key("rss_file_mb_after_window"));
}

#[test]
fn results_file_has_one_run_per_repeat_in_bench_gate_shape() {
    let mut cells = vec![idle_cell("base"), idle_cell("pr")];
    for (i, side) in interleaved_order(3) {
        let mut c = loaded_cell(side, &format!("r{i}"));
        let allocs = if side == "base" { 301_000 } else { 291_000 };
        c.jemalloc = json!({"nrequests": allocs, "bytes_requested": 100_000, "large_nrequests": 1});
        cells.push(c);
    }
    let binaries = BTreeMap::from([
        ("base".to_string(), PathBuf::from("/b")),
        ("pr".to_string(), PathBuf::from("/h")),
    ]);
    let results = results_from_cells(&cells, 3, &binaries, "n");
    assert_eq!(results.unit.as_deref(), Some(""));
    assert_eq!(results.repeats, 3);
    assert_eq!(results.note, "n");
    assert_eq!(
        results.order,
        ["base-1", "pr-1", "pr-2", "base-2", "base-3", "pr-3"]
    );
    assert_eq!(results.base.runs.len(), 3);
    assert_eq!(results.pr.runs.len(), 3);
    assert!(close(
        results.base.runs[0]["chat/allocation_calls_per_request"],
        300.0
    ));
    assert!(close(
        results.pr.runs[0]["chat/allocation_calls_per_request"],
        290.0
    ));
    assert_eq!(results.base.binary, "/b");
    let text = serde_json::to_string(&results).unwrap();
    assert!(text.contains(r#""unit":"""#), "{text}");
    assert!(text.contains(r#""filter":null"#), "{text}");
}

#[test]
fn outputs_are_written_and_a_warned_cell_fails_the_run() {
    let dir = tempfile::tempdir().unwrap();
    std::env::remove_var("GITHUB_STEP_SUMMARY");
    let cells = vec![
        idle_cell("base"),
        idle_cell("pr"),
        loaded_cell("base", "r1"),
        loaded_cell("pr", "r1"),
    ];
    let results = results_from_cells(&cells, 1, &BTreeMap::new(), "");
    let mut values: Vec<Value> = cells
        .iter()
        .map(|c| serde_json::to_value(c).unwrap())
        .collect();
    assert_eq!(
        write_outputs(dir.path(), &values, &results, None, "setup").unwrap(),
        0
    );
    assert!(dir.path().join("numbers.md").exists());
    assert!(dir.path().join("results.json").exists());
    assert!(dir.path().join("gate.md").exists());
    assert!(dir.path().join("cells.json").exists());
    values[3]["warnings"] = json!(["3 failed requests"]);
    assert_eq!(
        write_outputs(dir.path(), &values, &results, None, "setup").unwrap(),
        2
    );
    let numbers = fs::read_to_string(dir.path().join("numbers.md")).unwrap();
    assert!(
        numbers.contains("chat: allocation calls per request"),
        "{numbers}"
    );
    assert!(numbers.contains("1-minute load average"), "{numbers}");
    let reread: Results =
        serde_json::from_str(&fs::read_to_string(dir.path().join("results.json")).unwrap())
            .unwrap();
    assert_eq!(reread.base.runs.len(), 1);
}

#[test]
fn a_cell_whose_requests_the_drain_cut_off_warns_like_one_with_failed_requests() {
    let measured = |summary: Value| Measured {
        summary,
        s0: Snapshot::default(),
        s1: Snapshot::default(),
        counters: BTreeMap::new(),
        script: None,
    };
    let drain_warning = "2 requests cut off at the client's drain".to_string();
    let mut cut = CellRecord::default();
    fill_record(
        &mut cut,
        true,
        &measured(json!({"sent": 10, "ok": 8, "failed": 0, "unfinished": 2})),
        "",
    );
    assert_eq!(
        (cut.sent, cut.ok, cut.failed, cut.unfinished),
        (10, 8, 0, 2)
    );
    assert!(cut.warnings.contains(&drain_warning), "{:?}", cut.warnings);
    let mut whole = CellRecord::default();
    fill_record(
        &mut whole,
        true,
        &measured(json!({"sent": 10, "ok": 10, "failed": 0, "unfinished": 0})),
        "",
    );
    assert_eq!(whole.unfinished, 0);
    assert!(
        !whole.warnings.contains(&drain_warning),
        "{:?}",
        whole.warnings
    );
    let mut idle = CellRecord::default();
    fill_record(&mut idle, false, &measured(json!({"unfinished": 2})), "");
    assert!(
        !idle.warnings.contains(&drain_warning),
        "an idle cell sends nothing: {:?}",
        idle.warnings
    );
}

#[cfg(unix)]
fn script_counts(
    hits: u64,
    misses: u64,
    unreadable: u64,
    queued_left: Option<u64>,
) -> ScriptCounts {
    ScriptCounts {
        hits,
        misses,
        unreadable,
        queued_left,
    }
}

#[cfg(unix)]
struct ScriptCase {
    label: &'static str,
    before: Option<(u64, u64)>,
    mid: Option<(u64, u64)>,
    after: Option<(u64, u64)>,
    q_end: Option<u64>,
    want: ScriptCounts,
    warn: Option<&'static str>,
}

#[cfg(unix)]
fn script_delta_cases() -> [ScriptCase; 5] {
    [
        ScriptCase {
            label: "startup miss not charged",
            before: Some((5, 1)),
            mid: Some((55, 1)),
            after: Some((105, 1)),
            q_end: Some(50),
            want: script_counts(100, 0, 0, Some(50)),
            warn: None,
        },
        ScriptCase {
            label: "miss during load charged",
            before: Some((5, 1)),
            mid: Some((54, 2)),
            after: Some((103, 3)),
            q_end: Some(0),
            want: script_counts(98, 2, 0, Some(0)),
            warn: Some("2 script misses (answers served by the engine simulator)"),
        },
        ScriptCase {
            label: "unreadable before load",
            before: None,
            mid: Some((50, 0)),
            after: Some((100, 0)),
            q_end: Some(50),
            want: script_counts(100, 0, 1, Some(50)),
            warn: Some("1 script counters unreadable (misses unknown)"),
        },
        ScriptCase {
            label: "unreadable after load",
            before: Some((5, 1)),
            mid: Some((55, 1)),
            after: None,
            q_end: None,
            want: script_counts(0, 0, 2, None),
            warn: Some("2 script counters unreadable (misses unknown)"),
        },
        ScriptCase {
            label: "counter reset",
            before: Some((10, 2)),
            mid: Some((10, 2)),
            after: Some((5, 1)),
            q_end: Some(50),
            want: script_counts(0, 0, 1, Some(50)),
            warn: Some("1 script counters unreadable (misses unknown)"),
        },
    ]
}

#[cfg(unix)]
fn serve_script_admin(
    stage: impl Fn() -> u8 + Send + 'static,
    before: Option<(u64, u64)>,
    mid: Option<(u64, u64)>,
    after: Option<(u64, u64)>,
    q_end: Option<u64>,
) -> FakeServer {
    let worker = |s: Option<(u64, u64)>| match s {
        Some((h, m)) => (200, format!(r#"{{"hits": {h}, "misses": {m}}}"#)),
        None => (500, "err".to_string()),
    };
    let queue = |q: Option<u64>| match q {
        Some(n) => (200, format!(r#"{{"queued": {n}}}"#)),
        None => (500, "err".to_string()),
    };
    serve_with(
        move |key| match (key, stage()) {
            ("DELETE /admin/script/all" | "POST /admin/script/all", _) => (200, "{}".to_string()),
            ("GET /metrics", _) => (200, String::new()),
            ("GET /admin/script/grpc:40", 0) => worker(before),
            ("GET /admin/script/grpc:40", 1) => worker(mid),
            ("GET /admin/script/grpc:40", _) => worker(after),
            ("GET /admin/script/all", 0) => queue(Some(259)),
            ("GET /admin/script/all", 1) => queue(Some(120)),
            ("GET /admin/script/all", _) => queue(q_end),
            _ => (404, "unknown".to_string()),
        },
        false,
    )
}

#[cfg(target_os = "linux")]
fn assert_baseline_and_end_reads(
    label: &str,
    seen: &[String],
    before_end: usize,
    after_start: usize,
) {
    for read in ["GET /admin/script/grpc:40", "GET /admin/script/all"] {
        assert!(
            seen[..before_end].iter().any(|r| r == read),
            "{label}: baseline {read} missing before load: {seen:?}"
        );
        assert!(
            seen[after_start..].iter().any(|r| r == read),
            "{label}: end {read} missing after load: {seen:?}"
        );
    }
}

#[cfg(unix)]
fn fake_bed_and_settings(dir: &Path, server_url: &str) -> (Bed, Settings) {
    use std::{io, os::unix::fs::PermissionsExt};

    use crate::bed::{BedScript, Ports};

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

    let fake_client = dir.join("fake_stress_load.sh");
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
    let run_dir = dir.join("bed");
    let record = json!({
        "gateway_pid": std::process::id(),
        "gateway_url": "http://127.0.0.1:1",
        "metrics_url": format!("{server_url}/metrics"),
        "admin_url": server_url,
    });
    let mut bed = Bed::with_script(
        &cfg,
        Path::new("/g"),
        &run_dir,
        false,
        Box::new(WritesRecord(run_dir.join("bed"), record)),
    );
    bed.up().unwrap();

    let mut settings = Settings::new(dir, cfg, BTreeMap::new(), Vec::new());
    settings.counters = false;
    settings.requests = 100;
    settings.idle_seconds = 1;
    (bed, settings)
}

#[cfg(target_os = "linux")]
#[test]
fn measure_judges_the_change_of_script_counters_over_the_load() {
    let spec = path_named("chat").unwrap();
    for case in script_delta_cases() {
        let dir = tempfile::tempdir().unwrap();
        let cdir = dir.path().join("cell");
        fs::create_dir_all(&cdir).unwrap();
        let summary = cdir.join("summary.json");
        let server = serve_script_admin(
            move || if summary.exists() { 2 } else { 0 },
            case.before,
            case.mid,
            case.after,
            case.q_end,
        );
        let (bed, settings) = fake_bed_and_settings(dir.path(), &server.url);
        let measured = measure_with(&settings, &bed, Some(spec), &cdir, |_| {}).unwrap();
        assert_eq!(measured.script.as_ref(), Some(&case.want), "{}", case.label);

        let mut rec = CellRecord::default();
        fill_record(&mut rec, true, &measured, "");
        let warns: Vec<&str> = rec
            .warnings
            .iter()
            .filter(|w| w.contains("script"))
            .map(String::as_str)
            .collect();
        let want: Vec<&str> = case.warn.into_iter().collect();
        assert_eq!(warns, want, "{}", case.label);

        let seen = server.seen.lock().unwrap();
        let first = seen.iter().position(|r| r == "GET /metrics").unwrap();
        let last = seen.iter().rposition(|r| r == "GET /metrics").unwrap();
        assert!(first < last, "{}: {seen:?}", case.label);
        assert_baseline_and_end_reads(
            case.label,
            &seen[first + 1..],
            last - first - 1,
            last - first,
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn idle_cell_reads_no_script_counters() {
    let dir = tempfile::tempdir().unwrap();
    let cdir = dir.path().join("idle");
    fs::create_dir_all(&cdir).unwrap();
    let server = serve_with(
        |key| match key {
            "GET /metrics" => (200, String::new()),
            _ => (404, "unknown".to_string()),
        },
        false,
    );
    let (bed, settings) = fake_bed_and_settings(dir.path(), &server.url);
    let measured = measure_with(&settings, &bed, None, &cdir, |_| {}).unwrap();
    assert_eq!(measured.script, None);

    let mut rec = CellRecord::default();
    fill_record(&mut rec, false, &measured, "");
    assert_eq!(rec.script, json!({}));
    assert!(!rec.warnings.iter().any(|w| w.contains("script")));
    assert!(!server
        .seen
        .lock()
        .unwrap()
        .iter()
        .any(|r| r.contains("/admin/script/")));
}

#[cfg(target_os = "linux")]
#[test]
fn measure_and_soak_keep_their_waits_in_order() {
    let dir = tempfile::tempdir().unwrap();
    let server = serve_script_admin(|| 0, Some((1, 0)), Some((1, 0)), Some((1, 0)), Some(0));
    let (bed, mut settings) = fake_bed_and_settings(dir.path(), &server.url);
    settings.idle_seconds = 7;

    let loaded_dir = dir.path().join("loaded");
    fs::create_dir_all(&loaded_dir).unwrap();
    let mut loaded_waits = Vec::new();
    measure_with(
        &settings,
        &bed,
        Some(path_named("chat").unwrap()),
        &loaded_dir,
        |d| loaded_waits.push(d),
    )
    .unwrap();
    assert_eq!(
        loaded_waits,
        [
            Duration::from_secs(2),
            Duration::from_millis(500),
            Duration::from_secs(1),
            STATUS_SETTLE,
        ]
    );

    let idle_dir = dir.path().join("idle");
    fs::create_dir_all(&idle_dir).unwrap();
    let mut idle_waits = Vec::new();
    measure_with(&settings, &bed, None, &idle_dir, |d| idle_waits.push(d)).unwrap();
    assert_eq!(
        idle_waits,
        [
            Duration::from_secs(2),
            Duration::from_millis(500),
            Duration::from_secs(7),
            Duration::from_secs(1),
            STATUS_SETTLE,
        ]
    );

    let soak_dir = dir.path().join("soak");
    fs::create_dir_all(&soak_dir).unwrap();
    let mut soak_waits = Vec::new();
    soak_windows_with(
        &settings,
        &bed,
        path_named("stream").unwrap(),
        &soak_dir,
        1,
        2.0,
        |d| soak_waits.push(d),
    )
    .unwrap();
    assert_eq!(
        soak_waits,
        [
            Duration::from_secs(2),
            STATUS_SETTLE,
            Duration::from_secs(2),
            STATUS_SETTLE,
            Duration::from_secs(2),
            STATUS_SETTLE,
            Duration::from_secs(10),
            STATUS_SETTLE,
        ]
    );
}

#[test]
fn mem_soak_record_warns_on_failed_requests_and_script_misses() {
    let snap = |rss: u64| Snapshot {
        status: BTreeMap::from([("VmRSS".to_string(), rss), ("VmHWM".to_string(), 2048)]),
        ..Snapshot::default()
    };
    let rows = vec![
        SoakRow {
            after: "start".to_string(),
            snap: snap(1024),
        },
        SoakRow {
            after: "window 1".to_string(),
            snap: snap(1024),
        },
        SoakRow {
            after: "burst".to_string(),
            snap: snap(1024),
        },
        SoakRow {
            after: "10 s idle".to_string(),
            snap: snap(1024),
        },
    ];
    let counts = ScriptCounts {
        hits: 18,
        misses: 2,
        unreadable: 1,
        queued_left: None,
    };
    let summaries = [
        json!({"sent": 10, "ok": 9, "failed": 1}),
        json!({"sent": 10, "ok": 7, "failed": 2, "unfinished": 1}),
    ];
    let spec = path_named("stream").unwrap();
    let measured = SoakMeasured {
        rows,
        summaries: summaries.to_vec(),
        script: counts.clone(),
    };
    let record = soak_record("pr", spec, "r1", Path::new("/d"), measured, 1, 10).unwrap();
    assert_eq!(record.sent, 20);
    assert_eq!(record.failed, 3);
    assert_eq!(record.unfinished, 1);
    assert_eq!(record.script, counts);
    assert_eq!(
        record.warnings,
        [
            "3 failed requests",
            "1 requests cut off at the client's drain",
            "2 script misses (answers served by the engine simulator)",
            "1 script counters unreadable (misses unknown)",
        ]
    );
    assert_eq!(record.values["mem-stream/rss_mb_after_first_window"], 1.0);
    assert_eq!(record.values["mem-stream/peak_rss_mb_after_burst"], 2.0);
    assert_eq!(
        record.values["mem-stream/rss_growth_mb_per_10k_requests"],
        0.0
    );
    let value = serde_json::to_value(&record).unwrap();
    assert_eq!(value["rows"][0]["after"], "start");
    assert_eq!(value["rows"][0]["status"]["VmRSS"], 1024);
    assert_eq!(value["unfinished"], 1);
}

#[cfg(target_os = "linux")]
#[test]
fn soak_windows_judges_the_change_of_script_counters_over_the_soak() {
    let spec = path_named("stream").unwrap();
    for case in script_delta_cases() {
        let dir = tempfile::tempdir().unwrap();
        let cdir = dir.path().join("soak");
        fs::create_dir_all(&cdir).unwrap();
        let w1 = cdir.join("window-1").join("summary.json");
        let burst = cdir.join("burst").join("summary.json");
        let server = serve_script_admin(
            move || {
                if burst.exists() {
                    2
                } else if w1.exists() {
                    1
                } else {
                    0
                }
            },
            case.before,
            case.mid,
            case.after,
            case.q_end,
        );
        let (bed, settings) = fake_bed_and_settings(dir.path(), &server.url);
        let measured = soak_windows_with(&settings, &bed, spec, &cdir, 2, 2.0, |_| {}).unwrap();
        assert_eq!(measured.script, case.want, "{}", case.label);

        let rec = soak_record("pr", spec, "r1", &cdir, measured, 2, settings.requests).unwrap();
        let want: Vec<&str> = case.warn.into_iter().collect();
        assert_eq!(rec.warnings, want, "{}", case.label);

        let seen = server.seen.lock().unwrap();
        let first = seen.iter().position(|r| r == "GET /metrics").unwrap();
        let enqueue = seen
            .iter()
            .position(|r| r == "DELETE /admin/script/all")
            .unwrap();
        let last = seen.iter().rposition(|r| r == "GET /metrics").unwrap();
        assert!(
            first < enqueue && enqueue < last,
            "{}: {seen:?}",
            case.label
        );
        assert_baseline_and_end_reads(
            case.label,
            &seen[first + 1..],
            enqueue - first - 1,
            last - first,
        );
    }
}

#[cfg(unix)]
#[test]
fn smoke_paths_judges_the_change_of_script_counters_per_path() {
    let spec = path_named("chat").unwrap().clone();
    for case in script_delta_cases() {
        let dir = tempfile::tempdir().unwrap();
        let summary = dir.path().join("smoke").join("chat").join("summary.json");
        let server = serve_script_admin(
            move || if summary.exists() { 2 } else { 0 },
            case.before,
            case.mid,
            case.after,
            case.q_end,
        );
        let (bed, settings) = fake_bed_and_settings(dir.path(), &server.url);
        let want_ok = case.warn.is_none();
        let outcomes = smoke_paths_run(&settings, &bed, std::slice::from_ref(&spec)).unwrap();
        assert_eq!(outcomes.len(), 1, "{}", case.label);
        assert_eq!(outcomes[0].0, want_ok, "{}", case.label);
        assert_eq!(outcomes[0].1, case.want, "{}", case.label);

        fs::remove_file(dir.path().join("smoke").join("chat").join("summary.json")).unwrap();
        let rc = smoke_paths(&settings, &bed, std::slice::from_ref(&spec)).unwrap();
        assert_eq!(rc, i32::from(!want_ok), "{}", case.label);
    }
}

#[cfg(unix)]
#[test]
fn smoke_paths_does_not_charge_one_paths_miss_to_the_next() {
    let dir = tempfile::tempdir().unwrap();
    let chat_summary = dir.path().join("smoke").join("chat").join("summary.json");
    let stream_summary = dir.path().join("smoke").join("stream").join("summary.json");
    let server = serve_script_admin(
        move || {
            if stream_summary.exists() {
                2
            } else if chat_summary.exists() {
                1
            } else {
                0
            }
        },
        Some((2, 1)),
        Some((5, 2)),
        Some((9, 2)),
        Some(8),
    );
    let (bed, settings) = fake_bed_and_settings(dir.path(), &server.url);
    let paths = [
        path_named("chat").unwrap().clone(),
        path_named("stream").unwrap().clone(),
    ];
    let outcomes = smoke_paths_run(&settings, &bed, &paths).unwrap();
    assert_eq!(outcomes.len(), 2);
    assert!(!outcomes[0].0);
    assert_eq!(outcomes[0].1, script_counts(3, 1, 0, Some(120)));
    assert!(outcomes[1].0);
    assert_eq!(outcomes[1].1, script_counts(4, 0, 0, Some(8)));

    let seen = server.seen.lock().unwrap();
    let posts: Vec<usize> = seen
        .iter()
        .enumerate()
        .filter_map(|(i, r)| (r == "POST /admin/script/all").then_some(i))
        .collect();
    assert_eq!(posts.len(), 2, "{seen:?}");
    for window in [&seen[posts[0] + 1..posts[1]], &seen[posts[1] + 1..]] {
        assert_eq!(
            window
                .iter()
                .filter(|r| *r == "GET /admin/script/grpc:40")
                .count(),
            2,
            "each path reads before and after its load: {seen:?}"
        );
    }
    drop(seen);

    fs::remove_file(dir.path().join("smoke").join("chat").join("summary.json")).unwrap();
    fs::remove_file(dir.path().join("smoke").join("stream").join("summary.json")).unwrap();
    assert_eq!(smoke_paths(&settings, &bed, &paths).unwrap(), 1);
}

#[test]
fn setup_text_names_the_cell_parameters() {
    let cfg = BedConfig::new(Path::new("/bed.sh"), Path::new("/m"), Path::new("/l"), "/t");
    let mut settings = Settings::new(Path::new("/out"), cfg, BTreeMap::new(), Vec::new());
    assert_eq!(
        setup_text(&settings, "cpu"),
        "cpu: 10,000 requests per cell at the path's rate x 1, 64-word prompts, 4 scripted mock engines, 8 runtime threads"
    );
    settings.bed.gw_cores = "0-7".to_string();
    settings.distinct = 128;
    settings.rate_scale = 0.5;
    assert_eq!(
        setup_text(&settings, "alloc"),
        "alloc: 10,000 requests per cell at the path's rate x 0.5, 64-word prompts, 128 distinct, 4 scripted mock engines, 8 runtime threads; gateway pinned to cores 0-7"
    );
    settings.bed.fleet = Fleet::PrefillDecode;
    assert_eq!(
        setup_text(&settings, "cpu"),
        "cpu: 10,000 requests per cell at the path's rate x 0.5, 64-word prompts, 128 distinct, 1 prefill and 4 decode scripted mock engines on the prefill-decode path, 8 runtime threads; gateway pinned to cores 0-7"
    );
    settings.bed.fleet = Fleet::Http;
    assert_eq!(
        setup_text(&settings, "cpu"),
        "cpu: 10,000 requests per cell at the path's rate x 0.5, 64-word prompts, 128 distinct, 4 scripted mock engines on the HTTP wire, 8 runtime threads; gateway pinned to cores 0-7"
    );
}

#[test]
fn the_base_runs_under_gateway_flags_of_its_own_where_it_has_any() {
    let cfg = BedConfig::new(Path::new("/bed.sh"), Path::new("/m"), Path::new("/l"), "/t");
    let binaries = BTreeMap::from([
        ("base".to_string(), PathBuf::from("/smg")),
        ("pr".to_string(), PathBuf::from("/smg")),
    ]);
    let mut settings = Settings::new(Path::new("/out"), cfg, binaries, Vec::new());
    let ran_under = |settings: &Settings, side: &str| {
        let bed = settings.side_bed(side, Path::new("/run"), false).unwrap();
        let env: BTreeMap<String, String> = bed.env().into_iter().collect();
        env["GW_ARGS"].clone()
    };
    assert_eq!(ran_under(&settings, "base"), DEFAULT_GW_ARGS);
    assert_eq!(ran_under(&settings, "pr"), DEFAULT_GW_ARGS);
    assert_eq!(settings.flags_text(), "");

    settings.base_gw_args = Some("--tool-call-parser json".to_string());
    settings.bed.gw_args = "--tool-call-parser json --trust-tenant-header".to_string();
    assert_eq!(ran_under(&settings, "base"), "--tool-call-parser json");
    assert_eq!(
        ran_under(&settings, "pr"),
        "--tool-call-parser json --trust-tenant-header"
    );
    assert_eq!(
        setup_text(&settings, "alloc"),
        "alloc: 10,000 requests per cell at the path's rate x 1, 64-word prompts, 4 scripted mock engines, 8 runtime threads; \
             gateway flags before `--tool-call-parser json`, after `--tool-call-parser json --trust-tenant-header`"
    );

    settings.base_gw_args = Some(settings.bed.gw_args.clone());
    assert_eq!(settings.flags_text(), "");
}
