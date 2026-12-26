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
        &measured(json!({"sent": 10, "ok": 8, "failed": 0, "skipped": 0, "unfinished": 2})),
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
        &measured(json!({"sent": 10, "ok": 10, "failed": 0, "skipped": 0, "unfinished": 0})),
        "",
    );
    assert_eq!(whole.unfinished, 0);
    assert!(
        !whole.warnings.contains(&drain_warning),
        "{:?}",
        whole.warnings
    );
    assert!(
        !whole
            .warnings
            .iter()
            .any(|w| w.contains("client summary counters unreadable")),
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
    assert!(
        !idle
            .warnings
            .iter()
            .any(|w| w.contains("client summary counters unreadable")),
        "an idle cell does not read a client summary: {:?}",
        idle.warnings
    );
}

#[test]
fn read_summary_counters_requires_all_five_as_unsigned_integers() {
    let base = json!({"sent": 17, "ok": 11, "failed": 2, "skipped": 3, "unfinished": 1});
    let healthy = read_summary_counters(&base);
    assert_eq!(
        healthy,
        SummaryCounters {
            sent: 17,
            ok: 11,
            failed: 2,
            skipped: 3,
            unfinished: 1,
            unreadable: Vec::new(),
        }
    );
    assert_eq!(unreadable_counters_message(&healthy.unreadable), None);

    for (key, want) in [
        ("sent", (0, 11, 2, 3, 1)),
        ("ok", (17, 0, 2, 3, 1)),
        ("failed", (17, 11, 0, 3, 1)),
        ("skipped", (17, 11, 2, 0, 1)),
        ("unfinished", (17, 11, 2, 3, 0)),
    ] {
        let mut s = base.clone();
        s.as_object_mut().unwrap().remove(key);
        let got = read_summary_counters(&s);
        assert_eq!(
            (got.sent, got.ok, got.failed, got.skipped, got.unfinished),
            want,
            "missing {key}"
        );
        assert_eq!(got.unreadable, [key], "missing {key}");
        assert_eq!(
            unreadable_counters_message(&got.unreadable).as_deref(),
            Some(format!("client summary counters unreadable ({key})").as_str())
        );
    }

    for (label, key, bad_val) in [
        ("string on sent", "sent", json!("3")),
        ("string on failed", "failed", json!("3")),
        ("negative on ok", "ok", json!(-1)),
        ("negative on skipped", "skipped", json!(-1)),
        ("fractional on failed", "failed", json!(1.5)),
        ("fractional on unfinished", "unfinished", json!(2.0)),
        ("null on skipped", "skipped", Value::Null),
        ("null on sent", "sent", Value::Null),
        ("object on unfinished", "unfinished", json!({})),
    ] {
        let mut s = base.clone();
        s[key] = bad_val;
        let got = read_summary_counters(&s);
        assert_eq!(got.unreadable, [key], "{label}");
        assert_eq!(
            unreadable_counters_message(&got.unreadable).as_deref(),
            Some(format!("client summary counters unreadable ({key})").as_str()),
            "{label}"
        );
    }

    let mut two = base.clone();
    two.as_object_mut().unwrap().remove("unfinished");
    two["sent"] = json!("3");
    let got = read_summary_counters(&two);
    assert_eq!(
        (got.sent, got.ok, got.failed, got.skipped, got.unfinished),
        (0, 11, 2, 3, 0)
    );
    assert_eq!(got.unreadable, ["sent", "unfinished"]);
    assert_eq!(
        unreadable_counters_message(&got.unreadable).as_deref(),
        Some("client summary counters unreadable (sent, unfinished)")
    );

    let mut two_more = base;
    two_more["skipped"] = Value::Null;
    two_more["ok"] = json!(-1);
    let got = read_summary_counters(&two_more);
    assert_eq!(got.unreadable, ["ok", "skipped"]);
    assert_eq!(
        unreadable_counters_message(&got.unreadable).as_deref(),
        Some("client summary counters unreadable (ok, skipped)")
    );

    let empty = read_summary_counters(&json!({}));
    assert_eq!(empty.unreadable, SUMMARY_COUNTERS);
    assert_eq!(
        unreadable_counters_message(&empty.unreadable).as_deref(),
        Some("client summary counters unreadable (sent, ok, failed, skipped, unfinished)")
    );
}

#[cfg(target_os = "linux")]
#[test]
fn a_loaded_cell_warns_when_client_summary_counters_are_unreadable_and_an_idle_cell_does_not() {
    let spec = path_named("chat").unwrap();
    let dir = tempfile::tempdir().unwrap();
    let cdir = dir.path().join("unreadable");
    fs::create_dir_all(&cdir).unwrap();
    let summary = cdir.join("summary.json");
    let server = serve_script_admin(
        move || if summary.exists() { 2 } else { 0 },
        Some((0, 0)),
        Some((50, 0)),
        Some((100, 0)),
        Some(50),
    );
    let (bed, mut settings) = fake_bed_and_settings(dir.path(), &server.url);
    let missing_unfinished = dir.path().join("missing_unfinished.sh");
    write_executable_script(
        &missing_unfinished,
        "#!/bin/sh\nout=\"\"\nwhile [ $# -gt 0 ]; do\n  if [ \"$1\" = \"--out\" ]; then out=\"$2\"; shift 2; else shift; fi\ndone\ncat > \"$out\" <<'EOF'\n{\"sent\":100,\"ok\":100,\"failed\":0,\"skipped\":0,\"achieved_rps\":10.0,\"ttft_ms\":{\"p50\":1.0,\"p99\":5.0},\"e2e_ms\":{\"p50\":2.0,\"p99\":10.0}}\nEOF\n",
    );
    let healthy_client = settings.bed.load_bin.clone();
    settings.bed.load_bin = missing_unfinished;

    let measured = measure_with(&settings, &bed, Some(spec), &cdir, |_| {}).unwrap();
    let mut bad_rec = CellRecord::default();
    fill_record(&mut bad_rec, true, &measured, "");
    assert_eq!(
        (
            bad_rec.sent,
            bad_rec.ok,
            bad_rec.failed,
            bad_rec.skipped,
            bad_rec.unfinished
        ),
        (100, 100, 0, 0, 0)
    );
    assert!(
        bad_rec
            .warnings
            .contains(&"client summary counters unreadable (unfinished)".to_string()),
        "{:?}",
        bad_rec.warnings
    );

    settings.bed.load_bin = healthy_client;
    let healthy_dir = dir.path().join("healthy");
    fs::create_dir_all(&healthy_dir).unwrap();
    let measured = measure_with(&settings, &bed, Some(spec), &healthy_dir, |_| {}).unwrap();
    let mut good_rec = CellRecord::default();
    fill_record(&mut good_rec, true, &measured, "");
    let non_je: Vec<&str> = good_rec
        .warnings
        .iter()
        .filter(|w| !w.contains("jemalloc"))
        .map(String::as_str)
        .collect();
    assert!(non_je.is_empty(), "{:?}", good_rec.warnings);

    let idle_dir = dir.path().join("idle");
    fs::create_dir_all(&idle_dir).unwrap();
    let idle_measured = measure_with(&settings, &bed, None, &idle_dir, |_| {}).unwrap();
    let mut idle_rec = CellRecord::default();
    fill_record(&mut idle_rec, false, &idle_measured, "");
    assert_eq!(
        (
            idle_rec.sent,
            idle_rec.ok,
            idle_rec.failed,
            idle_rec.skipped,
            idle_rec.unfinished
        ),
        (0, 0, 0, 0, 0)
    );
    assert_eq!(idle_rec.statuses, json!({}));
    assert_eq!(idle_rec.errors, json!({}));
    let idle_non_je: Vec<&str> = idle_rec
        .warnings
        .iter()
        .filter(|w| !w.contains("jemalloc"))
        .map(String::as_str)
        .collect();
    assert!(idle_non_je.is_empty(), "{:?}", idle_rec.warnings);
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
            want: script_counts(0, 0, 1, Some(50)),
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

/// Writes and marks a script inside a child process so the test process never holds a writable
/// descriptor across another test thread's `fork`, which would otherwise fail `exec` with `ETXTBSY`.
#[cfg(unix)]
pub(crate) fn write_executable_script(path: &Path, body: &str) {
    use std::io::Write;

    let mut child = Command::new("/bin/sh")
        .args(["-c", r#"cat > "$1" && chmod 755 "$1""#, "sh"])
        .arg(path)
        .stdin(Stdio::piped())
        .spawn()
        .expect("spawn script writer");
    child
        .stdin
        .take()
        .expect("script writer stdin")
        .write_all(body.as_bytes())
        .expect("write script body");
    let status = child.wait().expect("wait for script writer");
    assert!(status.success(), "script writer exited with {status}");
}

#[cfg(unix)]
#[test]
fn write_executable_script_avoids_etxtbsy_under_concurrent_spawns() {
    let dir = tempfile::tempdir().unwrap();
    thread::scope(|s| {
        for t in 0..8 {
            let base = dir.path();
            s.spawn(move || {
                for r in 0..25 {
                    let script = base.join(format!("t{t}_r{r}.sh"));
                    write_executable_script(&script, "#!/bin/sh\nexit 0\n");
                    let status = Command::new(&script)
                        .status()
                        .unwrap_or_else(|e| panic!("executing {}: {e}", script.display()));
                    assert!(status.success(), "{}: {status}", script.display());
                }
            });
        }
    });
}

#[cfg(unix)]
pub(crate) fn serve_two_worker_reset_and_miss(
    stage: impl Fn() -> u8 + Send + 'static,
) -> FakeServer {
    serve_with(
        move |key| match (key, stage()) {
            ("DELETE /admin/script/all" | "POST /admin/script/all", _) => (200, "{}".to_string()),
            ("GET /metrics", _) => (200, String::new()),
            ("GET /admin/script/grpc:40", 0) => (200, r#"{"hits": 11, "misses": 7}"#.to_string()),
            ("GET /admin/script/grpc:41", 0) => (200, r#"{"hits": 19, "misses": 2}"#.to_string()),
            ("GET /admin/script/grpc:40", 1) => (200, r#"{"hits": 29, "misses": 7}"#.to_string()),
            ("GET /admin/script/grpc:41", 1) => (200, r#"{"hits": 41, "misses": 4}"#.to_string()),
            ("GET /admin/script/grpc:40", _) => (200, r#"{"hits": 43, "misses": 3}"#.to_string()),
            ("GET /admin/script/grpc:41", _) => (200, r#"{"hits": 67, "misses": 6}"#.to_string()),
            ("GET /admin/script/all", 0) => (200, r#"{"queued": 257}"#.to_string()),
            ("GET /admin/script/all", 1) => (200, r#"{"queued": 131}"#.to_string()),
            ("GET /admin/script/all", _) => (200, r#"{"queued": 53}"#.to_string()),
            _ => (404, "unknown".to_string()),
        },
        false,
    )
}

#[cfg(unix)]
fn fake_bed_and_settings(dir: &Path, server_url: &str) -> (Bed, Settings) {
    fake_bed_and_settings_with_workers(dir, server_url, 1)
}

#[cfg(unix)]
pub(crate) fn fake_bed_and_settings_with_workers(
    dir: &Path,
    server_url: &str,
    workers: u16,
) -> (Bed, Settings) {
    use std::io;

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
    write_executable_script(
        &fake_client,
        "#!/bin/sh\nout=\"\"\nwhile [ $# -gt 0 ]; do\n  if [ \"$1\" = \"--out\" ]; then out=\"$2\"; shift 2; else shift; fi\ndone\ncat > \"$out\" <<'EOF'\n{\"sent\":100,\"ok\":100,\"failed\":0,\"skipped\":0,\"unfinished\":0,\"achieved_rps\":10.0,\"ttft_ms\":{\"p50\":1.0,\"p99\":5.0},\"e2e_ms\":{\"p50\":2.0,\"p99\":10.0}}\nEOF\n",
    );

    let mut cfg = BedConfig::new(Path::new("/bed.sh"), Path::new("/m"), &fake_client, "/t");
    cfg.workers = workers;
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

#[cfg(unix)]
#[test]
fn run_client_removes_stale_summary_before_starting_the_client() {
    let spec = path_named("chat").unwrap();
    let dir = tempfile::tempdir().unwrap();
    let (bed, mut settings) = fake_bed_and_settings(dir.path(), "http://127.0.0.1:1");
    fn client_run<'a>(spec: &'a PathSpec, out: &'a Path) -> ClientRun<'a> {
        ClientRun {
            spec,
            rate: 4.0,
            seconds: 1,
            out,
            extra: &[],
            warmup: 0,
            threads: 1,
        }
    }

    let empty_dir = dir.path().join("empty");
    fs::create_dir_all(&empty_dir).unwrap();
    let summary = run_client(&settings, &bed, &client_run(spec, &empty_dir)).unwrap();
    assert_eq!(summary["sent"], 100);
    assert_eq!(summary["ok"], 100);
    assert_eq!(summary["client_rc"], 0);

    let stale_dir = dir.path().join("stale");
    fs::create_dir_all(&stale_dir).unwrap();
    let stale_summary = stale_dir.join("summary.json");
    fs::write(
        &stale_summary,
        r#"{"sent":999,"ok":999,"failed":0,"tag":"stale"}"#,
    )
    .unwrap();
    let dying_client = dir.path().join("dying_client.sh");
    write_executable_script(&dying_client, "#!/bin/sh\nexit 7\n");
    settings.bed.load_bin = dying_client;
    let err = run_client(&settings, &bed, &client_run(spec, &stale_dir))
        .expect_err("must fail when the client exits without writing a summary");
    assert!(
        err.to_string()
            .contains("the client wrote no summary (rc 7)"),
        "{err:#}"
    );
    assert!(!stale_summary.exists(), "stale summary should be removed");

    let fresh_dir = dir.path().join("fresh");
    fs::create_dir_all(&fresh_dir).unwrap();
    fs::write(
        fresh_dir.join("summary.json"),
        r#"{"sent":999,"ok":999,"failed":0,"tag":"stale"}"#,
    )
    .unwrap();
    let fresh_client = dir.path().join("fresh_client.sh");
    write_executable_script(
        &fresh_client,
        "#!/bin/sh\nout=\"\"\nwhile [ $# -gt 0 ]; do\n  if [ \"$1\" = \"--out\" ]; then out=\"$2\"; shift 2; else shift; fi\ndone\nprintf '%s\\n' '{\"sent\":42,\"ok\":42,\"failed\":0,\"tag\":\"fresh\"}' > \"$out\"\n",
    );
    settings.bed.load_bin = fresh_client;
    let summary = run_client(&settings, &bed, &client_run(spec, &fresh_dir)).unwrap();
    assert_eq!(summary["sent"], 42);
    assert_eq!(summary["tag"], "fresh");
    assert_eq!(summary["client_rc"], 0);

    let blocked_dir = dir.path().join("blocked");
    let blocked_summary = blocked_dir.join("summary.json");
    fs::create_dir_all(&blocked_summary).unwrap();
    let marker = blocked_dir.join("ran");
    let marker_client = dir.path().join("marker_client.sh");
    write_executable_script(
        &marker_client,
        &format!("#!/bin/sh\ntouch \"{}\"\n", marker.display()),
    );
    settings.bed.load_bin = marker_client;
    let err = run_client(&settings, &bed, &client_run(spec, &blocked_dir))
        .expect_err("directory at summary.json cannot be removed by remove_file");
    let msg = format!("{err:#}");
    assert!(
        msg.contains(&blocked_summary.display().to_string()),
        "{msg}"
    );
    assert!(!marker.exists(), "client must not run when removal fails");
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
fn measure_warns_when_script_counts_lose_their_fields_during_load() {
    let spec = path_named("chat").unwrap();
    let dir = tempfile::tempdir().unwrap();
    let cdir = dir.path().join("cell");
    fs::create_dir_all(&cdir).unwrap();
    let summary = cdir.join("summary.json");
    let server = serve_with(
        move |key| match (key, summary.exists()) {
            ("DELETE /admin/script/all" | "POST /admin/script/all", _) => (200, "{}".to_string()),
            ("GET /metrics", _) => (200, String::new()),
            ("GET /admin/script/grpc:40", false) => {
                (200, r#"{"hits": 0, "misses": 0}"#.to_string())
            }
            ("GET /admin/script/grpc:40", true) => (200, "{}".to_string()),
            ("GET /admin/script/all", false) => (200, r#"{"queued": 259}"#.to_string()),
            ("GET /admin/script/all", true) => (200, r#"{"queued": 50}"#.to_string()),
            _ => (404, "unknown".to_string()),
        },
        false,
    );
    let (bed, settings) = fake_bed_and_settings(dir.path(), &server.url);
    let measured = measure_with(&settings, &bed, Some(spec), &cdir, |_| {}).unwrap();
    assert_eq!(measured.script, Some(script_counts(0, 0, 1, Some(50))));

    let mut rec = CellRecord::default();
    fill_record(&mut rec, true, &measured, "");
    let warns: Vec<&str> = rec
        .warnings
        .iter()
        .filter(|w| w.contains("script"))
        .map(String::as_str)
        .collect();
    assert_eq!(warns, ["1 script counters unreadable (misses unknown)"]);
}

#[cfg(target_os = "linux")]
#[test]
fn measure_flags_a_reset_worker_and_another_workers_miss_even_when_sums_do_not_drop() {
    let spec = path_named("chat").unwrap();
    let dir = tempfile::tempdir().unwrap();
    let cdir = dir.path().join("cell");
    fs::create_dir_all(&cdir).unwrap();
    let summary = cdir.join("summary.json");
    let server = serve_two_worker_reset_and_miss(move || if summary.exists() { 2 } else { 0 });
    let (bed, settings) = fake_bed_and_settings_with_workers(dir.path(), &server.url, 2);
    let measured = measure_with(&settings, &bed, Some(spec), &cdir, |_| {}).unwrap();
    assert_eq!(measured.script, Some(script_counts(48, 4, 1, Some(53))));

    let mut rec = CellRecord::default();
    fill_record(&mut rec, true, &measured, "");
    let warns: Vec<&str> = rec
        .warnings
        .iter()
        .filter(|w| w.contains("script"))
        .map(String::as_str)
        .collect();
    assert_eq!(
        warns,
        [
            "4 script misses (answers served by the engine simulator)",
            "1 script counters unreadable (misses unknown)",
        ]
    );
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
        json!({"sent": 10, "ok": 9, "failed": 1, "skipped": 0, "unfinished": 0}),
        json!({"sent": 10, "ok": 7, "failed": 2, "skipped": 0, "unfinished": 1}),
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

#[test]
fn mem_soak_record_warns_once_when_any_window_summary_counters_are_unreadable() {
    let snap = || Snapshot {
        status: BTreeMap::from([("VmRSS".to_string(), 1024), ("VmHWM".to_string(), 2048)]),
        ..Snapshot::default()
    };
    let rows = || {
        vec![
            SoakRow {
                after: "start".to_string(),
                snap: snap(),
            },
            SoakRow {
                after: "window 1".to_string(),
                snap: snap(),
            },
            SoakRow {
                after: "window 2".to_string(),
                snap: snap(),
            },
            SoakRow {
                after: "burst".to_string(),
                snap: snap(),
            },
            SoakRow {
                after: "10 s idle".to_string(),
                snap: snap(),
            },
        ]
    };
    let clean_script = ScriptCounts {
        hits: 30,
        misses: 0,
        unreadable: 0,
        queued_left: Some(0),
    };
    let spec = path_named("stream").unwrap();

    let measured = SoakMeasured {
        rows: rows(),
        summaries: vec![
            json!({"sent": 10, "ok": 10, "failed": 0, "skipped": 0, "unfinished": 0}),
            json!({"sent": 10, "ok": 10, "failed": 0, "skipped": 0}),
            json!({"sent": 10, "ok": 10, "failed": "0", "skipped": 0}),
        ],
        script: clean_script.clone(),
    };
    let record = soak_record("pr", spec, "r1", Path::new("/d"), measured, 2, 10).unwrap();
    assert_eq!(
        (record.sent, record.ok, record.failed, record.unfinished),
        (30, 30, 0, 0)
    );
    assert_eq!(
        record.warnings,
        ["client summary counters unreadable (failed, unfinished)"]
    );

    let missing_skipped = SoakMeasured {
        rows: rows(),
        summaries: vec![
            json!({"sent": 10, "ok": 10, "failed": 0, "skipped": 0, "unfinished": 0}),
            json!({"sent": 10, "ok": 10, "failed": 0, "unfinished": 0}),
            json!({"sent": 10, "ok": 10, "failed": 0, "skipped": 0, "unfinished": 0}),
        ],
        script: clean_script.clone(),
    };
    let record = soak_record("pr", spec, "r1", Path::new("/d"), missing_skipped, 2, 10).unwrap();
    assert_eq!(
        record.warnings,
        ["client summary counters unreadable (skipped)"]
    );

    let healthy = SoakMeasured {
        rows: rows(),
        summaries: vec![
            json!({"sent": 10, "ok": 10, "failed": 0, "skipped": 0, "unfinished": 0}),
            json!({"sent": 10, "ok": 10, "failed": 0, "skipped": 0, "unfinished": 0}),
            json!({"sent": 10, "ok": 10, "failed": 0, "skipped": 0, "unfinished": 0}),
        ],
        script: clean_script,
    };
    let record = soak_record("pr", spec, "r1", Path::new("/d"), healthy, 2, 10).unwrap();
    assert!(record.warnings.is_empty(), "{:?}", record.warnings);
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

#[cfg(target_os = "linux")]
#[test]
fn soak_windows_flags_a_reset_worker_and_another_workers_miss_even_when_sums_do_not_drop() {
    let spec = path_named("stream").unwrap();
    let dir = tempfile::tempdir().unwrap();
    let cdir = dir.path().join("soak");
    fs::create_dir_all(&cdir).unwrap();
    let w1 = cdir.join("window-1").join("summary.json");
    let burst = cdir.join("burst").join("summary.json");
    let server = serve_two_worker_reset_and_miss(move || {
        if burst.exists() {
            2
        } else if w1.exists() {
            1
        } else {
            0
        }
    });
    let (bed, settings) = fake_bed_and_settings_with_workers(dir.path(), &server.url, 2);
    let measured = soak_windows_with(&settings, &bed, spec, &cdir, 2, 2.0, |_| {}).unwrap();
    assert_eq!(measured.script, script_counts(48, 4, 1, Some(53)));

    let rec = soak_record("pr", spec, "r1", &cdir, measured, 2, settings.requests).unwrap();
    assert_eq!(
        rec.warnings,
        [
            "4 script misses (answers served by the engine simulator)",
            "1 script counters unreadable (misses unknown)",
        ]
    );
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

#[cfg(unix)]
#[test]
fn smoke_paths_fails_when_script_counts_lose_their_fields_during_load() {
    let dir = tempfile::tempdir().unwrap();
    let summary = dir.path().join("smoke").join("chat").join("summary.json");
    let server = serve_with(
        move |key| match (key, summary.exists()) {
            ("DELETE /admin/script/all" | "POST /admin/script/all", _) => (200, "{}".to_string()),
            ("GET /admin/script/grpc:40", false) => {
                (200, r#"{"hits": 5, "misses": 0}"#.to_string())
            }
            ("GET /admin/script/grpc:40", true) => (200, r#"{"hits": 9}"#.to_string()),
            ("GET /admin/script/all", false) => (200, r#"{"queued": 16}"#.to_string()),
            ("GET /admin/script/all", true) => (200, r#"{"queued": 12}"#.to_string()),
            _ => (404, "unknown".to_string()),
        },
        false,
    );
    let (bed, settings) = fake_bed_and_settings(dir.path(), &server.url);
    let spec = path_named("chat").unwrap().clone();
    let outcomes = smoke_paths_run(&settings, &bed, std::slice::from_ref(&spec)).unwrap();
    assert_eq!(outcomes.len(), 1);
    assert!(!outcomes[0].0);
    assert_eq!(outcomes[0].1, script_counts(0, 0, 1, Some(12)));

    fs::remove_file(dir.path().join("smoke").join("chat").join("summary.json")).unwrap();
    assert_eq!(
        smoke_paths(&settings, &bed, std::slice::from_ref(&spec)).unwrap(),
        1
    );
}

#[cfg(unix)]
#[test]
fn smoke_paths_fails_when_client_summary_counters_are_unreadable() {
    let spec = path_named("chat").unwrap().clone();
    let run_case = |summary_json: &str| -> (bool, ScriptCounts, Vec<String>, i32) {
        let dir = tempfile::tempdir().unwrap();
        let summary = dir.path().join("smoke").join("chat").join("summary.json");
        let server = serve_script_admin(
            move || if summary.exists() { 2 } else { 0 },
            Some((0, 0)),
            Some((2, 0)),
            Some((4, 0)),
            Some(12),
        );
        let (bed, mut settings) = fake_bed_and_settings(dir.path(), &server.url);
        let client = dir.path().join("smoke_client.sh");
        write_executable_script(
            &client,
            &format!(
                "#!/bin/sh\nout=\"\"\nwhile [ $# -gt 0 ]; do\n  if [ \"$1\" = \"--out\" ]; then out=\"$2\"; shift 2; else shift; fi\ndone\ncat > \"$out\" <<'EOF'\n{summary_json}\nEOF\n"
            ),
        );
        settings.bed.load_bin = client;
        let mut lines = Vec::new();
        let outcomes = smoke_paths_run_with(&settings, &bed, std::slice::from_ref(&spec), |line| {
            lines.push(line.to_string());
        })
        .unwrap();
        assert_eq!(outcomes.len(), 1);
        fs::remove_file(dir.path().join("smoke").join("chat").join("summary.json")).unwrap();
        let rc = smoke_paths(&settings, &bed, std::slice::from_ref(&spec)).unwrap();
        (outcomes[0].0, outcomes[0].1.clone(), lines, rc)
    };

    let (ok, counts, lines, rc) = run_case(
        r#"{"sent":4,"ok":4,"skipped":0,"unfinished":0,"statuses":{"200":4},"frames_per_request":1.0}"#,
    );
    assert!(!ok, "smoke path passed with missing failed counter");
    assert_eq!(counts, script_counts(4, 0, 0, Some(12)));
    assert_eq!(rc, 1);
    assert_eq!(
        lines,
        [
            r#"FAIL chat: sent 4, ok 4, failed 0, statuses {"200":4}, frames/req 1.0, script hits 4 misses 0 unreadable 0, client summary counters unreadable (failed)"#
        ]
    );

    let (ok, _counts, lines, rc) = run_case(
        r#"{"sent":4,"ok":4,"failed":0,"skipped":0,"statuses":{"200":4},"frames_per_request":1.0}"#,
    );
    assert!(!ok, "smoke path passed with missing unfinished counter");
    assert_eq!(rc, 1);
    assert_eq!(
        lines,
        [
            r#"FAIL chat: sent 4, ok 4, failed 0, statuses {"200":4}, frames/req 1.0, script hits 4 misses 0 unreadable 0, client summary counters unreadable (unfinished)"#
        ]
    );

    let (ok, counts, lines, rc) = run_case(
        r#"{"sent":4,"ok":4,"failed":0,"skipped":0,"unfinished":0,"statuses":{"200":4},"frames_per_request":1.0}"#,
    );
    assert!(ok, "healthy smoke path failed");
    assert_eq!(counts, script_counts(4, 0, 0, Some(12)));
    assert_eq!(rc, 0);
    assert_eq!(
        lines,
        [
            r#"ok   chat: sent 4, ok 4, failed 0, statuses {"200":4}, frames/req 1.0, script hits 4 misses 0 unreadable 0"#
        ]
    );
}

#[cfg(unix)]
#[test]
fn smoke_paths_fails_when_requests_are_unfinished_or_skipped() {
    let spec = path_named("chat").unwrap().clone();
    let run_case = |summary_json: &str| -> (bool, ScriptCounts, Vec<String>, i32) {
        let dir = tempfile::tempdir().unwrap();
        let summary = dir.path().join("smoke").join("chat").join("summary.json");
        let server = serve_script_admin(
            move || if summary.exists() { 2 } else { 0 },
            Some((2, 0)),
            Some((5, 0)),
            Some((9, 0)),
            Some(13),
        );
        let (bed, mut settings) = fake_bed_and_settings(dir.path(), &server.url);
        let client = dir.path().join("smoke_client.sh");
        write_executable_script(
            &client,
            &format!(
                "#!/bin/sh\nout=\"\"\nwhile [ $# -gt 0 ]; do\n  if [ \"$1\" = \"--out\" ]; then out=\"$2\"; shift 2; else shift; fi\ndone\ncat > \"$out\" <<'EOF'\n{summary_json}\nEOF\n"
            ),
        );
        settings.bed.load_bin = client;
        let mut lines = Vec::new();
        let outcomes = smoke_paths_run_with(&settings, &bed, std::slice::from_ref(&spec), |line| {
            lines.push(line.to_string());
        })
        .unwrap();
        assert_eq!(outcomes.len(), 1);
        fs::remove_file(dir.path().join("smoke").join("chat").join("summary.json")).unwrap();
        let rc = smoke_paths(&settings, &bed, std::slice::from_ref(&spec)).unwrap();
        (outcomes[0].0, outcomes[0].1.clone(), lines, rc)
    };

    let (ok, counts, lines, rc) = run_case(
        r#"{"sent":4,"ok":3,"failed":0,"skipped":0,"unfinished":1,"statuses":{"200":3},"frames_per_request":1.0}"#,
    );
    assert!(!ok, "smoke path passed with unfinished request");
    assert_eq!(counts, script_counts(7, 0, 0, Some(13)));
    assert_eq!(rc, 1);
    assert_eq!(
        lines,
        [
            r#"FAIL chat: sent 4, ok 3, failed 0, unfinished 1, statuses {"200":3}, frames/req 1.0, script hits 7 misses 0 unreadable 0"#
        ]
    );

    let (ok, counts, lines, rc) = run_case(
        r#"{"sent":5,"ok":5,"failed":0,"skipped":2,"unfinished":0,"statuses":{"200":5},"frames_per_request":1.0}"#,
    );
    assert!(!ok, "smoke path passed with skipped requests");
    assert_eq!(counts, script_counts(7, 0, 0, Some(13)));
    assert_eq!(rc, 1);
    assert_eq!(
        lines,
        [
            r#"FAIL chat: sent 5, ok 5, failed 0, skipped 2, statuses {"200":5}, frames/req 1.0, script hits 7 misses 0 unreadable 0"#
        ]
    );

    let (ok, counts, lines, rc) = run_case(
        r#"{"sent":11,"ok":11,"failed":0,"skipped":1,"unfinished":0,"statuses":{"200":11},"frames_per_request":1.0}"#,
    );
    assert!(!ok, "smoke path passed with one skipped request");
    assert_eq!(counts, script_counts(7, 0, 0, Some(13)));
    assert_eq!(rc, 1);
    assert_eq!(
        lines,
        [
            r#"FAIL chat: sent 11, ok 11, failed 0, skipped 1, statuses {"200":11}, frames/req 1.0, script hits 7 misses 0 unreadable 0"#
        ]
    );

    let (ok, counts, lines, rc) = run_case(
        r#"{"sent":9,"ok":6,"failed":0,"skipped":5,"unfinished":3,"statuses":{"200":6},"frames_per_request":1.0}"#,
    );
    assert!(
        !ok,
        "smoke path passed with unfinished and skipped requests"
    );
    assert_eq!(counts, script_counts(7, 0, 0, Some(13)));
    assert_eq!(rc, 1);
    assert_eq!(
        lines,
        [
            r#"FAIL chat: sent 9, ok 6, failed 0, unfinished 3, skipped 5, statuses {"200":6}, frames/req 1.0, script hits 7 misses 0 unreadable 0"#
        ]
    );

    let (ok, counts, lines, rc) = run_case(
        r#"{"sent":8,"ok":8,"failed":0,"skipped":0,"unfinished":0,"statuses":{"200":8},"frames_per_request":1.0}"#,
    );
    assert!(ok, "healthy smoke path failed");
    assert_eq!(counts, script_counts(7, 0, 0, Some(13)));
    assert_eq!(rc, 0);
    assert_eq!(
        lines,
        [
            r#"ok   chat: sent 8, ok 8, failed 0, statuses {"200":8}, frames/req 1.0, script hits 7 misses 0 unreadable 0"#
        ]
    );

    let (ok, counts, lines, rc) = run_case(
        r#"{"sent":6,"ok":6,"failed":0,"skipped":0,"unfinished":"1","statuses":{"200":6},"frames_per_request":1.0}"#,
    );
    assert!(!ok, "smoke path passed with unreadable unfinished counter");
    assert_eq!(counts, script_counts(7, 0, 0, Some(13)));
    assert_eq!(rc, 1);
    assert_eq!(
        lines,
        [
            r#"FAIL chat: sent 6, ok 6, failed 0, statuses {"200":6}, frames/req 1.0, script hits 7 misses 0 unreadable 0, client summary counters unreadable (unfinished)"#
        ]
    );
}

#[cfg(unix)]
#[test]
fn smoke_paths_fails_only_the_path_with_unfinished_requests() {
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
        Some((2, 0)),
        Some((5, 0)),
        Some((14, 0)),
        Some(11),
    );
    let (bed, mut settings) = fake_bed_and_settings(dir.path(), &server.url);
    let client = dir.path().join("smoke_two_paths_client.sh");
    write_executable_script(
        &client,
        "#!/bin/sh\nout=\"\"\nwhile [ $# -gt 0 ]; do\n  if [ \"$1\" = \"--out\" ]; then out=\"$2\"; shift 2; else shift; fi\ndone\ncase \"$out\" in\n  */chat/summary.json)\n    cat > \"$out\" <<'EOF'\n{\"sent\":4,\"ok\":3,\"failed\":0,\"skipped\":0,\"unfinished\":1,\"statuses\":{\"200\":3},\"frames_per_request\":1.0}\nEOF\n    ;;\n  *)\n    cat > \"$out\" <<'EOF'\n{\"sent\":7,\"ok\":7,\"failed\":0,\"skipped\":0,\"unfinished\":0,\"statuses\":{\"200\":7},\"frames_per_request\":2.0}\nEOF\n    ;;\nesac\n",
    );
    settings.bed.load_bin = client;
    let paths = [
        path_named("chat").unwrap().clone(),
        path_named("stream").unwrap().clone(),
    ];
    let mut lines = Vec::new();
    let outcomes = smoke_paths_run_with(&settings, &bed, &paths, |line| {
        lines.push(line.to_string());
    })
    .unwrap();
    assert_eq!(outcomes.len(), 2);
    assert!(!outcomes[0].0);
    assert_eq!(outcomes[0].1, script_counts(3, 0, 0, Some(120)));
    assert!(outcomes[1].0);
    assert_eq!(outcomes[1].1, script_counts(9, 0, 0, Some(11)));
    assert_eq!(
        lines,
        [
            r#"FAIL chat: sent 4, ok 3, failed 0, unfinished 1, statuses {"200":3}, frames/req 1.0, script hits 3 misses 0 unreadable 0"#,
            r#"ok   stream: sent 7, ok 7, failed 0, statuses {"200":7}, frames/req 2.0, script hits 9 misses 0 unreadable 0"#,
        ]
    );

    fs::remove_file(dir.path().join("smoke").join("chat").join("summary.json")).unwrap();
    fs::remove_file(dir.path().join("smoke").join("stream").join("summary.json")).unwrap();
    assert_eq!(smoke_paths(&settings, &bed, &paths).unwrap(), 1);
}

#[cfg(unix)]
#[test]
fn smoke_paths_fails_when_one_worker_resets_while_another_misses() {
    let dir = tempfile::tempdir().unwrap();
    let summary = dir.path().join("smoke").join("chat").join("summary.json");
    let server = serve_two_worker_reset_and_miss(move || if summary.exists() { 2 } else { 0 });
    let (bed, settings) = fake_bed_and_settings_with_workers(dir.path(), &server.url, 2);
    let spec = path_named("chat").unwrap().clone();
    let outcomes = smoke_paths_run(&settings, &bed, std::slice::from_ref(&spec)).unwrap();
    assert_eq!(outcomes.len(), 1);
    assert!(!outcomes[0].0);
    assert_eq!(outcomes[0].1, script_counts(48, 4, 1, Some(53)));

    fs::remove_file(dir.path().join("smoke").join("chat").join("summary.json")).unwrap();
    assert_eq!(
        smoke_paths(&settings, &bed, std::slice::from_ref(&spec)).unwrap(),
        1
    );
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
