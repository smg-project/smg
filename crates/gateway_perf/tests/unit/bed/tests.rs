use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

use super::*;
use crate::http::tests::serve;

// Outside 29700..=29999 (the bed default range) so a running bed cannot exhaust test ports.
const TEST_PORT_FIRST: u16 = 30000;
const TEST_PORT_LAST: u16 = 64000;

fn bind_test_port() -> (TcpListener, u16) {
    for port in TEST_PORT_FIRST..=TEST_PORT_LAST - 1000 {
        match TcpListener::bind(("127.0.0.1", port)) {
            Ok(holder) => return (holder, port),
            Err(err) if err.kind() == io::ErrorKind::AddrInUse => continue,
            Err(err) => panic!("binding test port 127.0.0.1:{port}: {err}"),
        }
    }
    panic!(
        "no free test port in {TEST_PORT_FIRST}-{}",
        TEST_PORT_LAST - 1000
    );
}

#[test]
fn port_block_is_free_and_laid_out_as_the_bed_expects() {
    assert_eq!(
        Ports::block(29800, 2, 0),
        (
            Ports {
                gateway: 29800,
                metrics: 29801,
                admin: 29809,
                mock_base: 29810,
                ..Ports::default()
            },
            vec![29800, 29801, 29809, 29810, 29811]
        )
    );
    let (holder, held) = bind_test_port();
    let ports = pick_ports(0, 4, 0, held, TEST_PORT_LAST).unwrap();
    let base = ports.gateway;
    assert_ne!(base, held);
    assert_eq!(
        ports,
        Ports {
            gateway: base,
            metrics: base + 1,
            admin: base + 9,
            mock_base: base + 10,
            ..Ports::default()
        }
    );
    let err = pick_ports(0, 4, 0, base, base + 5).unwrap_err().to_string();
    assert!(err.contains("no free port block"), "{err}");
    let err = pick_ports(held, 4, 0, held, TEST_PORT_LAST)
        .unwrap_err()
        .to_string();
    drop(holder);
    assert!(err.contains(&format!("port(s) [{held}")), "{err}");
}

#[test]
fn choose_ports_hands_the_scan_the_given_base_and_a_held_base_is_refused() {
    let (holder, held) = bind_test_port();
    let mut cfg = config();
    cfg.ports = None;
    cfg.port_base = held;
    let err = cfg.choose_ports().unwrap_err().to_string();
    drop(holder);
    assert!(err.contains(&format!("port(s) [{held}")), "{err}");
    assert_eq!(cfg.ports(), Ports::default());
}

#[test]
fn the_prefill_decode_block_adds_the_second_admin_the_prefill_engines_and_their_bootstrap_ports() {
    let (ports, all) = Ports::block(29800, 4, 1);
    assert_eq!(
        ports,
        Ports {
            gateway: 29800,
            metrics: 29801,
            admin: 29809,
            mock_base: 29810,
            prefill_admin: 29808,
            prefill_base: 29814,
            bootstrap_base: 29815,
        }
    );
    assert_eq!(
        all,
        vec![29800, 29801, 29808, 29809, 29810, 29811, 29812, 29813, 29814, 29815]
    );
    assert_eq!(block_span(4, 1), 16);
    assert_eq!(block_span(4, 0), 14);
    let (two, all) = Ports::block(29900, 2, 2);
    assert_eq!((two.prefill_base, two.bootstrap_base), (29912, 29914));
    assert_eq!(all.len(), 4 + 2 + 2 * 2);
    assert!(all.iter().all(|p| *p < 29900 + block_span(2, 2)));
    let (holder, held) = bind_test_port();
    let ports = pick_ports(0, 4, 1, held, TEST_PORT_LAST).unwrap();
    assert_ne!(ports.gateway, held);
    assert_eq!(ports.prefill_admin, ports.gateway + 8);
    assert_eq!(ports.bootstrap_base, ports.gateway + 15);
    assert!(pick_ports(0, 4, 1, ports.gateway, ports.gateway + 14).is_err());
    drop(holder);
}

struct FakeScript {
    calls: Arc<Mutex<Vec<String>>>,
    up_rc: i32,
}

impl BedScript for FakeScript {
    fn run(&self, action: &str, _env: &[(String, String)], log: &Path) -> io::Result<i32> {
        self.calls.lock().unwrap().push(action.to_string());
        if action == "up" {
            fs::write(log, "bed: the probe failed\n")?;
            return Ok(self.up_rc);
        }
        Ok(0)
    }
}

fn config() -> BedConfig {
    let mut cfg = BedConfig::new(Path::new("/bed.sh"), Path::new("/m"), Path::new("/l"), "/t");
    cfg.ports = Some(Ports {
        gateway: 1,
        metrics: 2,
        admin: 3,
        mock_base: 4,
        ..Ports::default()
    });
    cfg
}

#[test]
fn a_failed_bed_up_takes_the_partial_bed_down_and_a_running_bed_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let calls = Arc::new(Mutex::new(Vec::new()));
    let script = Box::new(FakeScript {
        calls: Arc::clone(&calls),
        up_rc: 1,
    });
    let run_dir = dir.path().join("bed");
    let mut bed = Bed::with_script(&config(), Path::new("/h"), &run_dir, true, script);
    let err = bed.up().unwrap_err().to_string();
    assert!(err.contains("bed up failed"), "{err}");
    assert!(err.contains("the probe failed"), "{err}");
    assert_eq!(calls.lock().unwrap().as_slice(), ["up", "down"]);
    calls.lock().unwrap().clear();
    let script = Box::new(FakeScript {
        calls: Arc::clone(&calls),
        up_rc: 0,
    });
    let mut bed = Bed::with_script(&config(), Path::new("/h"), &run_dir, true, script);
    let err = bed.up().unwrap_err().to_string();
    assert!(err.contains("bed.json"), "{err}");
    assert_eq!(calls.lock().unwrap().as_slice(), ["up", "down"]);
    calls.lock().unwrap().clear();
    fs::create_dir_all(run_dir.join("bed")).unwrap();
    fs::write(run_dir.join("bed").join("gateway.pid"), "1\n").unwrap();
    let err = bed.up().unwrap_err().to_string();
    assert!(err.contains("up already"), "{err}");
    assert!(calls.lock().unwrap().is_empty());
}

#[test]
fn the_environment_carries_the_ports_the_pinning_and_the_allocator_print() {
    let bed = Bed::new(&config(), Path::new("/h"), Path::new("/run"), true);
    let env: BTreeMap<String, String> = bed.env().into_iter().collect();
    assert_eq!(env["GW_PORT"], "1");
    assert_eq!(env["PROM_PORT"], "2");
    assert_eq!(env["ADMIN_PORT"], "3");
    assert_eq!(env["MOCK_BASE"], "4");
    assert_eq!(env["WORKERS"], "4");
    assert_eq!(env["FLEET"], "grpc");
    assert_eq!(env["SCOPE"], "0");
    assert_eq!(env["GW_ENV"], JEMALLOC_ENV);
    assert_eq!(env["GW_ARGS"], DEFAULT_GW_ARGS);
    assert!(!env.contains_key("ENGINE_ARGS"));
    for key in [
        "PREFILL_WORKERS",
        "PREFILL_BASE",
        "BOOTSTRAP_BASE",
        "PREFILL_ADMIN_PORT",
    ] {
        assert!(
            !env.contains_key(key),
            "{key} belongs to the prefill-decode fleet alone"
        );
    }
    let plain = Bed::new(&config(), Path::new("/h"), Path::new("/run"), false);
    let env: BTreeMap<String, String> = plain.env().into_iter().collect();
    assert_eq!(env["GW_ENV"], "");
}

#[test]
fn the_prefill_decode_fleet_hands_the_script_its_second_fleet_and_its_ports() {
    let mut cfg = config();
    cfg.fleet = Fleet::PrefillDecode;
    cfg.prefill_workers = 2;
    assert_eq!(cfg.prefill_engines(), 2);
    cfg.ports = Some(Ports::block(29950, cfg.workers, cfg.prefill_engines()).0);
    let bed = Bed::new(&cfg, Path::new("/h"), Path::new("/run"), true);
    let env: BTreeMap<String, String> = bed.env().into_iter().collect();
    assert_eq!(env["FLEET"], "prefill-decode");
    assert_eq!(env["WORKERS"], "4");
    assert_eq!(env["MOCK_BASE"], "29960");
    assert_eq!(env["ADMIN_PORT"], "29959");
    assert_eq!(env["PREFILL_WORKERS"], "2");
    assert_eq!(env["PREFILL_BASE"], "29964");
    assert_eq!(env["BOOTSTRAP_BASE"], "29966");
    assert_eq!(env["PREFILL_ADMIN_PORT"], "29958");
    assert_eq!(
        cfg.engines_text(),
        "2 prefill and 4 decode scripted mock engines on the prefill-decode path"
    );
    let grpc = config();
    assert_eq!(grpc.prefill_engines(), 0);
    assert_eq!(grpc.engines_text(), "4 scripted mock engines");
    assert_eq!(Fleet::Grpc.as_str(), "grpc");
}

#[test]
fn choose_ports_scans_for_a_block_that_holds_the_prefill_engines_too() {
    let mut cfg = config();
    cfg.fleet = Fleet::PrefillDecode;
    cfg.prefill_workers = 2;
    cfg.ports = None;
    cfg.choose_ports().unwrap();
    let ports = cfg.ports();
    assert!((29700..=29999).contains(&ports.gateway), "{ports:?}");
    assert_eq!(ports.prefill_admin, ports.gateway + 8);
    assert_eq!(ports.mock_base, ports.gateway + 10);
    assert_eq!(ports.prefill_base, ports.mock_base + cfg.workers);
    assert_eq!(
        ports.bootstrap_base,
        ports.prefill_base + cfg.prefill_engines()
    );
    let mut grpc = config();
    grpc.ports = None;
    grpc.choose_ports().unwrap();
    let ports = grpc.ports();
    assert_eq!(ports.mock_base, ports.gateway + 10);
    assert_eq!(
        (
            ports.prefill_admin,
            ports.prefill_base,
            ports.bootstrap_base
        ),
        (0, 0, 0)
    );
}

#[test]
fn the_http_fleet_keeps_the_regular_block_and_keys_its_engines_by_the_http_wire() {
    let mut cfg = config();
    cfg.fleet = Fleet::Http;
    assert_eq!(cfg.prefill_engines(), 0);
    assert_eq!(
        cfg.engines_text(),
        "4 scripted mock engines on the HTTP wire"
    );
    assert_eq!((Fleet::Http.as_str(), Fleet::Http.wire()), ("http", "http"));
    assert_eq!(Fleet::PrefillDecode.wire(), "grpc");
    let bed = Bed::new(&cfg, Path::new("/h"), Path::new("/run"), true);
    let env: BTreeMap<String, String> = bed.env().into_iter().collect();
    assert_eq!(env["FLEET"], "http");
    assert_eq!(env["MOCK_BASE"], "4");
    assert!(!env.contains_key("PREFILL_WORKERS"));
}

#[test]
fn bed_json_reads_with_and_without_the_prefill_fleet() {
    let grpc: BedInfo = serde_json::from_str(
        r#"{"gateway_pid": 7, "mock_pid": 8, "gateway_url": "http://127.0.0.1:1", "metrics_url": "m", "admin_url": "a", "workers": 4}"#,
    )
    .unwrap();
    assert_eq!((grpc.prefill_pid, grpc.prefill_workers), (0, 0));
    assert!(grpc.fleet.is_empty() && grpc.prefill_admin_url.is_empty());
    let pd: BedInfo = serde_json::from_str(
        r#"{"gateway_pid": 7, "mock_pid": 8, "gateway_url": "http://127.0.0.1:1", "metrics_url": "m", "admin_url": "a", "workers": 4,
                "fleet": "prefill-decode", "prefill_pid": 9, "prefill_workers": 1, "prefill_admin_url": "p"}"#,
    )
    .unwrap();
    assert_eq!(pd.fleet, "prefill-decode");
    assert_eq!((pd.prefill_pid, pd.prefill_workers), (9, 1));
    assert_eq!(pd.prefill_admin_url, "p");
}

fn script_read(workers: &[Option<(u64, u64)>], queue: QueueRead) -> ScriptRead {
    ScriptRead {
        workers: workers
            .iter()
            .map(|entry| entry.map(|(hits, misses)| WorkerScriptCounts { hits, misses }))
            .collect(),
        queue,
    }
}

#[test]
fn script_counts_report_the_reads_that_failed_instead_of_zero_misses() {
    let answers = BTreeMap::from([
        (
            "GET /admin/script/grpc:40".to_string(),
            (200, r#"{"hits": 5, "misses": 1}"#.to_string()),
        ),
        (
            "GET /admin/script/all".to_string(),
            (200, r#"{"queued": 3}"#.to_string()),
        ),
    ]);
    let server = serve(answers, false);
    assert_eq!(
        script_counts_at(&server.url, 2, 40, "grpc"),
        script_read(&[Some((5, 1)), None], QueueRead::Readable(Some(3)))
    );
    assert_eq!(
        script_counts_at(&server.url, 2, 40, "http"),
        script_read(&[None, None], QueueRead::Readable(Some(3)))
    );
    let http_answers = BTreeMap::from([
        (
            "GET /admin/script/http:40".to_string(),
            (200, r#"{"hits": 7, "misses": 0}"#.to_string()),
        ),
        (
            "GET /admin/script/all".to_string(),
            (200, r#"{"queued": 0}"#.to_string()),
        ),
    ]);
    let http_server = serve(http_answers, false);
    assert_eq!(
        script_counts_at(&http_server.url, 1, 40, "http"),
        script_read(&[Some((7, 0))], QueueRead::Readable(Some(0)))
    );
    let empty = serve(BTreeMap::new(), false);
    assert_eq!(
        script_counts_at(&empty.url, 2, 40, "grpc"),
        script_read(&[None, None], QueueRead::Unreadable)
    );
    let down_bed = Bed::new(&config(), Path::new("/h"), Path::new("/run"), false);
    assert_eq!(
        down_bed.script_counts(),
        script_read(&[None, None, None, None], QueueRead::Unreadable)
    );
}

#[test]
fn script_counts_require_both_hits_and_misses_as_unsigned_integers() {
    use crate::http::tests::serve_with;

    let other_body = Arc::new(Mutex::new(String::new()));
    let other_body_in = Arc::clone(&other_body);
    let server = serve_with(
        move |key| match key {
            "GET /admin/script/grpc:40" => (200, r#"{"hits": 11, "misses": 3}"#.to_string()),
            "GET /admin/script/grpc:41" => (200, other_body_in.lock().unwrap().clone()),
            "GET /admin/script/all" => (200, r#"{"queued": 9}"#.to_string()),
            _ => (404, "unknown".to_string()),
        },
        false,
    );

    let malformed = [
        ("empty object", "{}"),
        ("only hits", r#"{"hits": 7}"#),
        ("only misses", r#"{"misses": 4}"#),
        ("string hits", r#"{"hits": "3", "misses": 2}"#),
        ("negative misses", r#"{"hits": 7, "misses": -1}"#),
        ("fractional hits", r#"{"hits": 1.5, "misses": 2}"#),
        ("null misses", r#"{"hits": 7, "misses": null}"#),
        ("json array", "[1, 2]"),
    ];
    for (label, body) in malformed {
        *other_body.lock().unwrap() = body.to_string();
        assert_eq!(
            script_counts_at(&server.url, 2, 40, "grpc"),
            script_read(&[Some((11, 3)), None], QueueRead::Readable(Some(9))),
            "case {label} ({body})"
        );
    }

    *other_body.lock().unwrap() = r#"{"hits": 17, "misses": 5}"#.to_string();
    assert_eq!(
        script_counts_at(&server.url, 2, 40, "grpc"),
        script_read(
            &[Some((11, 3)), Some((17, 5))],
            QueueRead::Readable(Some(9))
        ),
        "both workers healthy"
    );
}

#[test]
fn script_counts_keep_workers_in_port_order_with_distinct_counts() {
    let answers = BTreeMap::from([
        (
            "GET /admin/script/grpc:40".to_string(),
            (200, r#"{"hits": 13, "misses": 2}"#.to_string()),
        ),
        (
            "GET /admin/script/grpc:41".to_string(),
            (200, r#"{"hits": 29, "misses": 5}"#.to_string()),
        ),
        (
            "GET /admin/script/all".to_string(),
            (200, r#"{"queued": 41}"#.to_string()),
        ),
    ]);
    let server = serve(answers, false);
    assert_eq!(
        script_counts_at(&server.url, 2, 40, "grpc"),
        script_read(
            &[Some((13, 2)), Some((29, 5))],
            QueueRead::Readable(Some(41))
        )
    );
    assert_eq!(
        *server.seen.lock().unwrap(),
        vec![
            "GET /admin/script/grpc:40",
            "GET /admin/script/grpc:41",
            "GET /admin/script/all",
        ]
    );
}

#[test]
fn script_delta_judges_each_worker_on_its_own() {
    use QueueRead::{Readable as Q, Unreadable as QErr};

    type Row<'a> = (
        &'a str,
        &'a [Option<(u64, u64)>],
        QueueRead,
        &'a [Option<(u64, u64)>],
        QueueRead,
        (u64, u64, u64, Option<u64>),
    );
    let cases: &[Row<'_>] = &[
        (
            "healthy two workers",
            &[Some((11, 2)), Some((53, 7))],
            Q(Some(257)),
            &[Some((29, 5)), Some((89, 13))],
            Q(Some(41)),
            (54, 9, 0, Some(41)),
        ),
        (
            "worker 0 idle between the reads",
            &[Some((11, 2)), Some((17, 3))],
            Q(Some(191)),
            &[Some((11, 2)), Some((61, 13))],
            Q(Some(37)),
            (44, 10, 0, Some(37)),
        ),
        (
            "worker 0 unreadable at first read only",
            &[None, Some((17, 3))],
            Q(Some(191)),
            &[Some((23, 5)), Some((61, 11))],
            Q(Some(37)),
            (44, 8, 1, Some(37)),
        ),
        (
            "worker 0 unreadable at second read only",
            &[Some((23, 5)), Some((17, 3))],
            Q(Some(191)),
            &[None, Some((61, 11))],
            Q(Some(37)),
            (44, 8, 1, Some(37)),
        ),
        (
            "worker 0 unreadable at both reads",
            &[None, Some((17, 3))],
            Q(Some(191)),
            &[None, Some((61, 11))],
            Q(Some(37)),
            (44, 8, 2, Some(37)),
        ),
        (
            "worker 0 misses down while worker 1 misses up",
            &[Some((11, 7)), Some((19, 2))],
            Q(Some(257)),
            &[Some((43, 3)), Some((67, 6))],
            Q(Some(53)),
            (48, 4, 1, Some(53)),
        ),
        (
            "worker 0 hits down while its misses go up",
            &[Some((31, 2)), Some((13, 5))],
            Q(Some(211)),
            &[Some((17, 9)), Some((59, 11))],
            Q(Some(47)),
            (46, 6, 1, Some(47)),
        ),
        (
            "shared queue failing at first read only",
            &[Some((11, 2)), Some((23, 5))],
            QErr,
            &[Some((37, 6)), Some((71, 13))],
            Q(Some(43)),
            (74, 12, 1, Some(43)),
        ),
        (
            "shared queue failing at second read only",
            &[Some((11, 2)), Some((23, 5))],
            Q(Some(197)),
            &[Some((37, 6)), Some((71, 13))],
            QErr,
            (74, 12, 1, None),
        ),
        (
            "shared queue failing at both reads",
            &[Some((11, 2)), Some((23, 5))],
            QErr,
            &[Some((37, 6)), Some((71, 13))],
            QErr,
            (74, 12, 2, None),
        ),
        (
            "shared queue readable without queued field",
            &[Some((11, 2)), Some((23, 5))],
            Q(None),
            &[Some((37, 6)), Some((71, 13))],
            Q(None),
            (74, 12, 0, None),
        ),
        (
            "everything failing",
            &[None, None],
            QErr,
            &[None, None],
            QErr,
            (0, 0, 6, None),
        ),
        (
            "three workers: healthy, unreadable before, and reset",
            &[Some((11, 2)), None, Some((41, 7))],
            Q(Some(311)),
            &[Some((29, 5)), Some((53, 13)), Some((19, 17))],
            Q(Some(61)),
            (18, 3, 2, Some(61)),
        ),
        (
            "worker count mismatch between reads",
            &[Some((11, 2))],
            Q(Some(191)),
            &[Some((29, 5)), Some((53, 7))],
            Q(Some(37)),
            (18, 3, 1, Some(37)),
        ),
    ];
    for &(label, w0, q0, w1, q1, (hits, misses, unreadable, queued_left)) in cases {
        assert_eq!(
            script_delta(&script_read(w0, q0), &script_read(w1, q1)),
            ScriptCounts {
                hits,
                misses,
                unreadable,
                queued_left,
            },
            "case: {label}"
        );
    }
}

#[test]
fn script_delta_over_http_drops_a_worker_unreadable_at_one_read() {
    use std::sync::atomic::{AtomicU8, Ordering};

    use crate::http::tests::serve_with;

    let phase = Arc::new(AtomicU8::new(0));
    let phase_in = Arc::clone(&phase);
    let server = serve_with(
        move |key| match (key, phase_in.load(Ordering::SeqCst)) {
            ("GET /admin/script/grpc:40", 0) => (200, r#"{"misses": 3}"#.to_string()),
            ("GET /admin/script/grpc:40", _) => (200, r#"{"hits": 10, "misses": 3}"#.to_string()),
            ("GET /admin/script/all", 0) => (200, r#"{"queued": 40}"#.to_string()),
            ("GET /admin/script/all", _) => (200, r#"{"queued": 27}"#.to_string()),
            _ => (404, "unknown".to_string()),
        },
        false,
    );
    let before = script_counts_at(&server.url, 1, 40, "grpc");
    phase.store(1, Ordering::SeqCst);
    let after = script_counts_at(&server.url, 1, 40, "grpc");
    assert_eq!(
        script_delta(&before, &after),
        ScriptCounts {
            hits: 0,
            misses: 0,
            unreadable: 1,
            queued_left: Some(27),
        },
        "unreadable before read must not leak second read's counts"
    );
}

#[test]
fn script_delta_over_http_flags_a_worker_reset_hidden_in_the_sum() {
    use std::sync::atomic::{AtomicU8, Ordering};

    use crate::http::tests::serve_with;

    let phase = Arc::new(AtomicU8::new(0));
    let phase_in = Arc::clone(&phase);
    let server = serve_with(
        move |key| match (key, phase_in.load(Ordering::SeqCst)) {
            ("GET /admin/script/grpc:40", 0) => (200, r#"{"hits": 11, "misses": 1}"#.to_string()),
            ("GET /admin/script/grpc:41", 0) => (200, r#"{"hits": 19, "misses": 0}"#.to_string()),
            ("GET /admin/script/grpc:40", _) => (200, r#"{"hits": 31, "misses": 0}"#.to_string()),
            ("GET /admin/script/grpc:41", _) => (200, r#"{"hits": 47, "misses": 1}"#.to_string()),
            ("GET /admin/script/all", 0) => (200, r#"{"queued": 80}"#.to_string()),
            ("GET /admin/script/all", _) => (200, r#"{"queued": 33}"#.to_string()),
            _ => (404, "unknown".to_string()),
        },
        false,
    );
    let before = script_counts_at(&server.url, 2, 40, "grpc");
    phase.store(1, Ordering::SeqCst);
    let after = script_counts_at(&server.url, 2, 40, "grpc");
    assert_eq!(
        script_delta(&before, &after),
        ScriptCounts {
            hits: 28,
            misses: 1,
            unreadable: 1,
            queued_left: Some(33),
        },
        "one worker's reset must not cancel another worker's miss"
    );
}

#[test]
fn enqueue_bodies_are_bounded_by_count_and_by_bytes() {
    let small = serde_json::json!({"output_text": "a"});
    assert!(enqueue_plan(&small, 0).is_empty());
    assert_eq!(enqueue_plan(&small, 1), [1]);
    assert_eq!(enqueue_plan(&small, ENQUEUE_CHUNK), [ENQUEUE_CHUNK]);
    assert_eq!(enqueue_plan(&small, ENQUEUE_CHUNK + 1), [ENQUEUE_CHUNK, 1]);
    assert_eq!(enqueue_plan(&small, 1200), [500, 500, 200]);

    let long = serde_json::json!({"output_text": "w".repeat(12_000)});
    let long_size = long.to_string().len() + 1;
    let per_body = ENQUEUE_BYTES / long_size;
    assert!(per_body > 1 && per_body < ENQUEUE_CHUNK);
    assert_eq!(enqueue_plan(&long, per_body), [per_body]);
    assert_eq!(enqueue_plan(&long, per_body + 1), [per_body, 1]);
    let plan = enqueue_plan(&long, 300);
    assert!(plan.len() > 1, "{} body(ies)", plan.len());
    assert_eq!(plan.iter().sum::<usize>(), 300);
    for &n in &plan {
        assert!(n <= ENQUEUE_CHUNK, "{n} answers in one body");
        let bytes = n * long_size;
        assert!(bytes <= ENQUEUE_BYTES, "{bytes} bytes in one body");
    }

    let huge = serde_json::json!({"output_text": "w".repeat(3_000_000)});
    assert!(enqueue_plan(&huge, 0).is_empty());
    assert_eq!(enqueue_plan(&huge, 1), [1]);
    assert_eq!(enqueue_plan(&huge, 3), [1, 1, 1]);

    let gen_long = crate::paths::answer(
        crate::paths::path_named("generate_stream_spaced_long").unwrap(),
        "http",
    );
    let gen_size = gen_long.to_string().len() + 1;
    let gen_plan = enqueue_plan(&gen_long, 10_258);
    assert!(gen_plan.len() > 1);
    assert_eq!(gen_plan.iter().sum::<usize>(), 10_258);
    for &n in &gen_plan {
        assert!(n <= ENQUEUE_CHUNK);
        assert!(n * gen_size <= ENQUEUE_BYTES);
    }

    let routes = BTreeMap::from([
        (
            "DELETE /admin/script/all".to_string(),
            (200, "{}".to_string()),
        ),
        (
            "POST /admin/script/all".to_string(),
            (200, "{}".to_string()),
        ),
    ]);
    let empty_server = serve(routes.clone(), false);
    enqueue_at(&empty_server.url, &small, 0).unwrap();
    assert_eq!(
        *empty_server.seen.lock().unwrap(),
        vec!["DELETE /admin/script/all"]
    );

    let batch_server = serve(routes.clone(), false);
    enqueue_at(&batch_server.url, &small, 1200).unwrap();
    assert_eq!(
        *batch_server.seen.lock().unwrap(),
        vec![
            "DELETE /admin/script/all",
            "POST /admin/script/all",
            "POST /admin/script/all",
            "POST /admin/script/all",
        ]
    );
    let bodies = batch_server.bodies.lock().unwrap();
    assert_eq!(bodies.len(), 4);
    assert!(bodies[0].is_empty(), "DELETE body: {:?}", bodies[0]);
    for (body, expected_len) in bodies[1..].iter().zip([500, 500, 200]) {
        let items: Vec<Value> = serde_json::from_str(body).unwrap();
        assert_eq!(items.len(), expected_len);
        assert!(items.iter().all(|v| v == &small));
    }

    let byte_server = serve(routes, false);
    enqueue_at(&byte_server.url, &long, per_body + 1).unwrap();
    assert_eq!(
        *byte_server.seen.lock().unwrap(),
        vec![
            "DELETE /admin/script/all",
            "POST /admin/script/all",
            "POST /admin/script/all",
        ]
    );
    let byte_bodies = byte_server.bodies.lock().unwrap();
    assert_eq!(byte_bodies.len(), 3);
    assert!(
        byte_bodies[0].is_empty(),
        "DELETE body: {:?}",
        byte_bodies[0]
    );
    for (body, expected_len) in byte_bodies[1..].iter().zip([per_body, 1]) {
        let items: Vec<Value> = serde_json::from_str(body).unwrap();
        assert_eq!(items.len(), expected_len);
        assert!(items.iter().all(|v| v == &long));
    }
}
