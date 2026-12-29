use std::{
    net::{IpAddr, Ipv4Addr},
    num::NonZeroU32,
};

use http::HeaderMap;
use serde_json::json;
use smg_grand_central::document::{AppliedSpec, PolicySpec};
use smg_worker::test_support::ready_worker;

use super::*;
use crate::{
    config::types::{ManualAssignmentMode, PolicyConfig, RouterConfig, RoutingKeyOverrideConfig},
    observability::metrics::test_support::{
        fault_kinds, session_keys, shadow_kinds, shadowing_spec,
    },
    policies::PolicyRegistry,
    routers::common::{
        placement::{
            select_single,
            tests::{engine_on, MODEL},
            PlacementInputs, Stated,
        },
        snapshot::{RoutingPool, WorkerRegistry},
    },
    server::http_client,
};

async fn scraped_around(
    engine: Option<&'static InProcess>,
    steps: &mut [&mut dyn FnMut()],
) -> Vec<String> {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let _guard = metrics::set_default_local_recorder(&recorder);
    let (handle, host) = (recorder.handle(), "127.0.0.1".to_string());
    let (addr, _server) =
        start_metrics_server(handle, host, 0, engine, ConnectionTimeouts::disabled())
            .await
            .unwrap();
    let url = format!("http://{addr}/metrics");
    let mut scrapes = Vec::new();
    let mut steps = steps.iter_mut();
    loop {
        let scrape = http_client().get(&url).send().await.unwrap();
        assert!(scrape.status().is_success(), "the endpoint answers");
        scrapes.push(scrape.text().await.unwrap());
        match steps.next() {
            Some(step) => step(),
            None => return scrapes,
        }
    }
}

async fn scraped(engine: Option<&'static InProcess>) -> String {
    scraped_around(engine, &mut []).await.remove(0)
}

#[tokio::test]
async fn a_scrape_publishes_the_shadow_counts_of_the_engine_it_was_started_with() {
    let engine = |spec| -> &'static InProcess { Box::leak(Box::new(InProcess::new(spec))) };
    let shadowing = scraped(Some(engine(shadowing_spec()))).await;
    assert_eq!(shadow_kinds(&shadowing), [Some(0); 4], "{shadowing}");

    let preset = PolicySpec::preset("round_robin").expect("a stock preset");
    let plain = AppliedSpec::validate(&preset).expect("a valid policy document");
    for unshadowed in [None, Some(engine(plain))] {
        let scrape = scraped(unshadowed).await;
        assert!(
            !scrape.contains("smg_policy_compare_decisions_total"),
            "{scrape}"
        );
    }
}

#[tokio::test]
async fn a_scrape_publishes_the_fault_counts_of_the_engine_it_was_started_with() {
    let preset = PolicySpec::preset("round_robin").expect("a stock preset");
    let plain = AppliedSpec::validate(&preset).expect("a valid policy document");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(plain)));
    let started = scraped(Some(engine)).await;
    assert_eq!(fault_kinds(&started), [Some(0); 3], "{started}");

    let classic = scraped(None).await;
    assert!(!classic.contains("smg_policy_faults_total"), "{classic}");
}

#[tokio::test]
async fn a_scrape_shows_the_spec_of_the_engine_it_was_started_with() {
    let numbered = |number: u64| {
        let mut preset = PolicySpec::preset("round_robin").expect("a stock preset");
        preset.generation = number;
        AppliedSpec::validate(&preset).expect("a valid policy document")
    };
    let started = |number: u64| -> &'static InProcess {
        Box::leak(Box::new(InProcess::new(numbered(number))))
    };
    let rows = |number: u64, applied: u64, rejected: u64| {
        [
            format!("smg_policy_spec_generation {number}\n"),
            format!("smg_policy_spec_apply_total{{result=\"applied\"}} {applied}\n"),
            format!("smg_policy_spec_apply_total{{result=\"rejected\"}} {rejected}\n"),
        ]
    };

    let engine = started(4);
    let mut put = || {
        let put = engine.apply(numbered(9));
        put.expect("a number above the standing one");
    };
    let mut refuse = || {
        let refused = engine.apply(numbered(9));
        refused.expect_err("the standing number again");
    };
    let scrapes = scraped_around(Some(engine), &mut [&mut put, &mut refuse]).await;
    let shown = [rows(4, 1, 0), rows(9, 2, 0), rows(9, 2, 1)];
    for (scrape, rows) in scrapes.iter().zip(shown) {
        for row in &rows {
            assert!(scrape.contains(row.as_str()), "{row}: {scrape}");
        }
        for family in ["smg_policy_spec_generation", "smg_policy_spec_apply_total"] {
            let heads = scrape.matches(&format!("# TYPE {family} ")).count();
            assert_eq!(heads, 1, "{family}: {scrape}");
        }
    }

    let unnumbered = scraped(Some(started(0))).await;
    for row in &rows(0, 1, 0) {
        assert!(unnumbered.contains(row.as_str()), "{row}: {unnumbered}");
    }

    let classic = scraped(None).await;
    assert!(!classic.contains("smg_policy_spec_"), "{classic}");
}

#[tokio::test]
async fn a_scrape_shows_the_count_of_gateways_stated_to_the_engine() {
    let preset = PolicySpec::preset("round_robin").expect("a stock preset");
    let plain = AppliedSpec::validate(&preset).expect("a valid policy document");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(plain)));
    let mut state = || engine.set_hosts(NonZeroU32::new(3).expect("a count"));
    let scrapes = scraped_around(Some(engine), &mut [&mut state]).await;
    assert!(
        scrapes[0].contains("smg_policy_hosts 0\n"),
        "{}",
        scrapes[0]
    );
    assert!(
        scrapes[1].contains("smg_policy_hosts 3\n"),
        "{}",
        scrapes[1]
    );

    let classic = scraped(None).await;
    assert!(!classic.contains("smg_policy_hosts"), "{classic}");
}

#[tokio::test]
async fn a_scrape_shows_the_size_of_the_session_table_of_the_engine_it_was_started_with() {
    let settings = PolicyConfig::Manual {
        eviction_interval_secs: 60,
        max_idle_secs: 14_400,
        assignment_mode: ManualAssignmentMode::Random,
    };
    let policies = PolicyRegistry::for_engine(settings, RoutingKeyOverrideConfig::default());
    let spec = |name| {
        let preset = PolicySpec::preset(name).expect("a stock preset");
        AppliedSpec::validate(&preset).expect("a valid policy document")
    };
    engine_on(&policies, spec("manual"));
    let ruled = policies.engine().expect("the engine the registry holds");
    let registry = WorkerRegistry::new();
    let worker = ready_worker("http://h:1", MODEL);
    registry.register(worker).expect("the worker registers");
    // Keep each placement alive until after the final scrape.
    let place = |key: &str| {
        let mut headers = HeaderMap::new();
        headers.insert("x-smg-routing-key", key.parse().unwrap());
        let inputs = PlacementInputs {
            headers: Some(&headers),
            ..Default::default()
        };
        let (pool, nothing) = (RoutingPool::HttpRegular, Stated::nothing);
        let one = select_single(&registry, &policies, MODEL, pool, None, inputs, nothing);
        one.expect("the engine places the request")
    };
    let mut placed = Vec::from(["session-1", "session-2", "session-3"].map(&place));
    let held = ruled.spec().engine().sessions().len();
    let mut fourth = || placed.push(place("session-4"));
    let scrapes = scraped_around(Some(ruled), &mut [&mut fourth]).await;
    let shown: Vec<_> = scrapes.iter().map(|scrape| session_keys(scrape)).collect();
    assert_eq!(shown, [Some(3), Some(4)], "{scrapes:?}");
    assert_eq!(held, 3, "the table's own count ahead of the first scrape");
    assert_eq!(policies.classic_made_or_asked(), 0, "no classic policy");
    drop(placed);

    let unruled: &'static InProcess = Box::leak(Box::new(InProcess::new(spec("round_robin"))));
    let scrape = scraped(Some(unruled)).await;
    assert_eq!(session_keys(&scrape), Some(0), "{scrape}");

    let classic = scraped(None).await;
    assert_eq!(session_keys(&classic), None, "{classic}");
}

const ADMISSION_FAMILIES: [(&str, &str); 6] = [
    ("smg_policy_admission_requests_total", "counter"),
    ("smg_policy_admission_tickets_total", "counter"),
    ("smg_policy_admission_held", "gauge"),
    ("smg_policy_admission_wait_seconds", "histogram"),
    ("smg_policy_admission_load_limit_use_ratio", "gauge"),
    ("smg_policy_admission_load_limit_workers", "gauge"),
];

/// With admission enabled, the engine appends its series after the recorder output.
/// The gateway recorder must omit them to avoid duplicate `# TYPE` lines.
#[tokio::test]
async fn a_scrape_shows_the_admission_series_of_the_engine_it_was_started_with() {
    let config = RouterConfig::default();
    let mut document = PolicySpec::preset("round_robin").expect("a stock preset");
    let admission = json!({
        "load_limits": { "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    });
    let admission = serde_json::from_value(admission).expect("an admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let spec = config.hosted_policy(&document, &config.stage_table(None));
    let policies = PolicyRegistry::for_engine(
        PolicyConfig::RoundRobin,
        RoutingKeyOverrideConfig::default(),
    );
    engine_on(&policies, spec.expect("a spec this gateway takes"));
    let admitting = policies.engine().expect("the engine the registry holds");
    let registry = WorkerRegistry::new();
    let worker = ready_worker("http://h:1", MODEL);
    registry.register(worker).expect("the worker registers");
    // No load limit appears until a model is requested. Hold the bulk placement through the scrape.
    let mut placed = Vec::new();
    let mut bulk = || {
        let (pool, inputs) = (RoutingPool::HttpRegular, PlacementInputs::default());
        let stated = || Stated::nothing().of_caller(0, -100);
        let one = select_single(&registry, &policies, MODEL, pool, None, inputs, stated);
        placed.push(one.expect("the engine places the request"));
    };
    let scrapes = scraped_around(Some(admitting), &mut [&mut bulk]).await;
    let passed = |count: u8| {
        format!(
            "smg_policy_admission_requests_total{{admission=\"batch\",band=\"-100\",result=\"passed\"}} {count}\n"
        )
    };
    let [first, second] = &scrapes[..] else {
        panic!("two scrapes: {scrapes:?}");
    };
    assert!(first.contains(&passed(0)), "{first}");
    assert!(
        !first.contains("smg_policy_admission_load_limit_"),
        "{first}"
    );
    assert!(second.contains(&passed(1)), "{second}");
    let workers = format!(
        "smg_policy_admission_load_limit_workers{{admission=\"batch\",model=\"{MODEL}\",role=\"single\",load_limit=\"0\"}} 1\n"
    );
    assert!(second.contains(&workers), "{second}");
    for (family, kind) in ADMISSION_FAMILIES {
        let heads = second.matches(&format!("# TYPE {family} ")).count();
        assert_eq!(heads, 1, "{family}: {second}");
        let head = format!("# TYPE {family} {kind}\n");
        assert!(second.contains(&head), "{family}: {second}");
    }
    drop(placed);

    let preset = PolicySpec::preset("round_robin").expect("a stock preset");
    let plain = AppliedSpec::validate(&preset).expect("a valid policy document");
    let plain: &'static InProcess = Box::leak(Box::new(InProcess::new(plain)));
    for unadmitting in [Some(plain), None] {
        let scrape = scraped(unadmitting).await;
        assert!(!scrape.contains("smg_policy_admission_"), "{scrape}");
    }
}

#[tokio::test]
async fn ipv6_host_binds_ipv6_with_or_without_brackets() {
    if std::net::TcpListener::bind("[::1]:0").is_err() {
        return;
    }
    let handle = metrics_exporter_prometheus::PrometheusBuilder::new()
        .build_recorder()
        .handle();
    for host in ["[::1]", "::1"] {
        let (addr, _server) = start_metrics_server(
            handle.clone(),
            host.to_string(),
            0,
            None,
            ConnectionTimeouts::disabled(),
        )
        .await
        .unwrap();
        assert!(addr.ip().is_ipv6(), "host {host} bound {addr}");
        let resp = http_client()
            .get(format!("http://{addr}/metrics"))
            .send()
            .await
            .unwrap();
        assert!(resp.status().is_success(), "host {host}");
    }
}

#[tokio::test]
async fn unparsable_host_is_an_error_not_an_ipv4_fallback() {
    let handle = metrics_exporter_prometheus::PrometheusBuilder::new()
        .build_recorder()
        .handle();
    let err = start_metrics_server(
        handle,
        "metrics-host".to_string(),
        0,
        None,
        ConnectionTimeouts::disabled(),
    )
    .await
    .unwrap_err();
    assert!(
        err.contains("invalid bind host 'metrics-host'"),
        "got: {err}"
    );
}

#[tokio::test]
async fn bind_metrics_listener_error_includes_addr() {
    let pre = tokio::net::TcpListener::bind(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
        .await
        .unwrap();
    let busy = pre.local_addr().unwrap();
    let err = bind_metrics_listener(busy).await.unwrap_err();
    assert!(err.contains(&busy.to_string()), "got: {err}");
    assert!(err.contains("failed to bind metrics server"), "got: {err}");
}

#[tokio::test]
async fn issue_9777_drain_receipt_scrapes_belong_to_the_issuing_gateway() {
    use smg_worker::jobs::queue::testing::QueueTest;

    use crate::app_context::testing::create_test_app_context;

    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let first = create_test_app_context();
    let second = create_test_app_context();
    let start = |store| {
        start_metrics_server_with_receipts(
            recorder.handle(),
            "127.0.0.1".into(),
            0,
            None,
            ConnectionTimeouts::disabled(),
            Some(store),
        )
    };
    let (a, _a) = start(first.worker_service.drain_receipts()).await.unwrap();
    let (b, _b) = start(second.worker_service.drain_receipts()).await.unwrap();
    async fn scrape(addr: SocketAddr, occupied: usize) {
        let body = http_client()
            .get(format!("http://{addr}/metrics"))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        let lines: Vec<_> = body
            .lines()
            .filter(|line| line.contains("smg_worker_drain_"))
            .collect();
        assert_eq!(lines.len(), 15, "{lines:?}");
        for (name, kind) in [
            ("smg_worker_drain_receipts", "gauge"),
            (
                "smg_worker_drain_receipt_capacity_refusals_total",
                "counter",
            ),
            ("smg_worker_drain_receipt_expirations_total", "counter"),
            ("smg_worker_drain_receipt_evictions_total", "counter"),
            ("smg_worker_drain_oldest_pending_age_seconds", "gauge"),
        ] {
            assert!(lines
                .iter()
                .any(|line| line.starts_with(&format!("# HELP {name} "))));
            assert!(lines.contains(&format!("# TYPE {name} {kind}").as_str()));
            let value = lines
                .iter()
                .find_map(|line| line.strip_prefix(&format!("{name} ")))
                .unwrap();
            match name {
                "smg_worker_drain_receipts" => {
                    assert_eq!(value.parse::<usize>().unwrap(), occupied)
                }
                "smg_worker_drain_oldest_pending_age_seconds" if occupied != 0 => {
                    assert!(value.parse::<f64>().unwrap() >= 0.0);
                }
                _ => assert_eq!(value, "0", "{name}"),
            }
        }
    }
    scrape(a, 0).await;
    let url = "http://receipt:8000";
    let id = first
        .worker_registry
        .register(ready_worker(url, MODEL))
        .unwrap();
    let (queue, _receiver) = QueueTest::recording(&first);
    QueueTest::hold_url_for_tests(&queue, url, "UpdateWorker");
    first.worker_job_queue.set(queue).unwrap();
    first
        .worker_service
        .delete_worker_with_drain(id.as_str())
        .await
        .unwrap();
    scrape(a, 1).await;
    scrape(b, 0).await;
}

#[tokio::test]
async fn port_zero_binds_ephemeral_and_serves_metrics() {
    let handle = metrics_exporter_prometheus::PrometheusBuilder::new()
        .build_recorder()
        .handle();
    let (addr, _server) = start_metrics_server(
        handle,
        "127.0.0.1".to_string(),
        0,
        None,
        ConnectionTimeouts::disabled(),
    )
    .await
    .unwrap();
    assert_ne!(addr.port(), 0);

    let resp = http_client()
        .get(format!("http://{addr}/metrics"))
        .send()
        .await
        .unwrap();
    assert!(resp.status().is_success());
}

#[tokio::test]
async fn busy_port_returns_error_instead_of_panicking() {
    let pre = tokio::net::TcpListener::bind(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
        .await
        .unwrap();
    let busy = pre.local_addr().unwrap();

    let handle = metrics_exporter_prometheus::PrometheusBuilder::new()
        .build_recorder()
        .handle();
    let err = start_metrics_server(
        handle,
        "127.0.0.1".to_string(),
        busy.port(),
        None,
        ConnectionTimeouts::disabled(),
    )
    .await
    .unwrap_err();
    assert!(err.contains("failed to bind metrics server"), "got: {err}");
}

#[tokio::test]
async fn side_listeners_end_a_connection_that_sends_no_request() {
    use tokio::io::AsyncReadExt;

    use crate::{
        observability::inflight_tracker::InFlightRequestTracker,
        server::health::{start_probe_listener, ProbeState},
    };

    let timeouts = ConnectionTimeouts {
        header_read: Some(Duration::from_millis(200)),
        idle: None,
    };
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let host = "127.0.0.1".to_string();
    let (metrics_addr, _server) = start_metrics_server(recorder.handle(), host, 0, None, timeouts)
        .await
        .unwrap();
    let state = ProbeState::new(InFlightRequestTracker::new());
    let probe_addr = start_probe_listener("127.0.0.1", 0, state, timeouts).unwrap();
    for addr in [metrics_addr, probe_addr] {
        let mut silent = tokio::net::TcpStream::connect(addr).await.unwrap();
        let mut buf = [0u8; 1024];
        let ended = tokio::time::timeout(Duration::from_secs(10), async {
            while matches!(silent.read(&mut buf).await, Ok(n) if n > 0) {}
        })
        .await;
        assert!(
            ended.is_ok(),
            "{addr}: a connection that sent nothing is still open"
        );
    }
}
