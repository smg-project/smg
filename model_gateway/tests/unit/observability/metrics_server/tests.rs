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

/// The scrapes of one endpoint started with `engine`, under a recorder
/// of its own: one ahead of each of `steps`, in turn, and one after the
/// last. Each scrape is answered with success, or the case fails.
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

/// One scrape of an endpoint started with `engine`, under a recorder of
/// its own.
async fn scraped(engine: Option<&'static InProcess>) -> String {
    scraped_around(engine, &mut []).await.remove(0)
}

/// A scrape of a gateway that started Grand Central publishes that
/// engine's shadow counts: a zero series of each kind for the binding
/// that names a shadow, before any request. A gateway that started no
/// engine publishes no such family, and neither does an engine whose
/// policy document names no shadow.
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
            !scrape.contains("smg_policy_shadow_decisions_total"),
            "{scrape}"
        );
    }
}

/// A scrape of a gateway that started Grand Central publishes the
/// panics that engine held and counted: a series of each kind, at zero
/// before any panic. A gateway that started no engine publishes no such
/// family.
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

/// A scrape of a gateway that started Grand Central shows the spec that
/// engine runs, from the first scrape: the number the engine runs it
/// under, and the specs the engine was handed by result, its start's as
/// the first it put in force. A spec the engine puts in force between two
/// scrapes moves the gauge to its number and counts one more applied, and
/// one the engine refuses counts one refusal and moves nothing else. Each
/// family stands once on the page. A spec that states no generation runs
/// under 0, and the gauge reads 0 for it. A gateway that started no engine
/// publishes neither family.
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

/// A scrape of a gateway that started Grand Central shows the count of
/// gateways stated to that engine, the number that a `share` of `auto`
/// divides by: 0 while none is stated, and from then the count stated
/// last, as the gateway's watch of router pods states it. A gateway that
/// started no engine publishes no such family.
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

/// A scrape of a gateway that started Grand Central shows the size of
/// that engine's session table, under the gauge of the classic manual
/// cache. After requests of three keys under a sessions rule it shows
/// three, the table's own count. A fourth key enters between two scrapes
/// of the one endpoint, and the second shows four: each scrape sets the
/// gauge to what it read. The registry made for that engine made no
/// classic policy, so the scrape is the gauge's one writer there.
///
/// An engine whose table has recorded no key shows zero: here one under
/// a policy document with no sessions rule. A scrape of a gateway that
/// started no engine writes nothing of the gauge. No manual policy wrote
/// it here either, so that scrape holds no sample of it.
#[tokio::test]
async fn a_scrape_shows_the_size_of_the_session_table_of_the_engine_it_was_started_with() {
    // The registry of a gateway under the manual policy's settings whose
    // requests the engine places, and the engine of that policy's preset.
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
    // A request of `key`, placed by the engine. The case keeps each
    // placement to its own end: none is let go ahead of a scrape.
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

/// The six admission families the engine writes, each with its kind.
const ADMISSION_FAMILIES: [(&str, &str); 6] = [
    ("smg_policy_admission_requests_total", "counter"),
    ("smg_policy_admission_tickets_total", "counter"),
    ("smg_policy_admission_held", "gauge"),
    ("smg_policy_admission_wait_seconds", "histogram"),
    ("smg_policy_admission_load_limit_use_ratio", "gauge"),
    ("smg_policy_admission_load_limit_workers", "gauge"),
];

/// A scrape of a gateway that started Grand Central under a spec with an
/// admission on shows that engine's admission series. The engine writes
/// them behind the page's other text and no recorder of the gateway holds
/// one, so each family stands under one `# TYPE` line on the whole page.
///
/// The first scrape reads the held band's count at zero, ahead of any
/// request, and shows no load limit: no model was asked. A request of that band
/// is placed between two scrapes of the one endpoint. The second scrape
/// counts it and shows the load limit of its model with the one worker it
/// counts.
///
/// An engine whose spec turns no admission on shows none of the six
/// names, and neither does a gateway that started no engine.
#[tokio::test]
async fn a_scrape_shows_the_admission_series_of_the_engine_it_was_started_with() {
    let config = RouterConfig::default();
    let mut document = PolicySpec::preset("round_robin").expect("a stock preset");
    let admission = json!({
        "load_limits": [{ "used": { "sent.requests": 1 }, "capacity_per_worker": 2 }],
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
    // One request of the `bulk` band, which the admission holds. The case
    // keeps its placement to its own end.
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
        "smg_policy_admission_load_limit_workers{{admission=\"batch\",model=\"{MODEL}\",load_limit=\"0\"}} 1\n"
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
    // Nothing to assert on a host without an IPv6 loopback.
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

/// The metrics and the probe listener end a connection that sends no
/// request at the header read bound, as the data listener does.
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
