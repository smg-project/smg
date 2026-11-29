use std::net::{IpAddr, Ipv4Addr};

use http::HeaderMap;
use smg_grand_central::document::{AppliedSpec, PolicySpec};
use smg_worker::test_support::ready_worker;

use super::*;
use crate::{
    config::types::{ManualAssignmentMode, PolicyConfig, RoutingKeyOverrideConfig},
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
    let (addr, _server) = start_metrics_server(handle, host, 0, engine).await.unwrap();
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
        let (addr, _server) = start_metrics_server(handle.clone(), host.to_string(), 0, None)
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
    let err = start_metrics_server(handle, "metrics-host".to_string(), 0, None)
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
    let (addr, _server) = start_metrics_server(handle, "127.0.0.1".to_string(), 0, None)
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
    let err = start_metrics_server(handle, "127.0.0.1".to_string(), busy.port(), None)
        .await
        .unwrap_err();
    assert!(err.contains("failed to bind metrics server"), "got: {err}");
}
