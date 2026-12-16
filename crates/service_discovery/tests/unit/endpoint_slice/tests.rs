use std::collections::BTreeMap;

use futures::stream;
use k8s_openapi::{
    api::{
        core::v1::ObjectReference,
        discovery::v1::{Endpoint, EndpointConditions, EndpointPort, EndpointSlice},
    },
    apimachinery::pkg::apis::meta::v1::{ObjectMeta, Time},
};

use super::*;

fn endpoint(addresses: &[&str], ready: Option<bool>) -> Endpoint {
    Endpoint {
        addresses: addresses.iter().map(|a| a.to_string()).collect(),
        conditions: Some(EndpointConditions {
            ready,
            serving: None,
            terminating: None,
        }),
        ..Default::default()
    }
}

fn port(name: Option<&str>, number: i32) -> EndpointPort {
    EndpointPort {
        name: name.map(String::from),
        port: Some(number),
        protocol: Some("TCP".to_string()),
        app_protocol: None,
    }
}

fn slice(
    name: &str,
    service: Option<&str>,
    address_type: &str,
    endpoints: Vec<Endpoint>,
    ports: Vec<EndpointPort>,
) -> EndpointSlice {
    EndpointSlice {
        address_type: address_type.to_string(),
        endpoints,
        metadata: ObjectMeta {
            name: Some(name.to_string()),
            namespace: Some("ml".to_string()),
            labels: service.map(|service| {
                BTreeMap::from([(SERVICE_NAME_LABEL.to_string(), service.to_string())])
            }),
            ..Default::default()
        },
        ports: Some(ports),
    }
}

fn authorities(endpoints: &[ResolvedEndpoint]) -> Vec<String> {
    endpoints.iter().map(ResolvedEndpoint::authority).collect()
}

#[test]
fn an_ipv4_slice_pairs_each_ready_address_with_each_port() {
    let s = slice(
        "svc-a",
        Some("svc"),
        "IPv4",
        vec![endpoint(&["10.0.0.2", "10.0.0.1"], Some(true))],
        vec![port(Some("http"), 8000), port(Some("metrics"), 9090)],
    );
    let resolved = resolve_endpoint_slice(&s);
    assert_eq!(
        authorities(&resolved),
        [
            "10.0.0.1:8000",
            "10.0.0.1:9090",
            "10.0.0.2:8000",
            "10.0.0.2:9090"
        ]
    );
    assert_eq!(resolved[0].url("http"), "http://10.0.0.1:8000");
    assert_eq!(resolved[0].port_name.as_deref(), Some("http"));
}

#[test]
fn an_ipv6_address_is_bracketed_in_its_authority_and_url() {
    let s = slice(
        "svc-v6",
        Some("svc"),
        "IPv6",
        vec![endpoint(&["2001:db8::1"], None)],
        vec![port(None, 8000)],
    );
    let resolved = resolve_endpoint_slice(&s);
    assert_eq!(resolved.len(), 1);
    assert_eq!(resolved[0].authority(), "[2001:db8::1]:8000");
    assert_eq!(resolved[0].url("http"), "http://[2001:db8::1]:8000");
    assert_eq!(resolved[0].url("grpc"), "grpc://[2001:db8::1]:8000");
}

#[test]
fn an_fqdn_slice_keeps_its_names_lowercased() {
    let s = slice(
        "ext",
        Some("external-llm"),
        "FQDN",
        vec![
            endpoint(&["LLM.Example.com"], None),
            // An absolute name keeps its trailing dot: it skips the search
            // list, so it is not the same endpoint as the relative spelling.
            endpoint(&["Api.Example.com."], None),
            endpoint(&["bad name"], None),
        ],
        vec![port(Some("https"), 443)],
    );
    let resolved = resolve_endpoint_slice(&s);
    assert_eq!(
        authorities(&resolved),
        ["api.example.com.:443", "llm.example.com:443"]
    );
    assert_eq!(
        resolved[0].address,
        EndpointAddress::Fqdn("api.example.com.".to_string())
    );
    assert_eq!(
        resolved[1].address,
        EndpointAddress::Fqdn("llm.example.com".to_string())
    );
}

#[test]
fn an_endpoint_is_ready_unless_it_says_it_is_not() {
    let terminating = Endpoint {
        addresses: vec!["10.0.0.5".to_string()],
        conditions: Some(EndpointConditions {
            ready: None,
            serving: Some(true),
            terminating: Some(true),
        }),
        ..Default::default()
    };
    let s = slice(
        "svc-a",
        Some("svc"),
        "IPv4",
        vec![
            endpoint(&["10.0.0.1"], Some(true)),
            endpoint(&["10.0.0.2"], Some(false)),
            endpoint(&["10.0.0.3"], None),
            Endpoint {
                addresses: vec!["10.0.0.4".to_string()],
                conditions: None,
                ..Default::default()
            },
            terminating,
        ],
        vec![port(None, 8000)],
    );
    assert_eq!(
        authorities(&resolve_endpoint_slice(&s)),
        ["10.0.0.1:8000", "10.0.0.3:8000", "10.0.0.4:8000"]
    );
}

#[test]
fn addresses_and_ports_that_cannot_be_routed_are_skipped() {
    let mut udp = port(Some("dns"), 53);
    udp.protocol = Some("UDP".to_string());
    let no_number = EndpointPort {
        name: Some("any".to_string()),
        ..Default::default()
    };
    let s = slice(
        "svc-a",
        Some("svc"),
        "IPv4",
        vec![endpoint(&["10.0.0.1", "2001:db8::1", "not-an-ip"], None)],
        vec![
            udp,
            no_number,
            port(Some("zero"), 0),
            port(Some("big"), 70000),
            port(None, 8000),
        ],
    );
    assert_eq!(authorities(&resolve_endpoint_slice(&s)), ["10.0.0.1:8000"]);

    let unknown_type = slice(
        "svc-b",
        Some("svc"),
        "IPX",
        vec![endpoint(&["10.0.0.1"], None)],
        vec![port(None, 8000)],
    );
    assert!(resolve_endpoint_slice(&unknown_type).is_empty());

    let mut portless = slice(
        "svc-c",
        Some("svc"),
        "IPv4",
        vec![endpoint(&["10.0.0.1"], None)],
        Vec::new(),
    );
    assert!(resolve_endpoint_slice(&portless).is_empty());
    portless.ports = None;
    assert!(resolve_endpoint_slice(&portless).is_empty());
}

#[test]
fn an_endpoint_names_the_pod_behind_it() {
    let mut e = endpoint(&["10.0.0.1"], None);
    e.target_ref = Some(ObjectReference {
        kind: Some("Pod".to_string()),
        name: Some("vllm-0".to_string()),
        uid: Some("uid-1".to_string()),
        ..Default::default()
    });
    let mut not_a_pod = endpoint(&["10.0.0.2"], None);
    not_a_pod.target_ref = Some(ObjectReference {
        kind: Some("Node".to_string()),
        name: Some("node-a".to_string()),
        uid: Some("uid-2".to_string()),
        ..Default::default()
    });
    let mut empty_uid = endpoint(&["10.0.0.3"], None);
    empty_uid.target_ref = Some(ObjectReference {
        kind: Some("Pod".to_string()),
        name: Some("vllm-2".to_string()),
        uid: Some(String::new()),
        ..Default::default()
    });
    let s = slice(
        "svc-a",
        Some("svc"),
        "IPv4",
        vec![e, not_a_pod, empty_uid],
        vec![port(None, 8000)],
    );
    let resolved = resolve_endpoint_slice(&s);
    assert_eq!(resolved[0].target_pod.as_deref(), Some("vllm-0"));
    assert_eq!(resolved[0].target_pod_uid.as_deref(), Some("uid-1"));
    assert_eq!(resolved[1].target_pod, None);
    assert_eq!(resolved[1].target_pod_uid, None);
    assert_eq!(resolved[2].target_pod.as_deref(), Some("vllm-2"));
    assert_eq!(resolved[2].target_pod_uid, None);
}

#[test]
fn a_slice_being_deleted_drops_its_endpoints() {
    let live = slice(
        "svc-a",
        Some("svc"),
        "IPv4",
        vec![endpoint(&["10.0.0.1"], None)],
        vec![port(None, 8000)],
    );
    let mut deleting = live.clone();
    deleting.metadata.deletion_timestamp = Some(Time(k8s_openapi::jiff::Timestamp::now()));

    // A watch update that sets the timestamp drops what was published.
    let store = EndpointSliceStore::new();
    store.apply(&live);
    assert_eq!(
        authorities(&store.endpoints("ml", "svc")),
        ["10.0.0.1:8000"]
    );
    store.apply_event(Event::Apply(deleting.clone()));
    assert!(store.endpoints("ml", "svc").is_empty());
    assert!(store.snapshot().is_empty());
    assert!(store.lock().by_service.is_empty());

    // A re-list that still sees the slice under its finalizer drops it too.
    store.apply(&live);
    store.apply_event(Event::Init);
    store.apply_event(Event::InitApply(deleting.clone()));
    store.apply_event(Event::InitDone);
    assert!(store.endpoints("ml", "svc").is_empty());

    // So does a full replacement.
    store.apply(&live);
    store.replace_all([&deleting]);
    assert!(store.endpoints("ml", "svc").is_empty());
}

#[test]
fn the_store_merges_a_services_slices_and_dedups() {
    let store = EndpointSliceStore::new();
    store.apply(&slice(
        "svc-a",
        Some("svc"),
        "IPv4",
        vec![endpoint(&["10.0.0.1", "10.0.0.2"], None)],
        vec![port(None, 8000)],
    ));
    store.apply(&slice(
        "svc-b",
        Some("svc"),
        "IPv6",
        vec![endpoint(&["2001:db8::1"], None)],
        vec![port(None, 8000)],
    ));
    store.apply(&slice(
        "svc-c",
        Some("svc"),
        "IPv4",
        vec![endpoint(&["10.0.0.2"], None)],
        vec![port(None, 8000)],
    ));
    store.apply(&slice(
        "other-a",
        Some("other"),
        "IPv4",
        vec![endpoint(&["10.0.1.1"], None)],
        vec![port(None, 8000)],
    ));
    assert_eq!(
        authorities(&store.endpoints("ml", "svc")),
        ["10.0.0.1:8000", "10.0.0.2:8000", "[2001:db8::1]:8000"]
    );
    assert_eq!(
        authorities(&store.endpoints("ml", "other")),
        ["10.0.1.1:8000"]
    );
    let miss_service = store.endpoints("ml", "absent");
    let miss_namespace = store.endpoints("elsewhere", "svc");
    assert!(miss_service.is_empty());
    assert!(miss_namespace.is_empty());
    assert!(Arc::ptr_eq(&miss_service, &miss_namespace));
    assert_eq!(store.snapshot().len(), 1);
    assert_eq!(store.snapshot()["ml"].len(), 2);
}

#[test]
fn an_update_replaces_a_slice_and_a_delete_drops_it() {
    let store = EndpointSliceStore::new();
    let first = slice(
        "svc-a",
        Some("svc"),
        "IPv4",
        vec![endpoint(&["10.0.0.1"], None)],
        vec![port(None, 8000)],
    );
    store.apply(&first);
    let before = store.snapshot();

    store.apply(&slice(
        "svc-a",
        Some("svc"),
        "IPv4",
        vec![
            endpoint(&["10.0.0.1"], Some(false)),
            endpoint(&["10.0.0.9"], None),
        ],
        vec![port(None, 8000)],
    ));
    assert_eq!(
        authorities(&store.endpoints("ml", "svc")),
        ["10.0.0.9:8000"]
    );
    // A snapshot already taken does not change under its reader.
    assert_eq!(authorities(before["ml"]["svc"].all()), ["10.0.0.1:8000"]);

    store.delete(&first);
    assert!(store.endpoints("ml", "svc").is_empty());
    assert!(store.snapshot().is_empty());
    assert!(store.lock().by_service.is_empty());
}

#[test]
fn a_slice_that_moves_to_another_service_leaves_the_first() {
    let store = EndpointSliceStore::new();
    store.apply(&slice(
        "s",
        Some("one"),
        "IPv4",
        vec![endpoint(&["10.0.0.1"], None)],
        vec![port(None, 80)],
    ));
    store.apply(&slice(
        "s",
        Some("two"),
        "IPv4",
        vec![endpoint(&["10.0.0.1"], None)],
        vec![port(None, 80)],
    ));
    assert!(store.endpoints("ml", "one").is_empty());
    assert_eq!(authorities(&store.endpoints("ml", "two")), ["10.0.0.1:80"]);

    store.apply(&slice(
        "s",
        None,
        "IPv4",
        vec![endpoint(&["10.0.0.1"], None)],
        vec![port(None, 80)],
    ));
    assert!(store.snapshot().is_empty());
    assert!(store.lock().by_service.is_empty());
}

#[test]
fn a_service_port_resolves_by_name() {
    let store = EndpointSliceStore::new();
    store.apply(&slice(
        "svc-a",
        Some("svc"),
        "IPv4",
        vec![endpoint(&["10.0.0.1"], None)],
        vec![port(Some("http"), 8000), port(Some("grpc"), 9000)],
    ));
    store.apply(&slice(
        "plain-a",
        Some("plain"),
        "IPv4",
        vec![endpoint(&["10.0.0.2"], None)],
        vec![port(Some(""), 8080)],
    ));
    let grpc_a = store.endpoints_for_port("ml", "svc", Some("grpc"));
    let grpc_b = store.endpoints_for_port("ml", "svc", Some("grpc"));
    assert_eq!(authorities(&grpc_a), ["10.0.0.1:9000"]);
    assert!(Arc::ptr_eq(&grpc_a, &grpc_b));

    let missing_unnamed = store.endpoints_for_port("ml", "svc", None);
    let missing_named = store.endpoints_for_port("ml", "svc", Some("unknown"));
    assert!(missing_unnamed.is_empty());
    assert!(missing_named.is_empty());
    assert!(Arc::ptr_eq(&missing_unnamed, &missing_named));

    let plain_none = store.endpoints_for_port("ml", "plain", None);
    let plain_empty = store.endpoints_for_port("ml", "plain", Some(""));
    assert_eq!(authorities(&plain_none), ["10.0.0.2:8080"]);
    assert!(Arc::ptr_eq(&plain_none, &plain_empty));
}

#[test]
fn orphan_init_done_without_init_is_a_noop() {
    let store = EndpointSliceStore::new();
    store.apply(&slice(
        "existing",
        Some("svc"),
        "IPv4",
        vec![endpoint(&["10.0.0.1"], None)],
        vec![port(None, 80)],
    ));
    assert!(!store.is_synced());

    // Without a preceding Init, InitDone must not wipe the store or mark it synced.
    store.apply_event(Event::InitDone);
    assert_eq!(authorities(&store.endpoints("ml", "svc")), ["10.0.0.1:80"]);
    assert!(!store.is_synced());
}

#[tokio::test]
async fn sync_readiness_transitions_on_init_done_and_replace_all() {
    let store = Arc::new(EndpointSliceStore::new());
    assert!(!store.is_synced());

    let waiter_store = Arc::clone(&store);
    #[expect(
        clippy::disallowed_methods,
        reason = "short-lived test task awaiting wait_until_synced"
    )]
    let waiter = tokio::spawn(async move {
        waiter_store.wait_until_synced().await;
    });

    store.apply_event(Event::Init);
    store.apply_event(Event::InitApply(slice(
        "a",
        Some("svc"),
        "IPv4",
        vec![endpoint(&["10.0.0.1"], None)],
        vec![port(None, 80)],
    )));
    tokio::task::yield_now().await;
    assert!(!store.is_synced());
    assert!(!waiter.is_finished());

    store.apply_event(Event::InitDone);
    assert!(store.is_synced());
    tokio::time::timeout(std::time::Duration::from_secs(2), waiter)
        .await
        .expect("wait_until_synced should wake after InitDone")
        .expect("waiter task should succeed");

    // Calling wait_until_synced after already synced returns immediately.
    tokio::time::timeout(std::time::Duration::from_secs(2), store.wait_until_synced())
        .await
        .expect("already-synced wait_until_synced should return immediately");

    // replace_all also transitions sync readiness from false -> true and wakes waiters.
    let store2 = Arc::new(EndpointSliceStore::new());
    assert!(!store2.is_synced());
    let waiter_store2 = Arc::clone(&store2);
    #[expect(
        clippy::disallowed_methods,
        reason = "short-lived test task awaiting wait_until_synced on replace_all"
    )]
    let waiter2 = tokio::spawn(async move {
        waiter_store2.wait_until_synced().await;
    });
    tokio::task::yield_now().await;
    assert!(!waiter2.is_finished());

    let s = slice(
        "b",
        Some("svc"),
        "IPv4",
        vec![endpoint(&["10.0.0.2"], None)],
        vec![port(None, 80)],
    );
    store2.replace_all([&s]);
    assert!(store2.is_synced());
    assert_eq!(authorities(&store2.endpoints("ml", "svc")), ["10.0.0.2:80"]);
    tokio::time::timeout(std::time::Duration::from_secs(2), waiter2)
        .await
        .expect("wait_until_synced should wake after replace_all")
        .expect("waiter2 task should succeed");
}

#[test]
fn a_relist_replaces_the_store_at_its_end() {
    let store = EndpointSliceStore::new();
    let stale = slice(
        "old",
        Some("svc"),
        "IPv4",
        vec![endpoint(&["10.0.0.1"], None)],
        vec![port(None, 80)],
    );
    store.apply_event(Event::Apply(stale.clone()));
    assert_eq!(authorities(&store.endpoints("ml", "svc")), ["10.0.0.1:80"]);

    store.apply_event(Event::Init);
    store.apply_event(Event::InitApply(slice(
        "new",
        Some("svc"),
        "IPv4",
        vec![endpoint(&["10.0.0.2"], None)],
        vec![port(None, 80)],
    )));
    // The list is not yet whole: readers keep the last good state.
    assert_eq!(authorities(&store.endpoints("ml", "svc")), ["10.0.0.1:80"]);
    store.apply_event(Event::InitDone);
    assert_eq!(authorities(&store.endpoints("ml", "svc")), ["10.0.0.2:80"]);

    store.apply_event(Event::Delete(stale));
    assert_eq!(authorities(&store.endpoints("ml", "svc")), ["10.0.0.2:80"]);
}

#[test]
fn a_list_restarted_before_it_finishes_keeps_only_the_last_list() {
    let store = EndpointSliceStore::new();
    store.apply_event(Event::Init);
    store.apply_event(Event::InitApply(slice(
        "a",
        Some("svc"),
        "IPv4",
        vec![endpoint(&["10.0.0.1"], None)],
        vec![port(None, 80)],
    )));
    // The watch restarts its list before `InitDone`: what the first list
    // staged must not leak into the store.
    store.apply_event(Event::Init);
    store.apply_event(Event::InitApply(slice(
        "b",
        Some("svc"),
        "IPv4",
        vec![endpoint(&["10.0.0.2"], None)],
        vec![port(None, 80)],
    )));
    assert!(!store.is_synced());
    assert!(store.endpoints("ml", "svc").is_empty());
    store.apply_event(Event::InitDone);
    assert!(store.is_synced());
    assert_eq!(authorities(&store.endpoints("ml", "svc")), ["10.0.0.2:80"]);
    let writer = store.lock();
    assert_eq!(writer.slices.len(), 1);
    assert!(writer
        .slices
        .contains_key(&("ml".to_string(), "b".to_string())));
}

#[test]
fn a_write_shares_untouched_namespaces_and_services() {
    let store = EndpointSliceStore::new();
    for (namespace, name, ip) in [
        ("ml", "one", "10.0.0.1"),
        ("ml", "two", "10.0.0.2"),
        ("other", "svc", "10.0.1.1"),
    ] {
        let mut s = slice(
            &format!("{name}-a"),
            Some(name),
            "IPv4",
            vec![endpoint(&[ip], None)],
            vec![port(None, 80)],
        );
        s.metadata.namespace = Some(namespace.to_string());
        store.apply(&s);
    }
    let before = store.snapshot();

    store.apply(&slice(
        "one-a",
        Some("one"),
        "IPv4",
        vec![endpoint(&["10.0.0.9"], None)],
        vec![port(None, 80)],
    ));
    let after = store.snapshot();

    // The untouched namespace is the same map, not a copy.
    assert!(Arc::ptr_eq(&before["other"], &after["other"]));
    // In the touched namespace only the touched Service is rebuilt.
    assert!(!Arc::ptr_eq(&before["ml"], &after["ml"]));
    assert!(Arc::ptr_eq(&before["ml"]["two"], &after["ml"]["two"]));
    assert!(!Arc::ptr_eq(&before["ml"]["one"], &after["ml"]["one"]));
    assert_eq!(authorities(after["ml"]["one"].all()), ["10.0.0.9:80"]);
    assert_eq!(authorities(before["ml"]["one"].all()), ["10.0.0.1:80"]);
}

#[test]
fn a_slice_without_identity_or_service_is_ignored() {
    let store = EndpointSliceStore::new();
    let mut nameless = slice(
        "x",
        Some("svc"),
        "IPv4",
        vec![endpoint(&["10.0.0.1"], None)],
        vec![port(None, 80)],
    );
    nameless.metadata.name = None;
    store.apply(&nameless);
    store.apply(&slice(
        "y",
        None,
        "IPv4",
        vec![endpoint(&["10.0.0.1"], None)],
        vec![port(None, 80)],
    ));
    assert!(store.snapshot().is_empty());
    assert_eq!(
        service_key_of(&nameless),
        Some(ServiceKey::new("ml", "svc"))
    );
    assert_eq!(ServiceKey::new("ml", "svc").to_string(), "ml/svc");
}

#[tokio::test]
#[tracing_test::traced_test]
async fn a_watch_stream_feeds_the_store_past_its_errors() {
    let store = EndpointSliceStore::new();
    let events = stream::iter(vec![
        Ok(Event::Init),
        Ok(Event::InitApply(slice(
            "a",
            Some("svc"),
            "IPv4",
            vec![endpoint(&["10.0.0.1"], None)],
            vec![port(None, 80)],
        ))),
        Ok(Event::InitDone),
        Err(watcher::Error::NoResourceVersion),
        Ok(Event::Apply(slice(
            "b",
            Some("svc"),
            "IPv4",
            vec![endpoint(&["10.0.0.2"], None)],
            vec![port(None, 80)],
        ))),
    ]);
    drive(events, &store).await;
    assert!(store.is_synced());
    assert_eq!(
        authorities(&store.endpoints("ml", "svc")),
        ["10.0.0.1:80", "10.0.0.2:80"]
    );
    assert!(logs_contain("ERROR"));
    assert!(logs_contain(
        "EndpointSlice watcher error (auto-retrying with backoff)"
    ));
    assert!(logs_contain(
        "EndpointSlice watcher stream ended; the store no longer receives updates"
    ));
}
