use std::{collections::BTreeMap, slice, sync::Arc};

use k8s_openapi::{
    api::core::v1::Pod,
    apimachinery::pkg::apis::meta::v1::{LabelSelector, LabelSelectorRequirement, Time},
};
use openai_protocol::worker::ConnectionMode;
use smg_worker::{
    identity::endpoint::Endpoint,
    inference_pool::{InferencePoolKey, INFERENCE_POOL_LABEL},
};

use super::*;
use crate::{reconciler::DesiredState, testing::make_labeled_pod, POD_NAME_LABEL, POD_UID_LABEL};

const LWS_INDEX: &str = "leaderworkerset.sigs.k8s.io/worker-index";

fn pod(name: &str, namespace: &str, ip: &str, labels: &[(&str, &str)]) -> Arc<Pod> {
    let mut pod = make_labeled_pod(name, ip, labels);
    pod.metadata.namespace = Some(namespace.to_string());
    Arc::new(pod)
}

fn match_labels(pairs: &[(&str, &str)]) -> LabelSelector {
    LabelSelector {
        match_labels: Some(
            pairs
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect::<BTreeMap<_, _>>(),
        ),
        match_expressions: None,
    }
}

fn key(value: &str) -> InferencePoolKey {
    InferencePoolKey::parse(value).unwrap()
}

fn target(
    pool: &str,
    labels: &[(&str, &str)],
    ports: &[u16],
    protocol: Option<&str>,
) -> InferencePoolTarget {
    InferencePoolTarget::new(key(pool), &match_labels(labels), ports, protocol).unwrap()
}

fn urls(endpoints: &[InferencePoolEndpoint]) -> Vec<String> {
    endpoints.iter().map(InferencePoolEndpoint::url).collect()
}

#[test]
fn a_pool_publishes_one_endpoint_per_ready_pod_and_port() {
    let pools = [target("ml/llama", &[("app", "llama")], &[8000, 8001], None)];
    let pods = [
        pod("a", "ml", "10.0.0.1", &[("app", "llama")]),
        pod("b", "ml", "10.0.0.2", &[("app", "llama")]),
        pod("c", "ml", "10.0.0.3", &[("app", "other")]),
    ];
    let endpoints = project_inference_pool_endpoints(&pools, &pods);
    assert_eq!(
        urls(&endpoints),
        [
            "http://10.0.0.1:8000",
            "http://10.0.0.1:8001",
            "http://10.0.0.2:8000",
            "http://10.0.0.2:8001"
        ]
    );
    assert_eq!(endpoints[0].pool, key("ml/llama"));
    assert_eq!(endpoints[0].pod_name, "a");
    assert_eq!(endpoints[0].pod_uid, "uid-a");
    assert_eq!(endpoints[0].discovery_id(), "ml/llama:uid-a:8000");
}

#[test]
fn only_ready_running_live_pods_of_the_pools_namespace_count() {
    let labels = [("app", "llama")];
    let mut unready = (*pod("unready", "ml", "10.0.0.2", &labels)).clone();
    if let Some(status) = unready.status.as_mut() {
        status.conditions = None;
    }
    let mut pending = (*pod("pending", "ml", "10.0.0.3", &labels)).clone();
    if let Some(status) = pending.status.as_mut() {
        status.phase = Some("Pending".to_string());
    }
    let mut terminating = (*pod("terminating", "ml", "10.0.0.4", &labels)).clone();
    terminating.metadata.deletion_timestamp = Some(Time(Default::default()));
    let mut no_ip = (*pod("no-ip", "ml", "10.0.0.5", &labels)).clone();
    if let Some(status) = no_ip.status.as_mut() {
        status.pod_ip = None;
    }
    let mut no_namespace = (*pod("no-ns", "ml", "10.0.0.7", &labels)).clone();
    no_namespace.metadata.namespace = None;

    let pods = [
        pod("ready", "ml", "10.0.0.1", &labels),
        Arc::new(unready),
        Arc::new(pending),
        Arc::new(terminating),
        Arc::new(no_ip),
        pod("bad-ip", "ml", "not-an-ip", &labels),
        pod("elsewhere", "other-ns", "10.0.0.6", &labels),
        Arc::new(no_namespace),
    ];
    let pools = [target("ml/llama", &labels, &[8000], None)];
    assert_eq!(
        urls(&project_inference_pool_endpoints(&pools, &pods)),
        ["http://10.0.0.1:8000"]
    );
}

#[test]
fn the_pools_protocol_sets_the_scheme_and_ipv6_is_bracketed() {
    let pods = [
        pod("v4", "ml", "10.0.0.1", &[("app", "llama")]),
        pod("v6", "ml", "2001:db8::1", &[("app", "llama")]),
    ];
    let grpc = [target(
        "ml/grpc",
        &[("app", "llama")],
        &[8000],
        Some(H2C_APP_PROTOCOL),
    )];
    let endpoints = project_inference_pool_endpoints(&grpc, &pods);
    assert_eq!(
        urls(&endpoints),
        ["grpc://10.0.0.1:8000", "grpc://[2001:db8::1]:8000"]
    );
    assert!(endpoints
        .iter()
        .all(|e| e.connection_mode == ConnectionMode::Grpc));

    let http = [target(
        "ml/http",
        &[("app", "llama")],
        &[8000],
        Some(HTTP_APP_PROTOCOL),
    )];
    assert_eq!(
        urls(&project_inference_pool_endpoints(&http, &pods)),
        ["http://10.0.0.1:8000", "http://[2001:db8::1]:8000"]
    );
    let default = [target("ml/default", &[("app", "llama")], &[8000], None)];
    assert_eq!(default[0].connection_mode(), ConnectionMode::Http);
}

#[test]
fn a_leader_worker_set_pool_publishes_its_leaders_alone() {
    let pools = [target(
        "ml/ds",
        &[("app", "ds"), (LWS_INDEX, "0")],
        &[8000],
        None,
    )];
    let pods = [
        pod("ds-0", "ml", "10.0.0.1", &[("app", "ds"), (LWS_INDEX, "0")]),
        pod(
            "ds-0-1",
            "ml",
            "10.0.0.2",
            &[("app", "ds"), (LWS_INDEX, "1")],
        ),
        pod("ds-1", "ml", "10.0.0.3", &[("app", "ds"), (LWS_INDEX, "0")]),
    ];
    assert_eq!(
        urls(&project_inference_pool_endpoints(&pools, &pods)),
        ["http://10.0.0.1:8000", "http://10.0.0.3:8000"]
    );
}

#[test]
fn two_pools_of_distinct_pods_publish_side_by_side() {
    let pools = [
        target(
            "ml/llama3-stable",
            &[("app", "llama3"), ("track", "stable")],
            &[8000],
            None,
        ),
        target(
            "ml/llama3-canary",
            &[("app", "llama3"), ("track", "canary")],
            &[8000],
            None,
        ),
    ];
    let pods = [
        pod(
            "s",
            "ml",
            "10.0.0.1",
            &[("app", "llama3"), ("track", "stable")],
        ),
        pod(
            "c",
            "ml",
            "10.0.0.2",
            &[("app", "llama3"), ("track", "canary")],
        ),
    ];
    let workers = inference_pool_workers(project_inference_pool_endpoints(&pools, &pods));
    let state = DesiredState::from_workers(workers);
    assert_eq!(state.workers.len(), 2);
    let pool_of = |url: &str| {
        state.workers[&Endpoint::parse(url).unwrap().key()].compat_labels[INFERENCE_POOL_LABEL]
            .clone()
    };
    assert_eq!(pool_of("10.0.0.1:8000"), "ml/llama3-stable");
    assert_eq!(pool_of("10.0.0.2:8000"), "ml/llama3-canary");
}

#[test]
fn two_pools_on_one_pod_keep_the_first_pool_by_key() {
    let labels = [("app", "llama3")];
    let pods = [pod("p", "ml", "10.0.0.1", &labels)];
    // Listed out of key order on purpose: the projection sorts by key.
    let pools = [
        target("ml/zeta", &labels, &[8000], None),
        target("ml/alpha", &labels, &[8000, 9000], None),
    ];
    let endpoints = project_inference_pool_endpoints(&pools, &pods);
    assert_eq!(
        endpoints
            .iter()
            .map(|e| e.pool.to_string())
            .collect::<Vec<_>>(),
        ["ml/alpha", "ml/alpha", "ml/zeta"]
    );
    assert_eq!(shadowed_inference_pool_endpoints(&endpoints).len(), 1);

    let state = DesiredState::from_workers(inference_pool_workers(endpoints));
    assert_eq!(state.workers.len(), 2);
    let shared = &state.workers[&Endpoint::parse("10.0.0.1:8000").unwrap().key()];
    assert_eq!(shared.compat_labels[INFERENCE_POOL_LABEL], "ml/alpha");
    assert_eq!(shared.discovery_id, "ml/alpha:uid-p:8000");
}

#[test]
fn overlapping_pools_report_the_endpoints_they_shadow() {
    let labels = [("app", "llama3")];
    let pods = [
        pod("p", "ml", "10.0.0.1", &labels),
        pod(
            "q",
            "ml",
            "10.0.0.2",
            &[("app", "llama3"), ("track", "canary")],
        ),
    ];
    let pools = [
        target("ml/zeta", &labels, &[8000], None),
        target(
            "ml/alpha",
            &[("app", "llama3"), ("track", "canary")],
            &[8000],
            None,
        ),
        target("ml/mid", &labels, &[8000, 9000], None),
    ];
    let endpoints = project_inference_pool_endpoints(&pools, &pods);
    let shadowed: Vec<_> = shadowed_inference_pool_endpoints(&endpoints)
        .into_iter()
        .map(|s| {
            (
                s.endpoint.pool.to_string(),
                s.endpoint.url(),
                s.kept_by.to_string(),
            )
        })
        .collect();
    assert_eq!(
        shadowed,
        [
            (
                "ml/mid".to_string(),
                "http://10.0.0.2:8000".to_string(),
                "ml/alpha".to_string()
            ),
            (
                "ml/zeta".to_string(),
                "http://10.0.0.1:8000".to_string(),
                "ml/mid".to_string()
            ),
            (
                "ml/zeta".to_string(),
                "http://10.0.0.2:8000".to_string(),
                "ml/alpha".to_string()
            ),
        ]
    );

    let disjoint = [
        target("ml/a", &[("track", "canary")], &[8000], None),
        target("ml/b", &labels, &[9000], None),
    ];
    assert!(
        shadowed_inference_pool_endpoints(&project_inference_pool_endpoints(&disjoint, &pods))
            .is_empty()
    );
}

#[test]
fn a_backend_that_changes_pools_is_replaced_by_the_reconciler() {
    use smg_worker::registry::WorkerId;

    use crate::reconciler::{compute_actions, Drain, OwnedWorker};

    let labels = [("app", "llama3")];
    let pods = [pod("p", "ml", "10.0.0.1", &labels)];
    let zeta = target("ml/zeta", &labels, &[8000], None);
    let alpha = target("ml/alpha", &labels, &[8000], None);

    let before = DesiredState::from_workers(inference_pool_workers(
        project_inference_pool_endpoints(slice::from_ref(&zeta), &pods),
    ));
    let old = &before.workers[&Endpoint::parse("10.0.0.1:8000").unwrap().key()];
    assert_eq!(old.discovery_id, "ml/zeta:uid-p:8000");
    let registered = [OwnedWorker {
        worker_id: WorkerId::from_string("w-zeta".to_string()),
        discovery_id: Some(old.discovery_id.clone()),
        spec_hash: Some(old.fingerprint()),
        endpoint: old.endpoint.clone(),
        revision: 3,
        drain: Drain::None,
    }];
    assert!(compute_actions(&before, &registered).add.is_empty());

    // A pool whose key sorts first now selects the same Pod and port.
    let after = DesiredState::from_workers(inference_pool_workers(
        project_inference_pool_endpoints(&[zeta, alpha], &pods),
    ));
    let actions = compute_actions(&after, &registered);
    assert_eq!(actions.remove.len(), 1);
    assert_eq!(
        actions.remove[0].discovery_id.as_deref(),
        Some("ml/zeta:uid-p:8000")
    );
    assert_eq!(
        actions.remove[0]
            .guards
            .iter()
            .map(|(id, revision)| (id.as_str(), *revision))
            .collect::<Vec<_>>(),
        [("w-zeta", 3)]
    );
    assert_eq!(actions.add.len(), 1);
    assert_eq!(actions.add[0].discovery_id, "ml/alpha:uid-p:8000");
    assert_eq!(
        actions.add[0].compat_labels[INFERENCE_POOL_LABEL],
        "ml/alpha"
    );
}

#[test]
fn a_worker_carries_its_pool_and_pod_labels() {
    let pools = [target(
        "ml/llama",
        &[("app", "llama")],
        &[8000],
        Some(H2C_APP_PROTOCOL),
    )];
    let pods = [pod("a", "ml", "2001:db8::1", &[("app", "llama")])];
    let workers = inference_pool_workers(project_inference_pool_endpoints(&pools, &pods));
    assert_eq!(workers.len(), 1);
    let worker = &workers[0];
    assert_eq!(worker.endpoint.render(), "grpc://[2001:db8::1]:8000");
    assert_eq!(worker.discovery_id, "ml/llama:uid-a:8000");
    assert_eq!(
        worker.compat_labels,
        BTreeMap::from([
            (INFERENCE_POOL_LABEL.to_string(), "ml/llama".to_string()),
            (POD_NAME_LABEL.to_string(), "a".to_string()),
            (POD_UID_LABEL.to_string(), "uid-a".to_string()),
        ])
    );
}

#[test]
fn a_spec_that_cannot_be_projected_is_refused() {
    let selector = match_labels(&[("app", "llama")]);
    assert_eq!(
        InferencePoolTarget::new(key("ml/p"), &LabelSelector::default(), &[8000], None),
        Err(InferencePoolTargetError::EmptySelector)
    );
    assert_eq!(
        InferencePoolTarget::new(key("ml/p"), &selector, &[], None),
        Err(InferencePoolTargetError::InvalidTargetPorts)
    );
    assert_eq!(
        InferencePoolTarget::new(key("ml/p"), &selector, &[8000, 0], None),
        Err(InferencePoolTargetError::InvalidTargetPorts)
    );
    assert_eq!(
        InferencePoolTarget::new(key("ml/p"), &selector, &[8000], Some("kubernetes.io/ws")),
        Err(InferencePoolTargetError::UnsupportedAppProtocol(
            "kubernetes.io/ws".to_string()
        ))
    );
    let bad_expression = LabelSelector {
        match_labels: None,
        match_expressions: Some(vec![LabelSelectorRequirement {
            key: "app".to_string(),
            operator: "In".to_string(),
            values: None,
        }]),
    };
    assert!(matches!(
        InferencePoolTarget::new(key("ml/p"), &bad_expression, &[8000], None),
        Err(InferencePoolTargetError::Selector(_))
    ));
}

#[test]
fn target_ports_are_deduplicated_in_order() {
    let pool = target("ml/p", &[("app", "llama")], &[9000, 8000, 9000], None);
    assert_eq!(pool.target_ports(), [9000, 8000]);
    assert_eq!(pool.key(), &key("ml/p"));
    assert_eq!(pool.selector().to_string(), "app=llama");
}

#[test]
fn a_target_can_be_built_from_a_compiled_matcher() {
    let matcher = LabelSelectorMatcher::from_match_labels([("app", "llama")]).unwrap();
    let pool =
        InferencePoolTarget::from_matcher(key("ml/p"), matcher.clone(), &[8000], None).unwrap();
    assert_eq!(pool.selector(), &matcher);
    assert_eq!(
        InferencePoolTarget::from_matcher(
            key("ml/p"),
            LabelSelectorMatcher::new(&LabelSelector::default()).unwrap(),
            &[8000],
            None
        ),
        Err(InferencePoolTargetError::EmptySelector)
    );
}

#[test]
fn desired_inference_pool_state_stamps_pool_label_and_discovery_id() {
    let pools = [target("ml/llama-a", &[("app", "llama")], &[8000], None)];
    let pods = [pod("p1", "ml", "10.0.0.1", &[("app", "llama")])];

    let state = desired_inference_pool_state(&pools, &pods);
    assert_eq!(state.workers.len(), 1);
    let worker = &state.workers[&Endpoint::parse("http://10.0.0.1:8000").unwrap().key()];
    assert_eq!(worker.discovery_id, "ml/llama-a:uid-p1:8000");
    assert_eq!(worker.compat_labels[INFERENCE_POOL_LABEL], "ml/llama-a");
    assert_eq!(worker.compat_labels[POD_NAME_LABEL], "p1");
    assert_eq!(worker.compat_labels[POD_UID_LABEL], "uid-p1");
}

#[test]
fn reconcile_inference_pools_adds_updates_removes_and_isolates_foreign_workers() {
    use smg_worker::{
        inference_pool::INFERENCE_POOL_DISCOVERY_PROVIDER,
        labels::DISCOVERY_PROVIDER_LABEL,
        test_support::{assert_metric, render_with_recorder, BasicWorkerBuilder},
    };

    use crate::{reconciler::DISCOVERY_ID_LABEL, testing::TestHost};

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let (host, _jobs) = TestHost::applying();

    // 1. Pre-register a classic Kubernetes worker at another address and a manual
    //    worker colliding with one pool Pod's address.
    host.registry.register_or_replace(Arc::new(
        BasicWorkerBuilder::new("http://10.0.0.99:8000")
            .label(DISCOVERY_PROVIDER_LABEL, "kubernetes")
            .label(DISCOVERY_ID_LABEL, "k8s-uid:8000")
            .build(),
    ));
    host.registry.register_or_replace(Arc::new(
        BasicWorkerBuilder::new("http://10.0.0.2:8000")
            .label("custom", "manual")
            .build(),
    ));

    let pools = [target("ml/llama-a", &[("app", "llama")], &[8000], None)];
    let pod_a = pod("p1", "ml", "10.0.0.1", &[("app", "llama")]);
    let pod_conflict = pod("p2", "ml", "10.0.0.2", &[("app", "llama")]);

    let rendered = render_with_recorder(|| {
        rt.block_on(reconcile_inference_pools(
            &pools,
            &[Arc::clone(&pod_a), Arc::clone(&pod_conflict)],
            host.as_ref(),
        ));
    });

    // Owned pool worker registered with pool label + provider="inference-pool".
    let w1 = host
        .registry
        .get_by_url("http://10.0.0.1:8000")
        .expect("pool worker registered");
    assert_eq!(
        w1.metadata()
            .spec
            .labels
            .get(INFERENCE_POOL_LABEL)
            .map(String::as_str),
        Some("ml/llama-a")
    );
    assert_eq!(
        w1.metadata()
            .spec
            .labels
            .get(DISCOVERY_PROVIDER_LABEL)
            .map(String::as_str),
        Some(INFERENCE_POOL_DISCOVERY_PROVIDER)
    );
    assert_eq!(
        w1.metadata()
            .spec
            .labels
            .get(DISCOVERY_ID_LABEL)
            .map(String::as_str),
        Some("ml/llama-a:uid-p1:8000")
    );

    // Foreign manual worker at 10.0.0.2 was NOT overwritten, and conflict skip recorded.
    let w2 = host
        .registry
        .get_by_url("http://10.0.0.2:8000")
        .expect("manual worker preserved");
    assert_eq!(
        w2.metadata().spec.labels.get("custom").map(String::as_str),
        Some("manual")
    );
    assert!(!w2
        .metadata()
        .spec
        .labels
        .contains_key(DISCOVERY_PROVIDER_LABEL));
    assert_metric(
        &rendered,
        "smg_discovery_skipped_total",
        &[r#"source="inference_pool""#, r#"reason="conflict""#],
        "1",
    );

    // Classic Kubernetes worker at 10.0.0.99 untouched.
    assert!(host.registry.get_by_url("http://10.0.0.99:8000").is_some());

    // 2. Pod becomes unready -> pool worker removed; classic K8s + manual stay.
    let mut unready = (*pod_a).clone();
    if let Some(status) = unready.status.as_mut() {
        status.conditions = None;
    }
    rt.block_on(reconcile_inference_pools(
        &pools,
        &[Arc::new(unready)],
        host.as_ref(),
    ));
    assert!(host.registry.get_by_url("http://10.0.0.1:8000").is_none());
    assert!(host.registry.get_by_url("http://10.0.0.99:8000").is_some());
    assert!(host.registry.get_by_url("http://10.0.0.2:8000").is_some());

    // 3. Re-add ready pod, then clear targets -> owned worker removed, foreign untouched.
    rt.block_on(reconcile_inference_pools(
        &pools,
        &[Arc::clone(&pod_a)],
        host.as_ref(),
    ));
    assert!(host.registry.get_by_url("http://10.0.0.1:8000").is_some());
    rt.block_on(reconcile_inference_pools(
        &[],
        &[Arc::clone(&pod_a)],
        host.as_ref(),
    ));
    assert!(host.registry.get_by_url("http://10.0.0.1:8000").is_none());
    assert!(host.registry.get_by_url("http://10.0.0.99:8000").is_some());
    assert!(host.registry.get_by_url("http://10.0.0.2:8000").is_some());
}

#[test]
fn tls_transport_projects_https_endpoints_and_tags_fingerprint_without_digest_label() {
    let digest = [
        0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32,
        0x10, 0xff, 0xee, 0xdd, 0xcc, 0xbb, 0xaa, 0x99, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22,
        0x11, 0x00,
    ];
    let tls_pool = target("ml/llama", &[("app", "llama")], &[8000], None)
        .with_transport(PoolTransport::Tls { digest });
    assert_eq!(tls_pool.transport(), &PoolTransport::Tls { digest });

    let pods = [
        pod("v4", "ml", "10.0.0.1", &[("app", "llama")]),
        pod("v6", "ml", "2001:db8::1", &[("app", "llama")]),
    ];
    let endpoints = project_inference_pool_endpoints(slice::from_ref(&tls_pool), &pods);
    assert_eq!(
        urls(&endpoints),
        ["https://10.0.0.1:8000", "https://[2001:db8::1]:8000"]
    );

    let workers = inference_pool_workers(endpoints);
    assert_eq!(workers.len(), 2);
    let expected_tag = "0123456789abcdeffedcba9876543210";
    for worker in &workers {
        assert_eq!(worker.transport_tag.as_deref(), Some(expected_tag));
        // No compatibility label carries any TLS policy digest.
        assert!(!worker
            .compat_labels
            .values()
            .any(|v| v.contains(expected_tag)));
        assert_eq!(worker.compat_labels.len(), 3);
    }

    // Rotating the policy digest moves the worker's fingerprint while keeping
    // the same endpoint and discovery_id, triggering an in-place Upsert.
    let mut rotated_digest = digest;
    rotated_digest[0] ^= 0x80;
    let rotated_pool =
        target("ml/llama", &[("app", "llama")], &[8000], None).with_transport(PoolTransport::Tls {
            digest: rotated_digest,
        });
    let rotated_workers = inference_pool_workers(project_inference_pool_endpoints(
        slice::from_ref(&rotated_pool),
        &pods,
    ));
    assert_eq!(workers[0].discovery_id, rotated_workers[0].discovery_id);
    assert_eq!(workers[0].endpoint, rotated_workers[0].endpoint);
    assert_ne!(workers[0].fingerprint(), rotated_workers[0].fingerprint());
}

#[test]
fn invalid_and_grpc_tls_transports_fail_closed_with_zero_endpoints() {
    let pods = [pod("p1", "ml", "10.0.0.1", &[("app", "llama")])];

    let invalid_http = target("ml/invalid", &[("app", "llama")], &[8000], None)
        .with_transport(PoolTransport::Invalid);
    assert!(project_inference_pool_endpoints(&[invalid_http], &pods).is_empty());

    let tls_grpc = target(
        "ml/grpc-tls",
        &[("app", "llama")],
        &[8000],
        Some(H2C_APP_PROTOCOL),
    )
    .with_transport(PoolTransport::Tls { digest: [0xaa; 32] });
    assert!(project_inference_pool_endpoints(&[tls_grpc], &pods).is_empty());

    // Defense in depth: manually constructed invalid or gRPC+TLS endpoints are
    // also rejected by inference_pool_workers.
    let bogus = vec![
        InferencePoolEndpoint {
            pool: key("ml/invalid"),
            pod_name: "p1".to_string(),
            pod_uid: "uid-p1".to_string(),
            ip: "10.0.0.1".parse().unwrap(),
            port: 8000,
            connection_mode: ConnectionMode::Http,
            transport: PoolTransport::Invalid,
        },
        InferencePoolEndpoint {
            pool: key("ml/grpc-tls"),
            pod_name: "p1".to_string(),
            pod_uid: "uid-p1".to_string(),
            ip: "10.0.0.1".parse().unwrap(),
            port: 8000,
            connection_mode: ConnectionMode::Grpc,
            transport: PoolTransport::Tls { digest: [0xbb; 32] },
        },
    ];
    assert!(inference_pool_workers(bogus).is_empty());
}

#[test]
fn reconcile_inference_pools_upserts_on_tls_rotation_and_removes_on_invalid_or_grpc_tls() {
    use smg_worker::jobs::WorkerRegistrationMode;

    use crate::{
        reconciler::{DISCOVERY_ID_LABEL, DISCOVERY_SPEC_HASH_LABEL},
        testing::{Queued, TestHost},
    };

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let (host, jobs) = TestHost::applying();
    let pod_a = pod("p1", "ml", "10.0.0.1", &[("app", "llama")]);

    let digest_v1 = [0x11; 32];
    let digest_v2 = [0x22; 32];
    let pool_v1 = target("ml/llama", &[("app", "llama")], &[8000], None)
        .with_transport(PoolTransport::Tls { digest: digest_v1 });
    let pool_v2 = target("ml/llama", &[("app", "llama")], &[8000], None)
        .with_transport(PoolTransport::Tls { digest: digest_v2 });

    // 1. Initial TLS registration registers https:// worker without any digest label.
    rt.block_on(reconcile_inference_pools(
        slice::from_ref(&pool_v1),
        slice::from_ref(&pod_a),
        host.as_ref(),
    ));
    let w1 = host
        .registry
        .get_by_url("https://10.0.0.1:8000")
        .expect("https worker registered");
    let hash_v1 = w1
        .metadata()
        .spec
        .labels
        .get(DISCOVERY_SPEC_HASH_LABEL)
        .cloned()
        .expect("spec hash label stamped");
    assert_eq!(
        w1.metadata()
            .spec
            .labels
            .get(DISCOVERY_ID_LABEL)
            .map(String::as_str),
        Some("ml/llama:uid-p1:8000")
    );
    assert!(!w1
        .metadata()
        .spec
        .labels
        .values()
        .any(|v| v.contains("1111111111111111")));

    // 2. Rotating TLS digest emits an in-place Upsert (no remove job) carrying
    //    the expected policy digest and updates spec hash.
    let initial_jobs = jobs.queued();
    let before_count = initial_jobs.len();
    assert_eq!(before_count, 1);
    assert!(matches!(
        &initial_jobs[0],
        Queued::Add {
            mode: WorkerRegistrationMode::CreateOnly,
            expected_pool_tls_digest: Some(d),
            ..
        } if *d == digest_v1
    ));
    rt.block_on(reconcile_inference_pools(
        slice::from_ref(&pool_v2),
        slice::from_ref(&pod_a),
        host.as_ref(),
    ));
    let queued = jobs.queued();
    let rotated_jobs = &queued[before_count..];
    assert_eq!(rotated_jobs.len(), 1, "rotation must submit one Upsert job");
    assert!(matches!(
        &rotated_jobs[0],
        Queued::Add {
            mode: WorkerRegistrationMode::Upsert,
            expected_pool_tls_digest: Some(d),
            ..
        } if *d == digest_v2
    ));
    let w2 = host
        .registry
        .get_by_url("https://10.0.0.1:8000")
        .expect("https worker updated in place");
    let hash_v2 = w2
        .metadata()
        .spec
        .labels
        .get(DISCOVERY_SPEC_HASH_LABEL)
        .cloned()
        .expect("updated spec hash");
    assert_ne!(hash_v1, hash_v2);

    // 3. Policy becomes Invalid -> owned https worker removed (fail closed).
    let pool_invalid = target("ml/llama", &[("app", "llama")], &[8000], None)
        .with_transport(PoolTransport::Invalid);
    rt.block_on(reconcile_inference_pools(
        slice::from_ref(&pool_invalid),
        slice::from_ref(&pod_a),
        host.as_ref(),
    ));
    assert!(host.registry.get_by_url("https://10.0.0.1:8000").is_none());

    // 4. Plaintext gRPC pool transitions to TLS -> fails closed and removes grpc:// worker.
    let grpc_plain = target(
        "ml/llama",
        &[("app", "llama")],
        &[8000],
        Some(H2C_APP_PROTOCOL),
    );
    rt.block_on(reconcile_inference_pools(
        slice::from_ref(&grpc_plain),
        slice::from_ref(&pod_a),
        host.as_ref(),
    ));
    assert!(host.registry.get_by_url("grpc://10.0.0.1:8000").is_some());

    let grpc_tls = target(
        "ml/llama",
        &[("app", "llama")],
        &[8000],
        Some(H2C_APP_PROTOCOL),
    )
    .with_transport(PoolTransport::Tls { digest: digest_v1 });
    rt.block_on(reconcile_inference_pools(
        slice::from_ref(&grpc_tls),
        slice::from_ref(&pod_a),
        host.as_ref(),
    ));
    assert!(host.registry.get_by_url("grpc://10.0.0.1:8000").is_none());
}

#[test]
fn inference_pool_http_to_https_transition_uses_create_only_not_upsert() {
    use smg_worker::jobs::WorkerRegistrationMode;

    use crate::testing::{Queued, TestHost};

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let (host, jobs) = TestHost::applying();
    let pod_a = pod("p1", "ml", "10.0.0.1", &[("app", "llama")]);
    let digest_v1 = [0x33u8; 32];

    // 1. Register discovery-owned plaintext http:// worker first.
    let pool_plain = target("ml/llama", &[("app", "llama")], &[8000], None);
    rt.block_on(reconcile_inference_pools(
        slice::from_ref(&pool_plain),
        slice::from_ref(&pod_a),
        host.as_ref(),
    ));
    assert!(host.registry.get_by_url("http://10.0.0.1:8000").is_some());

    // 2. Pass 1 of http:// -> https:// transition at the same EndpointKey
    //    (10.0.0.1:8000): submits https://10.0.0.1:8000 with CreateOnly (NOT
    //    Upsert), because the exact URL https://10.0.0.1:8000 is not yet owned
    //    by discovery (so a concurrent manual registration at https:// cannot
    //    be overwritten at commit time).
    let before = jobs.queued().len();
    let pool_tls = target("ml/llama", &[("app", "llama")], &[8000], None)
        .with_transport(PoolTransport::Tls { digest: digest_v1 });
    rt.block_on(reconcile_inference_pools(
        slice::from_ref(&pool_tls),
        slice::from_ref(&pod_a),
        host.as_ref(),
    ));
    let queued = jobs.queued();
    let transition_jobs = &queued[before..];
    assert_eq!(transition_jobs.len(), 1);
    assert!(
        matches!(
            &transition_jobs[0],
            Queued::Add {
                spec,
                mode: WorkerRegistrationMode::CreateOnly,
                expected_pool_tls_digest: Some(d),
                ..
            } if spec.url == "https://10.0.0.1:8000" && *d == digest_v1
        ),
        "http:// -> https:// transition must use CreateOnly with expected digest, got {transition_jobs:?}"
    );
    assert!(host.registry.get_by_url("https://10.0.0.1:8000").is_some());

    // 3. Pass 2 once https://10.0.0.1:8000 is current removes the stale
    //    http://10.0.0.1:8000 sibling left behind by the scheme change.
    let before_cleanup = jobs.queued().len();
    rt.block_on(reconcile_inference_pools(
        slice::from_ref(&pool_tls),
        slice::from_ref(&pod_a),
        host.as_ref(),
    ));
    let queued = jobs.queued();
    let cleanup_jobs = &queued[before_cleanup..];
    assert!(
        cleanup_jobs
            .iter()
            .any(|j| matches!(j, Queued::Remove { url, .. } if url == "10.0.0.1:8000")),
        "expected Remove job for stale http:// sibling, got {cleanup_jobs:?}"
    );
    assert!(
        host.registry.get_by_url("http://10.0.0.1:8000").is_none(),
        "stale http:// sibling must be removed once https:// is current"
    );
    assert!(host.registry.get_by_url("https://10.0.0.1:8000").is_some());

    // 4. Subsequent TLS digest rotation at the SAME exact https:// URL uses Upsert.
    let before_rotate = jobs.queued().len();
    let digest_v2 = [0x44u8; 32];
    let pool_tls_v2 = target("ml/llama", &[("app", "llama")], &[8000], None)
        .with_transport(PoolTransport::Tls { digest: digest_v2 });
    rt.block_on(reconcile_inference_pools(
        slice::from_ref(&pool_tls_v2),
        slice::from_ref(&pod_a),
        host.as_ref(),
    ));
    let queued = jobs.queued();
    let rotate_jobs = &queued[before_rotate..];
    assert_eq!(rotate_jobs.len(), 1);
    assert!(
        matches!(
            &rotate_jobs[0],
            Queued::Add {
                spec,
                mode: WorkerRegistrationMode::Upsert,
                expected_pool_tls_digest: Some(d),
                ..
            } if spec.url == "https://10.0.0.1:8000" && *d == digest_v2
        ),
        "in-place TLS rotation at the same https:// URL must use Upsert, got {rotate_jobs:?}"
    );
}
