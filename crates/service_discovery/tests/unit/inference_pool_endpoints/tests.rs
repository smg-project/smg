use std::{slice, sync::Arc};

use k8s_openapi::{
    api::{
        core::v1::ObjectReference,
        discovery::v1::{Endpoint, EndpointConditions, EndpointPort, EndpointSlice},
    },
    apimachinery::pkg::apis::meta::v1::{LabelSelector, ObjectMeta, Time},
};
use openai_protocol::worker::{ConnectionMode, WorkerType};
use smg_worker::inference_pool::{InferencePoolKey, INFERENCE_POOL_LABEL};

use super::*;
use crate::{
    endpoint_slice::{EndpointSliceStore, SERVICE_NAME_LABEL},
    label_selector::LabelSelectorMatcher,
    reconciler::DesiredState,
};

fn key(value: &str) -> InferencePoolKey {
    InferencePoolKey::parse(value).unwrap()
}

fn make_slice(
    name: &str,
    namespace: &str,
    labels: &[(&str, &str)],
    address_type: &str,
    endpoints: Vec<Endpoint>,
    ports: &[(&str, i32)],
) -> Arc<EndpointSlice> {
    Arc::new(EndpointSlice {
        address_type: address_type.to_string(),
        endpoints,
        metadata: ObjectMeta {
            name: Some(name.to_string()),
            namespace: Some(namespace.to_string()),
            labels: Some(
                labels
                    .iter()
                    .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                    .collect(),
            ),
            ..Default::default()
        },
        ports: Some(
            ports
                .iter()
                .map(|(port_name, number)| EndpointPort {
                    name: (!port_name.is_empty()).then(|| (*port_name).to_string()),
                    port: Some(*number),
                    protocol: Some("TCP".to_string()),
                    app_protocol: None,
                })
                .collect(),
        ),
    })
}

fn ep(
    addresses: &[&str],
    ready: Option<bool>,
    terminating: Option<bool>,
    pod: Option<&str>,
) -> Endpoint {
    Endpoint {
        addresses: addresses.iter().map(|a| (*a).to_string()).collect(),
        conditions: Some(EndpointConditions {
            ready,
            serving: None,
            terminating,
        }),
        target_ref: pod.map(|name| ObjectReference {
            kind: Some("Pod".to_string()),
            name: Some(name.to_string()),
            uid: Some(format!("uid-{name}")),
            ..Default::default()
        }),
        ..Default::default()
    }
}

#[test]
fn projects_ipv4_ipv6_and_fqdn_from_snapshot_and_slices() {
    let slices = vec![
        make_slice(
            "s-v4",
            "ml",
            &[(SERVICE_NAME_LABEL, "llama-svc")],
            "IPv4",
            vec![
                ep(&["10.0.0.1"], Some(true), None, Some("pod-a")),
                ep(&["10.0.0.2"], Some(false), None, None),
                ep(&["10.0.0.3"], None, Some(true), None),
            ],
            &[("http", 8000), ("metrics", 9090)],
        ),
        make_slice(
            "s-v6",
            "ml",
            &[(SERVICE_NAME_LABEL, "llama-svc")],
            "IPv6",
            vec![ep(&["2001:db8::1"], None, None, None)],
            &[("http", 8000)],
        ),
        make_slice(
            "s-fqdn",
            "ml",
            &[(SERVICE_NAME_LABEL, "llama-svc")],
            "FQDN",
            vec![ep(&["Node-01.Rdma.Internal"], Some(true), None, None)],
            &[("http", 8000)],
        ),
        // Different namespace must be excluded.
        make_slice(
            "s-other-ns",
            "other",
            &[(SERVICE_NAME_LABEL, "llama-svc")],
            "IPv4",
            vec![ep(&["10.9.9.9"], Some(true), None, None)],
            &[("http", 8000)],
        ),
    ];

    let target = InferencePoolSliceTarget::for_service(
        key("ml/llama"),
        "llama-svc",
        Some("http"),
        Some(H2C_APP_PROTOCOL),
    )
    .unwrap();
    assert_eq!(target.connection_mode(), ConnectionMode::Grpc);
    assert_eq!(target.port_name(), Some("http"));

    let store = EndpointSliceStore::new();
    for slice in &slices {
        store.apply(slice);
    }
    let from_snap = project_endpoints_from_snapshot(slice::from_ref(&target), &store.snapshot());
    let from_slices = project_endpoints_from_slices(slice::from_ref(&target), &slices);
    assert_eq!(from_snap, from_slices);

    let urls: Vec<String> = from_slices
        .iter()
        .map(InferencePoolSliceEndpoint::url)
        .collect();
    assert_eq!(
        urls,
        [
            "grpc://10.0.0.1:8000",
            "grpc://[2001:db8::1]:8000",
            "grpc://node-01.rdma.internal:8000",
        ]
    );

    let workers = inference_pool_slice_workers(from_slices);
    let desired = DesiredState::from_workers(workers);
    assert_eq!(desired.workers.len(), 3);
    let pod_worker = desired
        .workers
        .values()
        .find(|w| w.endpoint.render() == "grpc://10.0.0.1:8000")
        .unwrap();
    assert_eq!(pod_worker.compat_labels[INFERENCE_POOL_LABEL], "ml/llama");
    assert_eq!(pod_worker.compat_labels[POD_NAME_LABEL], "pod-a");
    assert_eq!(pod_worker.compat_labels[POD_UID_LABEL], "uid-pod-a");
    assert_eq!(pod_worker.discovery_id, "ml/llama:uid-pod-a:10.0.0.1:8000");
    let ownerless = desired
        .workers
        .values()
        .find(|w| w.endpoint.render() == "grpc://node-01.rdma.internal:8000")
        .unwrap();
    assert_eq!(
        ownerless.discovery_id,
        "ml/llama:node-01.rdma.internal:8000"
    );
    assert!(!ownerless.compat_labels.contains_key(POD_UID_LABEL));
}

fn llama_service_slice(
    name: &str,
    endpoints: Vec<Endpoint>,
    ports: &[(&str, i32)],
) -> Arc<EndpointSlice> {
    make_slice(
        name,
        "ml",
        &[(SERVICE_NAME_LABEL, "llama-svc")],
        "IPv4",
        endpoints,
        ports,
    )
}

fn urls_of(endpoints: &[InferencePoolSliceEndpoint]) -> Vec<String> {
    endpoints
        .iter()
        .map(InferencePoolSliceEndpoint::url)
        .collect()
}

#[test]
fn ports_are_selected_by_number_or_name_and_default_to_the_unnamed_port() {
    let slices = vec![
        llama_service_slice(
            "s-named",
            vec![ep(&["10.0.0.1"], Some(true), None, Some("pod-a"))],
            &[("http", 8000), ("metrics", 9090)],
        ),
        llama_service_slice(
            "s-unnamed",
            vec![ep(&["10.0.0.2"], Some(true), None, Some("pod-b"))],
            &[("", 8000)],
        ),
    ];
    let store = EndpointSliceStore::new();
    for slice in &slices {
        store.apply(slice);
    }
    let both = |target: &InferencePoolSliceTarget| {
        let from_slices = project_endpoints_from_slices(slice::from_ref(target), &slices);
        let from_snap = project_endpoints_from_snapshot(slice::from_ref(target), &store.snapshot());
        assert_eq!(from_snap, from_slices);
        urls_of(&from_slices)
    };

    // No name and no number: only the unnamed port, never the metrics port.
    let unnamed =
        InferencePoolSliceTarget::for_service(key("ml/llama"), "llama-svc", None, None).unwrap();
    assert_eq!(both(&unnamed), ["http://10.0.0.2:8000"]);

    // Target port numbers select across names.
    let by_number = InferencePoolSliceTarget::for_service(key("ml/llama"), "llama-svc", None, None)
        .unwrap()
        .with_target_ports(&[8000, 8000])
        .unwrap();
    assert_eq!(by_number.target_ports(), [8000]);
    assert_eq!(
        both(&by_number),
        ["http://10.0.0.1:8000", "http://10.0.0.2:8000"]
    );

    // A name and a number must both match.
    let named =
        InferencePoolSliceTarget::for_service(key("ml/llama"), "llama-svc", Some("http"), None)
            .unwrap()
            .with_target_ports(&[8000, 9090])
            .unwrap();
    assert_eq!(both(&named), ["http://10.0.0.1:8000"]);
    let mismatched =
        InferencePoolSliceTarget::for_service(key("ml/llama"), "llama-svc", Some("metrics"), None)
            .unwrap()
            .with_target_ports(&[8000])
            .unwrap();
    assert!(both(&mismatched).is_empty());

    assert_eq!(
        InferencePoolSliceTarget::for_service(key("ml/llama"), "llama-svc", None, None)
            .unwrap()
            .with_target_ports(&[8000, 0]),
        Err(InferencePoolSliceError::InvalidTargetPorts)
    );
}

#[test]
fn snapshot_skips_role_selector_targets_and_deleted_slices() {
    let decode = llama_service_slice(
        "s-decode",
        vec![ep(&["10.0.0.1"], Some(true), None, None)],
        &[("", 8000)],
    );
    let store = EndpointSliceStore::new();
    store.apply(&decode);

    let plain =
        InferencePoolSliceTarget::for_service(key("ml/plain"), "llama-svc", None, None).unwrap();
    // An empty matcher is ignored by `worker_type_for` and must not cause the
    // snapshot path to drop the target.
    let empty_role =
        InferencePoolSliceTarget::for_service(key("ml/empty-role"), "llama-svc", None, None)
            .unwrap()
            .with_role_selectors(RoleSelectors {
                encode: None,
                prefill: Some(LabelSelectorMatcher::new(&LabelSelector::default()).unwrap()),
                decode: None,
            });
    let roles = InferencePoolSliceTarget::for_service(key("ml/roles"), "llama-svc", None, None)
        .unwrap()
        .with_role_selectors(RoleSelectors {
            encode: None,
            prefill: None,
            decode: Some(
                LabelSelectorMatcher::from_match_labels([(SERVICE_NAME_LABEL, "llama-svc")])
                    .unwrap(),
            ),
        });
    let targets = [plain, empty_role, roles];

    let from_snap = project_endpoints_from_snapshot(&targets, &store.snapshot());
    assert_eq!(
        from_snap
            .iter()
            .map(|e| (e.pool.to_string(), e.url(), e.worker_type))
            .collect::<Vec<_>>(),
        [
            (
                "ml/empty-role".to_string(),
                "http://10.0.0.1:8000".to_string(),
                WorkerType::Regular
            ),
            (
                "ml/plain".to_string(),
                "http://10.0.0.1:8000".to_string(),
                WorkerType::Regular
            ),
        ]
    );

    let from_slices = project_endpoints_from_slices(&targets, slice::from_ref(&decode));
    assert_eq!(from_slices.len(), 3);
    assert_eq!(from_slices[0].pool, key("ml/empty-role"));
    assert_eq!(from_slices[0].worker_type, WorkerType::Regular);
    assert_eq!(from_slices[1].pool, key("ml/plain"));
    assert_eq!(from_slices[1].worker_type, WorkerType::Regular);
    assert_eq!(from_slices[2].pool, key("ml/roles"));
    assert_eq!(from_slices[2].worker_type, WorkerType::Decode);

    // Shadow reporting flags the later pools that collide with `ml/empty-role`
    // on the same `(address, port)` before `DesiredState` deduplicates them.
    let shadowed = shadowed_inference_pool_slice_endpoints(&from_slices);
    assert_eq!(shadowed.len(), 2);
    assert_eq!(shadowed[0].endpoint.pool, key("ml/plain"));
    assert_eq!(shadowed[0].kept_by, key("ml/empty-role"));
    assert_eq!(shadowed[1].endpoint.pool, key("ml/roles"));
    assert_eq!(shadowed[1].kept_by, key("ml/empty-role"));

    // A slice being deleted drops out of both paths.
    let mut deleting = (*decode).clone();
    deleting.metadata.deletion_timestamp = Some(Time(Default::default()));
    store.apply(&deleting);
    assert!(project_endpoints_from_snapshot(&targets, &store.snapshot()).is_empty());
    assert!(project_endpoints_from_slices(&targets, &[Arc::new(deleting)]).is_empty());
}

#[test]
fn a_shared_address_takes_the_first_slice_by_name_but_orders_by_address() {
    let slices = vec![
        make_slice(
            "s-b-prefill",
            "ml",
            &[("pool", "pd"), ("role", "prefill")],
            "IPv4",
            vec![
                ep(&["10.0.0.1"], Some(true), None, Some("pod-p")),
                ep(&["10.0.0.3"], Some(true), None, Some("pod-q")),
            ],
            &[("", 8000)],
        ),
        make_slice(
            "s-a-decode",
            "ml",
            &[("pool", "pd"), ("role", "decode")],
            "IPv4",
            vec![
                ep(&["10.0.0.2"], Some(true), None, Some("pod-d")),
                ep(&["10.0.0.3"], Some(true), None, Some("pod-r")),
            ],
            &[("", 8000)],
        ),
    ];
    let target = InferencePoolSliceTarget::for_selector(
        key("ml/pd"),
        LabelSelectorMatcher::from_match_labels([("pool", "pd")]).unwrap(),
        None,
        None,
    )
    .unwrap()
    .with_role_selectors(RoleSelectors {
        encode: None,
        prefill: Some(LabelSelectorMatcher::from_match_labels([("role", "prefill")]).unwrap()),
        decode: Some(LabelSelectorMatcher::from_match_labels([("role", "decode")]).unwrap()),
    });
    let projected = project_endpoints_from_slices(&[target], &slices);
    assert_eq!(
        projected
            .iter()
            .map(|e| (e.url(), e.worker_type, e.target_pod.clone().unwrap()))
            .collect::<Vec<_>>(),
        [
            (
                "http://10.0.0.1:8000".to_string(),
                WorkerType::Prefill,
                "pod-p".to_string()
            ),
            (
                "http://10.0.0.2:8000".to_string(),
                WorkerType::Decode,
                "pod-d".to_string()
            ),
            // `s-a-decode` sorts before `s-b-prefill`, so it wins 10.0.0.3.
            (
                "http://10.0.0.3:8000".to_string(),
                WorkerType::Decode,
                "pod-r".to_string()
            ),
        ]
    );
}

#[test]
fn a_pod_recreated_at_the_same_address_is_a_new_instance() {
    let target =
        InferencePoolSliceTarget::for_service(key("ml/llama"), "llama-svc", None, None).unwrap();
    let mut old = ep(&["10.0.0.1"], Some(true), None, Some("pod-a"));
    let mut new = old.clone();
    if let Some(r) = old.target_ref.as_mut() {
        r.uid = Some("uid-old".to_string());
    }
    if let Some(r) = new.target_ref.as_mut() {
        r.uid = Some("uid-new".to_string());
    }
    let id = |endpoint: Endpoint| {
        let projected = project_endpoints_from_slices(
            slice::from_ref(&target),
            &[llama_service_slice("s", vec![endpoint], &[("", 8000)])],
        );
        let workers = inference_pool_slice_workers(projected);
        assert_eq!(workers.len(), 1);
        workers[0].discovery_id.clone()
    };
    assert_eq!(id(old), "ml/llama:uid-old:10.0.0.1:8000");
    assert_eq!(id(new), "ml/llama:uid-new:10.0.0.1:8000");
}

#[test]
fn selector_source_maps_roles_ignores_terminating_slices_and_orders_deterministically() {
    let mut terminating = (*make_slice(
        "s-term",
        "ml",
        &[("pool", "pd"), ("role", "decode")],
        "IPv4",
        vec![ep(&["10.0.0.9"], Some(true), None, None)],
        &[("", 8000)],
    ))
    .clone();
    terminating.metadata.deletion_timestamp = Some(Time(Default::default()));

    let slices = vec![
        make_slice(
            "s-decode",
            "ml",
            &[("pool", "pd"), ("role", "decode")],
            "IPv4",
            vec![ep(&["10.0.0.2"], Some(true), None, None)],
            &[("", 8000)],
        ),
        make_slice(
            "s-prefill",
            "ml",
            &[("pool", "pd"), ("role", "prefill")],
            "FQDN",
            vec![ep(&["prefill-0.cluster.local"], Some(true), None, None)],
            &[("", 8000)],
        ),
        Arc::new(terminating),
    ];

    let roles = RoleSelectors {
        encode: None,
        prefill: Some(LabelSelectorMatcher::from_match_labels([("role", "prefill")]).unwrap()),
        decode: Some(LabelSelectorMatcher::from_match_labels([("role", "decode")]).unwrap()),
    };
    let zeta = InferencePoolSliceTarget::for_selector(
        key("ml/zeta"),
        LabelSelectorMatcher::from_match_labels([("pool", "pd")]).unwrap(),
        None,
        Some(HTTP_APP_PROTOCOL),
    )
    .unwrap()
    .with_role_selectors(roles);
    let alpha = InferencePoolSliceTarget::for_selector(
        key("ml/alpha"),
        LabelSelectorMatcher::from_match_labels([("pool", "pd")]).unwrap(),
        None,
        None,
    )
    .unwrap();

    // Out-of-order targets sort deterministically by pool key (`ml/alpha` before `ml/zeta`).
    let projected = project_endpoints_from_slices(&[zeta.clone(), alpha], &slices);
    assert_eq!(projected[0].pool, key("ml/alpha"));
    assert_eq!(projected[2].pool, key("ml/zeta"));

    let zeta_only = project_endpoints_from_slices(&[zeta], &slices);
    assert_eq!(zeta_only.len(), 2);
    assert_eq!(zeta_only[0].url(), "http://10.0.0.2:8000");
    assert_eq!(zeta_only[0].worker_type, WorkerType::Decode);
    assert_eq!(zeta_only[1].url(), "http://prefill-0.cluster.local:8000");
    assert_eq!(zeta_only[1].worker_type, WorkerType::Prefill);
}

#[test]
fn invalid_slice_targets_fail_closed() {
    assert_eq!(
        InferencePoolSliceTarget::for_service(key("ml/p"), "", None, None),
        Err(InferencePoolSliceError::EmptyServiceName)
    );
    assert_eq!(
        InferencePoolSliceTarget::for_selector(
            key("ml/p"),
            LabelSelectorMatcher::new(&LabelSelector::default()).unwrap(),
            None,
            None
        ),
        Err(InferencePoolSliceError::EmptySelector)
    );
    assert_eq!(
        InferencePoolSliceTarget::for_service(key("ml/p"), "svc", None, Some("kubernetes.io/ws")),
        Err(InferencePoolSliceError::UnsupportedAppProtocol(
            "kubernetes.io/ws".to_string()
        ))
    );
}
