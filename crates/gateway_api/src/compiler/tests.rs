use std::sync::Arc;

use http::{HeaderMap, Method};
use k8s_openapi::{
    apimachinery::pkg::apis::meta::v1::{Condition, Time},
    jiff::Timestamp,
};

use super::*;
use crate::matcher::{AppProtocol, BackendSelection, BackendTarget};

const CLASS: &str = "
metadata: {name: smg, generation: 1}
spec: {controllerName: smg.ai/gateway-controller}";

const GATEWAY: &str = "
metadata: {name: gw, namespace: ml, generation: 2}
spec:
  gatewayClassName: smg
  listeners:
  - {name: http, port: 80, protocol: HTTP}";

const POOL: &str = "
metadata: {name: llama, namespace: ml, generation: 3}
spec:
  selector: {matchLabels: {app: llama}}
  targetPorts: [{number: 8000}]";

const ROUTE: &str = "
metadata: {name: chat, namespace: ml, generation: 4}
spec:
  parentRefs: [{name: gw}]
  rules:
  - matches: [{path: {value: /v1}}]
    backendRefs:
    - {group: inference.networking.k8s.io, kind: InferencePool, name: llama}";

fn obj<K: serde::de::DeserializeOwned>(yaml: &str) -> Arc<K> {
    Arc::new(serde_yaml::from_str(yaml).unwrap())
}

fn now() -> Time {
    Time(Timestamp::from_second(1_700_000_000).unwrap())
}

struct Fixture {
    config: CompilerConfig,
    inputs: GatewayInputs,
}

impl Fixture {
    fn new() -> Self {
        Self {
            config: CompilerConfig::default(),
            inputs: GatewayInputs {
                gateway_classes: vec![obj(CLASS)],
                gateways: vec![obj(GATEWAY)],
                http_routes: vec![obj(ROUTE)],
                inference_pools: vec![obj(POOL)],
                reference_grants: Vec::new(),
                backend_tls_policies: Vec::new(),
                secrets: Vec::new(),
                config_maps: Vec::new(),
                namespace_labels: BTreeMap::new(),
            },
        }
    }

    fn compile(&self) -> CompiledGatewayState {
        compile(&self.config, &self.inputs, &now())
    }
}

fn cond<'a>(conditions: &'a [Condition], type_: &str) -> &'a Condition {
    conditions
        .iter()
        .find(|c| c.type_ == type_)
        .unwrap_or_else(|| panic!("no {type_} condition"))
}

fn assert_cond(conditions: &[Condition], type_: &str, status: &str, reason: &str) {
    let c = cond(conditions, type_);
    assert_eq!(
        (c.status.as_str(), c.reason.as_str()),
        (status, reason),
        "{type_}: {}",
        c.message
    );
}

fn route_conditions(state: &CompiledGatewayState, route: &str) -> Vec<Condition> {
    let parents = &state.status.http_routes[&ObjectKey::new("ml", route)];
    assert_eq!(parents.len(), 1);
    assert_eq!(parents[0].controller_name, SMG_CONTROLLER_NAME);
    parents[0].conditions.clone()
}

fn select(state: &CompiledGatewayState, path: &str) -> Option<String> {
    let m = state.match_request(80, "any.host", &Method::GET, path, None, &HeaderMap::new())?;
    Some(match m.rule.backends.select(0) {
        BackendSelection::Target(t) => t.key().to_string(),
        BackendSelection::Invalid => "500:invalid".to_owned(),
        BackendSelection::NoBackend => "500:none".to_owned(),
    })
}

#[test]
fn accepted_chain_routes_to_a_native_pool() {
    let state = Fixture::new().compile();

    let class = &state.status.gateway_classes["smg"];
    assert_cond(
        class.conditions.as_deref().unwrap(),
        types::ACCEPTED,
        "True",
        reasons::ACCEPTED,
    );
    // Default config has `config_maps_watched = false`, so frontend client
    // cert validation is not advertised until ConfigMap watching is enabled.
    let features: Vec<&str> = class
        .supported_features
        .iter()
        .map(|f| f.name.as_str())
        .collect();
    assert_eq!(features, vec!["Gateway", "HTTPRoute", "ReferenceGrant"]);

    // Watching only ConfigMaps advertises frontend client-cert validation
    // without claiming BackendTLSPolicy support.
    let mut cm_only = Fixture::new();
    cm_only.config.config_maps_watched = true;
    cm_only.config.backend_tls_policies_watched = false;
    let cm_only_features: Vec<String> = cm_only.compile().status.gateway_classes["smg"]
        .supported_features
        .iter()
        .map(|f| f.name.clone())
        .collect();
    assert_eq!(
        cm_only_features,
        vec![
            "Gateway",
            "GatewayFrontendClientCertificateValidation",
            "HTTPRoute",
            "ReferenceGrant",
        ]
    );

    // Watching both ConfigMaps and BackendTLSPolicies advertises both features.
    let mut watched = Fixture::new();
    watched.config.config_maps_watched = true;
    watched.config.backend_tls_policies_watched = true;
    let watched_features: Vec<String> = watched.compile().status.gateway_classes["smg"]
        .supported_features
        .iter()
        .map(|f| f.name.clone())
        .collect();
    assert_eq!(
        watched_features,
        vec![
            "BackendTLSPolicy",
            "Gateway",
            "GatewayFrontendClientCertificateValidation",
            "HTTPRoute",
            "ReferenceGrant",
        ]
    );
    assert!(
        !watched_features
            .iter()
            .any(|f| f == "GatewayFrontendClientCertificateValidationInsecureFallback"),
        "InsecureFallback must not be advertised in {watched_features:?}"
    );
    assert_eq!(
        cond(class.conditions.as_deref().unwrap(), types::ACCEPTED).observed_generation,
        Some(1)
    );

    let gw = &state.status.gateways[&ObjectKey::new("ml", "gw")];
    let gw_conditions = gw.conditions.as_deref().unwrap();
    assert_cond(gw_conditions, types::ACCEPTED, "True", reasons::ACCEPTED);
    assert_cond(
        gw_conditions,
        types::PROGRAMMED,
        "True",
        reasons::PROGRAMMED,
    );
    let listener = &gw.listeners.as_ref().unwrap()[0];
    assert_eq!(listener.attached_routes, 1);
    assert_eq!(listener.supported_kinds[0].kind, "HTTPRoute");
    assert_cond(
        &listener.conditions,
        types::PROGRAMMED,
        "True",
        reasons::PROGRAMMED,
    );
    assert_cond(
        &listener.conditions,
        types::CONFLICTED,
        "False",
        reasons::NO_CONFLICTS,
    );

    let route = route_conditions(&state, "chat");
    assert_cond(&route, types::ACCEPTED, "True", reasons::ACCEPTED);
    assert_cond(&route, types::RESOLVED_REFS, "True", reasons::RESOLVED_REFS);
    assert_eq!(cond(&route, types::ACCEPTED).observed_generation, Some(4));

    let m = state
        .match_request(
            80,
            "x",
            &Method::POST,
            "/v1/chat/completions",
            None,
            &HeaderMap::new(),
        )
        .unwrap();
    let BackendSelection::Target(BackendTarget::InferencePool {
        namespace,
        name,
        app_protocol,
        ..
    }) = m.rule.backends.select(0)
    else {
        panic!("pool target expected");
    };
    assert_eq!(
        (namespace.as_str(), name.as_str(), *app_protocol),
        ("ml", "llama", AppProtocol::Http)
    );
    assert_eq!(select(&state, "/v2"), None);

    let pool = &state.inference_pools[&ObjectKey::new("ml", "llama")];
    assert_eq!(pool.target_ports, vec![8000]);
    assert!(pool.referenced_by.contains(&ObjectKey::new("ml", "gw")));
    let pool_status = &state.status.inference_pools[&ObjectKey::new("ml", "llama")];
    assert_eq!(pool_status[0].parent_ref.name, "gw");
    assert_cond(
        &pool_status[0].conditions,
        types::ACCEPTED,
        "True",
        reasons::ACCEPTED,
    );
    assert_eq!(state.listener_ports(), vec![80]);
}

#[test]
fn classes_of_other_controllers_are_ignored() {
    let mut f = Fixture::new();
    f.inputs.gateway_classes = vec![obj(
        "metadata: {name: smg}\nspec: {controllerName: example.net/other}",
    )];
    let state = f.compile();
    assert!(state.status.gateway_classes.is_empty());
    assert!(state.status.gateways.is_empty());
    assert!(state.status.http_routes.is_empty());
    assert!(state.status.inference_pools.is_empty());
    assert!(state.routes.listeners().is_empty());
    // The pool is valid, but no Gateway of ours routes to it, so it is not
    // served: it may belong to another implementation.
    assert!(state.inference_pools.is_empty());
}

#[test]
fn unrouted_pools_are_not_served() {
    let mut f = Fixture::new();
    f.inputs.inference_pools.push(obj("
metadata: {name: unrouted, namespace: ml}
spec:
  selector: {matchLabels: {app: other}}
  targetPorts: [{number: 8000}]"));
    let state = f.compile();
    assert!(state
        .inference_pools
        .contains_key(&ObjectKey::new("ml", "llama")));
    assert!(!state
        .inference_pools
        .contains_key(&ObjectKey::new("ml", "unrouted")));
    assert!(!state
        .status
        .inference_pools
        .contains_key(&ObjectKey::new("ml", "unrouted")));
}

#[test]
fn classes_with_parameters_are_refused() {
    let mut f = Fixture::new();
    f.inputs.gateway_classes = vec![obj("
metadata: {name: smg, generation: 1}
spec:
  controllerName: smg.ai/gateway-controller
  parametersRef: {group: example.net, kind: Config, name: tuned}")];
    let state = f.compile();
    let class = &state.status.gateway_classes["smg"];
    assert_cond(
        class.conditions.as_deref().unwrap(),
        types::ACCEPTED,
        "False",
        reasons::INVALID_PARAMETERS,
    );
    // The class's Gateways are reported as rejected, their routes receive
    // Accepted=False (replacing any stale Accepted=True), and nothing is served.
    let gw = &state.status.gateways[&ObjectKey::new("ml", "gw")];
    assert_cond(
        gw.conditions.as_deref().unwrap(),
        types::ACCEPTED,
        "False",
        reasons::INVALID_PARAMETERS,
    );
    assert_cond(
        gw.conditions.as_deref().unwrap(),
        types::PROGRAMMED,
        "False",
        reasons::INVALID,
    );
    assert_eq!(gw.addresses, None);
    let route = route_conditions(&state, "chat");
    assert_cond(
        &route,
        types::ACCEPTED,
        "False",
        reasons::NO_MATCHING_PARENT,
    );
    assert!(state.routes.listeners().is_empty());
    assert!(state.inference_pools.is_empty());
}

#[test]
fn cross_namespace_backends_are_refused_and_answer_500() {
    let mut f = Fixture::new();
    f.inputs.http_routes = vec![obj("
metadata: {name: chat, namespace: ml}
spec:
  parentRefs: [{name: gw}]
  rules:
  - backendRefs:
    - {name: other, namespace: elsewhere, port: 80, weight: 1}
    - {name: local, port: 80, weight: 1}")];
    let state = f.compile();
    let route = route_conditions(&state, "chat");
    assert_cond(&route, types::ACCEPTED, "True", reasons::ACCEPTED);
    assert_cond(
        &route,
        types::RESOLVED_REFS,
        "False",
        reasons::REF_NOT_PERMITTED,
    );
    let m = state
        .match_request(80, "x", &Method::GET, "/", None, &HeaderMap::new())
        .unwrap();
    assert_eq!(m.rule.backends.select(0), BackendSelection::Invalid);
    assert!(
        matches!(m.rule.backends.select(1), BackendSelection::Target(t) if t.key().name == "local")
    );
}

#[test]
fn invalid_backend_kinds_and_missing_pools_do_not_resolve() {
    let mut f = Fixture::new();
    f.inputs.http_routes = vec![obj("
metadata: {name: chat, namespace: ml}
spec:
  parentRefs: [{name: gw}]
  rules:
  - matches: [{path: {type: Exact, value: /invalid}}]
    backendRefs: [{group: example.net, kind: Bucket, name: b}]
  - matches: [{path: {type: Exact, value: /pool}}]
    backendRefs: [{group: inference.networking.k8s.io, kind: InferencePool, name: missing}]
  - matches: [{path: {type: Exact, value: /svc}}]
    backendRefs: [{name: no-port}]")];
    let state = f.compile();
    let route = route_conditions(&state, "chat");
    assert_cond(&route, types::RESOLVED_REFS, "False", reasons::INVALID_KIND);
    assert_eq!(select(&state, "/"), None);
    assert_eq!(select(&state, "/invalid").as_deref(), Some("500:invalid"));
    assert_eq!(select(&state, "/pool").as_deref(), Some("500:invalid"));
    assert_eq!(select(&state, "/svc").as_deref(), Some("500:invalid"));
}

#[test]
fn a_rule_without_backends_answers_500() {
    let mut f = Fixture::new();
    f.inputs.http_routes = vec![obj(
        "metadata: {name: chat, namespace: ml}\nspec: {parentRefs: [{name: gw}], rules: [{}]}",
    )];
    let state = f.compile();
    assert_eq!(select(&state, "/").as_deref(), Some("500:none"));
}

#[test]
fn cross_namespace_certificates_are_refused() {
    let mut f = Fixture::new();
    f.inputs.gateways = vec![obj("
metadata: {name: gw, namespace: ml}
spec:
  gatewayClassName: smg
  listeners:
  - name: https
    port: 443
    protocol: HTTPS
    tls: {certificateRefs: [{name: cert, namespace: other}]}")];
    let state = f.compile();
    let gw = &state.status.gateways[&ObjectKey::new("ml", "gw")];
    let listener = &gw.listeners.as_ref().unwrap()[0];
    assert_cond(
        &listener.conditions,
        types::RESOLVED_REFS,
        "False",
        reasons::REF_NOT_PERMITTED,
    );
    assert_cond(
        &listener.conditions,
        types::PROGRAMMED,
        "False",
        reasons::INVALID,
    );
    assert_cond(
        gw.conditions.as_deref().unwrap(),
        types::PROGRAMMED,
        "False",
        reasons::INVALID,
    );
    assert!(state.routes.listeners().is_empty());
    let route = route_conditions(&state, "chat");
    assert_cond(
        &route,
        types::ACCEPTED,
        "False",
        reasons::NO_MATCHING_PARENT,
    );
}

#[test]
fn same_namespace_certificates_program_an_https_listener() {
    let mut f = Fixture::new();
    f.inputs.gateways = vec![obj("
metadata: {name: gw, namespace: ml}
spec:
  gatewayClassName: smg
  listeners:
  - name: https
    port: 443
    protocol: HTTPS
    hostname: '*.example.com'
    tls: {certificateRefs: [{name: cert}]}
  tls:
    backend:
      clientCertificateRef: {name: client, namespace: other}")];
    let state = f.compile();
    let listener = &state.routes.listeners()[0];
    assert_eq!(
        listener.tls.as_ref().unwrap().certificate_refs,
        vec![ObjectKey::new("ml", "cert")]
    );
    let gw = &state.status.gateways[&ObjectKey::new("ml", "gw")];
    assert_cond(
        gw.conditions.as_deref().unwrap(),
        types::RESOLVED_REFS,
        "False",
        reasons::REF_NOT_PERMITTED,
    );
    assert_eq!(state.gateways[0].backend_client_certificate, None);
    // The refusal is kept, so backend TLS cannot mistake it for no client
    // certificate configured.
    assert!(state.gateways[0]
        .backend_client_certificate_error
        .as_deref()
        .is_some_and(|e| e.contains("another namespace")));

    let mut f = Fixture::new();
    f.inputs.gateways = vec![obj("
metadata: {name: gw, namespace: ml}
spec:
  gatewayClassName: smg
  listeners: [{name: http, port: 80, protocol: HTTP}]
  tls: {backend: {clientCertificateRef: {name: client}}}")];
    let state = f.compile();
    assert_eq!(
        state.gateways[0].backend_client_certificate,
        Some(ObjectKey::new("ml", "client"))
    );
    assert_eq!(state.gateways[0].backend_client_certificate_error, None);
}

#[test]
fn frontend_client_validation_resolves_ca_and_fails_closed() {
    use k8s_openapi::api::core::v1::ConfigMap;

    let make_cm = |ns: &str, name: &str, ca_crt: Option<&str>| {
        let mut cm = ConfigMap::default();
        cm.metadata.namespace = Some(ns.to_owned());
        cm.metadata.name = Some(name.to_owned());
        if let Some(pem) = ca_crt {
            cm.data = Some(BTreeMap::from([("ca.crt".to_owned(), pem.to_owned())]));
        }
        Arc::new(cm)
    };

    let (ca1_pem, _) = test_cert_pair("ca1.example.com");
    let (ca2_pem, _) = test_cert_pair("ca2.example.com");

    // 1. ConfigMaps not watched -> fails closed with InvalidCACertificateRef & Programmed=False,
    //    while cleartext HTTP listeners are unaffected.
    let mut f = Fixture::new();
    f.config.config_maps_watched = false;
    f.inputs.gateways = vec![obj("
metadata: {name: gw, namespace: ml}
spec:
  gatewayClassName: smg
  listeners:
  - {name: http, port: 80, protocol: HTTP}
  - name: https
    port: 443
    protocol: HTTPS
    tls: {certificateRefs: [{name: cert}]}
  tls:
    frontend:
      default:
        validation:
          caCertificateRefs: [{kind: ConfigMap, name: client-ca}]")];
    let state = f.compile();
    let gw = &state.status.gateways[&ObjectKey::new("ml", "gw")];
    let listeners = gw.listeners.as_ref().unwrap();
    assert_cond(
        &listeners[1].conditions,
        types::ACCEPTED,
        "False",
        reasons::NO_VALID_CA_CERTIFICATE,
    );
    assert_cond(
        &listeners[1].conditions,
        types::RESOLVED_REFS,
        "False",
        reasons::INVALID_CA_CERTIFICATE_REF,
    );
    assert!(cond(&listeners[1].conditions, types::RESOLVED_REFS)
        .message
        .contains("does not watch ConfigMaps"));
    assert_cond(
        &listeners[1].conditions,
        types::PROGRAMMED,
        "False",
        reasons::INVALID,
    );
    let programmed: Vec<&str> = state
        .routes
        .listeners()
        .iter()
        .map(|l| l.name.as_str())
        .collect();
    assert_eq!(programmed, vec!["http"]);

    // 2. Missing ConfigMap with watch enabled -> InvalidCACertificateRef, Programmed=False.
    f.config.config_maps_watched = true;
    let state = f.compile();
    let listeners = state.status.gateways[&ObjectKey::new("ml", "gw")]
        .listeners
        .as_ref()
        .unwrap();
    assert_cond(
        &listeners[1].conditions,
        types::ACCEPTED,
        "False",
        reasons::NO_VALID_CA_CERTIFICATE,
    );
    assert_cond(
        &listeners[1].conditions,
        types::RESOLVED_REFS,
        "False",
        reasons::INVALID_CA_CERTIFICATE_REF,
    );
    assert!(cond(&listeners[1].conditions, types::RESOLVED_REFS)
        .message
        .contains("does not exist"));
    assert_cond(
        &listeners[1].conditions,
        types::PROGRAMMED,
        "False",
        reasons::INVALID,
    );

    // 3. Empty ca.crt and malformed PEM both fail closed with InvalidCACertificateRef.
    for bad_cm in [
        make_cm("ml", "client-ca", None),
        make_cm("ml", "client-ca", Some("")),
        make_cm("ml", "client-ca", Some("not valid pem")),
    ] {
        f.inputs.config_maps = vec![bad_cm];
        let state = f.compile();
        let listeners = state.status.gateways[&ObjectKey::new("ml", "gw")]
            .listeners
            .as_ref()
            .unwrap();
        assert_cond(
            &listeners[1].conditions,
            types::ACCEPTED,
            "False",
            reasons::NO_VALID_CA_CERTIFICATE,
        );
        assert_cond(
            &listeners[1].conditions,
            types::RESOLVED_REFS,
            "False",
            reasons::INVALID_CA_CERTIFICATE_REF,
        );
        assert_cond(
            &listeners[1].conditions,
            types::PROGRAMMED,
            "False",
            reasons::INVALID,
        );
        assert_eq!(state.routes.listeners().len(), 1);
    }

    // 4. Valid ConfigMap with default AllowValidOnly -> Programmed=True and CompiledClientValidation populated.
    f.inputs.config_maps = vec![make_cm("ml", "client-ca", Some(&ca1_pem))];
    let state = f.compile();
    let listeners = state.status.gateways[&ObjectKey::new("ml", "gw")]
        .listeners
        .as_ref()
        .unwrap();
    assert_cond(
        &listeners[1].conditions,
        types::ACCEPTED,
        "True",
        reasons::ACCEPTED,
    );
    assert_cond(
        &listeners[1].conditions,
        types::RESOLVED_REFS,
        "True",
        reasons::RESOLVED_REFS,
    );
    assert_cond(
        &listeners[1].conditions,
        types::PROGRAMMED,
        "True",
        reasons::PROGRAMMED,
    );
    let https = state
        .routes
        .listeners()
        .iter()
        .find(|l| l.name == "https")
        .unwrap();
    let validation = https
        .tls
        .as_ref()
        .unwrap()
        .client_validation
        .as_ref()
        .unwrap();
    assert_eq!(validation.ca_pems, vec![ca1_pem.as_bytes().to_vec()]);

    // 5. Digest is deterministic and order-independent over multiple caCertificateRefs.
    f.inputs.config_maps = vec![
        make_cm("ml", "ca-a", Some(&ca1_pem)),
        make_cm("ml", "ca-b", Some(&ca2_pem)),
    ];
    f.inputs.gateways = vec![obj("
metadata: {name: gw, namespace: ml}
spec:
  gatewayClassName: smg
  listeners:
  - name: https
    port: 443
    protocol: HTTPS
    tls: {certificateRefs: [{name: cert}]}
  tls:
    frontend:
      default:
        validation:
          mode: AllowValidOnly
          caCertificateRefs:
          - {group: '', kind: ConfigMap, name: ca-a}
          - {group: '', kind: ConfigMap, name: ca-b}")];
    let digest_ab = f.compile().routes.listeners()[0]
        .tls
        .as_ref()
        .unwrap()
        .client_validation
        .as_ref()
        .unwrap()
        .digest;
    f.inputs.gateways = vec![obj("
metadata: {name: gw, namespace: ml}
spec:
  gatewayClassName: smg
  listeners:
  - name: https
    port: 443
    protocol: HTTPS
    tls: {certificateRefs: [{name: cert}]}
  tls:
    frontend:
      default:
        validation:
          mode: AllowValidOnly
          caCertificateRefs:
          - {group: '', kind: ConfigMap, name: ca-b}
          - {group: '', kind: ConfigMap, name: ca-a}")];
    let digest_ba = f.compile().routes.listeners()[0]
        .tls
        .as_ref()
        .unwrap()
        .client_validation
        .as_ref()
        .unwrap()
        .digest;
    assert_eq!(digest_ab, digest_ba);

    // Duplicate caCertificateRefs canonicalize to the same digest and single PEM.
    f.inputs.gateways = vec![obj("
metadata: {name: gw, namespace: ml}
spec:
  gatewayClassName: smg
  listeners:
  - name: https
    port: 443
    protocol: HTTPS
    tls: {certificateRefs: [{name: cert}]}
  tls:
    frontend:
      default:
        validation:
          mode: AllowValidOnly
          caCertificateRefs:
          - {group: '', kind: ConfigMap, name: ca-a}
          - {group: '', kind: ConfigMap, name: ca-a}
          - {group: '', kind: ConfigMap, name: ca-b}")];
    let deduped_state = f.compile();
    let deduped_val = deduped_state.routes.listeners()[0]
        .tls
        .as_ref()
        .unwrap()
        .client_validation
        .as_ref()
        .unwrap();
    assert_eq!(deduped_val.digest, digest_ab);
    assert_eq!(deduped_val.ca_pems.len(), 2);

    // Combined PEM bundle [CA_A + CA_B] equals separate [CA_A, CA_B] by parsed DER set.
    let combined_pem = format!("{ca1_pem}\n{ca2_pem}");
    let combined_val = CompiledClientValidation::new(vec![combined_pem.into_bytes()]);
    let split_val = CompiledClientValidation::new(vec![
        ca1_pem.as_bytes().to_vec(),
        ca2_pem.as_bytes().to_vec(),
    ]);
    assert_eq!(combined_val.digest, split_val.digest);
    assert_eq!(combined_val, split_val);

    // 5b. Partial CA failure (>=1 valid ref + >=1 invalid ref): Accepted=True,
    //     ResolvedRefs=False, Programmed=False (fail closed).
    f.inputs.config_maps = vec![make_cm("ml", "ca-a", Some(&ca1_pem))];
    f.inputs.gateways = vec![obj("
metadata: {name: gw, namespace: ml}
spec:
  gatewayClassName: smg
  listeners:
  - name: https
    port: 443
    protocol: HTTPS
    tls: {certificateRefs: [{name: cert}]}
  tls:
    frontend:
      default:
        validation:
          mode: AllowValidOnly
          caCertificateRefs:
          - {group: '', kind: ConfigMap, name: missing-ca}
          - {group: '', kind: ConfigMap, name: ca-a}")];
    let partial_state = f.compile();
    let partial_listeners = partial_state.status.gateways[&ObjectKey::new("ml", "gw")]
        .listeners
        .as_ref()
        .unwrap();
    assert_cond(
        &partial_listeners[0].conditions,
        types::ACCEPTED,
        "True",
        reasons::ACCEPTED,
    );
    assert_cond(
        &partial_listeners[0].conditions,
        types::RESOLVED_REFS,
        "False",
        reasons::INVALID_CA_CERTIFICATE_REF,
    );
    assert_cond(
        &partial_listeners[0].conditions,
        types::PROGRAMMED,
        "False",
        reasons::INVALID,
    );
    assert!(partial_state.routes.listeners().is_empty());

    // 6. Wrong kind (Secret) -> InvalidCACertificateKind, Programmed=False.
    f.inputs.gateways = vec![obj("
metadata: {name: gw, namespace: ml}
spec:
  gatewayClassName: smg
  listeners:
  - name: https
    port: 443
    protocol: HTTPS
    tls: {certificateRefs: [{name: cert}]}
  tls:
    frontend:
      default:
        validation:
          caCertificateRefs: [{group: '', kind: Secret, name: client-ca}]")];
    let state = f.compile();
    let listeners = state.status.gateways[&ObjectKey::new("ml", "gw")]
        .listeners
        .as_ref()
        .unwrap();
    assert_cond(
        &listeners[0].conditions,
        types::ACCEPTED,
        "False",
        reasons::NO_VALID_CA_CERTIFICATE,
    );
    assert_cond(
        &listeners[0].conditions,
        types::RESOLVED_REFS,
        "False",
        reasons::INVALID_CA_CERTIFICATE_KIND,
    );
    assert_cond(
        &listeners[0].conditions,
        types::PROGRAMMED,
        "False",
        reasons::INVALID,
    );
    assert!(state.routes.listeners().is_empty());

    // 7. Cross-namespace ConfigMap ref requires a matching ReferenceGrant.
    f.inputs.config_maps = vec![make_cm("certs", "shared-ca", Some(&ca1_pem))];
    f.inputs.gateways = vec![obj(
        "
metadata: {name: gw, namespace: ml}
spec:
  gatewayClassName: smg
  listeners:
  - name: https
    port: 443
    protocol: HTTPS
    tls: {certificateRefs: [{name: cert}]}
  tls:
    frontend:
      default:
        validation:
          caCertificateRefs: [{group: '', kind: ConfigMap, name: shared-ca, namespace: certs}]",
    )];
    let state = f.compile();
    let listeners = state.status.gateways[&ObjectKey::new("ml", "gw")]
        .listeners
        .as_ref()
        .unwrap();
    assert_cond(
        &listeners[0].conditions,
        types::ACCEPTED,
        "False",
        reasons::NO_VALID_CA_CERTIFICATE,
    );
    assert_cond(
        &listeners[0].conditions,
        types::RESOLVED_REFS,
        "False",
        reasons::REF_NOT_PERMITTED,
    );
    assert_cond(
        &listeners[0].conditions,
        types::PROGRAMMED,
        "False",
        reasons::INVALID,
    );
    assert!(state.routes.listeners().is_empty());

    // Adding a ReferenceGrant in `certs` permits Gateway -> ConfigMap.
    f.inputs.reference_grants = vec![obj("
metadata: {name: allow-ca, namespace: certs}
spec:
  from: [{group: gateway.networking.k8s.io, kind: Gateway, namespace: ml}]
  to: [{group: '', kind: ConfigMap, name: shared-ca}]")];
    let state = f.compile();
    let listeners = state.status.gateways[&ObjectKey::new("ml", "gw")]
        .listeners
        .as_ref()
        .unwrap();
    assert_cond(
        &listeners[0].conditions,
        types::RESOLVED_REFS,
        "True",
        reasons::RESOLVED_REFS,
    );
    assert_cond(
        &listeners[0].conditions,
        types::PROGRAMMED,
        "True",
        reasons::PROGRAMMED,
    );
    assert_eq!(state.routes.listeners().len(), 1);
    assert_eq!(
        state.routes.listeners()[0]
            .tls
            .as_ref()
            .unwrap()
            .client_validation
            .as_ref()
            .unwrap()
            .ca_pems,
        vec![ca1_pem.as_bytes().to_vec()]
    );

    // 8. AllowInsecureFallback fails closed with Accepted=False / UnsupportedValue.
    f.inputs.reference_grants.clear();
    f.inputs.config_maps = vec![make_cm("ml", "client-ca", Some(&ca1_pem))];
    f.inputs.gateways = vec![obj("
metadata: {name: gw, namespace: ml}
spec:
  gatewayClassName: smg
  listeners:
  - name: https
    port: 443
    protocol: HTTPS
    tls: {certificateRefs: [{name: cert}]}
  tls:
    frontend:
      default:
        validation:
          mode: AllowInsecureFallback
          caCertificateRefs: [{group: '', kind: ConfigMap, name: client-ca}]")];
    let state = f.compile();
    let listeners = state.status.gateways[&ObjectKey::new("ml", "gw")]
        .listeners
        .as_ref()
        .unwrap();
    assert_cond(
        &listeners[0].conditions,
        types::ACCEPTED,
        "False",
        reasons::UNSUPPORTED_VALUE,
    );
    assert_cond(
        &listeners[0].conditions,
        types::PROGRAMMED,
        "False",
        reasons::INVALID,
    );
    assert!(state.routes.listeners().is_empty());

    // 9. perPort overrides default (different CA on 8443, validation disabled on 9443).
    f.inputs.config_maps = vec![
        make_cm("ml", "default-ca", Some(&ca1_pem)),
        make_cm("ml", "port-ca", Some(&ca2_pem)),
    ];
    f.inputs.gateways = vec![obj("
metadata: {name: gw, namespace: ml}
spec:
  gatewayClassName: smg
  listeners:
  - name: https-default
    port: 443
    protocol: HTTPS
    tls: {certificateRefs: [{name: cert}]}
  - name: https-custom
    port: 8443
    protocol: HTTPS
    tls: {certificateRefs: [{name: cert}]}
  - name: https-open
    port: 9443
    protocol: HTTPS
    tls: {certificateRefs: [{name: cert}]}
  tls:
    frontend:
      default:
        validation:
          caCertificateRefs: [{group: '', kind: ConfigMap, name: default-ca}]
      perPort:
      - port: 8443
        tls:
          validation:
            caCertificateRefs: [{group: '', kind: ConfigMap, name: port-ca}]
      - port: 9443
        tls: {}")];
    let state = f.compile();
    assert_eq!(state.routes.listeners().len(), 3);
    let by_name = |name: &str| {
        state
            .routes
            .listeners()
            .iter()
            .find(|l| l.name == name)
            .unwrap()
            .tls
            .as_ref()
            .unwrap()
            .client_validation
            .as_ref()
    };
    assert_eq!(
        by_name("https-default").unwrap().ca_pems,
        vec![ca1_pem.as_bytes().to_vec()]
    );
    assert_eq!(
        by_name("https-custom").unwrap().ca_pems,
        vec![ca2_pem.as_bytes().to_vec()]
    );
    assert_eq!(by_name("https-open"), None);

    // 10. An empty `frontend` asks for nothing.
    f.inputs.gateways = vec![obj("
metadata: {name: gw, namespace: ml}
spec:
  gatewayClassName: smg
  listeners:
  - name: https
    port: 443
    protocol: HTTPS
    tls: {certificateRefs: [{name: cert}]}
  tls: {frontend: {}}")];
    let state = f.compile();
    assert_eq!(state.routes.listeners().len(), 1);
    assert_eq!(
        state.routes.listeners()[0]
            .tls
            .as_ref()
            .unwrap()
            .client_validation,
        None
    );

    // 11. Empty caCertificateRefs fails closed with Accepted=False/NoValidCACertificate
    //     and ResolvedRefs=False/InvalidCACertificateRef.
    f.inputs.gateways = vec![obj("
metadata: {name: gw, namespace: ml}
spec:
  gatewayClassName: smg
  listeners:
  - name: https
    port: 443
    protocol: HTTPS
    tls: {certificateRefs: [{name: cert}]}
  tls:
    frontend:
      default:
        validation:
          caCertificateRefs: []")];
    let state = f.compile();
    let listeners = state.status.gateways[&ObjectKey::new("ml", "gw")]
        .listeners
        .as_ref()
        .unwrap();
    assert_cond(
        &listeners[0].conditions,
        types::ACCEPTED,
        "False",
        reasons::NO_VALID_CA_CERTIFICATE,
    );
    assert_cond(
        &listeners[0].conditions,
        types::RESOLVED_REFS,
        "False",
        reasons::INVALID_CA_CERTIFICATE_REF,
    );
    assert_cond(
        &listeners[0].conditions,
        types::PROGRAMMED,
        "False",
        reasons::INVALID,
    );
    assert!(state.routes.listeners().is_empty());

    // 12. Duplicate perPort entries for the same port fail closed.
    f.inputs.config_maps = vec![make_cm("ml", "default-ca", Some(&ca1_pem))];
    f.inputs.gateways = vec![obj("
metadata: {name: gw, namespace: ml}
spec:
  gatewayClassName: smg
  listeners:
  - name: https
    port: 443
    protocol: HTTPS
    tls: {certificateRefs: [{name: cert}]}
  tls:
    frontend:
      perPort:
      - port: 443
        tls:
          validation:
            caCertificateRefs: [{group: '', kind: ConfigMap, name: default-ca}]
      - port: 443
        tls: {}")];
    let state = f.compile();
    let listeners = state.status.gateways[&ObjectKey::new("ml", "gw")]
        .listeners
        .as_ref()
        .unwrap();
    assert_cond(
        &listeners[0].conditions,
        types::ACCEPTED,
        "False",
        reasons::INVALID,
    );
    assert_cond(
        &listeners[0].conditions,
        types::PROGRAMMED,
        "False",
        reasons::INVALID,
    );
    assert!(state.routes.listeners().is_empty());

    // 13. Cross-Gateway HTTPS listeners sharing a port with different
    //     client_validation conflict with ProtocolConflict (older Gateway wins).
    f.inputs.config_maps = vec![
        make_cm("ml", "ca-a", Some(&ca1_pem)),
        make_cm("ml", "ca-b", Some(&ca2_pem)),
    ];
    f.inputs.gateways = vec![
        obj("
metadata: {name: old-gw, namespace: ml, creationTimestamp: '2024-01-01T00:00:00Z'}
spec:
  gatewayClassName: smg
  listeners:
  - name: https
    hostname: a.example.com
    port: 443
    protocol: HTTPS
    tls: {certificateRefs: [{name: cert}]}
  tls:
    frontend:
      default:
        validation:
          caCertificateRefs: [{group: '', kind: ConfigMap, name: ca-a}]"),
        obj("
metadata: {name: new-gw, namespace: ml, creationTimestamp: '2025-01-01T00:00:00Z'}
spec:
  gatewayClassName: smg
  listeners:
  - name: https
    hostname: b.example.com
    port: 443
    protocol: HTTPS
    tls: {certificateRefs: [{name: cert}]}
  tls:
    frontend:
      default:
        validation:
          caCertificateRefs: [{group: '', kind: ConfigMap, name: ca-b}]"),
    ];
    let state = f.compile();
    let new_conds = &state.status.gateways[&ObjectKey::new("ml", "new-gw")]
        .listeners
        .as_ref()
        .unwrap()[0]
        .conditions;
    assert_cond(
        new_conds,
        types::CONFLICTED,
        "True",
        reasons::PROTOCOL_CONFLICT,
    );
    assert_cond(new_conds, types::PROGRAMMED, "False", reasons::INVALID);
    let programmed_gws: Vec<&str> = state
        .routes
        .listeners()
        .iter()
        .map(|l| l.gateway.name.as_str())
        .collect();
    assert_eq!(programmed_gws, vec!["old-gw"]);
}

#[test]
fn listeners_conflict_across_gateways() {
    let gateway = |name: &str, created: &str, listener: &str| -> Arc<Gateway> {
        obj(&format!(
            "
metadata: {{name: {name}, namespace: {name}-ns, creationTimestamp: '{created}'}}
spec:
  gatewayClassName: smg
  listeners:
  - {listener}"
        ))
    };
    let listener_status = |state: &CompiledGatewayState, name: &str| {
        state.status.gateways[&ObjectKey::new(format!("{name}-ns"), name)]
            .listeners
            .as_ref()
            .unwrap()[0]
            .conditions
            .clone()
    };
    let programmed = |state: &CompiledGatewayState| -> Vec<String> {
        state
            .routes
            .listeners()
            .iter()
            .map(|l| l.gateway.name.clone())
            .collect()
    };
    let mut f = Fixture::new();
    f.inputs.http_routes.clear();
    f.inputs.inference_pools.clear();
    let old = "2024-01-01T00:00:00Z";
    let new = "2025-01-01T00:00:00Z";

    // Another protocol on the same port: the newer Gateway loses, whatever
    // its name.
    f.inputs.gateways = vec![
        gateway("a", new, "{name: l, port: 443, protocol: HTTP}"),
        gateway(
            "b",
            old,
            "{name: l, port: 443, protocol: HTTPS, tls: {certificateRefs: [{name: c}]}}",
        ),
    ];
    let state = f.compile();
    assert_cond(
        &listener_status(&state, "a"),
        types::CONFLICTED,
        "True",
        reasons::PROTOCOL_CONFLICT,
    );
    assert_cond(
        &listener_status(&state, "a"),
        types::PROGRAMMED,
        "False",
        reasons::INVALID,
    );
    assert_cond(
        &listener_status(&state, "b"),
        types::CONFLICTED,
        "False",
        reasons::NO_CONFLICTS,
    );
    assert_eq!(programmed(&state), vec!["b"]);

    // The same or an overlapping hostname: a newer Gateway can neither
    // shadow an older one nor take a more specific hostname from it.
    for (old_host, new_host) in [
        ("", ""),
        ("hostname: '*.example.com'", "hostname: api.example.com"),
        ("", "hostname: api.example.com"),
        ("hostname: api.example.com", "hostname: API.example.com"),
    ] {
        f.inputs.gateways = vec![
            gateway(
                "a",
                old,
                &format!("{{name: l, port: 80, protocol: HTTP, {old_host}}}"),
            ),
            gateway(
                "b",
                new,
                &format!("{{name: l, port: 80, protocol: HTTP, {new_host}}}"),
            ),
        ];
        let state = f.compile();
        assert_cond(
            &listener_status(&state, "b"),
            types::ACCEPTED,
            "False",
            reasons::HOSTNAME_CONFLICT,
        );
        assert_cond(
            gateway_conditions(&state, "b"),
            types::PROGRAMMED,
            "False",
            reasons::INVALID,
        );
        assert_eq!(programmed(&state), vec!["a"], "{old_host} / {new_host}");
    }

    // Disjoint hostnames, or another port, share the data plane.
    f.inputs.gateways = vec![
        gateway(
            "a",
            old,
            "{name: l, port: 80, protocol: HTTP, hostname: a.example.com}",
        ),
        gateway(
            "b",
            new,
            "{name: l, port: 80, protocol: HTTP, hostname: '*.other.com'}",
        ),
        gateway("c", new, "{name: l, port: 8080, protocol: HTTP}"),
    ];
    let state = f.compile();
    assert_eq!(programmed(&state), vec!["a", "b", "c"]);
}

fn gateway_conditions<'a>(state: &'a CompiledGatewayState, name: &str) -> &'a [Condition] {
    state.status.gateways[&ObjectKey::new(format!("{name}-ns"), name)]
        .conditions
        .as_deref()
        .unwrap()
}

#[test]
fn endpoint_picker_rules() {
    let pool = |picker: &str| -> Arc<InferencePool> {
        obj(&format!(
            "
metadata: {{name: llama, namespace: ml}}
spec:
  selector: {{matchLabels: {{app: llama}}}}
  targetPorts: [{{number: 8000}}]
  appProtocol: kubernetes.io/h2c
  {picker}"
        ))
    };
    let mut f = Fixture::new();
    f.config.self_endpoint_picker = Some(SelfEndpointPicker {
        name: "smg".to_owned(),
        namespace: None,
        port: Some(8080),
    });

    // Omitted: the gateway picks.
    f.inputs.inference_pools = vec![pool("")];
    let state = f.compile();
    assert_eq!(
        state.inference_pools[&ObjectKey::new("ml", "llama")].app_protocol,
        AppProtocol::H2c
    );
    assert_eq!(select(&state, "/v1").as_deref(), Some("ml/llama"));

    // Naming the gateway's own Service (pools written against GAIE through
    // v1.5, where the field is required): the gateway picks.
    f.inputs.inference_pools = vec![pool("endpointPickerRef: {name: smg, port: {number: 8080}}")];
    let state = f.compile();
    assert!(state
        .inference_pools
        .contains_key(&ObjectKey::new("ml", "llama")));
    assert_eq!(select(&state, "/v1").as_deref(), Some("ml/llama"));

    // Anything else is refused, fail closed.
    for picker in [
        "endpointPickerRef: {name: llama-epp, port: {number: 9002}}",
        "endpointPickerRef: {name: smg, port: {number: 9002}}",
        "endpointPickerRef: {group: example.net, kind: Picker, name: smg}",
    ] {
        f.inputs.inference_pools = vec![pool(picker)];
        let state = f.compile();
        assert!(state.inference_pools.is_empty(), "{picker}");
        assert_eq!(
            select(&state, "/v1").as_deref(),
            Some("500:invalid"),
            "{picker}"
        );
        let route = route_conditions(&state, "chat");
        assert_cond(
            &route,
            types::RESOLVED_REFS,
            "False",
            reasons::UNSUPPORTED_ENDPOINT_PICKER,
        );
        let status = &state.status.inference_pools[&ObjectKey::new("ml", "llama")][0];
        assert_cond(
            &status.conditions,
            types::ACCEPTED,
            "False",
            reasons::UNSUPPORTED_ENDPOINT_PICKER,
        );
        assert_cond(
            &status.conditions,
            types::RESOLVED_REFS,
            "False",
            reasons::UNSUPPORTED_ENDPOINT_PICKER,
        );
    }

    // Without a configured self reference every picker is external.
    f.config.self_endpoint_picker = None;
    f.inputs.inference_pools = vec![pool("endpointPickerRef: {name: smg}")];
    assert!(f.compile().inference_pools.is_empty());
}

#[test]
fn invalid_pools_are_not_supported_by_the_parent() {
    let mut f = Fixture::new();
    for spec in [
        "{selector: {matchLabels: {app: a}}, targetPorts: []}",
        "{selector: {matchLabels: {app: a}}, targetPorts: [{number: 1}, {number: 1}]}",
        "{selector: {}, targetPorts: [{number: 1}]}",
        "{selector: {matchLabels: {app: a}}, targetPorts: [{number: 1}], appProtocol: grpc}",
    ] {
        f.inputs.inference_pools = vec![obj(&format!(
            "metadata: {{name: llama, namespace: ml}}\nspec: {spec}"
        ))];
        let state = f.compile();
        assert!(state.inference_pools.is_empty(), "{spec}");
        let status = &state.status.inference_pools[&ObjectKey::new("ml", "llama")][0];
        assert_cond(
            &status.conditions,
            types::ACCEPTED,
            "False",
            reasons::NOT_SUPPORTED_BY_PARENT,
        );
    }
}

#[test]
fn allowed_routes_by_namespace() {
    let gateway = |from: &str| -> Arc<Gateway> {
        obj(&format!(
            "
metadata: {{name: gw, namespace: ml}}
spec:
  gatewayClassName: smg
  listeners:
  - {{name: http, port: 80, protocol: HTTP, allowedRoutes: {{namespaces: {from}}}}}"
        ))
    };
    let mut f = Fixture::new();
    f.inputs.http_routes = vec![obj(
        "metadata: {name: chat, namespace: team}\nspec: {parentRefs: [{name: gw, namespace: ml}], rules: [{}]}",
    )];
    f.inputs.inference_pools.clear();
    let status_of = |f: &Fixture| {
        let state = f.compile();
        let parents = &state.status.http_routes[&ObjectKey::new("team", "chat")];
        cond(&parents[0].conditions, types::ACCEPTED).reason.clone()
    };

    f.inputs.gateways = vec![gateway("{from: Same}")];
    assert_eq!(status_of(&f), reasons::NOT_ALLOWED_BY_LISTENERS);
    f.inputs.gateways = vec![gateway("{from: All}")];
    assert_eq!(status_of(&f), reasons::ACCEPTED);
    f.inputs.gateways = vec![gateway(
        "{from: Selector, selector: {matchLabels: {gateway: allowed}}}",
    )];
    assert_eq!(status_of(&f), reasons::NOT_ALLOWED_BY_LISTENERS);
    f.inputs.namespace_labels.insert(
        "team".to_owned(),
        BTreeMap::from([("gateway".to_owned(), "allowed".to_owned())]),
    );
    assert_eq!(status_of(&f), reasons::ACCEPTED);
}

#[test]
fn parent_reference_and_hostname_mismatches() {
    let mut f = Fixture::new();
    f.inputs.http_routes = vec![
        obj("metadata: {name: section, namespace: ml}\nspec: {parentRefs: [{name: gw, sectionName: https}], rules: [{}]}"),
        obj("metadata: {name: port, namespace: ml}\nspec: {parentRefs: [{name: gw, port: 8080}], rules: [{}]}"),
        obj("metadata: {name: other-gw, namespace: ml}\nspec: {parentRefs: [{name: not-ours}], rules: [{}]}"),
    ];
    f.inputs.gateways = vec![obj("
metadata: {name: gw, namespace: ml}
spec:
  gatewayClassName: smg
  listeners:
  - {name: http, port: 80, protocol: HTTP, hostname: a.example.com}")];
    let state = f.compile();
    assert_cond(
        &route_conditions(&state, "section"),
        types::ACCEPTED,
        "False",
        reasons::NO_MATCHING_PARENT,
    );
    assert_cond(
        &route_conditions(&state, "port"),
        types::ACCEPTED,
        "False",
        reasons::NO_MATCHING_PARENT,
    );
    assert!(!state
        .status
        .http_routes
        .contains_key(&ObjectKey::new("ml", "other-gw")));

    f.inputs.http_routes =
        vec![obj("metadata: {name: host, namespace: ml}\nspec: {parentRefs: [{name: gw}], hostnames: [b.example.com], rules: [{}]}")];
    let state = f.compile();
    assert_cond(
        &route_conditions(&state, "host"),
        types::ACCEPTED,
        "False",
        reasons::NO_MATCHING_LISTENER_HOSTNAME,
    );
    let listener = &state.status.gateways[&ObjectKey::new("ml", "gw")]
        .listeners
        .as_ref()
        .unwrap()[0];
    assert_eq!(listener.attached_routes, 0);
}

#[test]
fn unsupported_rules_reject_the_whole_route() {
    let mut f = Fixture::new();
    f.inputs.http_routes = vec![obj("
metadata: {name: chat, namespace: ml}
spec:
  parentRefs: [{name: gw}]
  rules:
  - matches: [{path: {value: /ok}}]
  - matches: [{path: {type: RegularExpression, value: '('}}]")];
    let state = f.compile();
    assert_cond(
        &route_conditions(&state, "chat"),
        types::ACCEPTED,
        "False",
        "UnsupportedValue",
    );
    assert_eq!(select(&state, "/ok"), None);
}

#[test]
fn listener_validation_and_conflicts() {
    let mut f = Fixture::new();
    f.inputs.gateways = vec![obj("
metadata: {name: gw, namespace: ml}
spec:
  gatewayClassName: smg
  listeners:
  - {name: tcp, port: 9000, protocol: TCP}
  - {name: a, port: 80, protocol: HTTP}
  - {name: b, port: 80, protocol: HTTPS, tls: {certificateRefs: [{name: c}]}}
  - {name: c, port: 81, protocol: HTTP, hostname: x.com}
  - {name: d, port: 81, protocol: HTTP, hostname: x.com}
  - {name: e, port: 82, protocol: HTTP, allowedRoutes: {kinds: [{kind: GRPCRoute}]}}
  - {name: f, port: 83, protocol: HTTP}")];
    let state = f.compile();
    let gw = &state.status.gateways[&ObjectKey::new("ml", "gw")];
    let listeners = gw.listeners.as_ref().unwrap();
    assert_cond(
        &listeners[0].conditions,
        types::ACCEPTED,
        "False",
        reasons::UNSUPPORTED_PROTOCOL,
    );
    assert_cond(
        &listeners[1].conditions,
        types::ACCEPTED,
        "False",
        reasons::PROTOCOL_CONFLICT,
    );
    assert_cond(
        &listeners[1].conditions,
        types::CONFLICTED,
        "True",
        reasons::PROTOCOL_CONFLICT,
    );
    assert_cond(
        &listeners[2].conditions,
        types::ACCEPTED,
        "False",
        reasons::PROTOCOL_CONFLICT,
    );
    assert_cond(
        &listeners[2].conditions,
        types::CONFLICTED,
        "True",
        reasons::PROTOCOL_CONFLICT,
    );
    assert_cond(
        &listeners[3].conditions,
        types::ACCEPTED,
        "False",
        reasons::HOSTNAME_CONFLICT,
    );
    assert_cond(
        &listeners[3].conditions,
        types::CONFLICTED,
        "True",
        reasons::HOSTNAME_CONFLICT,
    );
    assert_cond(
        &listeners[5].conditions,
        types::RESOLVED_REFS,
        "False",
        reasons::INVALID_ROUTE_KINDS,
    );
    assert!(listeners[5].supported_kinds.is_empty());
    assert_cond(
        gw.conditions.as_deref().unwrap(),
        types::ACCEPTED,
        "True",
        reasons::LISTENERS_NOT_VALID,
    );
    let programmed: Vec<&str> = state
        .routes
        .listeners()
        .iter()
        .map(|l| l.name.as_str())
        .collect();
    assert_eq!(programmed, vec!["f"]);
    assert_eq!(listeners[6].attached_routes, 1);
}

#[test]
fn requested_addresses_are_unsupported() {
    let mut f = Fixture::new();
    f.inputs.gateways = vec![obj("
metadata: {name: gw, namespace: ml}
spec:
  gatewayClassName: smg
  addresses: [{value: 10.0.0.1}]
  listeners: [{name: http, port: 80, protocol: HTTP}]")];
    f.config.gateway_addresses = vec![GatewayStatusAddress {
        type_: Some("IPAddress".to_owned()),
        value: "10.1.1.1".to_owned(),
    }];
    let state = f.compile();
    let gw = &state.status.gateways[&ObjectKey::new("ml", "gw")];
    assert_cond(
        gw.conditions.as_deref().unwrap(),
        types::ACCEPTED,
        "False",
        reasons::UNSUPPORTED_ADDRESS,
    );
    // Unprogrammed Gateways do not report bound addresses.
    assert_eq!(gw.addresses, None);
    assert!(state.routes.listeners().is_empty());

    // A served Gateway continues to report the configured addresses.
    f.inputs.gateways = vec![obj("
metadata: {name: gw, namespace: ml}
spec:
  gatewayClassName: smg
  listeners: [{name: http, port: 80, protocol: HTTP}]")];
    let served = f.compile();
    let served_gw = &served.status.gateways[&ObjectKey::new("ml", "gw")];
    assert_eq!(served_gw.addresses.as_ref().unwrap()[0].value, "10.1.1.1");
}

#[test]
fn invalid_allowed_routes_namespaces_fail_closed() {
    for ns_spec in ["{from: Selector}", "{from: FutureMode}"] {
        let mut f = Fixture::new();
        f.inputs.gateways = vec![obj(&format!(
            "
metadata: {{name: gw, namespace: ml}}
spec:
  gatewayClassName: smg
  listeners:
  - {{name: http, port: 80, protocol: HTTP, allowedRoutes: {{namespaces: {ns_spec}}}}}"
        ))];
        let state = f.compile();
        let gw = &state.status.gateways[&ObjectKey::new("ml", "gw")];
        let listener = &gw.listeners.as_ref().unwrap()[0];
        assert_cond(
            &listener.conditions,
            types::ACCEPTED,
            "False",
            reasons::INVALID,
        );
        assert_cond(
            &listener.conditions,
            types::PROGRAMMED,
            "False",
            reasons::INVALID,
        );
        assert_cond(
            gw.conditions.as_deref().unwrap(),
            types::ACCEPTED,
            "False",
            reasons::LISTENERS_NOT_VALID,
        );
        assert!(state.routes.listeners().is_empty(), "{ns_spec}");
        assert_cond(
            &route_conditions(&state, "chat"),
            types::ACCEPTED,
            "False",
            reasons::NO_MATCHING_PARENT,
        );
    }
}

#[test]
fn redirect_combined_with_backend_refs_is_rejected() {
    let mut f = Fixture::new();
    f.inputs.http_routes = vec![obj("
metadata: {name: chat, namespace: ml}
spec:
  parentRefs: [{name: gw}]
  rules:
  - filters: [{type: RequestRedirect, requestRedirect: {scheme: https}}]
    backendRefs: [{name: svc, port: 80}]")];
    let state = f.compile();
    assert_cond(
        &route_conditions(&state, "chat"),
        types::ACCEPTED,
        "False",
        "IncompatibleFilters",
    );
    assert_eq!(select(&state, "/"), None);
}

#[test]
fn reference_grant_authorizes_cross_namespace_gateway_secrets() {
    let mut f = Fixture::new();
    f.inputs.gateways = vec![obj("
metadata: {name: gw, namespace: ml}
spec:
  gatewayClassName: smg
  listeners:
  - name: https
    port: 443
    protocol: HTTPS
    tls: {certificateRefs: [{name: shared-cert, namespace: certs}]}
  tls:
    backend:
      clientCertificateRef: {name: client-cert, namespace: certs}")];

    // A grant in the wrong (source) namespace or naming a different secret fails closed.
    f.inputs.reference_grants = vec![
        obj("
metadata: {name: wrong-ns, namespace: ml}
spec:
  from: [{group: gateway.networking.k8s.io, kind: Gateway, namespace: ml}]
  to: [{group: '', kind: Secret}]"),
        obj("
metadata: {name: wrong-name, namespace: certs}
spec:
  from: [{group: gateway.networking.k8s.io, kind: Gateway, namespace: ml}]
  to: [{group: '', kind: Secret, name: other-cert}]"),
    ];
    let state = f.compile();
    let gw = &state.status.gateways[&ObjectKey::new("ml", "gw")];
    let listener = &gw.listeners.as_ref().unwrap()[0];
    assert_cond(
        &listener.conditions,
        types::RESOLVED_REFS,
        "False",
        reasons::REF_NOT_PERMITTED,
    );
    assert_cond(
        gw.conditions.as_deref().unwrap(),
        types::RESOLVED_REFS,
        "False",
        reasons::REF_NOT_PERMITTED,
    );
    assert!(state.routes.listeners().is_empty());
    assert_eq!(state.gateways[0].backend_client_certificate, None);

    // Specific-name grant for listener cert + wildcard-name grant for client cert.
    f.inputs.reference_grants = vec![obj("
metadata: {name: allow-gw, namespace: certs}
spec:
  from: [{group: gateway.networking.k8s.io, kind: Gateway, namespace: ml}]
  to: [{group: '', kind: Secret, name: shared-cert}]")];
    let state = f.compile();
    assert_eq!(
        state.routes.listeners()[0]
            .tls
            .as_ref()
            .unwrap()
            .certificate_refs,
        vec![ObjectKey::new("certs", "shared-cert")]
    );
    // client-cert still denied because the grant only named shared-cert.
    assert_eq!(state.gateways[0].backend_client_certificate, None);

    // Wildcard Secret grant permits both listener cert and backend client cert.
    f.inputs.reference_grants = vec![obj("
metadata: {name: allow-all-secrets, namespace: certs}
spec:
  from: [{group: gateway.networking.k8s.io, kind: Gateway, namespace: ml}]
  to: [{group: '', kind: Secret}]")];
    let state = f.compile();
    let gw = &state.status.gateways[&ObjectKey::new("ml", "gw")];
    assert_cond(
        gw.conditions.as_deref().unwrap(),
        types::RESOLVED_REFS,
        "True",
        reasons::RESOLVED_REFS,
    );
    assert_eq!(
        state.gateways[0].backend_client_certificate,
        Some(ObjectKey::new("certs", "client-cert"))
    );
}

#[test]
fn reference_grant_must_match_the_referrer() {
    let mut f = Fixture::new();
    f.inputs.gateways = vec![obj("
metadata: {name: gw, namespace: ml}
spec:
  gatewayClassName: smg
  listeners:
  - name: https
    port: 443
    protocol: HTTPS
    tls: {certificateRefs: [{name: shared-cert, namespace: certs}]}")];
    f.inputs.http_routes = vec![obj("
metadata: {name: chat, namespace: ml}
spec:
  parentRefs: [{name: gw}]
  rules:
  - matches: [{path: {value: /svc}}]
    backendRefs: [{name: api, namespace: shared, port: 8080}]")];

    // Each grant gets exactly one referrer or target field wrong.
    f.inputs.reference_grants = vec![
        obj("
metadata: {name: wrong-from-kind, namespace: certs}
spec:
  from: [{group: gateway.networking.k8s.io, kind: HTTPRoute, namespace: ml}]
  to: [{group: '', kind: Secret}]"),
        obj("
metadata: {name: wrong-from-namespace, namespace: certs}
spec:
  from: [{group: gateway.networking.k8s.io, kind: Gateway, namespace: other}]
  to: [{group: '', kind: Secret}]"),
        obj("
metadata: {name: wrong-from-group, namespace: certs}
spec:
  from: [{group: example.com, kind: Gateway, namespace: ml}]
  to: [{group: '', kind: Secret}]"),
        obj("
metadata: {name: wrong-to-kind, namespace: certs}
spec:
  from: [{group: gateway.networking.k8s.io, kind: Gateway, namespace: ml}]
  to: [{group: '', kind: ConfigMap}]"),
        obj("
metadata: {name: wrong-to-group, namespace: certs}
spec:
  from: [{group: gateway.networking.k8s.io, kind: Gateway, namespace: ml}]
  to: [{group: example.com, kind: Secret}]"),
        obj("
metadata: {name: route-wrong-from-kind, namespace: shared}
spec:
  from: [{group: gateway.networking.k8s.io, kind: Gateway, namespace: ml}]
  to: [{group: '', kind: Service, name: api}]"),
        obj("
metadata: {name: route-other-service, namespace: shared}
spec:
  from: [{group: gateway.networking.k8s.io, kind: HTTPRoute, namespace: ml}]
  to: [{group: '', kind: Service, name: other}]"),
    ];
    let state = f.compile();
    let gw = &state.status.gateways[&ObjectKey::new("ml", "gw")];
    assert_cond(
        &gw.listeners.as_ref().unwrap()[0].conditions,
        types::RESOLVED_REFS,
        "False",
        reasons::REF_NOT_PERMITTED,
    );
    assert!(state.routes.listeners().is_empty());

    // With the listener authorized the route attaches, and its backend
    // is still refused.
    f.inputs.reference_grants.push(obj("
metadata: {name: allow-gw, namespace: certs}
spec:
  from: [{group: gateway.networking.k8s.io, kind: Gateway, namespace: ml}]
  to: [{group: '', kind: Secret, name: shared-cert}]"));
    let state = f.compile();
    assert_eq!(state.routes.listeners().len(), 1);
    assert_cond(
        &route_conditions(&state, "chat"),
        types::RESOLVED_REFS,
        "False",
        reasons::REF_NOT_PERMITTED,
    );
}

#[test]
fn reference_grant_authorizes_cross_namespace_service_and_pool_backends() {
    let mut f = Fixture::new();
    f.inputs.inference_pools.push(obj("
metadata: {name: llama-shared, namespace: shared}
spec:
  selector: {matchLabels: {app: llama-shared}}
  targetPorts: [{number: 8000}]"));
    f.inputs.http_routes = vec![obj(
        "
metadata: {name: chat, namespace: ml}
spec:
  parentRefs: [{name: gw}]
  rules:
  - matches: [{path: {value: /svc}}]
    backendRefs: [{name: api, namespace: shared, port: 8080}]
  - matches: [{path: {value: /pool}}]
    backendRefs: [{group: inference.networking.k8s.io, kind: InferencePool, name: llama-shared, namespace: shared}]",
    )];

    // Grant permitting only Service (not InferencePool) authorizes /svc but denies /pool.
    f.inputs.reference_grants = vec![obj("
metadata: {name: allow-svc, namespace: shared}
spec:
  from: [{group: gateway.networking.k8s.io, kind: HTTPRoute, namespace: ml}]
  to: [{group: '', kind: Service, name: api}]")];
    let state = f.compile();
    assert_eq!(select(&state, "/svc").as_deref(), Some("shared/api"));
    assert_eq!(select(&state, "/pool").as_deref(), Some("500:invalid"));
    assert_cond(
        &route_conditions(&state, "chat"),
        types::RESOLVED_REFS,
        "False",
        reasons::REF_NOT_PERMITTED,
    );

    // Grant permitting InferencePool too resolves both and records Gateway parent status on the pool.
    f.inputs.reference_grants.push(obj("
metadata: {name: allow-pool, namespace: shared}
spec:
  from: [{group: gateway.networking.k8s.io, kind: HTTPRoute, namespace: ml}]
  to: [{group: inference.networking.k8s.io, kind: InferencePool, name: llama-shared}]"));
    let state = f.compile();
    assert_cond(
        &route_conditions(&state, "chat"),
        types::RESOLVED_REFS,
        "True",
        reasons::RESOLVED_REFS,
    );
    assert_eq!(select(&state, "/svc").as_deref(), Some("shared/api"));
    assert_eq!(
        select(&state, "/pool").as_deref(),
        Some("shared/llama-shared")
    );
    let pool_status = &state.status.inference_pools[&ObjectKey::new("shared", "llama-shared")];
    assert_eq!(pool_status[0].parent_ref.name, "gw");
    assert_eq!(pool_status[0].parent_ref.namespace.as_deref(), Some("ml"));
    assert_cond(
        &pool_status[0].conditions,
        types::ACCEPTED,
        "True",
        reasons::ACCEPTED,
    );
}

/// Generate an ephemeral self-signed certificate and private key PEM pair for
/// TLS compilation tests (avoids checking static private keys into the repo).
fn test_cert_pair(cn: &str) -> (String, String) {
    let certified =
        rcgen::generate_simple_self_signed(vec![cn.to_owned()]).expect("generate test certificate");
    (certified.cert.pem(), certified.signing_key.serialize_pem())
}

#[test]
fn tls_secret_resolution_and_digest_rotation() {
    use k8s_openapi::api::core::v1::Secret;

    let (test_cert_1, test_key_1) = test_cert_pair("test-1.example.com");
    let (test_cert_2, test_key_2) = test_cert_pair("test-2.example.com");

    let make_secret = |ns: &str, name: &str, crt: Option<&str>, key: Option<&str>| -> Arc<Secret> {
        let mut s = Secret::default();
        s.metadata.namespace = Some(ns.to_owned());
        s.metadata.name = Some(name.to_owned());
        let mut data = BTreeMap::new();
        if let Some(c) = crt {
            data.insert("tls.crt".to_owned(), c.to_owned());
        }
        if let Some(k) = key {
            data.insert("tls.key".to_owned(), k.to_owned());
        }
        s.string_data = Some(data);
        Arc::new(s)
    };

    let mut f = Fixture::new();
    f.config.require_secret_objects = true;
    f.inputs.gateways = vec![obj("
metadata: {name: gw, namespace: ml}
spec:
  gatewayClassName: smg
  listeners:
  - name: https
    port: 443
    protocol: HTTPS
    tls: {certificateRefs: [{name: server-tls}]}
  tls:
    backend:
      clientCertificateRef: {name: client-tls}")];

    // Missing Secrets fail closed when require_secret_objects is true.
    let state = f.compile();
    let gw = &state.status.gateways[&ObjectKey::new("ml", "gw")];
    assert_cond(
        &gw.listeners.as_ref().unwrap()[0].conditions,
        types::RESOLVED_REFS,
        "False",
        reasons::INVALID_CERTIFICATE_REF,
    );
    assert_cond(
        gw.conditions.as_deref().unwrap(),
        types::RESOLVED_REFS,
        "False",
        reasons::INVALID_CLIENT_CERTIFICATE_REF,
    );
    assert!(state.routes.listeners().is_empty());

    // Malformed Secret (missing tls.key) fails closed even if require_secret_objects is false.
    f.config.require_secret_objects = false;
    f.inputs.secrets = vec![make_secret("ml", "server-tls", Some(&test_cert_1), None)];
    let state = f.compile();
    assert_cond(
        &state.status.gateways[&ObjectKey::new("ml", "gw")]
            .listeners
            .as_ref()
            .unwrap()[0]
            .conditions,
        types::RESOLVED_REFS,
        "False",
        reasons::INVALID_CERTIFICATE_REF,
    );

    // Valid Secrets resolve PEMs and produce stable BLAKE3 digests that rotate on cert change.
    f.config.require_secret_objects = true;
    f.inputs.secrets = vec![
        make_secret("ml", "server-tls", Some(&test_cert_1), Some(&test_key_1)),
        make_secret("ml", "client-tls", Some(&test_cert_2), Some(&test_key_2)),
    ];
    let state1 = f.compile();
    let cert1 = state1
        .listener_certificate(&ObjectKey::new("ml", "server-tls"))
        .unwrap();
    assert_eq!(cert1.cert_pem, test_cert_1.as_bytes());
    assert_eq!(cert1.key_pem, test_key_1.as_bytes());
    // Debug formatting redacts private key bytes.
    assert!(!format!("{cert1:?}").contains(&test_key_1));

    f.inputs.secrets[0] = make_secret("ml", "server-tls", Some(&test_cert_2), Some(&test_key_2));
    let state2 = f.compile();
    let cert2 = state2
        .listener_certificate(&ObjectKey::new("ml", "server-tls"))
        .unwrap();
    assert_ne!(cert1.digest, cert2.digest);

    // Mismatched certificate and private key pair is rejected and leaves the listener unprogrammed.
    f.inputs.secrets[0] = make_secret("ml", "server-tls", Some(&test_cert_2), Some(&test_key_1));
    let mismatched = f.compile();
    assert!(mismatched
        .listener_certificate(&ObjectKey::new("ml", "server-tls"))
        .is_none());
    assert!(mismatched.routes.listeners().is_empty());
    assert_cond(
        &mismatched.status.gateways[&ObjectKey::new("ml", "gw")]
            .listeners
            .as_ref()
            .unwrap()[0]
            .conditions,
        types::RESOLVED_REFS,
        "False",
        reasons::INVALID_CERTIFICATE_REF,
    );

    // Non-X.509 base64 bytes inside valid PEM markers are rejected.
    let fake_pem_cert = "-----BEGIN CERTIFICATE-----\nYWJj\n-----END CERTIFICATE-----";
    f.inputs.secrets[0] = make_secret("ml", "server-tls", Some(fake_pem_cert), Some(&test_key_2));
    let bogus_der = f.compile();
    assert!(bogus_der
        .listener_certificate(&ObjectKey::new("ml", "server-tls"))
        .is_none());
    assert!(bogus_der.routes.listeners().is_empty());

    // Rotating to a malformed private key revokes the certificate and unprograms the listener.
    f.inputs.secrets[0] = make_secret(
        "ml",
        "server-tls",
        Some(&test_cert_2),
        Some("not-a-pem-key"),
    );
    let state3 = f.compile();
    assert!(state3
        .listener_certificate(&ObjectKey::new("ml", "server-tls"))
        .is_none());
    assert!(state3.routes.listeners().is_empty());
    assert_cond(
        &state3.status.gateways[&ObjectKey::new("ml", "gw")]
            .listeners
            .as_ref()
            .unwrap()[0]
            .conditions,
        types::RESOLVED_REFS,
        "False",
        reasons::INVALID_CERTIFICATE_REF,
    );
}

#[test]
fn backend_tls_policy_compiles_ca_sans_and_merges_gateway_client_cert() {
    use k8s_openapi::api::core::v1::{ConfigMap, Secret};

    let (ca_cert, _) = test_cert_pair("ca.example.com");
    let (client_cert, client_key) = test_cert_pair("client.example.com");

    let mut f = Fixture::new();
    f.inputs.gateways = vec![obj("
metadata: {name: gw, namespace: ml}
spec:
  gatewayClassName: smg
  listeners: [{name: http, port: 80, protocol: HTTP}]
  tls:
    backend:
      clientCertificateRef: {name: gw-client}")];
    let mut ca_cm = ConfigMap::default();
    ca_cm.metadata.namespace = Some("ml".to_owned());
    ca_cm.metadata.name = Some("pool-ca".to_owned());
    ca_cm.data = Some(BTreeMap::from([("ca.crt".to_owned(), ca_cert.clone())]));
    f.inputs.config_maps = vec![Arc::new(ca_cm)];

    let mut client_secret = Secret::default();
    client_secret.metadata.namespace = Some("ml".to_owned());
    client_secret.metadata.name = Some("gw-client".to_owned());
    client_secret.string_data = Some(BTreeMap::from([
        ("tls.crt".to_owned(), client_cert),
        ("tls.key".to_owned(), client_key.clone()),
    ]));
    f.inputs.secrets = vec![Arc::new(client_secret)];

    f.inputs.backend_tls_policies = vec![obj("
metadata: {name: llama-tls, namespace: ml, generation: 7}
spec:
  targetRefs:
  - group: inference.networking.k8s.io
    kind: InferencePool
    name: llama
  validation:
    caCertificateRefs:
    - group: ''
      kind: ConfigMap
      name: pool-ca
    hostname: Llama.ML.Svc.Cluster.Local
    subjectAltNames:
    - type: Hostname
      hostname: Llama.ML.Svc.Cluster.Local
    - type: URI
      uri: spiffe://cluster.local/ns/ml/sa/llama")];

    let state = f.compile();
    let policy_status = &state.status.backend_tls_policies[&ObjectKey::new("ml", "llama-tls")];
    assert_eq!(policy_status.len(), 1);
    assert_eq!(policy_status[0].ancestor_ref.name, "gw");
    assert_cond(
        &policy_status[0].conditions,
        types::ACCEPTED,
        "True",
        reasons::ACCEPTED,
    );
    assert_cond(
        &policy_status[0].conditions,
        types::RESOLVED_REFS,
        "True",
        reasons::RESOLVED_REFS,
    );

    let target = BackendTlsTargetKey::inference_pool("ml", "llama", None);
    let base = state.backend_tls[&target].as_ref().unwrap();
    assert_eq!(base.hostname, "llama.ml.svc.cluster.local");
    assert_eq!(base.ca_certificates, vec![ca_cert.into_bytes()]);
    assert!(!base.use_well_known_roots);
    assert_eq!(
        base.subject_alt_names,
        vec![
            CompiledSubjectAltName::Hostname("llama.ml.svc.cluster.local".to_owned()),
            CompiledSubjectAltName::Uri("spiffe://cluster.local/ns/ml/sa/llama".to_owned()),
        ]
    );
    assert!(base.client_certificate.is_none());

    // Unconfigured target returns Plaintext.
    let other_target = BackendTlsTargetKey::service("ml", "plaintext-svc", None);
    assert_eq!(
        state.backend_tls_for(&ObjectKey::new("ml", "gw"), &other_target),
        BackendTlsResolution::Plaintext
    );

    // `backend_tls_for` falls back from section_name to target-wide policy and attaches GEP-3155 client cert.
    let with_section = BackendTlsTargetKey::inference_pool("ml", "llama", Some("grpc".to_owned()));
    let BackendTlsResolution::Configured(effective) =
        state.backend_tls_for(&ObjectKey::new("ml", "gw"), &with_section)
    else {
        panic!("expected Configured backend TLS");
    };
    assert!(effective.client_certificate.is_some());
    assert_ne!(effective.digest, base.digest);
    assert!(!format!("{effective:?}").contains(&client_key));
    // The merged policy is built once per snapshot and shared by lookups.
    let BackendTlsResolution::Configured(again) =
        state.backend_tls_for(&ObjectKey::new("ml", "gw"), &target)
    else {
        panic!("expected Configured backend TLS");
    };
    assert!(Arc::ptr_eq(&effective, &again));

    // Mutating a certificate's key bytes before passing to `CompiledBackendTls::new`
    // or `with_client_certificate` recomputes both the embedded cert digest and
    // top-level policy digest.
    let mut mutated = effective.client_certificate.clone().unwrap();
    let old_cert_digest = mutated.digest;
    let (_, other_key) = test_cert_pair("other.example.com");
    mutated.key_pem = other_key.into_bytes();
    let from_new = CompiledBackendTls::new(
        base.ca_certificates.clone(),
        base.use_well_known_roots,
        base.hostname.clone(),
        base.subject_alt_names.clone(),
        Some(mutated.clone()),
    );
    let from_with = base.with_client_certificate(mutated);
    assert_ne!(
        from_new.client_certificate.as_ref().unwrap().digest,
        old_cert_digest
    );
    assert_ne!(from_new.digest, effective.digest);
    assert_eq!(from_new.digest, from_with.digest);
    assert_eq!(
        from_new.client_certificate.as_ref().unwrap().digest,
        from_with.client_certificate.as_ref().unwrap().digest
    );
}

#[test]
fn client_certificate_merges_are_built_once_per_routed_policy() {
    use k8s_openapi::api::core::v1::Secret;

    let (client_cert, client_key) = test_cert_pair("client.example.com");

    let mut f = Fixture::new();
    f.inputs.gateways = vec![obj("
metadata: {name: gw, namespace: ml}
spec:
  gatewayClassName: smg
  listeners: [{name: http, port: 80, protocol: HTTP}]
  tls:
    backend:
      clientCertificateRef: {name: gw-client}")];
    let mut client_secret = Secret::default();
    client_secret.metadata.namespace = Some("ml".to_owned());
    client_secret.metadata.name = Some("gw-client".to_owned());
    client_secret.string_data = Some(BTreeMap::from([
        ("tls.crt".to_owned(), client_cert),
        ("tls.key".to_owned(), client_key),
    ]));
    f.inputs.secrets = vec![Arc::new(client_secret)];
    f.inputs.http_routes = vec![obj("
metadata: {name: chat, namespace: ml}
spec:
  parentRefs: [{name: gw}]
  rules:
  - matches: [{path: {value: /a}}]
    backendRefs: [{name: svc-a, port: 443}]
  - matches: [{path: {value: /b}}]
    backendRefs: [{name: svc-b, port: 443}]")];
    f.inputs.backend_tls_policies = vec![obj("
metadata: {name: shared, namespace: ml}
spec:
  targetRefs:
  - {group: '', kind: Service, name: svc-a}
  - {group: '', kind: Service, name: svc-b}
  - {group: '', kind: Service, name: unrouted}
  validation: {wellKnownCACertificates: System, hostname: backend.local}")];
    let state = f.compile();
    let gw = ObjectKey::new("ml", "gw");
    let configured = |name: &str| match state
        .backend_tls_for(&gw, &BackendTlsTargetKey::service("ml", name, None))
    {
        BackendTlsResolution::Configured(tls) => tls,
        other => panic!("expected Configured backend TLS for {name}, got {other:?}"),
    };

    // Routed targets of one policy share one merge.
    let (a, b) = (configured("svc-a"), configured("svc-b"));
    assert!(a.client_certificate.is_some());
    assert!(Arc::ptr_eq(&a, &b));
    // A target no route of the Gateway uses is not precomputed, but a lookup
    // still merges the client certificate on demand.
    let cached = &state.backend_tls_with_client[&gw];
    assert_eq!(cached.len(), 2);
    assert!(!cached.contains_key(&BackendTlsTargetKey::service("ml", "unrouted", None)));
    let unrouted = configured("unrouted");
    assert_eq!(unrouted.client_certificate, a.client_certificate);
    assert_eq!(unrouted.digest, a.digest);
}

#[test]
fn backend_tls_policy_validation_and_conflict_resolution() {
    let mut f = Fixture::new();
    let gw_key = ObjectKey::new("ml", "gw");
    let target = BackendTlsTargetKey::inference_pool("ml", "llama", None);

    // Missing CA ConfigMap fails closed with InvalidCACertificateRef / NoValidCACertificate
    // AND backend_tls_for returns Invalid (never Plaintext!).
    f.config.config_maps_watched = true;
    f.inputs.backend_tls_policies = vec![obj("
metadata: {name: missing-ca, namespace: ml}
spec:
  targetRefs: [{group: inference.networking.k8s.io, kind: InferencePool, name: llama}]
  validation:
    caCertificateRefs: [{group: '', kind: ConfigMap, name: nope}]
    hostname: llama.local")];
    let state = f.compile();
    assert!(matches!(
        state.backend_tls_for(&gw_key, &target),
        BackendTlsResolution::Invalid(_)
    ));
    let conds =
        &state.status.backend_tls_policies[&ObjectKey::new("ml", "missing-ca")][0].conditions;
    assert_cond(
        conds,
        types::ACCEPTED,
        "False",
        reasons::NO_VALID_CA_CERTIFICATE,
    );
    assert_cond(
        conds,
        types::RESOLVED_REFS,
        "False",
        reasons::INVALID_CA_CERTIFICATE_REF,
    );
    assert!(cond(conds, types::RESOLVED_REFS)
        .message
        .contains("ConfigMap ml/nope not found"));

    // Without the ConfigMap watch the message names the disabled watch.
    f.config.config_maps_watched = false;
    let state = f.compile();
    let conds =
        &state.status.backend_tls_policies[&ObjectKey::new("ml", "missing-ca")][0].conditions;
    assert!(cond(conds, types::RESOLVED_REFS)
        .message
        .contains("does not watch ConfigMaps"));
    assert!(matches!(
        state.backend_tls_for(&gw_key, &target),
        BackendTlsResolution::Invalid(_)
    ));

    // Unsupported CA ref kind fails closed with InvalidKind.
    f.inputs.backend_tls_policies = vec![obj("
metadata: {name: bad-kind, namespace: ml}
spec:
  targetRefs: [{group: inference.networking.k8s.io, kind: InferencePool, name: llama}]
  validation:
    caCertificateRefs: [{group: '', kind: Service, name: svc}]
    hostname: llama.local")];
    let state = f.compile();
    assert!(matches!(
        state.backend_tls_for(&gw_key, &target),
        BackendTlsResolution::Invalid(_)
    ));
    let conds = &state.status.backend_tls_policies[&ObjectKey::new("ml", "bad-kind")][0].conditions;
    assert_cond(conds, types::RESOLVED_REFS, "False", reasons::INVALID_KIND);

    // Both caCertificateRefs and wellKnownCACertificates set -> Invalid (fails closed).
    f.inputs.backend_tls_policies = vec![obj("
metadata: {name: both-ca, namespace: ml}
spec:
  targetRefs: [{group: inference.networking.k8s.io, kind: InferencePool, name: llama}]
  validation:
    caCertificateRefs: [{group: '', kind: ConfigMap, name: a}]
    wellKnownCACertificates: System
    hostname: llama.local")];
    let state = f.compile();
    assert!(matches!(
        state.backend_tls_for(&gw_key, &target),
        BackendTlsResolution::Invalid(_)
    ));
    let conds = &state.status.backend_tls_policies[&ObjectKey::new("ml", "both-ca")][0].conditions;
    assert_cond(conds, types::ACCEPTED, "False", reasons::INVALID);

    // Invalid section-specific policy fails closed rather than falling back to target-wide policy.
    f.inputs.backend_tls_policies = vec![
        obj("
metadata: {name: whole-ok, namespace: ml}
spec:
  targetRefs: [{group: inference.networking.k8s.io, kind: InferencePool, name: llama}]
  validation: {wellKnownCACertificates: System, hostname: whole.local}"),
        obj("
metadata: {name: section-bad, namespace: ml}
spec:
  targetRefs: [{group: inference.networking.k8s.io, kind: InferencePool, name: llama, sectionName: grpc}]
  validation: {caCertificateRefs: [{group: '', kind: ConfigMap, name: missing}], hostname: grpc.local}"),
    ];
    let state = f.compile();
    assert!(matches!(
        state.backend_tls_for(
            &gw_key,
            &BackendTlsTargetKey::inference_pool("ml", "llama", Some("grpc".to_owned()))
        ),
        BackendTlsResolution::Invalid(_)
    ));
    assert!(matches!(
        state.backend_tls_for(
            &gw_key,
            &BackendTlsTargetKey::inference_pool("ml", "llama", Some("http".to_owned()))
        ),
        BackendTlsResolution::Configured(ref c) if c.hostname == "whole.local"
    ));

    // Conflict resolution: oldest creationTimestamp wins; newer policy gets Accepted: False / Conflicted.
    f.inputs.backend_tls_policies = vec![
        obj("
metadata: {name: newer, namespace: ml, creationTimestamp: '2025-02-01T00:00:00Z'}
spec:
  targetRefs: [{group: inference.networking.k8s.io, kind: InferencePool, name: llama}]
  validation: {wellKnownCACertificates: System, hostname: newer.local}"),
        obj("
metadata: {name: older, namespace: ml, creationTimestamp: '2025-01-01T00:00:00Z'}
spec:
  targetRefs: [{group: inference.networking.k8s.io, kind: InferencePool, name: llama}]
  validation: {wellKnownCACertificates: System, hostname: older.local}"),
    ];
    let state = f.compile();
    assert_eq!(
        state.backend_tls[&target].as_ref().unwrap().hostname,
        "older.local"
    );
    assert_cond(
        &state.status.backend_tls_policies[&ObjectKey::new("ml", "older")][0].conditions,
        types::ACCEPTED,
        "True",
        reasons::ACCEPTED,
    );
    assert_cond(
        &state.status.backend_tls_policies[&ObjectKey::new("ml", "newer")][0].conditions,
        types::ACCEPTED,
        "False",
        reasons::CONFLICTED,
    );
}

#[test]
fn backend_tls_policy_with_some_bad_ca_refs_stays_accepted_but_fails_closed() {
    use k8s_openapi::api::core::v1::ConfigMap;

    let mut f = Fixture::new();
    f.config.config_maps_watched = true;
    let mut ca = ConfigMap::default();
    ca.metadata.namespace = Some("ml".to_owned());
    ca.metadata.name = Some("good-ca".to_owned());
    let (good_ca_cert, _) = test_cert_pair("good-ca.example.com");
    ca.data = Some(BTreeMap::from([("ca.crt".to_owned(), good_ca_cert)]));
    f.inputs.config_maps = vec![Arc::new(ca)];
    f.inputs.backend_tls_policies = vec![obj("
metadata: {name: partial, namespace: ml}
spec:
  targetRefs: [{group: inference.networking.k8s.io, kind: InferencePool, name: llama}]
  validation:
    caCertificateRefs:
    - {group: '', kind: ConfigMap, name: good-ca}
    - {group: '', kind: ConfigMap, name: gone-1}
    - {group: '', kind: ConfigMap, name: gone-2}
    hostname: llama.local")];
    let state = f.compile();
    let conds = &state.status.backend_tls_policies[&ObjectKey::new("ml", "partial")][0].conditions;
    assert_cond(conds, types::ACCEPTED, "True", reasons::ACCEPTED);
    assert_cond(
        conds,
        types::RESOLVED_REFS,
        "False",
        reasons::INVALID_CA_CERTIFICATE_REF,
    );
    let message = &cond(conds, types::RESOLVED_REFS).message;
    assert!(message.contains("gone-1") && message.contains("gone-2"));
    assert!(matches!(
        state.backend_tls_for(
            &ObjectKey::new("ml", "gw"),
            &BackendTlsTargetKey::inference_pool("ml", "llama", None)
        ),
        BackendTlsResolution::Invalid(_)
    ));
}

#[test]
fn a_partially_conflicted_backend_tls_policy_never_downgrades_its_other_targets() {
    let mut f = Fixture::new();
    let gw_key = ObjectKey::new("ml", "gw");
    let pool = BackendTlsTargetKey::inference_pool("ml", "llama", None);
    let svc = BackendTlsTargetKey::service("ml", "secure-svc", None);
    f.inputs.backend_tls_policies = vec![
        obj("
metadata: {name: older, namespace: ml, creationTimestamp: '2025-01-01T00:00:00Z'}
spec:
  targetRefs: [{group: inference.networking.k8s.io, kind: InferencePool, name: llama}]
  validation: {wellKnownCACertificates: System, hostname: older.local}"),
        obj("
metadata: {name: newer, namespace: ml, creationTimestamp: '2025-02-01T00:00:00Z'}
spec:
  targetRefs:
  - {group: inference.networking.k8s.io, kind: InferencePool, name: llama}
  - {group: '', kind: Service, name: secure-svc}
  validation: {wellKnownCACertificates: System, hostname: newer.local}"),
    ];
    let state = f.compile();
    assert!(matches!(
        state.backend_tls_for(&gw_key, &pool),
        BackendTlsResolution::Configured(ref c) if c.hostname == "older.local"
    ));
    // The target only the conflicted policy names fails closed, not plaintext.
    assert!(matches!(
        state.backend_tls_for(&gw_key, &svc),
        BackendTlsResolution::Invalid(_)
    ));
}

#[test]
fn an_invalid_older_backend_tls_policy_keeps_its_targets() {
    let mut f = Fixture::new();
    f.config.config_maps_watched = true;
    let gw_key = ObjectKey::new("ml", "gw");
    let pool = BackendTlsTargetKey::inference_pool("ml", "llama", None);
    // The older policy's private CA is gone: its target must not switch to
    // the newer policy's system roots.
    f.inputs.backend_tls_policies = vec![
        obj("
metadata: {name: older, namespace: ml, creationTimestamp: '2025-01-01T00:00:00Z'}
spec:
  targetRefs: [{group: inference.networking.k8s.io, kind: InferencePool, name: llama}]
  validation:
    caCertificateRefs: [{group: '', kind: ConfigMap, name: private-ca}]
    hostname: older.local"),
        obj("
metadata: {name: newer, namespace: ml, creationTimestamp: '2025-02-01T00:00:00Z'}
spec:
  targetRefs: [{group: inference.networking.k8s.io, kind: InferencePool, name: llama}]
  validation: {wellKnownCACertificates: System, hostname: newer.local}"),
    ];
    let state = f.compile();
    assert!(matches!(
        state.backend_tls_for(&gw_key, &pool),
        BackendTlsResolution::Invalid(_)
    ));
    assert_cond(
        &state.status.backend_tls_policies[&ObjectKey::new("ml", "newer")][0].conditions,
        types::ACCEPTED,
        "False",
        reasons::CONFLICTED,
    );
}

#[test]
fn invalid_gateway_client_certificate_fails_closed_instead_of_downgrading_mtls() {
    let gw_key = ObjectKey::new("ml", "gw");
    let target = BackendTlsTargetKey::inference_pool("ml", "llama", None);
    let policy: Arc<BackendTLSPolicy> = obj("
metadata: {name: llama-tls, namespace: ml}
spec:
  targetRefs: [{group: inference.networking.k8s.io, kind: InferencePool, name: llama}]
  validation: {wellKnownCACertificates: System, hostname: llama.local}");

    // 1. Cross-namespace clientCertificateRef without ReferenceGrant -> Invalid (no downgrade to one-way TLS).
    let mut f = Fixture::new();
    f.inputs.gateways = vec![obj("
metadata: {name: gw, namespace: ml}
spec:
  gatewayClassName: smg
  listeners: [{name: http, port: 80, protocol: HTTP}]
  tls:
    backend:
      clientCertificateRef: {name: client, namespace: other}")];
    f.inputs.backend_tls_policies = vec![policy.clone()];
    let state = f.compile();
    assert!(state.gateways[0].backend_client_certificate_error.is_some());
    assert!(matches!(
        state.backend_tls_for(&gw_key, &target),
        BackendTlsResolution::Invalid(_)
    ));

    // 2. Same-namespace clientCertificateRef whose Secret is not loaded (even with require_secret_objects = false) -> Invalid.
    let mut f = Fixture::new();
    f.inputs.gateways = vec![obj("
metadata: {name: gw, namespace: ml}
spec:
  gatewayClassName: smg
  listeners: [{name: http, port: 80, protocol: HTTP}]
  tls:
    backend:
      clientCertificateRef: {name: missing-secret}")];
    f.inputs.backend_tls_policies = vec![policy];
    let state = f.compile();
    assert!(matches!(
        state.backend_tls_for(&gw_key, &target),
        BackendTlsResolution::Invalid(_)
    ));
}

#[test]
fn request_mirror_enforces_reference_grant_and_compiles_retry() {
    use std::time::Duration;

    use crate::matcher::MirrorFraction;

    let mut f = Fixture::new();
    f.inputs.http_routes = vec![obj("
metadata: {name: chat, namespace: ml}
spec:
  parentRefs: [{name: gw}]
  rules:
  - matches: [{path: {value: /v1}}]
    filters:
    - type: RequestMirror
      requestMirror:
        backendRef: {name: local-shadow, port: 8080}
        percent: 25
    - type: RequestMirror
      requestMirror:
        backendRef: {name: remote-shadow, namespace: analytics, port: 8080}
        fraction: {numerator: 1, denominator: 10}
    backendRefs: [{group: inference.networking.k8s.io, kind: InferencePool, name: llama}]
    retry: {codes: [502, 503], backoff: 100ms, attempts: 2}")];

    // Without ReferenceGrant in `analytics`, remote mirror fails closed (RefNotPermitted) and is omitted.
    let state = f.compile();
    assert_cond(
        &route_conditions(&state, "chat"),
        types::ACCEPTED,
        "True",
        reasons::ACCEPTED,
    );
    assert_cond(
        &route_conditions(&state, "chat"),
        types::RESOLVED_REFS,
        "False",
        reasons::REF_NOT_PERMITTED,
    );
    let m = state
        .match_request(
            80,
            "any.host",
            &Method::GET,
            "/v1/x",
            None,
            &HeaderMap::new(),
        )
        .unwrap();
    let mirrors: Vec<_> = m.rule.mirrors().collect();
    assert_eq!(mirrors.len(), 1);
    assert_eq!(
        mirrors[0].target.key(),
        ObjectKey::new("ml", "local-shadow")
    );
    assert_eq!(
        mirrors[0].fraction,
        MirrorFraction {
            numerator: 25,
            denominator: 100,
        }
    );
    let retry = m.rule.retry.as_ref().unwrap();
    assert_eq!(retry.codes, vec![502, 503]);
    assert_eq!(retry.backoff, Some(Duration::from_millis(100)));
    assert_eq!(retry.attempts, Some(2));

    // With matching ReferenceGrant in `analytics`, both mirrors compile and ResolvedRefs is True.
    f.inputs.reference_grants = vec![obj("
metadata: {name: allow-mirror, namespace: analytics}
spec:
  from: [{group: gateway.networking.k8s.io, kind: HTTPRoute, namespace: ml}]
  to: [{group: '', kind: Service, name: remote-shadow}]")];
    let state = f.compile();
    assert_cond(
        &route_conditions(&state, "chat"),
        types::RESOLVED_REFS,
        "True",
        reasons::RESOLVED_REFS,
    );
    let m = state
        .match_request(
            80,
            "any.host",
            &Method::GET,
            "/v1/x",
            None,
            &HeaderMap::new(),
        )
        .unwrap();
    let mirrors: Vec<_> = m.rule.mirrors().collect();
    assert_eq!(mirrors.len(), 2);
    assert_eq!(
        mirrors[1].target.key(),
        ObjectKey::new("analytics", "remote-shadow")
    );
    assert_eq!(
        mirrors[1].fraction,
        MirrorFraction {
            numerator: 1,
            denominator: 10,
        }
    );

    // Invalid mirror ratio or invalid retry code rejects the route fail-closed.
    f.inputs.http_routes = vec![obj("
metadata: {name: bad-mirror, namespace: ml}
spec:
  parentRefs: [{name: gw}]
  rules:
  - filters: [{type: RequestMirror, requestMirror: {backendRef: {name: s, port: 80}, percent: 150}}]
    backendRefs: [{name: ok, port: 80}]")];
    let state = f.compile();
    assert_cond(
        &route_conditions(&state, "bad-mirror"),
        types::ACCEPTED,
        "False",
        "UnsupportedValue",
    );

    // A missing mirror target is reported even when the rule fails for an
    // unrelated reason (here, an invalid mirror ratio on the same rule).
    f.inputs.http_routes = vec![obj("
metadata: {name: bad-mirror, namespace: ml}
spec:
  parentRefs: [{name: gw}]
  rules:
  - filters: [{type: RequestMirror, requestMirror: {backendRef: {name: s, namespace: other, port: 80}, percent: 150}}]
    backendRefs: [{name: ok, port: 80}]")];
    let state = f.compile();
    let conds = route_conditions(&state, "bad-mirror");
    assert_cond(&conds, types::ACCEPTED, "False", "UnsupportedValue");
    assert_cond(
        &conds,
        types::RESOLVED_REFS,
        "False",
        reasons::REF_NOT_PERMITTED,
    );
}

#[test]
fn an_out_of_range_retry_rejects_only_its_route() {
    let mut f = Fixture::new();
    f.inputs.http_routes = vec![
        obj("
metadata: {name: bad-retry, namespace: ml}
spec:
  parentRefs: [{name: gw}]
  rules:
  - matches: [{path: {value: /bad}}]
    backendRefs: [{name: ok, port: 80}]
    retry: {attempts: -1}"),
        obj("
metadata: {name: good, namespace: ml}
spec:
  parentRefs: [{name: gw}]
  rules:
  - matches: [{path: {value: /good}}]
    backendRefs: [{name: ok, port: 80}]
    retry: {codes: [503], attempts: 2}"),
    ];
    let state = f.compile();
    assert_cond(
        &route_conditions(&state, "bad-retry"),
        types::ACCEPTED,
        "False",
        "UnsupportedValue",
    );
    assert_cond(
        &route_conditions(&state, "good"),
        types::ACCEPTED,
        "True",
        reasons::ACCEPTED,
    );
    assert_eq!(select(&state, "/good").as_deref(), Some("ml/ok"));
    assert_eq!(select(&state, "/bad"), None);
}

#[test]
fn compilation_is_deterministic() {
    let f = Fixture::new();
    assert_eq!(f.compile().status, f.compile().status);
}

#[test]
fn empty_allowed_routes_kinds_defaults_to_http_route() {
    let mut f = Fixture::new();
    f.inputs.gateways = vec![obj("
metadata: {name: gw, namespace: ml}
spec:
  gatewayClassName: smg
  listeners:
  - {name: http, port: 80, protocol: HTTP, allowedRoutes: {kinds: []}}")];
    let state = f.compile();
    let listener = &state.status.gateways[&ObjectKey::new("ml", "gw")]
        .listeners
        .as_ref()
        .unwrap()[0];
    assert_eq!(listener.supported_kinds.len(), 1);
    assert_eq!(listener.supported_kinds[0].kind, "HTTPRoute");
    assert_cond(
        &listener.conditions,
        types::PROGRAMMED,
        "True",
        reasons::PROGRAMMED,
    );
    assert_eq!(listener.attached_routes, 1);
}

#[test]
fn malformed_namespace_selector_fails_closed_while_valid_notin_matches_absent_key() {
    for expr in [
        "{key: env, operator: In, values: []}",
        "{key: env, operator: NotIn, values: []}",
        "{key: env, operator: Exists, values: [prod]}",
        "{key: env, operator: Bogus, values: [prod]}",
    ] {
        let mut f = Fixture::new();
        f.inputs.gateways = vec![obj(&format!(
            "
metadata: {{name: gw, namespace: ml}}
spec:
  gatewayClassName: smg
  listeners:
  - name: http
    port: 80
    protocol: HTTP
    allowedRoutes:
      namespaces:
        from: Selector
        selector:
          matchExpressions: [{expr}]"
        ))];
        let state = f.compile();
        let listener = &state.status.gateways[&ObjectKey::new("ml", "gw")]
            .listeners
            .as_ref()
            .unwrap()[0];
        assert_cond(
            &listener.conditions,
            types::ACCEPTED,
            "False",
            reasons::INVALID,
        );
        assert_cond(
            &listener.conditions,
            types::PROGRAMMED,
            "False",
            reasons::INVALID,
        );
        assert!(state.routes.listeners().is_empty(), "{expr}");
    }

    // Valid NotIn with non-empty values still matches a namespace lacking the label key.
    let mut f = Fixture::new();
    f.inputs
        .namespace_labels
        .insert("other".to_owned(), BTreeMap::new());
    f.inputs.gateways = vec![obj("
metadata: {name: gw, namespace: ml}
spec:
  gatewayClassName: smg
  listeners:
  - name: http
    port: 80
    protocol: HTTP
    allowedRoutes:
      namespaces:
        from: Selector
        selector:
          matchExpressions: [{key: env, operator: NotIn, values: [prod]}]")];
    f.inputs.http_routes = vec![obj("
metadata: {name: r, namespace: other}
spec:
  parentRefs: [{name: gw, namespace: ml}]
  rules: [{backendRefs: [{name: svc, port: 80}]}]")];
    let state = f.compile();
    assert_cond(
        &state.status.http_routes[&ObjectKey::new("other", "r")][0].conditions,
        types::ACCEPTED,
        "True",
        reasons::ACCEPTED,
    );
}

#[test]
fn zero_weight_inference_pool_validates_without_serving_or_status() {
    let mut f = Fixture::new();
    f.inputs.http_routes = vec![obj("
metadata: {name: chat, namespace: ml}
spec:
  parentRefs: [{name: gw}]
  rules:
  - backendRefs:
    - {group: inference.networking.k8s.io, kind: InferencePool, name: llama, weight: 0}
    - {name: svc, port: 80, weight: 1}")];
    let state = f.compile();
    assert_cond(
        &route_conditions(&state, "chat"),
        types::ACCEPTED,
        "True",
        reasons::ACCEPTED,
    );
    assert_cond(
        &route_conditions(&state, "chat"),
        types::RESOLVED_REFS,
        "True",
        reasons::RESOLVED_REFS,
    );
    assert!(
        !state
            .inference_pools
            .contains_key(&ObjectKey::new("ml", "llama")),
        "weight-0 InferencePool must not be registered for serving"
    );
    assert!(
        !state
            .status
            .inference_pools
            .contains_key(&ObjectKey::new("ml", "llama")),
        "weight-0 InferencePool must not receive pool parent status"
    );
}

#[test]
fn inference_pool_parent_statuses_are_capped_at_32() {
    let mut f = Fixture::new();
    f.inputs.gateways = (0..35)
        .map(|i| {
            obj(&format!(
                "
metadata: {{name: gw-{i:02}, namespace: ml}}
spec:
  gatewayClassName: smg
  listeners:
  - {{name: http, port: {}, protocol: HTTP}}",
                8000 + i
            ))
        })
        .collect();
    let parent_refs: String = (0..35)
        .map(|i| format!("{{name: gw-{i:02}}}"))
        .collect::<Vec<_>>()
        .join(", ");
    f.inputs.http_routes = vec![obj(&format!(
        "
metadata: {{name: chat, namespace: ml}}
spec:
  parentRefs: [{parent_refs}]
  rules:
  - backendRefs:
    - {{group: inference.networking.k8s.io, kind: InferencePool, name: llama}}"
    ))];
    let state = f.compile();
    let pool_key = ObjectKey::new("ml", "llama");
    assert_eq!(state.inference_pools[&pool_key].referenced_by.len(), 35);
    assert_eq!(state.status.inference_pools[&pool_key].len(), 32);
}

#[test]
fn mixed_allowed_routes_kinds_still_programs_and_serves_http_routes() {
    let mut f = Fixture::new();
    f.inputs.gateways = vec![obj("
metadata: {name: gw, namespace: ml}
spec:
  gatewayClassName: smg
  listeners:
  - name: http
    port: 80
    protocol: HTTP
    allowedRoutes:
      kinds:
      - {kind: HTTPRoute}
      - {kind: GRPCRoute}
  - name: https-nocert
    port: 443
    protocol: HTTPS
    allowedRoutes:
      kinds:
      - {kind: HTTPRoute}
      - {kind: GRPCRoute}")];
    f.inputs.http_routes = vec![obj("
metadata: {name: chat, namespace: ml}
spec:
  parentRefs: [{name: gw, sectionName: http}]
  rules:
  - backendRefs: [{name: svc, port: 80}]")];
    let state = f.compile();
    let gw = &state.status.gateways[&ObjectKey::new("ml", "gw")];
    let listeners = gw.listeners.as_deref().unwrap();

    // Mixed kinds on HTTP: ResolvedRefs=False/InvalidRouteKinds, supportedKinds=[HTTPRoute],
    // Programmed=True, and HTTPRoute traffic still matches.
    assert_cond(
        &listeners[0].conditions,
        types::RESOLVED_REFS,
        "False",
        reasons::INVALID_ROUTE_KINDS,
    );
    assert_cond(
        &listeners[0].conditions,
        types::PROGRAMMED,
        "True",
        reasons::PROGRAMMED,
    );
    assert_eq!(listeners[0].supported_kinds.len(), 1);
    assert_eq!(listeners[0].supported_kinds[0].kind, "HTTPRoute");
    assert_eq!(listeners[0].attached_routes, 1);
    assert_eq!(select(&state, "/").as_deref(), Some("ml/svc"));

    // Mixed kinds on HTTPS without a certificate still blocks programming.
    assert_cond(
        &listeners[1].conditions,
        types::RESOLVED_REFS,
        "False",
        reasons::INVALID_CERTIFICATE_REF,
    );
    assert_cond(
        &listeners[1].conditions,
        types::PROGRAMMED,
        "False",
        reasons::INVALID,
    );
}

#[test]
fn malformed_label_keys_and_values_in_namespace_selector_fail_closed() {
    let invalid_selectors = [
        "{matchExpressions: [{key: 'team/name/extra', operator: DoesNotExist}]}",
        "{matchLabels: {'team/name/extra': ok}}",
        "{matchLabels: {env: 'bad value'}}",
        "{matchExpressions: [{key: env, operator: In, values: ['bad value']}]}",
        "{matchExpressions: [{key: 'BAD_PREFIX/name', operator: Exists}]}",
    ];
    for selector in invalid_selectors {
        let mut f = Fixture::new();
        f.inputs.gateways = vec![obj(&format!(
            "
metadata: {{name: gw, namespace: ml}}
spec:
  gatewayClassName: smg
  listeners:
  - name: http
    port: 80
    protocol: HTTP
    allowedRoutes:
      namespaces:
        from: Selector
        selector: {selector}"
        ))];
        f.inputs.http_routes = vec![obj("
metadata: {name: chat, namespace: other}
spec:
  parentRefs: [{name: gw, namespace: ml}]
  rules: [{backendRefs: [{name: svc, port: 80}]}]")];
        f.inputs.namespace_labels.insert(
            "other".to_owned(),
            BTreeMap::from([("env".to_owned(), "prod".to_owned())]),
        );
        let state = f.compile();
        let gw = &state.status.gateways[&ObjectKey::new("ml", "gw")];
        let listener = &gw.listeners.as_deref().unwrap()[0];
        assert_cond(
            &listener.conditions,
            types::ACCEPTED,
            "False",
            reasons::INVALID,
        );
        assert!(state.routes.listeners().is_empty(), "selector {selector}");
    }

    // Valid prefixed key with DoesNotExist still matches namespaces lacking the key.
    let mut f = Fixture::new();
    f.inputs.gateways = vec![obj("
metadata: {name: gw, namespace: ml}
spec:
  gatewayClassName: smg
  listeners:
  - name: http
    port: 80
    protocol: HTTP
    allowedRoutes:
      namespaces:
        from: Selector
        selector:
          matchExpressions:
          - {key: example.com/restricted, operator: DoesNotExist}")];
    f.inputs.http_routes = vec![obj("
metadata: {name: chat, namespace: other}
spec:
  parentRefs: [{name: gw, namespace: ml}]
  rules: [{backendRefs: [{name: svc, port: 80}]}]")];
    f.inputs
        .namespace_labels
        .insert("other".to_owned(), BTreeMap::new());
    let state = f.compile();
    assert_eq!(select(&state, "/").as_deref(), Some("other/svc"));
}

#[test]
fn malformed_ca_certificate_pem_fails_closed_with_no_valid_ca_certificate() {
    use k8s_openapi::api::core::v1::ConfigMap;

    for bad_ca_value in [
        "not-a-certificate",
        "-----BEGIN CERTIFICATE-----\nYWJj\n-----END CERTIFICATE-----",
    ] {
        let mut f = Fixture::new();
        f.config.config_maps_watched = true;
        let mut bad_ca = ConfigMap::default();
        bad_ca.metadata.namespace = Some("ml".to_owned());
        bad_ca.metadata.name = Some("bad-ca".to_owned());
        bad_ca.data = Some(BTreeMap::from([(
            "ca.crt".to_owned(),
            bad_ca_value.to_owned(),
        )]));
        f.inputs.config_maps = vec![Arc::new(bad_ca)];
        f.inputs.backend_tls_policies = vec![obj("
metadata: {name: bad-pem, namespace: ml}
spec:
  targetRefs: [{group: inference.networking.k8s.io, kind: InferencePool, name: llama}]
  validation:
    caCertificateRefs: [{group: '', kind: ConfigMap, name: bad-ca}]
    hostname: llama.local")];

        let state = f.compile();
        let conds =
            &state.status.backend_tls_policies[&ObjectKey::new("ml", "bad-pem")][0].conditions;
        assert_cond(
            conds,
            types::ACCEPTED,
            "False",
            reasons::NO_VALID_CA_CERTIFICATE,
        );
        assert_cond(
            conds,
            types::RESOLVED_REFS,
            "False",
            reasons::INVALID_CA_CERTIFICATE_REF,
        );
        assert!(matches!(
            state.backend_tls_for(
                &ObjectKey::new("ml", "gw"),
                &BackendTlsTargetKey::inference_pool("ml", "llama", None),
            ),
            BackendTlsResolution::Invalid(_)
        ));
    }
}

#[test]
fn non_empty_backend_tls_options_and_empty_subject_alt_names_fail_closed() {
    let gw = ObjectKey::new("ml", "gw");
    let target = BackendTlsTargetKey::inference_pool("ml", "llama", None);

    // Non-empty options fails closed.
    let mut f = Fixture::new();
    f.inputs.backend_tls_policies = vec![obj("
metadata: {name: with-opts, namespace: ml}
spec:
  targetRefs: [{group: inference.networking.k8s.io, kind: InferencePool, name: llama}]
  options: {'smg.ai/min-tls-version': '1.3'}
  validation: {wellKnownCACertificates: System, hostname: llama.local}")];
    let state = f.compile();
    let conds =
        &state.status.backend_tls_policies[&ObjectKey::new("ml", "with-opts")][0].conditions;
    assert_cond(conds, types::ACCEPTED, "False", reasons::INVALID);
    assert!(matches!(
        state.backend_tls_for(&gw, &target),
        BackendTlsResolution::Invalid(_)
    ));

    // Empty options map stays valid.
    f.inputs.backend_tls_policies = vec![obj("
metadata: {name: empty-opts, namespace: ml}
spec:
  targetRefs: [{group: inference.networking.k8s.io, kind: InferencePool, name: llama}]
  options: {}
  validation: {wellKnownCACertificates: System, hostname: llama.local}")];
    let state = f.compile();
    assert!(matches!(
        state.backend_tls_for(&gw, &target),
        BackendTlsResolution::Configured(_)
    ));

    // Explicitly empty subjectAltNames: [] fails closed.
    f.inputs.backend_tls_policies = vec![obj("
metadata: {name: empty-sans, namespace: ml}
spec:
  targetRefs: [{group: inference.networking.k8s.io, kind: InferencePool, name: llama}]
  validation:
    wellKnownCACertificates: System
    hostname: llama.local
    subjectAltNames: []")];
    let state = f.compile();
    let conds =
        &state.status.backend_tls_policies[&ObjectKey::new("ml", "empty-sans")][0].conditions;
    assert_cond(conds, types::ACCEPTED, "False", reasons::INVALID);
    assert!(matches!(
        state.backend_tls_for(&gw, &target),
        BackendTlsResolution::Invalid(_)
    ));
}

#[test]
fn newer_conflicting_policy_with_failing_ca_reports_conflicted() {
    use k8s_openapi::api::core::v1::ConfigMap;

    let mut f = Fixture::new();
    f.config.config_maps_watched = true;
    let mut ca = ConfigMap::default();
    ca.metadata.namespace = Some("ml".to_owned());
    ca.metadata.name = Some("good-ca".to_owned());
    let (good_ca_cert, _) = test_cert_pair("good-ca.example.com");
    ca.data = Some(BTreeMap::from([("ca.crt".to_owned(), good_ca_cert)]));
    f.inputs.config_maps = vec![Arc::new(ca)];
    f.inputs.backend_tls_policies = vec![
        obj("
metadata: {name: older, namespace: ml, creationTimestamp: '2025-01-01T00:00:00Z'}
spec:
  targetRefs: [{group: inference.networking.k8s.io, kind: InferencePool, name: llama}]
  validation: {wellKnownCACertificates: System, hostname: older.local}"),
        obj("
metadata: {name: newer-partial-ca, namespace: ml, creationTimestamp: '2025-02-01T00:00:00Z'}
spec:
  targetRefs:
  - {group: inference.networking.k8s.io, kind: InferencePool, name: llama}
  - {group: '', kind: Service, name: svc-only-newer}
  validation:
    caCertificateRefs:
    - {group: '', kind: ConfigMap, name: good-ca}
    - {group: '', kind: ConfigMap, name: missing-ca}
    hostname: newer.local"),
        obj("
metadata: {name: newer-with-opts, namespace: ml, creationTimestamp: '2025-03-01T00:00:00Z'}
spec:
  targetRefs: [{group: inference.networking.k8s.io, kind: InferencePool, name: llama}]
  options: {'smg.ai/min-tls-version': '1.3'}
  validation: {wellKnownCACertificates: System, hostname: newer-opts.local}"),
    ];

    let state = f.compile();
    let newer_conds =
        &state.status.backend_tls_policies[&ObjectKey::new("ml", "newer-partial-ca")][0].conditions;
    assert_cond(newer_conds, types::ACCEPTED, "False", reasons::CONFLICTED);
    assert_cond(
        newer_conds,
        types::RESOLVED_REFS,
        "False",
        reasons::INVALID_CA_CERTIFICATE_REF,
    );
    let opts_conds =
        &state.status.backend_tls_policies[&ObjectKey::new("ml", "newer-with-opts")][0].conditions;
    assert_cond(opts_conds, types::ACCEPTED, "False", reasons::CONFLICTED);
    assert_cond(
        opts_conds,
        types::RESOLVED_REFS,
        "True",
        reasons::RESOLVED_REFS,
    );
    // Older owner still serves its target, while the unclaimed target on the
    // failing newer policy fails closed rather than falling back to plaintext.
    let BackendTlsResolution::Configured(tls) = state.backend_tls_for(
        &ObjectKey::new("ml", "gw"),
        &BackendTlsTargetKey::inference_pool("ml", "llama", None),
    ) else {
        panic!("older policy should keep ownership");
    };
    assert_eq!(tls.hostname, "older.local");
    assert!(matches!(
        state.backend_tls_for(
            &ObjectKey::new("ml", "gw"),
            &BackendTlsTargetKey::service("ml", "svc-only-newer", None),
        ),
        BackendTlsResolution::Invalid(_)
    ));
}

#[test]
fn backend_tls_policy_ancestors_beyond_16_are_rejected_fail_closed() {
    let mut f = Fixture::new();
    // Create 16 older Gateways (`gw-00`..`gw-15`) plus two newer ones including
    // an alphabetically earlier name (`aaa-newest`) to verify oldest-first
    // ordering prevents a new Gateway from displacing an older serving Gateway.
    let mut gateways: Vec<Arc<Gateway>> = (0..16)
        .map(|i| {
            obj(&format!(
                "
metadata: {{name: gw-{i:02}, namespace: ml, creationTimestamp: '2025-01-{:02}T00:00:00Z'}}
spec:
  gatewayClassName: smg
  listeners:
  - {{name: http, port: {}, protocol: HTTP}}",
                i + 1,
                8000 + i
            ))
        })
        .collect();
    gateways.push(obj("
metadata: {name: aaa-newest, namespace: ml, creationTimestamp: '2025-02-01T00:00:00Z'}
spec:
  gatewayClassName: smg
  listeners:
  - {name: http, port: 8016, protocol: HTTP}"));
    gateways.push(obj("
metadata: {name: gw-17, namespace: ml, creationTimestamp: '2025-02-02T00:00:00Z'}
spec:
  gatewayClassName: smg
  listeners:
  - {name: http, port: 8017, protocol: HTTP}"));
    f.inputs.gateways = gateways;

    let mut parent_names: Vec<String> = (0..16).map(|i| format!("gw-{i:02}")).collect();
    parent_names.push("aaa-newest".to_owned());
    parent_names.push("gw-17".to_owned());
    let parent_refs: String = parent_names
        .iter()
        .map(|n| format!("{{name: {n}}}"))
        .collect::<Vec<_>>()
        .join(", ");
    f.inputs.http_routes = vec![obj(&format!(
        "
metadata: {{name: chat, namespace: ml}}
spec:
  parentRefs: [{parent_refs}]
  rules:
  - backendRefs:
    - {{group: inference.networking.k8s.io, kind: InferencePool, name: llama}}"
    ))];
    f.inputs.backend_tls_policies = vec![obj("
metadata: {name: pool-tls, namespace: ml}
spec:
  targetRefs: [{group: inference.networking.k8s.io, kind: InferencePool, name: llama}]
  validation: {wellKnownCACertificates: System, hostname: llama.local}")];

    let state = f.compile();
    let ancestors = &state.status.backend_tls_policies[&ObjectKey::new("ml", "pool-tls")];
    assert_eq!(ancestors.len(), 16);
    assert!(ancestors
        .iter()
        .all(|a| a.ancestor_ref.name != "aaa-newest"));

    let target = BackendTlsTargetKey::inference_pool("ml", "llama", None);
    // First 16 (oldest) Gateways are admitted and configured.
    assert!(matches!(
        state.backend_tls_for(&ObjectKey::new("ml", "gw-00"), &target),
        BackendTlsResolution::Configured(_)
    ));
    assert!(matches!(
        state.backend_tls_for(&ObjectKey::new("ml", "gw-15"), &target),
        BackendTlsResolution::Configured(_)
    ));
    // Newer 17th+ Gateways (even alphabetically earlier `aaa-newest`) fail closed
    // AND surface the overflow on their HTTPRoute parent status.
    for excess in ["aaa-newest", "gw-17"] {
        assert!(matches!(
            state.backend_tls_for(&ObjectKey::new("ml", excess), &target),
            BackendTlsResolution::Invalid(_)
        ));
        let route_parents = &state.status.http_routes[&ObjectKey::new("ml", "chat")];
        let entry = route_parents
            .iter()
            .find(|p| p.parent_ref.name == excess)
            .expect("excess Gateway parent status");
        assert_cond(
            &entry.conditions,
            types::RESOLVED_REFS,
            "False",
            reasons::INVALID,
        );
    }
    // Admitted Gateways keep ResolvedRefs=True on the route.
    let route_parents = &state.status.http_routes[&ObjectKey::new("ml", "chat")];
    let gw0 = route_parents
        .iter()
        .find(|p| p.parent_ref.name == "gw-00")
        .unwrap();
    assert_cond(
        &gw0.conditions,
        types::RESOLVED_REFS,
        "True",
        reasons::RESOLVED_REFS,
    );

    // Invalid-CA policies that still own the target also signal overflow on the
    // 17th+ Gateway's HTTPRoute parent status.
    f.config.config_maps_watched = true;
    f.inputs.backend_tls_policies = vec![obj("
metadata: {name: pool-tls, namespace: ml}
spec:
  targetRefs: [{group: inference.networking.k8s.io, kind: InferencePool, name: llama}]
  validation:
    caCertificateRefs: [{group: '', kind: ConfigMap, name: missing-ca}]
    hostname: llama.local")];
    let invalid_state = f.compile();
    let invalid_route_parents = &invalid_state.status.http_routes[&ObjectKey::new("ml", "chat")];
    let excess_entry = invalid_route_parents
        .iter()
        .find(|p| p.parent_ref.name == "aaa-newest")
        .expect("excess Gateway parent status on invalid policy");
    assert_cond(
        &excess_entry.conditions,
        types::RESOLVED_REFS,
        "False",
        reasons::INVALID,
    );
}

#[test]
fn secret_string_data_overrides_data_and_empty_override_does_not_fall_back() {
    use k8s_openapi::{api::core::v1::Secret, ByteString};

    let mut f = Fixture::new();
    f.config.require_secret_objects = true;
    f.inputs.gateways = vec![obj("
metadata: {name: gw, namespace: ml}
spec:
  gatewayClassName: smg
  listeners:
  - name: https
    port: 443
    protocol: HTTPS
    tls: {certificateRefs: [{name: server-tls}]}")];

    let (test_cert_1, test_key_1) = test_cert_pair("old.example.com");
    let (test_cert_2, test_key_2) = test_cert_pair("new.example.com");

    // Both `data` (old pair 1) and `stringData` (rotated pair 2): `stringData` wins.
    let mut s = Secret::default();
    s.metadata.namespace = Some("ml".to_owned());
    s.metadata.name = Some("server-tls".to_owned());
    s.data = Some(BTreeMap::from([
        (
            "tls.crt".to_owned(),
            ByteString(test_cert_1.as_bytes().to_vec()),
        ),
        (
            "tls.key".to_owned(),
            ByteString(test_key_1.as_bytes().to_vec()),
        ),
    ]));
    s.string_data = Some(BTreeMap::from([
        ("tls.crt".to_owned(), test_cert_2.clone()),
        ("tls.key".to_owned(), test_key_2.clone()),
    ]));
    f.inputs.secrets = vec![Arc::new(s.clone())];
    let state = f.compile();
    let cert = state
        .listener_certificate(&ObjectKey::new("ml", "server-tls"))
        .expect("stringData pair should resolve");
    assert_eq!(cert.cert_pem, test_cert_2.as_bytes());
    assert_eq!(cert.key_pem, test_key_2.as_bytes());

    // Explicit empty `stringData["tls.key"]` must NOT fall back to `data["tls.key"]`.
    s.string_data = Some(BTreeMap::from([
        ("tls.crt".to_owned(), test_cert_1),
        ("tls.key".to_owned(), String::new()),
    ]));
    f.inputs.secrets = vec![Arc::new(s)];
    let empty_override = f.compile();
    assert!(empty_override
        .listener_certificate(&ObjectKey::new("ml", "server-tls"))
        .is_none());
    assert!(empty_override.routes.listeners().is_empty());
}

#[test]
fn rejected_inference_pool_does_not_consume_backend_tls_ancestor_slots() {
    let mut f = Fixture::new();
    // External endpoint picker causes pool `llama` to be rejected.
    f.inputs.inference_pools = vec![obj("
metadata: {name: llama, namespace: ml}
spec:
  selector: {matchLabels: {app: llama}}
  targetPorts: [{number: 8000}]
  endpointPickerRef: {name: external-epp}")];
    f.inputs.backend_tls_policies = vec![obj("
metadata: {name: pool-tls, namespace: ml}
spec:
  targetRefs: [{group: inference.networking.k8s.io, kind: InferencePool, name: llama}]
  validation: {wellKnownCACertificates: System, hostname: llama.local}")];

    let state = f.compile();
    // Rejected pool still receives diagnostic pool status, but does not consume
    // BackendTLSPolicy ancestor slots.
    assert!(state
        .status
        .inference_pools
        .contains_key(&ObjectKey::new("ml", "llama")));
    assert!(!state
        .status
        .backend_tls_policies
        .contains_key(&ObjectKey::new("ml", "pool-tls")));
}

#[test]
fn a_mirror_registers_its_pool_only_when_it_samples_traffic() {
    let pool_key = ObjectKey::new("ml", "llama");
    let policy_key = ObjectKey::new("ml", "pool-tls");
    for (sampling, served) in [
        ("", true),
        ("percent: 10", true),
        ("fraction: {numerator: 1, denominator: 2}", true),
        ("percent: 0", false),
        ("fraction: {numerator: 0}", false),
    ] {
        let mut f = Fixture::new();
        f.inputs.http_routes = vec![obj(&format!(
            "
metadata: {{name: chat, namespace: ml}}
spec:
  parentRefs: [{{name: gw}}]
  rules:
  - filters:
    - type: RequestMirror
      requestMirror:
        backendRef: {{group: inference.networking.k8s.io, kind: InferencePool, name: llama}}
        {sampling}
    backendRefs:
    - {{name: primary, port: 80}}"
        ))];
        f.inputs.backend_tls_policies = vec![obj("
metadata: {name: pool-tls, namespace: ml}
spec:
  targetRefs: [{group: inference.networking.k8s.io, kind: InferencePool, name: llama}]
  validation: {wellKnownCACertificates: System, hostname: llama.local}")];

        let state = f.compile();
        assert_eq!(
            state.inference_pools.contains_key(&pool_key),
            served,
            "mirror sampling `{sampling}` serving"
        );
        assert_eq!(
            state.status.inference_pools.contains_key(&pool_key),
            served,
            "mirror sampling `{sampling}` pool status"
        );
        assert_eq!(
            state.status.backend_tls_policies.contains_key(&policy_key),
            served,
            "mirror sampling `{sampling}` BackendTLSPolicy ancestor"
        );
    }
}
