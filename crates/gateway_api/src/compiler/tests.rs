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
fn frontend_client_validation_refuses_https_listeners() {
    let mut f = Fixture::new();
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
        reasons::UNSUPPORTED_VALUE,
    );
    assert_cond(
        &listeners[1].conditions,
        types::PROGRAMMED,
        "False",
        reasons::INVALID,
    );
    assert_cond(
        gw.conditions.as_deref().unwrap(),
        types::ACCEPTED,
        "True",
        reasons::LISTENERS_NOT_VALID,
    );
    // Cleartext HTTP has no client certificates to validate.
    let programmed: Vec<&str> = state
        .routes
        .listeners()
        .iter()
        .map(|l| l.name.as_str())
        .collect();
    assert_eq!(programmed, vec!["http"]);

    // An empty `frontend` asks for nothing.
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
    assert_eq!(f.compile().routes.listeners().len(), 1);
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
