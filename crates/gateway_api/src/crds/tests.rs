use kube::{CustomResourceExt, Resource};

use super::*;

const GATEWAY_CLASS: &str = r"
apiVersion: gateway.networking.k8s.io/v1
kind: GatewayClass
metadata:
  name: smg
spec:
  controllerName: smg.ai/gateway-controller
  description: SMG inference gateway
status:
  conditions:
  - type: Accepted
    status: 'True'
    reason: Accepted
    message: ''
    observedGeneration: 1
    lastTransitionTime: '2025-01-01T00:00:00Z'
";

const GATEWAY: &str = r"
apiVersion: gateway.networking.k8s.io/v1
kind: Gateway
metadata:
  name: inference-gateway
  namespace: ml-serving
spec:
  gatewayClassName: smg
  listeners:
  - name: http
    protocol: HTTP
    port: 80
    allowedRoutes:
      namespaces:
        from: Same
  - name: https
    protocol: HTTPS
    port: 443
    hostname: '*.example.com'
    tls:
      mode: Terminate
      certificateRefs:
      - kind: Secret
        group: ''
        name: example-com-cert
    allowedRoutes:
      namespaces:
        from: Selector
        selector:
          matchLabels:
            team: ml
      kinds:
      - kind: HTTPRoute
  tls:
    backend:
      clientCertificateRef:
        name: gateway-client-cert
  infrastructure:
    labels:
      ignored: 'true'
";

const HTTP_ROUTE: &str = r"
apiVersion: gateway.networking.k8s.io/v1
kind: HTTPRoute
metadata:
  name: llm-route
  namespace: ml-serving
spec:
  parentRefs:
  - name: inference-gateway
    sectionName: http
  hostnames:
  - llm.example.com
  rules:
  - name: chat
    matches:
    - path:
        type: PathPrefix
        value: /v1/chat
      method: POST
      headers:
      - name: x-model
        value: llama3
      - type: RegularExpression
        name: x-tenant
        value: 'team-[a-z]+'
      queryParams:
      - name: debug
        value: 'true'
    filters:
    - type: RequestHeaderModifier
      requestHeaderModifier:
        set:
        - name: x-gateway
          value: smg
        remove: [x-internal]
    - type: URLRewrite
      urlRewrite:
        hostname: backend.local
        path:
          type: ReplacePrefixMatch
          replacePrefixMatch: /v1/completions
    backendRefs:
    - group: inference.networking.k8s.io
      kind: InferencePool
      name: llama3-stable
      weight: 90
    - group: inference.networking.k8s.io
      kind: InferencePool
      name: llama3-canary
      weight: 10
      filters:
      - type: ResponseHeaderModifier
        responseHeaderModifier:
          add:
          - name: x-canary
            value: 'yes'
    timeouts:
      request: 30s
      backendRequest: 10s
  - matches:
    - path:
        type: Exact
        value: /old
    filters:
    - type: RequestRedirect
      requestRedirect:
        scheme: https
        statusCode: 301
        path:
          type: ReplaceFullPath
          replaceFullPath: /new
  - backendRefs:
    - name: fallback
      port: 8080
";

const INFERENCE_POOL: &str = r"
apiVersion: inference.networking.k8s.io/v1
kind: InferencePool
metadata:
  name: llama3-stable
  namespace: ml-serving
spec:
  selector:
    matchLabels:
      app: vllm-llama3
      leaderworkerset.sigs.k8s.io/worker-index: '0'
  targetPorts:
  - number: 8000
  - number: 8001
  appProtocol: kubernetes.io/h2c
  endpointPickerRef:
    name: llama3-epp
    port:
      number: 9002
    failureMode: FailOpen
status:
  parents:
  - parentRef:
      group: gateway.networking.k8s.io
      kind: Gateway
      name: inference-gateway
      namespace: ml-serving
    controllerName: smg.ai/gateway-controller
    conditions:
    - type: Accepted
      status: 'True'
      reason: Accepted
      message: ''
      lastTransitionTime: '2025-01-01T00:00:00Z'
";

#[test]
fn gateway_class_reads_controller_name_and_conditions() {
    let class: GatewayClass = serde_yaml::from_str(GATEWAY_CLASS).unwrap();
    assert_eq!(class.metadata.name.as_deref(), Some("smg"));
    assert_eq!(class.spec.controller_name, "smg.ai/gateway-controller");
    let conditions = class.status.unwrap().conditions.unwrap();
    assert_eq!(conditions[0].type_, "Accepted");
    assert_eq!(conditions[0].observed_generation, Some(1));
}

#[test]
fn gateway_reads_listeners_tls_and_backend_client_certificate() {
    let gateway: Gateway = serde_yaml::from_str(GATEWAY).unwrap();
    assert_eq!(gateway.spec.gateway_class_name, "smg");
    let [http, https] = gateway.spec.listeners.as_slice() else {
        panic!("two listeners expected");
    };
    assert_eq!((http.name.as_str(), http.port), ("http", 80));
    assert_eq!(http.protocol, "HTTP");
    assert_eq!(http.hostname, None);
    let from = http
        .allowed_routes
        .as_ref()
        .unwrap()
        .namespaces
        .as_ref()
        .unwrap()
        .from
        .as_deref();
    assert_eq!(from, Some("Same"));

    assert_eq!(https.hostname.as_deref(), Some("*.example.com"));
    let tls = https.tls.as_ref().unwrap();
    assert_eq!(tls.mode.as_deref(), Some("Terminate"));
    let cert = &tls.certificate_refs.as_ref().unwrap()[0];
    assert_eq!(cert.name, "example-com-cert");
    assert_eq!(cert.kind.as_deref(), Some("Secret"));
    assert_eq!(cert.namespace, None);
    let allowed = https.allowed_routes.as_ref().unwrap();
    let selector = allowed
        .namespaces
        .as_ref()
        .unwrap()
        .selector
        .as_ref()
        .unwrap();
    assert_eq!(selector.match_labels.as_ref().unwrap()["team"], "ml");
    assert_eq!(allowed.kinds.as_ref().unwrap()[0].kind, "HTTPRoute");

    let client_cert = gateway
        .spec
        .tls
        .unwrap()
        .backend
        .unwrap()
        .client_certificate_ref
        .unwrap();
    assert_eq!(client_cert.name, "gateway-client-cert");
}

#[test]
fn http_route_reads_matches_filters_backends_and_timeouts() {
    let route: HTTPRoute = serde_yaml::from_str(HTTP_ROUTE).unwrap();
    let parent = &route.spec.parent_refs.as_ref().unwrap()[0];
    assert_eq!(parent.name, "inference-gateway");
    assert_eq!(parent.section_name.as_deref(), Some("http"));
    assert_eq!(
        route.spec.hostnames.as_deref(),
        Some(&["llm.example.com".to_owned()][..])
    );

    let rules = route.spec.rules.as_ref().unwrap();
    assert_eq!(rules.len(), 3);
    let chat = &rules[0];
    assert_eq!(chat.name.as_deref(), Some("chat"));
    let m = &chat.matches.as_ref().unwrap()[0];
    let path = m.path.as_ref().unwrap();
    assert_eq!(path.type_, Some(PathMatchType::PathPrefix));
    assert_eq!(path.value.as_deref(), Some("/v1/chat"));
    assert_eq!(m.method.as_deref(), Some("POST"));
    let headers = m.headers.as_ref().unwrap();
    assert_eq!(headers[0].type_, None);
    assert_eq!(headers[1].type_, Some(StringMatchType::RegularExpression));
    assert_eq!(m.query_params.as_ref().unwrap()[0].name, "debug");

    let filters = chat.filters.as_ref().unwrap();
    assert_eq!(filters[0].type_, HTTPRouteFilterType::RequestHeaderModifier);
    let modifier = filters[0].request_header_modifier.as_ref().unwrap();
    assert_eq!(modifier.set.as_ref().unwrap()[0].value, "smg");
    assert_eq!(
        modifier.remove.as_deref(),
        Some(&["x-internal".to_owned()][..])
    );
    assert_eq!(filters[1].type_, HTTPRouteFilterType::UrlRewrite);
    let rewrite = filters[1].url_rewrite.as_ref().unwrap();
    assert_eq!(rewrite.hostname.as_deref(), Some("backend.local"));
    let rewrite_path = rewrite.path.as_ref().unwrap();
    assert_eq!(rewrite_path.type_, HTTPPathModifierType::ReplacePrefixMatch);
    assert_eq!(
        rewrite_path.replace_prefix_match.as_deref(),
        Some("/v1/completions")
    );

    let backends = chat.backend_refs.as_ref().unwrap();
    assert_eq!(backends[0].kind.as_deref(), Some("InferencePool"));
    assert_eq!(backends[0].group.as_deref(), Some(INFERENCE_API_GROUP));
    assert_eq!(backends[0].weight, Some(90));
    let backend_filter = &backends[1].filters.as_ref().unwrap()[0];
    assert_eq!(
        backend_filter.type_,
        HTTPRouteFilterType::ResponseHeaderModifier
    );
    let timeouts = chat.timeouts.as_ref().unwrap();
    assert_eq!(timeouts.request.as_deref(), Some("30s"));
    assert_eq!(timeouts.backend_request.as_deref(), Some("10s"));

    let redirect = rules[1].filters.as_ref().unwrap()[0]
        .request_redirect
        .as_ref()
        .unwrap();
    assert_eq!(redirect.status_code, Some(301));
    assert_eq!(
        redirect.path.as_ref().unwrap().replace_full_path.as_deref(),
        Some("/new")
    );

    let fallback = &rules[2].backend_refs.as_ref().unwrap()[0];
    assert_eq!(
        (fallback.kind.as_deref(), fallback.port),
        (None, Some(8080))
    );
    assert!(rules[2].matches.is_none());
}

#[test]
fn unknown_enum_values_read_as_unknown() {
    let json = serde_json::json!({
        "type": "SomeFutureFilter",
        "requestMirror": {"backendRef": {"name": "mirror", "port": 80}}
    });
    let filter: HTTPRouteFilter = serde_json::from_value(json).unwrap();
    assert_eq!(filter.type_, HTTPRouteFilterType::Unknown);
    let path: HTTPPathMatch =
        serde_json::from_value(serde_json::json!({"type": "Glob", "value": "/a/*"})).unwrap();
    assert_eq!(path.type_, Some(PathMatchType::Unknown));
}

#[test]
fn inference_pool_reads_pool_level_app_protocol_and_endpoint_picker() {
    let pool: InferencePool = serde_yaml::from_str(INFERENCE_POOL).unwrap();
    let labels = pool.spec.selector.match_labels.as_ref().unwrap();
    assert_eq!(labels["app"], "vllm-llama3");
    assert_eq!(labels["leaderworkerset.sigs.k8s.io/worker-index"], "0");
    assert_eq!(
        pool.spec.target_ports,
        vec![Port { number: 8000 }, Port { number: 8001 }]
    );
    assert_eq!(pool.spec.app_protocol.as_deref(), Some(APP_PROTOCOL_H2C));
    let picker = pool.spec.endpoint_picker_ref.as_ref().unwrap();
    assert_eq!(picker.name, "llama3-epp");
    assert_eq!(picker.port, Some(Port { number: 9002 }));
    assert_eq!(
        picker.failure_mode,
        Some(EndpointPickerFailureMode::FailOpen)
    );
    assert_eq!(picker.kind, None);

    let parents = pool.status.unwrap().parents.unwrap();
    assert_eq!(parents[0].parent_ref.name, "inference-gateway");
    assert_eq!(
        parents[0].controller_name.as_deref(),
        Some("smg.ai/gateway-controller")
    );
    assert_eq!(parents[0].conditions[0].reason, "Accepted");
}

#[test]
fn inference_pool_without_endpoint_picker_or_app_protocol() {
    let json = serde_json::json!({
        "apiVersion": "inference.networking.k8s.io/v1",
        "kind": "InferencePool",
        "metadata": {"name": "native", "namespace": "ml-serving"},
        "spec": {
            "selector": {"matchLabels": {"app": "sglang"}},
            "targetPorts": [{"number": 30000}]
        }
    });
    let pool: InferencePool = serde_json::from_value(json).unwrap();
    assert_eq!(pool.spec.endpoint_picker_ref, None);
    assert_eq!(pool.spec.app_protocol, None);
    assert_eq!(pool.spec.target_ports, vec![Port { number: 30000 }]);
}

#[test]
fn status_round_trips_through_json() {
    let route: HTTPRoute = serde_yaml::from_str(HTTP_ROUTE).unwrap();
    let mut status = HTTPRouteStatus::default();
    status.parents.push(RouteParentStatus {
        parent_ref: route.spec.parent_refs.clone().unwrap()[0].clone(),
        controller_name: "smg.ai/gateway-controller".to_owned(),
        conditions: Vec::new(),
    });
    let json = serde_json::to_value(&status).unwrap();
    assert_eq!(json["parents"][0]["parentRef"]["sectionName"], "http");
    assert_eq!(
        json["parents"][0]["controllerName"],
        "smg.ai/gateway-controller"
    );
    let back: HTTPRouteStatus = serde_json::from_value(json).unwrap();
    assert_eq!(back, status);
}

#[test]
fn resource_identities_match_the_upstream_apis() {
    assert_eq!(
        GatewayClass::api_version(&()),
        "gateway.networking.k8s.io/v1"
    );
    assert_eq!(GatewayClass::kind(&()), "GatewayClass");
    assert_eq!(Gateway::plural(&()), "gateways");
    assert_eq!(HTTPRoute::plural(&()), "httproutes");
    assert_eq!(HTTPRoute::kind(&()), "HTTPRoute");
    assert_eq!(
        InferencePool::api_version(&()),
        "inference.networking.k8s.io/v1"
    );
    assert_eq!(InferencePool::plural(&()), "inferencepools");
    assert_eq!(
        ReferenceGrant::api_version(&()),
        "gateway.networking.k8s.io/v1beta1"
    );
    assert_eq!(ReferenceGrant::kind(&()), "ReferenceGrant");
    assert_eq!(ReferenceGrant::plural(&()), "referencegrants");
    assert_eq!(
        BackendTLSPolicy::api_version(&()),
        "gateway.networking.k8s.io/v1"
    );
    assert_eq!(BackendTLSPolicy::kind(&()), "BackendTLSPolicy");
    assert_eq!(BackendTLSPolicy::plural(&()), "backendtlspolicies");
}

#[test]
fn backend_tls_policy_reads_target_refs_validation_and_status() {
    const POLICY: &str = r"
apiVersion: gateway.networking.k8s.io/v1
kind: BackendTLSPolicy
metadata:
  name: llama-backend-tls
  namespace: ml-serving
spec:
  targetRefs:
  - group: inference.networking.k8s.io
    kind: InferencePool
    name: llama3-stable
  - group: ''
    kind: Service
    name: fallback
    sectionName: https
  validation:
    caCertificateRefs:
    - group: ''
      kind: ConfigMap
      name: model-ca
    hostname: llama.ml-serving.svc.cluster.local
    subjectAltNames:
    - type: Hostname
      hostname: llama.ml-serving.svc.cluster.local
    - type: URI
      uri: spiffe://cluster.local/ns/ml-serving/sa/vllm
status:
  ancestors:
  - ancestorRef:
      group: gateway.networking.k8s.io
      kind: Gateway
      namespace: ml-serving
      name: inference-gateway
    controllerName: smg.ai/gateway-controller
    conditions:
    - type: Accepted
      status: 'True'
      reason: Accepted
      message: ''
      observedGeneration: 1
      lastTransitionTime: '2025-01-01T00:00:00Z'
";
    let policy: BackendTLSPolicy = serde_yaml::from_str(POLICY).unwrap();
    assert_eq!(policy.spec.target_refs.len(), 2);
    assert_eq!(policy.spec.target_refs[0].group, INFERENCE_API_GROUP);
    assert_eq!(policy.spec.target_refs[0].kind, "InferencePool");
    assert_eq!(
        policy.spec.target_refs[1].section_name.as_deref(),
        Some("https")
    );
    assert_eq!(
        policy.spec.validation.hostname,
        "llama.ml-serving.svc.cluster.local"
    );
    assert_eq!(
        policy.spec.validation.ca_certificate_refs.as_ref().unwrap()[0].name,
        "model-ca"
    );
    let sans = policy.spec.validation.subject_alt_names.as_ref().unwrap();
    assert_eq!(sans[0].type_, SubjectAltNameType::Hostname);
    assert_eq!(sans[1].type_, SubjectAltNameType::Uri);
    let status = policy.status.as_ref().unwrap();
    assert_eq!(status.ancestors[0].ancestor_ref.name, "inference-gateway");
    let json = serde_json::to_value(status).unwrap();
    let back: PolicyStatus = serde_json::from_value(json).unwrap();
    assert_eq!(back, *status);

    let system_policy: BackendTLSPolicy = serde_json::from_value(serde_json::json!({
        "apiVersion": "gateway.networking.k8s.io/v1",
        "kind": "BackendTLSPolicy",
        "metadata": {"name": "sys", "namespace": "ml-serving"},
        "spec": {
            "targetRefs": [{"group": "", "kind": "Service", "name": "api"}],
            "validation": {
                "wellKnownCACertificates": "System",
                "hostname": "api.example.com"
            }
        }
    }))
    .unwrap();
    assert_eq!(
        system_policy.spec.validation.well_known_ca_certificates,
        Some(WellKnownCACertificatesType::System)
    );
}

#[test]
fn reference_grant_reads_from_and_to_entries() {
    const GRANT: &str = r"
apiVersion: gateway.networking.k8s.io/v1beta1
kind: ReferenceGrant
metadata:
  name: allow-gateway-certs
  namespace: certs
spec:
  from:
  - group: gateway.networking.k8s.io
    kind: Gateway
    namespace: ml-serving
  to:
  - group: ''
    kind: Secret
    name: shared-tls
  - group: inference.networking.k8s.io
    kind: InferencePool
";
    let grant: ReferenceGrant = serde_yaml::from_str(GRANT).unwrap();
    assert_eq!(grant.metadata.namespace.as_deref(), Some("certs"));
    assert_eq!(grant.spec.from.len(), 1);
    assert_eq!(grant.spec.from[0].group, GATEWAY_API_GROUP);
    assert_eq!(grant.spec.from[0].kind, "Gateway");
    assert_eq!(grant.spec.from[0].namespace, "ml-serving");
    assert_eq!(grant.spec.to.len(), 2);
    assert_eq!(grant.spec.to[0].group, CORE_GROUP);
    assert_eq!(grant.spec.to[0].kind, "Secret");
    assert_eq!(grant.spec.to[0].name.as_deref(), Some("shared-tls"));
    assert_eq!(grant.spec.to[1].group, INFERENCE_API_GROUP);
    assert_eq!(grant.spec.to[1].name, None);
}

#[test]
fn gateway_class_status_round_trips_supported_features() {
    let fixture = serde_json::json!({
        "conditions": [{
            "type": "Accepted",
            "status": "True",
            "reason": "Accepted",
            "message": "",
            "observedGeneration": 1,
            "lastTransitionTime": "2025-01-01T00:00:00Z"
        }],
        "supportedFeatures": [
            {"name": "Gateway"},
            {"name": "HTTPRoute"}
        ]
    });
    let status: GatewayClassStatus = serde_json::from_value(fixture.clone()).unwrap();
    assert_eq!(
        status.supported_features,
        vec![
            SupportedFeature {
                name: "Gateway".to_owned(),
            },
            SupportedFeature {
                name: "HTTPRoute".to_owned(),
            },
        ]
    );
    let out = serde_json::to_value(&status).unwrap();
    assert_eq!(out, fixture);

    // Empty supported_features is omitted so status patches stay concise.
    let empty = GatewayClassStatus::default();
    let empty_json = serde_json::to_value(&empty).unwrap();
    assert!(empty_json.get("supportedFeatures").is_none());
}

#[test]
fn gateway_status_round_trips_attached_listener_sets() {
    let fixture = serde_json::json!({
        "addresses": [{"type": "IPAddress", "value": "10.0.0.1"}],
        "conditions": [{
            "type": "Programmed",
            "status": "True",
            "reason": "Programmed",
            "message": "",
            "observedGeneration": 2,
            "lastTransitionTime": "2025-01-01T00:00:00Z"
        }],
        "listeners": [{
            "name": "http",
            "supportedKinds": [{"kind": "HTTPRoute"}],
            "attachedRoutes": 1,
            "conditions": []
        }],
        "attachedListenerSets": 3
    });
    let status: GatewayStatus = serde_json::from_value(fixture.clone()).unwrap();
    assert_eq!(status.attached_listener_sets, Some(3));
    let out = serde_json::to_value(&status).unwrap();
    assert_eq!(out, fixture);
}

#[test]
fn gateway_tls_frontend_round_trips() {
    let fixture = serde_json::json!({
        "backend": {
            "clientCertificateRef": {"name": "gateway-client-cert"}
        },
        "frontend": {
            "default": {
                "validation": {
                    "mode": "AllowValidOnly",
                    "caCertificateRefs": [{"group": "", "kind": "ConfigMap", "name": "client-ca"}]
                }
            },
            "perPort": [{
                "port": 8443,
                "tls": {
                    "validation": {
                        "mode": "AllowInsecureFallback",
                        "caCertificateRefs": [{
                            "group": "",
                            "kind": "ConfigMap",
                            "name": "alt-ca",
                            "namespace": "certs"
                        }]
                    }
                }
            }]
        }
    });
    let tls: GatewayTlsConfig = serde_json::from_value(fixture.clone()).unwrap();
    let frontend = tls.frontend.as_ref().unwrap();
    let default_val = frontend.default.validation.as_ref().unwrap();
    assert_eq!(default_val.mode.as_deref(), Some("AllowValidOnly"));
    assert_eq!(default_val.ca_certificate_refs.len(), 1);
    assert_eq!(default_val.ca_certificate_refs[0].group, "");
    assert_eq!(default_val.ca_certificate_refs[0].kind, "ConfigMap");
    assert_eq!(default_val.ca_certificate_refs[0].name, "client-ca");
    assert_eq!(default_val.ca_certificate_refs[0].namespace, None);
    assert_eq!(frontend.per_port.len(), 1);
    assert_eq!(frontend.per_port[0].port, 8443);
    let per_port_val = frontend.per_port[0].tls.validation.as_ref().unwrap();
    assert_eq!(per_port_val.mode.as_deref(), Some("AllowInsecureFallback"));
    assert_eq!(
        per_port_val.ca_certificate_refs[0].namespace.as_deref(),
        Some("certs")
    );
    assert_eq!(
        tls.backend
            .as_ref()
            .and_then(|b| b.client_certificate_ref.as_ref())
            .map(|r| r.name.as_str()),
        Some("gateway-client-cert")
    );
    let out = serde_json::to_value(&tls).unwrap();
    assert_eq!(out, fixture);

    // Unknown fields inside `spec.tls.frontend` deserialize cleanly.
    let with_unknown = serde_json::json!({
        "frontend": {
            "futureTopLevel": true,
            "default": {
                "futureDefaultField": "ignored",
                "validation": {
                    "caCertificateRefs": [{"kind": "ConfigMap", "name": "client-ca", "futureRef": 1}],
                    "futureValidationField": "ignored"
                }
            },
            "perPort": [{
                "port": 8443,
                "futurePortField": "ignored",
                "tls": {}
            }]
        }
    });
    let parsed: GatewayTlsConfig = serde_json::from_value(with_unknown).unwrap();
    let parsed_fe = parsed.frontend.as_ref().unwrap();
    assert_eq!(
        parsed_fe
            .default
            .validation
            .as_ref()
            .unwrap()
            .ca_certificate_refs[0]
            .name,
        "client-ca"
    );
    assert_eq!(parsed_fe.per_port[0].port, 8443);
    assert!(parsed_fe.per_port[0].tls.is_empty());
}

#[test]
fn http_route_filters_preserve_cors_and_external_auth() {
    let cors_fixture = serde_json::json!({
        "type": "CORS",
        "cors": {
            "allowOrigins": ["https://app.example.com"],
            "allowMethods": ["GET", "POST"],
            "allowCredentials": true,
            "maxAge": 600
        }
    });
    let cors_filter: HTTPRouteFilter = serde_json::from_value(cors_fixture.clone()).unwrap();
    assert_eq!(cors_filter.type_, HTTPRouteFilterType::Cors);
    assert!(cors_filter.cors.is_some());
    assert_eq!(serde_json::to_value(&cors_filter).unwrap(), cors_fixture);

    let auth_fixture = serde_json::json!({
        "type": "ExternalAuth",
        "externalAuth": {
            "protocol": "GRPC",
            "backendRef": {"name": "ext-authz", "port": 9001},
            "forwardBody": {"maxSize": 8192}
        }
    });
    let auth_filter: HTTPRouteFilter = serde_json::from_value(auth_fixture.clone()).unwrap();
    assert_eq!(auth_filter.type_, HTTPRouteFilterType::ExternalAuth);
    assert!(auth_filter.external_auth.is_some());
    assert_eq!(serde_json::to_value(&auth_filter).unwrap(), auth_fixture);
}

#[test]
fn custom_resource_definitions_generate() {
    let cases = [
        (
            GatewayClass::crd(),
            GATEWAY_API_GROUP,
            "GatewayClass",
            "gatewayclasses",
            "Cluster",
        ),
        (
            Gateway::crd(),
            GATEWAY_API_GROUP,
            "Gateway",
            "gateways",
            "Namespaced",
        ),
        (
            HTTPRoute::crd(),
            GATEWAY_API_GROUP,
            "HTTPRoute",
            "httproutes",
            "Namespaced",
        ),
        (
            InferencePool::crd(),
            INFERENCE_API_GROUP,
            "InferencePool",
            "inferencepools",
            "Namespaced",
        ),
        (
            BackendTLSPolicy::crd(),
            GATEWAY_API_GROUP,
            "BackendTLSPolicy",
            "backendtlspolicies",
            "Namespaced",
        ),
    ];
    for (crd, group, kind, plural, scope) in cases {
        assert_eq!(crd.spec.group, group);
        assert_eq!(crd.spec.names.kind, kind);
        assert_eq!(crd.spec.names.plural, plural);
        assert_eq!(crd.spec.scope, scope);
        let version = &crd.spec.versions[0];
        assert_eq!(version.name, "v1");
        assert!(
            version
                .schema
                .as_ref()
                .and_then(|v| v.open_api_v3_schema.as_ref())
                .is_none(),
            "{kind} should disable generated OpenAPI schema because CRDs are owned upstream"
        );
        assert!(
            version
                .subresources
                .as_ref()
                .and_then(|s| s.status.as_ref())
                .is_some(),
            "{kind} should declare a status subresource"
        );
    }
    // ReferenceGrant has no status, so it declares no status subresource.
    let grant_crd = ReferenceGrant::crd();
    assert_eq!(grant_crd.spec.group, GATEWAY_API_GROUP);
    assert_eq!(grant_crd.spec.names.plural, "referencegrants");
    assert_eq!(grant_crd.spec.scope, "Namespaced");
    let version = &grant_crd.spec.versions[0];
    assert_eq!(version.name, "v1beta1");
    assert!(version
        .schema
        .as_ref()
        .and_then(|v| v.open_api_v3_schema.as_ref())
        .is_none());
}
