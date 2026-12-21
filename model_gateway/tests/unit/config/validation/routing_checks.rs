use super::*;

fn routing_refusals() -> Vec<(&'static str, RouterConfig)> {
    vec![
        (
            "cache_boundaries",
            RouterConfig {
                cache_boundaries: vec![0],
                ..RouterConfig::default()
            },
        ),
        (
            "worker_overload_waiting_requests",
            RouterConfig {
                worker_overload_waiting_requests: Some(0),
                ..RouterConfig::default()
            },
        ),
        (
            "tenant_header_name",
            RouterConfig {
                tenant_resolution: TenantResolutionConfig {
                    tenant_header_name: String::new(),
                    ..TenantResolutionConfig::default()
                },
                ..RouterConfig::default()
            },
        ),
        (
            "does not support service discovery",
            RouterConfig {
                mode: RoutingMode::OpenAI {
                    worker_urls: vec![],
                },
                discovery: Some(KubernetesDiscoveryConfig::default().into()),
                ..RouterConfig::default()
            },
        ),
        (
            "grand_central_ca_cert_path",
            RouterConfig {
                grand_central_ca_cert_path: Some("ca.pem".into()),
                ..RouterConfig::default()
            },
        ),
        (
            "grand_central_client_cert_path",
            RouterConfig {
                grand_central_client_cert_path: Some("client.pem".into()),
                ..RouterConfig::default()
            },
        ),
        (
            "grand_central_client_key_path",
            RouterConfig {
                grand_central_client_key_path: Some("client.key".into()),
                ..RouterConfig::default()
            },
        ),
    ]
}

#[test]
fn validate_gives_each_routing_refusal_that_validate_routing_gives() {
    for (reason_word, routing_defect) in routing_refusals() {
        // A host that is no address is refused by `validate`'s server checks alone.
        let with_a_bad_host = RouterConfig {
            host: "not-an-address".into(),
            ..routing_defect.clone()
        };
        for config in [routing_defect, with_a_bad_host] {
            let routing = ConfigValidator::validate_routing(&config)
                .unwrap_err()
                .to_string();
            assert!(routing.contains(reason_word), "{reason_word}: {routing}");
            let full = ConfigValidator::validate(&config).unwrap_err().to_string();
            assert_eq!(full, routing, "{reason_word}, host {}", config.host);
        }
    }
}
