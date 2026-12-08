use super::*;

fn valid_enabled_config() -> GatewayApiConfig {
    GatewayApiConfig {
        enabled: true,
        gateway_name: Some("ml-serving/inference-gw".to_string()),
        ..GatewayApiConfig::default()
    }
}

#[test]
fn disabled_default_passes_with_zero_requirements() {
    let cfg = GatewayApiConfig::default();
    assert!(!cfg.enabled);
    assert_eq!(cfg.gateway_name, None);
    assert_eq!(cfg.gateway_class_name, DEFAULT_GATEWAY_CLASS_NAME);
    assert_eq!(cfg.controller_name, DEFAULT_GATEWAY_CONTROLLER_NAME);
    assert!(!cfg.watch_secrets);
    assert!(!cfg.watch_backend_tls);
    assert_eq!(cfg.lease_name, None);

    cfg.validate(30000, None, None).unwrap();
    assert_eq!(cfg.effective_lease_name().unwrap(), None);
    assert_eq!(cfg.parsed_gateway_name().unwrap(), None);
}

#[test]
fn enabled_without_gateway_name_is_rejected() {
    let cfg = GatewayApiConfig {
        enabled: true,
        ..GatewayApiConfig::default()
    };
    let err = cfg.validate(30000, Some(9001), None).unwrap_err();
    assert!(matches!(err, ConfigError::MissingRequired { .. }), "{err}");
    assert!(err.to_string().contains("--gateway-name"), "{err}");
}

#[test]
fn malformed_gateway_name_is_rejected() {
    let max_label_plus_one = "a".repeat(64);
    let too_long_ns = format!("{max_label_plus_one}/gw");
    let too_long_subdomain = format!("ns/{}", "a".repeat(254));

    for bad in [
        "",
        "no-slash",
        "a/b/c",
        "/gw",
        "ns/",
        "Upper/gw",
        "ns/Upper",
        "ns.dotted/gw",
        "ns/gw..bad",
        "ns/.gw",
        "ns/gw.",
        "-ns/gw",
        "ns/gw-",
        "ns_bad/gw",
        "ns/gw_bad",
        too_long_ns.as_str(),
        too_long_subdomain.as_str(),
    ] {
        let cfg = GatewayApiConfig {
            enabled: true,
            gateway_name: Some(bad.to_string()),
            ..GatewayApiConfig::default()
        };
        let err = cfg.validate(30000, Some(9001), None).unwrap_err();
        assert!(
            matches!(err, ConfigError::InvalidValue { .. }),
            "bad gateway_name {bad:?} gave {err:?}"
        );
    }
}

#[test]
fn valid_gateway_ref_parses_and_derives_default_lease_name() {
    let cfg = valid_enabled_config();
    cfg.validate(30000, Some(9001), None).unwrap();
    cfg.validate(30000, Some(9001), Some(8081)).unwrap();

    let gw = cfg.parsed_gateway_name().unwrap().unwrap();
    assert_eq!(
        gw,
        GatewayRef {
            namespace: "ml-serving".to_string(),
            name: "inference-gw".to_string(),
        }
    );
    assert_eq!(gw.to_string(), "ml-serving/inference-gw");
    assert_eq!(
        cfg.effective_lease_name().unwrap().as_deref(),
        Some("smg-gateway-ml-serving.inference-gw")
    );

    // Dotted Kubernetes CR Gateway names and single segments > 63 chars
    // (Kubernetes `IsDNS1123Subdomain` allows up to 253 total with no 63-char
    // per-segment limit) are valid.
    let dotted_cfg = GatewayApiConfig {
        enabled: true,
        gateway_name: Some("ml-serving/inference.gw".to_string()),
        ..GatewayApiConfig::default()
    };
    dotted_cfg.validate(30000, Some(9001), None).unwrap();
    assert_eq!(
        dotted_cfg.effective_lease_name().unwrap().as_deref(),
        Some("smg-gateway-ml-serving.inference.gw")
    );

    let seg64 = "a".repeat(64);
    let seg64_cfg = GatewayApiConfig {
        enabled: true,
        gateway_name: Some(format!("ns/{seg64}")),
        gateway_class_name: seg64.clone(),
        controller_name: format!("{seg64}/controller"),
        lease_name: Some(seg64.clone()),
        ..GatewayApiConfig::default()
    };
    seg64_cfg.validate(30000, Some(9001), None).unwrap();
    let seg64_default_lease_cfg = GatewayApiConfig {
        enabled: true,
        gateway_name: Some(format!("ns/{seg64}")),
        ..GatewayApiConfig::default()
    };
    assert_eq!(
        seg64_default_lease_cfg
            .effective_lease_name()
            .unwrap()
            .as_deref(),
        Some(format!("smg-gateway-ns.{seg64}").as_str())
    );

    // Distinct namespaces (including hyphen-boundary pairs) never collide on default lease name.
    let lease_of = |gw: &str| {
        GatewayApiConfig {
            enabled: true,
            gateway_name: Some(gw.to_string()),
            ..GatewayApiConfig::default()
        }
        .effective_lease_name()
        .unwrap()
        .unwrap()
    };
    assert_ne!(lease_of("team-a/gw"), lease_of("team-b/gw"));
    assert_ne!(lease_of("team/a-gw"), lease_of("team-a/gw"));

    // Long subdomain Gateway names whose derived `smg-gateway-<ns>.<name>`
    // exceeds 253 chars fall back to valid, collision-resistant hashed names.
    let long_ns = "n".repeat(63);
    let long_prefix = format!("{}.{}.{}", "a".repeat(60), "b".repeat(60), "c".repeat(60));
    let long_gw_1 = format!("{long_ns}/{long_prefix}.one");
    let long_gw_2 = format!("{long_ns}/{long_prefix}.two");
    let cfg_1 = GatewayApiConfig {
        enabled: true,
        gateway_name: Some(long_gw_1),
        ..GatewayApiConfig::default()
    };
    let cfg_2 = GatewayApiConfig {
        enabled: true,
        gateway_name: Some(long_gw_2),
        ..GatewayApiConfig::default()
    };
    cfg_1.validate(30000, Some(9001), None).unwrap();
    cfg_2.validate(30000, Some(9001), None).unwrap();
    let lease_1 = cfg_1.effective_lease_name().unwrap().unwrap();
    let lease_2 = cfg_2.effective_lease_name().unwrap().unwrap();
    assert!(is_rfc1123_subdomain(&lease_1), "invalid lease_1: {lease_1}");
    assert!(is_rfc1123_subdomain(&lease_2), "invalid lease_2: {lease_2}");
    assert!(
        lease_1.len() <= MAX_DNS_LABEL_LEN,
        "expected hashed fallback: {lease_1}"
    );
    assert_ne!(lease_1, lease_2);
}

#[test]
fn explicit_lease_name_override_and_validation() {
    let mut cfg = valid_enabled_config();
    cfg.lease_name = Some("custom.smg-lease".to_string());
    cfg.validate(30000, Some(9001), None).unwrap();
    assert_eq!(
        cfg.effective_lease_name().unwrap().as_deref(),
        Some("custom.smg-lease")
    );

    for bad in ["", "UpperLease", "bad/lease", "-bad", "bad..lease"] {
        cfg.lease_name = Some(bad.to_string());
        let err = cfg.validate(30000, Some(9001), None).unwrap_err();
        assert!(
            matches!(err, ConfigError::InvalidValue { .. }),
            "bad lease_name {bad:?} gave {err:?}"
        );
    }
}

#[test]
fn empty_or_invalid_class_and_controller_names_are_rejected() {
    for bad_class in ["", "   ", "Upper", "bad/class", "-smg"] {
        let mut cfg = valid_enabled_config();
        cfg.gateway_class_name = bad_class.to_string();
        let err = cfg.validate(30000, Some(9001), None).unwrap_err();
        assert!(
            matches!(err, ConfigError::InvalidValue { .. }),
            "bad gateway_class_name {bad_class:?} gave {err:?}"
        );
    }

    for good_controller in [
        "smg.ai/gateway-controller",
        "example.com/team/gateway-controller_v1",
        "localhost/smg",
    ] {
        let mut cfg = valid_enabled_config();
        cfg.controller_name = good_controller.to_string();
        cfg.validate(30000, Some(9001), None).unwrap();
    }

    let too_long_controller = format!("smg.ai/{}", "a".repeat(250));
    for bad_controller in [
        "",
        "   ",
        "smg",
        "/gateway-controller",
        "smg.ai/",
        "UPPER.ai/gateway-controller",
        "-bad.ai/gateway-controller",
        "smg.ai/gateway controller",
        "smg.ai/bad?query",
        too_long_controller.as_str(),
    ] {
        let mut cfg = valid_enabled_config();
        cfg.controller_name = bad_controller.to_string();
        let err = cfg.validate(30000, Some(9001), None).unwrap_err();
        assert!(
            matches!(err, ConfigError::InvalidValue { .. }),
            "bad controller_name {bad_controller:?} gave {err:?}"
        );
    }
}

#[test]
fn probe_and_admin_isolation_is_enforced_when_enabled() {
    let cfg = valid_enabled_config();

    // Neither admin nor probe listener isolated -> rejected.
    let err = cfg.validate(30000, None, None).unwrap_err();
    assert!(
        matches!(err, ConfigError::IncompatibleConfig { .. }),
        "{err}"
    );
    assert!(err.to_string().contains("--admin-port"), "{err}");

    // Dedicated probe port alone leaves admin/control-plane routes on `--port`
    // -> still rejected.
    let err = cfg.validate(30000, None, Some(8081)).unwrap_err();
    assert!(
        matches!(err, ConfigError::IncompatibleConfig { .. }),
        "{err}"
    );

    // Zero or colliding ports -> rejected even on direct `validate()` calls.
    assert!(cfg.validate(30000, Some(0), None).is_err());
    assert!(cfg.validate(30000, Some(30000), None).is_err());
    assert!(cfg.validate(30000, Some(9001), Some(0)).is_err());
    assert!(cfg.validate(30000, Some(9001), Some(30000)).is_err());
    assert!(cfg.validate(30000, Some(9001), Some(9001)).is_err());

    // Isolated admin port (and optional distinct probe port) -> accepted.
    cfg.validate(30000, Some(9001), None).unwrap();
    cfg.validate(30000, Some(9001), Some(8081)).unwrap();
}

#[test]
fn gateway_addresses_parse_deduplicate_and_reject_invalid_values() {
    let mut cfg = valid_enabled_config();
    cfg.gateway_addresses = vec![
        "10.0.0.1".to_string(),
        "IPAddress:10.0.0.1".to_string(), // canonical duplicate of 10.0.0.1
        "2001:db8:0:0::1".to_string(),
        "IPAddress:2001:db8::1".to_string(), // canonical duplicate of 2001:db8::1
        "gw.example.com".to_string(),
        "Hostname:gw.example.com".to_string(), // duplicate of gw.example.com
        "localhost".to_string(),
    ];
    cfg.validate(30000, Some(9001), None).unwrap();

    let parsed = cfg.parsed_gateway_addresses().unwrap();
    assert_eq!(
        parsed,
        vec![
            GatewayAddress {
                kind: GatewayAddressType::IpAddress,
                value: "10.0.0.1".to_string(),
            },
            GatewayAddress {
                kind: GatewayAddressType::IpAddress,
                value: "2001:db8::1".to_string(),
            },
            GatewayAddress {
                kind: GatewayAddressType::Hostname,
                value: "gw.example.com".to_string(),
            },
            GatewayAddress {
                kind: GatewayAddressType::Hostname,
                value: "localhost".to_string(),
            },
        ]
    );
    assert_eq!(parsed[0].to_string(), "IPAddress:10.0.0.1");
    assert_eq!(parsed[2].to_string(), "Hostname:gw.example.com");

    // Up to MAX_GATEWAY_STATUS_ADDRESSES (16) distinct addresses succeed; 17 fails.
    cfg.gateway_addresses = (1..=MAX_GATEWAY_STATUS_ADDRESSES)
        .map(|i| format!("10.0.0.{i}"))
        .collect();
    cfg.validate(30000, Some(9001), None).unwrap();
    cfg.gateway_addresses.push("10.0.0.17".to_string());
    let err = cfg.validate(30000, Some(9001), None).unwrap_err();
    assert!(matches!(err, ConfigError::InvalidValue { .. }), "{err}");

    let long_label = format!("{}.example.com", "a".repeat(64));
    for bad in [
        "",
        " 10.0.0.1",
        "10.0.0.1 ",
        "10.0.0.1:8080",
        "gw.example.com:8080",
        "http://gw.example.com",
        "IPAddress:",
        "IPAddress:not-an-ip",
        "IPAddress:gw.example.com",
        "Hostname:",
        "Hostname:10.0.0.1",
        "Hostname:2001:db8::1",
        "Hostname:UPPER.example.com",
        "Hostname:gw.123",
        "NamedAddress:pool-a",
        "UPPER.example.com",
        "gw..example.com",
        ".gw.example.com",
        "gw.example.com.",
        "-gw.example.com",
        "gw.123",
        long_label.as_str(),
    ] {
        let mut bad_cfg = valid_enabled_config();
        bad_cfg.gateway_addresses = vec![bad.to_string()];
        let err = bad_cfg.validate(30000, Some(9001), None).unwrap_err();
        assert!(
            matches!(err, ConfigError::InvalidValue { .. }),
            "bad gateway_address {bad:?} gave {err:?}"
        );
    }
}

#[test]
fn endpoint_picker_parses_and_rejects_invalid_values() {
    let mut cfg = valid_enabled_config();
    assert_eq!(cfg.parsed_endpoint_picker().unwrap(), None);

    for (raw, expected) in [
        (
            "smg-router",
            SelfEndpointPicker {
                name: "smg-router".to_string(),
                namespace: None,
                port: None,
            },
        ),
        (
            "prod/smg-router",
            SelfEndpointPicker {
                name: "smg-router".to_string(),
                namespace: Some("prod".to_string()),
                port: None,
            },
        ),
        (
            "smg-router:8080",
            SelfEndpointPicker {
                name: "smg-router".to_string(),
                namespace: None,
                port: Some(8080),
            },
        ),
        (
            "prod/smg-router:8080",
            SelfEndpointPicker {
                name: "smg-router".to_string(),
                namespace: Some("prod".to_string()),
                port: Some(8080),
            },
        ),
        (
            "1team/a:65535",
            SelfEndpointPicker {
                name: "a".to_string(),
                namespace: Some("1team".to_string()),
                port: Some(65535),
            },
        ),
    ] {
        cfg.endpoint_picker = Some(raw.to_string());
        cfg.validate(30000, Some(9001), None).unwrap();
        assert_eq!(cfg.parsed_endpoint_picker().unwrap(), Some(expected));
    }

    // Disabled config skips validation even if endpoint_picker is malformed.
    let disabled = GatewayApiConfig {
        enabled: false,
        endpoint_picker: Some("http://bad".to_string()),
        ..GatewayApiConfig::default()
    };
    disabled.validate(30000, None, None).unwrap();

    let long_label = "a".repeat(64);
    let long_ns = format!("{long_label}/smg-router");
    for bad in [
        "",
        ":8080",
        "UPPER",
        "NS/smg-router",
        "ns/",
        "/smg-router",
        "smg-router:",
        "ns/smg-router:",
        "smg-router:0",
        "smg-router:70000",
        "smg-router:+8080",
        "smg-router:abc",
        "http://x",
        "a/b/c",
        "smg-router:8080:9090",
        "ns:8080/smg-router",
        "123-svc",
        "-smg-router",
        "smg-router-",
        "ns.dot/smg-router",
        "smg.router",
        " smg-router",
        "smg-router ",
        long_label.as_str(),
        long_ns.as_str(),
    ] {
        let mut bad_cfg = valid_enabled_config();
        bad_cfg.endpoint_picker = Some(bad.to_string());
        let err = bad_cfg.validate(30000, Some(9001), None).unwrap_err();
        assert!(
            matches!(err, ConfigError::InvalidValue { .. }),
            "bad endpoint_picker {bad:?} gave {err:?}"
        );
    }
}
