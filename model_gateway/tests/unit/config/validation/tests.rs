use openai_protocol::worker::RuntimeType;

use super::*;

#[test]
fn configured_engine_counts_must_be_positive_in_every_role() {
    for field in [
        "engine_count",
        "prefill_engine_count",
        "decode_engine_count",
        "encode_engine_count",
    ] {
        let mut fields = serde_json::to_value(RouterConfig::default()).unwrap();
        fields[field] = 0.into();
        let config: RouterConfig = serde_json::from_value(fields).unwrap();
        assert!(
            config.validate().unwrap_err().to_string().contains(field),
            "{field}"
        );
    }
}

#[test]
fn legacy_engine_counts_keep_their_transport_scope_when_a_config_is_saved() {
    let mut fields = serde_json::to_value(RouterConfig::default()).unwrap();
    fields["zmq_engine_count"] = 4.into();
    fields["decode_zmq_engine_count"] = 16.into();
    let config: RouterConfig = serde_json::from_value(fields).unwrap();
    assert_eq!(
        (config.zmq_engine_count, config.decode_zmq_engine_count),
        (Some(4), Some(16))
    );
    assert!(config.engine_count.is_none());
    let saved = serde_json::to_value(&config).unwrap();
    assert_eq!(saved["zmq_engine_count"], 4);
    assert_eq!(saved["decode_zmq_engine_count"], 16);
    assert!(saved.get("engine_count").is_none());
    let conflicting = RouterConfig {
        engine_count: Some(8),
        ..config
    };
    let err = conflicting.validate().unwrap_err().to_string();
    assert!(err.contains("zmq_engine_count"), "{err}");
}

/// The prepared encoder speaks gRPC; ZMQ (`ipc://`/`tcp://`) and `https://` URLs are refused.
#[test]
fn prepared_encoder_requires_a_grpc_capable_url() {
    for url in [
        "grpc://encoder:8000",
        "http://encoder:8000",
        "https://encoder:8000",
        "ipc:///tmp/encoder",
        "tcp://encoder:5555",
    ] {
        let config = RouterConfig {
            mode: RoutingMode::EncodePrefillDecode {
                encode_urls: vec![(url.into(), None)],
                prefill_urls: vec![],
                decode_urls: vec![],
                encode_policy: None,
                prefill_policy: None,
                decode_policy: None,
            },
            connection_mode: ConnectionMode::Grpc,
            startup_worker_runtime_type: Some(RuntimeType::Sglang),
            ..RouterConfig::default()
        };
        let result = ConfigValidator::validate(&config);
        assert_eq!(
            result.is_ok(),
            !url.starts_with("ipc://")
                && !url.starts_with("tcp://")
                && !url.starts_with("https://"),
            "{url}: {result:?}"
        );
    }
}

/// The reason reads "Must be > 0", so a signed zero and a negative are refused alike.
#[test]
fn require_positive_refuses_zero_and_negative() {
    assert!(require_positive("field", 1_i64).is_ok());
    for value in [0_i64, -1] {
        assert!(matches!(
            require_positive("field", value),
            Err(ConfigError::InvalidValue { reason, .. }) if reason == "Must be > 0"
        ));
    }
}

/// A factor is refused when it is not a number, not finite or under 1.0,
/// whichever float type holds it, and the error names it as it was written.
#[test]
fn require_at_least_one_refuses_nan_infinity_and_under_one() {
    assert!(require_at_least_one("field", 1.0_f32).is_ok());
    assert!(require_at_least_one("field", 1.25_f64).is_ok());
    assert!(require_at_least_one("field", f64::NAN).is_err());
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.1] {
        assert!(matches!(
            require_at_least_one("field", value),
            Err(ConfigError::InvalidValue { value: named, reason, .. })
                if named == value.to_string() && reason == "Must be finite and >= 1.0"
        ));
    }
}

/// Serialized thresholds survive round trips and reject invalid values for either role.
#[test]
fn pd_readiness_config_round_trip_and_validation() {
    let mut value = serde_json::to_value(RouterConfig {
        mode: RoutingMode::PrefillDecode {
            prefill_urls: vec![],
            decode_urls: vec![],
            prefill_policy: None,
            decode_policy: None,
        },
        ..Default::default()
    })
    .unwrap();
    assert!(value.get("pd_readiness").is_none());
    for role in ["prefill", "decode"] {
        for (threshold, valid) in [
            (serde_json::json!({"expected_workers": 8}), true),
            (serde_json::json!({"min_healthy_workers": 0}), false),
            (serde_json::json!({"expected_workers": 0}), false),
            (serde_json::json!({"min_healthy_percent": 80}), false),
            (
                serde_json::json!({"expected_workers": 8, "min_healthy_percent": 0}),
                false,
            ),
            (
                serde_json::json!({"expected_workers": 8, "min_healthy_percent": 101}),
                false,
            ),
            (
                serde_json::json!({"expected_workers": 8, "min_healthy_workers": 9}),
                false,
            ),
            (
                serde_json::json!({"expected_workers": 8, "min_healthy_percent": 100}),
                true,
            ),
        ] {
            value["pd_readiness"] = serde_json::json!({role: threshold});
            let config: RouterConfig = serde_json::from_value(value.clone()).unwrap();
            let result = ConfigValidator::validate(&config);
            assert_eq!(result.is_ok(), valid, "{value}");
            if let Err(error) = result {
                assert!(error.to_string().contains(&format!("pd_readiness.{role}.")));
            }
            let restored: RouterConfig =
                serde_json::from_value(serde_json::to_value(&config).unwrap()).unwrap();
            assert_eq!(restored.pd_readiness, config.pd_readiness);
        }
    }
}

/// The OTLP endpoint is validated as the URL the exporter dials, so an
/// unbracketed IPv6 literal is a configuration error with the bracketed
/// form in the message instead of an "invalid URI" abort at startup.
#[test]
fn otlp_endpoint_must_be_a_url_the_exporter_can_dial() {
    let trace = |endpoint: &str| TraceConfig {
        enable_trace: true,
        otlp_traces_endpoint: endpoint.to_string(),
    };
    for ok in [
        "otel-collector:4317",
        "localhost:4317",
        "127.0.0.1:4317",
        "[::1]:4317",
        "[fd00::1]:4317",
        "http://[::1]:4317",
        "http://127.0.0.1:4317",
        "https://otel-collector.example:4317",
        "http://otel-collector:80",
    ] {
        ConfigValidator::validate_trace(&trace(ok))
            .unwrap_or_else(|e| panic!("{ok} should validate: {e}"));
    }
    for bad in [
        "::1:4317",
        "fd00::1",
        "http://::1:4317",
        "[::1]",
        "otel-collector",
        "otel-collector:0",
        "otel-collector:70000",
        "grpc://otel-collector:4317",
        ":4317",
        "",
    ] {
        let err = ConfigValidator::validate_trace(&trace(bad)).unwrap_err();
        assert!(
            matches!(&err, ConfigError::InvalidValue { field, .. }
                if field == "trace_config.otlp_traces_endpoint"),
            "{bad:?}: {err}"
        );
        assert!(err.to_string().contains("[::1]:4317"), "{bad:?}: {err}");
    }
    // Tracing off: the endpoint is not looked at.
    ConfigValidator::validate_trace(&TraceConfig {
        enable_trace: false,
        otlp_traces_endpoint: "::1:4317".to_string(),
    })
    .unwrap();
}

#[test]
fn bind_hosts_accept_ipv6_with_or_without_brackets() {
    for (host, expected) in [
        ("::", "[::]:30000"),
        ("[::]", "[::]:30000"),
        ("::1", "[::1]:30000"),
        ("[fd00::1]", "[fd00::1]:30000"),
        ("0.0.0.0", "0.0.0.0:30000"),
        ("127.0.0.1", "127.0.0.1:30000"),
    ] {
        assert_eq!(
            bind_socket_addr(host, 30000).unwrap().to_string(),
            expected,
            "host {host:?}"
        );
    }
    for bad in [
        "",
        "localhost",
        "[::",
        "::]",
        "[]",
        "0.0.0.0:30000",
        "[::1]:30000",
    ] {
        let err = parse_bind_host(bad).unwrap_err();
        assert!(err.contains("invalid bind host"), "host {bad:?}: {err}");
    }
}

#[test]
fn server_and_metrics_hosts_are_validated_as_bind_hosts() {
    let config = |host: &str, metrics_host: &str| RouterConfig {
        host: host.to_string(),
        metrics: Some(MetricsConfig {
            port: 29000,
            host: metrics_host.to_string(),
        }),
        mode: RoutingMode::Regular {
            worker_urls: vec!["http://worker:8000".to_string()],
        },
        ..Default::default()
    };
    for (host, metrics_host) in [("[::]", "::"), ("::", "[::]"), ("0.0.0.0", "0.0.0.0")] {
        config(host, metrics_host)
            .validate()
            .unwrap_or_else(|e| panic!("host {host:?} metrics {metrics_host:?}: {e}"));
    }
    match config("localhost", "::").validate() {
        Err(ConfigError::InvalidValue { field, .. }) => assert_eq!(field, "host"),
        other => panic!("expected an invalid host, got {other:?}"),
    }
    match config("[::]", "metrics").validate() {
        Err(ConfigError::InvalidValue { field, .. }) => assert_eq!(field, "metrics.host"),
        other => panic!("expected an invalid metrics host, got {other:?}"),
    }
}

#[test]
fn igw_disaggregated_modes_reject_bucket_decode_policy() {
    let bucket = || PolicyConfig::Bucket {
        balance_abs_threshold: 32,
        balance_rel_threshold: 1.1,
        bucket_adjust_interval_secs: 5,
    };
    let mut config = RouterConfig {
        discovery: Some(KubernetesDiscoveryConfig::default().into()),
        mode: RoutingMode::PrefillDecode {
            prefill_urls: vec![],
            decode_urls: vec![],
            prefill_policy: None,
            decode_policy: Some(bucket()),
        },
        ..Default::default()
    };

    assert!(ConfigValidator::validate_compatibility(&config).is_ok());
    config.enable_igw = true;
    assert!(ConfigValidator::validate_compatibility(&config).is_err());

    if let RoutingMode::PrefillDecode { decode_policy, .. } = &mut config.mode {
        *decode_policy = None;
    }
    config.policy = bucket();
    assert!(ConfigValidator::validate_compatibility(&config).is_err());

    config.policy = PolicyConfig::Random;
    config.mode = RoutingMode::EncodePrefillDecode {
        encode_urls: vec![],
        prefill_urls: vec![],
        decode_urls: vec![],
        encode_policy: None,
        prefill_policy: None,
        decode_policy: Some(bucket()),
    };
    assert!(ConfigValidator::validate_compatibility(&config).is_err());
}

#[test]
fn prefix_hash_policy_cache_boundaries_are_validated() {
    let config = RouterConfig {
        policy: PolicyConfig::PrefixHash {
            prefix_token_count: 256,
            load_factor: 1.25,
            balance_abs_threshold: 10,
            cache_boundaries: vec![8192, 2048],
        },
        ..Default::default()
    };
    assert!(matches!(
        ConfigValidator::validate(&config),
        Err(ConfigError::InvalidValue { ref field, .. }) if field == "cache_boundaries"
    ));
}

#[test]
fn zero_mm_per_request_image_limit_is_rejected() {
    let config = RouterConfig {
        mm_per_request_image_limit: Some(0),
        ..Default::default()
    };
    assert!(matches!(
        ConfigValidator::validate(&config),
        Err(ConfigError::InvalidValue { ref field, .. }) if field == "mm_per_request_image_limit"
    ));

    let config = RouterConfig {
        mm_per_request_image_limit: Some(128),
        ..Default::default()
    };
    assert!(ConfigValidator::validate(&config).is_ok());
}

/// A load monitor interval in milliseconds under the monitor's least is
/// refused under its own name, zero included. The least itself is
/// taken, and so is a configuration that states none.
#[test]
fn a_load_monitor_interval_under_the_least_is_refused_by_its_name() {
    let least = u64::try_from(LEAST_POLL_INTERVAL.as_millis()).expect("milliseconds");
    let stating = |millis: Option<u64>| RouterConfig {
        load_monitor_interval_ms: millis,
        ..Default::default()
    };
    for under in [0, least - 1] {
        assert!(matches!(
            ConfigValidator::validate(&stating(Some(under))),
            Err(ConfigError::InvalidValue { ref field, ref reason, .. })
                if field == "load_monitor_interval_ms" && reason == "Must be >= 100"
        ));
    }
    assert!(ConfigValidator::validate(&stating(Some(least))).is_ok());
    assert!(ConfigValidator::validate(&stating(None)).is_ok());
}

/// A `RouterConfig` built directly, as a language binding or a library
/// caller builds one: the validator refuses each malformed shape by its
/// field, and accepts the well-formed values.
#[test]
fn malformed_value_shapes_are_refused_by_name_on_a_directly_built_router_config() {
    let defaults = RouterConfig::default;
    let cases: Vec<(&str, RouterConfig)> = vec![
        (
            "health_check.endpoint",
            RouterConfig {
                health_check: HealthCheckConfig {
                    endpoint: "health".to_owned(),
                    ..HealthCheckConfig::default()
                },
                ..defaults()
            },
        ),
        (
            "request_id_headers",
            RouterConfig {
                request_id_headers: Some(vec!["bad header".to_owned()]),
                ..defaults()
            },
        ),
        (
            "storage_context_headers",
            RouterConfig {
                storage_context_headers: [("bad header".to_owned(), "tenant".to_owned())]
                    .into_iter()
                    .collect(),
                ..defaults()
            },
        ),
        (
            "api_key",
            RouterConfig {
                api_key: Some(" ".to_owned()),
                ..defaults()
            },
        ),
    ];
    for (field, config) in cases {
        match ConfigValidator::validate(&config) {
            Err(ConfigError::InvalidValue { field: named, .. }) => {
                assert_eq!(named, field);
            }
            other => panic!("{field}: expected a refusal by name, got {other:?}"),
        }
    }
    let accepted = RouterConfig {
        health_check: HealthCheckConfig {
            endpoint: "/health".to_owned(),
            ..HealthCheckConfig::default()
        },
        request_id_headers: Some(vec!["x-request-id".to_owned()]),
        storage_context_headers: [("x-tenant".to_owned(), "tenant".to_owned())]
            .into_iter()
            .collect(),
        api_key: Some("secret".to_owned()),
        ..defaults()
    };
    assert!(ConfigValidator::validate(&accepted).is_ok());
}

fn scheduler_config(path: Option<&str>) -> RouterConfig {
    RouterConfig {
        priority_scheduler_enabled: true,
        priority_scheduler_config: path.map(str::to_owned),
        ..Default::default()
    }
}

/// A class entry with every field, `queue_timeout_secs` set to `timeout`.
fn class_yaml(class: &str, timeout: u64) -> String {
    format!(
        "classes:\n  {class}:\n    reserved_floor: 1\n    queue_size: 16\n    \
             queue_timeout_secs: {timeout}\n    starvation_threshold_secs: 10\n    \
             can_preempt: false\n"
    )
}

/// The `(value, reason)` of the `priority_scheduler_config` error a
/// configuration is refused with.
fn refused_scheduler_config(config: &RouterConfig) -> (String, String) {
    match ConfigValidator::validate(config) {
        Err(ConfigError::InvalidValue {
            field,
            value,
            reason,
        }) if field == "priority_scheduler_config" => (value, reason),
        other => panic!("expected a priority_scheduler_config error, got {other:?}"),
    }
}

#[test]
fn a_missing_priority_scheduler_config_is_a_configuration_error() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("missing.yaml");
    let path = path.to_str().unwrap();
    let (value, reason) = refused_scheduler_config(&scheduler_config(Some(path)));
    assert_eq!(value, path);
    assert!(
        reason.starts_with("reading ") && reason.contains(path),
        "the reason names the file and the read error: {reason}"
    );
}

#[test]
fn an_unparsable_priority_scheduler_config_is_a_configuration_error() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("garbage.yaml");
    std::fs::write(&path, "not: [valid: yaml\n").unwrap();
    let path = path.to_str().unwrap();
    let (value, reason) = refused_scheduler_config(&scheduler_config(Some(path)));
    assert_eq!(value, path);
    assert!(
        reason.starts_with("parsing ") && reason.contains(path),
        "the reason names the file and the parse error: {reason}"
    );
}

#[test]
fn an_invalid_priority_scheduler_config_is_a_configuration_error() {
    let dir = tempfile::tempdir().unwrap();
    // A class the scheduler does not know.
    let unknown_class = dir.path().join("unknown-class.yaml");
    std::fs::write(&unknown_class, class_yaml("gold", 1)).unwrap();
    let (value, reason) = refused_scheduler_config(&scheduler_config(unknown_class.to_str()));
    assert_eq!(value, unknown_class.to_str().unwrap());
    assert!(
        reason.contains("gold"),
        "the reason names the unknown class: {reason}"
    );
    // A value the scheduler's own validation refuses.
    let zero_timeout = dir.path().join("zero-timeout.yaml");
    std::fs::write(&zero_timeout, class_yaml("bulk", 0)).unwrap();
    let (value, reason) = refused_scheduler_config(&scheduler_config(zero_timeout.to_str()));
    assert_eq!(value, zero_timeout.to_str().unwrap());
    assert!(
        reason.contains("queue_timeout_secs must be > 0"),
        "the reason is the scheduler's own: {reason}"
    );
}

#[test]
fn an_unknown_priority_scheduler_default_max_class_is_a_configuration_error() {
    for unknown in ["gold", "urgent"] {
        let config = RouterConfig {
            priority_scheduler_default_max_class: unknown.to_owned(),
            ..scheduler_config(None)
        };
        match ConfigValidator::validate(&config) {
            Err(ConfigError::InvalidValue {
                field,
                value,
                reason,
            }) if field == "priority_scheduler_default_max_class" => {
                assert_eq!(value, unknown);
                assert!(
                    ["system", "interactive", "default", "bulk"]
                        .iter()
                        .all(|class| reason.contains(class)),
                    "the reason names the four classes: {reason}"
                );
            }
            other => panic!(
                "`{unknown}` was not refused as a priority_scheduler_default_max_class error: {other:?}"
            ),
        }
    }
    // The four names in any case are accepted.
    for known in ["system", "Interactive", " default ", "BULK"] {
        let config = RouterConfig {
            priority_scheduler_default_max_class: known.to_owned(),
            ..scheduler_config(None)
        };
        assert!(ConfigValidator::validate(&config).is_ok(), "{known}");
    }
    // Not enabled: the flag is not read, like the path.
    let config = RouterConfig {
        priority_scheduler_default_max_class: "gold".to_owned(),
        ..Default::default()
    };
    assert!(ConfigValidator::validate(&config).is_ok());
}

#[test]
fn a_priority_scheduler_config_with_an_unknown_key_is_a_configuration_error() {
    let dir = tempfile::tempdir().unwrap();
    let unknown_key = dir.path().join("unknown-key.yaml");
    std::fs::write(
        &unknown_key,
        "classes: {}\ntenant_policies: {}\nextra_field: 1\n",
    )
    .unwrap();
    let (value, reason) = refused_scheduler_config(&scheduler_config(unknown_key.to_str()));
    assert_eq!(value, unknown_key.to_str().unwrap());
    assert!(
        reason.starts_with("parsing ") && reason.contains("extra_field"),
        "the reason names the file and the unknown key: {reason}"
    );
    // A misspelt section is an unknown key, not an empty section.
    let misspelt = dir.path().join("misspelt.yaml");
    std::fs::write(
        &misspelt,
        "tenant_polices:\n  \"header:a\":\n    max_class: bulk\n",
    )
    .unwrap();
    let (_, reason) = refused_scheduler_config(&scheduler_config(misspelt.to_str()));
    assert!(
        reason.contains("tenant_polices"),
        "the reason names the misspelt section: {reason}"
    );
}

#[test]
fn a_valid_or_absent_priority_scheduler_config_is_accepted() {
    let dir = tempfile::tempdir().unwrap();
    let valid = dir.path().join("scheduler.yaml");
    let tenant_policies = "tenant_policies:\n  \"header:a\":\n    max_class: bulk\n";
    let yaml = format!("{}{tenant_policies}", class_yaml("interactive", 5));
    std::fs::write(&valid, yaml).expect("write scheduler settings");
    let mut config = scheduler_config(valid.to_str());
    let (_, reason) = refused_scheduler_config(&config);
    assert!(reason.contains("header:a"), "{reason}");
    config.tenant_resolution.trust_tenant_header = true;
    assert!(ConfigValidator::validate(&config).is_ok());
    assert!(ConfigValidator::validate(&scheduler_config(None)).is_ok());
    // Not enabled: the path is not read, as for the tenant rate limiter.
    let missing = dir.path().join("missing.yaml");
    let config = RouterConfig {
        priority_scheduler_config: missing.to_str().map(str::to_owned),
        ..Default::default()
    };
    assert!(ConfigValidator::validate(&config).is_ok());
}

#[test]
fn zero_runtime_worker_threads_is_rejected() {
    let config = RouterConfig {
        runtime_worker_threads: Some(0),
        ..Default::default()
    };
    assert!(matches!(
        ConfigValidator::validate(&config),
        Err(ConfigError::InvalidValue { ref field, .. }) if field == "runtime_worker_threads"
    ));

    let config = RouterConfig {
        runtime_worker_threads: Some(4),
        ..Default::default()
    };
    assert!(ConfigValidator::validate(&config).is_ok());
}

/// The ceiling on the count reads nothing of the host: 1, the host's CPU
/// count, a deliberate oversubscription of it and the ceiling itself pass
/// on every host, while one more and the 100,000 that a typo once got
/// through with are refused naming the ceiling.
#[test]
fn runtime_worker_threads_above_the_ceiling_are_rejected_on_every_host_alike() {
    let cpus = available_cpus();
    assert!(cpus >= 1);
    let with = |threads: usize| RouterConfig {
        runtime_worker_threads: Some(threads),
        ..Default::default()
    };
    // The host's counts clamped to the ceiling: the test passes on a host
    // with more CPUs than the ceiling allows for, as the rule does.
    for ok in [
        1,
        cpus.min(RUNTIME_WORKER_THREADS_CEILING),
        cpus.saturating_mul(RUNTIME_WORKER_THREADS_PER_CPU + 4)
            .min(RUNTIME_WORKER_THREADS_CEILING),
        RUNTIME_WORKER_THREADS_CEILING,
    ] {
        assert!(
            ConfigValidator::validate(&with(ok)).is_ok(),
            "{ok} worker threads, at most {RUNTIME_WORKER_THREADS_CEILING}"
        );
    }
    for bad in [RUNTIME_WORKER_THREADS_CEILING + 1, 100_000] {
        match ConfigValidator::validate(&with(bad)) {
            Err(ConfigError::InvalidValue {
                field,
                value,
                reason,
            }) => {
                assert_eq!(field, "runtime_worker_threads", "{bad}");
                assert_eq!(value, bad.to_string());
                assert!(
                    reason.contains(&format!("at most {RUNTIME_WORKER_THREADS_CEILING}")),
                    "{bad}: {reason}"
                );
            }
            other => panic!("{bad} worker threads: expected a refusal, got {other:?}"),
        }
    }
}

/// The minimum-tokens scheduler is a warning, not a refusal, on a
/// gateway given no other setting: the pure rule names the scheduler's
/// scope where it is set and says nothing where it is not, and the
/// validator passes it.
#[test]
fn the_minimum_tokens_scheduler_warns_without_a_refusal() {
    let warning = dp_minimum_tokens_scheduler_scope_warning(true).expect("a warning");
    assert!(
        warning.contains("chooses nothing for an engine registered as separate rank workers")
            && warning.contains("HTTP prefill-decode router"),
        "{warning}"
    );
    assert_eq!(dp_minimum_tokens_scheduler_scope_warning(false), None);
    // It validates: advice, not a refusal.
    let config = RouterConfig::builder()
        .regular_mode(vec![])
        .round_robin_policy()
        .dp_minimum_tokens_scheduler(true)
        .build_unchecked();
    assert!(ConfigValidator::validate(&config).is_ok());
}

/// `dp_aware` is accepted and does nothing. Set, it is one deprecation
/// line that says so and names what every registration does; left out,
/// nothing is said. The validator passes it either way.
#[test]
fn dp_aware_set_is_a_deprecation_line_without_a_refusal() {
    let warning = dp_aware_deprecation_warning(true).expect("a deprecation line");
    assert!(
        warning.contains("--dp-aware")
            && warning.contains("deprecated and does nothing")
            && warning.contains("one worker per rank"),
        "{warning}"
    );
    assert_eq!(dp_aware_deprecation_warning(false), None);
    for dp_aware in [false, true] {
        let config = RouterConfig::builder()
            .regular_mode(vec![])
            .round_robin_policy()
            .dp_aware(dp_aware)
            .build_unchecked();
        assert!(ConfigValidator::validate(&config).is_ok(), "{dp_aware}");
    }
}

/// A count above a small multiple of the CPUs available to the process
/// is a warning, not a refusal: the pure rule names the advised count
/// and the CPUs, says nothing within it, counts an unreadable
/// parallelism as one CPU, and the validator passes such a count.
#[test]
fn runtime_worker_threads_above_four_per_cpu_warn_without_a_refusal() {
    assert_eq!(runtime_worker_threads_oversubscription(8, 2), None);
    assert_eq!(runtime_worker_threads_oversubscription(1, 0), None);
    let warning = runtime_worker_threads_oversubscription(16, 2).expect("a warning");
    assert!(
        warning.contains("runtime_worker_threads 16 is above 8")
            && warning.contains("2 CPUs available"),
        "{warning}"
    );
    let warning = runtime_worker_threads_oversubscription(5, 0).expect("a warning");
    assert!(warning.contains("is above 4"), "{warning}");

    let config = RouterConfig {
        runtime_worker_threads: Some(
            available_cpus()
                .saturating_mul(16)
                .min(RUNTIME_WORKER_THREADS_CEILING),
        ),
        ..Default::default()
    };
    assert!(ConfigValidator::validate(&config).is_ok());
}

/// The RDMA lane's listener address is an IP address or nothing: a plain
/// IPv4 or IPv6 literal passes (padding aside; blank is unset, as the lane
/// reads it), while a non-address, a hostname, a port or brackets are
/// refused naming the field, before the lane comes up.
#[test]
fn rdma_listen_ip_must_be_an_ip_address_when_set() {
    for ok in [
        None,
        Some(""),
        Some("   "),
        Some("10.0.0.7"),
        Some(" 10.0.0.7 "),
        Some("0.0.0.0"),
        Some("fd00::1"),
        Some("::1"),
    ] {
        let config = RouterConfig {
            rdma_listen_ip: ok.map(str::to_string),
            ..Default::default()
        };
        assert!(ConfigValidator::validate(&config).is_ok(), "{ok:?}");
    }
    for bad in [
        "999.1.1.1",
        "10.0.0",
        "gateway.example",
        "10.0.0.7:18515",
        "[fd00::1]",
        "fd00::1%eth0",
        "::1/128",
    ] {
        let config = RouterConfig {
            rdma_listen_ip: Some(bad.to_string()),
            ..Default::default()
        };
        match ConfigValidator::validate(&config) {
            Err(ConfigError::InvalidValue {
                field,
                value,
                reason,
            }) => {
                assert_eq!(field, "rdma_listen_ip", "{bad}");
                assert_eq!(value, bad);
                assert!(reason.contains("expected an IP address"), "{bad}: {reason}");
            }
            other => panic!("{bad}: expected a refusal, got {other:?}"),
        }
    }
}

/// Each optional field of the access-log record is listed once; a field
/// listed twice is refused by name, the rest of the list is accepted.
#[test]
fn an_access_log_field_listed_twice_is_a_configuration_error() {
    let accepted = RouterConfig {
        access_log_fields: AccessLogField::ALL.to_vec(),
        ..Default::default()
    };
    ConfigValidator::validate(&accepted).expect("every field once is accepted");

    let twice = RouterConfig {
        access_log_fields: vec![
            AccessLogField::Tenant,
            AccessLogField::Worker,
            AccessLogField::Tenant,
        ],
        ..Default::default()
    };
    match ConfigValidator::validate(&twice) {
        Err(ConfigError::InvalidValue {
            field,
            value,
            reason,
        }) => {
            assert_eq!(field, "access_log_fields");
            assert_eq!(value, "tenant");
            assert_eq!(reason, "listed twice");
        }
        other => panic!("expected an access_log_fields error, got {other:?}"),
    }
}

fn log_dir_config(log_dir: &str) -> RouterConfig {
    RouterConfig {
        log_dir: Some(log_dir.to_string()),
        ..Default::default()
    }
}

/// The `(value, reason)` of the `log_dir` error a configuration is
/// refused with.
fn refused_log_dir(config: &RouterConfig) -> (String, String) {
    match ConfigValidator::validate(config) {
        Err(ConfigError::InvalidValue {
            field,
            value,
            reason,
        }) if field == "log_dir" => (value, reason),
        other => panic!("expected a log_dir error, got {other:?}"),
    }
}

#[test]
fn a_log_dir_that_is_a_file_is_a_configuration_error() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("a-file");
    std::fs::write(&file, "not a directory").unwrap();
    let file = file.to_str().unwrap();
    let (value, reason) = refused_log_dir(&log_dir_config(file));
    assert_eq!(value, file);
    assert!(reason.contains("not a directory"), "{reason}");
}

#[test]
fn a_log_dir_that_cannot_be_created_is_a_configuration_error() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("a-file");
    std::fs::write(&file, "not a directory").unwrap();
    let under_a_file = file.join("logs");
    let file = file.to_str().unwrap();
    let under = under_a_file.to_str().unwrap();
    let (value, reason) = refused_log_dir(&log_dir_config(under));
    assert_eq!(value, under);
    assert!(
        reason.contains("cannot be created") && reason.contains(file),
        "the reason names the file in the way: {reason}"
    );
    assert!(!under_a_file.exists());
}

#[cfg(unix)]
#[test]
fn a_log_dir_the_gateway_cannot_write_is_a_configuration_error() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let locked = dir.path().join("locked");
    std::fs::create_dir(&locked).unwrap();
    let writable = std::fs::metadata(&locked).unwrap().permissions();
    let mut read_only = writable.clone();
    read_only.set_mode(0o555);
    std::fs::set_permissions(&locked, read_only).unwrap();
    // A privileged process writes regardless of the mode: nothing to test.
    let privileged = std::fs::File::create(locked.join("probe")).is_ok();
    let verdict = ConfigValidator::validate(&log_dir_config(locked.to_str().unwrap()));
    std::fs::set_permissions(&locked, writable).unwrap();
    if privileged {
        return;
    }
    match verdict {
        Err(ConfigError::InvalidValue { field, reason, .. }) if field == "log_dir" => {
            assert!(reason.contains("not writable"), "{reason}");
        }
        other => panic!("expected a log_dir error, got {other:?}"),
    }
}

#[test]
fn a_missing_log_dir_under_a_writable_directory_is_accepted_and_not_created() {
    let dir = tempfile::tempdir().unwrap();
    let fresh = dir.path().join("created").join("logs");
    assert!(ConfigValidator::validate(&log_dir_config(fresh.to_str().unwrap())).is_ok());
    assert!(
        !fresh.exists() && !dir.path().join("created").exists(),
        "validation leaves no directory behind; logging start-up creates it"
    );
    assert!(ConfigValidator::validate(&log_dir_config(dir.path().to_str().unwrap())).is_ok());
    assert!(ConfigValidator::validate(&RouterConfig::default()).is_ok());
}

/// A relative `--log-dir` (a systemd `WorkingDirectory=`, a container
/// `WORKDIR`, a local run) that does not exist yet is accepted: its
/// nearest existing ancestor is the working directory, which the walk
/// reaches as "" and must read as ".". Nothing is created.
#[test]
fn a_missing_relative_log_dir_under_the_working_directory_is_accepted() {
    let leaf = format!(
        "log-dir-validation-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or_default()
    );
    for relative in [leaf.clone(), format!("{leaf}/run/logs")] {
        assert!(
            ConfigValidator::validate(&log_dir_config(&relative)).is_ok(),
            "{relative}"
        );
        assert!(
            !Path::new(&leaf).exists(),
            "{relative}: created by the validation"
        );
    }
}

#[cfg(unix)]
#[test]
fn a_missing_log_dir_under_a_directory_the_gateway_cannot_write_is_a_configuration_error() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let locked = dir.path().join("locked");
    std::fs::create_dir(&locked).unwrap();
    let writable = std::fs::metadata(&locked).unwrap().permissions();
    let mut read_only = writable.clone();
    read_only.set_mode(0o555);
    std::fs::set_permissions(&locked, read_only).unwrap();
    let privileged = std::fs::File::create(locked.join("probe")).is_ok();
    let under = locked.join("gateway").join("logs");
    let verdict = ConfigValidator::validate(&log_dir_config(under.to_str().unwrap()));
    std::fs::set_permissions(&locked, writable).unwrap();
    if privileged {
        return;
    }
    match verdict {
        Err(ConfigError::InvalidValue { field, reason, .. }) if field == "log_dir" => {
            assert!(
                reason.contains("cannot be created")
                    && reason.contains(locked.to_str().unwrap())
                    && reason.contains("not writable"),
                "the reason names the ancestor: {reason}"
            );
        }
        other => panic!("expected a log_dir error, got {other:?}"),
    }
    assert!(!under.exists());
}

/// The Redis configuration's own rules run through the shared validation
/// too, so the bindings and a directly built configuration refuse a
/// retention of 0 days (every record expired as it is written) as the
/// command line does; unset, the retention is persistent and passes.
#[test]
fn a_redis_retention_of_zero_days_is_refused_through_the_shared_validation() {
    let redis = |retention_days| RedisConfig {
        url: "redis://localhost:6379".to_string(),
        pool_max: 4,
        op_timeout_secs: RedisConfig::default_op_timeout_secs(),
        schema: None,
        retention_days,
    };
    let config = RouterConfig {
        history_backend: HistoryBackend::Redis,
        redis: Some(redis(Some(0))),
        ..Default::default()
    };
    match ConfigValidator::validate(&config) {
        Err(ConfigError::ValidationFailed { reason }) => {
            assert!(
                reason.contains("retention_days must be at least 1"),
                "{reason}"
            );
        }
        other => panic!("expected the Redis rule, got {other:?}"),
    }
    let config = RouterConfig {
        history_backend: HistoryBackend::Redis,
        redis: Some(redis(None)),
        ..Default::default()
    };
    assert!(ConfigValidator::validate(&config).is_ok());
    // Another backend leaves the Redis block unread.
    let config = RouterConfig {
        redis: Some(redis(Some(0))),
        ..Default::default()
    };
    assert!(ConfigValidator::validate(&config).is_ok());
}

/// The shared validation holds the stores' numeric rules and leaves the
/// connection string to the driver: a Redis socket path and a Postgres
/// key=value string, which the drivers accept and the command line's URL
/// check does not, pass it; a zero bound in the same configuration does
/// not.
#[test]
fn the_shared_validation_leaves_the_store_connection_string_to_the_driver() {
    let redis = |pool_max| RedisConfig {
        url: "unix:///run/redis.sock".to_string(),
        pool_max,
        op_timeout_secs: RedisConfig::default_op_timeout_secs(),
        schema: None,
        retention_days: Some(7),
    };
    let config = RouterConfig {
        history_backend: HistoryBackend::Redis,
        redis: Some(redis(4)),
        ..Default::default()
    };
    assert!(ConfigValidator::validate(&config).is_ok());
    let config = RouterConfig {
        history_backend: HistoryBackend::Redis,
        redis: Some(redis(0)),
        ..Default::default()
    };
    match ConfigValidator::validate(&config) {
        Err(ConfigError::ValidationFailed { reason }) => {
            assert!(reason.contains("pool_max"), "{reason}");
        }
        other => panic!("expected the Redis bound, got {other:?}"),
    }

    let postgres = |op_timeout_secs| PostgresConfig {
        db_url: "host=/var/run/postgresql dbname=smg user=smg".to_string(),
        pool_max: 4,
        op_timeout_secs,
        schema: None,
    };
    let config = RouterConfig {
        history_backend: HistoryBackend::Postgres,
        postgres: Some(postgres(5)),
        ..Default::default()
    };
    assert!(ConfigValidator::validate(&config).is_ok());
    let config = RouterConfig {
        history_backend: HistoryBackend::Postgres,
        postgres: Some(postgres(0)),
        ..Default::default()
    };
    match ConfigValidator::validate(&config) {
        Err(ConfigError::ValidationFailed { reason }) => {
            assert!(reason.contains("op_timeout_secs"), "{reason}");
        }
        other => panic!("expected the Postgres bound, got {other:?}"),
    }
}

#[test]
fn mesh_server_name_with_colon_is_rejected() {
    assert!(matches!(
        validate_mesh_server_name("node:a"),
        Err(ConfigError::InvalidValue { ref field, .. }) if field == "mesh_server_name"
    ));
}

#[test]
fn empty_mesh_server_name_is_rejected() {
    assert!(matches!(
        validate_mesh_server_name(""),
        Err(ConfigError::InvalidValue { ref field, .. }) if field == "mesh_server_name"
    ));
}

#[test]
fn valid_mesh_server_name_is_accepted() {
    assert!(validate_mesh_server_name("node-a").is_ok());
}

#[test]
fn worker_url_accepts_allowed_schemes() {
    for url in [
        "http://10.0.0.5:8000",
        "https://worker.example.com",
        "grpc://10.0.0.5:50051",
        "ipc:///tmp/smg-zmq/ts0.ipc",
        "tcp://10.0.0.5:31000",
    ] {
        assert!(validate_worker_url(url).is_ok(), "expected {url} to pass");
    }
}

#[test]
fn worker_url_rejects_non_lowercase_scheme() {
    // normalize_url in the AddWorker workflow matches schemes
    // case-sensitively, so `HTTP://…` would be mangled into
    // `http://HTTP://…` and orphan the reservation just like a
    // schemeless URL would.
    assert!(validate_worker_url("HTTP://10.0.0.5:8000").is_err());
    assert!(validate_worker_url("Grpc://10.0.0.5:50051").is_err());
}

#[test]
fn worker_url_rejects_empty() {
    assert!(matches!(
        validate_worker_url(""),
        Err(ConfigError::InvalidValue { ref field, .. }) if field == "worker_url"
    ));
}

#[test]
fn worker_url_rejects_schemeless_host_port() {
    // The #1533 case: bare host:port input would be rewritten by the
    // AddWorker workflow, orphaning the API-layer ID reservation.
    assert!(matches!(
        validate_worker_url("10.0.0.5:8000"),
        Err(ConfigError::InvalidValue { ref field, .. }) if field == "worker_url"
    ));
}

/// A refusal never carries the URL raw: the secret of a URL's userinfo
/// reaches neither the start-up error nor the API caller's answer. The
/// masking writes an address the parser accepts with its userinfo masked
/// (a known scheme in upper case, rendered lowercase) or as written (a
/// schemeless address without credentials), and one it refuses (an
/// unknown scheme, an empty socket path, a parse failure) as
/// `<unparsable address>`. The scheme refusal names the scheme as
/// written, since the masked address no longer shows it; a prefix that
/// is not a scheme (it could be a userinfo) is left out of the reason.
#[test]
fn worker_url_refusals_never_carry_the_url_raw() {
    let masked = validate_worker_url("HTTP://user:secret@10.0.0.5:8000")
        .expect_err("refused")
        .to_string();
    assert!(masked.contains("http://***@10.0.0.5:8000"), "{masked}");
    assert!(
        masked.contains("scheme 'HTTP://' is not allowed"),
        "{masked}"
    );
    assert!(!masked.contains("secret"), "{masked}");
    let tls = validate_worker_url("grpcs://user:secret@worker:50051")
        .expect_err("refused")
        .to_string();
    assert!(tls.contains("grpcs://***@worker:50051"), "{tls}");
    assert!(
        tls.contains("grpcs:// workers are dialled under TLS"),
        "{tls}"
    );
    assert!(!tls.contains("secret"), "{tls}");
    let echoed = validate_worker_url("10.0.0.5:8000")
        .expect_err("refused")
        .to_string();
    assert!(
        echoed.contains(": 10.0.0.5:8000 - URL must start"),
        "{echoed}"
    );
    let refused = validate_worker_url("ws://user:secret@10.0.0.5:8000")
        .expect_err("refused")
        .to_string();
    assert!(refused.contains("<unparsable address>"), "{refused}");
    assert!(
        refused.contains("scheme 'ws://' is not allowed"),
        "{refused}"
    );
    assert!(!refused.contains("secret"), "{refused}");
    let not_a_scheme = validate_worker_url("user:secret@host/x://y")
        .expect_err("refused")
        .to_string();
    assert!(!not_a_scheme.contains("secret"), "{not_a_scheme}");
    assert!(not_a_scheme.contains("- URL must start"), "{not_a_scheme}");
    for url in ["ipc://", "http://user:secret@", "http://user:secret@[::1"] {
        let error = validate_worker_url(url).expect_err("refused");
        let text = error.to_string();
        assert!(!text.contains("secret"), "{text}");
        assert!(text.contains("<unparsable address>"), "{text}");
    }
}

/// A userinfo is refused on a `tcp://` worker URL (the sockets bind the
/// host and port; nothing reads it), masked in the refusal.
#[test]
fn a_tcp_worker_url_with_userinfo_is_refused_masked() {
    for url in [
        "tcp://user:secret@10.0.0.5:31000",
        "tcp://secret@10.0.0.5:31000",
    ] {
        let text = validate_worker_url(url).expect_err("refused").to_string();
        assert!(text.contains("tcp://***@10.0.0.5:31000"), "{text}");
        assert!(text.contains("takes no userinfo"), "{text}");
        assert!(!text.contains("secret"), "{text}");
    }
    assert!(validate_worker_url("tcp://10.0.0.5:31000").is_ok());
}

/// What the ZMQ adapter refuses for a userinfo, the validator refuses
/// first: a `tcp://` URL with an `@` that the endpoint grammar reads as
/// something else (a rank suffix after it, an empty userinfo) is refused
/// here, masked, instead of passing to a refusal at registration. The
/// one the grammar reads with a rank shows its scheme alone: that
/// reading is not a caller's, so its rendering is not trusted with what
/// stands before the `@`.
#[test]
fn a_tcp_worker_url_the_adapter_refuses_is_refused_by_the_validator() {
    for url in ["tcp://user:secret@host:1@2", "tcp://@host:31000"] {
        let text = validate_worker_url(url).expect_err("refused").to_string();
        assert!(text.contains("takes no userinfo"), "{url}: {text}");
        assert!(!text.contains("secret"), "{url}: {text}");
    }
    let text = validate_worker_url("tcp://user:secret@host:1@2")
        .expect_err("refused")
        .to_string();
    assert!(
        text.starts_with("Invalid value for field 'worker_url': tcp://*** - "),
        "{text}"
    );
}

/// A `grpc://` worker URL with userinfo stays accepted and earns the one
/// warning, which names the address masked and never the secret; an
/// `http://` URL's userinfo is basic auth and earns none, nor does a URL
/// without one. Over a mode, every listed URL is read once, in order.
#[test]
fn a_grpc_worker_url_with_userinfo_is_accepted_and_named_once_masked() {
    validate_worker_url("grpc://user:secret@worker:50051").expect("accepted");
    let warning = unused_credentials_warning("grpc://user:secret@worker:50051").unwrap();
    assert!(warning.contains("grpc://***@worker:50051"), "{warning}");
    assert!(warning.contains("not sent to a gRPC worker"), "{warning}");
    assert!(!warning.contains("secret"), "{warning}");
    // An `@` inside a query or fragment is no userinfo: no warning.
    for url in [
        "http://user:secret@worker:8000",
        "grpc://worker:50051",
        "grpc://worker:50051?token=a@b",
        "grpc://worker:50051#a@b",
    ] {
        assert_eq!(unused_credentials_warning(url), None, "{url}");
    }

    let mode = RoutingMode::PrefillDecode {
        prefill_urls: vec![
            ("grpc://user:secret@prefill:50051".to_string(), Some(8998)),
            ("http://user:secret@prefill-http:8000".to_string(), None),
        ],
        decode_urls: vec![
            "grpc://decode:50051".to_string(),
            "grpc://token@decode-2:50051".to_string(),
        ],
        prefill_policy: None,
        decode_policy: None,
    };
    let warnings = unused_credentials_warnings(&mode);
    assert_eq!(warnings.len(), 2, "{warnings:?}");
    assert!(
        warnings[0].contains("grpc://***@prefill:50051"),
        "{warnings:?}"
    );
    assert!(
        warnings[1].contains("grpc://***@decode-2:50051"),
        "{warnings:?}"
    );
    assert!(unused_credentials_warnings(&RoutingMode::Regular {
        worker_urls: vec!["http://user:secret@worker:8000".to_string()],
    })
    .is_empty());
}

#[test]
fn worker_url_rejects_disallowed_scheme() {
    assert!(validate_worker_url("ftp://example.com:21").is_err());
}

#[test]
fn worker_url_rejects_unparsable() {
    assert!(validate_worker_url("http://").is_err());
}

/// An address the URL library and the gateway's own type read apart is
/// refused: a client would dial one host while every line named another,
/// or join its routes under a path the gateway's type takes for a
/// userinfo. The refusal names the address by its scheme alone and its
/// reason names no part of it.
#[test]
fn a_worker_url_read_two_ways_is_refused() {
    // The refusal of `url`: the scheme and no other part of the address,
    // then the reason, whose text is the same for every address.
    let refused = |url: &str, reason: &str| {
        let text = validate_worker_url(url).expect_err(url).to_string();
        let scheme = url.split_once("://").map_or("", |(scheme, _)| scheme);
        let shown = format!("Invalid value for field 'worker_url': {scheme}://*** - {reason}");
        assert!(text.starts_with(&shown), "{url}: {text}");
        assert!(!text.contains("s3cret"), "{url}: {text}");
    };
    // A caller's rank suffix. A client dials the digits as the host, or
    // reads them as the end of the path or the query (the fifth and the
    // sixth). The last two have no userinfo to the gateway's type, which
    // reads a host and its rank: a token alone, a user and a password of
    // digits.
    for url in [
        "http://127.0.0.1:35099@2130706433",
        "http://user:s3cret@127.0.0.1:52605@2130706433",
        "grpc://127.0.0.1:61845@2130706433",
        "http://user:s3cret@127.0.0.1:57697@3",
        "http://10.0.0.1:30000/v1@2",
        "grpc://worker:50051?token=s3cret@3",
        "http://s3cret-token@8080",
        "http://s3cret-user:8080@2130706433",
    ] {
        refused(url, "a worker URL cannot end in '@' and digits");
    }
    // What a client reads and the gateway's type does not: an empty
    // port, port 0, a tab a client drops, a userinfo before a host of
    // digits alone.
    for url in [
        "http://user:s3cret@worker:/v1",
        "http://user:s3cret@worker:0",
        "http://user:s3cret@wor\tker:8000",
        "http://user:s3cret@8080",
    ] {
        refused(
            url,
            "the gateway cannot read this address as a host and a port",
        );
    }
    // Two addresses in one: a backslash ends the authority for an HTTP
    // client and not for the gateway's type. The hosts part in the
    // first, the ports alone in the second. In the third a bracket
    // parts two names under `grpc` that differ beyond their ASCII
    // case.
    for url in [
        "http://s3cret-dialled\\@named.example",
        "http://worker\\@worker:8000",
        "grpc://[u@W\u{f6}rker.example:50051/]@w\u{f6}rk\u{e9}r.example:50051",
    ] {
        refused(
            url,
            "the address reads two ways: a client would dial one host and port",
        );
    }
    // One host and port to both readers, which end the authority
    // apart: a client joins every route under the rest as a path, and
    // the gateway's type reads a userinfo that is not there. At a
    // backslash under `http` and `https`: alone, with a path behind it,
    // with a userinfo before it, under `https`. At a slash, a question
    // mark or a hash before the first `]` of an authority that opens
    // with a bracket: with a backslash behind the bracket, without one,
    // with a path behind it, under `grpc`.
    for url in [
        "http://worker:8000\\@worker:8000",
        "http://worker:8000\\@worker:8000/v1",
        "http://user:s3cret@worker:8000\\@worker:8000",
        "https://worker.example.com\\@worker.example.com",
        "http://[u@worker:8000/]\\@worker:8000",
        "http://[u@worker:8000/]@worker:8000",
        "http://[u@worker:8000/]@worker:8000/v1",
        "http://[u@worker:8000?x]@worker:8000",
        "http://[u@worker:8000#x]@worker:8000",
        "grpc://[u@worker:50051/]@worker:50051",
    ] {
        refused(
            url,
            "the address reads two ways: a client ends the authority inside what the gateway",
        );
    }
}

/// An earlier rule of the door names the address it refuses by the
/// gateway's masked rendering, which reads a token before an `@` and
/// digits as a host and its rank: such an address shows its scheme alone
/// in the refusal, whichever rule refuses it.
#[test]
fn a_refusal_shows_the_scheme_alone_of_an_address_read_with_a_rank() {
    for (url, shown, reason) in [
        (
            "tcp://s3cret-token@8080",
            "tcp://***",
            "a tcp:// worker URL takes no userinfo",
        ),
        (
            "grpcs://s3cret-token@8080",
            "grpcs://***",
            "grpcs:// workers are dialled under TLS",
        ),
        (
            "HTTP://s3cret-token@8080",
            "http://***",
            "scheme 'HTTP://' is not allowed",
        ),
        (
            "s3cret-token@8080",
            "***",
            "URL must start with a lowercase",
        ),
        (
            "http://s3cret-token@99999999999",
            "http://***",
            "Invalid URL format",
        ),
    ] {
        let text = validate_worker_url(url).expect_err(url).to_string();
        let named = format!("Invalid value for field 'worker_url': {shown} - {reason}");
        assert!(text.starts_with(&named), "{url}: {text}");
        assert!(!text.contains("s3cret"), "{url}: {text}");
    }
    // No rank, no change: the masked rendering, as before.
    let text = validate_worker_url("tcp://user:s3cret@10.0.0.5:31000")
        .expect_err("a tcp userinfo")
        .to_string();
    assert!(
        text.starts_with("Invalid value for field 'worker_url': tcp://***@10.0.0.5:31000 - "),
        "{text}"
    );
}

/// The door as a discovery manifest's reader asks it: an address with no
/// scheme is asked under `http://`, or under `grpc://` where the URL
/// library cannot read it under `http://`, a known scheme in any case
/// under its lowercase form, and the answer is the door's reason alone,
/// which names no part of the address behind its scheme.
#[test]
fn a_listed_worker_url_is_asked_of_the_door_in_the_forms_it_is_stored_in() {
    for url in [
        "10.0.0.11:8000",
        "user:pass@10.0.0.11:8000",
        "[2001:db8::1]:8000",
        "HTTP://10.0.0.11:8000",
        "grpc://decode.internal:9000",
        "ipc:///tmp/engine.sock",
        // The URL library cannot read it under `http://`: asked under
        // `grpc://`, the one scheme it can be stored with, and taken.
        "256.1.1.1:8000",
    ] {
        assert_eq!(listed_worker_url_refusal(url), None, "{url}");
    }
    for (url, reason) in [
        (
            "http://adm1n:s3cret@2130706433/",
            "the gateway cannot read this address as a host and a port",
        ),
        (
            "adm1n:s3cret@2130706433",
            "the gateway cannot read this address as a host and a port",
        ),
        ("Http://s3cret@2130706433", "reads them as a rank suffix"),
        ("http://adm1n:s3cret@99999999999", "Invalid URL format"),
        (
            "grpcs://adm1n:s3cret@w:9000",
            "grpcs:// workers are dialled under TLS",
        ),
        // The library reads it under `http://` and the door refuses it
        // there alone: under `grpc://` the door takes it.
        ("user\\@worker:50051", "the address reads two ways"),
    ] {
        let refusal = listed_worker_url_refusal(url).unwrap_or_default();
        assert!(refusal.contains(reason), "{url}: {refusal}");
        for part in ["adm1n", "s3cret", "2130706433", "99999999999"] {
            assert!(
                !refusal.contains(part),
                "{url}: the refusal names '{part}': {refusal}"
            );
        }
    }
}

/// What the two readings agree on stays accepted, however it is
/// written: a userinfo (an `@` inside it too), the scheme's own port
/// written out or left out, a name in upper case or percent-encoded,
/// an IPv4 address as one number, an IPv6 literal, a query that holds
/// an `@`, a name outside ASCII under `tcp` or `grpc` in either case, a
/// backslash behind the authority or under `grpc`.
#[test]
fn a_worker_url_both_readings_agree_on_is_accepted() {
    for url in [
        "http://user:pass@worker:3000",
        "http://a@b:pass@worker:3000",
        "http://worker:3000/v1",
        "http://10.0.0.5:8000",
        "http://worker:80",
        "https://worker.example.com:443/v1",
        "http://Worker.Example:8000",
        "http://w%6frker:8000",
        "http://2130706433:8000",
        "https://[::1]:8443",
        "grpc://10.0.0.5:50051",
        "grpc://Worker:50051",
        "grpc://[fd00::1]:50051",
        "grpc://worker:50051?token=a@b",
        "http://worker:8000?x=a\\@b",
        "grpc://user\\@worker:50051",
        "tcp://10.0.0.5:31000",
        "tcp://w\u{f6}rker.example:31000",
        "tcp://W\u{f6}rker.example:31000",
        "grpc://W\u{f6}rker.example:50051",
    ] {
        validate_worker_url(url).expect(url);
    }
}

/// Routes join to the address less its trailing slashes, and a line may
/// name a worker by that form: the door reads it both ways too. An
/// address that is one host to both readers as written, and a rank or
/// no address at all to the gateway's type without its trailing slashes,
/// is refused and named by its scheme alone.
#[test]
fn a_worker_url_read_two_ways_without_its_trailing_slashes_is_refused() {
    for (url, reason) in [
        (
            "http://s3cret-token@2130706433/",
            "a worker URL cannot end in '@' and digits",
        ),
        (
            "http://s3cret-token@2130706433//",
            "a worker URL cannot end in '@' and digits",
        ),
        (
            "https://10.0.0.5:8000@2130706433/",
            "a worker URL cannot end in '@' and digits",
        ),
        (
            "http://127.0.0.1:8000/?token=s3cret@123456/",
            "a worker URL cannot end in '@' and digits",
        ),
        (
            "http://127.0.0.1:8000?token=s3cret@42/",
            "a worker URL cannot end in '@' and digits",
        ),
        (
            "http://s3cret-user:s3cret@2130706433/",
            "the gateway cannot read this address as a host and a port",
        ),
    ] {
        let text = validate_worker_url(url).expect_err(url).to_string();
        let scheme = url.split_once("://").map_or("", |(scheme, _)| scheme);
        let shown = format!("Invalid value for field 'worker_url': {scheme}://*** - {reason}");
        assert!(text.starts_with(&shown), "{url}: {text}");
        assert!(!text.contains("s3cret"), "{url}: {text}");
    }
    // A trailing slash alone changes nothing: what both read as one in
    // both forms stays accepted.
    for url in [
        "http://worker:3000/",
        "http://worker:3000//",
        "http://user:pass@worker:3000/",
        "https://worker.example.com/v1/",
        "http://worker:3000/?token=a@b/",
        "http://2130706433:8000/",
    ] {
        validate_worker_url(url).expect(url);
    }
}

/// The refusal ends a start too: the configuration's worker URLs go
/// through the one door.
#[test]
fn a_start_refuses_a_worker_url_read_two_ways() {
    let config = RouterConfig::new(
        RoutingMode::Regular {
            worker_urls: vec!["http://user:s3cret@127.0.0.1:52605@2130706433".to_string()],
        },
        PolicyConfig::Random,
    );
    let text = ConfigValidator::validate(&config)
        .expect_err("refused")
        .to_string();
    assert!(text.contains("cannot end in '@' and digits"), "{text}");
    assert!(!text.contains("s3cret"), "{text}");
}

#[test]
fn test_validate_regular_mode() {
    let config = RouterConfig::new(
        RoutingMode::Regular {
            worker_urls: vec!["http://worker:8000".to_string()],
        },
        PolicyConfig::Random,
    );

    assert!(ConfigValidator::validate(&config).is_ok());
}

#[test]
fn test_validate_model_aliases() {
    let mut config = regular_mode_config();
    config.model_aliases = std::collections::HashMap::from([
        ("GLM-5.2-Coding".to_string(), "GLM-5.2".to_string()),
        ("glm-5.2".to_string(), "GLM-5.2".to_string()),
    ]);
    assert!(ConfigValidator::validate(&config).is_ok());

    for (alias, canonical) in [
        ("", "GLM-5.2"),
        ("GLM-5.2-Coding", ""),
        ("GLM-5.2", "GLM-5.2"),
    ] {
        config.model_aliases =
            std::collections::HashMap::from([(alias.to_string(), canonical.to_string())]);
        assert!(matches!(
            ConfigValidator::validate(&config),
            Err(ConfigError::InvalidValue { ref field, .. }) if field == "model_aliases"
        ));
    }
}

fn regular_mode_config() -> RouterConfig {
    RouterConfig::new(
        RoutingMode::Regular {
            worker_urls: vec!["http://worker:8000".to_string()],
        },
        PolicyConfig::Random,
    )
}

/// A routing-key header is never a credential: every name on the shared
/// header deny-list is refused at load by name, in any letter case and in
/// any position of the list, where a plain name beside it is taken.
#[test]
fn routing_key_headers_refuse_credential_names() {
    let mut config = regular_mode_config();
    config.routing_key_override.enabled = true;
    config.routing_key_override.headers = vec!["x-routing-key".to_string()];
    assert!(ConfigValidator::validate(&config).is_ok());
    for denied in DENIED_HEADERS {
        for name in [denied.to_string(), denied.to_ascii_uppercase()] {
            config.routing_key_override.headers = vec!["x-routing-key".to_string(), name.clone()];
            assert!(
                matches!(
                    ConfigValidator::validate(&config),
                    Err(ConfigError::ValidationFailed { ref reason })
                        if reason.contains("routing_key_override.headers")
                            && reason.contains(&name)
                            && reason.contains("credential")
                ),
                "{name}"
            );
        }
    }
}

/// The deny-list by name: a name dropped from it would be taken as a
/// routing-key header with no case above turning red.
#[test]
fn the_denied_routing_key_headers_are_the_seven_credential_names() {
    assert_eq!(
        DENIED_HEADERS,
        [
            "authorization",
            "proxy-authorization",
            "cookie",
            "set-cookie",
            "x-api-key",
            "api-key",
            "x-goog-api-key",
        ]
    );
}

#[test]
fn routing_key_headers_validated_as_header_names() {
    let mut config = regular_mode_config();
    config.routing_key_override.headers =
        vec!["x-routing-key".to_string(), "x-smg-routing-key".to_string()];
    assert!(ConfigValidator::validate(&config).is_ok());

    for bad in ["", "has space", "bad\nname"] {
        config.routing_key_override.headers = vec![bad.to_string()];
        assert!(matches!(
            ConfigValidator::validate(&config),
            Err(ConfigError::ValidationFailed { ref reason })
                if reason.contains("routing_key_override.headers")
        ));
    }
}

#[test]
fn test_validate_distinct_tenant_api_keys_accepted() {
    let mut config = regular_mode_config();
    config.tenant_api_keys = vec![
        TenantApiKeyEntry {
            tenant_id: "team-a".to_string(),
            key: "secret-a".to_string(),
        },
        TenantApiKeyEntry {
            tenant_id: "team-b".to_string(),
            key: "secret-b".to_string(),
        },
    ];

    assert!(ConfigValidator::validate(&config).is_ok());
}

#[test]
fn test_validate_duplicate_tenant_api_keys_rejected() {
    let mut config = regular_mode_config();
    config.tenant_api_keys = vec![
        TenantApiKeyEntry {
            tenant_id: "team-a".to_string(),
            key: "shared-secret".to_string(),
        },
        TenantApiKeyEntry {
            tenant_id: "team-b".to_string(),
            key: "shared-secret".to_string(),
        },
    ];

    let err = ConfigValidator::validate(&config).unwrap_err();
    assert!(matches!(err, ConfigError::ValidationFailed { .. }));
    let message = err.to_string();
    assert!(message.contains("team-a"));
    assert!(message.contains("team-b"));
    assert!(
        !message.contains("shared-secret"),
        "error must not leak the credential value: {message}"
    );
}

#[test]
fn test_validate_tenant_api_key_matching_shared_api_key_rejected() {
    let mut config = regular_mode_config();
    config.api_key = Some("shared-secret".to_string());
    config.tenant_api_keys = vec![TenantApiKeyEntry {
        tenant_id: "team-a".to_string(),
        key: "shared-secret".to_string(),
    }];

    let err = ConfigValidator::validate(&config).unwrap_err();
    assert!(matches!(err, ConfigError::ValidationFailed { .. }));
    let message = err.to_string();
    assert!(message.contains("team-a"));
    assert!(message.contains("shared api_key"));
    assert!(
        !message.contains("shared-secret"),
        "error must not leak the credential value: {message}"
    );
}

#[test]
fn test_validate_empty_tenant_id_rejected() {
    let mut config = regular_mode_config();
    config.tenant_api_keys = vec![TenantApiKeyEntry {
        tenant_id: String::new(),
        key: "some-secret".to_string(),
    }];

    let err = ConfigValidator::validate(&config).unwrap_err();
    assert!(matches!(err, ConfigError::ValidationFailed { .. }));
    assert!(err.to_string().contains("tenant_id"));
}

#[test]
fn test_validate_whitespace_only_tenant_id_rejected() {
    let mut config = regular_mode_config();
    config.tenant_api_keys = vec![TenantApiKeyEntry {
        tenant_id: "   ".to_string(),
        key: "some-secret".to_string(),
    }];

    assert!(ConfigValidator::validate(&config).is_err());
}

/// A padded-but-otherwise-valid tenant_id (e.g. supplied via a config
/// file or binding, bypassing the CLI parser's own trim) must be
/// rejected rather than silently resolving to a different `auth:` key
/// than the canonical, unpadded tenant_id.
#[test]
fn test_validate_padded_tenant_id_rejected() {
    let mut config = regular_mode_config();
    config.tenant_api_keys = vec![TenantApiKeyEntry {
        tenant_id: " team-a ".to_string(),
        key: "some-secret".to_string(),
    }];

    let err = ConfigValidator::validate(&config).unwrap_err();
    assert!(matches!(err, ConfigError::ValidationFailed { .. }));
    assert!(err.to_string().contains("whitespace"));
}

/// Same asymmetry as the padded-tenant_id case, but for `key`: the CLI
/// trims it, config-file/binding entries don't, so an untrimmed key
/// would hash differently than intended and silently evade the
/// duplicate-value check.
#[test]
fn test_validate_padded_key_rejected() {
    let mut config = regular_mode_config();
    config.tenant_api_keys = vec![TenantApiKeyEntry {
        tenant_id: "team-a".to_string(),
        key: " some-secret ".to_string(),
    }];

    let err = ConfigValidator::validate(&config).unwrap_err();
    assert!(matches!(err, ConfigError::ValidationFailed { .. }));
    let message = err.to_string();
    assert!(message.contains("team-a"));
    assert!(message.contains("whitespace"));
    assert!(
        !message.contains("some-secret"),
        "error must not leak the credential value: {message}"
    );
}

#[test]
fn test_validate_empty_key_rejected() {
    let mut config = regular_mode_config();
    config.tenant_api_keys = vec![TenantApiKeyEntry {
        tenant_id: "team-a".to_string(),
        key: String::new(),
    }];

    // An empty key would make `Authorization: Bearer ` (empty token) a
    // valid credential for this tenant.
    let err = ConfigValidator::validate(&config).unwrap_err();
    assert!(matches!(err, ConfigError::ValidationFailed { .. }));
    let message = err.to_string();
    assert!(message.contains("team-a"));
    assert!(message.contains("key"));
}

#[test]
fn test_validate_whitespace_only_key_rejected() {
    let mut config = regular_mode_config();
    config.tenant_api_keys = vec![TenantApiKeyEntry {
        tenant_id: "team-a".to_string(),
        key: "   ".to_string(),
    }];

    assert!(ConfigValidator::validate(&config).is_err());
}

#[test]
fn test_validate_empty_worker_urls() {
    let config = RouterConfig::new(
        RoutingMode::Regular {
            worker_urls: vec![],
        },
        PolicyConfig::Random,
    );

    // Empty worker URLs are now allowed to match legacy behavior
    assert!(ConfigValidator::validate(&config).is_ok());
}

#[test]
fn test_validate_empty_worker_urls_with_service_discovery() {
    let mut config = RouterConfig::new(
        RoutingMode::Regular {
            worker_urls: vec![],
        },
        PolicyConfig::Random,
    );

    // Enable service discovery
    config.discovery = Some(
        KubernetesDiscoveryConfig {
            selector: vec![("app".to_string(), "test".to_string())]
                .into_iter()
                .collect(),
            ..Default::default()
        }
        .into(),
    );

    // Should pass validation since service discovery is enabled
    assert!(ConfigValidator::validate(&config).is_ok());
}

#[test]
fn vendor_modes_refuse_discovery_before_any_provider_check() {
    let discovery = KubernetesDiscoveryConfig {
        port: 0,
        ..Default::default()
    }
    .into();
    for (mode, expected) in [
        (
            RoutingMode::OpenAI {
                worker_urls: vec![],
            },
            "OpenAI mode does not support service discovery",
        ),
        (
            RoutingMode::Anthropic {
                worker_urls: vec![],
            },
            "Anthropic mode does not support service discovery",
        ),
        (
            RoutingMode::Gemini {
                worker_urls: vec![],
            },
            "Gemini mode does not support service discovery",
        ),
    ] {
        let result = ConfigValidator::validate_discovery(&discovery, &mode);
        assert!(
            matches!(&result, Err(ConfigError::ValidationFailed { reason }) if reason == expected),
            "{result:?}"
        );
    }
}

#[test]
fn test_validate_file_discovery() {
    let file = |path: &str, check_interval_secs| {
        Some(DiscoveryConfig::File(FileDiscoveryConfig {
            path: path.into(),
            check_interval_secs,
        }))
    };

    let mut config = regular_mode_config();
    config.discovery = file("/run/smg/workers.json", 30);
    assert!(ConfigValidator::validate(&config).is_ok());

    for (discovery, field) in [
        (file("", 30), "discovery.path"),
        (
            file("/run/smg/workers.json", 0),
            "discovery.check_interval_secs",
        ),
    ] {
        config.discovery = discovery;
        assert!(matches!(
            ConfigValidator::validate(&config),
            Err(ConfigError::InvalidValue { field: ref actual, .. }) if actual == field
        ));
    }

    let mut openai = RouterConfig {
        mode: RoutingMode::OpenAI {
            worker_urls: vec![],
        },
        ..Default::default()
    };
    openai.discovery = file("/run/smg/workers.json", 30);
    assert!(matches!(
        ConfigValidator::validate(&openai),
        Err(ConfigError::ValidationFailed { ref reason })
            if reason.contains("does not support service discovery")
    ));
}

#[test]
fn test_validate_consul_discovery() {
    let consul = |service: &str, address: Option<&str>, datacenter: Option<&str>, check| {
        Some(DiscoveryConfig::Consul(ConsulDiscoveryConfig {
            service: service.to_string(),
            address: address.map(str::to_string),
            datacenter: datacenter.map(str::to_string),
            check_interval_secs: check,
        }))
    };

    let mut config = regular_mode_config();
    for discovery in [
        consul("smg-worker", None, None, 30),
        consul("smg-worker", Some("https://consul:8501"), Some("dc2"), 30),
    ] {
        config.discovery = discovery;
        assert!(ConfigValidator::validate(&config).is_ok());
    }

    for (discovery, field) in [
        (consul("", None, None, 30), "discovery.service"),
        (
            consul("smg-worker", Some(""), None, 30),
            "discovery.address",
        ),
        (
            consul("smg-worker", None, Some(""), 30),
            "discovery.datacenter",
        ),
        (
            consul("smg-worker", None, None, 0),
            "discovery.check_interval_secs",
        ),
    ] {
        config.discovery = discovery;
        assert!(matches!(
            ConfigValidator::validate(&config),
            Err(ConfigError::InvalidValue { field: ref actual, .. }) if actual == field
        ));
    }

    let mut openai = RouterConfig {
        mode: RoutingMode::OpenAI {
            worker_urls: vec![],
        },
        ..Default::default()
    };
    openai.discovery = consul("smg-worker", None, None, 30);
    assert!(matches!(
        ConfigValidator::validate(&openai),
        Err(ConfigError::ValidationFailed { ref reason })
            if reason.contains("does not support service discovery")
    ));
}

fn slurm(names: [&[&str]; 4]) -> SlurmDiscoveryConfig {
    let [regular, encode, prefill, decode] =
        names.map(|names| names.iter().map(|name| name.to_string()).collect());
    SlurmDiscoveryConfig {
        job_names: regular,
        encode_job_names: encode,
        prefill_job_names: prefill,
        decode_job_names: decode,
        port: 8000,
        bootstrap_port: None,
        user: None,
        account: None,
        partition: None,
        check_interval_secs: 30,
    }
}

#[test]
fn test_validate_slurm_discovery() {
    let epd = RoutingMode::EncodePrefillDecode {
        encode_urls: vec![],
        prefill_urls: vec![],
        decode_urls: vec![],
        encode_policy: None,
        prefill_policy: None,
        decode_policy: None,
    };
    let validate = |mode: &RoutingMode, discovery: SlurmDiscoveryConfig| {
        let config = RouterConfig {
            mode: mode.clone(),
            discovery: Some(DiscoveryConfig::Slurm(discovery)),
            ..Default::default()
        };
        ConfigValidator::validate(&config)
    };
    let regular = regular_mode_config().mode;
    let pd = pd_mode_config().mode;

    // Each mode with the job names it needs; a repeated name in one role
    // is harmless.
    for (mode, discovery) in [
        (&regular, slurm([&["w", "w2"], &[], &[], &[]])),
        (&pd, slurm([&[], &[], &["p", "p2"], &["d"]])),
        (&pd, slurm([&[], &[], &["p"], &[]])),
        (&epd, slurm([&[], &["e"], &["p"], &["d"]])),
        (&regular, slurm([&["w", "w"], &[], &[], &[]])),
        (
            &pd,
            SlurmDiscoveryConfig {
                bootstrap_port: Some(8998),
                user: Some("svc".to_string()),
                account: Some("acct".to_string()),
                partition: Some("gpu".to_string()),
                ..slurm([&[], &[], &["p"], &["d"]])
            },
        ),
    ] {
        assert!(validate(mode, discovery.clone()).is_ok(), "{discovery:?}");
    }

    for (mode, discovery, expected) in [
        (
            &regular,
            slurm([&[], &[], &[], &[]]),
            "requires a regular job name",
        ),
        (
            &regular,
            slurm([&["w"], &[], &["p"], &[]]),
            "has no encode, prefill or decode",
        ),
        (
            &pd,
            slurm([&[], &[], &[], &[]]),
            "requires a prefill or decode job name",
        ),
        (
            &pd,
            slurm([&["w"], &[], &["p"], &["d"]]),
            "has no regular or encode",
        ),
        (
            &epd,
            slurm([&[], &["e"], &["p"], &[]]),
            "requires encode, prefill and decode",
        ),
        (
            &epd,
            slurm([&["w"], &["e"], &["p"], &["d"]]),
            "has no regular workers",
        ),
        (
            &pd,
            slurm([&[], &[], &["x"], &["x"]]),
            "maps to both prefill and decode",
        ),
        (
            &regular,
            SlurmDiscoveryConfig {
                bootstrap_port: Some(8998),
                ..slurm([&["w"], &[], &[], &[]])
            },
            "applies only to encode and prefill",
        ),
    ] {
        assert!(
            matches!(
                validate(mode, discovery.clone()),
                Err(ConfigError::ValidationFailed { ref reason }) if reason.contains(expected)
            ),
            "{discovery:?}: expected {expected:?}, got {:?}",
            validate(mode, discovery.clone())
        );
    }

    let base = || slurm([&["w"], &[], &[], &[]]);
    for (discovery, field) in [
        (SlurmDiscoveryConfig { port: 0, ..base() }, "discovery.port"),
        (
            SlurmDiscoveryConfig {
                bootstrap_port: Some(0),
                ..base()
            },
            "discovery.bootstrap_port",
        ),
        (
            SlurmDiscoveryConfig {
                check_interval_secs: 0,
                ..base()
            },
            "discovery.check_interval_secs",
        ),
        (slurm([&["a,b"], &[], &[], &[]]), "discovery.job_names"),
        (slurm([&[""], &[], &[], &[]]), "discovery.job_names"),
        (
            SlurmDiscoveryConfig {
                user: Some(String::new()),
                ..base()
            },
            "discovery.user",
        ),
        (
            SlurmDiscoveryConfig {
                partition: Some("gpu,cpu".to_string()),
                ..base()
            },
            "discovery.partition",
        ),
    ] {
        assert!(
            matches!(
                validate(&regular, discovery.clone()),
                Err(ConfigError::InvalidValue { field: ref actual, .. }) if actual == field
            ),
            "{discovery:?}: expected {field}"
        );
    }

    let openai = RoutingMode::OpenAI {
        worker_urls: vec![],
    };
    assert!(matches!(
        validate(&openai, base()),
        Err(ConfigError::ValidationFailed { ref reason })
            if reason.contains("does not support service discovery")
    ));
}

#[test]
fn test_validate_invalid_kv_annotation_names() {
    for (field, kv_connector_annotation, kv_engine_id_annotation) in [
        (
            "discovery.kv_connector_annotation",
            " ",
            "smg.ai/kv-engine-id",
        ),
        (
            "discovery.kv_engine_id_annotation",
            "smg.ai/kv-connector",
            " smg.ai/kv-engine-id",
        ),
    ] {
        let mut config = regular_mode_config();
        config.discovery = Some(
            KubernetesDiscoveryConfig {
                selector: [("app".to_string(), "worker".to_string())].into(),
                kv_connector_annotation: kv_connector_annotation.to_string(),
                kv_engine_id_annotation: kv_engine_id_annotation.to_string(),
                ..Default::default()
            }
            .into(),
        );

        assert!(matches!(
            ConfigValidator::validate(&config),
            Err(ConfigError::InvalidValue { field: ref actual, .. }) if actual == field
        ));
    }
}

#[test]
fn a_pairing_protocol_label_that_is_empty_or_padded_is_refused() {
    for bad in ["", " ", " example.com/rollout", "example.com/rollout "] {
        let mut config = regular_mode_config();
        config.discovery = Some(
            KubernetesDiscoveryConfig {
                selector: [("app".to_string(), "worker".to_string())].into(),
                pairing_protocol_label: bad.to_string(),
                ..Default::default()
            }
            .into(),
        );

        assert!(
            matches!(
                ConfigValidator::validate(&config),
                Err(ConfigError::InvalidValue { ref field, .. })
                    if field == "discovery.pairing_protocol_label"
            ),
            "{bad:?}"
        );
    }
}

#[test]
fn test_validate_invalid_urls() {
    let config = RouterConfig::new(
        RoutingMode::Regular {
            worker_urls: vec!["invalid-url".to_string()],
        },
        PolicyConfig::Random,
    );

    assert!(ConfigValidator::validate(&config).is_err());
}

#[test]
fn test_validate_cache_aware_thresholds() {
    let config = RouterConfig::new(
        RoutingMode::Regular {
            worker_urls: vec![
                "http://worker1:8000".to_string(),
                "http://worker2:8000".to_string(),
            ],
        },
        PolicyConfig::cache_aware(1.5, 32, 1.1, 60, 1000), // Invalid: cache_threshold > 1.0
    );

    assert!(ConfigValidator::validate(&config).is_err());
}

#[test]
fn test_validate_cache_aware_pressure_knobs() {
    let make = |overlap_decay: f32, selection_temperature: f32| {
        RouterConfig::new(
            RoutingMode::Regular {
                worker_urls: vec![
                    "http://worker1:8000".to_string(),
                    "http://worker2:8000".to_string(),
                ],
            },
            PolicyConfig::CacheAware {
                cache_threshold: 0.5,
                balance_abs_threshold: 32,
                balance_rel_threshold: 1.1,
                eviction_interval_secs: 60,
                max_tree_size: 1000,
                block_size: 16,
                balance_token_usage_threshold: 1.0,
                overload_token_usage_threshold: 1.0,
                overlap_decay,
                selection_temperature,
                cache_index: Default::default(),
                cache_ttl_secs: 180,
                cache_boundaries: Vec::new(),
                selection_policy: None,
                selection_accounting_ttl_ms: 0,
                balance_prefix_margin_tokens: 0,
                balance_uncached_credit: false,
            },
        )
    };

    // Off (defaults) and positive values are valid.
    assert!(ConfigValidator::validate(&make(0.0, 0.0)).is_ok());
    assert!(ConfigValidator::validate(&make(4.0, 0.7)).is_ok());
    // Negative or non-finite values are rejected for both knobs.
    assert!(ConfigValidator::validate(&make(-0.1, 0.0)).is_err());
    assert!(ConfigValidator::validate(&make(0.0, -1.0)).is_err());
    assert!(ConfigValidator::validate(&make(f32::NAN, 0.0)).is_err());
    assert!(ConfigValidator::validate(&make(0.0, f32::INFINITY)).is_err());
}

/// NaN passes every `<` and `<=` comparison and an infinity passes the
/// ones written as a lower bound, so the thresholds a policy compares
/// that way are checked for finiteness first: a spill gate, token-usage
/// threshold or load factor that is NaN never fires, which reads as a
/// quiet routing change instead of the typo it is.
#[test]
fn non_finite_policy_thresholds_are_rejected() {
    fn refused_field(config: &RouterConfig) -> String {
        match ConfigValidator::validate(config) {
            Err(ConfigError::InvalidValue { field, .. }) => field,
            other => panic!("accepted, or refused for another reason: {other:?}"),
        }
    }
    let two_workers = || RoutingMode::Regular {
        worker_urls: vec![
            "http://worker1:8000".to_string(),
            "http://worker2:8000".to_string(),
        ],
    };
    let cache_aware = |balance_rel_threshold: f32,
                       balance_token_usage_threshold: f32,
                       overload_token_usage_threshold: f32| {
        RouterConfig::new(
            two_workers(),
            PolicyConfig::CacheAware {
                cache_threshold: 0.5,
                balance_abs_threshold: 32,
                balance_rel_threshold,
                eviction_interval_secs: 60,
                max_tree_size: 1000,
                block_size: 16,
                balance_token_usage_threshold,
                overload_token_usage_threshold,
                overlap_decay: 0.0,
                selection_temperature: 0.0,
                cache_index: Default::default(),
                cache_ttl_secs: 180,
                cache_boundaries: Vec::new(),
                selection_policy: None,
                selection_accounting_ttl_ms: 0,
                balance_prefix_margin_tokens: 0,
                balance_uncached_credit: false,
            },
        )
    };
    let bucket = |balance_rel_threshold: f32| {
        RouterConfig::new(
            two_workers(),
            PolicyConfig::Bucket {
                balance_abs_threshold: 32,
                balance_rel_threshold,
                bucket_adjust_interval_secs: 60,
            },
        )
    };
    let prefix_hash = |load_factor: f64| {
        RouterConfig::new(
            two_workers(),
            PolicyConfig::PrefixHash {
                prefix_token_count: 256,
                load_factor,
                balance_abs_threshold: 10,
                cache_boundaries: Vec::new(),
            },
        )
    };
    assert!(ConfigValidator::validate(&cache_aware(1.5, 1.0, 1.0)).is_ok());
    assert!(ConfigValidator::validate(&bucket(1.5)).is_ok());
    assert!(ConfigValidator::validate(&prefix_hash(1.25)).is_ok());
    for bad in [f32::NAN, f32::INFINITY] {
        assert_eq!(
            refused_field(&cache_aware(bad, 1.0, 1.0)),
            "balance_rel_threshold",
            "{bad}"
        );
        assert_eq!(
            refused_field(&cache_aware(1.5, bad, 1.0)),
            "balance_token_usage_threshold",
            "{bad}"
        );
        assert_eq!(
            refused_field(&cache_aware(1.5, 1.0, bad)),
            "overload_token_usage_threshold",
            "{bad}"
        );
        assert_eq!(
            refused_field(&bucket(bad)),
            "balance_rel_threshold",
            "{bad}"
        );
        assert_eq!(
            refused_field(&prefix_hash(f64::from(bad))),
            "load_factor",
            "{bad}"
        );
    }
}

/// The retry backoff multiplier is a lower bound too.
#[test]
fn a_non_finite_retry_backoff_multiplier_is_rejected() {
    let with_multiplier = |backoff_multiplier: f32| {
        let mut config = regular_mode_config();
        config.retry = RetryConfig {
            backoff_multiplier,
            ..Default::default()
        };
        config
    };
    assert!(ConfigValidator::validate(&with_multiplier(1.5)).is_ok());
    for bad in [f32::NAN, f32::INFINITY, 0.5] {
        assert!(
            matches!(
                ConfigValidator::validate(&with_multiplier(bad)),
                Err(ConfigError::InvalidValue { ref field, .. })
                    if field == "retry.backoff_multiplier"
            ),
            "{bad}"
        );
    }
}

/// The metrics port is a stable, operator-configured port like the other
/// listeners' ports: 0 (an OS-assigned ephemeral port) is refused naming
/// the field, as the flag help says.
#[test]
fn a_metrics_port_of_zero_is_rejected() {
    let mut config = regular_mode_config();
    config.metrics = Some(MetricsConfig {
        port: 0,
        host: "127.0.0.1".to_string(),
    });
    match ConfigValidator::validate(&config) {
        Err(ConfigError::InvalidValue {
            field,
            value,
            reason,
        }) => {
            assert_eq!(field, "metrics.port");
            assert_eq!(value, "0");
            assert!(reason.contains("ephemeral"), "{reason}");
        }
        other => panic!("a metrics port of 0 was accepted: {other:?}"),
    }
    config.metrics = Some(MetricsConfig {
        port: 29000,
        host: "127.0.0.1".to_string(),
    });
    assert!(ConfigValidator::validate(&config).is_ok());
}

#[test]
fn test_validate_cache_index_fields() {
    let make = |cache_index: CacheIndexKind, cache_ttl_secs: u64, boundaries: Vec<usize>| {
        RouterConfig::new(
            RoutingMode::Regular {
                worker_urls: vec!["http://worker1:8000".to_string()],
            },
            PolicyConfig::CacheAware {
                cache_threshold: 0.5,
                balance_abs_threshold: 32,
                balance_rel_threshold: 1.1,
                eviction_interval_secs: 60,
                max_tree_size: 1000,
                block_size: 16,
                balance_token_usage_threshold: 1.0,
                overload_token_usage_threshold: 1.0,
                overlap_decay: 0.0,
                selection_temperature: 0.0,
                cache_index,
                cache_ttl_secs,
                cache_boundaries: boundaries,
                selection_policy: None,
                selection_accounting_ttl_ms: 0,
                balance_prefix_margin_tokens: 0,
                balance_uncached_credit: false,
            },
        )
    };

    assert!(ConfigValidator::validate(&make(CacheIndexKind::Tree, 180, vec![])).is_ok());
    assert!(ConfigValidator::validate(&make(CacheIndexKind::Hash, 180, vec![16, 64])).is_ok());
    // TTL must be positive.
    assert!(ConfigValidator::validate(&make(CacheIndexKind::Tree, 0, vec![])).is_err());
    // Hash mode without boundaries has nothing to key on.
    assert!(ConfigValidator::validate(&make(CacheIndexKind::Hash, 180, vec![])).is_err());
    // Boundaries must be strictly ascending and non-zero.
    assert!(ConfigValidator::validate(&make(CacheIndexKind::Hash, 180, vec![64, 16])).is_err());
    assert!(ConfigValidator::validate(&make(CacheIndexKind::Hash, 180, vec![16, 16])).is_err());
    assert!(ConfigValidator::validate(&make(CacheIndexKind::Hash, 180, vec![0, 16])).is_err());
}

#[test]
fn test_validate_shared_cache_boundaries_field() {
    let mut config = RouterConfig::new(
        RoutingMode::Regular {
            worker_urls: vec!["http://worker1:8000".to_string()],
        },
        PolicyConfig::Random,
    );
    config.cache_boundaries = vec![16, 64];
    assert!(ConfigValidator::validate(&config).is_ok());

    config.cache_boundaries = vec![64, 16];
    assert!(ConfigValidator::validate(&config).is_err());
}

#[test]
fn test_validate_cache_aware_single_worker() {
    // Cache-aware with single worker should be allowed (even if not optimal)
    let config = RouterConfig::new(
        RoutingMode::Regular {
            worker_urls: vec!["http://worker1:8000".to_string()],
        },
        PolicyConfig::cache_aware(0.5, 32, 1.1, 60, 1000),
    );

    assert!(ConfigValidator::validate(&config).is_ok());
}

#[test]
fn test_validate_pd_mode() {
    let config = RouterConfig::new(
        RoutingMode::PrefillDecode {
            prefill_urls: vec![("http://prefill:8000".to_string(), Some(8081))],
            decode_urls: vec!["http://decode:8000".to_string()],
            prefill_policy: None,
            decode_policy: None,
        },
        PolicyConfig::Random,
    );

    assert!(ConfigValidator::validate(&config).is_ok());
}

fn pd_mode_config() -> RouterConfig {
    RouterConfig::new(
        RoutingMode::PrefillDecode {
            prefill_urls: vec![("http://prefill:8000".to_string(), None)],
            decode_urls: vec!["http://decode:8000".to_string()],
            prefill_policy: None,
            decode_policy: None,
        },
        PolicyConfig::Random,
    )
}

#[test]
fn prefill_queue_options_require_admission() {
    let mut config = pd_mode_config();
    config.prefill_queue_size = Some(1);

    assert!(matches!(
        ConfigValidator::validate(&config),
        Err(ConfigError::IncompatibleConfig { .. })
    ));
}

#[test]
fn prefill_admission_rejects_priority_scheduler() {
    let mut config = pd_mode_config();
    config.prefill_max_inflight_requests_per_worker = 1;
    config.priority_scheduler_enabled = true;

    assert!(matches!(
        ConfigValidator::validate(&config),
        Err(ConfigError::IncompatibleConfig { .. })
    ));
}

#[test]
fn enabled_prefill_queue_requires_nonzero_timeout() {
    let mut config = pd_mode_config();
    config.prefill_max_inflight_requests_per_worker = 1;
    config.prefill_queue_size = Some(1);
    config.prefill_queue_timeout_secs = Some(0);

    assert!(matches!(
        ConfigValidator::validate(&config),
        Err(ConfigError::InvalidValue { ref field, .. })
            if field == "prefill_queue_timeout_secs"
    ));
}

#[test]
fn zero_size_prefill_queue_does_not_require_timeout() {
    let mut config = pd_mode_config();
    config.prefill_max_inflight_requests_per_worker = 1;
    config.prefill_queue_size = Some(0);
    config.prefill_queue_timeout_secs = Some(0);

    assert!(ConfigValidator::validate(&config).is_ok());
}

#[test]
fn test_validate_roundrobin_with_pd_mode() {
    // RoundRobin with PD mode is now supported
    let config = RouterConfig::new(
        RoutingMode::PrefillDecode {
            prefill_urls: vec![("http://prefill:8000".to_string(), None)],
            decode_urls: vec!["http://decode:8000".to_string()],
            prefill_policy: None,
            decode_policy: None,
        },
        PolicyConfig::RoundRobin,
    );

    let result = ConfigValidator::validate(&config);
    assert!(result.is_ok());
}

#[test]
fn test_validate_cache_aware_with_pd_mode() {
    // CacheAware with PD mode is now supported
    let config = RouterConfig::new(
        RoutingMode::PrefillDecode {
            prefill_urls: vec![("http://prefill:8000".to_string(), None)],
            decode_urls: vec!["http://decode:8000".to_string()],
            prefill_policy: None,
            decode_policy: None,
        },
        PolicyConfig::cache_aware(0.5, 32, 1.1, 60, 1000),
    );

    let result = ConfigValidator::validate(&config);
    assert!(result.is_ok());
}

#[test]
fn test_validate_power_of_two_with_regular_mode() {
    // PowerOfTwo with Regular mode is now supported
    let config = RouterConfig::new(
        RoutingMode::Regular {
            worker_urls: vec![
                "http://worker1:8000".to_string(),
                "http://worker2:8000".to_string(),
            ],
        },
        PolicyConfig::PowerOfTwo {
            load_metric: Default::default(),
        },
    );

    let result = ConfigValidator::validate(&config);
    assert!(result.is_ok());
}

#[test]
fn test_validate_pd_mode_with_separate_policies() {
    let config = RouterConfig::new(
        RoutingMode::PrefillDecode {
            prefill_urls: vec![
                ("http://prefill1:8000".to_string(), None),
                ("http://prefill2:8000".to_string(), None),
            ],
            decode_urls: vec![
                "http://decode1:8000".to_string(),
                "http://decode2:8000".to_string(),
            ],
            prefill_policy: Some(PolicyConfig::cache_aware(0.5, 32, 1.1, 60, 1000)),
            decode_policy: Some(PolicyConfig::PowerOfTwo {
                load_metric: Default::default(),
            }),
        },
        PolicyConfig::Random, // Main policy as fallback
    );

    let result = ConfigValidator::validate(&config);
    assert!(result.is_ok());
}

/// No rule counts the worker URLs a power-of-two policy is given: one
/// URL registers one worker per data-parallel rank of its engine, which
/// start-up does not know. One URL validates in every mode, with
/// `dp_aware` set or not: the setting changes nothing.
#[test]
fn power_of_two_with_one_worker_url_validates_in_every_mode() {
    let power_of_two = || PolicyConfig::PowerOfTwo {
        load_metric: Default::default(),
    };
    let one = || vec!["http://decode1:8000".to_string()];
    let modes = [
        RoutingMode::Regular {
            worker_urls: vec!["http://worker1:8000".to_string()],
        },
        RoutingMode::PrefillDecode {
            prefill_urls: vec![("http://prefill1:8000".to_string(), None)],
            decode_urls: one(),
            prefill_policy: Some(power_of_two()),
            decode_policy: Some(power_of_two()),
        },
        RoutingMode::EncodePrefillDecode {
            encode_urls: vec![("http://encode1:8000".to_string(), None)],
            prefill_urls: vec![("http://prefill1:8000".to_string(), None)],
            decode_urls: one(),
            encode_policy: Some(PolicyConfig::RoundRobin),
            prefill_policy: Some(power_of_two()),
            decode_policy: Some(power_of_two()),
        },
    ];
    for mode in modes {
        for dp_aware in [false, true] {
            let mut config = RouterConfig::new(mode.clone(), power_of_two());
            config.dp_aware = dp_aware;
            let result = ConfigValidator::validate(&config);
            assert!(result.is_ok(), "{mode:?}, dp_aware {dp_aware}: {result:?}");
        }
    }
}

#[test]
fn test_validate_pd_mode_bucket_policy_restrictions() {
    let config = RouterConfig::new(
        RoutingMode::PrefillDecode {
            prefill_urls: vec![
                ("http://prefill1:8000".to_string(), None),
                ("http://prefill2:8000".to_string(), None),
            ],
            decode_urls: vec![
                "http://decode1:8000".to_string(),
                "http://decode2:8000".to_string(),
            ],
            prefill_policy: Some(PolicyConfig::Bucket {
                balance_abs_threshold: 32,
                balance_rel_threshold: 1.1,
                bucket_adjust_interval_secs: 5,
            }),
            decode_policy: Some(PolicyConfig::PowerOfTwo {
                load_metric: Default::default(),
            }),
        },
        PolicyConfig::Random, // Main policy as fallback
    );

    let result = ConfigValidator::validate(&config);
    assert!(
        result.is_ok(),
        "Prefill policy should be allowed to be bucket"
    );

    let config = RouterConfig::new(
        RoutingMode::PrefillDecode {
            prefill_urls: vec![
                ("http://prefill1:8000".to_string(), None),
                ("http://prefill2:8000".to_string(), None),
            ],
            decode_urls: vec![
                "http://decode1:8000".to_string(),
                "http://decode2:8000".to_string(),
            ],
            prefill_policy: Some(PolicyConfig::Bucket {
                balance_abs_threshold: 32,
                balance_rel_threshold: 1.1,
                bucket_adjust_interval_secs: 5,
            }),
            decode_policy: Some(PolicyConfig::Bucket {
                balance_abs_threshold: 32,
                balance_rel_threshold: 1.1,
                bucket_adjust_interval_secs: 5,
            }),
        },
        PolicyConfig::Random, // Main policy as fallback
    );

    let result = ConfigValidator::validate(&config);
    assert!(
        result.is_err(),
        "Decode policy should not be allowed to be bucket"
    );
}

#[test]
fn test_validate_epd_mode_encode_policy_restrictions() {
    let valid = RouterConfig::new(
        RoutingMode::EncodePrefillDecode {
            encode_urls: vec![("http://encode:8000".to_string(), None)],
            prefill_urls: vec![("http://prefill:8000".to_string(), None)],
            decode_urls: vec!["http://decode:8000".to_string()],
            encode_policy: Some(PolicyConfig::ConsistentHashing),
            prefill_policy: None,
            decode_policy: None,
        },
        PolicyConfig::Random,
    );
    assert!(ConfigValidator::validate(&valid).is_ok());

    let invalid_cache_aware = RouterConfig::new(
        RoutingMode::EncodePrefillDecode {
            encode_urls: vec![("http://encode:8000".to_string(), None)],
            prefill_urls: vec![("http://prefill:8000".to_string(), None)],
            decode_urls: vec!["http://decode:8000".to_string()],
            encode_policy: Some(PolicyConfig::cache_aware(0.5, 32, 1.1, 60, 1000)),
            prefill_policy: None,
            decode_policy: None,
        },
        PolicyConfig::Random,
    );
    match ConfigValidator::validate(&invalid_cache_aware) {
        Err(ConfigError::InvalidValue {
            field,
            value,
            reason,
        }) => {
            assert_eq!(field, "encode_policy");
            assert_eq!(value, "cache_aware");
            assert_eq!(reason, "expected random, round_robin or consistent_hashing");
        }
        other => panic!("expected the field-named refusal, got {other:?}"),
    }

    let invalid_least_load = RouterConfig::new(
        RoutingMode::EncodePrefillDecode {
            encode_urls: vec![("http://encode:8000".to_string(), None)],
            prefill_urls: vec![("http://prefill:8000".to_string(), None)],
            decode_urls: vec!["http://decode:8000".to_string()],
            encode_policy: Some(PolicyConfig::LeastLoad {
                kv_pressure_weight: 0.15,
                mean_prefill_tokens: 1024,
                default_throughput: 2000.0,
            }),
            prefill_policy: None,
            decode_policy: None,
        },
        PolicyConfig::Random,
    );
    assert!(matches!(
        ConfigValidator::validate(&invalid_least_load),
        Err(ConfigError::InvalidValue { field, .. }) if field == "encode_policy"
    ));
}

#[test]
fn test_validate_empty_urls_allowed_without_service_discovery() {
    // Test that empty URLs are now allowed in PD mode
    let config = RouterConfig::new(
        RoutingMode::PrefillDecode {
            prefill_urls: vec![],
            decode_urls: vec![],
            prefill_policy: None,
            decode_policy: None,
        },
        PolicyConfig::Random,
    );

    // Should pass validation even with empty URLs
    assert!(ConfigValidator::validate(&config).is_ok());

    // Test that empty URLs are allowed in Regular mode
    let config = RouterConfig::new(
        RoutingMode::Regular {
            worker_urls: vec![],
        },
        PolicyConfig::Random,
    );

    // Should pass validation even with empty URLs
    assert!(ConfigValidator::validate(&config).is_ok());

    // Test that empty URLs are allowed in OpenAI mode
    let config = RouterConfig::new(
        RoutingMode::OpenAI {
            worker_urls: vec![],
        },
        PolicyConfig::Random,
    );

    // Should pass validation even with empty URLs
    assert!(ConfigValidator::validate(&config).is_ok());
}

#[test]
fn test_validate_grpc_with_model_path() {
    let mut config = RouterConfig::new(
        RoutingMode::Regular {
            worker_urls: vec!["grpc://worker:50051".to_string()],
        },
        PolicyConfig::Random,
    );

    config.connection_mode = ConnectionMode::Grpc;
    config.model_path = Some("meta-llama/Llama-3-8B".to_string());

    let result = ConfigValidator::validate(&config);
    assert!(result.is_ok());
    // The gateway's own key guards its routes; no gRPC worker is handed it.
    config.api_key = Some("gateway-key".to_string());
    ConfigValidator::validate(&config).expect("a gRPC gateway with a key starts");
    assert_eq!(config.worker_key_for("grpc://worker:50051"), None);
}

/// The gateway's own key guards its routes. A `grpcs://` worker is handed
/// none, as a `grpc://` one is: the worker channel sends no key under TLS
/// either, and a keyed gRPC worker is refused.
#[test]
fn test_the_gateways_key_goes_to_no_grpcs_worker() {
    let mut config = RouterConfig::new(
        RoutingMode::Regular {
            worker_urls: vec!["grpcs://worker:50051".to_string()],
        },
        PolicyConfig::Random,
    );
    config.api_key = Some("gateway-key".to_string());
    assert_eq!(config.worker_key_for("grpcs://worker:50051"), None);
    assert_eq!(
        config.worker_key_for("https://worker:50051"),
        Some("gateway-key".to_string())
    );
}

/// A gRPC worker over TLS passes the start-up validation of a
/// configuration that holds every part of its dial, and of no other.
#[test]
fn test_validate_grpcs_worker_url_is_taken_with_every_part_of_the_dial() {
    let dial = WorkerTlsSourcePaths {
        client_cert_path: Some("client.pem".to_string()),
        client_key_path: Some("client-key.pem".to_string()),
        ca_certs: vec![WorkerTlsCaSource::new("ca.pem", b"ca")],
        peer_rules: PeerRules {
            names: vec!["spiffe://example/engine/{model}".to_string()],
            ..PeerRules::default()
        },
    };
    let with = |dial: Option<WorkerTlsSourcePaths>| {
        let mut config = RouterConfig::new(
            RoutingMode::PrefillDecode {
                prefill_urls: vec![("grpcs://prefill:50051".to_string(), None)],
                decode_urls: vec!["grpcs://decode:50051".to_string()],
                prefill_policy: None,
                decode_policy: None,
            },
            PolicyConfig::Random,
        );
        config.connection_mode = ConnectionMode::Grpc;
        config.model_path = Some("meta-llama/Llama-3-8B".to_string());
        config.worker_tls_source_paths = dial.map(Box::new);
        ConfigValidator::validate(&config)
    };
    with(Some(dial.clone())).expect("grpcs:// workers with their dial");

    let without = [
        None,
        Some(WorkerTlsSourcePaths {
            client_cert_path: None,
            ..dial.clone()
        }),
        Some(WorkerTlsSourcePaths {
            client_key_path: None,
            ..dial.clone()
        }),
        Some(WorkerTlsSourcePaths {
            ca_certs: Vec::new(),
            ..dial.clone()
        }),
        Some(WorkerTlsSourcePaths {
            peer_rules: PeerRules::default(),
            ..dial
        }),
    ];
    for part_missing in without {
        let text = with(part_missing.clone())
            .expect_err("grpcs:// workers without their dial")
            .to_string();
        assert!(
            text.contains("grpcs:// workers are dialled under TLS"),
            "{part_missing:?}: {text}"
        );
    }
}

/// A configuration with the switch on and the peer rules at both of the
/// gateway's ends: its HTTPS listener's, and its workers'.
fn under_the_peer_tls_switch() -> RouterConfig {
    let mut config = RouterConfig::new(
        RoutingMode::Regular {
            worker_urls: vec!["grpcs://worker:50051".to_string()],
        },
        PolicyConfig::Random,
    );
    config.connection_mode = ConnectionMode::Grpc;
    config.model_path = Some("meta-llama/Llama-3-8B".to_string());
    config.require_peer_tls = true;
    config.worker_tls_source_paths = Some(Box::new(WorkerTlsSourcePaths {
        client_cert_path: Some("client.pem".to_string()),
        client_key_path: Some("client-key.pem".to_string()),
        ca_certs: vec![WorkerTlsCaSource::new("ca.pem", b"ca")],
        peer_rules: PeerRules {
            names: vec!["spiffe://example/engine/{model}".to_string()],
            ..PeerRules::default()
        },
    }));
    // As a start holds them: each file by its path and by what it read.
    config.server_cert = Some(b"certificate".to_vec());
    config.server_cert_path = Some("server.pem".into());
    config.server_key = Some(b"key".to_vec());
    config.server_key_path = Some("server-key.pem".to_string());
    config.server_client_tls = Some(Box::new(ServerClientTlsConfig {
        ca_paths: vec!["client-ca.pem".to_string()],
        ca_certs: vec![b"ca".to_vec()],
        auth_mode: None,
    }));
    config.server_peer_rules = Some(Box::new(PeerRules {
        names: vec!["spiffe://example/gateway".to_string()],
        ..PeerRules::default()
    }));
    config
}

/// The listener's peer rules stand on files: its certificate, its key and
/// the client CA certificates by their paths, and a name. Rules set beside
/// less are refused, with the switch on or off: the listener would
/// otherwise run under its other TLS settings, with no name and no serial
/// checked. A configuration holds the three as loaded bytes with no path
/// when a host hands them over itself.
#[test]
fn listener_peer_rules_without_the_files_they_stand_on_are_refused() {
    let complete = || {
        let mut config = under_the_peer_tls_switch();
        config.require_peer_tls = false;
        config
    };
    ConfigValidator::validate_server_tls(&complete()).expect("rules with their files");

    type Change = fn(&mut RouterConfig);
    let lacking: [(&str, Change); 4] = [
        ("no path of the certificate", |config| {
            config.server_cert_path = None;
        }),
        ("no path of the key", |config| config.server_key_path = None),
        ("no path of a client CA certificate", |config| {
            if let Some(client_tls) = config.server_client_tls.as_deref_mut() {
                client_tls.ca_paths.clear();
            }
        }),
        ("no name", |config| {
            if let Some(rules) = config.server_peer_rules.as_deref_mut() {
                rules.names.clear();
            }
        }),
    ];
    for (case, change) in lacking {
        let mut config = complete();
        change(&mut config);
        let text = ConfigValidator::validate_server_tls(&config)
            .expect_err(case)
            .to_string();
        assert!(
            text.contains("the peer rules of the HTTPS listener's clients need"),
            "{case}: {text}"
        );

        // Without rules the same listener is an ordinary one.
        config.server_peer_rules = None;
        ConfigValidator::validate_server_tls(&config).expect(case);
    }
}

/// The switch's check of `config` in a process whose environment holds
/// `variables` and no other.
fn peer_tls_switch_check(config: &RouterConfig, variables: &[(&str, &str)]) -> ConfigResult<()> {
    ConfigValidator::validate_peer_tls_switch(config, &|name| {
        variables
            .iter()
            .find(|(variable, _)| *variable == name)
            .map(|(_, value)| (*value).to_string())
    })
}

/// With the switch on, a configuration passes only with the peer rules at
/// both ends, and the refusal names the flags of the end that lacks them.
/// With the switch off, the same configurations all pass.
#[test]
fn with_the_switch_on_a_configuration_needs_the_tls_settings_of_both_ends() {
    peer_tls_switch_check(&under_the_peer_tls_switch(), &[]).expect("both ends under the rules");

    type Change = fn(&mut RouterConfig);
    let lacking: [(&str, Change, &str); 7] = [
        (
            "no dial of the workers",
            |config| config.worker_tls_source_paths = None,
            "--worker-peer-names",
        ),
        (
            "no names of the workers",
            |config| {
                if let Some(dial) = config.worker_tls_source_paths.as_deref_mut() {
                    dial.peer_rules.names.clear();
                }
            },
            "--worker-peer-names",
        ),
        (
            "no client key",
            |config| {
                if let Some(dial) = config.worker_tls_source_paths.as_deref_mut() {
                    dial.client_key_path = None;
                }
            },
            "--client-key-path",
        ),
        (
            "no rules of the listener",
            |config| config.server_peer_rules = None,
            "--tls-client-peer-names",
        ),
        (
            "no client CA of the listener",
            |config| config.server_client_tls = None,
            "--tls-client-ca-paths",
        ),
        (
            "no certificate of the listener",
            |config| config.server_cert_path = None,
            "--tls-cert-path",
        ),
        (
            "no key of the listener",
            |config| config.server_key_path = None,
            "--tls-key-path",
        ),
    ];
    for (case, change, flag) in lacking {
        let mut config = under_the_peer_tls_switch();
        change(&mut config);
        let text = peer_tls_switch_check(&config, &[])
            .expect_err(case)
            .to_string();
        assert!(text.contains("--require-peer-tls"), "{case}: {text}");
        assert!(text.contains(flag), "{case}: {text}");

        config.require_peer_tls = false;
        peer_tls_switch_check(&config, &[]).expect(case);
    }
}

/// With the switch on, each feature that carries request text outside the
/// connections under the peer rules is refused by name, whether a flag or
/// an environment variable sets it. With the switch off, none is.
#[test]
fn with_the_switch_on_each_listed_feature_is_refused() {
    type Change = fn(&mut RouterConfig);
    let nothing: Change = |_| {};
    let by_a_flag: [(Change, &str); 12] = [
        (
            |config| {
                config.mode = RoutingMode::OpenAI {
                    worker_urls: vec!["https://api.example.com".to_string()],
                };
            },
            "an external provider",
        ),
        (
            |config| {
                config.mode = RoutingMode::Anthropic {
                    worker_urls: vec!["https://api.example.com".to_string()],
                };
            },
            "an external provider",
        ),
        (
            |config| {
                config.mode = RoutingMode::Gemini {
                    worker_urls: vec!["https://api.example.com".to_string()],
                };
            },
            "an external provider",
        ),
        (
            |config| {
                config.mcp_config = Some(
                    serde_json::from_value(serde_json::json!({
                        "servers": [
                            {"name": "tools", "protocol": "sse", "url": "http://tools.example/sse"}
                        ]
                    }))
                    .expect("an MCP configuration"),
                );
            },
            "MCP servers (--mcp-config-path)",
        ),
        (
            |config| config.history_backend = HistoryBackend::Postgres,
            "a history backend other than memory or none (--history-backend)",
        ),
        (
            |config| config.history_backend = HistoryBackend::Redis,
            "a history backend other than memory or none (--history-backend)",
        ),
        (
            |config| config.multimodal_tensor_transport = Some(TransportMode::Shm),
            "a media transport other than inline (--multimodal-tensor-transport)",
        ),
        (
            |config| config.multimodal_tensor_transport = Some(TransportMode::Rdma),
            "a media transport other than inline (--multimodal-tensor-transport)",
        ),
        (
            |config| config.mm_pixel_rdma = true,
            "the RDMA lane (--mm-pixel-rdma)",
        ),
        (
            |config| config.rdma_listen_ip = Some("10.0.0.1".to_string()),
            "the RDMA lane (--rdma-listen-ip)",
        ),
        (
            |config| config.grand_central_address = Some("controller:7443".to_string()),
            "a controller's worker list (--grand-central-address)",
        ),
        (
            |config| config.rl.enabled = true,
            "the RL proxy (--enable-rl)",
        ),
    ];
    #[cfg(feature = "gateway-api")]
    let by_a_flag = {
        let gateway_api: (Change, &str) = (
            |config| config.gateway_api.enabled = true,
            "the Gateway API listeners (--gateway-api)",
        );
        by_a_flag.into_iter().chain([gateway_api])
    };
    let by_a_variable = [
        (
            ("SMG_MM_TENSOR_TRANSPORT", "shm"),
            "a media transport other than inline (SMG_MM_TENSOR_TRANSPORT)",
        ),
        (
            ("SMG_MM_TENSOR_TRANSPORT", " Auto "),
            "a media transport other than inline (SMG_MM_TENSOR_TRANSPORT)",
        ),
        (
            ("SMG_TOKENSPEED_MM_TENSOR_TRANSPORT", "rdma"),
            "a media transport other than inline (SMG_MM_TENSOR_TRANSPORT)",
        ),
        (
            ("SMG_MM_PIXEL_RDMA", "1"),
            "the RDMA lane (SMG_MM_PIXEL_RDMA)",
        ),
        (
            ("SMG_RDMA_LISTEN_IP", "10.0.0.1"),
            "the RDMA lane (SMG_RDMA_LISTEN_IP)",
        ),
        (
            ("SMG_CACHE_TRACE_HEADER", "1"),
            "the cache-trace response header (SMG_CACHE_TRACE_HEADER)",
        ),
    ];
    let cases = by_a_flag
        .into_iter()
        .map(|(change, feature)| (change, None, feature))
        .chain(
            by_a_variable
                .into_iter()
                .map(|(variable, feature)| (nothing, Some(variable), feature)),
        );
    for (change, variable, feature) in cases {
        let mut config = under_the_peer_tls_switch();
        change(&mut config);
        let variables: Vec<(&str, &str)> = variable.into_iter().collect();
        let text = peer_tls_switch_check(&config, &variables)
            .expect_err(feature)
            .to_string();
        assert!(
            text.contains(&format!(
                "--require-peer-tls: the gateway cannot start with {feature}"
            )),
            "{feature}: {text}"
        );

        config.require_peer_tls = false;
        peer_tls_switch_check(&config, &variables).expect(feature);
    }

    // What leaves each of them as it is by default passes with the switch on.
    let mut config = under_the_peer_tls_switch();
    config.multimodal_tensor_transport = Some(TransportMode::Inline);
    config.history_backend = HistoryBackend::None;
    config.mcp_config = Some(smg_mcp::McpConfig::default());
    peer_tls_switch_check(
        &config,
        &[
            ("SMG_MM_TENSOR_TRANSPORT", "inline"),
            ("SMG_MM_PIXEL_RDMA", "0"),
            ("SMG_RDMA_LISTEN_IP", "  "),
            ("SMG_CACHE_TRACE_HEADER", "0"),
        ],
    )
    .expect("the defaults, written out");
}

/// With the switch on, start-up refuses a worker of every scheme but
/// `grpcs://`, in every list of workers a mode holds.
#[test]
fn with_the_switch_on_a_plaintext_worker_is_refused_at_start_up() {
    let config = under_the_peer_tls_switch();
    ConfigValidator::validate_routing_shapes(&config, config.door_settings())
        .expect("a grpcs:// worker");

    for plain in [
        "grpc://worker:50051",
        "http://worker:8000",
        "https://worker:8443",
        "tcp://worker:5555",
        "ipc:///run/engine.sock",
    ] {
        let grpcs = || "grpcs://other:50051".to_string();
        let modes = [
            RoutingMode::Regular {
                worker_urls: vec![grpcs(), plain.to_string()],
            },
            RoutingMode::PrefillDecode {
                prefill_urls: vec![(plain.to_string(), None)],
                decode_urls: vec![grpcs()],
                prefill_policy: None,
                decode_policy: None,
            },
            RoutingMode::PrefillDecode {
                prefill_urls: vec![(grpcs(), None)],
                decode_urls: vec![plain.to_string()],
                prefill_policy: None,
                decode_policy: None,
            },
        ];
        for mode in modes {
            let mut config = under_the_peer_tls_switch();
            config.mode = mode;
            let text = ConfigValidator::validate_routing_shapes(&config, config.door_settings())
                .expect_err(plain)
                .to_string();
            assert!(
                text.contains("it takes grpcs:// workers and no other"),
                "{plain}: {text}"
            );

            config.require_peer_tls = false;
            let off = ConfigValidator::validate_routing_shapes(&config, config.door_settings());
            assert!(
                off.as_ref()
                    .map_or_else(|error| !error.to_string().contains("no other"), |()| true),
                "{plain}: {off:?}"
            );
        }
    }
}

/// A gRPC worker over TLS is refused at start-up, by name and with the
/// reason, rather than at its first call.
#[test]
fn test_validate_grpcs_worker_url_is_refused() {
    let mut config = RouterConfig::new(
        RoutingMode::Regular {
            worker_urls: vec!["grpcs://worker:50051".to_string()],
        },
        PolicyConfig::Random,
    );

    config.connection_mode = ConnectionMode::Grpc;
    config.model_path = Some("meta-llama/Llama-3-8B".to_string());

    let error = ConfigValidator::validate(&config).expect_err("grpcs:// is refused");
    let text = error.to_string();
    assert!(
        text.contains("grpcs:// workers are dialled under TLS"),
        "{text}"
    );
    assert!(text.contains("--worker-peer-names"), "{text}");
}

#[test]
fn test_validate_grpc_with_tokenizer_path() {
    let mut config = RouterConfig::new(
        RoutingMode::Regular {
            worker_urls: vec!["grpc://worker:50051".to_string()],
        },
        PolicyConfig::Random,
    );

    config.connection_mode = ConnectionMode::Grpc;
    let dir = tempfile::tempdir().unwrap();
    let tokenizer = dir.path().join("tokenizer.json");
    std::fs::write(&tokenizer, "{}").unwrap();
    config.tokenizer_path = Some(tokenizer.to_string_lossy().into_owned());

    let result = ConfigValidator::validate(&config);
    assert!(result.is_ok());
}

/// A directory with the one file the tokenizer loader looks for first.
fn tokenizer_dir(dir: &tempfile::TempDir) -> String {
    let tok = dir.path().join("tok");
    std::fs::create_dir(&tok).unwrap();
    std::fs::write(tok.join("tokenizer.json"), "{}").unwrap();
    tok.to_str().unwrap().to_string()
}

/// The `(value, reason)` of the `expected_field` error a configuration
/// is refused with.
fn refused_source(config: &RouterConfig, expected_field: &str) -> (String, String) {
    match ConfigValidator::validate(config) {
        Err(ConfigError::InvalidValue {
            field,
            value,
            reason,
        }) if field == expected_field => (value, reason),
        other => panic!("expected a {expected_field} error, got {other:?}"),
    }
}

/// The validator's directory rule is the loader's: a directory holding
/// `tekken.json` alone is a tokenizer source, and the exact name is the
/// rule (the loader's directory arm reads that file; another name is a
/// single-file source, not a directory layout).
#[test]
fn a_directory_holding_a_tekken_file_alone_is_a_tokenizer_source() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("tekken.json"), "{}").unwrap();
    assert!(local_tokenizer_source_error(dir.path()).is_ok());
    let config = RouterConfig {
        tokenizer_path: Some(dir.path().to_str().unwrap().to_string()),
        ..Default::default()
    };
    assert!(ConfigValidator::validate(&config).is_ok());
    let other = tempfile::tempdir().unwrap();
    std::fs::write(other.path().join("tekken_v3.json"), "{}").unwrap();
    let (_, reason) = refused_source(
        &RouterConfig {
            tokenizer_path: Some(other.path().to_str().unwrap().to_string()),
            ..Default::default()
        },
        "tokenizer_path",
    );
    assert!(reason.contains("contains no tokenizer file"), "{reason}");
}

#[test]
fn a_tokenizer_or_model_path_that_cannot_be_read_is_a_configuration_error() {
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("missing");
    let empty_dir = dir.path().join("empty-dir");
    std::fs::create_dir(&empty_dir).unwrap();
    let empty_file = dir.path().join("empty.json");
    std::fs::write(&empty_file, "").unwrap();
    let cases = [
        (missing.to_str().unwrap(), "does not exist"),
        (empty_dir.to_str().unwrap(), "contains no tokenizer file"),
        (empty_file.to_str().unwrap(), "is empty"),
    ];
    for (path, expected) in cases {
        let as_tokenizer = RouterConfig {
            tokenizer_path: Some(path.to_string()),
            ..Default::default()
        };
        let as_model = RouterConfig {
            model_path: Some(path.to_string()),
            ..Default::default()
        };
        for (field, config) in [("tokenizer_path", as_tokenizer), ("model_path", as_model)] {
            let (value, reason) = refused_source(&config, field);
            assert_eq!(value, path);
            assert!(reason.contains(expected), "{field} {path}: {reason}");
        }
    }
}

#[cfg(unix)]
#[test]
fn an_unreadable_tokenizer_path_is_a_configuration_error() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let unreadable = dir.path().join("unreadable.json");
    std::fs::write(&unreadable, "{}").unwrap();
    std::fs::set_permissions(&unreadable, std::fs::Permissions::from_mode(0o000)).unwrap();
    // A privileged process reads regardless of the mode: nothing to test.
    let privileged = std::fs::File::open(&unreadable).is_ok();
    let config = RouterConfig {
        tokenizer_path: Some(unreadable.to_str().unwrap().to_string()),
        ..Default::default()
    };
    let verdict = ConfigValidator::validate(&config);
    std::fs::set_permissions(&unreadable, std::fs::Permissions::from_mode(0o600)).unwrap();
    if privileged {
        return;
    }
    match verdict {
        Err(ConfigError::InvalidValue { field, reason, .. }) if field == "tokenizer_path" => {
            assert!(reason.contains("cannot be read"), "{reason}");
        }
        other => panic!("expected a tokenizer_path error, got {other:?}"),
    }
}

/// Only the source the gateway loads is checked: a `model_path` beside an
/// explicit tokenizer path is never read as a tokenizer source.
#[test]
fn a_model_path_beside_an_explicit_tokenizer_path_is_not_checked() {
    let dir = tempfile::tempdir().unwrap();
    let tok = tokenizer_dir(&dir);
    let config = RouterConfig {
        tokenizer_path: Some(tok),
        model_path: Some(format!("{}/missing", dir.path().to_str().unwrap())),
        ..Default::default()
    };
    assert!(ConfigValidator::validate(&config).is_ok());
}

/// A source that does not exist on this host is left to the worker
/// fallback wherever a gRPC worker can still register: gRPC start-up
/// URLs, IGW mode, a discovery provider; it is refused where none can
/// (http URLs only, no IGW, no discovery), and one that exists and cannot
/// serve is refused everywhere.
#[test]
fn a_missing_source_is_left_to_the_worker_fallback_where_a_grpc_worker_may_register() {
    let dir = tempfile::tempdir().unwrap();
    let missing = format!("{}/models/on-the-worker", dir.path().to_str().unwrap());
    let regular = |urls: &[&str]| RoutingMode::Regular {
        worker_urls: urls.iter().map(|u| u.to_string()).collect(),
    };
    let with = |mode: RoutingMode, igw: bool, discovery: Option<DiscoveryConfig>| RouterConfig {
        mode,
        enable_igw: igw,
        discovery,
        model_path: Some(missing.clone()),
        ..Default::default()
    };
    let discovery = DiscoveryConfig::File(FileDiscoveryConfig {
        path: dir.path().join("workers.json"),
        check_interval_secs: 5,
    });
    for (name, config) in [
        ("igw", with(regular(&[]), true, None)),
        ("discovery", with(regular(&[]), false, Some(discovery))),
        (
            "a grpc url alone",
            with(regular(&["grpc://b:50051"]), false, None),
        ),
        (
            "a grpc url beside an http one",
            with(regular(&["http://a:8000", "grpc://b:50051"]), false, None),
        ),
    ] {
        assert!(ConfigValidator::validate(&config).is_ok(), "{name}");
    }
    for (name, config) in [
        (
            "explicit http urls only",
            with(regular(&["http://a:8000", "https://b:8443"]), false, None),
        ),
        (
            "no urls, no igw, no discovery",
            with(regular(&[]), false, None),
        ),
    ] {
        let (value, reason) = refused_source(&config, "model_path");
        assert_eq!(value, missing, "{name}");
        assert!(reason.contains("does not exist"), "{name}: {reason}");
    }
}

#[test]
fn a_missing_source_is_left_to_the_worker_fallback_in_grpc_mode() {
    let dir = tempfile::tempdir().unwrap();
    let missing = format!("{}/models/on-the-worker", dir.path().to_str().unwrap());
    let empty_dir = dir.path().join("empty-dir");
    std::fs::create_dir(&empty_dir).unwrap();
    let grpc = |model_path: &str| {
        let mut config = RouterConfig::new(
            RoutingMode::Regular {
                worker_urls: vec!["grpc://worker:50051".to_string()],
            },
            PolicyConfig::Random,
        );
        config.connection_mode = ConnectionMode::Grpc;
        config.model_path = Some(model_path.to_string());
        config
    };
    assert!(ConfigValidator::validate(&grpc(&missing)).is_ok());
    let (value, reason) = refused_source(&grpc(empty_dir.to_str().unwrap()), "model_path");
    assert_eq!(value, empty_dir.to_str().unwrap());
    assert!(reason.contains("contains no tokenizer file"), "{reason}");
    let http = RouterConfig {
        model_path: Some(missing.clone()),
        ..Default::default()
    };
    let (value, reason) = refused_source(&http, "model_path");
    assert_eq!(value, missing);
    assert!(reason.contains("does not exist"), "{reason}");
}

/// The directory rule is the loader's: `vocab.json` counts with
/// `merges.txt` beside it, not alone.
#[test]
fn a_directory_with_vocab_json_alone_is_not_a_tokenizer_source() {
    let dir = tempfile::tempdir().unwrap();
    let bpe = dir.path().join("bpe");
    std::fs::create_dir(&bpe).unwrap();
    std::fs::write(bpe.join("vocab.json"), "{}").unwrap();
    let config = RouterConfig {
        tokenizer_path: Some(bpe.to_str().unwrap().to_string()),
        ..Default::default()
    };
    let (_, reason) = refused_source(&config, "tokenizer_path");
    assert!(reason.contains("vocab.json with merges.txt"), "{reason}");
    std::fs::write(bpe.join("merges.txt"), "#version: 0.2\n").unwrap();
    assert!(ConfigValidator::validate(&config).is_ok());
}

#[test]
fn a_hub_id_or_a_present_local_tokenizer_is_accepted() {
    let dir = tempfile::tempdir().unwrap();
    let tok = tokenizer_dir(&dir);
    let sources = [
        tok.clone(),
        format!("{tok}/tokenizer.json"),
        "some-org/some-model".to_string(),
    ];
    for source in sources {
        let config = RouterConfig {
            tokenizer_path: Some(source.clone()),
            ..Default::default()
        };
        assert!(ConfigValidator::validate(&config).is_ok(), "{source}");
        let config = RouterConfig {
            model_path: Some(source.clone()),
            ..Default::default()
        };
        assert!(ConfigValidator::validate(&config).is_ok(), "{source}");
    }
    // With autoload disabled the paths are never read, so not checked.
    let config = RouterConfig {
        tokenizer_path: Some(format!("{}/missing", dir.path().to_str().unwrap())),
        disable_tokenizer_autoload: true,
        ..Default::default()
    };
    assert!(ConfigValidator::validate(&config).is_ok());
}

#[test]
fn a_chat_template_that_cannot_be_used_is_a_configuration_error() {
    let dir = tempfile::tempdir().unwrap();
    let tok = tokenizer_dir(&dir);
    let missing = dir.path().join("missing.jinja");
    let blank = dir.path().join("blank.jinja");
    std::fs::write(&blank, " \n").unwrap();
    let template = dir.path().join("template.jinja");
    std::fs::write(&template, "{{ messages }}").unwrap();
    let with_template = |path: &str| RouterConfig {
        tokenizer_path: Some(tok.clone()),
        chat_template: Some(path.to_string()),
        ..Default::default()
    };
    let cases = [
        (missing.to_str().unwrap(), "does not exist"),
        (blank.to_str().unwrap(), "is empty"),
        (dir.path().to_str().unwrap(), "is a directory"),
    ];
    for (path, expected) in cases {
        let (value, reason) = refused_source(&with_template(path), "chat_template");
        assert_eq!(value, path);
        assert!(reason.contains(expected), "{path}: {reason}");
    }
    assert!(ConfigValidator::validate(&with_template(template.to_str().unwrap())).is_ok());
}

#[test]
fn test_reject_duplicate_storage_context_keys() {
    let mut config = RouterConfig::new(
        RoutingMode::Regular {
            worker_urls: vec!["http://worker1:8000".to_string()],
        },
        PolicyConfig::Random,
    );

    config.storage_context_headers = std::collections::HashMap::from([
        ("x-tenant-id".to_string(), "tenant_id".to_string()),
        ("x-org-id".to_string(), "tenant_id".to_string()),
    ]);

    let result = ConfigValidator::validate(&config);
    assert!(result.is_err());
}

#[test]
fn test_reject_empty_storage_context_key() {
    let mut config = RouterConfig::new(
        RoutingMode::Regular {
            worker_urls: vec!["http://worker1:8000".to_string()],
        },
        PolicyConfig::Random,
    );

    config.storage_context_headers =
        std::collections::HashMap::from([("x-tenant-id".to_string(), " ".to_string())]);

    let result = ConfigValidator::validate(&config);
    assert!(result.is_err());
}

#[test]
fn test_reject_empty_storage_context_header_name() {
    let mut config = RouterConfig::new(
        RoutingMode::Regular {
            worker_urls: vec!["http://worker1:8000".to_string()],
        },
        PolicyConfig::Random,
    );

    config.storage_context_headers =
        std::collections::HashMap::from([(" ".to_string(), "tenant_id".to_string())]);

    let result = ConfigValidator::validate(&config);
    assert!(result.is_err());
}

/// Two listeners on one port are refused naming both flags; distinct
/// ports pass.
#[test]
fn equal_listener_ports_are_rejected() {
    let listeners = |port: u16, metrics_port: u16, probe_port: Option<u16>| RouterConfig {
        port,
        metrics: Some(MetricsConfig {
            port: metrics_port,
            host: "127.0.0.1".to_string(),
        }),
        health_check_port: probe_port,
        ..Default::default()
    };
    let refused = |config: &RouterConfig| match ConfigValidator::validate(config) {
        Err(ConfigError::InvalidValue {
            field,
            value,
            reason,
        }) => (field, value, reason),
        other => panic!("expected an InvalidValue, got {other:?}"),
    };

    let (field, value, reason) = refused(&listeners(30001, 30001, None));
    assert_eq!((field.as_str(), value.as_str()), ("metrics.port", "30001"));
    assert!(
        reason.contains("--prometheus-port") && reason.contains("--port"),
        "{reason}"
    );

    let (field, _, reason) = refused(&listeners(30001, 30002, Some(30001)));
    assert_eq!(field, "health_check_port");
    assert!(
        reason.contains("--health-check-port") && reason.contains("--port"),
        "{reason}"
    );

    let (field, _, reason) = refused(&listeners(30001, 30002, Some(30002)));
    assert_eq!(field, "health_check_port");
    assert!(
        reason.contains("--health-check-port") && reason.contains("--prometheus-port"),
        "{reason}"
    );

    assert!(ConfigValidator::validate(&listeners(30001, 30002, Some(30003))).is_ok());
}

/// The mesh listener cannot share a port with the HTTP, metrics or probe
/// listener: refused under the mesh port's field, naming both flags. The
/// check runs in `server::startup`, so it holds for every way the server
/// configuration is built.
#[test]
fn mesh_port_equal_to_another_listener_is_rejected() {
    for (flag, taken) in [
        ("--port", 30001),
        ("--prometheus-port", 30002),
        ("--health-check-port", 30003),
        ("--admin-port", 30004),
    ] {
        match validate_mesh_listener_port(taken, 30001, Some(30002), Some(30003), Some(30004)) {
            Err(ConfigError::InvalidValue {
                field,
                value,
                reason,
            }) => {
                assert_eq!(field, "mesh_port");
                assert_eq!(value, taken.to_string());
                assert!(
                    reason.contains("--mesh-port") && reason.contains(flag),
                    "{reason}"
                );
            }
            other => panic!("--mesh-port equal to {flag} must be rejected, got {other:?}"),
        }
    }
    assert!(
        validate_mesh_listener_port(30005, 30001, Some(30002), Some(30003), Some(30004)).is_ok()
    );
    assert!(validate_mesh_listener_port(30002, 30001, None, None, None).is_ok());
}

/// The admin listener's settings: a port of 0 is refused (an ephemeral
/// port is no stable control-plane address), a host without a port names
/// a listener that does not exist, the host must be a bind host, and the
/// port must differ from the other listeners'; a port alone, or with a
/// bind host, passes.
#[test]
fn admin_listener_settings_are_validated() {
    let config = |admin_port: Option<u16>, admin_host: Option<&str>| RouterConfig {
        port: 30001,
        metrics: Some(MetricsConfig {
            port: 30002,
            host: "127.0.0.1".to_string(),
        }),
        health_check_port: Some(30003),
        admin_port,
        admin_host: admin_host.map(str::to_string),
        mode: RoutingMode::Regular {
            worker_urls: vec!["http://worker:8000".to_string()],
        },
        ..Default::default()
    };
    let refused = |config: &RouterConfig| match ConfigValidator::validate(config) {
        Err(ConfigError::InvalidValue { field, reason, .. }) => (field, reason),
        other => panic!("expected an InvalidValue, got {other:?}"),
    };
    for (admin_port, admin_host) in [
        (None, None),
        (Some(30004), None),
        (Some(30004), Some("[::1]")),
    ] {
        ConfigValidator::validate(&config(admin_port, admin_host))
            .unwrap_or_else(|e| panic!("{admin_port:?} {admin_host:?}: {e}"));
    }

    let (field, _) = refused(&config(Some(0), None));
    assert_eq!(field, "admin_port");
    let (field, reason) = refused(&config(None, Some("127.0.0.1")));
    assert_eq!(field, "admin_host");
    assert!(reason.contains("--admin-port"), "{reason}");
    let (field, _) = refused(&config(Some(30004), Some("localhost")));
    assert_eq!(field, "admin_host");
    for (taken, flag) in [
        (30001, "--port"),
        (30002, "--prometheus-port"),
        (30003, "--health-check-port"),
    ] {
        let (field, reason) = refused(&config(Some(taken), None));
        assert_eq!(field, "admin_port");
        assert!(
            reason.contains("--admin-port") && reason.contains(flag),
            "{reason}"
        );
    }
}

/// A connection limit above the runtime's permit maximum is refused by
/// name; no bound (0) and ordinary counts pass.
#[test]
fn a_connection_limit_above_the_permit_maximum_is_rejected() {
    let config = |max_connections: usize| RouterConfig {
        max_connections,
        mode: RoutingMode::Regular {
            worker_urls: vec!["http://worker:8000".to_string()],
        },
        ..Default::default()
    };
    for accepted in [0, 1, 4096, Semaphore::MAX_PERMITS] {
        ConfigValidator::validate(&config(accepted))
            .unwrap_or_else(|e| panic!("max_connections {accepted}: {e}"));
    }
    match ConfigValidator::validate(&config(Semaphore::MAX_PERMITS + 1)) {
        Err(ConfigError::InvalidValue {
            field,
            value,
            reason,
        }) => {
            assert_eq!(field, "max_connections");
            assert_eq!(value, (Semaphore::MAX_PERMITS + 1).to_string());
            assert!(reason.contains("0 = no bound"), "{reason}");
        }
        other => panic!("expected an invalid max_connections, got {other:?}"),
    }
}

/// The admin listener's bound has the same ceiling, refused by its own
/// name; no bound (0) and ordinary counts pass.
#[test]
fn an_admin_connection_limit_above_the_permit_maximum_is_rejected() {
    let config = |admin_max_connections: usize| RouterConfig {
        admin_max_connections,
        admin_port: Some(30004),
        mode: RoutingMode::Regular {
            worker_urls: vec!["http://worker:8000".to_string()],
        },
        ..Default::default()
    };
    for accepted in [0, 1, 4096, Semaphore::MAX_PERMITS] {
        ConfigValidator::validate(&config(accepted))
            .unwrap_or_else(|e| panic!("admin_max_connections {accepted}: {e}"));
    }
    match ConfigValidator::validate(&config(Semaphore::MAX_PERMITS + 1)) {
        Err(ConfigError::InvalidValue {
            field,
            value,
            reason,
        }) => {
            assert_eq!(field, "admin_max_connections");
            assert_eq!(value, (Semaphore::MAX_PERMITS + 1).to_string());
            assert!(reason.contains("0 = no bound"), "{reason}");
        }
        other => panic!("expected an invalid admin_max_connections, got {other:?}"),
    }
}

/// The bound is the admin listener's own: without `admin_port` there is
/// no listener to bound, so a bound without the port is refused by name
/// (as a host without the port is); with the port, or without a bound,
/// the settings pass.
#[test]
fn an_admin_connection_bound_without_an_admin_port_is_rejected() {
    let config = |admin_max_connections: usize, admin_port: Option<u16>| RouterConfig {
        admin_max_connections,
        admin_port,
        mode: RoutingMode::Regular {
            worker_urls: vec!["http://worker:8000".to_string()],
        },
        ..Default::default()
    };
    for (bound, port) in [(0, None), (16, Some(30004))] {
        ConfigValidator::validate(&config(bound, port))
            .unwrap_or_else(|e| panic!("bound {bound} with port {port:?}: {e}"));
    }
    match ConfigValidator::validate(&config(16, None)) {
        Err(ConfigError::InvalidValue {
            field,
            value,
            reason,
        }) => {
            assert_eq!(field, "admin_max_connections");
            assert_eq!(value, "16");
            assert!(reason.contains("--admin-port"), "{reason}");
        }
        other => panic!("expected an invalid admin_max_connections, got {other:?}"),
    }
}

#[test]
fn test_reject_health_check_port_zero() {
    let mut config = RouterConfig::new(
        RoutingMode::Regular {
            worker_urls: vec!["http://worker1:8000".to_string()],
        },
        PolicyConfig::Random,
    );

    // 0 = OS-ephemeral; breaks the stable-probe-port contract.
    config.health_check_port = Some(0);
    assert!(matches!(
        ConfigValidator::validate(&config),
        Err(ConfigError::InvalidValue { ref field, .. }) if field == "health_check_port"
    ));

    // A real port and the unset (None) default both validate.
    config.health_check_port = Some(8081);
    assert!(ConfigValidator::validate(&config).is_ok());
    config.health_check_port = None;
    assert!(ConfigValidator::validate(&config).is_ok());
}

/// Every health-check knob at 0 is refused naming the field; the smallest
/// values pass; a zero interval is refused with probing disabled too.
#[test]
fn zero_health_check_knobs_are_rejected() {
    let zeroed = [
        (
            "health_check.check_interval_secs",
            HealthCheckConfig {
                check_interval_secs: 0,
                ..Default::default()
            },
        ),
        (
            "health_check.timeout_secs",
            HealthCheckConfig {
                timeout_secs: 0,
                ..Default::default()
            },
        ),
        (
            "health_check.failure_threshold",
            HealthCheckConfig {
                failure_threshold: 0,
                ..Default::default()
            },
        ),
        (
            "health_check.success_threshold",
            HealthCheckConfig {
                success_threshold: 0,
                ..Default::default()
            },
        ),
    ];
    for (name, health_check) in zeroed {
        let config = RouterConfig {
            health_check,
            ..Default::default()
        };
        match ConfigValidator::validate(&config) {
            Err(ConfigError::InvalidValue {
                field,
                value,
                reason,
            }) => {
                assert_eq!(field, name);
                assert_eq!(value, "0");
                assert!(reason.starts_with("Must be >= 1"), "{name}: {reason}");
            }
            other => panic!("{name}: expected an InvalidValue, got {other:?}"),
        }
    }

    let smallest = RouterConfig {
        health_check: HealthCheckConfig {
            check_interval_secs: 1,
            timeout_secs: 1,
            failure_threshold: 1,
            success_threshold: 1,
            ..Default::default()
        },
        ..Default::default()
    };
    assert!(ConfigValidator::validate(&smallest).is_ok());
    assert!(ConfigValidator::validate(&RouterConfig::default()).is_ok());

    let disabled_but_zero = RouterConfig {
        health_check: HealthCheckConfig {
            check_interval_secs: 0,
            disable_health_check: true,
            ..Default::default()
        },
        ..Default::default()
    };
    assert!(
        matches!(
            ConfigValidator::validate(&disabled_but_zero),
            Err(ConfigError::InvalidValue { ref field, .. }) if field == "health_check.check_interval_secs"
        ),
        "the checker's loop sleeps on the interval with probing disabled too"
    );
}

/// The CLI parsers reject these, but TOML/JSON and the Python bindings
/// reach `RouterConfig` without going through clap.
#[test]
fn test_reject_degenerate_worker_overload_thresholds() {
    let mut config = RouterConfig::new(
        RoutingMode::Regular {
            worker_urls: vec!["http://worker1:8000".to_string()],
        },
        PolicyConfig::Random,
    );

    // Unset is the default and always valid.
    assert!(ConfigValidator::validate(&config).is_ok());

    config.worker_overload_waiting_requests = Some(0);
    assert!(matches!(
        ConfigValidator::validate(&config),
        Err(ConfigError::InvalidValue { ref field, .. })
            if field == "worker_overload_waiting_requests"
    ));
    config.worker_overload_waiting_requests = Some(1);
    assert!(ConfigValidator::validate(&config).is_ok());

    for bad in [0.0, -0.1, 1.5, f64::NAN] {
        config.worker_overload_token_usage = Some(bad);
        assert!(
            matches!(
                ConfigValidator::validate(&config),
                Err(ConfigError::InvalidValue { ref field, .. })
                    if field == "worker_overload_token_usage"
            ),
            "{bad} must be rejected"
        );
    }
    config.worker_overload_token_usage = Some(1.0);
    assert!(ConfigValidator::validate(&config).is_ok());
}

#[test]
fn rl_config_defaults_to_disabled_and_validates_when_enabled() {
    let config = RouterConfig::builder()
        .regular_mode(vec![])
        .round_robin_policy()
        .build_unchecked();
    assert!(!config.rl.enabled);
    assert_eq!(config.rl.control_timeout_secs, 600);
    assert_eq!(config.rl.fanout_concurrency, 32);
    assert!(ConfigValidator::validate(&config).is_ok());

    let bad = RouterConfig::builder()
        .regular_mode(vec![])
        .round_robin_policy()
        .rl(smg_rl::RlConfig {
            enabled: true,
            control_timeout_secs: 0,
            fanout_concurrency: 32,
        })
        .build_unchecked();
    let err = ConfigValidator::validate(&bad).unwrap_err().to_string();
    assert!(err.contains("control_timeout_secs"), "{err}");

    let ok = RouterConfig::builder()
        .regular_mode(vec![])
        .round_robin_policy()
        .rl(smg_rl::RlConfig {
            enabled: true,
            ..smg_rl::RlConfig::default()
        })
        .build_unchecked();
    assert!(ConfigValidator::validate(&ok).is_ok());
}

/// The CORS origin rule holds on every construction path, not only in
/// the CLI: a lone `*` is the open policy, `*` next to an origin and a
/// value that is not exactly an origin are refused by name.
#[test]
fn cors_allowed_origins_are_exact_origins_or_a_lone_wildcard_on_every_path() {
    let config = |origins: &[&str]| {
        RouterConfig::builder()
            .regular_mode(vec![])
            .round_robin_policy()
            .cors_allowed_origins(origins.iter().map(|origin| (*origin).to_string()).collect())
            .build_unchecked()
    };
    for accepted in [
        &[][..],
        &["*"][..],
        &["https://app.example"][..],
        &["https://app.example", "http://localhost:3000"][..],
    ] {
        assert!(
            ConfigValidator::validate(&config(accepted)).is_ok(),
            "{accepted:?} is accepted"
        );
    }
    for (refused, named) in [
        (&["*", "https://app.example"][..], "*"),
        (&["https://app.example", "*"][..], "*"),
        (&["https://Example.com"][..], "https://Example.com"),
        (&["example.com"][..], "example.com"),
        (&["https://example.com/"][..], "https://example.com/"),
    ] {
        match ConfigValidator::validate(&config(refused)) {
            Err(ConfigError::InvalidValue { field, value, .. }) => {
                assert_eq!(
                    (field.as_str(), value.as_str()),
                    ("cors_allowed_origins", named)
                );
            }
            other => panic!("{refused:?}: {other:?}"),
        }
    }
    // The launcher's path: the builder's validating `build()`.
    let built = RouterConfig::builder()
        .regular_mode(vec![])
        .round_robin_policy()
        .cors_allowed_origins(vec!["*".to_string(), "https://app.example".to_string()])
        .build();
    assert!(
        matches!(built, Err(ConfigError::InvalidValue { ref field, .. }) if field == "cors_allowed_origins"),
        "{built:?}"
    );
}

#[test]
fn parser_flags_accept_native_tables_and_refuse_unknown_names_at_config_validation() {
    let config = RouterConfig::default();
    for (tool, reasoning, accepted) in [
        (Some("qwen3_tagged"), Some("qwen3"), true),
        (None, Some("hf"), true),
        (Some("hf"), Some("qwen3"), false),
        (Some("qwen_xml"), None, false),
        (None, Some("passthrough"), false),
    ] {
        let config = RouterConfig {
            tool_call_parser: tool.map(str::to_string),
            reasoning_parser: reasoning.map(str::to_string),
            ..config.clone()
        };
        let result = config.validate();
        assert_eq!(
            result.is_ok(),
            accepted,
            "{tool:?} {reasoning:?}: {result:?}"
        );
    }
}
