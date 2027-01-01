//! A controller's address in the configuration (`--grand-central-address`): the refusals of one
//! that could not be followed as it was given, and its way in and out of the serialized form.

use super::*;

const ADDRESS: &str = "controller:30100";
const ROOT: &str = "/etc/smg/controller/ca.crt";

fn under(address: &str) -> RouterConfig {
    RouterConfig {
        grand_central: true,
        grand_central_address: Some(address.to_owned()),
        ..RouterConfig::default()
    }
}

fn listed() -> RoutingMode {
    RoutingMode::Regular {
        worker_urls: vec!["http://worker:8000".to_owned()],
    }
}

fn refusal(config: &RouterConfig) -> String {
    match ConfigValidator::validate_grand_central_address(config) {
        Err(ConfigError::InvalidValue {
            field,
            value,
            reason,
        }) => {
            assert_eq!(field, "grand_central_address");
            assert_eq!(Some(&value), config.grand_central_address.as_ref());
            reason
        }
        other => panic!("the address is refused under its own field: {other:?}"),
    }
}

#[test]
fn a_configuration_with_no_address_meets_none_of_its_refusals() {
    for config in [
        RouterConfig::default(),
        RouterConfig {
            mode: listed(),
            ..RouterConfig::default()
        },
        RouterConfig {
            grand_central: true,
            mode: listed(),
            ..RouterConfig::default()
        },
        RouterConfig {
            discovery: Some(KubernetesDiscoveryConfig::default().into()),
            ..RouterConfig::default()
        },
    ] {
        assert_eq!(config.grand_central_address, None);
        assert_eq!(config.grand_central_ca_cert_path, None);
        ConfigValidator::validate_grand_central_address(&config).expect("nothing to refuse");
    }
    ConfigValidator::validate(&RouterConfig {
        mode: listed(),
        ..RouterConfig::default()
    })
    .expect("a listed worker stands as before");
}

#[test]
fn an_address_needs_grand_central_on() {
    let off = RouterConfig {
        grand_central: false,
        ..under(ADDRESS)
    };
    let reason = refusal(&off);
    assert!(reason.contains("--grand-central on"), "{reason}");
    let whole = ConfigValidator::validate(&off).expect_err("the whole pass refuses it");
    assert!(whole.to_string().contains(&reason), "{whole}");
}

#[test]
fn an_address_under_a_providers_mode_is_refused_by_the_modes_name() {
    let provider = RouterConfig {
        mode: RoutingMode::OpenAI {
            worker_urls: vec![],
        },
        ..under(ADDRESS)
    };
    let reason = refusal(&provider);
    assert!(reason.contains("mode = openai"), "{reason}");
}

#[test]
fn a_root_needs_a_controllers_address() {
    let alone = RouterConfig {
        mode: listed(),
        grand_central_ca_cert_path: Some(ROOT.to_owned()),
        ..RouterConfig::default()
    };
    let reason = match ConfigValidator::validate_grand_central_address(&alone) {
        Err(ConfigError::InvalidValue {
            field,
            value,
            reason,
        }) => {
            assert_eq!(field, "grand_central_ca_cert_path");
            assert_eq!(value, ROOT);
            reason
        }
        other => panic!("the root is refused under its own field: {other:?}"),
    };
    assert!(reason.contains("--grand-central-address"), "{reason}");
    let whole = ConfigValidator::validate(&alone).expect_err("the whole pass refuses it");
    assert!(whole.to_string().contains(&reason), "{whole}");
}

/// On a target that is neither Linux nor macOS the validator refuses a controller's address ahead
/// of what the cases below read, so each of them stands on those two targets.
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod followed_here {
    use super::*;

    #[test]
    fn an_address_is_a_host_and_a_port() {
        for address in [
            "",
            ":30100",
            "controller",
            "controller:0",
            "controller:65536",
            "http://controller:30100",
            "controller:30100/path",
            "user@controller:30100",
            "2001:db8::1:30100",
            "[not-an-ip]:30100",
        ] {
            let reason = refusal(&under(address));
            assert!(reason.contains("host:port"), "{address:?}: {reason}");
        }
        for address in [
            ADDRESS,
            "127.0.0.1:80",
            "[::1]:443",
            "controller:1",
            "controller:65535",
        ] {
            ConfigValidator::validate(&under(address))
                .unwrap_or_else(|refused| panic!("{address:?}: {refused}"));
        }
    }

    #[test]
    fn a_gateway_accepts_a_list_of_controller_addresses() {
        ConfigValidator::validate(&under("one:30100,two:30100")).expect("two replicas");

        let addresses = "[::1]:443,controller:30100,127.0.0.1:30101";
        let config = RouterConfig::builder()
            .grand_central(true)
            .maybe_grand_central_address(Some(addresses))
            .maybe_grand_central_ca_cert_path(Some(ROOT))
            .build()
            .expect("one root for all three replicas");
        let form = serde_json::to_value(config).expect("the configuration serializes");
        assert_eq!(form["grand_central_address"], addresses);
    }

    #[test]
    fn the_gateway_reports_the_first_invalid_entry_in_controller_addresses() {
        for (list, position) in [
            (",controller:30100", 1),
            ("controller:30100,", 2),
            ("one:30100,,two:30100", 2),
            ("one,two:30100", 1),
            ("one:30100,two:0,three:30100", 2),
            ("one:30100,user@two:30100", 2),
            ("one:30100,::1:443", 2),
            ("one:30100,two:30100,three:65536,", 3),
        ] {
            let reason = refusal(&under(list));
            assert!(
                reason.contains(&format!("entry {position}")) && reason.contains("host:port"),
                "{list:?}: {reason}"
            );
        }
    }

    #[test]
    fn an_address_stands_beside_no_worker_url() {
        let reason = refusal(&RouterConfig {
            mode: listed(),
            ..under(ADDRESS)
        });
        assert!(
            reason.contains("the controller supplies the workers")
                && reason.contains("--worker-urls"),
            "{reason}"
        );
    }

    #[test]
    fn an_address_stands_beside_no_discovery_provider() {
        let reason = refusal(&RouterConfig {
            discovery: Some(KubernetesDiscoveryConfig::default().into()),
            ..under(ADDRESS)
        });
        assert!(
            reason.contains("the controller supplies the workers")
                && reason.contains("--discovery-provider"),
            "{reason}"
        );
    }

    #[test]
    fn a_root_under_an_address_is_taken_unread() {
        let rooted = RouterConfig {
            grand_central_ca_cert_path: Some("/no/such/root.pem".to_owned()),
            ..under(ADDRESS)
        };
        ConfigValidator::validate(&rooted).expect("the validator reads no file");
    }

    #[test]
    fn controller_client_cert_and_key_require_each_other_and_ca_under_an_address() {
        let cert = "/etc/smg/controller/client.crt";
        let key = "/etc/smg/controller/client.key";
        for (config, expected_field, expected_flag) in [
            (
                RouterConfig {
                    grand_central_ca_cert_path: Some(ROOT.to_owned()),
                    grand_central_client_cert_path: Some(cert.to_owned()),
                    ..under(ADDRESS)
                },
                "grand_central_client_cert_path",
                "--grand-central-client-key-path",
            ),
            (
                RouterConfig {
                    grand_central_ca_cert_path: Some(ROOT.to_owned()),
                    grand_central_client_key_path: Some(key.to_owned()),
                    ..under(ADDRESS)
                },
                "grand_central_client_key_path",
                "--grand-central-client-cert-path",
            ),
            (
                RouterConfig {
                    grand_central_client_cert_path: Some(cert.to_owned()),
                    grand_central_client_key_path: Some(key.to_owned()),
                    ..under(ADDRESS)
                },
                "grand_central_client_cert_path",
                "--grand-central-ca-cert-path",
            ),
        ] {
            match ConfigValidator::validate_grand_central_address(&config) {
                Err(ConfigError::InvalidValue { field, reason, .. }) => {
                    assert_eq!(field, expected_field);
                    assert!(reason.contains(expected_flag), "{reason}");
                }
                other => panic!("expected invalid_value for {expected_field}, got {other:?}"),
            }
        }

        let full = RouterConfig::builder()
            .grand_central(true)
            .maybe_grand_central_address(Some(ADDRESS))
            .maybe_grand_central_ca_cert_path(Some(ROOT))
            .maybe_grand_central_client_cert_path(Some(cert))
            .maybe_grand_central_client_key_path(Some(key))
            .build()
            .expect("complete mTLS config validates without reading files");
        let form = serde_json::to_value(&full).expect("serializes");
        assert_eq!(form["grand_central_client_cert_path"], cert);
        assert_eq!(form["grand_central_client_key_path"], key);
        let restored: RouterConfig = serde_json::from_value(form).expect("reads back");
        assert_eq!(
            restored.grand_central_client_cert_path.as_deref(),
            Some(cert)
        );
        assert_eq!(restored.grand_central_client_key_path.as_deref(), Some(key));
    }

    #[test]
    fn an_address_stands_beside_no_zmq_configuration() {
        let cases = [
            (
                "connection_mode = zmq",
                RouterConfig {
                    connection_mode: ConnectionMode::Zmq,
                    ..under(ADDRESS)
                },
            ),
            (
                "ipc:// or tcp:// worker URL",
                RouterConfig {
                    connection_mode: ConnectionMode::Zmq,
                    mode: RoutingMode::Regular {
                        worker_urls: vec!["ipc:///tmp/smg-zmq/engine.ipc".to_owned()],
                    },
                    ..under(ADDRESS)
                },
            ),
            (
                "ipc:// or tcp:// worker URL",
                RouterConfig {
                    mode: RoutingMode::Regular {
                        worker_urls: vec!["tcp://127.0.0.1:5555".to_owned()],
                    },
                    ..under(ADDRESS)
                },
            ),
            (
                "ipc:// or tcp:// worker URL",
                RouterConfig {
                    connection_mode: ConnectionMode::Grpc,
                    mode: RoutingMode::Regular {
                        worker_urls: vec![
                            "grpc://worker:50051".to_owned(),
                            "ipc:///tmp/smg-zmq/engine.ipc".to_owned(),
                        ],
                    },
                    ..under(ADDRESS)
                },
            ),
            (
                "ipc:// or tcp:// worker URL",
                RouterConfig {
                    mode: RoutingMode::PrefillDecode {
                        prefill_urls: vec![("ipc:///tmp/smg-zmq/prefill.ipc".to_owned(), None)],
                        decode_urls: vec!["http://decode:8000".to_owned()],
                        prefill_policy: None,
                        decode_policy: None,
                    },
                    ..under(ADDRESS)
                },
            ),
            (
                "ipc:// or tcp:// worker URL",
                RouterConfig {
                    mode: RoutingMode::PrefillDecode {
                        prefill_urls: vec![("http://prefill:8000".to_owned(), None)],
                        decode_urls: vec!["tcp://127.0.0.1:5556".to_owned()],
                        prefill_policy: None,
                        decode_policy: None,
                    },
                    ..under(ADDRESS)
                },
            ),
            (
                "ipc:// or tcp:// worker URL",
                RouterConfig {
                    mode: RoutingMode::EncodePrefillDecode {
                        encode_urls: vec![("ipc:///tmp/smg-zmq/encode.ipc".to_owned(), None)],
                        prefill_urls: vec![],
                        decode_urls: vec![],
                        encode_policy: None,
                        prefill_policy: None,
                        decode_policy: None,
                    },
                    ..under(ADDRESS)
                },
            ),
            (
                "ipc:// or tcp:// worker URL",
                RouterConfig {
                    mode: RoutingMode::EncodePrefillDecode {
                        encode_urls: vec![],
                        prefill_urls: vec![("tcp://127.0.0.1:5557".to_owned(), None)],
                        decode_urls: vec![],
                        encode_policy: None,
                        prefill_policy: None,
                        decode_policy: None,
                    },
                    ..under(ADDRESS)
                },
            ),
            (
                "ipc:// or tcp:// worker URL",
                RouterConfig {
                    mode: RoutingMode::EncodePrefillDecode {
                        encode_urls: vec![],
                        prefill_urls: vec![],
                        decode_urls: vec!["ipc:///tmp/smg-zmq/decode.ipc".to_owned()],
                        encode_policy: None,
                        prefill_policy: None,
                        decode_policy: None,
                    },
                    ..under(ADDRESS)
                },
            ),
            (
                "ipc:// or tcp:// worker URL",
                RouterConfig {
                    enable_igw: true,
                    mode: RoutingMode::OpenAI {
                        worker_urls: vec!["ipc:///tmp/smg-zmq/igw.ipc".to_owned()],
                    },
                    ..under(ADDRESS)
                },
            ),
            (
                "--zmq-engine-count",
                RouterConfig {
                    zmq_engine_count: Some(2),
                    ..under(ADDRESS)
                },
            ),
            (
                "--decode-zmq-engine-count",
                RouterConfig {
                    decode_zmq_engine_count: Some(2),
                    ..under(ADDRESS)
                },
            ),
            (
                "--zmq-startup-timeout-secs",
                RouterConfig {
                    zmq_startup_timeout_secs: 600,
                    ..under(ADDRESS)
                },
            ),
        ];

        for (expected, config) in cases {
            let reason = refusal(&config);
            assert!(
                reason.contains("ZMQ")
                    && reason.contains(expected)
                    && reason.contains("--grand-central-address"),
                "{expected}: {reason}"
            );
            let routing = ConfigValidator::validate_routing(&config)
                .expect_err("routing validation refuses ZMQ under a controller")
                .to_string();
            let whole = ConfigValidator::validate(&config)
                .expect_err("full validation refuses ZMQ under a controller")
                .to_string();
            assert_eq!(whole, routing, "{expected}");
            assert!(whole.contains(&reason), "{expected}: {whole}");
        }

        let http_worker = refusal(&RouterConfig {
            mode: listed(),
            ..under(ADDRESS)
        });
        assert!(!http_worker.contains("ZMQ"), "{http_worker}");
    }

    #[test]
    fn in_process_grand_central_still_accepts_zmq_configuration() {
        let config = RouterConfig {
            grand_central: true,
            connection_mode: ConnectionMode::Zmq,
            mode: RoutingMode::Regular {
                worker_urls: vec!["ipc:///tmp/smg-zmq/engine.ipc".to_owned()],
            },
            zmq_engine_count: Some(2),
            decode_zmq_engine_count: Some(4),
            zmq_startup_timeout_secs: 600,
            ..RouterConfig::default()
        };
        ConfigValidator::validate(&config)
            .expect("in-process Grand Central accepts ZMQ worker configuration");
    }

    #[test]
    fn builder_refuses_explicit_default_zmq_startup_timeout_beside_controller() {
        let omitted = RouterConfig::builder()
            .grand_central(true)
            .maybe_grand_central_address(Some(ADDRESS))
            .build()
            .expect("omitted zmq_startup_timeout_secs passes");
        assert_eq!(omitted.zmq_startup_timeout_secs, 3600);

        let explicit = RouterConfig::builder()
            .grand_central(true)
            .maybe_grand_central_address(Some(ADDRESS))
            .zmq_startup_timeout_secs(3600)
            .build()
            .expect_err("explicit 3600 beside controller address must be refused")
            .to_string();
        assert!(
            explicit.contains("grand_central_address")
                && explicit.contains("ZMQ")
                && explicit.contains("--zmq-startup-timeout-secs"),
            "{explicit}"
        );
    }
}

#[test]
fn the_controller_answer_wait_reads_back_and_defaults_to_five_when_omitted() {
    use crate::policies::PolicyRegistry;

    let key = "grand_central_answer_wait_ms";
    let mut file = serde_json::to_value(under(ADDRESS)).expect("a configuration");
    assert_eq!(file[key], 5);
    file.as_object_mut().expect("a map").remove(key);
    let old: RouterConfig = serde_json::from_value(file.clone()).expect("an older file");
    let wait = |config: &RouterConfig| PolicyRegistry::of_config(config).controller_answer_wait();
    assert_eq!(wait(&old), Duration::from_millis(5));
    for ms in [1, 37, 50] {
        file[key] = ms.into();
        let restored: RouterConfig = serde_json::from_value(file.clone()).expect("a custom wait");
        assert_eq!(wait(&restored), Duration::from_millis(ms));
        assert_eq!(serde_json::to_value(restored).expect("a map")[key], ms);
    }
}

#[test]
fn a_controller_answer_wait_outside_the_range_refuses_startup_even_without_an_address() {
    let mut file = serde_json::to_value(RouterConfig::default()).expect("a configuration");
    for wait in [i64::MIN, -1, 0, 51, i64::MAX] {
        file["grand_central_answer_wait_ms"] = wait.into();
        let config: RouterConfig = serde_json::from_value(file.clone()).expect("an integer wait");
        let error = config.validate().expect_err("an invalid wait").to_string();
        assert!(error.contains("grand_central_answer_wait_ms"), "{error}");
        assert!(error.contains("1 to 50"), "{error}");
    }
}

#[test]
fn a_controller_answer_wait_that_cannot_be_read_as_an_integer_names_the_range() {
    let key = "grand_central_answer_wait_ms";
    let mut file = serde_json::to_value(RouterConfig::default()).expect("a configuration");
    for wait in [serde_json::json!(u64::MAX), serde_json::json!(1.5)] {
        file[key] = wait;
        let read = serde_json::from_value::<RouterConfig>(file.clone());
        let error = read
            .expect_err("the wait must be a whole number")
            .to_string();
        assert!(error.contains(key), "{error}");
        assert!(error.contains("1 to 50"), "{error}");
    }
}

#[test]
fn a_root_is_serialized_where_it_is_set_and_reads_back() {
    let plain = serde_json::to_value(under(ADDRESS)).expect("a configuration serializes");
    assert!(plain.get("grand_central_ca_cert_path").is_none());
    let restored: RouterConfig = serde_json::from_value(plain).expect("it reads back");
    assert_eq!(restored.grand_central_ca_cert_path, None);

    let rooted = RouterConfig {
        grand_central_ca_cert_path: Some(ROOT.to_owned()),
        ..under(ADDRESS)
    };
    let form = serde_json::to_value(rooted).expect("a configuration serializes");
    assert_eq!(form["grand_central_ca_cert_path"], ROOT);
    let restored: RouterConfig = serde_json::from_value(form).expect("it reads back");
    assert_eq!(restored.grand_central_ca_cert_path.as_deref(), Some(ROOT));
}

#[test]
fn controller_client_cert_and_key_require_address() {
    let cert = "/etc/smg/controller/client.crt";
    let key = "/etc/smg/controller/client.key";
    for (config, expected_field, expected_flag) in [
        (
            RouterConfig {
                grand_central_client_cert_path: Some(cert.to_owned()),
                ..RouterConfig::default()
            },
            "grand_central_client_cert_path",
            "--grand-central-address",
        ),
        (
            RouterConfig {
                grand_central_client_key_path: Some(key.to_owned()),
                ..RouterConfig::default()
            },
            "grand_central_client_key_path",
            "--grand-central-address",
        ),
    ] {
        match ConfigValidator::validate_grand_central_address(&config) {
            Err(ConfigError::InvalidValue { field, reason, .. }) => {
                assert_eq!(field, expected_field);
                assert!(reason.contains(expected_flag), "{reason}");
            }
            other => panic!("expected invalid_value for {expected_field}, got {other:?}"),
        }
    }
}

#[test]
fn an_address_is_serialized_where_it_is_set_and_reads_back() {
    let plain = serde_json::to_value(RouterConfig::default()).expect("a configuration serializes");
    assert!(plain.get("grand_central_address").is_none());
    let restored: RouterConfig = serde_json::from_value(plain).expect("it reads back");
    assert_eq!(restored.grand_central_address, None);

    let form = serde_json::to_value(under(ADDRESS)).expect("a configuration serializes");
    assert_eq!(form["grand_central_address"], ADDRESS);
    let restored: RouterConfig = serde_json::from_value(form).expect("it reads back");
    assert_eq!(restored.grand_central_address.as_deref(), Some(ADDRESS));
    assert!(restored.grand_central);
}

type Change = fn(&mut RouterConfig);

fn watched() -> [(&'static str, Change); 19] {
    macro_rules! changes {
        ($($($field:ident).+ = $value:expr;)*) => {
            [$((
                stringify!($($field).+),
                |config: &mut RouterConfig| config.$($field).+ = $value,
            )),*]
        };
    }
    changes!(
        health_check.failure_threshold = 30;
        health_check.success_threshold = 20;
        health_check.timeout_secs = 50;
        health_check.check_interval_secs = 600;
        health_check.endpoint = "/ready".to_owned();
        health_check.disable_health_check = true;
        health_check.remove_unhealthy_workers = Some(true);
        health_check.drain_settle_secs = 55;
        load_monitor_interval_secs = 100;
        load_monitor_interval_ms = Some(250);
        disable_load_monitoring = true;
        engine_metrics = true;
        worker_stall_secs = 20;
        worker_stale_secs = 150;
        worker_overload_protection = false;
        worker_overload_waiting_requests = Some(usize::MAX);
        worker_overload_token_usage = Some(0.015625);
        worker_overload_shed = true;
        client_identity = Some(b"a certificate and its key".to_vec());
    )
}

fn named(config: &RouterConfig) -> Vec<&'static str> {
    let warning = ConfigValidator::grand_central_address_scope_warning(config).unwrap_or_default();
    watched()
        .into_iter()
        .map(|(name, _)| name)
        .filter(|name| warning.contains(name))
        .collect()
}

#[test]
fn a_configuration_with_no_address_is_warned_of_no_setting() {
    for grand_central in [false, true] {
        let mut config = RouterConfig {
            grand_central,
            ..RouterConfig::default()
        };
        for (_, change) in watched() {
            change(&mut config);
        }
        assert_eq!(
            ConfigValidator::grand_central_address_scope_warning(&config),
            None
        );
    }
}

#[test]
fn an_address_beside_no_watched_setting_is_warned_of_nothing() {
    assert_eq!(
        ConfigValidator::grand_central_address_scope_warning(&under(ADDRESS)),
        None
    );
}

#[test]
fn each_setting_stated_under_an_address_is_named_and_no_other() {
    let mut all = under(ADDRESS);
    for (name, change) in watched() {
        let mut config = under(ADDRESS);
        change(&mut config);
        assert_eq!(named(&config), [name]);
        change(&mut all);
    }
    assert_eq!(named(&all), watched().map(|(name, _)| name));
}

#[test]
fn a_setting_outside_the_list_is_named_by_no_warning() {
    let mut config = under(ADDRESS);
    // Read at each request by a prefill and decode pair's stages: it reaches a followed worker.
    config.worker_wedge_secs = 30;
    config.upstream_http2 = true;
    config.api_key = Some("the-gateways-key".to_owned());
    assert_eq!(
        ConfigValidator::grand_central_address_scope_warning(&config),
        None
    );
    config.worker_stall_secs = 20;
    let warning = ConfigValidator::grand_central_address_scope_warning(&config)
        .expect("one listed setting is stated");
    assert!(
        warning.contains("these settings reach no followed worker: worker_stall_secs."),
        "{warning}"
    );
}

#[test]
fn a_breaker_setting_stated_under_an_address_is_named_by_no_warning() {
    let breaker: [Change; 5] = [
        |config: &mut RouterConfig| config.circuit_breaker.failure_threshold = 100,
        |config: &mut RouterConfig| config.circuit_breaker.success_threshold = 30,
        |config: &mut RouterConfig| config.circuit_breaker.timeout_duration_secs = 600,
        |config: &mut RouterConfig| config.circuit_breaker.window_duration_secs = 1200,
        |config: &mut RouterConfig| config.disable_circuit_breaker = true,
    ];
    let unstated = under(ADDRESS).registration_settings().circuit_breaker;
    let mut all = under(ADDRESS);
    for change in breaker {
        let mut config = under(ADDRESS);
        change(&mut config);
        assert_ne!(config.registration_settings().circuit_breaker, unstated);
        assert_eq!(
            ConfigValidator::grand_central_address_scope_warning(&config),
            None
        );
        change(&mut all);
    }
    all.worker_stall_secs = 20;
    let warning = ConfigValidator::grand_central_address_scope_warning(&all)
        .expect("one listed setting is stated");
    assert!(
        warning.contains("these settings reach no followed worker: worker_stall_secs."),
        "{warning}"
    );
    assert!(!warning.contains("breaker"), "{warning}");
}

#[test]
fn the_warning_says_that_the_settings_reach_no_followed_worker() {
    let mut config = under(ADDRESS);
    config.api_key = Some("the-gateways-key".to_owned());
    config.client_identity = Some(b"a certificate and its key".to_vec());
    config.health_check.endpoint = "/ready".to_owned();
    let warning = ConfigValidator::grand_central_address_scope_warning(&config)
        .expect("two listed settings are stated");
    assert!(
        warning.contains(
            "these settings reach no followed worker: health_check.endpoint, client_identity."
        ),
        "{warning}"
    );
    assert!(
        warning.ends_with(
            "A followed worker is dialed with no client certificate (--client-cert-path) and no \
             key (--api-key) of this gateway; the key still guards the gateway's own routes"
        ),
        "{warning}"
    );
    assert!(!warning.contains("nothing"), "{warning}");
    assert!(!warning.contains("the-gateways-key"), "{warning}");
    assert!(!warning.contains("/ready"), "{warning}");
}

#[test]
fn stated_default_overload_thresholds_are_named_under_an_address() {
    let base = || {
        RouterConfig::builder()
            .grand_central(true)
            .maybe_grand_central_address(Some(ADDRESS.to_owned()))
    };
    assert_eq!(
        ConfigValidator::grand_central_address_scope_warning(&base().build_unchecked()),
        None
    );

    let waiting = base()
        .worker_overload_waiting_requests(Some(8))
        .build_unchecked();
    assert_eq!(named(&waiting), ["worker_overload_waiting_requests"]);

    let usage = base()
        .worker_overload_token_usage(Some(0.8))
        .build_unchecked();
    assert_eq!(named(&usage), ["worker_overload_token_usage"]);

    let both = base().worker_overload_protection(true).build_unchecked();
    assert_eq!(
        named(&both),
        [
            "worker_overload_waiting_requests",
            "worker_overload_token_usage",
        ]
    );

    let raised = base()
        .worker_overload_waiting_requests(Some(16))
        .build_unchecked();
    let warning = ConfigValidator::grand_central_address_scope_warning(&raised).expect("warning");
    assert_eq!(
        warning.matches("worker_overload_waiting_requests").count(),
        1,
        "{warning}"
    );
}
