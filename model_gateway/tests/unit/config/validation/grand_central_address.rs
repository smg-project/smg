//! A controller's address in the configuration (`--grand-central-address`):
//! the refusals of one that could not be followed as it was given, and its
//! way in and out of the serialized form.

use super::*;

const ADDRESS: &str = "controller:30100";
/// A path of the dial's root (`--grand-central-ca-cert-path`). No case here
/// reads a file.
const ROOT: &str = "/etc/smg/controller/ca.crt";

/// A configuration under `address`: Grand Central on, no worker URL and no
/// discovery provider.
fn under(address: &str) -> RouterConfig {
    RouterConfig {
        grand_central: true,
        grand_central_address: Some(address.to_owned()),
        ..RouterConfig::default()
    }
}

/// A regular mode that lists one worker URL.
fn listed() -> RoutingMode {
    RoutingMode::Regular {
        worker_urls: vec!["http://worker:8000".to_owned()],
    }
}

/// The reason the address of `config` is refused for, under the address's
/// own field and with the address as it was written.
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

/// A configuration that holds no address meets none of the address's
/// refusals: the switch off, a worker URL and a discovery provider all
/// stand as they did. None of them names a root of the dial, with the
/// switch off or on: the root's rule reads nothing where none is given.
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

/// The gateway decides over the list it follows with its own engine: an
/// address beside the switch off is refused, and the refusal names the
/// switch. The validator's whole pass refuses it too.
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

/// A gateway whose every router is one provider's places by no routing
/// policy, so the switch moves nothing there and no engine starts: an
/// address is refused by the mode's name.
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

/// The root of the dial (`--grand-central-ca-cert-path`) proves a
/// controller's certificate: one given with no address is refused under its
/// own field, with the path as it was written, and the refusal names the
/// address's flag. The validator's whole pass refuses it too.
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

/// On a target that is neither Linux nor macOS the validator refuses a
/// controller's address ahead of what the cases below read. So each of
/// them stands on those two targets.
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod followed_here {
    use super::*;

    /// The address is a host and a port, as a listener's is written: no
    /// scheme, no path, no user, a port from 1 to 65535, and brackets
    /// around an IPv6 address. Each end of the port's range is taken, and
    /// the validator's whole pass takes a configuration under an address.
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

    /// The controller supplies the workers: an address beside a worker URL
    /// is refused, and the refusal names the flags that state one.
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

    /// The controller supplies the workers: an address beside a discovery
    /// provider is refused, and the refusal names the flags that state one.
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

    /// The validator reads no file. Under an address it takes a root's path
    /// as it was written, one that names no file among them: the gateway's
    /// start reads the file, and refuses one it cannot use.
    #[test]
    fn a_root_under_an_address_is_taken_unread() {
        let rooted = RouterConfig {
            grand_central_ca_cert_path: Some("/no/such/root.pem".to_owned()),
            ..under(ADDRESS)
        };
        ConfigValidator::validate(&rooted).expect("the validator reads no file");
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

/// The root's path is written with the configuration where it is set and
/// left out where it is not, and reads back as it was written.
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

/// The address is written with the configuration where it is set and left
/// out where it is not, and reads back as it was written.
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

/// A change that takes one setting of the configuration off its default.
type Change = fn(&mut RouterConfig);

/// Each setting the address's warning watches, under the name the warning
/// gives it, with a change that takes it off its default. The name is the
/// field's own path, so one line states both.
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

/// The settings the warning of `config` names, of the watched ones.
fn named(config: &RouterConfig) -> Vec<&'static str> {
    let warning = ConfigValidator::grand_central_address_scope_warning(config).unwrap_or_default();
    watched()
        .into_iter()
        .map(|(name, _)| name)
        .filter(|name| warning.contains(name))
        .collect()
}

/// With no controller's address the warning says nothing, whatever the
/// configuration states: here every watched setting at once, with Grand
/// Central off and with it on.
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

/// Under an address a configuration that states no watched setting is
/// warned of nothing.
#[test]
fn an_address_beside_no_watched_setting_is_warned_of_nothing() {
    assert_eq!(
        ConfigValidator::grand_central_address_scope_warning(&under(ADDRESS)),
        None
    );
}

/// Each watched setting, stated alone under an address, is named and no
/// other is: so each change does move its setting off the default, and
/// none of the nineteen passes for nothing. All of them stated at once are
/// all named.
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

/// Three settings outside the list are named by no warning, stated alone
/// or beside a listed one. The wedge bound reaches a followed worker: the
/// stages of a prefill and decode pair read it at each request.
/// `upstream_http2` tunes the client that dials a worker. The key guards
/// the gateway's own routes: a gateway that states it and no listed
/// setting is warned of nothing.
#[test]
fn a_setting_outside_the_list_is_named_by_no_warning() {
    let mut config = under(ADDRESS);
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

/// The breaker's five settings reach a followed worker: the gateway hands
/// its holder of followed workers the breaker settings a worker it
/// registers takes, with the off switch inside them. So each of the five,
/// stated alone under an address, changes those settings and is named by
/// no warning. All five beside a listed setting leave that one named
/// alone, in a warning with no word of a breaker.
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

/// The warning names a setting by its path in the configuration, in the
/// order of its list. It says where the settings do not reach, and never
/// that one does nothing. Its last sentence says that a followed worker is
/// dialed with no client certificate and no key of the gateway, each by
/// its flag, and that the key still guards the gateway's own routes. The
/// key stands in that sentence alone: it is no listed setting. The warning
/// prints no value.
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
