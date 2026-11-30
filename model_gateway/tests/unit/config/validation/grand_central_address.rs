//! A controller's address in the configuration (`--grand-central-address`):
//! the refusals of one that could not be followed as it was given, and its
//! way in and out of the serialized form.

use super::*;

const ADDRESS: &str = "controller:30100";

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
/// stand as they did.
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

/// The follower dials through the crate's client, which this build takes:
/// each case below reads past the refusal of a target that takes none.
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
