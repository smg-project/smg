//! The priority scheduler's switch beside Grand Central
//! (`--priority-scheduler-enabled` with `--grand-central on`): refused where
//! this gateway's flags make a pair wait, and taken everywhere else.

use super::*;

/// The pair mode, with no worker listed.
fn pair() -> RoutingMode {
    RoutingMode::PrefillDecode {
        prefill_urls: Vec::new(),
        decode_urls: Vec::new(),
        prefill_policy: None,
        decode_policy: None,
    }
}

/// The regular mode, with no worker listed.
fn single_workers() -> RoutingMode {
    RoutingMode::Regular {
        worker_urls: Vec::new(),
    }
}

/// A gateway in `mode` over `connection_mode` with both switches on: Grand
/// Central and the priority scheduler. It supplies no policy spec, sets no
/// prefill cap and leaves the decode admission as it is by default.
fn both_switches(mode: RoutingMode, connection_mode: ConnectionMode) -> RouterConfig {
    RouterConfig {
        mode,
        connection_mode,
        grand_central: true,
        priority_scheduler_enabled: true,
        ..RouterConfig::default()
    }
}

/// The reason the scheduler's switch of `config` is refused for, under the
/// switch's own field. Every refusal states the reason in one sentence and
/// names the three ways out.
fn refusal(config: &RouterConfig) -> String {
    let reason = match ConfigValidator::validate_scheduler_beside_a_waiting_pair(config) {
        Err(ConfigError::InvalidValue {
            field,
            value,
            reason,
        }) => {
            assert_eq!(field, "priority_scheduler_enabled");
            assert_eq!(value, "true");
            reason
        }
        other => panic!("the switch is refused under its own field: {other:?}"),
    };
    for words in [
        "--priority-scheduler-enabled is refused together with --grand-central on",
        "A request waits in one hold alone.",
        "Switch the scheduler off;",
        "or set no prefill cap and state --disable-pd-admission;",
        "or write a policy spec (--policy-spec) whose admission holds requests by priority in its `queues`",
    ] {
        assert!(reason.contains(words), "{words}: {reason}");
    }
    reason
}

/// The rule takes `config`: it refuses nothing of it.
fn taken(config: &RouterConfig) {
    ConfigValidator::validate_scheduler_beside_a_waiting_pair(config).expect("nothing to refuse");
}

/// A prefill cap beside both switches is refused under the switch's field,
/// by the cap's flag. The whole validator answers in the same words: the
/// rule stands ahead of the prefill admission's own refusal of a cap beside
/// the scheduler.
#[test]
fn a_prefill_cap_beside_both_switches_is_refused_by_the_caps_flag() {
    let config = RouterConfig {
        prefill_max_inflight_requests_per_worker: 2,
        ..both_switches(pair(), ConnectionMode::Http)
    };
    let reason = refusal(&config);
    assert!(
        reason.contains("here --prefill-max-inflight-requests-per-worker sets a prefill cap."),
        "{reason}"
    );
    let whole = config.validate().expect_err("the validator refuses it");
    assert_eq!(
        whole.to_string(),
        format!("Invalid value for field 'priority_scheduler_enabled': true - {reason}")
    );
}

/// The decode admission runs for a pair over gRPC and over ZMQ. Beside both
/// switches each is refused, by the admission's name, with no cap set.
#[test]
fn the_decode_admission_of_a_pair_beside_both_switches_is_refused() {
    for connection_mode in [ConnectionMode::Grpc, ConnectionMode::Zmq] {
        let config = both_switches(pair(), connection_mode);
        let reason = refusal(&config);
        assert!(
            reason.contains("here the decode admission runs,"),
            "{reason}"
        );
        let whole = config.validate().expect_err("the validator refuses it");
        assert!(whole.to_string().ends_with(&reason), "{whole}");
    }
}

/// A gateway of many routers plans a pair in every mode, and its decode
/// admission runs over HTTP too. With both switches it is refused in the
/// regular mode and in the pair mode.
#[test]
fn a_gateway_of_many_routers_with_both_switches_is_refused() {
    for mode in [single_workers(), pair()] {
        let config = RouterConfig {
            enable_igw: true,
            ..both_switches(mode, ConnectionMode::Http)
        };
        let reason = refusal(&config);
        assert!(
            reason.contains("here the decode admission runs,"),
            "{reason}"
        );
    }
}

/// A gateway that follows a controller takes both switches, as it did: the
/// controller's spec binds there, and the rule reads nothing. The three
/// flag sets that are refused with no controller all pass it.
#[test]
fn a_gateway_under_a_controller_takes_both_switches() {
    let cap = RouterConfig {
        prefill_max_inflight_requests_per_worker: 2,
        ..both_switches(pair(), ConnectionMode::Http)
    };
    let decode = both_switches(pair(), ConnectionMode::Grpc);
    let many_routers = RouterConfig {
        enable_igw: true,
        ..both_switches(single_workers(), ConnectionMode::Http)
    };
    for config in [cap, decode, many_routers] {
        refusal(&config);
        let under = RouterConfig {
            grand_central_address: Some("controller:30100".to_owned()),
            ..config
        };
        taken(&under);
    }
}

/// A gateway of single workers takes both switches, as it did: its flags
/// plan no pair.
#[test]
fn single_workers_take_both_switches() {
    for connection_mode in [ConnectionMode::Http, ConnectionMode::Grpc] {
        let config = both_switches(single_workers(), connection_mode);
        taken(&config);
        config.validate().expect("the validator takes it");
    }
}

/// A pair that cannot wait takes both switches. Over gRPC the decode
/// admission is disabled. Over HTTP on one router no decode admission runs.
/// A gateway of many routers disables it too. None sets a prefill cap.
#[test]
fn a_pair_with_no_cap_and_no_decode_admission_takes_both_switches() {
    let disabled = RouterConfig {
        disable_pd_admission: true,
        ..both_switches(pair(), ConnectionMode::Grpc)
    };
    let over_http = both_switches(pair(), ConnectionMode::Http);
    let many_routers = RouterConfig {
        enable_igw: true,
        disable_pd_admission: true,
        ..both_switches(single_workers(), ConnectionMode::Http)
    };
    for config in [disabled, over_http, many_routers] {
        taken(&config);
    }
}

/// With Grand Central off the rule reads nothing, and every flag set
/// answers as it did. A prefill cap beside the scheduler keeps the prefill
/// admission's own refusal, and the decode admission stands beside the
/// scheduler.
#[test]
fn with_grand_central_off_every_flag_set_answers_as_it_did() {
    let cap = RouterConfig {
        grand_central: false,
        prefill_max_inflight_requests_per_worker: 2,
        ..both_switches(pair(), ConnectionMode::Http)
    };
    taken(&cap);
    let own = cap.validate().expect_err("the prefill admission's refusal");
    assert_eq!(
        own.to_string(),
        "Incompatible configuration: Prefill admission cannot be combined with --priority-scheduler-enabled"
    );
    let decode = RouterConfig {
        grand_central: false,
        ..both_switches(pair(), ConnectionMode::Grpc)
    };
    taken(&decode);
    decode.validate().expect("the validator takes it");
}

/// Without the scheduler's switch nothing is refused: a cap, the decode
/// admission and a gateway of many routers all stand under Grand Central.
#[test]
fn without_the_schedulers_switch_nothing_is_refused() {
    let cap = RouterConfig {
        prefill_max_inflight_requests_per_worker: 2,
        ..both_switches(pair(), ConnectionMode::Http)
    };
    let decode = both_switches(pair(), ConnectionMode::Grpc);
    let many_routers = RouterConfig {
        enable_igw: true,
        ..both_switches(single_workers(), ConnectionMode::Http)
    };
    for config in [cap, decode, many_routers] {
        let config = RouterConfig {
            priority_scheduler_enabled: false,
            ..config
        };
        taken(&config);
        config.validate().expect("the validator takes it");
    }
}

/// Beside a supplied policy spec the rule reads nothing: the document that
/// the flags mean does not run there. A spec named by its path counts as
/// one that is loaded does.
#[test]
fn beside_a_supplied_policy_spec_the_rule_reads_nothing() {
    let config = RouterConfig {
        policy_spec_path: Some("routing.yaml".to_owned()),
        ..both_switches(pair(), ConnectionMode::Grpc)
    };
    taken(&config);
}

/// A gateway whose every router is one provider's is placed for by no
/// routing policy: Grand Central decides nothing there, and both switches
/// stand.
#[test]
fn a_providers_mode_alone_takes_both_switches() {
    let config = both_switches(
        RoutingMode::OpenAI {
            worker_urls: Vec::new(),
        },
        ConnectionMode::Http,
    );
    assert!(!config.engine_decides());
    taken(&config);
}
