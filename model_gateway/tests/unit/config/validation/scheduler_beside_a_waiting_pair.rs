use smg_grand_central::document::PolicySpec;

use super::*;

fn pair() -> RoutingMode {
    RoutingMode::PrefillDecode {
        prefill_urls: Vec::new(),
        decode_urls: Vec::new(),
        prefill_policy: None,
        decode_policy: None,
    }
}

fn pair_with_encoders() -> RoutingMode {
    RoutingMode::EncodePrefillDecode {
        encode_urls: Vec::new(),
        prefill_urls: Vec::new(),
        decode_urls: Vec::new(),
        encode_policy: None,
        prefill_policy: None,
        decode_policy: None,
    }
}

fn single_workers() -> RoutingMode {
    RoutingMode::Regular {
        worker_urls: Vec::new(),
    }
}

fn both_switches(mode: RoutingMode, connection_mode: ConnectionMode) -> RouterConfig {
    RouterConfig {
        mode,
        connection_mode,
        grand_central: true,
        priority_scheduler_enabled: true,
        ..RouterConfig::default()
    }
}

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
        "or set no prefill cap and state --disable-pd-admission or --pd-admission-wait-secs 0;",
        "or write a policy spec (--policy-spec) whose admission holds requests by priority in its `queues`",
    ] {
        assert!(reason.contains(words), "{words}: {reason}");
    }
    reason
}

fn taken(config: &RouterConfig) {
    ConfigValidator::validate_scheduler_beside_a_waiting_pair(config).expect("nothing to refuse");
}

const CAP_SET: &str = "here --prefill-max-inflight-requests-per-worker sets a prefill cap.";

#[test]
fn a_prefill_cap_beside_both_switches_is_refused_by_the_caps_flag() {
    let config = RouterConfig {
        prefill_max_inflight_requests_per_worker: 2,
        ..both_switches(pair(), ConnectionMode::Http)
    };
    let reason = refusal(&config);
    assert!(reason.contains(CAP_SET), "{reason}");
    let whole = config.validate().expect_err("the validator refuses it");
    assert_eq!(
        whole.to_string(),
        format!("Invalid value for field 'priority_scheduler_enabled': true - {reason}")
    );
}

const DECODES_WAIT: &str =
    "here the decode admission holds a dispatch for --pd-admission-wait-secs,";

#[test]
fn the_decode_admission_of_a_pair_beside_both_switches_is_refused() {
    for connection_mode in [ConnectionMode::Grpc, ConnectionMode::Zmq] {
        let config = both_switches(pair(), connection_mode);
        let reason = refusal(&config);
        assert!(reason.contains(DECODES_WAIT), "{reason}");
        let whole = config.validate().expect_err("the validator refuses it");
        assert!(whole.to_string().ends_with(&reason), "{whole}");
    }
}

#[test]
fn a_pair_with_encoders_beside_both_switches_is_refused() {
    let config = both_switches(pair_with_encoders(), ConnectionMode::Grpc);
    let reason = refusal(&config);
    assert!(reason.contains(DECODES_WAIT), "{reason}");
    let capped = RouterConfig {
        prefill_max_inflight_requests_per_worker: 2,
        ..config
    };
    let reason = refusal(&capped);
    assert!(reason.contains(CAP_SET), "{reason}");
}

#[test]
fn a_gateway_of_many_routers_with_both_switches_is_refused() {
    for mode in [single_workers(), pair()] {
        let config = RouterConfig {
            enable_igw: true,
            ..both_switches(mode, ConnectionMode::Http)
        };
        let reason = refusal(&config);
        assert!(reason.contains(DECODES_WAIT), "{reason}");
    }
    // In the regular mode its pair routers hold a pair in a prefill cap's queue too; the refusal
    // names the decode admission where it holds, otherwise the cap is the one wait and is named.
    let capped = RouterConfig {
        enable_igw: true,
        prefill_max_inflight_requests_per_worker: 2,
        ..both_switches(single_workers(), ConnectionMode::Http)
    };
    assert!(refusal(&capped).contains(DECODES_WAIT));
    let disabled = RouterConfig {
        disable_pd_admission: true,
        ..capped.clone()
    };
    let never_waits = RouterConfig {
        pd_admission_wait_secs: 0,
        ..capped
    };
    for unheld in [disabled, never_waits] {
        assert!(refusal(&unheld).contains(CAP_SET));
    }
}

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

#[test]
fn single_workers_take_both_switches() {
    for connection_mode in [ConnectionMode::Http, ConnectionMode::Grpc] {
        let config = both_switches(single_workers(), connection_mode);
        taken(&config);
        config.validate().expect("the validator takes it");
    }
}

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

#[test]
fn a_decode_admission_that_never_waits_takes_both_switches() {
    let pair_over_grpc = RouterConfig {
        pd_admission_wait_secs: 0,
        ..both_switches(pair(), ConnectionMode::Grpc)
    };
    taken(&pair_over_grpc);
    pair_over_grpc.validate().expect("the validator takes it");
    let many_routers = RouterConfig {
        enable_igw: true,
        pd_admission_wait_secs: 0,
        ..both_switches(single_workers(), ConnectionMode::Http)
    };
    taken(&many_routers);
    let waits = RouterConfig {
        pd_admission_wait_secs: 1,
        ..pair_over_grpc
    };
    assert!(refusal(&waits).contains(DECODES_WAIT));
}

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

#[test]
fn beside_a_loaded_policy_spec_the_rule_reads_nothing() {
    let presets = PolicySpec::pair_presets("round_robin", "round_robin");
    let loaded = RouterConfig {
        policy_spec: Some(presets.expect("the pair presets")),
        ..both_switches(pair(), ConnectionMode::Grpc)
    };
    taken(&loaded);
    let by_its_path = RouterConfig {
        policy_spec_path: Some("routing.yaml".to_owned()),
        ..loaded
    };
    taken(&by_its_path);
}

#[test]
fn a_path_whose_document_was_never_loaded_runs_the_flags_document() {
    let path_alone = RouterConfig {
        policy_spec_path: Some("routing.yaml".to_owned()),
        ..both_switches(pair(), ConnectionMode::Grpc)
    };
    assert!(path_alone.policy_spec.is_none());
    assert!(refusal(&path_alone).contains(DECODES_WAIT));
    let whole = path_alone
        .validate()
        .expect_err("the document was never read");
    assert_eq!(
        whole.to_string(),
        "Invalid value for field 'policy_spec': routing.yaml - the policy document of this path is not loaded: the builder reads it, or set policy_spec"
    );
}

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
