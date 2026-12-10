//! The gateway's own admissions under a spec: the refusal of their five
//! options beside a supplied policy document and under a controller's
//! address, and what stands for a gateway that runs under no spec. The
//! prefill admission's options are
//! `--prefill-max-inflight-requests-per-worker`, `--prefill-queue-size` and
//! `--prefill-queue-timeout-secs`. The decode admission's are
//! `--pd-admission-wait-secs` and `--disable-pd-admission`.

use smg_grand_central::document::PolicySpec;

use super::*;
use crate::routers::common::pd_admission::DEFAULT_PD_ADMISSION_WAIT_SECS;

/// Whether this target follows a controller: the validator takes a
/// controller's address on Linux and macOS alone.
const FOLLOWS_A_CONTROLLER: bool = cfg!(any(target_os = "linux", target_os = "macos"));

/// A gateway of the pair mode with Grand Central on, under no spec: it runs
/// the document its own routing flags mean.
fn pair_gateway() -> RouterConfig {
    RouterConfig {
        mode: RoutingMode::PrefillDecode {
            prefill_urls: vec![("http://prefill:8000".to_owned(), None)],
            decode_urls: vec!["http://decode:8000".to_owned()],
            prefill_policy: None,
            decode_policy: None,
        },
        grand_central: true,
        ..RouterConfig::default()
    }
}

/// That gateway beside a supplied policy document.
fn beside_a_document() -> RouterConfig {
    let document = PolicySpec::pair_presets("round_robin", "round_robin");
    RouterConfig {
        policy_spec: Some(document.expect("the pair presets")),
        ..pair_gateway()
    }
}

/// A gateway of the pair mode under a controller's address: the controller
/// supplies its workers.
fn under_a_controller() -> RouterConfig {
    RouterConfig {
        mode: RoutingMode::PrefillDecode {
            prefill_urls: Vec::new(),
            decode_urls: Vec::new(),
            prefill_policy: None,
            decode_policy: None,
        },
        grand_central_address: Some("controller:30100".to_owned()),
        ..pair_gateway()
    }
}

/// `config` with all five options stated.
fn with_all_five(config: RouterConfig) -> RouterConfig {
    RouterConfig {
        prefill_max_inflight_requests_per_worker: 4,
        prefill_queue_size: Some(50),
        prefill_queue_timeout_secs: Some(30),
        pd_admission_wait_secs: 10,
        disable_pd_admission: true,
        ..config
    }
}

/// `config` with each of the five options stated alone, in the order the
/// rule reads them. Beside each: the option's field, its value as it is
/// written, its flag, and what a spec writes in its place.
fn with_each_alone(config: &RouterConfig) -> [(RouterConfig, [&'static str; 4]); 5] {
    let cap = RouterConfig {
        prefill_max_inflight_requests_per_worker: 4,
        ..config.clone()
    };
    let size = RouterConfig {
        prefill_queue_size: Some(50),
        ..config.clone()
    };
    let wait = RouterConfig {
        prefill_queue_timeout_secs: Some(30),
        ..config.clone()
    };
    let decode_wait = RouterConfig {
        pd_admission_wait_secs: 10,
        ..config.clone()
    };
    let decode_off = RouterConfig {
        disable_pd_admission: true,
        ..config.clone()
    };
    [
        (
            cap,
            [
                "prefill_max_inflight_requests_per_worker",
                "4",
                "--prefill-max-inflight-requests-per-worker",
                "that cap as a load limit of the role `prefill` on `candidate.in_flight`",
            ],
        ),
        (
            size,
            [
                "prefill_queue_size",
                "50",
                "--prefill-queue-size",
                "that bound as a queue's `size`",
            ],
        ),
        (
            wait,
            [
                "prefill_queue_timeout_secs",
                "30",
                "--prefill-queue-timeout-secs",
                "that wait as a queue's `timeout_ms`, from 1 to 3599999",
            ],
        ),
        (
            decode_wait,
            [
                "pd_admission_wait_secs",
                "10",
                "--pd-admission-wait-secs",
                "that wait as a queue's `timeout_ms`, from 1 to 3599999, under a load limit of the \
                 role `decode` on `candidate.in_flight`",
            ],
        ),
        (
            decode_off,
            [
                "disable_pd_admission",
                "true",
                "--disable-pd-admission",
                "nothing in its place: the gateway's own decode admission does not run there",
            ],
        ),
    ]
}

/// What the rule refuses `config` for: the field, the value as it was
/// written, and the reason.
fn refusal(config: &RouterConfig) -> (String, String, String) {
    match ConfigValidator::validate_own_admissions_under_a_spec(config) {
        Err(ConfigError::InvalidValue {
            field,
            value,
            reason,
        }) => (field, value, reason),
        other => panic!("an option is refused under its own field: {other:?}"),
    }
}

/// Each option stated alone over `under` is refused under its own field
/// and with its value as written. The reason names the option's flag, then
/// `place`, and says in one sentence what `spec` writes in the option's
/// place. The validator's whole pass refuses the configuration for that
/// reason.
fn each_is_refused(under: &RouterConfig, place: &str, spec: &str) {
    for (config, [field, value, flag, in_a_spec]) in with_each_alone(under) {
        let reason = format!("{flag} is refused {place}. {spec} writes {in_a_spec}");
        let expected = (field.to_owned(), value.to_owned(), reason.clone());
        assert_eq!(refusal(&config), expected);
        let whole = ConfigValidator::validate(&config).expect_err("the whole pass refuses it");
        assert!(whole.to_string().ends_with(&reason), "{whole}");
    }
}

/// Beside a supplied policy document each of the five options is refused
/// by its flag, and the refusal says what the spec writes in its place. The
/// gateway is taken with none of them stated.
#[test]
fn each_option_is_refused_beside_a_supplied_document() {
    let beside = beside_a_document();
    ConfigValidator::validate(&beside).expect("a gateway beside a document");
    each_is_refused(&beside, "beside a policy spec (--policy-spec)", "The spec");
}

/// Under a controller's address each of the five options is refused by its
/// flag, and the refusal says what the controller's spec writes in its
/// place. The gateway is taken with none of them stated, on a target that
/// follows a controller. One refusal is held to its whole text, as the
/// validator's whole pass prints it.
#[test]
fn each_option_is_refused_under_a_controllers_address() {
    let under = under_a_controller();
    if FOLLOWS_A_CONTROLLER {
        ConfigValidator::validate(&under).expect("a gateway under a controller");
    }
    each_is_refused(
        &under,
        "under a controller (--grand-central-address)",
        "The controller's spec",
    );
    let size = RouterConfig {
        prefill_queue_size: Some(50),
        ..under
    };
    let whole = ConfigValidator::validate(&size).expect_err("the whole pass refuses it");
    assert_eq!(
        whole.to_string(),
        "Invalid value for field 'prefill_queue_size': 50 - --prefill-queue-size is refused \
         under a controller (--grand-central-address). The controller's spec writes that bound \
         as a queue's `size`"
    );
}

/// A document given by its path alone refuses the options as a loaded one
/// does: the rule reads that a document is supplied, and not the document.
#[test]
fn a_document_given_by_its_path_refuses_the_options_too() {
    let by_path = RouterConfig {
        policy_spec: None,
        policy_spec_path: Some("/etc/smg/policy.yaml".to_owned()),
        ..pair_gateway()
    };
    let (field, _, reason) = refusal(&with_all_five(by_path));
    assert_eq!(field, "prefill_max_inflight_requests_per_worker");
    assert!(reason.contains("beside a policy spec"), "{reason}");
}

/// The refusal names the first option the configuration states, in the
/// rule's order: the prefill admission's three, then the decode
/// admission's two. It comes ahead of the prefill admission's own rules:
/// under a spec a queue's option beside a cap of zero is refused by its own
/// flag, where a gateway under no spec is told that the queue needs the
/// cap.
#[test]
fn the_first_stated_option_is_named_ahead_of_the_admissions_own_rules() {
    let all = with_all_five(beside_a_document());
    assert_eq!(refusal(&all).0, "prefill_max_inflight_requests_per_worker");
    let queue = RouterConfig {
        prefill_max_inflight_requests_per_worker: 0,
        ..all
    };
    assert_eq!(refusal(&queue).0, "prefill_queue_size");
    let wait = RouterConfig {
        prefill_queue_size: None,
        ..queue.clone()
    };
    assert_eq!(refusal(&wait).0, "prefill_queue_timeout_secs");
    let decode_wait = RouterConfig {
        prefill_queue_timeout_secs: None,
        ..wait
    };
    assert_eq!(refusal(&decode_wait).0, "pd_admission_wait_secs");
    let decode_off = RouterConfig {
        pd_admission_wait_secs: DEFAULT_PD_ADMISSION_WAIT_SECS,
        ..decode_wait
    };
    assert_eq!(refusal(&decode_off).0, "disable_pd_admission");

    let whole = ConfigValidator::validate(&queue);
    assert!(
        matches!(&whole, Err(ConfigError::InvalidValue { field, .. }) if field == "prefill_queue_size"),
        "{whole:?}"
    );
    let under_no_spec = RouterConfig {
        policy_spec: None,
        ..queue
    };
    let whole = ConfigValidator::validate(&under_no_spec);
    assert!(
        matches!(whole, Err(ConfigError::IncompatibleConfig { .. })),
        "{whole:?}"
    );
}

/// Three values state no option, as the defaults do: a cap of zero or
/// under, which states no prefill admission, and the decode wait's default
/// written out. Under a spec the rule reads nothing in them, and the whole
/// pass takes the gateway.
#[test]
fn a_cap_of_zero_or_under_and_the_default_wait_state_no_option() {
    for under in [beside_a_document(), under_a_controller()] {
        for cap in [0, -1] {
            let config = RouterConfig {
                prefill_max_inflight_requests_per_worker: cap,
                pd_admission_wait_secs: DEFAULT_PD_ADMISSION_WAIT_SECS,
                ..under.clone()
            };
            ConfigValidator::validate_own_admissions_under_a_spec(&config)
                .expect("nothing to refuse");
            if config.grand_central_address.is_none() || FOLLOWS_A_CONTROLLER {
                ConfigValidator::validate(&config).expect("a gateway under a spec");
            }
        }
    }
}

/// A queue's bound of zero holds nobody: the gateway refuses a request over
/// the cap at once. A spec writes that on its busy filter and in no queue,
/// with the cap as that filter's own limit: a full worker is not an
/// overloaded one, so a cap written as a load limit of the role refuses
/// nobody there. The refusal says so.
#[test]
fn a_bound_of_zero_is_written_on_the_filter() {
    let none_waits = RouterConfig {
        prefill_queue_size: Some(0),
        ..beside_a_document()
    };
    let (field, value, reason) = refusal(&none_waits);
    assert_eq!(
        (field.as_str(), value.as_str()),
        ("prefill_queue_size", "0")
    );
    assert_eq!(
        reason,
        "--prefill-queue-size is refused beside a policy spec (--policy-spec). The spec writes \
         that bound as `refuse_when_all_overloaded: true` on the filter `has-capacity`, with the \
         cap among that filter's own `limits`"
    );
}

/// A decode wait of zero holds nobody either: the gateway sheds a pair at a
/// full window at once. A queue of a scheduler holds for a millisecond at
/// the least, so a spec writes that wait on the decode profile's busy
/// filter too, with the decode limit as that filter's own. The refusal says
/// so, and a wait above zero is still a queue's.
#[test]
fn a_wait_of_zero_is_written_on_the_filter() {
    let none_waits = RouterConfig {
        pd_admission_wait_secs: 0,
        ..beside_a_document()
    };
    let (field, value, reason) = refusal(&none_waits);
    assert_eq!(
        (field.as_str(), value.as_str()),
        ("pd_admission_wait_secs", "0")
    );
    assert_eq!(
        reason,
        "--pd-admission-wait-secs is refused beside a policy spec (--policy-spec). The spec \
         writes a wait of zero as `refuse_when_all_overloaded: true` on the decode profile's \
         filter `has-capacity`, with the decode limit among that filter's own `limits`"
    );
    let one_second = RouterConfig {
        pd_admission_wait_secs: 1,
        ..beside_a_document()
    };
    let (_, _, reason) = refusal(&one_second);
    assert!(
        reason.contains("as a queue's `timeout_ms`, from 1 to 3599999"),
        "{reason}"
    );
}

/// Another caller states the place and the writer itself: the print of the
/// document a command line means. The rule refuses the first stated option
/// in those words, whatever spec the configuration names.
#[test]
fn a_caller_states_its_own_place_and_writer() {
    let stated = with_all_five(RouterConfig::default());
    ConfigValidator::validate_own_admissions_under_a_spec(&stated).expect("under no spec");
    let words = ("beside --print-policy-spec", "A spec");
    let refused = ConfigValidator::refuse_own_admissions(&stated, words)
        .expect_err("the first stated option");
    assert_eq!(
        refused.to_string(),
        "Invalid value for field 'prefill_max_inflight_requests_per_worker': 4 - \
         --prefill-max-inflight-requests-per-worker is refused beside --print-policy-spec. A \
         spec writes that cap as a load limit of the role `prefill` on `candidate.in_flight`"
    );
    ConfigValidator::refuse_own_admissions(&RouterConfig::default(), words)
        .expect("the defaults state no option");
}

/// A gateway that runs under no spec keeps the five options: with Grand
/// Central off, and with it on over the document its own routing flags
/// mean.
#[test]
fn a_gateway_under_no_spec_keeps_the_five_options() {
    let classic = RouterConfig {
        grand_central: false,
        ..pair_gateway()
    };
    for config in [with_all_five(classic), with_all_five(pair_gateway())] {
        assert_eq!(config.spec_it_runs_under(), None);
        ConfigValidator::validate_own_admissions_under_a_spec(&config).expect("nothing to refuse");
        ConfigValidator::validate(&config).expect("the admissions stand as before");
    }
}

/// Where Grand Central places no request the gateway runs under no spec,
/// whatever it names: the rule reads nothing, and the document's and the
/// address's own refusals answer. That holds with the switch off beside a
/// document and beside an address, and under a provider's mode beside an
/// address.
#[test]
fn a_gateway_whose_engine_places_nothing_meets_the_other_refusals() {
    let off_beside_a_document = RouterConfig {
        grand_central: false,
        ..beside_a_document()
    };
    let off_under_an_address = RouterConfig {
        grand_central: false,
        ..under_a_controller()
    };
    for (config, names) in [
        (off_beside_a_document, "policy_spec"),
        (off_under_an_address, "grand_central_address"),
    ] {
        let config = with_all_five(config);
        ConfigValidator::validate_own_admissions_under_a_spec(&config).expect("nothing to refuse");
        let whole = ConfigValidator::validate(&config);
        assert!(
            matches!(&whole, Err(ConfigError::InvalidValue { field, .. }) if field == names),
            "{whole:?}"
        );
    }
    let a_providers = RouterConfig {
        mode: RoutingMode::OpenAI {
            worker_urls: vec![],
        },
        ..with_all_five(under_a_controller())
    };
    ConfigValidator::validate_own_admissions_under_a_spec(&a_providers).expect("nothing to refuse");
}
