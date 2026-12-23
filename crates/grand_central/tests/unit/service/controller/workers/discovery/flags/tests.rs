use std::error::Error;

use clap::Parser;
use smg_service_discovery::RuntimeDiscoveryConfig;
use tempfile::tempdir;

use super::*;
use crate::service::controller::{
    config::tests::valid,
    workers::discovery::{tests::Authority, DiscoverySettings},
};

impl Credential {
    pub(in crate::service::controller::workers::discovery) fn for_test(value: &str) -> Self {
        Self(value.to_owned())
    }
}

impl ClientTls {
    /// The identity and the CAs a case made, as PEM.
    pub(in crate::service::controller::workers::discovery) fn for_test(
        identity: Option<&str>,
        ca_certificates: &[&str],
    ) -> Self {
        Self {
            identity: identity.map(|pem| pem.as_bytes().to_vec()),
            ca_certificates: ca_certificates
                .iter()
                .map(|pem| pem.as_bytes().to_vec())
                .collect(),
        }
    }
}

#[derive(Parser)]
struct Args {
    #[command(flatten)]
    flags: DiscoveryFlags,
}

fn parse(args: &[&str]) -> Result<DiscoveryFlags, clap::Error> {
    Args::try_parse_from(std::iter::once("controller").chain(args.iter().copied()))
        .map(|args| args.flags)
}

#[test]
fn every_discovery_flag_of_the_gateway_parses_here() {
    for args in [
        &["--service-discovery"][..],
        &["--discovery-provider", "consul"],
        &["--pd-disaggregation"],
        &["--epd-disaggregation"],
        &["--selector", "app=a", "tier=b"],
        &["--service-discovery-port", "8000"],
        &["--service-discovery-namespace", "workers"],
        &["--encode-selector", "role=encode"],
        &["--prefill-selector", "role=prefill"],
        &["--decode-selector", "role=decode"],
        &["--kv-connector-annotation", "example.com/connector"],
        &["--kv-engine-id-annotation", "example.com/worker-id"],
        &["--pairing-protocol-label", "example.com/rollout"],
        &["--model-id-from", "label:model"],
        &["--discovery-file", "/run/workers.json"],
        &["--discovery-check-interval-secs", "5"],
        &["--slurm-job-name", "single", "--slurm-job-name", "other"],
        &["--slurm-encode-job-name", "encode"],
        &["--slurm-prefill-job-name", "prefill"],
        &["--slurm-decode-job-name", "decode"],
        &["--slurm-port", "8000"],
        &["--slurm-bootstrap-port", "8998"],
        &["--slurm-user", "user"],
        &["--slurm-account", "account"],
        &["--slurm-partition", "partition"],
        &["--consul-service", "workers"],
        &["--consul-address", "127.0.0.1:8500"],
        &["--consul-datacenter", "dc"],
        &["--api-key", "worker-key"],
        &["--api-key-file", "/run/key"],
        &["--client-cert-path", "/run/tls/client.pem"],
        &["--client-key-path", "/run/tls/client-key.pem"],
        &[
            "--ca-cert-paths",
            "/run/tls/ca.pem",
            "/run/tls/other-ca.pem",
        ],
    ] {
        assert!(parse(args).is_ok(), "{args:?}");
    }
    for args in [
        ["--router-selector", "app=a"],
        ["--model-alias", "a=b"],
        ["--model-id-from", "label:"],
        ["--service-discovery-port", "65536"],
        ["--discovery-check-interval-secs", "soon"],
    ] {
        assert!(parse(&args).is_err(), "{args:?}");
    }
}

#[test]
fn the_legacy_flag_and_the_provider_flag_select_the_same_kubernetes_settings(
) -> Result<(), Box<dyn Error>> {
    let shared = [
        "--service-discovery-port",
        "8080",
        "--service-discovery-namespace",
        "workers",
        "--kv-connector-annotation",
        "example.com/connector",
        "--kv-engine-id-annotation",
        "example.com/worker-id",
        "--pairing-protocol-label",
        "example.com/rollout",
        "--model-id-from",
        "label:model",
    ];
    let regular_options = [
        &["--selector", "app=worker tier=serve", "app=override"][..],
        &shared,
    ]
    .concat();
    let legacy = parse(&[&["--service-discovery"][..], &regular_options].concat())?.settings()?;
    let named = parse(
        &[
            &["--discovery-provider", "kubernetes"][..],
            &regular_options,
        ]
        .concat(),
    )?
    .settings()?;
    assert_eq!(legacy, named);
    let Some(DiscoveryConfig::Kubernetes(config)) = named else {
        panic!("expected Kubernetes settings");
    };
    assert_eq!(config.port, 8080);
    assert_eq!(config.namespace.as_deref(), Some("workers"));
    assert_eq!(
        config.selector,
        HashMap::from([
            ("app".into(), "override".into()),
            ("tier".into(), "serve".into())
        ])
    );
    assert_eq!(config.kv_connector_annotation, "example.com/connector");
    assert_eq!(config.kv_engine_id_annotation, "example.com/worker-id");
    assert_eq!(config.pairing_protocol_label, "example.com/rollout");
    assert_eq!(config.model_id_source.as_deref(), Some("label:model"));

    let role_options = [
        &[
            "--encode-selector",
            "role=e",
            "--prefill-selector",
            "role=p",
            "--decode-selector",
            "role=d",
        ][..],
        &shared,
    ]
    .concat();
    let legacy_roles =
        parse(&[&["--service-discovery"][..], &role_options].concat())?.settings()?;
    let named_roles =
        parse(&[&["--discovery-provider", "kubernetes"][..], &role_options].concat())?
            .settings()?;
    assert_eq!(legacy_roles, named_roles);
    let Some(DiscoveryConfig::Kubernetes(role_config)) = named_roles else {
        panic!("expected Kubernetes role settings");
    };
    assert_eq!(
        role_config.encode_selector.get("role").map(String::as_str),
        Some("e")
    );
    assert_eq!(
        role_config.prefill_selector.get("role").map(String::as_str),
        Some("p")
    );
    assert_eq!(
        role_config.decode_selector.get("role").map(String::as_str),
        Some("d")
    );
    assert!(parse(&["--service-discovery", "--discovery-provider", "kubernetes"]).is_err());
    Ok(())
}

#[test]
fn a_provider_is_refused_without_what_it_requires() -> Result<(), Box<dyn Error>> {
    for (args, missing) in [
        (&["--discovery-provider", "file"][..], "--discovery-file"),
        (
            &["--discovery-provider", "slurm", "--slurm-port", "8000"],
            "--slurm-job-name",
        ),
        (
            &[
                "--discovery-provider",
                "slurm",
                "--slurm-job-name",
                "worker",
            ],
            "--slurm-port",
        ),
        (&["--discovery-provider", "consul"], "--consul-service"),
    ] {
        let error = parse(args)?
            .settings()
            .expect_err("the provider needs the flag");
        assert!(matches!(error, ConfigError::DiscoveryFlag { flag, .. } if flag == missing));
        assert!(error.to_string().contains(missing));
    }
    Ok(())
}

#[test]
fn a_setting_the_gateway_refuses_is_refused_here_by_its_flag() -> Result<(), Box<dyn Error>> {
    for (args, expected_flag, expected_reason) in [
        (
            &["--discovery-provider", "kubernetes"][..],
            "--discovery-provider",
            "Validation failed: Regular mode with service discovery requires a non-empty selector; the roles follow --pd-disaggregation, --epd-disaggregation, or the prefill, decode and encode selectors and job names given",
        ),
        (
            &["--discovery-provider", "slurm", "--slurm-job-name", "w", "--slurm-port", "8000", "--pd-disaggregation"],
            "--discovery-provider",
            "Validation failed: PD mode with Slurm discovery requires a prefill or decode job name; the roles follow --pd-disaggregation, --epd-disaggregation, or the prefill, decode and encode selectors and job names given",
        ),
        (
            &["--service-discovery", "--selector", "app=worker", "--service-discovery-port", "0"],
            "--service-discovery-port",
            "Invalid value for field 'discovery.port': 0 - Port must be > 0",
        ),
        (
            &["--discovery-provider", "slurm", "--slurm-job-name", "worker", "--slurm-port", "0"],
            "--slurm-port",
            "Invalid value for field 'discovery.port': 0 - Port must be > 0",
        ),
        (
            &["--discovery-provider", "slurm", "--slurm-job-name", "worker", "--slurm-port", "8000", "--slurm-user", "one,two"],
            "--slurm-user",
            "Invalid value for field 'discovery.user': one,two - Must be non-empty and contain no comma",
        ),
        (
            &["--discovery-provider", "slurm", "--slurm-prefill-job-name", "shared", "--slurm-decode-job-name", "shared", "--slurm-port", "8000"],
            "--discovery-provider",
            "Validation failed: Slurm job name 'shared' maps to both prefill and decode workers; the roles follow --pd-disaggregation, --epd-disaggregation, or the prefill, decode and encode selectors and job names given",
        ),
        (
            &["--discovery-provider", "consul", "--consul-service", "workers", "--consul-address", ""],
            "--consul-address",
            "Invalid value for field 'discovery.address':  - Must not be empty when given",
        ),
    ] {
        let result = parse(args)?.configured(|_| None);
        assert!(
            matches!(&result, Err(ConfigError::DiscoveryFlag { flag, reason })
                if *flag == expected_flag && reason == expected_reason),
            "{args:?}: {result:?}"
        );
    }
    Ok(())
}

#[test]
fn the_valid_settings_of_every_provider_still_pass() -> Result<(), Box<dyn Error>> {
    for args in [
        &[
            "--discovery-provider",
            "kubernetes",
            "--encode-selector",
            "role=e",
            "--prefill-selector",
            "role=p",
            "--decode-selector",
            "role=d",
        ][..],
        &[
            "--discovery-provider",
            "file",
            "--discovery-file",
            "workers.json",
        ],
        &[
            "--discovery-provider",
            "slurm",
            "--slurm-decode-job-name",
            "decode",
            "--slurm-port",
            "8000",
        ],
        &[
            "--discovery-provider",
            "consul",
            "--consul-service",
            "workers",
            "--consul-address",
            "http://127.0.0.1:8500",
        ],
    ] {
        assert!(parse(args)?.configured(|_| None)?.is_some(), "{args:?}");
    }
    Ok(())
}

#[test]
fn a_refused_field_uses_the_flag_that_sets_it_for_the_selected_provider(
) -> Result<(), Box<dyn Error>> {
    let cases = [
        (
            &["--service-discovery", "--selector", "app=worker"][..],
            &[
                ("discovery.port", "--service-discovery-port"),
                (
                    "discovery.kv_connector_annotation",
                    "--kv-connector-annotation",
                ),
                (
                    "discovery.kv_engine_id_annotation",
                    "--kv-engine-id-annotation",
                ),
                (
                    "discovery.pairing_protocol_label",
                    "--pairing-protocol-label",
                ),
                ("discovery.model_id_source", "--model-id-from"),
            ][..],
        ),
        (
            &[
                "--discovery-provider",
                "file",
                "--discovery-file",
                "workers.json",
            ],
            &[("discovery.path", "--discovery-file")],
        ),
        (
            &[
                "--discovery-provider",
                "slurm",
                "--slurm-job-name",
                "worker",
                "--slurm-port",
                "8000",
            ],
            &[
                ("discovery.port", "--slurm-port"),
                ("discovery.bootstrap_port", "--slurm-bootstrap-port"),
                ("discovery.job_names", "--slurm-job-name"),
                ("discovery.encode_job_names", "--slurm-encode-job-name"),
                ("discovery.prefill_job_names", "--slurm-prefill-job-name"),
                ("discovery.decode_job_names", "--slurm-decode-job-name"),
                ("discovery.user", "--slurm-user"),
                ("discovery.account", "--slurm-account"),
                ("discovery.partition", "--slurm-partition"),
            ],
        ),
        (
            &[
                "--discovery-provider",
                "consul",
                "--consul-service",
                "workers",
            ],
            &[
                ("discovery.service", "--consul-service"),
                ("discovery.address", "--consul-address"),
                ("discovery.datacenter", "--consul-datacenter"),
                ("CONSUL_HTTP_SSL_VERIFY", "--discovery-provider"),
            ],
        ),
    ];
    for (args, fields) in cases {
        let config = parse(args)?.settings()?.expect("selected provider");
        for &(field, flag) in fields.iter().chain(&[(
            "discovery.check_interval_secs",
            "--discovery-check-interval-secs",
        )]) {
            let error = DiscoveryConfigError::InvalidValue {
                field: field.to_owned(),
                value: "bad-value".to_owned(),
                reason: "This value was refused".to_owned(),
            };
            let displayed = error.to_string();
            assert_eq!(
                refuse_settings(&config, Roles::Regular, error).to_string(),
                format!("{flag}: {displayed}")
            );
        }
        let error = DiscoveryConfigError::ValidationFailed {
            reason: "the provider did not build".to_owned(),
        };
        assert_eq!(
            refuse_settings(&config, Roles::Regular, error).to_string(),
            "--discovery-provider: Validation failed: the provider did not build"
        );
    }
    Ok(())
}

#[test]
fn flags_without_their_providers_are_refused() -> Result<(), Box<dyn Error>> {
    for args in [
        ["--discovery-file", "workers.json"],
        ["--discovery-check-interval-secs", "2"],
        ["--worker-startup-timeout-secs", "600"],
        ["--worker-startup-delay", "20"],
        ["--worker-startup-check-interval", "5"],
        ["--slurm-job-name", "worker"],
        ["--slurm-encode-job-name", "worker"],
        ["--slurm-prefill-job-name", "worker"],
        ["--slurm-decode-job-name", "worker"],
        ["--slurm-port", "8080"],
        ["--slurm-bootstrap-port", "8080"],
        ["--slurm-user", "user"],
        ["--slurm-account", "account"],
        ["--slurm-partition", "partition"],
        ["--consul-service", "worker"],
        ["--consul-address", "127.0.0.1:8500"],
        ["--consul-datacenter", "dc"],
        ["--api-key", "worker-key"],
        ["--api-key-file", "worker-key.txt"],
        ["--client-cert-path", "client.pem"],
        ["--client-key-path", "client-key.pem"],
        ["--ca-cert-paths", "ca.pem"],
    ] {
        let error = parse(&args)?
            .settings()
            .expect_err("the flag requires its provider");
        assert!(matches!(error, ConfigError::DiscoveryFlag { flag, .. } if flag == args[0]));
    }
    assert!(
        parse(&["--discovery-provider", "file", "--consul-service", "worker"])?
            .settings()
            .is_err()
    );
    let error = parse(&[
        "--service-discovery",
        "--discovery-check-interval-secs",
        "0",
    ])?
    .settings()
    .expect_err("a zero interval is refused before the provider's settings");
    assert!(matches!(
        error,
        ConfigError::DiscoveryFlag {
            flag: "--discovery-check-interval-secs",
            ..
        }
    ));
    Ok(())
}

#[test]
fn the_check_interval_reaches_every_provider() -> Result<(), Box<dyn Error>> {
    for args in [
        &["--service-discovery", "--selector", "app=worker"][..],
        &[
            "--discovery-provider",
            "file",
            "--discovery-file",
            "/run/workers.json",
        ],
        &[
            "--discovery-provider",
            "slurm",
            "--slurm-encode-job-name",
            "encode",
            "--slurm-prefill-job-name",
            "prefill",
            "--slurm-decode-job-name",
            "decode",
            "--slurm-port",
            "8000",
            "--slurm-bootstrap-port",
            "8998",
            "--slurm-user",
            "user",
            "--slurm-account",
            "account",
            "--slurm-partition",
            "partition",
        ],
        &[
            "--discovery-provider",
            "consul",
            "--consul-service",
            "worker",
            "--consul-address",
            "127.0.0.1:8500",
            "--consul-datacenter",
            "dc",
        ],
    ] {
        let flags = parse(&[args, &["--discovery-check-interval-secs", "13"]].concat())?;
        let interval = match flags.settings()?.expect("selected provider") {
            DiscoveryConfig::Kubernetes(config) => config.check_interval_secs,
            DiscoveryConfig::File(config) => {
                assert_eq!(config.path, Path::new("/run/workers.json"));
                config.check_interval_secs
            }
            DiscoveryConfig::Slurm(config) => {
                assert!(config.job_names.is_empty());
                assert_eq!(config.encode_job_names, ["encode"]);
                assert_eq!(config.prefill_job_names, ["prefill"]);
                assert_eq!(config.decode_job_names, ["decode"]);
                assert_eq!(config.port, 8000);
                assert_eq!(config.bootstrap_port, Some(8998));
                assert_eq!(config.user.as_deref(), Some("user"));
                assert_eq!(config.account.as_deref(), Some("account"));
                assert_eq!(config.partition.as_deref(), Some("partition"));
                config.check_interval_secs
            }
            DiscoveryConfig::Consul(config) => {
                assert_eq!(config.service, "worker");
                assert_eq!(config.address.as_deref(), Some("127.0.0.1:8500"));
                assert_eq!(config.datacenter.as_deref(), Some("dc"));
                config.check_interval_secs
            }
        };
        assert_eq!(interval, 13, "{args:?}");
    }
    let flags = parse(&[
        "--discovery-provider",
        "slurm",
        "--slurm-port",
        "8000",
        "--slurm-job-name",
        "worker",
        "--slurm-job-name",
        "another",
        "--discovery-check-interval-secs",
        "13",
    ])?;
    let Some(DiscoveryConfig::Slurm(config)) = flags.settings()? else {
        panic!("expected Slurm settings");
    };
    assert_eq!(config.job_names, ["worker", "another"]);
    assert_eq!(config.check_interval_secs, 13);
    Ok(())
}

#[test]
fn with_no_discovery_flag_there_are_no_settings() -> Result<(), Box<dyn Error>> {
    assert_eq!(parse(&[])?.settings()?, None);
    assert_eq!(
        parse(&["--service-discovery-namespace", "workers"])?.settings()?,
        None
    );
    assert!(parse(&[
        "--service-discovery",
        "--selector",
        "app=worker missing-equals"
    ])?
    .settings()
    .is_err());
    assert!(
        parse(&["--service-discovery", "--selector", "=missing-key"])?
            .settings()
            .is_err()
    );
    assert!(parse(&["--service-discovery", "--selector", " "])?
        .settings()
        .is_err());
    Ok(())
}

#[test]
fn the_roles_follow_the_selectors_and_job_names_given() -> Result<(), Box<dyn Error>> {
    assert_eq!(parse(&[])?.roles(), None);
    assert_eq!(parse(&["--encode-selector", "role=e"])?.roles(), None);
    assert_eq!(parse(&["--slurm-job-name", "worker"])?.roles(), None);
    assert_eq!(
        parse(&["--pd-disaggregation"])?.roles(),
        Some(Roles::PrefillDecode)
    );
    assert_eq!(
        parse(&["--epd-disaggregation"])?.roles(),
        Some(Roles::EncodePrefillDecode)
    );
    for (role, encoder) in [
        ("--prefill-selector", "--encode-selector"),
        ("--decode-selector", "--encode-selector"),
        ("--slurm-prefill-job-name", "--slurm-encode-job-name"),
        ("--slurm-decode-job-name", "--slurm-encode-job-name"),
    ] {
        assert_eq!(
            parse(&[role, "role=p"])?.roles(),
            Some(Roles::PrefillDecode)
        );
        assert_eq!(
            parse(&[role, "role=p", encoder, "role=e"])?.roles(),
            Some(Roles::EncodePrefillDecode)
        );
    }
    Ok(())
}

#[test]
fn the_defaults_are_the_gateways() -> Result<(), Box<dyn Error>> {
    let Some(DiscoveryConfig::Kubernetes(config)) =
        parse(&["--service-discovery", "--selector", "app=worker"])?.settings()?
    else {
        panic!("expected Kubernetes settings");
    };
    assert_eq!(config.port, 80);
    assert_eq!(config.kv_connector_annotation, "smg.ai/kv-connector");
    assert_eq!(config.kv_engine_id_annotation, "smg.ai/kv-engine-id");
    assert_eq!(config.pairing_protocol_label, "smg.ai/pairing-protocol");
    assert_eq!(config.check_interval_secs, 30);
    Ok(())
}

/// The three flags of a gateway's worker startup timing parse here under
/// the gateway's names, and each reaches the settings of a selected
/// provider. A start that states none of them waits as a gateway that
/// states none: for 1800 seconds, with no delay, a check every 30 seconds.
/// A timeout or a check interval of zero is refused under its flag, as a
/// gateway's validator refuses each. A delay of zero is the default.
#[test]
fn the_startup_timing_flags_are_the_gateways_and_reach_the_settings() -> Result<(), Box<dyn Error>>
{
    const FILE: [&str; 4] = [
        "--discovery-provider",
        "file",
        "--discovery-file",
        "workers.json",
    ];
    let configured = |more: &[&str]| -> Result<DiscoverySettings, Box<dyn Error>> {
        let flags = parse(&[&FILE[..], more].concat())?;
        Ok(flags.configured(|_| None)?.expect("a selected provider"))
    };
    let defaults = StartTiming {
        timeout_secs: 1800,
        delay_secs: 0,
        check_interval_secs: 30,
    };
    let stock = configured(&[])?;
    assert_eq!(stock.timing(), defaults);
    assert_eq!(StartTiming::default(), defaults);

    let seven = [
        (
            "--worker-startup-timeout-secs",
            StartTiming {
                timeout_secs: 7,
                ..defaults
            },
        ),
        (
            "--worker-startup-delay",
            StartTiming {
                delay_secs: 7,
                ..defaults
            },
        ),
        (
            "--worker-startup-check-interval",
            StartTiming {
                check_interval_secs: 7,
                ..defaults
            },
        ),
    ];
    for (flag, stated) in seven {
        let settings = configured(&[flag, "7"])?;
        assert_eq!(settings.timing(), stated, "{flag}");
        assert_ne!(settings, stock, "{flag}: the settings differ by it");
        assert!(parse(&[flag, "soon"]).is_err(), "{flag} takes a number");
    }
    let all = configured(&[
        "--worker-startup-timeout-secs",
        "600",
        "--worker-startup-delay",
        "20",
        "--worker-startup-check-interval",
        "5",
    ])?;
    let stated = StartTiming {
        timeout_secs: 600,
        delay_secs: 20,
        check_interval_secs: 5,
    };
    assert_eq!(all.timing(), stated);

    for flag in [
        "--worker-startup-timeout-secs",
        "--worker-startup-check-interval",
    ] {
        let refused = parse(&[&FILE[..], &[flag, "0"]].concat())?
            .configured(|_| None)
            .expect_err("a zero is refused");
        assert!(
            matches!(
                &refused,
                ConfigError::DiscoveryFlag { flag: named, reason }
                    if *named == flag && reason == "must be positive"
            ),
            "{refused:?}"
        );
    }
    assert_eq!(configured(&["--worker-startup-delay", "0"])?, stock);
    Ok(())
}

/// A startup delay or a check interval over one year is refused under its
/// flag, in words that name the bound. The bound itself is taken, by each
/// flag. The workflow engine adds each of the two to an instant, and that
/// sum panics where it overflows: so the most a number holds is refused
/// too. A gateway takes such a value under the same flag, and the
/// controller differs there.
///
/// The timeout keeps its range: no sum of the engine's own takes it, and a
/// job's wait stops at the most a wait holds. Of two flags a start states
/// wrongly, the first in the flags' order is refused.
#[test]
fn a_startup_delay_or_check_interval_over_one_year_is_refused() -> Result<(), Box<dyn Error>> {
    const FILE: [&str; 4] = [
        "--discovery-provider",
        "file",
        "--discovery-file",
        "workers.json",
    ];
    const YEAR: u64 = 31_536_000;
    const DELAY: &str = "--worker-startup-delay";
    const INTERVAL: &str = "--worker-startup-check-interval";
    assert_eq!(MAX_START_PAUSE_SECS, YEAR);
    let timing = |more: &[&str]| -> Result<Result<StartTiming, ConfigError>, Box<dyn Error>> {
        let flags = parse(&[&FILE[..], more].concat())?;
        let found = flags.configured(|_| None);
        Ok(found.map(|found| found.expect("a selected provider").timing()))
    };
    let stock = StartTiming::default();
    let (year, over, most) = (
        YEAR.to_string(),
        (YEAR + 1).to_string(),
        u64::MAX.to_string(),
    );
    let at_the_bound = [
        (
            DELAY,
            StartTiming {
                delay_secs: YEAR,
                ..stock
            },
        ),
        (
            INTERVAL,
            StartTiming {
                check_interval_secs: YEAR,
                ..stock
            },
        ),
    ];
    for (flag, stated) in at_the_bound {
        let taken = timing(&[flag, &year])?.expect("the bound itself is taken");
        assert_eq!(taken, stated, "{flag}");
        for beyond in [&over, &most] {
            let refused = timing(&[flag, beyond])?.expect_err("a value over one year");
            assert!(
                matches!(
                    &refused,
                    ConfigError::DiscoveryFlag { flag: named, reason }
                        if *named == flag && reason == "must be at most 31536000 (one year)"
                ),
                "{flag} {beyond}: {refused:?}"
            );
        }
    }
    let said = timing(&[DELAY, &over])?.expect_err("a value over one year");
    assert_eq!(
        said.to_string(),
        "--worker-startup-delay: must be at most 31536000 (one year)"
    );

    let longest = StartTiming {
        timeout_secs: u64::MAX,
        ..stock
    };
    let taken = timing(&["--worker-startup-timeout-secs", &most])?.expect("any timeout is taken");
    assert_eq!(taken, longest);

    for (more, first) in [
        ([DELAY, over.as_str(), INTERVAL, "0"], DELAY),
        ([INTERVAL, over.as_str(), DELAY, over.as_str()], DELAY),
        (
            ["--worker-startup-timeout-secs", "0", DELAY, over.as_str()],
            "--worker-startup-timeout-secs",
        ),
    ] {
        let refused = timing(&more)?.expect_err("two flags stated wrongly");
        assert!(
            matches!(&refused, ConfigError::DiscoveryFlag { flag, .. } if *flag == first),
            "{more:?}: {refused:?}"
        );
    }
    Ok(())
}

#[test]
fn the_key_is_read_only_for_a_selected_provider() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let missing = dir.path().join("missing");
    let env = |name: &str| match name {
        "SMG_API_KEY_FILE" => Some(missing.clone().into_os_string()),
        _ => None,
    };
    assert_eq!(parse(&[])?.configured(env)?, None);
    assert_eq!(
        parse(&["--service-discovery-namespace", "workers"])?.configured(env)?,
        None
    );
    assert!(matches!(
        parse(&["--selector", "app=worker"])?.configured(env),
        Err(ConfigError::DiscoveryFlag {
            flag: "--selector",
            ..
        })
    ));
    let error = parse(&[
        "--discovery-provider",
        "file",
        "--discovery-file",
        "workers.json",
    ])?
    .configured(env)
    .expect_err("the provider's key is read");
    assert!(matches!(
        error,
        ConfigError::DiscoveryFlag {
            flag: "--api-key-file",
            ..
        }
    ));
    Ok(())
}

#[test]
fn the_key_is_read_from_the_flag_the_environment_or_its_file_and_never_prints(
) -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let path = dir.path().join("key");
    let file = path.to_str().expect("a UTF-8 path");
    fs::write(&path, "  worker-file-secret\n")?;
    let from_env = |name: &str| match name {
        "SMG_API_KEY" => Some("  worker-env-secret\n".into()),
        _ => None,
    };
    let file_env = |name: &str| match name {
        "SMG_API_KEY_FILE" => Some(path.clone().into_os_string()),
        _ => None,
    };
    for (args, env, expected) in [
        (
            &["--api-key", "worker-flag-secret"][..],
            &from_env as &dyn Fn(&str) -> Option<OsString>,
            "worker-flag-secret",
        ),
        (&[][..], &from_env, "worker-env-secret"),
        (
            &["--api-key-file", file][..],
            &|_| None,
            "worker-file-secret",
        ),
        (&[][..], &file_env, "worker-file-secret"),
    ] {
        let provider = [
            "--discovery-provider",
            "file",
            "--discovery-file",
            "workers.json",
        ];
        let flags = parse(&[&provider[..], args].concat())?;
        let key = flags.credential_with_env(env)?.expect("key");
        assert_eq!(key.value(), expected);
        let flags_debug = format!("{flags:?}");
        assert!(
            !flags_debug.contains(expected),
            "flag debug exposed the key"
        );
        if args.first() == Some(&"--api-key") {
            assert!(flags_debug.contains("<redacted>"));
        }
        let mut config = valid();
        config.discovery = flags
            .settings()?
            .map(|settings| DiscoverySettings::new(settings, flags.roles(), Some(key)))
            .transpose()?;
        assert!(matches!(
            config.discovery.as_ref().map(DiscoverySettings::runtime),
            Some(RuntimeDiscoveryConfig::File(_))
        ));
        let config_debug = format!("{config:?}");
        assert!(config_debug.contains("<redacted>"));
        assert!(
            !config_debug.contains(expected),
            "configuration debug exposed the key"
        );
    }

    for error in [
        parse(&["--api-key", "worker-flag-secret", "--api-key-file", file])?
            .credential_with_env(|_| None),
        parse(&["--api-key-file", file])?.credential_with_env(from_env),
        parse(&["--api-key", "worker-flag-secret"])?.credential_with_env(file_env),
    ] {
        let error = error.expect_err("the key and the key file conflict");
        let text = error.to_string();
        assert!(text.contains("--api-key"));
        assert!(text.contains("--api-key-file"));
        assert!(!text.contains("worker-flag-secret"));
        assert!(!text.contains("worker-env-secret"));
    }

    for text in ["  \n", "first\nsecond\n"] {
        fs::write(&path, text)?;
        let error = parse(&["--api-key-file", file])?
            .credential_with_env(|_| None)
            .expect_err("the file needs one key");
        assert!(error.to_string().contains("--api-key-file"));
        assert!(!error.to_string().contains("first"));
    }
    assert!(parse(&["--api-key", " "])?
        .credential_with_env(|_| None)
        .is_err());
    assert!(parse(&[])?.credential_with_env(|_| None)?.is_none());
    Ok(())
}

/// The files of the client identity are read for a selected provider. The
/// certificate and its key make one PEM, the certificate first, each part
/// ending its line. Each CA file holds a certificate and is kept as it
/// stands, and several come with one flag or with the flag again. No PEM
/// prints.
#[test]
fn the_client_identity_is_read_from_its_files_and_never_prints() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let file = |name: &str, content: &str| -> Result<String, Box<dyn Error>> {
        let path = dir.path().join(name);
        fs::write(&path, content)?;
        Ok(path.to_str().expect("a UTF-8 path").to_owned())
    };
    let cert = file("client.pem", "CERTIFICATE-PEM")?;
    let key = file("client-key.pem", "KEY-PEM\n")?;
    let (first_ca, second_ca) = (Authority::mint("first").pem, Authority::mint("second").pem);
    let first = file("ca.pem", &first_ca)?;
    let second = file("other-ca.pem", &second_ca)?;
    let manifest = file("workers.json", "{}")?;
    let flags = parse(&[
        "--discovery-provider",
        "file",
        "--discovery-file",
        &manifest,
        "--client-cert-path",
        &cert,
        "--client-key-path",
        &key,
        "--ca-cert-paths",
        &first,
        &second,
        "--ca-cert-paths",
        &first,
    ])?;
    let dial = flags.client_tls()?;
    assert_eq!(dial.identity(), Some(&b"CERTIFICATE-PEM\nKEY-PEM\n"[..]));
    let authorities = [
        first_ca.as_bytes(),
        second_ca.as_bytes(),
        first_ca.as_bytes(),
    ];
    assert_eq!(dial.ca_certificates(), authorities);
    assert_eq!(dial.flag(), "--client-cert-path");

    let settings = flags.configured(|_| None)?;
    let text = format!("{dial:?} {settings:?}");
    for pem in ["CERTIFICATE-PEM", "KEY-PEM", "BEGIN CERTIFICATE"] {
        assert!(!text.contains(pem), "{text}");
    }
    assert!(text.contains("identity: true"), "{text}");
    assert!(text.contains("ca_certificates: 3"), "{text}");

    let alone = parse(&["--service-discovery", "--ca-cert-paths", &first])?.client_tls()?;
    assert!(alone.identity().is_none() && !alone.is_empty());
    assert_eq!(alone.flag(), "--ca-cert-paths");
    assert!(parse(&["--service-discovery"])?.client_tls()?.is_empty());
    Ok(())
}

/// A certificate and its key come together: one alone is refused under the
/// flag that is missing. A file that cannot be read and an empty one are
/// refused under the flag that names them, with the path and no content.
#[test]
fn a_client_identity_is_refused_without_its_other_half_or_its_file() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let path = |name: &str| {
        let path = dir.path().join(name);
        path.to_str().expect("a UTF-8 path").to_owned()
    };
    let (cert, key) = (path("client.pem"), path("client-key.pem"));
    let (empty, missing) = (path("empty.pem"), path("missing.pem"));
    let authority = path("ca.pem");
    fs::write(&cert, "CERTIFICATE-PEM\n")?;
    fs::write(&key, "KEY-PEM\n")?;
    fs::write(&empty, " \n")?;
    fs::write(&authority, Authority::mint("authority").pem)?;
    for (given, flag) in [
        (vec!["--client-cert-path", &cert], "--client-key-path"),
        (vec!["--client-key-path", &key], "--client-cert-path"),
        (
            vec!["--client-cert-path", &missing, "--client-key-path", &key],
            "--client-cert-path",
        ),
        (
            vec!["--client-cert-path", &cert, "--client-key-path", &missing],
            "--client-key-path",
        ),
        (
            vec!["--ca-cert-paths", &authority, &missing],
            "--ca-cert-paths",
        ),
        (vec!["--ca-cert-paths", &empty], "--ca-cert-paths"),
    ] {
        let mut args = vec!["--discovery-provider", "file", "--discovery-file", "w.json"];
        args.extend(given.iter().copied());
        let refused = parse(&args)?.configured(|_| None);
        let error = refused.expect_err("the identity is refused");
        assert!(
            matches!(&error, ConfigError::DiscoveryFlag { flag: at, .. } if *at == flag),
            "{args:?}: {error:?}"
        );
        assert!(!error.to_string().contains("PEM"), "{error}");
    }
    Ok(())
}

/// A CA file is held to its kind where it is read. One that holds no
/// certificate is refused under its flag, with its path, and so is one
/// with a certificate that does not read: beside an identity too, whose
/// files are sound. The refusal holds nothing of the file. A bundle of
/// whole certificates is kept as it stands, with the text between them.
#[test]
fn a_ca_file_is_held_to_whole_certificates_and_refused_with_its_path() -> Result<(), Box<dyn Error>>
{
    let dir = tempdir()?;
    let path = |name: &str| {
        let path = dir.path().join(name);
        path.to_str().expect("a UTF-8 path").to_owned()
    };
    let authority = Authority::mint("authority");
    let (client, key) = authority.issue("client");
    let whole = authority.pem.as_bytes();
    let der = CertificateDer::from_pem_slice(whole)?;
    let cut = &whole[..whole.len() / 2];
    let none = "the file holds no certificate";
    let unread = "a certificate of the file does not read";
    let files: [(&str, Vec<u8>, &str); 6] = [
        ("text.pem", b"no certificate stands here\n".to_vec(), none),
        ("key.pem", key.clone().into_bytes(), none),
        ("ca.der", der.to_vec(), none),
        ("cut.pem", cut.to_vec(), unread),
        (
            "other.pem",
            b"-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n".to_vec(),
            unread,
        ),
        ("bundle.pem", [whole, cut].concat(), unread),
    ];
    let (cert_path, key_path) = (path("client.pem"), path("client-key.pem"));
    fs::write(&cert_path, &client)?;
    fs::write(&key_path, &key)?;
    let identity = [
        "--client-cert-path",
        &cert_path,
        "--client-key-path",
        &key_path,
    ];
    for (name, content, reason) in &files {
        let file = path(name);
        fs::write(&file, content)?;
        for beside in [&[][..], &identity[..]] {
            let mut args = vec!["--discovery-provider", "file", "--discovery-file", "w.json"];
            args.extend(beside);
            args.extend(["--ca-cert-paths", &file]);
            let refused = parse(&args)?.configured(|_| None);
            let error = refused.expect_err("the CA file is refused");
            assert!(
                matches!(&error, ConfigError::DiscoveryFlag { flag, .. } if *flag == "--ca-cert-paths"),
                "{args:?}: {error:?}"
            );
            let text = error.to_string();
            assert!(text.contains(&file) && text.contains(reason), "{text}");
            assert!(!text.contains("BEGIN") && !text.contains("AAAA"), "{text}");
        }
    }

    let other = Authority::mint("other").pem;
    let bundle = format!("the first\n{}\nand the second\n{other}", authority.pem);
    let file = path("whole.pem");
    fs::write(&file, &bundle)?;
    let kept = parse(&["--service-discovery", "--ca-cert-paths", &file])?.client_tls()?;
    assert_eq!(kept.ca_certificates(), [bundle.as_bytes()]);
    Ok(())
}

#[test]
fn a_ca_file_with_bad_pem_framing_is_refused_with_its_path() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let path = |name: &str| {
        let path = dir.path().join(name);
        path.to_str().expect("a UTF-8 path").to_owned()
    };
    let authority = Authority::mint("framing");
    let (client, key) = authority.issue("client");
    let (cert_path, key_path) = (path("client.pem"), path("client-key.pem"));
    fs::write(&cert_path, &client)?;
    fs::write(&key_path, &key)?;
    let identity = [
        "--client-cert-path",
        &cert_path,
        "--client-key-path",
        &key_path,
    ];
    let bad = path("non-utf8-ca.pem");
    fs::write(&bad, [authority.pem.as_bytes(), b"\xff\n"].concat())?;

    for beside in [&[][..], &identity[..]] {
        let mut args = vec!["--discovery-provider", "file", "--discovery-file", "w.json"];
        args.extend(beside);
        args.extend(["--ca-cert-paths", &bad]);
        let error = parse(&args)?
            .configured(|_| None)
            .expect_err("non-UTF-8 CA PEM must be refused at read_ca");
        assert!(
            matches!(&error, ConfigError::DiscoveryFlag { flag, .. } if *flag == "--ca-cert-paths"),
            "{args:?}: {error:?}"
        );
        let text = error.to_string();
        assert!(
            text.contains(&bad),
            "refusal must name the CA file path: {text}"
        );
        assert!(
            !text.contains("CA bundle #"),
            "refusal must not report a 0-based bundle index: {text}"
        );
    }
    Ok(())
}

#[test]
fn pd_and_epd_disaggregation_select_file_and_provider_roles() -> Result<(), Box<dyn Error>> {
    let file = [
        "--discovery-provider",
        "file",
        "--discovery-file",
        "workers.json",
    ];
    let regular = parse(&file)?
        .configured(|_| None)?
        .expect("regular discovery settings");
    let pd = parse(&[&file[..], &["--pd-disaggregation"]].concat())?
        .configured(|_| None)?
        .expect("pd discovery settings");
    let epd = parse(&[&file[..], &["--epd-disaggregation"]].concat())?
        .configured(|_| None)?
        .expect("epd discovery settings");
    assert_ne!(regular, pd);
    assert_ne!(pd, epd);
    assert_ne!(regular, epd);
    assert_eq!(
        parse(&[&file[..], &["--pd-disaggregation"]].concat())?.roles(),
        Some(Roles::PrefillDecode)
    );
    assert_eq!(
        parse(&[&file[..], &["--epd-disaggregation"]].concat())?.roles(),
        Some(Roles::EncodePrefillDecode)
    );
    assert!(
        parse(&[&file[..], &["--pd-disaggregation", "--epd-disaggregation"]].concat()).is_err()
    );

    for (valid, expected_roles) in [
        (
            &[
                "--discovery-provider",
                "kubernetes",
                "--pd-disaggregation",
                "--prefill-selector",
                "role=p",
                "--decode-selector",
                "role=d",
            ][..],
            Roles::PrefillDecode,
        ),
        (
            &[
                "--service-discovery",
                "--pd-disaggregation",
                "--prefill-selector",
                "role=p",
                "--decode-selector",
                "role=d",
            ],
            Roles::PrefillDecode,
        ),
        (
            &[
                "--discovery-provider",
                "kubernetes",
                "--epd-disaggregation",
                "--encode-selector",
                "role=e",
                "--prefill-selector",
                "role=p",
                "--decode-selector",
                "role=d",
            ],
            Roles::EncodePrefillDecode,
        ),
        (
            &[
                "--service-discovery",
                "--epd-disaggregation",
                "--encode-selector",
                "role=e",
                "--prefill-selector",
                "role=p",
                "--decode-selector",
                "role=d",
            ],
            Roles::EncodePrefillDecode,
        ),
        (
            &[
                "--discovery-provider",
                "slurm",
                "--pd-disaggregation",
                "--slurm-prefill-job-name",
                "pf",
                "--slurm-decode-job-name",
                "dc",
                "--slurm-port",
                "8000",
            ],
            Roles::PrefillDecode,
        ),
        (
            &[
                "--discovery-provider",
                "slurm",
                "--epd-disaggregation",
                "--slurm-encode-job-name",
                "enc",
                "--slurm-prefill-job-name",
                "pf",
                "--slurm-decode-job-name",
                "dc",
                "--slurm-port",
                "8000",
            ],
            Roles::EncodePrefillDecode,
        ),
    ] {
        let flags = parse(valid)?;
        assert_eq!(flags.roles(), Some(expected_roles), "{valid:?}");
        assert!(flags.configured(|_| None)?.is_some(), "{valid:?}");
    }

    for flag in ["--pd-disaggregation", "--epd-disaggregation"] {
        let error = parse(&[flag])?
            .settings()
            .expect_err("role flag needs a discovery provider");
        assert!(
            matches!(&error, ConfigError::DiscoveryFlag { flag: named, reason }
                if *named == flag && reason == "needs a discovery provider"),
            "{flag}: {error:?}"
        );
    }

    for k8s_conflict in [
        &[
            "--discovery-provider",
            "kubernetes",
            "--pd-disaggregation",
            "--encode-selector",
            "role=e",
            "--prefill-selector",
            "role=p",
            "--decode-selector",
            "role=d",
        ][..],
        &[
            "--service-discovery",
            "--pd-disaggregation",
            "--encode-selector",
            "role=e",
            "--prefill-selector",
            "role=p",
            "--decode-selector",
            "role=d",
        ],
    ] {
        let conflict = parse(k8s_conflict)?
            .configured(|_| None)
            .expect_err("--encode-selector contradicts --pd-disaggregation");
        assert!(
            matches!(
                &conflict,
                ConfigError::DiscoveryFlag {
                    flag: "--encode-selector",
                    reason,
                } if reason == "applies to --epd-disaggregation, not --pd-disaggregation"
            ),
            "{k8s_conflict:?}: {conflict:?}"
        );
    }
    for slurm_conflict in [
        &[
            "--discovery-provider",
            "slurm",
            "--slurm-port",
            "8000",
            "--pd-disaggregation",
            "--slurm-encode-job-name",
            "e",
            "--slurm-prefill-job-name",
            "p",
        ][..],
        &[
            "--discovery-provider",
            "slurm",
            "--slurm-port",
            "8000",
            "--pd-disaggregation",
            "--slurm-encode-job-name",
            "e",
            "--slurm-prefill-job-name",
            "p",
            "--slurm-decode-job-name",
            "d",
        ],
    ] {
        let flags = parse(slurm_conflict)?;
        assert_eq!(
            flags.roles(),
            Some(Roles::PrefillDecode),
            "{slurm_conflict:?}"
        );
        let error = flags
            .configured(|_| None)
            .expect_err("--pd-disaggregation must beat --slurm-encode-job-name");
        assert!(
            matches!(
                &error,
                ConfigError::DiscoveryFlag {
                    flag: "--discovery-provider",
                    reason,
                } if reason.contains("PD mode has no regular or encode workers")
            ),
            "{slurm_conflict:?}: {error:?}"
        );
    }
    let missing_encode = parse(&[
        "--discovery-provider",
        "kubernetes",
        "--epd-disaggregation",
        "--prefill-selector",
        "role=p",
        "--decode-selector",
        "role=d",
    ])?
    .configured(|_| None)
    .expect_err("EPD mode requires --encode-selector");
    assert!(
        matches!(
            &missing_encode,
            ConfigError::DiscoveryFlag {
                flag: "--discovery-provider",
                ..
            }
        ),
        "{missing_encode:?}"
    );
    Ok(())
}

#[test]
fn pd_and_epd_disaggregation_select_consul_roles() -> Result<(), Box<dyn Error>> {
    use std::{env, process::Command};

    const NAME: &str = "service::controller::workers::discovery::flags::tests::pd_and_epd_disaggregation_select_consul_roles";
    const ALONE: &str = "SMG_TEST_CONSUL_ROLES";
    if env::var_os(ALONE).is_none() {
        let child = Command::new(env::current_exe().expect("this test binary"))
            .args(["--exact", NAME, "--nocapture"])
            .env_clear()
            .env(ALONE, "1")
            .output()
            .expect("an isolated Consul environment");
        let stdout = String::from_utf8_lossy(&child.stdout);
        let stderr = String::from_utf8_lossy(&child.stderr);
        assert!(
            child.status.success() && stdout.contains("1 passed"),
            "{stdout}{stderr}"
        );
        return Ok(());
    }

    let provider = ["--discovery-provider", "consul", "--consul-service", "w"];
    let regular = parse(&provider)?
        .configured(|_| None)?
        .expect("regular discovery settings");
    let pd = parse(&[&provider[..], &["--pd-disaggregation"]].concat())?
        .configured(|_| None)?
        .expect("pd discovery settings");
    let epd = parse(&[&provider[..], &["--epd-disaggregation"]].concat())?
        .configured(|_| None)?
        .expect("epd discovery settings");
    assert_ne!(regular, pd);
    assert_ne!(pd, epd);
    assert_ne!(regular, epd);
    assert_eq!(
        parse(&[&provider[..], &["--pd-disaggregation"]].concat())?.roles(),
        Some(Roles::PrefillDecode)
    );
    assert_eq!(
        parse(&[&provider[..], &["--epd-disaggregation"]].concat())?.roles(),
        Some(Roles::EncodePrefillDecode)
    );
    assert!(parse(
        &[
            &provider[..],
            &["--pd-disaggregation", "--epd-disaggregation"]
        ]
        .concat()
    )
    .is_err());
    Ok(())
}

#[test]
fn kubernetes_selectors_are_refused_outside_kubernetes_discovery() -> Result<(), Box<dyn Error>> {
    const KUBERNETES: &str =
        "applies only to --discovery-provider kubernetes or --service-discovery";
    const ROLE_HINT: &str = "applies only to --discovery-provider kubernetes or --service-discovery; --pd-disaggregation or --epd-disaggregation selects the roles";
    let providers: [&[&str]; 4] = [
        &[],
        &[
            "--discovery-provider",
            "file",
            "--discovery-file",
            "workers.json",
        ],
        &[
            "--discovery-provider",
            "slurm",
            "--slurm-job-name",
            "worker",
            "--slurm-port",
            "8000",
        ],
        &["--discovery-provider", "consul", "--consul-service", "w"],
    ];
    for provider in providers {
        for (flag, value, expected_reason) in [
            ("--selector", "app=worker", KUBERNETES),
            ("--encode-selector", "role=e", ROLE_HINT),
            ("--prefill-selector", "role=p", ROLE_HINT),
            ("--decode-selector", "role=d", ROLE_HINT),
        ] {
            let args = [provider, &[flag, value]].concat();
            let error = parse(&args)?
                .configured(|_| None)
                .expect_err("selector must be refused outside Kubernetes discovery");
            assert!(
                matches!(
                    &error,
                    ConfigError::DiscoveryFlag { flag: named, reason }
                        if *named == flag && reason == expected_reason
                ),
                "{args:?}: {error:?}"
            );
        }
    }
    Ok(())
}

#[test]
fn bare_kubernetes_selector_flags_are_refused() {
    let providers: [&[&str]; 5] = [
        &[],
        &["--service-discovery"],
        &[
            "--discovery-provider",
            "file",
            "--discovery-file",
            "workers.json",
        ],
        &[
            "--discovery-provider",
            "slurm",
            "--slurm-job-name",
            "worker",
            "--slurm-port",
            "8000",
        ],
        &["--discovery-provider", "consul", "--consul-service", "w"],
    ];
    for flag in [
        "--selector",
        "--encode-selector",
        "--prefill-selector",
        "--decode-selector",
    ] {
        for provider in providers {
            let bare = [provider, &[flag]].concat();
            assert!(
                parse(&bare).is_err(),
                "bare {flag} must be refused: {bare:?}"
            );
        }
        assert!(
            parse(&[
                flag,
                "--discovery-provider",
                "file",
                "--discovery-file",
                "workers.json",
            ])
            .is_err(),
            "bare {flag} before provider flag must be refused"
        );
    }
}

#[test]
fn kubernetes_regular_selector_is_refused_with_disaggregated_roles() -> Result<(), Box<dyn Error>> {
    const EXPECTED: &str =
        "applies only to regular discovery; put shared labels on each role selector";
    for args in [
        &[
            "--service-discovery",
            "--pd-disaggregation",
            "--selector",
            "app=llm",
            "--prefill-selector",
            "role=p",
            "--decode-selector",
            "role=d",
        ][..],
        &[
            "--discovery-provider",
            "kubernetes",
            "--epd-disaggregation",
            "--selector",
            "app=llm",
            "--encode-selector",
            "role=e",
            "--prefill-selector",
            "role=p",
            "--decode-selector",
            "role=d",
        ],
        &[
            "--service-discovery",
            "--selector",
            "pool=blue",
            "--prefill-selector",
            "role=p",
            "--decode-selector",
            "role=d",
        ],
        &[
            "--discovery-provider",
            "kubernetes",
            "--selector",
            "pool=blue",
            "--encode-selector",
            "role=e",
            "--prefill-selector",
            "role=p",
            "--decode-selector",
            "role=d",
        ],
    ] {
        let error = parse(args)?
            .configured(|_| None)
            .expect_err("--selector must be refused in disaggregated mode");
        assert!(
            matches!(
                &error,
                ConfigError::DiscoveryFlag { flag: "--selector", reason } if reason == EXPECTED
            ),
            "{args:?}: {error:?}"
        );
    }

    let slurm_error = parse(&[
        "--service-discovery",
        "--selector",
        "app=worker",
        "--slurm-prefill-job-name",
        "pf",
    ])?
    .configured(|_| None)
    .expect_err("Slurm flag under Kubernetes must still be refused under its own flag");
    assert!(
        matches!(
            &slurm_error,
            ConfigError::DiscoveryFlag {
                flag: "--slurm-prefill-job-name",
                ..
            }
        ),
        "{slurm_error:?}"
    );
    Ok(())
}

#[test]
fn kubernetes_encode_selector_alone_is_refused() -> Result<(), Box<dyn Error>> {
    const EXPECTED: &str =
        "selects no roles alone; give --epd-disaggregation with --prefill-selector and --decode-selector";
    for args in [
        &["--service-discovery", "--encode-selector", "role=e"][..],
        &[
            "--discovery-provider",
            "kubernetes",
            "--encode-selector",
            "role=e",
        ],
        &[
            "--service-discovery",
            "--selector",
            "pool=blue",
            "--encode-selector",
            "role=e",
        ],
        &[
            "--discovery-provider",
            "kubernetes",
            "--selector",
            "app=llm",
            "--encode-selector",
            "role=e",
        ],
    ] {
        let error = parse(args)?
            .configured(|_| None)
            .expect_err("standalone --encode-selector must be refused");
        assert!(
            matches!(
                &error,
                ConfigError::DiscoveryFlag { flag: "--encode-selector", reason }
                    if reason == EXPECTED
            ),
            "{args:?}: {error:?}"
        );
    }
    Ok(())
}
