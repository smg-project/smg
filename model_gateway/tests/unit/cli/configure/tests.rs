use std::{borrow::Cow, fs, path::Path};

use clap::Parser;
use smg_grand_central::document::{PolicySpec, RoutingSettingsError, SpecError, PRESETS};
use smg_worker::identity::basic::ConnectionMode;

use super::{
    super::{url_port::CommandLine, Cli, CliArgs},
    PolicySpecPrint,
};
use crate::config::{
    test_support::{with_flag_limits, with_limits},
    validation::ConfigValidator,
    RouterConfig, RoutingMode,
};

type Urls = Vec<(String, Option<u16>)>;

fn parsed(argv: &[String]) -> Result<(CliArgs, Urls, Urls), String> {
    let line = CommandLine::split(argv);
    let cli = Cli::try_parse_from(line.clap_args).map_err(|err| err.to_string())?;
    let args = cli.launch_args().map_err(|err| err.to_string())?;
    Ok((args, line.prefill_urls, line.encode_urls))
}

fn router_config(argv: &[String]) -> Result<RouterConfig, String> {
    let (args, prefill_urls, encode_urls) = parsed(argv)?;
    args.to_router_config(prefill_urls, encode_urls)
        .map_err(|err| err.to_string())
}

fn routed(argv: &[String]) -> Result<Converted, String> {
    let (args, prefill_urls, encode_urls) = parsed(argv)?;
    let config = args
        .routing_config(prefill_urls, encode_urls)
        .map_err(|refused| format!("the routing part of {argv:?} is refused: {refused}"))?;
    Ok(config.policy_document())
}

#[test]
fn every_routing_default_means_the_plain_document_but_the_policy() {
    for (flags, mode) in [
        (&[][..], RouterConfig::default().mode),
        (
            &["--pd-disaggregation"][..],
            RoutingMode::PrefillDecode {
                prefill_urls: vec![],
                decode_urls: vec![],
                prefill_policy: None,
                decode_policy: None,
            },
        ),
        (
            &["--epd-disaggregation"][..],
            RoutingMode::EncodePrefillDecode {
                encode_urls: vec![],
                prefill_urls: vec![],
                decode_urls: vec![],
                encode_policy: None,
                prefill_policy: None,
                decode_policy: None,
            },
        ),
        (
            &["--backend", "openai"][..],
            RoutingMode::OpenAI {
                worker_urls: vec![],
            },
        ),
        (
            &["--backend", "anthropic"][..],
            RoutingMode::Anthropic {
                worker_urls: vec![],
            },
        ),
        (
            &["--backend", "gemini"][..],
            RoutingMode::Gemini {
                worker_urls: vec![],
            },
        ),
    ] {
        let argv: Vec<String> = ["smg", "--policy-spec", "routing.yaml"]
            .into_iter()
            .chain(flags.iter().copied())
            .map(str::to_owned)
            .collect();
        let (args, prefill_urls, encode_urls) = parsed(&argv).expect("the binary takes the line");
        let mut config = args
            .routing_config(prefill_urls, encode_urls)
            .expect("the routing configuration");
        let plain = RouterConfig {
            mode,
            ..RouterConfig::default()
        };
        assert_eq!(config.mode_type(), plain.mode_type(), "{flags:?}");
        match plain.policy_document() {
            Ok(document) => {
                config.policy_spec = Some(document.clone());
                assert_eq!(config.policy_document_in_force(), Ok(document), "{flags:?}");
            }
            Err(refusal) => assert_eq!(config.policy_document(), Err(refusal), "{flags:?}"),
        }
    }
}

#[test]
fn the_banner_names_the_spec_where_one_decides() {
    for (flags, line) in [
        (
            &["--policy-spec", "routing.yaml"][..],
            "Policy: spec routing.yaml",
        ),
        (&[][..], "Policy: cache_aware"),
    ] {
        let argv: Vec<String> = std::iter::once("smg")
            .chain(flags.iter().copied())
            .map(str::to_owned)
            .collect();
        let (args, ..) = parsed(&argv).expect("the binary takes the line");
        assert_eq!(args.policy_line(), line, "{flags:?}");
    }
}

/// `--grand-central-address` reaches the router configuration as it was
/// typed, and a line without it puts the gateway under no controller. The
/// binary refuses the address beside the switch off and beside a worker
/// URL, each under the address's own field.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn the_controllers_address_reaches_the_router_configuration() {
    let line = |flags: &[&str]| -> Vec<String> {
        std::iter::once("smg")
            .chain(flags.iter().copied())
            .map(str::to_owned)
            .collect()
    };
    let under = [
        "--grand-central",
        "on",
        "--grand-central-address",
        "controller:30100",
    ];
    let config = router_config(&line(&under)).expect("the binary takes the line");
    assert_eq!(
        config.grand_central_address.as_deref(),
        Some("controller:30100")
    );
    assert!(config.enable_igw);
    let wait = ["--grand-central-answer-wait-ms", "50"];
    let launch = [&["launch"][..], &under, &wait].concat();
    let config = router_config(&line(&launch)).expect("a gateway under a controller");
    assert_eq!(config.grand_central_answer_wait_ms, 50);
    let config = router_config(&line(&under[..2])).expect("the binary takes the line");
    assert_eq!(config.grand_central_address, None);
    assert!(!config.enable_igw);

    let off_line = [&["--grand-central", "off"][..], &under[2..]].concat();
    let off = router_config(&line(&off_line)).expect_err("the switch is off");
    assert!(
        off.contains("grand_central_address") && off.contains("--grand-central on"),
        "{off}"
    );
    let listed = [&under[..], &["--worker-urls", "http://worker:8000"]].concat();
    let listed = router_config(&line(&listed)).expect_err("a worker URL beside the address");
    assert!(
        listed.contains("grand_central_address") && listed.contains("--worker-urls"),
        "{listed}"
    );
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn a_controllers_address_refuses_zmq_flags_and_urls() {
    let line = |flags: &[&str]| -> Vec<String> {
        std::iter::once("smg")
            .chain(flags.iter().copied())
            .map(str::to_owned)
            .collect()
    };
    let under = [
        "--grand-central",
        "on",
        "--grand-central-address",
        "controller:30100",
    ];
    for (flags, expected) in [
        (
            &["--worker-urls", "ipc:///tmp/smg-zmq/engine.ipc"][..],
            "ipc:// or tcp:// worker URL",
        ),
        (
            &["--worker-urls", "tcp://127.0.0.1:5555"][..],
            "ipc:// or tcp:// worker URL",
        ),
        (
            &[
                "--worker-urls",
                "grpc://worker:50051",
                "ipc:///tmp/smg-zmq/engine.ipc",
            ][..],
            "ipc:// or tcp:// worker URL",
        ),
        (
            &[
                "--pd-disaggregation",
                "--prefill",
                "ipc:///tmp/smg-zmq/prefill.ipc",
                "--decode",
                "http://decode:8000",
            ][..],
            "ipc:// or tcp:// worker URL",
        ),
        (&["--zmq-engine-count", "2"][..], "--zmq-engine-count"),
        (
            &["--decode-zmq-engine-count", "2"][..],
            "--decode-zmq-engine-count",
        ),
        (
            &["--zmq-startup-timeout-secs", "600"][..],
            "--zmq-startup-timeout-secs",
        ),
    ] {
        let argv = line(&[&under[..], flags].concat());
        let refused = router_config(&argv).expect_err("ZMQ settings beside controller address");
        assert!(
            refused.contains("grand_central_address")
                && refused.contains("ZMQ")
                && refused.contains(expected),
            "{flags:?}: {refused}"
        );
    }

    let in_process = router_config(&line(&[
        "--grand-central",
        "on",
        "--worker-urls",
        "ipc:///tmp/smg-zmq/engine.ipc",
        "--zmq-engine-count",
        "2",
        "--zmq-startup-timeout-secs",
        "600",
    ]))
    .expect("in-process Grand Central accepts ZMQ flags");
    assert_eq!(in_process.grand_central_address, None);
    assert_eq!(in_process.zmq_engine_count, Some(2));
    assert_eq!(in_process.zmq_startup_timeout_secs, 600);
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn explicit_default_zmq_startup_timeout_is_refused_beside_controller_address() {
    let line = |flags: &[&str]| -> Vec<String> {
        std::iter::once("smg")
            .chain(flags.iter().copied())
            .map(str::to_owned)
            .collect()
    };
    let under = [
        "--grand-central",
        "on",
        "--grand-central-address",
        "controller:30100",
    ];
    let omitted = router_config(&line(&under)).expect("omitted ZMQ timeout passes");
    assert_eq!(omitted.zmq_startup_timeout_secs, 3600);

    let explicit = router_config(&line(
        &[&under[..], &["--zmq-startup-timeout-secs", "3600"]].concat(),
    ))
    .expect_err("explicit 3600 beside controller address must be refused");
    assert!(
        explicit.contains("grand_central_address")
            && explicit.contains("ZMQ")
            && explicit.contains("--zmq-startup-timeout-secs"),
        "{explicit}"
    );

    let off = router_config(&line(&[
        "--grand-central-address",
        "controller:30100",
        "--zmq-startup-timeout-secs",
        "3600",
    ]))
    .expect_err("controller without --grand-central on still reports the switch");
    assert!(
        off.contains("grand_central_address") && off.contains("--grand-central on"),
        "{off}"
    );

    let in_process = router_config(&line(&[
        "--grand-central",
        "on",
        "--worker-urls",
        "ipc:///tmp/smg-zmq/engine.ipc",
        "--zmq-startup-timeout-secs",
        "3600",
    ]))
    .expect("in-process Grand Central accepts explicit 3600");
    assert_eq!(in_process.zmq_startup_timeout_secs, 3600);
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn controller_address_refuses_worker_urls_discarded_by_routing_mode() {
    let line = |flags: &[&str]| -> Vec<String> {
        std::iter::once("smg")
            .chain(flags.iter().copied())
            .map(str::to_owned)
            .collect()
    };
    let under = [
        "--grand-central",
        "on",
        "--grand-central-address",
        "controller:30100",
    ];
    for flags in [
        &[
            "--pd-disaggregation",
            "--worker-urls",
            "ipc:///tmp/smg-zmq/engine.ipc",
        ][..],
        &[
            "--epd-disaggregation",
            "--worker-urls",
            "ipc:///tmp/smg-zmq/engine.ipc",
        ][..],
        &[
            "--epd-disaggregation",
            "--backend",
            "sglang",
            "--worker-urls",
            "ipc:///tmp/smg-zmq/engine.ipc",
        ][..],
        &[
            "--pd-disaggregation",
            "--prefill",
            "http://prefill:8000",
            "--worker-urls",
            "ipc:///tmp/smg-zmq/engine.ipc",
        ][..],
        &["--prefill", "ipc:///tmp/smg-zmq/prefill.ipc"][..],
        &["--encode", "tcp://127.0.0.1:5555"][..],
        &["--decode", "ipc:///tmp/smg-zmq/decode.ipc"][..],
    ] {
        let refused = router_config(&line(&[&under[..], flags].concat()))
            .expect_err("discarded ZMQ worker URL beside controller address must be refused");
        assert!(
            refused.contains("grand_central_address")
                && refused.contains("ZMQ")
                && refused.contains("ipc:// or tcp:// worker URL"),
            "{flags:?}: {refused}"
        );
    }

    let http_discarded = router_config(&line(
        &[
            &under[..],
            &["--pd-disaggregation", "--worker-urls", "http://worker:8000"],
        ]
        .concat(),
    ))
    .expect_err("discarded HTTP worker URL beside controller address must be refused");
    assert!(
        http_discarded.contains("grand_central_address")
            && http_discarded.contains("--worker-urls")
            && !http_discarded.contains("ZMQ"),
        "{http_discarded}"
    );
}

#[test]
fn the_controller_answer_wait_reaches_both_configurations() {
    let flag = "--grand-central-answer-wait-ms";
    for (line, expected) in [
        (vec!["smg"], 5),
        (vec!["smg", flag, "1"], 1),
        (vec!["smg", "launch", flag, "50"], 50),
    ] {
        let argv: Vec<_> = line.into_iter().map(str::to_owned).collect();
        let (args, prefill, encode) = parsed(&argv).expect("a valid wait");
        let routing = args.routing_config(vec![], vec![]).expect("routing");
        let server = args.configure(prefill, encode).expect("a valid start");
        assert_eq!(routing.grand_central_answer_wait_ms, expected);
        assert_eq!(server.router_config.grand_central_answer_wait_ms, expected);
    }
}

#[test]
fn the_controller_answer_wait_refusal_names_the_range() {
    let flag = "--grand-central-answer-wait-ms";
    for value in ["-1", "0", "51", "1.5", "1_0", "18446744073709551615"] {
        let argv = ["smg", flag, value].map(str::to_owned);
        let refusal = router_config(&argv).expect_err("the wait is out of range");
        assert!(refusal.contains(flag), "{refusal}");
        assert!(refusal.contains("1 to 50"), "{refusal}");
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn the_root_of_the_controllers_dial_reaches_the_router_configuration() {
    let line = |flags: &[&str]| -> Vec<String> {
        std::iter::once("smg")
            .chain(flags.iter().copied())
            .map(str::to_owned)
            .collect()
    };
    let under = [
        "--grand-central",
        "on",
        "--grand-central-address",
        "controller:30100",
        "--grand-central-ca-cert-path",
        "/etc/smg/controller/ca.crt",
    ];
    let config = router_config(&line(&under)).expect("the binary takes the line");
    assert_eq!(
        config.grand_central_ca_cert_path.as_deref(),
        Some("/etc/smg/controller/ca.crt")
    );
    let config = router_config(&line(&under[..4])).expect("the binary takes the line");
    assert_eq!(config.grand_central_ca_cert_path, None);

    let alone = [&under[..2], &under[4..]].concat();
    let alone = router_config(&line(&alone)).expect_err("a root and no controller");
    assert!(
        alone.contains("grand_central_ca_cert_path") && alone.contains("--grand-central-address"),
        "{alone}"
    );

    let mtls = [
        "--grand-central",
        "on",
        "--grand-central-address",
        "controller:30100",
        "--grand-central-ca-cert-path",
        "/etc/smg/controller/ca.crt",
        "--grand-central-client-cert-path",
        "/etc/smg/controller/client.crt",
        "--grand-central-client-key-path",
        "/etc/smg/controller/client.key",
    ];
    let config = router_config(&line(&mtls)).expect("mTLS flags parse and validate");
    assert_eq!(
        config.grand_central_client_cert_path.as_deref(),
        Some("/etc/smg/controller/client.crt")
    );
    assert_eq!(
        config.grand_central_client_key_path.as_deref(),
        Some("/etc/smg/controller/client.key")
    );
}

/// The warning compares with the configuration's defaults, so a flag whose default moved away from
/// them would be named at every start under an address, though nobody typed it.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn a_line_that_states_the_address_alone_is_warned_of_no_setting() {
    let argv = [
        "smg",
        "--grand-central",
        "on",
        "--grand-central-address",
        "controller:30100",
    ];
    let config = router_config(&argv.map(str::to_owned)).expect("the binary takes the line");
    assert_eq!(
        ConfigValidator::grand_central_address_scope_warning(&config),
        None
    );

    for (extra, expected) in [
        (
            &["--worker-overload-waiting-requests", "8"][..],
            &["worker_overload_waiting_requests"][..],
        ),
        (
            &["--worker-overload-token-usage", "0.8"][..],
            &["worker_overload_token_usage"][..],
        ),
        (
            &["--worker-overload-protection"][..],
            &[
                "worker_overload_waiting_requests",
                "worker_overload_token_usage",
            ][..],
        ),
    ] {
        let mut with_flag: Vec<String> = argv.iter().map(|s| (*s).to_owned()).collect();
        with_flag.extend(extra.iter().map(|s| (*s).to_owned()));
        let cfg = router_config(&with_flag).expect("valid line");
        let warning = ConfigValidator::grand_central_address_scope_warning(&cfg)
            .unwrap_or_else(|| panic!("expected warning for {extra:?}"));
        for name in expected {
            assert!(warning.contains(name), "{extra:?}: {warning}");
        }
    }
}

fn one_routing_part(argv: &[String], whole: &Converted) -> Result<(), String> {
    if routed(argv)? == *whole {
        Ok(())
    } else {
        Err(format!(
            "the routing part of {argv:?} means another document than the whole configuration"
        ))
    }
}

fn corpus() -> Vec<(String, String)> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../crates/grand_central/tests/corpus");
    let mut items: Vec<(String, String)> = fs::read_dir(&dir)
        .expect("the corpus directory is readable")
        .map(|entry| entry.expect("a corpus entry").path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "md"))
        .map(|path| {
            let name = path
                .file_name()
                .expect("a file")
                .to_string_lossy()
                .into_owned();
            (
                name,
                fs::read_to_string(&path).expect("an item is readable"),
            )
        })
        .collect();
    items.sort();
    items
}

fn fenced<'a>(item: &'a str, heading: &str) -> (&'a str, &'a str) {
    let section = &item[item.find(heading).expect("the item's heading")..];
    let fence = &section[section.find("```").expect("a fenced block") + 3..];
    let (word, body) = fence.split_once('\n').expect("a fence line");
    (
        word.trim(),
        &body[..body.find("```").expect("the fence's end")],
    )
}

fn argv(item: &str) -> Option<Vec<String>> {
    let (word, input) = fenced(item, "## Input");
    if word == "json" {
        return None;
    }
    let words: Vec<String> = if input.trim_start().starts_with("- ") {
        input
            .lines()
            .filter_map(|line| line.trim().strip_prefix("- "))
            .map(|word| word.trim_matches('"').to_string())
            .collect()
    } else {
        input
            .split_whitespace()
            .filter(|word| *word != "\\")
            .map(str::to_string)
            .collect()
    };
    let program = match words.first().map(String::as_str) {
        Some("smg") => 1,
        Some("python") => 3,
        Some(_) | None => 0,
    };
    Some(
        std::iter::once("smg".to_string())
            .chain(words.into_iter().skip(program))
            .collect(),
    )
}

#[derive(Debug, PartialEq)]
enum Verdict {
    Converts,
    Keywords,
    LauncherSpelling(Cow<'static, str>),
    Refused(&'static str),
    AnotherDocument,
}

const OTHERS: &[(&str, Verdict)] = &[
    ("20-python-keywords-cache-aware-tuned.md", Verdict::Keywords),
    (
        "21-launcher-second-spellings-sticky.md",
        Verdict::LauncherSpelling(Cow::Borrowed("--eviction-interval-secs")),
    ),
    (
        "22-cli-least-load-sticky-custom-headers.md",
        Verdict::AnotherDocument,
    ),
];

const NOT_IN_BUILD: &[(&str, &str)] = &[];

fn verdict(name: &str, item: &str) -> Result<Verdict, String> {
    let Some(argv) = argv(item) else {
        return Ok(Verdict::Keywords);
    };
    let config = match router_config(&argv) {
        Ok(config) => config,
        Err(refused) => {
            let spelling = refused
                .strip_prefix("error: unexpected argument '")
                .and_then(|rest| rest.split('\'').next());
            return match spelling {
                Some(spelling) => Ok(Verdict::LauncherSpelling(Cow::Owned(spelling.to_string()))),
                None => Err(format!("the binary refuses the item: {refused}")),
            };
        }
    };
    let whole = config.policy_document();
    one_routing_part(&argv, &whole)?;
    let document = match whole {
        Ok(document) => document,
        Err(RoutingSettingsError::UnsupportedSetting { setting, .. }) => {
            return Ok(Verdict::Refused(setting))
        }
        Err(other) => return Err(format!("no document: {other}")),
    };
    let (_, expected) = fenced(item, "## Expected spec");
    let expected: PolicySpec =
        serde_yaml::from_str(expected).map_err(|err| format!("the expected document: {err}"))?;
    // An item's expected spec states no load limit: the command line's
    // overload flags write those of `with_limits`.
    let expected = with_limits(expected, &config);
    if document != expected {
        let another = OTHERS
            .iter()
            .any(|(listed, verdict)| *listed == name && *verdict == Verdict::AnotherDocument);
        if another {
            return match document.validate() {
                Ok(_) => Ok(Verdict::AnotherDocument),
                Err(refused) => Err(format!("the controller refuses the document: {refused}")),
            };
        }
        return Err(format!(
            "the document differs from the expected one:\n  got      {}\n  expected {}",
            serde_json::to_string(&document).unwrap_or_default(),
            serde_json::to_string(&expected).unwrap_or_default(),
        ));
    }
    let listed = NOT_IN_BUILD.iter().find(|(item, _)| *item == name);
    match (document.validate(), listed) {
        (Ok(_), None) => Ok(Verdict::Converts),
        (Err(SpecError::NotInBuild { what, .. }), Some((_, word))) if what == *word => {
            Ok(Verdict::Converts)
        }
        (Ok(_), Some(_)) => Err("listed as not in this build, and it validates".to_string()),
        (Err(refused), _) => Err(format!("the controller refuses the document: {refused}")),
    }
}

#[test]
fn each_corpus_item_converts_to_its_document_or_is_listed_with_its_reason() {
    let items = corpus();
    assert_eq!(
        items.len(),
        28,
        "the corpus's size, as the controller's own test holds it"
    );
    let mut defects = Vec::new();
    for (name, item) in &items {
        let expected = OTHERS
            .iter()
            .find(|(listed, _)| listed == name)
            .map_or(&Verdict::Converts, |(_, verdict)| verdict);
        match verdict(name, item) {
            Ok(verdict) if verdict == *expected => {}
            Ok(verdict) => defects.push(format!("{name}: {verdict:?}, listed as {expected:?}")),
            Err(defect) => defects.push(format!("{name}: {defect}")),
        }
    }
    let listed = OTHERS.iter().map(|(name, _)| name);
    for listed in listed.chain(NOT_IN_BUILD.iter().map(|(name, _)| name)) {
        assert!(
            items.iter().any(|(name, _)| name == listed),
            "{listed} is listed and is no item of the corpus"
        );
    }
    assert!(
        defects.is_empty(),
        "{} of 28 items:\n{}",
        defects.len(),
        defects.join("\n")
    );
}

#[test]
fn overload_flags_distinguish_stated_defaults_from_omitted() {
    let limits_of = |extra: &[&str]| {
        let owned: Vec<String> = extra.iter().map(|s| (*s).to_owned()).collect();
        let doc = document(&["--policy", "round_robin"], &owned)
            .expect("parses")
            .expect("converts");
        doc.admissions
            .get("worker_load_single")
            .map_or(0, |a| a.load_limits["single"].len())
    };
    assert_eq!(limits_of(&[]), 0);
    assert_eq!(limits_of(&["--worker-overload-waiting-requests", "8"]), 1);
    assert_eq!(limits_of(&["--worker-overload-token-usage", "0.8"]), 1);
    assert_eq!(limits_of(&["--worker-overload-protection"]), 2);
}

#[test]
fn each_policy_name_on_a_bare_command_line_is_its_preset() {
    for name in PRESETS {
        let line: Vec<&str> = match name {
            "power_of_two" => POWER_OF_TWO.to_vec(),
            other => vec!["--policy", other],
        };
        let mut preset = PolicySpec::preset(name).expect("a preset of this build");
        if name == "manual" {
            // The command line has one eviction interval, 120 seconds, and it is the manual
            // policy's sweep. The preset stands for the configuration's own default of 60.
            let rule = preset.sessions.get_mut("manual");
            rule.expect("the manual preset's session rule").sweep_s = 120;
        }
        assert_eq!(
            document(&line, &[]),
            Ok(Ok(with_flag_limits(preset))),
            "{name}"
        );
    }
}

enum Fate {
    Lands,
    Refused(&'static str),
    Kept(&'static str),
}

struct Row {
    flag: &'static str,
    context: &'static [&'static str],
    /// Off the flag's default: a kept row given the default checks nothing.
    values: &'static [&'static str],
    fate: Fate,
}

const fn lands(
    flag: &'static str,
    context: &'static [&'static str],
    values: &'static [&'static str],
) -> Row {
    Row {
        flag,
        context,
        values,
        fate: Fate::Lands,
    }
}

const fn refused(
    flag: &'static str,
    values: &'static [&'static str],
    setting: &'static str,
) -> Row {
    Row {
        flag,
        context: &[],
        values,
        fate: Fate::Refused(setting),
    }
}

const fn kept(
    flag: &'static str,
    context: &'static [&'static str],
    values: &'static [&'static str],
    why: &'static str,
) -> Row {
    Row {
        flag,
        context,
        values,
        fate: Fate::Kept(why),
    }
}

const BUCKET: &[&str] = &["--policy", "bucket"];
const LEAST_LOAD: &[&str] = &["--policy", "least_load"];
const MANUAL: &[&str] = &["--policy", "manual"];
const PREFIX_HASH: &[&str] = &["--policy", "prefix_hash"];
const POWER_OF_TWO: &[&str] = &[
    "--policy",
    "power_of_two",
    "--worker-urls",
    "http://worker-a:8000",
    "http://worker-b:8000",
];
const BOUNDARIES: &[&str] = &["--cache-boundaries", "512,2048"];
const PAIR: &[&str] = &[
    "--pd-disaggregation",
    "--prefill",
    "http://prefill-a:8000",
    "--decode",
    "http://decode-a:8000",
];

const QUEUE: &[&str] = &[
    "--pd-disaggregation",
    "--prefill",
    "http://prefill-a:8000",
    "--decode",
    "http://decode-a:8000",
    "--prefill-max-inflight-requests-per-worker",
    "4",
];

const HEADINGS: [&str; 2] = ["Routing Policy", "PD Disaggregation"];

const POOLS: &str = "the pools and their addresses are the gateway's";
const ADMISSION: &str = "the prefill queue and its limits are the gateway's admission";
const EPD: &[&str] = &[
    "--epd-disaggregation",
    "--encode",
    "http://encode-a:8000",
    "--prefill",
    "http://prefill-a:8000",
    "--decode",
    "http://decode-a:8000",
];

const ROUTING_FLAGS: &[Row] = &[
    lands("policy", &[], &["random"]),
    lands("cache-threshold", &[], &["0.5"]),
    lands("balance-abs-threshold", &[], &["32"]),
    lands("balance-rel-threshold", &[], &["1.1"]),
    lands("balance-prefix-margin-tokens", &[], &["1024"]),
    lands("balance-uncached-credit", &[], &[]),
    lands("bucket-adjust-interval-secs", BUCKET, &["10"]),
    lands("balance-token-usage-threshold", &[], &["0.3"]),
    lands("overload-token-usage-threshold", &[], &["0.9"]),
    lands("worker-overload-protection", &[], &[]),
    lands("disable-worker-overload-protection", PAIR, &[]),
    lands("worker-overload-waiting-requests", &[], &["32"]),
    lands("worker-overload-token-usage", &[], &["0.9"]),
    lands("worker-overload-shed", &[], &[]),
    lands("overlap-decay", &[], &["0.5"]),
    lands("selection-temperature", &[], &["0.05"]),
    kept(
        "selection-policy",
        &[],
        &["cache-aware-default"],
        "the one selection policy is the default, and the preset decides as it does",
    ),
    lands("selection-accounting-ttl-ms", &[], &["200"]),
    lands("eviction-interval", &[], &["60"]),
    lands("max-tree-size", &[], &["1024"]),
    lands("block-size", &[], &["256"]),
    lands("cache-boundaries", &[], &["512,2048"]),
    lands("cache-index", BOUNDARIES, &["hash"]),
    lands("cache-ttl-secs", &[], &["300"]),
    lands("max-idle-secs", MANUAL, &["600"]),
    lands("assignment-mode", MANUAL, &["min_load"]),
    lands("prefix-token-count", PREFIX_HASH, &["512"]),
    lands("prefix-hash-load-factor", PREFIX_HASH, &["1.5"]),
    lands("prefix-hash-balance-abs-threshold", PREFIX_HASH, &["4"]),
    lands("least-load-kv-pressure-weight", LEAST_LOAD, &["0.3"]),
    lands("least-load-default-throughput", LEAST_LOAD, &["1000"]),
    lands("least-load-mean-prefill-tokens", LEAST_LOAD, &["512"]),
    lands("power-of-two-load-metric", POWER_OF_TWO, &["requests"]),
    kept(
        "dp-aware",
        &[],
        &[],
        "whether a rank is a worker of its own is its registration's, not the document's",
    ),
    lands("routing-key-override", &[], &[]),
    lands("pd-pairing-mode", PAIR, &["strict"]),
    lands("routing-key-headers", MANUAL, &["x-session-id"]),
    kept(
        "grouped-dp-sticky",
        &[],
        &["hash"],
        "the dispatch pins a key to an engine of a grouped worker behind the decision",
    ),
    lands("enable-igw", &[], &[]),
    refused(
        "dp-minimum-tokens-scheduler",
        &["--prefill-dp-aware", "false"],
        "dp_minimum_tokens_scheduler",
    ),
    lands("worker-warmup-secs", &[], &["45"]),
    lands("worker-warmup-share", &[], &["0.5"]),
    lands("worker-warmup-blocks", &[], &["2048"]),
    lands("worker-warmup-thin-ratio", &[], &["0.25"]),
    lands("worker-warmup-divert-every", &[], &["4"]),
    kept(
        "grand-central",
        &[],
        &["on"],
        "it chooses who runs the policy document and leaves the flags' meaning alone",
    ),
    lands(
        "grand-central-address",
        &["--grand-central", "on"],
        &["controller:30100"],
    ),
    kept(
        "grand-central-answer-wait-ms",
        &[],
        &["50"],
        "the gateway sets the wait for an answer independently of the policy",
    ),
    kept(
        "grand-central-ca-cert-path",
        &[
            "--grand-central",
            "on",
            "--grand-central-address",
            "controller:30100",
        ],
        &["/etc/smg/controller/ca.crt"],
        "it names the root that proves the controller's certificate and moves none of the document",
    ),
    kept(
        "grand-central-client-cert-path",
        &[
            "--grand-central",
            "on",
            "--grand-central-address",
            "controller:30100",
            "--grand-central-ca-cert-path",
            "/etc/smg/controller/ca.crt",
        ],
        &[
            "/etc/smg/controller/client.crt",
            "--grand-central-client-key-path",
            "/etc/smg/controller/client.key",
        ],
        "it names the client certificate for controller mTLS and moves none of the document",
    ),
    kept(
        "grand-central-client-key-path",
        &[
            "--grand-central",
            "on",
            "--grand-central-address",
            "controller:30100",
            "--grand-central-ca-cert-path",
            "/etc/smg/controller/ca.crt",
        ],
        &[
            "/etc/smg/controller/client.key",
            "--grand-central-client-cert-path",
            "/etc/smg/controller/client.crt",
        ],
        "it names the client key for controller mTLS and moves none of the document",
    ),
    kept(
        "print-policy-spec",
        &[],
        &[],
        "it prints the document and moves none of it",
    ),
    lands("pd-disaggregation", &[], &[]),
    lands("epd-disaggregation", &[], &[]),
    kept("decode", PAIR, &["http://decode-b:8000"], POOLS),
    lands("prefill-policy", PAIR, &["round_robin"]),
    lands("decode-policy", PAIR, &["round_robin"]),
    lands("encode-policy", EPD, &["random"]),
    kept(
        "prefill-max-inflight-requests-per-worker",
        PAIR,
        &["4"],
        ADMISSION,
    ),
    kept("prefill-queue-size", QUEUE, &["50"], ADMISSION),
    kept("prefill-queue-timeout-secs", QUEUE, &["10"], ADMISSION),
];

fn document(context: &[&str], given: &[String]) -> Result<Converted, String> {
    let argv: Vec<String> = std::iter::once("smg")
        .chain(context.iter().copied())
        .map(str::to_string)
        .chain(given.iter().cloned())
        .collect();
    let config = router_config(&argv)
        .map_err(|refused| format!("the binary refuses {argv:?}: {refused}"))?;
    let whole = config.policy_document();
    one_routing_part(&argv, &whole)?;
    Ok(whole)
}

type Converted = Result<PolicySpec, RoutingSettingsError>;

fn landed<'a>(with: &'a Converted, without: &Converted) -> Result<&'a PolicySpec, String> {
    match with {
        Ok(document) if with != without => Ok(document),
        Ok(_) => Err("its value moves no document".to_string()),
        Err(refused) => Err(format!("it has no document: {refused}")),
    }
}

impl Row {
    fn check(&self) -> Result<(), String> {
        let given: Vec<String> = std::iter::once(format!("--{}", self.flag))
            .chain(self.values.iter().map(|value| (*value).to_string()))
            .collect();
        let without = document(self.context, &[])?;
        let with = document(self.context, &given)?;
        match self.fate {
            Fate::Lands => landed(&with, &without)?
                .validate()
                .map(drop)
                .map_err(|word| format!("the controller refuses its document: {word}")),
            Fate::Refused(setting) => match &with {
                Err(RoutingSettingsError::UnsupportedSetting { setting: named, .. })
                    if *named == setting =>
                {
                    Ok(())
                }
                Ok(_) | Err(_) => Err(format!("it is not refused with {setting} named: {with:?}")),
            },
            Fate::Kept(_) if with == without => Ok(()),
            Fate::Kept(why) => Err(format!(
                "it moves the document, and is listed as kept: {why}"
            )),
        }
    }
}

#[test]
fn every_routing_flag_lands_is_refused_by_name_or_is_kept_with_its_reason() {
    use clap::CommandFactory;

    let command = Cli::command();
    let mut flags: Vec<&str> = command
        .get_arguments()
        .filter(|arg| {
            arg.get_help_heading()
                .is_some_and(|heading| HEADINGS.contains(&heading))
        })
        .filter_map(|arg| arg.get_long())
        .collect();
    let mut listed: Vec<&str> = ROUTING_FLAGS
        .iter()
        .map(|row| row.flag)
        .chain(["policy-spec", "check-policy-spec"])
        .collect();
    flags.sort_unstable();
    listed.sort_unstable();
    assert_eq!(
        listed, flags,
        "every flag under the headings is listed once, with what the document makes of it"
    );

    let defects: Vec<String> = ROUTING_FLAGS
        .iter()
        .filter_map(|row| Some(format!("--{}: {}", row.flag, row.check().err()?)))
        .collect();
    assert!(
        defects.is_empty(),
        "{} of {} flags:\n{}",
        defects.len(),
        ROUTING_FLAGS.len(),
        defects.join("\n")
    );
}

fn printed(line: &[&str]) -> PolicySpecPrint {
    let argv: Vec<String> = line.iter().map(|word| (*word).to_string()).collect();
    let (args, prefill_urls, encode_urls) = parsed(&argv).expect("the binary takes the line");
    assert!(
        args.routing.print_policy_spec,
        "the line asks for the print"
    );
    args.policy_spec_print(prefill_urls, encode_urls)
}

fn read_back(answer: &PolicySpecPrint) -> PolicySpec {
    let yaml = answer.document().expect("a document");
    serde_yaml::from_str(yaml).expect("the print is a document")
}

#[test]
fn the_print_propagates_a_failure_to_flush_the_document() {
    use std::io::{BufWriter, ErrorKind};

    let answer = PolicySpecPrint::Document("profiles: {}\n".to_owned(), Vec::new());
    let mut storage = [];
    let buffered = BufWriter::with_capacity(64, storage.as_mut_slice());
    let error = answer
        .write_document(buffered)
        .expect_err("the document fits the buffer but cannot be flushed");
    assert_eq!(error.kind(), ErrorKind::WriteZero);
}

#[test]
fn printed_shed_only_carries_overload_warning_while_keeping_document() {
    let shed_only = printed(&[
        "smg",
        "launch",
        "--worker-urls",
        "http://worker-a:8000",
        "--worker-overload-shed",
        "--print-policy-spec",
    ]);
    assert_eq!(shed_only.refusal(), None);
    assert!(read_back(&shed_only).admissions.is_empty());
    assert_eq!(shed_only.warnings().len(), 1, "{:?}", shed_only.warnings());
    assert!(
        shed_only.warnings()[0].contains("--worker-overload-shed"),
        "{:?}",
        shed_only.warnings()
    );

    let protected = printed(&[
        "smg",
        "launch",
        "--worker-urls",
        "http://worker-a:8000",
        "--worker-overload-shed",
        "--worker-overload-protection",
        "--print-policy-spec",
    ]);
    assert_eq!(protected.refusal(), None);
    assert!(
        protected.warnings().is_empty(),
        "{:?}",
        protected.warnings()
    );
}

#[test]
fn the_print_option_answers_with_the_document_a_command_line_means() {
    let answer = printed(&[
        "smg",
        "launch",
        "--worker-urls",
        "http://worker-a:8000",
        "http://worker-b:8000",
        "--print-policy-spec",
    ]);
    assert_eq!(answer.refusal(), None);
    assert_eq!(
        read_back(&answer),
        with_flag_limits(PolicySpec::preset("cache_aware").expect("a preset"))
    );

    let credited = printed(&[
        "smg",
        "--cache-index",
        "hash",
        "--cache-boundaries",
        "512,2048",
        "--balance-uncached-credit",
        "--print-policy-spec",
    ]);
    assert_eq!(credited.refusal(), None, "{credited:?}");
    assert_ne!(
        read_back(&credited),
        PolicySpec::preset("cache_aware").expect("a preset")
    );
}

fn is_one_sentence_headed(sentence: &str, head: &str) -> bool {
    sentence
        .strip_prefix(head)
        .is_some_and(|words| !words.is_empty() && !words.contains('\n'))
}

#[test]
fn the_print_option_says_a_refusal_in_one_sentence() {
    let separate = printed(&[
        "smg",
        "--dp-minimum-tokens-scheduler",
        "--print-policy-spec",
    ]);
    assert!(separate.document().is_some(), "{separate:?}");
    let ranked = printed(&[
        "smg",
        "--prefill-dp-aware",
        "false",
        "--dp-minimum-tokens-scheduler",
        "--print-policy-spec",
    ]);
    assert_eq!(ranked.document(), None);
    assert!(
        ranked.refusal().is_some_and(|sentence| {
            is_one_sentence_headed(sentence, "dp_minimum_tokens_scheduler = true: ")
                && sentence.contains("--grand-central off")
        }),
        "{ranked:?}"
    );

    let mut line = vec!["smg"];
    line.extend_from_slice(PAIR);
    line.extend_from_slice(&["--decode-policy", "bucket", "--print-policy-spec"]);
    let bucket = printed(&line);
    assert_eq!(bucket.document(), None);
    assert!(
        bucket
            .refusal()
            .is_some_and(|sentence| sentence.contains("Decode policy should not be allowed")),
        "{bucket:?}"
    );
}

/// A policy that compares two workers prints its document with one worker URL or none: no rule
/// counts the worker URLs a line gives, since a URL registers one worker per data-parallel rank of
/// its engine.
#[test]
fn the_print_counts_no_worker_urls_under_power_of_two() {
    let alone = printed(&["smg", "--policy", "power_of_two", "--print-policy-spec"]);
    assert!(
        alone
            .document()
            .is_some_and(|yaml| yaml.contains("pick: power-of-two")),
        "{alone:?}"
    );
}

#[test]
fn the_print_checks_its_document_as_the_gateway_checks_one_it_hosts() {
    let tenant = printed(&[
        "smg",
        "--policy",
        "manual",
        "--routing-key-headers",
        "x-tenant-id",
        "--tenant-header-name",
        "x-tenant-id",
        "--print-policy-spec",
    ]);
    assert!(tenant.document().is_some(), "{tenant:?}");
    assert_eq!(
        tenant.refusal(),
        Some("view.headers[0]: header \"x-tenant-id\" is on the deny-list")
    );
}

#[test]
fn the_print_refuses_a_line_that_leaves_a_family_out() {
    let mut over = vec!["smg"];
    over.extend_from_slice(PAIR);
    over.extend_from_slice(&[
        "--prefill-policy",
        "round_robin",
        "--decode-policy",
        "round_robin",
        "--policy",
        "manual",
        "--routing-key-headers",
        "x-k0",
        "x-k1",
        "x-k2",
        "x-k3",
        "x-k4",
        "x-k5",
        "x-k6",
        "x-k7",
        "--print-policy-spec",
    ]);
    let nine = printed(&over);
    assert!(nine.document().is_some(), "{nine:?}");
    assert!(
        nine.refusal().is_some_and(|said| {
            said.contains("the policy spec these flags mean")
                && said.contains("single (")
                && said.contains("a spec names eight sources of its key at most")
                && said.contains("a start under `--grand-central on` refuses these flags")
                && said.contains("--grand-central off")
                && !said.contains(". ")
        }),
        "{nine:?}"
    );

    let mut clash = vec!["smg"];
    clash.extend_from_slice(PAIR);
    clash.extend_from_slice(&[
        "--prefill-policy",
        "prefix_hash",
        "--decode-policy",
        "least_load",
        "--policy",
        "manual",
        "--routing-key-headers",
        "--print-policy-spec",
    ]);
    let two_lists = printed(&clash);
    assert!(two_lists.document().is_some(), "{two_lists:?}");
    assert!(
        two_lists.refusal().is_some_and(|said| {
            said.contains("single (")
                && said.contains("the two sides read two lists of key sources and a spec names one")
        }),
        "{two_lists:?}"
    );

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        let controlled = printed(&[
            "smg",
            "--grand-central-address",
            "ctrl:30100",
            "--pd-disaggregation",
            "--policy",
            "consistent_hashing",
            "--prefill-policy",
            "round_robin",
            "--decode-policy",
            "round_robin",
            "--routing-key-override",
            "--routing-key-headers",
            "x-other",
            "--print-policy-spec",
        ]);
        assert!(controlled.document().is_some(), "{controlled:?}");
        assert!(
            controlled.refusal().is_some_and(|said| {
                said.contains("the policy spec these flags mean")
                    && said.contains("epd, single (")
                    && said.contains(
                        "a start under a controller warns once and answers each such request 501 no_policy_plan_for_model until the controller's first spec arrives",
                    )
                    && !said.contains("--grand-central off")
                    && !said.contains("refuses these flags")
                    && !said.contains(". ")
            }),
            "{controlled:?}"
        );

        let off_with_controller = printed(&[
            "smg",
            "--grand-central",
            "off",
            "--grand-central-address",
            "ctrl:30100",
            "--print-policy-spec",
        ]);
        assert_eq!(off_with_controller.document(), None);
        assert!(
            off_with_controller.refusal().is_some_and(|said| {
                said.contains("grand_central_address") && said.contains("set --grand-central on")
            }),
            "{off_with_controller:?}"
        );
    }

    let mut fits = vec!["smg"];
    fits.extend_from_slice(PAIR);
    fits.extend_from_slice(&[
        "--prefill-policy",
        "round_robin",
        "--decode-policy",
        "round_robin",
        "--policy",
        "manual",
        "--routing-key-headers",
        "x-k0",
        "x-k1",
        "x-k2",
        "x-k3",
        "x-k4",
        "x-k5",
        "x-k6",
        "--print-policy-spec",
    ]);
    let eight = printed(&fits);
    assert_eq!(eight.refusal(), None, "{eight:?}");
    assert_eq!(read_back(&eight).bindings.len(), 2);
}

#[test]
fn a_start_takes_a_mixed_pairs_document_over_each_connection_mode() {
    for (prefill, decode, bindings) in [
        ("http://prefill-a:8000", "http://decode-a:8000", 2),
        ("grpc://prefill-a:8000", "grpc://decode-a:8000", 1),
        ("ipc:///tmp/smg-zmq/p0", "ipc:///tmp/smg-zmq/d0", 1),
    ] {
        let line = [
            "smg",
            "--pd-disaggregation",
            "--prefill",
            prefill,
            "--decode",
            decode,
            "--prefill-policy",
            "consistent_hashing",
            "--routing-key-override",
        ];
        let argv: Vec<String> = line.iter().map(|word| (*word).to_string()).collect();
        let config = router_config(&argv).expect("the start's configuration");
        let document = config.policy_document().expect("the start's document");
        assert_eq!(document.bindings.len(), bindings, "{prefill}");
        let rule = document.bindings[0].sessions.as_ref();
        let rule = rule.and_then(|name| document.sessions.get(name));
        let sides = rule.and_then(|rule| rule.sides.clone());
        assert_eq!(sides, Some(vec!["decode".to_string()]), "{prefill}");
        let hosted = config.hosted_policy(
            &document,
            &smg_grand_central::stages::StageRegistry::builtin(),
        );
        assert_eq!(hosted.err(), None, "{prefill}");
    }
}

#[test]
fn the_print_does_not_read_the_stores_flags() {
    let answer = printed(&[
        "smg",
        "--history-backend",
        "postgres",
        "--print-policy-spec",
    ]);
    assert_eq!(answer.refusal(), None);
    assert!(answer.document().is_some());
}

#[test]
fn the_print_refuses_its_part_of_a_line_as_a_start_refuses_it() {
    let lines: [&[&str]; 4] = [
        &["smg", "--service-discovery"],
        &[
            "smg",
            "--service-discovery",
            "--selector",
            "app=w",
            "--service-discovery-port",
            "0",
        ],
        &["smg", "--tenant-header-name", ""],
        &["smg", "--tenant-header-name", "not a header"],
    ];
    for line in lines {
        let argv: Vec<String> = line.iter().map(|word| (*word).to_string()).collect();
        let start = router_config(&argv).expect_err("a start refuses the line");
        let mut asked = line.to_vec();
        asked.push("--print-policy-spec");
        assert_eq!(printed(&asked), PolicySpecPrint::Refused(start), "{line:?}");
    }
}

#[test]
fn the_print_holds_the_caps_that_a_starts_document_takes() {
    let file = tempfile::NamedTempFile::new().expect("a scheduler file");
    let text = "tenant_policies:\n  \"auth:acme\":\n    max_class: system\n  \"header:team\":\n    max_class: bulk\n";
    fs::write(file.path(), text).expect("the file's text");
    let path = file.path().display().to_string();
    let line = [
        "smg",
        "--priority-scheduler-default-max-class",
        "interactive",
        "--priority-scheduler-config",
        path.as_str(),
        "--trust-tenant-header",
    ];
    let argv: Vec<String> = line.iter().map(|word| (*word).to_string()).collect();
    let start = router_config(&argv).expect("the start's configuration");
    let start = start.policy_document();
    assert_eq!(one_routing_part(&argv, &start), Ok(()));

    let mut asked = line.to_vec();
    asked.push("--print-policy-spec");
    let answer = printed(&asked);
    assert_eq!(answer.refusal(), None, "{answer:?}");
    let document = read_back(&answer);
    assert_eq!(Ok(&document), start.as_ref());
    let caps: Vec<_> = document
        .tenants
        .iter()
        .map(|(tenant, entry)| (tenant.as_str(), entry.max_priority))
        .collect();
    let said = [
        ("*", Some(100)),
        ("auth:acme", Some(200)),
        ("header:team", Some(-100)),
    ];
    assert_eq!(caps, said);
}

/// The reader of `--policy-spec` takes a file of 131,072 bytes at the most.
#[test]
fn the_print_refuses_a_spec_larger_than_the_reader_takes() {
    use std::fmt::Write as _;
    let file = tempfile::NamedTempFile::new().expect("a scheduler file");
    let mut text = String::from("tenant_policies:\n");
    for at in 0..4_000 {
        let entry = write!(
            text,
            "  \"auth:tenant-{at:05}\":\n    max_class: interactive\n"
        );
        entry.expect("a string takes it");
    }
    fs::write(file.path(), text).expect("the file's text");
    let path = file.path().display().to_string();
    let line = [
        "smg",
        "--priority-scheduler-config",
        path.as_str(),
        "--print-policy-spec",
    ];
    let PolicySpecPrint::Refused(refusal) = printed(&line) else {
        panic!("a print over the reader's bound");
    };
    assert!(refusal.contains("131072 bytes at the most"), "{refusal}");
    assert!(
        refusal.contains("4001 entries under `tenants`"),
        "{refusal}"
    );
}

#[test]
fn the_print_refuses_a_line_whose_scheduler_settings_cannot_be_read() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let gone = dir.path().join("priority-scheduler.yaml");
    let gone = gone.display().to_string();
    let lines: [(&[&str], &str); 2] = [
        (
            &["--priority-scheduler-config", gone.as_str()],
            "priority_scheduler_config",
        ),
        (
            &["--priority-scheduler-default-max-class", "highest"],
            "priority_scheduler_default_max_class",
        ),
    ];
    for (options, setting) in lines {
        let mut line = vec!["smg"];
        line.extend_from_slice(options);
        let argv: Vec<String> = line.iter().map(|word| (*word).to_string()).collect();
        let start = router_config(&argv).expect("a start without the scheduler");
        let capless = start.policy_document().expect("the start's document");
        assert!(capless.tenants.is_empty(), "{setting}");

        let mut scheduled = argv.clone();
        scheduled.push("--priority-scheduler-enabled".to_string());
        let refused = router_config(&scheduled).expect_err("a start under the scheduler");
        assert!(refused.contains(setting), "{refused}");

        line.push("--print-policy-spec");
        let answer = printed(&line);
        assert_eq!(answer.document(), None, "{setting}");
        let head = format!("{setting} `");
        let named = |sentence: &str| is_one_sentence_headed(sentence, &head);
        assert!(answer.refusal().is_some_and(named), "{answer:?}");
    }
}

#[test]
fn the_print_reads_the_connection_mode_off_the_addresses_as_a_start_does() {
    use ConnectionMode::{Grpc, Http, Zmq};
    for (prefill, decode, mode, bindings) in [
        ("http://prefill-a:8000", "http://decode-a:8000", Http, 2),
        ("grpc://prefill-a:8000", "grpc://decode-a:8000", Grpc, 1),
        ("ipc:///tmp/smg-zmq/p0", "ipc:///tmp/smg-zmq/d0", Zmq, 1),
        ("http://prefill-a:8000", "grpc://decode-a:8000", Grpc, 1),
    ] {
        let line = [
            "smg",
            "--pd-disaggregation",
            "--prefill",
            prefill,
            "--decode",
            decode,
        ];
        let argv: Vec<String> = line.iter().map(|word| (*word).to_string()).collect();
        let config = router_config(&argv).expect("a start takes the line");
        assert_eq!(config.connection_mode, mode, "{prefill} {decode}");
        let start = config.policy_document();
        assert_eq!(
            one_routing_part(&argv, &start),
            Ok(()),
            "{prefill} {decode}"
        );

        let mut asked = line.to_vec();
        asked.push("--print-policy-spec");
        let answer = printed(&asked);
        assert_eq!(answer.refusal(), None, "{prefill} {decode}");
        let document = read_back(&answer);
        assert_eq!(document.bindings.len(), bindings, "{prefill} {decode}");
        assert_eq!(Ok(document), start, "{prefill} {decode}");
    }
}

#[test]
fn sglang_epd_routing_part_pins_grpc_and_sglang_runtime_even_with_http_urls() {
    use smg_worker::identity::basic::{ConnectionMode, RuntimeType};

    let argv: Vec<String> = [
        "smg",
        "--backend",
        "sglang",
        "--epd-disaggregation",
        "--encode",
        "http://encode-a:30000",
        "--prefill",
        "http://prefill-a:30001",
        "--decode",
        "http://decode-a:30002",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    let (args, prefill_urls, encode_urls) = parsed(&argv).expect("CLI flags parse");
    let routing = args
        .routing_config(prefill_urls.clone(), encode_urls.clone())
        .expect("routing_config accepts native SGLang EPD with http:// URLs");
    let full = args
        .to_router_config(prefill_urls, encode_urls)
        .expect("to_router_config accepts native SGLang EPD with http:// URLs");
    for cfg in [&routing, &full] {
        assert_eq!(cfg.connection_mode, ConnectionMode::Grpc);
        assert_eq!(cfg.startup_worker_runtime_type, Some(RuntimeType::Sglang));
    }
}

#[cfg(feature = "gateway-api")]
#[test]
fn gateway_api_cli_flags_parse_and_flow_into_validated_router_config() {
    use crate::gateway_api::{DEFAULT_GATEWAY_CLASS_NAME, DEFAULT_GATEWAY_CONTROLLER_NAME};

    let argv = |args: &[&str]| -> Vec<String> {
        std::iter::once("smg")
            .chain(args.iter().copied())
            .map(String::from)
            .collect()
    };

    let default_cfg = router_config(&argv(&[])).expect("default RouterConfig validates");
    assert!(!default_cfg.gateway_api.enabled);
    assert_eq!(
        default_cfg.gateway_api.gateway_class_name,
        DEFAULT_GATEWAY_CLASS_NAME
    );
    assert_eq!(
        default_cfg.gateway_api.controller_name,
        DEFAULT_GATEWAY_CONTROLLER_NAME
    );
    assert!(!default_cfg.gateway_api.watch_secrets);
    assert!(!default_cfg.gateway_api.watch_backend_tls);

    let enabled_cfg = router_config(&argv(&[
        "launch",
        "--gateway-api",
        "--gateway-name",
        "ml-serving/inference.gw",
        "--gateway-class-name",
        "custom-smg",
        "--gateway-controller-name",
        "example.com/smg-controller",
        "--gateway-watch-secrets",
        "--gateway-watch-backend-tls",
        "--gateway-lease-name",
        "custom-lease",
        "--gateway-address",
        "10.20.30.40",
        "--gateway-address",
        "Hostname:gw.example.com",
        "--gateway-endpoint-picker",
        "ml-serving/smg-router:30000",
        "--admin-port",
        "9001",
        "--health-check-port",
        "8081",
    ]))
    .expect("valid gateway-api RouterConfig passes ConfigValidator");

    assert!(enabled_cfg.gateway_api.enabled);
    assert_eq!(
        enabled_cfg.gateway_api.gateway_name.as_deref(),
        Some("ml-serving/inference.gw")
    );
    assert_eq!(enabled_cfg.gateway_api.gateway_class_name, "custom-smg");
    assert_eq!(
        enabled_cfg.gateway_api.controller_name,
        "example.com/smg-controller"
    );
    assert!(enabled_cfg.gateway_api.watch_secrets);
    assert!(enabled_cfg.gateway_api.watch_backend_tls);
    assert_eq!(
        enabled_cfg
            .gateway_api
            .effective_lease_name()
            .unwrap()
            .as_deref(),
        Some("custom-lease")
    );
    assert_eq!(
        enabled_cfg.gateway_api.gateway_addresses,
        vec![
            "10.20.30.40".to_string(),
            "Hostname:gw.example.com".to_string(),
        ]
    );
    assert_eq!(
        enabled_cfg.gateway_api.endpoint_picker.as_deref(),
        Some("ml-serving/smg-router:30000")
    );

    let bad_epp_err = router_config(&argv(&[
        "--gateway-api",
        "--gateway-name",
        "ml-serving/inference.gw",
        "--gateway-endpoint-picker",
        "http://smg-router:30000",
        "--admin-port",
        "9001",
    ]))
    .unwrap_err();
    assert!(
        bad_epp_err.to_string().contains("endpoint_picker"),
        "{bad_epp_err}"
    );

    let bad_addr_err = router_config(&argv(&[
        "--gateway-api",
        "--gateway-name",
        "ml-serving/inference.gw",
        "--gateway-address",
        "http://gw.example.com",
        "--admin-port",
        "9001",
    ]))
    .unwrap_err();
    assert!(
        bad_addr_err.to_string().contains("gateway_addresses"),
        "{bad_addr_err}"
    );

    let err = router_config(&argv(&[
        "--gateway-api",
        "--gateway-name",
        "ml-serving/inference-gw",
    ]))
    .expect_err("ConfigValidator rejects unisolated gateway-api mode");
    assert!(err.contains("--admin-port"), "{err}");

    let err = router_config(&argv(&["--gateway-api", "--admin-port", "9001"]))
        .expect_err("ConfigValidator rejects missing --gateway-name");
    assert!(err.contains("--gateway-name"), "{err}");
}

#[test]
fn tls_client_ca_paths_rejects_empty_flag_and_accepts_repeated_paths() {
    let argv = |args: &[&str]| -> Vec<String> {
        std::iter::once("smg")
            .chain(args.iter().copied())
            .map(String::from)
            .collect()
    };

    assert!(
        parsed(&argv(&["--tls-client-ca-paths"])).is_err(),
        "empty --tls-client-ca-paths must be rejected"
    );
    assert!(
        parsed(&argv(&[
            "--tls-cert-path",
            "server.crt",
            "--tls-key-path",
            "server.key",
            "--tls-client-ca-paths",
        ]))
        .is_err(),
        "empty --tls-client-ca-paths alongside server TLS flags must be rejected"
    );
    assert!(
        parsed(&argv(&["--tls-client-ca-paths", "--port", "8080"])).is_err(),
        "empty --tls-client-ca-paths before another flag must be rejected"
    );

    let (absent, _, _) = parsed(&argv(&[
        "--tls-cert-path",
        "server.crt",
        "--tls-key-path",
        "server.key",
    ]))
    .expect("HTTPS without --tls-client-ca-paths parses");
    assert!(absent.integrations.tls_client_ca_paths.is_empty());

    let (repeated, _, _) = parsed(&argv(&[
        "--tls-client-ca-paths",
        "/ca/a.pem",
        "/ca/b.pem",
        "--tls-client-ca-paths",
        "/ca/c.pem",
    ]))
    .expect("non-empty repeated --tls-client-ca-paths parses");
    assert_eq!(
        repeated.integrations.tls_client_ca_paths,
        vec![
            "/ca/a.pem".to_string(),
            "/ca/b.pem".to_string(),
            "/ca/c.pem".to_string(),
        ]
    );
}

#[test]
fn stock_cli_breaker_defaults_match_worker_crate_and_flags_override() {
    use std::time::Duration;

    use smg_worker::health::circuit_breaker::CircuitBreakerConfig as WorkerBreaker;

    let argv = |flags: &[&str]| -> Vec<String> {
        std::iter::once("smg")
            .chain(flags.iter().copied())
            .map(str::to_owned)
            .collect()
    };

    let stock = router_config(&argv(&[])).expect("stock gateway parses");
    assert_eq!(
        stock.registration_settings().circuit_breaker,
        WorkerBreaker::default(),
        "stock CLI breaker settings must equal the worker crate default"
    );
    assert_eq!(
        stock.registration_settings().circuit_breaker,
        WorkerBreaker {
            failure_threshold: 10,
            success_threshold: 3,
            timeout_duration: Duration::from_secs(60),
            window_duration: Duration::from_secs(120),
        }
    );

    let overridden = router_config(&argv(&[
        "--cb-failure-threshold",
        "7",
        "--cb-success-threshold",
        "4",
        "--cb-timeout-duration-secs",
        "45",
        "--cb-window-duration-secs",
        "90",
    ]))
    .expect("overridden breaker flags parse");
    assert_eq!(
        overridden.registration_settings().circuit_breaker,
        WorkerBreaker {
            failure_threshold: 7,
            success_threshold: 4,
            timeout_duration: Duration::from_secs(45),
            window_duration: Duration::from_secs(90),
        }
    );

    let disabled =
        router_config(&argv(&["--disable-circuit-breaker"])).expect("disabled breaker flag parses");
    let registration = disabled.registration_settings();
    assert!(!registration.circuit_breaker_enabled);
    assert_eq!(registration.circuit_breaker.failure_threshold, u32::MAX);
}

#[test]
fn stock_cli_health_defaults_match_worker_crate_and_flags_override() {
    use smg_worker::worker::HealthCheckConfig as WorkerHealth;

    let argv = |flags: &[&str]| -> Vec<String> {
        std::iter::once("smg")
            .chain(flags.iter().copied())
            .map(str::to_owned)
            .collect()
    };

    let stock = router_config(&argv(&[])).expect("stock gateway parses");
    let stock_registration = stock.registration_settings();
    assert_eq!(
        stock_registration.health,
        WorkerHealth::default(),
        "stock CLI health settings must equal the worker crate default"
    );
    assert_eq!(
        stock_registration.health_check_timeout_secs,
        WorkerHealth::default().timeout_secs,
        "stock CLI health_check_timeout_secs must equal the worker crate default"
    );
    assert_eq!(
        stock_registration.health,
        WorkerHealth {
            timeout_secs: 5,
            check_interval_secs: 60,
            success_threshold: 2,
            failure_threshold: 3,
            disable_health_check: false,
            drain_settle_secs: 5,
        }
    );

    let overridden = router_config(&argv(&[
        "--health-check-timeout-secs",
        "12",
        "--health-check-interval-secs",
        "45",
        "--health-success-threshold",
        "4",
        "--health-failure-threshold",
        "7",
        "--drain-settle-secs",
        "9",
    ]))
    .expect("overridden health flags parse");
    let overridden_registration = overridden.registration_settings();
    assert_eq!(overridden_registration.health_check_timeout_secs, 12);
    assert_eq!(
        overridden_registration.health,
        WorkerHealth {
            timeout_secs: 12,
            check_interval_secs: 45,
            success_threshold: 4,
            failure_threshold: 7,
            disable_health_check: false,
            drain_settle_secs: 9,
        }
    );

    let disabled =
        router_config(&argv(&["--disable-health-check"])).expect("disabled health flag parses");
    assert!(disabled.registration_settings().health.disable_health_check);
}

#[test]
fn mesh_pd_defaults_prefill_picker_to_power_of_two_without_affecting_overrides_or_standalone() {
    use smg_grand_central::document::PickSpec;

    let argv = |flags: &[&str]| -> Vec<String> {
        std::iter::once("smg")
            .chain(flags.iter().copied())
            .map(str::to_owned)
            .collect()
    };
    let doc_of = |flags: &[&str]| {
        let args = argv(flags);
        let (cli, prefill_urls, encode_urls) = parsed(&args).expect("CLI flags parse");
        let routing = cli
            .routing_config(prefill_urls.clone(), encode_urls.clone())
            .expect("routing_config succeeds");
        let full = cli
            .to_router_config(prefill_urls, encode_urls)
            .expect("to_router_config succeeds");
        let routing_doc = routing.policy_document().expect("routing policy_document");
        let full_doc = full.policy_document().expect("full policy_document");
        assert_eq!(routing_doc, full_doc, "routing_config matches full config");
        full_doc
    };
    let sampled_16 = PolicySpec::preset("cache_aware")
        .expect("cache_aware preset")
        .profiles["cache_aware"]
        .pick
        .clone();

    // Mesh-enabled PD default (cache_aware) keeps prefix-affinity scorers and picks power-of-two on prefill.
    let mesh_pd = doc_of(&[
        "--pd-disaggregation",
        "--prefill",
        "grpc://prefill-a:30001",
        "--decode",
        "grpc://decode-a:30002",
        "--enable-mesh",
    ]);
    let prefill = &mesh_pd.profiles["prefill"];
    assert_eq!(prefill.pick, PickSpec::from("power-of-two"));
    let scorer_names: Vec<&str> = prefill.score.iter().map(|s| s.name()).collect();
    assert_eq!(
        scorer_names,
        vec!["prefix-affinity", "kv-pressure", "least-load"]
    );
    assert_eq!(mesh_pd.profiles["decode"].pick, sampled_16);

    // Mesh-enabled PD under --policy least_load also picks power-of-two on prefill only.
    let mesh_ll = doc_of(&[
        "--pd-disaggregation",
        "--prefill",
        "grpc://prefill-a:30001",
        "--decode",
        "grpc://decode-a:30002",
        "--policy",
        "least_load",
        "--enable-mesh",
    ]);
    assert_eq!(
        mesh_ll.profiles["prefill"].pick,
        PickSpec::from("power-of-two")
    );
    assert_eq!(mesh_ll.profiles["decode"].pick, PickSpec::from("best"));

    // Mesh-enabled EPD switches prefill only, leaving encode and decode untouched.
    let mesh_epd = doc_of(&[
        "--epd-disaggregation",
        "--encode",
        "grpc://encode-a:30000",
        "--prefill",
        "grpc://prefill-a:30001",
        "--decode",
        "grpc://decode-a:30002",
        "--enable-mesh",
    ]);
    assert_eq!(
        mesh_epd.profiles["prefill"].pick,
        PickSpec::from("power-of-two")
    );
    assert_eq!(mesh_epd.profiles["decode"].pick, sampled_16);
    assert_eq!(mesh_epd.profiles["encode"].pick, PickSpec::from("best"));

    // Standalone 1-GW (non-mesh) keeps exact existing default.
    let solo_pd = doc_of(&[
        "--pd-disaggregation",
        "--prefill",
        "grpc://prefill-a:30001",
        "--decode",
        "grpc://decode-a:30002",
    ]);
    assert_eq!(solo_pd.profiles["prefill"].pick, sampled_16);
    assert_eq!(solo_pd.profiles["decode"].pick, sampled_16);

    // Explicit --prefill-policy overrides mesh default verbatim.
    let explicit_ca = doc_of(&[
        "--pd-disaggregation",
        "--prefill",
        "grpc://prefill-a:30001",
        "--decode",
        "grpc://decode-a:30002",
        "--enable-mesh",
        "--prefill-policy",
        "cache_aware",
    ]);
    assert_eq!(explicit_ca.profiles["prefill"].pick, sampled_16);

    let explicit_ll = doc_of(&[
        "--pd-disaggregation",
        "--prefill",
        "grpc://prefill-a:30001",
        "--decode",
        "grpc://decode-a:30002",
        "--enable-mesh",
        "--prefill-policy",
        "least_load",
    ]);
    assert_eq!(explicit_ll.profiles["prefill"].pick, PickSpec::from("best"));

    // Controller-following keeps exact existing default.
    let controller_pd = doc_of(&[
        "--pd-disaggregation",
        "--grand-central-address",
        "127.0.0.1:30100",
    ]);
    assert_eq!(controller_pd.profiles["prefill"].pick, sampled_16);
}
