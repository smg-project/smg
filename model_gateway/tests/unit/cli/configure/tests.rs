//! The configuration a command line assembles, as a policy document:
//! Grand Central's corpus through the command-line parser.
//!
//! The corpus (`crates/grand_central/tests/corpus`) holds one item a
//! routing configuration of the gateway: its input, and under `## Expected
//! spec` the document that says the same. An item is read as the binary
//! reads a command line, assembled into a `RouterConfig` and converted.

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

/// The urls of a side that the binary reads ahead of clap, each with its
/// bootstrap port.
type Urls = Vec<(String, Option<u16>)>;

/// Parse a gateway launch after splitting out the prefill and encode URLs.
fn parsed(argv: &[String]) -> Result<(CliArgs, Urls, Urls), String> {
    let line = CommandLine::split(argv);
    let cli = Cli::try_parse_from(line.clap_args).map_err(|err| err.to_string())?;
    let args = cli.launch_args().map_err(|err| err.to_string())?;
    Ok((args, line.prefill_urls, line.encode_urls))
}

/// The router configuration of a command line: parsed, then assembled.
fn router_config(argv: &[String]) -> Result<RouterConfig, String> {
    let (args, prefill_urls, encode_urls) = parsed(argv)?;
    args.to_router_config(prefill_urls, encode_urls)
        .map_err(|err| err.to_string())
}

/// The document of a command line's routing part alone, as
/// `--print-policy-spec` reads it.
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

/// `--print-policy-spec` reads the routing part of a line as a start
/// checks it, and reads no file. The settings that dial `grpcs://` workers
/// are files, so the print takes a `grpcs://` worker without them, where
/// it once refused every such line. `--require-peer-tls` is on the line
/// itself: under it the print refuses a worker of another scheme, as a
/// start does.
#[test]
fn the_print_takes_a_grpcs_worker_and_under_the_switch_no_other() {
    let line = |flags: &[&str]| -> Vec<String> {
        std::iter::once("smg")
            .chain(flags.iter().copied())
            .map(str::to_owned)
            .collect()
    };
    let grpcs = ["--worker-urls", "grpcs://worker:50051"];
    let plain = ["--worker-urls", "grpc://worker:50051"];
    let switch = ["--require-peer-tls"];

    for flags in [&grpcs[..], &[&grpcs[..], &switch[..]].concat(), &plain[..]] {
        if let Err(refused) = routed(&line(flags)) {
            panic!("{flags:?}: {refused}");
        }
    }
    let Err(refused) = routed(&line(&[&plain[..], &switch[..]].concat())) else {
        panic!("a plain worker is printed under the switch");
    };
    assert!(
        refused.contains("it takes grpcs:// workers and no other"),
        "{refused}"
    );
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

    let off = router_config(&line(&under[2..])).expect_err("the switch is off");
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

/// `--grand-central-ca-cert-path` reaches the router configuration as it
/// was typed, and a line without it names no root: the dial to the
/// controller stays plain. The binary reads no file here: the gateway's
/// start does. It refuses the root on a line that names no controller,
/// under the root's own field.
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
}

/// A line that states the address and none of the settings the address's
/// warning watches is warned of nothing: the command line's own default of
/// each watched setting is the configuration's. The warning compares with
/// the configuration's defaults, so a flag whose default moved away from
/// them would be named at every start under an address, though nobody
/// typed it.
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
}

/// Holds the routing part of a command line to the document its whole
/// configuration means. A field the document reads and the routing part
/// does not carry fails here.
fn one_routing_part(argv: &[String], whole: &Converted) -> Result<(), String> {
    if routed(argv)? == *whole {
        Ok(())
    } else {
        Err(format!(
            "the routing part of {argv:?} means another document than the whole configuration"
        ))
    }
}

/// The corpus's items by file name, in order.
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

/// The first fenced block under `heading`, with the word on its fence.
fn fenced<'a>(item: &'a str, heading: &str) -> (&'a str, &'a str) {
    let section = &item[item.find(heading).expect("the item's heading")..];
    let fence = &section[section.find("```").expect("a fenced block") + 3..];
    let (word, body) = fence.split_once('\n').expect("a fence line");
    (
        word.trim(),
        &body[..body.find("```").expect("the fence's end")],
    )
}

/// The item's input as the binary's argument list, or `None` for an input
/// that is no command line (the Python binding's keywords). A launcher's
/// line and a container's argument list are read under the binary's name.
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
    // The program's own words give way to the binary's name: `smg`, the
    // launcher's `python -m smg.launch_router`, or none in a container's
    // argument list.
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

/// What an item comes to.
#[derive(Debug, PartialEq)]
enum Verdict {
    /// Its configuration converts to its expected document.
    Converts,
    /// Its input is the Python binding's keywords, which no command line
    /// parser reads.
    Keywords,
    /// Its line is the launcher's and holds this spelling, which the binary
    /// does not take.
    LauncherSpelling(Cow<'static, str>),
    /// Its configuration is refused, this setting named.
    Refused(&'static str),
    /// Its configuration converts to a document the controller takes, and
    /// the item's block says another one.
    AnotherDocument,
}

/// The items that do not convert to their document, each with why.
const OTHERS: &[(&str, Verdict)] = &[
    ("20-python-keywords-cache-aware-tuned.md", Verdict::Keywords),
    (
        "21-launcher-second-spellings-sticky.md",
        Verdict::LauncherSpelling(Cow::Borrowed("--eviction-interval-secs")),
    ),
    // The conversion writes the sticky override's rule in another form than
    // this item's block. The corpus is the Grand Central crate's. Where the block
    // comes to say the conversion's document this entry fails, and leaves.
    (
        "22-cli-least-load-sticky-custom-headers.md",
        Verdict::AnotherDocument,
    ),
];

/// The items whose document names a stage this build of the controller does
/// not run yet, with the controller's word for it: the list of its own
/// corpus test. The list is empty: every item's document validates. A served
/// controller still refuses the one that writes the uncached credit, by its
/// own pass.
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
fn each_policy_name_on_a_bare_command_line_is_its_preset() {
    for name in PRESETS {
        let line: Vec<&str> = match name {
            "power_of_two" => POWER_OF_TWO.to_vec(),
            other => vec!["--policy", other],
        };
        let mut preset = PolicySpec::preset(name).expect("a preset of this build");
        if name == "manual" {
            // The command line has one eviction interval, 120 seconds, and
            // it is the manual policy's sweep. The preset stands for the
            // configuration's own default of 60.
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

/// What the document makes of a flag under a heading of [`HEADINGS`].
enum Fate {
    /// Its value lands in the document, and the controller runs it.
    Lands,
    /// It is refused, this setting named.
    Refused(&'static str),
    /// The document is the same with it and without, and why.
    Kept(&'static str),
}

/// A flag, the command line it is given on, a value off its default, and
/// what the document makes of it.
struct Row {
    flag: &'static str,
    context: &'static [&'static str],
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

/// A pair with a prefill limit, which the queue's own flags ask for.
const QUEUE: &[&str] = &[
    "--pd-disaggregation",
    "--prefill",
    "http://prefill-a:8000",
    "--decode",
    "http://decode-a:8000",
    "--prefill-max-inflight-requests-per-worker",
    "4",
];

/// The headings of `--help` whose flags say how a request is placed.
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

/// Every flag under [`HEADINGS`]. The default policy is cache_aware, so a
/// row with no context is read under it.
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
    kept(
        "worker-overload-protection",
        &[],
        &[],
        "it says the default, and is kept so that an old command line still parses",
    ),
    lands("disable-worker-overload-protection", &[], &[]),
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
        &[],
        "dp_minimum_tokens_scheduler",
    ),
    lands("worker-warmup-secs", &[], &["0"]),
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

/// The document of a command line: `context`, then `given`. The outer error
/// is the binary's own refusal of the line.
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

/// A command line's document, or the setting of it that no document says.
type Converted = Result<PolicySpec, RoutingSettingsError>;

/// The document a flag's value landed in: one the value moved.
fn landed<'a>(with: &'a Converted, without: &Converted) -> Result<&'a PolicySpec, String> {
    match with {
        Ok(document) if with != without => Ok(document),
        Ok(_) => Err("its value moves no document".to_string()),
        Err(refused) => Err(format!("it has no document: {refused}")),
    }
}

impl Row {
    /// Holds the row against the binary, and says what does not hold.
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
    // The input file supplies a document at start-up, and the switch that
    // checks it needs that file. Their own cases check the loaded document,
    // the conflict with printing and the check's answers.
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

/// What `--print-policy-spec` answers to a command line.
fn printed(line: &[&str]) -> PolicySpecPrint {
    let argv: Vec<String> = line.iter().map(|word| (*word).to_string()).collect();
    let (args, prefill_urls, encode_urls) = parsed(&argv).expect("the binary takes the line");
    assert!(
        args.routing.print_policy_spec,
        "the line asks for the print"
    );
    args.policy_spec_print(prefill_urls, encode_urls)
}

/// The document of an answer, read back.
fn read_back(answer: &PolicySpecPrint) -> PolicySpec {
    let yaml = answer.document().expect("a document");
    serde_yaml::from_str(yaml).expect("the print is a document")
}

#[test]
fn the_print_propagates_a_failure_to_flush_the_document() {
    use std::io::{BufWriter, ErrorKind};

    let answer = PolicySpecPrint::Document("profiles: {}\n".to_owned());
    let mut storage = [];
    let buffered = BufWriter::with_capacity(64, storage.as_mut_slice());
    let error = answer
        .write_document(buffered)
        .expect_err("the document fits the buffer but cannot be flushed");
    assert_eq!(error.kind(), ErrorKind::WriteZero);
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

    // The uncached credit beside a hash index: its document prints, and
    // this gateway's check takes it.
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

/// Whether `sentence` is one line that begins with `head` and says more.
fn is_one_sentence_headed(sentence: &str, head: &str) -> bool {
    sentence
        .strip_prefix(head)
        .is_some_and(|words| !words.is_empty() && !words.contains('\n'))
}

#[test]
fn the_print_option_says_a_refusal_in_one_sentence() {
    // A setting no document says: no document, and one sentence with the
    // setting by its name at the head. The words behind the head are the
    // Grand Central crate's, and no case of the gateway holds them. The
    // document has no rank policy, so the minimum-tokens scheduler has none.
    let ranked = printed(&[
        "smg",
        "--dp-minimum-tokens-scheduler",
        "--print-policy-spec",
    ]);
    assert_eq!(ranked.document(), None);
    assert!(
        ranked
            .refusal()
            .is_some_and(|sentence| is_one_sentence_headed(
                sentence,
                "dp_minimum_tokens_scheduler = true: "
            )),
        "{ranked:?}"
    );

    // A line the binary itself refuses: the configuration's own sentence.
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

/// A policy that compares two workers prints its document with one worker
/// URL or none: no rule counts the worker URLs a line gives, since a URL
/// registers one worker per data-parallel rank of its engine.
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
    // The tenant header is the gateway's own: it is denied to the view.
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

/// A start reads its connection mode off the worker addresses. Over gRPC
/// or ZMQ a pair mode of one router binds no single request, so the
/// start's document is the pair's alone. Under the sticky override, beside
/// a prefill under `consistent_hashing`, the pair's rule names the decode
/// side. The gateway's check of a document it hosts takes the start's
/// document over each connection mode.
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
    // A start refuses this line for its store, which has no address. The
    // print does not read the store's flags.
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
    // A start refuses each line for a field of the routing part: a discovery
    // setting, or the tenant header's name. The print reads those fields, so
    // its refusal is the start's own sentence.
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

/// A document's caps are read from three options: the priority scheduler's
/// default class, its file, and the trust of the tenant header. The routing
/// part carries the three, so the print answers with the caps that a start's
/// document takes.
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

/// The reader of `--policy-spec` takes a file of 131,072 bytes at the
/// most. A print that is larger could not be read back, so it is refused
/// in one line that says its size and that bound. The scheduler's file
/// here names 4,000 tenants, each an entry under `tenants`.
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
        refusal.contains("4000 entries under `tenants`"),
        "{refusal}"
    );
}

/// A document without the caps is not the one that a line means. Where the
/// scheduler's file or its default class cannot be read, the print answers
/// with no document and names the setting, as a start under the scheduler
/// refuses the line. A start without the scheduler takes the line: it warns
/// and builds its document with no cap.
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

/// The connection mode is no flag: a start reads it off the worker
/// addresses, and a pair's document follows it. Over HTTP the document
/// binds a single request behind the pair, and over gRPC and over ZMQ it
/// plans the pair alone. Where the two sides' addresses differ, the first
/// that names gRPC or ZMQ decides the mode. The routing part reads the mode
/// off the same addresses, so the print answers with the document a start
/// hosts with the engine on.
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

    // Default invocation leaves Gateway API disabled with zero requirements.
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

    // Full opt-in invocation via `launch` subcommand flows through CommandLine::split + clap + ConfigValidator.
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

    // Invalid `--gateway-endpoint-picker` fails `ConfigValidator` through the real CLI path.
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

    // Invalid `--gateway-address` fails `ConfigValidator` through the real CLI path.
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

    // Missing `--admin-port` fails `ConfigValidator` through the real CLI path.
    let err = router_config(&argv(&[
        "--gateway-api",
        "--gateway-name",
        "ml-serving/inference-gw",
    ]))
    .expect_err("ConfigValidator rejects unisolated gateway-api mode");
    assert!(err.contains("--admin-port"), "{err}");

    // Missing `--gateway-name` fails `ConfigValidator` through the real CLI path.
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

    // Bare `--tls-client-ca-paths` with no value must fail CLI parsing rather
    // than silently disabling inbound mTLS.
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

    // Absent flag keeps ordinary HTTPS valid with an empty path list.
    let (absent, _, _) = parsed(&argv(&[
        "--tls-cert-path",
        "server.crt",
        "--tls-key-path",
        "server.key",
    ]))
    .expect("HTTPS without --tls-client-ca-paths parses");
    assert!(absent.integrations.tls_client_ca_paths.is_empty());

    // Multi-value and repeated flags both compose in order.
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

/// Stock CLI breaker defaults match the worker crate, and explicit flags override them.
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
