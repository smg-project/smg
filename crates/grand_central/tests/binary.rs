//! A log collector can store escape bytes that a pipe leaves unrendered.

use std::process::{Command, Output, Stdio};

const BIN: &str = env!("CARGO_BIN_EXE_smg-grand-central");

/// A settle window over half the grace period triggers a single log line and exit 1
/// before the controller binds listeners or opens the required spec source.
const REFUSED_START: [&str; 10] = [
    "--controller-id",
    "controller-0",
    "--spec-store",
    "spec",
    "--runtime-worker-threads",
    "1",
    "--shutdown-settle-secs",
    "16",
    "--shutdown-grace-period-secs",
    "30",
];

fn refused_start(set: &[(&str, &str)]) -> std::io::Result<Output> {
    let mut command = Command::new(BIN);
    command.args(REFUSED_START).stdin(Stdio::null());
    for unset in ["NO_COLOR", "FORCE_COLOR", "CLICOLOR_FORCE", "RUST_LOG"] {
        command.env_remove(unset);
    }
    command.envs(set.iter().copied()).output()
}

fn log_of(output: Output) -> Vec<u8> {
    assert_eq!(output.status.code(), Some(1), "a refused start exits 1");
    let log = [output.stdout, output.stderr].concat();
    let text = String::from_utf8_lossy(&log);
    assert!(
        text.contains("start refused"),
        "the refusal is logged: {text:?}"
    );
    log
}

/// Setting either force variable to `0` does not force color.
#[test]
fn the_text_log_is_plain_off_a_terminal() {
    for set in [&[][..], &[("FORCE_COLOR", "0")], &[("CLICOLOR_FORCE", "0")]] {
        let log = log_of(refused_start(set).expect("the binary runs"));
        assert!(
            !log.contains(&0x1b),
            "an escape byte off a terminal under {set:?}: {:?}",
            String::from_utf8_lossy(&log)
        );
    }
}

/// An explicit ask wins over the pipe, as it does in the gateway.
#[test]
fn a_forced_color_reaches_a_pipe() {
    for variable in ["FORCE_COLOR", "CLICOLOR_FORCE"] {
        let log = log_of(refused_start(&[(variable, "1")]).expect("the binary runs"));
        assert!(
            log.contains(&0x1b),
            "no escape byte under {variable}=1: {:?}",
            String::from_utf8_lossy(&log)
        );
    }
}

/// The system allocator ignores this request for exit statistics. Jemalloc lists its settings.
#[cfg(all(not(target_env = "msvc"), not(target_env = "musl")))]
#[test]
fn the_binary_runs_on_the_gateways_allocator() {
    let ask = [("_RJEM_MALLOC_CONF", "stats_print:true")];
    let output = refused_start(&ask).expect("the binary runs");
    let written = String::from_utf8_lossy(&output.stderr);
    assert!(
        written.contains("jemalloc statistics"),
        "no statistics of the allocator at the end: {written:?}"
    );
    for setting in [
        // The allocator compiles no background thread for an Apple target.
        #[cfg(not(target_vendor = "apple"))]
        "opt.background_thread: true",
        "opt.dirty_decay_ms: 10000 (",
        "opt.muzzy_decay_ms: 0 (",
        "opt.narenas: 16\n",
        "opt.oversize_threshold: 33554432\n",
        // Cargo builds jemalloc for the largest Linux aarch64 page size, 64 KiB.
        #[cfg(all(target_arch = "aarch64", target_env = "gnu"))]
        "Page size: 65536\n",
    ] {
        assert!(
            written.contains(setting),
            "the allocator does not run on {setting:?}: {written:?}"
        );
    }
}

/// This crate cannot import the gateway constant, so compare the copies in source.
#[test]
fn the_binarys_settings_are_the_gateways_constant() {
    let gateway = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../model_gateway/src/observability/metrics.rs"
    ));
    let binary = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/bin/smg-grand-central.rs"
    ));
    let theirs =
        settings_after(gateway, "pub const SERVER_MALLOC_CONF").expect("the gateway's constant");
    let ours = settings_after(binary, "const SETTINGS").expect("the binary's copy");
    assert_eq!(ours, theirs, "the binary's settings are not the gateway's");
}

/// The example must also work when copied out of the tree.
#[test]
fn the_examples_settings_are_the_binarys() {
    let binary = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/bin/smg-grand-central.rs"
    ));
    let example = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples/grand-central/src/main.rs"
    ));
    let ours = settings_after(binary, "const SETTINGS").expect("the binary's settings");
    let theirs = settings_after(example, "pub static MALLOC_CONF").expect("the example's copy");
    assert_eq!(theirs, ours, "the example's settings are not the binary's");
}

/// Both benchmarks need matching allocator settings for their numbers to represent the binary.
#[test]
fn the_served_benchs_settings_are_the_binarys() {
    let binary = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/bin/smg-grand-central.rs"
    ));
    let bench = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/benches/service/decide_stream/shipped.rs"
    ));
    let ours = settings_after(binary, "const SETTINGS").expect("the binary's settings");
    let theirs = settings_after(bench, "pub static MALLOC_CONF").expect("the bench's copy");
    assert_eq!(theirs, ours, "the bench's settings are not the binary's");
    let in_process = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/benches/in_process.rs"
    ));
    let theirs = settings_after(in_process, "pub static MALLOC_CONF").expect("its copy");
    assert_eq!(theirs, ours, "the in-process bench's settings differ");
}

/// Without `recorder_installed`, leases rebuild keys instead of reusing workers' gauge handles.
#[test]
fn the_served_bench_says_the_starts_word_on_the_recorder() {
    const WORD: &str = "handles::recorder_installed();";
    let start = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/service/controller/run.rs"
    ));
    let bench = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/benches/service/decide_stream/served.rs"
    ));
    assert!(start.contains(WORD), "the binary's start says no such word");
    assert!(
        bench.contains(WORD),
        "the served bench does not say the start's word"
    );
}

/// A thread that decides before it names its stream draws at random, and the perf gate compares
/// two runs' allocator calls, which follow the draws. Threads on one stream draw the same seeds.
#[test]
fn the_in_process_bench_names_each_threads_seeds_before_it_decides() {
    let bench = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/benches/in_process.rs"
    ));
    let clock_runs = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/benches/in_process/runs/threads.rs"
    ));
    for (source, opens, stream) in [
        (bench, "\nfn main()", "0"),
        (bench, "let one_caller = |caller: u64|", "caller + 1"),
        (clock_runs, "\nfn one<", "caller + 1"),
    ] {
        let first = source
            .split_once(opens)
            .and_then(|(_, rest)| rest.split_once("{\n"))
            .and_then(|(_, body)| {
                let mut lines = body.lines().map(str::trim);
                lines.find(|line| !line.is_empty() && !line.starts_with("//"))
            });
        let call = format!("smg_grand_central::same_seeds_each_run({stream});");
        assert_eq!(
            first,
            Some(call.as_str()),
            "the bench's first statement after {opens:?}"
        );
    }
}

fn settings_after<'a>(source: &'a str, name: &str) -> Option<&'a str> {
    let (_, rest) = source.split_once(name)?;
    let (_, rest) = rest.split_once("b\"")?;
    rest.split_once('"').map(|(settings, _)| settings)
}
