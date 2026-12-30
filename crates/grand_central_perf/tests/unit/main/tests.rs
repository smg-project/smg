use gateway_perf::cells::Results;
use grand_central_perf::cells::{CellRecord, HEAD_CELLS_FILE, RESULTS_FILE};

use super::*;

fn run_of(words: &[&str]) -> RunCmd {
    let line = ["grand-central-perf", "run"]
        .into_iter()
        .chain(words.iter().copied());
    match Cli::try_parse_from(line).unwrap().command {
        Cmd::Run(cmd) => cmd,
        other => panic!("not a run: {other:?}"),
    }
}

#[test]
fn a_run_takes_its_lists_by_commas() {
    let cmd = run_of(&[
        "--base",
        "/b",
        "--head",
        "/h",
        "--cells",
        "plain,turn-fifo",
        "--sizes",
        "8,512",
        "--counts",
        "2000,6000",
        "--counters",
        "off",
        "--cores",
        "2-5",
    ]);
    assert_eq!(cmd.cells, ["plain", "turn-fifo"]);
    assert_eq!(expand_sizes(&cmd.sizes), [8, 512]);
    assert_eq!(cmd.counts, [2000, 6000]);
    assert_eq!(cmd.counters, Counters::Off);
    assert_eq!(cmd.cores.as_deref(), Some("2-5"));
    assert_eq!(cmd.repeats, None);
    assert_eq!(run_of(&["--repeats", "5"]).repeats, Some(5));
    let counted = run_of(&[
        "--counters",
        "valgrind",
        "--counted-counts",
        "2000,6000",
        "--counted-repeats",
        "1",
        "--confirm-counted",
    ]);
    assert_eq!(counted.counters, Counters::Valgrind);
    assert_eq!(counted.counted_counts, [2000, 6000]);
    assert_eq!(counted.counted_repeats, Some(1));
    assert!(counted.confirm_counted);
    let failing = run_of(&[
        "--fail-on",
        "allocation_calls_per_decision,valgrind_instructions_per_decision",
    ]);
    assert_eq!(
        failing.fail_on,
        [
            "allocation_calls_per_decision",
            "valgrind_instructions_per_decision"
        ]
    );

    let plain = run_of(&[]);
    assert!(plain.cells.is_empty() && plain.sizes.is_empty() && plain.counts.is_empty());
    assert_eq!(plain.counters, Counters::Auto);
    assert!(plain.base.is_none() && plain.gates.is_none() && plain.fail_on.is_empty());
}

#[test]
fn a_report_gives_a_finished_runs_code_again() {
    let dir = tempfile::tempdir().unwrap();
    let report = |records: &[CellRecord]| {
        let results = serde_json::to_string(&Results::default()).unwrap();
        fs::write(dir.path().join(RESULTS_FILE), results).unwrap();
        let records = serde_json::to_string(records).unwrap();
        fs::write(dir.path().join(CELLS_FILE), records).unwrap();
        let cmd = ReportCmd {
            out: dir.path().to_path_buf(),
            gates: None,
            bars: None,
            growth: None,
            fail_on: Vec::new(),
        };
        run_report(&cmd).unwrap()
    };
    let sound = CellRecord {
        side: "pr".to_string(),
        cell: "plain".to_string(),
        ..CellRecord::default()
    };
    assert_eq!(report(std::slice::from_ref(&sound)), 0);
    let warned = CellRecord {
        warnings: vec!["the long run ended before its memory was read".to_string()],
        ..sound
    };
    assert_eq!(report(std::slice::from_ref(&warned)), 2);
    let lines = dir.path().join(RESULT_LINES_FILE);
    fs::remove_file(&lines).unwrap();
    fs::create_dir(&lines).unwrap();
    assert_eq!(report(&[warned]), 2);
}

#[test]
fn the_cells_of_a_side_with_no_table_are_the_harness_own() {
    let dir = tempfile::tempdir().unwrap();
    let cmd = CellsCmd {
        dir: Some(dir.path().to_path_buf()),
    };
    assert_eq!(run_cells_table(&cmd).unwrap(), 0);
    let absent = CellsCmd {
        dir: Some(dir.path().join("absent")),
    };
    assert!(run_cells_table(&absent).is_err());
}

#[test]
fn a_run_refuses_lengths_and_sizes_that_cannot_count() {
    let refused = |words: &[&str]| {
        let line = ["grand-central-perf", "run"]
            .into_iter()
            .chain(words.iter().copied());
        Cli::try_parse_from(line).is_err()
    };
    assert!(refused(&["--repeats", "0"]));
    assert!(refused(&["--sizes", "8,0"]));
    assert!(refused(&["--counts", "few"]));
    assert!(refused(&["--counters", "guess"]));
    assert!(refused(&["--counted-repeats", "0"]));
    // A metric no table is made for would never fail the run.
    assert!(refused(&["--fail-on", "allocations_per_decision"]));
    for switch in ["--counts", "--counted-counts"] {
        for counts in ["2000", "6000,2000", "2000,2000", "0,2000", "1,2,3"] {
            let error = run_settings(&run_of(&[switch, counts])).unwrap_err();
            assert!(
                format!("{error:#}").contains(&format!("{switch}:")),
                "{counts}: {error:#}"
            );
        }
    }
}

#[test]
#[cfg(not(target_os = "linux"))]
fn a_run_elsewhere_than_linux_is_refused_by_what_it_lacks() {
    let error = format!("{:#}", run_settings(&run_of(&[])).unwrap_err());
    assert!(error.contains("/proc/<pid>/status"), "{error}");
}

#[test]
fn a_base_takes_a_revision_and_folders_of_its_own() {
    let line = [
        "grand-central-perf",
        "base",
        "main",
        "--out",
        "/o",
        "--target",
        "/t",
    ];
    let Cmd::Base(cmd) = Cli::try_parse_from(line).unwrap().command else {
        panic!("not a base");
    };
    assert_eq!(cmd.rev, "main");
    assert_eq!(cmd.out, Some(PathBuf::from("/o")));
    assert_eq!(cmd.target, Some(PathBuf::from("/t")));
    assert!(Cli::try_parse_from(["grand-central-perf", "base"]).is_err());
}

#[test]
fn a_folder_is_the_one_given_or_the_harness_own_under_the_checkout() {
    let repo = Path::new("/checkout");
    assert_eq!(
        folder(None, repo, "head"),
        Path::new("/checkout/target/grand-central-perf/head")
    );
    assert_eq!(
        folder(Some(&PathBuf::from("/given")), repo, "head"),
        Path::new("/given")
    );
}

#[test]
fn a_run_takes_the_full_five_size_preset() {
    let preset = run_of(&["--sizes", "full", "--growth", "/g"]);
    assert_eq!(expand_sizes(&preset.sizes), [8, 16, 64, 256, 512]);
    assert_eq!(preset.growth, Some(PathBuf::from("/g")));
    let explicit = run_of(&["--sizes", "8,16,64,256,512"]);
    assert_eq!(expand_sizes(&explicit.sizes), [8, 16, 64, 256, 512]);
    let line = ["grand-central-perf", "run", "--sizes", "nope"];
    assert!(Cli::try_parse_from(line).is_err());
    let report = [
        "grand-central-perf",
        "report",
        "--out",
        "/o",
        "--growth",
        "/g",
    ];
    let Cmd::Report(cmd) = Cli::try_parse_from(report).unwrap().command else {
        panic!("not a report");
    };
    assert_eq!(cmd.growth, Some(PathBuf::from("/g")));
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "a run with no memory read fails; only Linux has /proc"
)]
fn run_subcommand_refuses_a_misspelled_explicit_growth_bound() {
    let dir = tempfile::tempdir().unwrap();
    let table = "sizes = [4]\ncounts = [100, 300]\n\
                 [program.engine]\npackage = \"p\"\nbench = \"b\"\ncounted = \"decisions\"\n\
                 [[cell]]\nname = \"cache-aware-held\"\npart = \"A part.\"\nprogram = \"engine\"\n\
                 args = \"--workers {workers} --decisions {count}\"\n";
    let base = dir.path().join("base");
    let head = dir.path().join("head");
    for side in [&base, &head] {
        fs::create_dir_all(side).unwrap();
        fs::write(side.join("cells.toml"), table).unwrap();
        fs::write(side.join("engine"), "#!/bin/sh\nexit 0\n").unwrap();
    }
    let bad_growth = dir.path().join("bad-growth.toml");
    fs::write(
        &bad_growth,
        "[[bound]]\ncell = \"cache-aware-hled\"\nunder = 1.12\n",
    )
    .unwrap();
    let out = dir.path().join("out");
    let cli = Cli::try_parse_from([
        "grand-central-perf",
        "run",
        "--base",
        base.to_str().unwrap(),
        "--head",
        head.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
        "--counters",
        "off",
        "--growth",
        bad_growth.to_str().unwrap(),
    ])
    .unwrap();
    let err = format!("{:#}", run(cli).unwrap_err());
    assert!(
        err.contains("cache-aware-hled") && err.contains("bound"),
        "{err}"
    );
    assert!(!out.exists());
}

#[test]
fn report_subcommand_refuses_a_misspelled_explicit_growth_bound() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(
        dir.path().join(RESULTS_FILE),
        serde_json::to_string(&Results::default()).unwrap(),
    )
    .unwrap();
    let records = [CellRecord {
        side: "pr".to_string(),
        cell: "cache-aware-held".to_string(),
        ..CellRecord::default()
    }];
    fs::write(
        dir.path().join(CELLS_FILE),
        serde_json::to_string(&records).unwrap(),
    )
    .unwrap();
    let bad_growth = dir.path().join("bad-growth.toml");
    fs::write(
        &bad_growth,
        "[[bound]]\ncell = \"cache-aware-hled\"\nunder = 1.12\n",
    )
    .unwrap();
    let cmd = ReportCmd {
        out: dir.path().to_path_buf(),
        gates: None,
        bars: None,
        growth: Some(bad_growth),
        fail_on: Vec::new(),
    };
    let err = format!("{:#}", run_report(&cmd).unwrap_err());
    assert!(
        err.contains("cache-aware-hled") && err.contains("bound"),
        "{err}"
    );

    let no_bars = dir.path().join("no-bars.toml");
    fs::write(&no_bars, "").unwrap();
    let legacy_full_pass = dir.path().join("legacy-full-pass.toml");
    fs::write(
        &legacy_full_pass,
        "per_candidate_under = 1.02\nfull_pass = [\"custom-cell\"]\n",
    )
    .unwrap();
    let legacy_cmd = ReportCmd {
        out: dir.path().to_path_buf(),
        gates: None,
        bars: Some(no_bars),
        growth: Some(legacy_full_pass),
        fail_on: Vec::new(),
    };
    assert_eq!(run_report(&legacy_cmd).unwrap(), 0);

    fs::write(dir.path().join(HEAD_CELLS_FILE), "[\"cache-aware-held\"]").unwrap();
    let bad_full_pass = dir.path().join("bad-full-pass.toml");
    fs::write(
        &bad_full_pass,
        "per_candidate_under = 1.02\nfull_pass = [\"admitted-typo\"]\n",
    )
    .unwrap();
    let fp_cmd = ReportCmd {
        out: dir.path().to_path_buf(),
        gates: None,
        bars: None,
        growth: Some(bad_full_pass),
        fail_on: Vec::new(),
    };
    let fp_err = format!("{:#}", run_report(&fp_cmd).unwrap_err());
    assert!(
        fp_err.contains("admitted-typo") && fp_err.contains("full_pass"),
        "{fp_err}"
    );
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "a run with no memory read fails; only Linux has /proc"
)]
fn run_and_report_subcommands_round_trip_a_filtered_custom_head_growth_file() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().unwrap();
    let table = "sizes = [4]\ncounts = [100, 300]\n\
                 [program.engine]\npackage = \"p\"\nbench = \"b\"\ncounted = \"decisions\"\n\
                 allocations = \"allocations_per_decision\"\nnanos = \"ns_per_decision\"\n\
                 [[cell]]\nname = \"plain\"\npart = \"A part.\"\nprogram = \"engine\"\n\
                 args = \"--workers {workers} --decisions {count}\"\n\
                 [[cell]]\nname = \"custom-cell\"\npart = \"Custom.\"\nprogram = \"engine\"\n\
                 args = \"--workers {workers} --decisions {count}\"\n";
    let script = "#!/bin/sh\ncount=0\nwhile [ $# -gt 0 ]; do\n  \
                  case \"$1\" in --decisions) count=$2; shift ;; esac\n  shift\ndone\n\
                  sleep 0.05\n\
                  echo \"cell=stand_in decisions=$count allocations_per_decision=1.0000 ns_per_decision=100.0\"\n";
    let base = dir.path().join("base");
    let head = dir.path().join("head");
    for side in [&base, &head] {
        fs::create_dir_all(side).unwrap();
        fs::write(side.join("cells.toml"), table).unwrap();
        let exe = side.join("engine");
        fs::write(&exe, script).unwrap();
        fs::set_permissions(&exe, fs::Permissions::from_mode(0o755)).unwrap();
    }
    let no_bars = dir.path().join("no-bars.toml");
    let custom_growth = dir.path().join("custom-growth.toml");
    fs::write(&no_bars, "").unwrap();
    fs::write(
        &custom_growth,
        "[[bound]]\ncell = \"custom-cell\"\nunder = 1.12\n",
    )
    .unwrap();
    let out = dir.path().join("out");
    let cli = Cli::try_parse_from([
        "grand-central-perf",
        "run",
        "--base",
        base.to_str().unwrap(),
        "--head",
        head.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
        "--cells",
        "plain",
        "--repeats",
        "1",
        "--counters",
        "off",
        "--bars",
        no_bars.to_str().unwrap(),
        "--growth",
        custom_growth.to_str().unwrap(),
    ])
    .unwrap();
    assert_eq!(run(cli).unwrap(), 0);
    let report_cmd = ReportCmd {
        out,
        gates: None,
        bars: Some(no_bars),
        growth: Some(custom_growth),
        fail_on: Vec::new(),
    };
    assert_eq!(run_report(&report_cmd).unwrap(), 0);
}
