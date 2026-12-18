use std::{fs, time::Duration};

use gateway_e2e::cell::{CELL_FILE, SPEC_FILE};

use super::*;

/// The cell `name` under `cells`, under a controller where `controller` holds.
fn cell_at(cells: &Path, name: &str, controller: &str) -> Loaded {
    let dir = cells.join(name);
    fs::create_dir_all(&dir).unwrap();
    let cell_file = format!(
        "
shows: A cell.
{controller}
workers: [{{ name: only }}]
script: [{{ send: {{ as: one }} }}]
expect: [{{ answers: {{ of: one, status: 200 }} }}]
"
    );
    fs::write(dir.join(CELL_FILE), cell_file).unwrap();
    fs::write(dir.join(SPEC_FILE), "apiVersion: smg.policy/v1\n").unwrap();
    cell::load(cells, &dir).unwrap()
}

#[test]
fn a_run_looks_for_the_controller_only_where_a_cell_it_runs_states_one() {
    let root = tempfile::tempdir().unwrap();
    let cells = root.path().join("cells");
    let loaded = [
        cell_at(&cells, "plans/alone", ""),
        cell_at(&cells, "controller/led", "controller: { replicas: [lead] }"),
    ];
    let stand_in = root.path().join("stand-in");
    fs::write(&stand_in, "").unwrap();
    let absent = root.path().join("absent");
    let (stand_in, absent) = (stand_in.to_str().unwrap(), absent.to_str().unwrap());
    let flags = [
        "--gateway-bin",
        stand_in,
        "--mock-worker-bin",
        stand_in,
        "--controller-bin",
        absent,
    ];
    // The cells a run names, and whether it looks for the absent controller.
    let cases: [(&[&str], bool); 3] = [
        (&["plans/alone"], false),
        (&["controller/led"], true),
        (&[], true),
    ];
    for (names, looked_for) in cases {
        let line = ["gateway-e2e", "run"].into_iter().chain(flags);
        let line = line.chain(names.iter().copied());
        let Cmd::Run(args) = Cli::parse_from(line).command else {
            panic!("{names:?}: not a run");
        };
        match programs(&args, &loaded) {
            Ok(programs) => {
                assert!(!looked_for, "{names:?}: the controller was not looked for");
                assert_eq!(programs.controller, None, "{names:?}");
            }
            Err(refused) => {
                assert!(looked_for, "{names:?}: refused: {refused:#}");
                assert!(refused.to_string().contains("absent"), "{refused:#}");
            }
        }
    }
}

#[test]
fn a_mutant_run_looks_for_the_controller_only_when_a_mutated_cell_states_one() {
    let root = tempfile::tempdir().unwrap();
    let cells = root.path().join("cells");
    let loaded = [
        cell_at(
            &cells,
            "plans/mutated",
            "mutants: [{ name: break-v, spec: { apiVersion: v2 } }]",
        ),
        cell_at(
            &cells,
            "controller/unmutated",
            "controller: { replicas: [lead] }",
        ),
    ];
    let stand_in = root.path().join("stand-in");
    fs::write(&stand_in, "").unwrap();
    let absent = root.path().join("absent");
    let (stand_in, absent) = (stand_in.to_str().unwrap(), absent.to_str().unwrap());
    let line = [
        "gateway-e2e",
        "mutants",
        "--gateway-bin",
        stand_in,
        "--mock-worker-bin",
        stand_in,
        "--controller-bin",
        absent,
    ];
    let Cmd::Mutants(args) = Cli::parse_from(line).command else {
        panic!("not a mutants command");
    };
    let plan = mutants::plan(&loaded, &args.names).unwrap();
    assert!(!plan.states_controller());
    let found = programs_for(&args.bed, plan.states_controller()).unwrap();
    assert_eq!(found.controller, None);
}

#[test]
fn mutants_help_describes_mutants_rather_than_cells() {
    use clap::CommandFactory;

    let mut command = Cli::command();
    let sub = command.find_subcommand_mut("mutants").unwrap();
    let help = sub.render_help().to_string();
    assert!(help.contains("How many mutants run at once"), "{help}");
    assert!(
        help.contains("removed when every mutant was killed"),
        "{help}"
    );
    assert!(help.contains("The cells whose mutants to run"), "{help}");
}

#[test]
fn finish_run_prints_report_keeps_folder_and_fails_on_cleanup_errors() {
    let (out, folder) = suite::new_run_folder().unwrap();
    let outcome = Outcome {
        name: "plans/one".to_string(),
        findings: vec![],
        took: Duration::from_millis(200),
        dir: out.join("plans/one"),
    };
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let code = finish_run(
        Run::Completed {
            outcomes: vec![outcome],
            cleanup_errors: vec!["removing worker-a.pid: permission denied".to_string()],
        },
        &out,
        Some(folder),
        &AtomicBool::new(false),
        &mut stdout,
        &mut stderr,
    );
    let kept = out.exists();
    let _ = fs::remove_dir_all(&out);

    let stdout = String::from_utf8(stdout).unwrap();
    let stderr = String::from_utf8(stderr).unwrap();
    assert_eq!(code, suite::CLEANUP_FAILED);
    assert!(kept, "run folder was removed despite cleanup errors");
    assert!(stdout.contains("ok   plans/one"), "stdout:\n{stdout}");
    assert!(
        stdout.contains("1 cell: 1 passed, 0 failed"),
        "stdout:\n{stdout}"
    );
    assert!(
        stdout.contains("the run folder is kept:"),
        "stdout:\n{stdout}"
    );
    assert!(
        stderr.contains("failed to clean up every bed program"),
        "stderr:\n{stderr}"
    );
    assert!(
        stderr.contains("removing worker-a.pid: permission denied"),
        "stderr:\n{stderr}"
    );
}

#[test]
fn finish_run_preserves_signal_and_reports_cleanup_errors() {
    let (out, folder) = suite::new_run_folder().unwrap();
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let code = finish_run(
        Run::Stopped {
            signal: StopSignal::Terminate,
            cleanup_errors: vec!["worker-a (pid 42) did not exit within 5 s".to_string()],
        },
        &out,
        Some(folder),
        &AtomicBool::new(false),
        &mut stdout,
        &mut stderr,
    );
    let kept = out.exists();
    let _ = fs::remove_dir_all(&out);

    let stdout = String::from_utf8(stdout).unwrap();
    let stderr = String::from_utf8(stderr).unwrap();
    assert_eq!(code, StopSignal::Terminate.exit_code());
    assert!(kept, "run folder was removed on signal stop");
    assert!(
        stderr.contains("interrupted by SIGTERM"),
        "stderr:\n{stderr}"
    );
    assert!(
        stderr.contains("worker-a (pid 42) did not exit within 5 s"),
        "stderr:\n{stderr}"
    );
    assert!(
        stdout.contains("the run folder is kept:"),
        "stdout:\n{stdout}"
    );
}

#[test]
fn finish_mutants_run_prints_report_keeps_folder_and_fails_on_cleanup_errors() {
    let (out, folder) = suite::new_run_folder().unwrap();
    let entry = mutants::MutantOutcome {
        cell: "plans/one".to_string(),
        mutant: "drop-rule".to_string(),
        outcome: Outcome {
            name: "plans/one [drop-rule]".to_string(),
            findings: vec![],
            took: Duration::from_millis(200),
            dir: out.join("plans/one/drop-rule"),
        },
        killed_by: Some("wrong worker".to_string()),
    };
    let report = Report {
        outcomes: vec![entry],
        unmutated: vec![],
        cells: 1,
    };
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let code = finish_mutants_run(
        mutants::Run::Completed {
            report,
            cleanup_errors: vec!["removing worker-a.pid: permission denied".to_string()],
        },
        &out,
        Some(folder),
        &AtomicBool::new(false),
        &mut stdout,
        &mut stderr,
    );
    let kept = out.exists();
    let _ = fs::remove_dir_all(&out);

    let stdout = String::from_utf8(stdout).unwrap();
    let stderr = String::from_utf8(stderr).unwrap();
    assert_eq!(code, suite::CLEANUP_FAILED);
    assert!(kept, "run folder was removed despite cleanup errors");
    assert!(
        stdout.contains("ok   plans/one [drop-rule]"),
        "stdout:\n{stdout}"
    );
    assert!(
        stdout.contains("1 mutant: 1 killed, 0 failed; 0 of 1 cell without a mutant"),
        "stdout:\n{stdout}"
    );
    assert!(
        stdout.contains("the run folder is kept:"),
        "stdout:\n{stdout}"
    );
    assert!(
        stderr.contains("failed to clean up every bed program"),
        "stderr:\n{stderr}"
    );
    assert!(
        stderr.contains("removing worker-a.pid: permission denied"),
        "stderr:\n{stderr}"
    );
}

#[test]
fn finish_mutants_run_preserves_signal_and_reports_cleanup_errors() {
    let (out, folder) = suite::new_run_folder().unwrap();
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let code = finish_mutants_run(
        mutants::Run::Stopped {
            signal: StopSignal::Interrupt,
            cleanup_errors: vec!["worker-a (pid 42) did not exit within 5 s".to_string()],
        },
        &out,
        Some(folder),
        &AtomicBool::new(false),
        &mut stdout,
        &mut stderr,
    );
    let kept = out.exists();
    let _ = fs::remove_dir_all(&out);

    let stdout = String::from_utf8(stdout).unwrap();
    let stderr = String::from_utf8(stderr).unwrap();
    assert_eq!(code, StopSignal::Interrupt.exit_code());
    assert!(kept, "run folder was removed on signal stop");
    assert!(
        stderr.contains("interrupted by SIGINT"),
        "stderr:\n{stderr}"
    );
    assert!(
        stderr.contains("worker-a (pid 42) did not exit within 5 s"),
        "stderr:\n{stderr}"
    );
    assert!(
        stdout.contains("the run folder is kept:"),
        "stdout:\n{stdout}"
    );
}

struct FailingWriter(io::ErrorKind);

impl Write for FailingWriter {
    fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
        Err(io::Error::new(self.0, "simulated write failure"))
    }

    fn flush(&mut self) -> io::Result<()> {
        Err(io::Error::new(self.0, "simulated flush failure"))
    }
}

fn killed_mutant_report(out: &Path) -> Report {
    let entry = mutants::MutantOutcome {
        cell: "plans/one".to_string(),
        mutant: "drop-rule".to_string(),
        outcome: Outcome {
            name: "plans/one [drop-rule]".to_string(),
            findings: vec![],
            took: Duration::from_millis(200),
            dir: out.join("plans/one/drop-rule"),
        },
        killed_by: Some("wrong worker".to_string()),
    };
    Report {
        outcomes: vec![entry],
        unmutated: vec![],
        cells: 1,
    }
}

#[test]
fn finish_mutants_run_fails_and_keeps_folder_on_report_write_error() {
    let (out, folder) = suite::new_run_folder().unwrap();
    let report = killed_mutant_report(&out);
    let mut stdout = FailingWriter(io::ErrorKind::StorageFull);
    let mut stderr = Vec::new();
    let code = finish_mutants_run(
        mutants::Run::Completed {
            report,
            cleanup_errors: vec![],
        },
        &out,
        Some(folder),
        &AtomicBool::new(false),
        &mut stdout,
        &mut stderr,
    );
    let kept = out.exists();
    let _ = fs::remove_dir_all(&out);

    let stderr = String::from_utf8(stderr).unwrap();
    assert_eq!(code, NO_RUN);
    assert!(kept, "run folder was removed despite report write error");
    assert!(
        stderr.contains("simulated write failure"),
        "stderr did not report write error:\n{stderr}"
    );
    assert!(
        stderr.contains("the run folder is kept:"),
        "stderr did not report kept folder:\n{stderr}"
    );
}

#[test]
fn finish_mutants_run_preserves_cleanup_exit_code_on_report_write_error() {
    let (out, folder) = suite::new_run_folder().unwrap();
    let report = killed_mutant_report(&out);
    let mut stdout = FailingWriter(io::ErrorKind::StorageFull);
    let mut stderr = Vec::new();
    let code = finish_mutants_run(
        mutants::Run::Completed {
            report,
            cleanup_errors: vec!["removing worker-a.pid: permission denied".to_string()],
        },
        &out,
        Some(folder),
        &AtomicBool::new(false),
        &mut stdout,
        &mut stderr,
    );
    let kept = out.exists();
    let _ = fs::remove_dir_all(&out);

    let stderr = String::from_utf8(stderr).unwrap();
    assert_eq!(code, suite::CLEANUP_FAILED);
    assert!(kept, "run folder was removed despite cleanup errors");
    assert!(
        stderr.contains("simulated write failure"),
        "stderr did not report write error:\n{stderr}"
    );
    assert!(
        stderr.contains("removing worker-a.pid: permission denied"),
        "stderr did not report cleanup error:\n{stderr}"
    );
    assert!(
        stderr.contains("the run folder is kept:"),
        "stderr did not report kept folder:\n{stderr}"
    );
}

#[test]
fn finish_mutants_run_ignores_broken_pipe() {
    let (out, folder) = suite::new_run_folder().unwrap();
    let report = killed_mutant_report(&out);
    let mut stdout = FailingWriter(io::ErrorKind::BrokenPipe);
    let mut stderr = Vec::new();
    let code = finish_mutants_run(
        mutants::Run::Completed {
            report,
            cleanup_errors: vec![],
        },
        &out,
        Some(folder),
        &AtomicBool::new(false),
        &mut stdout,
        &mut stderr,
    );
    let kept = out.exists();
    let _ = fs::remove_dir_all(&out);

    assert_eq!(code, suite::ALL_PASSED);
    assert!(
        !kept,
        "passing temporary folder should still be removed on BrokenPipe"
    );
    assert!(
        stderr.is_empty(),
        "stderr:\n{}",
        String::from_utf8_lossy(&stderr)
    );
}

#[test]
fn finish_run_fails_and_keeps_folder_on_report_write_error() {
    let (out, folder) = suite::new_run_folder().unwrap();
    let outcome = Outcome {
        name: "plans/one".to_string(),
        findings: vec![],
        took: Duration::from_millis(200),
        dir: out.join("plans/one"),
    };
    let mut stdout = FailingWriter(io::ErrorKind::StorageFull);
    let mut stderr = Vec::new();
    let code = finish_run(
        Run::Completed {
            outcomes: vec![outcome],
            cleanup_errors: vec![],
        },
        &out,
        Some(folder),
        &AtomicBool::new(false),
        &mut stdout,
        &mut stderr,
    );
    let kept = out.exists();
    let _ = fs::remove_dir_all(&out);

    let stderr = String::from_utf8(stderr).unwrap();
    assert_eq!(code, NO_RUN);
    assert!(kept, "run folder was removed despite report write error");
    assert!(
        stderr.contains("simulated write failure"),
        "stderr did not report write error:\n{stderr}"
    );
    assert!(
        stderr.contains("the run folder is kept:"),
        "stderr did not report kept folder:\n{stderr}"
    );
}

#[test]
fn report_mutants_to_propagates_non_broken_pipe_errors_for_empty_plan() {
    let report = Report {
        outcomes: vec![],
        unmutated: vec!["plans/single-least-load".to_string()],
        cells: 1,
    };
    let err =
        report_mutants_to(&report, &mut FailingWriter(io::ErrorKind::StorageFull)).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::StorageFull);
    assert_eq!(
        report_mutants_to(&report, &mut FailingWriter(io::ErrorKind::BrokenPipe)).unwrap(),
        suite::ALL_PASSED
    );
}

#[test]
fn finish_mutants_run_keeps_folder_when_interrupted_during_reporting() {
    let (out, folder) = suite::new_run_folder().unwrap();
    let report = killed_mutant_report(&out);
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let _code = finish_mutants_run(
        mutants::Run::Completed {
            report,
            cleanup_errors: vec![],
        },
        &out,
        Some(folder),
        &AtomicBool::new(true),
        &mut stdout,
        &mut stderr,
    );
    let kept = out.exists();
    let _ = fs::remove_dir_all(&out);
    assert!(kept, "run folder must not be removed once interrupted");
}
