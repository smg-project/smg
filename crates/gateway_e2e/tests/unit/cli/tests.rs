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

struct FailingWriter(io::ErrorKind);

impl Write for FailingWriter {
    fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
        Err(io::Error::new(self.0, "simulated write failure"))
    }

    fn flush(&mut self) -> io::Result<()> {
        Err(io::Error::new(self.0, "simulated flush failure"))
    }
}

fn passed_outcome(out: &Path) -> Outcome {
    Outcome {
        name: "plans/one".to_string(),
        findings: vec![],
        took: Duration::from_millis(200),
        dir: out.join("plans/one"),
    }
}

#[test]
fn finish_run_fails_and_keeps_folder_on_report_write_error() {
    let (out, folder) = suite::new_run_folder().unwrap();
    let outcome = passed_outcome(&out);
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
fn finish_run_preserves_cleanup_exit_code_on_report_write_error() {
    let (out, folder) = suite::new_run_folder().unwrap();
    let outcome = passed_outcome(&out);
    let mut stdout = FailingWriter(io::ErrorKind::StorageFull);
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
fn finish_run_ignores_broken_pipe() {
    let (out, folder) = suite::new_run_folder().unwrap();
    let outcome = passed_outcome(&out);
    let mut stdout = FailingWriter(io::ErrorKind::BrokenPipe);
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
fn finish_run_keeps_folder_when_interrupted_during_reporting() {
    let (out, folder) = suite::new_run_folder().unwrap();
    let outcome = passed_outcome(&out);
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let _code = finish_run(
        Run::Completed {
            outcomes: vec![outcome],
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

#[test]
fn report_to_propagates_non_broken_pipe_errors() {
    let root = tempfile::tempdir().unwrap();
    let outcomes = [passed_outcome(root.path())];
    let err = report_to(&outcomes, &mut FailingWriter(io::ErrorKind::StorageFull)).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::StorageFull);
    assert_eq!(
        report_to(&outcomes, &mut FailingWriter(io::ErrorKind::BrokenPipe)).unwrap(),
        suite::ALL_PASSED
    );
}
