use std::{
    fs,
    sync::{mpsc, Mutex},
    time::Duration,
};

use gateway_e2e::cell::{CELL_FILE, SPEC_FILE};

use super::*;

static SIGNAL_LOCK: Mutex<()> = Mutex::new(());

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
    let (out, _folder) = suite::new_run_folder().unwrap();
    let outcome = Outcome {
        name: "plans/one".to_string(),
        findings: vec![],
        took: Duration::from_millis(200),
        dir: out.join("plans/one"),
    };
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let finished = finish_run(
        Run::Completed {
            outcomes: vec![outcome],
            cleanup_errors: vec!["removing worker-a.pid: permission denied".to_string()],
        },
        &out,
        &mut stdout,
        &mut stderr,
    );
    let kept = out.exists();
    let _ = fs::remove_dir_all(&out);

    let stdout = String::from_utf8(stdout).unwrap();
    let stderr = String::from_utf8(stderr).unwrap();
    assert_eq!(finished, FinishOutcome::Keep(suite::CLEANUP_FAILED));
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
    let (out, _folder) = suite::new_run_folder().unwrap();
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let finished = finish_run(
        Run::Stopped {
            signal: StopSignal::Terminate,
            cleanup_errors: vec!["worker-a (pid 42) did not exit within 5 s".to_string()],
        },
        &out,
        &mut stdout,
        &mut stderr,
    );
    let kept = out.exists();
    let _ = fs::remove_dir_all(&out);

    let stdout = String::from_utf8(stdout).unwrap();
    let stderr = String::from_utf8(stderr).unwrap();
    assert_eq!(
        finished,
        FinishOutcome::Keep(StopSignal::Terminate.exit_code())
    );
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
    let (out, _folder) = suite::new_run_folder().unwrap();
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
    let finished = finish_mutants_run(
        mutants::Run::Completed {
            outcomes: report,
            cleanup_errors: vec!["removing worker-a.pid: permission denied".to_string()],
        },
        &out,
        &mut stdout,
        &mut stderr,
    );
    let kept = out.exists();
    let _ = fs::remove_dir_all(&out);

    let stdout = String::from_utf8(stdout).unwrap();
    let stderr = String::from_utf8(stderr).unwrap();
    assert_eq!(finished, FinishOutcome::Keep(suite::CLEANUP_FAILED));
    assert!(kept, "run folder was removed despite cleanup errors");
    assert!(
        stdout.contains("ok   plans/one [drop-rule]"),
        "stdout:\n{stdout}"
    );
    assert!(
        stdout.contains(
            "1 mutant: 1 killed, 0 failed; 0 of 1 cell without a mutant or not_under spec"
        ),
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
    let (out, _folder) = suite::new_run_folder().unwrap();
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let finished = finish_mutants_run(
        mutants::Run::Stopped {
            signal: StopSignal::Interrupt,
            cleanup_errors: vec!["worker-a (pid 42) did not exit within 5 s".to_string()],
        },
        &out,
        &mut stdout,
        &mut stderr,
    );
    let kept = out.exists();
    let _ = fs::remove_dir_all(&out);

    let stdout = String::from_utf8(stdout).unwrap();
    let stderr = String::from_utf8(stderr).unwrap();
    assert_eq!(
        finished,
        FinishOutcome::Keep(StopSignal::Interrupt.exit_code())
    );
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
    let (out, _folder) = suite::new_run_folder().unwrap();
    let outcome = passed_outcome(&out);
    let mut stdout = FailingWriter(io::ErrorKind::StorageFull);
    let mut stderr = Vec::new();
    let finished = finish_run(
        Run::Completed {
            outcomes: vec![outcome],
            cleanup_errors: vec![],
        },
        &out,
        &mut stdout,
        &mut stderr,
    );
    let kept = out.exists();
    let _ = fs::remove_dir_all(&out);

    let stderr = String::from_utf8(stderr).unwrap();
    assert_eq!(finished, FinishOutcome::Keep(NO_RUN));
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
    let (out, _folder) = suite::new_run_folder().unwrap();
    let outcome = passed_outcome(&out);
    let mut stdout = FailingWriter(io::ErrorKind::StorageFull);
    let mut stderr = Vec::new();
    let finished = finish_run(
        Run::Completed {
            outcomes: vec![outcome],
            cleanup_errors: vec!["removing worker-a.pid: permission denied".to_string()],
        },
        &out,
        &mut stdout,
        &mut stderr,
    );
    let kept = out.exists();
    let _ = fs::remove_dir_all(&out);

    let stderr = String::from_utf8(stderr).unwrap();
    assert_eq!(finished, FinishOutcome::Keep(suite::CLEANUP_FAILED));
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
    let (out, _folder) = suite::new_run_folder().unwrap();
    let mut stdout = FailingWriter(io::ErrorKind::BrokenPipe);
    let mut stderr = Vec::new();
    let passed = finish_run(
        Run::Completed {
            outcomes: vec![passed_outcome(&out)],
            cleanup_errors: vec![],
        },
        &out,
        &mut stdout,
        &mut stderr,
    );
    assert_eq!(passed, FinishOutcome::RemoveIfMade);
    assert!(
        stderr.is_empty(),
        "stderr:\n{}",
        String::from_utf8_lossy(&stderr)
    );

    let failed = finish_run(
        Run::Completed {
            outcomes: vec![failed_outcome(&out)],
            cleanup_errors: vec![],
        },
        &out,
        &mut stdout,
        &mut stderr,
    );
    let _ = fs::remove_dir_all(&out);
    assert_eq!(failed, FinishOutcome::Keep(suite::A_CELL_FAILED));
    assert!(
        stderr.is_empty(),
        "stderr:\n{}",
        String::from_utf8_lossy(&stderr)
    );
}

#[test]
fn finish_run_prints_failed_cell_and_keeps_folder() {
    let (out, _folder) = suite::new_run_folder().unwrap();
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let finished = finish_run(
        Run::Completed {
            outcomes: vec![failed_outcome(&out)],
            cleanup_errors: vec![],
        },
        &out,
        &mut stdout,
        &mut stderr,
    );
    let _ = fs::remove_dir_all(&out);

    let stdout = String::from_utf8(stdout).unwrap();
    assert_eq!(finished, FinishOutcome::Keep(suite::A_CELL_FAILED));
    assert!(
        stderr.is_empty(),
        "stderr:\n{}",
        String::from_utf8_lossy(&stderr)
    );
    assert!(stdout.contains("FAIL plans/fail"), "stdout:\n{stdout}");
    assert!(
        stdout.contains("     - expected 200, got 503"),
        "stdout:\n{stdout}"
    );
    assert!(
        stdout.contains("1 cell: 0 passed, 1 failed"),
        "stdout:\n{stdout}"
    );
    assert!(
        stdout.contains("the run folder is kept:"),
        "stdout:\n{stdout}"
    );
}

fn failed_outcome(out: &Path) -> Outcome {
    Outcome {
        name: "plans/fail".to_string(),
        findings: vec!["expected 200, got 503".to_string()],
        took: Duration::from_millis(200),
        dir: out.join("plans/fail"),
    }
}

struct FailOnSubstring {
    needle: &'static str,
    kind: io::ErrorKind,
    written: Vec<u8>,
}

impl FailOnSubstring {
    fn new(needle: &'static str, kind: io::ErrorKind) -> Self {
        Self {
            needle,
            kind,
            written: Vec::new(),
        }
    }
}

impl Write for FailOnSubstring {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let chunk = String::from_utf8_lossy(buf);
        if chunk.contains(self.needle) {
            return Err(io::Error::new(self.kind, "simulated write failure"));
        }
        self.written.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct RaiseOnFlush;

impl Write for RaiseOnFlush {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        Ok(buf.len())
    }

    #[expect(
        unsafe_code,
        reason = "test raises SIGTERM during stdout flush to exercise signal vs folder removal"
    )]
    fn flush(&mut self) -> io::Result<()> {
        // SAFETY: SIGTERM is handled by the installed Tokio signal listener.
        let rc = unsafe { libc::raise(libc::SIGTERM) };
        assert_eq!(rc, 0, "raise(SIGTERM) failed");
        Ok(())
    }
}

#[test]
fn report_to_propagates_non_broken_pipe_errors() {
    let root = tempfile::tempdir().unwrap();
    let passed = [passed_outcome(root.path())];
    let failed = [failed_outcome(root.path())];
    let err = report_to(&passed, &mut FailingWriter(io::ErrorKind::StorageFull)).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::StorageFull);
    assert_eq!(
        report_to(&passed, &mut FailingWriter(io::ErrorKind::BrokenPipe)).unwrap(),
        suite::ALL_PASSED
    );
    assert_eq!(
        report_to(&failed, &mut FailingWriter(io::ErrorKind::BrokenPipe)).unwrap(),
        suite::A_CELL_FAILED
    );
}

#[test]
fn finish_run_exits_no_run_when_kept_folder_write_fails() {
    let (out, _folder) = suite::new_run_folder().unwrap();
    let outcome = failed_outcome(&out);
    let mut stdout = FailOnSubstring::new("the run folder is kept:", io::ErrorKind::StorageFull);
    let mut stderr = Vec::new();
    let finished = finish_run(
        Run::Completed {
            outcomes: vec![outcome],
            cleanup_errors: vec![],
        },
        &out,
        &mut stdout,
        &mut stderr,
    );
    let kept = out.exists();
    let _ = fs::remove_dir_all(&out);

    let stderr = String::from_utf8(stderr).unwrap();
    assert_eq!(finished, FinishOutcome::Keep(NO_RUN));
    assert!(kept, "run folder was removed after failed cell");
    assert!(
        stderr.contains("the run folder is kept:"),
        "stderr did not report kept folder:\n{stderr}"
    );
}

#[test]
fn finish_documents_reports_kept_folder_and_exits_no_run_on_write_errors() {
    let (out, folder) = suite::new_run_folder().unwrap();
    let outcomes = [passed_outcome(&out)];
    let mut stderr = Vec::new();
    let code = finish_documents(
        &out,
        Some(folder),
        &outcomes,
        &mut FailingWriter(io::ErrorKind::StorageFull),
        &mut stderr,
    );
    let kept = out.exists();
    let _ = fs::remove_dir_all(&out);

    let stderr = String::from_utf8(stderr).unwrap();
    assert_eq!(code, NO_RUN);
    assert!(kept, "documents run folder was removed after report error");
    assert!(
        stderr.contains("the run folder is kept:") && stderr.contains(&out.display().to_string()),
        "stderr did not name retained documents folder:\n{stderr}"
    );

    let (out, folder) = suite::new_run_folder().unwrap();
    let outcomes = [failed_outcome(&out)];
    let mut stdout = FailOnSubstring::new("the run folder is kept:", io::ErrorKind::StorageFull);
    let mut stderr = Vec::new();
    let code = finish_documents(&out, Some(folder), &outcomes, &mut stdout, &mut stderr);
    let kept = out.exists();
    let _ = fs::remove_dir_all(&out);

    let stderr = String::from_utf8(stderr).unwrap();
    assert_eq!(code, NO_RUN);
    assert!(kept, "documents run folder was removed after failed case");
    assert!(
        stderr.contains("the run folder is kept:"),
        "stderr did not report kept folder:\n{stderr}"
    );
}

#[test]
fn finish_run_cleanup_error_falls_back_to_stderr_when_kept_folder_write_fails() {
    let (out, _folder) = suite::new_run_folder().unwrap();
    let outcome = passed_outcome(&out);
    let mut stdout = FailOnSubstring::new("the run folder is kept:", io::ErrorKind::StorageFull);
    let mut stderr = Vec::new();
    let finished = finish_run(
        Run::Completed {
            outcomes: vec![outcome],
            cleanup_errors: vec!["removing worker-a.pid: permission denied".to_string()],
        },
        &out,
        &mut stdout,
        &mut stderr,
    );
    let kept = out.exists();
    let _ = fs::remove_dir_all(&out);

    let stderr = String::from_utf8(stderr).unwrap();
    assert_eq!(finished, FinishOutcome::Keep(suite::CLEANUP_FAILED));
    assert!(kept, "run folder was removed despite cleanup errors");
    assert!(
        stderr.contains("the run folder is kept:"),
        "stderr did not report kept folder fallback:\n{stderr}"
    );
}

#[test]
fn finish_interruptibly_skips_folder_removal_when_interrupted() {
    let _serial = SIGNAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (out, folder) = suite::new_run_folder().unwrap();
    let runtime = Builder::new_multi_thread().enable_all().build().unwrap();
    let signals = runtime.block_on(async { Signals::install() }).unwrap();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let mut after_ran = false;
    let code = finish_interruptibly(
        runtime,
        signals,
        move || {
            #[expect(unsafe_code, reason = "test raises SIGTERM while reporting is blocked")]
            // SAFETY: SIGTERM is handled by the installed Tokio signal listener.
            let rc = unsafe { libc::raise(libc::SIGTERM) };
            assert_eq!(rc, 0, "raise(SIGTERM) failed");
            let _ = release_rx.recv_timeout(Duration::from_secs(10));
            FinishOutcome::RemoveIfMade
        },
        |outcome| {
            after_ran = true;
            close_after_report(outcome, &out, Some(folder))
        },
        io::sink(),
    );
    drop(release_tx);
    let kept = out.exists();
    let _ = fs::remove_dir_all(&out);

    assert_eq!(code, ExitCode::from(StopSignal::Terminate.exit_code()));
    assert!(!after_ran, "folder removal ran despite signal interrupt");
    assert!(kept, "run folder must not be removed once interrupted");
}

#[test]
fn close_after_report_removes_passing_folder_and_keeps_failed_or_replaced_folder() {
    let (passed_out, passed_folder) = suite::new_run_folder().unwrap();
    let passed = close_after_report(
        FinishOutcome::RemoveIfMade,
        &passed_out,
        Some(passed_folder),
    );
    let passed_removed = !passed_out.exists();
    let _ = fs::remove_dir_all(&passed_out);

    assert_eq!(passed, (suite::ALL_PASSED, None));
    assert!(passed_removed, "passing run folder was not removed");

    let (failed_out, failed_folder) = suite::new_run_folder().unwrap();
    let failed = close_after_report(
        FinishOutcome::Keep(suite::A_CELL_FAILED),
        &failed_out,
        Some(failed_folder),
    );
    let failed_kept = failed_out.exists();
    let _ = fs::remove_dir_all(&failed_out);

    assert_eq!(failed, (suite::A_CELL_FAILED, None));
    assert!(failed_kept, "failed run folder was removed");

    let (replaced_out, replaced_folder) = suite::new_run_folder().unwrap();
    fs::remove_dir(&replaced_out).unwrap();
    fs::create_dir(&replaced_out).unwrap();
    fs::write(replaced_out.join("keep"), "mine").unwrap();
    let replaced = close_after_report(
        FinishOutcome::RemoveIfMade,
        &replaced_out,
        Some(replaced_folder),
    );
    let replacement_kept = replaced_out.join("keep").is_file();
    let _ = fs::remove_dir_all(&replaced_out);

    let error = format!(
        "removing {}: the run folder was replaced",
        replaced_out.display()
    );
    assert_eq!(replaced, (suite::ALL_PASSED, Some(error)));
    assert!(replacement_kept, "the folder that replaced it was emptied");
}

#[test]
fn finish_interruptibly_does_not_delete_folder_when_signaled_during_report() {
    let _serial = SIGNAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (out, folder) = suite::new_run_folder().unwrap();
    for index in 0..400 {
        fs::write(out.join(format!("entry-{index}")), "x").unwrap();
    }
    let outcome = passed_outcome(&out);
    let runtime = Builder::new_multi_thread().enable_all().build().unwrap();
    let signals = runtime.block_on(async { Signals::install() }).unwrap();
    let out_for_task = out.clone();
    let code = finish_interruptibly(
        runtime,
        signals,
        move || {
            let mut stdout = RaiseOnFlush;
            let mut stderr = Vec::new();
            finish_run(
                Run::Completed {
                    outcomes: vec![outcome],
                    cleanup_errors: vec![],
                },
                &out_for_task,
                &mut stdout,
                &mut stderr,
            )
        },
        |finished| close_after_report(finished, &out, Some(folder)),
        io::sink(),
    );
    let exists = out.exists();
    let _ = fs::remove_dir_all(&out);

    assert!(
        (code == ExitCode::from(suite::ALL_PASSED) && !exists)
            || (code == ExitCode::from(StopSignal::Terminate.exit_code()) && exists),
        "inconsistent exit code {code:?} vs folder exists={exists}"
    );
}

const REMOVAL_ERROR: &str = "removing the run folder: refused";

struct WriteWith<F>(F);

impl<F: FnMut(&[u8])> Write for WriteWith<F> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        (self.0)(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn finish_interruptibly_with_error_line(
    report_panics: bool,
    stderr: impl Write + Send + 'static,
) -> ExitCode {
    let runtime = Builder::new_multi_thread().enable_all().build().unwrap();
    let signals = runtime.block_on(async { Signals::install() }).unwrap();
    finish_interruptibly(
        runtime,
        signals,
        move || {
            assert!(!report_panics, "no report");
            FinishOutcome::RemoveIfMade
        },
        |_| (suite::ALL_PASSED, Some(REMOVAL_ERROR.to_string())),
        stderr,
    )
}

#[test]
fn finish_interruptibly_exits_when_signaled_during_a_blocked_error_line_write() {
    let _serial = SIGNAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let ended = [false, true].map(|report_panics| {
        let (release, wait) = mpsc::channel::<()>();
        let (written, done) = mpsc::channel();
        let mut wait = Some(wait);
        let stderr = WriteWith(move |_: &[u8]| {
            if let Some(wait) = wait.take() {
                RaiseOnFlush.flush().unwrap();
                let _ = wait.recv_timeout(Duration::from_secs(10));
                let _ = written.send(());
            }
        });
        let code = finish_interruptibly_with_error_line(report_panics, stderr);
        let write = done.try_recv();
        drop(release);
        (code, write)
    });
    let terminated = ExitCode::from(StopSignal::Terminate.exit_code());
    let still_blocked = Err(mpsc::TryRecvError::Empty);
    assert_eq!(ended, [(terminated, still_blocked); 2]);
}

#[test]
fn finish_interruptibly_writes_the_error_line_and_keeps_the_exit_code() {
    let _serial = SIGNAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let [removal_failed, report_panicked] = [false, true].map(|report_panics| {
        let (written, chunks) = mpsc::channel();
        let stderr = WriteWith(move |chunk: &[u8]| {
            let _ = written.send(chunk.to_vec());
        });
        let code = finish_interruptibly_with_error_line(report_panics, stderr);
        let line = String::from_utf8(chunks.iter().flatten().collect()).unwrap();
        (code, line)
    });
    let line = format!("gateway-e2e: {REMOVAL_ERROR}\n");
    assert_eq!(removal_failed, (ExitCode::from(suite::ALL_PASSED), line));
    let (code, line) = report_panicked;
    assert_eq!(code, ExitCode::from(NO_RUN));
    assert!(
        line.starts_with("gateway-e2e: reporting failed: ") && line.ends_with('\n'),
        "{line:?}"
    );
}

#[test]
fn finish_interruptibly_exits_when_stopped_run_grace_expires() {
    let _serial = SIGNAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let ended = [StopSignal::Interrupt, StopSignal::Terminate].map(|stop| {
        let runtime = Builder::new_multi_thread().enable_all().build().unwrap();
        let mut signals = runtime.block_on(async { Signals::install() }).unwrap();
        let expired = Instant::now()
            .checked_sub(Duration::from_secs(1))
            .unwrap_or_else(Instant::now);
        signals.stopped = Some((stop, Some(expired)));
        let (release, wait) = mpsc::channel::<()>();
        let (written, done) = mpsc::channel();
        let mut after_ran = false;
        let code = finish_interruptibly(
            runtime,
            signals,
            move || {
                let _ = wait.recv_timeout(Duration::from_secs(10));
                let _ = written.send(());
                FinishOutcome::Keep(suite::ALL_PASSED)
            },
            |_| {
                after_ran = true;
                (suite::ALL_PASSED, None)
            },
            io::sink(),
        );
        let report = done.try_recv();
        drop(release);
        (code, report, after_ran)
    });
    let still_blocked = Err(mpsc::TryRecvError::Empty);
    assert_eq!(
        ended,
        [
            (
                ExitCode::from(StopSignal::Interrupt.exit_code()),
                still_blocked,
                false,
            ),
            (
                ExitCode::from(StopSignal::Terminate.exit_code()),
                still_blocked,
                false,
            ),
        ]
    );
}

#[test]
fn finish_interruptibly_honors_second_signal_and_fast_report_before_grace_expires() {
    let _serial = SIGNAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let runtime = Builder::new_multi_thread().enable_all().build().unwrap();
    let mut signals = runtime.block_on(async { Signals::install() }).unwrap();
    signals.stopped = Some((
        StopSignal::Interrupt,
        Some(Instant::now() + Duration::from_secs(60)),
    ));
    let mut after_ran = false;
    let fast = finish_interruptibly(
        runtime,
        signals,
        || FinishOutcome::Keep(StopSignal::Interrupt.exit_code()),
        |_| {
            after_ran = true;
            (StopSignal::Interrupt.exit_code(), None)
        },
        io::sink(),
    );
    assert_eq!(fast, ExitCode::from(StopSignal::Interrupt.exit_code()));
    assert!(
        after_ran,
        "report before grace expired skipped after_report"
    );

    let runtime = Builder::new_multi_thread().enable_all().build().unwrap();
    let mut signals = runtime.block_on(async { Signals::install() }).unwrap();
    signals.stopped = Some((
        StopSignal::Interrupt,
        Some(Instant::now() + Duration::from_secs(60)),
    ));
    let (release, wait) = mpsc::channel::<()>();
    let (written, done) = mpsc::channel();
    let code = finish_interruptibly(
        runtime,
        signals,
        move || {
            RaiseOnFlush.flush().unwrap();
            let _ = wait.recv_timeout(Duration::from_secs(10));
            let _ = written.send(());
            FinishOutcome::Keep(StopSignal::Interrupt.exit_code())
        },
        |_| (StopSignal::Interrupt.exit_code(), None),
        io::sink(),
    );
    let report = done.try_recv();
    drop(release);
    assert_eq!(
        (code, report),
        (
            ExitCode::from(StopSignal::Terminate.exit_code()),
            Err(mpsc::TryRecvError::Empty),
        )
    );
}

#[test]
fn finish_stop_arms_grace_after_signal_without_run_stopped() {
    let _serial = SIGNAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let runtime = Builder::new_multi_thread().enable_all().build().unwrap();
    let (mut signals, before, after) = runtime.block_on(async {
        let mut signals = Signals::install().unwrap();
        RaiseOnFlush.flush().unwrap();
        assert_eq!(signals.next().await, StopSignal::Terminate);
        let before = Instant::now();
        signals.finish_stop().await;
        let after = Instant::now();
        (signals, before, after)
    });
    let Some((signal, Some(deadline))) = signals.stopped else {
        panic!("stop grace was not armed after signal");
    };
    assert_eq!(signal, StopSignal::Terminate);
    assert_eq!(STOP_REPORT_GRACE, Duration::from_secs(2));
    assert!(
        before + STOP_REPORT_GRACE <= deadline && deadline <= after + STOP_REPORT_GRACE,
        "armed deadline {deadline:?} outside [{before:?}, {after:?}] + {STOP_REPORT_GRACE:?}"
    );

    let (release, wait) = mpsc::channel::<()>();
    let (written, done) = mpsc::channel();
    signals.stopped = Some((
        signal,
        Some(
            Instant::now()
                .checked_sub(Duration::from_secs(1))
                .unwrap_or_else(Instant::now),
        ),
    ));
    let code = finish_interruptibly(
        runtime,
        signals,
        move || {
            let _ = wait.recv_timeout(Duration::from_secs(10));
            let _ = written.send(());
            FinishOutcome::Keep(NO_RUN)
        },
        |_| (NO_RUN, None),
        io::sink(),
    );
    let blocked = done.try_recv();
    drop(release);
    assert_eq!(
        (code, blocked),
        (
            ExitCode::from(StopSignal::Terminate.exit_code()),
            Err(mpsc::TryRecvError::Empty),
        )
    );

    let runtime = Builder::new_multi_thread().enable_all().build().unwrap();
    let signals = runtime.block_on(async {
        let mut signals = Signals::install().unwrap();
        signals.finish_stop().await;
        signals
    });
    assert_eq!(signals.stopped, None);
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

fn failed_mutant_report(out: &Path) -> Report {
    let entry = mutants::MutantOutcome {
        cell: "plans/one".to_string(),
        mutant: "drop-rule".to_string(),
        outcome: Outcome {
            name: "plans/one [drop-rule]".to_string(),
            findings: vec!["the cell still passed under mutant `drop-rule`".to_string()],
            took: Duration::from_millis(200),
            dir: out.join("plans/one/drop-rule"),
        },
        killed_by: None,
    };
    Report {
        outcomes: vec![entry],
        unmutated: vec![],
        cells: 1,
    }
}

#[test]
fn finish_mutants_run_fails_and_keeps_folder_on_report_write_error() {
    let (out, _folder) = suite::new_run_folder().unwrap();
    let report = killed_mutant_report(&out);
    let mut stdout = FailingWriter(io::ErrorKind::StorageFull);
    let mut stderr = Vec::new();
    let finished = finish_mutants_run(
        mutants::Run::Completed {
            outcomes: report,
            cleanup_errors: vec![],
        },
        &out,
        &mut stdout,
        &mut stderr,
    );
    let kept = out.exists();
    let _ = fs::remove_dir_all(&out);

    let stderr = String::from_utf8(stderr).unwrap();
    assert_eq!(finished, FinishOutcome::Keep(NO_RUN));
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
    let (out, _folder) = suite::new_run_folder().unwrap();
    let report = killed_mutant_report(&out);
    let mut stdout = FailingWriter(io::ErrorKind::StorageFull);
    let mut stderr = Vec::new();
    let finished = finish_mutants_run(
        mutants::Run::Completed {
            outcomes: report,
            cleanup_errors: vec!["removing worker-a.pid: permission denied".to_string()],
        },
        &out,
        &mut stdout,
        &mut stderr,
    );
    let kept = out.exists();
    let _ = fs::remove_dir_all(&out);

    let stderr = String::from_utf8(stderr).unwrap();
    assert_eq!(finished, FinishOutcome::Keep(suite::CLEANUP_FAILED));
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
    let (out, _folder) = suite::new_run_folder().unwrap();
    let mut stdout = FailingWriter(io::ErrorKind::BrokenPipe);
    let mut stderr = Vec::new();
    let passed = finish_mutants_run(
        mutants::Run::Completed {
            outcomes: killed_mutant_report(&out),
            cleanup_errors: vec![],
        },
        &out,
        &mut stdout,
        &mut stderr,
    );
    assert_eq!(passed, FinishOutcome::RemoveIfMade);
    assert!(
        stderr.is_empty(),
        "stderr:\n{}",
        String::from_utf8_lossy(&stderr)
    );

    let failed = finish_mutants_run(
        mutants::Run::Completed {
            outcomes: failed_mutant_report(&out),
            cleanup_errors: vec![],
        },
        &out,
        &mut stdout,
        &mut stderr,
    );
    let _ = fs::remove_dir_all(&out);
    assert_eq!(failed, FinishOutcome::Keep(suite::A_CELL_FAILED));
    assert!(
        stderr.is_empty(),
        "stderr:\n{}",
        String::from_utf8_lossy(&stderr)
    );
}

#[test]
fn finish_mutants_run_exits_no_run_when_kept_folder_write_fails() {
    let (out, _folder) = suite::new_run_folder().unwrap();
    let report = failed_mutant_report(&out);
    let mut stdout = FailOnSubstring::new("the run folder is kept:", io::ErrorKind::StorageFull);
    let mut stderr = Vec::new();
    let finished = finish_mutants_run(
        mutants::Run::Completed {
            outcomes: report,
            cleanup_errors: vec![],
        },
        &out,
        &mut stdout,
        &mut stderr,
    );
    let kept = out.exists();
    let _ = fs::remove_dir_all(&out);

    let stderr = String::from_utf8(stderr).unwrap();
    assert_eq!(finished, FinishOutcome::Keep(NO_RUN));
    assert!(kept, "run folder was removed after failed mutant");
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

struct FailingFlush(io::ErrorKind);

impl Write for FailingFlush {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Err(io::Error::new(self.0, "simulated flush failure"))
    }
}

fn cells_args(root: &Path) -> CellsArgs {
    CellsArgs {
        cells: root.to_path_buf(),
    }
}

fn coverage_args(root: &Path, check: bool) -> CoverageCmd {
    CoverageCmd {
        cells: cells_args(root),
        check,
    }
}

fn list_and_coverage<W: Write>(out: impl Fn() -> W) -> [Result<ExitCode, String>; 3] {
    let root = tempfile::tempdir().unwrap();
    cell_at(root.path(), "plans/alone", "");
    [
        list(cells_args(root.path()), &mut out()),
        coverage(coverage_args(root.path(), false), &mut out()),
        coverage(coverage_args(root.path(), true), &mut out()),
    ]
    .map(|answer| answer.map_err(|error| format!("{error:#}")))
}

#[test]
fn list_prints_a_line_a_cell_and_coverage_its_tables_or_its_findings_then_the_totals() {
    let root = tempfile::tempdir().unwrap();
    cell_at(root.path(), "plans/alone", "");
    cell_at(root.path(), "plans/beside", "");
    let read = Coverage::read(&load(root.path(), &[]).unwrap()).unwrap();
    let totals = read.totals();

    let mut listed = Vec::new();
    let code = list(cells_args(root.path()), &mut listed).unwrap();
    assert_eq!(code, ExitCode::SUCCESS);
    assert_eq!(
        String::from_utf8(listed).unwrap(),
        "plans/alone: A cell.\nplans/beside: A cell.\n"
    );

    let cases = [
        (false, read.tables(), ExitCode::SUCCESS),
        (true, read.findings().join("\n") + "\n", ExitCode::FAILURE),
    ];
    for (check, body, expected) in cases {
        let mut printed = Vec::new();
        let code = coverage(coverage_args(root.path(), check), &mut printed).unwrap();
        assert_eq!(code, expected, "check: {check}");
        assert_eq!(
            String::from_utf8(printed).unwrap(),
            format!("{body}{totals}\n"),
            "check: {check}"
        );
    }
}

/// The crate's own cells are the one input whose check is clean: the gaps file must be exact
/// for them, by the coverage test over the same folder.
#[test]
fn a_clean_coverage_check_prints_the_totals_alone_and_exits_0() {
    let cells = Path::new(env!("CARGO_MANIFEST_DIR")).join("cells");
    let read = Coverage::read(&load(&cells, &[]).unwrap()).unwrap();
    let mut printed = Vec::new();
    let code = coverage(coverage_args(&cells, true), &mut printed).unwrap();
    assert_eq!(code, ExitCode::SUCCESS);
    assert_eq!(
        String::from_utf8(printed).unwrap(),
        format!("{}\n", read.totals())
    );
}

#[test]
fn list_and_coverage_ignore_broken_pipe() {
    let closed = io::ErrorKind::BrokenPipe;
    let written = [
        Ok(ExitCode::SUCCESS),
        Ok(ExitCode::SUCCESS),
        Ok(ExitCode::FAILURE),
    ];
    assert_eq!(list_and_coverage(Vec::<u8>::new), written);
    assert_eq!(list_and_coverage(|| FailingWriter(closed)), written);
    assert_eq!(list_and_coverage(|| FailingFlush(closed)), written);
}

#[test]
fn list_and_coverage_propagate_non_broken_pipe_errors() {
    let full = io::ErrorKind::StorageFull;
    let refused = |cause: &str| {
        [
            Err(format!("writing list: {cause}")),
            Err(format!("writing coverage: {cause}")),
            Err(format!("writing coverage: {cause}")),
        ]
    };
    assert_eq!(
        list_and_coverage(|| FailingWriter(full)),
        refused("simulated write failure")
    );
    assert_eq!(
        list_and_coverage(|| FailingFlush(full)),
        refused("simulated flush failure")
    );
}
