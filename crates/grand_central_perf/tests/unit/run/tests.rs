use std::{
    fs::{OpenOptions, Permissions},
    hint::black_box,
    os::unix::fs::{symlink, PermissionsExt},
    sync::atomic::{AtomicBool, Ordering},
};

use super::*;

const STATUS: &str = "Name:\tin_process\nVmPeak:\t  200000 kB\nVmHWM:\t    9200 kB\nVmRSS:\t    9100 kB\nRssAnon:\t    5300 kB\nRssFile:\t    3800 kB\nRssShmem:\t       0 kB\nThreads:\t2\n";

/// A shell line as a program's line: the shell is the program.
fn shell(line: &str) -> Vec<String> {
    vec!["-c".to_string(), line.to_string()]
}

#[test]
fn the_words_of_a_result_line_are_its_key_value_words() {
    let engine = "warm\ncell=power_of_two workers=64 callers=1 allocations_per_decision=1.0081 decisions=60000 ns_per_decision=392.3 entry=place\n\n";
    let words = words_of(engine);
    assert_eq!(words["cell"], "power_of_two");
    assert_eq!(words["decisions"], "60000");
    assert_eq!(words["ns_per_decision"], "392.3");
    // A line's name, a word with no `=`, is no word of it.
    let asked = words_of("policy_asked_placing/answered/8 requests=4000 answered=4000\n");
    assert_eq!(asked.len(), 2);
    assert_eq!(asked["requests"], "4000");
    assert!(words_of("").is_empty());
}

#[test]
fn a_read_keeps_the_largest_sets_and_the_last_file_part() {
    let fields = status_fields(STATUS);
    assert_eq!(fields["VmRSS"], 9_100);
    assert_eq!(fields["RssAnon"], 5_300);
    assert_eq!(fields.len(), 4);
    let mut memory = Memory::default();
    memory.take(STATUS);
    memory.take(&STATUS.replace("5300", "4100").replace("3800", "3900"));
    // A process that is leaving has no memory lines: such a read is none.
    memory.take("Name:\tin_process\nState:\tZ (zombie)\n");
    // A record with no anonymous part would read as a set of nothing: it is none too.
    memory.take("VmHWM:\t   99999 kB\nVmRSS:\t   99999 kB\n");
    assert_eq!(
        memory,
        Memory {
            anon_kb: 5_300,
            rss_kb: 9_100,
            file_kb: 3_900,
            hwm_kb: 9_200,
            samples: 2
        }
    );
}

#[test]
fn a_system_whose_status_file_has_no_memory_lines_is_refused_by_name() {
    let scratch = tempfile::tempdir().unwrap();
    let missing = scratch.path().join("status");
    let error = format!("{:#}", memory_readable(&missing).unwrap_err());
    assert!(
        error.contains("/proc/<pid>/status") && error.contains("Linux"),
        "{error}"
    );
    fs::write(&missing, "Name:\tsh\nVmRSS:\t    9100 kB\n").unwrap();
    let error = format!("{:#}", memory_readable(&missing).unwrap_err());
    assert!(
        error.contains("RssAnon") && error.contains("Linux"),
        "{error}"
    );
    fs::write(&missing, STATUS).unwrap();
    memory_readable(&missing).unwrap();
}

/// Linux cuts a process name at 15 bytes, which may split a character in two.
#[test]
fn a_status_whose_name_is_cut_inside_a_character_is_read_for_its_memory() {
    let scratch = tempfile::tempdir().unwrap();
    let status = scratch.path().join("status");
    let cut_name = &"αβγδεζηθ".as_bytes()[..15];
    let text = STATUS.replace("Name:\tin_process\n", "");
    fs::write(
        &status,
        [b"Name:\t", cut_name, b"\n", text.as_bytes()].concat(),
    )
    .unwrap();
    let mut memory = Memory::default();
    memory.take(&read_status(&status).unwrap());
    assert_eq!((memory.rss_kb, memory.samples), (9_100, 1));
    memory_readable(&status).unwrap();
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "reads memory from /proc, which only Linux has"
)]
fn a_plain_run_of_a_program_whose_name_is_cut_inside_a_character_gives_its_memory() {
    let scratch = tempfile::tempdir().unwrap();
    // The kernel names a process by its file, so a script under this name has a cut name.
    let program = scratch.path().join("αβγδεζηθ");
    // A child writes it, so no fork of another test holds it open to write ("Text file busy").
    let written = Command::new("/bin/sh")
        .args(shell(
            r#"printf '#!/bin/sh\nsleep 0.2; echo cell=shell\n' > "$0" && chmod 755 "$0""#,
        ))
        .arg(&program)
        .status()
        .unwrap();
    assert!(written.success());
    let ran = plain(&program, &[], None, &scratch.path().join("run")).unwrap();
    assert!(ran.memory.samples > 0, "{:?}", ran.memory);
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "reads memory from /proc, which only Linux has"
)]
fn a_plain_run_gives_its_words_and_its_memory() {
    let scratch = tempfile::tempdir().unwrap();
    // The shell lives a fifth of a second, so that its memory is read.
    let line = shell("sleep 0.2; echo cell=shell decisions=3 ns_per_decision=1.5 rate=NaN top=inf");
    let ran = plain(Path::new("/bin/sh"), &line, None, scratch.path()).unwrap();
    assert_eq!(ran.words["cell"], "shell");
    assert_eq!(ran.number("decisions").unwrap(), 3.0);
    assert_eq!(ran.number("ns_per_decision").unwrap(), 1.5);
    assert!(ran.number("absent").is_err() && ran.number("cell").is_err());
    // A word that is no finite number is no figure.
    assert!(ran.number("rate").is_err() && ran.number("top").is_err());
    assert!(
        ran.memory.samples > 0 && ran.memory.rss_kb > 0,
        "{:?}",
        ran.memory
    );
    assert!(ran.seconds >= 0.2);
}

/// More than a shell holds, and less than the tests below hold ahead of one.
const OVER_A_SHELL_KB: u64 = 12 * 1024;

/// The starter's other threads keep its memory map locked. A child waits for that map between
/// its start and its change of image, so a read taken at once finds the starter's memory in it.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "reads memory from /proc, which only Linux has"
)]
fn a_plain_run_reads_none_of_its_starters_memory() {
    let scratch = tempfile::tempdir().unwrap();
    let held = black_box(vec![1u8; 64 << 20]);
    let line = shell("echo cell=shell");
    let done = AtomicBool::new(false);
    let runs: Vec<_> = thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                while !done.load(Ordering::Relaxed) {
                    drop(black_box(vec![0u8; 64 << 20]));
                }
            });
        }
        let runs = (0..40).map(|_| plain(Path::new("/bin/sh"), &line, None, scratch.path()));
        let runs = runs.collect();
        done.store(true, Ordering::Relaxed);
        runs
    });
    let largest = runs.into_iter().map(|ran| ran.unwrap().memory.hwm_kb).max();
    assert!(
        largest < Some(OVER_A_SHELL_KB),
        "{largest:?} kB read of a shell, by a starter that holds {} MB",
        held.len() >> 20
    );
}

/// A plain run, by a thread named `starter`, of a stand-in for a child that is not yet its
/// program: under `name` it holds 16 MB for a fifth of a second, then becomes a shell.
fn reads_no_memory_of_a_held_image(name: &str, cores: Option<&str>) {
    let scratch = tempfile::tempdir().unwrap();
    let draft = scratch.path().join("draft");
    let text = "#!/bin/sh\nheld=$(printf %016777216d 0)\nsleep 0.2\nexec /bin/sh -c 'sleep 0.2; echo cell=shell'\n";
    fs::write(&draft, text).unwrap();
    fs::set_permissions(&draft, Permissions::from_mode(0o755)).unwrap();
    // A child copies it, so no fork of another test holds it open to write ("Text file busy").
    let held = scratch.path().join(name);
    let copied = Command::new("cp").arg(&draft).arg(&held).status().unwrap();
    assert!(copied.success());
    let starter = thread::Builder::new().name("starter".to_string());
    let run = || plain(&held, &[], cores, &scratch.path().join("run"));
    let ran = thread::scope(|scope| starter.spawn_scoped(scope, run).unwrap().join().unwrap());
    let memory = ran.unwrap().memory;
    assert!(
        memory.samples > 0 && memory.hwm_kb < OVER_A_SHELL_KB,
        "{memory:?}"
    );
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "reads memory from /proc, which only Linux has"
)]
fn a_plain_run_reads_no_memory_of_a_child_that_bears_its_starters_name() {
    reads_no_memory_of_a_held_image("starter", None);
}

fn first_allowed_cpu() -> String {
    let status = fs::read_to_string("/proc/self/status").unwrap();
    let allowed = status
        .lines()
        .find_map(|line| line.strip_prefix("Cpus_allowed_list:"));
    allowed
        .unwrap()
        .trim()
        .split([',', '-'])
        .next()
        .unwrap()
        .to_string()
}

fn has_taskset() -> bool {
    match Command::new("taskset")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
    {
        Ok(_) => true,
        Err(error) if error.kind() == ErrorKind::NotFound => false,
        Err(error) => panic!("checking for taskset: {error}"),
    }
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "reads memory from /proc, which only Linux has"
)]
fn a_pinned_run_reads_no_memory_of_a_child_that_bears_the_pinning_tools_name() {
    if !has_taskset() {
        return;
    }
    reads_no_memory_of_a_held_image("taskset", Some(&first_allowed_cpu()));
}

#[test]
fn starter_identity_fails_with_context_when_status_or_exe_is_unreadable() {
    let scratch = tempfile::tempdir().unwrap();
    let missing = scratch.path().join("missing");
    let missing_text = missing.display().to_string();
    let status = scratch.path().join("status");
    fs::write(&status, STATUS).unwrap();
    let status_text = status.display().to_string();
    let exe = scratch.path().join("exe");
    symlink(&status, &exe).unwrap();
    let exe_text = exe.display().to_string();

    let error = format!("{:#}", starter_id(&missing_text, &exe_text).unwrap_err());
    assert!(error.contains(&missing_text), "{error}");

    let error = format!("{:#}", starter_id(&status_text, &missing_text).unwrap_err());
    assert!(error.contains(&missing_text), "{error}");

    assert_eq!(
        starter_id(&status_text, &exe_text).unwrap(),
        ("in_process".to_string(), status)
    );
}

#[test]
fn exe_matches_retains_unexpected_errors_and_ignores_exit_races() {
    let scratch = tempfile::tempdir().unwrap();
    let target = scratch.path().join("target");
    fs::write(&target, b"").unwrap();
    let link = scratch.path().join("exe");
    symlink(&target, &link).unwrap();

    let mut error = None;
    assert!(exe_matches(&link, &target, &mut error));
    assert!(error.is_none());

    let missing = scratch.path().join("gone");
    assert!(!exe_matches(&missing, &target, &mut error));
    assert!(error.is_none());

    assert!(!exe_matches(&target, &target, &mut error));
    assert_eq!(
        error.as_ref().map(io::Error::kind),
        Some(ErrorKind::InvalidInput)
    );
    assert!(!exe_matches(&missing, &target, &mut error));
    assert_eq!(
        error.as_ref().map(io::Error::kind),
        Some(ErrorKind::InvalidInput)
    );

    let denied_dir = scratch.path().join("denied");
    fs::create_dir(&denied_dir).unwrap();
    let denied_link = denied_dir.join("exe");
    symlink(&target, &denied_link).unwrap();
    fs::set_permissions(&denied_dir, Permissions::from_mode(0o000)).unwrap();
    let denied = matches!(
        fs::read_link(&denied_link),
        Err(ref e) if e.kind() == ErrorKind::PermissionDenied
    );
    let mut perm_error = None;
    let matched = exe_matches(&denied_link, &target, &mut perm_error);
    fs::set_permissions(&denied_dir, Permissions::from_mode(0o700)).unwrap();
    if denied {
        assert!(!matched);
        assert_eq!(
            perm_error.as_ref().map(io::Error::kind),
            Some(ErrorKind::PermissionDenied)
        );
    }
}

#[test]
fn sampling_skips_the_first_read_that_shows_the_program() {
    let with_hwm = |name: &str, kb: &str| {
        STATUS
            .replace("in_process", name)
            .replace("9200", kb)
            .replace("9100", kb)
            .replace("5300", kb)
    };
    let starter_64mb = with_hwm("grand-central-p", "65536");
    let program_64mb = with_hwm("in_process", "65536");
    let program_2mb = with_hwm("in_process", "2048");
    let ahead = [Some("grand-central-p"), Some("taskset")];

    let mut memory = Memory::default();
    let mut ready = false;
    assert!(!memory.sample(&mut ready, &starter_64mb, &ahead));
    assert!(!ready && memory.samples == 0);
    // First read carrying the new name can pair the old mm with the new name: skip and reread.
    assert!(memory.sample(&mut ready, &program_64mb, &ahead));
    assert!(ready && memory.samples == 0);
    assert!(!memory.sample(&mut ready, &program_2mb, &ahead));
    assert_eq!((memory.samples, memory.hwm_kb), (1, 2048));

    // Matching `/proc/<pid>/exe` opens the gate for a colliding name, still skipping that read.
    let mut memory = Memory::default();
    let mut ready = false;
    assert!(memory.sample(&mut ready, &starter_64mb, &[]));
    assert!(ready && memory.samples == 0);
    let colliding_2mb = with_hwm("grand-central-p", "2048");
    assert!(!memory.sample(&mut ready, &colliding_2mb, &ahead));
    assert_eq!((memory.samples, memory.hwm_kb), (1, 2048));
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "reads memory from /proc, which only Linux has"
)]
fn a_plain_run_reads_a_program_whose_name_collides_with_the_starters() {
    let scratch = tempfile::tempdir().unwrap();
    // Both names truncate at 15 bytes to `grand-central-p`.
    let program = scratch.path().join("grand-central-probe");
    let copied = Command::new("cp")
        .arg("/bin/sh")
        .arg(&program)
        .status()
        .unwrap();
    assert!(copied.success());
    let line = shell("sleep 0.2; echo cell=shell");
    let run_colliding = |args: &[String], cores: Option<&str>, dir: &str| {
        let starter = thread::Builder::new().name("grand-central-perf".to_string());
        thread::scope(|scope| {
            starter
                .spawn_scoped(scope, || {
                    let status = read_status(Path::new("/proc/thread-self/status")).unwrap();
                    assert_eq!(name_of(&status), &"grand-central-probe"[..15]);
                    plain(&program, args, cores, &scratch.path().join(dir))
                })
                .unwrap()
                .join()
                .unwrap()
        })
    };

    let ran = run_colliding(&line, None, "unpinned").unwrap();
    assert!(
        ran.memory.samples > 0 && ran.memory.rss_kb > 0,
        "{:?}",
        ran.memory
    );

    if has_taskset() {
        let cpu = first_allowed_cpu();
        let ran = run_colliding(&line, Some(&cpu), "pinned").unwrap();
        assert!(
            ran.memory.samples > 0 && ran.memory.rss_kb > 0,
            "{:?}",
            ran.memory
        );
    }

    fs::set_permissions(&program, Permissions::from_mode(0o111)).unwrap();
    // exec hides an unreadable exe after switching memory (and not at suid_dumpable=1), so a read
    // can still match it and sample; only an unread `Ok` hides the lookup error.
    match run_colliding(&line, None, "exec-only") {
        Ok(ran) => assert!(ran.memory.samples > 0, "{:?}", ran.memory),
        Err(error) => {
            let error = format!("{error:#}");
            assert!(
                error.contains("/proc/")
                    && error.contains("/exe")
                    && error.contains("Permission denied"),
                "{error}"
            );
        }
    }

    let later = shell("sleep 0.2; exec /bin/sh -c 'sleep 0.2; echo cell=shell'");
    let ran = run_colliding(&later, None, "exec-only-later").unwrap();
    assert!(ran.memory.samples > 0, "{:?}", ran.memory);

    let broken = shell("sleep 0.2; printf '%s%s\\n' bo om >&2; exit 3");
    let error = format!(
        "{:#}",
        run_colliding(&broken, None, "exec-only-broken").unwrap_err()
    );
    assert!(error.ends_with("exit status: 3: boom"), "{error}");
}

#[test]
fn a_run_that_fails_says_what_the_program_said() {
    let scratch = tempfile::tempdir().unwrap();
    let broken = shell("echo a switch nobody reads >&2; exit 3");
    let error = plain(Path::new("/bin/sh"), &broken, None, scratch.path()).unwrap_err();
    assert!(
        format!("{error:#}").contains("a switch nobody reads"),
        "{error:#}"
    );
    let silent = shell("true");
    let error = plain(Path::new("/bin/sh"), &silent, None, scratch.path()).unwrap_err();
    assert!(format!("{error:#}").contains("no result line"), "{error:#}");
    let absent = plain(Path::new("/no/such/program"), &[], None, scratch.path());
    assert!(absent.is_err());
}

/// A program file of its own, which says `cell=shell`.
fn script(dir: &Path) -> PathBuf {
    let path = dir.join("program");
    fs::write(&path, "#!/bin/sh\necho cell=shell\n").unwrap();
    fs::set_permissions(&path, Permissions::from_mode(0o755)).unwrap();
    path
}

/// While it lives, `program` is open for writing, so no start of it succeeds.
fn writer(program: &Path) -> File {
    OpenOptions::new().append(true).open(program).unwrap()
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "Linux refuses to start a file that is open for writing"
)]
fn a_plain_run_starts_a_program_whose_file_a_child_still_holds_open_for_writing() {
    let scratch = tempfile::tempdir().unwrap();
    let program = script(scratch.path());
    // The holder lives until its input closes, a moment after the run began.
    let mut holder = Command::new("cat")
        .stdin(Stdio::piped())
        .stdout(writer(&program))
        .spawn()
        .unwrap();
    let busy = Command::new(&program).spawn().unwrap_err();
    assert_eq!(busy.kind(), ErrorKind::ExecutableFileBusy);
    let input = holder.stdin.take();
    let ran = thread::scope(|scope| {
        scope.spawn(move || {
            thread::sleep(Duration::from_millis(50));
            drop(input);
        });
        plain(&program, &[], None, &scratch.path().join("run"))
    });
    assert_eq!(ran.unwrap().words["cell"], "shell");
    assert!(holder.wait().unwrap().success());
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "Linux refuses to start a file that is open for writing"
)]
fn a_start_is_tried_again_only_for_a_busy_program_file_and_only_so_often() {
    let scratch = tempfile::tempdir().unwrap();
    let program = script(scratch.path());
    let mut command = Command::new(&program);
    command.stdout(Stdio::null());

    // The first pause closes the file: the next try starts the program, and its time begins there.
    // The pause is a real one, for a child of another test that may hold the file as well.
    let mut held = Some(writer(&program));
    let mut freed = None;
    let (mut child, began) = spawn_past_busy_file_with(&mut command, BUSY_TRIES, || {
        held = None;
        freed.get_or_insert_with(Instant::now);
        thread::sleep(BUSY_PAUSE);
    })
    .unwrap();
    assert!(child.wait().unwrap().success());
    assert!(freed.is_some_and(|freed| freed <= began));

    // A file that stays busy fails the start after the tries it is given, with the system's error.
    let _held = writer(&program);
    let mut pauses = 0;
    let error = spawn_past_busy_file_with(&mut command, 2, || {
        pauses += 1;
        assert!(pauses <= 2, "the start was tried past its bound");
    })
    .unwrap_err();
    assert_eq!((error.kind(), pauses), (ErrorKind::ExecutableFileBusy, 2));

    // Any other error is returned at once.
    let mut absent = Command::new(scratch.path().join("absent"));
    let mut pauses = 0;
    let error = spawn_past_busy_file_with(&mut absent, BUSY_TRIES, || pauses += 1).unwrap_err();
    assert_eq!((error.kind(), pauses), (ErrorKind::NotFound, 0));
}

#[test]
fn a_pinned_run_names_its_cores_ahead_of_what_wraps_the_program() {
    let line = shell("true");
    let pinned = argv(
        &["perf", "stat", "--"],
        Some("2-5"),
        Path::new("/bin/sh"),
        &line,
    );
    assert_eq!(
        pinned,
        ["taskset", "-c", "2-5", "perf", "stat", "--", "/bin/sh", "-c", "true"]
    );
    assert_eq!(
        argv(&[], None, Path::new("/bin/sh"), &line),
        ["/bin/sh", "-c", "true"]
    );
}

#[test]
fn the_instructions_of_a_count_file_are_the_sum_of_its_instruction_lines() {
    let one = "# started on a day\n\n3012345,,instructions:u,1000,100.00,,\n";
    assert_eq!(instructions_of(one), Some(3_012_345.0));
    // Two kinds of cores, each with a line of its own, and an event that is not asked.
    let two = "2000000,,cpu_core/instructions:u/,1,100.00,,\n12345,,cpu_atom/instructions:u/,1,100.00,,\n77,,cycles:u,1,100.00,,\n";
    assert_eq!(instructions_of(two), Some(2_012_345.0));
    // A count the machine did not make is none.
    assert_eq!(
        instructions_of("<not counted>,,instructions:u,0,0.00,,\n"),
        None
    );
    assert_eq!(instructions_of(""), None);
}

#[test]
fn a_run_asked_for_no_counters_counts_nothing() {
    let (counter, note) = choose(Counters::Off, None).unwrap();
    assert!(counter.is_none() && note.contains("by request"));
    // Asked by `auto`, the answer is the machine's: a note either way, never an error.
    let (_, note) = choose(Counters::Auto, None).unwrap();
    assert!(!note.is_empty());
}

/// The probe reads its output as a run's count is read: every row that names
/// instructions, summed. A machine with two kinds of cores prints a row a kind, and
/// the kind the probe did not run on is not counted: the other row's count stands.
#[test]
fn a_probe_counts_where_any_instruction_row_holds_a_count() {
    let one = "3012345,,instructions:u,1000,100.00,,\n";
    assert!(probe_says(Counter::Perf, one).0);
    let first_kind_idle =
        "<not counted>,,cpu_atom/instructions:u/,0,0.00,,\n912345,,cpu_core/instructions:u/,1000,100.00,,\n";
    let (counts, note) = probe_says(Counter::Perf, first_kind_idle);
    assert!(counts, "{note}");
    // No row with a count: the machine counts none, and the note says so.
    let none_counted =
        "<not counted>,,cpu_atom/instructions:u/,0,0.00,,\n<not supported>,,cpu_core/instructions:u/,0,0.00,,\n";
    let (counts, note) = probe_says(Counter::Perf, none_counted);
    assert!(!counts && note.contains("no count"), "{note}");
    let (counts, note) = probe_says(Counter::Perf, "77,,cycles:u,1,100.00,,\n");
    assert!(!counts && note.contains("no count"), "{note}");
    // A row that counted nothing is no counter either.
    let (counts, note) = probe_says(Counter::Perf, "0,,instructions:u,0,100.00,,\n");
    assert!(!counts && note.contains("no instruction"), "{note}");
}

/// The probe runs where the counted runs do: on the cores the run was given, by the
/// event of a counted run.
#[test]
fn the_probe_is_pinned_to_the_runs_own_cores() {
    let bare = probe_words(Counter::Perf, None).join(" ");
    assert_eq!(bare, "perf stat -x, -e instructions:u -- true");
    let pinned = probe_words(Counter::Perf, Some("2-5")).join(" ");
    assert_eq!(pinned, format!("taskset -c 2-5 {bare}"));
    let valgrind = probe_words(Counter::Valgrind, Some("2-5")).join(" ");
    assert_eq!(
        valgrind,
        "taskset -c 2-5 valgrind --tool=cachegrind --cache-sim=no --log-fd=2 --cachegrind-out-file=/dev/null true"
    );
}

/// A counted run writes its count to a file of its own: `perf stat`'s by `-o`, and
/// valgrind's log, which holds the count, by `--log-file`.
#[test]
fn a_counted_run_writes_its_count_to_the_counters_own_file() {
    assert_eq!(
        Counter::Perf.wrapper(Some("/s/perf.csv")).join(" "),
        "perf stat -x, -e instructions:u -o /s/perf.csv --"
    );
    assert_eq!(
        Counter::Valgrind.wrapper(Some("/s/valgrind.log")).join(" "),
        "valgrind --tool=cachegrind --cache-sim=no --log-file=/s/valgrind.log --cachegrind-out-file=/dev/null"
    );
}

/// The log of a counted run under valgrind 3.22, the cache model off: its count carries
/// commas, and an older valgrind spaces its name as `I   refs`.
const CACHEGRIND_LOG: &str = "==3876650== Cachegrind, a high-precision tracing profiler
==3876650== Copyright (C) 2002-2017, and GNU GPL'd, by Nicholas Nethercote et al.
==3876650== Using Valgrind-3.22.0 and LibVEX; rerun with -h for copyright info
==3876650== Command: ./in_process --cell power_of_two --workers 512 --callers 1 --decisions 60000 --entry place --upkeep-thread 0 --limit tenant --limit-mode refused
==3876650== Parent PID: 3684691
==3876650== \n==3876650== \n==3876650== I refs:        150,241,437
";

#[test]
fn the_instructions_of_a_cachegrind_log_are_its_i_refs_line() {
    assert_eq!(
        valgrind_instructions_of(CACHEGRIND_LOG),
        Some(150_241_437.0)
    );
    let older = "==7== I   refs:      1,234\n==7== I1  misses:        10\n";
    assert_eq!(valgrind_instructions_of(older), Some(1_234.0));
    assert_eq!(valgrind_instructions_of("I refs: 77\n"), Some(77.0));
    // A log cut before its summary, and one whose count is no number, give none.
    let cut = CACHEGRIND_LOG.replace("I refs:        150,241,437", "");
    assert_eq!(valgrind_instructions_of(&cut), None);
    assert_eq!(valgrind_instructions_of("==7== I refs: many\n"), None);
    let (counts, note) = probe_says(Counter::Valgrind, CACHEGRIND_LOG);
    assert!(counts && note == "valgrind counts instructions", "{note}");
    let (counts, note) = probe_says(Counter::Valgrind, "valgrind: no such tool\n");
    assert!(!counts && note.contains("no count"), "{note}");
}

/// The two counters count apart: each gives an id of its own, and the setup names it.
#[test]
fn each_counter_has_an_id_of_its_own() {
    assert_eq!(Counter::Perf.metric(), "user_instructions_per_decision");
    assert_eq!(
        Counter::Valgrind.metric(),
        "valgrind_instructions_per_decision"
    );
    assert!(Counter::Valgrind.text().contains("PMU is absent"));
}

/// Asked for valgrind by name where it cannot count, a run stops, and says why.
#[test]
fn counters_asked_by_name_where_their_tool_cannot_count_are_an_error() {
    let error = choose(Counters::Valgrind, Some("not-a-cpu-list")).unwrap_err();
    assert!(
        format!("{error:#}").starts_with("--counters valgrind, but"),
        "{error:#}"
    );
}
