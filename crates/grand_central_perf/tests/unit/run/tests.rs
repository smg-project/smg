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
    let (counts, note) = choose(Counters::Off, None).unwrap();
    assert!(!counts && note.contains("by request"));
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
    assert!(probe_says(one).0);
    let first_kind_idle =
        "<not counted>,,cpu_atom/instructions:u/,0,0.00,,\n912345,,cpu_core/instructions:u/,1000,100.00,,\n";
    let (counts, note) = probe_says(first_kind_idle);
    assert!(counts, "{note}");
    // No row with a count: the machine counts none, and the note says so.
    let none_counted =
        "<not counted>,,cpu_atom/instructions:u/,0,0.00,,\n<not supported>,,cpu_core/instructions:u/,0,0.00,,\n";
    let (counts, note) = probe_says(none_counted);
    assert!(!counts && note.contains("no count"), "{note}");
    let (counts, note) = probe_says("77,,cycles:u,1,100.00,,\n");
    assert!(!counts && note.contains("no count"), "{note}");
    // A row that counted nothing is no counter either.
    let (counts, note) = probe_says("0,,instructions:u,0,100.00,,\n");
    assert!(!counts && note.contains("no instruction"), "{note}");
}

/// The probe runs where the counted runs do: on the cores the run was given, by the
/// event of a counted run.
#[test]
fn the_probe_is_pinned_to_the_runs_own_cores() {
    let bare = probe_words(None).join(" ");
    assert_eq!(bare, "perf stat -x, -e instructions:u -- true");
    let pinned = probe_words(Some("2-5")).join(" ");
    assert_eq!(pinned, format!("taskset -c 2-5 {bare}"));
}
