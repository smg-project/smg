//! One run of a bench program: the words of its result line, its memory read from
//! `/proc` while it runs, and its instructions under `perf stat`.
//!
//! A run is a process of its own. Its memory is read from outside it, with a pause of
//! [`SAMPLE_EVERY`] between two reads: the largest anonymous resident set and the
//! largest resident set of the reads, and the kernel's high-water mark. Its instructions
//! are counted over the whole process, every thread, its setup and its print with its
//! decisions, in a run apart from the one whose memory and time are read: by `perf
//! stat`, or under valgrind where the machine has no counter ([`Counter`]).

use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{self, ErrorKind},
    path::{Path, PathBuf},
    process::{Child, Command, ExitStatus, Stdio},
    thread,
    time::{Duration, Instant},
};

use anyhow::{anyhow, bail, Context, Result};
use clap::ValueEnum;
use gateway_perf::counters::parse_perf_csv;
use serde::{Deserialize, Serialize};

/// The pause between two reads of a run's memory.
pub const SAMPLE_EVERY: Duration = Duration::from_micros(500);

/// The event `perf stat` counts: user instructions alone, so no counter is shared.
pub const PERF_EVENT: &str = "instructions:u";

/// How often a start that finds its program file busy is tried again, and the pause between.
const BUSY_TRIES: u32 = 100;
const BUSY_PAUSE: Duration = Duration::from_millis(10);

/// How a run counts instructions (`--counters`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum Counters {
    /// Where `perf stat` counts instructions here.
    #[default]
    Auto,
    On,
    Off,
    /// Under valgrind's cachegrind, which needs no hardware counter, and runs the program many times slower.
    Valgrind,
}

/// What counts a run's instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Counter {
    /// `perf stat`: the user instructions the processor counted.
    Perf,
    /// valgrind's cachegrind: the instructions valgrind ran on the processor it
    /// emulates. Its own figure, read by an id of its own: no run reads one beside the
    /// other.
    Valgrind,
}

impl Counter {
    /// The id of one decision's count.
    pub fn metric(self) -> &'static str {
        match self {
            Self::Perf => "user_instructions_per_decision",
            Self::Valgrind => "valgrind_instructions_per_decision",
        }
    }

    /// The method in words, for a run's setup.
    pub fn text(self) -> &'static str {
        match self {
            Self::Perf => "user instructions by perf stat",
            Self::Valgrind => {
                "instructions counted under valgrind's cachegrind, where the PMU is absent"
            }
        }
    }

    fn tool(self) -> &'static str {
        match self {
            Self::Perf => "perf stat",
            Self::Valgrind => "valgrind",
        }
    }

    /// The name of the file a counted run writes its count to.
    fn file(self) -> &'static str {
        match self {
            Self::Perf => "perf.csv",
            Self::Valgrind => "valgrind.log",
        }
    }

    /// The words that wrap a program to count it: the count goes to `file`, or to the
    /// standard error where none is named.
    fn wrapper(self, file: Option<&str>) -> Vec<String> {
        let mut words: Vec<String> = match self {
            Self::Perf => ["perf", "stat", "-x,", "-e", PERF_EVENT]
                .map(String::from)
                .into(),
            Self::Valgrind => ["valgrind", "--tool=cachegrind", "--cache-sim=no"]
                .map(String::from)
                .into(),
        };
        match (self, file) {
            (Self::Perf, Some(file)) => words.extend(["-o".to_string(), file.to_string()]),
            (Self::Valgrind, Some(file)) => words.push(format!("--log-file={file}")),
            (Self::Valgrind, None) => words.push("--log-fd=2".to_string()),
            (Self::Perf, None) => {}
        }
        match self {
            Self::Perf => words.push("--".to_string()),
            Self::Valgrind => words.push("--cachegrind-out-file=/dev/null".to_string()),
        }
        words
    }

    /// The instructions of what the tool wrote: none where it wrote no count.
    pub fn read(self, text: &str) -> Option<f64> {
        match self {
            Self::Perf => instructions_of(text),
            Self::Valgrind => valgrind_instructions_of(text),
        }
    }
}

/// What counts a run's instructions, and a sentence on why: counters asked for by name
/// where their tool cannot count are an error. `cores` are the runs' own (`--cores`):
/// the probe is pinned as each counted run is.
pub fn choose(ask: Counters, cores: Option<&str>) -> Result<(Option<Counter>, String)> {
    let counter = match ask {
        Counters::Off => return Ok((None, "instructions not counted, by request".to_string())),
        Counters::Auto | Counters::On => Counter::Perf,
        Counters::Valgrind => Counter::Valgrind,
    };
    let (counts, note) = probed(counter, cores);
    if ask != Counters::Auto && !counts {
        let asked = ask
            .to_possible_value()
            .map(|value| value.get_name().to_string());
        bail!("--counters {}, but {note}", asked.unwrap_or_default());
    }
    Ok((counts.then_some(counter), note))
}

/// Whether the counter counts instructions here, and a sentence on why: one counted run
/// of `true`, on the cores and by the words of every counted run ([`counted`]), read as
/// a run's count is ([`probe_says`]). A tool that is not installed, a kernel that
/// refuses and a machine with no counter are each a sentence, never an error.
fn probed(counter: Counter, cores: Option<&str>) -> (bool, String) {
    let words = probe_words(counter, cores);
    let probe = Command::new(&words[0])
        .args(&words[1..])
        .env("DEBUGINFOD_URLS", "")
        .stdin(Stdio::null())
        .output();
    let output = match probe {
        Ok(output) => output,
        Err(err) if err.kind() == ErrorKind::NotFound => {
            return (false, format!("{} is not installed", words[0]));
        }
        Err(err) => return (false, format!("{} failed: {err}", counter.tool())),
    };
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    if !output.status.success() {
        let said: String = text.trim().chars().take(200).collect();
        let code = output.status.code().unwrap_or(-1);
        return (
            false,
            format!("{} exited with {code}: {said}", counter.tool()),
        );
    }
    probe_says(counter, &text)
}

/// The probe's command line: a counted run's own over `true`, its count on the
/// standard error, and pinned as a run is.
fn probe_words(counter: Counter, cores: Option<&str>) -> Vec<String> {
    let wrapper = counter.wrapper(None);
    let wrapper: Vec<&str> = wrapper.iter().map(String::as_str).collect();
    argv(&wrapper, cores, Path::new("true"), &[])
}

/// What a probe's output says: instructions are counted where the counter's count is
/// above zero ([`Counter::read`]). A machine with two kinds of cores prints a `perf
/// stat` row a kind, and the kind that the probe did not run on reads `<not counted>`:
/// the other row is the count.
pub fn probe_says(counter: Counter, text: &str) -> (bool, String) {
    let tool = counter.tool();
    match counter.read(text) {
        Some(count) if count > 0.0 => (true, format!("{tool} counts instructions")),
        Some(_) => (false, format!("{tool} counted no instruction")),
        None => (false, format!("{tool} printed no count of instructions")),
    }
}

/// The memory lines of a `/proc/<pid>/status`, in kB by name.
pub fn status_fields(text: &str) -> BTreeMap<&str, u64> {
    let mut out = BTreeMap::new();
    for line in text.lines() {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        if matches!(name, "VmRSS" | "VmHWM" | "RssAnon" | "RssFile") {
            if let Some(kb) = value.split_whitespace().next().and_then(|v| v.parse().ok()) {
                out.insert(name, kb);
            }
        }
    }
    out
}

/// A process's memory, as the reads of its `/proc/<pid>/status` saw it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Memory {
    /// The largest anonymous resident set of the reads (RssAnon, kB): the pages the
    /// process allocated and touched.
    pub anon_kb: u64,
    /// The largest resident set of the reads (VmRSS, kB).
    pub rss_kb: u64,
    /// The file-backed part at the last read (RssFile, kB): mostly the program's own
    /// file.
    pub file_kb: u64,
    /// The kernel's high-water mark of the resident set (VmHWM, kB), the largest the
    /// reads saw.
    pub hwm_kb: u64,
    /// How many reads found the process with its memory.
    pub samples: u32,
}

impl Memory {
    /// One read. A process that is leaving has no memory lines, and a kernel that names
    /// no anonymous part gives nothing to judge: such a read is none.
    pub fn take(&mut self, status: &str) {
        let fields = status_fields(status);
        let (Some(rss), Some(anon)) = (fields.get("VmRSS"), fields.get("RssAnon")) else {
            return;
        };
        let of = |name: &str| fields.get(name).copied().unwrap_or(0);
        self.rss_kb = self.rss_kb.max(*rss);
        self.anon_kb = self.anon_kb.max(*anon);
        self.file_kb = of("RssFile");
        self.hwm_kb = self.hwm_kb.max(of("VmHWM"));
        self.samples += 1;
    }

    fn sample(&mut self, ready: &mut bool, status: &str, ahead: &[Option<&str>]) -> bool {
        if *ready {
            self.take(status);
            return false;
        }
        *ready = !ahead.contains(&Some(name_of(status)));
        *ready
    }
}

/// A `/proc/<pid>/status` as text, its bytes that are not UTF-8 replaced: the kernel cuts
/// a process name at 15 bytes, which may split a character.
fn read_status(path: &Path) -> io::Result<String> {
    Ok(String::from_utf8(fs::read(path)?)
        .unwrap_or_else(|error| String::from_utf8_lossy(error.as_bytes()).into_owned()))
}

fn name_of(status: &str) -> &str {
    let first = status.lines().next().unwrap_or_default();
    first.strip_prefix("Name:\t").unwrap_or(first)
}

fn starter_id(status: &str, exe: &str) -> Result<(String, PathBuf)> {
    let text = read_status(Path::new(status)).with_context(|| format!("reading {status}"))?;
    let link = fs::read_link(exe).with_context(|| format!("reading {exe}"))?;
    Ok((name_of(&text).into(), link))
}

fn exe_matches(exe: &Path, target: &Path, err: &mut Option<io::Error>) -> bool {
    match fs::read_link(exe) {
        Ok(link) => link == target,
        Err(e) if e.kind() == ErrorKind::NotFound || e.raw_os_error() == Some(3) => false,
        Err(e) => {
            *err = Some(e);
            false
        }
    }
}

/// Whether a run's memory can be read here, by a read of `status` (this process's
/// `/proc/self/status`) as a run's is read.
pub fn memory_readable(status: &Path) -> Result<()> {
    let text = read_status(status).with_context(|| {
        format!(
            "a run's memory is read from /proc/<pid>/status, which only Linux has: cannot read {}",
            status.display()
        )
    })?;
    let mut memory = Memory::default();
    memory.take(&text);
    if memory.samples == 0 {
        bail!(
            "a run's memory is read from the VmRSS and RssAnon lines of /proc/<pid>/status (Linux 4.5 or later): {} has none",
            status.display()
        );
    }
    Ok(())
}

/// What a run printed, and what was read of it from outside.
#[derive(Clone, Debug, Default)]
pub struct Ran {
    /// The words of the result line, `key=value`.
    pub words: BTreeMap<String, String>,
    pub memory: Memory,
    /// The process's life, start to end.
    pub seconds: f64,
}

impl Ran {
    /// A word of the result line as a number: one that is not finite is none.
    pub fn number(&self, word: &str) -> Result<f64> {
        let value = self
            .words
            .get(word)
            .ok_or_else(|| anyhow!("the result line has no word `{word}`"))?;
        let number = value.parse::<f64>().ok();
        number
            .filter(|number| number.is_finite())
            .ok_or_else(|| anyhow!("the result line's `{word}={value}` is not a number"))
    }
}

/// The words of a program's result line: the last line it printed, its `key=value`
/// words by key. A word without `=` (a line's name) is skipped.
pub fn words_of(stdout: &str) -> BTreeMap<String, String> {
    let line = stdout
        .lines()
        .rev()
        .find(|line| !line.trim().is_empty())
        .unwrap_or_default();
    line.split_whitespace()
        .filter_map(|word| word.split_once('='))
        .map(|(key, value)| (key.to_string(), value.to_string()))
        .collect()
}

/// The command line of a run: the pinning where cores are named, what wraps the
/// program, the program and its line. The pinning stands first, so the counter and the
/// program it starts keep the same cores.
fn argv(wrapper: &[&str], cores: Option<&str>, program: &Path, line: &[String]) -> Vec<String> {
    let mut words = Vec::new();
    if let Some(cores) = cores {
        words.extend(["taskset", "-c", cores].map(String::from));
    }
    words.extend(wrapper.iter().map(ToString::to_string));
    words.push(program.display().to_string());
    words.extend(line.iter().cloned());
    words
}

/// The files a run writes its two streams to, under `scratch`.
fn streams(scratch: &Path) -> Result<(PathBuf, PathBuf)> {
    fs::create_dir_all(scratch).with_context(|| format!("creating {}", scratch.display()))?;
    Ok((scratch.join("stdout"), scratch.join("stderr")))
}

/// The run's words where it ended well, else its error with the end of what it said.
fn ended(
    words: &[String],
    status: ExitStatus,
    out: &Path,
    err: &Path,
) -> Result<BTreeMap<String, String>> {
    if !status.success() {
        let said = fs::read_to_string(err).unwrap_or_default();
        let lines: Vec<&str> = said.lines().collect();
        let tail = lines[lines.len().saturating_sub(6)..].join(" | ");
        bail!("`{}` ended with {status}: {tail}", words.join(" "));
    }
    let printed = fs::read_to_string(out).with_context(|| format!("reading {}", out.display()))?;
    let found = words_of(&printed);
    if found.is_empty() {
        bail!("`{}` printed no result line", words.join(" "));
    }
    Ok(found)
}

/// Starts `command` and gives the moment of the try that started it. A file written a moment
/// ago can still be open for writing in a child that another thread forked and that is not yet
/// its own program: only the "text file busy" this gives is tried again, [`BUSY_TRIES`] times.
pub(crate) fn spawn_past_busy_file(command: &mut Command) -> io::Result<(Child, Instant)> {
    spawn_past_busy_file_with(command, BUSY_TRIES, || thread::sleep(BUSY_PAUSE))
}

fn spawn_past_busy_file_with(
    command: &mut Command,
    mut tries: u32,
    mut pause: impl FnMut(),
) -> io::Result<(Child, Instant)> {
    loop {
        let began = Instant::now();
        match command.spawn() {
            Err(error) if error.kind() == ErrorKind::ExecutableFileBusy && tries > 0 => {
                tries -= 1;
                pause();
            }
            started => return started.map(|child| (child, began)),
        }
    }
}

/// One plain run of a program's line, pinned to `cores` where given, its memory read
/// while it runs.
pub fn plain(program: &Path, line: &[String], cores: Option<&str>, scratch: &Path) -> Result<Ran> {
    let words = argv(&[], cores, program, line);
    let (out, err) = streams(scratch)?;
    let (starter, own) = cfg!(target_os = "linux")
        .then(|| starter_id("/proc/thread-self/status", "/proc/self/exe"))
        .transpose()?
        .unzip();
    let ahead = [starter.as_deref(), cores.map(|_| words[0].as_str())];
    let target = own.and_then(|own| fs::canonicalize(program).ok().filter(|p| *p != own));
    let mut command = Command::new(&words[0]);
    command
        .args(&words[1..])
        .stdin(Stdio::null())
        .stdout(File::create(&out)?)
        .stderr(File::create(&err)?);
    let (mut child, started) =
        spawn_past_busy_file(&mut command).with_context(|| format!("starting {}", words[0]))?;
    // A child keeps its starter's memory and name until exec, then the pinning tool's. Memory
    // changes before the name, and a read samples memory before the name, so a read counts once
    // an earlier read gave another name or the program's own exe (which changes with the memory).
    let status_file = PathBuf::from(format!("/proc/{}/status", child.id()));
    let exe_file = status_file.with_file_name("exe");
    let mut memory = Memory::default();
    let mut is_program = false;
    let mut exe_error = None;
    let status = loop {
        if let Ok(text) = read_status(&status_file) {
            let seen = !is_program
                && ahead.contains(&Some(name_of(&text)))
                && target
                    .as_deref()
                    .is_some_and(|t| exe_matches(&exe_file, t, &mut exe_error));
            if memory.sample(&mut is_program, &text, if seen { &[] } else { &ahead }) {
                continue;
            }
        }
        if let Some(status) = child.try_wait().context("waiting for the program")? {
            break status;
        }
        thread::sleep(SAMPLE_EVERY);
    };
    let seconds = started.elapsed().as_secs_f64();
    if let Some(error) = exe_error.filter(|_| !is_program && status.success()) {
        return Err(error).with_context(|| format!("reading {}", exe_file.display()));
    }
    Ok(Ran {
        words: ended(&words, status, &out, &err)?,
        memory,
        seconds,
    })
}

/// The user instructions of a `perf stat -x,` file: the sum of every count whose event
/// names instructions. A machine with two kinds of cores names the event once a kind,
/// and the probe of [`choose`] takes the same lines.
pub fn instructions_of(text: &str) -> Option<f64> {
    let counts = parse_perf_csv(text);
    let named = |(event, _): &(&String, &f64)| event.contains("instructions");
    let found: Vec<f64> = counts
        .iter()
        .filter(named)
        .map(|(_, count)| *count)
        .collect();
    (!found.is_empty()).then(|| found.iter().sum())
}

/// The instructions of cachegrind's log: its `I refs` line, whose count carries commas.
/// An older valgrind spaces the line as `I   refs`.
pub fn valgrind_instructions_of(text: &str) -> Option<f64> {
    text.lines().find_map(|line| {
        // A log line opens with the process's number between two `==`.
        let said = line.splitn(3, "==").nth(2).unwrap_or(line).trim_start();
        let count = said.strip_prefix('I')?.trim_start().strip_prefix("refs:")?;
        count
            .trim()
            .replace(',', "")
            .parse::<u64>()
            .ok()
            .map(|count| count as f64)
    })
}

/// One counted run of a program's line by `counter`: the instructions of the whole
/// process, and what it printed.
pub fn counted(
    counter: Counter,
    program: &Path,
    line: &[String],
    cores: Option<&str>,
    scratch: &Path,
) -> Result<(f64, Ran)> {
    let (out, err) = streams(scratch)?;
    let count_file = scratch.join(counter.file());
    // The file of the run before this one goes first: no count is read twice.
    match fs::remove_file(&count_file) {
        Err(err) if err.kind() != ErrorKind::NotFound => {
            return Err(err).with_context(|| format!("clearing {}", count_file.display()));
        }
        _ => {}
    }
    let wrapper = counter.wrapper(Some(&count_file.display().to_string()));
    let wrapper: Vec<&str> = wrapper.iter().map(String::as_str).collect();
    let words = argv(&wrapper, cores, program, line);
    let started = Instant::now();
    let status = Command::new(&words[0])
        .args(&words[1..])
        .env("DEBUGINFOD_URLS", "")
        .stdin(Stdio::null())
        .stdout(File::create(&out)?)
        .stderr(File::create(&err)?)
        .status()
        .with_context(|| format!("starting {}", words[0]))?;
    let seconds = started.elapsed().as_secs_f64();
    let found = ended(&words, status, &out, &err)?;
    let text = fs::read_to_string(&count_file)
        .with_context(|| format!("reading {}", count_file.display()))?;
    let instructions = counter.read(&text).ok_or_else(|| {
        let tool = counter.tool();
        anyhow!("{tool} wrote no count for `{}`", words.join(" "))
    })?;
    Ok((
        instructions,
        Ran {
            words: found,
            memory: Memory::default(),
            seconds,
        },
    ))
}

#[cfg(test)]
#[path = "../tests/unit/run/tests.rs"]
mod tests;
