//! One run of a bench program: the words of its result line, its memory read from
//! `/proc` while it runs, and its instructions under `perf stat`.
//!
//! A run is a process of its own. Its memory is read from outside it, with a pause of
//! [`SAMPLE_EVERY`] between two reads: the largest anonymous resident set and the
//! largest resident set of the reads, and the kernel's high-water mark. Its instructions
//! are counted over the whole process, every thread, its setup and its print with its
//! decisions, in a run apart from the one whose memory and time are read.

use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{self, ErrorKind},
    path::{Path, PathBuf},
    process::{Command, ExitStatus, Stdio},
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

/// Whether a run counts instructions (`--counters`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum Counters {
    /// Where `perf stat` counts instructions here.
    #[default]
    Auto,
    On,
    Off,
}

/// Whether a run counts instructions, and a sentence on why: counters asked for where
/// `perf stat` cannot count are an error. `cores` are the runs' own (`--cores`): the
/// probe is pinned as each counted run is.
pub fn choose(ask: Counters, cores: Option<&str>) -> Result<(bool, String)> {
    if ask == Counters::Off {
        return Ok((false, "instructions not counted, by request".to_string()));
    }
    let (counts, note) = probed(cores);
    if ask == Counters::On && !counts {
        bail!("--counters on, but {note}");
    }
    Ok((counts, note))
}

/// Whether `perf stat` counts instructions here, and a sentence on why: one counted run
/// of `true`, on the cores and by the event of every counted run ([`counted`]), read as
/// a run's count is ([`probe_says`]). A tool that is not installed, a kernel that
/// refuses and a machine with no counter are each a sentence, never an error.
fn probed(cores: Option<&str>) -> (bool, String) {
    let words = probe_words(cores);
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
        Err(err) => return (false, format!("perf stat failed: {err}")),
    };
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    if !output.status.success() {
        let said: String = text.trim().chars().take(200).collect();
        let code = output.status.code().unwrap_or(-1);
        return (false, format!("perf stat exited with {code}: {said}"));
    }
    probe_says(&text)
}

/// The probe's command line: a counted run's own over `true`, with no file for the
/// count, and pinned as a run is.
fn probe_words(cores: Option<&str>) -> Vec<String> {
    let perf = ["perf", "stat", "-x,", "-e", PERF_EVENT, "--"];
    argv(&perf, cores, Path::new("true"), &[])
}

/// What a probe's `perf stat -x,` output says: instructions are counted where the rows
/// that name them sum above zero ([`instructions_of`]). A machine with two kinds of
/// cores prints a row a kind, and the kind that the probe did not run on reads
/// `<not counted>`: the other row is the count.
pub fn probe_says(text: &str) -> (bool, String) {
    match instructions_of(text) {
        Some(count) if count > 0.0 => (true, "perf stat counts instructions".to_string()),
        Some(_) => (false, "perf stat counted no instruction".to_string()),
        None => (
            false,
            "perf stat printed no count of instructions".to_string(),
        ),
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
}

/// A `/proc/<pid>/status` as text, its bytes that are not UTF-8 replaced: the kernel cuts
/// a process name at 15 bytes, which may split a character.
fn read_status(path: &Path) -> io::Result<String> {
    Ok(String::from_utf8(fs::read(path)?)
        .unwrap_or_else(|error| String::from_utf8_lossy(error.as_bytes()).into_owned()))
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

/// One plain run of a program's line, pinned to `cores` where given, its memory read
/// while it runs.
pub fn plain(program: &Path, line: &[String], cores: Option<&str>, scratch: &Path) -> Result<Ran> {
    let words = argv(&[], cores, program, line);
    let (out, err) = streams(scratch)?;
    let started = Instant::now();
    let mut child = Command::new(&words[0])
        .args(&words[1..])
        .stdin(Stdio::null())
        .stdout(File::create(&out)?)
        .stderr(File::create(&err)?)
        .spawn()
        .with_context(|| format!("starting {}", words[0]))?;
    // The pinning tool becomes the program in one process: the number is the program's.
    // A read ahead of that sees the tool, whose memory is under a program's: the largest
    // reads are the program's.
    let status_file = PathBuf::from(format!("/proc/{}/status", child.id()));
    let mut memory = Memory::default();
    let status = loop {
        if let Ok(text) = read_status(&status_file) {
            memory.take(&text);
        }
        if let Some(status) = child.try_wait().context("waiting for the program")? {
            break status;
        }
        thread::sleep(SAMPLE_EVERY);
    };
    let seconds = started.elapsed().as_secs_f64();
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

/// One counted run of a program's line under `perf stat`: the user instructions of the
/// whole process, and what it printed.
pub fn counted(
    program: &Path,
    line: &[String],
    cores: Option<&str>,
    scratch: &Path,
) -> Result<(f64, Ran)> {
    let (out, err) = streams(scratch)?;
    let count_file = scratch.join("perf.csv");
    // The file of the run before this one goes first: no count is read twice.
    match fs::remove_file(&count_file) {
        Err(err) if err.kind() != ErrorKind::NotFound => {
            return Err(err).with_context(|| format!("clearing {}", count_file.display()));
        }
        _ => {}
    }
    let count_text = count_file.display().to_string();
    let perf = [
        "perf",
        "stat",
        "-x,",
        "-e",
        PERF_EVENT,
        "-o",
        &count_text,
        "--",
    ];
    let words = argv(&perf, cores, program, line);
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
    let instructions = instructions_of(&text)
        .ok_or_else(|| anyhow!("perf stat wrote no count for `{}`", words.join(" ")))?;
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
