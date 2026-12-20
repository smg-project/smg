//! A cell as data: the words of `cell.yaml`.
//!
//! A cell's folder holds two files. `spec.yaml` is the policy spec the gateway
//! runs. `cell.yaml` names the mock workers, the traffic script and the
//! expected answers. This module reads `cell.yaml` and checks it against
//! itself, so that a misspelt word or a name that nothing defines is refused
//! before any program starts.
//!
//! A step of the script and an entry of the expected answers are each a map
//! of one key, the kind, to that kind's own words:
//!
//! ```yaml
//! script:
//!   - send: { as: backlog, to: busy, count: 4, open: true }
//!   - send: { as: burst, count: 20 }
//! expect:
//!   - answers: { of: burst, status: 200 }
//! ```
//!
//! Some words of the format are read and refused by the check, by name: the
//! harness does not run them.

mod axes;
mod bound;
mod expectations;
mod membership;
mod mutants;
mod spec_change;
mod spec_yaml;
mod step;
mod topology;
mod worker;

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::ErrorKind,
    iter,
    path::{Component, Path, PathBuf},
};

use anyhow::{anyhow, bail, ensure, Context, Result};
use reqwest::header::HeaderName;
use serde::Deserialize;
use serde_json::Value;

pub use self::{
    axes::{AxisValues, Mode, NotUnder},
    bound::{Bound, Statuses},
    expectations::{
        Answers, EndOrder, Entry, Expectation, HeaderRule, LooseHeader, StreamRead, WorkerCounts,
    },
    mutants::Mutant,
    spec_change::SpecChange,
    step::{
        AtOnce, Cancel, Condition, Ending, Health, Kill, KillAtLease, LoadRate, LoadRead, LoadStep,
        Renewal, ReportRead, Reports, SendStep, StateLoad, Step, TogetherSend, Until, UntilCount,
        Wait,
    },
    topology::{Controller, Gateway},
    worker::{Joins, Provider, Role, Wire, Worker},
};
pub(crate) use self::{spec_yaml::read_spec, worker::is_plain_name};
use crate::{
    bed, files,
    metrics::{COUNTED_AT_DECISION, EACH_GATEWAY},
    suite,
    written::{key_written, Written},
};

/// The file of a cell's workers, script and expected answers.
pub const CELL_FILE: &str = "cell.yaml";
/// The file of a cell's policy spec.
pub const SPEC_FILE: &str = "spec.yaml";
/// The placeholder that stands for a request's number in its send, from 0.
pub const REQUEST_NUMBER: &str = "n";
/// A gateway flag the harness sets itself for a cell. What it sets is the
/// harness's alone: the cell's own words, to the gateway or to a worker,
/// name nothing that sets it too.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HarnessFlag {
    /// One attempt a request, for a cell that leaves requests to the
    /// gateway open: each then reaches one worker, once.
    OneAttempt,
    /// The harness's tokenizer, for a cell with a gRPC worker: the bed hands
    /// it to every worker and to the gateway, which loads it for a worker
    /// whose model info names no tokenizer.
    Tokenizer,
}

impl HarnessFlag {
    /// The flag's word on the gateway's command line.
    pub fn word(self) -> &'static str {
        match self {
            Self::OneAttempt => "--retry-max-retries",
            Self::Tokenizer => "--tokenizer-path",
        }
    }

    /// What the flag sets, and for which cells.
    fn sets(self) -> &'static str {
        match self {
            Self::OneAttempt => {
                "one attempt a request for a cell with open requests to the gateway"
            }
            Self::Tokenizer => "the tokenizer for a cell with a gRPC worker",
        }
    }

    /// The gateway's other words that set what the flag sets: the gateway
    /// reads its model path as a tokenizer where no tokenizer path is named.
    fn gateway_aliases(self) -> &'static [&'static str] {
        match self {
            Self::OneAttempt => &[],
            Self::Tokenizer => &["--model-path", "--model"],
        }
    }

    /// A worker's words that set what the flag sets.
    fn worker_words(self) -> &'static [&'static str] {
        match self {
            Self::OneAttempt => &[],
            Self::Tokenizer => &["--tokenizer"],
        }
    }
}

/// The first of `words` that `args` names, alone or as `word=value`.
fn first_named<'a>(args: &[String], words: impl IntoIterator<Item = &'a str>) -> Option<&'a str> {
    words.into_iter().find(|word| {
        args.iter().any(|own| {
            own.strip_prefix(word)
                .is_some_and(|rest| rest.is_empty() || rest.starts_with('='))
        })
    })
}

/// One cell, as its file states it.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cell {
    /// What the cell shows, in one sentence.
    pub shows: String,
    /// The gateway's own settings.
    #[serde(default)]
    pub gateway: Gateway,
    /// The controller the gateways ask for each decision.
    #[serde(default, deserialize_with = "key_written")]
    pub controller: Written<Controller>,
    /// The gateways' names.
    #[serde(default, deserialize_with = "key_written")]
    pub gateways: Written<Vec<String>>,
    /// Neighbouring specs the cell must fail under (or axis cases, not supported yet).
    #[serde(default, deserialize_with = "key_written")]
    pub not_under: Written<Vec<NotUnder>>,
    /// The mock workers the gateway is started with, in order.
    pub workers: Vec<Worker>,
    /// The traffic, step by step.
    pub script: Vec<Step>,
    /// The expected answers.
    pub expect: Vec<Entry>,
    /// Deliberate breaks under which the cell must fail.
    #[serde(default, deserialize_with = "key_written")]
    pub mutants: Written<Vec<Mutant>>,
}

/// The gateway of a cell that names none.
const DEFAULT_GATEWAY: &str = "gateway";

/// The program of the worker named `name`, its log's name in the run folder.
pub(crate) fn worker_program(name: &str) -> String {
    format!("worker-{name}")
}

/// The first step a gateway under a controller cannot run, with its word: the
/// controller, not the gateway, reads the workers' load and holds requests.
fn unsupported_under_controller(script: &[Step]) -> Option<(usize, &'static str)> {
    script.iter().enumerate().find_map(|(index, step)| {
        let word = match step {
            Step::Send(send) if send.held => "a held `send`",
            Step::Until(until) if matches!(until.condition, Condition::ReportRead(_)) => {
                "`until.report_read`"
            }
            Step::Spec(_) => "`spec`",
            _ => return None,
        };
        Some((index, word))
    })
}

/// The refusal of a word of the format that the harness does not run.
fn not_supported_yet(word: &str) -> anyhow::Error {
    anyhow!("{word} is not supported yet")
}

/// The first word of `words` that is written.
fn first_written<const N: usize>(words: [(bool, &'static str); N]) -> Option<&'static str> {
    words
        .into_iter()
        .find_map(|(written, word)| written.then_some(word))
}

fn kind<T, K>(written: Written<T>, wrap: fn(T) -> K) -> Written<K> {
    written.map(|value| value.map(wrap))
}

/// A null kind still counts. Name an unsupported one only when it is the sole choice.
fn only_one<T, const N: usize, const M: usize>(
    supported: [Written<T>; N],
    unsupported: [(&str, Written<T>); M],
    refusal: &str,
) -> Result<T, String> {
    let supported = supported
        .into_iter()
        .flatten()
        .map(|value| value.ok_or_else(|| refusal.to_string()));
    let unsupported = unsupported.into_iter().filter_map(|(word, written)| {
        written.map(|value| value.ok_or_else(|| format!("`{word}` is not supported yet")))
    });
    let mut written = supported.chain(unsupported);
    match (written.next(), written.next()) {
        (Some(kind), None) => kind,
        _ => Err(refusal.to_string()),
    }
}

/// A cell read from its folder. Every file of a cell is read whole at
/// load, and a run takes loaded cells alone, so no run folder is touched
/// before every cell's files are in memory: whatever path leads from a
/// cell's file into a run folder, a run removes nothing the cell still reads.
#[derive(Debug, Clone, PartialEq)]
pub struct Loaded {
    /// The cell's name: its folder's path under the cells folder.
    pub name: String,
    /// The folder.
    pub dir: PathBuf,
    /// The cell file's words.
    pub cell: Cell,
    /// The policy spec's text, which the gateway runs.
    pub spec_text: Vec<u8>,
    /// Policy specs named by `spec` steps or `not_under` entries, by file name.
    pub specs: BTreeMap<String, Vec<u8>>,
}

impl Loaded {
    /// The cell's policy spec.
    pub fn spec(&self) -> PathBuf {
        self.dir.join(SPEC_FILE)
    }

    /// Every file read from the cell's folder: `cell.yaml`, `spec.yaml`, and
    /// each other file named by a `spec` step or `not_under` entry.
    pub fn files(&self) -> Vec<PathBuf> {
        let mut paths = vec![self.dir.join(CELL_FILE), self.spec()];
        for name in self.specs.keys() {
            if name != SPEC_FILE {
                paths.push(self.dir.join(name));
            }
        }
        paths
    }

    /// The policy spec in force after the script ends: the last accepted `spec`
    /// step's bytes, or `spec.yaml` when none ran. `None` when that step's file
    /// is missing from [`Self::specs`].
    pub fn final_spec(&self) -> Option<&[u8]> {
        let last = self.cell.script.iter().rev().find_map(|step| match step {
            Step::Spec(change) if !change.refused => Some(change.file.as_str()),
            _ => None,
        });
        match last {
            Some(file) => self.specs.get(file).map(Vec::as_slice),
            None => Some(&self.spec_text),
        }
    }

    /// Checks the cell and that every `spec` step or `not_under` entry names a
    /// loaded file that differs from the spec in force.
    pub fn check(&self) -> Result<()> {
        self.cell.check()?;
        spec_change::check_loaded(&self.cell, &self.spec_text, &self.specs)
    }
}

/// Reads the cell of `dir`, a folder under `root` or `root` itself, and
/// checks it.
pub fn load(root: &Path, dir: &Path) -> Result<Loaded> {
    let name = name_of(root, dir)?;
    let file = dir.join(CELL_FILE);
    let text = String::from_utf8(files::read_document(&file)?)
        .with_context(|| format!("reading {}", file.display()))?;
    let cell = parse(&text).with_context(|| format!("the cell file {}", file.display()))?;
    let spec_text = files::read_document(&dir.join(SPEC_FILE))
        .with_context(|| format!("the {SPEC_FILE} of the cell {name}"))?;
    let specs = spec_change::read_specs(dir, &cell, &name, &spec_text)?;
    Ok(Loaded {
        name,
        dir: dir.to_path_buf(),
        cell,
        spec_text,
        specs,
    })
}

/// A cell's name: its folder's path under the cells folder, or the folder's
/// own name where the cells folder is itself the cell. The name is a path
/// of plain names, never empty: a run folder joined with it is a folder
/// under that run folder.
fn name_of(root: &Path, dir: &Path) -> Result<String> {
    let under = dir
        .strip_prefix(root)
        .with_context(|| format!("{} is not under {}", dir.display(), root.display()))?;
    let name = if under.as_os_str().is_empty() {
        let whole = dir
            .canonicalize()
            .with_context(|| format!("reading {}", dir.display()))?;
        let own = whole.file_name().map(PathBuf::from);
        own.with_context(|| format!("the cell folder {} has no name", dir.display()))?
    } else {
        under.to_path_buf()
    };
    ensure!(
        plain(&name),
        "the cell's name `{}` is not a path of plain names",
        name.display()
    );
    let text = name.to_str().map(str::to_string);
    text.with_context(|| format!("the cell's name `{}` is not UTF-8", name.display()))
}

/// Whether `name` is a path of plain names, and not empty: joined to a
/// folder, it names a folder under that folder.
pub(crate) fn plain(name: &Path) -> bool {
    let mut parts = name.components().peekable();
    parts.peek().is_some() && parts.all(|part| matches!(part, Component::Normal(_)))
}

/// Reads a cell file's text and checks it.
pub fn parse(text: &str) -> Result<Cell> {
    let cell: Cell = serde_yaml::from_str(text)?;
    cell.check()?;
    Ok(cell)
}

/// Every cell folder under `root`, in name order: a folder that holds a cell
/// file, at any depth. A cell folder holds no cell folder. A cell file that
/// stands but cannot be read as a file, as a link that leads to nothing,
/// fails the search with its path: a run would leave its cell out. So does
/// a link that leads to nothing, whatever it was meant to lead to: it may
/// stand for a cell folder. So does a folder that is one of the folders
/// above it, which a link can make: the search would find the same cells
/// again and again.
pub fn find(root: &Path) -> Result<Vec<PathBuf>> {
    let mut found = Vec::new();
    // Each folder to read, with the folders on its path from `root`, by what
    // each is on the file system.
    let mut open = vec![(root.to_path_buf(), Vec::new())];
    while let Some((dir, mut above)) = open.pop() {
        let own = suite::identity(&dir)?;
        let own = own.with_context(|| format!("the folder {} does not stand", dir.display()))?;
        ensure!(
            !above.contains(&own),
            "the folder {} is a folder above it: a link on its path leads back",
            dir.display()
        );
        above.push(own);
        if is_cell(&dir)? {
            found.push(dir);
            continue;
        }
        let entries = fs::read_dir(&dir).with_context(|| format!("reading {}", dir.display()))?;
        for entry in entries {
            let entry = entry.with_context(|| format!("reading {}", dir.display()))?;
            if is_folder(&entry)? {
                open.push((entry.path(), above.clone()));
            }
        }
    }
    found.sort();
    Ok(found)
}

/// Whether an entry of a folder is a folder, or a link that leads to one.
/// A link whose end cannot be read is an error that names the link.
fn is_folder(entry: &fs::DirEntry) -> Result<bool> {
    let path = entry.path();
    let reading = || format!("reading {}", path.display());
    let kind = entry.file_type().with_context(reading)?;
    if !kind.is_symlink() {
        return Ok(kind.is_dir());
    }
    Ok(fs::metadata(&path).with_context(reading)?.is_dir())
}

/// Whether `dir` holds a cell file. Nothing at its path is no cell file. A
/// file is one, and anything else that stands there is an error that names
/// the path.
fn is_cell(dir: &Path) -> Result<bool> {
    let file = dir.join(CELL_FILE);
    match fs::symlink_metadata(&file) {
        Ok(_) => {}
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(error).with_context(|| format!("reading {}", file.display())),
    }
    let is = fs::metadata(&file).with_context(|| format!("reading {}", file.display()))?;
    ensure!(is.is_file(), "the cell file {} is no file", file.display());
    Ok(true)
}

/// The names a text's placeholders hold: each `${name}` of it, in order.
pub fn placeholders(text: &str) -> Vec<&str> {
    let mut names = Vec::new();
    let mut rest = text;
    while let Some((_, after)) = rest.split_once("${") {
        let Some((name, behind)) = after.split_once('}') else {
            break;
        };
        names.push(name);
        rest = behind;
    }
    names
}

impl Cell {
    /// Whether the cell leaves requests to the gateway open. The wait for
    /// such requests adds up the workers' counts, and a request that the
    /// gateway tried again at a second worker would be counted twice: so
    /// the harness holds the gateway of such a cell to one attempt.
    pub fn opens_to_gateway(&self) -> bool {
        self.script
            .iter()
            .any(|step| matches!(step, Step::Send(send) if send.open && send.to.is_none()))
    }

    /// The gateway flags the harness sets for this cell, in the order it
    /// sets them.
    pub fn harness_flags(&self) -> impl Iterator<Item = HarnessFlag> {
        let tokenizes = self.workers.iter().any(Worker::speaks_grpc);
        [
            (self.opens_to_gateway(), HarnessFlag::OneAttempt),
            (tokenizes, HarnessFlag::Tokenizer),
        ]
        .into_iter()
        .filter_map(|(sets, flag)| sets.then_some(flag))
    }

    /// Whether the cell writes `controller`.
    pub fn states_controller(&self) -> bool {
        self.controller.is_some()
    }

    /// The deliberate breaks the cell names.
    pub fn mutants(&self) -> &[Mutant] {
        self.mutants
            .as_ref()
            .and_then(Option::as_deref)
            .unwrap_or(&[])
    }

    /// The replica that leads at the start: the first the cell names.
    pub(crate) fn leader(&self) -> Option<&str> {
        let controller = self.controller.as_ref()?.as_ref()?;
        controller.replicas.first().map(String::as_str)
    }

    /// The gateways' names, the default one first.
    pub(crate) fn gateway_names(&self) -> Vec<String> {
        let stated = self.gateways.clone().flatten();
        stated.unwrap_or_else(|| vec![DEFAULT_GATEWAY.to_string()])
    }

    /// The name of each program of the cell, its log's in the run folder:
    /// plain, and no other program's.
    pub(crate) fn programs(&self) -> Result<Vec<String>> {
        let gateways = self.gateway_names();
        ensure!(!gateways.is_empty(), "`gateways` names no gateway");
        let workers = self
            .workers
            .iter()
            .map(|worker| worker_program(&worker.name));
        let programs: Vec<String> = (self.leader().map(str::to_string).into_iter())
            .chain(gateways)
            .chain(workers)
            .collect();
        let mut named = BTreeSet::new();
        for name in &programs {
            ensure!(
                is_plain_name(name),
                "the program name `{name}` is not small letters, digits and dashes"
            );
            ensure!(
                name != EACH_GATEWAY,
                "the program name `{name}` is a word of the format"
            );
            let new = named.insert(name);
            ensure!(new, "two programs of the cell are named `{name}`");
        }
        Ok(programs)
    }

    /// The neighbouring spec files named in `not_under`, in written order.
    pub fn not_under_files(&self) -> impl Iterator<Item = &str> {
        self.not_under
            .as_ref()
            .and_then(Option::as_deref)
            .into_iter()
            .flatten()
            .filter_map(|entry| entry.file.as_ref().and_then(Option::as_deref))
    }

    /// The cell held against itself: every name it uses is one it defines.
    pub fn check(&self) -> Result<()> {
        ensure!(!self.shows.trim().is_empty(), "`shows` says nothing");
        let controller = self.controller.clone().flatten();
        let replicas = controller.as_ref().map_or(0, |c| c.replicas.len());
        ensure!(
            self.controller != Some(None),
            "`controller` is null: name its replica, or leave the key out"
        );
        ensure!(
            self.gateways != Some(None),
            "`gateways` is null: name the gateways, or leave the key out"
        );
        mutants::check(self.mutants.as_ref().map(Option::as_deref))?;
        ensure!(
            self.not_under != Some(None),
            "`not_under` is null: name neighbouring specs, or leave the key out"
        );
        let unsupported = first_written([
            (replicas > 1, "`controller.replicas` beyond one"),
            (
                controller.as_ref().is_some_and(|c| c.copies.is_some()),
                "`controller.copies`",
            ),
            (
                controller.as_ref().is_some_and(|c| c.dial.is_some()),
                "`controller.dial`",
            ),
        ]);
        if let Some(word) = unsupported {
            return Err(not_supported_yet(word));
        }
        if let Some(Some(entries)) = &self.not_under {
            ensure!(!entries.is_empty(), "`not_under` names no spec");
            let mut seen = BTreeSet::new();
            for (index, entry) in entries.iter().enumerate() {
                let at = || format!("entry {} of `not_under`", index + 1);
                if entry.has_axes() {
                    ensure!(
                        entry.file.is_none(),
                        "{}: cannot combine `file` with axis keys (`mode`, `wire`, `gateways`)",
                        at()
                    );
                    return Err(not_supported_yet("`not_under` with axis keys")).with_context(at);
                }
                let file = match &entry.file {
                    Some(Some(file)) => file.as_str(),
                    Some(None) => bail!("{}: `file` is null", at()),
                    None => bail!("{}: `not_under` entry must name `file`", at()),
                };
                spec_change::check_not_under_file(file).with_context(at)?;
                ensure!(
                    seen.insert(file),
                    "{}: `{file}` is listed twice in `not_under`",
                    at()
                );
                match &entry.why {
                    Some(None) => bail!("{}: `why` is null", at()),
                    Some(Some(why)) => {
                        ensure!(!why.trim().is_empty(), "{}: `why` says nothing", at());
                    }
                    None => {}
                }
            }
            if self.script.iter().any(|step| matches!(step, Step::Spec(_))) {
                bail!("`not_under` cannot be combined with `spec` steps");
            }
        }
        ensure!(
            controller.is_none() || replicas == 1,
            "`controller.replicas` names no replica"
        );
        let under_controller =
            (controller.as_ref()).and_then(|_| unsupported_under_controller(&self.script));
        if let Some((index, word)) = under_controller {
            let at = format!("step {} of the script", index + 1);
            return Err(not_supported_yet(&format!("{word} under `controller`"))).context(at);
        }
        if let Some(word) =
            self.gateway.args.first().filter(|word| {
                !word.starts_with('-') || word.as_str() == "-" || word.as_str() == "--"
            })
        {
            bail!(
                "`gateway.args` starts with `{word}`, not a flag: the gateway would read it as a value of the harness's last flag"
            );
        }
        for (flag, aliases) in bed::gateway_flags() {
            let words = iter::once(flag).chain(aliases.iter().copied());
            if let Some(word) = first_named(&self.gateway.args, words) {
                if word == flag {
                    bail!("`gateway.args` names `{word}`: the harness sets it");
                }
                bail!("`gateway.args` names `{word}`: the harness sets `{flag}`");
            }
        }
        for flag in self.harness_flags() {
            let words = iter::once(flag.word()).chain(flag.gateway_aliases().iter().copied());
            if let Some(word) = first_named(&self.gateway.args, words) {
                bail!(
                    "`gateway.args` names `{word}`: the harness sets {}",
                    flag.sets()
                );
            }
        }
        // The gateway's own words of an encode worker, a role no cell runs yet.
        if let Some(word) = first_named(&self.gateway.args, ["--epd-disaggregation", "--encode"]) {
            return Err(not_supported_yet(&format!("`gateway.args` `{word}`")));
        }
        ensure!(!self.workers.is_empty(), "`workers` names no worker");
        let mut workers = BTreeSet::new();
        for worker in &self.workers {
            worker.check(&mut workers, self.harness_flags())?;
        }
        worker::check_roles(&self.workers, controller.is_some())?;
        self.programs()?;
        let gateways = self.gateway_names();
        let leader = self.leader();
        let known_page = |of: &str| -> Result<()> {
            if of == EACH_GATEWAY || gateways.iter().any(|name| name == of) || leader == Some(of) {
                return Ok(());
            }
            match leader {
                Some(_) => bail!("no gateway or controller replica is named `{of}`"),
                None => bail!("no gateway is named `{of}`"),
            }
        };
        if let Some(word) = worker::unsupported_over_grpc(&self.workers, &self.script) {
            return Err(not_supported_yet(word));
        }
        let mut membership = membership::Tracker::new(self, &gateways)?;
        let known = |worker: &str| -> Result<()> {
            ensure!(workers.contains(worker), "no worker is named `{worker}`");
            Ok(())
        };
        // A placeholder names a worker, or a request's number where the text
        // is a request's own.
        let filled = |text: &str, of_a_request: bool| -> Result<()> {
            for name in placeholders(text) {
                if !(of_a_request && name == REQUEST_NUMBER) {
                    known(name).with_context(|| format!("the placeholder `${{{name}}}`"))?;
                }
            }
            Ok(())
        };
        // The sends whose answers are read, the ones that stay open, and the
        // step indices of sends and marks.
        let mut read: BTreeMap<&str, &SendStep> = BTreeMap::new();
        let mut open = BTreeSet::new();
        let mut send_at: BTreeMap<&str, usize> = BTreeMap::new();
        let mut marks: BTreeMap<&str, (usize, bool)> = BTreeMap::new();
        // The first held send: its requests may reach a worker at any step
        // after it.
        let mut held_at = None;
        for (index, step) in self.script.iter().enumerate() {
            let at = || format!("step {} of the script", index + 1);
            match step {
                Step::Send(send) => {
                    if let Some(via) = send.via.clone().flatten() {
                        let named = gateways.contains(&via);
                        ensure!(named, "{}: no gateway is named `{via}`", at());
                    }
                    send.check(&known, &filled).with_context(at)?;
                    // A pair worker asks a rendezvous of every request: the harness writes none.
                    if send.to.is_some() && self.workers.iter().any(Worker::is_pair_side) {
                        return Err(not_supported_yet("a send `to` a prefill or decode worker"))
                            .with_context(at);
                    }
                    let name = send.name.as_str();
                    let counts = send.to.is_some() || (send.open && !send.held);
                    if let Some(held) = held_at.filter(|_| counts) {
                        bail!(
                            "{}: the send `{name}` counts arrivals at a worker, and the held \
                             requests of step {held} may arrive at any time",
                            at()
                        );
                    }
                    if send.held && held_at.is_none() {
                        held_at = Some(index + 1);
                    }
                    ensure!(
                        !read.contains_key(name) && !open.contains(name),
                        "{}: two sends are named `{name}`",
                        at()
                    );
                    send_at.insert(name, index);
                    if send.open {
                        open.insert(name);
                    } else {
                        read.insert(name, send);
                    }
                    // Nothing else waits for held requests: without such a
                    // step they could still be on their way.
                    if send.held {
                        let send_gateway = send
                            .via
                            .as_ref()
                            .and_then(Option::as_deref)
                            .unwrap_or(&gateways[0]);
                        match self.script.get(index + 1) {
                            Some(Step::Until(Until {
                                condition: Condition::Metric(metric),
                                ..
                            })) => {
                                let matches = match &metric.of {
                                    None => send_gateway == gateways[0],
                                    Some(None) => true,
                                    Some(Some(of)) => of == send_gateway,
                                };
                                ensure!(
                                    matches,
                                    "{}: the send `{name}` is held, and the next step is no \
                                     `until` of a metric on its gateway `{send_gateway}`",
                                    at()
                                );
                            }
                            _ => bail!(
                                "{}: the send `{name}` is held, and the next step is no `until` \
                                 of a metric that waits for its requests",
                                at()
                            ),
                        }
                    }
                }
                Step::Until(until) => match &until.condition {
                    Condition::ReportRead(ReportRead::Worker(reads)) => {
                        if gateways.len() > 1 {
                            return Err(not_supported_yet(
                                "`until.report_read` with more than one gateway",
                            ))
                            .with_context(at);
                        }
                        reads.check(&known).with_context(at)?;
                    }
                    Condition::ReportRead(ReportRead::Every) => {
                        return Err(not_supported_yet("`report_read: every`")).with_context(at);
                    }
                    Condition::Metric(metric) => {
                        if let Some(word) = metric.unsupported() {
                            return Err(not_supported_yet(&format!("{word} in `until`")))
                                .with_context(at);
                        }
                        metric.check(&filled, &known_page).with_context(at)?;
                    }
                    Condition::Ready(of) => ensure!(
                        of == EACH_GATEWAY || gateways.contains(of),
                        "{}: no gateway is named `{of}`",
                        at()
                    ),
                    unbuilt => {
                        let word = format!("`{}`", unbuilt.word());
                        return Err(not_supported_yet(&word)).with_context(at);
                    }
                },
                Step::StateLoad(state) => state.check(&known).with_context(at)?,
                Step::Spec(spec) => {
                    if gateways.len() > 1 {
                        return Err(not_supported_yet("`spec` with more than one gateway"))
                            .with_context(at);
                    }
                    if self.mutants.is_some() {
                        return Err(not_supported_yet("`mutants` with a `spec` step"))
                            .with_context(at);
                    }
                    spec.check().with_context(at)?;
                }
                Step::Wait(_) => {}
                Step::Mark(name) => {
                    ensure!(
                        is_plain_name(name),
                        "{}: the mark name `{name}` is not small letters, digits and dashes",
                        at()
                    );
                    let entry = (index, membership.controller_running());
                    ensure!(
                        marks.insert(name.as_str(), entry).is_none(),
                        "{}: two marks are named `{name}`",
                        at()
                    );
                }
                Step::Join(worker) => membership.join(worker, &known).with_context(at)?,
                Step::Leave(worker) => membership.leave(worker, &known).with_context(at)?,
                Step::Restart(process) => {
                    membership.restart(process, &known).with_context(at)?;
                    if let Some(held) = held_at {
                        bail!(
                            "{}: `restart` reads the worker's count and ends it, and the held \
                             requests of step {held} may arrive at any time",
                            at()
                        );
                    }
                }
                Step::Replace(worker) => {
                    membership.replace(worker, &known).with_context(at)?;
                    if let Some(held) = held_at {
                        bail!(
                            "{}: `replace` reads the worker's count and ends it, and the held \
                             requests of step {held} may arrive at any time",
                            at()
                        );
                    }
                }
                Step::Pause(process) | Step::Resume(process) => membership
                    .freeze_or_wake(step, process, &known)
                    .with_context(at)?,
                Step::Kill(kill) => {
                    membership.kill(kill, &known).with_context(at)?;
                    if let Some(held) = held_at {
                        bail!(
                            "{}: `kill` reads the worker's count and ends it, and the held \
                             requests of step {held} may arrive at any time",
                            at()
                        );
                    }
                }
                unbuilt => {
                    let word = format!("`{}`", unbuilt.word());
                    return Err(not_supported_yet(&word)).with_context(at);
                }
            }
            membership.check_step(step).with_context(at)?;
        }
        membership.finish()?;
        ensure!(!self.expect.is_empty(), "`expect` expects nothing");
        // The read sends that no entry reads. An open request is read by
        // the script itself: it stands open, or the cell fails.
        let mut unread: BTreeSet<&str> = read.keys().copied().collect();
        for (index, entry) in self.expect.iter().enumerate() {
            let at = || format!("entry {} of the expected answers", index + 1);
            if let Some(word) = entry.unsupported() {
                return Err(not_supported_yet(word)).with_context(at);
            }
            match &entry.expectation {
                Expectation::Answers(answers) => {
                    let of = answers.of.as_str();
                    ensure!(
                        !open.contains(of),
                        "{}: the send `{of}` stays open, and no answer of it is read",
                        at()
                    );
                    let Some(send) = read.get(of).copied() else {
                        bail!("{}: no send is named `{of}`", at());
                    };
                    ensure!(
                        answers.in_turn != Some(None),
                        "{}: `in_turn` is null: write `true` or `false`, or leave the key out",
                        at()
                    );
                    ensure!(
                        !(answers.in_turn.is_some() && send.at_once.together()),
                        "{}: the send `{of}` goes at once, so its answers are in no order \
                         for `in_turn`",
                        at()
                    );
                    let answer_workers = if self.workers.iter().any(Worker::is_pair_side) {
                        self.workers
                            .iter()
                            .filter(|worker| worker.role() == Role::Decode)
                            .count()
                    } else {
                        self.workers.len()
                    };
                    ensure!(
                        answers.in_turn != Some(Some(false))
                            || (send.count >= 3
                                && send.to.is_none()
                                && !answers.one_worker
                                && answer_workers >= 2),
                        "{}: no order of the answers of `{of}` breaks the turns",
                        at()
                    );
                    // An entry of one status leaves the send's other answers
                    // unread: another entry names every status.
                    if answers.only.is_none() {
                        unread.remove(of);
                    }
                    if let Some(only) = answers.only {
                        let named = match &answers.status {
                            Statuses::Every(status) => *status == only,
                            Statuses::Counted(counts) => counts.keys().all(|key| *key == only),
                        };
                        ensure!(
                            named,
                            "{}: the entry reads the answers of status {only} alone, and its \
                             `status` names another",
                            at()
                        );
                    }
                    for (worker, count) in &answers.worker {
                        known(worker).with_context(at)?;
                        ensure!(
                            !count.holds_of_all(),
                            "{}: the count of `{worker}` holds of every number",
                            at()
                        );
                    }
                    ensure!(
                        !answers.took_ms.is_some_and(|bound| bound.holds_of_all()),
                        "{}: `took_ms` holds of every time",
                        at()
                    );
                    ensure!(
                        !answers.attempts.is_some_and(|bound| bound.holds_of_all()),
                        "{}: `attempts` holds of every count",
                        at()
                    );
                    if answers.attempts.is_some() {
                        self.check_receipt_ids(of, "attempts", &at)?;
                    } else if answers.in_turn == Some(Some(true))
                        && self.workers.iter().any(Worker::is_pair_side)
                    {
                        self.check_receipt_ids(of, "in_turn", &at)?;
                    }
                    for (word, order) in [
                        ("ended_before", &answers.ended_before),
                        ("ended_after", &answers.ended_after),
                    ] {
                        let Some(order) = order else {
                            continue;
                        };
                        let Some(target) = order else {
                            bail!(
                                "{}: `answers.{word}` is null: name a send, or leave the key out",
                                at()
                            );
                        };
                        let other = target.send();
                        ensure!(
                            read.contains_key(other) || open.contains(other),
                            "{}: `answers.{word}` names no send `{other}`",
                            at()
                        );
                        if let Some(status) = target.status() {
                            ensure!(
                                !open.contains(other),
                                "{}: `answers.{word}` reads status {status} of `{other}`, \
                                 which stays open",
                                at()
                            );
                            ensure!(
                                other != of || answers.only.is_some_and(|only| only != status),
                                "{}: `answers.{word}` compares `{of}` with itself",
                                at()
                            );
                        } else {
                            ensure!(
                                other != of,
                                "{}: `answers.{word}` compares `{of}` with itself",
                                at()
                            );
                        }
                    }
                    for (name, rule) in &answers.headers {
                        ensure!(
                            HeaderName::from_bytes(name.as_bytes()).is_ok(),
                            "{}: `{name}` is no name a header can carry",
                            at()
                        );
                        let HeaderRule::Loose(loose) = rule else {
                            continue;
                        };
                        // An absent header has no number to bound.
                        ensure!(
                            loose.present != Some(false)
                                || (loose.min.is_none() && loose.max.is_none()),
                            "{}: the header `{name}` is to be absent and bound by a number",
                            at()
                        );
                        // A rule of no word would hold of every answer.
                        ensure!(
                            loose.present.is_some() || loose.min.is_some() || loose.max.is_some(),
                            "{}: the rule of the header `{name}` has none of `present`, `min` and `max`",
                            at()
                        );
                        ensure!(
                            [loose.min, loose.max]
                                .iter()
                                .flatten()
                                .all(|value| !value.is_nan()),
                            "{}: the header `{name}` is bound by a value that is no number",
                            at()
                        );
                        if let Some(since) = &loose.less_seconds_since {
                            let Some(mark) = since else {
                                bail!(
                                    "{}: `less_seconds_since` of the header `{name}` is null: \
                                     name a mark, or leave the key out",
                                    at()
                                );
                            };
                            ensure!(
                                loose.min.is_some(),
                                "{}: the header `{name}` names `less_seconds_since` without `min`",
                                at()
                            );
                            let Some(&(mark_at, _)) = marks.get(mark.as_str()) else {
                                bail!("{}: no mark is named `{mark}`", at());
                            };
                            ensure!(
                                mark_at < send_at[of],
                                "{}: the mark `{mark}` stands after the send `{of}`",
                                at()
                            );
                        }
                    }
                }
                Expectation::Received(received) => {
                    let counts = &received.counts;
                    ensure!(!counts.is_empty(), "{}: it names no worker", at());
                    if let Some(held) = held_at {
                        bail!(
                            "{}: a worker's count is read at the script's end, and the held \
                             requests of step {held} may arrive at any time",
                            at()
                        );
                    }
                    for (worker, count) in counts {
                        known(worker).with_context(at)?;
                        ensure!(
                            !count.holds_of_all(),
                            "{}: the count of `{worker}` holds of every number",
                            at()
                        );
                    }
                }
                Expectation::Metric(metric) => {
                    metric.check(&filled, &known_page).with_context(at)?;
                    let ctl =
                        leader.is_some() && metric.of.as_ref().and_then(Option::as_deref) == leader;
                    let u_at = (|| -> Result<Option<usize>> {
                        let mut pos = [None, None];
                        for (i, m) in metric.marks().into_iter().enumerate() {
                            let Some(m) = m else { continue };
                            let &(p, up) = marks
                                .get(m)
                                .with_context(|| format!("no mark is named `{m}`"))?;
                            ensure!(
                                up || !ctl,
                                "the controller replica is not running at mark `{m}`"
                            );
                            pos[i] = Some((p, m));
                        }
                        if let [Some((sa, s)), Some((ua, u))] = pos {
                            ensure!(ua != sa, "`since` and `until` both name the mark `{s}`");
                            ensure!(ua > sa, "the mark `{u}` stands before `{s}`");
                        }
                        Ok(pos[1].map(|(p, _)| p))
                    })()
                    .with_context(at)?;
                    let name = metric.name.as_str();
                    let after = u_at.is_none_or(|p| held_at.is_some_and(|h| p + 1 >= h));
                    if let Some(held) =
                        held_at.filter(|_| after && !COUNTED_AT_DECISION.contains(&name))
                    {
                        bail!(
                            "{}: `{name}` can move when a held request of step {held} is placed, \
                             after the script's end: read it in an `until`",
                            at()
                        );
                    }
                }
                Expectation::Peak(_) => return Err(not_supported_yet("`peak`")).with_context(at),
            }
        }
        // A send that no entry reads would pass whatever its answers are.
        if let Some(name) = unread.first() {
            bail!("no entry of the expected answers reads the send `{name}`");
        }
        Ok(())
    }

    /// The HTTP headers the gateway checks for a request ID, in order, matching
    /// `model_gateway`'s `--request-id-headers` flag and default list.
    pub(crate) fn request_id_headers(&self) -> Vec<String> {
        request_id_headers(&self.gateway.args)
    }

    fn check_receipt_ids(&self, of: &str, word: &str, at: &impl Fn() -> String) -> Result<()> {
        let has_grpc = self.workers.iter().any(Worker::speaks_grpc);
        let id_headers = self.request_id_headers();
        let mut ids = Vec::new();
        for step in &self.script {
            let Step::Send(send) = step else {
                continue;
            };
            for (name, value) in &send.headers {
                if name.eq_ignore_ascii_case(crate::receipts::REQUEST_ID_HEADER) {
                    ids.push(IdTemplate {
                        send: &send.name,
                        template: value,
                        count: send.count,
                        kind: "`x-request-id`",
                    });
                }
            }
            if send.to.is_none() {
                match selected_request_id_header(send, &id_headers) {
                    Some(SelectedRequestId::Known { name, value })
                        if !name.eq_ignore_ascii_case(crate::receipts::REQUEST_ID_HEADER) =>
                    {
                        ids.push(IdTemplate {
                            send: &send.name,
                            template: value,
                            count: send.count,
                            kind: "configured request-id header",
                        });
                    }
                    Some(SelectedRequestId::Transport(name)) => {
                        bail!(
                            "{}: the gateway selects HTTP transport header `{name}` as its \
                             request ID for send `{}`, so `{word}` cannot guarantee unique IDs \
                             across requests",
                            at(),
                            send.name
                        );
                    }
                    _ => {}
                }
            }
            if has_grpc {
                if let Some(rid) = send.body.as_ref().and_then(|body| body.get("rid")) {
                    match rid {
                        Value::Null => {}
                        Value::String(text) if text.is_empty() => {
                            ensure!(
                                send.name != of,
                                "{}: the send `{of}` carries an empty `body.rid`, and gRPC \
                                 requests carry `body.rid` instead of `x-request-id`, so \
                                 `{word}` cannot match its receipts",
                                at()
                            );
                        }
                        Value::String(text) => ids.push(IdTemplate {
                            send: &send.name,
                            template: text,
                            count: send.count,
                            kind: "gRPC `body.rid`",
                        }),
                        _ => {
                            ensure!(
                                send.name != of,
                                "{}: the send `{of}` carries a non-string `body.rid`, and gRPC \
                                 requests carry `body.rid` instead of `x-request-id`, so \
                                 `{word}` cannot match its receipts",
                                at()
                            );
                        }
                    }
                }
            }
        }
        for (i, left) in ids.iter().enumerate() {
            if left.send == of
                && left.count > 1
                && !placeholders(left.template).contains(&REQUEST_NUMBER)
            {
                let note = if left.kind == "gRPC `body.rid`" {
                    " (gRPC requests carry `body.rid` instead of `x-request-id`)"
                } else {
                    ""
                };
                bail!(
                    "{}: the send `{of}` sends one literal {} on every request, so `{word}` \
                     cannot tell its requests apart{note}",
                    at(),
                    left.kind
                );
            }
            for right in &ids[i + 1..] {
                if left.send != of && right.send != of {
                    continue;
                }
                if left.send == right.send {
                    if left.kind != right.kind && left.template != right.template {
                        if let Some(shared) =
                            cross_index_collision(left, right, has_grpc).with_context(at)?
                        {
                            bail!(
                                "{}: the send `{of}` reuses `{shared}` across {} and {}, so \
                                 `{word}` cannot tell its requests apart",
                                at(),
                                left.kind,
                                right.kind
                            );
                        }
                    }
                    continue;
                }
                if let Some(shared) = templates_collide(left, right, has_grpc).with_context(at)? {
                    let (own, other) = if left.send == of {
                        (left, right)
                    } else {
                        (right, left)
                    };
                    bail!(
                        "{}: the send `{of}` shares `{shared}` ({}) with send `{}` ({}), so \
                         `{word}` cannot tell their requests apart",
                        at(),
                        own.kind,
                        other.send,
                        other.kind
                    );
                }
            }
        }
        Ok(())
    }
}

const DEFAULT_REQUEST_ID_HEADERS: [&str; 4] = [
    crate::receipts::REQUEST_ID_HEADER,
    "x-correlation-id",
    "x-trace-id",
    "request-id",
];

/// The HTTP headers the gateway checks for a request ID, in order, matching
/// `model_gateway`'s `--request-id-headers` flag and default list.
pub(crate) fn request_id_headers(args: &[String]) -> Vec<String> {
    let mut headers = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--request-id-headers" {
            i += 1;
            while i < args.len() && !args[i].starts_with('-') {
                headers.push(args[i].to_ascii_lowercase());
                i += 1;
            }
        } else if let Some(value) = args[i].strip_prefix("--request-id-headers=") {
            if !value.is_empty() {
                headers.push(value.to_ascii_lowercase());
            }
            i += 1;
        } else {
            i += 1;
        }
    }
    if headers.is_empty() {
        DEFAULT_REQUEST_ID_HEADERS
            .iter()
            .map(|name| (*name).to_string())
            .collect()
    } else {
        headers
    }
}

/// Header selected by the gateway's `--request-id-headers` precedence for a send.
pub(crate) enum SelectedRequestId<'a> {
    /// A header with a known template/value (explicit in `send.headers` or
    /// injected by the harness such as `content-type: application/json`).
    Known { name: &'a str, value: &'a str },
    /// An HTTP transport header injected by the client (`host`, `content-length`)
    /// whose value is chosen at send time, overriding any later configured header.
    Transport(&'a str),
}

/// The first header in `id_headers` that the request will carry on the wire
/// (including harness-injected `x-request-id`, `content-type`, `accept`, and
/// client transport headers), returning `None` when the harness's generated
/// `x-request-id` wins or no configured header is present.
pub(crate) fn selected_request_id_header<'a>(
    send: &'a SendStep,
    id_headers: &'a [String],
) -> Option<SelectedRequestId<'a>> {
    for configured in id_headers {
        if let Some((name, value)) = send
            .headers
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case(configured))
        {
            return Some(SelectedRequestId::Known {
                name: name.as_str(),
                value: value.as_str(),
            });
        }
        if configured.eq_ignore_ascii_case(crate::receipts::REQUEST_ID_HEADER) {
            return None;
        }
        if configured.eq_ignore_ascii_case("content-type") {
            return Some(SelectedRequestId::Known {
                name: "content-type",
                value: "application/json",
            });
        }
        if configured.eq_ignore_ascii_case("accept") {
            return Some(SelectedRequestId::Known {
                name: "accept",
                value: "*/*",
            });
        }
        if configured.eq_ignore_ascii_case("host")
            || configured.eq_ignore_ascii_case("content-length")
        {
            return Some(SelectedRequestId::Transport(configured.as_str()));
        }
    }
    None
}

struct IdTemplate<'a> {
    send: &'a str,
    template: &'a str,
    count: u32,
    kind: &'static str,
}

const MAX_EXPAND_CHECK: u32 = 4096;

fn fill_number(template: &str, number: u32) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some((before, after)) = rest.split_once("${") {
        let Some((name, behind)) = after.split_once('}') else {
            break;
        };
        out.push_str(before);
        if name == REQUEST_NUMBER {
            out.push_str(&number.to_string());
        } else {
            out.push_str("${");
            out.push_str(name);
            out.push('}');
        }
        rest = behind;
    }
    out.push_str(rest);
    out
}

fn matches_template(literal: &str, template: &str, count: u32) -> Option<u32> {
    if !placeholders(template).contains(&REQUEST_NUMBER) {
        return (literal == template).then_some(0);
    }
    let (prefix, _) = template.split_once("${n}")?;
    let after = literal.strip_prefix(prefix)?;
    let max_digits = after.bytes().take_while(u8::is_ascii_digit).count().min(10);
    (1..=max_digits).find_map(|len| {
        let n = after[..len].parse::<u32>().ok()?;
        (n < count && fill_number(template, n) == literal).then_some(n)
    })
}

fn match_exact_or_derived(
    candidate: &str,
    other: &IdTemplate<'_>,
    has_grpc: bool,
    exclude_index: Option<u32>,
) -> Option<String> {
    if matches_template(candidate, other.template, other.count)
        .is_some_and(|index| exclude_index != Some(index))
    {
        return Some(candidate.to_string());
    }
    if has_grpc {
        for base in crate::receipts::derived_bases(candidate) {
            if matches_template(base, other.template, other.count)
                .is_some_and(|index| exclude_index != Some(index))
            {
                return Some(format!("{candidate} (derived from `{base}`)"));
            }
        }
    }
    None
}

fn literal_vs_template_collide(
    literal: &IdTemplate<'_>,
    templated: &IdTemplate<'_>,
    has_grpc: bool,
) -> Result<Option<String>> {
    if let Some(found) = match_exact_or_derived(literal.template, templated, has_grpc, None) {
        return Ok(Some(found));
    }
    if !has_grpc {
        return Ok(None);
    }
    if let Some(found) = (0..templated.count.min(MAX_EXPAND_CHECK)).find_map(|n| {
        let candidate = fill_number(templated.template, n);
        match_exact_or_derived(&candidate, literal, true, None)
    }) {
        return Ok(Some(found));
    }
    ensure!(
        templated.count <= MAX_EXPAND_CHECK,
        "cannot verify that `{}` (count {}) does not overlap gRPC wire IDs derived from `{}` \
         above {MAX_EXPAND_CHECK} requests",
        templated.template,
        templated.count,
        literal.template
    );
    Ok(None)
}

fn templates_collide(
    left: &IdTemplate<'_>,
    right: &IdTemplate<'_>,
    has_grpc: bool,
) -> Result<Option<String>> {
    if left.template == right.template {
        return Ok(Some(fill_number(left.template, 0)));
    }
    let left_has_n = placeholders(left.template).contains(&REQUEST_NUMBER);
    let right_has_n = placeholders(right.template).contains(&REQUEST_NUMBER);
    match (left_has_n, right_has_n) {
        (false, false) => Ok(match_exact_or_derived(left.template, right, has_grpc, None)
            .or_else(|| match_exact_or_derived(right.template, left, has_grpc, None))),
        (false, true) => literal_vs_template_collide(left, right, has_grpc),
        (true, false) => literal_vs_template_collide(right, left, has_grpc),
        (true, true) if !has_grpc => {
            let (smaller, larger) = if left.count <= right.count {
                (left, right)
            } else {
                (right, left)
            };
            if let Some(found) = (0..smaller.count.min(MAX_EXPAND_CHECK)).find_map(|n| {
                let candidate = fill_number(smaller.template, n);
                matches_template(&candidate, larger.template, larger.count).map(|_| candidate)
            }) {
                return Ok(Some(found));
            }
            ensure!(
                smaller.count <= MAX_EXPAND_CHECK,
                "cannot verify that templated IDs `{}` (count {}) and `{}` (count {}) do not \
                 collide above {MAX_EXPAND_CHECK} requests",
                left.template,
                left.count,
                right.template,
                right.count
            );
            Ok(None)
        }
        (true, true) => {
            if let Some(found) = (0..left.count.min(MAX_EXPAND_CHECK))
                .find_map(|n| {
                    let candidate = fill_number(left.template, n);
                    match_exact_or_derived(&candidate, right, true, None)
                })
                .or_else(|| {
                    (0..right.count.min(MAX_EXPAND_CHECK)).find_map(|n| {
                        let candidate = fill_number(right.template, n);
                        match_exact_or_derived(&candidate, left, true, None)
                    })
                })
            {
                return Ok(Some(found));
            }
            ensure!(
                left.count <= MAX_EXPAND_CHECK && right.count <= MAX_EXPAND_CHECK,
                "cannot verify that templated IDs `{}` (count {}) and `{}` (count {}) do not \
                 overlap above {MAX_EXPAND_CHECK} requests",
                left.template,
                left.count,
                right.template,
                right.count
            );
            Ok(None)
        }
    }
}

fn cross_index_collision(
    left: &IdTemplate<'_>,
    right: &IdTemplate<'_>,
    has_grpc: bool,
) -> Result<Option<String>> {
    if left.count <= 1 {
        return Ok(None);
    }
    if let Some(found) = (0..left.count.min(MAX_EXPAND_CHECK))
        .find_map(|n| {
            let candidate = fill_number(left.template, n);
            match_exact_or_derived(&candidate, right, has_grpc, Some(n))
        })
        .or_else(|| {
            has_grpc.then(|| {
                (0..right.count.min(MAX_EXPAND_CHECK)).find_map(|n| {
                    let candidate = fill_number(right.template, n);
                    match_exact_or_derived(&candidate, left, true, Some(n))
                })
            })?
        })
    {
        return Ok(Some(found));
    }
    ensure!(
        left.count <= MAX_EXPAND_CHECK,
        "cannot verify that `{}` and `{}` do not collide across indices above \
         {MAX_EXPAND_CHECK} requests",
        left.template,
        right.template
    );
    Ok(None)
}

/// Calls `read` with every text of a JSON value, at any depth.
pub fn each_text(value: &Value, read: &mut impl FnMut(&str) -> Result<()>) -> Result<()> {
    match value {
        Value::String(text) => read(text),
        Value::Array(items) => items.iter().try_for_each(|item| each_text(item, read)),
        Value::Object(fields) => fields.values().try_for_each(|item| each_text(item, read)),
        Value::Null | Value::Bool(_) | Value::Number(_) => Ok(()),
    }
}

#[cfg(test)]
#[path = "../tests/unit/cell/tests.rs"]
mod tests;
