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

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt, fs,
    io::ErrorKind,
    path::{Component, Path, PathBuf},
};

use anyhow::{bail, ensure, Context, Result};
use reqwest::header::{HeaderName, HeaderValue};
use serde::{Deserialize, Deserializer};
use serde_json::Value;

use crate::{
    files,
    metrics::{Metric, COUNTED_AT_DECISION},
    suite,
};

/// The file of a cell's workers, script and expected answers.
pub const CELL_FILE: &str = "cell.yaml";
/// The file of a cell's policy spec.
pub const SPEC_FILE: &str = "spec.yaml";
/// The placeholder that stands for a request's number in its send, from 0.
pub const REQUEST_NUMBER: &str = "n";
/// The gateway's word for how many attempts a request gets. For a cell that
/// leaves requests to the gateway open the harness sets it to one itself,
/// and the gateway refuses a command line that holds the word twice.
pub const ATTEMPTS: &str = "--retry-max-retries";

/// One cell, as its file states it.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cell {
    /// What the cell shows, in one sentence.
    pub shows: String,
    /// The gateway's own settings.
    #[serde(default)]
    pub gateway: Gateway,
    /// The mock workers the gateway is started with, in order.
    pub workers: Vec<Worker>,
    /// The traffic, step by step.
    pub script: Vec<Step>,
    /// The expected answers.
    pub expect: Vec<Expectation>,
}

/// The gateway's own settings.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Gateway {
    /// Words added to the gateway's command line, behind the harness's own.
    #[serde(default)]
    pub args: Vec<String>,
}

/// One mock worker: a process of its own that speaks HTTP to the gateway.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Worker {
    /// The cell's own name of the worker: small letters, digits and dashes.
    pub name: String,
    /// Words added to the mock worker's command line, behind the harness's
    /// own: how this worker behaves.
    #[serde(default)]
    pub args: Vec<String>,
    /// `true`: the gateway starts without the worker, and a send to its
    /// `/workers` route registers it.
    #[serde(default)]
    pub later: bool,
}

/// One step of the traffic script.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(try_from = "StepFile")]
pub enum Step {
    Send(SendStep),
    Wait(Wait),
    Until(Until),
    StateLoad(StateLoad),
}

/// A step as the file writes it: a map of exactly one of the kinds.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StepFile {
    #[serde(default, deserialize_with = "kind_written")]
    send: Option<Option<SendStep>>,
    #[serde(default, deserialize_with = "kind_written")]
    wait: Option<Option<Wait>>,
    #[serde(default, deserialize_with = "kind_written")]
    until: Option<Option<Until>>,
    #[serde(default, deserialize_with = "kind_written")]
    state_load: Option<Option<StateLoad>>,
}

impl TryFrom<StepFile> for Step {
    type Error = String;

    fn try_from(file: StepFile) -> Result<Self, String> {
        let StepFile {
            send,
            wait,
            until,
            state_load,
        } = file;
        let kinds = [
            send.map(|kind| kind.map(Step::Send)),
            wait.map(|kind| kind.map(Step::Wait)),
            until.map(|kind| kind.map(Step::Until)),
            state_load.map(|kind| kind.map(Step::StateLoad)),
        ];
        only_one(
            kinds,
            "a step is one of `send`, `wait`, `until` and `state_load`",
        )
    }
}

/// The one kind a map of kinds holds, or `refusal` where it holds none or
/// several, a kind written as null among them.
fn only_one<T, const N: usize>(kinds: [Option<Option<T>>; N], refusal: &str) -> Result<T, String> {
    let mut written = kinds.into_iter().flatten();
    match (written.next(), written.next()) {
        (Some(Some(kind)), None) => Ok(kind),
        _ => Err(refusal.to_string()),
    }
}

/// A field of a map of kinds that is written, null included.
fn kind_written<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
    field: D,
) -> Result<Option<Option<T>>, D::Error> {
    Option::<T>::deserialize(field).map(Some)
}

/// Requests of the harness.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SendStep {
    /// The name the expected answers call these requests by.
    #[serde(rename = "as")]
    pub name: String,
    /// Where the requests go: unwritten, to the gateway. A worker's name
    /// sends them to that worker itself, past the gateway.
    pub to: Option<String>,
    /// How many requests.
    #[serde(default = "one")]
    pub count: u32,
    /// Whether the requests leave together. Unwritten, each leaves when the
    /// one before it was answered.
    #[serde(default)]
    pub at_once: bool,
    /// Whether the requests stay open: no answer of them is read, and the
    /// script goes on when the workers have counted them. They end with the
    /// cell.
    #[serde(default)]
    pub open: bool,
    /// Whether the gateway holds the open requests: the script goes on when
    /// the gateway has counted them held, and no worker counts them.
    #[serde(default)]
    pub held: bool,
    /// The route. Unwritten, the chat route.
    pub path: Option<String>,
    /// Headers of each request. A value may hold a placeholder.
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
    /// The size of the prompt, in tokens, of the chat the harness writes
    /// where the send states no `body`.
    pub prompt_tokens: Option<u32>,
    /// The body of each request. Unwritten, a short chat. A text of it may
    /// hold a placeholder. A `null` that is written is sent as `null`.
    #[serde(default, deserialize_with = "written")]
    pub body: Option<Value>,
}

fn one() -> u32 {
    1
}

/// A value that the file writes, a `null` among them: only a word that is
/// not written reads as none.
fn written<'de, D: Deserializer<'de>>(from: D) -> Result<Option<Value>, D::Error> {
    Value::deserialize(from).map(Some)
}

/// A pause of the script.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Wait {
    /// How long, in milliseconds.
    pub ms: u64,
}

/// A load that a mock worker states in its reports, in the place of its own
/// counts, from the step on: the body of its admin API's
/// `POST /admin/load/{name}`, `{name}` the worker's name in its process.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StateLoad {
    /// The worker, by the cell's name.
    pub worker: String,
    /// The fields stated, as `num_waiting_reqs: 8`.
    pub load: serde_json::Map<String, Value>,
}

/// The fields a mock worker's `POST /admin/load/{name}` takes.
const LOAD_FIELDS: [&str; 11] = [
    "num_running_reqs",
    "num_waiting_reqs",
    "num_waiting_uncached_tokens",
    "num_used_tokens",
    "max_total_num_tokens",
    "max_running_requests",
    "token_usage",
    "active_token_usage",
    "num_resident_tokens",
    "values",
    "ranks",
];

impl StateLoad {
    /// The step held against the cell's names and the fields a worker takes.
    fn check(&self, known: &impl Fn(&str) -> Result<()>) -> Result<()> {
        known(&self.worker)?;
        ensure!(!self.load.is_empty(), "`state_load` states no field");
        if let Some(field) = self
            .load
            .keys()
            .find(|field| !LOAD_FIELDS.contains(&field.as_str()))
        {
            bail!("`state_load` states `{field}`, which a mock worker's load does not have");
        }
        Ok(())
    }
}

/// A pause of the script that ends when a condition holds, and fails the
/// cell when it does not hold in time.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(try_from = "UntilFile")]
pub struct Until {
    /// What the script waits for.
    pub condition: Condition,
    /// How long the script waits for it, in milliseconds.
    pub within_ms: u64,
}

/// What an `until` waits for.
#[derive(Debug, Clone, PartialEq)]
pub enum Condition {
    /// What the gateway last read of a worker's load report.
    GatewayReads(LoadRead),
    /// A series of the gateway's metrics page.
    Metric(Metric),
}

/// An `until` as the file writes it: one condition and its time.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct UntilFile {
    #[serde(default, deserialize_with = "kind_written")]
    gateway_reads: Option<Option<LoadRead>>,
    #[serde(default, deserialize_with = "kind_written")]
    metric: Option<Option<Metric>>,
    #[serde(default = "ten_seconds")]
    within_ms: u64,
}

impl TryFrom<UntilFile> for Until {
    type Error = String;

    fn try_from(file: UntilFile) -> Result<Self, String> {
        let kinds = [
            file.gateway_reads
                .map(|kind| kind.map(Condition::GatewayReads)),
            file.metric.map(|kind| kind.map(Condition::Metric)),
        ];
        let condition = only_one(
            kinds,
            "`until` waits for one of `gateway_reads` and `metric`",
        )?;
        Ok(Self {
            condition,
            within_ms: file.within_ms,
        })
    }
}

fn ten_seconds() -> u64 {
    10_000
}

/// What the gateway last read of a worker's load report.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoadRead {
    /// The worker whose report it is.
    pub worker: String,
    /// The requests the report counts as running.
    pub running: Option<Bound>,
    /// The requests the report counts as waiting in the worker's own queue.
    pub waiting: Option<Bound>,
}

/// One entry of the expected answers.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(try_from = "ExpectationFile")]
pub enum Expectation {
    Answers(Answers),
    Received(BTreeMap<String, Bound>),
    Metric(Metric),
}

/// An expectation as the file writes it: a map of exactly one of the kinds.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExpectationFile {
    #[serde(default, deserialize_with = "kind_written")]
    answers: Option<Option<Answers>>,
    #[serde(default, deserialize_with = "kind_written")]
    received: Option<Option<BTreeMap<String, Bound>>>,
    #[serde(default, deserialize_with = "kind_written")]
    metric: Option<Option<Metric>>,
}

impl TryFrom<ExpectationFile> for Expectation {
    type Error = String;

    fn try_from(file: ExpectationFile) -> Result<Self, String> {
        let ExpectationFile {
            answers,
            received,
            metric,
        } = file;
        let kinds = [
            answers.map(|kind| kind.map(Expectation::Answers)),
            received.map(|kind| kind.map(Expectation::Received)),
            metric.map(|kind| kind.map(Expectation::Metric)),
        ];
        only_one(
            kinds,
            "an expectation is one of `answers`, `received` and `metric`",
        )
    }
}

/// What the answers to one send must be.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Answers {
    /// The send whose answers these are, by its `as` name.
    pub of: String,
    /// The status: one number for every answer, or a map of a status to how
    /// many answers carry it. Every entry states it, so that no other rule
    /// passes answers whose status the cell did not name.
    pub status: Statuses,
    /// The code in the body of every answer.
    pub code: Option<String>,
    /// Headers of every answer, by name.
    #[serde(default)]
    pub headers: BTreeMap<String, HeaderRule>,
    /// How many of the answers each worker served, by the worker's name.
    #[serde(default)]
    pub worker: BTreeMap<String, Bound>,
    /// Whether one worker served every answer.
    #[serde(default)]
    pub one_worker: bool,
    /// Whether the workers served the answers in turn: in the order the
    /// requests were sent, each worker once, and that round again.
    #[serde(default)]
    pub in_turn: bool,
    /// How long each answer took, in milliseconds.
    pub took_ms: Option<Bound>,
    /// The one status whose answers the entry reads: every other rule of
    /// the entry holds of those answers alone.
    pub only: Option<u16>,
}

/// A count: one number, or a range of `min` and `max`. A range read from a
/// cell file has a side at least: one with none would hold of every count.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(try_from = "BoundFile")]
pub struct Bound {
    pub min: Option<u64>,
    pub max: Option<u64>,
}

impl Bound {
    /// Exactly `count`.
    pub fn exactly(count: u64) -> Self {
        Self {
            min: Some(count),
            max: Some(count),
        }
    }

    /// Whether `count` is inside the bound.
    pub fn holds(&self, count: u64) -> bool {
        self.min.is_none_or(|min| count >= min) && self.max.is_none_or(|max| count <= max)
    }

    /// Whether the bound holds of every count: none is under its least, and
    /// it has no greatest. As a count of answers it expects nothing. Among
    /// the statuses of a send it still says that the status may be carried,
    /// and in a step that waits for a report, that a report was read.
    fn holds_of_all(&self) -> bool {
        self.min.unwrap_or(0) == 0 && self.max.is_none()
    }
}

impl fmt::Display for Bound {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (self.min, self.max) {
            (Some(min), Some(max)) if min == max => write!(f, "{min}"),
            (Some(min), Some(max)) => write!(f, "{min} to {max}"),
            (Some(min), None) => write!(f, "{min} or more"),
            (None, Some(max)) => write!(f, "{max} or fewer"),
            (None, None) => write!(f, "any number"),
        }
    }
}

#[derive(Deserialize)]
#[serde(untagged, expecting = "a count, or a map of `min` and `max`")]
enum BoundFile {
    Exactly(u64),
    Between(MinMax),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MinMax {
    min: Option<u64>,
    max: Option<u64>,
}

impl TryFrom<BoundFile> for Bound {
    type Error = String;

    fn try_from(file: BoundFile) -> Result<Self, String> {
        match file {
            BoundFile::Exactly(count) => Ok(Self::exactly(count)),
            BoundFile::Between(MinMax {
                min: None,
                max: None,
            }) => Err("a count with neither `min` nor `max` holds of every number".to_string()),
            BoundFile::Between(MinMax { min, max }) => Ok(Self { min, max }),
        }
    }
}

/// The statuses of a send's answers.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(
    untagged,
    expecting = "one status for every answer, or a map of a status to a count"
)]
pub enum Statuses {
    /// Every answer carries this status.
    Every(u16),
    /// How many answers carry each status. A status the map leaves out is
    /// carried by none.
    Counted(BTreeMap<u16, Bound>),
}

/// What one header of an answer must be.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(
    untagged,
    expecting = "a header's value in quotes, or a map of `present`, `min` and `max`"
)]
pub enum HeaderRule {
    /// The header's value, as text.
    Is(String),
    /// A looser rule.
    Loose(LooseHeader),
}

/// A header that must be present or absent, or whose value is a number
/// inside a range.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LooseHeader {
    /// Whether the answer carries the header at all.
    pub present: Option<bool>,
    /// The least value, read as a number.
    pub min: Option<f64>,
    /// The greatest value, read as a number.
    pub max: Option<f64>,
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
}

impl Loaded {
    /// The cell's policy spec.
    pub fn spec(&self) -> PathBuf {
        self.dir.join(SPEC_FILE)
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
    Ok(Loaded {
        name,
        dir: dir.to_path_buf(),
        cell,
        spec_text,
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

    /// The cell held against itself: every name it uses is one it defines.
    pub fn check(&self) -> Result<()> {
        ensure!(!self.shows.trim().is_empty(), "`shows` says nothing");
        // The harness names that limit itself for such a cell, and the
        // gateway refuses a command line that holds the word twice.
        let limit = |word: &String| word.starts_with(ATTEMPTS);
        ensure!(
            !(self.opens_to_gateway() && self.gateway.args.iter().any(limit)),
            "`gateway.args` names `{ATTEMPTS}`, which the harness sets for a cell with open requests to the gateway"
        );
        ensure!(
            self.workers.iter().any(|worker| !worker.later),
            "`workers` names no worker the gateway starts with"
        );
        let mut workers = BTreeSet::new();
        for worker in &self.workers {
            let name = worker.name.as_str();
            ensure!(
                is_plain_name(name),
                "the worker name `{name}` is not small letters, digits and dashes"
            );
            ensure!(
                name != REQUEST_NUMBER,
                "the worker name `{REQUEST_NUMBER}` is the placeholder of a request's number"
            );
            ensure!(workers.insert(name), "two workers are named `{name}`");
            // The worker's address, ports and listeners are the harness's:
            // every flag that moves or opens one ends in one of these.
            let listener = |word: &&String| {
                word.starts_with("--")
                    && (*word == "--host" || word.ends_with("-port") || word.ends_with("-count"))
            };
            if let Some(word) = worker.args.iter().find(listener) {
                bail!("the worker `{name}` names in its `args` `{word}`: its address, ports and listeners are the harness's");
            }
        }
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
        // The sends whose answers are read, and the ones that stay open.
        let mut read = BTreeSet::new();
        let mut open = BTreeSet::new();
        let mut at_once = BTreeSet::new();
        // The first held send: its requests may reach a worker at any step
        // after it.
        let mut held_at = None;
        for (index, step) in self.script.iter().enumerate() {
            let at = || format!("step {} of the script", index + 1);
            match step {
                Step::Send(send) => {
                    send.check(&known, &filled).with_context(at)?;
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
                        !read.contains(name) && !open.contains(name),
                        "{}: two sends are named `{name}`",
                        at()
                    );
                    if send.open {
                        open.insert(name);
                    } else {
                        read.insert(name);
                    }
                    if send.at_once {
                        at_once.insert(name);
                    }
                    // Nothing else waits for held requests: without such a
                    // step they could still be on their way.
                    let next = self.script.get(index + 1);
                    let waited = matches!(next, Some(Step::Until(until))
                        if matches!(until.condition, Condition::Metric(_)));
                    ensure!(
                        !send.held || waited,
                        "{}: the send `{name}` is held, and the next step is no `until` of a \
                         metric that waits for its requests",
                        at()
                    );
                }
                Step::Until(until) => match &until.condition {
                    Condition::GatewayReads(reads) => reads.check(&known).with_context(at)?,
                    Condition::Metric(metric) => metric.check(&filled).with_context(at)?,
                },
                Step::StateLoad(state) => state.check(&known).with_context(at)?,
                Step::Wait(_) => {}
            }
        }
        ensure!(!self.expect.is_empty(), "`expect` expects nothing");
        // The read sends that no entry reads. An open request is read by
        // the script itself: it stands open, or the cell fails.
        let mut unread = read.clone();
        for (index, expectation) in self.expect.iter().enumerate() {
            let at = || format!("entry {} of the expected answers", index + 1);
            match expectation {
                Expectation::Answers(answers) => {
                    let of = answers.of.as_str();
                    ensure!(
                        !open.contains(of),
                        "{}: the send `{of}` stays open, and no answer of it is read",
                        at()
                    );
                    ensure!(read.contains(of), "{}: no send is named `{of}`", at());
                    ensure!(
                        !(answers.in_turn && at_once.contains(of)),
                        "{}: the send `{of}` goes at once, so its answers are in no order \
                         for `in_turn`",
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
                    }
                }
                Expectation::Received(counts) => {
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
                    metric.check(&filled).with_context(at)?;
                    let name = metric.name.as_str();
                    if let Some(held) = held_at.filter(|_| !COUNTED_AT_DECISION.contains(&name)) {
                        bail!(
                            "{}: `{name}` can move when a held request of step {held} is placed, \
                             after the script's end: read it in an `until`",
                            at()
                        );
                    }
                }
            }
        }
        // A send that no entry reads would pass whatever its answers are.
        if let Some(name) = unread.first() {
            bail!("no entry of the expected answers reads the send `{name}`");
        }
        Ok(())
    }
}

impl SendStep {
    /// The send held against the cell's names.
    fn check(
        &self,
        known: &impl Fn(&str) -> Result<()>,
        filled: &impl Fn(&str, bool) -> Result<()>,
    ) -> Result<()> {
        ensure!(self.count >= 1, "a send of no request");
        if let Some(worker) = &self.to {
            known(worker)?;
        }
        // Only the gateway holds a request, and only one that stays open.
        ensure!(
            !self.held || (self.open && self.to.is_none()),
            "a send `held` is open and goes to the gateway"
        );
        ensure!(
            self.body.is_none() || self.prompt_tokens.is_none(),
            "a send states `body` or `prompt_tokens`, not both"
        );
        ensure!(
            self.prompt_tokens != Some(0),
            "a prompt of no token is no prompt"
        );
        if let Some(path) = &self.path {
            // What follows the address is the route alone: a text that
            // begins otherwise could name another host or port.
            ensure!(
                path.starts_with('/'),
                "the path `{path}` does not begin with `/`"
            );
        }
        for (name, value) in &self.headers {
            // A request with a header that is none would never leave. What
            // fills a placeholder is an address or a number, so the text
            // as written tells. The refusal names the header and leaves
            // its value out: a value may be a credential.
            ensure!(
                HeaderName::from_bytes(name.as_bytes()).is_ok(),
                "`{name}` is no name a header can carry"
            );
            ensure!(
                HeaderValue::from_bytes(value.as_bytes()).is_ok(),
                "the value of the header `{name}` is none a request can carry"
            );
            filled(value, true)?;
        }
        if let Some(body) = &self.body {
            each_text(body, &mut |text| filled(text, true))?;
        }
        Ok(())
    }
}

impl LoadRead {
    /// The condition held against the cell's names.
    fn check(&self, known: &impl Fn(&str) -> Result<()>) -> Result<()> {
        known(&self.worker)?;
        ensure!(
            self.running.is_some() || self.waiting.is_some(),
            "`gateway_reads` has neither `running` nor `waiting`"
        );
        Ok(())
    }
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

/// Small letters, digits and dashes, and at least one of them.
fn is_plain_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

#[cfg(test)]
#[path = "../tests/unit/cell/tests.rs"]
mod tests;
