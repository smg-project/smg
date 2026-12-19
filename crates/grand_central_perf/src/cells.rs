//! Each cell at a pool size has two plain runs for allocations, time and memory.
//! When counting instructions, two separate runs use `perf stat` or Valgrind.
//! See [`lengths_of`] for the lengths of each pair and [`per_decision`] for the metrics.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Mutex,
    },
    thread,
};

use anyhow::{anyhow, bail, Context, Result};
use gateway_perf::{
    cells::{Results, SideResults},
    gate::Gates,
    hms, loadavg,
    paths::interleaved_order,
    report::thousands,
    round3,
};
use serde::{Deserialize, Serialize};

use crate::{
    bars::{Bar, Bars},
    programs::{lock, Side},
    report::{self, FailingMetrics},
    run::{self, Counter, Memory, Ran},
    scaling::{Growth, Scaling, SIZES as SCALING_SIZES},
    table::{distinct, Cell, Plan, Table},
};

#[derive(Clone, Debug)]
pub struct Settings {
    pub out: PathBuf,
    pub base: Side,
    pub head: Side,
    /// An empty list selects the pull-request set. See [`Table::plan`] for controls.
    pub cells: Vec<String>,
    /// Defaults to the head table's pool sizes.
    pub sizes: Vec<u32>,
    /// Interleaved repeats per side.
    pub repeats: usize,
    pub counters: Option<Counter>,
    /// The reason for the counter choice, in one sentence.
    pub counters_note: String,
    /// Replaces the table's plain run lengths. See [`lengths_of`] for cell overrides.
    pub counts: Option<[u64; 2]>,
    /// Replaces the plain lengths for counted runs, with the same cell overrides.
    pub counted_counts: Option<[u64; 2]>,
    /// When counting instructions, count the first N repeats per side. Unset means all.
    pub counted_repeats: Option<usize>,
    /// Re-count failing instruction or growth cells in the next repeat to confirm.
    pub confirm_counted: bool,
    /// Concurrent counts alongside plain runs. If unset, run counts alone in each cell's turn.
    pub counted_jobs: Option<usize>,
    /// CPU list for pinning all runs, if set.
    pub cores: Option<String>,
    pub failing: FailingMetrics,
}

impl Settings {
    fn side(&self, name: &str) -> &Side {
        if name == "base" {
            &self.base
        } else {
            &self.head
        }
    }

    /// Record both commit labels so reports need no access to the build folders.
    pub fn setup_text(&self) -> String {
        let counted = self
            .counters
            .map_or("instructions not counted", Counter::text);
        let mut counted = counted.to_string();
        if let (Some(_), Some([short, long])) = (self.counters, self.counted_counts) {
            counted.push_str(&format!(" by run lengths {short} and {long}"));
        }
        match (self.counters, self.counted_repeats) {
            (Some(_), Some(1)) => counted.push_str(" in the first repeat a side"),
            (Some(_), Some(repeats)) => {
                counted.push_str(&format!(" in the first {repeats} repeats a side"));
            }
            _ => {}
        }
        if self.counters.is_some() && self.confirm_counted {
            counted.push_str(" (a failing cell confirmed by a second)");
        }
        let pinned = self
            .cores
            .as_ref()
            .map_or_else(String::new, |cores| format!(", pinned to cpus {cores}"));
        format!(
            "base {}, head {}, one process a run, two run lengths a cell, {counted}{pinned}, {r}+{r} interleaved repeats",
            self.base.commit_text(),
            self.head.commit_text(),
            r = self.repeats
        )
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Counted {
    /// The two run lengths, the shorter first.
    pub counts: [u64; 2],
    /// The allocation calls of one decision, as each plain run's line says them.
    pub allocations: Option<[f64; 2]>,
    /// The nanoseconds of one decision, as the long run's line says them.
    pub nanos: Option<f64>,
    /// Each plain run's memory.
    pub memory: [Memory; 2],
    pub instructions: Option<Executed>,
}

/// The counted runs of a cell at one pool size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Executed {
    pub counter: Counter,
    /// Their two run lengths, the shorter first.
    pub counts: [u64; 2],
    pub instructions: [f64; 2],
}

/// Six decimals preserve the printed precision for gates and control differences.
/// Adding zero normalizes negative zero.
fn kept(value: f64) -> f64 {
    (value * 1e6).round() / 1e6 + 0.0
}

/// Divide the change in totals by the extra decisions in each pair. Shared setup and
/// untimed first decisions cancel for instructions and allocation calls. Scale the change
/// in peak anonymous memory to 10,000 decisions. Omit each difference unless the second
/// run of its pair is longer. Time and absolute memory come from the long plain run.
pub fn per_decision(counted: &Counted) -> BTreeMap<String, f64> {
    let mut values = BTreeMap::new();
    let [short, long] = counted.counts;
    let more = long.checked_sub(short).filter(|more| *more > 0);
    let more = more.map(|more| more as f64);
    if let Some(executed) = counted.instructions {
        let [short, long] = executed.counts;
        let [first, second] = executed.instructions;
        if long > short {
            // Keep full f64 precision so growth ratios across custom run lengths do not drift past ULP bounds.
            let rate = (second - first) / (long - short) as f64 + 0.0;
            values.insert(executed.counter.metric().to_string(), rate);
        }
    }
    let mut put = |metric: &str, value: f64| {
        values.insert(metric.to_string(), kept(value));
    };
    if let (Some(more), Some([first, second])) = (more, counted.allocations) {
        // Four decimal places leave reconstructed totals uncertain by a few calls.
        // Keep only thousandths of a call per decision.
        let calls = second * long as f64 - first * short as f64;
        put("allocation_calls_per_decision", round3(calls / more));
    }
    if let Some(nanos) = counted.nanos {
        put("ns_per_decision", nanos);
    }
    let [before, after] = counted.memory;
    if after.samples > 0 {
        put("rss_anon_peak_mb", after.anon_kb as f64 / 1024.0);
        put("rss_file_mb", after.file_kb as f64 / 1024.0);
        put("hwm_mb", after.hwm_kb as f64 / 1024.0);
        if let Some(more) = more.filter(|_| before.samples > 0) {
            let grown = after.anon_kb as f64 - before.anon_kb as f64;
            put("rss_anon_kb_per_10k_decisions", grown * 10_000.0 / more);
        }
    }
    values
}

pub const ADDED: [(&str, &str); 4] = [
    (
        "user_instructions_per_decision",
        "user_instructions_added_per_decision",
    ),
    (
        "valgrind_instructions_per_decision",
        "valgrind_instructions_added_per_decision",
    ),
    (
        "allocation_calls_per_decision",
        "allocation_calls_added_per_decision",
    ),
    ("ns_per_decision", "ns_added_per_decision"),
];

/// Subtract the control for each metric in [`ADDED`] present in both maps.
pub fn added(
    own: &BTreeMap<String, f64>,
    control: &BTreeMap<String, f64>,
) -> BTreeMap<String, f64> {
    let mut values = BTreeMap::new();
    for (metric, name) in ADDED {
        if let (Some(part), Some(beside)) = (own.get(metric), control.get(metric)) {
            values.insert(name.to_string(), kept(part - beside));
        }
    }
    values
}

/// The record of one cell at one pool size on one side (`cells.json`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct CellRecord {
    pub side: String,
    pub cell: String,
    pub workers: u32,
    pub repeat: usize,
    /// The program the side's table runs the cell by: its package, bench and features.
    pub program: String,
    /// The line of the long run.
    pub line: Vec<String>,
    /// Plain run lengths, short first.
    pub counts: Vec<u64>,
    /// The instructions of the two counted runs.
    pub instructions: Vec<f64>,
    pub counted_counts: Vec<u64>,
    /// The words of each plain run's result line.
    pub words: Vec<BTreeMap<String, String>>,
    /// Each plain run's memory.
    pub memory: Vec<Memory>,
    /// The cell's processes, start to end, together.
    pub seconds: f64,
    pub loadavg_0: f64,
    pub loadavg_1: f64,
    pub values: BTreeMap<String, f64>,
    pub warnings: Vec<String>,
}

fn said(ran: &Ran, counted: &str, count: u64) -> Result<()> {
    let word = ran.words.get(counted);
    if word.and_then(|made| made.parse::<u64>().ok()) != Some(count) {
        bail!(
            "the run says `{counted}={}`, asked {count}",
            word.map_or("", String::as_str)
        );
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lengths {
    pub plain: [u64; 2],
    pub counted: [u64; 2],
}

/// Use the head's lengths on both sides to compare long-run memory, or the base's for
/// base-only cells. The cell's own lengths override both run settings.
pub fn lengths_of(table: &Table, cell: &Cell, settings: &Settings) -> Lengths {
    let plain = table.counts_of(cell, settings.counts);
    let counted = cell.counts.or(settings.counted_counts).unwrap_or(plain);
    Lengths { plain, counted }
}

fn word(name: Option<&String>, ran: &Ran) -> Result<Option<f64>> {
    name.map(|name| ran.number(name)).transpose()
}

fn run_cell(
    settings: &Settings,
    side: &Side,
    cell: &Cell,
    lengths: Lengths,
    workers: u32,
    record: &mut CellRecord,
    name: &str,
) -> Result<Option<Count>> {
    let program = &side.table.programs[&cell.program];
    record.program = program.text();
    let exe = side.program(&cell.program);
    let scratch = settings.out.join("work");
    let cores = settings.cores.as_deref();
    let counts = lengths.plain;
    let mut plain = Vec::new();
    for count in counts {
        let line = cell.line(workers, count);
        let ran = run::plain(&exe, &line, cores, &scratch)?;
        said(&ran, &program.counted, count)?;
        record.line = line;
        record.words.push(ran.words.clone());
        record.memory.push(ran.memory);
        record.seconds += ran.seconds;
        plain.push(ran);
    }
    let counting = settings
        .counted_repeats
        .is_none_or(|first| record.repeat <= first);
    let count = settings.counters.filter(|_| counting).map(|counter| Count {
        name: name.to_string(),
        counter,
        exe: exe.clone(),
        lines: lengths.counted.map(|length| cell.line(workers, length)),
        lengths: lengths.counted,
        counted: program.counted.clone(),
    });
    let allocations = program.allocations.as_ref();
    let allocations = match (word(allocations, &plain[0])?, word(allocations, &plain[1])?) {
        (Some(first), Some(second)) => Some([first, second]),
        _ => None,
    };
    record.counts = counts.to_vec();
    record.values = per_decision(&Counted {
        counts,
        allocations,
        nanos: word(program.nanos.as_ref(), &plain[1])?,
        memory: [plain[0].memory, plain[1].memory],
        instructions: None,
    });
    if plain[1].memory.samples == 0 {
        record
            .warnings
            .push("the long run ended before its memory was read".to_string());
    }
    Ok(count)
}

/// Two successive counted runs for one cell and pool size share a scratch folder.
#[derive(Clone, Debug)]
pub struct Count {
    /// The record's name, `side/cell/workers/rrepeat`.
    name: String,
    counter: Counter,
    exe: PathBuf,
    lines: [Vec<String>; 2],
    lengths: [u64; 2],
    /// The word of the program's result line that says its length.
    counted: String,
}

impl Count {
    fn run(&self, cores: Option<&str>, scratch: &Path) -> Result<(Executed, f64)> {
        self.run_by(|line| run::counted(self.counter, &self.exe, line, cores, scratch))
    }

    /// The two counted runs, each line run by `count`. An error names the cell, wherever they ran.
    fn run_by(
        &self,
        mut count: impl FnMut(&[String]) -> Result<(f64, Ran)>,
    ) -> Result<(Executed, f64)> {
        let cell = || format!("cell {}", self.name);
        let mut instructions = [0.0; 2];
        let mut seconds = 0.0;
        for ((slot, line), length) in instructions.iter_mut().zip(&self.lines).zip(self.lengths) {
            let (counted, ran) = count(line).with_context(cell)?;
            said(&ran, &self.counted, length).with_context(cell)?;
            seconds += ran.seconds;
            *slot = counted;
        }
        let executed = Executed {
            counter: self.counter,
            counts: self.lengths,
            instructions,
        };
        Ok((executed, seconds))
    }
}

impl CellRecord {
    fn take(&mut self, executed: Executed, seconds: f64) {
        self.instructions = executed.instructions.to_vec();
        self.counted_counts = executed.counts.to_vec();
        self.seconds += seconds;
        let only = Counted {
            instructions: Some(executed),
            ..Counted::default()
        };
        let figure = per_decision(&only);
        if figure.values().any(|executed| *executed <= 0.0) {
            self.warnings
                .push("the long run executed no more than the short one".to_string());
        }
        self.values.extend(figure);
    }
}

/// With `counted_jobs` set, any returned [`Count`] is still pending.
pub fn measure(
    settings: &Settings,
    side: &Side,
    cell: &Cell,
    lengths: Lengths,
    workers: u32,
    repeat: usize,
) -> Result<(CellRecord, Option<Count>)> {
    let cores = settings.cores.as_deref();
    measure_with(settings, side, cell, lengths, workers, repeat, &|c, dir| {
        c.run(cores, dir)
    })
}

fn measure_with(
    settings: &Settings,
    side: &Side,
    cell: &Cell,
    lengths: Lengths,
    workers: u32,
    repeat: usize,
    counting: &(impl Fn(&Count, &Path) -> Result<(Executed, f64)> + Sync),
) -> Result<(CellRecord, Option<Count>)> {
    let mut record = CellRecord {
        side: side.name.to_string(),
        cell: cell.name.clone(),
        workers,
        repeat,
        loadavg_0: loadavg(),
        ..CellRecord::default()
    };
    let name = format!("{}/{}/{workers}/r{repeat}", side.name, cell.name);
    let mut count = run_cell(settings, side, cell, lengths, workers, &mut record, &name)
        .with_context(|| format!("cell {name}"))?;
    if settings.counted_jobs.is_none() {
        if let Some(count) = count.take() {
            let scratch = settings.out.join("work");
            let (executed, seconds) = counting(&count, &scratch)?;
            record.take(executed, seconds);
        }
    }
    record.loadavg_1 = loadavg();
    let figures: Vec<String> = [
        "user_instructions",
        "valgrind_instructions",
        "allocation_calls",
        "ns",
    ]
    .iter()
    .filter_map(|metric| {
        let value = record.values.get(&format!("{metric}_per_decision"))?;
        Some(format!("{metric} {}", thousands(*value, 2, false)))
    })
    .collect();
    let anon = record.values.get("rss_anon_peak_mb").copied();
    println!(
        "[{}] {name}: {} a decision, anonymous {} MB",
        hms(),
        figures.join(", "),
        anon.map_or_else(|| "-".to_string(), |anon| format!("{anon:.2}"))
    );
    for warning in &record.warnings {
        println!("    WARNING: {warning}");
    }
    Ok((record, count))
}

/// A record's index, the count of its counted runs and their seconds.
type Taken = (usize, Executed, f64);

struct Owed<'a> {
    send: mpsc::Sender<(usize, Count)>,
    failed: &'a AtomicBool,
}

impl Owed<'_> {
    fn going(&self) -> Result<()> {
        if self.failed.load(Ordering::Acquire) {
            bail!("a counted run failed");
        }
        Ok(())
    }

    fn send(&self, index: usize, count: Count) -> Result<()> {
        self.going()?;
        self.send
            .send((index, count))
            .map_err(|_| anyhow!("no counting thread is left"))
    }
}

/// Counts can run alongside plain runs because machine load affects timing but not counts.
/// Each count has its own folder and returns its record index. On failure the other side
/// stops at its next cell. A counted run's error takes precedence over a plain run's.
fn count_beside<T>(
    jobs: usize,
    scratch: &Path,
    count: impl Fn(&Count, &Path) -> Result<(Executed, f64)> + Sync,
    plain: impl FnOnce(&Owed) -> Result<T>,
) -> Result<(T, Vec<Taken>)> {
    let (send, receive) = mpsc::channel::<(usize, Count)>();
    let receive = Mutex::new(receive);
    let failed = AtomicBool::new(false);
    thread::scope(|scope| {
        let workers: Vec<_> = (0..jobs.max(1))
            .map(|_| {
                scope.spawn(|| -> Result<Vec<Taken>> {
                    let mut done = Vec::new();
                    loop {
                        let next = receive
                            .lock()
                            .map_err(|_| anyhow!("a counting thread panicked"))?
                            .recv();
                        let Ok((index, owed)) = next else {
                            return Ok(done);
                        };
                        if failed.load(Ordering::Acquire) {
                            return Ok(done);
                        }
                        let folder = scratch.join(format!("counted-{index}"));
                        match count(&owed, &folder) {
                            Ok((executed, seconds)) => done.push((index, executed, seconds)),
                            Err(err) => {
                                failed.store(true, Ordering::Release);
                                return Err(err);
                            }
                        }
                    }
                })
            })
            .collect();
        let owed = Owed {
            send,
            failed: &failed,
        };
        let made = plain(&owed);
        if made.is_err() {
            failed.store(true, Ordering::Release);
        }
        drop(owed);
        let mut counted = Vec::new();
        for worker in workers {
            let done = worker
                .join()
                .map_err(|_| anyhow!("a counting thread panicked"))?;
            counted.extend(done?);
        }
        Ok((made?, counted))
    })
}

/// Instruction bars require counts in every head repeat for cells the head runs.
fn bar_counted_short<'a>(
    bars: &'a Bars,
    ran: &[&str],
    counted_repeats: Option<usize>,
    repeats: usize,
) -> Option<&'a Bar> {
    counted_repeats.filter(|first| *first < repeats)?;
    let judged =
        |bar: &&Bar| bar.metric.contains("_instructions_") && ran.contains(&bar.cell.as_str());
    bars.bars.iter().find(judged)
}

/// Compare each cell with the control scheduled for its side, pool and repeat.
fn beside(records: &mut [CellRecord], plan: &Plan<'_>) {
    let found: Vec<Option<BTreeMap<String, f64>>> = records
        .iter()
        .map(|record| {
            let control = plan.control(&record.cell, record.side == "base")?;
            let other = records.iter().find(|other| {
                other.cell == control
                    && other.side == record.side
                    && other.workers == record.workers
                    && other.repeat == record.repeat
            })?;
            Some(added(&record.values, &other.values))
        })
        .collect();
    for (record, more) in records.iter_mut().zip(found) {
        record.values.extend(more.unwrap_or_default());
    }
}

/// One map of `<cell>/<workers>/<metric>` to value per side and repeat.
pub fn results_of(settings: &Settings, records: &[CellRecord]) -> Results {
    let side = |name: &str| {
        let mut runs: BTreeMap<usize, BTreeMap<String, f64>> = BTreeMap::new();
        for record in records.iter().filter(|record| record.side == name) {
            let run = runs.entry(record.repeat).or_default();
            for (metric, value) in &record.values {
                run.insert(
                    format!("{}/{}/{metric}", record.cell, record.workers),
                    *value,
                );
            }
        }
        SideResults {
            binary: settings.side(name).text(),
            runs: runs.into_values().collect(),
            seconds: Vec::new(),
        }
    };
    Results {
        base: side("base"),
        bench_args: Vec::new(),
        filter: None,
        note: settings.setup_text(),
        order: interleaved_order(settings.repeats)
            .into_iter()
            .map(|(repeat, side)| format!("{side}-{repeat}"))
            .collect(),
        pr: side("pr"),
        repeats: settings.repeats,
        unit: Some(String::new()),
    }
}

pub const CELLS_FILE: &str = "cells.json";

/// The file of a run's results, in the gateway perf crate's shape.
pub const RESULTS_FILE: &str = "results.json";

pub const RESULT_LINES_FILE: &str = "results.txt";

pub const LOCK_FILE: &str = "run.lock";

/// List cells in run order whose command or program differs across sides at the same
/// pool size. Their results can reflect that difference as well as code changes.
pub fn differing(records: &[CellRecord]) -> Vec<String> {
    let mut found: Vec<String> = Vec::new();
    for record in records.iter().filter(|record| record.side == "pr") {
        let twin = |base: &&CellRecord| {
            base.side == "base" && base.cell == record.cell && base.workers == record.workers
        };
        let turned = |base: &CellRecord| base.line != record.line || base.program != record.program;
        if records.iter().find(twin).is_some_and(turned) && !found.contains(&record.cell) {
            found.push(record.cell.clone());
        }
    }
    found
}

/// Reports use head cells in run order followed by base-only cells.
pub fn order_of(records: &[CellRecord]) -> Vec<&str> {
    let mut order: Vec<&str> = Vec::new();
    let head = records.iter().filter(|record| record.side == "pr");
    let rest = records.iter().filter(|record| record.side != "pr");
    for record in head.chain(rest) {
        if !order.contains(&record.cell.as_str()) {
            order.push(&record.cell);
        }
    }
    order
}

/// How many records carry a warning: a run of them fails, and so does their report.
pub fn warnings(records: &[CellRecord]) -> usize {
    let warned = |record: &&CellRecord| !record.warnings.is_empty();
    records.iter().filter(warned).count()
}

/// Return the pages and number of records with warnings. With the same gates, bars,
/// growth bounds and failing metrics, `run` and `report` must produce the same text and
/// exit code.
pub fn pages_of(
    results: &Results,
    records: &[CellRecord],
    gates: Option<&Path>,
    bars: Option<&Path>,
    growth: Option<&Path>,
    failing: &FailingMetrics,
) -> Result<(report::Pages, usize)> {
    let (order, turned) = (order_of(records), differing(records));
    let pages = report::pages(results, &order, &turned, gates, bars, growth, failing)?;
    Ok((pages, warnings(records)))
}

fn pages_of_loaded(
    results: &Results,
    records: &[CellRecord],
    gates: &Gates,
    bars: &Bars,
    growth: &Growth,
    failing: &FailingMetrics,
) -> Result<(report::Pages, usize)> {
    let (order, turned) = (order_of(records), differing(records));
    let pages = report::pages_with(results, &order, &turned, gates, bars, growth, failing)?;
    Ok((pages, warnings(records)))
}

/// [`pages_of`] the finished run in the folder `out`, by its two files.
pub fn finished(
    out: &Path,
    gates: Option<&Path>,
    bars: Option<&Path>,
    growth: Option<&Path>,
    failing: &FailingMetrics,
) -> Result<(report::Pages, usize)> {
    let read = |name: &str| {
        let path = out.join(name);
        fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))
    };
    let results: Results = serde_json::from_str(&read(RESULTS_FILE)?)
        .with_context(|| format!("{RESULTS_FILE} of {}", out.display()))?;
    let records: Vec<CellRecord> = serde_json::from_str(&read(CELLS_FILE)?)
        .with_context(|| format!("{CELLS_FILE} of {}", out.display()))?;
    pages_of(&results, &records, gates, bars, growth, failing)
}

fn confirm_targets(
    results: &Results,
    gates: &Gates,
    growth: &Growth,
    failing: &FailingMetrics,
    plan: &Plan<'_>,
) -> Result<BTreeSet<(String, String, u32)>> {
    let mut targets = BTreeSet::new();
    for row in report::compare_paired(results, gates)? {
        if !failing.fails_the_run(&row) || row.verdict != "regression" {
            continue;
        }
        let Some((cell, workers, metric)) = report::parts(&row.bench_id) else {
            continue;
        };
        if !metric.contains("_instructions_") {
            continue;
        }
        for side in ["base", "pr"] {
            targets.insert((side.to_string(), cell.to_string(), workers));
            if metric.ends_with("_added_per_decision") {
                if let Some(control) = plan.control(cell, side == "base") {
                    targets.insert((side.to_string(), control.to_string(), workers));
                }
            }
        }
    }
    for row in Scaling::of(results).judge(growth) {
        if row.fails() {
            for workers in SCALING_SIZES {
                targets.insert(("pr".to_string(), row.cell.clone(), workers));
            }
        }
    }
    Ok(targets)
}

fn pending_confirms(
    settings: &Settings,
    records: &[CellRecord],
    targets: &BTreeSet<(String, String, u32)>,
    counter: Counter,
    repeat: usize,
) -> Vec<(usize, Count)> {
    let head = &settings.head.table;
    let mut pending = Vec::new();
    for (index, record) in records.iter().enumerate() {
        if record.repeat != repeat {
            continue;
        }
        if !targets.contains(&(record.side.clone(), record.cell.clone(), record.workers)) {
            continue;
        }
        let side = settings.side(&record.side);
        let Some(own) = side.table.cell(&record.cell) else {
            continue;
        };
        let (table, deciding) = head
            .cell(&record.cell)
            .map_or((&settings.base.table, own), |cell| (head, cell));
        let lengths = lengths_of(table, deciding, settings).counted;
        let program = &side.table.programs[&own.program];
        let name = format!(
            "{}/{}/{}/r{repeat}",
            record.side, record.cell, record.workers
        );
        pending.push((
            index,
            Count {
                name,
                counter,
                exe: side.program(&own.program),
                lines: lengths.map(|length| own.line(record.workers, length)),
                lengths,
                counted: program.counted.clone(),
            },
        ));
    }
    pending
}

const CONFIRM_PENDING: &str = "confirmation count did not finish";

fn write_json_atomic<T: Serialize + ?Sized>(path: &Path, value: &T) -> Result<()> {
    let text = serde_json::to_string_pretty(value)? + "\n";
    let tmp = path.with_extension("json.tmp");
    if let Err(err) = fs::write(&tmp, text) {
        let _ = fs::remove_file(&tmp);
        return Err(err).with_context(|| format!("writing {}", tmp.display()));
    }
    if let Err(err) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(err).with_context(|| format!("replacing {}", path.display()));
    }
    Ok(())
}

fn write_initial_raw(out: &Path, records: &[CellRecord], results: &Results) -> Result<()> {
    // Publish cells before results so a failed cells write never marks the folder finished.
    write_json_atomic(&out.join(CELLS_FILE), records)?;
    write_json_atomic(&out.join(RESULTS_FILE), results)?;
    Ok(())
}

fn write_confirmed_raw(out: &Path, records: &[CellRecord], results: &Results) -> Result<()> {
    // Publish results before cells so a failed write never clears pending warnings over stale results.
    write_json_atomic(&out.join(RESULTS_FILE), results)?;
    write_json_atomic(&out.join(CELLS_FILE), records)?;
    Ok(())
}

/// Run the interleaved cells and write the results. See the [crate docs](crate) for exit codes.
pub fn run_cells(
    settings: &Settings,
    gates: Option<&Path>,
    bars: Option<&Path>,
    growth: Option<&Path>,
) -> Result<i32> {
    let read_gates = report::gates_of(gates)?;
    let read_bars = bars.map_or_else(Bars::builtin, Bars::load)?;
    let read_growth = growth.map_or_else(Growth::builtin, Growth::load)?;
    run_cells_loaded(settings, &read_gates, &read_bars, &read_growth)
}

/// Run the interleaved cells using gates, bars and growth bounds loaded once up front.
pub fn run_cells_loaded(
    settings: &Settings,
    gates: &Gates,
    bars: &Bars,
    growth: &Growth,
) -> Result<i32> {
    let cores = settings.cores.as_deref();
    let counting = |count: &Count, folder: &Path| count.run(cores, folder);
    run_cells_with(settings, gates, bars, growth, &counting)
}

fn run_cells_with(
    settings: &Settings,
    gates: &Gates,
    bars: &Bars,
    growth: &Growth,
    counting: &(impl Fn(&Count, &Path) -> Result<(Executed, f64)> + Sync),
) -> Result<i32> {
    let (base, head) = (&settings.base.table, &settings.head.table);
    let plan = head.plan(base, &settings.cells)?;
    let Plan { cells, gone, .. } = &plan;
    let sizes = if settings.sizes.is_empty() {
        head.sizes.clone()
    } else {
        settings.sizes.clone()
    };
    if !distinct(&sizes) {
        bail!("a pool size stands twice in {sizes:?}");
    }
    for cell in cells {
        if !settings.head.holds(&cell.program) {
            bail!(
                "the head's folder {} holds no program `{}` (cell {})",
                settings.head.dir.display(),
                cell.program,
                cell.name
            );
        }
        // A bench that refuses a size ends its cell mid-run, and the cells before it are lost.
        cell.runs_at(&sizes)?;
    }
    // Only a name absent from the base table makes a cell new. Treating a missing
    // base program as a new cell could let the comparison pass without running it.
    let named = cells.iter().filter_map(|cell| base.cell(&cell.name));
    for cell in named.chain(gone.iter().copied()) {
        if !settings.base.holds(&cell.program) {
            bail!(
                "the base's folder {} holds no program `{}` of its own table (cell {}; see `grand-central-perf base`)",
                settings.base.dir.display(),
                cell.program,
                cell.name
            );
        }
        cell.runs_at(&sizes)?;
    }
    if settings.confirm_counted
        && settings
            .counted_repeats
            .is_none_or(|first| first >= settings.repeats)
    {
        bail!(
            "--confirm-counted needs --counted-repeats fewer than the {} repeats",
            settings.repeats
        );
    }
    let ran: Vec<&str> = cells.iter().map(|cell| cell.name.as_str()).collect();
    let short = bar_counted_short(bars, &ran, settings.counted_repeats, settings.repeats);
    if let Some(bar) = short {
        bail!(
            "bar {}/{} reads every repeat, and --counted-repeats {} counts instructions in fewer than the {} repeats",
            bar.cell,
            bar.metric,
            settings.counted_repeats.unwrap_or_default(),
            settings.repeats
        );
    }
    fs::create_dir_all(&settings.out)
        .with_context(|| format!("creating {}", settings.out.display()))?;
    // Two runs can start the same second. Lock the folder from first check through last page.
    let _held = lock(
        &settings.out.join(LOCK_FILE),
        "another run writes this folder",
    )?;
    if settings.out.join(RESULTS_FILE).exists() {
        bail!(
            "{} holds a finished run: name another folder, or print it again by `report`",
            settings.out.display()
        );
    }
    println!(
        "out {}\nbase {}\nhead {}\ncounters: {}\n{} cells at {:?}, {}",
        settings.out.display(),
        settings.base.text(),
        settings.head.text(),
        settings.counters_note,
        cells.len(),
        sizes,
        settings.setup_text()
    );
    let mut records = Vec::new();
    let mut notes = BTreeSet::new();
    let jobs = settings.counted_jobs.unwrap_or(1);
    let scratch = settings.out.join("work");
    let ((), counted) = count_beside(jobs, &scratch, counting, |owed| {
        let mut take = |side: &Side, cell: &Cell, lengths: Lengths, repeat: usize| {
            for &workers in &sizes {
                owed.going()?;
                let (record, count) =
                    measure_with(settings, side, cell, lengths, workers, repeat, counting)?;
                if let Some(count) = count {
                    owed.send(records.len(), count)?;
                }
                records.push(record);
            }
            anyhow::Ok(())
        };
        for (repeat, name) in interleaved_order(settings.repeats) {
            let side = settings.side(name);
            for cell in cells {
                // Each side uses its own command with the lengths from `lengths_of`.
                let Some(own) = side.table.cell(&cell.name) else {
                    notes.insert(format!("{name} has no cell {}: it is new", cell.name));
                    continue;
                };
                take(side, own, lengths_of(head, cell, settings), repeat)?;
            }
            for cell in gone.iter().filter(|_| name == "base") {
                notes.insert(format!("only the base runs cell {}", cell.name));
                take(side, cell, lengths_of(base, cell, settings), repeat)?;
            }
        }
        Ok(())
    })?;
    for (index, executed, seconds) in counted {
        records[index].take(executed, seconds);
    }
    for note in &notes {
        println!("{note}");
    }
    beside(&mut records, &plan);
    let mut results = results_of(settings, &records);
    let out = &settings.out;
    let (mut pages, mut warned) =
        match pages_of_loaded(&results, &records, gates, bars, growth, &settings.failing) {
            Ok(pair) => pair,
            Err(err) => {
                // Preserve completed pass-1 measurements so `report` can retry with fixed options.
                write_initial_raw(out, &records, &results)?;
                return Err(err);
            }
        };
    let confirm = if settings.confirm_counted && pages.code == 1 && warned == 0 {
        if let (Some(counter), Some(first)) = (settings.counters, settings.counted_repeats) {
            let targets = match confirm_targets(&results, gates, growth, &settings.failing, &plan) {
                Ok(targets) => targets,
                Err(err) => {
                    write_initial_raw(out, &records, &results)?;
                    return Err(err);
                }
            };
            let pending = pending_confirms(settings, &records, &targets, counter, first + 1);
            if pending.is_empty() {
                None
            } else {
                Some((first + 1, pending))
            }
        } else {
            None
        }
    } else {
        None
    };
    if let Some((repeat, pending)) = confirm {
        // Record pending warnings in the initial snapshot so no warning-free regression lands on disk.
        for &(index, _) in &pending {
            records[index].warnings.push(CONFIRM_PENDING.to_string());
        }
        write_initial_raw(out, &records, &results)?;
        println!(
            "confirming {} counted runs at repeat {repeat}",
            pending.len()
        );
        let confirm_scratch = scratch.join("confirm");
        let ((), more) = count_beside(jobs, &confirm_scratch, counting, |owed| {
            for (index, count) in pending {
                owed.send(index, count)?;
            }
            Ok(())
        })?;
        for (index, executed, seconds) in more {
            records[index]
                .warnings
                .retain(|warning| warning != CONFIRM_PENDING);
            records[index].take(executed, seconds);
        }
        beside(&mut records, &plan);
        results = results_of(settings, &records);
        write_confirmed_raw(out, &records, &results)?;
        (pages, warned) =
            pages_of_loaded(&results, &records, gates, bars, growth, &settings.failing)?;
    } else {
        write_initial_raw(out, &records, &results)?;
    }
    fs::write(out.join("summary.md"), &pages.summary)?;
    fs::write(out.join("numbers.md"), &pages.numbers)?;
    fs::write(out.join("scaling.md"), &pages.scaling)?;
    fs::write(out.join("gate.md"), &pages.gate)?;
    fs::write(out.join("bars.md"), &pages.bars)?;
    fs::write(out.join("failures.md"), &pages.failures)?;
    fs::write(out.join(RESULT_LINES_FILE), &pages.results)?;
    println!("\n{}", pages.printed());
    println!(
        "results: {} ({CELLS_FILE}, {RESULTS_FILE}, {RESULT_LINES_FILE}, summary.md, numbers.md, scaling.md, gate.md, bars.md, failures.md)",
        out.display()
    );
    if warned > 0 {
        println!("{warned} cells carry a warning ({CELLS_FILE}): the run fails");
        return Ok(2);
    }
    Ok(pages.code)
}

#[cfg(test)]
#[path = "../tests/unit/cells/tests.rs"]
mod tests;
