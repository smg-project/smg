//! The matrix of a run: every cell at every pool size on each side, the sides
//! interleaved; the arithmetic that turns two run lengths into what one decision costs;
//! the run's files.
//!
//! A cell at one pool size is two plain runs of two lengths, whose lines say the
//! allocation calls and the time and whose memory is read from outside. Where
//! instructions are counted it is two counted runs more, of the same lengths, by `perf
//! stat` or under valgrind. What one
//! decision costs in instructions and in allocation calls is the difference of the two
//! runs over the difference of their lengths, so the setup and the untimed first
//! decisions, which both runs hold, are in neither. The time is the long run's own mean
//! over its timed decisions, and the memory is the long run's whole process.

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
    table::{distinct, Cell, Table},
};

/// What a run is asked.
#[derive(Clone, Debug)]
pub struct Settings {
    /// The run's folder.
    pub out: PathBuf,
    pub base: Side,
    pub head: Side,
    /// The cells asked by name: none asks for every cell.
    pub cells: Vec<String>,
    /// The pool sizes: none asks for the head's table's.
    pub sizes: Vec<u32>,
    /// Interleaved repeats a side.
    pub repeats: usize,
    /// What counts instructions, where they are counted.
    pub counters: Option<Counter>,
    /// Why, in a sentence.
    pub counters_note: String,
    /// Two run lengths in the place of the table's: a cell that states its own keeps
    /// them.
    pub counts: Option<[u64; 2]>,
    /// Two run lengths for the counted runs alone, in the place of the plain runs': a
    /// cell that states its own keeps them.
    pub counted_counts: Option<[u64; 2]>,
    /// The repeats a side whose instructions are counted, the first ones: none counts
    /// them in every repeat.
    pub counted_repeats: Option<usize>,
    /// How many counted runs run at a time, beside the plain runs: none runs each in its
    /// cell's turn, alone.
    pub counted_jobs: Option<usize>,
    /// The cpu list every run is pinned to.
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

    /// The run in a sentence, for a table's setup: the pages name the sides' commits, so
    /// nothing else reads a side's folder for them.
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

/// The runs of a cell at one pool size, as their numbers.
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
    /// The instructions of each.
    pub instructions: [f64; 2],
}

/// A figure as the files keep it: to six decimals, finer than any word a run prints, so
/// the gate and a difference beside a control read what the runs said. A zero stays a
/// plain zero.
fn kept(value: f64) -> f64 {
    (value * 1e6).round() / 1e6 + 0.0
}

/// What one decision of a cell costs, by metric. The instructions and the allocation
/// calls are differences of two runs over the difference of their lengths, and the
/// growth is the difference of the two runs' largest anonymous sets, for 10,000
/// decisions: none of the three stands where the second run is no longer than the
/// first. The memory is the long run's, and the time the long run's own word.
pub fn per_decision(counted: &Counted) -> BTreeMap<String, f64> {
    let mut values = BTreeMap::new();
    let mut put = |metric: &str, value: f64| {
        values.insert(metric.to_string(), kept(value));
    };
    let [short, long] = counted.counts;
    let more = long.checked_sub(short).filter(|more| *more > 0);
    let more = more.map(|more| more as f64);
    if let Some(executed) = counted.instructions {
        let [short, long] = executed.counts;
        let [first, second] = executed.instructions;
        if long > short {
            put(
                executed.counter.metric(),
                (second - first) / (long - short) as f64,
            );
        }
    }
    if let (Some(more), Some([first, second])) = (more, counted.allocations) {
        // Each run's word is a print of four decimals. The totals it gives back are
        // good to a few calls, and their difference over the lengths to a thousandth:
        // the figure keeps no more than that.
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

/// The metrics a cell is read beside its control by, and the name of each difference.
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

/// What a part adds to its control's decision: the cell's figure less the control's, for
/// each metric of [`ADDED`] that both have.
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
    /// The two run lengths.
    pub counts: Vec<u64>,
    /// The instructions of the two counted runs.
    pub instructions: Vec<f64>,
    /// Their two run lengths.
    pub counted_counts: Vec<u64>,
    /// The words of each plain run's result line.
    pub words: Vec<BTreeMap<String, String>>,
    /// Each plain run's memory.
    pub memory: Vec<Memory>,
    /// The cell's processes, start to end, together.
    pub seconds: f64,
    pub loadavg_0: f64,
    pub loadavg_1: f64,
    /// The cell's figures by metric.
    pub values: BTreeMap<String, f64>,
    pub warnings: Vec<String>,
}

/// A run made the decisions it was asked: its line's word `counted` says the length.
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

/// The two run lengths of a cell's plain runs and of its counted runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lengths {
    pub plain: [u64; 2],
    pub counted: [u64; 2],
}

/// The lengths both sides run a cell by, from the cell of the table that decides them:
/// the head's, or the base's for a cell the head dropped. A cell's own lengths stand
/// over the ones a run is asked.
pub fn lengths_of(table: &Table, cell: &Cell, settings: &Settings) -> Lengths {
    let plain = table.counts_of(cell, settings.counts);
    let counted = cell.counts.or(settings.counted_counts).unwrap_or(plain);
    Lengths { plain, counted }
}

/// A word of a program's result line as a number, where the program has the word.
fn word(name: Option<&String>, ran: &Ran) -> Result<Option<f64>> {
    name.map(|name| ran.number(name)).transpose()
}

/// The plain runs of a cell at one pool size and the figures they give, and the counted
/// runs it owes, unrun.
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

/// The counted runs a cell at one pool size owes, by the counted lengths. Their counts do
/// not follow the machine's load, so they may run beside other runs (`count_beside`).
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
    /// The two counted runs, one after the other, each in `scratch`.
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
    /// The counted runs' figure, joined to the plain runs'.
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

/// One cell at one pool size on one side, by its [`Lengths`]: its processes run, its
/// figures taken. Where counted runs run beside (`counted_jobs`), they are given back
/// unrun.
pub fn measure(
    settings: &Settings,
    side: &Side,
    cell: &Cell,
    lengths: Lengths,
    workers: u32,
    repeat: usize,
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
            let (executed, seconds) = count.run(settings.cores.as_deref(), &scratch)?;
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

/// Where the plain runs hand a record's counted runs to the counting threads. Once a
/// counted run failed, it refuses the plain runs' next cell.
struct Owed<'a> {
    send: mpsc::Sender<(usize, Count)>,
    failed: &'a AtomicBool,
}

impl Owed<'_> {
    /// An error once a counted run failed: the plain runs stop by it.
    fn going(&self) -> Result<()> {
        if self.failed.load(Ordering::Acquire) {
            bail!("a counted run failed");
        }
        Ok(())
    }

    /// Hands the counted runs of the record at `index` over.
    fn send(&self, index: usize, count: Count) -> Result<()> {
        self.going()?;
        self.send
            .send((index, count))
            .map_err(|_| anyhow!("no counting thread is left"))
    }
}

/// Runs each count by `count` on `jobs` threads, in a folder of its own under `scratch`,
/// while `plain` runs on this one, and joins each count to its record by its index. The
/// plain runs' times then share the machine; no count follows its load. A failure on
/// either side stops the other at its next cell, and a counted run's error is the one
/// given back.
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

/// The first bar judged by instructions counted in fewer repeats than a side runs. A bar
/// reads every repeat of the head, and judges only a cell the head runs (`ran`).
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

/// Each cell read beside its control: the differences of [`added`] join the cell's
/// figures, on both sides by the head's table. A cell that the head's table reads
/// beside none is read on the base beside the base's own (`lost`): its figures beside
/// that control are then missing on the head, as a dropped cell's are.
fn beside(
    records: &mut [CellRecord],
    controls: &BTreeMap<&str, &str>,
    lost: &BTreeMap<&str, &str>,
) {
    let found: Vec<Option<BTreeMap<String, f64>>> = records
        .iter()
        .map(|record| {
            let cell = record.cell.as_str();
            let own = lost.get(cell).filter(|_| record.side == "base");
            let control = controls.get(cell).or(own)?;
            let other = records.iter().find(|other| {
                other.cell == *control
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

/// The results file of a run's records: per side one run a repeat, each a map of
/// `<cell>/<workers>/<metric>` to its figure.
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

/// The file of a run's records, a cell at a pool size on a side each.
pub const CELLS_FILE: &str = "cells.json";

/// The file of a run's results, in the gateway perf crate's shape.
pub const RESULTS_FILE: &str = "results.json";

/// The file a run holds its folder by: one run at a time writes a folder.
pub const LOCK_FILE: &str = "run.lock";

/// The cells that ran by a different line or a different program on the two sides, in
/// the order they ran. The two sides of such a cell are two runs under one name: its
/// change is the line's or the program's as well as the code's, and the run's pages say
/// so.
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

/// The cells of a run in the order of its tables: the head's cells as they ran, then
/// the cells the base ran alone. A run's pages and their print again stand in it.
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

/// The pages of a run's results and records, and how many of the records carry a
/// warning. A run ends by it over what it measured, and `report` prints a run again by
/// it over the folder's two files: the two give one text and one code under the same
/// gates, bars and failing metrics.
pub fn pages_of(
    results: &Results,
    records: &[CellRecord],
    gates: Option<&Path>,
    bars: Option<&Path>,
    failing: &FailingMetrics,
) -> Result<(report::Pages, usize)> {
    let (order, turned) = (order_of(records), differing(records));
    let pages = report::pages(results, &order, &turned, gates, bars, failing)?;
    Ok((pages, warnings(records)))
}

/// [`pages_of`] the finished run in the folder `out`, by its two files.
pub fn finished(
    out: &Path,
    gates: Option<&Path>,
    bars: Option<&Path>,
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
    pages_of(&results, &records, gates, bars, failing)
}

/// `run`: the matrix, the sides interleaved, and the run's files. Returns the exit
/// code: 0, 1 where a gated id of a metric the run fails on regressed or is missing or a
/// bar is missed, 2 where a cell carries a warning.
pub fn run_cells(settings: &Settings, gates: Option<&Path>, bars: Option<&Path>) -> Result<i32> {
    let (base, head) = (&settings.base.table, &settings.head.table);
    let named = head.selected(&settings.cells)?;
    let sizes = if settings.sizes.is_empty() {
        head.sizes.clone()
    } else {
        settings.sizes.clone()
    };
    if !distinct(&sizes) {
        bail!("a pool size stands twice in {sizes:?}");
    }
    // A cell that is read brings the cell it is read beside, and that cell brings its
    // own. Both sides read a cell beside the control that the head's table names. Where
    // that table names none for the cell, or has no such cell, the base reads it beside
    // its own table's. So a control that the head's table dropped from a cell it keeps
    // is read on the base still, with what that control is read beside, and a control
    // that the head's table put another in the place of is read by neither side.
    let mut wanted: BTreeSet<&str> = named.iter().map(|cell| cell.name.as_str()).collect();
    let mut walk: Vec<&str> = wanted.iter().copied().collect();
    while let Some(name) = walk.pop() {
        let mut tables = [head, base].into_iter();
        let control = tables.find_map(|table| table.cell(name)?.control.as_deref());
        walk.extend(control.filter(|&control| wanted.insert(control)));
    }
    let read = |cell: &&Cell| wanted.contains(cell.name.as_str());
    let cells: Vec<&Cell> = head.cells.iter().filter(read).collect();
    // The cells that the head's table dropped are read on the base alone: their ids are
    // then missing on the head, and the gate fails a gated id that is. A whole run
    // reads each of them, and a run of named cells the ones its cells are read beside.
    let whole = settings.cells.is_empty();
    let dropped = |cell: &&Cell| head.cell(&cell.name).is_none() && (whole || read(cell));
    let gone: Vec<&Cell> = base.cells.iter().filter(dropped).collect();
    // A control that the head's table dropped from a cell it keeps is read on the base
    // still: the cell's figures beside it are then missing on the head, and the gate
    // fails a gated id that is.
    let lost: BTreeMap<&str, &str> = cells
        .iter()
        .copied()
        .filter(|cell| cell.control.is_none())
        .filter_map(|cell| {
            let own = base.cell(&cell.name)?.control.as_deref()?;
            Some((cell.name.as_str(), own))
        })
        .collect();
    for cell in &cells {
        if !settings.head.holds(&cell.program) {
            bail!(
                "the head's folder {} holds no program `{}` (cell {})",
                settings.head.dir.display(),
                cell.program,
                cell.name
            );
        }
    }
    // A cell is new where the base's table has none of its name. A cell that table
    // names runs on the base: a folder without its program would read every cell as
    // new, and pass.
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
    }
    let read_bars = bars.map_or_else(Bars::builtin, Bars::load)?;
    let ran: Vec<&str> = cells.iter().map(|cell| cell.name.as_str()).collect();
    let short = bar_counted_short(&read_bars, &ran, settings.counted_repeats, settings.repeats);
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
    // One run at a time in a folder, from its first look into the folder to its last
    // page: two runs that started in one second name one folder.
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
    let cores = settings.cores.as_deref();
    let counting = |count: &Count, folder: &Path| count.run(cores, folder);
    let ((), counted) = count_beside(jobs, &scratch, counting, |owed| {
        let mut take = |side: &Side, cell: &Cell, lengths: Lengths, repeat: usize| {
            for &workers in &sizes {
                owed.going()?;
                let (record, count) = measure(settings, side, cell, lengths, workers, repeat)?;
                if let Some(count) = count {
                    owed.send(records.len(), count)?;
                }
                records.push(record);
            }
            anyhow::Ok(())
        };
        for (repeat, name) in interleaved_order(settings.repeats) {
            let side = settings.side(name);
            for cell in &cells {
                // A side runs a cell by its own table's line, and both sides by the head
                // cell's lengths: the long run's memory is read on both. A base from
                // before a cell has none: the cell is new.
                let Some(own) = side.table.cell(&cell.name) else {
                    notes.insert(format!("{name} has no cell {}: it is new", cell.name));
                    continue;
                };
                take(side, own, lengths_of(head, cell, settings), repeat)?;
            }
            for cell in gone.iter().filter(|_| name == "base") {
                notes.insert(format!("pr has no cell {}: it is gone", cell.name));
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
    // A cell is read beside its control by the head's table, on both sides. A cell the
    // head's table dropped is read beside the base's: its figures beside its control
    // are then missing on the head too. So are those of a cell whose control alone the
    // head's table dropped (`lost`).
    let controls: BTreeMap<&str, &str> = cells
        .iter()
        .chain(&gone)
        .filter_map(|cell| Some((cell.name.as_str(), cell.control.as_deref()?)))
        .collect();
    beside(&mut records, &controls, &lost);
    let results = results_of(settings, &records);
    let out = &settings.out;
    fs::write(
        out.join(CELLS_FILE),
        serde_json::to_string_pretty(&records)? + "\n",
    )?;
    fs::write(
        out.join(RESULTS_FILE),
        serde_json::to_string_pretty(&results)? + "\n",
    )?;
    let (pages, warned) = pages_of(&results, &records, gates, bars, &settings.failing)?;
    fs::write(out.join("summary.md"), &pages.summary)?;
    fs::write(out.join("numbers.md"), &pages.numbers)?;
    fs::write(out.join("gate.md"), &pages.gate)?;
    fs::write(out.join("bars.md"), &pages.bars)?;
    fs::write(out.join("failures.md"), &pages.failures)?;
    println!(
        "\n{}\n{}\n{}\n{}\n{}",
        pages.numbers, pages.gate, pages.bars, pages.summary, pages.failures
    );
    println!(
        "results: {} ({CELLS_FILE}, {RESULTS_FILE}, summary.md, numbers.md, gate.md, bars.md, failures.md)",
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
