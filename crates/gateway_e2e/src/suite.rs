//! Every cell of a run: each on a bed of its own, several at once, with one
//! outcome a cell.

use std::{
    collections::HashMap,
    convert::Infallible,
    fs,
    future::{pending, ready, Future},
    hash::Hash,
    io::{self, ErrorKind::NotFound},
    path::{self, Component, Path, PathBuf},
    pin::{pin, Pin},
    sync::{Arc, Mutex, PoisonError},
    time::{Duration, Instant},
};

use anyhow::{anyhow, bail, ensure, Context, Result};
use reqwest::Client;
use tokio::{sync::Semaphore, task::JoinSet, time::timeout};

pub use crate::files::RunFolder;
use crate::{
    bed::{self, Bed, Programs},
    cell::{self, Loaded},
    expect,
    files::{self, new_folder},
    http, invariants,
    script::{self, Seen},
    trace,
};

/// How long one run of a cell (its own spec, a mutant, or one `not_under`
/// spec) may take, from the start of its bed to its last check.
pub(crate) const CELL_TIMEOUT: Duration = Duration::from_secs(120);
/// The file of a cell's run folder that holds what the run saw.
const SEEN_FILE: &str = "seen.json";
/// The file of a `not_under` run folder that holds the expectations that failed.
const FINDINGS_FILE: &str = "findings.json";
/// Subfolder of a cell's run folder holding runs of its `not_under` specs.
const NOT_UNDER_DIR: &str = "not-under";
/// How many links the way to a cell's file may hold: a system the harness
/// runs on follows no more on one path.
const LINKS: usize = 40;
/// How many names a new run folder is tried at before the run gives up.
const NEW_FOLDER_TRIES: u32 = 16;
/// The exit code of a run in which every cell passed.
pub const ALL_PASSED: u8 = 0;
/// The exit code of a run in which a cell failed.
pub const A_CELL_FAILED: u8 = 1;
/// The exit code of a completed run in which bed cleanup failed.
pub const CLEANUP_FAILED: u8 = 3;

/// What a run needs beside its cells.
#[derive(Debug, Clone)]
pub struct Settings {
    /// The programs every cell runs.
    pub programs: Programs,
    /// The run folder: each cell writes its programs' logs and what it saw
    /// into a folder of its own name there.
    pub out: PathBuf,
    /// How many cells run at once.
    pub jobs: usize,
}

/// How one cell ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Outcome {
    /// The cell's name.
    pub name: String,
    /// What did not hold. A cell with no finding passed.
    pub findings: Vec<String>,
    /// How long the cell took.
    pub took: Duration,
    /// The cell's run folder.
    pub dir: PathBuf,
}

impl Outcome {
    /// Whether the cell passed.
    pub fn passed(&self) -> bool {
        self.findings.is_empty()
    }
}

/// The exit code of a run with these outcomes: a cell that failed fails the
/// run.
pub fn exit_code(outcomes: &[Outcome]) -> u8 {
    if outcomes.iter().all(Outcome::passed) {
        ALL_PASSED
    } else {
        A_CELL_FAILED
    }
}

/// Refuses a run folder that is the cells folder, lies inside it or holds
/// it. A cell's run folder stands under the run folder by the cell's name,
/// as the cell's own folder stands under the cells folder. Where the two
/// meet, a run writes its logs among the cells, and copies a spec onto
/// itself, which empties it.
pub fn apart(out: &Path, cells: &Path) -> Result<()> {
    let (whole_out, whole_cells) = (whole(out)?, whole(cells)?);
    let meet = same(&whole_out, &whole_cells)?
        || within(&whole_out, &whole_cells)?
        || within(&whole_cells, &whole_out)?;
    ensure!(
        !meet,
        "the run folder {} and the cells folder {} are not apart: a run writes its logs and a \
         copy of each spec into the run folder",
        out.display(),
        cells.display()
    );
    Ok(())
}

/// Whether `path` lies in the folder `folder`: one of the folders above
/// `path` is `folder`. The two are held together by what they are on the
/// file system, not by their spelling: a file system that folds case knows
/// one folder by several.
fn within(path: &Path, folder: &Path) -> Result<bool> {
    for above in path.ancestors().skip(1) {
        if same(above, folder)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether two paths name one file or folder that stands.
pub(crate) fn same(one: &Path, other: &Path) -> Result<bool> {
    let (one, other) = (identity(one)?, identity(other)?);
    Ok(one.is_some() && one == other)
}

/// What stands at `path`, by what it is on the file system and under
/// whatever name, or none where nothing stands there: its device and its
/// file number.
pub(crate) fn identity(path: &Path) -> Result<Option<impl Clone + Eq + Hash>> {
    let read = {
        use std::os::unix::fs::MetadataExt;
        fs::metadata(path).map(|is| (is.dev(), is.ino()))
    };
    standing(path, read)
}

/// Whether a link stands at `path`, wherever it leads.
fn link(path: &Path) -> Result<bool> {
    Ok(standing(path, path.symlink_metadata())?.is_some_and(|is| is.is_symlink()))
}

/// What a read of `path` gave, or none where nothing stands there. A read
/// that fails for another reason is an error: it says nothing of what
/// stands, and a guard that took it for nothing would let a run through.
fn standing<T>(path: &Path, read: io::Result<T>) -> Result<Option<T>> {
    match read {
        Ok(read) => Ok(Some(read)),
        Err(error) if error.kind() == NotFound => Ok(None),
        Err(error) => Err(error).with_context(|| format!("reading {}", path.display())),
    }
}

/// Refuses a cell's run folder that is not the folder of the cell's name
/// in the run folder itself: a name that is no path of plain names, or a
/// link on the cell's path there, whether it leads to a folder or to none
/// yet. Such a link would lead the run to remove and write its files
/// somewhere else: among the cells, the cell's own spec; in the run folder,
/// another cell's files, once that cell has made its folder. `out` is the
/// run folder made whole, so that each part beneath it can be read.
fn inside(name: &str, out: &Path) -> Result<()> {
    ensure!(
        cell::plain(Path::new(name)),
        "the cell's name `{name}` is not a path of plain names"
    );
    let mut dir = out.to_path_buf();
    for part in Path::new(name).components() {
        dir.push(part);
        ensure!(
            !link(&dir)?,
            "its run folder {} does not stand in the run folder {} itself: {} is a link",
            out.join(name).display(),
            out.display(),
            dir.display()
        );
    }
    Ok(())
}

/// Refuses two cells that have one run folder. Each of `made` is a cell's
/// name and its run folder, made already: only a folder that stands says
/// what it is on the file system. Each is read once, and a read that fails
/// ends the run: a folder that was not read is not taken for the cell's own.
fn unshared<S: AsRef<str>>(made: &[(S, PathBuf)]) -> Result<()> {
    let mut read = HashMap::new();
    for (name, dir) in made {
        let name = name.as_ref();
        let gone = || format!("the run folder {} does not stand", dir.display());
        if let Some(twin) = read.insert(identity(dir)?.with_context(gone)?, name) {
            let dir = dir.display();
            bail!("the cells `{twin}` and `{name}` have one run folder, {dir}");
        }
    }
    Ok(())
}

fn not_under_rel(cell_name: &str, file: &str) -> String {
    format!("{cell_name}/{NOT_UNDER_DIR}/{file}")
}

fn not_under_dir(cell_dir: &Path, file: &str) -> PathBuf {
    cell_dir.join(NOT_UNDER_DIR).join(file)
}

/// Refuses a run in which a cell's file, or a link on the way to it, stands
/// in the run folder: by a link on the cell's folder, on the file, or on
/// what either leads to. A run removes the files an earlier run left in the
/// run folder ahead of its own, so it would remove such a file, or the link
/// that leads to it. Every cell is read here before any cell runs: one
/// cell's run would remove what another cell's file leads to as well.
/// `out` is the run folder made whole: a path through a folder that does
/// not stand yet names nothing to hold a file against.
pub(crate) fn outside(cells: &[Loaded], out: &Path) -> Result<()> {
    for cell in cells {
        for file in cell.files() {
            let reading = || format!("reading {}", file.display());
            let way = path::absolute(&file).with_context(reading)?;
            let mut at = PathBuf::new();
            let leads = walked(&mut at, &way, out, &mut 0)? || within(&at, out)?;
            ensure!(
                !leads,
                "the file {} of the cell {} leads into the run folder {}: a link stands on its way",
                file.display(),
                cell.name,
                out.display()
            );
        }
    }
    Ok(())
}

/// Walks the way `way` on from the folder `at`, a part at a time, and
/// leaves `at` where the way ends. A link on the way is read and walked in
/// its place, so `at` holds no link. Whether one of those links stands in
/// the folder `out`: the walk ends at the first that does.
fn walked(at: &mut PathBuf, way: &Path, out: &Path, links: &mut usize) -> Result<bool> {
    for part in way.components() {
        match part {
            Component::CurDir => continue,
            Component::ParentDir => {
                at.pop();
                continue;
            }
            _ => at.push(part),
        }
        if link(at)? {
            *links += 1;
            ensure!(*links <= LINKS, "over {LINKS} links stand on one way");
            if within(at, out)? {
                return Ok(true);
            }
            let to = fs::read_link(at.as_path());
            let to = to.with_context(|| format!("reading {}", at.display()))?;
            at.pop();
            if walked(at, &to, out, links)? {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// `path` made absolute, part by part: the links of every part that stands
/// are followed, and a part that does not stand yet is taken as written,
/// with a `..` behind it leading back out of it. So the folder a run would
/// write to is the folder this names, whether it stands yet or not. A link
/// that leads to nothing is refused: what its path will name is not known
/// until something stands behind the link.
pub fn whole(path: &Path) -> Result<PathBuf> {
    let absolute = path::absolute(path).with_context(|| format!("reading {}", path.display()))?;
    let mut whole = PathBuf::new();
    for part in absolute.components() {
        match part {
            Component::CurDir => continue,
            // The parent of a folder that does not stand is the path that
            // led to it. A folder that stands names its parent itself.
            Component::ParentDir if identity(&whole)?.is_none() => {
                whole.pop();
            }
            _ => whole.push(part),
        }
        match standing(&whole, whole.canonicalize())? {
            Some(real) => whole = real,
            // Nothing stands here yet, unless a link does: one that leads
            // to nothing, which a `..` behind it must not fold away.
            None => ensure!(
                !link(&whole)?,
                "the link {} on the path {} leads to nothing",
                whole.display(),
                path.display()
            ),
        }
    }
    Ok(whole)
}

/// A new private temporary folder and the handle to keep for [`close_run_folder`].
pub fn new_run_folder() -> Result<(PathBuf, RunFolder)> {
    use std::{
        env, process,
        time::{SystemTime, UNIX_EPOCH},
    };

    let names = (0..NEW_FOLDER_TRIES).map(|_| {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        let (seconds, nanos) = (now.as_secs(), now.subsec_nanos());
        format!("gateway-e2e-{seconds}-{}-{nanos}", process::id())
    });
    new_folder(&env::temp_dir(), names)
}

/// Reports a failed run's path. A pass removes `out` only if it still names the [`RunFolder`].
pub fn close_run_folder(
    out: &Path,
    made: Option<RunFolder>,
    outcomes: &[Outcome],
) -> Result<Option<String>> {
    if !outcomes.iter().all(Outcome::passed) {
        return Ok(Some(format!("the run folder is kept: {}", out.display())));
    }
    if let Some(folder) = made {
        folder
            .remove(out)
            .with_context(|| format!("removing {}", out.display()))?;
    }
    Ok(None)
}

/// Whether `names` name the cell: where they name none, every cell is named.
pub fn named(cell: &Loaded, names: &[String]) -> bool {
    names.is_empty() || names.contains(&cell.name)
}

/// Refuses a name that none of the cells carries: a run by such a name
/// alone would run no cell and pass.
pub fn known(cells: &[Loaded], names: &[String]) -> Result<()> {
    for name in names {
        let carried = cells.iter().any(|cell| &cell.name == name);
        ensure!(carried, "no cell is named `{name}`");
    }
    Ok(())
}

/// Checks each cell to run and its path inside `out`, and creates or claims
/// each run folder ahead of the run. Shallower folders go first so a folder
/// holding another's is empty when checked.
pub(crate) fn claim_folders<'a>(
    cells: impl IntoIterator<Item = (&'a str, &'a cell::Cell)>,
    out: &Path,
) -> Result<()> {
    let mut by_depth: Vec<(&str, &cell::Cell)> = cells.into_iter().collect();
    for &(name, cell) in &by_depth {
        let of = || format!("the cell {name}");
        inside(name, out).with_context(of)?;
        cell.check().with_context(of)?;
        for file in cell.not_under_files() {
            inside(&not_under_rel(name, file), out).with_context(of)?;
        }
    }
    let mut made = Vec::with_capacity(by_depth.len());
    by_depth.sort_by_key(|&(name, _)| Path::new(name).components().count());
    for (name, cell) in by_depth {
        let dir = out.join(name);
        bed::own_run_folder(&dir).with_context(|| format!("the cell {name}"))?;
        made.push((name.to_string(), dir.clone()));
        for file in cell.not_under_files() {
            let sub = not_under_dir(&dir, file);
            bed::own_run_folder(&sub)
                .with_context(|| format!("the cell {name} (`not_under` `{file}`)"))?;
            made.push((not_under_rel(name, file), sub));
        }
    }
    unshared(&made)?;
    Ok(())
}

/// How a cancellable suite run ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Run<S> {
    /// Every named cell ran to its end, alongside any bed teardown errors.
    Completed {
        outcomes: Vec<Outcome>,
        cleanup_errors: Vec<String>,
    },
    /// The run stopped before finishing, alongside any bed teardown errors.
    Stopped {
        signal: S,
        cleanup_errors: Vec<String>,
    },
}

/// Runs the cells that `names` name, `settings.jobs` at once. The outcomes
/// stand in the cells' order. `cells` are all the cells of their folder:
/// every one is read for a link into the run folder, not the named ones
/// alone, since a named cell's run would remove what a cell beside it
/// leads to there. The run fails, and no cell runs, where one leads there,
/// where a name names no cell, where no cell is left to run, or where the
/// run folder of a named cell is not its own: its name is no path of plain
/// names, a link stands on its path, or another named cell has that folder.
pub async fn run(cells: Vec<Loaded>, names: &[String], settings: Settings) -> Result<Vec<Outcome>> {
    match run_until(cells, names, settings, pending::<Infallible>()).await? {
        Run::Completed {
            outcomes,
            cleanup_errors,
        } => {
            ensure!(
                cleanup_errors.is_empty(),
                "failed to clean up every bed program:\n{}",
                cleanup_errors.join("\n")
            );
            Ok(outcomes)
        }
        Run::Stopped { signal, .. } => match signal {},
    }
}

/// Like [`run`], stopping early when `stop` resolves. Every running cell task
/// is cancelled and joined so its bed kills and reaps its programs before this
/// returns [`Run::Stopped`], carrying any teardown errors alongside the result.
pub async fn run_until<F, S>(
    mut cells: Vec<Loaded>,
    names: &[String],
    mut settings: Settings,
    stop: F,
) -> Result<Run<S>>
where
    F: Future<Output = S>,
{
    // The run folder is made whole once: the guards and the cells read one
    // path of it, whatever part of the path given stands yet.
    settings.out = whole(&settings.out)?;
    known(&cells, names)?;
    outside(&cells, &settings.out)?;
    cells.retain(|cell| named(cell, names));
    ensure!(!cells.is_empty(), "no cell to run");
    for cell in &cells {
        let of = || format!("the cell {}", cell.name);
        inside(&cell.name, &settings.out).with_context(of)?;
        cell.check().with_context(of)?;
    }
    claim_folders(
        cells.iter().map(|cell| (cell.name.as_str(), &cell.cell)),
        &settings.out,
    )?;
    let client = http::client()?;
    let mut stop = pin!(stop);
    tokio::select! {
        biased;
        signal = &mut stop => return Ok(Run::Stopped {
            signal,
            cleanup_errors: Vec::new(),
        }),
        () = ready(()) => {}
    }
    let settings = Arc::new(settings);
    let slots = Arc::new(Semaphore::new(settings.jobs.clamp(1, cells.len())));
    let cleanup_errors = Arc::new(Mutex::new(Vec::new()));
    let mut running = JoinSet::new();
    for (index, cell) in cells.into_iter().enumerate() {
        let (client, settings, slots, cleanup_errors) = (
            client.clone(),
            settings.clone(),
            slots.clone(),
            cleanup_errors.clone(),
        );
        running.spawn(async move {
            // The semaphore is never closed, so a slot always comes.
            let _slot = slots.acquire().await;
            (index, one(&cell, &settings, &client, cleanup_errors).await)
        });
    }
    join_until(running, stop, cleanup_errors).await
}

pub(crate) enum Joined<T, S> {
    Completed {
        items: Vec<T>,
        cleanup_errors: Vec<String>,
    },
    Stopped {
        signal: S,
        cleanup_errors: Vec<String>,
    },
}

pub(crate) async fn join_until_items<T, F, S>(
    mut running: JoinSet<(usize, T)>,
    mut stop: Pin<&mut F>,
    cleanup_errors: Arc<Mutex<Vec<String>>>,
    task_context: &str,
) -> Result<Joined<T, S>>
where
    T: 'static,
    F: Future<Output = S>,
{
    let mut outcomes = Vec::new();
    let mut stopped = None;
    let mut join_error = None;
    loop {
        tokio::select! {
            biased;
            signal = &mut stop, if stopped.is_none() => {
                stopped = Some(signal);
                running.abort_all();
            }
            joined = running.join_next() => match joined {
                Some(Ok(outcome)) => outcomes.push(outcome),
                Some(Err(error)) if stopped.is_some() && error.is_cancelled() => {}
                Some(Err(error)) => {
                    if join_error.is_none() && stopped.is_none() {
                        running.abort_all();
                    }
                    join_error.get_or_insert(error);
                }
                None => break,
            }
        }
    }
    let cleanup_errors = cleanup_errors
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    if let Some(error) = join_error {
        if cleanup_errors.is_empty() {
            return Err(error).context(task_context.to_string());
        }
        return Err(error).context(format!(
            "{task_context}; cleanup errors:\n{}",
            cleanup_errors.join("\n")
        ));
    }
    if let Some(signal) = stopped {
        return Ok(Joined::Stopped {
            signal,
            cleanup_errors,
        });
    }
    outcomes.sort_by_key(|(index, _)| *index);
    Ok(Joined::Completed {
        items: outcomes.into_iter().map(|(_, outcome)| outcome).collect(),
        cleanup_errors,
    })
}

async fn join_until<F, S>(
    running: JoinSet<(usize, Outcome)>,
    stop: Pin<&mut F>,
    cleanup_errors: Arc<Mutex<Vec<String>>>,
) -> Result<Run<S>>
where
    F: Future<Output = S>,
{
    match join_until_items(
        running,
        stop,
        cleanup_errors,
        "a cell's task ended on its own",
    )
    .await?
    {
        Joined::Completed {
            items,
            cleanup_errors,
        } => Ok(Run::Completed {
            outcomes: items,
            cleanup_errors,
        }),
        Joined::Stopped {
            signal,
            cleanup_errors,
        } => Ok(Run::Stopped {
            signal,
            cleanup_errors,
        }),
    }
}

/// Runs one cell: its bed, its script, its checks, then each `not_under`
/// neighbouring spec when the cell's own run passes. A run that could not
/// finish (a program that did not come up, a step that failed, the run's time
/// ran out) records that as a finding. Only a run starts it, behind the run's
/// own read of every cell's files.
async fn one(
    cell: &Loaded,
    settings: &Settings,
    client: &Client,
    cleanup_errors: Arc<Mutex<Vec<String>>>,
) -> Outcome {
    let start = Instant::now();
    let dir = settings.out.join(&cell.name);
    for file in cell.cell.not_under_files() {
        let sub = not_under_dir(&dir, file);
        let _ = files::make_way(&sub.join(SEEN_FILE));
        let _ = files::make_way(&sub.join(FINDINGS_FILE));
    }
    let mut findings = match timeout(
        CELL_TIMEOUT,
        findings(cell, settings, &dir, client, Arc::clone(&cleanup_errors)),
    )
    .await
    {
        Ok(Ok(findings)) => findings,
        Ok(Err(error)) => vec![format!("the cell did not run to its end: {error:#}")],
        // The cell's programs end with the bed, which the timeout dropped.
        Err(_) => vec![format!(
            "the cell did not end within {} s",
            CELL_TIMEOUT.as_secs()
        )],
    };
    if findings.is_empty() {
        for file in cell.cell.not_under_files() {
            let sub = not_under_dir(&dir, file);
            let sub_path = sub.display();
            match timeout(
                CELL_TIMEOUT,
                not_under_findings(
                    cell,
                    file,
                    settings,
                    &sub,
                    client,
                    Arc::clone(&cleanup_errors),
                ),
            )
            .await
            {
                Ok(Ok(mut sub_findings)) => findings.append(&mut sub_findings),
                Ok(Err(error)) => findings.push(format!(
                    "`not_under` `{file}`: did not run to its end: {error:#} (see {sub_path})"
                )),
                Err(_) => findings.push(format!(
                    "`not_under` `{file}`: did not end within {} s (see {sub_path})",
                    CELL_TIMEOUT.as_secs()
                )),
            }
        }
    }
    Outcome {
        name: cell.name.clone(),
        findings,
        took: start.elapsed(),
        dir,
    }
}

/// Whether to collect every finding or stop once expectations already failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Checks {
    All,
    UntilBroken,
}

/// How one cell's execution ended, keeping startup and harness errors apart
/// from behavioral failures.
#[derive(Debug)]
pub(crate) enum CellRun {
    StartFailed(anyhow::Error),
    HarnessError(anyhow::Error),
    ScriptFailed(anyhow::Error),
    Checked(Vec<String>),
}

/// Runs one cell on a fresh bed and evaluates its script, expectations,
/// invariants, and decision-origin trace, always stopping the bed before returning.
pub(crate) async fn run_cell(
    cell: &Loaded,
    settings: &Settings,
    dir: &Path,
    client: &Client,
    checks: Checks,
    cleanup_errors: Arc<Mutex<Vec<String>>>,
) -> CellRun {
    // What an earlier run of the cell saw goes first, so that a run that
    // ends before its checks does not leave the older file as its own.
    if let Err(error) =
        bed::own_run_folder(dir).and_then(|()| files::make_way(&dir.join(SEEN_FILE)))
    {
        return CellRun::StartFailed(error);
    }
    let mut bed =
        match Bed::start_reporting(cell, &settings.programs, dir, client, cleanup_errors).await {
            Ok(bed) => bed,
            Err(error) => return CellRun::StartFailed(error),
        };
    let outcome = evaluate_on_bed(cell, &mut bed, dir, client, checks).await;
    bed.stop().await;
    outcome
}

/// Runs a cell's script and checks against an already-started bed, writing
/// `seen.json` even when the script fails.
pub(crate) async fn evaluate_on_bed(
    cell: &Loaded,
    bed: &mut Bed,
    dir: &Path,
    client: &Client,
    checks: Checks,
) -> CellRun {
    let (mut seen, ran) = script::execute_to_end(&cell.cell, bed, client).await;
    if let Err(error) = ran {
        if let Err(why) = write_seen(dir, &seen) {
            return CellRun::HarnessError(anyhow!(
                "{error:#}; also failed to write {SEEN_FILE}: {why:#}"
            ));
        }
        return match error {
            script::Failure::Behavior(error) => CellRun::ScriptFailed(error),
            script::Failure::Harness(error) => CellRun::HarnessError(error),
        };
    }
    if let Err(error) = write_seen(dir, &seen) {
        return CellRun::HarnessError(error);
    }
    let fill = |text: &str| script::fill(text, None, bed);
    let mut findings = expect::check(&cell.cell.expect, &seen, &fill);
    if checks == Checks::UntilBroken && !findings.is_empty() {
        return CellRun::Checked(findings);
    }
    let evaluation = invariants::evaluate(cell, &seen, bed, client, checks).await;
    findings.extend(evaluation.findings);
    let at_rest = evaluation.gateways;
    if let Some(error) = evaluation.error {
        if checks == Checks::All {
            findings.push(format!("{error:#}"));
        } else {
            return CellRun::HarnessError(error);
        }
    }
    if checks == Checks::UntilBroken && !findings.is_empty() {
        return CellRun::Checked(findings);
    }
    let gateway_names = cell.cell.gateway_names();
    let first_gateway = gateway_names.first().map_or("gateway", String::as_str);
    let pages: Vec<(&str, &[crate::metrics::Sample])> = match at_rest.as_deref() {
        Some(pages) => pages
            .iter()
            .map(|(name, page)| (name.as_str(), page.as_slice()))
            .collect(),
        None if seen.gateways.is_empty() => {
            vec![(first_gateway, seen.metrics.as_slice())]
        }
        None => seen
            .gateways
            .iter()
            .filter_map(|name| seen.page(name).map(|page| (name.as_str(), page)))
            .collect(),
    };
    let trace_eval = trace::evaluate(cell, &seen.receipts, bed, client, &pages, checks).await;
    findings.extend(trace_eval.findings);
    if let Some(trace) = trace_eval.trace {
        seen.trace = Some(trace);
        if let Err(error) = write_seen(dir, &seen) {
            return CellRun::HarnessError(error);
        }
    }
    match trace_eval.error {
        None => CellRun::Checked(findings),
        Some(error) if checks == Checks::All => {
            findings.push(format!("{error:#}"));
            CellRun::Checked(findings)
        }
        Some(error) => CellRun::HarnessError(error),
    }
}

/// Builds a copy of `cell` running one `not_under` neighbouring spec.
fn neighbor_cell(cell: &Loaded, file: &str) -> Result<Loaded> {
    let spec_text = cell
        .specs
        .get(file)
        .with_context(|| format!("the cell loaded no `not_under` spec `{file}`"))?
        .clone();
    let mut neighbor = cell.clone();
    neighbor.cell.not_under = None;
    neighbor.cell.mutants = None;
    neighbor.spec_text = spec_text;
    neighbor.specs.clear();
    Ok(neighbor)
}

/// Runs `cell` under one `not_under` neighbouring spec and requires its
/// expectations to fail while its invariants still hold.
async fn not_under_findings(
    cell: &Loaded,
    file: &str,
    settings: &Settings,
    dir: &Path,
    client: &Client,
    cleanup_errors: Arc<Mutex<Vec<String>>>,
) -> Result<Vec<String>> {
    let neighbor = neighbor_cell(cell, file)?;
    bed::own_run_folder(dir)?;
    files::make_way(&dir.join(SEEN_FILE))?;
    files::make_way(&dir.join(FINDINGS_FILE))?;
    let mut bed =
        Bed::start_reporting(&neighbor, &settings.programs, dir, client, cleanup_errors).await?;
    let result = eval_not_under_on_bed(&neighbor, file, dir, &mut bed, client).await;
    bed.stop().await;
    result
}

/// Runs the script, expectations, and invariants on an already-started
/// neighbouring bed. Fails when any request gets no answer, when every
/// expectation passes, or when any invariant breaks.
async fn eval_not_under_on_bed(
    neighbor: &Loaded,
    file: &str,
    dir: &Path,
    bed: &mut Bed,
    client: &Client,
) -> Result<Vec<String>> {
    let seen = script::run(&neighbor.cell, bed, client).await?;
    write_seen(dir, &seen)?;
    for (of, got) in &seen.answers {
        if let Some(answer) = got.iter().find(|answer| !answer.came()) {
            bail!("the send `{of}` got no answer: {}", answer.in_short());
        }
    }
    let fill = |text: &str| script::fill(text, None, bed);
    let expect_findings = expect::check(&neighbor.cell.expect, &seen, &fill);
    write_findings(dir, &expect_findings)?;
    let mut findings = Vec::new();
    let dir_path = dir.display();
    if expect_findings.is_empty() {
        findings.push(format!(
            "`not_under` `{file}`: the cell passed under this neighbouring spec, where it must fail (see {dir_path})"
        ));
    }
    for inv in invariants::check(neighbor, &seen, bed, client).await {
        findings.push(format!("`not_under` `{file}`: {inv} (see {dir_path})"));
    }
    Ok(findings)
}

/// The findings of one cell's run. The run writes over the files an earlier
/// run of the cell left in `dir`, a folder the harness owns, and removes
/// nothing else there.
async fn findings(
    cell: &Loaded,
    settings: &Settings,
    dir: &Path,
    client: &Client,
    cleanup_errors: Arc<Mutex<Vec<String>>>,
) -> Result<Vec<String>> {
    match run_cell(cell, settings, dir, client, Checks::All, cleanup_errors).await {
        CellRun::Checked(findings) => Ok(findings),
        CellRun::StartFailed(error)
        | CellRun::HarnessError(error)
        | CellRun::ScriptFailed(error) => Err(error),
    }
}

/// Runs `cell`'s script and checks on an already started `bed`, writing `seen.json`
/// even when the script fails.
#[cfg(test)]
async fn run_on_bed(
    cell: &Loaded,
    bed: &mut Bed,
    dir: &Path,
    client: &Client,
) -> Result<Vec<String>> {
    match evaluate_on_bed(cell, bed, dir, client, Checks::All).await {
        CellRun::Checked(findings) => Ok(findings),
        CellRun::StartFailed(error)
        | CellRun::HarnessError(error)
        | CellRun::ScriptFailed(error) => Err(error),
    }
}

/// Writes what the run saw into the cell's run folder, for a reader of a
/// failed cell.
fn write_seen(dir: &Path, seen: &Seen) -> Result<()> {
    let file = dir.join(SEEN_FILE);
    let text = serde_json::to_string_pretty(seen).map_err(|error| anyhow!(error))?;
    files::publish(&file, text.as_bytes())
}

/// Writes the expectation findings of a `not_under` run into its run folder.
fn write_findings(dir: &Path, findings: &[String]) -> Result<()> {
    let file = dir.join(FINDINGS_FILE);
    let text = serde_json::to_string_pretty(findings).map_err(|error| anyhow!(error))?;
    files::publish(&file, text.as_bytes())
}

#[cfg(test)]
#[path = "../tests/unit/suite/tests.rs"]
mod tests;
