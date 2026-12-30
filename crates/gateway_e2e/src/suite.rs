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

pub(crate) const CELL_TIMEOUT: Duration = Duration::from_secs(120);
pub(crate) const SEEN_FILE: &str = "seen.json";
const FINDINGS_FILE: &str = "findings.json";
const NOT_UNDER_DIR: &str = "not-under";
/// How many links the way to a cell's file may hold: a system the harness
/// runs on follows no more on one path.
const LINKS: usize = 40;
const NEW_FOLDER_TRIES: u32 = 16;
pub const ALL_PASSED: u8 = 0;
pub const A_CELL_FAILED: u8 = 1;
pub const CLEANUP_FAILED: u8 = 3;

#[derive(Debug, Clone)]
pub struct Settings {
    pub programs: Programs,
    pub out: PathBuf,
    pub jobs: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Outcome {
    pub name: String,
    pub findings: Vec<String>,
    pub took: Duration,
    pub dir: PathBuf,
}

impl Outcome {
    pub fn passed(&self) -> bool {
        self.findings.is_empty()
    }
}

pub fn exit_code(outcomes: &[Outcome]) -> u8 {
    if outcomes.iter().all(Outcome::passed) {
        ALL_PASSED
    } else {
        A_CELL_FAILED
    }
}

/// Where the run folder and the cells folder meet, a run writes its logs among the cells and copies
/// a spec onto itself, which empties it.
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

fn within(path: &Path, folder: &Path) -> Result<bool> {
    for above in path.ancestors().skip(1) {
        if same(above, folder)? {
            return Ok(true);
        }
    }
    Ok(false)
}

pub(crate) fn same(one: &Path, other: &Path) -> Result<bool> {
    let (one, other) = (identity(one)?, identity(other)?);
    Ok(one.is_some() && one == other)
}

pub(crate) fn identity(path: &Path) -> Result<Option<impl Clone + Eq + Hash>> {
    let read = {
        use std::os::unix::fs::MetadataExt;
        fs::metadata(path).map(|is| (is.dev(), is.ino()))
    };
    standing(path, read)
}

fn link(path: &Path) -> Result<bool> {
    Ok(standing(path, path.symlink_metadata())?.is_some_and(|is| is.is_symlink()))
}

/// A read that fails for another reason is an error: a guard that took it for nothing would let a
/// run through.
fn standing<T>(path: &Path, read: io::Result<T>) -> Result<Option<T>> {
    match read {
        Ok(read) => Ok(Some(read)),
        Err(error) if error.kind() == NotFound => Ok(None),
        Err(error) => Err(error).with_context(|| format!("reading {}", path.display())),
    }
}

pub(crate) fn inside(name: &str, out: &Path) -> Result<()> {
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

pub(crate) fn unshared<S: AsRef<str>>(made: &[(S, PathBuf)]) -> Result<()> {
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

pub fn named(cell: &Loaded, names: &[String]) -> bool {
    names.is_empty() || names.contains(&cell.name)
}

pub fn known(cells: &[Loaded], names: &[String]) -> Result<()> {
    for name in names {
        let carried = cells.iter().any(|cell| &cell.name == name);
        ensure!(carried, "no cell is named `{name}`");
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Run<S, T = Vec<Outcome>> {
    Completed {
        outcomes: T,
        cleanup_errors: Vec<String>,
    },
    Stopped {
        signal: S,
        cleanup_errors: Vec<String>,
    },
}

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

pub async fn run_until<F, S>(
    mut cells: Vec<Loaded>,
    names: &[String],
    mut settings: Settings,
    stop: F,
) -> Result<Run<S>>
where
    F: Future<Output = S>,
{
    settings.out = whole(&settings.out)?;
    known(&cells, names)?;
    outside(&cells, &settings.out)?;
    cells.retain(|cell| named(cell, names));
    ensure!(!cells.is_empty(), "no cell to run");
    for cell in &cells {
        let of = || format!("the cell {}", cell.name);
        inside(&cell.name, &settings.out).with_context(of)?;
        cell.check().with_context(of)?;
        for file in cell.cell.not_under_files() {
            inside(&not_under_rel(&cell.name, file), &settings.out).with_context(of)?;
        }
    }
    // Run folders are made ahead of every cell: two names are one where the file system knows them
    // as one folder, and only folders that stand say so. Shallower first, so a folder holding
    // another's is empty when it is made.
    let mut made = Vec::with_capacity(cells.len());
    let mut by_depth: Vec<&Loaded> = cells.iter().collect();
    by_depth.sort_by_key(|cell| Path::new(&cell.name).components().count());
    for cell in by_depth {
        let dir = settings.out.join(&cell.name);
        bed::own_run_folder(&dir).with_context(|| format!("the cell {}", cell.name))?;
        made.push((cell.name.clone(), dir.clone()));
        for file in cell.cell.not_under_files() {
            let sub = not_under_dir(&dir, file);
            bed::own_run_folder(&sub)
                .with_context(|| format!("the cell {} (`not_under` `{file}`)", cell.name))?;
            made.push((not_under_rel(&cell.name, file), sub));
        }
    }
    unshared(&made)?;
    let settings = Arc::new(settings);
    run_parallel_until(
        cells,
        settings.jobs,
        stop,
        "a cell's task ended on its own",
        |cell, client, cleanup_errors| {
            let settings = Arc::clone(&settings);
            async move { one(&cell, &settings, &client, cleanup_errors).await }
        },
    )
    .await
}

pub(crate) async fn run_parallel_until<I, T, F, S, Fut>(
    items: Vec<I>,
    jobs: usize,
    stop: F,
    task_context: &str,
    run_one: impl Fn(I, Client, Arc<Mutex<Vec<String>>>) -> Fut,
) -> Result<Run<S, Vec<T>>>
where
    T: Send + 'static,
    F: Future<Output = S>,
    Fut: Future<Output = T> + Send + 'static,
{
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
    let slots = Arc::new(Semaphore::new(jobs.clamp(1, items.len())));
    let cleanup_errors = Arc::new(Mutex::new(Vec::new()));
    let mut running = JoinSet::new();
    for (index, item) in items.into_iter().enumerate() {
        let (client, slots, cleanup_errors) = (
            client.clone(),
            Arc::clone(&slots),
            Arc::clone(&cleanup_errors),
        );
        let fut = run_one(item, client, cleanup_errors);
        running.spawn(async move {
            let _slot = slots.acquire().await;
            (index, fut.await)
        });
    }
    join_until_items(running, stop, cleanup_errors, task_context).await
}

#[cfg(test)]
async fn join_until<F: Future<Output = S>, S>(
    running: JoinSet<(usize, Outcome)>,
    stop: Pin<&mut F>,
    cleanup_errors: Arc<Mutex<Vec<String>>>,
) -> Result<Run<S>> {
    join_until_items(
        running,
        stop,
        cleanup_errors,
        "a cell's task ended on its own",
    )
    .await
}

async fn join_until_items<T: 'static, F: Future<Output = S>, S>(
    mut running: JoinSet<(usize, T)>,
    mut stop: Pin<&mut F>,
    cleanup_errors: Arc<Mutex<Vec<String>>>,
    task_context: &str,
) -> Result<Run<S, Vec<T>>> {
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
        return Ok(Run::Stopped {
            signal,
            cleanup_errors,
        });
    }
    outcomes.sort_by_key(|(index, _)| *index);
    Ok(Run::Completed {
        outcomes: outcomes.into_iter().map(|(_, outcome)| outcome).collect(),
        cleanup_errors,
    })
}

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
    let expect_findings = expect::check(&neighbor.cell, &seen, &fill);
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

async fn findings(
    cell: &Loaded,
    settings: &Settings,
    dir: &Path,
    client: &Client,
    cleanup_errors: Arc<Mutex<Vec<String>>>,
) -> Result<Vec<String>> {
    // What an earlier run of the cell saw goes first, so that a run that
    // ends before its checks does not leave the older file as its own.
    bed::own_run_folder(dir)?;
    files::make_way(&dir.join(SEEN_FILE))?;
    let mut bed =
        Bed::start_reporting(cell, &settings.programs, dir, client, cleanup_errors).await?;
    let findings = run_on_bed(cell, &mut bed, dir, client).await;
    bed.stop().await;
    findings
}

async fn run_on_bed(
    cell: &Loaded,
    bed: &mut Bed,
    dir: &Path,
    client: &Client,
) -> Result<Vec<String>> {
    let (mut seen, ran) = script::run_to_end(&cell.cell, bed, client).await;
    match ran {
        Ok(()) => {
            write_seen(dir, &seen)?;
            let fill = |text: &str| script::fill(text, None, bed);
            let mut findings = expect::check(&cell.cell, &seen, &fill);
            findings.extend(check_invariants_and_trace(cell, &mut seen, bed, dir, client).await?);
            Ok(findings)
        }
        Err(error) => match write_seen(dir, &seen) {
            Ok(()) => Err(error),
            Err(why) => Err(anyhow!(
                "{error:#}; also failed to write {SEEN_FILE}: {why:#}"
            )),
        },
    }
}

pub(crate) async fn check_invariants_and_trace(
    cell: &Loaded,
    seen: &mut Seen,
    bed: &Bed,
    dir: &Path,
    client: &Client,
) -> Result<Vec<String>> {
    let (mut findings, at_rest) = invariants::check_with_page(cell, seen, bed, client).await;
    let gateway_names = cell.cell.gateway_names();
    let first_gateway = gateway_names.first().map_or("gateway", String::as_str);
    let pages: Vec<(&str, &[crate::metrics::Sample])> = match at_rest.as_deref() {
        Some(pages) => pages
            .iter()
            .map(|(name, page)| (name.as_str(), page.as_slice()))
            .collect(),
        None if gateway_names.is_empty() => Vec::new(),
        None if seen.gateways.is_empty() => vec![(first_gateway, seen.metrics.as_slice())],
        None => seen
            .gateways
            .iter()
            .filter_map(|name| seen.page(name).map(|page| (name.as_str(), page)))
            .collect(),
    };
    let (r, s, m) = (&seen.receipts, &seen.stopped_gateways, &seen.mark_metrics);
    let (trace, trace_findings) =
        trace::check_with_stopped(cell, r, s, bed, client, &pages, m).await;
    findings.extend(trace_findings);
    if trace.is_some() {
        seen.trace = trace;
        write_seen(dir, seen)?;
    }
    Ok(findings)
}

pub(crate) fn write_seen(dir: &Path, seen: &Seen) -> Result<()> {
    let file = dir.join(SEEN_FILE);
    let text = serde_json::to_string_pretty(seen).map_err(|error| anyhow!(error))?;
    files::publish(&file, text.as_bytes())
}

fn write_findings(dir: &Path, findings: &[String]) -> Result<()> {
    let file = dir.join(FINDINGS_FILE);
    let text = serde_json::to_string_pretty(findings).map_err(|error| anyhow!(error))?;
    files::publish(&file, text.as_bytes())
}

#[cfg(test)]
#[path = "../tests/unit/suite/tests.rs"]
mod tests;
