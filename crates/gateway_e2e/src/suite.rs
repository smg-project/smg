//! Every cell of a run: each on a bed of its own, several at once, with one
//! outcome a cell.

use std::{
    fs,
    path::{self, Component, Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

use anyhow::{anyhow, ensure, Context, Result};
use reqwest::Client;
use tokio::{sync::Semaphore, task::JoinSet, time::timeout};

use crate::{
    bed::{self, Bed, Programs},
    cell::{Loaded, CELL_FILE},
    expect, http,
    script::{self, Seen},
};

/// How long one cell may take, from the start of its bed to its last check.
const CELL_TIMEOUT: Duration = Duration::from_secs(120);
/// The file of a cell's run folder that holds what the run saw.
const SEEN_FILE: &str = "seen.json";
/// How many links the way to a cell's file may hold: a system the harness
/// runs on follows no more on one path.
const LINKS: usize = 40;
/// The exit code of a run in which every cell passed.
pub const ALL_PASSED: u8 = 0;
/// The exit code of a run in which a cell failed.
pub const A_CELL_FAILED: u8 = 1;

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
    ensure!(
        !whole_out.starts_with(&whole_cells) && !whole_cells.starts_with(&whole_out),
        "the run folder {} and the cells folder {} are not apart: a run writes its logs and a \
         copy of each spec into the run folder",
        out.display(),
        cells.display()
    );
    Ok(())
}

/// Refuses a cell's run folder that is not the folder of the cell's name
/// in the run folder itself. A link that stands on the cell's path there
/// would lead the run to remove and write its files somewhere else: among
/// the cells, the cell's own spec; in the run folder, another cell's files.
fn inside(name: &str, out: &Path) -> Result<()> {
    let dir = out.join(name);
    ensure!(
        whole(&dir)? == whole(out)?.join(name),
        "its run folder {} does not stand in the run folder {} itself: a link stands on its path",
        dir.display(),
        out.display()
    );
    Ok(())
}

/// Refuses a run in which a cell's file, or a link on the way to it, stands
/// in the run folder: by a link on the cell's folder, on the file, or on
/// what either leads to. A run removes the files an earlier run left in the
/// run folder ahead of its own, so it would remove such a file, or the link
/// that leads to it. Every cell is read here before any cell runs: one
/// cell's run would remove what another cell's file leads to as well.
fn outside(cells: &[Loaded], out: &Path) -> Result<()> {
    let out = whole(out)?;
    for cell in cells {
        for file in [cell.dir.join(CELL_FILE), cell.spec()] {
            let reading = || format!("reading {}", file.display());
            let way = path::absolute(&file).with_context(reading)?;
            let mut at = PathBuf::new();
            let linked = walked(&mut at, &way, &out, &mut 0)?;
            ensure!(
                !linked && !at.starts_with(&out),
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
/// the folder `out`, which is whole: the walk ends at the first that does.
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
        if let Ok(to) = fs::read_link(at.as_path()) {
            *links += 1;
            ensure!(*links <= LINKS, "over {LINKS} links stand on one way");
            if at.starts_with(out) {
                return Ok(true);
            }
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
/// write to is the folder this names, whether it stands yet or not.
fn whole(path: &Path) -> Result<PathBuf> {
    let absolute = path::absolute(path).with_context(|| format!("reading {}", path.display()))?;
    let mut whole = PathBuf::new();
    for part in absolute.components() {
        match part {
            Component::CurDir => continue,
            // The parent of a folder that does not stand is the path that
            // led to it. A folder that stands names its parent itself.
            Component::ParentDir if !whole.exists() => {
                whole.pop();
            }
            _ => whole.push(part),
        }
        if let Ok(real) = whole.canonicalize() {
            whole = real;
        }
    }
    Ok(whole)
}

/// Whether `names` name the cell: where they name none, every cell is named.
pub fn named(cell: &Loaded, names: &[String]) -> bool {
    names.is_empty() || names.contains(&cell.name)
}

/// Runs the cells that `names` name, `settings.jobs` at once. The outcomes
/// stand in the cells' order. `cells` are all the cells of their folder:
/// every one is read for a link into the run folder, not the named ones
/// alone, since a named cell's run would remove what a cell beside it
/// leads to there. Where one leads there, no cell runs and the run fails.
pub async fn run(
    mut cells: Vec<Loaded>,
    names: &[String],
    settings: Settings,
) -> Result<Vec<Outcome>> {
    outside(&cells, &settings.out)?;
    cells.retain(|cell| named(cell, names));
    let client = http::client()?;
    let settings = Arc::new(settings);
    let slots = Arc::new(Semaphore::new(settings.jobs.max(1)));
    let mut running = JoinSet::new();
    for (index, cell) in cells.into_iter().enumerate() {
        let (client, settings, slots) = (client.clone(), settings.clone(), slots.clone());
        running.spawn(async move {
            // The semaphore is never closed, so a slot always comes.
            let _slot = slots.acquire().await;
            (index, one(&cell, &settings, &client).await)
        });
    }
    let mut outcomes = Vec::new();
    while let Some(joined) = running.join_next().await {
        outcomes.push(joined.context("a cell's task ended on its own")?);
    }
    outcomes.sort_by_key(|(index, _)| *index);
    Ok(outcomes.into_iter().map(|(_, outcome)| outcome).collect())
}

/// Runs one cell: its bed, its script, its checks. A cell that could not
/// run to its end (a program that did not come up, a step that failed, the
/// cell's time ran out) has that as its one finding. Only a run starts it,
/// behind the run's own read of every cell's files.
async fn one(cell: &Loaded, settings: &Settings, client: &Client) -> Outcome {
    let start = Instant::now();
    let dir = settings.out.join(&cell.name);
    let findings = match timeout(CELL_TIMEOUT, findings(cell, settings, &dir, client)).await {
        Ok(Ok(findings)) => findings,
        Ok(Err(error)) => vec![format!("the cell did not run to its end: {error:#}")],
        // The cell's programs end with the bed, which the timeout dropped.
        Err(_) => vec![format!(
            "the cell did not end within {} s",
            CELL_TIMEOUT.as_secs()
        )],
    };
    Outcome {
        name: cell.name.clone(),
        findings,
        took: start.elapsed(),
        dir,
    }
}

/// The findings of one cell's run. The run writes over the files an earlier
/// run of the cell left in `dir`, and removes nothing else there: the run
/// folder is the user's.
async fn findings(
    cell: &Loaded,
    settings: &Settings,
    dir: &Path,
    client: &Client,
) -> Result<Vec<String>> {
    inside(&cell.name, &settings.out)?;
    // What an earlier run of the cell saw goes first, so that a run that
    // ends before its checks does not leave the older file as its own.
    bed::make_way(&dir.join(SEEN_FILE))?;
    let mut bed = Bed::start(cell, &settings.programs, dir, client).await?;
    let seen = script::run(&cell.cell, &mut bed, client).await;
    let findings = seen.and_then(|seen| {
        write_seen(dir, &seen)?;
        let fill = |text: &str| script::fill(text, None, &bed);
        Ok(expect::check(&cell.cell.expect, &seen, &fill))
    });
    bed.stop().await;
    findings
}

/// Writes what the run saw into the cell's run folder, for a reader of a
/// failed cell.
fn write_seen(dir: &Path, seen: &Seen) -> Result<()> {
    let file = dir.join(SEEN_FILE);
    let text = serde_json::to_string_pretty(seen).map_err(|error| anyhow!(error))?;
    fs::write(&file, text).with_context(|| format!("writing {}", file.display()))
}

#[cfg(test)]
#[path = "../tests/unit/suite/tests.rs"]
mod tests;
