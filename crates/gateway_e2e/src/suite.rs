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
    cell::Loaded,
    expect, http,
    script::{self, Seen},
};

/// How long one cell may take, from the start of its bed to its last check.
const CELL_TIMEOUT: Duration = Duration::from_secs(120);
/// The file of a cell's run folder that holds what the run saw.
const SEEN_FILE: &str = "seen.json";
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

/// Refuses a cell's run folder that lies outside the run folder. A link
/// that stands on the cell's path there would lead the run to remove and
/// write its files somewhere else: among the cells, the cell's own spec.
fn inside(dir: &Path, out: &Path) -> Result<()> {
    ensure!(
        whole(dir)?.starts_with(whole(out)?),
        "its run folder {} leads out of the run folder {}: a link stands on its path",
        dir.display(),
        out.display()
    );
    Ok(())
}

/// Refuses a cell whose spec leads into the run folder. With a link on the
/// cell's path among the cells, or on the spec itself, the spec would be a
/// file of the run folder, which a run removes ahead of its copy.
fn outside(spec: &Path, out: &Path) -> Result<()> {
    ensure!(
        !whole(spec)?.starts_with(whole(out)?),
        "its spec {} leads into the run folder {}: a link stands on its path",
        spec.display(),
        out.display()
    );
    Ok(())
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

/// Runs the cells, `settings.jobs` at once. The outcomes stand in the
/// cells' order.
pub async fn run(cells: Vec<Loaded>, settings: Settings) -> Result<Vec<Outcome>> {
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
/// cell's time ran out) has that as its one finding.
pub async fn one(cell: &Loaded, settings: &Settings, client: &Client) -> Outcome {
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
    inside(dir, &settings.out)?;
    outside(&cell.spec(), &settings.out)?;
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
