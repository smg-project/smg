//! An engine listed at the controller's discovery file and taken off it again,
//! timed from each rename of the file to the first and the last request the
//! gateway places on it. `SMG_GC_FAULTS_FAST` runs one round at the least
//! interval.

use std::{
    ffi::OsStr,
    io::{self, Write},
    path::Path,
    time::{Duration, Instant},
};

use serde_json::json;
use tokio::time;

use crate::{
    bed::{Controllers, Fleet, Gateway, Replication},
    load::Load,
};

/// Two engines stay listed; the last of the fleet joins and leaves.
const WORKERS: usize = 3;
const HOLD: Duration = Duration::from_millis(10);
/// One request every 20 ms.
const RATE: u32 = 50;
/// No request may reach the engine this many check intervals after its last.
const QUIET_INTERVALS: u32 = 3;
const CASE: Duration = Duration::from_secs(15 * 60);

const SPEC: &str = r#"apiVersion: smg.policy/v1
profiles:
  round_robin:
    filter: [healthy, not-overloaded, not-tried]
    score: []
    pick: round-robin
bindings:
  - match: { model: "*" }
    profile: round_robin
"#;

/// The check intervals in seconds, each with its own controllers and gateway,
/// and the rounds each runs.
struct Mode {
    intervals: &'static [u64],
    rounds: usize,
    label: &'static str,
}

impl Mode {
    fn from_env() -> Self {
        if std::env::var_os("SMG_GC_FAULTS_FAST").is_some() {
            Self {
                intervals: &[1],
                rounds: 1,
                label: " mode=fast",
            }
        } else {
            // The flags' default, then the least they allow.
            Self {
                intervals: &[30, 1],
                rounds: 5,
                label: "",
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs the smg program: cargo build -p smg"]
async fn an_engine_listed_and_unlisted_at_a_discovery_file_is_timed_to_its_first_and_last_placement(
) {
    let mode = Mode::from_env();
    // Kept unless the case passes: a failure's logs stay to be read.
    let mut dir = tempfile::tempdir().expect("a temp dir");
    dir.disable_cleanup(true);
    let logs = dir.path().display().to_string();
    say(&format!("JOIN_LEAVE logs={logs}"));
    let case = async {
        let mut results = Vec::with_capacity(mode.intervals.len());
        for &interval in mode.intervals {
            let run = dir.path().join(format!("interval-{interval}"));
            std::fs::create_dir(&run).expect("the interval's folder");
            results.push((interval, timed(interval, &mode, &run).await?));
        }
        Ok::<_, String>(results)
    };
    let results = time::timeout(CASE, case)
        .await
        .unwrap_or_else(|_| Err(format!("the case passed {CASE:?}; logs in {logs}")))
        .expect("each wait ends within its limit");
    for (interval, rounds) in results {
        for (metric, side) in [("join", 0), ("leave", 1)] {
            let mut times: Vec<f64> = rounds.iter().map(|round| round[side]).collect();
            times.sort_by(f64::total_cmp);
            let median = times[times.len() / 2];
            let spread = times[times.len() - 1] - times[0];
            say(&format!(
                "RESULT metric=gc_engine_{metric}_seconds value={median:.3} unit=s \
                 spread={spread:.3} interval_s={interval}{}",
                mode.label
            ));
        }
    }
    dir.disable_cleanup(false);
}

/// Runs the mode's rounds at one check interval under steady load, and returns
/// each round's join and leave in seconds, or the round and side whose wait failed.
async fn timed(interval: u64, mode: &Mode, dir: &Path) -> Result<Vec<[f64; 2]>, String> {
    let failure = |round: usize, side: &str, error: String| {
        format!(
            "round {round} at interval {interval} s: the {side} {error}; logs in {}",
            dir.display()
        )
    };
    // The controllers watch the spec's folder and the file's: neither holds a log.
    let (controllers_dir, discovery_dir) = (dir.join("controllers"), dir.join("discovery"));
    for folder in [&controllers_dir, &discovery_dir] {
        std::fs::create_dir(folder).expect("a folder of the run");
    }
    let spec = controllers_dir.join("policy.yaml");
    std::fs::write(&spec, SPEC).expect("the spec file");
    let file = discovery_dir.join("workers.json");

    let workers = Fleet::start(WORKERS, HOLD, dir)
        .await
        .expect("the mock workers");
    let fleet = workers.urls();
    let listed = &fleet[..WORKERS - 1];
    list(&file, listed);
    let seconds = interval.to_string();
    let discovery = [
        OsStr::new("--discovery-provider"),
        OsStr::new("file"),
        OsStr::new("--discovery-file"),
        file.as_os_str(),
        OsStr::new("--discovery-check-interval-secs"),
        OsStr::new(&seconds),
    ];
    let controllers = Controllers::start_with(&spec, Replication::Copying, &discovery)
        .await
        .expect("the controllers start");
    let mut gateway = Gateway::start(
        controllers.standby_address(),
        listed,
        &dir.join("gateway.log"),
    )
    .await
    .expect("a gateway");
    let load = Load::start([gateway.address(); 2], RATE);

    let period = Duration::from_secs(interval);
    let mut arrivals = Arrivals {
        fleet: &workers,
        next: 0,
        engine: WORKERS - 1,
        limit: 4 * period + Duration::from_secs(10),
        quiet: QUIET_INTERVALS * period,
    };
    let mut rounds = Vec::with_capacity(mode.rounds);
    for round in 1..=mode.rounds {
        list(&file, &fleet);
        let joining = Instant::now();
        let joined = arrivals
            .first(joining)
            .await
            .map_err(|error| failure(round, "join", error))?;
        list(&file, listed);
        let leaving = Instant::now();
        let left = arrivals
            .last(joined, leaving)
            .await
            .map_err(|error| failure(round, "leave", error))?;
        // A listing while the removal drains takes the row back, which is no join.
        gateway
            .until_workers(listed, None)
            .await
            .map_err(|error| failure(round, "leave", format!("kept the engine: {error}")))?;
        let times = [after(joining, joined), after(leaving, left)];
        say(&format!(
            "round={round} interval_s={interval} join_s={:.3} leave_s={:.3}{}",
            times[0], times[1], mode.label
        ));
        rounds.push(times);
    }
    let outcomes = load.stop().await;
    arrivals
        .none_on_engine()
        .await
        .map_err(|error| failure(mode.rounds, "leave", error))?;
    let failed = outcomes.failed();
    assert!(
        failed.is_empty(),
        "at interval {interval} s, {} of {} requests failed: {failed:?}; logs in {}",
        failed.len(),
        outcomes.len(),
        dir.display()
    );
    Ok(rounds)
}

/// The fleet's receipts in the order the requests arrived.
struct Arrivals<'a> {
    fleet: &'a Fleet,
    next: usize,
    /// The engine that joins and leaves, by its place in the fleet.
    engine: usize,
    /// The longest wait for a join or a leave, from the rename.
    limit: Duration,
    quiet: Duration,
}

impl Arrivals<'_> {
    /// The next arrival, where it came by `deadline`.
    async fn next_by(&mut self, deadline: Instant) -> Option<(usize, Instant)> {
        let wait = time::Instant::from_std(deadline);
        let arrival = time::timeout_at(wait, self.fleet.arrival(self.next))
            .await
            .ok()
            .filter(|&(_, arrived)| arrived <= deadline)?;
        self.next += 1;
        Some(arrival)
    }

    /// When the first request reached the engine the file listed at `listed`.
    async fn first(&mut self, listed: Instant) -> Result<Instant, String> {
        loop {
            let Some((worker, arrived)) = self.next_by(listed + self.limit).await else {
                return Err(format!("passed its limit of {:?}", self.limit));
            };
            if worker != self.engine {
                continue;
            }
            if arrived < listed {
                return Err(format!(
                    "found a request on the engine {:?} before its listing",
                    listed - arrived
                ));
            }
            return Ok(arrived);
        }
    }

    /// When the last request reached the engine the file stopped listing at
    /// `unlisted`, once a request reached another engine `quiet` after it and
    /// after the rename. `served` is an earlier arrival on it.
    async fn last(&mut self, mut served: Instant, unlisted: Instant) -> Result<Instant, String> {
        let deadline = unlisted + self.limit + self.quiet;
        loop {
            let settled = served.max(unlisted) + self.quiet;
            let Some((worker, arrived)) = self.next_by(deadline).await else {
                return Err(format!(
                    "saw no request past its quiet window of {:?} by {:?} after the rename",
                    self.quiet,
                    deadline - unlisted
                ));
            };
            if worker != self.engine {
                if arrived >= settled {
                    return Ok(served);
                }
                continue;
            }
            if arrived > unlisted + self.limit {
                return Err(format!(
                    "passed its limit of {:?}: a request reached the engine {:?} after the rename",
                    self.limit,
                    arrived - unlisted
                ));
            }
            if arrived >= settled {
                return Err(format!(
                    "found a request on the engine {:?} after its last",
                    arrived - served
                ));
            }
            served = arrived;
        }
    }

    /// Reads the arrivals left once the load stopped: none may be on the engine.
    async fn none_on_engine(&mut self) -> Result<(), String> {
        while let Some((worker, _)) = self.next_by(Instant::now()).await {
            if worker == self.engine {
                return Err("found a request on the engine after its removal".to_owned());
            }
        }
        Ok(())
    }
}

/// Replaces the discovery file whole, so its source never reads half of it.
fn list(file: &Path, urls: &[&str]) {
    let workers: Vec<_> = urls.iter().map(|url| json!({ "url": url })).collect();
    let next = file.with_extension("next");
    std::fs::write(
        &next,
        json!({ "version": 1, "workers": workers }).to_string(),
    )
    .expect("the discovery file's next version");
    std::fs::rename(&next, file).expect("the discovery file");
}

/// Seconds from `from` to `to`, below zero where `to` came first.
fn after(from: Instant, to: Instant) -> f64 {
    match to.checked_duration_since(from) {
        Some(later) => later.as_secs_f64(),
        None => -from.duration_since(to).as_secs_f64(),
    }
}

fn say(line: &str) {
    writeln!(io::stdout().lock(), "{line}").expect("stdout");
}
