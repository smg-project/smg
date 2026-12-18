//! An engine listed at the controller's discovery file and taken off it again,
//! timed from each rename of the file to the first and the last request the
//! gateway places on it. The engine is unlisted at its first request, so its
//! leave can overlap the end of its join. `SMG_GC_FAULTS_FAST` runs one round
//! at the least interval.

use std::{
    ffi::OsStr,
    future::{ready, Future},
    io::{self, Write},
    path::Path,
    time::{Duration, Instant},
};

use serde_json::json;
use tokio::time;

use crate::{
    bed::{Controllers, Fleet, Gateway, Replication},
    load::{Load, REQUEST_WAIT},
    replicas::ROOM,
};

/// Two engines stay listed; the last of the fleet joins and leaves.
const WORKERS: usize = 3;
const HOLD: Duration = Duration::from_millis(10);
/// One request every 20 ms.
const RATE: u32 = 50;
/// No request may reach the engine this many check intervals after its last.
const QUIET_INTERVALS: u32 = 3;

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

    /// Every start and every wait of every round at its limit, so the wait
    /// that fails names its round and side. A start is two replica binds, the
    /// leader's term, their agreement and the gateway's readiness.
    fn limit(&self) -> Duration {
        let rounds = u32::try_from(self.rounds).expect("a few rounds");
        self.intervals
            .iter()
            .map(|&interval| {
                let period = Duration::from_secs(interval);
                let round = 2 * wait_limit(period) + QUIET_INTERVALS * period + ROOM + REQUEST_WAIT;
                5 * ROOM + rounds * round
            })
            .sum()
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
    let limit = mode.limit();
    let results = time::timeout(limit, Box::pin(case))
        .await
        .unwrap_or_else(|_| Err(format!("the case passed {limit:?}; logs in {logs}")))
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

    let mut arrivals = Arrivals::new(&workers, WORKERS - 1, Duration::from_secs(interval));
    let mut rounds = Vec::with_capacity(mode.rounds);
    for round in 1..=mode.rounds {
        // Each round's requests are all answered before the next listing, so
        // none the gateway placed on the engine's old row arrives as a join.
        let load = Load::start([gateway.address(); 2], RATE);
        let joining = list(&file, &fleet);
        let joined = arrivals
            .first(joining)
            .await
            .map_err(|error| failure(round, "join", error))?;
        let leaving = list(&file, listed);
        let left = arrivals
            .last(joined, leaving)
            .await
            .map_err(|error| failure(round, "leave", error))?;
        // A listing while the removal drains takes the row back, which is no join.
        gateway
            .until_workers(listed, None)
            .await
            .map_err(|error| failure(round, "leave", format!("kept the engine: {error}")))?;
        let outcomes = load.stop().await;
        arrivals
            .none_on_engine(Instant::now())
            .await
            .map_err(|error| failure(round, "leave", error))?;
        let failed = outcomes.failed();
        if !failed.is_empty() {
            let error = format!("failed {} of {}: {failed:?}", failed.len(), outcomes.len());
            return Err(failure(round, "round's requests", error));
        }
        let times = [after(joining, joined), after(leaving, left)];
        say(&format!(
            "round={round} interval_s={interval} join_s={:.3} leave_s={:.3}{}",
            times[0], times[1], mode.label
        ));
        rounds.push(times);
    }
    Ok(rounds)
}

/// The longest wait for a join or a leave, from the rename.
fn wait_limit(period: Duration) -> Duration {
    4 * period + Duration::from_secs(10)
}

/// Where the arrivals are read: the fleet's receipts, or a table in a test.
trait Source {
    /// The `slot`th arrival, by its worker's place in the fleet, where it came by `by`.
    fn arrival_by(
        &self,
        slot: usize,
        by: Instant,
    ) -> impl Future<Output = Option<(usize, Instant)>>;
}

impl Source for Fleet {
    async fn arrival_by(&self, slot: usize, by: Instant) -> Option<(usize, Instant)> {
        time::timeout_at(time::Instant::from_std(by), self.arrival(slot))
            .await
            .ok()
            .filter(|&(_, arrived)| arrived <= by)
    }
}

impl Source for [(usize, Instant)] {
    fn arrival_by(
        &self,
        slot: usize,
        by: Instant,
    ) -> impl Future<Output = Option<(usize, Instant)>> {
        ready(
            self.get(slot)
                .copied()
                .filter(|&(_, arrived)| arrived <= by),
        )
    }
}

/// The fleet's arrivals in the order they came.
struct Arrivals<'a, S: ?Sized> {
    source: &'a S,
    next: usize,
    /// The engine that joins and leaves, by its place in the fleet.
    engine: usize,
    limit: Duration,
    quiet: Duration,
    /// One check interval: a timed window with no arrival anywhere for as long
    /// had no load, so it proves nothing.
    stall: Duration,
    /// The last arrival in the timed window, or its start; none outside one.
    latest: Option<Instant>,
}

impl<'a, S: Source + ?Sized> Arrivals<'a, S> {
    fn new(source: &'a S, engine: usize, period: Duration) -> Self {
        Self {
            source,
            next: 0,
            engine,
            limit: wait_limit(period),
            quiet: QUIET_INTERVALS * period,
            stall: period,
            latest: None,
        }
    }

    /// The next arrival, where it came by `deadline`.
    async fn next_by(&mut self, deadline: Instant) -> Result<Option<(usize, Instant)>, String> {
        let by = self
            .latest
            .map_or(deadline, |latest| deadline.min(latest + self.stall));
        let Some((worker, arrived)) = self.source.arrival_by(self.next, by).await else {
            if by < deadline {
                return Err(format!("saw no request anywhere for {:?}", self.stall));
            }
            return Ok(None);
        };
        self.next += 1;
        self.latest = self.latest.map(|latest| latest.max(arrived));
        Ok(Some((worker, arrived)))
    }

    /// When the first request reached the engine the file listed at `listed`.
    async fn first(&mut self, listed: Instant) -> Result<Instant, String> {
        self.latest = Some(listed);
        loop {
            let Some((worker, arrived)) = self.next_by(listed + self.limit).await? else {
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
    /// after the rename. `served` is the latest arrival read, on the engine.
    async fn last(&mut self, mut served: Instant, unlisted: Instant) -> Result<Instant, String> {
        self.latest = Some(served);
        let deadline = unlisted + self.limit + self.quiet;
        loop {
            let settled = served.max(unlisted) + self.quiet;
            let Some((worker, arrived)) = self.next_by(deadline).await? else {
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

    /// Reads the arrivals left by `drained`, once the load stopped: none may be
    /// on the engine.
    async fn none_on_engine(&mut self, drained: Instant) -> Result<(), String> {
        self.latest = None;
        while let Some((worker, _)) = self.next_by(drained).await? {
            if worker == self.engine {
                return Err("found a request on the engine after its removal".to_owned());
            }
        }
        Ok(())
    }
}

/// Replaces the discovery file whole, so its source never reads half of it,
/// and returns when the new version took its place, or just before.
fn list(file: &Path, urls: &[&str]) -> Instant {
    let workers: Vec<_> = urls.iter().map(|url| json!({ "url": url })).collect();
    let next = file.with_extension("next");
    std::fs::write(
        &next,
        json!({ "version": 1, "workers": workers }).to_string(),
    )
    .expect("the discovery file's next version");
    let listed = Instant::now();
    std::fs::rename(&next, file).expect("the discovery file");
    listed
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

/// Worker 2 is the engine, under a 1 s interval: a 14 s limit, a 3 s quiet window.
#[tokio::test]
async fn a_round_is_timed_only_on_its_own_steady_arrivals() {
    enum Wait {
        Join,
        Leave,
        /// The leave, then the drain on the same cursor.
        LeaveThenDrain,
        Drain,
    }
    let survivors = |from: u64, to: u64| -> Vec<(usize, u64)> {
        (from..=to).step_by(100).map(|ms| (0, ms)).collect()
    };
    let rows = [
        (
            "the join is the engine's first request after its listing",
            Wait::Join,
            vec![survivors(900, 1_400), vec![(2, 1_150)]],
            Ok(1_150),
        ),
        (
            "a request on the engine before its listing fails the join",
            Wait::Join,
            vec![survivors(900, 1_400), vec![(2, 950)]],
            Err("before its listing"),
        ),
        (
            "a stalled load fails the join",
            Wait::Join,
            vec![survivors(900, 1_000), vec![(0, 2_100), (2, 2_150)]],
            Err("no request anywhere"),
        ),
        (
            "no request on the engine by its limit fails the join",
            Wait::Join,
            vec![survivors(900, 15_100)],
            Err("passed its limit"),
        ),
        (
            "the leave is the engine's last request once others served a quiet window",
            Wait::Leave,
            vec![survivors(1_200, 4_400), vec![(2, 1_300)]],
            Ok(1_300),
        ),
        (
            "a stalled load proves no quiet window",
            Wait::Leave,
            vec![vec![(2, 1_300), (0, 1_400), (0, 5_400)]],
            Err("no request anywhere"),
        ),
        (
            "a request on the engine after its quiet window fails the leave",
            Wait::Leave,
            vec![survivors(1_200, 4_200), vec![(2, 1_300), (2, 4_350)]],
            Err("after its last"),
        ),
        (
            "an engine still served past its limit fails the leave",
            Wait::Leave,
            vec![(1_200..=15_400).step_by(100).map(|ms| (2, ms)).collect()],
            Err("passed its limit"),
        ),
        (
            "a request on the engine once the load stopped fails the drain",
            Wait::Drain,
            vec![vec![(0, 4_500), (2, 4_600)]],
            Err("after its removal"),
        ),
        (
            "a request on the engine long after the quiet window fails the drain after a leave",
            Wait::LeaveThenDrain,
            vec![survivors(1_200, 4_400), vec![(2, 1_300), (2, 6_000)]],
            Err("after its removal"),
        ),
        (
            "the drain reads past a gap, the load being stopped",
            Wait::Drain,
            vec![vec![(0, 1_300), (1, 4_500)]],
            Ok(0),
        ),
    ];
    let (listed, served, unlisted, drained) = (1_000, 1_150, 1_200, 8_000);
    let base = Instant::now();
    let at = |ms: u64| base + Duration::from_millis(ms);
    for (name, wait, parts, expected) in rows {
        let mut table = parts.concat();
        table.sort_by_key(|&(_, ms)| ms);
        let table: Vec<_> = table
            .into_iter()
            .map(|(worker, ms)| (worker, at(ms)))
            .collect();
        let mut arrivals = Arrivals::new(table.as_slice(), 2, Duration::from_secs(1));
        let outcome = match wait {
            Wait::Join => arrivals.first(at(listed)).await,
            Wait::Leave => arrivals.last(at(served), at(unlisted)).await,
            Wait::LeaveThenDrain => match arrivals.last(at(served), at(unlisted)).await {
                Ok(_) => arrivals.none_on_engine(at(drained)).await.map(|()| base),
                Err(error) => Err(error),
            },
            Wait::Drain => arrivals.none_on_engine(at(drained)).await.map(|()| base),
        }
        .map(|found| found.duration_since(base));
        let holds = match (&outcome, expected) {
            (Ok(found), Ok(ms)) => *found == Duration::from_millis(ms),
            (Err(error), Err(part)) => error.contains(part),
            _ => false,
        };
        assert!(holds, "{name}: {outcome:?}");
    }
}
