//! What a request costs the controller when more gateways share one load:
//! the leader's CPU time for each answered request at 1, 4 and 16 gateways.

use std::{
    fs::File,
    io::{self, Write},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use tokio::{task::JoinSet, time};

use crate::{
    bed::{Controllers, Decisions, Fleet, Gateway, Replication},
    load::Load,
};

/// Each count runs twice, in turned order: 1, 4, 16, 16, 4, 1.
const GATEWAYS: [usize; 3] = [1, 4, 16];
const WORKERS: usize = 16;
/// The spec sets no limit, so no request waits: at 400 a second a worker
/// runs a quarter of a request on average.
const HOLD: Duration = Duration::from_millis(10);
const WARM: Duration = Duration::from_secs(5);
/// A run's controller pair, gateway starts, load drains and stops, with
/// room for a loaded machine.
const STARTS_AND_STOPS: Duration = Duration::from_secs(25);
/// Every count runs the same loads, dealt round its gateways, so that only
/// the gateways differ; each sends at a sixteenth of the rate.
const LOADS: usize = 16;
/// Linux counts a process's CPU time in ticks of 1/100 s on x86 and Arm.
const TICK_NANOS: u64 = 10_000_000;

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

/// The total rate split over the gateways, and the length of the idle and
/// of the loaded window.
struct Mode {
    name: &'static str,
    rate: u32,
    window: Duration,
}

impl Mode {
    fn from_env() -> Self {
        if std::env::var_os("MANY_GATEWAYS_FULL").is_some_and(|full| full == "1") {
            Self {
                name: "full",
                rate: 400,
                window: Duration::from_secs(30),
            }
        } else {
            Self {
                name: "fast",
                // 200 does not split evenly over 16 loads.
                rate: 192,
                window: Duration::from_secs(10),
            }
        }
    }

    fn limit(&self) -> Duration {
        let runs = u32::try_from(2 * GATEWAYS.len()).expect("a small count");
        (WARM + 2 * self.window + STARTS_AND_STOPS) * runs
    }
}

/// One count of gateways over one window: the requests the controller
/// decided, and those the gateways placed without it.
struct Run {
    gateways: usize,
    leader_nanos: u64,
    background_nanos: u64,
    standby_nanos: u64,
    decided: u64,
    alone: u64,
}

impl Run {
    /// A debug build's CPU times are no reading of the optimized controller,
    /// so every row names the build that took it.
    const BUILD: &str = if cfg!(debug_assertions) {
        "debug"
    } else {
        "optimized"
    };
    const HEADER: &str = "build\tgateways\trun\tleader_cpu_ns\tbackground_cpu_ns\tdecided\talone\tcpu_us_a_request\tstandby_cpu_ns";

    /// Charges the requests the controller decided with the leader's CPU
    /// beyond its idle rate over the loaded window. Refuses a run that leaves
    /// them none, so that no cost or ratio read is zero, negative or infinite.
    fn new(
        gateways: usize,
        idle: &Spent,
        loaded: &Spent,
        decided: u64,
        alone: u64,
    ) -> Result<Self, String> {
        let [leader_nanos, standby_nanos] = loaded.nanos;
        // The loaded window also holds the loads' starts and drains. Rounded
        // up, so that a run with only its idle rate left is refused.
        let background_nanos = u64::try_from(
            (u128::from(idle.nanos[0]) * loaded.elapsed.as_nanos())
                .div_ceil(idle.elapsed.as_nanos()),
        )
        .unwrap_or(u64::MAX);
        if decided == 0 || leader_nanos <= background_nanos {
            return Err(format!(
                "{decided} requests decided at {gateways} gateways in {leader_nanos} ns of the leader's CPU, {background_nanos} ns of it at its idle rate"
            ));
        }
        Ok(Self {
            gateways,
            leader_nanos,
            background_nanos,
            standby_nanos,
            decided,
            alone,
        })
    }

    fn micros_a_request(&self) -> f64 {
        (self.leader_nanos - self.background_nanos) as f64 / 1000.0 / self.decided as f64
    }

    fn row(&self, turn: usize) -> String {
        format!(
            "{}\t{}\t{turn}\t{}\t{}\t{}\t{}\t{:.2}\t{}",
            Self::BUILD,
            self.gateways,
            self.leader_nanos,
            self.background_nanos,
            self.decided,
            self.alone,
            self.micros_a_request(),
            self.standby_nanos
        )
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "a measurement of optimized programs: cargo build --release -p smg, then cargo test --release -p smg-grand-central --features controller --test faults many_gateways -- --include-ignored --test-threads=1"]
async fn what_a_request_costs_the_controller_at_1_4_and_16_gateways() {
    let mode = Mode::from_env();
    // Kept whether the case passes or not: it holds the table of runs.
    let mut dir = tempfile::tempdir().expect("a temp dir");
    dir.disable_cleanup(true);
    let logs = dir.path();
    writeln!(
        io::stdout().lock(),
        "MANY_GATEWAYS mode={} build={} rate={} window={:?} logs={}",
        mode.name,
        Run::BUILD,
        mode.rate,
        mode.window,
        logs.display()
    )
    .expect("stdout");
    let runs = time::timeout(mode.limit(), Box::pin(measured(&mode, logs)))
        .await
        .expect("the case ends within its limit");
    // At opt-level 0 the controller's own code slows far more than its
    // system calls, so a debug build checks the case and prints no RESULT line.
    if !cfg!(debug_assertions) {
        results(&runs);
    }
}

fn results(runs: &[Run]) {
    let of = |count| -> [f64; 2] {
        let mut runs = runs.iter().filter(|run| run.gateways == count);
        [(); 2].map(|()| runs.next().expect("two runs a count").micros_a_request())
    };
    let mut out = io::stdout().lock();
    for count in GATEWAYS {
        let [first, second] = of(count);
        let plural = if count == 1 { "gateway" } else { "gateways" };
        writeln!(
            out,
            "RESULT metric=gc_controller_cpu_a_request_at_{count}_{plural} value={:.2} unit=us spread={:.2}",
            f64::midpoint(first, second),
            (first - second).abs()
        )
        .expect("stdout");
    }
    let (one, sixteen) = (of(1), of(16));
    let ratios = [sixteen[0] / one[0], sixteen[1] / one[1]];
    writeln!(
        out,
        "RESULT metric=gc_controller_cost_16_over_1_gateways value={:.3} unit=ratio spread={:.3}",
        f64::midpoint(sixteen[0], sixteen[1]) / f64::midpoint(one[0], one[1]),
        (ratios[0] - ratios[1]).abs()
    )
    .expect("stdout");
}

/// Starts the fleet, then measures each count of gateways in turn, as
/// `GATEWAYS` and then reversed, each run in `logs/run-<n>`. Each run's row
/// goes to `logs/runs.tsv` as the run ends.
async fn measured(mode: &Mode, logs: &Path) -> Vec<Run> {
    let workers = Fleet::start(WORKERS, HOLD, logs)
        .await
        .expect("the mock workers");
    let mut table = File::create(logs.join("runs.tsv")).expect("the table of runs");
    writeln!(table, "{}", Run::HEADER).expect("the table's header");
    let turns = GATEWAYS.into_iter().chain(GATEWAYS.into_iter().rev());
    let mut runs = Vec::with_capacity(2 * GATEWAYS.len());
    for (turn, count) in turns.enumerate() {
        let dir = logs.join(format!("run-{turn}"));
        std::fs::create_dir(&dir).expect("the run's folder");
        let run = run(&workers, count, mode, &dir).await;
        let row = run.row(turn);
        writeln!(table, "{row}").expect("a row of the table");
        writeln!(io::stdout().lock(), "MANY_GATEWAYS {row}").expect("stdout");
        runs.push(run);
    }
    runs
}

/// One run on a controller pair of its own, so that no gateway of an
/// earlier run is still present in its window.
async fn run(workers: &Fleet, count: usize, mode: &Mode, dir: &Path) -> Run {
    // The controllers watch their spec's folder: a gateway's log there would
    // wake the leader at each request.
    let controllers_dir = dir.join("controllers");
    std::fs::create_dir(&controllers_dir).expect("the controllers' folder");
    let spec = controllers_dir.join("policy.yaml");
    std::fs::write(&spec, SPEC).expect("the spec file");
    let controllers = Controllers::start(&spec, Replication::Off)
        .await
        .expect("the controllers start");
    controllers
        .register(&workers.urls())
        .await
        .expect("the registrations");
    let cpu = controllers.pids().map(ProcessCpu::of);
    // Declared after the controllers, the gateways stop first.
    let gateways = started(&controllers, workers, count, dir).await;
    measure(&gateways, &cpu, mode).await
}

/// Warms the gateways, then reads the leader's CPU time over an idle
/// window and over one window of the mode's rate, and the requests the
/// controller decided in it.
async fn measure(gateways: &[Gateway], cpu: &[ProcessCpu; 2], mode: &Mode) -> Run {
    let count = gateways.len();
    let warm = loaded(gateways, mode.rate).await;
    time::sleep(WARM).await;
    answered(warm, count).await;
    // With no request in flight, the reads at both ends of the window
    // count the same requests.
    let decided_before = decisions(gateways).await;
    // The leader's load polls and lease renewals, which no request causes.
    let at_rest = Reading::of(cpu);
    time::sleep(mode.window).await;
    let before = Reading::of(cpu);
    let measured = loaded(gateways, mode.rate).await;
    time::sleep(mode.window).await;
    let by_load = answered(measured, count).await;
    let after = Reading::of(cpu);
    let decided_after = decisions(gateways).await;

    let share = u64::from(mode.rate) * mode.window.as_secs() / LOADS as u64;
    for (load, &answered) in by_load.iter().enumerate() {
        assert!(
            answered * 100 >= share * 95,
            "load {load} at {count} gateways: {answered} of the {share} requests it sends in a window"
        );
    }
    let (mut decided, mut alone) = (0, 0);
    for (gateway, (start, end)) in decided_before.iter().zip(&decided_after).enumerate() {
        let by_controller = end.by_controller() - start.by_controller();
        let by_itself = end.alone() - start.alone();
        // `loaded` deals the loads round the gateways in order.
        let dealt: u64 = by_load.iter().skip(gateway).step_by(count).sum();
        assert_eq!(
            by_controller + by_itself,
            dealt,
            "each request at gateway {gateway} of {count} decided once"
        );
        decided += by_controller;
        alone += by_itself;
    }
    let answered: u64 = by_load.iter().sum();
    // A gateway places a request itself when the controller's answer comes
    // late; the leader's CPU is divided by the requests it decided.
    assert!(
        alone * 1000 <= answered,
        "{alone} of {answered} requests at {count} gateways placed without the controller"
    );
    Run::new(
        count,
        &at_rest.until(&before),
        &before.until(&after),
        decided,
        alone,
    )
    .expect("a run that leaves its requests some of the leader's CPU")
}

/// Both controllers' CPU time at one moment, the leader's first.
struct Reading {
    nanos: [u64; 2],
    at: Instant,
}

impl Reading {
    fn of(cpu: &[ProcessCpu; 2]) -> Self {
        Self {
            nanos: cpu.each_ref().map(ProcessCpu::nanos),
            at: Instant::now(),
        }
    }

    fn until(&self, end: &Self) -> Spent {
        Spent {
            nanos: std::array::from_fn(|replica| {
                end.nanos[replica]
                    .checked_sub(self.nanos[replica])
                    .expect("a process's CPU time only grows")
            }),
            elapsed: end.at - self.at,
        }
    }
}

/// The CPU time both controllers spent between two readings, and the time
/// between them.
struct Spent {
    nanos: [u64; 2],
    elapsed: Duration,
}

/// Starts `count` gateways under the controllers, one at a time, each
/// logging to `<dir>/gateway-<n>.log`.
async fn started(
    controllers: &Controllers,
    workers: &Fleet,
    count: usize,
    dir: &Path,
) -> Vec<Gateway> {
    let at = controllers.standby_address();
    let fleet = workers.urls();
    let mut gateways = Vec::with_capacity(count);
    for n in 0..count {
        let log = dir.join(format!("gateway-{n}.log"));
        gateways.push(Gateway::start(at, &fleet, &log).await.expect("a gateway"));
    }
    gateways
}

/// `LOADS` loads at an even share of `rate`, dealt round the gateways and
/// started one send apart so that their sends interleave evenly.
async fn loaded(gateways: &[Gateway], rate: u32) -> Vec<Load> {
    let loads = u32::try_from(LOADS).expect("a small count");
    assert_eq!(
        rate % loads,
        0,
        "{rate} a second splits evenly over {loads} loads"
    );
    let mut starts = time::interval(Duration::from_secs(1) / rate);
    let mut started = Vec::with_capacity(LOADS);
    for gateway in gateways.iter().cycle().take(LOADS) {
        starts.tick().await;
        // The fleet's workers need the request's number, which `Load::through` does not send.
        started.push(Load::start([gateway.address(); 2], rate / loads));
    }
    started
}

/// Stops the loads at once and counts each one's requests, in the loads'
/// order, once all are answered.
async fn answered(loads: Vec<Load>, count: usize) -> Vec<u64> {
    let mut stopping = JoinSet::new();
    for (n, load) in loads.into_iter().enumerate() {
        stopping.spawn(async move { (n, load.stop().await) });
    }
    let mut answered = vec![0; stopping.len()];
    while let Some(stopped) = stopping.join_next().await {
        let (n, outcomes) = stopped.expect("a load's stop");
        let failed = outcomes.failed();
        assert!(
            failed.is_empty(),
            "{} of {} requests failed at {count} gateways, the first: {:?}",
            failed.len(),
            outcomes.len(),
            failed.first()
        );
        answered[n] = outcomes.len() as u64;
    }
    answered
}

async fn decisions(gateways: &[Gateway]) -> Vec<Decisions> {
    let mut decisions = Vec::with_capacity(gateways.len());
    for gateway in gateways {
        decisions.push(gateway.decisions().await.expect("a gateway's metrics"));
    }
    decisions
}

/// The CPU time of a controller process, its exited threads included.
struct ProcessCpu {
    stat: PathBuf,
}

impl ProcessCpu {
    fn of(pid: u32) -> Self {
        Self {
            stat: PathBuf::from(format!("/proc/{pid}/stat")),
        }
    }

    fn nanos(&self) -> u64 {
        let stat = std::fs::read_to_string(&self.stat).expect("the controller's stat");
        cpu_ticks(&stat).expect("the controller's CPU time") * TICK_NANOS
    }
}

/// `utime` plus `stime` of a `/proc/<pid>/stat` line, which keep the time
/// of threads that ended. An exited child keeps a readable line, its times
/// frozen, until the bed reaps it.
fn cpu_ticks(stat: &str) -> Result<u64, String> {
    // The command's name may hold spaces and parentheses; the state follows it.
    let (_, fields) = stat.rsplit_once(") ").ok_or("no command name")?;
    let mut fields = fields.split(' ');
    if let Some(state @ ("Z" | "X")) = fields.next() {
        return Err(format!("the process has exited (state {state})"));
    }
    fields
        .skip(10)
        .take(2)
        .map(|ticks| {
            ticks
                .parse::<u64>()
                .map_err(|error| format!("{ticks}: {error}"))
        })
        .sum()
}

#[test]
fn a_stat_line_gives_the_cpu_time_of_a_running_process_only() {
    let line = |name: &str, state: &str| {
        format!("7 ({name}) {state} 1 7 7 0 -1 4194560 900 0 0 0 30 12 0 0 20 0 9 0 100 0 0")
    };
    for (name, state, ticks) in [
        ("smg-grand-centr", "S", Some(42)),
        ("a ) Z b", "R", Some(42)),
        ("smg-grand-centr", "Z", None),
        ("smg-grand-centr", "X", None),
    ] {
        assert_eq!(
            cpu_ticks(&line(name, state)).ok(),
            ticks,
            "{name} in state {state}"
        );
    }
}

#[test]
fn a_row_names_the_build_that_took_it() {
    let idle = Spent {
        nanos: [0; 2],
        elapsed: Duration::from_secs(1),
    };
    let loaded = Spent {
        nanos: [1_000_000; 2],
        elapsed: Duration::from_secs(1),
    };
    let row = Run::new(1, &idle, &loaded, 1, 0).expect("a run").row(0);
    assert_eq!(row.split('\t').next(), Some(Run::BUILD));
    assert_eq!(Run::HEADER.split('\t').count(), row.split('\t').count());
    assert!(Run::HEADER.starts_with("build\t"));
}

#[test]
fn a_run_charges_its_requests_the_leaders_cpu_beyond_its_idle_rate() {
    let spent = |cpu_millis: u64, window_millis: u64| Spent {
        nanos: [cpu_millis * 1_000_000, 0],
        elapsed: Duration::from_millis(window_millis),
    };
    let idle = spent(200, 10_000);
    let cases = [
        (spent(400, 10_000), 1_000, Some(200.0)),
        // A quarter longer than the idle window, a quarter more at its rate.
        (spent(450, 12_500), 1_000, Some(200.0)),
        (spent(200, 10_000), 1_000, None),
        (spent(150, 10_000), 1_000, None),
        // The idle rate over a window a fortieth longer, not a nanosecond less.
        (spent(205, 10_250), 1_000, None),
        (spent(400, 10_000), 0, None),
    ];
    let costs: Vec<_> = cases
        .iter()
        .map(|(loaded, decided, _)| {
            Run::new(1, &idle, loaded, *decided, 0)
                .ok()
                .map(|run| run.micros_a_request())
        })
        .collect();
    let expected: Vec<_> = cases.iter().map(|&(_, _, cost)| cost).collect();
    assert_eq!(costs, expected);
}
