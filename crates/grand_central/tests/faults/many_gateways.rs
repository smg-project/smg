//! What a request costs the controller when more gateways share one load:
//! the leader's CPU time for each answered request at 1, 4 and 16 gateways.

use std::{
    fmt::Write as _,
    io::{self, Write},
    path::{Path, PathBuf},
    time::Duration,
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

/// The total rate split over the gateways, the measured window, and the
/// time the whole case may take.
struct Mode {
    name: &'static str,
    rate: u32,
    window: Duration,
    limit: Duration,
}

impl Mode {
    fn from_env() -> Self {
        if std::env::var_os("MANY_GATEWAYS_FAST").is_some_and(|fast| fast == "1") {
            Self {
                name: "fast",
                // 200 does not split evenly over 16 gateways.
                rate: 192,
                window: Duration::from_secs(10),
                limit: Duration::from_secs(120),
            }
        } else {
            Self {
                name: "full",
                rate: 400,
                window: Duration::from_secs(30),
                limit: Duration::from_secs(360),
            }
        }
    }
}

/// One count of gateways over one window: the requests the controller
/// decided, and those the gateways placed without it.
struct Run {
    gateways: usize,
    leader_nanos: u64,
    standby_nanos: u64,
    decided: u64,
    alone: u64,
}

impl Run {
    fn micros_a_request(&self) -> f64 {
        self.leader_nanos as f64 / 1000.0 / self.decided as f64
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs the smg program: cargo build -p smg"]
async fn what_a_request_costs_the_controller_at_1_4_and_16_gateways() {
    let mode = Mode::from_env();
    // Kept whether the case passes or not: it holds the table of runs.
    let mut dir = tempfile::tempdir().expect("a temp dir");
    dir.disable_cleanup(true);
    let logs = dir.path();
    writeln!(
        io::stdout().lock(),
        "MANY_GATEWAYS mode={} rate={} window={:?} logs={}",
        mode.name,
        mode.rate,
        mode.window,
        logs.display()
    )
    .expect("stdout");
    let runs = time::timeout(mode.limit, measured(&mode, logs))
        .await
        .expect("the case ends within its limit");

    let mut table =
        "gateways\trun\tleader_cpu_ns\tdecided\talone\tcpu_us_a_request\tstandby_cpu_ns\n"
            .to_owned();
    for (turn, run) in runs.iter().enumerate() {
        writeln!(
            table,
            "{}\t{}\t{}\t{}\t{}\t{:.2}\t{}",
            run.gateways,
            turn,
            run.leader_nanos,
            run.decided,
            run.alone,
            run.micros_a_request(),
            run.standby_nanos
        )
        .expect("a table row");
    }
    std::fs::write(logs.join("runs.tsv"), table).expect("the table of runs");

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
/// `GATEWAYS` and then reversed, each run in `logs/run-<n>`.
async fn measured(mode: &Mode, logs: &Path) -> Vec<Run> {
    let workers = Fleet::start(WORKERS, HOLD, logs)
        .await
        .expect("the mock workers");
    let turns = GATEWAYS.into_iter().chain(GATEWAYS.into_iter().rev());
    let mut runs = Vec::with_capacity(2 * GATEWAYS.len());
    for (turn, count) in turns.enumerate() {
        let dir = logs.join(format!("run-{turn}"));
        std::fs::create_dir(&dir).expect("the run's folder");
        runs.push(run(&workers, count, mode, &dir).await);
    }
    runs
}

/// One run on a controller pair of its own, so that no gateway of an
/// earlier run is still present in its window.
async fn run(workers: &Fleet, count: usize, mode: &Mode, dir: &Path) -> Run {
    let spec = dir.join("policy.yaml");
    std::fs::write(&spec, SPEC).expect("the spec file");
    let controllers = Controllers::start(&spec, Replication::Off)
        .await
        .expect("the controllers start");
    controllers
        .register(&workers.urls())
        .await
        .expect("the registrations");
    let (leader, standby) = controllers.ids();
    let cpu = [leader, standby].map(ProcessCpu::of_controller);
    // Declared after the controllers, the gateways stop first.
    let gateways = started(&controllers, workers, count, dir).await;
    measure(&gateways, &cpu, mode).await
}

/// Warms the gateways, then reads the leader's CPU time over one window
/// of the mode's rate and the requests the controller decided in it.
async fn measure(gateways: &[Gateway], cpu: &[ProcessCpu; 2], mode: &Mode) -> Run {
    let count = gateways.len();
    let warm = loaded(gateways, mode.rate).await;
    time::sleep(WARM).await;
    answered(warm, count).await;
    // With no request in flight, the reads at both ends of the window
    // count the same requests.
    let decided_before = decisions(gateways).await;
    let cpu_before = cpu.each_ref().map(ProcessCpu::nanos);
    let measured = loaded(gateways, mode.rate).await;
    time::sleep(mode.window).await;
    let answered = answered(measured, count).await;
    let cpu_after = cpu.each_ref().map(ProcessCpu::nanos);
    let decided_after = decisions(gateways).await;

    let sent = u64::from(mode.rate) * mode.window.as_secs();
    assert!(
        answered * 100 >= sent * 95,
        "{answered} of the {sent} requests the rate sends in a window at {count} gateways"
    );
    let (mut decided, mut alone) = (0, 0);
    for (start, end) in decided_before.iter().zip(&decided_after) {
        decided += end.by_controller() - start.by_controller();
        alone += end.alone() - start.alone();
    }
    assert_eq!(
        decided + alone,
        answered,
        "each answered request decided once at {count} gateways"
    );
    // A gateway places a request itself when the controller's answer comes
    // late; the leader's CPU is divided by the requests it decided.
    assert!(
        alone * 1000 <= answered,
        "{alone} of {answered} requests at {count} gateways placed without the controller"
    );
    let [leader_nanos, standby_nanos] = [0, 1].map(|replica| {
        cpu_after[replica]
            .checked_sub(cpu_before[replica])
            .expect("a process's CPU time only grows")
    });
    assert!(
        leader_nanos > 0,
        "the leader ran no CPU at {count} gateways"
    );
    Run {
        gateways: count,
        leader_nanos,
        standby_nanos,
        decided,
        alone,
    }
}

/// Starts `count` gateways under the controllers at once, each logging to
/// `<dir>/gateway-<n>.log`.
async fn started(
    controllers: &Controllers,
    workers: &Fleet,
    count: usize,
    dir: &Path,
) -> Vec<Gateway> {
    let at = controllers.standby_address();
    let mut starting = JoinSet::new();
    for n in 0..count {
        let urls: Vec<String> = workers.urls().into_iter().map(str::to_owned).collect();
        let log = dir.join(format!("gateway-{n}.log"));
        starting.spawn(async move {
            let fleet: Vec<&str> = urls.iter().map(String::as_str).collect();
            Gateway::start(at, &fleet, &log).await
        });
    }
    let mut gateways = Vec::with_capacity(count);
    while let Some(started) = starting.join_next().await {
        gateways.push(started.expect("a gateway's start").expect("a gateway"));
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

/// Stops the loads at once and counts their requests once all are answered.
async fn answered(loads: Vec<Load>, count: usize) -> u64 {
    let mut stopping = JoinSet::new();
    for load in loads {
        stopping.spawn(load.stop());
    }
    let mut answered = 0;
    while let Some(stopped) = stopping.join_next().await {
        let outcomes = stopped.expect("a load's stop");
        let failed = outcomes.failed();
        assert!(
            failed.is_empty(),
            "{} of {} requests failed at {count} gateways, the first: {:?}",
            failed.len(),
            outcomes.len(),
            failed.first()
        );
        answered += outcomes.len() as u64;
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
    /// The child of this test started with `--controller-id <id>`.
    fn of_controller(id: &str) -> Self {
        let flag = format!("--controller-id\0{id}\0");
        let parent = std::process::id().to_string();
        let process = std::fs::read_dir("/proc")
            .expect("the processes")
            .filter_map(Result::ok)
            .map(|process| process.path())
            .find(|process| {
                std::fs::read(process.join("cmdline"))
                    .is_ok_and(|line| line.windows(flag.len()).any(|part| part == flag.as_bytes()))
                    && std::fs::read_to_string(process.join("stat"))
                        .is_ok_and(|stat| fields(&stat).nth(1) == Some(parent.as_str()))
            })
            .expect("the controller's process");
        Self {
            stat: process.join("stat"),
        }
    }

    fn nanos(&self) -> u64 {
        let stat = std::fs::read_to_string(&self.stat).expect("the controller's stat");
        // `utime` and `stime`, which keep the time of threads that ended.
        let ticks: u64 = fields(&stat)
            .skip(11)
            .take(2)
            .map(|ticks| ticks.parse::<u64>().expect("a count of ticks"))
            .sum();
        ticks * TICK_NANOS
    }
}

/// The fields of a `/proc/<pid>/stat` line after the command's name, which
/// may hold spaces: the state first, then the parent's pid.
fn fields(stat: &str) -> impl Iterator<Item = &str> {
    stat.rsplit_once(") ")
        .map(|(_, fields)| fields)
        .unwrap_or_default()
        .split(' ')
}
