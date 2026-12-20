//! Two rules differ from the gateway: LeastRequests uses the final minimum, not the running one,
//! and `f32` scores lose microsecond resolution beyond about 16 s of wait.
#![expect(clippy::expect_used, reason = "tests that stop on a broken setup")]

use smg_grand_central::{
    document::PolicySpec,
    engine::{
        Candidate, Constraints, Engine, LoadRow, PoolFacts, RequestFacts, Role, Scratch, WorkerId,
    },
    policies::power_of_two::PowerOfTwoMetric::{self, ExpectedWait, LeastRequests, Requests},
};

const DRAWS: u32 = 6_000;

/// Throughput is in tokens per second. Zero means the worker supplied no rate.
#[derive(Clone, Copy)]
struct Report {
    running: u32,
    throughput: u32,
}

#[derive(Clone, Copy)]
struct Worker {
    in_flight: u32,
    report: Option<Report>,
}

const fn reporting(in_flight: u32, throughput: u32) -> Worker {
    Worker {
        in_flight,
        report: Some(Report {
            running: in_flight,
            throughput,
        }),
    }
}

fn form(metric: PowerOfTwoMetric) -> Engine {
    PolicySpec::power_of_two(metric)
        .expect("the preset's form")
        .validate()
        .expect("the form validates")
}

fn counts(metric: PowerOfTwoMetric, workers: &[Worker], prompt_tokens: u32) -> Vec<u32> {
    let engine = form(metric);
    let clock = 1_000;
    let pool: Vec<Candidate> = workers
        .iter()
        .enumerate()
        .map(|(i, worker)| {
            let mut row = Candidate::default();
            row.position = i as u32;
            row.id = WorkerId(1_000 + i as u64);
            row.key = 1_000 + i as u32;
            row.role = Role::Prefill;
            row.health.healthy = true;
            row.in_flight = worker.in_flight;
            row.load = worker.report.map(|report| {
                let mut load = LoadRow::default();
                load.running = report.running;
                load.live_rate = report.throughput;
                load
            });
            row.load_sampled_at_micros = clock;
            row
        })
        .collect();
    let mut pool_facts = PoolFacts::default();
    pool_facts.pool_size = pool.len() as u32;
    pool_facts.generation = 1;
    let mut scratch = Scratch::new();
    let mut counts = vec![0u32; pool.len()];
    for seed in 1..=u64::from(DRAWS) {
        let mut facts = RequestFacts::default();
        facts.model = "m";
        facts.prompt_tokens = prompt_tokens;
        facts.seed = seed;
        facts.now_micros = clock + seed * 1_000;
        let decision = engine.decide(
            &facts,
            &pool_facts,
            &pool,
            &Constraints::default(),
            &mut scratch,
        );
        let pick = decision.pick().expect("a pick");
        counts[pick.targets.first().expect("a target").position as usize] += 1;
    }
    counts
}

fn one_distribution(here: &[u32], recorded: &[u32]) -> bool {
    let share = |count: u32| f64::from(count) / f64::from(DRAWS);
    here.len() == recorded.len()
        && here.iter().zip(recorded).all(|(&a, &b)| {
            if a == 0 || b == 0 {
                return a == b;
            }
            let (a, b) = (share(a), share(b));
            let p = (a + b) / 2.0;
            (a - b).abs() <= 4.0 * (2.0 * p * (1.0 - p) / f64::from(DRAWS)).sqrt()
        })
}

fn hold(
    pool: &str,
    workers: &[Worker],
    prompt_tokens: u32,
    recorded: [(PowerOfTwoMetric, &[u32]); 3],
) {
    let mut parted = Vec::new();
    for (metric, recorded) in recorded {
        let here = counts(metric, workers, prompt_tokens);
        if !one_distribution(&here, recorded) {
            parted.push(format!("{metric:?}: recorded {recorded:?}, here {here:?}"));
        }
    }
    assert!(parted.is_empty(), "{pool}:\n{}", parted.join("\n"));
}

#[test]
fn a_fast_worker_passed_over_lifts_no_worker_without_a_report() {
    let workers = [
        reporting(1, 100),
        Worker {
            in_flight: 1,
            report: None,
        },
        reporting(5, 100_000),
    ];
    hold(
        "a fast peer of a higher count",
        &workers,
        0,
        [
            (LeastRequests, &[6000, 0, 0]),
            (Requests, &[3968, 2032, 0]),
            (ExpectedWait, &[1985, 0, 4015]),
        ],
    );
}

#[test]
fn a_slow_worker_passed_over_changes_nothing_either() {
    let workers = [
        reporting(1, 100),
        Worker {
            in_flight: 1,
            report: None,
        },
        reporting(5, 100),
    ];
    hold(
        "a slow peer of a higher count",
        &workers,
        0,
        [
            (LeastRequests, &[6000, 0, 0]),
            (Requests, &[3976, 2024, 0]),
            (ExpectedWait, &[3966, 0, 2034]),
        ],
    );
}

#[test]
fn a_missing_rate_stands_in_from_the_workers_compared() {
    let workers = [reporting(1, 0), reporting(1, 100), reporting(5, 100_000)];
    hold(
        "a worker with no rate beside a rated one and a fast peer",
        &workers,
        0,
        [
            (LeastRequests, &[2953, 3047, 0]),
            (Requests, &[2957, 3043, 0]),
            (ExpectedWait, &[3034, 951, 2015]),
        ],
    );
}

#[test]
fn waits_within_a_microsecond_are_one_tie_and_drawn() {
    let workers = [reporting(1, 100_000), reporting(1, 100_001)];
    hold(
        "two workers a tenth of a microsecond apart",
        &workers,
        512,
        [
            (LeastRequests, &[3062, 2938]),
            (Requests, &[2968, 3032]),
            (ExpectedWait, &[2971, 3029]),
        ],
    );
}

#[test]
fn waits_further_apart_are_no_tie() {
    let workers = [reporting(1, 100_000), reporting(1, 110_000)];
    hold(
        "two workers hundreds of microseconds apart",
        &workers,
        512,
        [
            (LeastRequests, &[0, 6000]),
            (Requests, &[0, 6000]),
            (ExpectedWait, &[0, 6000]),
        ],
    );
}

#[test]
fn a_chain_of_waits_is_drawn_within_a_microsecond_of_the_least() {
    let workers = [
        reporting(1, 100_008),
        reporting(1, 100_000),
        reporting(1, 100_012),
        reporting(1, 100_004),
    ];
    hold(
        "four workers four tenths of a microsecond apart",
        &workers,
        512,
        [
            // The shares of this crate's rule, not a recorded row.
            (LeastRequests, &[2000, 0, 2000, 2000]),
            (Requests, &[1444, 992, 2031, 1533]),
            (ExpectedWait, &[1469, 1026, 2039, 1466]),
        ],
    );
}
