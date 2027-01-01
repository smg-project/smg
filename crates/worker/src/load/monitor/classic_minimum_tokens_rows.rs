//! Records the gateway's minimum-tokens rank rows; run ignored with CLASSIC_ROWS_OUT and
//! CLASSIC_ROWS_COMMIT set, and Grand Central replays them from
//! `crates/grand_central/tests/classic/sheets`. Run: `CLASSIC_ROWS_OUT=<dir>
//! CLASSIC_ROWS_COMMIT=<commit> cargo test -p smg-worker --all-features --lib
//! load::monitor::classic_minimum_tokens_rows -- --ignored --nocapture`.

use std::{fs, path::PathBuf};

use serde::Serialize;

use super::*;
use crate::{
    identity::basic::WorkerType,
    model_card::ModelCard,
    test_support::{BasicWorkerBuilder, LoadReaders, WorkerRegistry},
    worker::{HealthCheckConfig, WorkerStatus},
};

const URL: &str = "http://w0:8000";
const MODEL: &str = "m";

#[derive(Clone, Copy, Serialize)]
struct Figures {
    used: u32,
    capacity: u32,
    resident: Option<u32>,
}

const fn rank(used: u32) -> Option<Figures> {
    held(used, used)
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "an entry of a poll's answer: `None` is a rank the answer omits"
)]
const fn held(used: u32, resident: u32) -> Option<Figures> {
    Some(Figures {
        used,
        capacity: 8_192,
        resident: Some(resident),
    })
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "an entry of a poll's answer: `None` is a rank the answer omits"
)]
const fn bare(used: u32) -> Option<Figures> {
    Some(Figures {
        used,
        capacity: 0,
        resident: Some(used),
    })
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "an entry of a poll's answer: `None` is a rank the answer omits"
)]
const fn silent(used: u32) -> Option<Figures> {
    Some(Figures {
        used,
        capacity: 8_192,
        resident: None,
    })
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "snake_case")]
enum Step {
    Poll(Vec<Option<Figures>>),
    Failed,
    Evict,
    Pick { cost: u32 },
}

const fn pick(cost: u32) -> Step {
    Step::Pick { cost }
}

#[derive(Serialize)]
struct Outcome {
    sequence: Vec<Option<usize>>,
}

#[derive(Serialize)]
struct Row {
    name: &'static str,
    ranks: usize,
    /// The worker's own rank where it stands for one rank of its engine;
    /// `null` where it stands for every rank.
    pinned: Option<usize>,
    steps: Vec<Step>,
    outcome: Outcome,
}

#[derive(Serialize)]
struct Sheet {
    recorded_from: String,
    policy: &'static str,
    rows: Vec<Row>,
}

fn count(n: u32) -> i32 {
    i32::try_from(n).expect("a row's count fits the report's field")
}

fn answer(ranks: usize, figures: &[Option<Figures>]) -> WorkerLoadResponse {
    WorkerLoadResponse {
        dp_rank_count: i32::try_from(ranks).expect("a row's ranks fit the report's field"),
        loads: figures
            .iter()
            .enumerate()
            .filter_map(|(at, figures)| {
                figures.map(|figures| SchedulerLoadSnapshot {
                    dp_rank: i32::try_from(at).expect("a rank fits the report's field"),
                    num_used_tokens: count(figures.used),
                    max_total_num_tokens: count(figures.capacity),
                    num_resident_tokens: figures.resident.map(i64::from),
                    ..SchedulerLoadSnapshot::default()
                })
            })
            .collect(),
        ..WorkerLoadResponse::default()
    }
}

fn run(ranks: usize, pinned: Option<usize>, steps: &[Step]) -> Vec<Option<usize>> {
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        1,
        false,
        false,
    ));
    let builder = BasicWorkerBuilder::new(URL)
        .worker_type(WorkerType::Regular)
        .model(ModelCard::new(MODEL))
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        });
    let builder = match pinned {
        Some(rank) => builder.dp_config(rank, ranks),
        None => builder,
    };
    let worker: Arc<dyn Worker> = Arc::new(builder.build());
    worker.set_status(WorkerStatus::Ready);
    registry
        .register(Arc::clone(&worker))
        .expect("the worker registers");
    let cache = &monitor.worker_load_manager;
    steps
        .iter()
        .filter_map(|step| {
            match step {
                Step::Poll(figures) => {
                    let load = answer(ranks, figures);
                    if load.loads.is_empty() {
                        match worker.dp_rank() {
                            Some(rank) => cache.remove_rank_for(worker.as_ref(), rank, |_| false),
                            None => cache.remove_worker_for(worker.as_ref(), |_| false),
                        }
                    } else if load.has_absolute_token_data() && load.ranks_are_dp_ranks() {
                        cache.update_dp_loads(vec![(&worker, dp_rank_token_loads(&load))]);
                    } else {
                        cache.remove_workers_for(&[&worker], |_| false);
                    }
                }
                Step::Failed => {}
                Step::Evict => monitor.evict_worker_loads(&worker),
                Step::Pick { cost } => {
                    let cost = isize::try_from(*cost).expect("a cost fits the select's count");
                    let rank = cache.select_and_increment_lowest_dp_load(worker.as_ref(), cost);
                    return Some(
                        rank.map(|rank| {
                            usize::try_from(rank).expect("a rank is no negative number")
                        }),
                    );
                }
            }
            None
        })
        .collect()
}

fn row(name: &'static str, ranks: usize, pinned: Option<usize>, steps: Vec<Step>) -> Row {
    let sequence = run(ranks, pinned, &steps);
    assert_eq!(
        sequence,
        run(ranks, pinned, &steps),
        "{name}: two runs of one row differ"
    );
    Row {
        name,
        ranks,
        pinned,
        steps,
        outcome: Outcome { sequence },
    }
}

fn rows() -> Vec<Row> {
    let two = || Step::Poll(vec![rank(100), rank(200)]);
    let omitted = || Step::Poll(vec![None, rank(200), rank(300)]);
    vec![
        row(
            "the-rank-with-the-fewest-used-tokens-takes-the-request",
            3,
            None,
            vec![Step::Poll(vec![rank(300), rank(100), rank(200)]), pick(10)],
        ),
        row(
            "a-pick-books-its-cost-on-its-rank",
            2,
            None,
            vec![
                Step::Poll(vec![rank(100), rank(150)]),
                pick(60),
                pick(60),
                pick(60),
                pick(60),
            ],
        ),
        row(
            "eight-ranks-take-one-large-request-each-from-the-least-used-up",
            8,
            None,
            [Step::Poll(vec![
                rank(800),
                rank(100),
                rank(700),
                rank(200),
                rank(600),
                rank(300),
                rank(500),
                rank(400),
            ])]
            .into_iter()
            .chain((0..8).map(|_| pick(1_000)))
            .collect(),
        ),
        row(
            "equal-ranks-go-to-the-lowest-rank",
            3,
            None,
            vec![
                Step::Poll(vec![rank(100), rank(100), rank(100)]),
                pick(10),
                pick(10),
                pick(10),
                pick(10),
            ],
        ),
        row(
            "a-taken-answer-replaces-the-ranks-and-their-bookings",
            2,
            None,
            vec![two(), pick(500), two(), pick(500), pick(1)],
        ),
        row(
            "a-rank-an-answer-omits-is-no-rank-at-once",
            3,
            None,
            vec![
                Step::Poll(vec![rank(100), rank(200), rank(300)]),
                pick(1),
                Step::Poll(vec![None, rank(200), rank(300)]),
                pick(1),
                pick(1),
            ],
        ),
        row(
            "a-rank-five-answers-omit-is-no-rank-after-any-of-them",
            3,
            None,
            vec![
                Step::Poll(vec![rank(100), rank(200), rank(300)]),
                pick(1),
                omitted(),
                pick(1),
                omitted(),
                pick(1),
                omitted(),
                pick(1),
                omitted(),
                pick(1),
                omitted(),
                pick(1),
            ],
        ),
        row(
            "a-row-with-no-token-capacity-is-no-rank",
            2,
            None,
            vec![Step::Poll(vec![bare(10), rank(500)]), pick(1), pick(1)],
        ),
        row(
            "an-answer-with-no-token-capacity-drops-the-worker-s-ranks",
            2,
            None,
            vec![
                two(),
                pick(1),
                Step::Poll(vec![bare(100), bare(200)]),
                pick(1),
                two(),
                pick(1),
            ],
        ),
        row(
            "an-answer-with-no-row-drops-the-worker-s-ranks",
            2,
            None,
            vec![two(), pick(1), Step::Poll(vec![None, None]), pick(1)],
        ),
        row(
            "a-failed-poll-keeps-the-last-answer-and-its-bookings",
            2,
            None,
            vec![two(), pick(150), Step::Failed, pick(1), pick(1)],
        ),
        row(
            "a-worker-never-polled-has-no-rank",
            2,
            None,
            vec![pick(1), Step::Failed, pick(1)],
        ),
        row(
            "an-evicted-worker-has-no-rank-until-its-next-answer",
            2,
            None,
            vec![two(), pick(1), Step::Evict, pick(1), two(), pick(1)],
        ),
        row(
            "a-worker-of-one-rank-takes-its-own-rank-alone",
            2,
            Some(1),
            vec![Step::Poll(vec![rank(10), rank(500)]), pick(1), pick(1)],
        ),
        row(
            "a-worker-of-one-rank-the-answer-omits-has-none",
            2,
            Some(1),
            vec![Step::Poll(vec![rank(10), None]), pick(1)],
        ),
        row(
            "an-answer-with-no-row-drops-the-one-rank-of-its-worker",
            2,
            Some(1),
            vec![
                Step::Poll(vec![rank(10), rank(500)]),
                pick(1),
                Step::Poll(vec![None, None]),
                pick(1),
            ],
        ),
        row(
            "the-used-tokens-decide-where-a-rank-holds-fewer-context-tokens",
            2,
            None,
            vec![
                Step::Poll(vec![held(100, 900), held(200, 50)]),
                pick(1),
                pick(1),
            ],
        ),
        row(
            "a-rank-that-reports-no-context-tokens-is-a-rank-by-its-used-tokens",
            2,
            None,
            vec![
                Step::Poll(vec![silent(100), silent(200)]),
                pick(1),
                pick(200),
                pick(1),
            ],
        ),
    ]
}

#[tokio::test]
#[ignore = "records the classic rows into CLASSIC_ROWS_OUT"]
async fn record_the_classic_minimum_tokens_rows() {
    let out = PathBuf::from(
        std::env::var_os("CLASSIC_ROWS_OUT").expect("CLASSIC_ROWS_OUT names the output directory"),
    );
    let commit =
        std::env::var("CLASSIC_ROWS_COMMIT").expect("CLASSIC_ROWS_COMMIT names the commit");
    let sheet = Sheet {
        recorded_from: commit,
        policy: "minimum_tokens",
        rows: rows(),
    };
    fs::create_dir_all(&out).expect("the output directory");
    let path = out.join("minimum_tokens.json");
    let text = serde_json::to_string_pretty(&sheet).expect("the sheet serializes");
    fs::write(&path, text + "\n").expect("the sheet is written");
    println!("{} rows -> {}", sheet.rows.len(), path.display());
}
