//! The recorder of the classic least-load outcomes by the policy's tally of
//! sends: what the policy weighs of the requests it sent a worker since that
//! worker's last report. Each row is a pool of workers, the reports the
//! policy has of them, one request size and the worker the policy picked for
//! each request. Two rows give one worker more sends since its last report
//! than the tally keeps one by one. The Grand Central crate replays the rows
//! through its own decision (`crates/grand_central/tests/classic_rows.rs`).
//!
//! A child of the power-of-two recorder: a row's workers and reports have
//! that recorder's forms, and that recorder's test filter runs this one too.
//! To record this sheet alone:
//!
//! ```text
//! CLASSIC_ROWS_OUT=<dir> CLASSIC_ROWS_COMMIT=<commit> \
//!   cargo test -p smg --lib classic_rows::classic_least_load_rows -- --ignored --nocapture
//! ```
//!
//! Every row is a sequence row: it is recorded twenty times from a fresh
//! policy and must come out the same each time. So a recording made now is
//! the checked-in sheet byte for byte, and a case here holds it to that.

use std::{
    fs,
    path::PathBuf,
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use serde::Serialize;
use serde_json::Value;
use smg_worker::{identity::basic::Worker, load::state::TestFeed};

use super::{loads_of, queueing, url, Outcome, Report, WorkerState};
use crate::policies::{
    test_support::make_worker, LeastLoadPolicy, LoadBalancingPolicy, SelectWorkerInfo,
};

/// One step of a row.
#[derive(Clone, Serialize)]
#[serde(rename_all = "snake_case")]
enum Step {
    /// So many decisions, one behind another.
    Picks(u32),
    /// A new report of every worker (`None`: no report of it), sampled
    /// after the picks before it.
    Report(Vec<Option<Report>>),
}

#[derive(Serialize)]
struct Row {
    name: &'static str,
    workers: Vec<WorkerState>,
    /// The size of each request.
    prompt_tokens: u32,
    /// Whether a picked request is still on its worker at the next pick.
    /// Where it is not, it ended before that pick: the router holds no more
    /// requests on a worker than at the row's start, and of what the policy
    /// scores by, its tally alone still counts the send.
    held: bool,
    steps: Vec<Step>,
    /// The worker each pick chose, in order: a sequence.
    outcome: Outcome,
}

#[derive(Serialize)]
struct Sheet {
    recorded_from: String,
    policy: &'static str,
    rows: Vec<Row>,
}

/// Waits until the clock has moved past the instant of the call. A report
/// published before the call is then sampled strictly before every later
/// dispatch, so it reflects none of them on a clock of any grain.
fn past_this_instant() {
    let at = Instant::now();
    while Instant::now() <= at {}
}

/// A fresh policy over a fresh pool in the row's starting state.
struct Bed {
    policy: LeastLoadPolicy,
    feed: TestFeed,
    workers: Vec<Arc<dyn Worker>>,
}

impl Bed {
    fn new(workers: &[WorkerState]) -> Self {
        let policy = LeastLoadPolicy::new();
        // A row ends a request by the worker's count alone.
        assert!(
            !policy.hears_request_complete(),
            "the policy hears a request's end: a row must tell it one"
        );
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        let pool: Vec<Arc<dyn Worker>> = workers
            .iter()
            .enumerate()
            .map(|(i, state)| {
                let worker = make_worker(&url(i));
                (0..state.in_flight).for_each(|_| worker.increment_load());
                worker
            })
            .collect();
        feed.publish(&loads_of(workers.iter().map(|w| w.report)));
        past_this_instant();
        Self {
            policy,
            feed,
            workers: pool,
        }
    }

    /// One decision and its dispatch: the picked worker holds one more
    /// request, which ends here where the row's requests are not held.
    fn pick(&self, prompt: &[u32], held: bool) -> usize {
        let info = SelectWorkerInfo {
            tokens: Some(prompt),
            ..SelectWorkerInfo::default()
        };
        let idx = self
            .policy
            .select_worker(&self.workers, &info)
            .expect("a pick");
        self.workers[idx].increment_load();
        if !held {
            self.workers[idx].decrement_load();
        }
        idx
    }
}

fn sequence(workers: &[WorkerState], prompt_tokens: u32, held: bool, steps: &[Step]) -> Vec<usize> {
    // The policy credits a request of no tokens at none, and the crate's
    // tally reads a size of zero as a size nobody stated: no row holds one.
    assert!(prompt_tokens > 0, "a row's requests have a size");
    let prompt = vec![0u32; prompt_tokens as usize];
    let run = || {
        let bed = Bed::new(workers);
        let mut picked = Vec::new();
        for step in steps {
            match step {
                Step::Picks(n) => picked.extend((0..*n).map(|_| bed.pick(&prompt, held))),
                Step::Report(reports) => {
                    assert_eq!(reports.len(), workers.len(), "a report of every worker");
                    // A report is sampled after the dispatches before it.
                    thread::sleep(Duration::from_millis(2));
                    bed.feed.publish(&loads_of(reports.iter().copied()));
                    past_this_instant();
                }
            }
        }
        picked
    };
    let first = run();
    for _ in 0..19 {
        assert!(run() == first, "a sequence row must not depend on a draw");
    }
    first
}

fn row(
    name: &'static str,
    workers: Vec<WorkerState>,
    prompt_tokens: u32,
    held: bool,
    steps: Vec<Step>,
) -> Row {
    let picked = sequence(&workers, prompt_tokens, held, &steps);
    Row {
        name,
        workers,
        prompt_tokens,
        held,
        steps,
        outcome: Outcome::Sequence(picked),
    }
}

/// The parent's queueing worker, which runs one request and drains 100
/// tokens a second with a tenth of its KV cache in use, with its report
/// changed by `change`.
fn queueing_but(waiting_tokens: u32, change: impl FnOnce(&mut Report)) -> WorkerState {
    let mut worker = queueing(1, waiting_tokens);
    if let Some(report) = worker.report.as_mut() {
        change(report);
    }
    worker
}

/// The reports of `workers` again, as a later sample.
fn again(workers: &[WorkerState]) -> Step {
    Step::Report(workers.iter().map(|w| w.report).collect())
}

fn rows() -> Vec<Row> {
    // `SIZE` is a request's tokens. A queue of `NEAR` weighs as much as 20
    // and a half such requests, and one of `PAST` as much as 8,200 and a
    // half. No two workers of a row ever weigh alike, so no row draws.
    const SIZE: u32 = 16;
    const NEAR: u32 = 20 * SIZE + SIZE / 2;
    const PAST: u32 = 8_200 * SIZE + SIZE / 2;
    // Two workers that each run one request: the first with no queue, the
    // second with one.
    let beside = |queue: u32| vec![queueing(1, 0), queueing(1, queue)];
    let pair = || beside(NEAR);
    let far = || beside(PAST);
    // What a worker of the pair reports once its sends stand in its queue:
    // of the pair's first 30 the first worker took 25 and the second 5.
    let queued = |sends: u32, before: u32| {
        queueing_but(before + sends * SIZE, |report| report.queued = sends).report
    };
    // What the policy prices a running request at.
    let running = LeastLoadPolicy::new().mean_prefill_tokens();
    vec![
        row(
            "the-worker-with-no-queue-takes-the-sends-until-they-weigh-the-others-queue",
            pair(),
            SIZE,
            true,
            vec![Step::Picks(40)],
        ),
        row(
            "sends-that-ended-weigh-as-much-as-sends-still-held",
            pair(),
            SIZE,
            false,
            vec![Step::Picks(40)],
        ),
        row(
            "a-report-sampled-behind-sends-that-ended-lets-them-go",
            pair(),
            SIZE,
            false,
            vec![Step::Picks(30), again(&pair()), Step::Picks(12)],
        ),
        row(
            "a-report-that-omits-the-sends-still-held-is-floored-by-them",
            pair(),
            SIZE,
            true,
            vec![Step::Picks(30), again(&pair()), Step::Picks(12)],
        ),
        row(
            "a-report-that-shows-the-sends-queued-takes-their-place",
            pair(),
            SIZE,
            true,
            vec![
                Step::Picks(30),
                Step::Report(vec![queued(25, 0), queued(5, NEAR)]),
                Step::Picks(12),
            ],
        ),
        row(
            "a-request-four-times-as-large-weighs-four-times-as-much",
            pair(),
            4 * SIZE,
            true,
            vec![Step::Picks(20)],
        ),
        row(
            "the-lighter-of-two-queues-takes-the-sends-until-they-weigh-alike",
            vec![queueing(1, 160), queueing(1, NEAR)],
            SIZE,
            true,
            vec![Step::Picks(24)],
        ),
        // The second worker drains twice as fast, so its work weighs half.
        // Its queue holds a running request's price more, which evens its
        // own running request, and `NEAR` beyond that.
        row(
            "a-worker-that-drains-twice-as-fast-weighs-its-work-at-half",
            vec![
                queueing(1, 0),
                queueing_but(running + NEAR, |report| report.throughput = 200),
            ],
            SIZE,
            true,
            vec![Step::Picks(30)],
        ),
        row(
            "past-8192-sends-still-held-the-worker-with-no-queue-takes-them-until-they-weigh-the-queue",
            far(),
            SIZE,
            true,
            vec![Step::Picks(8_220)],
        ),
        row(
            "past-8192-sends-that-ended-a-report-behind-them-lets-them-go",
            far(),
            SIZE,
            false,
            vec![Step::Picks(8_220), again(&far()), Step::Picks(40)],
        ),
    ]
}

/// The sheet's text: the pretty form every recorder writes, with each
/// row's picks on one line. The pretty form gives a pick a line, and a row
/// past the bound holds thousands.
fn text_of(sheet: &Sheet) -> String {
    let pretty = serde_json::to_string_pretty(sheet).expect("the sheet serializes");
    let mut text = String::with_capacity(pretty.len());
    let mut in_picks = false;
    for line in pretty.lines() {
        let word = line.trim_start();
        if in_picks {
            text.push_str(word);
            if word.starts_with(']') {
                in_picks = false;
                text.push('\n');
            } else if word.ends_with(',') {
                text.push(' ');
            }
        } else {
            text.push_str(line);
            in_picks = word == "\"sequence\": [";
            if !in_picks {
                text.push('\n');
            }
        }
    }
    let value = |text: &str| serde_json::from_str::<Value>(text).expect("the sheet's text parses");
    assert!(
        value(&text) == value(&pretty),
        "the picks on one line are the pretty form's"
    );
    text
}

/// The sheet as the policy picks its rows now, under the name of `commit`.
fn sheet_under(commit: String) -> (usize, String) {
    let sheet = Sheet {
        recorded_from: commit,
        policy: "least_load",
        rows: rows(),
    };
    (sheet.rows.len(), text_of(&sheet))
}

/// The sheet the Grand Central crate replays is the one this recorder
/// writes: recorded now under the sheet's own commit, it is the file's text
/// byte for byte. A change of the policy's pick in a row, or of how a row
/// is recorded, turns this red until the sheet is recorded again.
#[test]
fn the_recorder_writes_the_sheet_the_crate_replays() {
    let kept = fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../crates/grand_central/tests/classic/sheets/least_load.json"
    ))
    .expect("the checked-in sheet");
    let rows_of = |text: &str| {
        let sheet: Value = serde_json::from_str(text).expect("a sheet");
        let rows = sheet["rows"].as_array().cloned().unwrap_or_default();
        (sheet["recorded_from"].as_str().map(str::to_string), rows)
    };
    let (commit, was) = rows_of(&kept);
    let (_, text) = sheet_under(commit.expect("the commit the sheet was recorded from"));
    if text != kept {
        let (_, now) = rows_of(&text);
        let differing: Vec<_> = now
            .iter()
            .zip(&was)
            .filter(|(now, was)| now != was)
            .map(|(now, _)| now["name"].as_str().unwrap_or_default())
            .collect();
        panic!(
            "the recorder writes {} rows and the sheet holds {}; the rows that differ: {differing:?}",
            now.len(),
            was.len()
        );
    }
}

#[test]
#[ignore = "records the classic rows into CLASSIC_ROWS_OUT"]
fn record_the_classic_least_load_rows() {
    let out = PathBuf::from(
        std::env::var_os("CLASSIC_ROWS_OUT").expect("CLASSIC_ROWS_OUT names the output directory"),
    );
    let commit =
        std::env::var("CLASSIC_ROWS_COMMIT").expect("CLASSIC_ROWS_COMMIT names the commit");
    let (rows, text) = sheet_under(commit);
    fs::create_dir_all(&out).expect("the output directory");
    let path = out.join("least_load.json");
    fs::write(&path, text).expect("the sheet is written");
    println!("{rows} rows -> {}", path.display());
}
