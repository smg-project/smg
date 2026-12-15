//! Record how least load weighs sends since each worker's last report for Grand Central
//! replay (`crates/grand_central/tests/classic_rows.rs`). In two rows one worker gets
//! more sends since its last sample than the tally tracks individually. Picks must agree
//! across 20 fresh policies per row.
//!
//! The power-of-two recorder's test filter also runs this module, which shares its worker
//! and report formats. The following command records just this sheet.
//!
//! ```text
//! CLASSIC_ROWS_OUT=<dir> CLASSIC_ROWS_COMMIT=<commit> \
//!   cargo test -p smg --lib classic_rows::classic_least_load_rows -- --ignored --nocapture
//! ```

use std::{fs, path::PathBuf, sync::Arc, time::Instant};

use serde::Serialize;
use serde_json::Value;
use smg_worker::{identity::basic::Worker, load::state::TestFeed};

use super::{loads_of, queueing, url, Outcome, Report, WorkerState};
use crate::policies::{
    test_support::make_worker, LeastLoadPolicy, LoadBalancingPolicy, SelectWorkerInfo,
};

#[derive(Clone, Serialize)]
#[serde(rename_all = "snake_case")]
enum Step {
    Picks(u32),
    /// One sample per worker after preceding picks. `None` means no report for that worker.
    Report(Vec<Option<Report>>),
}

#[derive(Serialize)]
struct Row {
    name: &'static str,
    workers: Vec<WorkerState>,
    prompt_tokens: u32,
    /// When false, each request ends before the next pick. In-flight counts return to
    /// their initial values, the policy hears the end, and only its tally still counts
    /// the send.
    held: bool,
    steps: Vec<Step>,
    outcome: Outcome,
}

#[derive(Serialize)]
struct Sheet {
    recorded_from: String,
    policy: &'static str,
    rows: Vec<Row>,
}

/// Publish before calling. The monotonic sample time includes preceding dispatches.
/// Wait for the clock to advance so it excludes later dispatches even on coarse clocks.
fn past_this_instant() {
    let at = Instant::now();
    while Instant::now() <= at {}
}

struct Bed {
    policy: LeastLoadPolicy,
    feed: TestFeed,
    workers: Vec<Arc<dyn Worker>>,
}

impl Bed {
    fn new(workers: &[WorkerState]) -> Self {
        let policy = LeastLoadPolicy::new();
        // A row that ends a request tells the policy, as the router does.
        assert!(
            policy.hears_request_complete(),
            "the policy no longer hears a request's end: a row ends it by the count alone"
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
            self.policy.on_request_complete(self.workers[idx].url());
        }
        idx
    }
}

fn sequence(workers: &[WorkerState], prompt_tokens: u32, held: bool, steps: &[Step]) -> Vec<usize> {
    // Exclude zero tokens. The policy credits zero but Grand Central treats zero as unstated.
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

/// Before `change`, the worker runs one request, drains 100 tokens/s and uses 10% of KV cache.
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
    // Half-request offsets keep weights unequal so picks do not depend on draws.
    const SIZE: u32 = 16;
    const NEAR: u32 = 20 * SIZE + SIZE / 2;
    const PAST: u32 = 8_200 * SIZE + SIZE / 2;
    let beside = |queue: u32| vec![queueing(1, 0), queueing(1, queue)];
    let pair = || beside(NEAR);
    let far = || beside(PAST);
    // For the queued report, the first worker took 25 of the pair's first 30 sends and the other 5.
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
        // At twice the drain rate, work weighs half. An extra running request's price in
        // the queue offsets the difference in running work, leaving `NEAR` beyond it.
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

/// Keep each sequence on one line because rows beyond the tally limit have thousands of picks.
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

fn sheet_under(commit: String) -> (usize, String) {
    let sheet = Sheet {
        recorded_from: commit,
        policy: "least_load",
        rows: rows(),
    };
    (sheet.rows.len(), text_of(&sheet))
}

/// Use the sheet's own commit so byte equality tests both picks and recording format.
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
