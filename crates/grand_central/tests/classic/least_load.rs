//! Replay the weight of sends since each worker's last report. Two rows exceed the
//! per-worker tally bound. Keep those thousands of picks in the sheet alone because
//! a mismatch in a copied row's picks prints both sequences in full.

use serde::Deserialize;
use smg_grand_central::{
    document::PolicySpec,
    engine::{Candidate, Constraints, Engine, PoolFacts, RequestFacts, Scratch, WorkerId},
    stages::Lifecycle,
    tracking::{Lease, Outcome as Ended, Side, TransportClass},
};

use super::power_of_two::{load_row, Report, WorkerState};
use crate::Outcome;

pub const POLICY: &str = "least_load";

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Step {
    Picks(u32),
    /// A new report of every worker, sampled after the picks before it.
    Report(Vec<Option<Report>>),
}

#[derive(Debug, Deserialize)]
struct Row {
    name: String,
    workers: Vec<WorkerState>,
    prompt_tokens: u32,
    /// Whether a picked request is still on its worker at the next pick.
    held: bool,
    steps: Vec<Step>,
    outcome: Outcome,
}

#[derive(Deserialize)]
struct Sheet {
    rows: Vec<Row>,
}

/// Model the host's leases, dispatch credit and in-flight counts for the preset.
struct Bed {
    engine: Engine,
    pool: Vec<Candidate>,
    scratch: Scratch,
    /// Host microseconds. Each report step and decision gets a distinct instant.
    clock: u64,
}

impl Bed {
    fn new(row: &Row) -> Self {
        let engine = PolicySpec::preset(POLICY)
            .expect("a preset of this build")
            .validate()
            .expect("the preset validates");
        let clock = 1_000;
        let pool = row
            .workers
            .iter()
            .enumerate()
            .map(|(i, worker)| {
                let mut candidate = Candidate::default();
                candidate.position = i as u32;
                candidate.id = WorkerId(1_000 + i as u64);
                candidate.key = 1_000 + i as u32;
                candidate.health.healthy = true;
                candidate.in_flight = worker.in_flight;
                candidate.load = worker.report.map(load_row);
                candidate.load_sampled_at_micros = clock;
                candidate
            })
            .collect();
        Self {
            engine,
            pool,
            scratch: Scratch::new(),
            clock,
        }
    }

    /// Complete an unheld request before the next pick, leaving the in-flight count unchanged.
    fn pick(&mut self, prompt_tokens: u32, held: bool, seed: u64) -> Option<usize> {
        self.clock += 1_000;
        let mut facts = RequestFacts::default();
        facts.model = "m";
        facts.prompt_tokens = prompt_tokens;
        facts.seed = seed;
        facts.now_micros = self.clock;
        let mut pool_facts = PoolFacts::default();
        pool_facts.pool_size = self.pool.len() as u32;
        pool_facts.generation = 1;
        let decision = self.engine.decide(
            &facts,
            &pool_facts,
            &self.pool,
            &Constraints::default(),
            &mut self.scratch,
        );
        let target = *decision.pick()?.targets.first()?;
        let place = target.position as usize;
        assert_eq!(
            self.pool.get(place).map(|worker| worker.id),
            Some(target.id),
            "a target's place and its id are one worker's"
        );
        let mut lease = Lease::default();
        lease.issued_micros = self.clock;
        lease.tokens = prompt_tokens;
        self.engine.on_dispatched(&lease, &target, Side::Single, 0);
        if held {
            self.pool[place].in_flight += 1;
        } else {
            let mut ended =
                Ended::reported(200, TransportClass::Ok).with_served(Side::Single, target.id);
            ended.tokens_in = prompt_tokens;
            self.engine.on_completed(&lease, &ended);
        }
        Some(place)
    }

    /// `misshapen` checks that reports cover the pool before this zip.
    fn report(&mut self, reports: &[Option<Report>]) {
        self.clock += 1_000;
        for (candidate, report) in self.pool.iter_mut().zip(reports) {
            candidate.load = report.map(load_row);
            candidate.load_sampled_at_micros = self.clock;
        }
    }
}

/// The gateway credits zero tokens for a zero-sized request. Here zero means size unknown.
fn misshapen(row: &Row) -> Option<String> {
    if row.prompt_tokens == 0 {
        return Some("its requests have no size".to_string());
    }
    row.steps.iter().find_map(|step| match step {
        Step::Report(reports) if reports.len() != row.workers.len() => Some(format!(
            "a report of {} where the pool holds {} workers",
            reports.len(),
            row.workers.len()
        )),
        _ => None,
    })
}

/// Stop at the first missing pick so the length identifies the failed decision.
fn replay(row: &Row) -> Vec<usize> {
    let mut bed = Bed::new(row);
    let mut picked = Vec::new();
    for step in &row.steps {
        match step {
            Step::Picks(n) => {
                for _ in 0..*n {
                    let seed = picked.len() as u64 + 1;
                    let Some(place) = bed.pick(row.prompt_tokens, row.held, seed) else {
                        return picked;
                    };
                    picked.push(place);
                }
            }
            Step::Report(reports) => bed.report(reports),
        }
    }
    picked
}

fn runs(picked: &[usize]) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for &worker in picked {
        match runs.last_mut() {
            Some((last, picks)) if *last == worker => *picks += 1,
            _ => runs.push((worker, 1)),
        }
    }
    runs
}

/// `at` is zero-based. Show at most four runs from the one containing the preceding
/// pick, or the first run at index zero. Display the starting pick one-based.
fn around(picked: &[usize], at: usize) -> String {
    let runs = runs(picked);
    let before = at.saturating_sub(1);
    let mut start = 0;
    let mut first = 0;
    while first + 1 < runs.len() && start + runs[first].1 <= before {
        start += runs[first].1;
        first += 1;
    }
    let shown = &runs[first..runs.len().min(first + 4)];
    let more = if first + 4 < runs.len() { " .." } else { "" };
    format!("from pick {}: {shown:?}{more}", start + 1)
}

/// After checking row shape, report the first differing pick with bounded context and
/// any pick count mismatch. If the shared picks agree, report a missing decision target
/// first, then a count mismatch, then an empty sequence.
fn parted(row: &Row) -> Option<String> {
    let Outcome::Sequence(recorded) = &row.outcome else {
        return Some("a drawn row on a sheet of sequence rows".to_string());
    };
    if let Some(why) = misshapen(row) {
        return Some(why);
    }
    let asked: usize = row
        .steps
        .iter()
        .map(|step| match step {
            Step::Picks(n) => *n as usize,
            Step::Report(_) => 0,
        })
        .sum();
    let here = replay(row);
    let count = (recorded.len() != asked)
        .then(|| format!("recorded {} picks, its steps make {asked}", recorded.len()));
    if let Some(at) = recorded.iter().zip(&here).position(|(a, b)| a != b) {
        let parts = format!(
            "parts at pick {} of {asked}: recorded worker {}, replayed worker {}; recorded runs {}; replayed runs {}",
            at + 1,
            recorded[at],
            here[at],
            around(recorded, at),
            around(&here, at),
        );
        return Some(match count {
            Some(count) => format!("{parts}; {count}"),
            None => parts,
        });
    }
    if here.len() < asked {
        return Some(format!(
            "at pick {} of {asked} the decision picked no worker",
            here.len() + 1
        ));
    }
    count.or_else(|| recorded.is_empty().then(|| "a row of no pick".to_string()))
}

pub fn replay_rows(text: &str, source: &str) -> (usize, Vec<String>) {
    let sheet: Sheet = match serde_json::from_str(text) {
        Ok(sheet) => sheet,
        Err(err) => {
            return (
                0,
                vec![format!("{source} is not a sheet of {POLICY} rows: {err}")],
            )
        }
    };
    let defects = sheet
        .rows
        .iter()
        .filter_map(|row| parted(row).map(|why| format!("{source}: {}: {why}", row.name)))
        .collect();
    (sheet.rows.len(), defects)
}

/// Maximum sends the tally keeps individually per worker since its last report.
const KEPT: usize = 8_192;

/// Peak count for any one worker in each stretch between reports. A worker's count
/// carries over if the report step omits it.
fn most_since_a_report(row: &Row, picked: &[usize]) -> Vec<usize> {
    let mut stretches = Vec::new();
    let mut most = 0;
    let mut since = vec![0usize; row.workers.len()];
    let mut picks = picked.iter();
    for step in &row.steps {
        match step {
            Step::Picks(n) => {
                for &worker in picks.by_ref().take(*n as usize) {
                    since[worker] += 1;
                    most = most.max(since[worker]);
                }
            }
            Step::Report(reports) => {
                stretches.push(most);
                most = 0;
                for (since, report) in since.iter_mut().zip(reports) {
                    if report.is_some() {
                        *since = 0;
                    }
                }
            }
        }
    }
    stretches.push(most);
    stretches
}

#[test]
fn the_sheet_replays_whole_and_two_of_its_rows_pass_the_bound() {
    let sheet: Sheet =
        serde_json::from_str(include_str!("sheets/least_load.json")).expect("the sheet");
    let (mut held, mut ended) = (0, 0);
    for row in &sheet.rows {
        assert_eq!(parted(row), None, "{}", row.name);
        let Outcome::Sequence(recorded) = &row.outcome else {
            continue;
        };
        match (row.held, &most_since_a_report(row, recorded)[..]) {
            (true, [only]) if *only > KEPT => held += 1,
            (false, [first, behind]) if *first > KEPT && *behind > 0 => ended += 1,
            (_, stretches) => assert!(
                stretches.iter().all(|&most| most <= KEPT),
                "{} passes the bound in another shape",
                row.name
            ),
        }
    }
    assert_eq!((sheet.rows.len(), held, ended), (10, 1, 1));
}

fn changed(name: &str, change: &dyn Fn(&mut serde_json::Value)) -> String {
    let sheet: serde_json::Value =
        serde_json::from_str(include_str!("sheets/least_load.json")).expect("the sheet");
    let mut row = sheet["rows"]
        .as_array()
        .and_then(|rows| rows.iter().find(|row| row["name"] == name))
        .expect("a row of that name")
        .clone();
    change(&mut row);
    let text = serde_json::json!({ "rows": [row] }).to_string();
    let (rows, mut defects) = replay_rows(&text, "sheet");
    assert_eq!((rows, defects.len()), (1, 1), "{defects:#?}");
    defects.remove(0)
}

fn picks_of(row: &mut serde_json::Value) -> &mut Vec<serde_json::Value> {
    row["outcome"]["sequence"]
        .as_array_mut()
        .expect("the row's picks")
}

const SHORT: &str = "the-worker-with-no-queue-takes-the-sends-until-they-weigh-the-others-queue";

#[test]
fn a_row_that_parts_says_its_first_parting_pick_and_the_runs_around_it() {
    let replayed = "replayed runs from pick 1: [(0, 21), (1, 1), (0, 1), (1, 1)] ..";
    assert_eq!(
        changed(SHORT, &|row| picks_of(row)[9] = 1.into()),
        format!(
            "sheet: {SHORT}: parts at pick 10 of 40: recorded worker 1, replayed worker 0; \
             recorded runs from pick 1: [(0, 9), (1, 1), (0, 11), (1, 1)] ..; {replayed}"
        )
    );
    assert_eq!(
        changed(SHORT, &|row| drop(picks_of(row).pop())),
        format!("sheet: {SHORT}: recorded 39 picks, its steps make 40")
    );
    assert_eq!(
        changed(SHORT, &|row| {
            let picks = picks_of(row);
            picks[0] = 1.into();
            picks.pop();
        }),
        format!(
            "sheet: {SHORT}: parts at pick 1 of 40: recorded worker 1, replayed worker 0; \
             recorded runs from pick 1: [(1, 1), (0, 20), (1, 1), (0, 1)] ..; {replayed}; \
             recorded 39 picks, its steps make 40"
        )
    );
    assert_eq!(
        changed(SHORT, &|row| picks_of(row)[39] = 0.into()),
        format!(
            "sheet: {SHORT}: parts at pick 40 of 40: recorded worker 0, replayed worker 1; \
             recorded runs from pick 39: [(0, 2)]; replayed runs from pick 39: [(0, 1), (1, 1)]"
        )
    );
    let long =
        "past-8192-sends-still-held-the-worker-with-no-queue-takes-them-until-they-weigh-the-queue";
    assert_eq!(
        changed(long, &|row| picks_of(row)[KEPT + 1] = 1.into()),
        format!(
            "sheet: {long}: parts at pick 8194 of 8220: recorded worker 1, replayed worker 0; \
             recorded runs from pick 1: [(0, 8193), (1, 1), (0, 7), (1, 1)] ..; \
             replayed runs from pick 1: [(0, 8201), (1, 1), (0, 1), (1, 1)] .."
        )
    );
}

#[test]
fn a_row_no_replay_can_run_is_a_defect_by_its_reason() {
    let none = || serde_json::json!([]);
    assert_eq!(
        changed(SHORT, &|row| {
            row["steps"] = none();
            row["outcome"]["sequence"] = none();
        }),
        format!("sheet: {SHORT}: a row of no pick")
    );
    assert_eq!(
        changed(SHORT, &|row| row["prompt_tokens"] = 0.into()),
        format!("sheet: {SHORT}: its requests have no size")
    );
    let reported = "a-report-sampled-behind-sends-that-ended-lets-them-go";
    assert_eq!(
        changed(reported, &|row| {
            let report = row["steps"][1]["report"].as_array_mut();
            report.expect("the row's report").pop();
        }),
        format!("sheet: {reported}: a report of 1 where the pool holds 2 workers")
    );
    assert_eq!(
        changed(SHORT, &|row| row["workers"] = none()),
        format!("sheet: {SHORT}: at pick 1 of 40 the decision picked no worker")
    );
}

/// Rows copied from the recorded sheet: its eight short rows, whole.
pub const INLINE: &str = r#"{
  "recorded_from": "7b281d51c3970c29bbd040dd318e3aa50d4c540d",
  "policy": "least_load",
  "rows": [
    {
      "name": "the-worker-with-no-queue-takes-the-sends-until-they-weigh-the-others-queue",
      "workers": [
        {"in_flight": 1, "report": {"running": 1, "queued": 0, "resident_tokens": null, "waiting_tokens": 0, "throughput": 100, "kv_usage_permille": 100}},
        {"in_flight": 1, "report": {"running": 1, "queued": 0, "resident_tokens": null, "waiting_tokens": 328, "throughput": 100, "kv_usage_permille": 100}}
      ],
      "prompt_tokens": 16,
      "held": true,
      "steps": [{"picks": 40}],
      "outcome": {"sequence": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]}
    },
    {
      "name": "sends-that-ended-weigh-as-much-as-sends-still-held",
      "workers": [
        {"in_flight": 1, "report": {"running": 1, "queued": 0, "resident_tokens": null, "waiting_tokens": 0, "throughput": 100, "kv_usage_permille": 100}},
        {"in_flight": 1, "report": {"running": 1, "queued": 0, "resident_tokens": null, "waiting_tokens": 328, "throughput": 100, "kv_usage_permille": 100}}
      ],
      "prompt_tokens": 16,
      "held": false,
      "steps": [{"picks": 40}],
      "outcome": {"sequence": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]}
    },
    {
      "name": "a-report-sampled-behind-sends-that-ended-lets-them-go",
      "workers": [
        {"in_flight": 1, "report": {"running": 1, "queued": 0, "resident_tokens": null, "waiting_tokens": 0, "throughput": 100, "kv_usage_permille": 100}},
        {"in_flight": 1, "report": {"running": 1, "queued": 0, "resident_tokens": null, "waiting_tokens": 328, "throughput": 100, "kv_usage_permille": 100}}
      ],
      "prompt_tokens": 16,
      "held": false,
      "steps": [{"picks": 30}, {"report": [{"running": 1, "queued": 0, "resident_tokens": null, "waiting_tokens": 0, "throughput": 100, "kv_usage_permille": 100}, {"running": 1, "queued": 0, "resident_tokens": null, "waiting_tokens": 328, "throughput": 100, "kv_usage_permille": 100}]}, {"picks": 12}],
      "outcome": {"sequence": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]}
    },
    {
      "name": "a-report-that-omits-the-sends-still-held-is-floored-by-them",
      "workers": [
        {"in_flight": 1, "report": {"running": 1, "queued": 0, "resident_tokens": null, "waiting_tokens": 0, "throughput": 100, "kv_usage_permille": 100}},
        {"in_flight": 1, "report": {"running": 1, "queued": 0, "resident_tokens": null, "waiting_tokens": 328, "throughput": 100, "kv_usage_permille": 100}}
      ],
      "prompt_tokens": 16,
      "held": true,
      "steps": [{"picks": 30}, {"report": [{"running": 1, "queued": 0, "resident_tokens": null, "waiting_tokens": 0, "throughput": 100, "kv_usage_permille": 100}, {"running": 1, "queued": 0, "resident_tokens": null, "waiting_tokens": 328, "throughput": 100, "kv_usage_permille": 100}]}, {"picks": 12}],
      "outcome": {"sequence": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]}
    },
    {
      "name": "a-report-that-shows-the-sends-queued-takes-their-place",
      "workers": [
        {"in_flight": 1, "report": {"running": 1, "queued": 0, "resident_tokens": null, "waiting_tokens": 0, "throughput": 100, "kv_usage_permille": 100}},
        {"in_flight": 1, "report": {"running": 1, "queued": 0, "resident_tokens": null, "waiting_tokens": 328, "throughput": 100, "kv_usage_permille": 100}}
      ],
      "prompt_tokens": 16,
      "held": true,
      "steps": [{"picks": 30}, {"report": [{"running": 1, "queued": 25, "resident_tokens": null, "waiting_tokens": 400, "throughput": 100, "kv_usage_permille": 100}, {"running": 1, "queued": 5, "resident_tokens": null, "waiting_tokens": 408, "throughput": 100, "kv_usage_permille": 100}]}, {"picks": 12}],
      "outcome": {"sequence": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]}
    },
    {
      "name": "a-request-four-times-as-large-weighs-four-times-as-much",
      "workers": [
        {"in_flight": 1, "report": {"running": 1, "queued": 0, "resident_tokens": null, "waiting_tokens": 0, "throughput": 100, "kv_usage_permille": 100}},
        {"in_flight": 1, "report": {"running": 1, "queued": 0, "resident_tokens": null, "waiting_tokens": 328, "throughput": 100, "kv_usage_permille": 100}}
      ],
      "prompt_tokens": 64,
      "held": true,
      "steps": [{"picks": 20}],
      "outcome": {"sequence": [0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]}
    },
    {
      "name": "the-lighter-of-two-queues-takes-the-sends-until-they-weigh-alike",
      "workers": [
        {"in_flight": 1, "report": {"running": 1, "queued": 0, "resident_tokens": null, "waiting_tokens": 160, "throughput": 100, "kv_usage_permille": 100}},
        {"in_flight": 1, "report": {"running": 1, "queued": 0, "resident_tokens": null, "waiting_tokens": 328, "throughput": 100, "kv_usage_permille": 100}}
      ],
      "prompt_tokens": 16,
      "held": true,
      "steps": [{"picks": 24}],
      "outcome": {"sequence": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]}
    },
    {
      "name": "a-worker-that-drains-twice-as-fast-weighs-its-work-at-half",
      "workers": [
        {"in_flight": 1, "report": {"running": 1, "queued": 0, "resident_tokens": null, "waiting_tokens": 0, "throughput": 100, "kv_usage_permille": 100}},
        {"in_flight": 1, "report": {"running": 1, "queued": 0, "resident_tokens": null, "waiting_tokens": 1352, "throughput": 200, "kv_usage_permille": 100}}
      ],
      "prompt_tokens": 16,
      "held": true,
      "steps": [{"picks": 30}],
      "outcome": {"sequence": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]}
    }
  ]
}"#;
