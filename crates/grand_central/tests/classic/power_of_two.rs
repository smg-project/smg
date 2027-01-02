use std::time::Instant;

use openai_protocol::worker::{SchedulerLoadSnapshot, WorkerLoadResponse};
use serde::Deserialize;
use smg_grand_central::{
    document::PolicySpec,
    engine::{
        Candidate, Constraints, Engine, LoadRow, PoolFacts, RequestFacts, Role, Scratch,
        SignalSource, WorkerId,
    },
    policies::power_of_two::PowerOfTwoMetric,
    stages::Lifecycle,
    tracking::{Lease, Side},
};

use crate::{same_outcome, Outcome};

pub const POLICY: &str = "power_of_two";

/// `throughput` is the tokens per second the worker drains; `0` means unknown.
#[derive(Clone, Copy, Debug, Deserialize)]
pub(super) struct Report {
    running: u32,
    queued: u32,
    resident_tokens: Option<u32>,
    waiting_tokens: u32,
    throughput: u32,
    kv_usage_permille: u16,
}

#[derive(Clone, Copy, Debug, Deserialize)]
pub(super) struct WorkerState {
    pub(super) in_flight: u32,
    pub(super) report: Option<Report>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Step {
    Pick,
    Report(Vec<Option<Report>>),
}

#[derive(Debug, Deserialize)]
pub struct Row {
    name: String,
    /// The load metric in the gateway's command-line spelling.
    metric: String,
    workers: Vec<WorkerState>,
    /// `None` is a request of unknown size.
    prompt_tokens: Option<u32>,
    steps: Vec<Step>,
    outcome: Outcome,
}

fn metric_of(text: &str) -> PowerOfTwoMetric {
    match text {
        "expected_wait" => PowerOfTwoMetric::ExpectedWait,
        "requests" => PowerOfTwoMetric::Requests,
        "least_requests" => PowerOfTwoMetric::LeastRequests,
        other => PowerOfTwoMetric::ResidentTokens {
            request_tokens: other
                .strip_prefix("resident_tokens:")
                .and_then(|n| n.parse().ok())
                .expect("a load metric in the command-line spelling"),
        },
    }
}

fn wire(report: Report) -> WorkerLoadResponse {
    let count = |n: u32| i32::try_from(n).expect("a recorded count fits the wire's field");
    WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            num_running_reqs: count(report.running),
            num_waiting_reqs: count(report.queued),
            num_waiting_uncached_tokens: count(report.waiting_tokens),
            token_usage: f64::from(report.kv_usage_permille) / 1000.0,
            gen_throughput: f64::from(report.throughput),
            num_resident_tokens: report.resident_tokens.map(i64::from),
            ..SchedulerLoadSnapshot::default()
        }],
        ..WorkerLoadResponse::default()
    }
}

pub(super) fn load_row(report: Report) -> LoadRow {
    let now = Instant::now();
    smg_grand_central::load::load_row(&wire(report), Role::Single, now, now, SignalSource::Poll)
}

#[test]
fn a_recorded_report_reaches_the_row_field_for_field() {
    let report = Report {
        running: 3,
        queued: 2,
        resident_tokens: Some(5_000),
        waiting_tokens: 700,
        throughput: 90,
        kv_usage_permille: 250,
    };
    let row = load_row(report);
    assert_eq!((row.running, row.queued), (3, 2));
    assert_eq!(row.waiting_uncached_tokens, 700);
    assert_eq!((row.kv_usage_permille, row.active_kv_permille), (250, 250));
    assert_eq!(row.live_rate, 90);
    assert_eq!((row.resident_tokens, row.resident_counted), (5_000, true));
    let uncounted = load_row(Report {
        resident_tokens: None,
        ..report
    });
    assert_eq!(
        (uncounted.resident_tokens, uncounted.resident_counted),
        (0, false)
    );
}

#[test]
fn the_replay_carries_no_rate_for_an_idle_worker() {
    let idle = Report {
        running: 0,
        queued: 0,
        resident_tokens: None,
        waiting_tokens: 0,
        throughput: 100,
        kv_usage_permille: 0,
    };
    assert_eq!(load_row(idle).live_rate, 0);
    assert_eq!(load_row(Report { running: 1, ..idle }).live_rate, 100);
}

struct Bed {
    engine: Engine,
    pool: Vec<Candidate>,
    scratch: Scratch,
    /// The host's clock, in microseconds.
    clock: u64,
}

impl Bed {
    fn new(row: &Row) -> Self {
        let engine = PolicySpec::power_of_two(metric_of(&row.metric))
            .expect("the preset's form")
            .validate()
            .expect("the form validates");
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

    fn decide(&mut self, prompt_tokens: Option<u32>, seed: u64) -> usize {
        self.clock += 1_000;
        let mut facts = RequestFacts::default();
        facts.model = "m";
        facts.prompt_tokens = prompt_tokens.unwrap_or(0);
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
        let pick = decision.pick().expect("a pick");
        pick.targets.first().expect("a target").position as usize
    }

    fn pick(&mut self, prompt_tokens: Option<u32>, seed: u64) -> usize {
        let picked = self.decide(prompt_tokens, seed);
        let candidate = &self.pool[picked];
        let mut target = smg_grand_central::engine::Target::default();
        target.position = candidate.position;
        target.id = candidate.id;
        target.dp_rank = candidate.dp_rank;
        target.pair = None;
        let mut lease = Lease::default();
        lease.issued_micros = self.clock;
        // A request of unknown size states none: the stage credits
        // its dispatch at its own mean.
        lease.tokens = prompt_tokens.unwrap_or(0);
        self.engine.on_dispatched(&lease, &target, Side::Single, 0);
        self.pool[picked].in_flight += 1;
        picked
    }

    fn report(&mut self, reports: &[Option<Report>]) {
        assert_eq!(reports.len(), self.pool.len(), "a report of every worker");
        self.clock += 1_000;
        for (candidate, report) in self.pool.iter_mut().zip(reports) {
            candidate.load = report.map(load_row);
            candidate.load_sampled_at_micros = self.clock;
        }
    }
}

fn replay(row: &Row) -> Outcome {
    match &row.outcome {
        Outcome::Sequence(_) => {
            let mut bed = Bed::new(row);
            let mut picked = Vec::new();
            for (n, step) in row.steps.iter().enumerate() {
                match step {
                    Step::Pick => picked.push(bed.pick(row.prompt_tokens, n as u64 + 1)),
                    Step::Report(reports) => bed.report(reports),
                }
            }
            Outcome::Sequence(picked)
        }
        Outcome::Counts { draws, .. } => {
            let mut bed = Bed::new(row);
            let mut counts = vec![0u32; row.workers.len()];
            for seed in 1..=u64::from(*draws) {
                counts[bed.decide(row.prompt_tokens, seed)] += 1;
            }
            Outcome::Counts {
                draws: *draws,
                counts,
            }
        }
    }
}

struct Apart {
    row: &'static str,
    here: &'static [usize],
    rule: &'static str,
}

const APART: &[Apart] = &[Apart {
    row: "resident-tokens-the-mean-context-counts-the-queued-requests-with-the-running",
    here: &[1],
    rule:
        "resident-work derives mean context from running requests alone and adds queued token work",
}];

fn held(name: &str, recorded: &Outcome, here: &Outcome) -> Option<String> {
    let same = same_outcome(recorded, here);
    match APART.iter().find(|apart| apart.row == name) {
        None => (!same).then(|| format!("recorded {recorded:?}, replayed {here:?}")),
        Some(apart) if same => Some(format!(
            "it replays as recorded now ({}): take the row out of APART",
            apart.rule
        )),
        Some(apart) => {
            let as_its_entry =
                matches!(here, Outcome::Sequence(picks) if picks.as_slice() == apart.here);
            (!as_its_entry).then(|| {
                format!(
                    "recorded {recorded:?}, apart by its entry {:?}, replayed {here:?}",
                    apart.here
                )
            })
        }
    }
}

#[derive(Deserialize)]
struct Sheet {
    rows: Vec<Row>,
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
        .filter_map(|row| {
            held(&row.name, &row.outcome, &replay(row))
                .map(|why| format!("{source}: {}: {why}", row.name))
        })
        .collect();
    (sheet.rows.len(), defects)
}

/// Rows copied from the recorded sheet, one or more of each form.
pub const INLINE: &str = r#"{
  "recorded_from": "7b281d51c3970c29bbd040dd318e3aa50d4c540d",
  "policy": "power_of_two",
  "rows": [
    {
      "name": "resident-tokens-each-request-priced-at-100k",
      "metric": "resident_tokens:100000",
      "workers": [
        {"in_flight": 4, "report": {"running": 4, "queued": 0, "resident_tokens": 900000, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 0}},
        {"in_flight": 12, "report": {"running": 12, "queued": 0, "resident_tokens": 130000, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 0}},
        {"in_flight": 5, "report": {"running": 5, "queued": 0, "resident_tokens": 810000, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 0}},
        {"in_flight": 2, "report": {"running": 2, "queued": 0, "resident_tokens": 950000, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 0}}
      ],
      "prompt_tokens": 20000,
      "steps": ["pick", "pick", "pick", "pick", "pick", "pick", "pick", "pick", "pick", "pick", "pick", "pick"],
      "outcome": {"sequence": [3, 3, 0, 2, 1, 3, 0, 2, 1, 3, 0, 2]}
    },
    {
      "name": "resident-tokens-a-request-of-unknown-size-is-credited-at-the-mean-prefill",
      "metric": "resident_tokens:500",
      "workers": [
        {"in_flight": 1, "report": {"running": 1, "queued": 0, "resident_tokens": 3000, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 0}},
        {"in_flight": 1, "report": {"running": 1, "queued": 0, "resident_tokens": 3600, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 0}},
        {"in_flight": 1, "report": {"running": 1, "queued": 0, "resident_tokens": 4500, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 0}}
      ],
      "prompt_tokens": null,
      "steps": ["pick", "pick", "pick", "pick", "pick", "pick", "pick", "pick", "pick"],
      "outcome": {"sequence": [0, 1, 2, 0, 1, 2, 0, 1, 2]}
    },
    {
      "name": "resident-tokens-a-new-report-releases-the-credit",
      "metric": "resident_tokens:1000",
      "workers": [
        {"in_flight": 1, "report": {"running": 1, "queued": 0, "resident_tokens": 2000, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 0}},
        {"in_flight": 1, "report": {"running": 1, "queued": 0, "resident_tokens": 4000, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 0}}
      ],
      "prompt_tokens": 1500,
      "steps": ["pick", "pick", "pick", {"report": [{"running": 1, "queued": 0, "resident_tokens": 2000, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 0}, {"running": 1, "queued": 0, "resident_tokens": 4000, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 0}]}, "pick", "pick", "pick"],
      "outcome": {"sequence": [0, 1, 0, 0, 1, 0]}
    },
    {
      "name": "resident-tokens-requests-in-transit-are-priced-at-the-mean-context",
      "metric": "resident_tokens:1000",
      "workers": [
        {"in_flight": 5, "report": {"running": 2, "queued": 0, "resident_tokens": 8000, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 0}},
        {"in_flight": 3, "report": {"running": 3, "queued": 0, "resident_tokens": 21500, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 0}},
        {"in_flight": 1, "report": {"running": 1, "queued": 0, "resident_tokens": 26500, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 0}}
      ],
      "prompt_tokens": 1000,
      "steps": ["pick", "pick", "pick", "pick", "pick", "pick"],
      "outcome": {"sequence": [1, 0, 1, 0, 2, 1]}
    },
    {
      "name": "resident-tokens-the-mean-context-counts-the-queued-requests-with-the-running",
      "metric": "resident_tokens:1000",
      "workers": [
        {"in_flight": 5, "report": {"running": 2, "queued": 2, "resident_tokens": 8000, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 0}},
        {"in_flight": 1, "report": {"running": 1, "queued": 0, "resident_tokens": 15000, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 0}}
      ],
      "prompt_tokens": 1000,
      "steps": ["pick"],
      "outcome": {"sequence": [0]}
    },
    {
      "name": "resident-tokens-a-worker-that-does-not-count-them-scores-from-its-best-peer",
      "metric": "resident_tokens:0",
      "workers": [
        {"in_flight": 2, "report": {"running": 2, "queued": 0, "resident_tokens": 500000, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 0}},
        {"in_flight": 2, "report": {"running": 1, "queued": 0, "resident_tokens": null, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 0}}
      ],
      "prompt_tokens": 1000,
      "steps": ["pick", "pick", "pick", "pick", "pick"],
      "outcome": {"sequence": [0, 0, 0, 0, 0]}
    },
    {
      "name": "resident-tokens-nobody-counts-them-the-in-flight-count-decides",
      "metric": "resident_tokens:1000",
      "workers": [
        {"in_flight": 5, "report": {"running": 5, "queued": 0, "resident_tokens": null, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 0}},
        {"in_flight": 1, "report": null},
        {"in_flight": 4, "report": {"running": 4, "queued": 0, "resident_tokens": null, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 0}}
      ],
      "prompt_tokens": 1000,
      "steps": ["pick", "pick", "pick"],
      "outcome": {"sequence": [1, 1, 1]}
    },
    {
      "name": "resident-tokens-equal-work-is-drawn",
      "metric": "resident_tokens:1000",
      "workers": [
        {"in_flight": 2, "report": {"running": 2, "queued": 0, "resident_tokens": 6000, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 0}},
        {"in_flight": 2, "report": {"running": 2, "queued": 0, "resident_tokens": 6000, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 0}},
        {"in_flight": 2, "report": {"running": 2, "queued": 0, "resident_tokens": 6001, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 0}}
      ],
      "prompt_tokens": 1000,
      "steps": [],
      "outcome": {"counts": {"draws": 6000, "counts": [2975, 3025, 0]}}
    },
    {
      "name": "resident-tokens-an-idle-worker-that-does-not-count-them-ties-with-its-best-peer",
      "metric": "resident_tokens:1000",
      "workers": [
        {"in_flight": 2, "report": {"running": 2, "queued": 0, "resident_tokens": 6000, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 0}},
        {"in_flight": 0, "report": {"running": 0, "queued": 0, "resident_tokens": null, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 0}}
      ],
      "prompt_tokens": 1000,
      "steps": [],
      "outcome": {"counts": {"draws": 6000, "counts": [2994, 3006]}}
    },
    {
      "name": "resident-tokens-a-running-worker-that-reports-zero-of-them-takes-the-request",
      "metric": "resident_tokens:1000",
      "workers": [
        {"in_flight": 2, "report": {"running": 2, "queued": 0, "resident_tokens": 6000, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 0}},
        {"in_flight": 1, "report": {"running": 1, "queued": 0, "resident_tokens": 0, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 0}}
      ],
      "prompt_tokens": 1000,
      "steps": [],
      "outcome": {"counts": {"draws": 6000, "counts": [0, 6000]}}
    },
    {
      "name": "resident-tokens-an-idle-worker-with-no-report-ties-with-the-best-of-two-peers",
      "metric": "resident_tokens:1000",
      "workers": [
        {"in_flight": 2, "report": {"running": 2, "queued": 0, "resident_tokens": 6000, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 0}},
        {"in_flight": 2, "report": {"running": 2, "queued": 0, "resident_tokens": 9000, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 0}},
        {"in_flight": 0, "report": null}
      ],
      "prompt_tokens": 1000,
      "steps": [],
      "outcome": {"counts": {"draws": 6000, "counts": [3029, 0, 2971]}}
    },
    {
      "name": "resident-tokens-every-worker-counts-them-and-the-worker-idle-at-its-report-holds-three-in-transit",
      "metric": "resident_tokens:1000",
      "workers": [
        {"in_flight": 2, "report": {"running": 2, "queued": 0, "resident_tokens": 6000, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 0}},
        {"in_flight": 3, "report": {"running": 0, "queued": 0, "resident_tokens": 0, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 0}}
      ],
      "prompt_tokens": 1000,
      "steps": ["pick", "pick", "pick", "pick"],
      "outcome": {"sequence": [1, 0, 1, 0]}
    },
    {
      "name": "resident-tokens-nobody-counts-them-and-the-worker-idle-at-its-report-holds-thirty-over-twenty-picks",
      "metric": "resident_tokens:1000",
      "workers": [
        {"in_flight": 30, "report": {"running": 0, "queued": 0, "resident_tokens": null, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 0}},
        {"in_flight": 1, "report": {"running": 1, "queued": 0, "resident_tokens": null, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 0}}
      ],
      "prompt_tokens": 1000,
      "steps": ["pick", "pick", "pick", "pick", "pick", "pick", "pick", "pick", "pick", "pick", "pick", "pick", "pick", "pick", "pick", "pick", "pick", "pick", "pick", "pick"],
      "outcome": {"sequence": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]}
    },
    {
      "name": "resident-tokens-nobody-counts-them-a-peer-the-router-holds-nothing-on-beside-the-idle-report-that-holds-five",
      "metric": "resident_tokens:1000",
      "workers": [
        {"in_flight": 5, "report": {"running": 0, "queued": 0, "resident_tokens": null, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 0}},
        {"in_flight": 0, "report": {"running": 1, "queued": 0, "resident_tokens": null, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 0}}
      ],
      "prompt_tokens": 1000,
      "steps": [],
      "outcome": {"counts": {"draws": 6000, "counts": [0, 6000]}}
    },
    {
      "name": "resident-tokens-one-worker-counts-them-and-of-the-two-that-do-not-the-idle-report-holds-six",
      "metric": "resident_tokens:1000",
      "workers": [
        {"in_flight": 40, "report": {"running": 40, "queued": 0, "resident_tokens": 900000, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 0}},
        {"in_flight": 6, "report": {"running": 0, "queued": 0, "resident_tokens": null, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 0}},
        {"in_flight": 1, "report": {"running": 1, "queued": 0, "resident_tokens": null, "waiting_tokens": 0, "throughput": 0, "kv_usage_permille": 0}}
      ],
      "prompt_tokens": 1000,
      "steps": ["pick", "pick", "pick"],
      "outcome": {"sequence": [0, 0, 0]}
    },
    {
      "name": "least-requests-the-fewest-in-flight-beats-the-shorter-queue",
      "metric": "least_requests",
      "workers": [
        {"in_flight": 4, "report": {"running": 1, "queued": 0, "resident_tokens": null, "waiting_tokens": 0, "throughput": 100, "kv_usage_permille": 100}},
        {"in_flight": 5, "report": {"running": 1, "queued": 0, "resident_tokens": null, "waiting_tokens": 0, "throughput": 100, "kv_usage_permille": 100}},
        {"in_flight": 1, "report": {"running": 1, "queued": 0, "resident_tokens": null, "waiting_tokens": 50000, "throughput": 100, "kv_usage_permille": 100}},
        {"in_flight": 3, "report": {"running": 1, "queued": 0, "resident_tokens": null, "waiting_tokens": 0, "throughput": 100, "kv_usage_permille": 100}}
      ],
      "prompt_tokens": null,
      "steps": ["pick", "pick"],
      "outcome": {"sequence": [2, 2]}
    },
    {
      "name": "least-requests-equal-counts-go-to-the-shorter-queue",
      "metric": "least_requests",
      "workers": [
        {"in_flight": 2, "report": {"running": 1, "queued": 0, "resident_tokens": null, "waiting_tokens": 50000, "throughput": 100, "kv_usage_permille": 100}},
        {"in_flight": 2, "report": {"running": 1, "queued": 0, "resident_tokens": null, "waiting_tokens": 0, "throughput": 100, "kv_usage_permille": 100}},
        {"in_flight": 5, "report": {"running": 1, "queued": 0, "resident_tokens": null, "waiting_tokens": 0, "throughput": 100, "kv_usage_permille": 100}}
      ],
      "prompt_tokens": null,
      "steps": ["pick"],
      "outcome": {"sequence": [1]}
    },
    {
      "name": "requests-the-fewer-in-flight-of-two-drawn-workers",
      "metric": "requests",
      "workers": [
        {"in_flight": 0, "report": null},
        {"in_flight": 1, "report": null},
        {"in_flight": 2, "report": null},
        {"in_flight": 3, "report": null}
      ],
      "prompt_tokens": null,
      "steps": [],
      "outcome": {"counts": {"draws": 6000, "counts": [3013, 1986, 1001, 0]}}
    },
    {
      "name": "requests-fewer-in-flight-beats-the-shorter-queue",
      "metric": "requests",
      "workers": [
        {"in_flight": 5, "report": {"running": 1, "queued": 0, "resident_tokens": null, "waiting_tokens": 0, "throughput": 100, "kv_usage_permille": 100}},
        {"in_flight": 2, "report": {"running": 1, "queued": 0, "resident_tokens": null, "waiting_tokens": 50000, "throughput": 100, "kv_usage_permille": 100}}
      ],
      "prompt_tokens": null,
      "steps": ["pick", "pick"],
      "outcome": {"sequence": [1, 1]}
    },
    {
      "name": "expected-wait-the-better-of-two-drawn-workers",
      "metric": "expected_wait",
      "workers": [
        {"in_flight": 0, "report": null},
        {"in_flight": 1, "report": null},
        {"in_flight": 2, "report": null},
        {"in_flight": 3, "report": null}
      ],
      "prompt_tokens": null,
      "steps": [],
      "outcome": {"counts": {"draws": 6000, "counts": [2958, 2081, 961, 0]}}
    },
    {
      "name": "expected-wait-the-shorter-queue-beats-fewer-in-flight",
      "metric": "expected_wait",
      "workers": [
        {"in_flight": 5, "report": {"running": 1, "queued": 0, "resident_tokens": null, "waiting_tokens": 0, "throughput": 100, "kv_usage_permille": 100}},
        {"in_flight": 2, "report": {"running": 1, "queued": 0, "resident_tokens": null, "waiting_tokens": 50000, "throughput": 100, "kv_usage_permille": 100}}
      ],
      "prompt_tokens": null,
      "steps": ["pick", "pick"],
      "outcome": {"sequence": [0, 0]}
    }
  ]
}"#;

mod tests {
    use serde_json::{json, Value};

    use super::{replay_rows, APART, INLINE, POLICY};

    fn alone(row: &Value) -> Vec<String> {
        let sheet = json!({ "recorded_from": "a commit", "policy": POLICY, "rows": [row] });
        replay_rows(&sheet.to_string(), "a sheet").1
    }

    #[test]
    fn a_row_decided_apart_is_held_to_its_entry_until_it_replays() {
        let sheet: Value = serde_json::from_str(INLINE).expect("the inline sheet");
        let rows = sheet["rows"].as_array().expect("its rows");
        for apart in APART {
            let row = rows
                .iter()
                .find(|row| row["name"] == apart.row)
                .unwrap_or_else(|| panic!("{} is no inline row", apart.row));
            assert_eq!(alone(row), Vec::<String>::new(), "{}", apart.row);
            let mut as_here = row.clone();
            as_here["outcome"] = json!({ "sequence": apart.here });
            let defects = alone(&as_here);
            assert!(
                matches!(defects.as_slice(), [one]
                    if one.contains("take the row out of APART") && one.contains(apart.rule)),
                "{}: {defects:#?}",
                apart.row
            );
        }
    }

    #[test]
    fn a_row_is_held_to_what_was_recorded_or_to_its_entry() {
        let sheet: Value = serde_json::from_str(INLINE).expect("the inline sheet");
        let rows = sheet["rows"].as_array().expect("its rows");
        let mut row = rows[0].clone();
        assert_eq!(alone(&row), Vec::<String>::new());
        row["outcome"]["sequence"][0] = json!(0);
        let defects = alone(&row);
        assert!(
            matches!(defects.as_slice(), [one] if one.contains("recorded Sequence([0,")),
            "{defects:#?}"
        );
        for apart in APART {
            let mut third = rows
                .iter()
                .find(|row| row["name"] == apart.row)
                .unwrap_or_else(|| panic!("{} is no inline row", apart.row))
                .clone();
            third["steps"] = json!(["pick", "pick"]);
            let defects = alone(&third);
            assert!(
                matches!(defects.as_slice(), [one] if one.contains("apart by its entry")),
                "{}: {defects:#?}",
                apart.row
            );
        }
    }
}
