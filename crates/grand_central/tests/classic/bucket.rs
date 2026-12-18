//! Replay classic bucket placements. Decide and book each request at its recorded offset
//! in milliseconds from the row's start so window cuts match the recorder's adjustments.
//! The classic size doubles as the prompt token count and the lease charge.
//!
//! Answers use zero-based worker numbers in listing order. The host reports a join
//! on registration and a removal on departure. See `Bed::serve` for model updates.
//! The classic policy lists prefill workers and draws for unlisted regular pools.
//! For regular pools the single-phase picker draws because the bucket scorer places nothing.

use serde::Deserialize;
use smg_grand_central::{
    document::PolicySpec,
    engine::{Candidate, Constraints, Engine, Phase, PoolFacts, RequestFacts, Scratch, WorkerId},
    stages::Lifecycle,
    tracking::{Lease, Membership},
};

use crate::{same_outcome, Outcome};

pub const POLICY: &str = "bucket";

/// Runs with distinct seeds check that a sequence repeats across fresh engines.
const RUNS: u32 = 32;

/// Start above zero in microseconds so no request sees the sentinel for an absent clock.
const START_MICROS: u64 = 1_000_000_000;

const MODEL: &str = "m";

#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Config {
    balance_abs_threshold: u32,
    balance_rel_threshold: f32,
    bucket_adjust_interval_secs: u32,
}

/// The defaults of the gateway's flags, which the preset carries.
const FLAGS: Config = Config {
    balance_abs_threshold: 64,
    balance_rel_threshold: 1.5,
    bucket_adjust_interval_secs: 5,
};

impl Config {
    /// Leave the preset untouched for default rows so they also test its defaults.
    fn spec(self) -> PolicySpec {
        let preset = PolicySpec::preset(POLICY).expect("the preset's form");
        if self == FLAGS {
            return preset;
        }
        let mut document = serde_json::to_value(preset).expect("the preset serializes");
        document["profiles"][POLICY]["score"][0] = serde_json::json!({
            "bucket": {
                "abs_threshold": self.balance_abs_threshold,
                "rel_threshold": self.balance_rel_threshold,
                "adjust_interval_s": self.bucket_adjust_interval_secs,
            }
        });
        serde_json::from_value(document).expect("the preset with the row's numbers")
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    at_ms: u64,
    #[serde(default)]
    tokens: Option<u32>,
    #[serde(default)]
    text: Option<u32>,
    /// The workers an earlier attempt of the request already tried.
    #[serde(default)]
    tried: Vec<usize>,
}

impl Request {
    /// Use the text's character count if tokens are absent, or zero if both are absent.
    fn size(&self) -> u32 {
        self.tokens.or(self.text).unwrap_or(0)
    }
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Step {
    Pick(Request),
    /// Whether each worker is ready, from here on.
    Ready(Vec<bool>),
    /// A prefill worker registers, under the next number.
    Join,
    Leave(usize),
    /// The worker of this number is updated to serve another model.
    Unserve(usize),
    Serve(usize),
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Pool {
    Prefill,
    Regular,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Row {
    name: String,
    config: Config,
    pool: Pool,
    workers: usize,
    steps: Vec<Step>,
    outcome: Outcome,
}

struct Bed {
    engine: Engine,
    phase: Phase,
    /// Host order. The parallel `numbers` vector maps view positions to worker numbers.
    view: Vec<Candidate>,
    numbers: Vec<usize>,
    /// Whether each worker ever numbered is ready.
    ready: Vec<bool>,
    scratch: Scratch,
    seed: u64,
}

impl Bed {
    fn new(row: &Row, run: u32) -> Result<Self, String> {
        let engine = row
            .config
            .spec()
            .validate()
            .map_err(|err| err.to_string())?;
        let mut bed = Self {
            engine,
            phase: match row.pool {
                Pool::Prefill => Phase::Prefill,
                Pool::Regular => Phase::Single,
            },
            view: Vec::new(),
            numbers: Vec::new(),
            ready: Vec::new(),
            scratch: Scratch::new(),
            seed: u64::from(run) * 1_000_000,
        };
        for _ in 0..row.workers {
            bed.join();
        }
        Ok(bed)
    }

    fn settle(&mut self) {
        for (position, (row, &number)) in self.view.iter_mut().zip(&self.numbers).enumerate() {
            row.position = position as u32;
            row.health.healthy = self.ready[number];
        }
    }

    fn row_of(number: usize) -> Candidate {
        let mut row = Candidate::default();
        row.id = WorkerId(1_000 + number as u64);
        row.key = 1_000 + number as u32;
        row.health.healthy = true;
        row
    }

    fn join(&mut self) {
        let number = self.ready.len();
        let row = Self::row_of(number);
        self.view.push(row);
        self.numbers.push(number);
        self.ready.push(true);
        self.settle();
        self.engine.on_membership(&Membership::Added(row.id));
    }

    fn unlisted(&mut self, number: usize) -> Candidate {
        let at = self
            .numbers
            .iter()
            .position(|&listed| listed == number)
            .expect("a worker of the view");
        let gone = self.view.remove(at);
        self.numbers.remove(at);
        self.settle();
        gone
    }

    fn leave(&mut self, number: usize) {
        let gone = self.unlisted(number);
        self.engine.on_membership(&Membership::Removed(gone.id));
    }

    /// Losing the model is a membership change for that model only. The worker keeps its id.
    fn unserve(&mut self, number: usize) {
        let gone = self.unlisted(number);
        let models = [MODEL.to_owned()];
        self.engine
            .on_membership(&Membership::left(gone.id, &models));
    }

    /// Like the host, append a returning worker without announcing a new registration.
    fn serve(&mut self, number: usize) {
        self.view.push(Self::row_of(number));
        self.numbers.push(number);
        self.settle();
    }

    fn set_ready(&mut self, ready: &[bool]) {
        assert_eq!(ready.len(), self.ready.len(), "a word on every worker");
        self.ready.copy_from_slice(ready);
        self.settle();
    }

    fn place(&mut self, request: &Request) -> usize {
        self.seed += 1;
        let now_micros = START_MICROS + request.at_ms * 1_000;
        let tried: Vec<WorkerId> = request
            .tried
            .iter()
            .map(|&number| WorkerId(1_000 + number as u64))
            .collect();
        let mut facts = RequestFacts::default();
        facts.model = MODEL;
        facts.phase = self.phase;
        facts.prompt_tokens = request.size();
        facts.tried = &tried;
        facts.seed = self.seed;
        facts.now_micros = now_micros;
        let mut pool = PoolFacts::default();
        pool.pool_size = self.view.len() as u32;
        pool.generation = 1;
        let decision = self.engine.decide(
            &facts,
            &pool,
            &self.view,
            &Constraints::default(),
            &mut self.scratch,
        );
        let mut lease = Lease::default();
        lease.tokens = request.size();
        lease.issued_micros = now_micros;
        self.engine.on_decision_issued(&lease, &decision);
        let target = *decision
            .pick()
            .expect("a pick")
            .targets
            .first()
            .expect("a target");
        self.numbers[target.position as usize]
    }
}

impl Row {
    fn run(&self, run: u32) -> Result<Vec<usize>, String> {
        let mut bed = Bed::new(self, run)?;
        let mut answers = Vec::new();
        for step in &self.steps {
            match step {
                Step::Pick(request) => answers.push(bed.place(request)),
                Step::Ready(ready) => bed.set_ready(ready),
                Step::Join => bed.join(),
                Step::Leave(number) => bed.leave(*number),
                Step::Unserve(number) => bed.unserve(*number),
                Step::Serve(number) => bed.serve(*number),
            }
        }
        Ok(answers)
    }

    fn numbered(&self) -> usize {
        self.workers
            + self
                .steps
                .iter()
                .filter(|step| matches!(step, Step::Join))
                .count()
    }

    fn counted(&self, draws: u32) -> Result<Outcome, String> {
        let mut counts = vec![0u32; self.numbered()];
        for run in 0..draws {
            if let Some(&last) = self.run(run)?.last() {
                counts[last] += 1;
            }
        }
        Ok(Outcome::Counts { draws, counts })
    }

    /// If runs disagree, count last picks so the result cannot match a recorded sequence.
    fn decided(&self) -> Result<Outcome, String> {
        if let Outcome::Counts { draws, .. } = self.outcome {
            return self.counted(draws);
        }
        let first = self.run(0)?;
        for run in 1..RUNS {
            if self.run(run)? != first {
                return self.counted(RUNS);
            }
        }
        Ok(Outcome::Sequence(first))
    }
}

/// An exception must match `here` and still differ from the recording.
/// The gateway lists workers in a model's bucket only at registration. A worker that
/// missed one can be offered on return but gets no size until some worker registers.
struct Apart {
    row: &'static str,
    here: &'static [usize],
    rule: &'static str,
}

/// Here the first decision that sees the returning worker lists it last and splits
/// the span evenly again.
const APART: &[Apart] = &[Apart {
    row: "a-worker-away-at-a-registration-is-listed-no-longer",
    here: &[0, 1, 2, 3, 1, 0],
    rule: "a worker that serves its model again is listed at the first decision that shows it",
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
            let why = match row.decided() {
                Ok(here) => held(&row.name, &row.outcome, &here),
                Err(why) => Some(format!("refused here: {why}")),
            };
            why.map(|why| format!("{source}: {}: {why}", row.name))
        })
        .collect();
    (sheet.rows.len(), defects)
}

/// Rows copied from the recorded sheet, one or more of each form.
pub const INLINE: &str = r#"{
  "recorded_from": "972991f5a960b3161eef854921aefb27cd661b29",
  "policy": "bucket",
  "rows": [
    {
      "name": "a-size-goes-to-the-owner-of-its-range-in-an-even-split-of-four",
      "config": {"balance_abs_threshold": 1000000000, "balance_rel_threshold": 1.5, "bucket_adjust_interval_secs": 5},
      "pool": "prefill",
      "workers": 4,
      "steps": [
        {"pick": {"at_ms": 0, "tokens": 0}},
        {"pick": {"at_ms": 0, "tokens": 1023}},
        {"pick": {"at_ms": 0, "tokens": 1024}},
        {"pick": {"at_ms": 0, "tokens": 2047}},
        {"pick": {"at_ms": 0, "tokens": 2048}},
        {"pick": {"at_ms": 0, "tokens": 3071}},
        {"pick": {"at_ms": 0, "tokens": 3072}},
        {"pick": {"at_ms": 0, "tokens": 4096}},
        {"pick": {"at_ms": 0, "tokens": 100000}}
      ],
      "outcome": {"sequence": [0, 0, 1, 1, 2, 2, 3, 3, 3]}
    },
    {
      "name": "a-request-is-sized-by-its-tokens-then-by-its-text-then-at-zero",
      "config": {"balance_abs_threshold": 1000000000, "balance_rel_threshold": 1.5, "bucket_adjust_interval_secs": 5},
      "pool": "prefill",
      "workers": 4,
      "steps": [
        {"pick": {"at_ms": 0, "text": 1023}},
        {"pick": {"at_ms": 0, "text": 1024}},
        {"pick": {"at_ms": 0, "text": 3072}},
        {"pick": {"at_ms": 0, "tokens": 100, "text": 3500}},
        {"pick": {"at_ms": 0}}
      ],
      "outcome": {"sequence": [0, 1, 3, 0, 0]}
    },
    {
      "name": "an-owner-that-is-not-ready-hands-its-size-to-the-worker-below-then-above",
      "config": {"balance_abs_threshold": 1000000000, "balance_rel_threshold": 1.5, "bucket_adjust_interval_secs": 5},
      "pool": "prefill",
      "workers": 4,
      "steps": [
        {"ready": [true, false, true, true]},
        {"pick": {"at_ms": 0, "tokens": 1500}},
        {"ready": [false, false, true, true]},
        {"pick": {"at_ms": 0, "tokens": 1500}},
        {"pick": {"at_ms": 0, "tokens": 100}},
        {"ready": [true, true, true, false]},
        {"pick": {"at_ms": 0, "tokens": 3500}},
        {"ready": [false, false, false, true]},
        {"pick": {"at_ms": 0, "tokens": 100}}
      ],
      "outcome": {"sequence": [0, 2, 2, 2, 3]}
    },
    {
      "name": "the-balance-rule-spills-a-size-to-the-least-booked-worker",
      "config": {"balance_abs_threshold": 64, "balance_rel_threshold": 1.5, "bucket_adjust_interval_secs": 5},
      "pool": "prefill",
      "workers": 3,
      "steps": [
        {"pick": {"at_ms": 0, "tokens": 100}},
        {"pick": {"at_ms": 0, "tokens": 100}},
        {"pick": {"at_ms": 0, "tokens": 100}},
        {"pick": {"at_ms": 0, "tokens": 100}},
        {"pick": {"at_ms": 0, "tokens": 100}},
        {"pick": {"at_ms": 0, "tokens": 100}},
        {"pick": {"at_ms": 0, "tokens": 100}}
      ],
      "outcome": {"sequence": [0, 1, 2, 0, 1, 2, 0]}
    },
    {
      "name": "a-difference-at-the-absolute-threshold-does-not-spill",
      "config": {"balance_abs_threshold": 64, "balance_rel_threshold": 1.5, "bucket_adjust_interval_secs": 5},
      "pool": "prefill",
      "workers": 2,
      "steps": [
        {"pick": {"at_ms": 0, "tokens": 64}},
        {"pick": {"at_ms": 0, "tokens": 0}},
        {"pick": {"at_ms": 0, "tokens": 1}},
        {"pick": {"at_ms": 0, "tokens": 0}}
      ],
      "outcome": {"sequence": [0, 0, 0, 1]}
    },
    {
      "name": "the-relative-part-holds-a-spill-back-under-a-ratio-of-1-5",
      "config": {"balance_abs_threshold": 64, "balance_rel_threshold": 1.5, "bucket_adjust_interval_secs": 5},
      "pool": "prefill",
      "workers": 2,
      "steps": [
        {"pick": {"at_ms": 0, "tokens": 2048}},
        {"pick": {"at_ms": 0, "tokens": 2048}},
        {"pick": {"at_ms": 0, "tokens": 3000}},
        {"pick": {"at_ms": 0, "tokens": 2100}},
        {"pick": {"at_ms": 0, "tokens": 2100}},
        {"pick": {"at_ms": 0, "tokens": 2100}}
      ],
      "outcome": {"sequence": [1, 0, 1, 0, 1, 0]}
    },
    {
      "name": "the-first-request-after-a-quiet-interval-is-weighed-by-the-bookings-it-ends",
      "config": {"balance_abs_threshold": 64, "balance_rel_threshold": 1.5, "bucket_adjust_interval_secs": 5},
      "pool": "prefill",
      "workers": 2,
      "steps": [
        {"pick": {"at_ms": 0, "tokens": 100}},
        {"pick": {"at_ms": 1000, "tokens": 100}},
        {"pick": {"at_ms": 2000, "tokens": 100}},
        {"pick": {"at_ms": 12000, "tokens": 100}},
        {"pick": {"at_ms": 12100, "tokens": 100}}
      ],
      "outcome": {"sequence": [0, 1, 0, 1, 0]}
    },
    {
      "name": "an-interval-s-end-cuts-the-ranges-again-by-the-sizes-seen",
      "config": {"balance_abs_threshold": 1000000000, "balance_rel_threshold": 1.5, "bucket_adjust_interval_secs": 5},
      "pool": "prefill",
      "workers": 3,
      "steps": [
        {"pick": {"at_ms": 0, "tokens": 100}},
        {"pick": {"at_ms": 0, "tokens": 100}},
        {"pick": {"at_ms": 0, "tokens": 100}},
        {"pick": {"at_ms": 0, "tokens": 100}},
        {"pick": {"at_ms": 0, "tokens": 100}},
        {"pick": {"at_ms": 0, "tokens": 100}},
        {"pick": {"at_ms": 0, "tokens": 100}},
        {"pick": {"at_ms": 0, "tokens": 100}},
        {"pick": {"at_ms": 0, "tokens": 100}},
        {"pick": {"at_ms": 0, "tokens": 100}},
        {"pick": {"at_ms": 0, "tokens": 400}},
        {"pick": {"at_ms": 0, "tokens": 400}},
        {"pick": {"at_ms": 0, "tokens": 400}},
        {"pick": {"at_ms": 0, "tokens": 400}},
        {"pick": {"at_ms": 0, "tokens": 400}},
        {"pick": {"at_ms": 0, "tokens": 1500}},
        {"pick": {"at_ms": 0, "tokens": 1500}},
        {"pick": {"at_ms": 4000, "tokens": 400}},
        {"pick": {"at_ms": 5001, "tokens": 400}},
        {"pick": {"at_ms": 5001, "tokens": 100}},
        {"pick": {"at_ms": 5001, "tokens": 401}},
        {"pick": {"at_ms": 5001, "tokens": 1500}}
      ],
      "outcome": {"sequence": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 2, 2]}
    },
    {
      "name": "fewer-sizes-than-workers-leave-a-worker-without-a-range",
      "config": {"balance_abs_threshold": 1000000000, "balance_rel_threshold": 1.5, "bucket_adjust_interval_secs": 5},
      "pool": "prefill",
      "workers": 3,
      "steps": [
        {"pick": {"at_ms": 0, "tokens": 200}},
        {"pick": {"at_ms": 0, "tokens": 200}},
        {"pick": {"at_ms": 0, "tokens": 200}},
        {"pick": {"at_ms": 5001, "tokens": 150}},
        {"ready": [false, true, true]},
        {"pick": {"at_ms": 5001, "tokens": 150}},
        {"ready": [true, true, false]},
        {"pick": {"at_ms": 5001, "tokens": 5000}},
        {"ready": [false, true, false]},
        {"pick": {"at_ms": 5001, "tokens": 5000}}
      ],
      "outcome": {"sequence": [0, 0, 0, 0, 2, 0, 1]}
    },
    {
      "name": "a-worker-that-leaves-hands-its-range-to-the-worker-below",
      "config": {"balance_abs_threshold": 1000000000, "balance_rel_threshold": 1.5, "bucket_adjust_interval_secs": 5},
      "pool": "prefill",
      "workers": 3,
      "steps": [
        {"pick": {"at_ms": 0, "tokens": 1500}},
        {"leave": 1},
        {"pick": {"at_ms": 0, "tokens": 1500}},
        {"pick": {"at_ms": 0, "tokens": 2730}},
        {"pick": {"at_ms": 5001, "tokens": 1500}},
        {"pick": {"at_ms": 5001, "tokens": 1501}}
      ],
      "outcome": {"sequence": [1, 0, 2, 0, 2]}
    },
    {
      "name": "a-worker-that-serves-its-model-again-takes-its-range-again",
      "config": {"balance_abs_threshold": 1000000000, "balance_rel_threshold": 1.5, "bucket_adjust_interval_secs": 5},
      "pool": "prefill",
      "workers": 3,
      "steps": [
        {"pick": {"at_ms": 0, "tokens": 100}},
        {"unserve": 0},
        {"pick": {"at_ms": 0, "tokens": 100}},
        {"pick": {"at_ms": 0, "tokens": 1500}},
        {"serve": 0},
        {"pick": {"at_ms": 0, "tokens": 100}},
        {"pick": {"at_ms": 0, "tokens": 1500}},
        {"pick": {"at_ms": 0, "tokens": 3000}}
      ],
      "outcome": {"sequence": [0, 1, 1, 0, 1, 2]}
    },
    {
      "name": "a-worker-away-at-a-registration-is-listed-no-longer",
      "config": {"balance_abs_threshold": 1000000000, "balance_rel_threshold": 1.5, "bucket_adjust_interval_secs": 5},
      "pool": "prefill",
      "workers": 3,
      "steps": [
        {"pick": {"at_ms": 0, "tokens": 100}},
        {"unserve": 0},
        "join",
        {"pick": {"at_ms": 0, "tokens": 100}},
        {"pick": {"at_ms": 0, "tokens": 1500}},
        {"pick": {"at_ms": 0, "tokens": 3000}},
        {"serve": 0},
        {"pick": {"at_ms": 0, "tokens": 100}},
        {"pick": {"at_ms": 0, "tokens": 3500}}
      ],
      "outcome": {"sequence": [0, 1, 2, 3, 1, 3]}
    },
    {
      "name": "a-pool-nobody-listed-is-drawn-from",
      "config": {"balance_abs_threshold": 64, "balance_rel_threshold": 1.5, "bucket_adjust_interval_secs": 5},
      "pool": "regular",
      "workers": 4,
      "steps": [
        {"pick": {"at_ms": 0, "tokens": 1500}}
      ],
      "outcome": {"counts": {"draws": 6000, "counts": [1500, 1531, 1498, 1471]}}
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

    /// Keep every exception inline so it is checked even without a sheet.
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
        row["outcome"]["sequence"][0] = json!(3);
        let defects = alone(&row);
        assert!(
            matches!(defects.as_slice(), [one] if one.contains("recorded Sequence([3,")),
            "{defects:#?}"
        );
        for apart in APART {
            let mut third = rows
                .iter()
                .find(|row| row["name"] == apart.row)
                .unwrap_or_else(|| panic!("{} is no inline row", apart.row))
                .clone();
            // The row's last request at another size: a third outcome.
            let last = third["steps"].as_array().expect("its steps").len() - 1;
            third["steps"][last]["pick"]["tokens"] = json!(1_500);
            let defects = alone(&third);
            assert!(
                matches!(defects.as_slice(), [one] if one.contains("apart by its entry")),
                "{}: {defects:#?}",
                apart.row
            );
        }
    }
}
