//! The classic bucket rows: a pool of prefill workers the policy lists, its
//! configuration, requests of given sizes on a clock and the worker each one
//! was placed on.
//!
//! A request's size is what the classic policy read: its token count, else
//! the characters of its text, else zero. This side hands that number to the
//! decision as the prompt's tokens and books it on the worker the decision
//! named, as an issued decision's lease does. A row's clock is the host's:
//! a request at `at_ms` is decided and booked that many milliseconds after
//! the row's start, so the scorer's window and its cut run on the times the
//! recorder ran the classic policy's window and adjustment on.
//!
//! A row's workers are numbered from zero in the order they were listed; a
//! worker that joins takes the next number and is reported to the engine
//! as a join, as a host in process reports a registration, and one that
//! leaves is reported as removed and leaves the view. A worker an update takes
//! the row's model from leaves the view under the word of a model that left
//! its id ([`Membership::Left`]), and keeps its id: when an update gives the
//! model back it stands last in the view, as in the host's list of the
//! model, and no word is said. One recorded row is decided apart here, by
//! the rule its entry states ([`APART`]). An answer is a worker's
//! number. A row over a pool of regular workers is one nobody listed: the
//! classic policy draws for it, and this side decides it under the single
//! phase, where the scorer places nothing and the picker draws.

use serde::Deserialize;
use smg_grand_central::{
    document::PolicySpec,
    engine::{Candidate, Constraints, Engine, Phase, PoolFacts, RequestFacts, Scratch, WorkerId},
    stages::Lifecycle,
    tracking::{Lease, Membership},
};

use crate::{same_outcome, Outcome};

/// The classic policy these rows record, as a sheet's head names it, and
/// the preset that replays it.
pub const POLICY: &str = "bucket";

/// How many times a row of steps is decided, each from a fresh engine under
/// its own seeds: a row no draw decides gives one sequence every time.
const RUNS: u32 = 32;

/// The host's clock at a row's start, in microseconds: past zero, so no
/// instant of a row reads as no clock.
const START_MICROS: u64 = 1_000_000_000;

/// The model every row's requests name.
const MODEL: &str = "m";

/// The policy's configuration, in the gateway's own spelling.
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
    /// The preset as named for a row recorded under the flags' defaults, so
    /// the preset's own numbers are held to those rows; for any other row,
    /// the preset with the row's numbers in its bucket stage.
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

/// One request: the row's clock at its placement and what it is sized by.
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
    /// The size the classic policy read: the token count, else the text's
    /// characters, else zero.
    fn size(&self) -> u32 {
        self.tokens.or(self.text).unwrap_or(0)
    }
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Step {
    /// One request.
    Pick(Request),
    /// Whether each worker is ready, from here on.
    Ready(Vec<bool>),
    /// A prefill worker registers, under the next number.
    Join,
    /// The worker of this number leaves.
    Leave(usize),
    /// The worker of this number is updated to serve another model.
    Unserve(usize),
    /// The worker of this number is updated to serve the row's model again.
    Serve(usize),
}

/// Which pool a row's workers are: prefill workers the classic policy
/// listed, or regular workers nobody listed.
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
    /// How many workers the row starts with, numbered from zero.
    workers: usize,
    steps: Vec<Step>,
    outcome: Outcome,
}

/// A fresh engine over the row's view.
struct Bed {
    engine: Engine,
    phase: Phase,
    /// The model's workers that have not left, in the order its host lists
    /// them, and the number of each row: their numbers' order, but for a
    /// worker that serves the model again, which stands last.
    view: Vec<Candidate>,
    numbers: Vec<usize>,
    /// Whether each worker ever numbered is ready.
    ready: Vec<bool>,
    scratch: Scratch,
    /// The seed of the next decision: each has its own.
    seed: u64,
}

impl Bed {
    /// The bed, or the validator's words when this crate does not build the
    /// row's form. `run` separates the seeds of a row's runs.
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

    /// The view's rows stand at their own positions, each as ready as its
    /// worker.
    fn settle(&mut self) {
        for (position, (row, &number)) in self.view.iter_mut().zip(&self.numbers).enumerate() {
            row.position = position as u32;
            row.health.healthy = self.ready[number];
        }
    }

    /// The row of the worker `number`, under the id and the key it keeps.
    fn row_of(number: usize) -> Candidate {
        let mut row = Candidate::default();
        row.id = WorkerId(1_000 + number as u64);
        row.key = 1_000 + number as u32;
        row.health.healthy = true;
        row
    }

    /// A worker registers: it stands last in the view, and the host says
    /// the word of a join, as a host in process does at a registration.
    fn join(&mut self) {
        let number = self.ready.len();
        let row = Self::row_of(number);
        self.view.push(row);
        self.numbers.push(number);
        self.ready.push(true);
        self.settle();
        self.engine.on_membership(&Membership::Added(row.id));
    }

    /// The worker `number` out of the view: its row.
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

    /// An update takes the model from the worker: it leaves the model's
    /// view, and the host says that the model left its id.
    fn unserve(&mut self, number: usize) {
        let gone = self.unlisted(number);
        let models = [MODEL.to_owned()];
        self.engine
            .on_membership(&Membership::left(gone.id, &models));
    }

    /// An update gives the model back: the worker stands last in the
    /// model's view, under the id it kept, and the host says nothing.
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

    /// One request decided and booked: the number of its first target.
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
    /// The row's steps decided once from a fresh engine: the worker each
    /// request went to.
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

    /// How many workers the row ever numbers.
    fn numbered(&self) -> usize {
        self.workers
            + self
                .steps
                .iter()
                .filter(|step| matches!(step, Step::Join))
                .count()
    }

    /// How often each worker took the row's last request over `draws` runs,
    /// each from a fresh engine.
    fn counted(&self, draws: u32) -> Result<Outcome, String> {
        let mut counts = vec![0u32; self.numbered()];
        for run in 0..draws {
            if let Some(&last) = self.run(run)?.last() {
                counts[last] += 1;
            }
        }
        Ok(Outcome::Counts { draws, counts })
    }

    /// This crate's outcome for the row in the shape of the recorded one: a
    /// drawn row's counts over as many draws as were recorded, or the one
    /// sequence every run of a row of steps gives. Where a draw decides
    /// such a row, the runs differ, and the outcome is how often each
    /// worker took the row's last request, a shape no recorded sequence
    /// has.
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

/// A recorded row this crate decides apart from the gateway, by a rule of
/// its own that `rule` states: its replay must give the picks `here`. The
/// row fails the day it replays as recorded, so an entry cannot outlive
/// its rule, and on any third outcome.
struct Apart {
    row: &'static str,
    here: &'static [usize],
    rule: &'static str,
}

/// The rows decided apart. The gateway lists a worker in a model's bucket
/// at a registration step alone. A worker that serves its model again
/// behind a registration it missed is offered by its callers there, and no
/// size is placed on it until some worker registers. Here it joins the
/// listing at the first decision whose view shows it, as a new row does:
/// it stands last, and the span is split evenly again.
const APART: &[Apart] = &[Apart {
    row: "a-worker-away-at-a-registration-is-listed-no-longer",
    here: &[0, 1, 2, 3, 1, 0],
    rule: "a worker that serves its model again is listed at the first decision that shows it",
}];

/// `None` when a row's outcome here is the recorded one, or its entry's
/// when [`APART`] names the row; the reason otherwise. A row decided apart
/// that replays as recorded is a defect of its entry, whose rule decides
/// nothing of it.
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

/// The rows of a sheet replayed: how many, and what did not replay.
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

    /// What does not replay of `row` as the one row of a sheet.
    fn alone(row: &Value) -> Vec<String> {
        let sheet = json!({ "recorded_from": "a commit", "policy": POLICY, "rows": [row] });
        replay_rows(&sheet.to_string(), "a sheet").1
    }

    /// Every row decided apart is an inline row, so a run that reads no
    /// sheet still holds it. As recorded it is no defect; recorded as this
    /// crate decides it, it replays, and its entry answers for that.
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

    /// A row no entry names is held to what was recorded, and a row decided
    /// apart to its entry: one pick moved in either is one defect.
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
