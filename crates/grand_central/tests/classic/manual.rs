use serde::Deserialize;
use smg_grand_central::{
    document::{Assignment, PolicySpec},
    engine::{
        Candidate, Constraints, Engine, Identity, PairPools, PairTable, Phase, PoolFacts,
        RequestFacts, Role as WorkerRole, Scratch, Target, WorkerId,
    },
    stages::Lifecycle,
    tracking::{Lease, Side},
};

use crate::{Outcome, Recorded, Replayed};

pub const POLICY: &str = "manual";

#[derive(Clone, Copy, Debug, Deserialize)]
struct WorkerState {
    in_flight: u32,
    keys: u16,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Role {
    Single,
    Prefill,
    Decode,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Step {
    Pick { key: Option<String>, role: Role },
    Down(usize),
    Up(usize),
    Loads(Vec<u32>),
    Keys(Vec<u16>),
}

#[derive(Debug, Deserialize)]
pub struct Row {
    name: String,
    assignment: Assignment,
    workers: Vec<WorkerState>,
    steps: Vec<Step>,
    outcome: Outcome,
}

impl Row {
    fn pairs(&self) -> bool {
        self.steps
            .iter()
            .any(|step| matches!(step, Step::Pick { role, .. } if *role != Role::Single))
    }

    fn spec(&self) -> PolicySpec {
        let mut alone = PolicySpec::preset(POLICY).expect("the preset's form");
        let single = alone.bindings.first_mut().expect("the preset's binding");
        let rule = alone
            .sessions
            .get_mut(POLICY)
            .expect("the preset's sessions rule");
        rule.assignment = self.assignment;
        if !self.pairs() {
            return alone;
        }
        let mut spec = PolicySpec::pair_presets(POLICY, POLICY).expect("the presets' form");
        let pair = spec.bindings.first_mut().expect("the presets' binding");
        pair.sessions.clone_from(&single.sessions);
        spec.sessions = alone.sessions;
        spec.profiles.append(&mut alone.profiles);
        spec.bindings.append(&mut alone.bindings);
        spec
    }
}

struct Bed {
    engine: Engine,
    pool: Vec<Candidate>,
    scratch: Scratch,
    clock: u64,
    asked: Option<(Vec<Candidate>, Option<String>, u64)>,
}

impl Bed {
    fn new(row: &Row) -> Result<Self, String> {
        let engine = row.spec().validate().map_err(|err| err.to_string())?;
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
                candidate.active_sessions = worker.keys;
                candidate
            })
            .collect();
        Ok(Self {
            engine,
            pool,
            scratch: Scratch::new(),
            clock: 1_000,
            asked: None,
        })
    }

    fn pick(&mut self, key: Option<&str>, seed: u64) -> usize {
        self.clock += 1_000;
        let mut facts = RequestFacts::default();
        facts.model = "m";
        facts.session_key = key.map_or(Identity::NONE, Identity::plain);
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
        let target = *pick.targets.first().expect("a target");
        let mut lease = Lease::default();
        lease.issued_micros = self.clock;
        lease.session = facts.session();
        lease.session_verdict = pick.session_verdict;
        self.engine.on_dispatched(&lease, &target, Side::Single, 0);
        target.position as usize
    }

    fn pair(&mut self, prefills: &[Candidate], key: Option<&str>, seed: u64) -> [usize; 2] {
        self.clock += 1_000;
        let mut facts = RequestFacts::default();
        facts.model = "m";
        facts.session_key = key.map_or(Identity::NONE, Identity::plain);
        facts.seed = seed;
        facts.now_micros = self.clock;
        let mut pool_facts = PoolFacts::default();
        pool_facts.pool_size = prefills.len() as u32;
        pool_facts.generation = 1;
        let side = |pool: &[Candidate], role| -> Vec<Candidate> {
            (pool.iter())
                .map(|worker| {
                    let mut record = *worker;
                    record.role = role;
                    record.pair_class = 1;
                    record.has_capacity = true;
                    record.has_room = true;
                    record
                })
                .collect()
        };
        let prefills = side(prefills, WorkerRole::Prefill);
        let decodes = side(&self.pool, WorkerRole::Decode);
        let mut pools = PairPools::default();
        pools.prefills = &prefills;
        pools.decodes = &decodes;
        pools.table = PairTable::new(&[1], &[1]);
        let cx = Constraints::default();
        let decision =
            (self.engine).decide_pair(&facts, &pool_facts, pools, &cx, &cx, &mut self.scratch);
        let pick = decision.pick().expect("a pair");
        let target = *pick.targets.first().expect("a target");
        let pair = target.pair.expect("the target's pair");
        // The host's two dispatches: the prefill's under the pick's verdict,
        // the decode's under the one the first target's pair states.
        let session = |phase| {
            {
                let mut request_facts = facts;
                request_facts.phase = phase;
                request_facts
            }
            .session()
        };
        let mut prefill = Lease::default();
        prefill.issued_micros = self.clock;
        prefill.side = Side::Prefill;
        prefill.session = session(Phase::Prefill);
        prefill.session_verdict = pick.session_verdict;
        self.engine
            .on_dispatched(&prefill, &target, Side::Prefill, 0);
        let mut decode = prefill;
        decode.side = Side::Decode;
        decode.booked = pair.decode_id;
        decode.session = session(Phase::Decode);
        decode.session_verdict = pair.decode_verdict.on(pair.decode_id);
        let mut went = Target::default();
        went.position = pair.decode_position;
        went.id = pair.decode_id;
        went.dp_rank = pair.decode_dp_rank;
        went.pair = None;
        self.engine.on_dispatched(&decode, &went, Side::Decode, 0);
        [target.position as usize, pair.decode_position as usize]
    }

    fn step(&mut self, step: &Step, seed: u64, picked: &mut Vec<usize>) {
        match step {
            Step::Pick { key, role } => match role {
                Role::Single => picked.push(self.pick(key.as_deref(), seed)),
                Role::Prefill => {
                    assert!(self.asked.is_none(), "a prefill step with no decode step");
                    self.asked = Some((self.pool.clone(), key.clone(), seed));
                }
                Role::Decode => {
                    let (prefills, asked, seed) = self
                        .asked
                        .take()
                        .expect("a decode step behind its prefill step");
                    assert_eq!(&asked, key, "a pair's request has one key");
                    picked.extend(self.pair(&prefills, key.as_deref(), seed));
                }
            },
            Step::Down(i) => self.pool[*i].health.healthy = false,
            Step::Up(i) => self.pool[*i].health.healthy = true,
            Step::Loads(loads) => {
                assert_eq!(loads.len(), self.pool.len(), "a load of every worker");
                for (candidate, &load) in self.pool.iter_mut().zip(loads) {
                    candidate.in_flight = load;
                }
            }
            Step::Keys(keys) => {
                assert_eq!(keys.len(), self.pool.len(), "a count of every worker");
                for (candidate, &count) in self.pool.iter_mut().zip(keys) {
                    candidate.active_sessions = count;
                }
            }
        }
    }
}

fn run(row: &Row, draw: u64) -> Result<Vec<usize>, String> {
    let mut bed = Bed::new(row)?;
    let mut picked = Vec::new();
    for (n, step) in row.steps.iter().enumerate() {
        bed.step(step, draw * 1_000 + n as u64 + 1, &mut picked);
    }
    assert!(bed.asked.is_none(), "a prefill step with no decode step");
    Ok(picked)
}

fn replay(row: &Row) -> Replayed {
    match &row.outcome {
        Outcome::Sequence(_) => match run(row, 0) {
            Ok(picked) => Replayed::Ran(Outcome::Sequence(picked)),
            Err(why) => Replayed::Refused(why),
        },
        Outcome::Counts { draws, .. } => {
            // Each draw runs the row from a fresh engine, as the recorder ran it from a fresh
            // policy: a key claimed in one draw would decide the next.
            let mut counts = vec![0u32; row.workers.len()];
            for draw in 1..=u64::from(*draws) {
                match run(row, draw) {
                    Ok(picked) => {
                        counts[*picked.last().expect("a drawn row ends with a request")] += 1;
                    }
                    Err(why) => return Replayed::Refused(why),
                }
            }
            Replayed::Ran(Outcome::Counts {
                draws: *draws,
                counts,
            })
        }
    }
}

impl Recorded for Row {
    const POLICY: &'static str = POLICY;

    fn name(&self) -> &str {
        &self.name
    }

    fn outcome(&self) -> &Outcome {
        &self.outcome
    }

    fn replay(&self) -> Replayed {
        replay(self)
    }
}

/// Rows copied from the recorded sheet, one or more of each assignment.
pub const INLINE: &str = r#"{
  "recorded_from": "1b141d03b5ca9097f54f0ebc4b95d72e810a62c3",
  "policy": "manual",
  "rows": [
    {
      "name": "manual-min-load-a-key-takes-the-fewest-in-flight-and-stays-past-the-load",
      "assignment": "min_load",
      "workers": [{"in_flight": 3, "keys": 0}, {"in_flight": 1, "keys": 0}, {"in_flight": 2, "keys": 0}],
      "steps": [
        {"pick": {"key": "k1", "role": "single"}},
        {"loads": [0, 5, 2]},
        {"pick": {"key": "k1", "role": "single"}},
        {"pick": {"key": "k2", "role": "single"}},
        {"pick": {"key": "k1", "role": "single"}},
        {"pick": {"key": "k2", "role": "single"}}
      ],
      "outcome": {"sequence": [1, 1, 0, 1, 0]}
    },
    {
      "name": "manual-min-group-a-key-takes-the-fewest-keys-whatever-the-load",
      "assignment": "min_group",
      "workers": [{"in_flight": 0, "keys": 3}, {"in_flight": 5, "keys": 0}, {"in_flight": 0, "keys": 2}],
      "steps": [
        {"pick": {"key": "k1", "role": "single"}},
        {"keys": [3, 1, 2]},
        {"pick": {"key": "k2", "role": "single"}},
        {"keys": [3, 3, 2]},
        {"pick": {"key": "k3", "role": "single"}},
        {"pick": {"key": "k1", "role": "single"}}
      ],
      "outcome": {"sequence": [1, 1, 2, 1]}
    },
    {
      "name": "manual-delegate-with-no-policy-under-it-takes-the-fewest-in-flight",
      "assignment": "delegate",
      "workers": [{"in_flight": 4, "keys": 0}, {"in_flight": 0, "keys": 0}, {"in_flight": 2, "keys": 0}],
      "steps": [
        {"pick": {"key": "k1", "role": "single"}},
        {"pick": {"key": null, "role": "single"}}
      ],
      "outcome": {"sequence": [1, 1]}
    },
    {
      "name": "manual-random-a-new-key-is-drawn-over-every-worker",
      "assignment": "random",
      "workers": [{"in_flight": 9, "keys": 0}, {"in_flight": 0, "keys": 0}, {"in_flight": 3, "keys": 0}],
      "steps": [
        {"pick": {"key": "k1", "role": "single"}}
      ],
      "outcome": {"counts": {"draws": 6000, "counts": [1991, 1978, 2031]}}
    },
    {
      "name": "manual-min-load-equal-loads-are-drawn",
      "assignment": "min_load",
      "workers": [{"in_flight": 2, "keys": 0}, {"in_flight": 2, "keys": 0}, {"in_flight": 5, "keys": 0}],
      "steps": [
        {"pick": {"key": "k1", "role": "single"}}
      ],
      "outcome": {"counts": {"draws": 6000, "counts": [3017, 2983, 0]}}
    },
    {
      "name": "manual-min-load-a-request-with-no-key-follows-the-load-and-pins-nothing",
      "assignment": "min_load",
      "workers": [{"in_flight": 3, "keys": 0}, {"in_flight": 1, "keys": 0}, {"in_flight": 2, "keys": 0}],
      "steps": [
        {"pick": {"key": null, "role": "single"}},
        {"loads": [0, 5, 2]},
        {"pick": {"key": null, "role": "single"}},
        {"loads": [4, 5, 2]},
        {"pick": {"key": null, "role": "single"}}
      ],
      "outcome": {"sequence": [1, 0, 2]}
    },
    {
      "name": "manual-min-load-a-request-with-no-key-passes-over-a-worker-that-is-down",
      "assignment": "min_load",
      "workers": [{"in_flight": 0, "keys": 0}, {"in_flight": 3, "keys": 0}, {"in_flight": 2, "keys": 0}],
      "steps": [
        {"down": 0},
        {"pick": {"key": null, "role": "single"}},
        {"up": 0},
        {"pick": {"key": null, "role": "single"}}
      ],
      "outcome": {"sequence": [2, 0]}
    },
    {
      "name": "manual-random-a-request-with-no-key-is-never-drawn-on-a-worker-that-is-down",
      "assignment": "random",
      "workers": [{"in_flight": 9, "keys": 0}, {"in_flight": 0, "keys": 0}, {"in_flight": 3, "keys": 0}],
      "steps": [
        {"down": 1},
        {"pick": {"key": null, "role": "single"}}
      ],
      "outcome": {"counts": {"draws": 6000, "counts": [3003, 0, 2997]}}
    },
    {
      "name": "manual-a-key-moves-off-a-worker-that-is-down-and-the-first-owner-leads-again",
      "assignment": "min_load",
      "workers": [{"in_flight": 1, "keys": 0}, {"in_flight": 2, "keys": 0}, {"in_flight": 3, "keys": 0}],
      "steps": [
        {"pick": {"key": "k1", "role": "single"}},
        {"down": 0},
        {"pick": {"key": "k1", "role": "single"}},
        {"pick": {"key": "k1", "role": "single"}},
        {"up": 0},
        {"pick": {"key": "k1", "role": "single"}}
      ],
      "outcome": {"sequence": [0, 1, 1, 0]}
    },
    {
      "name": "manual-a-key-keeps-two-workers-and-drops-the-oldest-at-the-third",
      "assignment": "min_load",
      "workers": [{"in_flight": 1, "keys": 0}, {"in_flight": 2, "keys": 0}, {"in_flight": 3, "keys": 0}, {"in_flight": 4, "keys": 0}],
      "steps": [
        {"pick": {"key": "k1", "role": "single"}},
        {"down": 0},
        {"pick": {"key": "k1", "role": "single"}},
        {"down": 1},
        {"pick": {"key": "k1", "role": "single"}},
        {"up": 0},
        {"up": 1},
        {"pick": {"key": "k1", "role": "single"}},
        {"down": 1},
        {"pick": {"key": "k1", "role": "single"}}
      ],
      "outcome": {"sequence": [0, 1, 2, 1, 2]}
    },
    {
      "name": "manual-two-keys-pin-apart",
      "assignment": "min_load",
      "workers": [{"in_flight": 1, "keys": 0}, {"in_flight": 2, "keys": 0}, {"in_flight": 3, "keys": 0}],
      "steps": [
        {"pick": {"key": "ka", "role": "single"}},
        {"loads": [5, 2, 3]},
        {"pick": {"key": "kb", "role": "single"}},
        {"loads": [9, 9, 0]},
        {"pick": {"key": "ka", "role": "single"}},
        {"pick": {"key": "kb", "role": "single"}}
      ],
      "outcome": {"sequence": [0, 1, 0, 1]}
    },
    {
      "name": "manual-one-key-pins-apart-under-the-prefill-and-the-decode-role",
      "assignment": "min_load",
      "workers": [{"in_flight": 1, "keys": 0}, {"in_flight": 2, "keys": 0}, {"in_flight": 3, "keys": 0}],
      "steps": [
        {"pick": {"key": "k1", "role": "prefill"}},
        {"loads": [5, 2, 3]},
        {"pick": {"key": "k1", "role": "decode"}},
        {"loads": [9, 9, 0]},
        {"pick": {"key": "k1", "role": "prefill"}},
        {"pick": {"key": "k1", "role": "decode"}},
        {"pick": {"key": "k1", "role": "single"}}
      ],
      "outcome": {"sequence": [0, 1, 0, 1, 2]}
    }
  ]
}"#;
