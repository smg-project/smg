//! The sticky override applies to keyed requests whose policy doesn't handle stickiness.
//! The gateway follows a routable pin until its worker has two requests in flight for that key.
//! For a new key or a capped pin it asks the policy (`delegate`) or uses the map's assignment
//! mode. A capped pin moves only to a different worker below the cap for that key.
//! As in the recording, only explicit steps change worker counts and availability in replay.

use std::collections::BTreeMap;

use serde::Deserialize;
use smg_grand_central::{
    document::{
        Assignment, IndexKind, LoadMetricSetting, PolicySettings, PolicySpec,
        RoutingKeyOverrideSettings, RoutingSettings,
    },
    engine::{
        Candidate, Constraints, Engine, Identity, PoolFacts, RequestFacts, Scratch, WorkerId,
    },
    stages::Lifecycle,
    tracking::{Lease, Side},
};

use crate::{Outcome, Recorded, Replayed};

pub const POLICY: &str = "sticky_override";

/// The spec names this header. `Bed` takes keys directly from the row.
const HEADER: &str = "x-smg-routing-key";

/// The sticky rows supply worker flags and in-flight counts, without load limits.
pub(super) fn replay_settings() -> RoutingSettings {
    RoutingSettings {
        worker_overload_protection: false,
        ..RoutingSettings::default()
    }
}

#[test]
fn a_delegated_key_keeps_its_placement_when_the_loads_change() {
    use std::{fs, path::Path};

    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/classic/sheets");
    for (sheet, case) in [
        (
            "sticky_override",
            "sticky-delegate-a-new-key-is-the-policy-s-pick-and-stays-past-the-load",
        ),
        (
            "pair_sticky",
            "sticky-pair-delegate-a-key-keeps-its-pair-past-the-loads",
        ),
        (
            "sticky_families",
            "sticky-families-delegate-a-key-keeps-its-worker-and-its-pair-past-the-loads",
        ),
        (
            "encode_pair",
            "sticky-a-key-keeps-its-pair-past-the-loads-with-items-and-without",
        ),
    ] {
        let text = fs::read_to_string(dir.join(format!("{sheet}.json"))).expect(sheet);
        let mut recorded: serde_json::Value = serde_json::from_str(&text).expect(sheet);
        recorded["rows"]
            .as_array_mut()
            .expect(sheet)
            .retain(|row| row["name"] == case);
        let (count, defects) = crate::replay_sheet(&recorded.to_string(), sheet);
        assert_eq!(count, 1, "{case}");
        assert!(defects.is_empty(), "{case}: {defects:#?}");
    }
}

/// `keys` counts distinct routing keys with requests in flight on this worker.
#[derive(Clone, Copy, Debug, Deserialize)]
struct WorkerState {
    in_flight: u32,
    keys: u16,
}

/// `Loads` sets each worker's total in flight. `Held` sets the counts used for one key's cap
/// on each worker. Counts persist until a step updates the same total or key.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Step {
    Pick { key: Option<String>, model: String },
    Down(usize),
    Up(usize),
    Loads(Vec<u32>),
    Held { key: String, on: Vec<u16> },
}

#[derive(Debug, Deserialize)]
pub struct Row {
    name: String,
    policy: String,
    /// The gateway configuration and the spec share these assignment names.
    assignment: Assignment,
    workers: Vec<WorkerState>,
    steps: Vec<Step>,
    outcome: Outcome,
}

impl Row {
    /// Use the gateway's default idle time and sweep interval with the row's assignment.
    fn spec(&self) -> Result<PolicySpec, String> {
        self.spec_at(14_400, 60)
    }

    fn spec_at(
        &self,
        max_idle_secs: u64,
        eviction_interval_secs: u64,
    ) -> Result<PolicySpec, String> {
        self.document(true, max_idle_secs, eviction_interval_secs)
    }

    /// Where sheets lack coverage, compare `delegate` picks with the policy alone.
    fn alone(&self) -> Result<PolicySpec, String> {
        self.document(false, 14_400, 60)
    }

    /// Round robin starts at worker zero in the recorder's fresh registry. The engine
    /// claims its own start. Rotate pins too, since each new key here takes a turn.
    /// This comparison requires interchangeable workers with no changes to counts or availability.
    fn turned_to(&self, picked: Vec<usize>, recorded: &[usize]) -> Vec<usize> {
        if self.policy != "round_robin" {
            return picked;
        }
        let picks_alone = |step: &Step| matches!(step, Step::Pick { .. });
        assert!(
            self.steps.iter().all(picks_alone),
            "{}: a round robin row holds requests alone",
            self.name
        );
        let rows = self.workers.len();
        let (Some(&mine), Some(&theirs)) = (picked.first(), recorded.first()) else {
            return picked;
        };
        let turn = (theirs + rows - mine % rows) % rows;
        picked
            .into_iter()
            .map(|place| (place + turn) % rows)
            .collect()
    }

    /// Use the gateway's flag defaults for the policy and preserve any refusal from the settings.
    fn document(
        &self,
        overridden: bool,
        max_idle_secs: u64,
        eviction_interval_secs: u64,
    ) -> Result<PolicySpec, String> {
        let policy = match self.policy.as_str() {
            "random" => PolicySettings::Random,
            "round_robin" => PolicySettings::RoundRobin,
            "power_of_two" => PolicySettings::PowerOfTwo {
                load_metric: LoadMetricSetting::ExpectedWait,
            },
            "least_load" => PolicySettings::LeastLoad {
                kv_pressure_weight: 0.15,
                mean_prefill_tokens: 1024,
                default_throughput: 2000.0,
            },
            "passthrough" => PolicySettings::Passthrough,
            "bucket" => PolicySettings::Bucket {
                balance_abs_threshold: 64,
                balance_rel_threshold: 1.5,
                bucket_adjust_interval_secs: 5,
            },
            "cache_aware" => PolicySettings::CacheAware {
                cache_threshold: 0.3,
                balance_abs_threshold: 64,
                balance_rel_threshold: 1.5,
                balance_prefix_margin_tokens: 0,
                balance_uncached_credit: false,
                eviction_interval_secs: 120,
                max_tree_size: 67_108_864,
                block_size: 16,
                balance_token_usage_threshold: 1.0,
                overload_token_usage_threshold: 1.0,
                overlap_decay: 0.0,
                selection_temperature: 0.0,
                cache_index: IndexKind::Tree,
                cache_ttl_secs: 180,
                cache_boundaries: Vec::new(),
                selection_policy: None,
                selection_accounting_ttl_ms: 0,
            },
            "prefix_hash" => PolicySettings::PrefixHash {
                prefix_token_count: 256,
                load_factor: 1.25,
                balance_abs_threshold: 10,
                cache_boundaries: Vec::new(),
            },
            other => return Err(format!("no settings are written here for `{other}`")),
        };
        let settings = RoutingSettings {
            policy,
            routing_key_override: RoutingKeyOverrideSettings {
                enabled: overridden,
                headers: vec![HEADER.into()],
                eviction_interval_secs,
                max_idle_secs,
                assignment_mode: self.assignment,
            },
            ..replay_settings()
        };
        settings.policy_document().map_err(|err| err.to_string())
    }
}

struct Bed {
    engine: Engine,
    pool: Vec<Candidate>,
    /// Initial active key counts per worker, separate from `held`.
    keys: Vec<u16>,
    /// In-flight requests per worker for each key tracked by name.
    held: BTreeMap<String, Vec<u16>>,
    scratch: Scratch,
    /// The host's clock, microseconds: each request has its own instant.
    clock: u64,
}

impl Bed {
    fn new(row: &Row) -> Result<Self, String> {
        Self::under(row, &row.spec()?)
    }

    fn under(row: &Row, spec: &PolicySpec) -> Result<Self, String> {
        let engine = spec.validate().map_err(|err| err.to_string())?;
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
                candidate
            })
            .collect();
        Ok(Self {
            engine,
            pool,
            keys: row.workers.iter().map(|worker| worker.keys).collect(),
            held: BTreeMap::new(),
            scratch: Scratch::new(),
            clock: 1_000,
        })
    }

    /// Report every dispatch. The lease must carry the session and the decision's verdict
    /// so the engine updates the right pins.
    fn pick(&mut self, key: Option<&str>, model: &str, seed: u64) -> usize {
        self.clock += 1_000;
        let own = key.and_then(|key| self.held.get(key));
        for (i, candidate) in self.pool.iter_mut().enumerate() {
            candidate.session_in_flight = own.map_or(0, |on| on[i]);
            let held = self.held.values().filter(|on| on[i] > 0).count();
            candidate.active_sessions = self.keys[i] + held as u16;
        }
        let mut facts = RequestFacts::default();
        facts.model = model;
        facts.session_key = key.map_or(Identity::NONE, Identity::plain);
        facts.session_counted = true;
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

    fn step(&mut self, step: &Step, seed: u64) -> Option<usize> {
        match step {
            Step::Pick { key, model } => return Some(self.pick(key.as_deref(), model, seed)),
            Step::Down(i) => self.pool[*i].health.healthy = false,
            Step::Up(i) => self.pool[*i].health.healthy = true,
            Step::Loads(loads) => {
                assert_eq!(loads.len(), self.pool.len(), "a load of every worker");
                for (candidate, &load) in self.pool.iter_mut().zip(loads) {
                    candidate.in_flight = load;
                }
            }
            Step::Held { key, on } => {
                assert_eq!(on.len(), self.pool.len(), "a count of every worker");
                self.held.insert(key.clone(), on.clone());
            }
        }
        None
    }
}

/// `draw` offsets the seeds for each run. Sequences use zero.
fn run(row: &Row, draw: u64) -> Result<Vec<usize>, String> {
    let mut bed = Bed::new(row)?;
    Ok(row
        .steps
        .iter()
        .enumerate()
        .filter_map(|(n, step)| bed.step(step, draw * 1_000 + n as u64 + 1))
        .collect())
}

fn replay(row: &Row) -> Replayed {
    match &row.outcome {
        Outcome::Sequence(recorded) => match run(row, 0) {
            Ok(picked) => Replayed::Ran(Outcome::Sequence(row.turned_to(picked, recorded))),
            Err(why) => Replayed::Refused(why),
        },
        Outcome::Counts { draws, .. } => {
            // Match the recorder's fresh registry per draw so a pin can't decide the next draw.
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

/// Sheets omit time. The gateway expires idle pins only at a sweep. Reuse before then renews them.
#[test]
fn a_key_used_after_its_idle_time_and_before_the_sweep_keeps_its_worker() {
    let row = Row {
        name: "an idle key ahead of its sweep".into(),
        policy: "random".into(),
        assignment: Assignment::MinLoad,
        workers: vec![
            WorkerState {
                in_flight: 1,
                keys: 0,
            },
            WorkerState {
                in_flight: 5,
                keys: 0,
            },
        ],
        steps: Vec::new(),
        outcome: Outcome::Sequence(Vec::new()),
    };
    // A key is idle after a minute, and the sweep runs every hour.
    let spec = row.spec_at(60, 3_600).expect("the settings' document");
    let mut bed = Bed::under(&row, &spec).expect("an engine");
    let first = bed.pick(Some("k1"), "m", 1);
    // The loads turn: a key placed anew would take the other worker.
    bed.pool[0].in_flight = 9;
    bed.pool[1].in_flight = 0;
    bed.clock += 61_000_000;
    let again = bed.pick(Some("k1"), "m", 2);
    assert_eq!((first, again), (0, 0), "the key kept its worker");
    bed.clock += 3_600_000_000;
    assert_eq!(bed.pick(Some("k1"), "m", 3), 1, "the sweep forgot the key");
}

/// From 16 workers on, `passthrough` must agree across the keyless draw and a new key's full pass.
#[test]
fn a_key_goes_where_its_policy_sends_it_and_then_follows_its_pin() {
    for workers in [3, 16] {
        let row = Row {
            name: "passthrough".into(),
            policy: "passthrough".into(),
            assignment: Assignment::Delegate,
            workers: vec![
                WorkerState {
                    in_flight: 0,
                    keys: 0,
                };
                workers
            ],
            steps: Vec::new(),
            outcome: Outcome::Sequence(Vec::new()),
        };
        let mut keyed = Bed::new(&row).expect("the settings' document under the override");
        let alone = row.alone().expect("the policy's own document");
        let mut alone = Bed::under(&row, &alone).expect("an engine");
        // `passthrough` takes the first eligible worker. Start with worker 0 down to pin another.
        for bed in [&mut keyed, &mut alone] {
            bed.pool[0].health.healthy = false;
        }
        let pin = keyed.pick(Some("k1"), "m", 1);
        assert_eq!(pin, alone.pick(None, "m", 1), "{workers}: a new key");
        for bed in [&mut keyed, &mut alone] {
            bed.pool[0].health.healthy = true;
        }
        assert_eq!(keyed.pick(Some("k1"), "m", 2), pin, "{workers}: a pin");
        let next = keyed.pick(None, "m", 3);
        assert_eq!(next, alone.pick(None, "m", 3), "{workers}: no key");
        assert_ne!(next, pin, "{workers}: the policy alone goes elsewhere");
        let mut on = vec![0; workers];
        on[pin] = 2;
        keyed.held.insert("k1".into(), on);
        let moved = keyed.pick(Some("k1"), "m", 4);
        assert_eq!(moved, alone.pick(None, "m", 4), "{workers}: at the cap");
        assert_ne!(moved, pin, "{workers}: the policy picks another worker");
        keyed.held.clear();
        assert_eq!(
            keyed.pick(Some("k1"), "m", 5),
            moved,
            "{workers}: the key's next request"
        );
    }
}

/// The gateway buckets only paired prefill. The engine draws outside prefill, so both
/// policies draw a healthy worker for a single request.
#[test]
fn bucket_draws_for_a_key_and_then_follows_its_pin() {
    let row = Row {
        name: "bucket".into(),
        policy: "bucket".into(),
        assignment: Assignment::Delegate,
        workers: vec![
            WorkerState {
                in_flight: 0,
                keys: 0,
            };
            3
        ],
        steps: Vec::new(),
        outcome: Outcome::Sequence(Vec::new()),
    };
    let alone = row.alone().expect("the policy's own document");
    let mut pins = Vec::new();
    for seed in 1..=8_u64 {
        let mut keyed = Bed::new(&row).expect("the settings' document under the override");
        let mut alone = Bed::under(&row, &alone).expect("an engine");
        let pin = keyed.pick(Some("k1"), "m", seed);
        assert_eq!(pin, alone.pick(None, "m", seed), "seed {seed}: a new key");
        pins.push(pin);
        let mut elsewhere = false;
        for next in 100..116_u64 {
            assert_eq!(keyed.pick(Some("k1"), "m", next), pin, "seed {seed}: a pin");
            elsewhere |= alone.pick(None, "m", next) != pin;
        }
        assert!(elsewhere, "seed {seed}: the draw alone goes elsewhere");
        let mut on = vec![0; 3];
        on[pin] = 2;
        keyed.held.insert("k1".into(), on);
        let moved = (200..216_u64)
            .map(|next| {
                let drawn = keyed.pick(Some("k1"), "m", next);
                assert_eq!(
                    drawn,
                    alone.pick(None, "m", next),
                    "seed {seed}: at the cap"
                );
                drawn
            })
            .find(|&drawn| drawn != pin)
            .expect("a draw on another worker");
        keyed.held.clear();
        assert_eq!(
            keyed.pick(Some("k1"), "m", 300),
            moved,
            "seed {seed}: the pin moved"
        );
    }
    pins.sort_unstable();
    pins.dedup();
    assert!(pins.len() > 1, "the draw spreads new keys: {pins:?}");
}

/// Rows copied from the gateway's recorded sheet.
pub const INLINE: &str = r#"{
  "recorded_from": "c75b44dee16c6b1d7c1f070be1494e96923ec12b",
  "policy": "sticky_override",
  "rows": [
    {
      "name": "sticky-min-load-a-key-keeps-its-worker-under-the-cap-past-the-load",
      "policy": "random",
      "assignment": "min_load",
      "workers": [{"in_flight": 3, "keys": 0}, {"in_flight": 1, "keys": 0}, {"in_flight": 2, "keys": 0}],
      "steps": [
        {"pick": {"key": "k1", "model": "m"}},
        {"held": {"key": "k1", "on": [0, 1, 0]}},
        {"loads": [0, 5, 2]},
        {"pick": {"key": "k1", "model": "m"}},
        {"pick": {"key": "k2", "model": "m"}},
        {"pick": {"key": "k1", "model": "m"}}
      ],
      "outcome": {"sequence": [1, 1, 0, 1]}
    },
    {
      "name": "sticky-one-key-pins-apart-under-two-models",
      "policy": "random",
      "assignment": "min_load",
      "workers": [{"in_flight": 3, "keys": 0}, {"in_flight": 1, "keys": 0}, {"in_flight": 2, "keys": 0}],
      "steps": [
        {"pick": {"key": "k1", "model": "m1"}},
        {"loads": [0, 5, 2]},
        {"pick": {"key": "k1", "model": "m2"}},
        {"loads": [9, 9, 0]},
        {"pick": {"key": "k1", "model": "m1"}},
        {"pick": {"key": "k1", "model": "m2"}}
      ],
      "outcome": {"sequence": [1, 0, 1, 0]}
    },
    {
      "name": "sticky-min-group-a-new-key-takes-the-fewest-keys-whatever-the-load",
      "policy": "random",
      "assignment": "min_group",
      "workers": [{"in_flight": 0, "keys": 2}, {"in_flight": 5, "keys": 0}, {"in_flight": 0, "keys": 1}],
      "steps": [
        {"pick": {"key": "k1", "model": "m"}},
        {"held": {"key": "k1", "on": [0, 1, 0]}},
        {"held": {"key": "x1", "on": [0, 1, 0]}},
        {"held": {"key": "x2", "on": [0, 1, 0]}},
        {"pick": {"key": "k2", "model": "m"}},
        {"pick": {"key": "k1", "model": "m"}}
      ],
      "outcome": {"sequence": [1, 2, 1]}
    },
    {
      "name": "sticky-random-a-new-key-is-drawn-over-every-worker",
      "policy": "random",
      "assignment": "random",
      "workers": [{"in_flight": 9, "keys": 0}, {"in_flight": 0, "keys": 0}, {"in_flight": 3, "keys": 0}],
      "steps": [
        {"pick": {"key": "k1", "model": "m"}}
      ],
      "outcome": {"counts": {"draws": 6000, "counts": [1992, 1995, 2013]}}
    },
    {
      "name": "sticky-min-load-a-key-moves-off-a-worker-that-is-down-and-the-first-owner-leads-again",
      "policy": "random",
      "assignment": "min_load",
      "workers": [{"in_flight": 1, "keys": 0}, {"in_flight": 2, "keys": 0}, {"in_flight": 3, "keys": 0}],
      "steps": [
        {"pick": {"key": "k1", "model": "m"}},
        {"down": 0},
        {"pick": {"key": "k1", "model": "m"}},
        {"pick": {"key": "k1", "model": "m"}},
        {"up": 0},
        {"pick": {"key": "k1", "model": "m"}}
      ],
      "outcome": {"sequence": [0, 1, 1, 0]}
    },
    {
      "name": "sticky-delegate-a-new-key-is-the-policy-s-pick-and-stays-past-the-load",
      "policy": "power_of_two",
      "assignment": "delegate",
      "workers": [{"in_flight": 5, "keys": 0}, {"in_flight": 0, "keys": 0}],
      "steps": [
        {"pick": {"key": "k1", "model": "m"}},
        {"loads": [0, 5]},
        {"pick": {"key": "k1", "model": "m"}},
        {"pick": {"key": null, "model": "m"}},
        {"pick": {"key": "k2", "model": "m"}},
        {"pick": {"key": "k1", "model": "m"}}
      ],
      "outcome": {"sequence": [1, 1, 0, 0, 1]}
    },
    {
      "name": "sticky-delegate-the-latest-worker-leads-after-a-failover",
      "policy": "power_of_two",
      "assignment": "delegate",
      "workers": [{"in_flight": 0, "keys": 0}, {"in_flight": 5, "keys": 0}],
      "steps": [
        {"pick": {"key": "k1", "model": "m"}},
        {"down": 0},
        {"pick": {"key": "k1", "model": "m"}},
        {"up": 0},
        {"pick": {"key": "k1", "model": "m"}},
        {"down": 1},
        {"pick": {"key": "k1", "model": "m"}},
        {"up": 1},
        {"pick": {"key": "k1", "model": "m"}}
      ],
      "outcome": {"sequence": [0, 1, 1, 0, 1]}
    },
    {
      "name": "sticky-min-load-at-the-cap-the-request-goes-to-the-least-loaded-and-the-pin-follows",
      "policy": "random",
      "assignment": "min_load",
      "workers": [{"in_flight": 3, "keys": 0}, {"in_flight": 1, "keys": 0}, {"in_flight": 2, "keys": 0}],
      "steps": [
        {"pick": {"key": "k1", "model": "m"}},
        {"held": {"key": "k1", "on": [0, 2, 0]}},
        {"loads": [0, 5, 2]},
        {"pick": {"key": "k1", "model": "m"}},
        {"held": {"key": "k1", "on": [1, 2, 0]}},
        {"loads": [5, 0, 2]},
        {"pick": {"key": "k1", "model": "m"}}
      ],
      "outcome": {"sequence": [1, 0, 0]}
    },
    {
      "name": "sticky-min-load-at-the-cap-the-least-loaded-is-the-pinned-worker-again",
      "policy": "random",
      "assignment": "min_load",
      "workers": [{"in_flight": 3, "keys": 0}, {"in_flight": 1, "keys": 0}, {"in_flight": 2, "keys": 0}],
      "steps": [
        {"pick": {"key": "k1", "model": "m"}},
        {"held": {"key": "k1", "on": [0, 2, 0]}},
        {"pick": {"key": "k1", "model": "m"}},
        {"held": {"key": "k1", "on": [0, 3, 0]}},
        {"pick": {"key": "k1", "model": "m"}}
      ],
      "outcome": {"sequence": [1, 1, 1]}
    },
    {
      "name": "sticky-min-load-at-the-cap-the-pin-does-not-move-to-a-worker-at-the-cap",
      "policy": "random",
      "assignment": "min_load",
      "workers": [{"in_flight": 3, "keys": 0}, {"in_flight": 1, "keys": 0}, {"in_flight": 2, "keys": 0}],
      "steps": [
        {"pick": {"key": "k1", "model": "m"}},
        {"held": {"key": "k1", "on": [2, 2, 0]}},
        {"loads": [0, 5, 2]},
        {"pick": {"key": "k1", "model": "m"}},
        {"held": {"key": "k1", "on": [2, 1, 0]}},
        {"pick": {"key": "k1", "model": "m"}}
      ],
      "outcome": {"sequence": [1, 0, 1]}
    },
    {
      "name": "sticky-min-load-every-worker-at-the-cap",
      "policy": "random",
      "assignment": "min_load",
      "workers": [{"in_flight": 3, "keys": 0}, {"in_flight": 1, "keys": 0}, {"in_flight": 2, "keys": 0}],
      "steps": [
        {"pick": {"key": "k1", "model": "m"}},
        {"held": {"key": "k1", "on": [2, 2, 2]}},
        {"loads": [0, 5, 2]},
        {"pick": {"key": "k1", "model": "m"}},
        {"held": {"key": "k1", "on": [2, 1, 2]}},
        {"pick": {"key": "k1", "model": "m"}}
      ],
      "outcome": {"sequence": [1, 0, 1]}
    },
    {
      "name": "sticky-delegate-at-the-cap-the-policy-draws-over-every-worker",
      "policy": "random",
      "assignment": "delegate",
      "workers": [{"in_flight": 0, "keys": 0}, {"in_flight": 0, "keys": 0}, {"in_flight": 0, "keys": 0}],
      "steps": [
        {"down": 1},
        {"down": 2},
        {"pick": {"key": "k1", "model": "m"}},
        {"up": 1},
        {"up": 2},
        {"held": {"key": "k1", "on": [2, 0, 0]}},
        {"pick": {"key": "k1", "model": "m"}}
      ],
      "outcome": {"counts": {"draws": 6000, "counts": [2081, 1935, 1984]}}
    },
    {
      "name": "sticky-delegate-round-robin-turns-one-rotation-for-no-key-and-for-a-new-key",
      "policy": "round_robin",
      "assignment": "delegate",
      "workers": [{"in_flight": 0, "keys": 0}, {"in_flight": 0, "keys": 0}, {"in_flight": 0, "keys": 0}],
      "steps": [
        {"pick": {"key": null, "model": "m"}},
        {"pick": {"key": "k1", "model": "m"}},
        {"pick": {"key": null, "model": "m"}},
        {"pick": {"key": "k2", "model": "m"}},
        {"pick": {"key": null, "model": "m"}},
        {"pick": {"key": "k3", "model": "m"}},
        {"pick": {"key": null, "model": "m"}},
        {"pick": {"key": "k1", "model": "m"}},
        {"pick": {"key": null, "model": "m"}}
      ],
      "outcome": {"sequence": [0, 1, 2, 0, 1, 2, 0, 1, 1]}
    },
    {
      "name": "sticky-delegate-a-request-with-no-key-is-the-policy-s-draw-beside-a-pinned-key",
      "policy": "random",
      "assignment": "delegate",
      "workers": [{"in_flight": 9, "keys": 0}, {"in_flight": 0, "keys": 0}, {"in_flight": 3, "keys": 0}],
      "steps": [
        {"pick": {"key": "k1", "model": "m"}},
        {"pick": {"key": null, "model": "m"}}
      ],
      "outcome": {"counts": {"draws": 6000, "counts": [2003, 2029, 1968]}}
    },
    {
      "name": "sticky-delegate-a-request-with-no-key-is-the-policy-s-pick-beside-a-pinned-key",
      "policy": "power_of_two",
      "assignment": "delegate",
      "workers": [{"in_flight": 5, "keys": 0}, {"in_flight": 0, "keys": 0}],
      "steps": [
        {"pick": {"key": "k1", "model": "m"}},
        {"loads": [0, 5]},
        {"pick": {"key": null, "model": "m"}},
        {"pick": {"key": "k1", "model": "m"}},
        {"pick": {"key": null, "model": "m"}},
        {"loads": [5, 0]},
        {"pick": {"key": null, "model": "m"}}
      ],
      "outcome": {"sequence": [1, 0, 1, 0, 1]}
    },
    {
      "name": "sticky-delegate-cache-aware-places-a-request-with-no-key-beside-a-pinned-key",
      "policy": "cache_aware",
      "assignment": "delegate",
      "workers": [{"in_flight": 5, "keys": 0}, {"in_flight": 0, "keys": 0}, {"in_flight": 3, "keys": 0}],
      "steps": [
        {"pick": {"key": "k1", "model": "m"}},
        {"loads": [0, 5, 3]},
        {"pick": {"key": null, "model": "m"}},
        {"pick": {"key": "k1", "model": "m"}},
        {"pick": {"key": null, "model": "m"}}
      ],
      "outcome": {"sequence": [1, 0, 1, 0]}
    }
  ]
}"#;

/// Guards report dispatches on gateway worker objects. Policy stages hear no dispatch
/// for a request placed by the override rule. [`Bed`] reports every dispatch directly.
mod sends;

/// Replay rows containing keyless requests through
/// [`InProcess::place`](smg_grand_central::engine::InProcess::place) with the configured header.
/// A keyless request must return without a key. A one-pick policy can answer it before
/// building the request and owes no events, just as with the override off.
#[cfg(feature = "in-process")]
pub mod through_the_one_call {
    use std::sync::Arc;

    use serde::Deserialize;
    use smg_grand_central::{
        document::AppliedSpec,
        engine::{HeaderRead, InProcess, LentList, ListCell, PlaceRequest, WorkerLists},
        tracking::{self, Side, TransportClass},
    };
    use smg_worker::{identity::basic::Worker, test_support::ready_worker, worker::WorkerStatus};

    use super::{Row, Step, WorkerState, HEADER};
    use crate::{same_outcome, Outcome};

    const MODEL: &str = "m";

    #[derive(Deserialize)]
    struct Sheet {
        rows: Vec<Row>,
    }

    fn fleet(workers: &[WorkerState]) -> Arc<[Arc<dyn Worker>]> {
        let object = |(i, state): (usize, &WorkerState)| {
            let worker = ready_worker(&format!("http://worker-{i}:8000"), MODEL);
            (0..state.in_flight).for_each(|_| worker.increment_load());
            for k in 0..state.keys {
                worker.increment_routing_key_load(&format!("held-{i}-{k}"));
            }
            worker
        };
        workers.iter().enumerate().map(object).collect()
    }

    fn moved(list: &[Arc<dyn Worker>], step: &Step) {
        match step {
            Step::Pick { .. } => {}
            Step::Down(i) => list[*i].set_status(WorkerStatus::NotReady),
            Step::Up(i) => list[*i].set_status(WorkerStatus::Ready),
            Step::Loads(loads) => {
                for (worker, &want) in list.iter().zip(loads) {
                    while worker.load() < want as usize {
                        worker.increment_load();
                    }
                    while worker.load() > want as usize {
                        worker.decrement_load();
                    }
                }
            }
            Step::Held { key, on } => {
                for (worker, &want) in list.iter().zip(on) {
                    while worker.routing_key_inflight(key) < usize::from(want) {
                        worker.increment_routing_key_load(key);
                    }
                    while worker.routing_key_inflight(key) > usize::from(want) {
                        worker.decrement_routing_key_load(key);
                    }
                }
            }
        }
    }

    struct Host {
        engine: &'static InProcess,
        list: Arc<[Arc<dyn Worker>]>,
        one_pick: bool,
    }

    impl Host {
        /// Finish any events immediately so only the row's steps leave requests in flight.
        fn placed(&self, members: LentList<'_>, key: Option<&str>) -> Result<usize, String> {
            let keyed = key.map(|key| [(HEADER, key)]);
            let headers: &dyn HeaderRead = keyed.as_ref().map_or(&(), |keyed| keyed);
            let mut asked = PlaceRequest::of(MODEL, WorkerLists::Single(members));
            asked.headers = headers;
            let mut placement = self
                .engine
                .place(&asked)
                .map_err(|why| format!("{why:?}"))?;
            let went = |held: &Arc<dyn Worker>| Arc::ptr_eq(held, &placement.worker);
            let at = self
                .list
                .iter()
                .position(went)
                .expect("a worker of the row");
            let owes = placement.owes_events();
            if key.is_none() && (placement.routing_key.is_some() || (self.one_pick && owes)) {
                return Err(format!(
                    "a request with no key came back with the key {:?}, events owed: {owes}",
                    placement.routing_key
                ));
            }
            if owes {
                placement.sent(Side::Single);
                let end = tracking::Outcome::reported(200, TransportClass::Ok)
                    .with_served(Side::Single, placement.id());
                placement.ended(Side::Single, end);
            }
            Ok(at)
        }
    }

    impl Row {
        fn asks_with_no_key(&self) -> bool {
            let keyless = |step: &Step| matches!(step, Step::Pick { key: None, .. });
            self.steps.iter().any(keyless)
        }

        /// The final request of a counts row here is keyless. Each repeat is the policy's own
        /// draw on the same engine, regardless of earlier pins.
        fn through(&self) -> Result<Outcome, String> {
            let spec = AppliedSpec::validate(&self.spec()?).map_err(|err| err.to_string())?;
            let host = Host {
                // An engine as its host holds it: for the life of the process.
                engine: Box::leak(Box::new(InProcess::new(spec))),
                list: fleet(&self.workers),
                one_pick: matches!(&*self.policy, "round_robin" | "random" | "passthrough"),
            };
            let cell = ListCell::default();
            let members = LentList::of(&host.list, &cell);
            let mut picks = Vec::new();
            for step in &self.steps {
                match step {
                    Step::Pick { key, model } => {
                        assert_eq!(model, MODEL, "{}: the row's one model", self.name);
                        picks.push(host.placed(members, key.as_deref())?);
                    }
                    step => moved(&host.list, step),
                }
            }
            let (draws, last) = match &self.outcome {
                Outcome::Sequence(recorded) => {
                    return Ok(Outcome::Sequence(self.turned_to(picks, recorded)));
                }
                Outcome::Counts { draws, .. } => (*draws, picks.last()),
            };
            let keyless = matches!(self.steps.last(), Some(Step::Pick { key: None, .. }));
            let Some(&first) = last.filter(|_| keyless) else {
                return Err("a drawn row here ends with a request that carries no key".into());
            };
            let mut counts = vec![0_u32; host.list.len()];
            counts[first] += 1;
            for _ in 1..draws {
                counts[host.placed(members, None)?] += 1;
            }
            Ok(Outcome::Counts { draws, counts })
        }
    }

    /// Returns the number of rows containing a keyless request and their replay failures.
    pub fn replay(text: &str) -> (usize, Vec<String>) {
        let sheet: Sheet = serde_json::from_str(text).expect("a sheet of these rows");
        let keyless = |row: &&Row| row.asks_with_no_key();
        let rows: Vec<&Row> = sheet.rows.iter().filter(keyless).collect();
        let defect = |row: &&Row| match row.through() {
            Ok(here) if same_outcome(&row.outcome, &here) => None,
            Ok(here) => Some(format!(
                "{}: recorded {:?}, through the one call {here:?}",
                row.name, row.outcome
            )),
            Err(why) => Some(format!("{}: {why}", row.name)),
        };
        (rows.len(), rows.iter().filter_map(defect).collect())
    }
}
