//! The classic routing-key override rows: a pool of workers, what a router
//! holds on them (the requests, the routing keys, the requests of one key),
//! and a list of requests, keyed or not, under a policy and one of the
//! sticky map's four assignments. The gateway places a keyed request of a
//! policy that reads no key itself by its sticky map, and puts a key with
//! two requests on its worker to the policy or the map's mode again.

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

/// The rule these rows record, as a sheet's head names it.
pub const POLICY: &str = "sticky_override";

/// The header a document names for the key. A row's request states its key
/// as a fact, so the replay reads no header.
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

/// One worker of a row: the requests the host holds on it and the routing
/// keys that have a request in flight on it.
#[derive(Clone, Copy, Debug, Deserialize)]
struct WorkerState {
    in_flight: u32,
    keys: u16,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Step {
    /// One request: its routing key, if it carries one, and its model.
    Pick { key: Option<String>, model: String },
    /// A worker stops being routable.
    Down(usize),
    /// The worker is routable again.
    Up(usize),
    /// The requests the host holds on each worker, from here on.
    Loads(Vec<u32>),
    /// The requests of one routing key in flight on each worker, from here
    /// on: the count a rule's cap reads.
    Held { key: String, on: Vec<u16> },
}

#[derive(Debug, Deserialize)]
pub struct Row {
    name: String,
    /// The policy under the override: the preset of the same name here.
    policy: String,
    /// The assignment, in the spelling the gateway's configuration and this
    /// crate's document share.
    assignment: Assignment,
    workers: Vec<WorkerState>,
    steps: Vec<Step>,
    outcome: Outcome,
}

impl Row {
    /// The policy's defaults under the row's sticky assignment, or the settings' refusal.
    fn spec(&self) -> Result<PolicySpec, String> {
        self.spec_at(14_400, 60)
    }

    /// [`Self::spec`] with the override's idle time and the seconds
    /// between two of its sweeps.
    fn spec_at(
        &self,
        max_idle_secs: u64,
        eviction_interval_secs: u64,
    ) -> Result<PolicySpec, String> {
        self.document(true, max_idle_secs, eviction_interval_secs)
    }

    /// The document the same settings give with the override off: the
    /// row's policy alone.
    fn alone(&self) -> Result<PolicySpec, String> {
        self.document(false, 14_400, 60)
    }

    /// A round robin row's picks, turned to the start its sheet recorded.
    /// A rotation starts where its policy first sights its list: at the
    /// list's first worker in a registry made for the row, and here at a
    /// row the engine's own claim draws. No engine repeats a start, so
    /// such a row is held to the gateway's turns from the row's own first
    /// pick: every pick moves by the rows between the two first picks. A
    /// key's pin moves with them, since its first request took a turn.
    /// Such a row moves no count and no worker's state, so its workers
    /// stand alike and the turn changes nothing else. A row of any other
    /// policy is answered as it ran.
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

/// The engine of the row over the row's pool in its starting state, with
/// the host's side of a dispatch: the lease carries the session and what
/// the decision did with its key.
struct Bed {
    engine: Engine,
    pool: Vec<Candidate>,
    /// The routing keys each worker held at the row's start.
    keys: Vec<u16>,
    /// The requests of each key the row's steps hold on each worker.
    held: BTreeMap<String, Vec<u16>>,
    scratch: Scratch,
    /// The host's clock, microseconds: each request has its own instant.
    clock: u64,
}

impl Bed {
    /// The bed, or the validator's words when this crate does not build the
    /// row's form.
    fn new(row: &Row) -> Result<Self, String> {
        Self::under(row, &row.spec()?)
    }

    /// The bed of `row` under `spec`.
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

    /// One request decided and dispatched, as a host commits it: the pins
    /// move by the lease's session and verdict. Each row of the pool states
    /// what the host counts for this request: the requests of its own key on
    /// the worker, and the keys the worker holds. The counts move by the
    /// row's own steps, as they did under the recorder.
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

    /// One step of the row; a request answers the worker it was placed on.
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

/// The row run once from a fresh engine: the worker each request went to,
/// or the validator's words. `draw` separates the seeds of a drawn row's
/// runs; a sequence row is run `0`.
fn run(row: &Row, draw: u64) -> Result<Vec<usize>, String> {
    let mut bed = Bed::new(row)?;
    Ok(row
        .steps
        .iter()
        .enumerate()
        .filter_map(|(n, step)| bed.step(step, draw * 1_000 + n as u64 + 1))
        .collect())
}

/// This crate's outcome for the row, in the shape of the recorded one, or
/// its refusal of the row's form.
fn replay(row: &Row) -> Replayed {
    match &row.outcome {
        Outcome::Sequence(recorded) => match run(row, 0) {
            Ok(picked) => Replayed::Ran(Outcome::Sequence(row.turned_to(picked, recorded))),
            Err(why) => Replayed::Refused(why),
        },
        Outcome::Counts { draws, .. } => {
            // Each draw runs the row from a fresh engine, as the recorder
            // ran it from a fresh registry: a key pinned in one draw would
            // decide the next. The row's last request is the one counted.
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

/// A key used again after its idle time and before the next sweep keeps
/// its worker, and past that sweep it is placed anew. The gateway's sticky
/// map forgets an idle key at its periodic sweep alone, and a use of the
/// key ahead of that sweep renews it
/// (`model_gateway/src/policies/manual.rs:395` and `:234`).
/// No sheet records a time, so this case states the rule.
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
    // Past the next sweep the key is forgotten and placed anew.
    bed.clock += 3_600_000_000;
    assert_eq!(bed.pick(Some("k1"), "m", 3), 1, "the sweep forgot the key");
}

/// `passthrough` under the override, which no sheet of the gateway records.
/// It is held to the gateway's rule
/// (`model_gateway/src/policies/registry.rs`, `select_sticky`) by a twin bed
/// that runs the policy alone, asked a request with no key wherever the
/// gateway asks its policy:
///
/// - A key's first request goes where the policy sends it, and is pinned
///   there (`:769-780`).
/// - The key's next request follows the pin, and the policy is not asked
///   (`:733-739`, reached from `:661-662` ahead of the policy's call at
///   `:664`). So a request with no key takes the policy's next answer, the
///   same on both beds, and that answer is another worker by then.
/// - With two requests of the key on its worker the policy is asked again
///   (`:740-748`), and the key's next request goes to its pick, a worker
///   under that count (`:758-760`).
///
/// The case runs over a list of three workers and over one of sixteen. From
/// sixteen workers on the engine draws first for a request with no key and
/// runs the whole pass for a key with no pin, and the gateway asks one
/// policy for both: the two must send a request to one worker.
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
        // `passthrough` sends every request to the first worker that takes
        // one: with that worker down, the key lands on the next.
        for bed in [&mut keyed, &mut alone] {
            bed.pool[0].health.healthy = false;
        }
        let pin = keyed.pick(Some("k1"), "m", 1);
        assert_eq!(pin, alone.pick(None, "m", 1), "{workers}: a new key");
        // Worker 0 is back: the policy alone goes there, and the pin stays.
        for bed in [&mut keyed, &mut alone] {
            bed.pool[0].health.healthy = true;
        }
        assert_eq!(keyed.pick(Some("k1"), "m", 2), pin, "{workers}: a pin");
        let next = keyed.pick(None, "m", 3);
        assert_eq!(next, alone.pick(None, "m", 3), "{workers}: no key");
        assert_ne!(next, pin, "{workers}: the policy alone goes elsewhere");
        // Two requests of the key are on its worker.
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

/// `bucket` under the override, for a single request.
/// The gateway's policy holds a bucket of sizes for the prefill workers of
/// a pair alone (`model_gateway/src/policies/registry.rs:1716-1727`), and
/// draws a healthy worker among single ones
/// (`model_gateway/src/policies/bucket.rs:186-191`). This crate's stage
/// places a prefill decision alone and draws for every other. So a single
/// request's worker is a draw on both sides, and a twin bed that runs the
/// policy alone draws the same worker for the same seed:
///
/// - A key's first request goes where the draw sends it.
/// - The key's next requests follow that pin, under seeds whose draw is
///   another worker.
/// - With two requests of the key on its worker the draw is asked again,
///   and the pin moves where it lands on another worker.
///
/// No sheet records `bucket` under the override, so this case states the
/// rule.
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
        // The pin is followed whatever the seed draws.
        let mut elsewhere = false;
        for next in 100..116_u64 {
            assert_eq!(keyed.pick(Some("k1"), "m", next), pin, "seed {seed}: a pin");
            elsewhere |= alone.pick(None, "m", next) != pin;
        }
        assert!(elsewhere, "seed {seed}: the draw alone goes elsewhere");
        // Two requests of the key are on its worker: the draw is asked.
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

/// Rows copied from the recorded sheet: a pin under the cap and under two
/// models, a key seen first under three assignments, each pin order after a
/// failover, and at the cap a pin that follows, a pick on the pinned worker
/// again, a pick on a worker at the cap, every worker at the cap and the
/// policy's draw. Then a request with no key beside a pinned key under
/// `delegate`, over round robin, random, a pick of two and cache-aware.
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

/// The policies that count what they sent a worker, under the override,
/// through the engine over a gateway's worker objects. There a request's
/// guard says its dispatch, and no stage hears the dispatch of a request
/// the override's rule placed: the rule keeps it from the profile. The
/// beds above run the engine's rows, where a host says every dispatch
/// whole.
mod sends;

/// The rows that hold a request with no key, played through the one call
/// a gateway asks for a request, over worker objects
/// ([`InProcess::place`](smg_grand_central::engine::InProcess::place)).
/// The call reads a request's key off the header the document names, as a
/// gateway's does, so the engine says itself whether the request states
/// one. Under a policy that one pick decides, a request with no key is
/// then answered by that pick ahead of its making. Each request must go
/// where the gateway sent it. A request with no key comes back with no
/// key derived, and under such a policy with no event owed: the policy's
/// own pick, as with the override off.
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

    /// The model every such row asks for.
    const MODEL: &str = "m";

    /// A sheet's rows, read past its head.
    #[derive(Deserialize)]
    struct Sheet {
        rows: Vec<Row>,
    }

    /// The row's workers as a gateway holds them: worker objects, each
    /// with the requests and the routing keys the row states on it.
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

    /// A step that moves a count or a worker's state, as the recorder
    /// moved it on the gateway's worker objects. A request moves none.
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

    /// A row's engine over its fleet, as a gateway holds both.
    struct Host {
        engine: &'static InProcess,
        list: Arc<[Arc<dyn Worker>]>,
        /// Whether one pick of the row's policy decides a request.
        one_pick: bool,
    }

    impl Host {
        /// One request through the one call, with `key` under the
        /// document's header: the worker it went to. Its dispatch and its
        /// end are said at once where the placement owes them, so no
        /// request stands in flight but by the row's own steps. A request
        /// with no key that comes back with a key, or under a policy one
        /// pick decides with an event owed, is no pick of the policy's.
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
        /// Whether a request of the row carries no key.
        fn asks_with_no_key(&self) -> bool {
            let keyless = |step: &Step| matches!(step, Step::Pick { key: None, .. });
            self.steps.iter().any(keyless)
        }

        /// The row through the one call, from a fresh engine over a fresh
        /// fleet: its outcome in the recorded shape. A drawn row's last
        /// request is asked of that one engine for every draw, behind the
        /// steps ahead of it: it carries no key, so each ask is the
        /// policy's own draw, whatever a key ahead of it pinned.
        fn through(&self) -> Result<Outcome, String> {
            let spec = AppliedSpec::validate(&self.spec()?).map_err(|err| err.to_string())?;
            let host = Host {
                // An engine as its host holds it: for the life of the process.
                engine: Box::leak(Box::new(InProcess::new(spec))),
                list: fleet(&self.workers),
                one_pick: matches!(&*self.policy, "round_robin" | "random" | "passthrough"),
            };
            // The list as its host lends it: with the cell it keeps beside it.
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

    /// The rows of a sheet that hold a request with no key, each played
    /// through the one call: how many they are, and each one whose answer
    /// is not the recorded one.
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
