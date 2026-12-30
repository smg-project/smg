use std::sync::Arc;

use serde::Deserialize;
use smg_grand_central::{
    document::{
        AppliedSpec, Assignment, LoadMetricSetting, ModeSettings, PolicySettings, PolicySpec,
        RoutingKeyOverrideSettings, RoutingSettings,
    },
    engine::{
        HeaderRead, InProcess, LentList, ListCell, PairAdmission, PairLists, PartnerClasses,
        PlaceRequest, Unplaced, WorkerId, WorkerLists,
    },
    policies::consistent_hashing::LentRing,
    tracking::{Outcome as Ended, Side as Sent, TransportClass},
};
use smg_worker::{
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    model_card::ModelCard,
    worker::{HealthCheckConfig, WorkerStatus, WorkerType},
};

use super::pair_select::{differences, why, Answer, Here, Outcome, Replayed};

pub const POLICY: &str = "pair-sticky";

const MODEL: &str = "m";

const HEADER: &str = "x-smg-routing-key";

/// The draws a replay makes of a drawn row: not the sheet's `draws`, which
/// counts the recording's and is a hundred times this ([`replayed`]).
const REPLAY_DRAWS: u32 = 6_000;

const FEWEST: &str = "power_of_two:least_requests";

const RING: &str = "consistent_hashing";

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum State {
    Free,
    Down,
}

#[derive(Clone, Debug, Deserialize)]
struct Member {
    in_flight: u32,
    state: State,
    transport: Option<String>,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Side {
    Prefill,
    Decode,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Step {
    Pick {
        key: Option<String>,
        #[serde(default)]
        id: Option<String>,
        model: String,
        #[serde(default)]
        tried: Option<[usize; 2]>,
    },
    Down(Side, usize),
    Up(Side, usize),
    Loads(Side, Vec<u32>),
    Held {
        key: String,
        side: Side,
        on: Vec<u32>,
    },
}

#[derive(Debug, Deserialize)]
struct Row {
    name: String,
    prefill_policy: String,
    decode_policy: String,
    assignment: Assignment,
    prefills: Vec<Member>,
    decodes: Vec<Member>,
    steps: Vec<Step>,
    outcome: Outcome,
}

#[derive(Deserialize)]
struct Sheet {
    rows: Vec<Row>,
}

fn spec(row: &Row) -> Result<PolicySpec, String> {
    let side = |policy: &str| match policy {
        FEWEST => Ok(PolicySettings::PowerOfTwo {
            load_metric: LoadMetricSetting::LeastRequests,
        }),
        "random" => Ok(PolicySettings::Random),
        RING => Ok(PolicySettings::ConsistentHashing),
        other => Err(format!("a policy this replay does not build: {other}")),
    };
    let settings = RoutingSettings {
        policy: PolicySettings::Random,
        mode: ModeSettings::PrefillDecode {
            prefill_policy: Some(side(&row.prefill_policy)?),
            decode_policy: Some(side(&row.decode_policy)?),
        },
        routing_key_override: RoutingKeyOverrideSettings {
            enabled: true,
            headers: vec![HEADER.into()],
            eviction_interval_secs: 60,
            max_idle_secs: 14_400,
            assignment_mode: row.assignment,
        },
        ..super::sticky_override::replay_settings()
    };
    settings.policy_document().map_err(|err| err.to_string())
}

#[derive(Debug)]
struct Open;

impl PairAdmission for Open {
    fn has_capacity(&self, _prefill: usize) -> bool {
        true
    }

    fn has_room(&self, _decode: usize) -> bool {
        true
    }
}

struct Bed<'r> {
    engine: &'static InProcess,
    prefills: Arc<[Arc<dyn Worker>]>,
    decodes: Arc<[Arc<dyn Worker>]>,
    classes: PartnerClasses,
    cells: [ListCell; 2],
    run: &'r str,
    ring: Option<ByAnswers>,
}

fn address(side: &str, at: usize) -> String {
    format!("http://{side}-{at}:8000")
}

/// No row records where a key stands on a gateway's ring, so here a key stands at its place among
/// the row's keys.
#[derive(Debug)]
struct ByAnswers {
    walks: Vec<(String, Vec<String>)>,
}

impl ByAnswers {
    fn of(row: &Row, run: &str) -> Option<Self> {
        let (side, name, listed) = match (row.prefill_policy.as_str(), row.decode_policy.as_str()) {
            (RING, _) => (0, "prefill", row.prefills.len()),
            (_, RING) => (1, "decode", row.decodes.len()),
            _ => return None,
        };
        let Outcome::Sequence(answers) = &row.outcome else {
            return None;
        };
        // A header's key goes ahead of the key of the request's id.
        let keys = row.steps.iter().filter_map(|step| match step {
            Step::Pick { key, id, .. } => Some(key.as_deref().or(id.as_deref())),
            _ => None,
        });
        let mut reached: Vec<(String, Vec<usize>)> = Vec::new();
        for (key, answer) in keys.zip(answers) {
            let (Some(key), Answer::Pair(pair)) = (key, answer) else {
                continue;
            };
            let key = format!("{key}{run}");
            let known = reached.iter().position(|(placed, _)| *placed == key);
            let at = known.unwrap_or_else(|| {
                reached.push((key, Vec::new()));
                reached.len() - 1
            });
            if !reached[at].1.contains(&pair[side]) {
                reached[at].1.push(pair[side]);
            }
        }
        let walks = reached.into_iter().map(|(key, first)| {
            let rest = (0..listed).filter(|at| !first.contains(at));
            let walk = first.iter().copied().chain(rest);
            (key, walk.map(|at| address(name, at)).collect())
        });
        Some(Self {
            walks: walks.collect(),
        })
    }
}

impl LentRing for ByAnswers {
    fn position(&self, key: &str) -> u64 {
        let at = self.walks.iter().position(|(placed, _)| placed == key);
        at.unwrap_or(self.walks.len()) as u64
    }

    fn walk(&self, position: u64, take: &mut dyn FnMut(&str) -> bool) {
        if let Some((_, walk)) = self.walks.get(position as usize) {
            let _ = walk.iter().any(|address| take(address));
        }
    }
}

fn object(side: &str, at: usize, role: WorkerType, member: &Member) -> Arc<dyn Worker> {
    let object = <BasicWorkerBuilder>::new(address(side, at))
        .worker_type(role)
        .model(ModelCard::new(MODEL))
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..HealthCheckConfig::default()
        })
        .build();
    object.set_status(match member.state {
        State::Down => WorkerStatus::NotReady,
        State::Free => WorkerStatus::Ready,
    });
    for _ in 0..member.in_flight {
        object.increment_load();
    }
    Arc::new(object)
}

impl<'r> Bed<'r> {
    fn new(row: &Row, engine: &'static InProcess, run: &'r str) -> Self {
        let list = |side: &str, role: WorkerType, members: &[Member]| -> Arc<[Arc<dyn Worker>]> {
            (members.iter().enumerate())
                .map(|(at, member)| object(side, at, role, member))
                .collect()
        };
        let pairs =
            |prefill: &Member, decode: &Member| match (&prefill.transport, &decode.transport) {
                (Some(ours), Some(theirs)) => ours == theirs,
                _ => true,
            };
        let partners: Vec<Vec<u32>> = (row.prefills.iter())
            .map(|prefill| {
                (0u32..)
                    .zip(&row.decodes)
                    .filter(|(_, decode)| pairs(prefill, decode))
                    .map(|(place, _)| place)
                    .collect()
            })
            .collect();
        Self {
            engine,
            prefills: list("prefill", WorkerType::Prefill, &row.prefills),
            decodes: list("decode", WorkerType::Decode, &row.decodes),
            classes: PartnerClasses::number(row.decodes.len(), partners.iter().map(Vec::as_slice)),
            cells: [ListCell::default(), ListCell::default()],
            run,
            ring: ByAnswers::of(row, run),
        }
    }

    fn key(&self, key: &str) -> String {
        format!("{key}{}", self.run)
    }

    fn pick(
        &self,
        key: Option<&str>,
        id: Option<&str>,
        model: &str,
        tried: Option<[usize; 2]>,
    ) -> Result<Here, &'static str> {
        let [prefill_cell, decode_cell] = &self.cells;
        let lists = PairLists::of(
            LentList::of(&self.prefills, prefill_cell),
            LentList::of(&self.decodes, decode_cell),
            &self.classes,
            &Open,
        );
        let (key, id) = (key.map(|key| self.key(key)), id.map(|id| self.key(id)));
        let keyed;
        let headers: &dyn HeaderRead = match &key {
            Some(key) => {
                keyed = [(HEADER, key.as_str())];
                &keyed
            }
            None => &(),
        };
        let tried: Vec<WorkerId> = tried.map_or_else(Vec::new, |[prefill, decode]| {
            [&self.prefills[prefill], &self.decodes[decode]]
                .map(|worker| WorkerId::from_address(worker.url()))
                .to_vec()
        });
        let mut request = PlaceRequest::of(model, WorkerLists::Pair(lists));
        request.headers = headers;
        request.request_id = id.as_deref();
        request.attempt = u8::from(!tried.is_empty());
        request.tried = &tried;
        request.ring = self.ring.as_ref().map(|ring| ring as &dyn LentRing);
        let mut placement = match self.engine.place(&request) {
            Ok(placement) => placement,
            Err(Unplaced::Shed {
                reason,
                emptied_by,
                side,
                ..
            }) => return Ok(Here::None(why(reason, emptied_by), emptied_by, side)),
            Err(_) => return Ok(Here::None("unavailable", "place", None)),
        };
        let at = |list: &[Arc<dyn Worker>], worker: &Arc<dyn Worker>| {
            let place = list.iter().position(|listed| Arc::ptr_eq(listed, worker));
            place.ok_or("a placement names a worker of no list")
        };
        let decode = placement.decode.as_ref().ok_or("a pair with no decode")?;
        let here = Here::Pair([
            at(&self.prefills, &placement.worker)?,
            at(&self.decodes, decode)?,
        ]);
        for side in [Sent::Prefill, Sent::Decode] {
            placement.sent(side);
        }
        for side in [Sent::Prefill, Sent::Decode] {
            placement.ended(side, Ended::reported(200, TransportClass::Ok));
        }
        Ok(here)
    }

    fn step(&self, step: &Step) -> Result<Option<Here>, &'static str> {
        let list = |side: Side| match side {
            Side::Prefill => &self.prefills,
            Side::Decode => &self.decodes,
        };
        match step {
            Step::Pick {
                key,
                id,
                model,
                tried,
            } => {
                return self
                    .pick(key.as_deref(), id.as_deref(), model, *tried)
                    .map(Some)
            }
            Step::Down(side, at) => list(*side)[*at].set_status(WorkerStatus::NotReady),
            Step::Up(side, at) => list(*side)[*at].set_status(WorkerStatus::Ready),
            Step::Loads(side, loads) => {
                for (worker, &want) in list(*side).iter().zip(loads) {
                    while worker.load() < want as usize {
                        worker.increment_load();
                    }
                    while worker.load() > want as usize {
                        worker.decrement_load();
                    }
                }
            }
            Step::Held { key, side, on } => {
                let key = self.key(key);
                for (worker, &want) in list(*side).iter().zip(on) {
                    while worker.routing_key_inflight(&key) < want as usize {
                        worker.increment_routing_key_load(&key);
                    }
                    while worker.routing_key_inflight(&key) > want as usize {
                        worker.decrement_routing_key_load(&key);
                    }
                }
            }
        }
        Ok(None)
    }
}

fn run(row: &Row, engine: &'static InProcess, run: &str) -> Result<Vec<Here>, &'static str> {
    let bed = Bed::new(row, engine, run);
    let mut answers = Vec::new();
    for step in &row.steps {
        answers.extend(bed.step(step)?);
    }
    Ok(answers)
}

/// The engine keeps its session table for its life, so every draw runs under the one engine with
/// keys suffixed by the draw's number, and no draw meets another's pin.
fn replayed(row: &Row, spec: &PolicySpec) -> Result<Replayed, String> {
    let applied = AppliedSpec::validate(spec).map_err(|err| err.to_string())?;
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
    let Outcome::Counts { draws, .. } = &row.outcome else {
        return Ok(Replayed::Sequence(run(row, engine, "")?));
    };
    if *draws / 100 < REPLAY_DRAWS {
        return Err(format!(
            "a drawn row recorded over {draws} draws, fewer than 100 replays of {REPLAY_DRAWS}"
        ));
    }
    let mut counts: Vec<(Here, u32)> = Vec::new();
    for draw in 0..REPLAY_DRAWS {
        let answers = run(row, engine, &format!("-{draw}"))?;
        let here = *answers.last().ok_or("a drawn row places a request")?;
        match counts.iter_mut().find(|(answer, _)| *answer == here) {
            Some((_, count)) => *count += 1,
            None => counts.push((here, 1)),
        }
    }
    Ok(Replayed::Counts(counts))
}

fn replay(row: &Row) -> Vec<String> {
    let spec = match spec(row) {
        Ok(spec) => spec,
        Err(refusal) => return vec![format!("refused here: {refusal}")],
    };
    match replayed(row, &spec) {
        Ok(here) => differences(&row.outcome, &here, None),
        Err(refused) => vec![format!("refused here: {refused}")],
    }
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
        .flat_map(|row| {
            let name = &row.name;
            replay(row)
                .into_iter()
                .map(move |why| format!("{source}: {name}: {why}"))
        })
        .collect();
    (sheet.rows.len(), defects)
}

#[test]
fn the_sticky_pair_rows_replay_answer_for_answer() {
    let (rows, found) = replay_rows(INLINE, "inline");
    assert_eq!(rows, 12);
    assert_eq!(found, Vec::<String>::new());
}

#[test]
fn a_drawn_row_is_replayed_over_a_hundredth_of_its_recorded_draws() {
    let sheet: Sheet = serde_json::from_str(INLINE).expect("the inline rows");
    let drawn = sheet.rows.iter().find_map(|row| match &row.outcome {
        Outcome::Counts { draws, .. } => Some((row, *draws)),
        Outcome::Sequence(_) => None,
    });
    let (row, recorded) = drawn.expect("a drawn row");
    assert_eq!(recorded, 100 * REPLAY_DRAWS);
    let spec = spec(row).expect("the row's document");
    let made: Option<u32> = match replayed(row, &spec) {
        Ok(Replayed::Counts(counts)) => Some(counts.iter().map(|&(_, count)| count).sum()),
        _ => None,
    };
    assert_eq!(made, Some(REPLAY_DRAWS));
    let stated = format!("\"draws\": {recorded}");
    let thin = INLINE.replace(&stated, &format!("\"draws\": {}", recorded - 1));
    assert_ne!(thin, INLINE);
    let (_, found) = replay_rows(&thin, "inline");
    assert_eq!(found.len(), 1, "{found:?}");
    assert!(found[0].contains("recorded over 599999 draws"), "{found:?}");
}

#[test]
fn a_hash_sides_key_follows_its_ring_past_a_worker_down_and_back() {
    let (rows, found) = replay_rows(OWN, "own");
    assert_eq!(rows, 2);
    assert_eq!(found, Vec::<String>::new());
}

const OWN: &str = r#"{
  "rows": [
    {
      "name": "a-hash-prefill-down-is-the-rings-next-and-up-its-own-again",
      "prefill_policy": "consistent_hashing",
      "decode_policy": "power_of_two:least_requests",
      "assignment": "delegate",
      "prefills": [
        {"in_flight": 3, "state": "free", "transport": null},
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 2, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 1, "state": "free", "transport": null}
      ],
      "steps": [
        {"pick": {"key": "k1", "model": "m"}},
        {"down": ["prefill", 2]},
        {"pick": {"key": "k1", "model": "m"}},
        {"up": ["prefill", 2]},
        {"pick": {"key": "k1", "model": "m"}}
      ],
      "outcome": {"sequence": [{"pair": [2, 1]}, {"pair": [0, 1]}, {"pair": [2, 1]}]}
    },
    {
      "name": "a-hash-decode-down-is-the-rings-next-and-up-its-own-again",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "consistent_hashing",
      "assignment": "delegate",
      "prefills": [
        {"in_flight": 3, "state": "free", "transport": null},
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 2, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 1, "state": "free", "transport": null}
      ],
      "steps": [
        {"pick": {"key": "k1", "model": "m"}},
        {"down": ["decode", 0]},
        {"pick": {"key": "k1", "model": "m"}},
        {"up": ["decode", 0]},
        {"pick": {"key": "k1", "model": "m"}}
      ],
      "outcome": {"sequence": [{"pair": [1, 0]}, {"pair": [1, 2]}, {"pair": [1, 0]}]}
    }
  ]
}"#;

/// Rows copied from the recorded sheet, whole.
pub const INLINE: &str = r#"{
  "recorded_from": "0a3b3bfdf5b4a5789fc5b4b7e4ee216f84996318",
  "policy": "pair-sticky",
  "rows": [
    {
      "name": "sticky-pair-delegate-a-key-keeps-its-pair-past-the-loads",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "assignment": "delegate",
      "prefills": [
        {"in_flight": 3, "state": "free", "transport": null},
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 2, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 1, "state": "free", "transport": null}
      ],
      "steps": [
        {"pick": {"key": "k1", "model": "m"}},
        {"loads": ["prefill", [0, 5, 2]]},
        {"loads": ["decode", [0, 5, 1]]},
        {"pick": {"key": "k1", "model": "m"}},
        {"pick": {"key": "k2", "model": "m"}},
        {"pick": {"key": "k1", "model": "m"}}
      ],
      "outcome": {"sequence": [{"pair": [1, 1]}, {"pair": [1, 1]}, {"pair": [0, 0]}, {"pair": [1, 1]}]}
    },
    {
      "name": "sticky-pair-one-key-pins-apart-under-two-models",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "assignment": "delegate",
      "prefills": [
        {"in_flight": 3, "state": "free", "transport": null},
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 2, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 1, "state": "free", "transport": null}
      ],
      "steps": [
        {"pick": {"key": "k1", "model": "m1"}},
        {"loads": ["prefill", [0, 5, 2]]},
        {"loads": ["decode", [0, 5, 1]]},
        {"pick": {"key": "k1", "model": "m2"}},
        {"loads": ["prefill", [9, 9, 0]]},
        {"loads": ["decode", [9, 9, 0]]},
        {"pick": {"key": "k1", "model": "m1"}},
        {"pick": {"key": "k1", "model": "m2"}}
      ],
      "outcome": {"sequence": [{"pair": [1, 1]}, {"pair": [0, 0]}, {"pair": [1, 1]}, {"pair": [0, 0]}]}
    },
    {
      "name": "sticky-pair-a-key-from-the-requests-id-pins-as-a-headers-does-and-behind-it",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "assignment": "delegate",
      "prefills": [
        {"in_flight": 3, "state": "free", "transport": null},
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 2, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 1, "state": "free", "transport": null}
      ],
      "steps": [
        {"pick": {"key": "k1", "model": "m"}},
        {"loads": ["prefill", [0, 5, 2]]},
        {"loads": ["decode", [0, 5, 1]]},
        {"pick": {"key": null, "id": "k2", "model": "m"}},
        {"loads": ["prefill", [9, 9, 0]]},
        {"loads": ["decode", [9, 9, 0]]},
        {"pick": {"key": null, "id": "k1", "model": "m"}},
        {"pick": {"key": "k1", "id": "k2", "model": "m"}},
        {"pick": {"key": "k3", "id": "k1", "model": "m"}}
      ],
      "outcome": {"sequence": [{"pair": [1, 1]}, {"pair": [0, 0]}, {"pair": [1, 1]}, {"pair": [1, 1]}, {"pair": [2, 2]}]}
    },
    {
      "name": "sticky-pair-a-keys-turns-and-retries-share-its-pair-and-its-cap",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "assignment": "delegate",
      "prefills": [
        {"in_flight": 3, "state": "free", "transport": null},
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 2, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 1, "state": "free", "transport": null}
      ],
      "steps": [
        {"pick": {"key": "conv_t1", "model": "m"}},
        {"loads": ["prefill", [0, 5, 2]]},
        {"loads": ["decode", [0, 5, 1]]},
        {"pick": {"key": "conv_t2_r1", "model": "m"}},
        {"held": {"key": "conv", "side": "prefill", "on": [0, 2, 0]}},
        {"pick": {"key": "conv_t3", "model": "m"}}
      ],
      "outcome": {"sequence": [{"pair": [1, 1]}, {"pair": [1, 1]}, {"pair": [0, 1]}]}
    },
    {
      "name": "sticky-pair-min-group-a-new-key-takes-each-sides-fewest-keys",
      "prefill_policy": "random",
      "decode_policy": "random",
      "assignment": "min_group",
      "prefills": [
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 5, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 5, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null}
      ],
      "steps": [
        {"held": {"key": "x1", "side": "prefill", "on": [1, 0, 1]}},
        {"held": {"key": "x2", "side": "prefill", "on": [1, 0, 0]}},
        {"held": {"key": "x1", "side": "decode", "on": [1, 1, 0]}},
        {"held": {"key": "x2", "side": "decode", "on": [0, 1, 0]}},
        {"pick": {"key": "k1", "model": "m"}},
        {"held": {"key": "k1", "side": "prefill", "on": [0, 1, 0]}},
        {"held": {"key": "x3", "side": "prefill", "on": [0, 1, 0]}},
        {"held": {"key": "x4", "side": "prefill", "on": [0, 1, 0]}},
        {"held": {"key": "k1", "side": "decode", "on": [0, 0, 1]}},
        {"held": {"key": "x3", "side": "decode", "on": [0, 0, 1]}},
        {"held": {"key": "x4", "side": "decode", "on": [0, 0, 1]}},
        {"pick": {"key": "k2", "model": "m"}},
        {"pick": {"key": "k1", "model": "m"}}
      ],
      "outcome": {"sequence": [{"pair": [1, 2]}, {"pair": [2, 0]}, {"pair": [1, 2]}]}
    },
    {
      "name": "sticky-pair-random-a-new-key-is-drawn-on-each-side",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "assignment": "random",
      "prefills": [
        {"in_flight": 3, "state": "free", "transport": null},
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 2, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 1, "state": "free", "transport": null}
      ],
      "steps": [
        {"pick": {"key": "k1", "model": "m"}},
        {"pick": {"key": "k1", "model": "m"}}
      ],
      "outcome": {"counts": {"draws": 600000, "pairs": [[0, 0, 66498], [0, 1, 66709], [0, 2, 66506], [1, 0, 66589], [1, 1, 66669], [1, 2, 66933], [2, 0, 66891], [2, 1, 67053], [2, 2, 66152]]}}
    },
    {
      "name": "sticky-pair-the-prefills-cap-moves-the-prefill-alone",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "assignment": "delegate",
      "prefills": [
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "steps": [
        {"pick": {"key": "k1", "model": "m"}},
        {"held": {"key": "k1", "side": "prefill", "on": [0, 2, 0]}},
        {"loads": ["prefill", [0, 3, 2]]},
        {"pick": {"key": "k1", "model": "m"}},
        {"held": {"key": "k1", "side": "prefill", "on": [0, 0, 0]}},
        {"loads": ["prefill", [9, 0, 9]]},
        {"pick": {"key": "k1", "model": "m"}}
      ],
      "outcome": {"sequence": [{"pair": [1, 1]}, {"pair": [0, 1]}, {"pair": [0, 1]}]}
    },
    {
      "name": "sticky-pair-delegate-a-prefill-down-again-goes-back-to-the-one-before",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "assignment": "delegate",
      "prefills": [
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "steps": [
        {"pick": {"key": "k1", "model": "m"}},
        {"down": ["prefill", 1]},
        {"pick": {"key": "k1", "model": "m"}},
        {"up": ["prefill", 1]},
        {"loads": ["prefill", [1, 5, 0]]},
        {"down": ["prefill", 0]},
        {"pick": {"key": "k1", "model": "m"}},
        {"up": ["prefill", 0]},
        {"pick": {"key": "k1", "model": "m"}}
      ],
      "outcome": {"sequence": [{"pair": [1, 1]}, {"pair": [0, 1]}, {"pair": [1, 1]}, {"pair": [0, 1]}]}
    },
    {
      "name": "sticky-pair-min-load-a-decode-down-lends-the-key-another-until-it-is-back",
      "prefill_policy": "random",
      "decode_policy": "random",
      "assignment": "min_load",
      "prefills": [
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "steps": [
        {"pick": {"key": "k1", "model": "m"}},
        {"down": ["decode", 1]},
        {"pick": {"key": "k1", "model": "m"}},
        {"up": ["decode", 1]},
        {"pick": {"key": "k1", "model": "m"}}
      ],
      "outcome": {"sequence": [{"pair": [1, 1]}, {"pair": [1, 0]}, {"pair": [1, 1]}]}
    },
    {
      "name": "sticky-pair-a-pinned-decode-no-partner-of-the-new-prefill-is-placed-again",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "assignment": "delegate",
      "prefills": [
        {"in_flight": 0, "state": "free", "transport": "a"},
        {"in_flight": 1, "state": "free", "transport": "b"}
      ],
      "decodes": [
        {"in_flight": 0, "state": "free", "transport": "a"},
        {"in_flight": 1, "state": "free", "transport": "b"},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "steps": [
        {"pick": {"key": "k1", "model": "m"}},
        {"down": ["prefill", 0]},
        {"pick": {"key": "k1", "model": "m"}},
        {"up": ["prefill", 0]},
        {"pick": {"key": "k1", "model": "m"}}
      ],
      "outcome": {"sequence": [{"pair": [0, 0]}, {"pair": [1, 1]}, {"pair": [1, 1]}]}
    },
    {
      "name": "sticky-pair-delegate-a-retry-steps-off-its-pair-and-moves-both-pins",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "assignment": "delegate",
      "prefills": [
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "steps": [
        {"pick": {"key": "k1", "model": "m"}},
        {"pick": {"key": "k1", "model": "m", "tried": [1, 1]}},
        {"pick": {"key": "k1", "model": "m"}}
      ],
      "outcome": {"sequence": [{"pair": [1, 1]}, {"pair": [0, 0]}, {"pair": [0, 0]}]}
    },
    {
      "name": "sticky-pair-a-hash-prefill-is-the-rings-beside-a-pinned-decode",
      "prefill_policy": "consistent_hashing",
      "decode_policy": "power_of_two:least_requests",
      "assignment": "delegate",
      "prefills": [
        {"in_flight": 3, "state": "free", "transport": null},
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 2, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 1, "state": "free", "transport": null}
      ],
      "steps": [
        {"pick": {"key": "k1", "model": "m"}},
        {"loads": ["prefill", [0, 5, 2]]},
        {"loads": ["decode", [0, 5, 1]]},
        {"pick": {"key": "k1", "model": "m"}},
        {"pick": {"key": "k2", "model": "m"}},
        {"pick": {"key": "k1", "model": "m"}}
      ],
      "outcome": {"sequence": [{"pair": [2, 1]}, {"pair": [2, 1]}, {"pair": [0, 0]}, {"pair": [2, 1]}]}
    }
  ]
}"#;
