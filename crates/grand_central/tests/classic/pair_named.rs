use std::sync::Arc;

use serde::Deserialize;
use smg_grand_central::{
    document::{AppliedSpec, OverloadSpec, PolicySpec},
    engine::{
        InProcess, LentList, ListCell, PairAdmission, PairLists, PairSide, PartnerClasses,
        PlaceRequest, ShedReason, Unplaced, WorkerId, WorkerLists,
    },
};
use smg_worker::{
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    model_card::ModelCard,
    worker::{HealthCheckConfig, WorkerStatus, WorkerType},
};

pub const POLICY: &str = "pair-named";

const MODEL: &str = "m";

const TARGET: &str = "x-smg-target-worker";

const TARGET_STAGE: &str = "target-worker";

const FEWEST: &str = "power_of_two:least_requests";

const RING: &str = "consistent_hashing";

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum State {
    Free,
    Over,
    Down,
}

#[derive(Clone, Copy, Debug, Deserialize)]
struct Rooms {
    window: u32,
    admitted: u32,
}

#[derive(Clone, Debug, Deserialize)]
struct Member {
    in_flight: u32,
    state: State,
    transport: Option<String>,
    #[serde(default)]
    rooms: Option<Rooms>,
    /// `other` or `unknown`, where it is not on the sheet's one runtime.
    #[serde(default)]
    runtime: Option<String>,
}

impl Member {
    fn runtime(&self) -> Option<&str> {
        match self.runtime.as_deref() {
            None => Some("own"),
            Some("unknown") => None,
            named => named,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Answer {
    Pair([usize; 2]),
    None { role: String, why: String },
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Outcome {
    Sequence(Vec<Answer>),
}

#[derive(Debug, Deserialize)]
struct Row {
    name: String,
    prefill_policy: String,
    decode_policy: String,
    shed: bool,
    #[serde(default)]
    prefill_bound: Option<u32>,
    #[serde(default)]
    wire: Option<String>,
    target: String,
    #[serde(default)]
    tried: Option<[usize; 2]>,
    prefills: Vec<Member>,
    decodes: Vec<Member>,
    requests: usize,
    outcome: Outcome,
}

#[derive(Deserialize)]
struct Sheet {
    rows: Vec<Row>,
}

fn engine(row: &Row) -> Result<&'static InProcess, String> {
    let preset = |policy: &str| match policy {
        FEWEST => Ok("power_of_two"),
        RING => Ok(RING),
        other => Err(format!("a policy this replay does not build: {other}")),
    };
    let (prefill, decode) = (preset(&row.prefill_policy)?, preset(&row.decode_policy)?);
    let mut spec = PolicySpec::pair_presets(prefill, decode).map_err(|err| err.to_string())?;
    spec.generation = 1;
    for (side, policy) in [("prefill", prefill), ("decode", decode)] {
        if policy != RING {
            let profile = spec.profiles.get_mut(side).ok_or("a side has no profile")?;
            profile.pick = "count-first".into();
        }
    }
    let binding = spec
        .bindings
        .first_mut()
        .ok_or("the presets bind nothing")?;
    let mut overload = OverloadSpec::default();
    overload.shed_when_all_vetoed = row.shed;
    binding.overload = Some(overload);
    let applied = AppliedSpec::validate(&spec).map_err(|err| err.to_string())?;
    // An engine as its host holds it: for the life of the process.
    Ok(Box::leak(Box::new(InProcess::new(applied))))
}

fn object(side: &str, at: usize, role: WorkerType, member: &Member) -> Arc<dyn Worker> {
    let object = <BasicWorkerBuilder>::new(format!("http://{side}-{at}:8000"))
        .worker_type(role)
        .model(ModelCard::new(MODEL))
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..HealthCheckConfig::default()
        })
        .build();
    object.set_status(match member.state {
        State::Down => WorkerStatus::NotReady,
        State::Free | State::Over => WorkerStatus::Ready,
    });
    if member.state == State::Over {
        object.set_overloaded(true);
    }
    for _ in 0..member.in_flight {
        object.increment_load();
    }
    Arc::new(object)
}

/// Two workers pair unless both name a transport and the two differ, or both name a runtime and
/// the two differ.
fn partners(row: &Row) -> Vec<[Vec<u32>; 2]> {
    let apart = row.wire.as_deref() == Some("grpc");
    let known = |one: Option<&str>, other: Option<&str>| match (one, other) {
        (Some(ours), Some(theirs)) => ours == theirs,
        _ => true,
    };
    (row.prefills.iter())
        .map(|prefill| {
            let pairs = |decode: &Member| {
                known(prefill.transport.as_deref(), decode.transport.as_deref())
                    && known(prefill.runtime(), decode.runtime())
            };
            let own = prefill.runtime().filter(|_| apart);
            let places = |first: bool| -> Vec<u32> {
                (0u32..)
                    .zip(&row.decodes)
                    .filter(|(_, decode)| pairs(decode))
                    .filter(|(_, decode)| !first || (own.is_some() && decode.runtime() == own))
                    .map(|(place, _)| place)
                    .collect()
            };
            [places(false), places(true)]
        })
        .collect()
}

#[derive(Debug)]
struct Gates<'r>(&'r Row);

impl PairAdmission for Gates<'_> {
    fn has_capacity(&self, prefill: usize) -> bool {
        let Self(row) = self;
        (row.prefill_bound).is_none_or(|bound| row.prefills[prefill].in_flight < bound)
    }

    fn has_room(&self, decode: usize) -> bool {
        let Self(row) = self;
        (row.decodes[decode].rooms).is_none_or(|rooms| rooms.admitted < rooms.window)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Here {
    Pair([usize; 2]),
    None(&'static str, Option<PairSide>),
}

fn side(unplaced: Unplaced) -> Option<PairSide> {
    match unplaced {
        Unplaced::PrefillsFull => Some(PairSide::Prefill),
        Unplaced::Shed { side, .. } => side,
        _ => None,
    }
}

fn why(unplaced: Unplaced) -> &'static str {
    match unplaced {
        Unplaced::PrefillsFull => "at_capacity",
        Unplaced::Shed {
            reason: ShedReason::Saturated,
            ..
        } => "overloaded",
        Unplaced::Shed {
            emptied_by: TARGET_STAGE,
            ..
        } => "declined",
        _ => "unavailable",
    }
}

fn run(row: &Row) -> Result<Vec<Here>, String> {
    let engine = engine(row)?;
    let list = |side: &str, role: WorkerType, members: &[Member]| -> Arc<[Arc<dyn Worker>]> {
        (members.iter().enumerate())
            .map(|(at, member)| object(side, at, role, member))
            .collect()
    };
    let prefills = list("prefill", WorkerType::Prefill, &row.prefills);
    let decodes = list("decode", WorkerType::Decode, &row.decodes);
    let paired = partners(row);
    let classes = PartnerClasses::number_first(
        decodes.len(),
        paired.iter().map(|[all, first]| (&all[..], &first[..])),
    );
    let (prefill_cell, decode_cell) = (ListCell::default(), ListCell::default());
    let gates = Gates(row);
    let lists = PairLists::of(
        LentList::of(&prefills, &prefill_cell),
        LentList::of(&decodes, &decode_cell),
        &classes,
        &gates,
    );
    let headers = [(TARGET, row.target.as_str())];
    let tried: Vec<WorkerId> = row.tried.map_or_else(Vec::new, |[prefill, decode]| {
        [&prefills[prefill], &decodes[decode]]
            .map(|worker| WorkerId::from_address(worker.url()))
            .to_vec()
    });
    let mut request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists));
    request.headers = &headers;
    request.tried = &tried;
    let at = |list: &[Arc<dyn Worker>], worker: &Arc<dyn Worker>| {
        let place = list.iter().position(|listed| Arc::ptr_eq(listed, worker));
        place.ok_or("a placement names a worker of no list")
    };
    (0..row.requests)
        .map(|_| match engine.place(&request) {
            Ok(placement) => {
                let decode = placement.decode.as_ref().ok_or("a pair with no decode")?;
                Ok(Here::Pair([
                    at(&prefills, &placement.worker)?,
                    at(&decodes, decode)?,
                ]))
            }
            Err(unplaced) => Ok(Here::None(why(unplaced), side(unplaced))),
        })
        .collect::<Result<Vec<Here>, &str>>()
        .map_err(str::to_string)
}

fn same(recorded: &Answer, here: &Here, eligible: Option<&[[usize; 2]]>) -> bool {
    match (recorded, here) {
        (Answer::Pair(pair), Here::Pair(ours)) => {
            eligible.map_or(pair == ours, |pairs| pairs.contains(ours))
        }
        (Answer::None { role, why }, Here::None(ours, side)) => {
            why == ours && side.is_some_and(|side| side.as_str() == role)
        }
        _ => false,
    }
}

#[test]
fn a_named_overload_replay_keeps_the_unaffected_prefill() {
    for (name, prefill) in [
        ("named-both-every-decode-over-goes-by-load", 0),
        ("named-decode-every-decode-over-goes-by-load", 1),
    ] {
        let recorded = Answer::Pair([prefill, 1]);
        let eligible = crate::overload_pairs(name);
        for decode in 0..2 {
            let switched = Here::Pair([1 - prefill, decode]);
            assert!(same(&recorded, &Here::Pair([prefill, decode]), eligible));
            assert!(!same(&recorded, &switched, eligible));
        }
    }
}

fn replay(row: &Row) -> Vec<String> {
    let eligible = crate::overload_pairs(&row.name);
    let here = match run(row) {
        Ok(here) => here,
        Err(refused) => return vec![format!("refused here: {refused}")],
    };
    let Outcome::Sequence(recorded) = &row.outcome;
    if recorded.len() != here.len() {
        return vec![format!("recorded {recorded:?}, replayed {here:?}")];
    }
    (recorded.iter().zip(&here).enumerate())
        .filter(|(_, (recorded, here))| !same(recorded, here, eligible))
        .map(|(at, (recorded, here))| {
            format!("request {at}: recorded {recorded:?}, replayed {here:?}")
        })
        .collect()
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
fn the_named_rows_replay_answer_for_answer() {
    let (rows, found) = replay_rows(INLINE, "inline");
    assert_eq!(rows, 23);
    assert_eq!(found, Vec::<String>::new());
}

pub const INLINE: &str = r#"{
  "recorded_from": "beb90858007f246ae9462bd7c41be89f7c678db9",
  "policy": "pair-named",
  "rows": [
    {
      "name": "named-both-each-side-counts-the-workers-that-can-be-sent-to",
      "prefill_policy": "consistent_hashing",
      "decode_policy": "consistent_hashing",
      "shed": false,
      "target": "1",
      "prefills": [
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "down", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "down", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null}
      ],
      "requests": 2,
      "outcome": {"sequence": [{"pair": [2, 1]}, {"pair": [2, 1]}]}
    },
    {
      "name": "named-both-a-prefill-over-its-thresholds-is-not-counted",
      "prefill_policy": "consistent_hashing",
      "decode_policy": "consistent_hashing",
      "shed": false,
      "target": "0",
      "prefills": [
        {"in_flight": 0, "state": "over", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null}
      ],
      "requests": 2,
      "outcome": {"sequence": [{"pair": [1, 0]}, {"pair": [1, 0]}]}
    },
    {
      "name": "named-both-a-number-past-the-prefills-is-refused",
      "prefill_policy": "consistent_hashing",
      "decode_policy": "consistent_hashing",
      "shed": false,
      "target": "2",
      "prefills": [
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null}
      ],
      "requests": 2,
      "outcome": {"sequence": [{"none": {"role": "prefill", "why": "declined"}}, {"none": {"role": "prefill", "why": "declined"}}]}
    },
    {
      "name": "named-both-a-number-past-the-partners-is-refused",
      "prefill_policy": "consistent_hashing",
      "decode_policy": "consistent_hashing",
      "shed": false,
      "target": "2",
      "prefills": [
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null}
      ],
      "requests": 2,
      "outcome": {"sequence": [{"none": {"role": "decode", "why": "declined"}}, {"none": {"role": "decode", "why": "declined"}}]}
    },
    {
      "name": "named-both-a-text-that-is-no-number-is-refused",
      "prefill_policy": "consistent_hashing",
      "decode_policy": "consistent_hashing",
      "shed": false,
      "target": "first",
      "prefills": [
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null}
      ],
      "requests": 2,
      "outcome": {"sequence": [{"none": {"role": "prefill", "why": "declined"}}, {"none": {"role": "prefill", "why": "declined"}}]}
    },
    {
      "name": "named-both-the-named-prefill-at-its-bound-keeps-the-request",
      "prefill_policy": "consistent_hashing",
      "decode_policy": "consistent_hashing",
      "shed": false,
      "prefill_bound": 4,
      "target": "0",
      "prefills": [
        {"in_flight": 4, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null}
      ],
      "requests": 2,
      "outcome": {"sequence": [{"none": {"role": "prefill", "why": "at_capacity"}}, {"none": {"role": "prefill", "why": "at_capacity"}}]}
    },
    {
      "name": "named-both-the-named-decode-with-no-free-room-is-taken",
      "prefill_policy": "consistent_hashing",
      "decode_policy": "consistent_hashing",
      "shed": false,
      "wire": "grpc",
      "target": "0",
      "prefills": [
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 0, "state": "free", "transport": null, "rooms": {"window": 2, "admitted": 2}},
        {"in_flight": 0, "state": "free", "transport": null, "rooms": {"window": 2, "admitted": 0}}
      ],
      "requests": 2,
      "outcome": {"sequence": [{"pair": [0, 0]}, {"pair": [0, 0]}]}
    },
    {
      "name": "named-both-every-decode-over-goes-by-load",
      "prefill_policy": "consistent_hashing",
      "decode_policy": "consistent_hashing",
      "shed": false,
      "target": "0",
      "prefills": [
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 3, "state": "over", "transport": null},
        {"in_flight": 1, "state": "over", "transport": null}
      ],
      "requests": 2,
      "outcome": {"sequence": [{"pair": [0, 1]}, {"pair": [0, 1]}]}
    },
    {
      "name": "named-both-every-decode-over-under-shedding",
      "prefill_policy": "consistent_hashing",
      "decode_policy": "consistent_hashing",
      "shed": true,
      "target": "0",
      "prefills": [
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 3, "state": "over", "transport": null},
        {"in_flight": 1, "state": "over", "transport": null}
      ],
      "requests": 2,
      "outcome": {"sequence": [{"none": {"role": "decode", "why": "overloaded"}}, {"none": {"role": "decode", "why": "overloaded"}}]}
    },
    {
      "name": "named-both-every-prefill-over-pairs-by-load",
      "prefill_policy": "consistent_hashing",
      "decode_policy": "consistent_hashing",
      "shed": false,
      "target": "0",
      "prefills": [
        {"in_flight": 5, "state": "over", "transport": null},
        {"in_flight": 0, "state": "over", "transport": null}
      ],
      "decodes": [
        {"in_flight": 2, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null}
      ],
      "requests": 2,
      "outcome": {"sequence": [{"pair": [1, 1]}, {"pair": [1, 1]}]}
    },
    {
      "name": "named-both-a-retry-keeps-the-named-pair",
      "prefill_policy": "consistent_hashing",
      "decode_policy": "consistent_hashing",
      "shed": false,
      "target": "1",
      "tried": [1, 1],
      "prefills": [
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null}
      ],
      "requests": 2,
      "outcome": {"sequence": [{"pair": [1, 1]}, {"pair": [1, 1]}]}
    },
    {
      "name": "named-prefill-the-decode-is-its-own-policys-pick",
      "prefill_policy": "consistent_hashing",
      "decode_policy": "power_of_two:least_requests",
      "shed": false,
      "target": "2",
      "prefills": [
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 3, "state": "free", "transport": null},
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "requests": 2,
      "outcome": {"sequence": [{"pair": [2, 1]}, {"pair": [2, 1]}]}
    },
    {
      "name": "named-prefill-a-number-past-the-prefills-is-refused",
      "prefill_policy": "consistent_hashing",
      "decode_policy": "power_of_two:least_requests",
      "shed": false,
      "target": "3",
      "prefills": [
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 3, "state": "free", "transport": null},
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "requests": 2,
      "outcome": {"sequence": [{"none": {"role": "prefill", "why": "declined"}}, {"none": {"role": "prefill", "why": "declined"}}]}
    },
    {
      "name": "named-prefill-the-decode-side-keeps-the-decodes-with-a-room",
      "prefill_policy": "consistent_hashing",
      "decode_policy": "power_of_two:least_requests",
      "shed": false,
      "wire": "grpc",
      "target": "1",
      "prefills": [
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 3, "state": "free", "transport": null, "rooms": {"window": 2, "admitted": 0}},
        {"in_flight": 1, "state": "free", "transport": null, "rooms": {"window": 2, "admitted": 2}},
        {"in_flight": 2, "state": "free", "transport": null, "rooms": {"window": 2, "admitted": 0}}
      ],
      "requests": 2,
      "outcome": {"sequence": [{"pair": [1, 2]}, {"pair": [1, 2]}]}
    },
    {
      "name": "named-prefill-a-retry-keeps-the-prefill-and-leaves-the-decode",
      "prefill_policy": "consistent_hashing",
      "decode_policy": "power_of_two:least_requests",
      "shed": false,
      "target": "0",
      "tried": [0, 1],
      "prefills": [
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 3, "state": "free", "transport": null},
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "requests": 2,
      "outcome": {"sequence": [{"pair": [0, 2]}, {"pair": [0, 2]}]}
    },
    {
      "name": "named-decode-is-counted-behind-the-prefill-its-policy-picks",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "consistent_hashing",
      "shed": false,
      "target": "1",
      "prefills": [
        {"in_flight": 2, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 1, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "down", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null}
      ],
      "requests": 2,
      "outcome": {"sequence": [{"pair": [1, 2]}, {"pair": [1, 2]}]}
    },
    {
      "name": "named-decode-is-counted-among-the-picks-partners",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "consistent_hashing",
      "shed": false,
      "target": "1",
      "prefills": [
        {"in_flight": 2, "state": "free", "transport": "a"},
        {"in_flight": 0, "state": "free", "transport": "b"}
      ],
      "decodes": [
        {"in_flight": 0, "state": "free", "transport": "a"},
        {"in_flight": 0, "state": "free", "transport": "b"},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": "a"}
      ],
      "requests": 2,
      "outcome": {"sequence": [{"pair": [1, 2]}, {"pair": [1, 2]}]}
    },
    {
      "name": "named-decode-a-number-past-the-picks-partners-is-refused",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "consistent_hashing",
      "shed": false,
      "target": "2",
      "prefills": [
        {"in_flight": 2, "state": "free", "transport": "a"},
        {"in_flight": 0, "state": "free", "transport": "b"}
      ],
      "decodes": [
        {"in_flight": 0, "state": "free", "transport": "a"},
        {"in_flight": 0, "state": "free", "transport": "b"},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": "a"}
      ],
      "requests": 2,
      "outcome": {"sequence": [{"none": {"role": "decode", "why": "declined"}}, {"none": {"role": "decode", "why": "declined"}}]}
    },
    {
      "name": "named-decode-every-decode-over-goes-by-load",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "consistent_hashing",
      "shed": false,
      "target": "0",
      "prefills": [
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 3, "state": "over", "transport": null},
        {"in_flight": 1, "state": "over", "transport": null}
      ],
      "requests": 2,
      "outcome": {"sequence": [{"pair": [1, 1]}, {"pair": [1, 1]}]}
    },
    {
      "name": "named-decode-the-named-decode-with-no-free-room-is-taken",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "consistent_hashing",
      "shed": false,
      "wire": "grpc",
      "target": "0",
      "prefills": [
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 0, "state": "free", "transport": null, "rooms": {"window": 2, "admitted": 2}},
        {"in_flight": 0, "state": "free", "transport": null, "rooms": {"window": 2, "admitted": 0}}
      ],
      "requests": 2,
      "outcome": {"sequence": [{"pair": [1, 0]}, {"pair": [1, 0]}]}
    },
    {
      "name": "named-decode-is-counted-among-the-first-partners",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "consistent_hashing",
      "shed": false,
      "wire": "grpc",
      "target": "1",
      "prefills": [
        {"in_flight": 0, "state": "free", "transport": null, "runtime": "unknown"},
        {"in_flight": 3, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 0, "state": "free", "transport": null, "runtime": "unknown"},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null}
      ],
      "requests": 2,
      "outcome": {"sequence": [{"pair": [1, 2]}, {"pair": [1, 2]}]}
    },
    {
      "name": "named-decode-a-retry-leaves-the-prefill-and-keeps-the-decode",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "consistent_hashing",
      "shed": false,
      "target": "0",
      "tried": [0, 0],
      "prefills": [
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null}
      ],
      "requests": 2,
      "outcome": {"sequence": [{"pair": [1, 0]}, {"pair": [1, 0]}]}
    },
    {
      "name": "named-decode-no-open-prefill-pairs-by-load",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "consistent_hashing",
      "shed": false,
      "target": "0",
      "prefills": [
        {"in_flight": 0, "state": "over", "transport": "a"},
        {"in_flight": 0, "state": "down", "transport": "b"}
      ],
      "decodes": [
        {"in_flight": 0, "state": "over", "transport": "a"},
        {"in_flight": 0, "state": "free", "transport": "b"}
      ],
      "requests": 2,
      "outcome": {"sequence": [{"pair": [0, 0]}, {"pair": [0, 0]}]}
    }
  ]
}"#;
