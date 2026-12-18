//! Round robin over ready, idle regular workers. With the stock preset, a request without a
//! route rule takes one pick. Adding `least-load` forces a full decision.
//!
//! Both paths must match each request's worker shares. For every subset of requests
//! that rotates in the recorded first rounds, replay must keep that rotation throughout.
//! A fresh policy and a fresh engine may start the rotation on different workers.

use std::sync::Arc;

use serde::Deserialize;
use serde_json::json;
use smg_grand_central::{
    document::{AppliedSpec, PolicySpec},
    engine::{InProcess, LentList, ListCell, PlaceRequest, WorkerLists},
};
use smg_worker::{
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    model_card::ModelCard,
    worker::{ConnectionMode, HealthCheckConfig, WorkerStatus},
};

pub const POLICY: &str = "ruled-turns";

const MODEL: &str = "m";

const PRESET: &str = "round_robin";

/// `None` omits the rule. A supplied rule refuses only the listed pool indices.
#[derive(Debug, Deserialize)]
struct Asked {
    refused: Option<Vec<usize>>,
}

#[derive(Debug, Deserialize)]
pub struct Row {
    name: String,
    workers: usize,
    round: Vec<Asked>,
    rounds: usize,
    /// `first[round][request]` gives the recorded worker index for the initial rounds.
    first: Vec<Vec<usize>>,
    /// `shares[request][worker]` counts rounds across the entire recording.
    shares: Vec<Vec<usize>>,
}

#[derive(Deserialize)]
struct Sheet {
    rows: Vec<Row>,
}

fn engine(scored: bool) -> Result<&'static InProcess, String> {
    let mut document = PolicySpec::preset(PRESET).map_err(|err| err.to_string())?;
    document.generation = 1;
    if scored {
        let mut written = serde_json::to_value(&document).map_err(|err| err.to_string())?;
        let profile = written
            .get_mut("profiles")
            .and_then(|profiles| profiles.get_mut(PRESET))
            .ok_or("the preset's profile")?;
        let profile = profile.as_object_mut().ok_or("the preset's profile")?;
        if !profile.get("pick").is_some_and(|pick| pick.is_string()) {
            return Err("the preset's profile names no picker".to_string());
        }
        profile.insert("score".to_string(), json!(["least-load"]));
        document = serde_json::from_value(written).map_err(|err| err.to_string())?;
    }
    let applied = AppliedSpec::validate(&document).map_err(|err| err.to_string())?;
    Ok(Box::leak(Box::new(InProcess::new(applied))))
}

fn object(place: usize) -> Arc<dyn Worker> {
    let built = <BasicWorkerBuilder>::new(format!("http://w{place}:8000"))
        .connection_mode(ConnectionMode::Http)
        .model(ModelCard::new(MODEL))
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..HealthCheckConfig::default()
        });
    let object = built.build();
    object.set_status(WorkerStatus::Ready);
    Arc::new(object)
}

/// Each bit of `set` selects a request in the round. Keep placement order.
fn turns_of(rounds: &[Vec<usize>], set: usize) -> Vec<usize> {
    let named = |round: &Vec<usize>| {
        let of_set = |(request, _): &(usize, &usize)| set & (1 << request) != 0;
        let turns = round.iter().enumerate().filter(of_set);
        turns.map(|(_, &place)| place).collect::<Vec<_>>()
    };
    rounds.iter().flat_map(named).collect()
}

/// A rotation needs at least two full cycles, each visiting every member once in the
/// same order. Any trailing partial cycle must follow that order too.
fn rotation(turns: &[usize]) -> Option<&[usize]> {
    let first = turns.first()?;
    let len = 1 + turns.iter().skip(1).position(|place| place == first)?;
    let once = turns.get(..len)?;
    let each_once = (1..len).all(|at| !once[..at].contains(&once[at]));
    let repeats = turns.iter().zip(once.iter().cycle()).all(|(a, b)| a == b);
    (each_once && repeats && turns.len() >= 2 * len).then_some(once)
}

impl Row {
    /// Drop each placement unsent so the next request sees the same idle pool.
    fn placed(&self, engine: &'static InProcess) -> Result<Vec<Vec<usize>>, String> {
        let list: Arc<[Arc<dyn Worker>]> = (0..self.workers).map(object).collect();
        let cell = ListCell::default();
        let ask = |asked: &Asked| {
            let rule = |worker: &dyn Worker| {
                let place = list.iter().position(|own| own.url() == worker.url());
                let refused = asked.refused.as_deref().unwrap_or_default();
                place.is_some_and(|place| !refused.contains(&place))
            };
            let lent = LentList::of(&list, &cell);
            let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(lent));
            if asked.refused.is_some() {
                request.admits = Some(&rule);
            }
            let placement = engine.place(&request);
            let placement = placement.map_err(|unplaced| format!("no worker: {unplaced:?}"))?;
            let named = |own: &Arc<dyn Worker>| Arc::ptr_eq(own, &placement.worker);
            let place = list.iter().position(named);
            place.ok_or_else(|| "a worker of no place".to_string())
        };
        (0..self.rounds)
            .map(|_| self.round.iter().map(&ask).collect())
            .collect()
    }

    fn differs(&self, here: &[Vec<usize>]) -> Option<String> {
        let mut shares = vec![vec![0; self.workers]; self.round.len()];
        for round in here {
            for (request, &place) in round.iter().enumerate() {
                shares[request][place] += 1;
            }
        }
        if shares != self.shares {
            let recorded = &self.shares;
            return Some(format!("recorded shares {recorded:?}, replayed {shares:?}"));
        }
        (1..1_usize << self.round.len()).find_map(|set| {
            let recorded = turns_of(&self.first, set);
            let once = rotation(&recorded)?;
            let turns = turns_of(here, set);
            let from = |start: usize| {
                let there = once.iter().cycle().skip(start);
                turns.iter().zip(there).all(|(a, b)| a == b)
            };
            let shown = &turns[..turns.len().min(2 * once.len())];
            (!(0..once.len()).any(from)).then(|| {
                format!("the requests {set:#b} of a round go round {once:?} as recorded, and begin {shown:?} here")
            })
        })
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
    let roads = [("the preset", false), ("the preset with a scorer", true)];
    let mut defects = Vec::new();
    for row in &sheet.rows {
        for (road, scored) in roads {
            let why = match engine(scored).and_then(|engine| row.placed(engine)) {
                Ok(here) => row.differs(&here),
                Err(why) => Some(format!("refused here: {why}")),
            };
            if let Some(why) = why {
                defects.push(format!("{source}: {}: {road}: {why}", row.name));
            }
        }
    }
    (sheet.rows.len(), defects)
}

pub const INLINE: &str = r#"{
  "recorded_from": "dff3ce8ab0dd005f17cba68aa4a6f5442395e775",
  "policy": "ruled-turns",
  "rows": [
    {
      "name": "ruled-requests-turn-among-the-workers-their-rule-takes",
      "workers": 3,
      "round": [{"refused": [0]}],
      "rounds": 600,
      "first": [
        [1], [2], [1], [2], [1], [2],
        [1], [2], [1], [2], [1], [2]
      ],
      "shares": [[0, 300, 300]]
    },
    {
      "name": "a-rule-that-refuses-the-last-worker-turns-the-first-two",
      "workers": 3,
      "round": [{"refused": [2]}],
      "rounds": 600,
      "first": [
        [0], [1], [0], [1], [0], [1],
        [0], [1], [0], [1], [0], [1]
      ],
      "shares": [[300, 300, 0]]
    },
    {
      "name": "a-plain-request-and-a-ruled-one-keep-their-own-turns",
      "workers": 3,
      "round": [{}, {"refused": [0]}],
      "rounds": 600,
      "first": [
        [0, 2], [1, 1], [2, 2], [0, 1], [1, 2], [2, 1],
        [0, 2], [1, 1], [2, 2], [0, 1], [1, 2], [2, 1]
      ],
      "shares": [[200, 200, 200], [0, 300, 300]]
    },
    {
      "name": "two-plain-requests-and-a-ruled-one-keep-their-own-turns",
      "workers": 3,
      "round": [{}, {}, {"refused": [0]}],
      "rounds": 600,
      "first": [
        [0, 1, 2], [2, 0, 1], [1, 2, 2], [0, 1, 1], [2, 0, 2], [1, 2, 1],
        [0, 1, 2], [2, 0, 1], [1, 2, 2], [0, 1, 1], [2, 0, 2], [1, 2, 1]
      ],
      "shares": [[200, 200, 200], [200, 200, 200], [0, 300, 300]]
    },
    {
      "name": "a-rule-that-takes-every-worker-takes-the-lists-turn",
      "workers": 3,
      "round": [{}, {"refused": []}],
      "rounds": 600,
      "first": [
        [0, 1], [2, 0], [1, 2], [0, 1], [2, 0], [1, 2],
        [0, 1], [2, 0], [1, 2], [0, 1], [2, 0], [1, 2]
      ],
      "shares": [[200, 200, 200], [200, 200, 200]]
    },
    {
      "name": "two-rules-turn-two-rotations",
      "workers": 3,
      "round": [{"refused": [0]}, {"refused": [2]}],
      "rounds": 600,
      "first": [
        [1, 1], [2, 0], [1, 1], [2, 0], [1, 1], [2, 0],
        [1, 1], [2, 0], [1, 1], [2, 0], [1, 1], [2, 0]
      ],
      "shares": [[0, 300, 300], [300, 300, 0]]
    },
    {
      "name": "a-rule-that-takes-one-worker-leaves-the-plain-requests-their-turns",
      "workers": 3,
      "round": [{}, {"refused": [0, 1]}],
      "rounds": 600,
      "first": [
        [0, 2], [1, 2], [2, 2], [0, 2], [1, 2], [2, 2],
        [0, 2], [1, 2], [2, 2], [0, 2], [1, 2], [2, 2]
      ],
      "shares": [[200, 200, 200], [0, 0, 600]]
    },
    {
      "name": "a-rule-that-refuses-two-of-five-turns-the-three-it-takes",
      "workers": 5,
      "round": [{}, {"refused": [1, 3]}],
      "rounds": 600,
      "first": [
        [0, 2], [1, 4], [2, 0], [3, 2], [4, 4], [0, 0],
        [1, 2], [2, 4], [3, 0], [4, 2], [0, 4], [1, 0]
      ],
      "shares": [[120, 120, 120, 120, 120], [200, 0, 200, 0, 200]]
    }
  ]
}"#;
