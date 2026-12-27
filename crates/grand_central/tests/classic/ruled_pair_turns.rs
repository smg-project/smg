use std::sync::Arc;

use serde::Deserialize;
use smg_grand_central::{
    document::{AppliedSpec, PolicySpec},
    engine::{
        EncodeItems, EncodeLists, EncoderFacts, Identity, InProcess, LentList, ListCell,
        PairAdmission, PairLists, PartnerClasses, PlaceRequest, WorkerLists,
    },
    store::EncodeHandoff,
};
use smg_worker::{
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    model_card::ModelCard,
    worker::{HealthCheckConfig, WorkerStatus, WorkerType},
};

pub const POLICY: &str = "ruled-pair-turns";

const MODEL: &str = "m";

const PRESET: &str = "round_robin";

const ENCODERS: usize = 2;

#[derive(Debug, Deserialize)]
struct Asked {
    refused: Option<[Vec<usize>; 2]>,
}

#[derive(Debug, Deserialize)]
pub struct Row {
    name: String,
    workers: [usize; 2],
    down: Option<[Vec<usize>; 2]>,
    round: Vec<Asked>,
    rounds: usize,
    first: Vec<Vec<[usize; 2]>>,
    shares: Vec<[Vec<usize>; 2]>,
}

#[derive(Deserialize)]
struct Sheet {
    rows: Vec<Row>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Road {
    Pair,
    Encode { item: bool },
}

const ROADS: [(&str, Road); 3] = [
    ("a pair", Road::Pair),
    (
        "an encode request with no item",
        Road::Encode { item: false },
    ),
    (
        "an encode request with one item",
        Road::Encode { item: true },
    ),
];

#[derive(Debug)]
struct Open;

impl PairAdmission for Open {
    fn has_capacity(&self, _: usize) -> bool {
        true
    }

    fn has_room(&self, _: usize) -> bool {
        true
    }
}

fn engine(road: Road) -> Result<&'static InProcess, String> {
    let presets = match road {
        Road::Pair => PolicySpec::pair_presets(PRESET, PRESET),
        Road::Encode { .. } => PolicySpec::epd_presets(PRESET, PRESET, PRESET),
    };
    let mut document = presets.map_err(|err| err.to_string())?;
    document.generation = 1;
    let applied = AppliedSpec::validate(&document).map_err(|err| err.to_string())?;
    Ok(Box::leak(Box::new(InProcess::new(applied))))
}

fn object(side: &str, place: usize, role: WorkerType, down: bool) -> Arc<dyn Worker> {
    let built = <BasicWorkerBuilder>::new(format!("http://{side}-{place}:8000"))
        .worker_type(role)
        .model(ModelCard::new(MODEL))
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..HealthCheckConfig::default()
        });
    let object = built.build();
    object.set_status(if down {
        WorkerStatus::NotReady
    } else {
        WorkerStatus::Ready
    });
    Arc::new(object)
}

fn turns_of(rounds: &[Vec<[usize; 2]>], set: usize, side: usize) -> Vec<usize> {
    let named = |round: &Vec<[usize; 2]>| {
        let of_set = |(request, _): &(usize, &[usize; 2])| set & (1 << request) != 0;
        let turns = round.iter().enumerate().filter(of_set);
        turns.map(|(_, pair)| pair[side]).collect::<Vec<_>>()
    };
    rounds.iter().flat_map(named).collect()
}

fn rotation(turns: &[usize]) -> Option<&[usize]> {
    let first = turns.first()?;
    let len = 1 + turns.iter().skip(1).position(|place| place == first)?;
    let once = turns.get(..len)?;
    let each_once = (1..len).all(|at| !once[..at].contains(&once[at]));
    let repeats = turns.iter().zip(once.iter().cycle()).all(|(a, b)| a == b);
    (each_once && repeats && turns.len() >= 2 * len).then_some(once)
}

impl Row {
    /// A placement is let go unsent, so the next request meets the lists as the row states them.
    fn placed(
        &self,
        engine: &'static InProcess,
        road: Road,
    ) -> Result<Vec<Vec<[usize; 2]>>, String> {
        // No row states an encoder that is down.
        let down = |side: usize, place: usize| {
            let down = self.down.as_ref().and_then(|down| down.get(side));
            down.is_some_and(|down| down.contains(&place))
        };
        let list = |side: usize, name: &str, role: WorkerType, count: usize| {
            let workers = (0..count).map(|place| object(name, place, role, down(side, place)));
            workers.collect::<Arc<[Arc<dyn Worker>]>>()
        };
        let prefills = list(0, "prefill", WorkerType::Prefill, self.workers[0]);
        let decodes = list(1, "decode", WorkerType::Decode, self.workers[1]);
        let encoders = list(2, "encoder", WorkerType::Encode, ENCODERS);
        let cells = [
            ListCell::default(),
            ListCell::default(),
            ListCell::default(),
        ];
        let all: Vec<u32> = (0..).take(decodes.len()).collect();
        let classes = PartnerClasses::number(decodes.len(), prefills.iter().map(|_| &all[..]));
        let pair = PairLists::of(
            LentList::of(&prefills, &cells[0]),
            LentList::of(&decodes, &cells[1]),
            &classes,
            &Open,
        );
        let mut plain = EncoderFacts::default();
        plain.class = 1;
        plain.handoff = EncodeHandoff::Rendezvous;
        let (said, prefill_classes) = (vec![plain; ENCODERS], vec![1; prefills.len()]);
        let three = EncodeLists::of(
            pair,
            LentList::of(&encoders, &cells[2]),
            &said,
            &prefill_classes,
        );
        let keys = [Identity::plain("item")];
        let mut items = EncodeItems::default();
        items.keys = &keys;
        let ask = |asked: &Asked| {
            let rule = |worker: &dyn Worker| {
                let at = |list: &[Arc<dyn Worker>]| {
                    list.iter().position(|own| own.url() == worker.url())
                };
                let refused = asked.refused.as_ref();
                let taken = |side: usize, place: usize| {
                    refused.is_none_or(|refused| !refused[side].contains(&place))
                };
                match (at(&prefills), at(&decodes)) {
                    (Some(place), _) => taken(0, place),
                    (None, Some(place)) => taken(1, place),
                    // No rule of a row names an encoder.
                    (None, None) => true,
                }
            };
            let lists = match road {
                Road::Pair => WorkerLists::Pair(pair),
                Road::Encode { .. } => WorkerLists::Encode(three),
            };
            let mut request = PlaceRequest::of(MODEL, lists);
            if road == (Road::Encode { item: true }) {
                request.encode = Some(items);
            }
            if asked.refused.is_some() {
                request.admits = Some(&rule);
            }
            let placement = engine.place(&request);
            let placement = placement.map_err(|unplaced| format!("no pair: {unplaced:?}"))?;
            let named = |list: &[Arc<dyn Worker>], worker: &Arc<dyn Worker>| {
                let place = list.iter().position(|own| Arc::ptr_eq(own, worker));
                place.ok_or_else(|| "a worker of no place".to_string())
            };
            let decode = placement.decode.as_ref().ok_or("a pair with no decode")?;
            Ok([
                named(&prefills, &placement.worker)?,
                named(&decodes, decode)?,
            ])
        };
        (0..self.rounds)
            .map(|_| self.round.iter().map(&ask).collect())
            .collect()
    }

    fn differs(&self, here: &[Vec<[usize; 2]>]) -> Option<String> {
        let none = || [vec![0; self.workers[0]], vec![0; self.workers[1]]];
        let mut shares: Vec<[Vec<usize>; 2]> = self.round.iter().map(|_| none()).collect();
        for round in here {
            for (request, pair) in round.iter().enumerate() {
                for (side, &place) in pair.iter().enumerate() {
                    shares[request][side][place] += 1;
                }
            }
        }
        if shares != self.shares {
            let recorded = &self.shares;
            return Some(format!("recorded shares {recorded:?}, replayed {shares:?}"));
        }
        let sets = (1..1_usize << self.round.len()).flat_map(|set| [(set, 0), (set, 1)]);
        sets.into_iter().find_map(|(set, side)| {
            let recorded = turns_of(&self.first, set, side);
            let once = rotation(&recorded)?;
            let turns = turns_of(here, set, side);
            let from = |start: usize| {
                let there = once.iter().cycle().skip(start);
                turns.iter().zip(there).all(|(a, b)| a == b)
            };
            let shown = &turns[..turns.len().min(2 * once.len())];
            let pool = ["prefills", "decodes"][side];
            (!(0..once.len()).any(from)).then(|| {
                format!("the requests {set:#b} of a round go round the {pool} {once:?} as recorded, and begin {shown:?} here")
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
    let mut defects = Vec::new();
    for row in &sheet.rows {
        for (name, road) in ROADS {
            let why = match engine(road).and_then(|engine| row.placed(engine, road)) {
                Ok(here) => row.differs(&here),
                Err(why) => Some(format!("refused here: {why}")),
            };
            if let Some(why) = why {
                defects.push(format!("{source}: {}: {name}: {why}", row.name));
            }
        }
    }
    (sheet.rows.len(), defects)
}

pub const INLINE: &str = r#"{
  "recorded_from": "943e7a38df052f1df4334169003746235338cc14",
  "policy": "ruled-pair-turns",
  "rows": [
    {
      "name": "ruled-pairs-turn-among-the-prefills-their-rule-takes",
      "workers": [3, 3],
      "round": [{"refused": [[0], []]}],
      "rounds": 600,
      "first": [
        [[1, 0]], [[2, 1]], [[1, 2]], [[2, 0]], [[1, 1]], [[2, 2]],
        [[1, 0]], [[2, 1]], [[1, 2]], [[2, 0]], [[1, 1]], [[2, 2]]
      ],
      "shares": [
        [[0, 300, 300], [200, 200, 200]]
      ]
    },
    {
      "name": "ruled-pairs-turn-among-the-decodes-their-rule-takes",
      "workers": [3, 3],
      "round": [{"refused": [[], [0]]}],
      "rounds": 600,
      "first": [
        [[0, 1]], [[1, 2]], [[2, 1]], [[0, 2]], [[1, 1]], [[2, 2]],
        [[0, 1]], [[1, 2]], [[2, 1]], [[0, 2]], [[1, 1]], [[2, 2]]
      ],
      "shares": [
        [[200, 200, 200], [0, 300, 300]]
      ]
    },
    {
      "name": "a-rule-that-refuses-the-last-prefill-turns-the-first-two",
      "workers": [3, 3],
      "round": [{"refused": [[2], []]}],
      "rounds": 600,
      "first": [
        [[0, 0]], [[1, 1]], [[0, 2]], [[1, 0]], [[0, 1]], [[1, 2]],
        [[0, 0]], [[1, 1]], [[0, 2]], [[1, 0]], [[0, 1]], [[1, 2]]
      ],
      "shares": [
        [[300, 300, 0], [200, 200, 200]]
      ]
    },
    {
      "name": "a-rule-that-refuses-the-last-decode-turns-the-first-two",
      "workers": [3, 3],
      "round": [{"refused": [[], [2]]}],
      "rounds": 600,
      "first": [
        [[0, 0]], [[1, 1]], [[2, 0]], [[0, 1]], [[1, 0]], [[2, 1]],
        [[0, 0]], [[1, 1]], [[2, 0]], [[0, 1]], [[1, 0]], [[2, 1]]
      ],
      "shares": [
        [[200, 200, 200], [300, 300, 0]]
      ]
    },
    {
      "name": "a-plain-pair-and-one-ruled-on-its-prefills-keep-their-own-turns",
      "workers": [3, 3],
      "round": [{}, {"refused": [[0], []]}],
      "rounds": 600,
      "first": [
        [[0, 0], [2, 1]], [[1, 2], [1, 0]], [[2, 1], [2, 2]],
        [[0, 0], [1, 1]], [[1, 2], [2, 0]], [[2, 1], [1, 2]],
        [[0, 0], [2, 1]], [[1, 2], [1, 0]], [[2, 1], [2, 2]],
        [[0, 0], [1, 1]], [[1, 2], [2, 0]], [[2, 1], [1, 2]]
      ],
      "shares": [
        [[200, 200, 200], [200, 200, 200]],
        [[0, 300, 300], [200, 200, 200]]
      ]
    },
    {
      "name": "a-plain-pair-and-one-ruled-on-its-decodes-keep-their-own-turns",
      "workers": [3, 3],
      "round": [{}, {"refused": [[], [0]]}],
      "rounds": 600,
      "first": [
        [[0, 0], [1, 2]], [[2, 1], [0, 1]], [[1, 2], [2, 2]],
        [[0, 0], [1, 1]], [[2, 1], [0, 2]], [[1, 2], [2, 1]],
        [[0, 0], [1, 2]], [[2, 1], [0, 1]], [[1, 2], [2, 2]],
        [[0, 0], [1, 1]], [[2, 1], [0, 2]], [[1, 2], [2, 1]]
      ],
      "shares": [
        [[200, 200, 200], [200, 200, 200]],
        [[200, 200, 200], [0, 300, 300]]
      ]
    },
    {
      "name": "two-plain-pairs-and-one-ruled-on-its-prefills-keep-their-own-turns",
      "workers": [3, 4],
      "round": [{}, {}, {"refused": [[0], []]}],
      "rounds": 600,
      "first": [
        [[0, 0], [1, 1], [2, 2]], [[2, 3], [0, 0], [1, 1]],
        [[1, 2], [2, 3], [2, 0]], [[0, 1], [1, 2], [1, 3]],
        [[2, 0], [0, 1], [2, 2]], [[1, 3], [2, 0], [1, 1]],
        [[0, 2], [1, 3], [2, 0]], [[2, 1], [0, 2], [1, 3]],
        [[1, 0], [2, 1], [2, 2]], [[0, 3], [1, 0], [1, 1]],
        [[2, 2], [0, 3], [2, 0]], [[1, 1], [2, 2], [1, 3]]
      ],
      "shares": [
        [[200, 200, 200], [150, 150, 150, 150]],
        [[200, 200, 200], [150, 150, 150, 150]],
        [[0, 300, 300], [150, 150, 150, 150]]
      ]
    },
    {
      "name": "two-plain-pairs-and-one-ruled-on-its-decodes-keep-their-own-turns",
      "workers": [4, 3],
      "round": [{}, {}, {"refused": [[], [0]]}],
      "rounds": 600,
      "first": [
        [[0, 0], [1, 1], [2, 2]], [[3, 2], [0, 0], [1, 1]],
        [[2, 1], [3, 2], [0, 2]], [[1, 0], [2, 1], [3, 1]],
        [[0, 2], [1, 0], [2, 2]], [[3, 1], [0, 2], [1, 1]],
        [[2, 0], [3, 1], [0, 2]], [[1, 2], [2, 0], [3, 1]],
        [[0, 1], [1, 2], [2, 2]], [[3, 0], [0, 1], [1, 1]],
        [[2, 2], [3, 0], [0, 2]], [[1, 1], [2, 2], [3, 1]]
      ],
      "shares": [
        [[150, 150, 150, 150], [200, 200, 200]],
        [[150, 150, 150, 150], [200, 200, 200]],
        [[150, 150, 150, 150], [0, 300, 300]]
      ]
    },
    {
      "name": "a-rule-that-takes-every-worker-takes-each-pools-turn",
      "workers": [3, 3],
      "round": [{}, {"refused": [[], []]}],
      "rounds": 600,
      "first": [
        [[0, 0], [1, 1]], [[2, 2], [0, 0]], [[1, 1], [2, 2]],
        [[0, 0], [1, 1]], [[2, 2], [0, 0]], [[1, 1], [2, 2]],
        [[0, 0], [1, 1]], [[2, 2], [0, 0]], [[1, 1], [2, 2]],
        [[0, 0], [1, 1]], [[2, 2], [0, 0]], [[1, 1], [2, 2]]
      ],
      "shares": [
        [[200, 200, 200], [200, 200, 200]],
        [[200, 200, 200], [200, 200, 200]]
      ]
    },
    {
      "name": "a-rule-that-narrows-both-pools-turns-a-rotation-of-each",
      "workers": [3, 3],
      "round": [{}, {"refused": [[0], [2]]}],
      "rounds": 600,
      "first": [
        [[0, 0], [2, 1]], [[1, 1], [1, 0]], [[2, 2], [2, 1]],
        [[0, 0], [1, 0]], [[1, 1], [2, 1]], [[2, 2], [1, 0]],
        [[0, 0], [2, 1]], [[1, 1], [1, 0]], [[2, 2], [2, 1]],
        [[0, 0], [1, 0]], [[1, 1], [2, 1]], [[2, 2], [1, 0]]
      ],
      "shares": [
        [[200, 200, 200], [200, 200, 200]],
        [[0, 300, 300], [300, 300, 0]]
      ]
    },
    {
      "name": "two-rules-turn-two-rotations-of-the-prefills",
      "workers": [3, 3],
      "round": [{"refused": [[0], []]}, {"refused": [[2], []]}],
      "rounds": 600,
      "first": [
        [[1, 0], [1, 1]], [[2, 2], [0, 0]], [[1, 1], [1, 2]],
        [[2, 0], [0, 1]], [[1, 2], [1, 0]], [[2, 1], [0, 2]],
        [[1, 0], [1, 1]], [[2, 2], [0, 0]], [[1, 1], [1, 2]],
        [[2, 0], [0, 1]], [[1, 2], [1, 0]], [[2, 1], [0, 2]]
      ],
      "shares": [
        [[0, 300, 300], [200, 200, 200]],
        [[300, 300, 0], [200, 200, 200]]
      ]
    },
    {
      "name": "a-rule-that-takes-one-worker-of-each-pool-leaves-the-plain-pairs-their-turns",
      "workers": [3, 3],
      "round": [{}, {"refused": [[0, 1], [0, 1]]}],
      "rounds": 600,
      "first": [
        [[0, 0], [2, 2]], [[1, 1], [2, 2]], [[2, 2], [2, 2]],
        [[0, 0], [2, 2]], [[1, 1], [2, 2]], [[2, 2], [2, 2]],
        [[0, 0], [2, 2]], [[1, 1], [2, 2]], [[2, 2], [2, 2]],
        [[0, 0], [2, 2]], [[1, 1], [2, 2]], [[2, 2], [2, 2]]
      ],
      "shares": [
        [[200, 200, 200], [200, 200, 200]],
        [[0, 0, 600], [0, 0, 600]]
      ]
    },
    {
      "name": "a-rule-that-refuses-two-of-five-decodes-turns-the-three-it-takes",
      "workers": [3, 5],
      "round": [{}, {"refused": [[], [1, 3]]}],
      "rounds": 600,
      "first": [
        [[0, 0], [1, 2]], [[2, 1], [0, 4]], [[1, 2], [2, 0]],
        [[0, 3], [1, 2]], [[2, 4], [0, 4]], [[1, 0], [2, 0]],
        [[0, 1], [1, 2]], [[2, 2], [0, 4]], [[1, 3], [2, 0]],
        [[0, 4], [1, 2]], [[2, 0], [0, 4]], [[1, 1], [2, 0]]
      ],
      "shares": [
        [[200, 200, 200], [120, 120, 120, 120, 120]],
        [[200, 200, 200], [200, 0, 200, 0, 200]]
      ]
    },
    {
      "name": "a-prefill-the-rule-takes-that-is-not-ready-leaves-the-others-their-order",
      "workers": [4, 3],
      "down": [[1], []],
      "round": [{}, {"refused": [[0], []]}],
      "rounds": 600,
      "first": [
        [[0, 0], [3, 1]], [[2, 2], [2, 0]], [[3, 1], [3, 2]],
        [[0, 0], [2, 1]], [[2, 2], [3, 0]], [[3, 1], [2, 2]],
        [[0, 0], [3, 1]], [[2, 2], [2, 0]], [[3, 1], [3, 2]],
        [[0, 0], [2, 1]], [[2, 2], [3, 0]], [[3, 1], [2, 2]]
      ],
      "shares": [
        [[200, 0, 200, 200], [200, 200, 200]],
        [[0, 0, 300, 300], [200, 200, 200]]
      ]
    },
    {
      "name": "a-decode-the-rule-takes-that-is-not-ready-leaves-the-others-their-order",
      "workers": [3, 4],
      "down": [[], [1]],
      "round": [{}, {"refused": [[], [0]]}],
      "rounds": 600,
      "first": [
        [[0, 0], [1, 3]], [[2, 2], [0, 2]], [[1, 3], [2, 3]],
        [[0, 0], [1, 2]], [[2, 2], [0, 3]], [[1, 3], [2, 2]],
        [[0, 0], [1, 3]], [[2, 2], [0, 2]], [[1, 3], [2, 3]],
        [[0, 0], [1, 2]], [[2, 2], [0, 3]], [[1, 3], [2, 2]]
      ],
      "shares": [
        [[200, 200, 200], [200, 0, 200, 200]],
        [[200, 200, 200], [0, 0, 300, 300]]
      ]
    }
  ]
}"#;
