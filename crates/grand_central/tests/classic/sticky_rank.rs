//! Sticky routing on one grouped worker. For hash placement the gateway uses the worker's
//! engine count or, if absent, the connection's pinnable rank count. Replay chooses the
//! key's owner on the `consistent_hashing` ring of listed ranks or draws a rank without a key.
//!
//! The hashes can differ, so compare rank presence per request and consistency per key.
//! Rank numbers and collisions between keys may differ. Pairs must match counts and
//! spreads must match shares. `APART` lists the exceptions.

use std::{sync::Arc, time::Instant};

use serde::Deserialize;
use smg_grand_central::{
    document::{AppliedSpec, PolicySpec},
    engine::{
        Decides, Decision, Identity, InProcess, LendsLists, LentList, ListCell, Request,
        RequestFacts, RequestMaker, WorkerLists,
    },
    store::GatewayId,
};
use smg_worker::{
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    model_card::ModelCard,
    worker::{HealthCheckConfig, WorkerStatus},
};

use crate::{same_shares, shares};

pub const POLICY: &str = "sticky_rank";

const MODEL: &str = "m";

const ENGINE: &str = "ipc:///tmp/w0.ipc";

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Step {
    Pick { key: Option<String> },
}

#[derive(Clone, Copy, Debug, Deserialize)]
struct Keys {
    count: u32,
    pairs: bool,
}

#[derive(Debug, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Outcome {
    /// A missing rank means the gateway left the request unpinned.
    Sequence(Vec<Option<u16>>),
    /// Pairs count keys that kept one rank across two requests, then those that split.
    /// Spreads list per-rank counts largest first.
    Counts { draws: u32, counts: Vec<u32> },
}

#[derive(Debug, Deserialize)]
struct Row {
    name: String,
    /// Engine count reported by the worker.
    ranks: Option<u16>,
    /// Number of ranks the connection can pin.
    pinnable: Option<u16>,
    #[serde(default)]
    steps: Vec<Step>,
    keys: Option<Keys>,
    outcome: Outcome,
}

impl Row {
    /// Each known count limits the ranks the host can pin. If neither is known, list one row.
    fn listed(&self) -> u16 {
        match (self.ranks, self.pinnable) {
            (Some(ranks), Some(pinnable)) => ranks.min(pinnable),
            (Some(ranks), None) => ranks,
            (None, Some(pinnable)) => pinnable,
            (None, None) => 1,
        }
    }
}

#[derive(Debug, Deserialize)]
struct Sheet {
    rows: Vec<Row>,
}

struct Bed {
    engine: InProcess,
    list: Arc<[Arc<dyn Worker>]>,
    cell: ListCell,
    now: Instant,
    seed: u64,
}

struct Asked<'a> {
    request: Request<'a>,
    lent: LentList<'a>,
}

impl RequestMaker for Asked<'_> {
    fn model(&self) -> &str {
        self.request.facts.model
    }

    fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
        self.request
    }
}

impl LendsLists for Asked<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        WorkerLists::Single(self.lent)
    }
}

impl Bed {
    fn new(ranks: u16) -> Result<Self, String> {
        let mut document =
            PolicySpec::preset("consistent_hashing").map_err(|err| err.to_string())?;
        document.generation = 1;
        let applied = AppliedSpec::validate(&document).map_err(|err| err.to_string())?;
        // All ranks share one engine address. A single rank registers no rank number.
        let object = |rank: u16| {
            let mut built = <BasicWorkerBuilder>::new(ENGINE)
                .model(ModelCard::new(MODEL))
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..HealthCheckConfig::default()
                });
            if ranks > 1 {
                built = built.dp_config(usize::from(rank), usize::from(ranks));
            }
            let object = built.build();
            object.set_status(WorkerStatus::Ready);
            Arc::new(object) as Arc<dyn Worker>
        };
        Ok(Self {
            engine: InProcess::new(applied),
            list: (0..ranks).map(object).collect(),
            cell: ListCell::default(),
            now: Instant::now(),
            seed: 0,
        })
    }

    fn pick(&mut self, key: Option<&str>) -> Result<u16, String> {
        self.seed += 1;
        let asked = Asked {
            request: Request::of(b"request", {
                let mut facts = RequestFacts::default();
                facts.model = MODEL;
                facts.session_key = key.map_or(Identity::NONE, Identity::plain);
                facts.seed = self.seed;
                facts
            }),
            lent: LentList::of(&self.list, &self.cell),
        };
        let decided = self.engine.decide_under(GatewayId::LOCAL, &asked, self.now);
        let decided = decided.map_err(|refused| format!("no decision: {refused:?}"))?;
        let (decided, _) = decided.whole().ok_or("a place alone")?;
        match decided.decision {
            Decision::Pick(pick) => {
                let target = pick.targets.first().ok_or("a pick that names no worker")?;
                Ok(target.dp_rank)
            }
            Decision::Shed(shed) => Err(format!("shed under {}", shed.emptied_by)),
            Decision::Queue(_) => Err("a queue ticket".to_string()),
        }
    }
}

/// An exception must still give every request a listed rank and each key a single rank.
/// If the recorded outcome matches, the entry is stale and must fail.
struct Apart {
    row: &'static str,
    rule: &'static str,
}

/// The gateway leaves the engine choice to the connection if the key is absent, the
/// count after fallback is one or unknown, or the connection cannot pin the hashed rank.
const APART: &[Apart] = &[
    Apart {
        row: "a-request-with-no-key-takes-no-rank",
        rule: "a request with no key is the picker's draw among the worker's ranks",
    },
    Apart {
        row: "a-worker-of-one-engine-takes-no-rank",
        rule: "a worker of one row answers with its row",
    },
    Apart {
        row: "a-worker-that-names-no-count-takes-no-rank-where-its-connection-says-none",
        rule: "a worker of one row answers with its row",
    },
    Apart {
        row: "a-key-whose-rank-the-connection-places-no-pin-on-takes-none",
        rule: "a key's owner is one of the ranks the host lists, so every key is placed",
    },
];

fn replay(row: &Row) -> Result<Outcome, String> {
    let mut bed = Bed::new(row.listed())?;
    let Some(keys) = row.keys else {
        let picks: Result<Vec<_>, String> = row
            .steps
            .iter()
            .map(|Step::Pick { key }| bed.pick(key.as_deref()).map(Some))
            .collect();
        return picks.map(Outcome::Sequence);
    };
    let mut rank = |i: u32| bed.pick(Some(&format!("key-{i}")));
    let counts = if keys.pairs {
        let mut together = 0;
        for i in 0..keys.count {
            let first = rank(i)?;
            together += u32::from(rank(i)? == first);
        }
        vec![together, keys.count - together]
    } else {
        let mut counts = vec![0u32; usize::from(row.listed())];
        for i in 0..keys.count {
            let rank = rank(i)?;
            counts[usize::from(rank)] += 1;
        }
        counts.sort_unstable_by(|a, b| b.cmp(a));
        counts
    };
    Ok(Outcome::Counts {
        draws: keys.count,
        counts,
    })
}

fn same_ranks(row: &Row, recorded: &[Option<u16>], here: &[Option<u16>]) -> bool {
    recorded.len() == here.len()
        && recorded
            .iter()
            .zip(here)
            .all(|(there, here)| there.is_some() == here.is_some())
        && one_rank_a_key(row, here)
}

fn one_rank_a_key(row: &Row, picks: &[Option<u16>]) -> bool {
    let asked = || row.steps.iter().zip(picks);
    asked().enumerate().all(|(at, (Step::Pick { key }, pick))| {
        key.is_none()
            || asked()
                .take(at)
                .all(|(Step::Pick { key: earlier }, took)| earlier != key || took == pick)
    })
}

fn same_outcome(row: &Row, here: &Outcome) -> bool {
    match (&row.outcome, here) {
        (Outcome::Sequence(recorded), Outcome::Sequence(here)) => same_ranks(row, recorded, here),
        (
            Outcome::Counts {
                draws,
                counts: recorded,
            },
            Outcome::Counts { counts, .. },
        ) => {
            if row.keys.is_some_and(|keys| keys.pairs) {
                recorded == counts
            } else {
                same_shares(&shares(counts, *draws), &shares(recorded, *draws), *draws)
            }
        }
        _ => false,
    }
}

fn held(row: &Row, here: &Outcome) -> Option<String> {
    let same = same_outcome(row, here);
    let Some(apart) = APART.iter().find(|apart| apart.row == row.name) else {
        return (!same).then(|| format!("recorded {:?}, replayed {here:?}", row.outcome));
    };
    if same {
        return Some(format!(
            "it replays as recorded now ({}): take the row out of APART",
            apart.rule
        ));
    }
    let Outcome::Sequence(picks) = here else {
        return Some("a row decided apart is a row of steps".to_string());
    };
    let ranked = picks
        .iter()
        .all(|pick| pick.is_some_and(|rank| rank < row.listed()));
    let keyed = one_rank_a_key(row, picks);
    (!(ranked && keyed)).then(|| {
        format!(
            "recorded {:?}, apart by its entry ({}), replayed {here:?}",
            row.outcome, apart.rule
        )
    })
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
            let why = match replay(row) {
                Ok(here) => held(row, &here),
                Err(why) => Some(format!("refused here: {why}")),
            };
            why.map(|why| format!("{source}: {}: {why}", row.name))
        })
        .collect();
    (sheet.rows.len(), defects)
}

/// Keep exceptions inline so runs without a sheet still exercise their rules.
#[test]
fn every_sticky_rank_row_decided_apart_is_an_inline_row() {
    let sheet: Sheet = serde_json::from_str(INLINE).expect("the inline rows");
    for apart in APART {
        assert!(
            sheet.rows.iter().any(|row| row.name == apart.row),
            "{} is decided apart and is no inline row",
            apart.row
        );
    }
}

pub const INLINE: &str = r#"{
  "recorded_from": "615542c4c69bb28fb3cb3e9e4ee29a8e2be0a7bc",
  "policy": "sticky_rank",
  "rows": [
    {
      "name": "a-key-takes-one-rank-on-every-request",
      "ranks": 8,
      "pinnable": null,
      "steps": [
        {"pick": {"key": "conv-0"}},
        {"pick": {"key": "conv-1"}},
        {"pick": {"key": "conv-2"}},
        {"pick": {"key": "conv-0"}},
        {"pick": {"key": "conv-1"}},
        {"pick": {"key": "conv-2"}}
      ],
      "outcome": {"sequence": [4, 5, 7, 4, 5, 7]}
    },
    {
      "name": "a-request-with-no-key-takes-no-rank",
      "ranks": 8,
      "pinnable": null,
      "steps": [
        {"pick": {"key": null}},
        {"pick": {"key": "conv-0"}},
        {"pick": {"key": null}}
      ],
      "outcome": {"sequence": [null, 4, null]}
    },
    {
      "name": "a-worker-of-one-engine-takes-no-rank",
      "ranks": 1,
      "pinnable": null,
      "steps": [
        {"pick": {"key": "conv-0"}},
        {"pick": {"key": "conv-1"}}
      ],
      "outcome": {"sequence": [null, null]}
    },
    {
      "name": "a-worker-that-names-no-count-takes-no-rank-where-its-connection-says-none",
      "ranks": null,
      "pinnable": null,
      "steps": [
        {"pick": {"key": "conv-0"}},
        {"pick": {"key": "conv-1"}}
      ],
      "outcome": {"sequence": [null, null]}
    },
    {
      "name": "the-connection-s-ranks-stand-where-the-worker-names-no-count",
      "ranks": null,
      "pinnable": 4,
      "steps": [
        {"pick": {"key": "conv-0"}},
        {"pick": {"key": "conv-2"}},
        {"pick": {"key": "conv-0"}},
        {"pick": {"key": "conv-2"}}
      ],
      "outcome": {"sequence": [0, 3, 0, 3]}
    },
    {
      "name": "a-key-whose-rank-the-connection-places-no-pin-on-takes-none",
      "ranks": 8,
      "pinnable": 4,
      "steps": [
        {"pick": {"key": "conv-0"}},
        {"pick": {"key": "conv-1"}},
        {"pick": {"key": "conv-2"}},
        {"pick": {"key": "conv-3"}},
        {"pick": {"key": "conv-4"}},
        {"pick": {"key": "conv-5"}},
        {"pick": {"key": "conv-6"}},
        {"pick": {"key": "conv-7"}}
      ],
      "outcome": {"sequence": [null, null, null, null, null, 0, 3, 3]}
    },
    {
      "name": "every-key-keeps-one-rank",
      "ranks": 8,
      "pinnable": null,
      "keys": {"count": 512, "pairs": true},
      "outcome": {"counts": {"draws": 512, "counts": [512, 0]}}
    },
    {
      "name": "the-keys-spread-over-the-ranks",
      "ranks": 8,
      "pinnable": null,
      "keys": {"count": 4096, "pairs": false},
      "outcome": {"counts": {"draws": 4096, "counts": [545, 537, 536, 532, 513, 497, 487, 449]}}
    }
  ]
}"#;
