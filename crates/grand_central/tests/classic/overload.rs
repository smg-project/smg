use std::time::Instant;

use serde::Deserialize;
use smg_grand_central::store::Overload;
use smg_worker::{
    common_proto::EngineLoad,
    health::overload::OverloadThresholds,
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    worker::{SchedulerLoadSnapshot, WorkerLoadResponse},
};

use super::load_bed::{paused, Bed, Laid, ENGINE, STEP};

pub const POLICY: &str = "overload";

/// Each threshold vetoes at or above its value: queued requests are summed over a worker's ranks,
/// KV usage is the mean over them.
#[derive(Clone, Copy, Debug, Deserialize)]
struct Thresholds {
    waiting_requests: Option<u32>,
    token_usage: Option<f64>,
}

#[derive(Clone, Copy, Debug, Deserialize)]
struct Figures {
    waiting: u32,
    usage: f64,
    #[serde(default)]
    active: Option<f64>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Step {
    /// One slot per rank. The recorded all-null vector means zero ranks.
    /// An empty vector models a managed engine still awaiting its first row.
    Poll(Vec<Option<Figures>>),
    /// A poll that brought no report.
    NoReport,
    /// A load record the rank pushed on its event stream.
    Record { rank: u16, figures: Figures },
    /// The worker leaves the ready set and its loads are dropped.
    Evict,
}

#[derive(Debug, Deserialize)]
struct Outcome {
    verdicts: Vec<bool>,
}

#[derive(Debug, Deserialize)]
struct Row {
    name: String,
    gateway: Thresholds,
    /// A value the worker names stands over the gateway's.
    worker: Thresholds,
    ranks: u16,
    steps: Vec<Step>,
    outcome: Outcome,
}

#[derive(Debug, Deserialize)]
struct Sheet {
    rows: Vec<Row>,
}

fn answer(ranks: u16, figures: &[Option<Figures>]) -> WorkerLoadResponse {
    let loads: Vec<SchedulerLoadSnapshot> = figures
        .iter()
        .enumerate()
        .filter_map(|(at, figures)| {
            figures.map(|figures| SchedulerLoadSnapshot {
                dp_rank: i32::try_from(at).expect("a rank fits the report's field"),
                num_waiting_reqs: i32::try_from(figures.waiting)
                    .expect("a recorded count fits the report's field"),
                token_usage: figures.usage,
                active_token_usage: figures.active,
                ..SchedulerLoadSnapshot::default()
            })
        })
        .collect();
    WorkerLoadResponse {
        dp_rank_count: if !figures.is_empty() && loads.is_empty() {
            0
        } else {
            i32::from(ranks)
        },
        loads,
        ..WorkerLoadResponse::default()
    }
}

fn own(thresholds: Thresholds) -> Result<Overload, String> {
    let kv_usage_permille = match thresholds.token_usage {
        None => None,
        Some(usage) => {
            let permille = (usage * 1_000.0).round();
            let stated = (0.0..=f64::from(u16::MAX)).contains(&permille)
                && (permille / 1_000.0 - usage).abs() < f64::EPSILON;
            if !stated {
                return Err(format!("a usage of {usage} is no whole permille"));
            }
            Some(permille as u16)
        }
    };
    Ok(Overload {
        kv_usage_permille,
        waiting_requests: thresholds.waiting_requests,
    })
}

fn bed(row: &Row, laid: Laid) -> Result<Bed, String> {
    let gateway = OverloadThresholds {
        waiting_requests: row.gateway.waiting_requests.map(|waiting| waiting as usize),
        token_usage: row.gateway.token_usage,
    };
    Bed::new(row.ranks, laid, gateway, own(row.worker)?)
}

fn replay(row: &Row, laid: Laid) -> Result<Vec<Vec<bool>>, String> {
    paused(async {
        let bed = bed(row, laid)?;
        bed.start().await;
        let start = Instant::now();
        let mut verdicts = Vec::with_capacity(row.steps.len());
        for (at, step) in row.steps.iter().enumerate() {
            let now = start + STEP * (at as u32 + 1);
            match step {
                Step::Poll(figures) => bed.poll(Some(answer(row.ranks, figures)), now).await,
                Step::NoReport => bed.poll(None, now).await,
                Step::Record { rank, figures } => {
                    let pusher = bed.pusher(*rank).ok_or("a record of no rank's object")?;
                    let record = EngineLoad {
                        waiting_requests: figures.waiting,
                        token_usage: figures.usage,
                        active_token_usage: figures.active,
                        ..EngineLoad::default()
                    };
                    bed.monitor()
                        .apply_pushed_load(pusher, i32::from(*rank), &record, now);
                }
                Step::Evict => bed.evict().await?,
            }
            verdicts.push(bed.verdicts());
        }
        Ok(verdicts)
    })
}

struct Apart {
    row: &'static str,
    verdicts: &'static [&'static [bool]],
}

const RANK_RULE: &str = "a rank's object is judged by its own rank's figures, not by the queue \
                         summed and the usage averaged over the engine's ranks";

const APART: &[Apart] = &[
    Apart {
        row: "the-queue-vetoes-at-its-count-and-above-summed-over-two-ranks",
        verdicts: &[
            &[false, false],
            &[false, false],
            &[true, false],
            &[false, false],
        ],
    },
    Apart {
        row: "the-usage-vetoes-at-its-mean-and-above-over-two-ranks",
        verdicts: &[
            &[false, true],
            &[false, true],
            &[true, true],
            &[true, false],
            &[false, true],
        ],
    },
    Apart {
        row: "two-ranks-that-trade-their-usage-in-one-answer-move-no-verdict",
        verdicts: &[&[true, false], &[false, true], &[true, false]],
    },
    Apart {
        row: "an-answer-that-names-no-rank-reads-as-no-report",
        verdicts: &[&[true, false], &[false, false], &[true, false]],
    },
    Apart {
        row: "a-pushed-record-moves-the-verdict-by-its-own-rank",
        verdicts: &[
            &[false, false],
            &[false, false],
            &[false, false],
            &[true, false],
            &[false, false],
        ],
    },
    Apart {
        row: "a-record-after-a-poll-is-judged-beside-the-poll-s-figures-once-every-rank-has-pushed",
        verdicts: &[
            &[false, false],
            &[false, false],
            &[false, false],
            &[false, false],
            &[false, false],
        ],
    },
    Apart {
        row: "a-poll-after-a-record-is-judged-by-the-poll-s-own-figures",
        verdicts: &[&[true, false], &[false, false], &[false, false]],
    },
    Apart {
        row: "a-rank-an-answer-omits-leaves-the-sum-at-once",
        verdicts: &[
            &[false, true],
            &[false, false],
            &[false, false],
            &[false, false],
            &[false, false],
            &[false, false],
        ],
    },
    Apart {
        row: "a-rank-an-answer-omits-leaves-the-mean-at-once",
        verdicts: &[
            &[true, false],
            &[true, false],
            &[true, false],
            &[true, false],
            &[true, false],
            &[true, false],
        ],
    },
    Apart {
        row: "a-record-s-usage-is-judged-over-the-ranks-that-have-pushed",
        verdicts: &[
            &[false, false],
            &[true, false],
            &[true, false],
            &[true, false],
            &[true, false],
            &[true, false],
            &[true, true],
        ],
    },
    Apart {
        row: "an-answer-that-names-no-rank-takes-the-ranks-that-pushed-before-it-off-the-report",
        verdicts: &[
            &[false, false],
            &[false, false],
            &[false, false],
            &[false, false],
            &[false, false],
            &[false, false],
            &[false, false],
            &[false, false],
            &[false, false],
        ],
    },
];

fn held_whole(row: &Row, here: &[Vec<bool>]) -> Option<String> {
    let here: Vec<&[bool]> = here.iter().map(Vec::as_slice).collect();
    let recorded: Vec<[bool; 1]> = row.outcome.verdicts.iter().map(|&v| [v]).collect();
    let recorded: Vec<&[bool]> = recorded.iter().map(<[bool; 1]>::as_slice).collect();
    (here != recorded).then(|| {
        format!(
            "recorded {:?}, replayed {here:?} on the worker's one object",
            row.outcome.verdicts
        )
    })
}

fn held_ranks(row: &Row, here: &[Vec<bool>]) -> Option<String> {
    let recorded = &row.outcome.verdicts;
    let as_recorded = here.len() == recorded.len()
        && here
            .iter()
            .zip(recorded)
            .all(|(objects, verdict)| objects.iter().all(|object| object == verdict));
    match APART.iter().find(|apart| apart.row == row.name) {
        None => (!as_recorded)
            .then(|| format!("recorded {recorded:?}, replayed {here:?} on an object a rank")),
        Some(_) if as_recorded => Some(format!(
            "an object a rank replays as recorded now ({RANK_RULE}): take the row out of APART"
        )),
        Some(apart) => {
            let held: Vec<Vec<bool>> = apart.verdicts.iter().map(|step| step.to_vec()).collect();
            (here != held).then(|| {
                format!(
                    "recorded {recorded:?}, apart by its entry {:?}, replayed {here:?} on an \
                     object a rank",
                    apart.verdicts
                )
            })
        }
    }
}

fn defects_of(row: &Row) -> Vec<String> {
    let mut defects = Vec::new();
    match replay(row, Laid::Whole) {
        Ok(here) => defects.extend(held_whole(row, &here)),
        Err(why) => defects.push(format!("refused here: {why}")),
    }
    if row.ranks > 1 {
        match replay(row, Laid::Ranks) {
            Ok(here) => defects.extend(held_ranks(row, &here)),
            Err(why) => defects.push(format!("refused here on an object a rank: {why}")),
        }
    }
    defects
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
            defects_of(row)
                .into_iter()
                .map(move |why| format!("{source}: {}: {why}", row.name))
        })
        .collect();
    (sheet.rows.len(), defects)
}

#[test]
fn an_empty_managed_poll_gives_no_overload_reading() {
    let sheet: Sheet = serde_json::from_str(INLINE).expect("the inline rows");
    let mut row = sheet
        .rows
        .into_iter()
        .find(|row| row.name == "an-answer-that-names-no-rank-reads-as-no-report")
        .expect("the empty poll case");
    row.steps[1] = Step::Poll(vec![]);
    assert_eq!(answer(row.ranks, &[]).dp_rank_count, 2);
    assert_eq!(defects_of(&row), Vec::<String>::new());
}

#[test]
fn every_row_held_apart_is_an_inline_row_held_to_its_entry() {
    let sheet: Sheet = serde_json::from_str(INLINE).expect("the inline rows");
    assert_eq!(sheet.rows.len(), APART.len());
    for apart in APART {
        let row = sheet
            .rows
            .iter()
            .find(|row| row.name == apart.row)
            .unwrap_or_else(|| panic!("{} is no inline row", apart.row));
        assert!(row.ranks > 1, "{}: one rank is one object", apart.row);
        let whole = replay(row, Laid::Whole).expect("the worker as one object");
        assert_eq!(held_whole(row, &whole), None, "{}", apart.row);
        let ranks = replay(row, Laid::Ranks).expect("an object a rank");
        assert_eq!(held_ranks(row, &ranks), None, "{}", apart.row);
        let held: Vec<Vec<bool>> = apart.verdicts.iter().map(|step| step.to_vec()).collect();
        assert_eq!(ranks, held, "{}", apart.row);
    }
}

#[test]
fn an_entry_fails_on_the_recorded_verdicts_and_on_a_third_answer() {
    let sheet: Sheet = serde_json::from_str(INLINE).expect("the inline rows");
    for row in &sheet.rows {
        let width = usize::from(row.ranks);
        let recorded: Vec<Vec<bool>> = row
            .outcome
            .verdicts
            .iter()
            .map(|&verdict| vec![verdict; width])
            .collect();
        let outlived = held_ranks(row, &recorded).expect("an entry that outlived the rule");
        assert!(outlived.contains("take the row out of APART"), "{outlived}");
        let entry = APART
            .iter()
            .find(|apart| apart.row == row.name)
            .expect("the row's entry");
        let third: Vec<Vec<bool>> = entry
            .verdicts
            .iter()
            .skip(1)
            .map(|step| step.to_vec())
            .collect();
        let neither = held_ranks(row, &third).expect("a third answer");
        assert!(neither.contains("apart by its entry"), "{neither}");
    }
}

#[test]
fn a_row_no_entry_names_is_held_to_what_was_recorded_on_every_rank() {
    let mut sheet: serde_json::Value = serde_json::from_str(INLINE).expect("the inline rows");
    let row = &mut sheet["rows"][0];
    row["name"] = serde_json::Value::from("a-row-no-entry-names");
    let row: Row = serde_json::from_value(row.take()).expect("a row");
    let defects = defects_of(&row);
    assert!(
        matches!(defects.as_slice(), [one] if one.contains("on an object a rank")),
        "{defects:#?}"
    );
}

#[test]
fn the_sheet_replays_whole_and_eleven_of_its_rank_rows_stand_apart() {
    let sheet: Sheet =
        serde_json::from_str(include_str!("sheets/overload.json")).expect("the sheet");
    assert_eq!(sheet.rows.len(), 25);
    let mut several = 0;
    let mut as_recorded = 0;
    for row in &sheet.rows {
        let whole = replay(row, Laid::Whole).expect("the worker as one object");
        assert_eq!(held_whole(row, &whole), None, "{}", row.name);
        if row.ranks > 1 {
            several += 1;
            let ranks = replay(row, Laid::Ranks).expect("an object a rank");
            assert_eq!(held_ranks(row, &ranks), None, "{}", row.name);
            as_recorded += usize::from(APART.iter().all(|apart| apart.row != row.name));
        }
    }
    assert_eq!((several, APART.len(), as_recorded), (14, 11, 3));
    for apart in APART {
        let named = sheet.rows.iter().any(|row| row.name == apart.row);
        assert!(named, "{} is on no sheet", apart.row);
    }
}

#[test]
fn a_rank_object_states_what_a_rank_worker_of_the_builder_states() {
    let sheet: Sheet = serde_json::from_str(INLINE).expect("the inline rows");
    let row = sheet.rows.first().expect("an inline row");
    let width = usize::from(row.ranks);
    let ranks = bed(row, Laid::Ranks).expect("the rank objects");
    assert_eq!(ranks.workers().len(), width);
    for (rank, object) in ranks.workers().iter().enumerate() {
        let built = <BasicWorkerBuilder>::new(ENGINE)
            .dp_config(rank, width)
            .build();
        assert_eq!(object.url(), built.url());
        assert_eq!(object.base_url(), built.base_url());
        assert_eq!(object.dp_rank(), built.dp_rank());
        assert_eq!(object.dp_size(), built.dp_size());
        assert_eq!(object.is_dp_aware(), built.is_dp_aware());
    }
    let whole = bed(row, Laid::Whole).expect("the one object");
    let [object] = whole.workers() else {
        panic!("{} objects of a worker laid whole", whole.workers().len());
    };
    assert_eq!(
        (object.url(), object.dp_rank(), object.dp_size()),
        (ENGINE, None, Some(width))
    );
}

#[test]
fn a_usage_of_no_whole_permille_is_refused() {
    let both = |token_usage| Thresholds {
        waiting_requests: Some(2),
        token_usage,
    };
    assert_eq!(
        own(both(Some(0.5))).map(|own| (own.kv_usage_permille, own.waiting_requests)),
        Ok((Some(500), Some(2)))
    );
    assert_eq!(own(both(None)).map(|own| own.kv_usage_permille), Ok(None));
    assert!(own(both(Some(0.5005))).is_err());
}

#[test]
fn a_record_of_a_rank_the_worker_lacks_is_refused_on_an_object_a_rank() {
    let mut sheet: serde_json::Value = serde_json::from_str(INLINE).expect("the inline rows");
    let pushes = |row: &serde_json::Value| {
        let steps = row["steps"].as_array();
        steps.is_some_and(|steps| steps.iter().any(|step| step.get("record").is_some()))
    };
    let rows = sheet["rows"].as_array_mut().expect("the rows");
    let row = rows
        .iter_mut()
        .find(|row| pushes(row))
        .expect("a row that pushes");
    let width = row["ranks"].clone();
    for step in row["steps"].as_array_mut().expect("its steps") {
        if let Some(record) = step.get_mut("record") {
            record["rank"] = width.clone();
        }
    }
    let row: Row = serde_json::from_value(row.take()).expect("a row");
    assert_eq!(
        replay(&row, Laid::Ranks),
        Err("a record of no rank's object".to_string())
    );
    assert!(replay(&row, Laid::Whole).is_ok());
}

pub const INLINE: &str = r#"{
  "recorded_from": "436f0c8c5725b0a408b990003d76eaddc72c4be4",
  "policy": "overload",
  "rows": [
    {
      "name": "the-queue-vetoes-at-its-count-and-above-summed-over-two-ranks",
      "gateway": {"waiting_requests": 8, "token_usage": 0.8},
      "worker": {"waiting_requests": null, "token_usage": null},
      "ranks": 2,
      "steps": [
        {"poll": [{"waiting": 3, "usage": 0.125}, {"waiting": 4, "usage": 0.125}]},
        {"poll": [{"waiting": 4, "usage": 0.125}, {"waiting": 4, "usage": 0.125}]},
        {"poll": [{"waiting": 9, "usage": 0.125}, {"waiting": 0, "usage": 0.125}]},
        {"poll": [{"waiting": 0, "usage": 0.125}, {"waiting": 7, "usage": 0.125}]}
      ],
      "outcome": {"verdicts": [false, true, true, false]}
    },
    {
      "name": "the-usage-vetoes-at-its-mean-and-above-over-two-ranks",
      "gateway": {"waiting_requests": 8, "token_usage": 0.5},
      "worker": {"waiting_requests": null, "token_usage": null},
      "ranks": 2,
      "steps": [
        {"poll": [{"waiting": 0, "usage": 0.25}, {"waiting": 0, "usage": 0.5}]},
        {"poll": [{"waiting": 0, "usage": 0.25}, {"waiting": 0, "usage": 0.75}]},
        {"poll": [{"waiting": 0, "usage": 0.5}, {"waiting": 0, "usage": 0.5}]},
        {"poll": [{"waiting": 0, "usage": 1.0}, {"waiting": 0, "usage": 0.0}]},
        {"poll": [{"waiting": 0, "usage": 0.375}, {"waiting": 0, "usage": 0.5}]}
      ],
      "outcome": {"verdicts": [false, true, true, true, false]}
    },
    {
      "name": "two-ranks-that-trade-their-usage-in-one-answer-move-no-verdict",
      "gateway": {"waiting_requests": 8, "token_usage": 0.5},
      "worker": {"waiting_requests": null, "token_usage": null},
      "ranks": 2,
      "steps": [
        {"poll": [{"waiting": 0, "usage": 0.75}, {"waiting": 0, "usage": 0.125}]},
        {"poll": [{"waiting": 0, "usage": 0.125}, {"waiting": 0, "usage": 0.75}]},
        {"poll": [{"waiting": 0, "usage": 0.75}, {"waiting": 0, "usage": 0.125}]}
      ],
      "outcome": {"verdicts": [false, false, false]}
    },
    {
      "name": "an-answer-that-names-no-rank-reads-as-no-report",
      "gateway": {"waiting_requests": 8, "token_usage": 0.8},
      "worker": {"waiting_requests": null, "token_usage": null},
      "ranks": 2,
      "steps": [
        {"poll": [{"waiting": 9, "usage": 0.125}, {"waiting": 0, "usage": 0.125}]},
        {"poll": [null, null]},
        {"poll": [{"waiting": 9, "usage": 0.125}, {"waiting": 0, "usage": 0.125}]}
      ],
      "outcome": {"verdicts": [true, false, true]}
    },
    {
      "name": "a-pushed-record-moves-the-verdict-by-its-own-rank",
      "gateway": {"waiting_requests": 8, "token_usage": 0.8},
      "worker": {"waiting_requests": null, "token_usage": null},
      "ranks": 2,
      "steps": [
        {"record": {"rank": 0, "figures": {"waiting": 5, "usage": 0.125}}},
        {"record": {"rank": 1, "figures": {"waiting": 5, "usage": 0.125}}},
        {"record": {"rank": 1, "figures": {"waiting": 0, "usage": 0.125}}},
        {"record": {"rank": 0, "figures": {"waiting": 8, "usage": 0.125}}},
        {"record": {"rank": 0, "figures": {"waiting": 0, "usage": 0.125}}}
      ],
      "outcome": {"verdicts": [false, true, false, true, false]}
    },
    {
      "name": "a-record-after-a-poll-is-judged-beside-the-poll-s-figures-once-every-rank-has-pushed",
      "gateway": {"waiting_requests": 8, "token_usage": 0.8},
      "worker": {"waiting_requests": null, "token_usage": null},
      "ranks": 2,
      "steps": [
        {"record": {"rank": 0, "figures": {"waiting": 1, "usage": 0.125}}},
        {"record": {"rank": 1, "figures": {"waiting": 1, "usage": 0.125}}},
        {"poll": [{"waiting": 4, "usage": 0.125}, {"waiting": 3, "usage": 0.125}]},
        {"record": {"rank": 0, "figures": {"waiting": 5, "usage": 0.125}}},
        {"record": {"rank": 1, "figures": {"waiting": 0, "usage": 0.125}}}
      ],
      "outcome": {"verdicts": [false, false, false, true, false]}
    },
    {
      "name": "a-poll-after-a-record-is-judged-by-the-poll-s-own-figures",
      "gateway": {"waiting_requests": 8, "token_usage": 0.8},
      "worker": {"waiting_requests": null, "token_usage": null},
      "ranks": 2,
      "steps": [
        {"record": {"rank": 0, "figures": {"waiting": 9, "usage": 0.125}}},
        {"poll": [{"waiting": 1, "usage": 0.125}, {"waiting": 1, "usage": 0.125}]},
        {"poll": [{"waiting": 4, "usage": 0.125}, {"waiting": 4, "usage": 0.125}]}
      ],
      "outcome": {"verdicts": [true, false, true]}
    },
    {
      "name": "a-rank-an-answer-omits-leaves-the-sum-at-once",
      "gateway": {"waiting_requests": 8, "token_usage": 0.8},
      "worker": {"waiting_requests": null, "token_usage": null},
      "ranks": 2,
      "steps": [
        {"poll": [{"waiting": 1, "usage": 0.125}, {"waiting": 9, "usage": 0.125}]},
        {"poll": [{"waiting": 1, "usage": 0.125}, null]},
        {"poll": [{"waiting": 1, "usage": 0.125}, null]},
        {"poll": [{"waiting": 1, "usage": 0.125}, null]},
        {"poll": [{"waiting": 1, "usage": 0.125}, null]},
        {"poll": [{"waiting": 1, "usage": 0.125}, null]}
      ],
      "outcome": {"verdicts": [true, false, false, false, false, false]}
    },
    {
      "name": "a-rank-an-answer-omits-leaves-the-mean-at-once",
      "gateway": {"waiting_requests": 8, "token_usage": 0.5},
      "worker": {"waiting_requests": null, "token_usage": null},
      "ranks": 2,
      "steps": [
        {"poll": [{"waiting": 0, "usage": 0.75}, {"waiting": 0, "usage": 0.125}]},
        {"poll": [{"waiting": 0, "usage": 0.75}, null]},
        {"poll": [{"waiting": 0, "usage": 0.75}, null]},
        {"poll": [{"waiting": 0, "usage": 0.75}, null]},
        {"poll": [{"waiting": 0, "usage": 0.75}, null]},
        {"poll": [{"waiting": 0, "usage": 0.75}, null]}
      ],
      "outcome": {"verdicts": [false, true, true, true, true, true]}
    },
    {
      "name": "a-record-s-usage-is-judged-over-the-ranks-that-have-pushed",
      "gateway": {"waiting_requests": 8, "token_usage": 0.5},
      "worker": {"waiting_requests": null, "token_usage": null},
      "ranks": 2,
      "steps": [
        {"poll": [{"waiting": 0, "usage": 0.125}, {"waiting": 0, "usage": 0.125}]},
        {"record": {"rank": 0, "figures": {"waiting": 0, "usage": 0.75}}},
        {"record": {"rank": 0, "figures": {"waiting": 0, "usage": 0.75}}},
        {"record": {"rank": 0, "figures": {"waiting": 0, "usage": 0.75}}},
        {"record": {"rank": 0, "figures": {"waiting": 0, "usage": 0.75}}},
        {"record": {"rank": 0, "figures": {"waiting": 0, "usage": 0.75}}},
        {"record": {"rank": 1, "figures": {"waiting": 0, "usage": 0.75}}}
      ],
      "outcome": {"verdicts": [false, true, true, true, true, true, true]}
    },
    {
      "name": "an-answer-that-names-no-rank-takes-the-ranks-that-pushed-before-it-off-the-report",
      "gateway": {"waiting_requests": 8, "token_usage": 0.8},
      "worker": {"waiting_requests": null, "token_usage": null},
      "ranks": 2,
      "steps": [
        {"record": {"rank": 0, "figures": {"waiting": 5, "usage": 0.125}}},
        {"record": {"rank": 1, "figures": {"waiting": 5, "usage": 0.125}}},
        {"poll": [null, null]},
        {"record": {"rank": 0, "figures": {"waiting": 5, "usage": 0.125}}},
        {"record": {"rank": 0, "figures": {"waiting": 5, "usage": 0.125}}},
        {"record": {"rank": 0, "figures": {"waiting": 5, "usage": 0.125}}},
        {"record": {"rank": 0, "figures": {"waiting": 5, "usage": 0.125}}},
        {"record": {"rank": 0, "figures": {"waiting": 5, "usage": 0.125}}},
        {"record": {"rank": 1, "figures": {"waiting": 5, "usage": 0.125}}}
      ],
      "outcome": {"verdicts": [false, true, false, false, false, false, false, false, true]}
    }
  ]
}
"#;
