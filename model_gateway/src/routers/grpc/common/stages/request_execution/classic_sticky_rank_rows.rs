//! Ignored test recording the gateway's sticky rank under hash placement for Grand Central replay
//! (`crates/grand_central/tests/classic/sticky_rank.rs`); it writes the sheet under
//! `CLASSIC_ROWS_OUT`, naming `CLASSIC_ROWS_COMMIT` as the commit. Run: `CLASSIC_ROWS_OUT=<dir>
//! CLASSIC_ROWS_COMMIT=<commit> cargo test -p smg --lib
//! routers::grpc::common::stages::request_execution::classic_sticky_rank_rows -- --ignored
//! --nocapture`.

use std::{fs, path::PathBuf};

use serde::Serialize;
use smg_grpc_client::tokenspeed_proto as ts;
use smg_worker::identity::basic::{ConnectionMode, RuntimeType};

use super::*;
use crate::routers::grpc::backend_client::BasicWorkerBuilder;

const URL: &str = "ipc:///tmp/classic-sticky-rank.ipc";

#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
enum Step {
    Pick { key: Option<&'static str> },
}

const fn pick(key: &'static str) -> Step {
    Step::Pick { key: Some(key) }
}

#[derive(Clone, Copy, Serialize)]
struct Keys {
    count: u32,
    pairs: bool,
}

#[derive(PartialEq, Debug, Serialize)]
#[serde(rename_all = "snake_case")]
enum Outcome {
    /// `null` where the gateway sets no rank.
    Sequence(Vec<Option<usize>>),
    /// Pairs row: keys whose two requests took one rank, then the others. Spread row: what each
    /// rank took, largest count first.
    Counts { draws: u32, counts: Vec<u32> },
}

#[derive(Serialize)]
struct Row {
    name: &'static str,
    /// The engines the worker names; `null` where it names no count.
    ranks: Option<usize>,
    /// `null` where the connection does not say.
    pinnable: Option<usize>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    steps: Vec<Step>,
    #[serde(skip_serializing_if = "Option::is_none")]
    keys: Option<Keys>,
    outcome: Outcome,
}

#[derive(Serialize)]
struct Sheet {
    recorded_from: String,
    policy: &'static str,
    rows: Vec<Row>,
}

fn worker(ranks: Option<usize>) -> WorkerSelection {
    let builder = BasicWorkerBuilder::new(URL)
        .runtime_type(RuntimeType::TokenSpeed)
        .connection_mode(ConnectionMode::Zmq);
    let builder = match ranks {
        Some(ranks) => builder.zmq_engine_group(ranks),
        None => builder,
    };
    WorkerSelection::Single {
        worker: Arc::new(builder.build()).into(),
    }
}

fn pinned(worker: &WorkerSelection, pinnable: Option<usize>, key: Option<&str>) -> Option<usize> {
    let mut plan = ExecutionPlan::Single(ProtoRequest::Generate(ProtoGenerateRequest::TokenSpeed(
        Box::new(ts::GenerateRequest {
            request_id: "req".to_string(),
            ..Default::default()
        }),
    )));
    pin_grouped_dp_rank(&mut plan, worker, || pinnable, key, GroupedDpSticky::Hash);
    let ExecutionPlan::Single(ProtoRequest::Generate(ProtoGenerateRequest::TokenSpeed(request))) =
        &plan
    else {
        panic!("the plan stays a single generate request");
    };
    request
        .data_parallel_rank
        .map(|rank| usize::try_from(rank).expect("a rank is no negative number"))
}

fn sequence(ranks: Option<usize>, pinnable: Option<usize>, steps: &[Step]) -> Outcome {
    let worker = worker(ranks);
    Outcome::Sequence(
        steps
            .iter()
            .map(|&Step::Pick { key }| pinned(&worker, pinnable, key))
            .collect(),
    )
}

fn counted(ranks: usize, keys: Keys) -> Outcome {
    let worker = worker(Some(ranks));
    let rank = |i: u32| pinned(&worker, None, Some(&format!("key-{i}")));
    let counts = if keys.pairs {
        let together = (0..keys.count)
            .filter(|&i| rank(i).is_some_and(|first| rank(i) == Some(first)))
            .count();
        let together = u32::try_from(together).expect("no more keys than the row's count");
        vec![together, keys.count - together]
    } else {
        let mut counts = vec![0u32; ranks];
        for i in 0..keys.count {
            counts[rank(i).expect("a key of a grouped worker takes a rank")] += 1;
        }
        counts.sort_unstable_by(|a, b| b.cmp(a));
        counts
    };
    Outcome::Counts {
        draws: keys.count,
        counts,
    }
}

fn steps_row(
    name: &'static str,
    ranks: Option<usize>,
    pinnable: Option<usize>,
    steps: Vec<Step>,
) -> Row {
    let outcome = sequence(ranks, pinnable, &steps);
    assert_eq!(
        outcome,
        sequence(ranks, pinnable, &steps),
        "{name}: two runs of one row differ"
    );
    Row {
        name,
        ranks,
        pinnable,
        steps,
        keys: None,
        outcome,
    }
}

fn counted_row(name: &'static str, ranks: usize, keys: Keys) -> Row {
    let outcome = counted(ranks, keys);
    assert_eq!(
        outcome,
        counted(ranks, keys),
        "{name}: two runs of one row differ"
    );
    Row {
        name,
        ranks: Some(ranks),
        pinnable: None,
        steps: Vec::new(),
        keys: Some(keys),
        outcome,
    }
}

fn rows() -> Vec<Row> {
    let unkeyed = Step::Pick { key: None };
    vec![
        steps_row(
            "a-key-takes-one-rank-on-every-request",
            Some(8),
            None,
            vec![
                pick("conv-0"),
                pick("conv-1"),
                pick("conv-2"),
                pick("conv-0"),
                pick("conv-1"),
                pick("conv-2"),
            ],
        ),
        steps_row(
            "a-request-with-no-key-takes-no-rank",
            Some(8),
            None,
            vec![unkeyed, pick("conv-0"), unkeyed],
        ),
        steps_row(
            "a-worker-of-one-engine-takes-no-rank",
            Some(1),
            None,
            vec![pick("conv-0"), pick("conv-1")],
        ),
        steps_row(
            "a-worker-that-names-no-count-takes-no-rank-where-its-connection-says-none",
            None,
            None,
            vec![pick("conv-0"), pick("conv-1")],
        ),
        steps_row(
            "the-connection-s-ranks-stand-where-the-worker-names-no-count",
            None,
            Some(4),
            vec![
                pick("conv-0"),
                pick("conv-2"),
                pick("conv-0"),
                pick("conv-2"),
            ],
        ),
        steps_row(
            "a-key-whose-rank-the-connection-places-no-pin-on-takes-none",
            Some(8),
            Some(4),
            vec![
                pick("conv-0"),
                pick("conv-1"),
                pick("conv-2"),
                pick("conv-3"),
                pick("conv-4"),
                pick("conv-5"),
                pick("conv-6"),
                pick("conv-7"),
            ],
        ),
        counted_row(
            "every-key-keeps-one-rank",
            8,
            Keys {
                count: 512,
                pairs: true,
            },
        ),
        counted_row(
            "the-keys-spread-over-the-ranks",
            8,
            Keys {
                count: 4_096,
                pairs: false,
            },
        ),
    ]
}

#[test]
#[ignore = "records the classic rows into CLASSIC_ROWS_OUT"]
fn record_the_classic_sticky_rank_rows() {
    let out = PathBuf::from(
        std::env::var_os("CLASSIC_ROWS_OUT").expect("CLASSIC_ROWS_OUT names the output directory"),
    );
    let commit =
        std::env::var("CLASSIC_ROWS_COMMIT").expect("CLASSIC_ROWS_COMMIT names the commit");
    let sheet = Sheet {
        recorded_from: commit,
        policy: "sticky_rank",
        rows: rows(),
    };
    fs::create_dir_all(&out).expect("the output directory");
    let path = out.join("sticky_rank.json");
    let text = serde_json::to_string_pretty(&sheet).expect("the sheet serializes");
    fs::write(&path, text + "\n").expect("the sheet is written");
    println!("{} rows -> {}", sheet.rows.len(), path.display());
}
