//! Compare Grand Central's decisions with classic gateway recordings in `tests/classic/sheets`.
//! The gateway's tests generate the rows. Each sheet names the commit its recorder ran on.
//! This target needs both `in-process` for worker objects and `worker-host` for the load monitor.
//!
//! Each policy in `MODULES` must replay its entire sheet and check its inline copies.
//! A refusal to build a row is a defect. For recorded refusals, `classic::demand_bed`
//! compares status and code, while `classic::pair_select` compares reason and role.
//! By default, sequences must match pick for pick. The same commit can yield different
//! counts per worker on successive recordings, so compare shares with `same_shares`.
//! In `classic::ruled_turns` and `classic::ruled_pair_turns`, rotations may start at
//! different workers. Compare shares and rotations separately for each pool.
//! For prepared inputs on a lent ring, `classic::encode_pair` checks each key's encoder.
//!
//! Differences from the recording must follow the exceptions named by the replay modules.
//! - `classic::prefix_hash` uses whole blocks for prompt keys on the local ring.
//! - `classic::bucket` lists a worker that missed a registration on the first decision
//!   that sees it serving the model again.
//! - `classic::sticky_rank` checks pins per key across different hashes. Its exceptions require
//!   a listed rank for every request even where the gateway set none.
//! - `classic::overload` checks the recorded verdict on one object per worker. It also
//!   replays multi-rank rows with one object per rank, judged by that rank's own figures.
//!   Each verdict must match the recording unless the module specifies a verdict for that rank.
//! - `classic::minimum_tokens` tests the monitor's rank cache. The engine has no rank option,
//!   and the recording does not cover its profile's choice among separate rank objects.
//! - See `OVERLOAD_APART` and `overload_pairs` for placements under overload.
#![expect(clippy::expect_used, reason = "a replay that stops on a broken setup")]

use std::{
    fs,
    path::{Path, PathBuf},
};

use serde::{de::DeserializeOwned, Deserialize};
use serde_json::{Map, Value};

mod classic {
    pub mod all_vetoed;
    pub mod bucket;
    pub mod cache_aware;
    pub mod constraint_decider;
    pub mod context_window;
    pub mod demand_bed;
    pub mod encode_pair;
    pub mod least_load;
    pub mod load_bed;
    pub mod manual;
    pub mod media_refs;
    pub mod minimum_tokens;
    pub mod overload;
    pub mod pair_bound;
    pub mod pair_index;
    pub mod pair_named;
    pub mod pair_runtime;
    pub mod pair_select;
    pub mod pair_sticky;
    pub mod power_of_two;
    pub mod prefix_hash;
    pub mod retry_wire;
    pub mod ruled_pair_turns;
    pub mod ruled_turns;
    pub mod sticky_families;
    pub mod sticky_override;
    pub mod sticky_rank;
}

/// Picks in order or counts by worker, except that prefix pairs count picks together and apart.
#[derive(Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Outcome {
    Sequence(Vec<usize>),
    Counts { draws: u32, counts: Vec<u32> },
}

/// `Refused` reports a replay failure, such as a validator rejecting the row's configuration.
enum Replayed {
    Ran(Outcome),
    Refused(String),
}

/// `by` names the change that adds this policy's replay module. Remove the entry then.
/// Until then, [`owed_sheet_defects`] requires one sheet with the stated row count
/// to catch missing or duplicate sheets and changes in the number of untested rows.
struct OwedSheet {
    policy: &'static str,
    rows: usize,
    by: &'static str,
}

const OWED_SHEETS: &[OwedSheet] = &[];

/// With every usable worker overloaded, the gateway picks the fewest in flight under
/// every policy. On these rows the profile's own scorers and picker choose.
const OVERLOAD_APART: &[&str] = &[
    "bucket-a-pool-over-on-every-worker-goes-to-the-fewest-in-flight",
    "consistent-hashing-a-pool-over-on-every-worker-goes-to-the-fewest-in-flight",
    "consistent-hashing-equal-loads-over-on-every-worker-are-drawn",
    "passthrough-a-pool-over-on-every-worker-goes-to-the-fewest-in-flight",
    "random-a-pool-over-on-every-worker-goes-to-the-fewest-in-flight",
    "round-robin-a-pool-over-on-every-worker-goes-to-the-fewest-in-flight",
    "round-robin-a-tried-worker-is-taken-again-when-it-holds-the-fewest",
    "round-robin-equal-loads-over-on-every-worker-are-drawn",
];

/// The profile's eligible pairs. Each takes an equal share on a drawn row.
fn overload_pairs(name: &str) -> Option<&'static [[usize; 2]]> {
    Some(match name {
        "named-both-every-decode-over-goes-by-load" => &[[0, 0], [0, 1]],
        "named-both-every-prefill-over-pairs-by-load" => &[[0, 0], [0, 1], [1, 0], [1, 1]],
        "named-decode-every-decode-over-goes-by-load" => &[[1, 0], [1, 1]],
        "pair-every-decode-over-takes-the-least-loaded-partner"
        | "pair-one-prefill-over-and-one-stalled" => &[[0, 0], [0, 2]],
        "pair-every-prefill-over-pairs-by-load" | "pair-the-default-reads-no-room" => {
            &[[1, 1], [1, 2]]
        }
        "pair-the-default-weighs-the-partners-load-between-tied-prefills" => &[[0, 0], [1, 1]],
        _ => return None,
    })
}

/// [`OVERLOAD_APART`] allows different workers for recorded placements. Every such request
/// must still be placed. A refusal must match the recording.
fn overload_apart(name: &str) -> bool {
    OVERLOAD_APART.contains(&name)
}

fn owed_sheet(policy: &str) -> Option<&'static OwedSheet> {
    OWED_SHEETS.iter().find(|owed| owed.policy == policy)
}

fn shares(counts: &[u32], draws: u32) -> Vec<f64> {
    counts
        .iter()
        .map(|&count| f64::from(count) / f64::from(draws))
        .collect()
}

/// Zero shares must match exactly. For other shares allow four standard deviations
/// of the difference between two samples of `draws` each.
fn same_shares(here: &[f64], there: &[f64], draws: u32) -> bool {
    here.len() == there.len()
        && here.iter().zip(there).all(|(&a, &b)| {
            if a == 0.0 || b == 0.0 {
                return a == b;
            }
            let p = (a + b) / 2.0;
            (a - b).abs() <= 4.0 * (2.0 * p * (1.0 - p) / f64::from(draws)).sqrt()
        })
}

fn same_outcome(recorded: &Outcome, here: &Outcome) -> bool {
    match (here, recorded) {
        (Outcome::Sequence(a), Outcome::Sequence(b)) => a == b,
        (
            Outcome::Counts { draws, counts },
            Outcome::Counts {
                counts: recorded, ..
            },
        ) => same_shares(&shares(counts, *draws), &shares(recorded, *draws), *draws),
        _ => false,
    }
}

fn verdict(row: &impl Recorded, replayed: &Replayed) -> Option<String> {
    match replayed {
        Replayed::Refused(why) => Some(format!("refused here: {why}")),
        Replayed::Ran(here) => {
            (!row.accepts(here)).then(|| format!("recorded {:?}, replayed {here:?}", row.outcome()))
        }
    }
}

trait Recorded: DeserializeOwned {
    /// The classic policy the rows record, as a sheet's head names it.
    const POLICY: &'static str;

    fn name(&self) -> &str;

    fn outcome(&self) -> &Outcome;

    fn accepts(&self, here: &Outcome) -> bool {
        same_outcome(self.outcome(), here)
    }

    /// Replay the row in the recorded format or report why replay failed.
    fn replay(&self) -> Replayed;
}

#[derive(Deserialize)]
#[serde(bound = "R: Recorded")]
struct Rows<R> {
    rows: Vec<R>,
}

fn replay_rows<R: Recorded>(text: &str, source: &str) -> (usize, Vec<String>) {
    let sheet: Rows<R> = match serde_json::from_str(text) {
        Ok(sheet) => sheet,
        Err(err) => {
            return (
                0,
                vec![format!(
                    "{source} is not a sheet of {} rows: {err}",
                    R::POLICY
                )],
            )
        }
    };
    let defects = sheet
        .rows
        .iter()
        .filter_map(|row| {
            verdict(row, &row.replay()).map(|why| format!("{source}: {}: {why}", row.name()))
        })
        .collect();
    (sheet.rows.len(), defects)
}

#[derive(Debug, Deserialize)]
struct Head {
    recorded_from: String,
    policy: String,
}

/// `copied` compares inline rows with their namesakes on the sheet. Use [`copied_row_defects`]
/// for [`Outcome`] rows and [`whole_row_defects`] for exact copies. Where tokens replace names,
/// [`classic::pair_index::copied_row_defects`] requires a one-to-one renaming per row that
/// preserves the order within each kind of name.
struct Module {
    policy: &'static str,
    inline: &'static str,
    replay: fn(&str, &str) -> (usize, Vec<String>),
    copied: fn(&str, &str, &str) -> Vec<String>,
}

/// Derive the policy name and replay from the same row type so they cannot disagree.
const fn module<R: Recorded>(inline: &'static str) -> Module {
    Module {
        policy: R::POLICY,
        inline,
        replay: replay_rows::<R>,
        copied: copied_row_defects,
    }
}

/// Register each replay once. [`replay_sheet`] dispatches by policy and [`replay_sheets`]
/// checks the module's copies against its one sheet.
const MODULES: [Module; 25] = [
    module::<classic::all_vetoed::Row>(classic::all_vetoed::INLINE),
    Module {
        policy: classic::bucket::POLICY,
        inline: classic::bucket::INLINE,
        replay: classic::bucket::replay_rows,
        copied: copied_row_defects,
    },
    module::<classic::cache_aware::Row>(classic::cache_aware::INLINE),
    Module {
        policy: classic::constraint_decider::POLICY,
        inline: classic::constraint_decider::INLINE,
        replay: classic::constraint_decider::replay_rows,
        copied: whole_row_defects,
    },
    Module {
        policy: classic::context_window::POLICY,
        inline: classic::context_window::INLINE,
        replay: classic::context_window::replay_rows,
        copied: classic::pair_index::copied_row_defects,
    },
    Module {
        policy: classic::encode_pair::POLICY,
        inline: classic::encode_pair::INLINE,
        replay: classic::encode_pair::replay_rows,
        copied: classic::pair_index::copied_row_defects,
    },
    Module {
        policy: classic::least_load::POLICY,
        inline: classic::least_load::INLINE,
        replay: classic::least_load::replay_rows,
        copied: copied_row_defects,
    },
    module::<classic::manual::Row>(classic::manual::INLINE),
    Module {
        policy: classic::media_refs::POLICY,
        inline: classic::media_refs::INLINE,
        replay: classic::media_refs::replay_rows,
        copied: classic::pair_index::copied_row_defects,
    },
    Module {
        policy: classic::minimum_tokens::POLICY,
        inline: classic::minimum_tokens::INLINE,
        replay: classic::minimum_tokens::replay_rows,
        copied: whole_row_defects,
    },
    Module {
        policy: classic::overload::POLICY,
        inline: classic::overload::INLINE,
        replay: classic::overload::replay_rows,
        copied: whole_row_defects,
    },
    Module {
        policy: classic::pair_bound::POLICY,
        inline: classic::pair_bound::INLINE,
        replay: classic::pair_bound::replay_rows,
        copied: whole_row_defects,
    },
    Module {
        policy: classic::pair_index::POLICY,
        inline: classic::pair_index::INLINE,
        replay: classic::pair_index::replay_rows,
        copied: classic::pair_index::copied_row_defects,
    },
    Module {
        policy: classic::pair_named::POLICY,
        inline: classic::pair_named::INLINE,
        replay: classic::pair_named::replay_rows,
        copied: whole_row_defects,
    },
    Module {
        policy: classic::pair_runtime::POLICY,
        inline: classic::pair_runtime::INLINE,
        replay: classic::pair_runtime::replay_rows,
        copied: whole_row_defects,
    },
    Module {
        policy: classic::pair_select::POLICY,
        inline: classic::pair_select::INLINE,
        replay: classic::pair_select::replay_rows,
        copied: whole_row_defects,
    },
    Module {
        policy: classic::pair_sticky::POLICY,
        inline: classic::pair_sticky::INLINE,
        replay: classic::pair_sticky::replay_rows,
        copied: whole_row_defects,
    },
    module::<classic::power_of_two::Row>(classic::power_of_two::INLINE),
    Module {
        policy: classic::prefix_hash::POLICY,
        inline: classic::prefix_hash::INLINE,
        replay: classic::prefix_hash::replay_rows,
        copied: copied_row_defects,
    },
    Module {
        policy: classic::retry_wire::POLICY,
        inline: classic::retry_wire::INLINE,
        replay: classic::retry_wire::replay_rows,
        copied: classic::pair_index::copied_row_defects,
    },
    Module {
        policy: classic::ruled_pair_turns::POLICY,
        inline: classic::ruled_pair_turns::INLINE,
        replay: classic::ruled_pair_turns::replay_rows,
        copied: whole_row_defects,
    },
    Module {
        policy: classic::ruled_turns::POLICY,
        inline: classic::ruled_turns::INLINE,
        replay: classic::ruled_turns::replay_rows,
        copied: whole_row_defects,
    },
    Module {
        policy: classic::sticky_families::POLICY,
        inline: classic::sticky_families::INLINE,
        replay: classic::sticky_families::replay_rows,
        copied: whole_row_defects,
    },
    module::<classic::sticky_override::Row>(classic::sticky_override::INLINE),
    Module {
        policy: classic::sticky_rank::POLICY,
        inline: classic::sticky_rank::INLINE,
        replay: classic::sticky_rank::replay_rows,
        copied: whole_row_defects,
    },
];

/// A missing module is a defect unless [`OWED_SHEETS`] names the policy.
/// In that case skip the rows but still require a recording commit.
fn replay_sheet(text: &str, source: &str) -> (usize, Vec<String>) {
    let head: Head = match serde_json::from_str(text) {
        Ok(head) => head,
        Err(err) => return (0, vec![format!("{source} is not a sheet of rows: {err}")]),
    };
    let module = MODULES.iter().find(|module| module.policy == head.policy);
    let (rows, mut defects) = match module {
        Some(module) => (module.replay)(text, source),
        None if owed_sheet(&head.policy).is_some() => (0, Vec::new()),
        None => (
            0,
            vec![format!(
                "{source}: a sheet of {}, which no module replays",
                head.policy
            )],
        ),
    };
    if head.recorded_from.is_empty() {
        defects.push(format!("{source}: no commit the rows were recorded from"));
    }
    (rows, defects)
}

#[derive(Deserialize)]
struct Written {
    rows: Vec<Map<String, Value>>,
}

/// Every field except `outcome`, including `name`, is an input.
struct Parts {
    name: String,
    outcome: Outcome,
    inputs: Map<String, Value>,
}

fn parts(mut row: Map<String, Value>) -> Option<Parts> {
    let outcome = serde_json::from_value(row.remove("outcome")?).ok()?;
    let name = row.get("name")?.as_str()?.to_string();
    Some(Parts {
        name,
        outcome,
        inputs: row,
    })
}

fn written_rows(text: &str, source: &str) -> Result<Vec<Parts>, String> {
    let written: Written = serde_json::from_str(text)
        .map_err(|err| format!("{source} is not a sheet of rows: {err}"))?;
    written
        .rows
        .into_iter()
        .map(|row| parts(row).ok_or_else(|| format!("{source}: a row with no name or no outcome")))
        .collect()
}

/// Copies must match the sheet's inputs and pass [`same_outcome`]. Drawn copies must
/// also use the recorded number of draws.
fn copied_row_defects(inline: &str, sheet: &str, source: &str) -> Vec<String> {
    let (copied, held) = match (
        written_rows(inline, "the inline rows"),
        written_rows(sheet, source),
    ) {
        (Ok(copied), Ok(held)) => (copied, held),
        (Err(why), _) | (_, Err(why)) => return vec![why],
    };
    copied
        .iter()
        .filter_map(|row| {
            let Parts {
                name,
                outcome,
                inputs,
            } = row;
            let Some(sheet_row) = held.iter().find(|held| held.name == *name) else {
                return Some(format!("{source}: the inline row {name} is on no sheet"));
            };
            let recorded = &sheet_row.outcome;
            if *inputs != sheet_row.inputs {
                return Some(format!(
                    "{source}: the inline row {name} has other inputs than the sheet's row"
                ));
            }
            let same_draws = match (outcome, recorded) {
                (Outcome::Counts { draws: here, .. }, Outcome::Counts { draws: there, .. }) => {
                    here == there
                }
                _ => true,
            };
            (!same_draws || !same_outcome(recorded, outcome)).then(|| {
                format!("{source}: the inline row {name} holds {outcome:?}, the sheet {recorded:?}")
            })
        })
        .collect()
}

fn whole_row_defects(inline: &str, sheet: &str, source: &str) -> Vec<String> {
    let rows = |text: &str, source: &str| {
        let rows = serde_json::from_str::<Value>(text)
            .ok()
            .and_then(|mut sheet| sheet.get_mut("rows").map(Value::take));
        match rows {
            Some(Value::Array(rows)) => Ok(rows),
            _ => Err(format!("{source} is not a sheet of rows")),
        }
    };
    let (copied, held) = match (rows(inline, "the inline rows"), rows(sheet, source)) {
        (Ok(copied), Ok(held)) => (copied, held),
        (Err(why), _) | (_, Err(why)) => return vec![why],
    };
    copied
        .iter()
        .filter_map(|row| {
            let name = row.get("name").and_then(Value::as_str).unwrap_or("?");
            let Some(sheet_row) = held.iter().find(|held| held.get("name") == row.get("name"))
            else {
                return Some(format!("{source}: the inline row {name} is on no sheet"));
            };
            (sheet_row != row)
                .then(|| format!("{source}: the inline row {name} is not the sheet's row"))
        })
        .collect()
}

fn sheets_of(policy: &str, sheets: &[(String, String)]) -> Vec<usize> {
    sheets
        .iter()
        .enumerate()
        .filter(|(_, (_, text))| {
            serde_json::from_str::<Head>(text).is_ok_and(|head| head.policy == policy)
        })
        .map(|(at, _)| at)
        .collect()
}

fn owed_sheet_defects(sheets: &[(String, String)]) -> Vec<String> {
    OWED_SHEETS
        .iter()
        .filter_map(|owed| match sheets_of(owed.policy, sheets).as_slice() {
            &[at] => {
                let (_, text) = sheets.get(at)?;
                let held =
                    serde_json::from_str::<Written>(text).map_or(0, |sheet| sheet.rows.len());
                (held != owed.rows).then(|| {
                    format!(
                        "the sheet of {} holds {held} rows, its entry counts {}",
                        owed.policy, owed.rows
                    )
                })
            }
            [] => Some(format!(
                "no sheet of {}: an owed sheet stays in the directory",
                owed.policy
            )),
            more => Some(format!(
                "{} sheets of {}: one sheet a policy",
                more.len(),
                owed.policy
            )),
        })
        .collect()
}

/// Return counts and defects in sheet order. Report missing or duplicate sheets
/// separately for policies in [`MODULES`].
fn replay_sheets(sheets: &[(String, String)]) -> (Vec<(usize, Vec<String>)>, Vec<String>) {
    let mut of_sheet: Vec<(usize, Vec<String>)> = sheets
        .iter()
        .map(|(source, text)| replay_sheet(text, source))
        .collect();
    let mut unheld = Vec::new();
    for module in &MODULES {
        let policy = module.policy;
        match sheets_of(policy, sheets).as_slice() {
            [] => unheld.push(format!(
                "no sheet of {policy}: its module replayed no recorded row"
            )),
            &[at] => {
                if let (Some((source, text)), Some((_, defects))) =
                    (sheets.get(at), of_sheet.get_mut(at))
                {
                    defects.extend((module.copied)(module.inline, text, source));
                }
            }
            more => unheld.push(format!(
                "{} sheets of {policy}: one sheet a policy",
                more.len()
            )),
        }
    }
    (of_sheet, unheld)
}

/// List sheets in input order, then policies in [`MODULES`] order, then owed sheets.
/// Missing and duplicate sheets precede individual sheet defects.
fn replay_report(sheets: &[(String, String)]) -> (Vec<String>, Vec<String>) {
    let (of_sheet, mut defects) = replay_sheets(sheets);
    let mut lines = Vec::with_capacity(sheets.len() + MODULES.len());
    for ((name, _), (rows, found)) in sheets.iter().zip(&of_sheet) {
        lines.push(format!("{name}: {rows} rows, {} defects", found.len()));
    }
    for module in &MODULES {
        let policy = module.policy;
        let held = sheets_of(policy, sheets);
        lines.push(match held.as_slice() {
            [] => format!("policy {policy}: no sheet"),
            &[at] => of_sheet.get(at).map_or_else(String::new, |(rows, found)| {
                format!("policy {policy}: {rows} rows, {} defects", found.len())
            }),
            more => format!("policy {policy}: {} sheets", more.len()),
        });
    }
    for (name, text) in sheets {
        let owed = serde_json::from_str::<Head>(text)
            .ok()
            .and_then(|head| owed_sheet(&head.policy));
        if let Some(owed) = owed {
            lines.push(format!(
                "owed {}: {name} waits for {} ({} rows)",
                owed.policy, owed.by, owed.rows
            ));
        }
    }
    defects.extend(of_sheet.into_iter().flat_map(|(_, found)| found));
    (lines, defects)
}

/// Read by path in sorted order. The `json` extension includes unexpected sheets
/// and excludes the notes stored beside them.
fn sheets_under(dir: &Path) -> Vec<(String, String)> {
    let mut paths: Vec<PathBuf> = fs::read_dir(dir)
        .expect("the sheets' directory is readable")
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "json"))
        .collect();
    paths.sort();
    paths
        .iter()
        .map(|path| {
            let text = fs::read_to_string(path).expect("a sheet is readable");
            (path.to_string_lossy().into_owned(), text)
        })
        .collect()
}

#[test]
fn the_classic_bucket_rows_replay_pick_for_pick_and_share_for_share() {
    let (rows, defects) = replay_sheet(classic::bucket::INLINE, "the inline rows");
    assert!(rows >= 8, "{rows} inline rows");
    assert!(defects.is_empty(), "{defects:#?}");
}

#[test]
fn the_classic_power_of_two_rows_replay_pick_for_pick_and_share_for_share() {
    let (rows, defects) = replay_sheet(classic::power_of_two::INLINE, "the inline rows");
    assert!(rows >= 8, "{rows} inline rows");
    assert!(defects.is_empty(), "{defects:#?}");
}

#[test]
fn the_classic_least_load_rows_replay_pick_for_pick() {
    let (rows, defects) = replay_sheet(classic::least_load::INLINE, "the inline rows");
    assert!(rows >= 8, "{rows} inline rows");
    assert!(defects.is_empty(), "{defects:#?}");
}

#[test]
fn the_classic_all_vetoed_rows_replay_pick_for_pick_and_share_for_share() {
    let (rows, defects) = replay_sheet(classic::all_vetoed::INLINE, "the inline rows");
    assert!(rows >= 8, "{rows} inline rows");
    assert!(defects.is_empty(), "{defects:#?}");
}

#[test]
fn an_overload_replay_can_change_workers_but_must_place_every_request() {
    let sheet: Value = serde_json::from_str(classic::all_vetoed::INLINE).expect("the sheet");
    let row = &sheet["rows"][0];
    assert!(overload_apart(row["name"].as_str().expect("a row name")));
    for (state, shed, picks, drawn, valid) in [
        ("over", false, 3, false, true),
        ("over", true, 3, false, false),
        ("down", false, 3, false, false),
        ("over", false, 2, false, false),
        ("over", false, 3, true, true),
        ("over", true, 3, true, false),
        ("down", false, 3, true, false),
        ("over", false, 2, true, false),
    ] {
        let mut row = row.clone();
        for worker in row["workers"].as_array_mut().expect("workers") {
            worker["state"] = state.into();
        }
        row["shed"] = shed.into();
        if drawn {
            let counts = &[0, 0, 2][..picks];
            row["outcome"] = serde_json::json!({"counts": {"draws": 2, "counts": counts}});
            if state == "down" {
                row["steps"][1] = serde_json::json!({"states": ["over", "over", "over"]});
            }
        } else {
            row["outcome"]["sequence"]
                .as_array_mut()
                .expect("picks")
                .truncate(picks);
        }
        let text = serde_json::json!({"rows": [row]}).to_string();
        let (rows, defects) = replay_rows::<classic::all_vetoed::Row>(&text, "overload");
        assert_eq!(rows, 1);
        assert_eq!(defects.is_empty(), valid, "{text} {defects:?}");
    }
}

/// The lent ring must follow the worker order recorded for the row's key.
#[test]
fn the_classic_ring_rows_replay_on_a_ring_their_caller_lends() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/classic/sheets");
    let sheet = fs::read_to_string(dir.join("all_vetoed.json")).expect("the sheet is readable");
    for (text, least) in [(classic::all_vetoed::INLINE, 8), (sheet.as_str(), 12)] {
        let (rows, defects) = classic::all_vetoed::replay_on_a_lent_ring(text);
        assert!(rows >= least, "{rows} ring rows, under {least}");
        assert!(defects.is_empty(), "{defects:#?}");
    }
}

#[test]
fn the_classic_encode_pair_rows_replay_the_rules_part_list_for_list() {
    let (rows, defects) = replay_sheet(classic::encode_pair::INLINE, "the inline rows");
    assert!(rows >= 8, "{rows} inline rows");
    assert!(defects.is_empty(), "{defects:#?}");
}

#[test]
fn the_classic_manual_rows_replay_pick_for_pick_and_share_for_share() {
    let (rows, defects) = replay_sheet(classic::manual::INLINE, "the inline rows");
    assert!(rows >= 8, "{rows} inline rows");
    assert!(defects.is_empty(), "{defects:#?}");
}

#[test]
fn the_classic_prefix_hash_rows_replay_pick_for_pick_and_share_for_share() {
    let (rows, defects) = replay_sheet(classic::prefix_hash::INLINE, "the inline rows");
    assert!(rows >= 8, "{rows} inline rows");
    assert!(defects.is_empty(), "{defects:#?}");
}

/// Include step rows that locate every request, even one with nothing to hash.
/// Pairs and spreads depend on the caller's choice of tokens per key and distribution of keys.
#[test]
fn the_classic_prefix_hash_rows_replay_on_a_ring_their_caller_lends() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/classic/sheets");
    let sheet = fs::read_to_string(dir.join("prefix_hash.json")).expect("the sheet is readable");
    for (text, rows) in [(classic::prefix_hash::INLINE, 19), (sheet.as_str(), 31)] {
        let (replayed, defects) = classic::prefix_hash::replay_on_a_lent_ring(text);
        assert_eq!(replayed, rows, "the rows replayed on a lent ring");
        assert!(defects.is_empty(), "{defects:#?}");
    }
}

/// The engine must cut the same heads as the gateway and ask the lender for their positions.
/// The lender's mapping is checked where the gateway lends its ring.
#[cfg(feature = "in-process")]
#[test]
fn the_classic_prefix_hash_rows_replay_through_the_one_call_with_no_place_stated() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/classic/sheets");
    let sheet = fs::read_to_string(dir.join("prefix_hash.json")).expect("the sheet is readable");
    for (text, rows) in [(classic::prefix_hash::INLINE, 19), (sheet.as_str(), 31)] {
        let (replayed, defects) = classic::prefix_hash::through_the_one_call::replay(text);
        assert_eq!(replayed, rows, "the rows replayed through the one call");
        assert!(defects.is_empty(), "{defects:#?}");
    }
}

/// A keyless request must return without a key. Under a one-pick policy it owes no event.
/// In the round-robin row, keyless requests and new keys share a rotation. Pins take no turn.
#[cfg(feature = "in-process")]
#[test]
fn the_classic_sticky_override_rows_with_no_key_replay_through_the_one_call() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/classic/sheets");
    let sheet =
        fs::read_to_string(dir.join("sticky_override.json")).expect("the sheet is readable");
    for (text, rows) in [(classic::sticky_override::INLINE, 5), (sheet.as_str(), 6)] {
        let (replayed, defects) = classic::sticky_override::through_the_one_call::replay(text);
        assert_eq!(replayed, rows, "the rows replayed through the one call");
        assert!(defects.is_empty(), "{defects:#?}");
    }
}

#[test]
fn the_classic_sticky_override_rows_replay_pick_for_pick_and_share_for_share() {
    let (rows, defects) = replay_sheet(classic::sticky_override::INLINE, "the inline rows");
    assert!(rows >= 8, "{rows} inline rows");
    assert!(defects.is_empty(), "{defects:#?}");
}

#[test]
fn the_classic_cache_aware_rows_replay_pick_for_pick_and_share_for_share() {
    let (rows, defects) = replay_sheet(classic::cache_aware::INLINE, "the inline rows");
    assert!(rows >= 8, "{rows} inline rows");
    assert!(defects.is_empty(), "{defects:#?}");
}

#[test]
fn the_classic_sticky_rank_rows_replay_rank_for_rank_and_count_for_count() {
    let (rows, defects) = replay_sheet(classic::sticky_rank::INLINE, "the inline rows");
    assert!(rows >= 8, "{rows} inline rows");
    assert!(defects.is_empty(), "{defects:#?}");
}

#[test]
fn the_classic_overload_rows_replay_verdict_for_verdict() {
    let (rows, defects) = replay_sheet(classic::overload::INLINE, "the inline rows");
    assert!(rows >= 8, "{rows} inline rows");
    assert!(defects.is_empty(), "{defects:#?}");
}

#[test]
fn the_classic_minimum_tokens_rows_replay_rank_for_rank() {
    let (rows, defects) = replay_sheet(classic::minimum_tokens::INLINE, "the inline rows");
    assert!(rows >= 8, "{rows} inline rows");
    assert!(defects.is_empty(), "{defects:#?}");
}

#[test]
fn the_classic_media_rows_replay_answer_for_answer() {
    let (rows, defects) = replay_sheet(classic::media_refs::INLINE, "the inline rows");
    assert!(rows >= 8, "{rows} inline rows");
    assert!(defects.is_empty(), "{defects:#?}");
}

/// Use the sheet's runtime names, transport and labels. Inline runtime tokens may not parse.
/// The resulting vision, reference and gateway pipeline flags must match the recording.
#[test]
fn the_classic_media_rows_replay_over_workers_a_controller_finds() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/classic/sheets");
    let sheet = fs::read_to_string(dir.join("media_refs.json")).expect("the sheet is readable");
    let (rows, defects) = classic::media_refs::replay_rows_found(&sheet, "the sheet");
    assert_eq!(rows, 12, "the rows replayed over found workers");
    assert!(defects.is_empty(), "{defects:#?}");
}

#[test]
fn a_replayed_rule_is_held_to_the_length_of_its_list() {
    use classic::demand_bed::{pool_refusal, Answer, Bed, Pooled, State};
    use smg_grand_central::engine::{DemandFacts, Demands, WireModes};

    let pooled: Vec<Pooled> = (0..2)
        .map(|_| Pooled {
            wire_modes: WireModes::GRPC,
            state: State::Free,
            vision: false,
            facts: DemandFacts::default(),
        })
        .collect();
    let bed = Bed::standing(false, &pooled).expect("a bed of two workers");
    let by_rule = |takes: &[bool]| {
        bed.answer_by_rule(Demands::default(), WireModes::NONE, takes, pool_refusal)
    };
    for takes in [&[true][..], &[true, false, true][..]] {
        let length = takes.len();
        assert_eq!(
            by_rule(takes),
            Err(format!("a rule of length {length} on a list of length 2"))
        );
    }
    assert_eq!(by_rule(&[false, true]), Ok(Answer::Placed([1].into())));
}

#[test]
fn the_classic_constraint_decider_rows_replay_answer_for_answer() {
    let (rows, defects) = replay_sheet(classic::constraint_decider::INLINE, "the inline rows");
    assert_eq!(rows, 5, "the inline rows");
    assert!(defects.is_empty(), "{defects:#?}");
}

#[test]
fn the_classic_context_window_rows_replay_answer_for_answer() {
    let (rows, defects) = replay_sheet(classic::context_window::INLINE, "the inline rows");
    assert!(rows >= 8, "{rows} inline rows");
    assert!(defects.is_empty(), "{defects:#?}");
}

/// Discovery derives the window from the model card and transport.
#[test]
fn the_classic_context_window_rows_replay_over_workers_a_controller_finds() {
    let inline = classic::context_window::INLINE;
    let (rows, defects) = classic::context_window::replay_rows_found(inline, "the inline rows");
    assert!(rows >= 8, "{rows} inline rows");
    assert!(defects.is_empty(), "{defects:#?}");
}

#[test]
fn the_classic_retry_wire_rows_replay_answer_for_answer() {
    let (rows, defects) = replay_sheet(classic::retry_wire::INLINE, "the inline rows");
    assert!(rows >= 8, "{rows} inline rows");
    assert!(defects.is_empty(), "{defects:#?}");
}

#[test]
fn the_classic_ruled_pair_turn_rows_replay_share_for_share_and_rotation_for_rotation() {
    let inline = classic::ruled_pair_turns::INLINE;
    let (rows, defects) = replay_sheet(inline, "the inline rows");
    assert!(rows >= 15, "{rows} inline rows");
    assert!(defects.is_empty(), "{defects:#?}");
}

#[test]
fn the_classic_ruled_turn_rows_replay_share_for_share_and_rotation_for_rotation() {
    let (rows, defects) = replay_sheet(classic::ruled_turns::INLINE, "the inline rows");
    assert!(rows >= 8, "{rows} inline rows");
    assert!(defects.is_empty(), "{defects:#?}");
}

#[test]
fn a_sheet_owed_its_module_replays_no_row_and_is_no_defect() {
    for owed in OWED_SHEETS {
        assert!(
            MODULES.iter().all(|module| module.policy != owed.policy),
            "{} has a module now: take it out of OWED_SHEETS",
            owed.policy
        );
        let text = format!(
            r#"{{"recorded_from": "a commit", "policy": "{}", "rows": []}}"#,
            owed.policy
        );
        assert_eq!(replay_sheet(&text, "owed.json"), (0, Vec::new()));
    }
    // Use any entry so removing a policy from the table needs no test change.
    let Some(owed) = OWED_SHEETS.first() else {
        return;
    };
    let mut sheets = copied_sheets();
    sheets.push((
        "owed.json".to_string(),
        format!(
            r#"{{"recorded_from": "a commit", "policy": "{}", "rows": []}}"#,
            owed.policy
        ),
    ));
    let (lines, defects) = replay_report(&sheets);
    assert_eq!(defects, Vec::<String>::new());
    assert!(
        lines
            .iter()
            .any(|line| line == "owed.json: 0 rows, 0 defects"),
        "{lines:#?}"
    );
    assert!(
        lines
            .iter()
            .any(|line| line.starts_with(&format!("owed {}: owed.json waits for ", owed.policy))),
        "{lines:#?}"
    );
    let unnamed = format!(
        r#"{{"recorded_from": "", "policy": "{}", "rows": []}}"#,
        owed.policy
    );
    let (_, defects) = replay_sheet(&unnamed, "owed.json");
    assert!(
        matches!(defects.as_slice(), [one] if one.contains("no commit")),
        "{defects:#?}"
    );
}

#[test]
fn the_classic_pair_index_rows_replay_verdict_for_verdict_and_list_for_list() {
    let (rows, defects) = replay_sheet(classic::pair_index::INLINE, "the inline rows");
    assert!(rows >= 8, "{rows} inline rows");
    assert!(defects.is_empty(), "{defects:#?}");
}

/// Check the refusal only if the verdicts match for that wire and mode, even if partners differ.
#[test]
fn a_pair_rows_refusal_is_held_to_the_rows_own_keys_and_verdicts() {
    let refused = "pair-no-shared-transport-is-refused";
    let defects_of = |change: &dyn Fn(&mut Value)| {
        let inline = classic::pair_index::INLINE;
        let mut sheet: Value = serde_json::from_str(inline).expect("the inline sheet");
        let rows = sheet.get_mut("rows").and_then(Value::as_array_mut);
        let row = rows
            .expect("its rows")
            .iter_mut()
            .find(|row| row.get("name").and_then(Value::as_str) == Some(refused));
        change(row.expect("the row of that name"));
        let (_, defects) = replay_sheet(&sheet.to_string(), "sheet");
        defects
    };
    let fails = |places: &[&str], defects: Vec<String>| {
        let named = |found: &String, place: &str| found.contains(refused) && found.contains(place);
        let mut each = defects.iter().zip(places);
        assert!(
            defects.len() == places.len() && each.all(|(found, place)| named(found, place)),
            "{places:?}: {defects:#?}"
        );
    };
    let set = |row: &mut Value, at: &str, to: Value| {
        *row.pointer_mut(at).expect("a place of the row") = to;
    };
    let push = |row: &mut Value, at: &str, entry: &str| {
        let list = row.pointer_mut(at).and_then(Value::as_array_mut);
        list.expect("a list of the row").push(Value::from(entry));
    };
    let twice = |row: &mut Value, at: &str| {
        let list = row.pointer_mut(at).and_then(Value::as_array_mut);
        let list = list.expect("a list of the row");
        let first = list.first().cloned().expect("its first entry");
        list.push(first);
    };
    let (strict, off) = ("/outcome/grpc/strict", "/outcome/grpc/off");
    let strict_replay = "grpc/strict: recorded Outcome";
    let strict_refusal = "grpc/strict: the refusal recorded is";
    let off_replay = "grpc/off: recorded Outcome";
    let off_refusal = "grpc/off: the refusal recorded is";
    // No verdict names a version mismatch and no decode has the added key.
    let words = format!("{strict}/refusal/mismatches");
    let wordier = defects_of(&|row| push(row, &words, "version"));
    fails(&[strict_refusal], wordier);
    let keys = format!("{strict}/refusal/decode");
    let keyed = defects_of(&|row| push(row, &keys, "zeta/tx-c/?"));
    fails(&[strict_refusal], keyed);
    let refusal = format!("{strict}/refusal");
    let silent = defects_of(&|row| set(row, &refusal, Value::Null));
    fails(&[strict_refusal], silent);
    // Pairing is possible with checks off, so the strict refusal would be spurious.
    let unrefused = format!("{off}/refusal");
    let spurious = defects_of(&|row| {
        let stated = row.pointer(&refusal).cloned();
        set(row, &unrefused, stated.expect("the strict refusal"));
    });
    fails(&[off_refusal], spurious);
    let verdict = format!("{strict}/verdicts/0/0");
    let misread = defects_of(&|row| set(row, &verdict, Value::from("version")));
    fails(&[strict_replay], misread);
    let matrix = format!("{off}/verdicts");
    let unread = defects_of(&|row| set(row, &matrix, Value::Array(Vec::new())));
    fails(&[off_replay], unread);
    let partner = format!("{off}/partners/0/0");
    let relisted = defects_of(&|row| set(row, &partner, Value::from(1)));
    fails(&[off_replay], relisted);
    let list = format!("{strict}/partners/0");
    let mislisted = defects_of(&|row| {
        set(row, &list, Value::from(vec![0]));
        set(row, &refusal, Value::Null);
    });
    fails(&[strict_replay, strict_refusal], mislisted);
    let doubled = |then: &dyn Fn(&mut Value)| {
        defects_of(&|row| {
            twice(row, "/prefills");
            for wire in ["grpc", "http"] {
                for mode in ["strict", "lenient", "off"] {
                    twice(row, &format!("/outcome/{wire}/{mode}/verdicts"));
                    twice(row, &format!("/outcome/{wire}/{mode}/partners"));
                }
            }
            then(row);
        })
    };
    // The refusal must list a shared prefill key only once.
    assert_eq!(doubled(&|_| ()), Vec::<String>::new());
    let key = format!("{strict}/refusal/prefill");
    let renamed = doubled(&|row| twice(row, &key));
    fails(&[strict_refusal], renamed);
    let cell = format!("{strict}/verdicts/1/0");
    let reworded = doubled(&|row| set(row, &cell, Value::from("version")));
    fails(&[strict_replay], reworded);
}

#[test]
fn an_owed_policy_with_no_sheet_is_a_defect_and_so_is_a_second_sheet() {
    let sheet = |owed: &OwedSheet, rows: usize, name: &str| {
        let rows = vec!["{}"; rows].join(", ");
        let policy = owed.policy;
        let text =
            format!(r#"{{"recorded_from": "a commit", "policy": "{policy}", "rows": [{rows}]}}"#);
        (name.to_string(), text)
    };
    let mut sheets: Vec<(String, String)> = OWED_SHEETS
        .iter()
        .map(|owed| sheet(owed, owed.rows, owed.policy))
        .collect();
    assert_eq!(owed_sheet_defects(&sheets), Vec::<String>::new());
    let Some(first) = OWED_SHEETS.first() else {
        return;
    };
    let mut grown = sheets.clone();
    if let Some(one) = grown.first_mut() {
        *one = sheet(first, first.rows + 1, first.policy);
    }
    let defects = owed_sheet_defects(&grown);
    let counted = format!(
        "the sheet of {} holds {} rows, its entry counts {}",
        first.policy,
        first.rows + 1,
        first.rows
    );
    assert_eq!(defects, [counted]);
    sheets.push(sheet(first, first.rows, "again.json"));
    let defects = owed_sheet_defects(&sheets);
    let twice = format!("2 sheets of {}", first.policy);
    assert!(
        matches!(defects.as_slice(), [one] if one.starts_with(&twice)),
        "{defects:#?}"
    );
    sheets.retain(|(name, _)| name != first.policy && name != "again.json");
    let defects = owed_sheet_defects(&sheets);
    let none = format!("no sheet of {}", first.policy);
    assert!(
        matches!(defects.as_slice(), [one] if one.starts_with(&none)),
        "{defects:#?}"
    );
}

#[test]
fn a_copied_row_is_held_to_the_sheets_row_of_its_name() {
    let inline = classic::manual::INLINE;
    assert_eq!(
        copied_row_defects(inline, inline, "sheet"),
        Vec::<String>::new()
    );
    let defect_of = |change: &dyn Fn(&mut Vec<Value>)| {
        let mut sheet: Value = serde_json::from_str(inline).expect("the inline sheet");
        change(
            sheet
                .get_mut("rows")
                .and_then(Value::as_array_mut)
                .expect("its rows"),
        );
        let mut defects = copied_row_defects(inline, &sheet.to_string(), "sheet");
        assert_eq!(defects.len(), 1, "{defects:#?}");
        defects.remove(0)
    };
    fn outcome<'a>(rows: &'a mut [Value], kind: &str) -> &'a mut Value {
        rows.iter_mut()
            .find_map(|row| row.get_mut("outcome")?.get_mut(kind))
            .expect("a row of that outcome")
    }
    assert!(defect_of(&|rows| drop(rows.remove(0))).contains("is on no sheet"));
    assert!(defect_of(&|rows| {
        let row = rows.first_mut().and_then(Value::as_object_mut);
        row.expect("a row")
            .insert("a field the copy lacks".to_string(), Value::from(1));
    })
    .contains("other inputs"));
    assert!(defect_of(&|rows| {
        let picks = outcome(rows, "sequence").as_array_mut();
        picks.expect("its picks").push(Value::from(0));
    })
    .contains("the sheet Sequence"));
    assert!(defect_of(&|rows| {
        let drawn = outcome(rows, "counts");
        let draws = drawn.get("draws").and_then(Value::as_u64).expect("draws");
        *drawn.get_mut("draws").expect("draws") = Value::from(draws + 1);
    })
    .contains("the sheet Counts"));
    // Force a zero share on just one side of the comparison.
    assert!(defect_of(&|rows| {
        let drawn = outcome(rows, "counts");
        let draws = drawn.get("draws").and_then(Value::as_u64).expect("draws");
        let counts = drawn.get_mut("counts").and_then(Value::as_array_mut);
        let counts = counts.expect("its counts");
        let least = (0..counts.len())
            .min_by_key(|&i| counts.get(i).and_then(Value::as_u64))
            .expect("a worker");
        for (i, count) in counts.iter_mut().enumerate() {
            *count = Value::from(if i == least { draws } else { 0 });
        }
    })
    .contains("the sheet Counts"));
}

/// The renaming rule on [`Module`] applies to runtime names, transports and layout values.
#[test]
fn a_copied_pair_row_is_its_sheets_row_under_one_renaming() {
    let inline = classic::pair_index::INLINE;
    let held = classic::pair_index::copied_row_defects;
    assert_eq!(held(inline, inline, "sheet"), Vec::<String>::new());
    let renamed = inline
        .replace("tx-a", "m-first")
        .replace("tx-b", "n-second");
    assert_ne!(renamed, inline);
    assert_eq!(held(inline, &renamed, "sheet"), Vec::<String>::new());
    let defects_of = |sheet: &str| held(inline, sheet, "sheet");
    let edited = |change: &dyn Fn(&mut Vec<Value>)| {
        let mut sheet: Value = serde_json::from_str(inline).expect("the inline sheet");
        change(
            sheet
                .get_mut("rows")
                .and_then(Value::as_array_mut)
                .expect("its rows"),
        );
        sheet.to_string()
    };
    let one = |defects: Vec<String>| {
        assert_eq!(defects.len(), 1, "{defects:#?}");
        defects.into_iter().next().unwrap_or_default()
    };
    assert!(one(defects_of(&edited(&|rows| drop(rows.remove(0))))).contains("is on no sheet"));
    assert!(one(defects_of(&edited(&|rows| {
        let verdict = rows
            .first_mut()
            .and_then(|row| row.pointer_mut("/outcome/grpc/strict/verdicts/0/0"));
        *verdict.expect("the first verdict") = Value::from("version");
    })))
    .contains("under one renaming"));
    assert!(one(defects_of(&edited(&|rows| {
        let partners = rows
            .first_mut()
            .and_then(|row| row.pointer_mut("/outcome/grpc/strict/partners/0"))
            .and_then(Value::as_array_mut);
        partners
            .expect("the first partner list")
            .push(Value::from(9));
    })))
    .contains("under one renaming"));
    let merged = edited(&|rows| {
        let first = rows.first_mut().expect("a row");
        let text = first.to_string().replace("\"tx-a\"", "\"tx-b\"");
        *first = serde_json::from_str(&text).expect("a row again");
    });
    assert!(one(defects_of(&merged)).contains("under one renaming"));
    let swapped = inline
        .replace("tx-a", "tx-c")
        .replace("tx-b", "tx-a")
        .replace("tx-c", "tx-b");
    assert!(defects_of(&swapped)
        .iter()
        .all(|defect| defect.contains("under one renaming")));
    assert!(!defects_of(&swapped).is_empty());
}

#[test]
fn a_row_copied_whole_is_its_sheets_row_whole() {
    let inline = classic::sticky_rank::INLINE;
    assert_eq!(
        whole_row_defects(inline, inline, "sheet"),
        Vec::<String>::new()
    );
    let defect_of = |change: &dyn Fn(&mut Vec<Value>)| {
        let mut sheet: Value = serde_json::from_str(inline).expect("the inline sheet");
        change(
            sheet
                .get_mut("rows")
                .and_then(Value::as_array_mut)
                .expect("its rows"),
        );
        let mut defects = whole_row_defects(inline, &sheet.to_string(), "sheet");
        assert_eq!(defects.len(), 1, "{defects:#?}");
        defects.remove(0)
    };
    assert!(defect_of(&|rows| drop(rows.remove(0))).contains("is on no sheet"));
    let first = |rows: &mut Vec<Value>, field: &str| {
        let row = rows.first_mut().and_then(Value::as_object_mut);
        row.expect("the first row")
            .insert(field.to_string(), Value::from("another"));
    };
    assert!(defect_of(&|rows| first(rows, "name_of_an_input")).contains("is not the sheet's row"));
    assert!(defect_of(&|rows| first(rows, "outcome")).contains("is not the sheet's row"));
}

fn copied_sheets() -> Vec<(String, String)> {
    MODULES
        .iter()
        .map(|module| (format!("{}.json", module.policy), module.inline.to_string()))
        .collect()
}

#[test]
fn a_policy_with_no_sheet_is_a_defect_and_so_is_a_second_sheet() {
    let sheets = copied_sheets();
    let (of_sheet, unheld) = replay_sheets(&sheets);
    // The constraint decider's five inline rows are its entire sheet.
    let whole = format!("{}.json", classic::constraint_decider::POLICY);
    let floor = |name: &String| if *name == whole { 5 } else { 8 };
    assert!(
        sheets
            .iter()
            .zip(&of_sheet)
            .all(|((name, _), (rows, defects))| *rows >= floor(name) && defects.is_empty()),
        "{of_sheet:#?}"
    );
    assert_eq!(unheld, Vec::<String>::new());
    let first = MODULES.first().expect("a module").policy;
    let last = MODULES.last().expect("a module").policy;
    let (_, kept) = sheets.split_last().expect("a sheet a module");
    let (_, unheld) = replay_sheets(kept);
    assert!(
        matches!(unheld.as_slice(), [one] if one.starts_with(&format!("no sheet of {last}"))),
        "{unheld:#?}"
    );
    let mut twice = sheets.clone();
    twice.extend(sheets.first().cloned());
    let (_, unheld) = replay_sheets(&twice);
    assert!(
        matches!(unheld.as_slice(), [one] if one.starts_with(&format!("2 sheets of {first}"))),
        "{unheld:#?}"
    );
    let mut lacking = sheets.clone();
    for (_, text) in lacking.iter_mut().take(1) {
        let mut sheet: Value = serde_json::from_str(text).expect("the inline sheet");
        let rows = sheet.get_mut("rows").and_then(Value::as_array_mut);
        drop(rows.expect("its rows").remove(0));
        *text = sheet.to_string();
    }
    let (of_sheet, unheld) = replay_sheets(&lacking);
    assert_eq!(unheld, Vec::<String>::new());
    assert!(
        matches!(of_sheet.as_slice(), [(_, defects), others @ ..]
            if others.iter().all(|(_, none)| none.is_empty())
                && matches!(defects.as_slice(), [one] if one.contains("is on no sheet"))),
        "{of_sheet:#?}"
    );
}

#[test]
fn a_sheet_of_a_policy_no_module_replays_is_a_defect() {
    let stray = r#"{"recorded_from": "a commit", "policy": "no_such_policy", "rows": []}"#;
    let (rows, defects) = replay_sheet(stray, "stray.json");
    assert_eq!(rows, 0);
    assert!(
        matches!(defects.as_slice(), [one]
            if one == "stray.json: a sheet of no_such_policy, which no module replays"),
        "{defects:#?}"
    );
    let mut sheets = copied_sheets();
    sheets.push(("stray.json".to_string(), stray.to_string()));
    let (lines, defects) = replay_report(&sheets);
    assert!(
        lines
            .iter()
            .any(|line| line == "stray.json: 0 rows, 1 defects"),
        "{lines:#?}"
    );
    assert!(
        matches!(defects.as_slice(), [one] if one.contains("which no module replays")),
        "{defects:#?}"
    );
}

/// Here an empty offer despite ready encoders or an offer without items fails only the rule.
/// An unready encoder on offer or a permanent refusal despite a usable class fails both checks.
#[test]
fn an_encode_pair_row_is_held_to_the_rules_lists_and_the_decision() {
    let inline = classic::encode_pair::INLINE;
    let defects_of = |name: &str, change: &dyn Fn(&mut Value)| {
        let mut sheet: Value = serde_json::from_str(inline).expect("the inline sheet");
        let rows = sheet.get_mut("rows").and_then(Value::as_array_mut);
        let row = rows
            .expect("its rows")
            .iter_mut()
            .find(|row| row.get("name").and_then(Value::as_str) == Some(name));
        change(row.expect("the row of that name"));
        let (_, defects) = replay_sheet(&sheet.to_string(), "sheet");
        defects
    };
    let placed = "two-runtimes-the-items-go-to-the-encoders-of-the-pushing-pair";
    let unoffered = defects_of(placed, &|row| {
        let offered = row.pointer_mut("/outcome/sequence/0/placed/offered");
        *offered.expect("the offered encoders") = Value::Array(Vec::new());
    });
    assert!(
        matches!(unoffered.as_slice(), [one] if one.contains("was offered the encoders []")),
        "{unoffered:#?}"
    );
    let unready = defects_of(placed, &|row| {
        let open = row.pointer_mut("/encoders/1/open");
        *open.expect("the second encoder") = Value::from(false);
    });
    assert!(
        matches!(unready.as_slice(), [rule, decision]
            if rule.contains("of which [0] are ready")
                && decision.contains("replayed [0, 0, 0]")),
        "{unready:#?}"
    );
    let refused = "push-a-producer-and-a-consumer-on-two-connectors-are-refused";
    let served = defects_of(refused, &|row| {
        let connector = row.pointer("/encoders/0/connector").cloned();
        let of_prefill = row.pointer_mut("/prefills/0/connector");
        *of_prefill.expect("the prefill's connector") = connector.expect("the encoder's");
    });
    assert!(
        matches!(served.as_slice(), [rule, decision]
            if rule.contains("yet the class of prefill 0 holds encoder 0")
                && decision.contains("refused as ec_incompatible, replayed Pick(")),
        "{served:#?}"
    );
    let bare = "an-encoder-whose-runtime-states-no-handoff-serves-no-item";
    let read = defects_of(bare, &|row| {
        let offered = row.pointer_mut("/outcome/sequence/2/placed/offered");
        *offered.expect("the offered encoders") = Value::from(vec![0]);
    });
    assert!(
        matches!(read.as_slice(), [one] if one.contains("carries no item")),
        "{read:#?}"
    );
    // Conflicting handoff forms for one prefill runtime invalidate the row before replay.
    let two_forms = defects_of(placed, &|row| {
        let form = row.pointer_mut("/encoders/1/handoff");
        *form.expect("the second encoder's form") = Value::from("rendezvous");
    });
    assert_eq!(
        two_forms,
        [format!(
            "sheet: {placed}: the encoders of one runtime state two forms"
        )]
    );

    let held = classic::pair_index::copied_row_defects;
    assert_eq!(held(inline, inline, "sheet"), Vec::<String>::new());
    let renamed = inline.replace("\"sigma\"", "\"m-second\"");
    assert_ne!(renamed, inline);
    assert_eq!(held(inline, &renamed, "sheet"), Vec::<String>::new());
    let merged = inline.replace("\"sigma\"", "\"zeta\"");
    let defects = held(inline, &merged, "sheet");
    assert!(!defects.is_empty());
    assert!(defects
        .iter()
        .all(|defect| defect.contains("under one renaming")));
}

/// In the first row, either contract edit changes the prefill's class membership on every request.
/// In the second, removing the limit or changing the lent ring's walk moves only the first key.
#[test]
fn a_prepared_input_row_is_held_to_its_contracts_its_walk_and_its_limit() {
    let inline = classic::encode_pair::INLINE;
    let (_, unchanged) = replay_sheet(inline, "sheet");
    assert_eq!(unchanged, Vec::<String>::new(), "the copied rows replay");
    let defects_of = |name: &str, change: &dyn Fn(&mut Value)| {
        let mut sheet: Value = serde_json::from_str(inline).expect("the inline sheet");
        let rows = sheet.get_mut("rows").and_then(Value::as_array_mut);
        let row = rows
            .expect("its rows")
            .iter_mut()
            .find(|row| row.get("name").and_then(Value::as_str) == Some(name));
        change(row.expect("the row of that name"));
        let (_, defects) = replay_sheet(&sheet.to_string(), "sheet");
        defects
    };
    let naming = |defects: &[String], words: &str| {
        let named = defects.iter().filter(|defect| defect.contains(words));
        named.count()
    };

    let classed = "prepared-a-prefill-is-offered-the-encoders-of-its-contract";
    let joined = defects_of(classed, &|row| {
        let contract = row.pointer("/prefills/0/contract").cloned();
        let of_encoder = row.pointer_mut("/encoders/1/contract");
        *of_encoder.expect("the second encoder's contract") = contract.expect("the prefill's");
    });
    let wider = "was offered the encoders [0, 2]; its class holds [0, 1, 2]";
    assert_eq!(naming(&joined, wider), 3, "{joined:#?}");
    let left = defects_of(classed, &|row| {
        let contract = row.pointer("/encoders/1/contract").cloned();
        let of_prefill = row.pointer_mut("/prefills/0/contract");
        *of_prefill.expect("the prefill's contract") = contract.expect("the second encoder's");
    });
    let other = "was offered the encoders [0, 2]; its class holds [1]";
    assert_eq!(naming(&left, other), 3, "{left:#?}");
    let on_the_one = "of the offered [0, 2], replayed [1]";
    assert!(naming(&left, on_the_one) >= 3, "{left:#?}");

    // Each encoder holds two requests under a ceiling of three. Encoder 1 is at its own
    // limit, so the first key passes to the next encoder in the recorded walk.
    let limited = "prepared-an-owner-at-its-own-limit-is-passed";
    let moved = |to: u32| {
        format!(
            "sheet: {limited}: on a ring lent for the items: request 0: the encoders [2] of the offered [0, 1, 2], replayed [{to}]"
        )
    };
    let unlimited = defects_of(limited, &|row| {
        let encoder = row.pointer_mut("/encoders/1");
        let encoder = encoder.and_then(Value::as_object_mut);
        let limit = encoder.expect("the second encoder").remove("limit");
        assert_eq!(limit, Some(Value::from(2)));
    });
    assert_eq!(unlimited, [moved(1)]);
    let walked = defects_of(limited, &|row| {
        let walk = row.pointer_mut("/outcome/sequence/0/placed/walks/0");
        let walk = walk.expect("the first key's walk");
        assert_eq!(*walk, Value::from(vec![1, 2, 0]));
        *walk = Value::from(vec![1, 0, 2]);
    });
    assert_eq!(walked, [moved(0)]);
}

#[test]
fn a_sheet_that_names_no_commit_is_a_defect() {
    let mut sheet: Value = serde_json::from_str(classic::manual::INLINE).expect("the inline sheet");
    let (rows, defects) = replay_sheet(&sheet.to_string(), "manual.json");
    assert!(rows >= 8, "{rows} inline rows");
    assert_eq!(defects, Vec::<String>::new(), "the copied sheet names one");
    *sheet.get_mut("recorded_from").expect("its commit") = Value::from("");
    let (unnamed, defects) = replay_sheet(&sheet.to_string(), "manual.json");
    assert_eq!(unnamed, rows, "every row replays all the same");
    assert_eq!(
        defects,
        ["manual.json: no commit the rows were recorded from"]
    );
}

#[test]
fn every_json_file_of_the_directory_is_a_sheet_to_answer_for() {
    let dir = tempfile::tempdir().expect("a scratch directory");
    let write = |name: &str, text: &str| {
        fs::write(dir.path().join(name), text).expect("a file is written");
    };
    for (name, text) in copied_sheets() {
        write(&name, &text);
    }
    write("README.md", "how the rows are recorded");
    write("rows.txt", "no sheet: not a json file");
    let (lines, defects) = replay_report(&sheets_under(dir.path()));
    assert_eq!(lines.len(), 2 * MODULES.len(), "{lines:#?}");
    assert_eq!(defects, Vec::<String>::new());

    write(
        "stray.json",
        r#"{"recorded_from": "a commit", "policy": "no_such_policy", "rows": []}"#,
    );
    write("a_second_name.json", classic::manual::INLINE);
    write("broken.json", "no sheet");
    let sheets = sheets_under(dir.path());
    let names: Vec<&str> = sheets
        .iter()
        .filter_map(|(path, _)| Path::new(path).file_name()?.to_str())
        .collect();
    assert_eq!(
        names,
        [
            "a_second_name.json",
            "all_vetoed.json",
            "broken.json",
            "bucket.json",
            "cache_aware.json",
            "constraint-decider.json",
            "context-window.json",
            "encode_pair.json",
            "least_load.json",
            "manual.json",
            "media-refs.json",
            "minimum_tokens.json",
            "overload.json",
            "pair-bound.json",
            "pair-index.json",
            "pair-named.json",
            "pair-runtime.json",
            "pair-select.json",
            "pair-sticky.json",
            "power_of_two.json",
            "prefix_hash.json",
            "retry-wire.json",
            "ruled-pair-turns.json",
            "ruled-turns.json",
            "sticky-families.json",
            "sticky_override.json",
            "sticky_rank.json",
            "stray.json",
        ]
    );
    let (_, defects) = replay_report(&sheets);
    assert_eq!(defects.len(), 3, "{defects:#?}");
    for refused in [
        "2 sheets of manual",
        "broken.json is not a sheet of rows",
        "stray.json: a sheet of no_such_policy, which no module replays",
    ] {
        assert!(
            defects.iter().any(|defect| defect.contains(refused)),
            "{refused}: {defects:#?}"
        );
    }
}

#[test]
fn the_report_holds_a_line_a_sheet_a_line_a_module_and_every_defect() {
    let sheets = copied_sheets();
    // Derive expectations in table order so adding a module needs no test change.
    let counted: Vec<(&str, usize)> = MODULES
        .iter()
        .map(|module| {
            let (rows, _) = replay_sheet(module.inline, "the inline rows");
            (module.policy, rows)
        })
        .collect();
    let (first, _) = *counted.first().expect("a module");
    let (last, kept_counted) = counted.split_last().expect("a module");
    let manual_at = counted
        .iter()
        .position(|(policy, _)| *policy == "manual")
        .expect("the manual module");
    let lines_with = |found: usize| -> Vec<String> {
        let of = |at: usize| if at == manual_at { found } else { 0 };
        let sheet_lines = counted
            .iter()
            .enumerate()
            .map(|(at, (policy, rows))| format!("{policy}.json: {rows} rows, {} defects", of(at)));
        let policy_lines = counted.iter().enumerate().map(|(at, (policy, rows))| {
            format!("policy {policy}: {rows} rows, {} defects", of(at))
        });
        sheet_lines.chain(policy_lines).collect()
    };
    let (lines, defects) = replay_report(&sheets);
    assert_eq!(lines, lines_with(0));
    assert_eq!(defects, Vec::<String>::new());

    let (_, kept) = sheets.split_last().expect("a sheet a module");
    let (lines, defects) = replay_report(kept);
    let mut expected: Vec<String> = kept_counted
        .iter()
        .map(|(policy, rows)| format!("{policy}.json: {rows} rows, 0 defects"))
        .collect();
    expected.extend(
        kept_counted
            .iter()
            .map(|(policy, rows)| format!("policy {policy}: {rows} rows, 0 defects")),
    );
    expected.push(format!("policy {}: no sheet", last.0));
    assert_eq!(lines, expected);
    assert!(
        matches!(defects.as_slice(), [one] if one.starts_with(&format!("no sheet of {}", last.0))),
        "{defects:#?}"
    );

    let mut twice = sheets.clone();
    twice.extend(sheets.first().cloned());
    let (lines, defects) = replay_report(&twice);
    assert_eq!(
        lines.get(twice.len()).map(String::as_str),
        Some(format!("policy {first}: 2 sheets").as_str())
    );
    assert!(
        matches!(defects.as_slice(), [one] if one.starts_with(&format!("2 sheets of {first}"))),
        "{defects:#?}"
    );

    let mut broken = sheets.clone();
    broken.push(("broken.json".to_string(), "no sheet".to_string()));
    let (lines, defects) = replay_report(&broken);
    assert_eq!(
        lines.get(sheets.len()).map(String::as_str),
        Some("broken.json: 0 rows, 1 defects")
    );
    assert!(
        matches!(defects.as_slice(), [one] if one.starts_with("broken.json is not a sheet of rows")),
        "{defects:#?}"
    );

    let mut changed = sheets.clone();
    let manual_sheet = |(name, _): &&mut (String, String)| name == "manual.json";
    for (_, text) in changed.iter_mut().filter(manual_sheet) {
        let mut sheet: Value = serde_json::from_str(text).expect("the inline sheet");
        let rows = sheet.get_mut("rows").and_then(Value::as_array_mut);
        let pick = rows
            .expect("its rows")
            .iter_mut()
            .find_map(|row| row.get_mut("outcome")?.get_mut("sequence")?.get_mut(0))
            .expect("a sequence row");
        *pick = Value::from(pick.as_u64().expect("a pick") + 1);
        *text = sheet.to_string();
    }
    let (lines, defects) = replay_report(&changed);
    assert!(
        defects
            .iter()
            .any(|defect| defect.contains("recorded Sequence"))
            && defects
                .iter()
                .all(|defect| defect.starts_with("manual.json")),
        "{defects:#?}"
    );
    assert_eq!(lines, lines_with(defects.len()));
}

/// A clean report with zero rows for any registered policy must still fail.
#[test]
#[expect(
    clippy::print_stdout,
    reason = "the per-sheet counts are the replay's report"
)]
fn every_recorded_classic_row_replays() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/classic/sheets");
    let sheets = sheets_under(&dir);
    assert!(!sheets.is_empty(), "no sheets under {}", dir.display());
    let (lines, defects) = replay_report(&sheets);
    for line in &lines {
        println!("{line}");
    }
    assert!(defects.is_empty(), "{defects:#?}");
    let owed = owed_sheet_defects(&sheets);
    assert!(owed.is_empty(), "{owed:#?}");
    let policies: Vec<&String> = lines
        .iter()
        .filter(|line| line.starts_with("policy "))
        .collect();
    assert_eq!(policies.len(), MODULES.len(), "{lines:#?}");
    assert!(
        policies.iter().all(|line| !line.contains(": 0 rows, ")),
        "a policy replayed no row: {lines:#?}"
    );
}
