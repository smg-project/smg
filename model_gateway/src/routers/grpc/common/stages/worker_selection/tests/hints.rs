//! Grand Central and the classic policy must agree on media references with per-item hints.
//! Both must match the two hinted rows in the media sheet Grand Central replays. Across
//! pipeline pins and retry wires, only workers that apply hints may receive hinted requests.
//! A refusal records status, code, message and whether Retry-After is present.
//! Placements record the set of workers observed, regardless of frequency.
//!
//! For the other pools the sheet has no hinted answers, so compare the two policies directly.

use std::fs;

use serde_json::Value;

use super::super::classic_hard_demand_rows::{
    hinted_rows, media_pools_asked_hinted, recorded, Placer,
};

/// The hints-specific 400 when workers can take the references but none applies hints.
const HINTS_NOT_APPLIED: &str = "multimodal_hint_unsupported_in_worker_mode";

fn list<'a>(of: &'a Value, key: &str) -> &'a [Value] {
    of[key].as_array().map_or(&[][..], Vec::as_slice)
}

fn kept_sheet() -> Value {
    let text = fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../crates/grand_central/tests/classic/sheets/media_refs.json"
    ))
    .expect("the checked-in sheet");
    serde_json::from_str(&text).expect("a sheet")
}

/// For hinted requests, return the indices of recipients that do not apply hints,
/// the number of requests placed and the number refused with the hints-specific 400.
fn hinted_answers(row: &Value) -> (Vec<u64>, usize, usize) {
    let workers = list(row, "workers");
    let (mut strays, mut placed, mut refused) = (Vec::new(), 0, 0);
    for (request, answer) in list(row, "requests").iter().zip(list(row, "answers")) {
        if request["hints"] != true {
            continue;
        }
        if let Some(places) = answer["placed"].as_array() {
            placed += 1;
            let places = places.iter().filter_map(Value::as_u64);
            strays.extend(places.filter(|&at| workers[at as usize]["applies_hints"] != true));
        }
        let refusal = &answer["refused"];
        if refusal["status"] == 400 && refusal["code"] == HINTS_NOT_APPLIED {
            refused += 1;
        }
    }
    (strays, placed, refused)
}

#[tokio::test]
async fn grand_central_answers_a_hinted_request_as_the_sheet_holds_it() {
    let sheet = kept_sheet();
    let rows = hinted_rows();
    assert_eq!(rows.len(), 2, "the two rows of a hinted request");
    assert_ne!(rows[0].name(), rows[1].name(), "two rows, each once");
    let (mut placed, mut refused) = (0, 0);
    for row in &rows {
        let name = row.name();
        let kept = sheet["rows"]
            .as_array()
            .and_then(|kept| kept.iter().find(|kept| kept["name"] == name))
            .unwrap_or_else(|| panic!("the sheet holds no row {name}"));
        let classic = recorded(row, Placer::Classic).await;
        assert_eq!(&classic, kept, "{name}: by the gateway's own policy");
        let engine = recorded(row, Placer::Engine).await;
        assert_eq!(&engine, kept, "{name}: with Grand Central on");

        let (strays, here, refusals) = hinted_answers(kept);
        assert!(
            strays.is_empty(),
            "{name}: placed on {strays:?}, which apply no hints"
        );
        placed += here;
        refused += refusals;
    }
    assert!(
        placed > 0 && refused > 0,
        "{placed} hinted requests placed and {refused} refused: the rows hold both answers"
    );
}

fn answers_with(row: &Value, key: &str) -> usize {
    let answers = list(row, "answers");
    answers.iter().filter(|kept| !kept[key].is_null()).count()
}

/// With both eligible workers over threshold, 48 steering draws miss one with probability 2^-47.
#[tokio::test]
async fn grand_central_answers_a_hinted_request_over_each_media_pool_as_the_gateway_does() {
    let rows = media_pools_asked_hinted();
    let sheet = kept_sheet();
    let kept = list(&sheet, "rows");
    let pools = kept.len();
    assert!(pools > 2, "the pools of the media sheet");
    assert_eq!(rows.len(), 2 * pools, "each pool of the sheet, twice");
    let (mut placed, mut refused) = (0, 0);
    let (mut down, mut over) = (false, false);
    for (at, row) in rows.iter().enumerate() {
        let name = row.name();
        let classic = recorded(row, Placer::Classic).await;
        let engine = recorded(row, Placer::Engine).await;
        assert_eq!(engine, classic, "{name} (pool {at}): with Grand Central on");
        let asked = list(&classic, "requests");
        let pins: Vec<_> = asked
            .iter()
            .map(|request| request["references"].as_str())
            .collect();
        assert!(
            pins == [Some("any"), Some("only"), Some("never")]
                && asked.iter().all(|request| request["hints"] == true),
            "{name} (pool {at}): a hinted request under each pin, not {pins:?}"
        );
        // Each sheet row yields its pool, then a copy with mm_item_hints on every worker.
        let stated = &kept[at / 2];
        assert_eq!(stated["name"], name, "pool {at}: in the sheet's order");
        let workers = list(&classic, "workers");
        let labelled = |worker: &Value| worker["mm_item_hints"] == "true";
        if at % 2 == 0 {
            assert_eq!(
                classic["workers"], stated["workers"],
                "{name} (pool {at}): the pool as its row states it"
            );
        } else {
            assert!(
                workers.iter().all(labelled),
                "{name} (pool {at}): the hints' label on every worker"
            );
        }
        down |= workers.iter().any(|worker| worker["state"] == "down");
        over |= workers.iter().any(|worker| worker["state"] == "over");
        placed += answers_with(&classic, "placed");
        refused += answers_with(&classic, "refused");
    }
    assert!(
        down && over,
        "a pool with a worker down, and one with a worker over"
    );
    assert!(
        placed > 0 && refused > 0,
        "{placed} hinted requests placed and {refused} refused: the pools give both answers"
    );
}
