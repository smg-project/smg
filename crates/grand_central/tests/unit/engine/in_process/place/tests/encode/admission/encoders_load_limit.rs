//! Encoder reports steer requests with media without holding the pair.

use std::{collections::HashMap, time::Duration};

use serde_json::{json, Value};
use smg_worker::{load::state::one_rank_load_reqs_only, worker::WorkerLoadResponse};

use super::{
    admitted::{admitting, by_turns, counted, load_limited},
    *,
};
use crate::{
    document::spec::ProfileNames,
    engine::{
        framework::admission::LoadLimits,
        in_process::task::tests::{monitor, publish_reports, settle},
    },
    tracking::lease::Side,
};

/// One item, under a key its host holds as a fingerprint.
const KEYS: [Identity<'static>; 1] = [Identity::hashed(1)];

/// One report an encoder of the rig's third list: the encoder at each
/// place with that many requests waiting, sampled now.
pub(super) fn queued(waiting: &[i32]) -> HashMap<String, WorkerLoadResponse> {
    let sampled_at = Some(tokio::time::Instant::now().into_std());
    let report = |&waiting| WorkerLoadResponse {
        sampled_at,
        ..one_rank_load_reqs_only(waiting, 0.0, 0.0)
    };
    let stated = waiting.iter().map(report).enumerate();
    let named = |(at, report)| (format!("http://encoder-{at}:8000"), report);
    stated.map(named).collect()
}

/// Two load limits: the prefills' counts sends against a limit no case
/// reaches, and the encoders' reads the requests that wait at each
/// encoder, four an encoder.
fn gated() -> Value {
    load_limited(json!({
        "prefill": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
        "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
    }))
}

/// An engine whose first binding names an admission of those two load limits
/// ([`gated`]), under a view that reads a report for fifteen seconds.
fn gating() -> &'static InProcess {
    let mut document = by_turns();
    document.view.max_report_age_ms = Some(15_000);
    admitting(document, gated())
}

/// [`gating`]'s admission under another model's name. A copy of the stock
/// binding, and of each profile it names, stands ahead of the stock one
/// under the model `model-b` and names the admission. The stock binding
/// names none: no load limit that a request of the rig's model reads counts an
/// encoder.
fn gating_another_model() -> &'static InProcess {
    let mut document = by_turns();
    document.view.max_report_age_ms = Some(15_000);
    let mut other = document.bindings[0].clone();
    "model-b".clone_into(&mut other.matcher.model);
    let Some(ProfileNames::Sides(sides)) = &mut other.profile else {
        panic!("expected profiles by side");
    };
    for (side, live) in sides {
        let copy = format!("{side}-of-model-b");
        let profile = document.profiles[&*live].clone();
        document.profiles.insert(copy.clone(), profile);
        *live = copy;
    }
    document.bindings.insert(0, other);
    admitting(document, gated())
}

/// Each load limit of `engine` as a reader is told it: its use, its ceiling and
/// the workers it counts.
fn load_limits_of(engine: &InProcess) -> Vec<(f64, f64, u32)> {
    let mut load_limits = Vec::new();
    engine.admission_load_limits(|load_limit| {
        load_limits.push((load_limit.used, load_limit.ceiling, load_limit.workers));
    });
    load_limits
}

/// One request of the band -100 over the lists of `three`, with `encode`
/// its items, placed and sent to both sides of its pair.
fn sent<'a>(
    engine: &'static InProcess,
    three: &'a Three,
    said: Said<'a>,
    encode: Option<EncodeItems<'static>>,
) -> Result<Placement<'a>, Unplaced> {
    let request = PlaceRequest {
        priority: -100,
        encode,
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(three.lists(said)))
    };
    let mut placement = engine.place(&request)?;
    placement.sent(Side::Prefill);
    placement.sent(Side::Decode);
    Ok(placement)
}

#[test]
fn each_side_uses_both_limits_of_its_own_pool() {
    let mut document = by_turns();
    document.view.max_report_age_ms = Some(15_000);
    for profile in document.profiles.values_mut() {
        profile.filter = vec!["healthy".into(), "has-capacity".into()];
    }
    let limits = |queued: u32, kv: u32| {
        json!([
            { "limit": queued, "metrics": [{ "name": "load.queued" }] },
            { "limit": kv, "metrics": [{ "name": "load.active_kv_permille" }] }
        ])
    };
    let roles = json!({
        "prefill": limits(4, 500), "decode": limits(3, 800), "encode": limits(2, 1000)
    });
    let engine = admitting(document, json!({ "load_limits": roles }));
    let three = Three::of([5; 3], |_, _| false);
    let samples = [(4, 0.0), (3, 0.2), (2, 0.5), (1, 0.8), (0, 1.0)];
    let mut loads = HashMap::new();
    for role in ["prefill", "decode", "encoder"] {
        for (at, (waiting, kv)) in samples.into_iter().enumerate() {
            let url = format!("http://{role}-{at}:8000");
            loads.insert(url, one_rank_load_reqs_only(waiting, kv, 0.0));
        }
    }
    publish_reports(engine, &loads);
    let item = EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    };
    for _ in 0..3 {
        let placed = sent(engine, &three, (&[PLAIN; 5], &[1; 5]), Some(item)).expect("room");
        assert_eq!(three.places(&placed), (1, 2, vec![3]));
    }
    assert_eq!(counted(engine), (0, 0));
}

#[tokio::test(start_paused = true)]
async fn a_report_limit_on_encoders_counts_no_would_hold() {
    let engine = gating();
    let three = Three::of([2, 2, 1], |_, _| false);
    let said: Said<'_> = (&[PLAIN; 1], &[1; 2]);
    publish_reports(engine, &queued(&[3]));
    let item = EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    };

    let first = sent(engine, &three, said, Some(item)).expect("a placement");
    assert_eq!(first.encoders.workers().len(), 1, "the item's encoder");
    assert_eq!(counted(engine), (1, 0), "three wait where four fit");
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2), (3.0, 4.0, 1)],
        "the encoders' load limit reads their reports, and no send"
    );

    tokio::time::advance(Duration::from_millis(1)).await;
    publish_reports(engine, &queued(&[5]));
    assert_eq!(load_limits_of(engine)[1], (5.0, 4.0, 1));
    let second = sent(engine, &three, said, Some(item)).expect("placed at once");
    assert_eq!(counted(engine), (2, 0), "the encoder is overloaded");
    let bare = sent(engine, &three, said, None).expect("placed at once");
    assert!(bare.encoders.workers().is_empty(), "no item: no encoder");
    assert_eq!(counted(engine), (3, 0), "no item needs it");

    tokio::time::advance(Duration::from_millis(1)).await;
    publish_reports(engine, &queued(&[1]));
    let third = sent(engine, &three, said, None).expect("a placement");
    assert_eq!(counted(engine), (4, 0), "the load limit reopened");
    assert_eq!(
        load_limits_of(engine)[1],
        (1.0, 4.0, 1),
        "four requests were placed, and none added a part"
    );
    drop((first, second, bare, third));
}

/// A request that lends three lists has the encoders' list asked, with an
/// item or with none. Three lists with no item take the pair's road, which
/// asks the pair's two lists alone: the placing call asks the third ahead
/// of it. So the first request of a model, which states no item, is judged
/// over the encoders it lends.
#[tokio::test(start_paused = true)]
async fn a_request_with_no_item_has_the_encoders_list_asked() {
    let engine = gating();
    let three = Three::of([2, 2, 2], |_, _| false);
    let said: Said<'_> = (&[PLAIN; 2], &[1; 2]);
    let (_feed, channel) = monitor(&queued(&[3, 2]));
    engine.set_loads(channel);
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let task = tokio::spawn(engine.run());
    settle().await;
    assert!(
        load_limits_of(engine).is_empty(),
        "no load limit ahead of a first ask"
    );

    let bare = sent(engine, &three, said, None).expect("a placement");
    assert_eq!(
        load_limits_of(engine)[1],
        (5.0, 8.0, 2),
        "both encoders stand in the load limit's pool"
    );
    assert_eq!(counted(engine), (1, 0), "judged over the encoders it lends");
    drop(bare);
    task.abort();
}

/// A model with no encoder at all: its encoders' load limit counts no worker,
/// and closes nothing. A request with no item needs no encoder: it is
/// judged by its pair's load limits alone, and passes, whether it states no
/// items or a list of none. A request with an item passes its admission
/// too, and is placed nowhere: its decision finds no encoder.
#[test]
fn a_model_with_no_encoder_has_its_encoders_load_limit_close_nothing() {
    let engine = gating();
    let three = Three::of([2, 2, 0], |_, _| false);
    let said: Said<'_> = (&[], &[1; 2]);
    let bare = sent(engine, &three, said, None).expect("a pair needs no encoder");
    assert_eq!(
        load_limits_of(engine)[1],
        (0.0, 0.0, 0),
        "nobody is counted"
    );
    assert_eq!(
        counted(engine),
        (1, 0),
        "a load limit of the encoders that counts nobody closes nothing"
    );
    let empty = Some(EncodeItems::default());
    let listed = sent(engine, &three, said, empty).expect("no item: no encoder");
    assert!(listed.encoders.workers().is_empty(), "nobody encodes");
    assert_eq!(counted(engine), (2, 0), "a list of no items is no item");
    let item = EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    };
    let unplaced = sent(engine, &three, said, Some(item)).map(drop);
    assert!(unplaced.is_err(), "no encoder for its item: {unplaced:?}");
    assert_eq!(
        counted(engine),
        (3, 0),
        "it passes to the decision that sheds it"
    );
    drop((bare, listed));
}

/// Three lists with no item ask no encoders' list where the request has
/// no load limit of the `encode` role, whatever another admission of the
/// document writes. The prefills' list says so from its first request on,
/// which asks the encoders' list still. Behind it a new list of the
/// encoders is asked nothing.
#[test]
fn a_request_that_reads_no_load_limit_of_the_encoders_asks_no_list_of_theirs() {
    let engine = gating_another_model();
    let mut three = Three::of([2, 2, 2], |_, _| false);
    let said: Said<'_> = (&[PLAIN; 2], &[1; 2]);
    let asked = |three: &Three| {
        let own = engine.loaded();
        let encoders = own.members_of(three.published[2].lent());
        encoders.load_limits[LoadLimits::ENCODERS].get().is_some()
    };
    drop(sent(engine, &three, said, None).expect("a placement"));
    assert!(asked(&three), "a list's first request asks");

    let encoders = Arc::clone(&three.workers[2]);
    three.published[2] = PublishedList::with_facts(encoders, |_| FixedFacts::default());
    assert!(!asked(&three), "a new list of the encoders");
    drop(sent(engine, &three, said, None).expect("a placement"));
    assert!(
        !asked(&three),
        "no load limit of the request reads the encode role"
    );
}

/// A host that lends a pair's two lists lends no list of the encoders: the
/// load limit's pool was never asked, and the load limit closes nothing.
/// The pair is judged by its own lines alone.
#[test]
fn a_pair_whose_host_lends_no_encoders_list_is_judged_by_its_own_load_limits() {
    let engine = gating();
    let three = Three::of([2, 2, 1], |_, _| false);
    let said: Said<'_> = (&[PLAIN; 1], &[1; 2]);
    let pair = three.lists(said).pair;
    let request = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    let placed = engine.place(&request).expect("a placement");
    assert_eq!(
        load_limits_of(engine)[1],
        (0.0, 0.0, 0),
        "no encoder was listed"
    );
    assert_eq!(
        counted(engine),
        (1, 0),
        "a load limit whose pool no list stands for closes nothing"
    );
    drop(placed);
}
