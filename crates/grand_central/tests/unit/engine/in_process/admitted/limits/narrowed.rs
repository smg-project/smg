//! For placements here, a token charge requires a whole decision and a lease to retain the
//! charge for settlement. Bindings outside that admission keep their usual placement and
//! lease rules, even with shared profiles. A request limit can still precede a pick or draw.

use super::*;
use crate::engine::framework::admission::booked::tests::charged;

/// `free` shares the token-limited binding's profiles and has no admission unless given `limits`.
fn beside(document: PolicySpec, limits: Option<Value>) -> PolicySpec {
    let tokens = json!([{ "by": "admission", "tokens_per_minute": 600 }]);
    let mut document = limiting(document, 1, tokens);
    let mut free = document.bindings[0].clone();
    free.matcher.model = "free".into();
    free.admission = None;
    if let Some(limits) = limits {
        let written = json!({ "rate_limits": limits });
        let counted: Admission = serde_json::from_value(written).expect("a well-formed admission");
        document.admissions.insert("counted".to_owned(), counted);
        free.admission = Some("counted".to_owned());
    }
    document.bindings.insert(0, free);
    document
}

fn requests() -> Value {
    json!([{ "by": "admission", "requests_per_minute": 600 }])
}

/// Compare with a fresh engine's starting value. Single requests can reserve lease IDs in batches.
fn leased(engine: &InProcess) -> u64 {
    engine.leases.0.load(Ordering::Relaxed)
}

/// The requests that `engine` keeps the word of a charge for.
fn words(engine: &InProcess) -> usize {
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted();
    charged(admitted.expect("an admission is on"))
}

/// Assumes one limit on the named admission.
fn passed(engine: &InProcess, name: &str) -> u64 {
    let counted = capped_of(engine);
    let of = counted.iter().find(|(admission, ..)| admission == name);
    of.expect("a limit of that admission").2[0]
}

#[test]
fn a_limit_of_requests_keeps_its_pick_and_its_draw_beside_a_limit_of_tokens() {
    let firsts = [SingleFirst::Place, SingleFirst::Drawn];
    for (stage, first) in ["round_robin", "power_of_two"].into_iter().zip(firsts) {
        let engine = hosted(&beside(stock(stage), Some(requests())));
        let in_force = engine.in_force();
        assert!(in_force.settles, "{stage}");
        assert_eq!(in_force.single_first, first, "{stage}");
        let picks = first == SingleFirst::Place;
        let ahead = (
            in_force.first_ask.picks_charged,
            in_force.first_ask.draws_charged,
        );
        assert_eq!(ahead, (picks, !picks), "{stage}");
        let list = pool(2);
        let members = PublishedList::new(Arc::clone(&list));
        let lists = WorkerLists::Single(members.lent());
        let judged = || {
            let own = engine.loaded().members_of(members.lent());
            own.load_limits[0].get().is_some()
        };
        let before = leased(engine);
        for _ in 0..3 {
            let free = engine.place(&PlaceRequest::of("free", lists));
            drop(free.expect("a placement"));
        }
        assert_eq!(passed(engine, "counted"), 3, "{stage}: one charge each");
        assert!(!judged(), "{stage}: no whole decision ran over the list");
        assert_eq!(leased(engine), before, "{stage}: no lease is issued");
        assert_eq!(words(engine), 0, "{stage}: no word is kept");
        let charged = engine.place(&PlaceRequest::of(MODEL, lists));
        let charged = charged.expect("a placement");
        assert!(judged(), "{stage}: a request that limits tokens is made");
        assert!(leased(engine) > before, "{stage}: its pick is leased");
        assert_eq!(words(engine), 1, "{stage}: the word is kept");
        drop(charged);
        assert_eq!(words(engine), 0, "{stage}: its release took the word");
        assert_eq!(passed(engine, "batch"), 1, "{stage}");
    }
}

#[test]
fn a_whole_decision_that_owes_its_send_takes_no_lease_beside_a_limit_of_tokens() {
    for limits in [None, Some(requests())] {
        let counts = limits.is_some();
        let engine = hosted(&beside(stock("least_load"), limits));
        let in_force = engine.in_force();
        assert!(in_force.settles && in_force.owes_sends_alone);
        let list = pool(2);
        let members = PublishedList::new(Arc::clone(&list));
        let lists = WorkerLists::Single(members.lent());
        let before = leased(engine);
        for _ in 0..3 {
            let free = engine.place(&PlaceRequest::of("free", lists));
            let free = free.expect("a placement");
            assert!(free.owes_events(), "its send is owed");
        }
        assert_eq!(leased(engine), before, "no lease is issued");
        assert_eq!(words(engine), 0, "no word is kept");
        if counts {
            assert_eq!(passed(engine, "counted"), 3, "one charge each");
        }
        let charged = engine.place(&PlaceRequest::of(MODEL, lists));
        let charged = charged.expect("a placement");
        assert!(leased(engine) > before, "a charged pick is leased");
        assert_eq!(words(engine), 1, "the word is kept");
        drop(charged);
        assert_eq!(words(engine), 0, "its release took the word");
    }
}

/// These pairs need no lease without a token charge because no stage needs lease events.
#[test]
fn a_pair_that_no_limit_of_tokens_charges_takes_the_road_of_any_document() {
    for limits in [None, Some(requests())] {
        let counts = limits.is_some();
        let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
        let engine = hosted(&beside(presets, limits));
        assert!(engine.in_force().settles);
        let prefills = side("prefill", WorkerType::Prefill, 2);
        let decodes = side("decode", WorkerType::Decode, 2);
        let published = [&prefills, &decodes].map(|list| PublishedList::new(Arc::clone(list)));
        let classes = PartnerClasses::number(2, [&[0_u32, 1][..], &[0, 1][..]]);
        let lists = PairLists {
            prefill: published[0].lent(),
            decode: published[1].lent(),
            classes: &classes,
            admission: &Open,
            prefill_places: None,
            decode_places: None,
            prefill_stalled: &[],
            prefill_held: &[],
            decode_stalled: &[],
            decode_held: &[],
        };
        let pair = |model| PlaceRequest {
            body_tokens: 40,
            ..PlaceRequest::of(model, WorkerLists::Pair(lists))
        };
        let before = leased(engine);
        for _ in 0..2 {
            drop(engine.place(&pair("free")).expect("a placement"));
        }
        assert_eq!(leased(engine), before, "no lease is issued");
        assert_eq!(words(engine), 0, "no word is kept");
        if counts {
            assert_eq!(passed(engine, "counted"), 2, "one charge a pair");
        }
        let charged = engine.place(&pair(MODEL)).expect("a placement");
        assert_eq!(leased(engine), before + 1, "a charged pair is leased");
        assert_eq!(words(engine), 1, "the word is kept");
        drop(charged);
        assert_eq!(words(engine), 0, "its release took the word");
    }
}

#[test]
fn a_labelled_place_keeps_its_charged_pick_beside_a_limit_of_tokens() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"labels":["tier=gold"]},
        "profiles":{"gold":{"filter":["healthy","not-overloaded","not-tried"],
          "pick":"round-robin"}},
        "admissions":{
          "counted":{
            "rate_limits":[{"by":"admission","requests_per_minute":600}]},
          "batch":{
            "rate_limits":[{"by":"admission","tokens_per_minute":600}]}},
        "bindings":[
          {"match":{"model":"free"},"labels":["tier=gold"],"profile":"gold",
           "admission":"counted"},
          {"match":{"model":"*"},"labels":["tier=gold"],"profile":"gold",
           "admission":"batch"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let catalog = StageRegistry::builtin().holding_labels();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = hosted_as(applied.expect("the document validates"));
    let in_force = engine.in_force();
    assert!(in_force.settles);
    assert!(in_force.picks_labelled && in_force.first_ask.charges_labelled);
    let list: Arc<[Arc<dyn Worker>]> =
        Arc::new([carrying(0, &[]), carrying(1, &[("tier", "gold")])]);
    let members = PublishedList::new(Arc::clone(&list));
    let lists = WorkerLists::Single(members.lent());
    let before = leased(engine);
    for _ in 0..3 {
        let free = engine.place(&PlaceRequest::of("free", lists));
        let free = free.expect("a placement");
        assert!(Arc::ptr_eq(&free.worker, &list[1]), "the labelled worker");
    }
    assert_eq!(passed(engine, "counted"), 3, "one charge each");
    let own = engine.loaded().members_of(members.lent());
    assert!(own.load_limits[0].get().is_none(), "no whole decision ran");
    assert_eq!((leased(engine), words(engine)), (before, 0));
    let charged = engine.place(&PlaceRequest::of(MODEL, lists));
    let charged = charged.expect("a placement");
    assert!(
        Arc::ptr_eq(&charged.worker, &list[1]),
        "the labelled worker"
    );
    assert!(leased(engine) > before, "its pick is leased");
    assert_eq!(words(engine), 1, "the word is kept");
    drop(charged);
    assert_eq!(words(engine), 0, "its release took the word");
}

/// With both bindings, the early draw finds no place for the token-limited one. If all
/// single places limit tokens, `power_of_two` starts with a decision.
#[test]
fn a_draw_is_asked_first_where_a_place_of_the_spec_takes_one() {
    let tokens = json!([{ "by": "admission", "tokens_per_minute": 600 }]);
    let alone = hosted(&limiting(stock("power_of_two"), 1, tokens));
    let in_force = alone.in_force();
    assert!(in_force.settles && !in_force.spec.engine().singles_drawn());
    assert_eq!(in_force.single_first, SingleFirst::Decision);
    let engine = hosted(&beside(stock("power_of_two"), None));
    let in_force = engine.in_force();
    assert!(in_force.settles && in_force.spec.engine().singles_drawn());
    assert_eq!(in_force.single_first, SingleFirst::Drawn);
    assert!(
        !in_force.first_ask.draws_charged,
        "no draw of the spec is charged"
    );
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let lists = WorkerLists::Single(members.lent());
    let before = leased(engine);
    let free = engine.place(&PlaceRequest::of("free", lists));
    drop(free.expect("a placement"));
    assert_eq!((leased(engine), words(engine)), (before, 0), "a draw");
    let charged = engine.place(&PlaceRequest::of(MODEL, lists));
    let charged = charged.expect("a placement");
    assert!(leased(engine) > before, "its pick is leased");
    assert_eq!(words(engine), 1, "the word is kept");
    drop(charged);
    assert_eq!(words(engine), 0, "its release took the word");
}

/// On the token-limited model's list, the first lookup lets later requests skip labelled
/// picks until another model uses that list. The labelled model keeps its pick on either list.
#[test]
fn a_request_made_under_a_limit_of_tokens_is_asked_no_labelled_pick() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"labels":["tier=gold"]},
        "profiles":{"gold":{"filter":["healthy","not-overloaded","not-tried"],
          "pick":"round-robin"}},
        "admissions":{
          "batch":{
            "rate_limits":[{"by":"admission","tokens_per_minute":600}]}},
        "bindings":[
          {"match":{"model":"free"},"labels":["tier=gold"],"profile":"gold"},
          {"match":{"model":"*"},"profile":"gold","admission":"batch"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let catalog = StageRegistry::builtin().holding_labels();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = hosted_as(applied.expect("the document validates"));
    let in_force = engine.in_force();
    assert!(in_force.settles && in_force.picks_labelled);
    let list: Arc<[Arc<dyn Worker>]> =
        Arc::new([carrying(0, &[]), carrying(1, &[("tier", "gold")])]);
    let gold = PublishedList::new(Arc::clone(&list));
    let lists = WorkerLists::Single(gold.lent());
    let before = leased(engine);
    for _ in 0..2 {
        let free = engine.place(&PlaceRequest::of("free", lists));
        let free = free.expect("a placement");
        assert!(Arc::ptr_eq(&free.worker, &list[1]), "the labelled worker");
    }
    assert_eq!((leased(engine), words(engine)), (before, 0), "a pick");
    let own = engine.loaded().members_of(gold.lent());
    assert!(own.load_limits[0].get().is_none(), "no whole decision ran");
    assert!(
        !own.skips_labelled(),
        "a labelled place's requests are asked"
    );
    let members = PublishedList::new(Arc::clone(&list));
    let lists = WorkerLists::Single(members.lent());
    let own = engine.loaded().members_of(members.lent());
    for _ in 0..2 {
        let charged = engine.place(&PlaceRequest::of(MODEL, lists));
        let charged = charged.expect("a placement");
        assert!(leased(engine) > before, "its pick is leased");
        assert_eq!(words(engine), 1, "the word is kept");
        assert!(own.load_limits[0].get().is_some(), "the request is made");
        let (named, [word, _]) = own.labelled.get().expect("the first asked");
        assert!(
            &**named == MODEL && word.is_none(),
            "the first model's word"
        );
        assert!(own.skips_labelled(), "no later request is asked");
        drop(charged);
        assert_eq!(words(engine), 0, "its release took the word");
    }
    // A second model restores lookup for every request but leaves the first model's word intact.
    let free = engine.place(&PlaceRequest::of("free", lists));
    let free = free.expect("a placement");
    assert!(Arc::ptr_eq(&free.worker, &list[1]), "the labelled worker");
    assert!(!own.skips_labelled(), "another model came");
    let (named, [word, _]) = own.labelled.get().expect("the word is kept");
    assert!(
        &**named == MODEL && word.is_none(),
        "the first model's word"
    );
    let charged = engine.place(&PlaceRequest::of(MODEL, lists));
    let charged = charged.expect("a placement");
    assert_eq!(words(engine), 1, "the word is kept");
    assert!(!own.skips_labelled(), "the word stays ended");
    drop(charged);
    let free = engine.place(&PlaceRequest::of("free", lists));
    let free = free.expect("a placement");
    assert!(Arc::ptr_eq(&free.worker, &list[1]), "the labelled worker");
}
