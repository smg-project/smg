//! The cases of a spec that limits tokens at one binding and not at
//! another, at the engine over worker lists. A limit of tokens charges the
//! requests of its own admission's bindings alone, and a request that it
//! charged keeps its lease by the word of that charge. Every other request
//! of the spec is placed and leased as under a spec that states no limit
//! of tokens: by its pick or its draw ahead of a making, by a whole
//! decision that owes its send, and a pair by the road of any document.
//! The true-up's own cases stand beside these (`limits/trued.rs`).

use super::*;
use crate::engine::framework::admission::booked::tests::charged;

/// `document` with its first binding under the admission `batch`, of one
/// limit of tokens, and a binding of the model `free` ahead of it under the
/// same profiles. That binding names the admission `counted`, of `limits`,
/// where a case states any, and no admission otherwise.
fn beside(document: PolicySpec, limits: Option<Value>) -> PolicySpec {
    let tokens = json!([{ "by": "admission", "tokens_per_minute": 600 }]);
    let mut document = limiting(document, 1, tokens);
    let mut free = document.bindings[0].clone();
    free.matcher.model = "free".into();
    free.admission = None;
    if let Some(limits) = limits {
        let written = json!({ "enabled": true, "rate_limits": limits });
        let counted: Admission = serde_json::from_value(written).expect("a well-formed admission");
        document.admissions.insert("counted".to_owned(), counted);
        free.admission = Some(BindingAdmission::Named("counted".to_owned()));
    }
    document.bindings.insert(0, free);
    document
}

/// One limit of requests by admission, which refuses nobody here.
fn requests() -> Value {
    json!([{ "by": "admission", "requests_per_minute": 600 }])
}

/// Where `engine`'s count of lease ids stands: it moves at each lease
/// that the engine issues, and stands still where it issues none.
fn leased(engine: &InProcess) -> u64 {
    engine.leases.0.load(Ordering::Relaxed)
}

/// The requests that `engine` keeps the word of a charge for.
fn words(engine: &InProcess) -> usize {
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted();
    charged(admitted.expect("an admission is on"))
}

/// The requests that the one limit of the admission `name` passed under
/// the document `engine` runs.
fn passed(engine: &InProcess, name: &str) -> u64 {
    let counted = capped_of(engine);
    let of = counted.iter().find(|(admission, ..)| admission == name);
    of.expect("a limit of that admission").2[0]
}

/// A binding whose admission limits requests alone keeps its charged pick
/// and its charged draw beside a limit of tokens. Its request is charged
/// ahead of the pick or the draw: no request is made, no lease is issued
/// and no word is kept. The placing call asks a place or a draw first, as
/// under the same spec with no limit of tokens. A request of the binding
/// that limits tokens is made behind that first ask: the word of its
/// charge is kept, and its pick takes a lease.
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

/// A whole decision whose placement owes its send takes no lease beside a
/// limit of tokens, as under the same spec with none. Under the stock
/// `least_load` a request of a binding that names no admission is made and
/// issued no lease. So is one whose admission limits requests alone, which
/// is charged once. No word is kept for either. A request that the limit of
/// tokens charges is leased, and the word of its charge is kept.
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

/// A pair that no limit of tokens charges takes the road of any document:
/// its binding names no admission, or one that limits requests alone. It
/// is issued no lease where the document hears none, and no word is kept
/// for it. A pair of the binding that limits tokens is leased, and the
/// word of its charge is kept under that lease.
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

/// A labelled place whose admission limits requests alone is charged ahead
/// of its pick beside a limit of tokens: no request is made, no lease is
/// issued and no word is kept. A labelled place whose admission limits
/// tokens is decided whole, among the workers that carry the label: the
/// word of its charge is kept, and its pick takes a lease.
#[test]
fn a_labelled_place_keeps_its_charged_pick_beside_a_limit_of_tokens() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"labels":["tier=gold"]},
        "profiles":{"gold":{"filter":["healthy","not-overloaded","not-tried"],
          "pick":"round-robin"}},
        "admissions":{
          "counted":{"enabled":true,
            "rate_limits":[{"by":"admission","requests_per_minute":600}]},
          "batch":{"enabled":true,
            "rate_limits":[{"by":"admission","tokens_per_minute":600}]}},
        "bindings":[
          {"match":{"model":"free","labels":["tier=gold"]},"profile":"gold",
           "admission":"counted"},
          {"match":{"model":"*","labels":["tier=gold"]},"profile":"gold",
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

/// The placing call asks a draw first where it draws a single place of the
/// spec. A place under a limit of tokens beside such a place leaves that
/// first ask standing: its own request is asked the draw, which names it
/// no place, and then its whole decision. A spec whose every single place
/// is under such a limit asks a decision first: none of its requests has a
/// draw to be asked.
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

/// A request made for another cause is asked no labelled pick. Under a
/// document that names a labelled place, a place under a limit of tokens
/// is no labelled one. The first request over its model's list asks the
/// labelled pick, as it always did, and the list keeps that word and one
/// more: no later request over it is asked. Each is made and leased as
/// before, with the word of its charge kept. A request of the labelled
/// place keeps its pick, over its own list and over the list of the other
/// model: the labelled worker, with no request made. From that request on
/// every request over the other model's list is asked again, and the list
/// keeps the labelled word of its first model, as it did before.
#[test]
fn a_request_made_under_a_limit_of_tokens_is_asked_no_labelled_pick() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"labels":["tier=gold"]},
        "profiles":{"gold":{"filter":["healthy","not-overloaded","not-tried"],
          "pick":"round-robin"}},
        "admissions":{
          "batch":{"enabled":true,
            "rate_limits":[{"by":"admission","tokens_per_minute":600}]}},
        "bindings":[
          {"match":{"model":"free","labels":["tier=gold"]},"profile":"gold"},
          {"match":{"model":"*"},"profile":"gold","admission":"batch"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let catalog = StageRegistry::builtin().holding_labels();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = hosted_as(applied.expect("the document validates"));
    let in_force = engine.in_force();
    assert!(in_force.settles && in_force.picks_labelled);
    let list: Arc<[Arc<dyn Worker>]> =
        Arc::new([carrying(0, &[]), carrying(1, &[("tier", "gold")])]);
    // The labelled place's own list: its request is picked, under no lease.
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
    // The list of the model under the limit: its request is made. The
    // first one asks the labelled pick and keeps the list's word.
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
    // A request of the labelled place over that list is another model's:
    // every request is asked from there, and the list keeps the labelled
    // word of its first model.
    let free = engine.place(&PlaceRequest::of("free", lists));
    let free = free.expect("a placement");
    assert!(Arc::ptr_eq(&free.worker, &list[1]), "the labelled worker");
    assert!(!own.skips_labelled(), "another model came");
    let (named, [word, _]) = own.labelled.get().expect("the word is kept");
    assert!(
        &**named == MODEL && word.is_none(),
        "the first model's word"
    );
    // Each model's request behind it is answered as before.
    let charged = engine.place(&PlaceRequest::of(MODEL, lists));
    let charged = charged.expect("a placement");
    assert_eq!(words(engine), 1, "the word is kept");
    assert!(!own.skips_labelled(), "the word stays ended");
    drop(charged);
    let free = engine.place(&PlaceRequest::of("free", lists));
    let free = free.expect("a placement");
    assert!(Arc::ptr_eq(&free.worker, &list[1]), "the labelled worker");
}
