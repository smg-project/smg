//! For uncached-token matches, subtract the longest whole-block prefix the model's cache
//! index reports for any listed prefill, even one without the binding's label. Only prefills
//! count because they compute the prompt. Naming a worker by number skips the estimate,
//! so both calls count the whole prompt as uncached. Name lookup, placement and decode label
//! lookup share one count of held blocks. `decode_again` reuses it even after cache updates.

use std::cell::Cell;

use kv_index::ChainIndex;

use super::{
    super::{
        request_match::{Hands, StoresAtItsSecondRead},
        target::TARGET,
    },
    *,
};
use crate::{
    document::spec::{Bounds, Override, ProfileNames},
    engine::in_process::document::SingleFirst,
};

fn gold_for_cold_prompts(generation: u64, estimates: bool) -> AppliedSpec {
    let document = cold_prompts_document(generation, estimates);
    let catalog = StageRegistry::builtin()
        .asking_by_placing_calls()
        .holding_labels();
    AppliedSpec::validate_in(&document, &catalog, &[]).expect("the document validates")
}

/// With estimates enabled, only the first binding requires gold workers. Keeping the gold
/// decode busier makes the unrestricted binding prefer the other decode.
fn cold_prompts_document(generation: u64, estimates: bool) -> PolicySpec {
    let mut document = PolicySpec::pair_presets("round_robin", "least_load").expect("presets");
    document.generation = generation;
    document.explain.sample = 1;
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    document.view.labels = vec!["tier=gold".to_owned()];
    if estimates {
        let mut cold = document.bindings[0].clone();
        cold.matcher.uncached_tokens = Some(Bounds {
            min: Some(512),
            max: None,
        });
        cold.labels = vec!["tier=gold".to_owned()];
        document.bindings.insert(0, cold);
    }
    document
}

fn over_an_index(spec: AppliedSpec) -> (&'static InProcess, Arc<ChainIndex>) {
    let engine = InProcess::new(spec);
    let index = Arc::new(ChainIndex::new());
    let host = Hands(Arc::clone(&index));
    engine.affinity.set_indexes(Arc::new(host));
    (hosted(engine), index)
}

fn asked<'a>(
    lists: &'a Lists,
    classes: &'a PartnerClasses,
    tokens: &'a [u32],
    again: bool,
) -> PlaceRequest<'a> {
    let mut request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(classes, &Open)));
    request.prompt.tokens = Some(tokens);
    request.decode_again = again;
    request
}

/// An unrelated cached prompt ensures the list has a table from the first lookup.
#[test]
fn a_pair_is_placed_by_the_binding_its_estimate_names() {
    let (engine, index) = over_an_index(gold_for_cold_prompts(1, true));
    let lists = named::carrying([&[true, false], &[true, false]]);
    let classes = lists.every();
    lists.decodes[0].increment_load();
    let other: Vec<u32> = (50_000..50_160).collect();
    prompt_entry::stores(engine, &index, lists.prefills[1].as_ref(), &other);
    let placed_by = |tokens: &[u32], id: &str| {
        let mut request = asked(&lists, &classes, tokens, false);
        request.request_id = Some(id);
        let placement = engine.place(&request).expect("a placement");
        let record = engine
            .explained(id.as_bytes())
            .expect("the decision is kept");
        (record.binding, lists.places(&placement).1)
    };
    let (cold, warm) = ((Some(0), 0), (Some(1), 1));
    let long: Vec<u32> = (0..1_600).collect();
    assert_eq!(placed_by(&long, "whole"), cold);
    assert_eq!(placed_by(&long[..512], "at-the-bound"), cold);
    assert_eq!(placed_by(&long[..511], "under-the-bound"), warm);
    prompt_entry::stores(engine, &index, lists.decodes[1].as_ref(), &long);
    assert_eq!(placed_by(&long, "held-by-a-decode"), cold);
    prompt_entry::stores(engine, &index, lists.prefills[1].as_ref(), &long);
    assert_eq!(placed_by(&long, "held"), warm);
    // 512 tokens past the 1,600 held are the bound, and 496 are under it.
    let grown: Vec<u32> = (0..2_112).collect();
    assert_eq!(placed_by(&grown, "a-tail-at-the-bound"), cold);
    assert_eq!(placed_by(&grown[..2_096], "a-shorter-tail"), warm);
    lists.decodes[0].decrement_load();
}

/// The two cases catch both re-estimating after the send and dropping a saved nonzero count.
#[test]
fn a_pairs_decode_decided_again_states_the_estimate_its_first_call_took() {
    let (engine, index) = over_an_index(gold_for_cold_prompts(1, true));
    let lists = named::carrying([&[true], &[true, false]]);
    let classes = lists.every();
    let (prefill, loaded) = (lists.prefills[0].as_ref(), &lists.decodes[0]);
    let unheld: Vec<u32> = (0..1_600).collect();
    let held: Vec<u32> = (10_000..11_600).collect();
    prompt_entry::stores(engine, &index, prefill, &held);
    for (tokens, learned, decode) in [(&unheld, true, 0), (&held, false, 1)] {
        let request = asked(&lists, &classes, tokens, true);
        let mut placement = engine.place(&request).expect("a placement");
        placement.sent(Side::Prefill);
        if learned {
            prompt_entry::stores(engine, &index, prefill, tokens);
        }
        loaded.increment_load();
        assert_eq!(placement.decode_again(&request), Ok(()), "{decode}");
        assert_eq!(lists.places(&placement), (0, decode));
        loaded.decrement_load();
    }
}

/// Only the plain ring reads the target number here. Rotation ignores it and keeps the estimate.
#[test]
fn a_pair_that_names_its_worker_takes_no_estimate_at_either_call() {
    let key =
        format!(r#"{{"sources":[{{"header":"x-talk"}},{{"header":"{TARGET}","target":true}}]}}"#);
    let rows = [("consistent_hashing", "0", 0), ("round_robin", "7", 1)];
    for (prefills, number, named) in rows {
        let mut document = PolicySpec::pair_presets(prefills, "least_load").expect("presets");
        document.generation = 1;
        document.plans.pd_pair.decode = DecodePick::AfterPrefill;
        document.view.labels = vec!["tier=gold".to_owned()];
        // The ring preset sets the view's key. A rotation leaves it open.
        if document.view.routing_key.is_none() {
            document.view.routing_key = serde_json::from_str(&key).ok();
        }
        let mut cold = document.bindings[0].clone();
        cold.matcher.uncached_tokens = Some(Bounds {
            min: Some(512),
            max: None,
        });
        cold.labels = vec!["tier=gold".to_owned()];
        document.bindings.insert(0, cold);
        let catalog = StageRegistry::builtin()
            .asking_by_placing_calls()
            .holding_labels();
        let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
        let (engine, index) = over_an_index(spec.expect("the document validates"));
        assert!(engine.spec().names_target(), "{prefills}");
        let lists = named::carrying([&[true], &[true, false]]);
        let classes = lists.every();
        let (prefill, loaded) = (lists.prefills[0].as_ref(), &lists.decodes[0]);
        let held: Vec<u32> = (10_000..11_600).collect();
        prompt_entry::stores(engine, &index, prefill, &held);
        let numbered = [(TARGET, number)];
        let carried: [(&dyn HeaderRead, usize); 2] = [(&(), 1), (&numbered, named)];
        for (headers, decode) in carried {
            let mut request = asked(&lists, &classes, &held, true);
            request.headers = headers;
            let mut placement = engine.place(&request).expect("a placement");
            placement.sent(Side::Prefill);
            loaded.increment_load();
            let shape = (prefills, decode);
            assert_eq!(placement.decode_again(&request), Ok(()), "{shape:?}");
            assert_eq!(lists.places(&placement), (0, decode), "{shape:?}");
            loaded.decrement_load();
        }
    }
}

/// Here the cold binding allows `decode` on both sides. The locked stock binding ignores the name.
#[test]
fn a_named_pair_goes_by_the_estimate_its_names_lookup_took() {
    let mut document = cold_prompts_document(1, true);
    document.bindings[0].profile_override = Override::Allowed;
    let catalog = StageRegistry::builtin()
        .asking_by_placing_calls()
        .holding_labels()
        .naming_profiles();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    let (engine, index) = over_an_index(spec.expect("the document validates"));
    let lists = named::carrying([&[true], &[true, false]]);
    let classes = lists.every();
    let (prefill, loaded) = (lists.prefills[0].as_ref(), &lists.decodes[0]);
    let unheld: Vec<u32> = (0..1_600).collect();
    let held: Vec<u32> = (10_000..11_600).collect();
    prompt_entry::stores(engine, &index, prefill, &held);
    let cases = [
        (&unheld, "unheld", (Some(0), "decode"), 0),
        (&held, "held", (Some(1), "prefill"), 1),
    ];
    for (tokens, id, (binding, profile), decode) in cases {
        let mut request = asked(&lists, &classes, tokens, true);
        request.request_id = Some(id);
        let placed = engine.place_overriding(&request, b"decode");
        let mut placement = placed.expect("a placement");
        let record = engine.explained(id.as_bytes());
        let took = record.expect("the decision is kept").binding;
        assert_eq!((took, placement.profile), (binding, profile), "{id}");
        placement.sent(Side::Prefill);
        if binding == Some(0) {
            prompt_entry::stores(engine, &index, prefill, tokens);
        }
        loaded.increment_load();
        assert_eq!(placement.decode_again(&request), Ok(()), "{id}");
        assert_eq!(lists.places(&placement), (0, decode), "{id}");
        loaded.decrement_load();
    }
}

/// The second header read caches the prompt between name lookup and placement.
#[test]
fn a_named_pair_goes_by_one_estimate_under_a_document_of_pairs_alone() {
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.generation = 1;
    document.view.headers = vec!["x-tier".to_owned()];
    let mut cold = document.bindings[0].clone();
    cold.matcher.uncached_tokens = Some(Bounds {
        min: Some(512),
        max: None,
    });
    cold.profile_override = Override::Allowed;
    document.bindings.insert(0, cold);
    let catalog = StageRegistry::builtin()
        .asking_by_placing_calls()
        .naming_profiles();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    let (engine, index) = over_an_index(spec.expect("the document validates"));
    // No single bindings, sampling or lease listeners here. Pairs ignore `single_first`.
    assert_eq!(engine.in_force().single_first, SingleFirst::Place);
    let lists = Lists::of(2, 2);
    let classes = lists.every();
    let holder = lists.prefills[1].as_ref();
    let other: Vec<u32> = (50_000..50_160).collect();
    prompt_entry::stores(engine, &index, holder, &other);
    let long: Vec<u32> = (0..1_600).collect();
    let headers = StoresAtItsSecondRead {
        engine,
        index: &index,
        holder,
        tokens: &long,
        reads: Cell::new(0),
    };
    let decided_by = |headers: &dyn HeaderRead| {
        let mut request = asked(&lists, &classes, &long, false);
        request.headers = headers;
        let placed = engine.place_overriding(&request, b"decode");
        placed.expect("a placement").profile
    };
    assert_eq!(decided_by(&headers), "decode");
    assert!(
        headers.reads.get() >= 2,
        "the placing read the headers behind the lookup"
    );
    assert_eq!(decided_by(&()), "prefill");
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let mut single = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    single.prompt.tokens = Some(&long);
    let said = |placed: Result<Placement<'_>, Unplaced>| {
        let placed = placed.map(|placement| placement.profile);
        placed.map_err(|refused| format!("{refused:?}"))
    };
    assert_eq!(
        said(engine.place_overriding(&single, b"decode")),
        said(engine.place(&single))
    );
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// Here the model's two decode profiles require a label lookup by request after the decision.
#[test]
fn a_pairs_decode_label_is_that_of_the_binding_its_one_estimate_chose() {
    let mut document = PolicySpec::pair_presets("random", "random").expect("presets");
    document.generation = 1;
    document.explain.sample = 1;
    let decode = document.profiles.get("decode").cloned();
    let decode = decode.expect("the decode profile");
    document.profiles.insert("decode-cold".into(), decode);
    let mut cold = document.bindings[0].clone();
    cold.matcher.uncached_tokens = Some(Bounds {
        min: Some(512),
        max: None,
    });
    let Some(ProfileNames::Sides(sides)) = &mut cold.profile else {
        panic!("expected profiles by side");
    };
    sides.insert("decode".to_owned(), "decode-cold".to_owned());
    document.bindings.insert(0, cold);
    let catalog = StageRegistry::builtin().asking_by_placing_calls();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    let (engine, index) = over_an_index(spec.expect("the document validates"));
    let lists = Lists::of(1, 1);
    let classes = lists.every();
    let tokens: Vec<u32> = (0..1_600).collect();
    let prefill = lists.prefills[0].as_ref();
    // With no turns or scorers, the rule first runs between the decision and the label lookup.
    let learns = |_: &dyn Worker| {
        prompt_entry::stores(engine, &index, prefill, &tokens);
        true
    };
    let placed_by = |id: &'static str, learning: bool| {
        let mut request = asked(&lists, &classes, &tokens, false);
        request.request_id = Some(id);
        if learning {
            request.admits = Some(&learns);
        }
        let placement = engine.place(&request).expect("a placement");
        let record = engine.explained(id.as_bytes());
        let binding = record.expect("the decision is kept").binding;
        (binding, placement.decode_profile)
    };
    let unheld = placed_by("unheld", true);
    assert_eq!(unheld, (Some(0), Some("decode-cold")));
    assert_eq!(placed_by("held", false), (Some(1), Some("decode")));
}

/// Without estimates the saved count is zero, so a later estimating spec counts the whole prompt.
#[test]
fn a_pair_placed_under_no_estimate_is_estimated_whole_at_its_decode_call() {
    let (engine, index) = over_an_index(gold_for_cold_prompts(1, false));
    let lists = named::carrying([&[true], &[true, false]]);
    let classes = lists.every();
    let (prefill, loaded) = (lists.prefills[0].as_ref(), &lists.decodes[0]);
    let held: Vec<u32> = (0..1_600).collect();
    prompt_entry::stores(engine, &index, prefill, &held);
    let request = asked(&lists, &classes, &held, true);
    let mut placement = engine.place(&request).expect("a placement");
    placement.sent(Side::Prefill);
    let applied = engine.apply(gold_for_cold_prompts(2, true));
    applied.expect("a number above the standing one");
    loaded.increment_load();
    assert_eq!(placement.decode_again(&request), Ok(()));
    assert_eq!(lists.places(&placement), (0, 0));
    loaded.decrement_load();
}
