//! For estimated uncached tokens, subtract the longest cached prefix in whole blocks from
//! the prompt length. Only the request's prefill list contributes because prefills compute
//! the prompt. With or without items, reuse the call's one estimate on `decode_again`,
//! including for the binding's canary. An explicit worker target bypasses estimation.
//! Storing an unrelated prompt in the model's cache index before the first lookup makes
//! the list's table cover that prefill on both reads.

use std::cell::Cell;

use kv_index::ChainIndex;
use serde_json::json;

use super::{
    super::{
        request_match::{Hands, StoresAtItsSecondRead},
        target::TARGET,
    },
    admitted::load_limited,
    *,
};
use crate::document::spec::{Bounds, Override, ProfileNames};

const BOUND: Bounds<u32> = Bounds {
    min: Some(512),
    max: None,
};

/// The cold binding restricts all three lists to gold workers. Its decode profile name
/// distinguishes it from the stock binding, which has no label constraint.
fn cold_prompts_document() -> PolicySpec {
    let mut document = fewest(DecodePick::AfterPrefill);
    document.generation = 1;
    document.view.labels = vec!["tier=gold".to_owned()];
    let decode = document.profiles["decode"].clone();
    document.profiles.insert("cold-decode".to_owned(), decode);
    let mut cold = document.bindings[0].clone();
    cold.matcher.uncached_tokens = Some(BOUND);
    cold.labels = vec!["tier=gold".to_owned()];
    let Some(ProfileNames::Sides(sides)) = &mut cold.profile else {
        panic!("expected profiles by side");
    };
    sides.insert("decode".to_owned(), "cold-decode".to_owned());
    document.bindings.insert(0, cold);
    document
}

/// For `pd-pair` the prefill profile name identifies the cold binding.
fn cold_pairs_document() -> PolicySpec {
    let mut document = PolicySpec::pair_presets("round_robin", "least_load").expect("presets");
    document.generation = 1;
    let prefill = document.profiles["prefill"].clone();
    document.profiles.insert("cold".to_owned(), prefill);
    let mut cold = document.bindings[0].clone();
    cold.matcher.uncached_tokens = Some(BOUND);
    let Some(ProfileNames::Sides(sides)) = &mut cold.profile else {
        panic!("expected profiles by side");
    };
    sides.insert("prefill".to_owned(), "cold".to_owned());
    document.bindings.insert(0, cold);
    document
}

fn over_an_index(document: &PolicySpec) -> (&'static InProcess, Arc<ChainIndex>) {
    let catalog = StageRegistry::builtin()
        .asking_by_placing_calls()
        .holding_labels()
        .naming_profiles();
    let spec = AppliedSpec::validate_in(document, &catalog, &[]);
    let engine = InProcess::new(spec.expect("the document validates"));
    let index = Arc::new(ChainIndex::new());
    let host = Hands(Arc::clone(&index));
    engine.affinity.set_indexes(Arc::new(host));
    (hosted(engine), index)
}

fn asked<'a>(
    lists: EncodeLists<'a>,
    encode: Option<EncodeItems<'a>>,
    tokens: &'a [u32],
) -> PlaceRequest<'a> {
    let mut request = PlaceRequest::of(MODEL, WorkerLists::Encode(lists));
    request.prompt.tokens = Some(tokens);
    request.encode = encode;
    request
}

/// Loading the gold workers makes the stock binding prefer the other workers. Even an
/// unlabelled prefill's cached prefix reduces the estimated uncached count.
#[test]
fn an_encode_request_is_placed_by_the_binding_its_estimate_names() {
    let (engine, index) = over_an_index(&cold_prompts_document());
    let carrying: [(usize, usize); 3] = [(0, 1), (1, 0), (2, 1)];
    let three = named::gold_lists([&[false, true], &[true, false], &[false, true]]);
    let said: Said<'_> = (&[PLAIN; 2], &[1; 2]);
    let keys = [Identity::plain("item-a")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    for (list, place) in carrying {
        three.workers[list][place].increment_load();
    }
    let holder = three.workers[0][0].as_ref();
    let other: Vec<u32> = (50_000..50_160).collect();
    prompt_entry::stores(engine, &index, holder, &other);
    let by = |(prefill, decode): (usize, usize), encoder: usize, label: &'static str| {
        [vec![encoder], vec![]].map(|encoders| ((prefill, decode, encoders), Some(label)))
    };
    let (cold, warm) = (by((1, 0), 1, "cold-decode"), by((0, 1), 0, "decode"));
    let placed_by = |tokens: &[u32]| {
        [Some(items), None].map(|encode| {
            let request = asked(three.lists(said), encode, tokens);
            let placement = engine.place(&request).expect("a placement");
            (three.places(&placement), placement.decode_profile)
        })
    };
    let long: Vec<u32> = (0..1_600).collect();
    assert_eq!(placed_by(&long), cold, "whole");
    assert_eq!(placed_by(&long[..512]), cold, "at the bound");
    assert_eq!(placed_by(&long[..511]), warm, "under the bound");
    for (list, place) in [(1, 1), (2, 0)] {
        prompt_entry::stores(engine, &index, three.workers[list][place].as_ref(), &long);
    }
    assert_eq!(placed_by(&long), cold, "held by a decode and an encoder");
    prompt_entry::stores(engine, &index, holder, &long);
    assert_eq!(placed_by(&long), warm, "held");
    let grown: Vec<u32> = (0..2_112).collect();
    assert_eq!(placed_by(&grown), cold, "a tail at the bound");
    assert_eq!(placed_by(&grown[..2_096]), warm, "a shorter tail");
    for (list, place) in carrying {
        three.workers[list][place].decrement_load();
    }
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// Recomputing after the send would treat a newly stored prompt as held. Assuming zero
/// cached tokens would instead move an already held prompt to the cold binding.
#[test]
fn an_encode_requests_decode_decided_again_states_the_estimate_its_first_call_took() {
    let (engine, index) = over_an_index(&cold_prompts_document());
    let three = named::gold_lists([&[true], &[true, false], &[true]]);
    let said: Said<'_> = (&[PLAIN], &[1]);
    let keys = [Identity::plain("item-a")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let (prefill, loaded) = (three.workers[0][0].as_ref(), &three.workers[1][0]);
    let held: Vec<u32> = (10_000..11_600).collect();
    prompt_entry::stores(engine, &index, prefill, &held);
    let unheld: [Vec<u32>; 2] = [(0..1_600).collect(), (20_000..21_600).collect()];
    for (encode, unheld) in [Some(items), None].into_iter().zip(&unheld) {
        for (tokens, learned, decode) in [(unheld, true, 0), (&held, false, 1)] {
            let mut request = asked(three.lists(said), encode, tokens);
            request.decode_again = true;
            let mut placement = engine.place(&request).expect("a placement");
            placement.sent(Side::Prefill);
            if learned {
                prompt_entry::stores(engine, &index, prefill, tokens);
            }
            loaded.increment_load();
            let carries = encode.is_some();
            assert_eq!(placement.decode_again(&request), Ok(()), "{carries}");
            let (_, taken, _) = three.places(&placement);
            assert_eq!(taken, decode, "an item: {carries}");
            loaded.decrement_load();
        }
    }
}

/// Only the cold binding has a canary. It takes the first gold decode despite its load,
/// where either ordinary profile would take the second.
#[test]
fn an_encode_request_is_asked_the_canary_of_the_binding_its_estimate_names() {
    let mut document = cold_prompts_document();
    let mut next = document.profiles["decode"].clone();
    next.pick = "passthrough".into();
    document.profiles.insert("next-decode".to_owned(), next);
    let canary = r#"{ "profile": { "decode": "next-decode" }, "percent": 100 }"#;
    document.bindings[0].canary = serde_json::from_str(canary).ok();
    assert!(document.bindings[0].canary.is_some(), "{canary}");
    let (engine, index) = over_an_index(&document);
    let three = named::gold_lists([&[true], &[true, true], &[true]]);
    let said: Said<'_> = (&[PLAIN], &[1]);
    let keys = [Identity::plain("item-a")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let (prefill, loaded) = (three.workers[0][0].as_ref(), &three.workers[1][0]);
    let held: Vec<u32> = (10_000..11_600).collect();
    prompt_entry::stores(engine, &index, prefill, &held);
    let unheld: Vec<u32> = (0..1_600).collect();
    loaded.increment_load();
    for (tokens, learned, label, decode) in [
        (&unheld, true, "next-decode", 0),
        (&held, false, "decode", 1),
    ] {
        let mut request = asked(three.lists(said), Some(items), tokens);
        request.decode_again = true;
        let mut placement = engine.place(&request).expect("a placement");
        let shown = |placement: &Placement<'_>| {
            let (_, decode, _) = three.places(placement);
            (placement.decode_profile, decode)
        };
        assert_eq!(shown(&placement), (Some(label), decode), "{label}");
        placement.sent(Side::Prefill);
        if learned {
            prompt_entry::stores(engine, &index, prefill, tokens);
        }
        assert_eq!(placement.decode_again(&request), Ok(()), "{label}");
        assert_eq!(shown(&placement), (Some(label), decode), "{label}, again");
    }
    loaded.decrement_load();
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// A numbered target matches on the full prompt even when a prefill holds it all.
#[test]
fn an_encode_request_that_names_its_worker_takes_no_estimate() {
    let ring = "consistent_hashing";
    let presets = PolicySpec::epd_presets("power_of_two", ring, ring);
    let mut document = presets.expect("presets");
    document.generation = 1;
    let decode = document.profiles["decode"].clone();
    document.profiles.insert("cold-decode".to_owned(), decode);
    let mut cold = document.bindings[0].clone();
    cold.matcher.uncached_tokens = Some(BOUND);
    let Some(ProfileNames::Sides(sides)) = &mut cold.profile else {
        panic!("expected profiles by side");
    };
    sides.insert("decode".to_owned(), "cold-decode".to_owned());
    document.bindings.insert(0, cold);
    let (engine, index) = over_an_index(&document);
    assert!(engine.spec().names_target());
    let three = Three::of([2, 2, 1], |_, _| false);
    let said: Said<'_> = (&[PLAIN], &[1; 2]);
    let keys = [Identity::plain("item-a")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let held: Vec<u32> = (10_000..11_600).collect();
    prompt_entry::stores(engine, &index, three.workers[0][0].as_ref(), &held);
    let numbered = [(TARGET, "1")];
    for encode in [Some(items), None] {
        let placed_by = |headers: &dyn HeaderRead| {
            let mut request = asked(three.lists(said), encode, &held);
            request.headers = headers;
            let placement = engine.place(&request).expect("a placement");
            let (prefill, decode, _) = three.places(&placement);
            ((prefill, decode), placement.decode_profile)
        };
        let carries = encode.is_some();
        assert_eq!(placed_by(&()).1, Some("decode"), "an item: {carries}");
        let named = ((1, 1), Some("cold-decode"));
        assert_eq!(placed_by(&numbered), named, "an item: {carries}");
    }
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// The second `x-tier` read stores the prompt between override lookup and placement. A new
/// estimate would select the locked stock binding one call too soon.
#[test]
fn a_named_encode_request_goes_by_one_estimate() {
    for gated in [false, true] {
        let mut document = cold_prompts_document();
        document.view.headers = vec!["x-tier".to_owned()];
        document.bindings[0].profile_override = Override::Allowed;
        if gated {
            document.view.max_report_age_ms = Some(15_000);
            // With an encoder limit on the stock binding, checking the third list before
            // a pair without items must preserve the override lookup's estimate.
            let limits = json!({
                "prefill": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
                "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
            });
            let admission = serde_json::from_value(load_limited(limits));
            let admission = admission.expect("a well-formed admission");
            document.admissions.insert("batch".to_owned(), admission);
            document.bindings[1].admission = Some("batch".to_owned());
        }
        let (engine, index) = over_an_index(&document);
        let three = named::gold_lists([&[true, false], &[true], &[true]]);
        let said: Said<'_> = (&[PLAIN], &[1; 2]);
        let keys = [Identity::plain("item-a")];
        let items = EncodeItems {
            keys: &keys,
            ..EncodeItems::default()
        };
        let holder = three.workers[0][1].as_ref();
        let other: Vec<u32> = (50_000..50_160).collect();
        prompt_entry::stores(engine, &index, holder, &other);
        let prompts: [Vec<u32>; 2] = [(0..1_600).collect(), (20_000..21_600).collect()];
        for (encode, tokens) in [Some(items), None].into_iter().zip(&prompts) {
            let headers = StoresAtItsSecondRead {
                engine,
                index: &index,
                holder,
                tokens,
                reads: Cell::new(0),
            };
            let decided_by = |headers: &dyn HeaderRead| {
                let mut request = asked(three.lists(said), encode, tokens);
                request.headers = headers;
                let placed = engine.place_overriding(&request, b"decode");
                placed.expect("a placement").profile
            };
            let shape = (gated, encode.is_some());
            assert_eq!(decided_by(&headers), "decode", "{shape:?}");
            assert!(
                headers.reads.get() >= 2,
                "{shape:?}: the placing read the headers behind the lookup"
            );
            assert_eq!(decided_by(&()), "prefill", "{shape:?}");
        }
        assert_eq!((engine.faults(), engine.unheard()), (0, 0), "{gated}");
    }
}

#[test]
fn three_lists_with_no_item_are_estimated_over_their_prefill_list_under_a_pair_binding() {
    let (engine, index) = over_an_index(&cold_pairs_document());
    let three = Three::of([2, 2, 1], |_, _| false);
    let said: Said<'_> = (&[PLAIN], &[1; 2]);
    let holder = three.workers[0][1].as_ref();
    let other: Vec<u32> = (50_000..50_160).collect();
    prompt_entry::stores(engine, &index, holder, &other);
    let placed_by = |tokens: &[u32]| {
        let lists = three.lists(said);
        let over_two = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.pair));
        [asked(lists, None, tokens), over_two].map(|mut request| {
            request.prompt.tokens = Some(tokens);
            engine.place(&request).expect("a placement").profile
        })
    };
    let long: Vec<u32> = (0..1_600).collect();
    assert_eq!(placed_by(&long), ["cold"; 2], "whole");
    assert_eq!(placed_by(&long[..511]), ["prefill"; 2], "under the bound");
    prompt_entry::stores(engine, &index, holder, &long);
    assert_eq!(placed_by(&long), ["prefill"; 2], "held");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// The cold binding charges before `pd-pair` declines the item. The stock binding has no
/// admission, so a held prompt still reaches that refusal after the cold limit fills.
#[test]
fn a_declined_request_with_an_item_is_charged_by_the_binding_its_estimate_names() {
    let mut document = cold_pairs_document();
    let limits = json!([{ "by": "admission", "requests_per_minute": 1, "mode": "enforce" }]);
    let admission = serde_json::from_value(json!({ "rate_limits": limits }));
    let admission = admission.expect("a well-formed admission");
    document.admissions.insert("cold".to_owned(), admission);
    document.bindings[0].admission = Some("cold".to_owned());
    let (engine, index) = over_an_index(&document);
    let three = Three::of([2, 2, 1], |_, _| false);
    let said: Said<'_> = (&[PLAIN], &[1; 2]);
    let keys = [Identity::plain("item-a")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let held: Vec<u32> = (10_000..11_600).collect();
    prompt_entry::stores(engine, &index, three.workers[0][1].as_ref(), &held);
    let refused_under = |tokens: &[u32]| {
        let request = asked(three.lists(said), Some(items), tokens);
        match engine.place(&request).map(drop) {
            Err(Unplaced::Shed { emptied_by, .. }) => emptied_by,
            other => panic!("another answer: {other:?}"),
        }
    };
    let unheld: [Vec<u32>; 2] = [(0..1_600).collect(), (20_000..21_600).collect()];
    assert_eq!(refused_under(&held), BINDING, "no limit charges it");
    assert_eq!(refused_under(&unheld[0]), BINDING, "charged, then declined");
    assert_eq!(refused_under(&unheld[1]), ADMISSION_LIMIT, "no room");
    assert_eq!(refused_under(&held), BINDING, "no limit charges it still");
}
