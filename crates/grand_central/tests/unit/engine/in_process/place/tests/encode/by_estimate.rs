//! The cases of an encode request placed under a document one of whose
//! bindings matches by a request's estimated uncached tokens. The estimate
//! is taken over the prefill list of the request's three, once a call, for
//! a request that states an item and for one that states none. A decode
//! decided again on the placement takes none: it states the count its
//! request's first call took. A canary of the binding the estimate names
//! is asked of the request, and its decode decided again follows it.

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

/// A prompt's uncached tokens at which the first binding takes a request.
const BOUND: Bounds<u32> = Bounds {
    min: Some(512),
    max: None,
};

/// The encode document of [`fewest`], its decode picked after its prefill.
/// A binding stands ahead of the stock one: it takes the requests of 512
/// estimated uncached tokens or more, holds its workers to those that
/// carry `tier=gold`, and names the decode profile `cold-decode`, a copy
/// of `decode`. The stock binding lists no label.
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

/// The stock pair, a rotation for its prefills and the fewest requests for
/// its decodes. A binding stands ahead of the stock one: it takes the
/// pairs of 512 estimated uncached tokens or more, under the prefill
/// profile `cold`, a copy of `prefill`.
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

/// The engine of `document` in a host of the placing calls that holds a
/// binding's labels, states a request's priority band, hands a request's
/// name and hands its index of cache events, and that index.
fn over_an_index(document: &PolicySpec) -> (&'static InProcess, Arc<ChainIndex>) {
    let catalog = StageRegistry::builtin()
        .asking_by_placing_calls()
        .holding_labels()
        .stating_priorities()
        .naming_profiles();
    let spec = AppliedSpec::validate_in(document, &catalog, &[]);
    let engine = InProcess::new(spec.expect("the document validates"));
    let index = Arc::new(ChainIndex::new());
    let host = Hands(Arc::clone(&index));
    engine.affinity.set_indexes(Arc::new(host));
    (hosted(engine), index)
}

/// A request of `tokens` over `lists` that states `encode`, an item or
/// none.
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

/// An encode request is placed by the binding its estimated uncached
/// tokens name among its model's `epd` bindings: its prompt's size less
/// the deepest prefix that a prefill of its three lists holds by the
/// model's index of cache events, in whole blocks. Here the second prefill
/// carries the label, the first decode and the second encoder, and each of
/// the three holds a request. The first binding places a request on those
/// three, and the stock binding on the other worker of each list, by the
/// fewest requests. The placement names the decode profile of the binding
/// that took its request.
///
/// While no prefill holds a block of it a prompt is uncached whole. What a
/// decode or an encoder holds is not read: the prefill computes the
/// prompt. Once a prefill's events store a prompt it reads as held,
/// whichever prefill of the list holds it, and a longer prompt that begins
/// with it is estimated at its tail alone. A request that states no item
/// takes its binding the same way, and no encoder.
///
/// The first prefill holds another prompt from the start, so the list's
/// table speaks for it at its first read: a table stands for its second.
#[test]
fn an_encode_request_is_placed_by_the_binding_its_estimate_names() {
    let (engine, index) = over_an_index(&cold_prompts_document());
    // Prefill 1 carries the label, decode 0 and encoder 1.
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
    // Where a binding places a request that states an item, and one that
    // states none.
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
    // A decode's events store the prompt, and an encoder's: the estimate
    // asks neither list.
    for (list, place) in [(1, 1), (2, 0)] {
        prompt_entry::stores(engine, &index, three.workers[list][place].as_ref(), &long);
    }
    assert_eq!(placed_by(&long), cold, "held by a decode and an encoder");
    // A prefill's events store it, here the one that carries no label.
    prompt_entry::stores(engine, &index, holder, &long);
    assert_eq!(placed_by(&long), warm, "held");
    // 512 tokens past the 1,600 held are the bound, and 496 are under it.
    let grown: Vec<u32> = (0..2_112).collect();
    assert_eq!(placed_by(&grown), cold, "a tail at the bound");
    assert_eq!(placed_by(&grown[..2_096]), warm, "a shorter tail");
    for (list, place) in carrying {
        three.workers[list][place].decrement_load();
    }
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// An encode request's decode decided again takes no estimate of its own.
/// It states the count its request's first call took, so its decision
/// finds the binding that the first decision found. Here the prefill and
/// the encoder carry the label, and the first decode, which holds a
/// request at each decode call: the first binding's decode is that one,
/// and the stock binding's is the second, by the fewest requests.
///
/// A request first placed while no prefill held its prompt is the first
/// binding's. Its own prefill's events store the prompt behind the send,
/// and its decode call is decided under the first binding all the same: an
/// estimate taken at that call would read the prompt as held. A request
/// first placed on a held prompt is the stock binding's at both calls: a
/// count of zero would read its prompt as uncached whole. A request that
/// states no item goes by the count of its first call the same way.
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
    // Each request's own prompt that no prefill holds at its first call.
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

/// A canary on an `epd` binding stands beside a match by the estimate, in
/// a host of the placing calls: an encode request is asked the canary of
/// the binding its estimate names. Here the first binding's canary takes
/// every request of its binding and names the decode profile `next-decode`,
/// which takes the first decode its binding's label keeps. That decode
/// holds a request, so the binding's own decode profile takes the second,
/// and so does the stock binding's.
///
/// A request first placed while no prefill held its prompt is the first
/// binding's, and so its canary's: the placement names `next-decode` and
/// the first decode. Its own prefill's events store the prompt behind the
/// send. Its decode decided again states the count of its first call, so
/// it finds that binding again and follows its pair: the canary's profile
/// takes the first decode again. A request first placed on a held prompt
/// is the stock binding's, which names no canary, at both calls.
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
    // A prompt, whether its prefill's events store it behind the send,
    // then the label and the decode of both calls.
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

/// An encode request that names its worker takes no estimate: its pair is
/// counted and decided under the binding that its whole prompt finds. Here
/// the hash ring picks both sides of the pair, so both bindings name the
/// ring's key with its target source. The first binding takes the requests
/// of 512 estimated uncached tokens or more, and names the decode profile
/// `cold-decode`, a copy of `decode`. A prefill holds the prompt whole. A
/// request that names no worker is estimated at nothing, and the stock
/// binding places it. The same request with a number goes to the pair its
/// number counts, under the first binding, with an item and with none.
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

/// An encode request that names its profile goes by one estimate: the one
/// that the lookup of its name's binding took. Here the first binding lets
/// a request name its profile and the stock binding is locked. A prefill's
/// events store the prompt between the lookup of the name's binding and
/// the placing behind it, at the second read of the request's headers. The
/// request is decided by `decode`, the profile it names, under the first
/// binding. A placing that took an estimate of its own would read the
/// prompt as held and decide under the stock binding, which takes no name.
/// The next call of the same prompt is the stock binding's. A request that
/// states no item goes by its one estimate the same way. So it does where
/// the stock binding's admission reads the encoders' pool: such a request
/// has the encoders' list asked its word ahead of its pair.
///
/// The prefill whose events store the prompt carries no label and holds
/// another prompt from the start, so the list's table speaks for it at its
/// first read: a table stands for its second.
#[test]
fn a_named_encode_request_goes_by_one_estimate() {
    for gated in [false, true] {
        let mut document = cold_prompts_document();
        document.view.headers = vec!["x-tier".to_owned()];
        document.bindings[0].profile_override = Override::Allowed;
        if gated {
            document.view.max_report_age_ms = Some(15_000);
            // The prefills' counts sends against a capacity the case does
            // not reach, and the encoders' reads the requests that wait.
            let limits = json!([
                { "pool": "prefill", "used": { "sent.requests": 1 }, "capacity_per_worker": 100 },
                { "pool": "encode", "used": { "load.queued": 1 }, "capacity_per_worker": 4 },
            ]);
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

/// Three lists that state no item are placed as their pair, and estimated
/// as their pair is, under a `pd-pair` binding too: over their prefill
/// list. Here the first of two `pd-pair` bindings takes the pairs of 512
/// estimated uncached tokens or more. A prompt that no prefill holds is
/// the first binding's over three lists and over two. Once a prefill's
/// events store it, it is the stock binding's over both.
///
/// The second prefill holds another prompt from the start, so the list's
/// table speaks for it at its first read: a table stands for its second.
#[test]
fn three_lists_with_no_item_are_estimated_over_their_prefill_list_under_a_pair_binding() {
    let (engine, index) = over_an_index(&cold_pairs_document());
    let three = Three::of([2, 2, 1], |_, _| false);
    let said: Said<'_> = (&[PLAIN], &[1; 2]);
    let holder = three.workers[0][1].as_ref();
    let other: Vec<u32> = (50_000..50_160).collect();
    prompt_entry::stores(engine, &index, holder, &other);
    // The profile that decides the prompt's prefill, over three lists and
    // over the pair's two.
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

/// A request over three lists that states an item is declined under a
/// `pd-pair` binding, and the admission of the binding that takes it
/// charges it first. That binding is found by the request's estimate over
/// its prefill list. Here the first of two `pd-pair` bindings takes the
/// requests of 512 estimated uncached tokens or more, and its admission
/// passes one request a minute. The stock binding names no admission.
///
/// A prompt that no prefill holds is the first binding's: the limit passes
/// the first such request, which its binding then declines, and refuses
/// the next. A prompt that a prefill holds is the stock binding's: it is
/// declined under its binding's name, before the limit has no room and
/// after.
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
    // The stage that a request of `tokens` with an item is refused under.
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
