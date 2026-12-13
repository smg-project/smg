//! The cases of a pair placed under a document one of whose pair bindings
//! matches by a request's estimated uncached tokens. The estimate is taken
//! over the pair's prefill list, once a call. A decode decided again on the
//! placement takes none: it states the count its pair's first call took.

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

/// The stock pair, a rotation for its prefills and the fewest requests for
/// its decodes, under `generation`, as a host of the placing calls that
/// holds a binding's labels validates it ([`cold_prompts_document`]).
fn gold_for_cold_prompts(generation: u64, estimates: bool) -> AppliedSpec {
    let document = cold_prompts_document(generation, estimates);
    let catalog = StageRegistry::builtin()
        .asking_by_placing_calls()
        .holding_labels();
    AppliedSpec::validate_in(&document, &catalog, &[]).expect("the document validates")
}

/// The stock pair's document under `generation`. Where it `estimates`, a
/// binding stands ahead of the stock one: it takes the pairs of 512
/// estimated uncached tokens or more, and holds its workers to those that
/// carry `tier=gold`. The stock binding lists no label. A pair's decode is
/// picked after its prefill, and every decision is kept as a sample.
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

/// The engine of `spec` in a host that hands its index of cache events,
/// and that index.
fn over_an_index(spec: AppliedSpec) -> (&'static InProcess, Arc<ChainIndex>) {
    let engine = InProcess::new(spec);
    let index = Arc::new(ChainIndex::new());
    let host = Hands(Arc::clone(&index));
    engine.affinity.set_indexes(Arc::new(host));
    (hosted(engine), index)
}

/// A request of `tokens` over `lists`, whose decode is asked `again` behind
/// its prefill where the word says so.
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

/// A pair is placed by the binding its estimated uncached tokens name: its
/// prompt's size less the deepest prefix that a prefill of its list holds
/// by the model's index of cache events, in whole blocks. Here the first
/// prefill carries the label, and the first decode, which holds a request:
/// the first binding's pair is those two, and the stock binding's decode is
/// the second, by the fewest requests.
///
/// While no prefill holds a block of it a prompt is uncached whole. What a
/// decode holds is not read: the prefill computes the prompt. Once a
/// prefill's events store a prompt it reads as held, whichever prefill of
/// the list holds it, and a longer prompt that begins with it is estimated
/// at its tail alone. The record kept of a decision names the binding.
///
/// The second prefill holds another prompt from the start, so the list's
/// table speaks for it at its first read: a table stands for its second.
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
    // A decode's events store the prompt: the estimate asks no decode.
    prompt_entry::stores(engine, &index, lists.decodes[1].as_ref(), &long);
    assert_eq!(placed_by(&long, "held-by-a-decode"), cold);
    // A prefill's events store it, here the one that carries no label.
    prompt_entry::stores(engine, &index, lists.prefills[1].as_ref(), &long);
    assert_eq!(placed_by(&long, "held"), warm);
    // 512 tokens past the 1,600 held are the bound, and 496 are under it.
    let grown: Vec<u32> = (0..2_112).collect();
    assert_eq!(placed_by(&grown, "a-tail-at-the-bound"), cold);
    assert_eq!(placed_by(&grown[..2_096], "a-shorter-tail"), warm);
    lists.decodes[0].decrement_load();
}

/// A pair's decode decided again takes no estimate of its own. It states
/// the count its pair's first call took, so its decision finds the binding
/// that the pair's first decision found. Here the first decode carries the
/// label and holds a request at each decode call: the first binding's
/// decode is that one, and the stock binding's is the second.
///
/// A pair first placed while no prefill held its prompt is the first
/// binding's. Its own prefill's events store the prompt behind the send,
/// and its decode call is decided under the first binding all the same: an
/// estimate taken at that call would read the prompt as held. A pair first
/// placed on a held prompt is the stock binding's at both calls: a count of
/// zero would read its prompt as uncached whole.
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

/// A pair that names its worker takes no estimate at either of
/// its calls: each is matched by the pair's whole prompt. The view
/// names a routing key with a target source, and the one prefill holds
/// the prompt whole. A pair with no number is estimated at nothing and is
/// the stock binding's at both calls. The same pair with a number is the
/// first binding's, which its whole prompt finds. Its decode decided again
/// states the count zero, so its decision finds the first binding too: it
/// takes the decode that carries the label, which holds a request. An
/// estimate taken at either call would name the stock binding, and the
/// other decode.
///
/// First the hash ring picks the prefills, and the prefill's side reads the
/// number. Then a rotation picks them and no side reads it: the pair names
/// no worker, so a number past every worker sheds nothing, and the pair
/// takes its estimate as one that carries no header. It is the stock
/// binding's at both calls.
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

/// A pair that names its profile goes by one estimate at both of its
/// calls: the one the lookup of its name's binding took. Here the first
/// binding lets a pair name its profile, in a host that hands names, and
/// the stock binding is locked. A pair first placed while no prefill held
/// its prompt is the first binding's, and `decode`, the profile it names,
/// runs its prefill side there. Its own prefill's events store the prompt
/// behind the send, and its decode call is decided under the first binding
/// all the same, among the workers that carry the binding's label: by the
/// count its guard keeps. A pair first placed on a held prompt is the
/// stock binding's at both calls, and its name counts for nothing.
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

/// A named pair goes by its one estimate under a document of pairs alone
/// that keeps no sample and hears no lease. Such a document names no single
/// place, so it asks a single request its place first: a word of single
/// places, which a pair's placing does not read. Here both sides take the
/// list's turns, the first binding lets a pair name its profile and the
/// stock binding is locked. A prefill's events store the prompt between the
/// lookup of the name's binding and the placing behind it, at the second
/// read of the request's headers: the pair is decided by `decode`, the
/// profile it names, under the first binding. A placing that took an
/// estimate of its own would read the prompt as held and decide under the
/// stock binding. The next call of the same prompt is the stock binding's.
///
/// A single request that names a profile is no binding's under such a
/// document: it is answered as the plain call answers it.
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

/// The label a pair's placement names for its decode side is that of the
/// binding the call's one estimate chose. Here each of the model's two
/// bindings names a decode profile of its own, so the label is looked up
/// by the facts a match reads, behind the decision. No picker of the spec
/// takes turns and no profile holds a scorer, so the route's rule is first
/// asked by the walk behind the decision, and there it stores the prompt
/// for the prefill, as a cache event that arrives inside the call does.
/// The decision stood under the first binding, and the label names that
/// binding's decode profile: a lookup that took an estimate of its own
/// would read the prompt as held and name the stock binding's. The next
/// call of the same prompt is the stock binding's, by both.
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

/// A pair placed under a spec that states no estimate keeps a count of
/// zero. Its decode call under a spec put in force since, one that matches
/// by the estimate, reads the prompt as uncached whole, whatever the index
/// holds: the call is decided under the first binding, whose one decode
/// carries the label.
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
